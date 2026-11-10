/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/runtime/onerec_acl_graph_executor.h"

#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <mutex>
#include <utility>

#include "core/common/metrics.h"
#include "core/framework/config/rec_config.h"
#include "core/platform/npu/device_capture_lock.h"

namespace xllm::npu {
namespace {

bool same_layout(const torch::Tensor& lhs, const torch::Tensor& rhs) {
  if (!lhs.defined() || !rhs.defined()) {
    return lhs.defined() == rhs.defined();
  }
  return lhs.device() == rhs.device() &&
         lhs.scalar_type() == rhs.scalar_type() && lhs.sizes() == rhs.sizes();
}

void copy_input(torch::Tensor& target, const torch::Tensor& source) {
  if (source.defined()) {
    target.copy_(source);
  }
}

bool rec_graph_tensor_matches(const torch::Tensor& captured,
                              const torch::Tensor& current) {
  if (!captured.defined() || !current.defined()) {
    return captured.defined() == current.defined();
  }
  return captured.device() == current.device() &&
         captured.scalar_type() == current.scalar_type() &&
         captured.sizes() == current.sizes() &&
         captured.strides() == current.strides() &&
         captured.data_ptr() == current.data_ptr();
}

bool rec_graph_tensors_match(const std::vector<torch::Tensor>& captured,
                             const std::vector<torch::Tensor>& current) {
  if (captured.size() != current.size()) {
    return false;
  }
  for (size_t i = 0; i < captured.size(); ++i) {
    if (!rec_graph_tensor_matches(captured[i], current[i])) {
      return false;
    }
  }
  return true;
}

// Inputs have graph-owned storage and are refreshed before every replay. KV
// caches stay pipeline-owned because prefill, decode and beam cache selection
// all modify them. Encoder-only inputs are not read by decoder graphs.
constexpr std::array<torch::Tensor OneRecXAttentionParams::*, 9> kGraphInputs =
    {&OneRecXAttentionParams::encoder_seq_lens_tensor,
     &OneRecXAttentionParams::decoder_context_embedding,
     &OneRecXAttentionParams::cross_attn_kv_cu_seq_lens,
     &OneRecXAttentionParams::cross_attn_new_cache_slots,
     &OneRecXAttentionParams::cross_attn_block_tables,
     &OneRecXAttentionParams::cross_block_tables,
     &OneRecXAttentionParams::beam_width_tensor,
     &OneRecXAttentionParams::current_round_tensor,
     &OneRecXAttentionParams::debug_selected_token_idxes};

bool rec_graph_strategy_matches(const OneRecModelInputParams& captured,
                                const OneRecModelInputParams& current) {
  // seq_len and generated_tokens only drive worker-side decoding. Keep
  // is_first_prefill because it selects the model's cross-attention path.
  return captured.rec_stage == current.rec_stage &&
         captured.is_hybrid_mode == current.is_hybrid_mode &&
         captured.is_encoder_forward == current.is_encoder_forward &&
         captured.has_encoder_output == current.has_encoder_output &&
         captured.encoder_max_seq_len == current.encoder_max_seq_len &&
         captured.is_first_prefill == current.is_first_prefill &&
         captured.bs == current.bs &&
         captured.group_width == current.group_width;
}

bool rec_graph_strategy_matches(const OneRecXAttentionParams& captured,
                                const OneRecXAttentionParams& current) {
  return rec_graph_strategy_matches(
             static_cast<const OneRecModelInputParams&>(captured),
             static_cast<const OneRecModelInputParams&>(current)) &&
         rec_graph_tensors_match(captured.unshared_k_caches,
                                 current.unshared_k_caches) &&
         rec_graph_tensors_match(captured.unshared_v_caches,
                                 current.unshared_v_caches) &&
         rec_graph_tensors_match(captured.shared_k_caches,
                                 current.shared_k_caches) &&
         rec_graph_tensors_match(captured.shared_v_caches,
                                 current.shared_v_caches) &&
         rec_graph_tensors_match(captured.cross_k_caches,
                                 current.cross_k_caches) &&
         rec_graph_tensors_match(captured.cross_v_caches,
                                 current.cross_v_caches) &&
         std::all_of(kGraphInputs.begin(),
                     kGraphInputs.end(),
                     [&](const auto member) {
                       return same_layout(captured.*member, current.*member);
                     }) &&
         captured.debug_selected_token_idxes_expected ==
             current.debug_selected_token_idxes_expected;
}

bool rec_graph_bindings_match(const ModelInputParams& captured,
                              const ModelInputParams& current) {
  if (captured.rec_params.index() != current.rec_params.index()) {
    return false;
  }
  const auto* source = captured.onerec_xattention_params();
  CHECK(source != nullptr);
  return rec_graph_strategy_matches(*source,
                                    *current.onerec_xattention_params());
}

}  // namespace

class OneRecAclGraphExecutor::Graph final {
 public:
  Graph(CausalLM* model,
        const torch::Tensor& tokens,
        const torch::Tensor& positions,
        std::vector<KVCache>& kv_caches,
        ModelInputParams params,
        torch::Tensor encoder_output)
      : params_(std::move(params)),
        tokens_(tokens.defined() ? tokens.clone() : torch::Tensor()),
        positions_(positions.defined() ? positions.clone() : torch::Tensor()),
        encoder_output_(std::move(encoder_output)),
        stream_(c10_npu::getCurrentNPUStream()) {
    CHECK(stream_ != c10_npu::getDefaultNPUStream(stream_.device_index()))
        << "OneRec graphs require the REC pipeline's execution stream.";
    params_.enable_graph = true;
    params_.attention.device.block_tables =
        params_.attention.device.block_tables.clone();
    params_.attention.device.kv_seq_lens =
        params_.attention.device.kv_seq_lens.clone();
    auto& rec = params_.mutable_onerec_xattention_params();
    for (const auto member : kGraphInputs) {
      auto& tensor = rec.*member;
      if (tensor.defined()) {
        tensor = tensor.clone();
      }
    }
    // Warm operator initialization before capture. Cache writes are idempotent:
    // each pass writes the same prompt or the same current decode slot.
    model->forward(tokens_, positions_, kv_caches, params_);
    CHECK_EQ(aclrtSynchronizeStream(stream_.stream()), ACL_SUCCESS);
    // GroupedMatmul's weight setup can perform a synchronous host copy.
    graph_.capture_begin(
        {0, 0}, aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_RELAXED);
    output_ = model->forward(tokens_, positions_, kv_caches, params_);
    graph_.capture_end();
    graph_.replay();
  }

  bool matches(const torch::Tensor& tokens,
               const torch::Tensor& positions,
               const ModelInputParams& params,
               const torch::Tensor& encoder_output) const {
    return rec_graph_tensor_matches(encoder_output_, encoder_output) &&
           same_layout(tokens_, tokens) && same_layout(positions_, positions) &&
           same_layout(params_.attention.device.block_tables,
                       params.attention.device.block_tables) &&
           same_layout(params_.attention.device.kv_seq_lens,
                       params.attention.device.kv_seq_lens) &&
           params_.attention.host.q_seq_lens ==
               params.attention.host.q_seq_lens &&
           rec_graph_bindings_match(params_, params);
  }

  ModelOutput replay(const torch::Tensor& tokens,
                     const torch::Tensor& positions,
                     const ModelInputParams& params) {
    CHECK(stream_ == c10_npu::getCurrentNPUStream());
    copy_input(tokens_, tokens);
    copy_input(positions_, positions);
    copy_input(params_.attention.device.block_tables,
               params.attention.device.block_tables);
    copy_input(params_.attention.device.kv_seq_lens,
               params.attention.device.kv_seq_lens);
    auto& captured = params_.mutable_onerec_xattention_params();
    const auto* current = params.onerec_xattention_params();
    for (const auto member : kGraphInputs) {
      copy_input(captured.*member, current->*member);
    }
    graph_.replay();
    return output_;
  }

  ModelOutput output() const { return output_; }

 private:
  // Destroy the graph before the tensors whose addresses it captured.
  ModelInputParams params_;
  torch::Tensor tokens_;
  torch::Tensor positions_;
  ModelOutput output_;
  torch::Tensor encoder_output_;
  c10_npu::NPUStream stream_;
  c10_npu::NPUGraph graph_;
};

OneRecAclGraphExecutor::OneRecAclGraphExecutor(CausalLM* model,
                                               const ModelArgs& args,
                                               const torch::Device& device,
                                               const runtime::Options& options)
    : BaseExecutorImpl(model, args, device, options),
      model_(model),
      graphs_(static_cast<size_t>(
                  RecConfig::get_instance().onerec_graph_max_batch_size()) +
              1) {}
OneRecAclGraphExecutor::~OneRecAclGraphExecutor() = default;

ModelOutput OneRecAclGraphExecutor::run(const torch::Tensor& tokens,
                                        const torch::Tensor& positions,
                                        std::vector<KVCache>& kv_caches,
                                        const ModelInputParams& params) {
  const auto* rec = params.onerec_params();
  CHECK(rec != nullptr);
  auto& capture_lock = DeviceCaptureLock::get_instance().get_lock(
      c10_npu::getCurrentNPUStream().device_index());
  std::lock_guard<std::mutex> lock(capture_lock);
  const bool prefill =
      rec->rec_stage == OneRecModelInputParams::RecStage::PREFILL;
  if (rec->is_encoder_forward ||
      (prefill &&
       !RecConfig::get_instance().enable_onerec_prefill_acl_graph())) {
    COUNTER_INC(num_model_execution_total_eager);
    auto forward_params = params;
    // Encoder itself stays eager, but its output storage must remain stable
    // for the decoder graph that consumes it.
    forward_params.enable_graph = rec->is_encoder_forward;
    auto output = model_->forward(tokens, positions, kv_caches, forward_params);
    if (rec->is_encoder_forward) {
      encoder_output_ = output.hidden_states;
    }
    return output;
  }

  CHECK_GT(rec->bs, 0);
  CHECK_LT(static_cast<size_t>(rec->bs), graphs_.size())
      << "OneRec batch exceeds onerec_graph_max_batch_size";
  auto& graph = graphs_[rec->bs][prefill ? 0 : 1];
  // Serialize host capture/submission against other pipelines' capture and H2D
  // preparation. Device work continues independently on each pipeline stream.
  const torch::Tensor encoder_output =
      prefill && rec->has_encoder_output ? encoder_output_ : torch::Tensor();
  if (graph && graph->matches(tokens, positions, params, encoder_output)) {
    return graph->replay(tokens, positions, params);
  }
  CHECK_EQ(aclrtSynchronizeStream(c10_npu::getCurrentNPUStream().stream()),
           ACL_SUCCESS);
  if (graph) {
    graph.reset();
    // Shape/binding changes are rare. Reclaim retired private pools here so
    // changing request shapes cannot accumulate expandable VA reservations.
    c10_npu::NPUCachingAllocator::emptyCache();
  }
  graph = std::make_unique<Graph>(
      model_, tokens, positions, kv_caches, params, encoder_output);
  LOG(INFO) << "OneRec ACL graph captured, stage="
            << (prefill ? "decoder_prefill" : "decoder_decode")
            << ", batch_size=" << rec->bs;
  return graph->output();
}

}  // namespace xllm::npu
