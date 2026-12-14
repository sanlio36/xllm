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

#include "core/runtime/onerec_generation.h"

#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <cmath>
#include <mutex>

#include "core/framework/config/onerec_config.h"
#include "core/framework/model_context/model_context.h"
#include "core/kernels/npu/xllm_ops/onerec.h"
#include "core/platform/npu/device_capture_lock.h"
#include "models/rec/onerec.h"
#include "models/rec/onerec_attention_cache.h"

namespace xllm {
namespace {
constexpr int64_t kCrossPageSize = 128;
// Each graph reserves a private virtual address segment with the expandable
// allocator. Bound captures over the worker's lifetime, including shape churn.
constexpr size_t kMaxGraphsPerDevice = 16;
constexpr size_t kMaxGraphsPerStream = 4;

void limit_stream_cores(double ratio) {
  CHECK(std::isfinite(ratio) && ratio > 0.0 && ratio <= 1.0);
  const auto stream = c10_npu::getCurrentNPUStream();
  auto limit = [&](aclrtDevAttr attr) {
    int64_t count = 0;
    CHECK_EQ(aclrtGetDeviceInfo(
                 static_cast<uint32_t>(stream.device_index()), attr, &count),
             ACL_SUCCESS);
    CHECK_GT(count, 0);
    return std::max<uint32_t>(1,
                              static_cast<uint32_t>(std::floor(count * ratio)));
  };
  const auto cube = limit(ACL_DEV_ATTR_CUBE_CORE_NUM);
  const auto vector = limit(ACL_DEV_ATTR_VECTOR_CORE_NUM);
  // Limit scheduling on this stream only. Thread-wide limits also change
  // operator tiling, including the custom attention and beam kernels.
  CHECK_EQ(
      aclrtSetStreamResLimit(stream.stream(), ACL_RT_DEV_RES_CUBE_CORE, cube),
      ACL_SUCCESS);
  CHECK_EQ(aclrtSetStreamResLimit(
               stream.stream(), ACL_RT_DEV_RES_VECTOR_CORE, vector),
           ACL_SUCCESS);
  LOG(INFO) << "OneRec stream core limits: cube=" << cube
            << ", vector=" << vector;
}

}  // namespace

class OneRecGeneration::Bucket final {
 public:
  Bucket(const OneRecModel& model,
         const ModelContext& context,
         const OneRecInput& input,
         const OneRecConfig& options)
      : model_(model),
        stream_(c10_npu::getCurrentNPUStream()),
        beam_(options.beam_width()),
        rounds_(options.max_decode_rounds()),
        graph_prefill_(options.enable_onerec_prefill_acl_graph()) {
    auto& cache = cache_;
    cache.encoder_seq_lens = input.lengths;
    const int64_t max_length =
        *std::max_element(input.lengths.begin(), input.lengths.end());
    const auto& args = context.get_model_args();
    const auto fp = context.get_tensor_options();
    const auto ints = fp.dtype(torch::kInt32);
    const int64_t batch = input.lengths.size();
    const int64_t heads = args.decoder_n_kv_heads().value_or(
        args.n_kv_heads().value_or(args.decoder_n_heads()));
    const int64_t dim = args.decoder_head_dim();
    const int64_t pages = (max_length + kCrossPageSize - 1) / kCrossPageSize;
    auto allocate = [&](std::vector<torch::Tensor>& tensors,
                        torch::IntArrayRef shape) {
      tensors.reserve(args.n_layers());
      for (int32_t i = 0; i < args.n_layers(); ++i) {
        tensors.emplace_back(torch::zeros(shape, fp));
      }
    };
    for (auto* shared : {&cache.shared_k_caches, &cache.shared_v_caches}) {
      allocate(*shared, {batch * input.prompt_length, heads, dim});
    }
    for (auto* unshared :
         {&cache.unshared_k_caches, &cache.unshared_v_caches}) {
      allocate(*unshared, {batch, beam_, heads, rounds_ - 1, dim});
    }
    for (auto* cross : {&cache.cross_k_caches, &cache.cross_v_caches}) {
      allocate(*cross, {batch * pages, kCrossPageSize, heads, dim});
    }
    cache.block_tables = torch::arange(batch, ints);
    cache.cross_block_tables =
        torch::arange(batch * pages, ints).view({batch, pages});
    cache.shared_lengths = torch::full({batch}, input.prompt_length, ints);
    cache.current_round_tensor = torch::zeros({1}, ints);
    cache.encoder_output =
        torch::zeros({batch, max_length, args.hidden_size()}, fp);
    cache.encoder_lengths =
        torch::tensor(cache.encoder_seq_lens, ints).to(torch::kInt64);
    cache.prompt_seq_lens.assign(batch, input.prompt_length);
    encoder_ = torch::empty(input.encoder.sizes(),
                            input.encoder.is_floating_point() ? fp : ints);
    prompt_ = input.prompt.defined()
                  ? torch::empty(input.prompt.sizes(), fp)
                  : torch::full({batch}, args.bos_token_id(), ints);
    last_prompt_ = (torch::arange(batch, ints.dtype(torch::kInt64)) + 1) *
                       input.prompt_length -
                   1;
    offsets_ = (cache.block_tables * beam_).unsqueeze(1);
    for (auto& beams : beams_) {
      beams = torch::zeros({batch, beam_, rounds_}, ints);
    }
    for (auto& scores : scores_) {
      scores = torch::zeros({batch * beam_, 1}, fp.dtype(torch::kFloat32));
    }
    tokens_ = torch::empty({batch * beam_, 1}, ints);
    parents_ = torch::empty_like(tokens_);
    prefixes_ = torch::empty_like(tokens_);
  }

  bool matches(const OneRecInput& input) const {
    return stream_ == c10_npu::getCurrentNPUStream() &&
           cache_.encoder_seq_lens == input.lengths &&
           cache_.prompt_seq_lens.front() == input.prompt_length &&
           encoder_.is_floating_point() == input.encoder.is_floating_point() &&
           prompt_.is_floating_point() == input.prompt.defined();
  }

  OneRecOutput run(const OneRecInput& input, bool graph_enabled) {
    encoder_.copy_(input.encoder);
    if (input.prompt.defined()) {
      prompt_.copy_(input.prompt);
    }
    if (!graph_prefill_ || !graph_enabled) {
      prefill();
    }
    if (!graph_enabled) {
      decode();
    } else if (!graph_) {
      auto generate = [this]() {
        if (graph_prefill_) {
          prefill();
        }
        decode();
      };
      generate();
      CHECK_EQ(aclrtSynchronizeStream(stream_.stream()), ACL_SUCCESS);
      graph_ = std::make_unique<c10_npu::NPUGraph>();
      graph_->capture_begin(
          {0, 0}, aclmdlRICaptureMode::ACL_MODEL_RI_CAPTURE_MODE_RELAXED);
      generate();
      graph_->capture_end();
      if (!graph_prefill_) {
        // Warmup can overwrite the first beam buffer on odd round counts.
        // Restore its input before the first decode-only replay.
        prefill();
      }
      LOG(INFO) << "Captured OneRec generation for batch="
                << cache_.encoder_seq_lens.size()
                << ", prefill=" << graph_prefill_;
    }
    if (graph_) {
      graph_->replay();
    }
    OneRecOutput output;
    const int32_t last = (rounds_ - 1) % 2;
    output.sequences = beams_[last].cpu();
    output.scores = scores_[last].view({-1, beam_}).cpu();
    return output;
  }

 private:
  void prefill() {
    auto encoded = model_.encode(encoder_, cache_);
    auto& cache = cache_;
    auto& padded = cache.encoder_output;
    int64_t offset = 0;
    for (size_t i = 0; i < cache.encoder_seq_lens.size(); ++i) {
      const int64_t length = cache.encoder_seq_lens[i];
      padded[i].narrow(0, 0, length).copy_(encoded.narrow(0, offset, length));
      offset += length;
    }
    auto logits = model_.decode(prompt_, cache_, last_prompt_);
    auto [scores, ids] = candidates(logits);
    beams_[0].select(2, 0).copy_(ids);
    scores_[0].copy_(scores.reshape({-1, 1}));
  }

  std::tuple<torch::Tensor, torch::Tensor> candidates(
      const torch::Tensor& logits) const {
    auto log_probs = torch::log_softmax(logits, -1, torch::kFloat32);
    return log_probs.topk(beam_, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
  }

  void decode() {
    auto& cache = cache_;
    for (int32_t round = 1; round < rounds_; ++round) {
      const int32_t dst = round % 2;
      const int32_t src = 1 - dst;
      cache.current_round_tensor.fill_(round);
      auto input = beams_[src].select(2, round - 1).contiguous().reshape({-1});
      auto logits = model_.decode(input, cache_);
      auto [scores, ids] = candidates(logits);
      kernel::npu::beam_search_rec(scores_[src],
                                   ids.to(torch::kInt32),
                                   scores,
                                   beams_[src],
                                   round,
                                   tokens_,
                                   parents_,
                                   scores_[dst],
                                   prefixes_,
                                   beams_[dst]);
      if (round + 1 < rounds_) {
        // The grouped beam kernel returns global rows; KV selection takes
        // indices relative to the request within its own cache page.
        const auto local = [&](const torch::Tensor& rows) {
          return (rows.view({-1, beam_}) - offsets_).reshape({-1});
        };
        kernel::npu::select_unshared_kv(
            local(parents_),
            cache.unshared_k_caches,
            cache.unshared_v_caches,
            cache.block_tables,
            local(prefixes_),
            round,
            beam_,
            static_cast<int64_t>(cache.unshared_k_caches.size()));
      }
    }
  }

  const OneRecModel& model_;
  c10_npu::NPUStream stream_;
  int32_t beam_;
  int32_t rounds_;
  bool graph_prefill_;
  OneRecAttentionCache cache_;
  torch::Tensor encoder_, prompt_, last_prompt_, offsets_;
  torch::Tensor beams_[2], scores_[2];
  torch::Tensor tokens_, parents_, prefixes_;
  // Destroy the captured executable before releasing any storage it binds.
  std::unique_ptr<c10_npu::NPUGraph> graph_;
};

OneRecGeneration::OneRecGeneration(const OneRecModel& model,
                                   const ModelContext& context,
                                   const OneRecConfig& options,
                                   bool enable_graph)
    : model_(model), context_(context), config_(options) {
  if (options.enable_onerec_multistream_core_split()) {
    limit_stream_cores(options.onerec_multistream_core_ratio());
  }
  if (enable_graph) {
    graph_limit_ =
        std::min(kMaxGraphsPerStream,
                 kMaxGraphsPerDevice / options.rec_worker_max_concurrency());
    graphs_.reserve(graph_limit_);
  }
}

OneRecGeneration::~OneRecGeneration() = default;

OneRecOutput OneRecGeneration::run(const OneRecInput& input) {
  torch::InferenceMode inference_guard;
  if (graph_limit_ > 0) {
    for (const auto& graph : graphs_) {
      if (graph->matches(input)) {
        return graph->run(input, true);
      }
    }
    if (graphs_.size() < graph_limit_ &&
        input.lengths.size() <=
            static_cast<size_t>(config_.onerec_graph_max_batch_size())) {
      std::lock_guard lock(npu::DeviceCaptureLock::get_instance().get_lock(
          context_.get_tensor_options().device().index()));
      auto graph = std::make_unique<Bucket>(model_, context_, input, config_);
      auto result = graph->run(input, true);
      graphs_.emplace_back(std::move(graph));
      return result;
    }
  }
  // Do not evict and recapture on every new length: destroyed graph pools can
  // retain address reservations even when plenty of physical memory is free.
  if (!eager_ || !eager_->matches(input)) {
    std::unique_lock<std::mutex> lock;
    if (graph_limit_ > 0) {
      lock = std::unique_lock<std::mutex>(
          npu::DeviceCaptureLock::get_instance().get_lock(
              context_.get_tensor_options().device().index()));
    }
    eager_ = std::make_unique<Bucket>(model_, context_, input, config_);
  }
  return eager_->run(input, false);
}

}  // namespace xllm
