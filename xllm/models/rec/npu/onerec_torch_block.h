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

#pragma once

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>

#include "core/framework/model/model_input_params.h"
#include "core/framework/model_context.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"
#include "core/kernels/ops_api.h"
#include "core/layers/common/rms_norm.h"

namespace xllm {

// PyTorch owns layer composition and temporary tensors; attention and grouped
// expert GEMMs use the same NPU kernels as the native REC runtime.
class OneRecTorchBlockImpl final : public torch::nn::Module {
 public:
  OneRecTorchBlockImpl(const ModelContext& context,
                       bool is_decoder,
                       int32_t layer_id)
      : options_(context.get_tensor_options()),
        is_decoder_(is_decoder),
        layer_id_(layer_id) {
    const auto& args = context.get_model_args();
    CHECK_EQ(context.get_parallel_args().world_size(), 1)
        << "OneRec PyTorch layers currently require a single device.";
    CHECK(args.use_absolute_position_embedding())
        << "OneRec PyTorch layers require absolute position embeddings.";
    hidden_size_ = args.hidden_size();
    heads_ = is_decoder ? args.decoder_n_heads() : args.n_heads();
    kv_heads_ = is_decoder ? args.decoder_n_kv_heads().value_or(
                                 args.n_kv_heads().value_or(heads_))
                           : args.n_kv_heads().value_or(heads_);
    head_dim_ = is_decoder ? args.decoder_head_dim() : args.head_dim();
    experts_ = args.n_routed_experts();
    topk_ = args.num_experts_per_tok();
    route_scale_ = args.moe_route_scale();
    CHECK(!is_decoder || args.use_moe());
    self_norm_ = register_module("self_norm", layer::RMSNorm(context));
    ffn_norm_ = register_module("ffn_norm", layer::RMSNorm(context));
    if (is_decoder_) {
      cross_norm_ = register_module("cross_norm", layer::RMSNorm(context));
    }
  }

  torch::Tensor forward(torch::Tensor hidden,
                        const ModelInputParams& params,
                        const torch::Tensor& encoder_output) {
    const auto* rec = params.onerec_params();
    const auto* xattn = params.onerec_xattention_params();
    const bool prefill =
        rec->rec_stage == OneRecModelInputParams::RecStage::PREFILL;
    auto normed = std::get<0>(self_norm_->forward(hidden));
    auto query = linear(normed, "layer.0.SelfAttention.q.weight");
    auto key = linear(normed, "layer.0.SelfAttention.k.weight");
    auto value = linear(normed, "layer.0.SelfAttention.v.weight");
    torch::Tensor attended;
    if (is_decoder_ && !prefill) {
      CHECK(xattn != nullptr);
      query = query.view({-1, heads_, head_dim_});
      key = key.view({-1, kv_heads_, head_dim_});
      value = value.view({-1, kv_heads_, head_dim_});
      kernel::npu::onerec_cache_unshared_kv(
          xattn->unshared_k_caches.at(layer_id_),
          xattn->unshared_v_caches.at(layer_id_),
          key,
          value,
          params.attention.device.block_tables,
          xattn->current_round_tensor);
      attended = kernel::npu::onerec_x_attention(
          query,
          xattn->shared_k_caches.at(layer_id_),
          xattn->shared_v_caches.at(layer_id_),
          xattn->unshared_k_caches.at(layer_id_),
          xattn->unshared_v_caches.at(layer_id_),
          params.attention.device.block_tables,
          params.attention.device.kv_seq_lens,
          xattn->current_round_tensor,
          1.0 / std::sqrt(static_cast<double>(head_dim_)));
    } else {
      if (is_decoder_) {
        CHECK(xattn != nullptr);
        xattn->shared_k_caches.at(layer_id_).copy_(
            key.view({-1, kv_heads_, head_dim_}));
        xattn->shared_v_caches.at(layer_id_).copy_(
            value.view({-1, kv_heads_, head_dim_}));
      }
      const std::vector<int32_t>& lengths =
          is_decoder_ ? params.attention.host.q_seq_lens
                      : rec->encoder_seq_lens;
      std::vector<torch::Tensor> outputs;
      outputs.reserve(lengths.size());
      int64_t offset = 0;
      for (int32_t length : lengths) {
        outputs.emplace_back(dense_attention(query.narrow(0, offset, length),
                                             key.narrow(0, offset, length),
                                             value.narrow(0, offset, length),
                                             is_decoder_));
        offset += length;
      }
      attended = torch::cat(outputs, 0);
    }
    hidden = hidden + linear(attended.reshape({-1, heads_ * head_dim_}),
                             "layer.0.SelfAttention.o.weight");
    torch::Tensor ffn_input;
    if (is_decoder_) {
      auto cross_input = std::get<0>(cross_norm_->forward(hidden));
      auto cross_query = linear(cross_input, "layer.1.EncDecAttention.q.weight")
                             .view({rec->bs, -1, heads_, head_dim_});
      auto key_cache = xattn->cross_k_caches.at(layer_id_);
      auto value_cache = xattn->cross_v_caches.at(layer_id_);
      if (prefill) {
        CHECK(encoder_output.defined());
        // Pad each request to whole cache pages. Every worker invocation owns
        // these caches, so concurrent requests never share mutable layer state.
        auto cross_key =
            linear(encoder_output, "layer.1.EncDecAttention.k.weight");
        auto cross_value =
            linear(encoder_output, "layer.1.EncDecAttention.v.weight");
        const int64_t padded_length =
            key_cache.size(0) * key_cache.size(1) / rec->bs;
        auto key_view =
            key_cache.view({rec->bs, padded_length, kv_heads_ * head_dim_});
        auto value_view =
            value_cache.view({rec->bs, padded_length, kv_heads_ * head_dim_});
        key_view.narrow(1, 0, cross_key.size(1)).copy_(cross_key);
        value_view.narrow(1, 0, cross_value.size(1)).copy_(cross_value);
      }
      auto cross_output = kernel::npu::onerec_cross_attention(
          cross_query,
          key_cache,
          value_cache,
          xattn->cross_block_tables,
          rec->encoder_seq_lens_tensor.to(torch::kInt64),
          1.0 / std::sqrt(static_cast<double>(head_dim_)));
      auto cross_projection =
          linear(cross_output.reshape({-1, heads_ * head_dim_}),
                 "layer.1.EncDecAttention.o.weight");
      // Match the reference decoder's fused AddRmsNorm: normalize the FP32
      // sum before rounding its residual output back to BF16.
      auto [normalized, residual] =
          ffn_norm_->forward(cross_projection, hidden);
      ffn_input = normalized;
      hidden = residual.value();
    } else {
      ffn_input = std::get<0>(ffn_norm_->forward(hidden));
    }
    if (is_decoder_) {
      auto shared_gate =
          linear(ffn_input, "layer.2.ffn.shared_experts.w1.weight");
      auto shared_up =
          linear(ffn_input, "layer.2.ffn.shared_experts.w3.weight");
      auto shared = linear(swiglu(torch::cat({shared_gate, shared_up}, -1)),
                           "layer.2.ffn.shared_experts.w2.weight");
      hidden = hidden + (routed_experts(ffn_input) + shared);
    } else {
      auto gate = linear(ffn_input, "layer.1.ffn.gate_proj.weight");
      auto up = linear(ffn_input, "layer.1.ffn.wi.weight");
      hidden = hidden + linear(swiglu(torch::cat({gate, up}, -1)),
                               "layer.1.ffn.wo.weight");
    }
    return hidden;
  }

  void load_state_dict(const StateDict& state_dict) {
    self_norm_->load_state_dict(
        state_dict.get_dict_with_prefix("layer.0.layer_norm."));
    ffn_norm_->load_state_dict(state_dict.get_dict_with_prefix(
        is_decoder_ ? "layer.2.layer_norm." : "layer.1.layer_norm."));
    if (is_decoder_) {
      cross_norm_->load_state_dict(
          state_dict.get_dict_with_prefix("layer.1.layer_norm."));
    }
    for (const auto& [name, tensor] : state_dict) {
      if (name.find("Attention.") == std::string::npos &&
          name.find(".ffn.") == std::string::npos) {
        continue;
      }
      auto weight = tensor.to(options_).contiguous();
      if (name == "layer.2.ffn.experts.weight1") {
        weight = weight.view({experts_, hidden_size_, -1});
      } else if (name == "layer.2.ffn.experts.weight2") {
        weight = weight.view({experts_, -1, hidden_size_});
      }
      weights_[name] = weight;
      std::string buffer_name = name;
      std::replace(buffer_name.begin(), buffer_name.end(), '.', '_');
      register_buffer(buffer_name, weight);
    }
  }

  void verify_loaded_weights(const std::string& prefix) const {
    self_norm_->verify_loaded_weights(prefix + "layer.0.layer_norm.");
    ffn_norm_->verify_loaded_weights(
        prefix + (is_decoder_ ? "layer.2.layer_norm." : "layer.1.layer_norm."));
    const std::vector<std::string> attention_weights = {"q", "k", "v", "o"};
    for (const auto& projection : attention_weights) {
      CHECK(weights_.count("layer.0.SelfAttention." + projection + ".weight"));
      if (is_decoder_) {
        CHECK(weights_.count("layer.1.EncDecAttention." + projection +
                             ".weight"));
      }
    }
    if (is_decoder_) {
      cross_norm_->verify_loaded_weights(prefix + "layer.1.layer_norm.");
      CHECK(weights_.count("layer.2.ffn.experts.weight1"));
      CHECK(weights_.count("layer.2.ffn.experts.weight2"));
      CHECK(weights_.count("layer.2.ffn.router.weight"));
      for (const auto& projection : {"w1", "w2", "w3"}) {
        CHECK(weights_.count(std::string("layer.2.ffn.shared_experts.") +
                             projection + ".weight"));
      }
    } else {
      for (const auto& projection : {"gate_proj", "wi", "wo"}) {
        CHECK(weights_.count(std::string("layer.1.ffn.") + projection +
                             ".weight"));
      }
    }
  }

 private:
  torch::Tensor linear(const torch::Tensor& input,
                       const std::string& name) const {
    return torch::matmul(input, weights_.at(name).transpose(-1, -2));
  }

  torch::Tensor dense_attention(const torch::Tensor& query,
                                const torch::Tensor& key,
                                const torch::Tensor& value,
                                bool causal) const {
    auto q = query.view({-1, heads_, head_dim_}).transpose(0, 1);
    auto k = key.view({-1, kv_heads_, head_dim_})
                 .repeat_interleave(heads_ / kv_heads_, 1)
                 .transpose(0, 1);
    auto v = value.view({-1, kv_heads_, head_dim_})
                 .repeat_interleave(heads_ / kv_heads_, 1)
                 .transpose(0, 1);
    auto scores = torch::matmul(q.to(torch::kFloat32),
                                k.to(torch::kFloat32).transpose(1, 2)) /
                  std::sqrt(static_cast<double>(head_dim_));
    if (causal) {
      auto mask = torch::ones({q.size(1), k.size(1)},
                              query.options().dtype(torch::kBool))
                      .triu(1);
      scores.masked_fill_(mask, -INFINITY);
    }
    auto probabilities = torch::softmax(scores, -1).to(query.scalar_type());
    return torch::matmul(probabilities, v).transpose(0, 1).contiguous();
  }

  torch::Tensor swiglu(const torch::Tensor& input) const {
    kernel::ActivationParams params{};
    params.input = input;
    params.act_mode = "silu";
    params.is_gated = true;
    kernel::active(params);
    return params.output;
  }

  torch::Tensor routed_experts(const torch::Tensor& input) const {
    auto logits = linear(input, "layer.2.ffn.router.weight");
    auto scores = torch::softmax(logits.to(torch::kFloat32), -1);
    auto [weights, indices] = torch::topk(
        scores, topk_, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
    weights = weights * route_scale_;
    kernel::MoeInitRoutingV2Params routing{};
    routing.x = input;
    routing.expert_idx = indices.to(torch::kInt32);
    routing.active_num = input.size(0) * topk_;
    routing.expert_num = experts_;
    routing.expert_tokens_num_type = 1;
    routing.expert_tokens_num_flag = true;
    routing.quant_mode = -1;
    const std::vector<int64_t> expert_range = {0, experts_};
    routing.active_expert_range = expert_range;
    auto [expanded, row_ids, groups, scales] =
        kernel::moe_init_routing_v2(routing);
    kernel::GroupGemmParams gemm{};
    gemm.a = expanded;
    gemm.b = weights_.at("layer.2.ffn.experts.weight1");
    gemm.group_list = groups.to(torch::kInt64);
    gemm.group_list_type = 1;
    auto gate_up = kernel::group_gemm(gemm);
    auto activated = swiglu(gate_up);
    gemm.a = activated;
    gemm.b = weights_.at("layer.2.ffn.experts.weight2");
    auto expert_output = kernel::group_gemm(gemm);
    kernel::MoeCombineResultParams combine{};
    combine.input = expert_output;
    combine.reduce_weight = weights;
    combine.gather_ids = row_ids.abs();
    return kernel::moe_combine_result(combine);
  }

  torch::TensorOptions options_;
  bool is_decoder_;
  int32_t layer_id_;
  int64_t hidden_size_ = 0;
  int64_t heads_ = 0;
  int64_t kv_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t experts_ = 0;
  int64_t topk_ = 0;
  double route_scale_ = 1.0;
  layer::RMSNorm self_norm_{nullptr};
  layer::RMSNorm cross_norm_{nullptr};
  layer::RMSNorm ffn_norm_{nullptr};
  std::unordered_map<std::string, torch::Tensor> weights_;
};
TORCH_MODULE(OneRecTorchBlock);

}  // namespace xllm
