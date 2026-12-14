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
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>

#include "core/framework/model_context/model_context.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/kernels/npu/xllm_ops/onerec.h"
#include "core/kernels/ops_api.h"
#include "core/layers/common/rms_norm.h"
#include "models/rec/onerec_attention_cache.h"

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
    CHECK_GT(heads_, 0);
    CHECK_GT(head_dim_, 0);
    CHECK_GT(kv_heads_, 0);
    CHECK_EQ(heads_ % kv_heads_, 0);
    experts_ = args.n_routed_experts();
    expert_size_ = args.moe_intermediate_size();
    topk_ = args.num_experts_per_tok();
    route_scale_ = args.moe_route_scale();
    CHECK_GT(topk_, 0);
    CHECK_LE(topk_, experts_);
    CHECK_GT(expert_size_, 0);
    CHECK_EQ(args.moe_score_func(), "softmax");
    const std::string& quantize_type = context.get_quant_args().quantize_type();
    CHECK(quantize_type.empty() || quantize_type == "w8a8_dynamic")
        << "OneRec LibTorch supports BF16/FP16 or W8A8 dynamic weights.";
    quantized_experts_ = is_decoder_ && quantize_type == "w8a8_dynamic";
    CHECK(!is_decoder || args.use_moe());
    self_norm_ = register_module("self_norm", layer::RMSNorm(context));
    ffn_norm_ = register_module("ffn_norm", layer::RMSNorm(context));
    if (is_decoder_) {
      cross_norm_ = register_module("cross_norm", layer::RMSNorm(context));
    }
  }

  torch::Tensor forward(torch::Tensor hidden,
                        const OneRecAttentionCache& cache,
                        bool prefill) {
    const int64_t batch = cache.encoder_seq_lens.size();
    auto normed = std::get<0>(self_norm_->forward(hidden));
    auto query = linear(normed, "layer.0.SelfAttention.q.weight");
    auto key = linear(normed, "layer.0.SelfAttention.k.weight");
    auto value = linear(normed, "layer.0.SelfAttention.v.weight");
    torch::Tensor attended;
    if (is_decoder_ && !prefill) {
      query = query.view({-1, heads_, head_dim_});
      key = key.view({-1, kv_heads_, head_dim_});
      value = value.view({-1, kv_heads_, head_dim_});
      kernel::npu::onerec_cache_unshared_kv(
          cache.unshared_k_caches.at(layer_id_),
          cache.unshared_v_caches.at(layer_id_),
          key,
          value,
          cache.block_tables,
          cache.current_round_tensor);
      attended = kernel::npu::onerec_x_attention(
          query,
          cache.shared_k_caches.at(layer_id_),
          cache.shared_v_caches.at(layer_id_),
          cache.unshared_k_caches.at(layer_id_),
          cache.unshared_v_caches.at(layer_id_),
          cache.block_tables,
          cache.shared_lengths,
          cache.current_round_tensor,
          1.0 / std::sqrt(static_cast<double>(head_dim_)));
    } else {
      if (is_decoder_) {
        cache.shared_k_caches.at(layer_id_).copy_(
            key.view({-1, kv_heads_, head_dim_}));
        cache.shared_v_caches.at(layer_id_).copy_(
            value.view({-1, kv_heads_, head_dim_}));
      }
      const std::vector<int32_t>& lengths =
          is_decoder_ ? cache.prompt_seq_lens : cache.encoder_seq_lens;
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
      attended = outputs.size() == 1 ? outputs.front() : torch::cat(outputs, 0);
    }
    hidden = hidden + linear(attended.reshape({-1, heads_ * head_dim_}),
                             "layer.0.SelfAttention.o.weight");
    torch::Tensor ffn_input;
    if (is_decoder_) {
      auto cross_input = std::get<0>(cross_norm_->forward(hidden));
      auto cross_query = linear(cross_input, "layer.1.EncDecAttention.q.weight")
                             .view({batch, -1, heads_, head_dim_});
      auto key_cache = cache.cross_k_caches.at(layer_id_);
      auto value_cache = cache.cross_v_caches.at(layer_id_);
      if (prefill) {
        CHECK(cache.encoder_output.defined());
        // Pad each request to whole cache pages. Every worker invocation owns
        // these caches, so concurrent requests never share mutable layer state.
        auto cross_key =
            linear(cache.encoder_output, "layer.1.EncDecAttention.k.weight");
        auto cross_value =
            linear(cache.encoder_output, "layer.1.EncDecAttention.v.weight");
        const int64_t padded_length =
            key_cache.size(0) * key_cache.size(1) / batch;
        auto key_view =
            key_cache.view({batch, padded_length, kv_heads_ * head_dim_});
        auto value_view =
            value_cache.view({batch, padded_length, kv_heads_ * head_dim_});
        key_view.narrow(1, 0, cross_key.size(1)).copy_(cross_key);
        value_view.narrow(1, 0, cross_value.size(1)).copy_(cross_value);
      }
      auto cross_output = kernel::npu::onerec_cross_attention(
          cross_query,
          key_cache,
          value_cache,
          cache.cross_block_tables,
          cache.encoder_lengths,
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
      auto gate_up = torch::cat({shared_gate, shared_up}, -1);
      torch::Tensor shared;
      if (quantized_experts_) {
        // Match fused SwigluQuant: quantize the activation before rounding
        // it back to BF16, then use its per-token scale in the down projection.
        auto [quantized, scale] = quantize_swiglu(gate_up);
        shared = quantized_linear(quantized,
                                  scale,
                                  "layer.2.ffn.shared_experts.w2.weight",
                                  ffn_input.scalar_type());
      } else {
        shared =
            linear(swiglu(gate_up), "layer.2.ffn.shared_experts.w2.weight");
      }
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
      const bool is_scale =
          name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0;
      CHECK(tensor.is_floating_point() ||
            (quantized_experts_ && tensor.scalar_type() == torch::kInt8))
          << "Unsupported OneRec weight dtype for " << name;
      torch::ScalarType dtype = options_.dtype().toScalarType();
      if (is_scale) {
        dtype = torch::kFloat32;
      } else if (tensor.scalar_type() == torch::kInt8) {
        dtype = torch::kInt8;
      }
      auto weight = tensor.to(dtype).contiguous();
      if (name == "layer.2.ffn.experts.weight1") {
        // The checkpoint's [H, E * 2I] outer shape has expert-major storage.
        CHECK_EQ(weight.numel(), experts_ * hidden_size_ * 2 * expert_size_);
        weight = weight.view({experts_, hidden_size_, -1});
      } else if (name == "layer.2.ffn.experts.weight2") {
        CHECK_EQ(weight.numel(), experts_ * expert_size_ * hidden_size_);
        weight = weight.view({experts_, -1, hidden_size_});
      } else if (name == "layer.2.ffn.experts.weight1.scale") {
        weight = expert_scale(weight, /*gate_up=*/true);
      } else if (name == "layer.2.ffn.experts.weight2.scale") {
        weight = expert_scale(weight, /*gate_up=*/false);
      }
      // Transfer the expert-shaped tensor so NPU storage descriptors contain
      // [E, K, N]. Viewing an already transferred 2-D checkpoint tensor keeps
      // its old storage shape, which produces the wrong NZ layout for GMM.
      weight = weight.to(options_.dtype(weight.scalar_type())).contiguous();
      if (weight.scalar_type() == torch::kInt8 && weight.dim() == 3 &&
          weight.device().type() == torch::DeviceType::PrivateUse1) {
        // A3's W8A8 grouped matmul consumes [E, K, N] weights in NZ format.
        weight = at_npu::native::npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ);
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
      const std::vector<std::string> expert_weights = {
          "layer.2.ffn.experts.weight1",
          "layer.2.ffn.experts.weight2",
          "layer.2.ffn.shared_experts.w1.weight",
          "layer.2.ffn.shared_experts.w2.weight",
          "layer.2.ffn.shared_experts.w3.weight"};
      for (const auto& name : expert_weights) {
        const auto& weight = weights_.at(name);
        CHECK_EQ(weight.scalar_type() == torch::kInt8, quantized_experts_)
            << prefix << name << " disagrees with quantize=w8a8_dynamic.";
        if (!quantized_experts_) {
          continue;
        }
        const auto scale = weights_.find(name + ".scale");
        CHECK(scale != weights_.end())
            << "Missing " << prefix << name << ".scale";
        const int64_t channels =
            weight.dim() == 3 ? experts_ * weight.size(-1) : weight.size(0);
        CHECK_EQ(scale->second.numel(), channels)
            << "Invalid scale shape for " << prefix << name;
      }
    } else {
      for (const auto& projection : {"gate_proj", "wi", "wo"}) {
        CHECK(weights_.count(std::string("layer.1.ffn.") + projection +
                             ".weight"));
      }
    }
  }

 private:
  torch::Tensor expert_scale(const torch::Tensor& scale, bool gate_up) const {
    const int64_t channels = gate_up ? 2 * expert_size_ : hidden_size_;
    torch::Tensor normalized;
    if (scale.numel() == channels) {
      normalized = scale.reshape({1, channels}).expand({experts_, channels});
    } else if (gate_up && (scale.numel() == expert_size_ ||
                           scale.numel() == experts_ * expert_size_)) {
      normalized = scale.reshape({-1, 1, expert_size_})
                       .expand({experts_, 2, expert_size_})
                       .reshape({experts_, channels});
    } else {
      CHECK(scale.numel() == channels || scale.numel() == experts_ * channels)
          << "Invalid OneRec expert scale shape: " << scale.sizes();
      normalized = scale.reshape({-1, channels}).expand({experts_, channels});
    }
    // The gate/up scales are FP32; GroupedMatmul's down scales are
    // BF16 for BF16 output, and FP32 for FP16 output.
    const torch::ScalarType dtype =
        !gate_up && options_.dtype().toScalarType() == torch::kBFloat16
            ? torch::kBFloat16
            : torch::kFloat32;
    return normalized.to(dtype).contiguous();
  }

  torch::Tensor quantized_linear(const torch::Tensor& input,
                                 const torch::Tensor& scale,
                                 const std::string& name,
                                 torch::ScalarType output_dtype) const {
    return at_npu::native::custom_ops::npu_quant_matmul(
        input,
        weights_.at(name).transpose(0, 1),
        weights_.at(name + ".scale").reshape({-1}),
        /*offset=*/std::nullopt,
        scale.reshape({-1}),
        /*bias=*/std::nullopt,
        static_cast<int64_t>(output_dtype));
  }

  static std::tuple<torch::Tensor, torch::Tensor> quantize_swiglu(
      const torch::Tensor& input,
      const std::optional<torch::Tensor>& weight_scale = std::nullopt,
      const std::optional<torch::Tensor>& activation_scale = std::nullopt,
      const std::optional<torch::Tensor>& groups = std::nullopt) {
    return at_npu::native::custom_ops::npu_dequant_swiglu_quant(
        input,
        weight_scale,
        activation_scale,
        /*bias=*/std::nullopt,
        /*quant_scale=*/std::nullopt,
        /*quant_offset=*/std::nullopt,
        groups,
        /*activate_left=*/true,
        /*quant_mode=*/1);
  }

  torch::Tensor linear(const torch::Tensor& input,
                       const std::string& name) const {
    if (weights_.at(name).scalar_type() == torch::kInt8) {
      auto [quantized, scale] = at_npu::native::custom_ops::npu_dynamic_quant(
          input.reshape({-1, input.size(-1)}));
      auto output =
          quantized_linear(quantized, scale, name, input.scalar_type());
      auto shape = input.sizes().vec();
      shape.back() = weights_.at(name).size(0);
      return output.reshape(shape);
    }
    return torch::matmul(input, weights_.at(name).transpose(-1, -2));
  }

  torch::Tensor dense_attention(const torch::Tensor& query,
                                const torch::Tensor& key,
                                const torch::Tensor& value,
                                bool causal) const {
    const int64_t query_length = query.size(0);
    const int64_t key_length = key.size(0);
    const int64_t group_size = heads_ / kv_heads_;
    // Pack query groups into M so batched GEMM reuses each KV head directly.
    // expand followed by flattening heads can silently materialize K/V too.
    auto q = query.view({query_length, kv_heads_, group_size, head_dim_})
                 .permute({1, 2, 0, 3})
                 .reshape({kv_heads_, group_size * query_length, head_dim_});
    auto k = key.view({key_length, kv_heads_, head_dim_}).transpose(0, 1);
    auto v = value.view({key_length, kv_heads_, head_dim_}).transpose(0, 1);
    // Keep the FP32 QK path: BF16 output GEMM would round before softmax and
    // changes the reference model's numerical contract.
    auto scores = torch::matmul(q.to(torch::kFloat32),
                                k.to(torch::kFloat32).transpose(1, 2)) /
                  std::sqrt(static_cast<double>(head_dim_));
    scores = scores.view({heads_, query_length, key_length});
    if (causal) {
      auto mask = torch::ones({query_length, key_length},
                              query.options().dtype(torch::kBool))
                      .triu(1);
      scores.masked_fill_(mask, -INFINITY);
    }
    auto probabilities =
        torch::softmax(scores, -1)
            .to(query.scalar_type())
            .view({kv_heads_, group_size * query_length, key_length});
    return torch::matmul(probabilities, v)
        .view({kv_heads_, group_size, query_length, head_dim_})
        .permute({2, 0, 1, 3})
        .reshape({query_length, heads_, head_dim_});
  }

  torch::Tensor swiglu(const torch::Tensor& input) const {
    kernel::ActivationParams params{};
    params.input = input;
    params.act_mode = "silu";
    params.is_gated = true;
    kernel::active(params);
    return params.output;
  }

  static constexpr int32_t kPerExpertCounts = 1;
  static constexpr int32_t kDynamicQuant = 1;
  static constexpr int32_t kNoQuant = -1;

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
    routing.expert_tokens_num_type = kPerExpertCounts;
    routing.expert_tokens_num_flag = true;
    routing.quant_mode = quantized_experts_ ? kDynamicQuant : kNoQuant;
    const std::vector<int64_t> expert_range = {0, experts_};
    routing.active_expert_range = expert_range;
    auto [expanded, row_ids, groups, scales] =
        kernel::moe_init_routing_v2(routing);
    kernel::GroupGemmParams gemm{};
    gemm.a = expanded;
    gemm.b = weights_.at("layer.2.ffn.experts.weight1");
    gemm.group_list = groups.to(torch::kInt64);
    gemm.group_list_type = kPerExpertCounts;
    if (quantized_experts_) {
      gemm.output_dtype = torch::kInt32;
    }
    auto gate_up = kernel::group_gemm(gemm);
    std::vector<torch::Tensor> down_scales;
    std::vector<torch::Tensor> token_scales;
    if (quantized_experts_) {
      auto [quantized, scale] =
          quantize_swiglu(gate_up,
                          weights_.at("layer.2.ffn.experts.weight1.scale"),
                          scales,
                          gemm.group_list);
      gemm.a = quantized;
      down_scales = {weights_.at("layer.2.ffn.experts.weight2.scale")};
      token_scales = {scale};
      gemm.scale_list = torch::TensorList(down_scales);
      gemm.per_token_scale_list = torch::TensorList(token_scales);
      gemm.output_dtype = input.scalar_type();
    } else {
      gemm.a = swiglu(gate_up);
    }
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
  int64_t expert_size_ = 0;
  int64_t topk_ = 0;
  double route_scale_ = 1.0;
  bool quantized_experts_ = false;
  layer::RMSNorm self_norm_{nullptr};
  layer::RMSNorm cross_norm_{nullptr};
  layer::RMSNorm ffn_norm_{nullptr};
  std::unordered_map<std::string, torch::Tensor> weights_;
};
TORCH_MODULE(OneRecTorchBlock);

}  // namespace xllm
