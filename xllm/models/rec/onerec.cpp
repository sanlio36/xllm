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

#include "models/rec/onerec.h"

#include <cmath>
#include <string>
#include <vector>

#include "core/framework/model_loader/model_loader.h"
#include "models/model_registry.h"
#include "models/rec/onerec_torch_block.h"

namespace xllm {

class OneRecStackImpl final : public torch::nn::Module {
 public:
  OneRecStackImpl(const ModelContext& context, bool decoder) {
    const auto& args = context.get_model_args();
    const int32_t count = decoder ? args.n_layers() : args.n_encoder_layers();
    CHECK_GT(count, 0);
    layers_.reserve(count);
    for (int32_t i = 0; i < count; ++i) {
      layers_.emplace_back(register_module(
          "block_" + std::to_string(i), OneRecTorchBlock(context, decoder, i)));
    }
    norm_ = register_module("final_layer_norm", layer::RMSNorm(context));
  }

  torch::Tensor forward(torch::Tensor hidden,
                        const OneRecAttentionCache& cache,
                        bool prefill) {
    for (auto& layer : layers_) {
      hidden = layer->forward(hidden, cache, prefill);
    }
    return std::get<0>(norm_->forward(hidden));
  }

  void load_state_dict(const StateDict& dict) {
    for (size_t i = 0; i < layers_.size(); ++i) {
      layers_[i]->load_state_dict(
          dict.get_dict_with_prefix("block." + std::to_string(i) + "."));
    }
    norm_->load_state_dict(dict.get_dict_with_prefix("final_layer_norm."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    for (size_t i = 0; i < layers_.size(); ++i) {
      layers_[i]->verify_loaded_weights(prefix + "block." + std::to_string(i) +
                                        ".");
    }
    norm_->verify_loaded_weights(prefix + "final_layer_norm.");
  }

 private:
  layer::RMSNorm norm_{nullptr};
  std::vector<OneRecTorchBlock> layers_;
};

OneRecModel::OneRecModel(const ModelContext& context, ModelLoader& loader)
    : encoder_(std::make_unique<OneRecStackImpl>(context, /*decoder=*/false)),
      decoder_(std::make_unique<OneRecStackImpl>(context, /*decoder=*/true)) {
  const auto& args = context.get_model_args();
  const auto& options = context.get_tensor_options();
  auto load_weight = [&](const torch::Tensor& weight) {
    CHECK_EQ(weight.dim(), 2);
    CHECK_EQ(weight.size(0), args.vocab_size());
    CHECK_EQ(weight.size(1), args.hidden_size());
    return weight.to(options).contiguous();
  };
  for (const auto& shard : loader.get_state_dicts()) {
    auto dict = shard->get_dict_with_prefix(
        std::vector<std::string>{"module.module3.t5_model.", "model.", ""});
    encoder_->load_state_dict(dict.get_dict_with_prefix("encoder."));
    decoder_->load_state_dict(dict.get_dict_with_prefix("decoder."));
    if (dict.has("shared.weight")) {
      shared_ = load_weight(dict.get_tensor("shared.weight"));
    }
    if (!args.tie_word_embeddings()) {
      const auto& source = dict.has("lm_head.weight") ? dict : *shard;
      if (source.has("lm_head.weight")) {
        lm_head_ = load_weight(source.get_tensor("lm_head.weight"));
      }
    }
  }
  encoder_->verify_loaded_weights("encoder.");
  decoder_->verify_loaded_weights("decoder.");
  CHECK(shared_.defined()) << "Missing OneRec shared.weight";
  if (args.tie_word_embeddings()) {
    scale_ = 1.0f / std::sqrt(static_cast<float>(args.hidden_size()));
    lm_head_ = shared_;
  }
  CHECK(lm_head_.defined()) << "Missing OneRec lm_head.weight";
}
OneRecModel::~OneRecModel() = default;

torch::Tensor OneRecModel::embed(const torch::Tensor& tokens) const {
  return tokens.is_floating_point() ? tokens
                                    : torch::embedding(shared_, tokens);
}

torch::Tensor OneRecModel::encode(const torch::Tensor& tokens,
                                  const OneRecAttentionCache& cache) const {
  return encoder_->forward(embed(tokens), cache, /*prefill=*/true);
}

torch::Tensor OneRecModel::decode(const torch::Tensor& tokens,
                                  const OneRecAttentionCache& cache,
                                  const torch::Tensor& last_prompt) const {
  auto hidden = decoder_->forward(
      embed(tokens), cache, /*prefill=*/last_prompt.defined());
  if (last_prompt.defined()) {
    hidden = hidden.index_select(0, last_prompt);
  }
  if (scale_ != 1.0f) {
    hidden = hidden * scale_;
  }
  return torch::matmul(hidden, lm_head_.transpose(0, 1));
}

REGISTER_MODEL_BACKEND(onerec, "rec");
REGISTER_MODEL_ARGS(onerec, [&] {
  LOAD_ARG_OR(model_type, "model_type", "onerec");
  LOAD_ARG_OR(dtype, "torch_dtype", "bfloat16");

  LOAD_ARG_OR(hidden_size, "d_model", 128);
  LOAD_ARG_OR(intermediate_size, "d_ff", 256);

  LOAD_ARG_OR(n_layers, "num_decoder_layers", 4);
  LOAD_ARG_OR(n_encoder_layers, "num_layers", 12);

  LOAD_ARG_OR(n_heads, "num_heads", 4);
  LOAD_ARG_OR(head_dim, "d_kv", 32);
  LOAD_ARG_OR_FUNC(
      decoder_n_heads, "decoder_num_heads", [&] { return args->n_heads(); });
  LOAD_ARG_OR_FUNC(
      decoder_head_dim, "decoder_d_kv", [&] { return args->head_dim(); });

  LOAD_ARG(n_kv_heads, "num_key_value_heads");
  LOAD_ARG(decoder_n_kv_heads, "decoder_num_key_value_heads");

  LOAD_ARG_OR(vocab_size, "vocab_size", 8200);
  LOAD_ARG_OR(rms_norm_eps, "layer_norm_epsilon", 1e-6);
  LOAD_ARG_OR(max_position_embeddings, "max_length", 500);
  LOAD_ARG_OR(use_absolute_position_embedding,
              "use_absolute_position_embedding",
              false);
  LOAD_ARG_OR(tie_word_embeddings, "tie_word_embeddings", true);

  LOAD_ARG_OR(use_moe, "use_moe", false);
  LOAD_ARG_OR(moe_score_func, "moe_score_func", "softmax");
  LOAD_ARG_OR(moe_route_scale, "moe_route_scale", 1.0f);
  LOAD_ARG_OR(n_routed_experts, "moe_num_experts", 8);
  LOAD_ARG_OR(moe_use_shared_experts, "moe_use_shared_experts", false);
  LOAD_ARG_OR(n_shared_experts, "moe_num_shared_experts", 0);
  LOAD_ARG_OR(num_experts_per_tok, "moe_topk", 2);
  LOAD_ARG_OR(moe_intermediate_size, "moe_inter_dim", 1024);

  LOAD_ARG_OR(
      relative_attention_num_buckets, "relative_attention_num_buckets", 32);
  LOAD_ARG_OR(
      relative_attention_max_distance, "relative_attention_max_distance", 128);
  LOAD_ARG_OR(bos_token_id, "bos_token_id", 0);
  LOAD_ARG_OR(eos_token_id, "eos_token_id", 128001);
  SET_ARG(stop_token_ids, std::unordered_set<int32_t>({args->eos_token_id()}));
});

}  // namespace xllm
