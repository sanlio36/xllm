/* Copyright 2025-2026 The xLLM Authors.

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

#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <utility>

#include "core/layers/common/rms_norm.h"
#include "core/layers/common/word_embedding.h"
#include "models/rec/npu/onerec_torch_block.h"

namespace xllm {

inline torch::Tensor pad_encoder_output(const torch::Tensor& encoder_output,
                                        const ModelInputParams& input_params) {
  const auto* onerec_params = input_params.onerec_params();
  CHECK(onerec_params != nullptr) << "OneRec requires onerec_params().";

  const int64_t bs = onerec_params->bs;
  const int64_t hidden_size = encoder_output.size(1);
  const auto& seq_lens = onerec_params->encoder_seq_lens;
  const int64_t max_seq_len = onerec_params->encoder_max_seq_len;

  CHECK_EQ(static_cast<int64_t>(seq_lens.size()), bs)
      << "encoder_seq_lens size mismatch.";

  std::vector<torch::Tensor> seq_list;
  seq_list.reserve(static_cast<size_t>(bs));

  int64_t token_offset = 0;
  for (int64_t i = 0; i < bs; ++i) {
    const int64_t seq_len = seq_lens[i];
    seq_list.emplace_back(encoder_output.narrow(0, token_offset, seq_len));
    token_offset += seq_len;
  }

  auto padded_output = torch::nn::utils::rnn::pad_sequence(
      seq_list, /*batch_first=*/true, /*padding_value=*/0.0);

  if (padded_output.size(1) < max_seq_len) {
    auto extra_padding =
        torch::zeros({bs, max_seq_len - padded_output.size(1), hidden_size},
                     encoder_output.options());
    padded_output = torch::cat({padded_output, extra_padding}, /*dim=*/1);
  }

  return padded_output;
}

class OneRecStackImpl final : public torch::nn::Module {
 public:
  OneRecStackImpl(const ModelContext& context,
                  bool is_decoder,
                  layer::WordEmbedding embed_tokens)
      : is_decoder_(is_decoder), embed_tokens_(std::move(embed_tokens)) {
    const auto& args = context.get_model_args();
    norm_ = register_module("final_layer_norm", layer::RMSNorm(context));
    blocks_ = register_module("block", torch::nn::ModuleList());
    const int64_t num_layers =
        is_decoder ? args.n_layers() : args.n_encoder_layers();
    layers_.reserve(num_layers);
    for (int32_t i = 0; i < num_layers; ++i) {
      auto block = OneRecTorchBlock(context, is_decoder, i);
      layers_.emplace_back(block);
      blocks_->push_back(block);
    }
  }

  torch::Tensor forward(const torch::Tensor& tokens,
                        const torch::Tensor& /*positions*/,
                        std::vector<KVCache>& /*kv_caches*/,
                        const ModelInputParams& input_params,
                        const torch::Tensor& encoder_output = torch::Tensor()) {
    const auto* onerec_params = input_params.onerec_params();
    CHECK(onerec_params != nullptr);
    torch::Tensor h;
    if (onerec_params->is_hybrid_mode && !is_decoder_) {
      h = tokens;
    } else if (onerec_params->decoder_context_embedding.defined()) {
      if (tokens.numel() == 0) {
        h = onerec_params->decoder_context_embedding.reshape(
            {-1, onerec_params->decoder_context_embedding.size(-1)});
      } else {
        h = embed_tokens_(tokens);

        auto context_emb = onerec_params->decoder_context_embedding.clone();
        const int64_t hidden_size = context_emb.size(3);
        const int64_t bs = onerec_params->bs;
        const int64_t group_width = onerec_params->group_width;
        const int64_t context_total_tokens = context_emb.size(2);
        const int64_t token_total_tokens = h.size(0);

        const int64_t bs_group = bs * group_width;
        const int64_t seq_len1 =
            token_total_tokens / std::max<int64_t>(1, bs_group);
        const int64_t seq_len2 = context_total_tokens - seq_len1;

        auto token_embedding_reshaped =
            h.view({bs, group_width, seq_len1, hidden_size});
        context_emb.narrow(2, seq_len2, seq_len1)
            .copy_(token_embedding_reshaped);
        h = context_emb.view({-1, hidden_size});
      }
      if (!h.is_contiguous()) {
        h = h.contiguous();
      }
      if (h.device().type() == torch::DeviceType::PrivateUse1 &&
          at_npu::native::get_npu_format(h) != ACL_FORMAT_ND) {
        h = at_npu::native::npu_format_cast(h, ACL_FORMAT_ND).contiguous();
      }
    } else {
      h = embed_tokens_(tokens);
    }

    torch::Tensor npu_encoder_output = encoder_output;
    if (npu_encoder_output.defined() &&
        npu_encoder_output.device().type() != h.device().type()) {
      npu_encoder_output = npu_encoder_output.to(h.device());
    }

    for (size_t i = 0; i < layers_.size(); ++i) {
      if (!input_params.synchronize_layer(i)) {
        return torch::Tensor();
      }
      h = layers_[i]->forward(h, input_params, npu_encoder_output);
      if (input_params.parallel.layer_synchronizer != nullptr &&
          !input_params.parallel.layer_synchronizer->synchronize_layer(i)) {
        return torch::Tensor();
      }
    }
    return std::get<0>(norm_->forward(h));
  }

  void load_state_dict(const StateDict& state_dict) {
    auto embed_dict = state_dict.get_dict_with_prefix("embed_tokens.");
    if (embed_dict.size() > 0) {
      embed_tokens_->load_state_dict(embed_dict);
    }
    for (size_t i = 0; i < layers_.size(); ++i) {
      layers_[i]->load_state_dict(
          state_dict.get_dict_with_prefix("block." + std::to_string(i) + "."));
    }
    norm_->load_state_dict(
        state_dict.get_dict_with_prefix("final_layer_norm."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    for (size_t i = 0; i < layers_.size(); ++i) {
      layers_[i]->verify_loaded_weights(prefix + "block." + std::to_string(i) +
                                        ".");
    }
    norm_->verify_loaded_weights(prefix + "final_layer_norm.");
  }

  void merge_loaded_weights() {}

  void set_word_embedding(layer::WordEmbedding embedding) {
    embed_tokens_ = std::move(embedding);
  }
  layer::WordEmbedding get_word_embedding() { return embed_tokens_; }

 private:
  bool is_decoder_;
  layer::WordEmbedding embed_tokens_{nullptr};
  layer::RMSNorm norm_{nullptr};
  torch::nn::ModuleList blocks_{nullptr};
  std::vector<OneRecTorchBlock> layers_;
};
TORCH_MODULE(OneRecStack);

}  // namespace xllm
