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

#include <torch/types.h>

#include <vector>

namespace xllm {

// Owned by a single REC stream and batch bucket. Decoder graph replay must
// always reference the same cache storage as prefill and beam selection.
struct OneRecAttentionCache {
  std::vector<torch::Tensor> shared_k_caches;
  std::vector<torch::Tensor> shared_v_caches;
  std::vector<torch::Tensor> unshared_k_caches;
  std::vector<torch::Tensor> unshared_v_caches;
  std::vector<torch::Tensor> cross_k_caches;
  std::vector<torch::Tensor> cross_v_caches;
  torch::Tensor encoder_output;
  torch::Tensor cross_block_tables;
  torch::Tensor block_tables;
  torch::Tensor shared_lengths;
  torch::Tensor current_round_tensor;
  torch::Tensor encoder_lengths;
  std::vector<int32_t> encoder_seq_lens;
  std::vector<int32_t> prompt_seq_lens;
};

}  // namespace xllm
