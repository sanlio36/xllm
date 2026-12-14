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

namespace xllm::kernel::npu {

void onerec_cache_unshared_kv(const torch::Tensor& key_cache,
                              const torch::Tensor& value_cache,
                              const torch::Tensor& key,
                              const torch::Tensor& value,
                              const torch::Tensor& block_table,
                              const torch::Tensor& decode_step);

torch::Tensor onerec_x_attention(const torch::Tensor& query,
                                 const torch::Tensor& shared_key,
                                 const torch::Tensor& shared_value,
                                 const torch::Tensor& unshared_key,
                                 const torch::Tensor& unshared_value,
                                 const torch::Tensor& block_table,
                                 const torch::Tensor& shared_lengths,
                                 const torch::Tensor& decode_step,
                                 double scale);

torch::Tensor onerec_cross_attention(const torch::Tensor& query,
                                     const torch::Tensor& key,
                                     const torch::Tensor& value,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     double scale);

void beam_search_rec(const torch::Tensor& logprobs,
                     const torch::Tensor& top_tokens,
                     const torch::Tensor& top_logprobs,
                     torch::Tensor& sequence_group,
                     int64_t current_step,
                     torch::Tensor& out_token_ids,
                     torch::Tensor& out_token_index,
                     torch::Tensor& out_log_probs,
                     torch::Tensor& out_beam_count_prefix_sums,
                     torch::Tensor& out_sequence);

void select_unshared_kv(const torch::Tensor& beam_index,
                        const std::vector<torch::Tensor>& x_key_block,
                        const std::vector<torch::Tensor>& x_value_block,
                        const torch::Tensor& block_table,
                        const torch::Tensor& group_offset,
                        int64_t decode_step,
                        int64_t beam_size,
                        int64_t layer_num);

}  // namespace xllm::kernel::npu
