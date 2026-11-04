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

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {

void onerec_cache_unshared_kv(const torch::Tensor& key_cache,
                              const torch::Tensor& value_cache,
                              const torch::Tensor& key,
                              const torch::Tensor& value,
                              const torch::Tensor& block_table,
                              const torch::Tensor& decode_step) {
  EXEC_NPU_CMD(aclnnCacheUnsharedKv,
               key_cache,
               value_cache,
               key,
               value,
               block_table,
               decode_step,
               key_cache,
               value_cache);
}

torch::Tensor onerec_x_attention(const torch::Tensor& query,
                                 const torch::Tensor& shared_key,
                                 const torch::Tensor& shared_value,
                                 const torch::Tensor& unshared_key,
                                 const torch::Tensor& unshared_value,
                                 const torch::Tensor& block_table,
                                 const torch::Tensor& shared_lengths,
                                 const torch::Tensor& decode_step,
                                 double scale) {
  auto output = torch::empty_like(query);
  const std::optional<torch::Tensor> shared_block_table = std::nullopt;
  EXEC_NPU_CMD(aclnnXAttention,
               query,
               shared_key,
               shared_value,
               unshared_key,
               unshared_value,
               block_table,
               shared_lengths,
               decode_step,
               shared_block_table,
               scale,
               output);
  return output;
}

torch::Tensor onerec_cross_attention(const torch::Tensor& query,
                                     const torch::Tensor& key,
                                     const torch::Tensor& value,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     double scale) {
  auto output = torch::empty_like(query);
  EXEC_NPU_CMD(aclnnCrossAttention,
               query,
               key,
               value,
               block_table,
               lengths,
               scale,
               output);
  return output;
}

}  // namespace xllm::kernel::npu
