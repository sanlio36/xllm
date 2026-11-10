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

#include <array>
#include <memory>
#include <vector>

#include "core/framework/model/causal_lm.h"
#include "core/runtime/base_executor_impl.h"

namespace xllm::npu {

// REC prefill can have empty token IDs and an embedding input. Keep its graph
// separate from the generic decoder executor's token-count buckets.
class OneRecAclGraphExecutor final : public BaseExecutorImpl {
 public:
  OneRecAclGraphExecutor(CausalLM* model,
                         const ModelArgs& args,
                         const torch::Device& device,
                         const runtime::Options& options);
  ~OneRecAclGraphExecutor() override;

  ModelOutput run(const torch::Tensor& tokens,
                  const torch::Tensor& positions,
                  std::vector<KVCache>& kv_caches,
                  const ModelInputParams& params) override;

 private:
  class Graph;
  CausalLM* model_;  // Owned by the enclosing REC pipeline.
  torch::Tensor encoder_output_;
  // One prefill/decode pair per request batch size, captured on demand.
  std::vector<std::array<std::unique_ptr<Graph>, 2>> graphs_;
};

}  // namespace xllm::npu
