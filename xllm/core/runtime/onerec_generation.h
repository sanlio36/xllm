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

#include <memory>
#include <vector>

namespace xllm {
class OneRecModel;
class ModelContext;
class OneRecConfig;

struct OneRecInput {
  torch::Tensor encoder;
  torch::Tensor prompt;
  std::vector<int32_t> lengths;
  int32_t prompt_length = 1;
};

struct OneRecOutput {
  torch::Tensor sequences;
  torch::Tensor scores;
};

// Each worker owns a stream and keeps its graph inputs and caches alive until
// the final asynchronous operation has completed and the results are on CPU.
class OneRecGeneration final {
 public:
  OneRecGeneration(const OneRecModel& model,
                   const ModelContext& context,
                   const OneRecConfig& config,
                   bool enable_graph);
  ~OneRecGeneration();
  OneRecOutput run(const OneRecInput& input);

 private:
  class Bucket;
  const OneRecModel& model_;
  const ModelContext& context_;
  const OneRecConfig& config_;
  size_t graph_limit_ = 0;
  std::vector<std::unique_ptr<Bucket>> graphs_;
  std::unique_ptr<Bucket> eager_;
};
}  // namespace xllm
