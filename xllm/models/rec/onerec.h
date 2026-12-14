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

namespace xllm {
class ModelContext;
class ModelLoader;
struct OneRecAttentionCache;
class OneRecStackImpl;

// Shared weights are immutable after loading. Each execution stream supplies
// its own attention state, including all tensors bound to a captured graph.
class OneRecModel final {
 public:
  OneRecModel(const ModelContext& context, ModelLoader& loader);
  ~OneRecModel();
  torch::Tensor encode(const torch::Tensor& tokens,
                       const OneRecAttentionCache& cache) const;
  torch::Tensor decode(const torch::Tensor& tokens,
                       const OneRecAttentionCache& cache,
                       const torch::Tensor& last_prompt = {}) const;

 private:
  torch::Tensor embed(const torch::Tensor& tokens) const;
  std::unique_ptr<OneRecStackImpl> encoder_;
  std::unique_ptr<OneRecStackImpl> decoder_;
  torch::Tensor shared_;
  torch::Tensor lm_head_;
  float scale_ = 1.0f;
};
}  // namespace xllm
