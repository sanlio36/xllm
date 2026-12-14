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

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/distributed_runtime/master.h"
#include "core/runtime/onerec_generation.h"

namespace xllm {

class OneRecMaster final : public Master {
 public:
  explicit OneRecMaster(const Options& options);
  ~OneRecMaster() override;
  void run() override;
  const ModelArgs* model_args() const override;
  using Callback = std::function<void(OneRecOutput)>;
  Status submit(OneRecInput input, Callback done);
  const OneRecConfig& config() const { return config_; }

 private:
  struct Request {
    OneRecInput input;
    Callback done;
  };
  void serve();
  std::vector<Request> take_batch();
  static OneRecInput pack(const std::vector<Request>& requests);

  const OneRecConfig& config_;
  std::unique_ptr<ModelContext> context_;
  std::unique_ptr<OneRecModel> model_;
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  bool stopping_ = false;
  std::vector<std::thread> workers_;
};
}  // namespace xllm
