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

#include "core/distributed_runtime/onerec_master.h"

#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <utility>

#include "core/framework/config/onerec_config.h"
#include "core/framework/model_context/model_context.h"
#include "core/framework/model_loader/model_loader.h"
#include "models/rec/onerec.h"

namespace xllm {

OneRecMaster::OneRecMaster(const Options& options)
    : Master(options), config_(OneRecConfig::get_instance()) {
  CHECK_EQ(options.nnodes(), 1);
  CHECK_EQ(options.dp_size(), 1);
  CHECK_LE(options.tp_size(), 1);
  CHECK_LE(options.cp_size(), 1);
  CHECK_EQ(options.task_type(), "generate");
  CHECK_EQ(options.ep_size(), 1);
  CHECK(!options.enable_disagg_pd());
  CHECK(options.model_impl().empty() || options.model_impl() == "native");
  CHECK_GT(options.request_queue_size(), 0);
  CHECK_GT(options.max_seqs_per_batch(), 0);
  CHECK_GT(options.max_tokens_per_batch(), 0);
  CHECK_GT(config_.onerec_graph_max_batch_size(), 0);
  CHECK_EQ(config_.max_decode_rounds(), 3) << "OneRec SIDs have three levels";
  // BeamSearchGroup tiles 4096 / align_up(beam, 8) rows per step.
  CHECK_GT(config_.beam_width(), 1);
  CHECK_LE(config_.beam_width(), 4096);
  CHECK_GT(config_.rec_worker_max_concurrency(), 0);
  CHECK_LE(config_.rec_worker_max_concurrency(), 16);
  CHECK(!config_.enable_rec_prefill_only() &&
        !config_.enable_constrained_decoding() &&
        !config_.enable_output_sku_logprobs() &&
        !config_.enable_convert_tokens_to_item())
      << "OneRec supports unconstrained three-level SID generation only";
  torch::InferenceMode guard;
  auto loader = ModelLoader::create(options.model_path(), options.backend());
  const auto& args = loader->model_args();
  CHECK_EQ(args.model_type(), "onerec");
  CHECK_EQ(args.dtype(), "bfloat16");
  CHECK_GT(args.hidden_size(), 0);
  CHECK_LE(config_.beam_width(), args.vocab_size());
  CHECK_GE(args.bos_token_id(), 0);
  CHECK_LT(args.bos_token_id(), args.vocab_size());
  context_ = std::make_unique<ModelContext>(
      ParallelArgs(/*rank=*/0, /*world_size=*/1, /*process_group=*/nullptr),
      args,
      loader->quant_args(),
      torch::TensorOptions().device(devices_.front()).dtype(torch::kBFloat16));
  model_ = std::make_unique<OneRecModel>(*context_, *loader);
  // Publish immutable weights only once their transfers and format casts
  // finish.
  c10_npu::getCurrentNPUStream(devices_.front().index()).synchronize();
}

const ModelArgs* OneRecMaster::model_args() const {
  return &context_->get_model_args();
}

void OneRecMaster::run() {
  workers_.reserve(config_.rec_worker_max_concurrency());
  for (int32_t i = 0; i < config_.rec_worker_max_concurrency(); ++i) {
    workers_.emplace_back(&OneRecMaster::serve, this);
  }
}

OneRecMaster::~OneRecMaster() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  ready_.notify_all();
  for (auto& worker : workers_) {
    worker.join();
  }
}

Status OneRecMaster::submit(OneRecInput input, Callback done) {
  {
    std::lock_guard lock(mutex_);
    if (stopping_ ||
        queue_.size() >= static_cast<size_t>(options_.request_queue_size())) {
      return {StatusCode::UNAVAILABLE, "OneRec queue is unavailable."};
    }
    auto status = rate_limiter_.acquire();
    if (!status.ok()) {
      return status;
    }
    queue_.push_back({std::move(input), std::move(done)});
  }
  ready_.notify_one();
  return {};
}

std::vector<OneRecMaster::Request> OneRecMaster::take_batch() {
  std::unique_lock lock(mutex_);
  ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
  std::vector<Request> batch;
  if (queue_.empty()) {
    return batch;
  }
  // Different batch shapes change MoE rounding. Keep the same single-request
  // layout on every stream in performance mode, even when a queue builds up.
  const int32_t limit = config_.enable_multistream_perf_mode()
                            ? 1
                            : std::min(config_.onerec_graph_max_batch_size(),
                                       options_.max_seqs_per_batch());
  batch.emplace_back(std::move(queue_.front()));
  queue_.pop_front();
  int64_t tokens =
      batch.front().input.lengths.front() + batch.front().input.prompt_length;
  while (!queue_.empty() && static_cast<int32_t>(batch.size()) < limit) {
    const auto& first = batch.front().input;
    const auto& input = queue_.front().input;
    tokens += input.lengths.front() + input.prompt_length;
    if (input.prompt_length != first.prompt_length ||
        input.prompt.defined() != first.prompt.defined() ||
        input.encoder.scalar_type() != first.encoder.scalar_type() ||
        tokens > options_.max_tokens_per_batch()) {
      break;
    }
    batch.emplace_back(std::move(queue_.front()));
    queue_.pop_front();
  }
  return batch;
}

OneRecInput OneRecMaster::pack(const std::vector<Request>& requests) {
  if (requests.size() == 1) {
    return requests.front().input;
  }
  OneRecInput input;
  input.prompt_length = requests.front().input.prompt_length;
  std::vector<torch::Tensor> encoders;
  std::vector<torch::Tensor> prompts;
  for (const auto& req : requests) {
    input.lengths.emplace_back(req.input.lengths.front());
    encoders.emplace_back(req.input.encoder);
    if (req.input.prompt.defined()) {
      prompts.emplace_back(req.input.prompt);
    }
  }
  input.encoder = torch::cat(encoders);
  if (!prompts.empty()) {
    input.prompt = torch::cat(prompts);
  }
  return input;
}

void OneRecMaster::serve() {
  torch::InferenceMode guard;
  const auto stream = c10_npu::getNPUStreamFromPool(devices_.front().index());
  c10_npu::NPUStreamGuard stream_guard(stream);
  OneRecGeneration generation(
      *model_, *context_, config_, options_.enable_graph());
  while (true) {
    auto requests = take_batch();
    if (requests.empty()) {
      return;
    }
    auto output = generation.run(pack(requests));
    for (size_t i = 0; i < requests.size(); ++i) {
      rate_limiter_.decrease_one_request();
      requests[i].done({output.sequences[i], output.scores[i]});
    }
  }
}
}  // namespace xllm
