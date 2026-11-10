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

#include "core/framework/batch/onerec_batch_input_builder.h"

#include <gtest/gtest.h>

#include <barrier>
#include <cstdint>
#include <future>
#include <string>
#include <vector>

#include "core/framework/request/stopping_checker.h"

namespace xllm {
namespace {

TEST(OneRecBatchInputBuilderTest, ConcurrentRequestsKeepOwnEmbeddings) {
  std::barrier start_build(/*expected=*/2);
  auto build_requests = [&](int32_t request_id) {
    RequestSamplingParam sampling_params;
    StoppingChecker stopping_checker;
    SequenceParams sequence_params{};
    sequence_params.rec_type = RecType::kOneRec;
    sequence_params.sampling_param = &sampling_params;
    sequence_params.stopping_checker = &stopping_checker;
    const std::string prompt;
    const std::vector<int32_t> prompt_tokens;
    const torch::Tensor input_embedding;
    const std::vector<torch::Tensor> input_embeddings;
    const std::vector<MMData> mm_data_vec;
    const std::vector<uint32_t> allowed_max_tokens = {3};
    const ModelArgs args{};
    const int64_t encoder_length = 5 + request_id;

    for (int32_t iteration = 0; iteration < 128; ++iteration) {
      const float value = static_cast<float>(request_id * 128 + iteration);
      const auto encoder = torch::full({encoder_length, 16}, value);
      const auto context = torch::full({3, 16}, -value);
      MMData mm_data;
      mm_data.add(
          MMType::EMBEDDING, Sequence::ENCODER_SPARSE_EMBEDDING_NAME, encoder);
      mm_data.add(
          MMType::EMBEDDING, Sequence::DECODER_CONTEXT_EMBEDDING_NAME, context);
      SequencesGroup group(
          prompt, prompt_tokens, input_embedding, mm_data, sequence_params);
      const std::vector<SequencesGroup*> groups = {&group};
      OneRecBatchInputBuilder builder(groups,
                                      allowed_max_tokens,
                                      input_embeddings,
                                      mm_data_vec,
                                      /*swap_block_transfer_infos=*/nullptr,
                                      /*batch_id=*/iteration,
                                      &args,
                                      BatchForwardType::PREFILL);
      // Two engine-step threads enter input construction together with
      // different request values and encoder lengths.
      start_build.arrive_and_wait();
      const auto input = builder.build_rec_forward_input(
          /*num_decoding_tokens=*/1, /*min_decoding_batch_size=*/1);
      const auto* params = input.input_params.onerec_params();
      EXPECT_NE(params, nullptr);
      if (params != nullptr) {
        EXPECT_EQ(params->encoder_seq_lens,
                  std::vector<int32_t>{static_cast<int32_t>(encoder_length)});
        EXPECT_TRUE(params->encoder_sparse_embedding.defined());
        EXPECT_TRUE(params->decoder_context_embedding.defined());
        if (params->encoder_sparse_embedding.defined()) {
          EXPECT_TRUE(torch::equal(params->encoder_sparse_embedding, encoder));
        }
        if (params->decoder_context_embedding.defined()) {
          EXPECT_TRUE(torch::equal(params->decoder_context_embedding, context));
        }
      }
      start_build.arrive_and_wait();
    }
  };
  auto first = std::async(std::launch::async, build_requests, /*request_id=*/1);
  auto second =
      std::async(std::launch::async, build_requests, /*request_id=*/2);
  first.get();
  second.get();
}

}  // namespace
}  // namespace xllm
