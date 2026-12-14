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

#include "api_service/onerec_service.h"

#include <brpc/closure_guard.h>
#include <brpc/controller.h>
#include <butil/iobuf.h>
#include <json2pb/json_to_pb.h>
#include <json2pb/pb_to_json.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <string>
#include <utility>
#include <vector>

#include "api_service/openai_http.h"
#include "api_service/request_id.h"
#include "core/distributed_runtime/onerec_master.h"
#include "core/framework/config/onerec_config.h"
#include "core/framework/model/model_args.h"
#include "onerec.pb.h"

namespace xllm::api_service {
namespace {

Status parse_inputs(const OneRecMaster& master,
                    proto::OneRecRequest& request,
                    OneRecInput& input) {
  const auto& args = *master.model_args();
  const auto& config = master.config();
  if (request.model() != master.options().model_id()) {
    return {StatusCode::NOT_FOUND, "Unknown OneRec model."};
  }
  if (request.stream() || (request.has_n() && request.n() != 1) ||
      (request.has_best_of() && request.best_of() != 1) ||
      (request.has_use_beam_search() && !request.use_beam_search()) ||
      (request.has_beam_search_type() &&
       request.beam_search_type() != "CLASSIC") ||
      (request.has_beam_width() &&
       request.beam_width() != config.beam_width()) ||
      (request.has_num_return_sequences() &&
       request.num_return_sequences() != config.beam_width()) ||
      (request.has_max_tokens() &&
       request.max_tokens() != config.max_decode_rounds())) {
    return {StatusCode::INVALID_ARGUMENT,
            "OneRec requires non-streaming classic beam search, n=1, the "
            "configured beam width and three decode rounds."};
  }
  const auto max_length = args.max_position_embeddings();
  if (request.token_ids_size() > 0) {
    if (request.input_tensors_size() != 0 ||
        request.token_ids_size() > max_length ||
        std::any_of(
            request.token_ids().begin(),
            request.token_ids().end(),
            [&](int32_t id) { return id < 0 || id >= args.vocab_size(); })) {
      return {StatusCode::INVALID_ARGUMENT,
              "Invalid or ambiguous OneRec token IDs."};
    }
    input.encoder =
        torch::from_blob(request.mutable_token_ids()->mutable_data(),
                         {request.token_ids_size()},
                         torch::kInt32)
            .clone();
  }
  for (auto& tensor : *request.mutable_input_tensors()) {
    const bool encoder = tensor.name() == "sparse_embedding";
    auto& target = encoder ? input.encoder : input.prompt;
    if ((!encoder && tensor.name() != "decoder_context_embedding") ||
        target.defined() || tensor.data_type() != "FLOAT" ||
        tensor.shape_size() != 2 || tensor.shape(0) <= 0 ||
        tensor.shape(0) > max_length || tensor.shape(1) != args.hidden_size()) {
      return {StatusCode::INVALID_ARGUMENT,
              "Expected unique FLOAT OneRec embeddings of shape [length, "
              "hidden_size]."};
    }
    auto& data = *tensor.mutable_contents()->mutable_fp32_contents();
    if (data.size() % args.hidden_size() != 0 ||
        data.size() / args.hidden_size() != tensor.shape(0) ||
        !std::all_of(data.begin(), data.end(), [](float v) {
          return std::isfinite(v);
        })) {
      return {StatusCode::INVALID_ARGUMENT,
              "Invalid OneRec embedding contents."};
    }
    // Preserve CPU BF16 rounding and release the protobuf before queuing.
    target = torch::from_blob(data.mutable_data(),
                              {tensor.shape(0), tensor.shape(1)},
                              torch::kFloat32)
                 .to(torch::kBFloat16);
  }
  if (!input.encoder.defined()) {
    return {StatusCode::INVALID_ARGUMENT,
            "Missing sparse_embedding or token_ids."};
  }
  if (input.prompt.defined()) {
    input.prompt_length = input.prompt.size(0);
  }
  if (input.encoder.size(0) + input.prompt_length >
      master.options().max_tokens_per_batch()) {
    return {StatusCode::INVALID_ARGUMENT,
            "OneRec input exceeds max_tokens_per_batch."};
  }
  input.lengths.emplace_back(input.encoder.size(0));
  return {};
}

void write_response(brpc::Controller* controller,
                    const std::string& model,
                    const OneRecOutput& result) {
  proto::OneRecResponse response;
  response.set_id("cmpl-" + generate_x_request_id());
  response.set_object("text_completion");
  response.set_created(std::time(nullptr));
  response.set_model(model);
  auto* usage = response.mutable_usage();
  usage->set_prompt_tokens(0);
  usage->set_completion_tokens(0);
  usage->set_total_tokens(0);
  auto* output = response.add_output_tensors();
  output->set_name("rec_result");
  output->set_datatype("INT32");
  output->add_shape(result.sequences.size(0));
  output->add_shape(result.sequences.size(1));
  const auto* ids = result.sequences.data_ptr<int32_t>();
  const auto* scores = result.scores.data_ptr<float>();
  // BeamSearchGroup groups children by parent for the KV reorder. Match
  // the legacy response order, including the comparator for equal scores.
  std::vector<std::pair<float, size_t>> rank;
  rank.reserve(result.scores.numel());
  for (int32_t i = 0; i < result.scores.numel(); ++i) {
    if (!std::isfinite(scores[i])) {
      write_openai_error(
          controller, StatusCode::UNKNOWN, "Non-finite OneRec score.");
      return;
    }
    rank.emplace_back(scores[i], i);
  }
  std::sort(rank.begin(), rank.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first > rhs.first;
  });
  auto* contents = output->mutable_contents()->mutable_int_contents();
  contents->Reserve(result.sequences.numel());
  response.mutable_choices()->Reserve(result.scores.numel());
  for (int32_t i = 0; i < result.scores.numel(); ++i) {
    const auto* first = ids + rank[i].second * result.sequences.size(1);
    contents->Add(first, first + result.sequences.size(1));
    auto* choice = response.add_choices();
    choice->set_index(i);
    choice->set_text("");
    choice->set_finish_reason("stop");
    auto* probs = choice->mutable_logprobs();
    probs->add_token_logprobs(rank[i].first);
    probs->add_tokens("");
    probs->add_token_ids(0);
  }
  std::string error;
  controller->http_response().set_content_type("application/json");
  butil::IOBufAsZeroCopyOutputStream stream(&controller->response_attachment());
  if (!json2pb::ProtoMessageToJson(response, &stream, {}, &error)) {
    write_openai_error(controller, StatusCode::UNKNOWN, error);
  }
}

}  // namespace

void serve_onerec(OneRecMaster& master,
                  brpc::Controller* controller,
                  google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  ensure_http_x_request_id(controller);
  proto::OneRecRequest request;
  std::string error;
  // The contiguous RapidJSON reader avoids a virtual stream read for every
  // character of the (typically multi-megabyte) FP32 embedding arrays.
  const auto body = controller->request_attachment().to_string();
  if (body.find('\0') != std::string::npos) {
    write_openai_error(
        controller, StatusCode::INVALID_ARGUMENT, "Invalid JSON request body.");
    return;
  }
  if (!json2pb::JsonToProtoMessage(body, &request, {}, &error)) {
    write_openai_error(controller, StatusCode::INVALID_ARGUMENT, error);
    return;
  }
  OneRecInput input;
  auto status = parse_inputs(master, request, input);
  if (!status.ok()) {
    write_openai_error(controller, status.code(), status.message());
    return;
  }
  guard.release();
  status = master.submit(
      std::move(input),
      [controller, done, model = request.model()](OneRecOutput result) {
        brpc::ClosureGuard finish(done);
        write_response(controller, model, result);
      });
  if (!status.ok()) {
    brpc::ClosureGuard finish(done);
    write_openai_error(controller, status.code(), status.message());
  }
}
}  // namespace xllm::api_service
