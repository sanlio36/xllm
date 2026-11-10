/* Copyright 2025-2026 The xLLM Authors.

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

#include "api_service/api_service.h"

#include <glog/logging.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/util/json_util.h>
#include <json2pb/json_to_pb.h>
#include <json2pb/pb_to_json.h>

#include <filesystem>
#include <limits>
#include <nlohmann/json.hpp>

#include "api_service/call.h"
#include "api_service/chat_json_parser.h"
#include "api_service/completion_json_parser.h"
#include "api_service/http_request_body.h"
#include "api_service/multipart_parser.h"
#include "api_service/public_error.h"
#include "api_service/rpc_request_metrics.h"
#include "api_service/service_impl_factory.h"
#include "api_service/serving_mode.h"
#include "chat.pb.h"
#include "common.pb.h"
#include "completion.pb.h"
#include "core/common/metrics.h"
#include "core/common/types.h"
#include "core/distributed_runtime/dit_master.h"
#include "core/distributed_runtime/llm_master.h"
#include "core/distributed_runtime/rec_master.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/profile_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/lora/lora_request.h"
#include "core/framework/lora/lora_runtime.h"
#include "core/util/closure_guard.h"
#include "embedding.pb.h"
#include "image_generation.pb.h"
#include "models.pb.h"
#include "text_generation.pb.h"
#include "video_generation.pb.h"
namespace xllm {

namespace {
template <typename Call>
google::protobuf::Arena* GetArenaWithCheck(
    const google::protobuf::Message* message) {
  if (xllm::is_stream_call_v<Call>) {
    return nullptr;
  } else {
    return message->GetArena();
  }
}

const char* kSampleNotSupportedError = "/v1/sample is only supported for LLM";

// Shared dispatch for brpc-typed (non-Http) APIs that follow the standard
// service_impl -> process_async pattern.  Performs argument validation,
// instantiates the appropriate Call wrapper from the typed proto request and
// hands it off to the corresponding service implementation.
//
// `service_name` is the human readable endpoint name used in error messages
// when the corresponding service implementation is not available (for example,
// invoking /v1/images/generations against an LLM master).
template <typename CallT, typename Service>
void process_typed_brpc_request(std::unique_ptr<Service>& service_impl,
                                ::google::protobuf::RpcController* controller,
                                const typename CallT::ReqType* request,
                                typename CallT::ResType* response,
                                ::google::protobuf::Closure* done,
                                const char* service_name) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!service_impl) {
    std::string msg =
        std::string(service_name) + " service is not available on this server";
    ctrl->SetFailed(msg);
    LOG(ERROR) << msg;
    return;
  }

  // This entry returns one typed RPC response. SSE uses the HTTP entry.
  if constexpr (is_stream_call_v<CallT>) {
    if (request->stream()) {
      ctrl->SetFailed("Streaming requests require the HTTP endpoint.");
      return;
    }
  }

  // brpc owns the typed rpc messages and deletes them after done->Run();
  // use_arena=true only suppresses the Call's own delete.
  auto req_pb = const_cast<typename CallT::ReqType*>(request);
  std::shared_ptr<Call> call = std::make_shared<CallT>(
      ctrl, done_guard.release(), req_pb, response, /*use_arena=*/true);
  service_impl->process_async(call);
}

}  // namespace

APIService::APIService(Master* master,
                       const std::vector<std::string>& model_names,
                       const std::vector<std::string>& model_repository_names,
                       const std::vector<std::string>& model_versions)
    : master_(master), http_auth_(ServiceConfig::get_instance().api_key()) {
  set_model_master(model_names[0], master);
  if (::xllm::DistributedConfig::get_instance().node_rank() != 0) {
    return;
  }
  if (ServiceConfig::get_instance().api_key().empty()) {
    LOG(WARNING)
        << "HTTP authentication is disabled because api_key is empty. "
           "Restrict access at the deployment boundary or set api_key.";
  }
  ServiceImplFactory::create(
      this, master, model_names, model_repository_names, model_versions);
  register_chat_completions_handler();
}

void APIService::set_model_master(const std::string& model_id, Master* master) {
  std::unique_lock<std::shared_mutex> lock(masters_mutex_);
  masters_.insert_or_assign(model_id, master);
}

bool APIService::has_model_master(const std::string& model_id) const {
  std::shared_lock<std::shared_mutex> lock(masters_mutex_);
  return masters_.find(model_id) != masters_.end();
}

bool APIService::add_model_master_if_absent(const std::string& model_id,
                                            Master* master) {
  std::unique_lock<std::shared_mutex> lock(masters_mutex_);
  return masters_.emplace(model_id, master).second;
}

Master* APIService::get_model_master(const std::string& model_id) const {
  std::shared_lock<std::shared_mutex> lock(masters_mutex_);
  auto it = masters_.find(model_id);
  if (it == masters_.end()) {
    return nullptr;
  }
  return it->second;
}

void APIService::Completions(::google::protobuf::RpcController* controller,
                             const proto::CompletionRequest* request,
                             proto::CompletionResponse* response,
                             ::google::protobuf::Closure* done) {
  // Service RPC only acknowledges admission. The external Service owns the
  // request in/ok/fail counters for this dispatch path, not the engine ACK.
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null.";
    return;
  }
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (completion_service_impl_) {
    completion_service_impl_->process_async_rpc_impl(request);
  } else if (rec_completion_service_impl_) {
    request_in_metric(nullptr);
    auto arena = GetArenaWithCheck<CompletionCall>(response);
    std::shared_ptr<Call> call = std::make_shared<CompletionCall>(
        ctrl,
        done_guard.release(),
        const_cast<proto::CompletionRequest*>(request),
        response,
        arena != nullptr);
    rec_completion_service_impl_->process_async(call);
  }
}

void APIService::CompletionsHttp(::google::protobuf::RpcController* controller,
                                 const proto::HttpRequest* request,
                                 proto::HttpResponse* response,
                                 ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = GetArenaWithCheck<CompletionCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::CompletionRequest>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::CompletionResponse>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }

  auto [body_status, body_length] = api_service::http_json_body_length(*ctrl);
  if (!body_status.ok()) {
    api_service::write_http_error(ctrl, body_status);
    return;
  }
  std::string attachment;
  ctrl->request_attachment().copy_to(&attachment, body_length, 0);
  const auto* rec_master = dynamic_cast<const RecMaster*>(master_);
  const bool enable_onerec_fast_path =
      rec_master != nullptr && rec_master->rec_type() == RecType::kOneRec;
  const Status parse_status = parse_completion_request(
      std::move(attachment), enable_onerec_fast_path, req_pb);
  if (!parse_status.ok()) {
    api_service::write_http_error(ctrl, parse_status);
    LOG(ERROR) << "completion request parsing failed: "
               << parse_status.message();
    return;
  }

  if (!completion_service_impl_ && !rec_completion_service_impl_) {
    api_service::write_bad_request(
        ctrl, "Completions service is not available on this server.");
    return;
  }

  if (req_pb->prompt().empty() && req_pb->token_ids_size() == 0) {
    api_service::write_http_error(
        ctrl, Status::invalid_parameter("Prompt is empty!", "prompt"));
    return;
  }

  std::shared_ptr<Call> call =
      std::make_shared<CompletionCall>(ctrl,
                                       done_guard.release(),
                                       req_pb,
                                       resp_pb,
                                       arena != nullptr,
                                       /*is_http_request=*/true);
  if (completion_service_impl_) {
    completion_service_impl_->process_async(call);
  } else if (rec_completion_service_impl_) {
    rec_completion_service_impl_->process_async(call);
  }
}

void APIService::Sample(::google::protobuf::RpcController* controller,
                        const proto::SampleRequest* request,
                        proto::SampleResponse* response,
                        ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null.";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!sample_service_impl_) {
    ctrl->SetFailed(kSampleNotSupportedError);
    return;
  }

  Status status;
  if (!sample_service_impl_->process_request(*request, response, &status)) {
    ctrl->SetFailed(status.message());
    LOG(ERROR) << "sample request failed: " << status.message();
  }
}

void APIService::SampleHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!sample_service_impl_) {
    api_service::write_bad_request(ctrl, kSampleNotSupportedError);
    return;
  }

  auto arena = GetArenaWithCheck<SampleCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::SampleRequest>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::SampleResponse>(arena);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::shared_ptr<Call> call =
      std::make_shared<SampleCall>(ctrl,
                                   done_guard.release(),
                                   req_pb,
                                   resp_pb,
                                   arena != nullptr,
                                   /*is_http_request=*/true);
  sample_service_impl_->process_async(call);
}

namespace {

template <typename CallT, typename Service>
void media_generation_http_impl(std::unique_ptr<Service>& service,
                                xllm::ClosureGuard& guard,
                                brpc::Controller* ctrl,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response) {
  auto arena = GetArenaWithCheck<CallT>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<typename CallT::ReqType>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<typename CallT::ResType>(arena);

  auto [body_status, json_content_length] =
      api_service::http_json_body_length(*ctrl);
  if (!body_status.ok()) {
    api_service::write_http_error(ctrl, body_status);
    return;
  }
  const butil::IOBuf& attachment = ctrl->request_attachment();
  if (json_content_length >
      static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    api_service::write_bad_request(
        ctrl, "JSON content length exceeds request attachment.");
    return;
  }

  butil::IOBufAsZeroCopyInputStream attachment_stream(attachment);
  google::protobuf::io::LimitingInputStream json_stream(
      &attachment_stream, static_cast<int64_t>(json_content_length));
  std::string error;
  json2pb::Json2PbOptions options;
  if (!json2pb::JsonToProtoMessage(&json_stream, req_pb, options, &error)) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::shared_ptr<Call> call =
      std::make_shared<CallT>(ctrl,
                              guard.release(),
                              req_pb,
                              resp_pb,
                              arena != nullptr,
                              /*is_http_request=*/true);
  service->process_async(call);
}

}  // namespace

namespace {

// Shared HTTP entry for the speech-to-text endpoints: parses a
// multipart/form-data upload; any other Content-Type is rejected.
void speech_to_text_http_impl(std::unique_ptr<SpeechToTextServiceImpl>& service,
                              xllm::ClosureGuard& guard,
                              brpc::Controller* ctrl) {
  const std::string content_type = ctrl->http_request().content_type();
  if (content_type.rfind("multipart/form-data", 0) != 0) {
    api_service::write_bad_request(
        ctrl,
        "Content-Type must be multipart/form-data for speech-to-text "
        "requests.");
    return;
  }

  // The Call owns and deletes these messages; unique_ptr covers the early
  // returns.
  auto req_pb = std::make_unique<proto::SpeechToTextRequest>();
  auto resp_pb = std::make_unique<proto::SpeechToTextResponse>();

  api_service::MultipartFormData form;
  Status parse_status = api_service::parse_multipart_form_data(
      content_type,
      ctrl->request_attachment(),
      static_cast<size_t>(
          MultimodalConfig::get_instance().audio_max_upload_file_mb()) *
          1024 * 1024,
      form);
  if (!parse_status.ok()) {
    api_service::write_bad_request(ctrl, parse_status.message());
    LOG(ERROR) << "parse multipart form data failed: "
               << parse_status.message();
    return;
  }

  const auto file_idx = api_service::find_multipart_field(form, "file");
  if (!file_idx.has_value()) {
    api_service::write_bad_request(ctrl,
                                   "Expected `file` to be a file-like object.");
    return;
  }
  api_service::MultipartPart& file_part = form.parts[*file_idx];

  std::string error;
  if (!fill_request_from_multipart_form(form, file_part, *req_pb, &error)) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "invalid speech-to-text form fields: " << error;
    return;
  }

  // Capture the size before the buffer is moved into the call payload.
  const uint64_t file_size = static_cast<uint64_t>(file_part.value.size());
  auto* file = req_pb->mutable_file();
  file->set_type("binary");
  file->mutable_binary()->set_offset(0);
  file->mutable_binary()->set_length(file_size);

  auto call = std::make_shared<SpeechToTextCall>(ctrl,
                                                 guard.release(),
                                                 req_pb.release(),
                                                 resp_pb.release(),
                                                 /*use_arena=*/false,
                                                 /*is_http_request=*/true);
  call->set_request_payload(std::move(file_part.value));
  service->process_async(call);
}

}  // namespace

namespace {

template <typename ChatCall, typename Service>
void chat_completions_http_impl(std::unique_ptr<Service>& service,
                                xllm::ClosureGuard& guard,
                                brpc::Controller* ctrl,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response,
                                const ChatJsonParser& chat_json_parser) {
  auto arena = GetArenaWithCheck<ChatCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<typename ChatCall::ReqType>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<typename ChatCall::ResType>(arena);

  auto [body_status, content_len] = api_service::http_json_body_length(*ctrl);
  if (!body_status.ok()) {
    api_service::write_http_error(ctrl, body_status);
    return;
  }

  std::string attachment;
  ctrl->request_attachment().copy_to(&attachment, content_len, 0);

  auto [preprocess_status, processed_json] =
      chat_json_parser.preprocess(std::move(attachment));
  if (!preprocess_status.ok()) {
    api_service::write_http_error(ctrl, preprocess_status);
    LOG(ERROR) << "Complex message preprocessing failed: "
               << preprocess_status.message();
    return;
  }

  google::protobuf::util::JsonParseOptions options;
  options.ignore_unknown_fields = true;
  auto status = google::protobuf::util::JsonStringToMessage(
      processed_json, req_pb, options);
  if (!status.ok()) {
    api_service::write_bad_request(ctrl, status.ToString());
    LOG(ERROR) << "parse json to proto failed: " << status.ToString();
    return;
  }

  if (req_pb->messages_size() == 0) {
    api_service::write_http_error(
        ctrl, Status::invalid_parameter("Messages is empty!", "messages"));
    return;
  }
  auto call = std::make_shared<ChatCall>(ctrl,
                                         guard.release(),
                                         req_pb,
                                         resp_pb,
                                         /*use_arena=*/arena != nullptr,
                                         /*is_http_request=*/true);
  service->process_async(call);
}

}  // namespace

void APIService::register_chat_completions_handler() {
  if (mm_chat_service_impl_) {
    chat_completions_handler_ = [this](ClosureGuard& guard,
                                       brpc::Controller* ctrl,
                                       const proto::HttpRequest* request,
                                       proto::HttpResponse* response) {
      chat_completions_http_impl<MMChatCall, MMChatServiceImpl>(
          mm_chat_service_impl_,
          guard,
          ctrl,
          request,
          response,
          ChatJsonParser::get(ServingMode::VLM));
    };
  } else if (chat_service_impl_) {
    chat_completions_handler_ = [this](ClosureGuard& guard,
                                       brpc::Controller* ctrl,
                                       const proto::HttpRequest* request,
                                       proto::HttpResponse* response) {
      chat_completions_http_impl<ChatCall, ChatServiceImpl>(
          chat_service_impl_,
          guard,
          ctrl,
          request,
          response,
          ChatJsonParser::get(ServingMode::LLM));
    };
  }
}

void APIService::ChatCompletions(::google::protobuf::RpcController* controller,
                                 const proto::ChatRequest* request,
                                 proto::ChatResponse* response,
                                 ::google::protobuf::Closure* done) {
  // Service RPC only acknowledges admission; the Service owns completion.
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  // Maybe need double check later

  chat_service_impl_->process_async_rpc_impl(request);
}

void APIService::ChatCompletionsHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }

  if (!chat_completions_handler_) {
    LOG(ERROR) << "No chat completions handler registered";
    api_service::write_bad_request(
        ctrl, "Chat completions service is not available on this server.");
    return;
  }
  chat_completions_handler_(done_guard, ctrl, request, response);
}

void APIService::Embeddings(::google::protobuf::RpcController* controller,
                            const proto::EmbeddingRequest* request,
                            proto::EmbeddingResponse* response,
                            ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!embedding_service_impl_) {
    const char* msg =
        "Embeddings brpc API only supports the text embedding service. "
        "Use /v1/embeddings http endpoint for multimodal embeddings.";
    ctrl->SetFailed(msg);
    LOG(ERROR) << msg;
    return;
  }

  auto arena = GetArenaWithCheck<EmbeddingCall>(response);
  // The brpc-typed request is passed as const, but downstream code only reads
  // from it (after defaulting the encoding format below).
  auto req_pb = const_cast<proto::EmbeddingRequest*>(request);
  if (req_pb->encoding_format().empty()) {
    req_pb->set_encoding_format("float");
  }

  std::shared_ptr<Call> call = std::make_shared<EmbeddingCall>(
      ctrl, done_guard.release(), req_pb, response, arena != nullptr);
  embedding_service_impl_->process_async(call);
}

namespace {
template <typename EmbeddingCall, typename Service>
void handle_embedding_request(std::unique_ptr<Service>& embedding_service_impl_,
                              const api_service::HttpBearerAuthenticator& auth,
                              ::google::protobuf::RpcController* controller,
                              const proto::HttpRequest* request,
                              proto::HttpResponse* response,
                              ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  auto arena = GetArenaWithCheck<EmbeddingCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<typename EmbeddingCall::ReqType>(
          arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<typename EmbeddingCall::ResType>(
          arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!auth.prepare_request(ctrl)) {
    return;
  }
  auto [body_status, json_content_length] =
      api_service::http_json_body_length(*ctrl);
  if (!body_status.ok()) {
    api_service::write_http_error(ctrl, body_status);
    return;
  }
  const butil::IOBuf& attachment = ctrl->request_attachment();
  if (json_content_length >
      static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    api_service::write_bad_request(
        ctrl, "JSON content length exceeds request attachment.");
    return;
  }

  butil::IOBufAsZeroCopyInputStream attachment_stream(attachment);
  google::protobuf::io::LimitingInputStream json_stream(
      &attachment_stream, static_cast<int64_t>(json_content_length));
  std::string error;
  json2pb::Json2PbOptions options;
  auto st = json2pb::JsonToProtoMessage(&json_stream, req_pb, options, &error);
  if (!st) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  // default set to "float"
  if (req_pb->encoding_format().empty()) {
    req_pb->set_encoding_format("float");
  }

  std::shared_ptr<Call> call =
      std::make_shared<EmbeddingCall>(ctrl,
                                      done_guard.release(),
                                      req_pb,
                                      resp_pb,
                                      arena != nullptr,
                                      /*is_http_request=*/true);
  embedding_service_impl_->process_async(call);
}
}  // namespace

void APIService::EmbeddingsHttp(::google::protobuf::RpcController* controller,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response,
                                ::google::protobuf::Closure* done) {
  if (embedding_service_impl_) {
    handle_embedding_request<EmbeddingCall, EmbeddingServiceImpl>(
        embedding_service_impl_,
        http_auth_,
        controller,
        request,
        response,
        done);
  } else if (mm_embedding_service_impl_) {
    handle_embedding_request<MMEmbeddingCall, MMEmbeddingServiceImpl>(
        mm_embedding_service_impl_,
        http_auth_,
        controller,
        request,
        response,
        done);
  } else {
    xllm::ClosureGuard done_guard(
        done,
        [](void* /*unused*/) { request_in_metric(nullptr); },
        [controller](void* /*unused*/) {
          if (controller != nullptr) {
            request_out_metric(static_cast<void*>(controller));
          }
        });
    if (controller == nullptr) {
      LOG(ERROR) << "brpc controller is null";
      return;
    }
    auto* ctrl = static_cast<brpc::Controller*>(controller);
    if (!http_auth_.prepare_request(ctrl)) {
      return;
    }
    api_service::write_bad_request(
        ctrl, "Embeddings service is not available on this server.");
  }
}

void APIService::ImageGeneration(::google::protobuf::RpcController* controller,
                                 const proto::ImageGenerationRequest* request,
                                 proto::ImageGenerationResponse* response,
                                 ::google::protobuf::Closure* done) {
  process_typed_brpc_request<ImageGenerationCall, ImageGenerationServiceImpl>(
      image_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "ImageGeneration");
}

void APIService::ImageGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!image_generation_service_impl_) {
    api_service::write_bad_request(
        ctrl, "ImageGeneration service is not available on this server");
    return;
  }
  media_generation_http_impl<ImageGenerationCall>(
      image_generation_service_impl_, done_guard, ctrl, request, response);
}

void APIService::AudioGeneration(::google::protobuf::RpcController* controller,
                                 const proto::AudioGenerationRequest* request,
                                 proto::AudioGenerationResponse* response,
                                 ::google::protobuf::Closure* done) {
  process_typed_brpc_request<AudioGenerationCall, AudioGenerationServiceImpl>(
      audio_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "AudioGeneration");
}

void APIService::AudioGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!audio_generation_service_impl_) {
    api_service::write_bad_request(
        ctrl, "AudioGeneration service is not available on this server");
    return;
  }
  media_generation_http_impl<AudioGenerationCall>(
      audio_generation_service_impl_, done_guard, ctrl, request, response);
}

void APIService::AudioTranscription(
    ::google::protobuf::RpcController* controller,
    const proto::SpeechToTextRequest* request,
    proto::SpeechToTextResponse* response,
    ::google::protobuf::Closure* done) {
  process_typed_brpc_request<SpeechToTextCall, SpeechToTextServiceImpl>(
      audio_transcription_service_impl_,
      controller,
      request,
      response,
      done,
      "AudioTranscription");
}

void APIService::AudioTranscriptionHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!audio_transcription_service_impl_) {
    api_service::write_bad_request(
        ctrl, "AudioTranscription service is not available on this server");
    return;
  }
  speech_to_text_http_impl(audio_transcription_service_impl_, done_guard, ctrl);
}

void APIService::AudioTranslation(::google::protobuf::RpcController* controller,
                                  const proto::SpeechToTextRequest* request,
                                  proto::SpeechToTextResponse* response,
                                  ::google::protobuf::Closure* done) {
  process_typed_brpc_request<SpeechToTextCall, SpeechToTextServiceImpl>(
      audio_translation_service_impl_,
      controller,
      request,
      response,
      done,
      "AudioTranslation");
}

void APIService::AudioTranslationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!audio_translation_service_impl_) {
    api_service::write_bad_request(
        ctrl, "AudioTranslation service is not available on this server");
    return;
  }
  speech_to_text_http_impl(audio_translation_service_impl_, done_guard, ctrl);
}

void APIService::TextGeneration(::google::protobuf::RpcController* controller,
                                const proto::TextGenerationRequest* request,
                                proto::TextGenerationResponse* response,
                                ::google::protobuf::Closure* done) {
  process_typed_brpc_request<TextGenerationCall, TextGenerationServiceImpl>(
      text_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "TextGeneration");
}

void APIService::TextGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = GetArenaWithCheck<TextGenerationCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::TextGenerationRequest>(
          arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::TextGenerationResponse>(
          arena);

  brpc::Controller* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!text_generation_service_impl_) {
    api_service::write_bad_request(
        ctrl, "TextGeneration service is not available on this server.");
    return;
  }
  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  bool st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }
  std::shared_ptr<TextGenerationCall> call =
      std::make_shared<TextGenerationCall>(ctrl,
                                           done_guard.release(),
                                           req_pb,
                                           resp_pb,
                                           arena != nullptr,
                                           /*is_http_request=*/true);
  text_generation_service_impl_->process_async(call);
}

void APIService::VideoGeneration(::google::protobuf::RpcController* controller,
                                 const proto::VideoGenerationRequest* request,
                                 proto::VideoGenerationResponse* response,
                                 ::google::protobuf::Closure* done) {
  process_typed_brpc_request<VideoGenerationCall, VideoGenerationServiceImpl>(
      video_generation_service_impl_,
      controller,
      request,
      response,
      done,
      "VideoGeneration");
}

void APIService::VideoGenerationHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto* ctrl = static_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!video_generation_service_impl_) {
    api_service::write_bad_request(
        ctrl, "VideoGeneration service is not available on this server");
    return;
  }
  media_generation_http_impl<VideoGenerationCall>(
      video_generation_service_impl_, done_guard, ctrl, request, response);
}

void APIService::Rerank(::google::protobuf::RpcController* controller,
                        const proto::RerankRequest* request,
                        proto::RerankResponse* response,
                        ::google::protobuf::Closure* done) {
  process_typed_brpc_request<RerankCall, RerankServiceImpl>(
      rerank_service_impl_, controller, request, response, done, "Rerank");
}

void APIService::RerankHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = GetArenaWithCheck<RerankCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::RerankRequest>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::RerankResponse>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  if (!rerank_service_impl_) {
    api_service::write_bad_request(
        ctrl, "Rerank service is not available on this server.");
    return;
  }
  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    api_service::write_bad_request(ctrl, error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::shared_ptr<Call> call =
      std::make_shared<RerankCall>(ctrl,
                                   done_guard.release(),
                                   req_pb,
                                   resp_pb,
                                   arena != nullptr,
                                   /*is_http_request=*/true);
  rerank_service_impl_->process_async(call);
}

void APIService::Models(::google::protobuf::RpcController* controller,
                        const proto::ModelListRequest* request,
                        proto::ModelListResponse* response,
                        ::google::protobuf::Closure* done) {
  // TODO with xllm-service
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  bool st_models = models_service_impl_->list_models(nullptr, response);
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (!st_models) {
    ctrl->SetFailed("list models failed.");
    LOG(ERROR) << "list models failed.";
    return;
  }
}

void APIService::ModelsHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::ModelListResponse>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl)) {
    return;
  }
  bool st_models = models_service_impl_->list_models(nullptr, resp_pb);
  if (!st_models) {
    api_service::write_http_error(
        ctrl, Status(StatusCode::UNKNOWN, "list models failed."));
    LOG(ERROR) << "list models failed.";
    return;
  }

  json2pb::Pb2JsonOptions json_options;
  json_options.bytes_to_base64 = false;
  std::string err_msg;
  ctrl->http_response().set_content_type("application/json; charset=utf-8");
  butil::IOBufAsZeroCopyOutputStream json_output(&ctrl->response_attachment());
  if (!json2pb::ProtoMessageToJson(
          *resp_pb, &json_output, json_options, &err_msg)) {
    api_service::write_http_error(ctrl, Status(StatusCode::UNKNOWN, err_msg));
    LOG(ERROR) << "proto to json failed";
    return;
  }
}

void APIService::ModelVersionsHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  ctrl->response_attachment().append(
      models_service_impl_->list_model_versions());

  return;
}

namespace {

void handle_anthropic_messages(std::unique_ptr<AnthropicServiceImpl>& service,
                               xllm::ClosureGuard& guard,
                               brpc::Controller* ctrl,
                               const proto::HttpRequest* request,
                               proto::HttpResponse* response) {
  auto arena = GetArenaWithCheck<AnthropicCall>(response);
  auto req_pb =
      google::protobuf::Arena::CreateMessage<typename AnthropicCall::ReqType>(
          arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<typename AnthropicCall::ResType>(
          arena);

  auto [body_status, content_len] = api_service::http_json_body_length(*ctrl);
  if (!body_status.ok()) {
    api_service::write_http_error(ctrl, body_status, /*anthropic=*/true);
    return;
  }
  std::string attachment;
  ctrl->request_attachment().copy_to(&attachment, content_len, 0);

  auto [preprocess_status, processed_json] =
      ChatJsonParser::anthropic().preprocess(std::move(attachment));
  if (!preprocess_status.ok()) {
    api_service::write_http_error(ctrl, preprocess_status, /*anthropic=*/true);
    LOG(ERROR) << "Anthropic JSON preprocessing failed: "
               << preprocess_status.message();
    return;
  }

  google::protobuf::util::JsonParseOptions options;
  options.ignore_unknown_fields = true;
  auto status = google::protobuf::util::JsonStringToMessage(
      processed_json, req_pb, options);
  if (!status.ok()) {
    api_service::write_bad_request(ctrl, status.ToString(), /*anthropic=*/true);
    LOG(ERROR) << "parse json to proto failed: " << status.ToString();
    return;
  }

  const Status request_status =
      api_service::validate_anthropic_request(*req_pb);
  if (!request_status.ok()) {
    api_service::write_http_error(ctrl, request_status, /*anthropic=*/true);
    return;
  }

  auto call = std::make_shared<AnthropicCall>(ctrl,
                                              guard.release(),
                                              req_pb,
                                              resp_pb,
                                              /*use_arena=*/arena != nullptr,
                                              /*is_http_request=*/true);

  service->process_async(call);
}

}  // namespace

void APIService::AnthropicMessagesHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  xllm::ClosureGuard done_guard(
      done,
      [](void* /*unused*/) { request_in_metric(nullptr); },
      [controller](void* /*unused*/) {
        request_out_metric(static_cast<void*>(controller));
      });

  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  if (!http_auth_.prepare_request(ctrl, /*anthropic=*/true)) {
    return;
  }

  if (anthropic_service_impl_) {
    handle_anthropic_messages(
        anthropic_service_impl_, done_guard, ctrl, request, response);
  } else {
    api_service::write_bad_request(
        ctrl,
        "Anthropic messages API is only supported for LLM engine",
        /*anthropic=*/true);
    LOG(ERROR) << "Anthropic messages API is only supported for LLM engine";
  }
}

bool APIService::ParseForkMasterRequest(const proto::MasterInfos* request,
                                        Options& options) {
  if (!std::filesystem::exists(request->model_path())) {
    LOG(ERROR) << "Model path " << request->model_path() << " does not exist.";
    return false;
  }

  std::filesystem::path model_path =
      std::filesystem::path(request->model_path()).lexically_normal();
  std::string model_id;
  if (model_path.has_filename()) {
    model_id = std::filesystem::path(request->model_path()).filename();
  } else {
    model_id =
        std::filesystem::path(request->model_path()).parent_path().filename();
  }
  options.model_id() = model_id;
  options.master_node_addr() = request->master_node_addr();
  options.model_path() = request->model_path();
  options.master_status() = MasterStatus(request->master_status());

  // Parse nnodes and dp_size (tp_size = nnodes / dp_size, computed by engine)
  if (request->nnodes() > 0) {
    options.nnodes() = request->nnodes();
  }
  if (request->dp_size() > 0) {
    options.dp_size() = request->dp_size();
  }

  return true;
}

bool APIService::do_fork_master(const proto::MasterInfos& request,
                                std::string* error_message) {
  if (to_serving_mode(master_->engine_type()) != ServingMode::LLM) {
    *error_message = "fork master only supports LLM engine";
    return false;
  }

  Options master_options;
  if (!ParseForkMasterRequest(&request, master_options)) {
    *error_message = "Failed to parse fork master request";
    return false;
  }

  if (has_model_master(master_options.model_id())) {
    *error_message =
        "Master for model " + master_options.model_id() + " already exists";
    LOG(INFO) << *error_message;
    return true;
  }

  auto master = fork_master(master_, master_options);
  if (!master) {
    *error_message = "Failed to fork master: " + master_options.model_id();
    return false;
  }

  // CAS: only succeed if num_concurrent_requests == 0.
  if (master->is_sleeping() &&
      !master->get_rate_limiter()->try_set_sleeping()) {
    // Notice: this branch is only entered in exceptional cases.
    int32_t num_requests =
        master->get_rate_limiter()->get_num_concurrent_requests();
    LOG(FATAL) << "Cannot sleep model " << request.model_id() << " with "
               << num_requests << " in-flight requests";
    *error_message = "Cannot sleep model with in-flight requests";
    return false;
  }

  if (!add_model_master_if_absent(master_options.model_id(), master.get())) {
    *error_message =
        "Master for model " + master_options.model_id() + " already exists";
    LOG(INFO) << *error_message;
    return true;
  }
  if (::xllm::DistributedConfig::get_instance().node_rank() == 0) {
    auto llm_master = dynamic_cast<LLMMaster*>(master.get());
    completion_service_impl_->add_model_master(master_options.model_id(),
                                               llm_master);
    chat_service_impl_->add_model_master(master_options.model_id(), llm_master);
  }
  master.release();
  return true;
}

void APIService::ForkMaster(::google::protobuf::RpcController* controller,
                            const proto::MasterInfos* request,
                            proto::Status* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  std::string error_message;
  bool ok = do_fork_master(*request, &error_message);
  response->set_ok(ok);
  if (!ok) {
    LOG(ERROR) << "fork_master failed: " << error_message;
    ctrl->SetFailed(error_message);
  }
}

void APIService::ForkMasterHttp(::google::protobuf::RpcController* controller,
                                const proto::HttpRequest* request,
                                proto::HttpResponse* response,
                                ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::MasterInfos>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::string error_message;
  if (!do_fork_master(*req_pb, &error_message)) {
    LOG(ERROR) << "fork_master failed: " << error_message;
    ctrl->SetFailed(error_message);
  }
}

bool APIService::do_sleep(const proto::MasterInfos& request,
                          std::string* error_message) {
  const auto req_master_status = MasterStatus(request.master_status());
  if (req_master_status != MasterStatus::LIGHT_SLEEP &&
      req_master_status != MasterStatus::DEEP_SLEEP) {
    LOG(ERROR) << "Invalid sleep status: " << request.master_status();
    *error_message = "Invalid sleep status";
    return false;
  }

  Master* master = get_model_master(request.model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << request.model_id() << " not found";
    *error_message = "Master for model not found";
    return false;
  }
  if (master->is_sleeping()) {
    LOG(INFO) << "Master for model " << request.model_id()
              << " is already sleeping";
    *error_message = "Master for model is already sleeping";
    return false;
  }

  // A rejected sleep must not leave the admission gate in its sleeping state.
  // Check the supported execution paths before changing the rate limiter.
  if (master->engine_type() != EngineType::LLM) {
    *error_message = "Sleep is only supported for LLM models";
    return false;
  }
  if (!master->options().enable_sleep_mode() &&
      !KVCacheConfig::get_instance().enable_xtensor()) {
    *error_message =
        "Sleep requires --enable_sleep_mode=true or --enable_xtensor=true";
    return false;
  }

  // CAS: only succeed if num_concurrent_requests == 0.
  if (!master->get_rate_limiter()->try_set_sleeping()) {
    int32_t num_requests =
        master->get_rate_limiter()->get_num_concurrent_requests();
    LOG(ERROR) << "Cannot sleep model " << request.model_id() << " with "
               << num_requests << " in-flight requests";
    *error_message = "Cannot sleep model with in-flight requests";
    return false;
  }

  auto master_status = master->get_master_status();
  master->set_master_status(req_master_status);
  if (!master->sleep()) {
    master->set_master_status(master_status);
    LOG(ERROR) << "Failed to sleep model " << request.model_id();
    *error_message = "Failed to sleep model";
    return false;
  }
  return true;
}

void APIService::Sleep(::google::protobuf::RpcController* controller,
                       const proto::MasterInfos* request,
                       proto::Status* response,
                       ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  std::string error_message;
  bool ok = do_sleep(*request, &error_message);
  response->set_ok(ok);
  if (!ok) {
    ctrl->SetFailed(error_message);
  }
}

void APIService::SleepHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::MasterInfos>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::string error_message;
  if (!do_sleep(*req_pb, &error_message)) {
    ctrl->SetFailed(error_message);
  }
  // Success: return HTTP 200 with empty body
}

bool APIService::do_wakeup(const proto::MasterInfos& request,
                           std::string* error_message) {
  Master* master = get_model_master(request.model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << request.model_id() << " not found";
    *error_message = "Master for model not found";
    return false;
  }
  if (!master->is_sleeping()) {
    LOG(INFO) << "Master for model " << request.model_id()
              << " is already awake";
    *error_message = "Master for model is already awake";
    return false;
  }

  // Check if remote weight transfer is requested
  if (request.remote_addrs_size() > 0) {
    WakeupOptions wakeup_options;
    wakeup_options.remote_addrs.assign(request.remote_addrs().begin(),
                                       request.remote_addrs().end());
    if (request.src_weight_segments_size() > 0) {
      for (const auto& seg_list : request.src_weight_segments()) {
        std::vector<WeightSegment> segments;
        segments.reserve(seg_list.segments_size());
        for (const auto& proto_seg : seg_list.segments()) {
          segments.emplace_back(proto_seg.offset(), proto_seg.size());
        }
        wakeup_options.src_weight_segments.push_back(std::move(segments));
      }
    }
    if (!master->wakeup(wakeup_options)) {
      LOG(ERROR) << "Failed to wakeup model " << request.model_id()
                 << " with remote weight transfer";
      *error_message = "Failed to wakeup model with remote weight transfer";
      return false;
    }
  } else {
    if (!master->wakeup()) {
      LOG(ERROR) << "Failed to wakeup model " << request.model_id();
      *error_message = "Failed to wakeup model";
      return false;
    }
  }

  // Restore rate limiter from sleeping state
  if (!master->get_rate_limiter()->try_wakeup()) {
    LOG(ERROR) << "Failed to restore rate limiter for model "
               << request.model_id();
    *error_message = "Failed to restore rate limiter";
    return false;
  }

  master->set_master_status(MasterStatus::WAKEUP);
  return true;
}

void APIService::Wakeup(::google::protobuf::RpcController* controller,
                        const proto::MasterInfos* request,
                        proto::Status* response,
                        ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);
  std::string error_message;
  bool ok = do_wakeup(*request, &error_message);
  response->set_ok(ok);
  if (!ok) {
    ctrl->SetFailed(error_message);
  }
}

void APIService::WakeupHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::MasterInfos>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  std::string error_message;
  if (!do_wakeup(*req_pb, &error_message)) {
    ctrl->SetFailed(error_message);
  }
  // Success: return HTTP 200 with empty body
}

void APIService::StartProfileHttp(::google::protobuf::RpcController* controller,
                                  const proto::HttpRequest* request,
                                  proto::HttpResponse* response,
                                  ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (!ProfileConfig::get_instance().enable_online_profile()) {
    LOG(ERROR) << "Profiling is disabled. Start the server with "
                  "--enable_online_profile=true to use /start_profile.";
    ctrl->SetFailed(
        "Profiling is disabled. Start the server with "
        "--enable_online_profile=true.");
    return;
  }
  if (master_ == nullptr) {
    LOG(ERROR) << "No master available to start profiling.";
    ctrl->SetFailed("No master available to start profiling.");
    return;
  }

  LOG(INFO) << "Starting profiler.";
  if (!master_->start_profile()) {
    LOG(ERROR) << "Failed to start profiler.";
    ctrl->SetFailed("Failed to start profiler.");
    return;
  }
  LOG(INFO) << "Profiler started.";
  // Success: return HTTP 200 with empty body
}

void APIService::StopProfileHttp(::google::protobuf::RpcController* controller,
                                 const proto::HttpRequest* request,
                                 proto::HttpResponse* response,
                                 ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (!ProfileConfig::get_instance().enable_online_profile()) {
    LOG(ERROR) << "Profiling is disabled. Start the server with "
                  "--enable_online_profile=true to use /stop_profile.";
    ctrl->SetFailed(
        "Profiling is disabled. Start the server with "
        "--enable_online_profile=true.");
    return;
  }
  if (master_ == nullptr) {
    LOG(ERROR) << "No master available to stop profiling.";
    ctrl->SetFailed("No master available to stop profiling.");
    return;
  }

  LOG(INFO) << "Stopping profiler.";
  if (!master_->stop_profile()) {
    LOG(ERROR) << "Failed to stop profiler.";
    ctrl->SetFailed("Failed to stop profiler.");
    return;
  }
  LOG(INFO) << "Profiler stopped.";
  // Success: return HTTP 200 with empty body
}

namespace {

// Shared plumbing for the LoRA adapter management endpoints: parse the
// JSON body from the HTTP request attachment. Returns nullopt and fails
// the controller with a structured 400 response on a malformed body.
std::optional<nlohmann::json> parse_lora_http_json(brpc::Controller* ctrl) {
  const std::string body = ctrl->request_attachment().to_string();
  try {
    nlohmann::json j = nlohmann::json::parse(body);
    if (!j.is_object()) {
      api_service::write_bad_request(ctrl, "expected a json object");
      return std::nullopt;
    }
    return j;
  } catch (const std::exception& e) {
    api_service::write_bad_request(ctrl, std::string("bad json: ") + e.what());
    return std::nullopt;
  }
}

void write_lora_json_response(brpc::Controller* ctrl,
                              const nlohmann::json& body) {
  ctrl->response_attachment().append(body.dump());
}

// brpc defaults failed HTTP handlers to 200; clients parsing
// only the status code would read a structured error as success. Route
// every LoRA endpoint failure through the shared public_error helpers so
// the status code matches the payload semantics.
void write_lora_http_error(brpc::Controller* ctrl,
                           const api_service::PublicHttpError& error) {
  api_service::write_http_error(ctrl, error);
}

api_service::PublicHttpError lora_disabled_error() {
  return {/*status_code=*/503,
          "lora_disabled",
          "service_unavailable_error",
          "LoRA is disabled; start the server with --enable_lora",
          /*retryable=*/false,
          std::nullopt};
}

api_service::PublicHttpError lora_updating_disabled_error() {
  return {/*status_code=*/403,
          "lora_updating_disabled",
          "permission_error",
          "Runtime LoRA updating is disabled",
          /*retryable=*/false,
          std::nullopt};
}

api_service::PublicHttpError lora_not_found_error(std::string lora_name) {
  return {/*status_code=*/404,
          "lora_adapter_not_found",
          "invalid_request_error",
          "adapter not registered",
          /*retryable=*/false,
          std::move(lora_name)};
}

api_service::PublicHttpError lora_conflict_error(std::string lora_name) {
  return {/*status_code=*/409,
          "lora_name_conflict",
          "invalid_request_error",
          "adapter name already bound to a different path",
          /*retryable=*/false,
          std::move(lora_name)};
}

api_service::PublicHttpError lora_internal_error(std::string message) {
  return {/*status_code=*/500,
          "lora_internal_error",
          "server_error",
          std::move(message),
          /*retryable=*/false,
          std::nullopt};
}

}  // namespace

void APIService::LoadLoraAdapterHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (!LoRARuntime::instance().enabled()) {
    write_lora_http_error(ctrl, lora_disabled_error());
    return;
  }
  if (!LoRARuntime::instance().config().allow_runtime_lora_updating) {
    write_lora_http_error(ctrl, lora_updating_disabled_error());
    return;
  }
  auto j = parse_lora_http_json(ctrl);
  if (!j.has_value()) {
    return;
  }
  // Typed extraction. Bare get<std::string>() throws
  // nlohmann::json::type_error when the field is not a string, and the
  // exception would escape the brpc handler instead of producing a
  // structured JSON error.
  if (!j->contains("lora_name") || !j->contains("lora_path") ||
      !(*j)["lora_name"].is_string() || !(*j)["lora_path"].is_string()) {
    api_service::write_bad_request(
        ctrl,
        "expected {\"lora_name\":..., \"lora_path\":...} (strings) in the "
        "body");
    return;
  }
  const std::string lora_name = (*j)["lora_name"].get<std::string>();
  const std::string lora_path = (*j)["lora_path"].get<std::string>();
  std::string base_model_name;
  if (j->contains("base_model_name") && (*j)["base_model_name"].is_string()) {
    base_model_name = (*j)["base_model_name"].get<std::string>();
  }

  // Route by base_model_name when provided;
  // fall back to the default master only when it is not. An arbitrary
  // masters_ iteration order would send the broadcast to a random model's
  // workers.
  Master* master = master_;
  if (!base_model_name.empty()) {
    master = get_model_master(base_model_name);
    if (master == nullptr) {
      api_service::write_bad_request(
          ctrl, "base_model_name '" + base_model_name + "' has no master");
      return;
    }
  }
  if (master == nullptr) {
    write_lora_http_error(ctrl, lora_internal_error("no master registered"));
    return;
  }
  // The API process owns id allocation: register first so the whole
  // cluster binds this name to one id, then broadcast with the id so
  // every worker adopts it verbatim (a worker-side id would be a second,
  // independent allocation and could diverge).
  const LoRARequest api_req{
      lora_name, /*int_id=*/0, lora_path, base_model_name};
  const auto id_opt =
      LoRARuntime::instance().registry().register_adapter(api_req);
  if (!id_opt.has_value()) {
    write_lora_http_error(ctrl, lora_conflict_error(lora_name));
    return;
  }
  const uint64_t lora_int_id = *id_opt;

  const bool broadcast_ok = master->load_lora_broadcast(
      lora_name, lora_path, base_model_name, lora_int_id);
  if (!broadcast_ok) {
    // Roll back the API-side entry so a retry starts clean instead of
    // idempotently returning the id of an adapter no worker installed.
    LoRARuntime::instance().unload(lora_name);
    write_lora_http_error(
        ctrl, lora_internal_error("load failed; see server log for details"));
    return;
  }
  write_lora_json_response(ctrl,
                           {{"status", "ok"},
                            {"lora_name", lora_name},
                            {"lora_int_id", lora_int_id}});
}

void APIService::UnloadLoraAdapterHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  if (!LoRARuntime::instance().enabled()) {
    write_lora_http_error(ctrl, lora_disabled_error());
    return;
  }
  if (!LoRARuntime::instance().config().allow_runtime_lora_updating) {
    write_lora_http_error(ctrl, lora_updating_disabled_error());
    return;
  }
  auto j = parse_lora_http_json(ctrl);
  if (!j.has_value()) {
    return;
  }
  // Same typed-extraction guard as the load handler.
  if (!j->contains("lora_name") || !(*j)["lora_name"].is_string()) {
    api_service::write_bad_request(
        ctrl, "expected {\"lora_name\":...} (string) in the body");
    return;
  }
  const std::string lora_name = (*j)["lora_name"].get<std::string>();

  // Verify the API-side entry exists BEFORE
  // broadcasting. Broadcasting first and checking afterwards would let a
  // stray name unload real weights on the workers while the API side then
  // reports "adapter not registered" -- the workers and the API registry
  // diverge and nothing is cleaned up.
  const auto registry_req =
      LoRARuntime::instance().registry().lookup(lora_name);
  if (!registry_req.has_value()) {
    write_lora_http_error(ctrl, lora_not_found_error(lora_name));
    return;
  }
  // Route unload to the same model master selected during load. Using the
  // default master here leaves adapters loaded on non-default workers.
  Master* master = master_;
  if (!registry_req->base_model_name.empty()) {
    master = get_model_master(registry_req->base_model_name);
  }
  if (master == nullptr) {
    write_lora_http_error(
        ctrl, lora_internal_error("no master for adapter base model"));
    return;
  }
  const bool broadcast_ok = master->unload_lora_broadcast(lora_name);
  if (!broadcast_ok) {
    write_lora_http_error(
        ctrl, lora_internal_error("unload failed; see server log for details"));
    return;
  }
  // Drop the API-side bookkeeping entry as well: the API process's own
  // registry is what lookup_and_pin resolves against, so keeping the
  // name would route new requests to an adapter whose weights the
  // workers just released. unload marks the entry "unloading" (new
  // lookups fail immediately) and defers the actual erase until the
  // last in-flight pin releases.
  //
  // If the local unload reports false here the workers
  // HAVE already released the weights, so the client-visible end state
  // ("adapter gone") is reached either way. Returning an error would
  // make a retry an unconditional failure loop (the lookup above now
  // rejects the name because unregister marked it unloading/erased).
  // Treat it as idempotent success and log the divergence for operators.
  if (!LoRARuntime::instance().unload(lora_name)) {
    LOG(WARNING) << "[LoRA unload] workers released adapter '" << lora_name
                 << "' but the API-side unload reported false (concurrent "
                    "unload or drain race); treating as idempotent success";
  }
  write_lora_json_response(ctrl, {{"status", "ok"}, {"lora_name", lora_name}});
}

void APIService::ListLoraAdaptersHttp(
    ::google::protobuf::RpcController* controller,
    const proto::HttpRequest* request,
    proto::HttpResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  // Same enabled() guard as the load / unload handlers. On
  // --enable_lora=false deployments an unguarded list returns 200 + []
  // and callers cannot tell "LoRA off" from "no adapters loaded".
  if (!LoRARuntime::instance().enabled()) {
    write_lora_http_error(ctrl, lora_disabled_error());
    return;
  }

  nlohmann::json adapters = nlohmann::json::array();
  for (const auto& req : LoRARuntime::instance().registry().list()) {
    adapters.push_back({{"lora_name", req.lora_name},
                        {"lora_path", req.lora_path},
                        {"base_model_name", req.base_model_name},
                        {"int_id", req.lora_int_id}});
  }
  write_lora_json_response(ctrl, {{"lora_adapters", adapters}});
}

void APIService::LinkP2P(::google::protobuf::RpcController* controller,
                         const proto::P2PLinkRequest* request,
                         proto::Status* response,
                         ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  Master* master = get_model_master(request->model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << request->model_id() << " not found";
    response->set_ok(false);
    return;
  }
  bool status = master->link_p2p(
      {request->remote_addrs().begin(), request->remote_addrs().end()});
  response->set_ok(status);
}

void APIService::LinkP2PHttp(::google::protobuf::RpcController* controller,
                             const proto::HttpRequest* request,
                             proto::HttpResponse* response,
                             ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::P2PLinkRequest>(arena);
  auto resp_pb = google::protobuf::Arena::CreateMessage<proto::Status>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  Master* master = get_model_master(req_pb->model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << req_pb->model_id() << " not found";
    ctrl->SetFailed("Master for model not found");
    return;
  }
  bool status = master->link_p2p(
      {req_pb->remote_addrs().begin(), req_pb->remote_addrs().end()});
  resp_pb->set_ok(status);

  json2pb::Pb2JsonOptions json_options;
  json_options.bytes_to_base64 = false;
  std::string err_msg;
  butil::IOBufAsZeroCopyOutputStream json_output(&ctrl->response_attachment());
  if (!json2pb::ProtoMessageToJson(
          *resp_pb, &json_output, json_options, &err_msg)) {
    LOG(ERROR) << "proto to json failed: " << err_msg;
    return;
  }
}

void APIService::UnlinkP2P(::google::protobuf::RpcController* controller,
                           const proto::P2PLinkRequest* request,
                           proto::Status* response,
                           ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  Master* master = get_model_master(request->model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << request->model_id() << " not found";
    response->set_ok(false);
    return;
  }
  bool status = master->unlink_p2p(
      {request->remote_addrs().begin(), request->remote_addrs().end()});
  response->set_ok(status);
}

void APIService::UnlinkP2PHttp(::google::protobuf::RpcController* controller,
                               const proto::HttpRequest* request,
                               proto::HttpResponse* response,
                               ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (!request || !response || !controller) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::P2PLinkRequest>(arena);
  auto resp_pb = google::protobuf::Arena::CreateMessage<proto::Status>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  std::string error;
  json2pb::Json2PbOptions options;
  butil::IOBuf& buf = ctrl->request_attachment();
  butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
  auto st = json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
  if (!st) {
    ctrl->SetFailed(error);
    LOG(ERROR) << "parse json to proto failed: " << error;
    return;
  }

  Master* master = get_model_master(req_pb->model_id());
  if (master == nullptr) {
    LOG(ERROR) << "Master for model " << req_pb->model_id() << " not found";
    ctrl->SetFailed("Master for model not found");
    return;
  }
  bool status = master->unlink_p2p(
      {req_pb->remote_addrs().begin(), req_pb->remote_addrs().end()});
  resp_pb->set_ok(status);

  json2pb::Pb2JsonOptions json_options;
  json_options.bytes_to_base64 = false;
  std::string err_msg;
  butil::IOBufAsZeroCopyOutputStream json_output(&ctrl->response_attachment());
  if (!json2pb::ProtoMessageToJson(
          *resp_pb, &json_output, json_options, &err_msg)) {
    LOG(ERROR) << "proto to json failed: " << err_msg;
    return;
  }
}

// ============== Async RL training support: Pause/Resume ==============
void APIService::Pause(::google::protobuf::RpcController* controller,
                       const proto::PauseRequest* request,
                       proto::PauseResponse* response,
                       ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  if (!request || !response || !controller) {
    LOG(ERROR) << "Pause: request/response/controller is null";
    return;
  }

  auto* llm_master = dynamic_cast<LLMMaster*>(master_);
  if (!llm_master) {
    LOG(ERROR) << "Master is not an LLMMaster";
    response->set_status("error: not an LLMMaster");
    return;
  }

  const std::string& mode = request->mode();
  llm_master->pause_scheduler(mode);

  response->set_status("paused");
  LOG(INFO) << "Pause completed successfully (mode="
            << (mode.empty() ? "keep" : mode) << ")";
}

void APIService::PauseHttp(::google::protobuf::RpcController* controller,
                           const proto::HttpRequest* request,
                           proto::HttpResponse* response,
                           ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  if (!request || !response || !controller) {
    LOG(ERROR) << "PauseHttp: request/response/controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::PauseRequest>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::PauseResponse>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  // Parse JSON request (if body provided, otherwise use defaults)
  if (ctrl->request_attachment().size() > 0) {
    std::string error;
    json2pb::Json2PbOptions options;
    butil::IOBuf& buf = ctrl->request_attachment();
    butil::IOBufAsZeroCopyInputStream iobuf_stream(buf);
    auto st =
        json2pb::JsonToProtoMessage(&iobuf_stream, req_pb, options, &error);
    if (!st) {
      ctrl->SetFailed(error);
      LOG(ERROR) << "PauseHttp: parse json to proto failed: " << error;
      return;
    }
  }

  // Call Pause
  Pause(controller, req_pb, resp_pb, nullptr);

  // Convert response to JSON
  std::string json_output;
  json2pb::ProtoMessageToJson(*resp_pb, &json_output, nullptr);
  ctrl->response_attachment().append(json_output);
}

void APIService::Resume(::google::protobuf::RpcController* controller,
                        const proto::ResumeRequest* request,
                        proto::ResumeResponse* response,
                        ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  if (!request || !response || !controller) {
    LOG(ERROR) << "Resume: request/response/controller is null";
    return;
  }

  auto* llm_master = dynamic_cast<LLMMaster*>(master_);
  if (!llm_master) {
    LOG(ERROR) << "Master is not an LLMMaster";
    response->set_status("error: not an LLMMaster");
    return;
  }

  llm_master->resume_scheduler();

  response->set_status("running");
  LOG(INFO) << "Resume completed successfully";
}

void APIService::ResumeHttp(::google::protobuf::RpcController* controller,
                            const proto::HttpRequest* request,
                            proto::HttpResponse* response,
                            ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  if (!request || !response || !controller) {
    LOG(ERROR) << "ResumeHttp: request/response/controller is null";
    return;
  }

  auto arena = response->GetArena();
  auto req_pb =
      google::protobuf::Arena::CreateMessage<proto::ResumeRequest>(arena);
  auto resp_pb =
      google::protobuf::Arena::CreateMessage<proto::ResumeResponse>(arena);

  auto ctrl = reinterpret_cast<brpc::Controller*>(controller);

  // Call Resume (no request body needed)
  Resume(controller, req_pb, resp_pb, nullptr);

  // Convert response to JSON
  std::string json_output;
  json2pb::ProtoMessageToJson(*resp_pb, &json_output, nullptr);
  ctrl->response_attachment().append(json_output);
}

void APIService::GetKVCacheSnapshot(
    ::google::protobuf::RpcController* controller,
    const proto::KVCacheSnapshotRequest* request,
    proto::KVCacheSnapshotPage* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr) {
    return;
  }
  static_cast<void>(controller);
  XServiceClient* client = XServiceClient::get_instance();
  // The journal is process-wide. A missing client means this engine cannot
  // return its resident hashes, so fail the snapshot instead of an empty
  // success.
  if (client == nullptr || !client->initialize_done()) {
    response->set_status(proto::KV_SNAPSHOT_STATUS_INVALID_REQUEST);
    response->set_status_message("KV event journal is unavailable");
    return;
  }
  *response = client->get_kv_cache_snapshot(*request);
}

}  // namespace xllm
