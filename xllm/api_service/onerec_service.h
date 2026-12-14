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

namespace brpc {
class Controller;
}
namespace google::protobuf {
class Closure;
}
namespace xllm {
class OneRecMaster;

namespace api_service {
void serve_onerec(OneRecMaster& master,
                  brpc::Controller* controller,
                  google::protobuf::Closure* done);
}  // namespace api_service
}  // namespace xllm
