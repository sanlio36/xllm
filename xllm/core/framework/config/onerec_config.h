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

#include <cstdint>
#include <nlohmann/json_fwd.hpp>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {
class OneRecConfig final {
 public:
  static OneRecConfig& get_instance();
  void initialize();
  void append_config_json(nlohmann::ordered_json& config_json) const;
  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "ONEREC OPTIONS",
        {"beam_width",
         "max_decode_rounds",
         "rec_worker_max_concurrency",
         "enable_multistream_perf_mode",
         "enable_onerec_prefill_acl_graph",
         "onerec_graph_max_batch_size",
         "enable_onerec_multistream_core_split",
         "onerec_multistream_core_ratio",
         "enable_rec_prefill_only",
         "enable_constrained_decoding",
         "enable_output_sku_logprobs",
         "enable_convert_tokens_to_item"}};
    return kOptionCategory;
  }
  PROPERTY(int32_t, beam_width) = 256;
  PROPERTY(int32_t, max_decode_rounds) = 3;
  PROPERTY(int32_t, rec_worker_max_concurrency) = 4;
  PROPERTY(bool, enable_multistream_perf_mode) = true;
  PROPERTY(bool, enable_onerec_prefill_acl_graph) = true;
  PROPERTY(int32_t, onerec_graph_max_batch_size) = 4;
  PROPERTY(bool, enable_onerec_multistream_core_split) = false;
  PROPERTY(double, onerec_multistream_core_ratio) = 0.5;
  PROPERTY(bool, enable_rec_prefill_only) = false;
  PROPERTY(bool, enable_constrained_decoding) = false;
  PROPERTY(bool, enable_output_sku_logprobs) = false;
  PROPERTY(bool, enable_convert_tokens_to_item) = false;
};
}  // namespace xllm
