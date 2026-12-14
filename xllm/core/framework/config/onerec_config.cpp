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

#include "core/framework/config/onerec_config.h"

#include <gflags/gflags.h>

#include "core/framework/config/config_utils.h"

DEFINE_int32(beam_width, 256, "Number of candidate SIDs retained per step.");
DEFINE_int32(max_decode_rounds, 3, "Number of SID levels. Must be 3.");
DEFINE_int32(rec_worker_max_concurrency,
             4,
             "Number of independent NPU streams (1 to 16).");
DEFINE_bool(enable_multistream_perf_mode,
            true,
            "Run one request per stream to stabilize beam scores.");
DEFINE_bool(enable_onerec_prefill_acl_graph,
            true,
            "Include encoder and decoder prefill in graph replay.");
DEFINE_int32(onerec_graph_max_batch_size,
             4,
             "Largest request batch eligible for graph capture.");
DEFINE_bool(enable_onerec_multistream_core_split,
            false,
            "Limit stream resources without changing thread-level tiling.");
DEFINE_double(
    onerec_multistream_core_ratio,
    0.5,
    "Fraction of Cube and Vector cores per limited stream in (0, 1].");
DEFINE_bool(enable_rec_prefill_only,
            false,
            "Legacy compatibility option. Must be false for SID generation.");
DEFINE_bool(enable_constrained_decoding,
            false,
            "Legacy compatibility option. Must be false for SID generation.");
DEFINE_bool(enable_output_sku_logprobs,
            false,
            "Legacy compatibility option. Must be false for SID generation.");
DEFINE_bool(enable_convert_tokens_to_item,
            false,
            "Legacy compatibility option. Must be false for SID generation.");

namespace xllm {
OneRecConfig& OneRecConfig::get_instance() {
  static OneRecConfig config;
  return config;
}

void OneRecConfig::initialize() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(beam_width);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_decode_rounds);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(rec_worker_max_concurrency);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_multistream_perf_mode);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_onerec_prefill_acl_graph);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(onerec_graph_max_batch_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_onerec_multistream_core_split);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(onerec_multistream_core_ratio);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_rec_prefill_only);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_constrained_decoding);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_output_sku_logprobs);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_convert_tokens_to_item);
  if (const auto& parsed = config::get_parsed_json_config()) {
    const auto& json = *parsed;
    XLLM_CONFIG_ASSIGN_FROM_JSON(beam_width);
    XLLM_CONFIG_ASSIGN_FROM_JSON(max_decode_rounds);
    XLLM_CONFIG_ASSIGN_FROM_JSON(rec_worker_max_concurrency);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_multistream_perf_mode);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_onerec_prefill_acl_graph);
    XLLM_CONFIG_ASSIGN_FROM_JSON(onerec_graph_max_batch_size);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_onerec_multistream_core_split);
    XLLM_CONFIG_ASSIGN_FROM_JSON(onerec_multistream_core_ratio);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_rec_prefill_only);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_constrained_decoding);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_output_sku_logprobs);
    XLLM_CONFIG_ASSIGN_FROM_JSON(enable_convert_tokens_to_item);
  }
}

void OneRecConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const OneRecConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, beam_width);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_decode_rounds);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, rec_worker_max_concurrency);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_multistream_perf_mode);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_onerec_prefill_acl_graph);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, onerec_graph_max_batch_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_onerec_multistream_core_split);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, onerec_multistream_core_ratio);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_rec_prefill_only);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_constrained_decoding);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_output_sku_logprobs);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_convert_tokens_to_item);
}
}  // namespace xllm
