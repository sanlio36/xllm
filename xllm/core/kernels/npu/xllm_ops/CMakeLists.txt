include(cc_library)

cc_library(
  NAME
    xllm_ops
  HDRS
    xllm_ops_api.h
    ../utils.h
  SRCS
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/replace_token.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/laser_attention.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/top_k_top_p.cpp"
    quant_matmul.cpp
    grouped_matmul.cpp
    moe_grouped_matmul_swiglu_quant.cpp
    moe_init_routing_v3.cpp
    quantize.cpp
    quant_dynamic.cpp
    dequant_swiglu_quant.cpp
    compressor.cpp
    hc_post.cpp
    quant_lightning_indexer.cpp
    lightning_indexer.cpp
    hc_pre_inv_rms.cpp
    hc_pre_sinkhorn.cpp
    hc_pre.cpp
    quant_lightning_indexer_metadata.cpp
    sparse_attn_sharedkv_metadata.cpp
    npu_inplace_partial_rotary_mul.cpp
    scatter_nd_update.cpp
    reshape_and_cache_a5.cpp
    moe_gating_top_k_hash.cpp
    sparse_attn_sharedkv.cpp
    sparse_flash_attention_lse.cpp
    mla_preprocess.cpp
    ../utils.cpp
    npu_mega_chunk_gdn.cpp
    npu_mega_gdn_prefill.cpp
    npu_mega_gdn_decode.cpp
    npu_mega_gdn_mtp_decode.cpp
    layer_norm_fwd.cpp
    gamma_add_rms_norm.cpp
  INCLUDES
    ${PROJECT_SOURCE_DIR}/xllm-kernel
    $ENV{PYTORCH_NPU_INSTALL_PATH}/include/third_party/op-plugin
  DEPS
    :util
    :triton_adapter
    Python::Python
    torch_npu
    gflags::gflags
    nlohmann_json::nlohmann_json
    opapi_nn
    ${NPU_RUNTIME_SO}
    spdlog::spdlog
)

if(ENABLE_ONEREC)
  set(ONEREC_OPP_PATH "$ENV{ASCEND_OPP_PATH}/vendors/custom_xllm_math"
      CACHE PATH "Installed OneRec ACLNN vendor directory")
  foreach(op beam_search_group cache_unshared_kv cross_attention select_unshared_kv x_attention)
    if(NOT EXISTS "${ONEREC_OPP_PATH}/op_api/include/aclnnop/aclnn_${op}.h")
      message(FATAL_ERROR "Missing aclnn_${op}.h; set ONEREC_OPP_PATH to a OneRec-enabled vendor")
    endif()
  endforeach()
  find_library(ONEREC_OP_API cust_opapi PATHS "${ONEREC_OPP_PATH}/op_api/lib"
               NO_DEFAULT_PATH REQUIRED)
  target_sources(xllm_ops PRIVATE onerec.cpp)
  target_include_directories(xllm_ops SYSTEM PRIVATE "${ONEREC_OPP_PATH}/op_api/include")
  target_link_libraries(xllm_ops PUBLIC "${ONEREC_OP_API}")
endif()
