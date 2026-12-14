include(proto_library)

if(ENABLE_ONEREC)
  set(ONEREC_PROTO onerec.proto)
endif()

proto_library(
  NAME
    xllm_proto
  SRCS
    cache_dit.proto
    tensor.proto
    common.proto
    completion.proto
    ${ONEREC_PROTO}
    sample.proto
    chat.proto
    multimodal.proto
    embedding.proto
    rerank.proto
    models.proto
    worker.proto
    kv_cache.proto
    model_execution.proto
    dit.proto
    disagg_pd.proto
    xllm_service.proto
    xservice.proto
    image_generation.proto
    audio_generation.proto
    audio_transcription.proto
    video_generation.proto
    mooncake_transfer_engine.proto
    anthropic.proto
    model_memory_dist.proto
)
