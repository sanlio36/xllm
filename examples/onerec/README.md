# OneRec on Ascend NPU

This optional backend runs a OneRec encoder/decoder checkpoint on one visible
NPU. It generates three-level semantic IDs (SIDs) with classic beam search.
The tested configuration is OneRec 3B on Ascend A3, beam width 256, BF16
activations, and either BF16 or W8A8 expert weights.

## Build

Follow the [Ascend build prerequisites](../../docs/src/content/docs/en/hardware/ascend_npu.md)
and activate the CANN, ATB, and matching torch_npu environments. Install a
OneRec ACLNN vendor that provides BeamSearchGroup, CacheUnsharedKv,
CrossAttention, SelectUnsharedKv, XAttention and their device implementations.
The build checks the five ACLNN headers and libcust_opapi.so. It does not
install the vendor. Make sure CANN can discover the same vendor at runtime.

```bash
export ONEREC_OPP_PATH="${ASCEND_OPP_PATH}/vendors/custom_xllm_math"
export CMAKE_ARGS="-DENABLE_ONEREC=ON -DONEREC_OPP_PATH=${ONEREC_OPP_PATH}"
python setup.py build --device npu
```

The default build leaves ENABLE_ONEREC off. For a direct CMake build, pass the
same two definitions with USE_NPU enabled and build the xllm target.

## Run

Set XLLM_BINARY to the built server and MODEL_PATH to a checkpoint directory
with `model_type: onerec` and `torch_dtype: bfloat16` in config.json.

```bash
export LD_LIBRARY_PATH="${ONEREC_OPP_PATH}/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=1 OMP_NUM_THREADS=12
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export INF_NAN_MODE_FORCE_DISABLE=1
"$XLLM_BINARY" --model="$MODEL_PATH" --model_id=t5_01B --backend=rec \
  --port=9438 --ep_size=1 --dp_size=1 --max_tokens_per_batch=20000 \
  --max_seqs_per_batch=20 --beam_width=256 --max_decode_rounds=3 \
  --enable_schedule_overlap=false --enable_chunked_prefill=false \
  --enable_prefix_cache=false --rec_worker_max_concurrency=4 \
  --enable_multistream_perf_mode=true --enable_graph=true \
  --enable_onerec_prefill_acl_graph=true --onerec_graph_max_batch_size=4
```

In another shell, send either encoder token IDs or embeddings:

```bash
curl -sS http://127.0.0.1:9438/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"t5_01B","token_ids":[1,2,3],"max_tokens":3,"beam_width":256}'
```

For embeddings, replace `token_ids` with `input_tensors`. Supply one
`sparse_embedding` and optionally one `decoder_context_embedding`. Each tensor
has `name`, `data_type: "FLOAT"`, `shape: [length, hidden_size]` and a flat,
row-major array of finite numbers in `contents.fp32_contents`. Example 3B
shapes are [68, 2048] and [3, 2048], respectively. Without decoder context
the server uses the configured BOS token.

Read `output_tensors` named `rec_result` as an INT32 matrix of shape
[beam_width, 3] in `contents.int_contents`. Row i corresponds to the cumulative
log probability in `choices[i].logprobs.token_logprobs[0]`, in descending
score order. The endpoint is non-streaming. If supplied, `n` and `best_of`
must be 1, and `num_return_sequences` must match the configured beam width.

## Execution and reproducibility

- Keep `--enable_multistream_perf_mode=true` (default) for one request per
  stream. The streams share weights but have separate KV caches and graph
  inputs. When disabled, dynamic batching can change MoE rounding and beam
  membership. Use `--max_seqs_per_batch=1` to prevent grouping in that mode.
- Graph capture is lazy, keyed by input lengths and kinds, with up to four
  graphs per stream and sixteen total. Uncached shapes beyond the budget run
  eagerly. Set `--enable_onerec_prefill_acl_graph=false` for decode-only
  capture, or `--enable_graph=false` for eager execution.
- To limit resources per stream, set `--enable_onerec_multistream_core_split=true`
  and `--onerec_multistream_core_ratio=0.5`. This sets stream limits without
  changing thread-level operator tiling. It does not reserve disjoint cores.
- Only unconstrained SID generation is supported. Leave prefill-only mode,
  constrained decoding, SKU log probabilities and item conversion disabled.
