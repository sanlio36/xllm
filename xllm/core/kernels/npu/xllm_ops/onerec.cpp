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

#include "core/kernels/npu/xllm_ops/onerec.h"

#include <aclnnop/aclnn_beam_search_group.h>
#include <aclnnop/aclnn_cache_unshared_kv.h>
#include <aclnnop/aclnn_cross_attention.h>
#include <aclnnop/aclnn_select_unshared_kv.h>
#include <aclnnop/aclnn_x_attention.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cmath>
#include <memory>
#include <tuple>
#include <type_traits>

#include "core/kernels/npu/utils.h"

namespace xllm::kernel::npu {
namespace {

// Keep descriptors alive until torch_npu dequeues the command. The generated
// operator declarations also check the ABI at build time.
using TensorHandle = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using ListHandle =
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

TensorHandle descriptor(const torch::Tensor& tensor) {
  aclTensor* handle = nullptr;
  create_acltensor(&handle, tensor);
  return TensorHandle(handle, aclDestroyTensor);
}

ListHandle descriptor(torch::TensorList tensors) {
  std::vector<aclTensor*> handles;
  handles.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    handles.emplace_back(descriptor(tensor).release());
  }
  // aclDestroyTensorList owns and destroys the individual descriptors.
  ListHandle list(aclCreateTensorList(handles.data(), handles.size()),
                  aclDestroyTensorList);
  CHECK(list != nullptr);
  return list;
}

TensorHandle descriptor(std::nullptr_t) {
  return TensorHandle(nullptr, aclDestroyTensor);
}

template <typename T>
T descriptor(T value)
  requires std::is_arithmetic_v<T>
{
  return value;
}

template <typename T>
auto argument(const T& value) {
  if constexpr (std::is_arithmetic_v<T>) {
    return value;
  } else {
    return value.get();
  }
}

template <typename Prepare, typename Execute, typename... Args>
void enqueue(const char* name,
             Prepare prepare,
             Execute execute,
             const torch::Tensor& first,
             const Args&... args) {
  using Descriptors = std::tuple<TensorHandle, decltype(descriptor(args))...>;
  auto descriptors =
      std::make_shared<Descriptors>(descriptor(first), descriptor(args)...);
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  const auto status = std::apply(
      [&](const auto&... handles) {
        return prepare(argument(handles)..., &bytes, &executor);
      },
      *descriptors);
  CHECK_EQ(status, ACL_SUCCESS) << name << ": " << aclGetRecentErrMsg();
  auto workspace = bytes ? torch::empty({static_cast<int64_t>(bytes)},
                                        first.options().dtype(torch::kUInt8))
                         : torch::Tensor();
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  // Release scratch on the allocating stream after enqueue. Retaining a Tensor
  // in the task queue prevents reuse across layers during graph capture.
  // Subsequent users of this allocation on the same stream are ordered.
  void* address = bytes ? workspace.data_ptr() : nullptr;
  at_npu::native::OpCommand command;
  command.Name(name);
  command.SetCustomHandler(
      [descriptors, address, bytes, executor, stream, execute, name]() {
        const auto result = execute(address, bytes, executor, stream);
        CHECK_EQ(result, ACL_SUCCESS) << name << ": " << aclGetRecentErrMsg();
        return result;
      });
  command.Run();
}

void check_onerec_tensor(const torch::Tensor& tensor,
                         const torch::Tensor& reference,
                         const char* name,
                         const char* operation,
                         torch::ScalarType dtype,
                         int64_t rank,
                         bool require_contiguous = true) {
  check_tensor(tensor, name, operation);
  CHECK(tensor.device().type() == torch::DeviceType::PrivateUse1)
      << operation << ": " << name << " must be on NPU";
  CHECK(tensor.device() == reference.device())
      << operation << ": " << name << " must be on the same device";
  CHECK_EQ(tensor.scalar_type(), dtype)
      << operation << ": " << name << " has an unsupported dtype";
  CHECK_EQ(tensor.dim(), rank)
      << operation << ": " << name << " has an unsupported rank";
  CHECK(tensor.layout() == torch::kStrided)
      << operation << ": " << name << " must use a strided layout";
  if (require_contiguous) {
    CHECK(tensor.is_contiguous())
        << operation << ": " << name << " must be contiguous";
  }
}

void check_onerec_fp_tensor(const torch::Tensor& tensor,
                            const torch::Tensor& reference,
                            const char* name,
                            const char* operation,
                            int64_t rank,
                            bool require_contiguous = true) {
  check_tensor(reference, "reference", operation);
  CHECK(reference.scalar_type() == torch::kFloat16 ||
        reference.scalar_type() == torch::kBFloat16)
      << operation << ": attention tensors must use FP16 or BF16";
  check_onerec_tensor(tensor,
                      reference,
                      name,
                      operation,
                      reference.scalar_type(),
                      rank,
                      require_contiguous);
}

void check_onerec_block_table(const torch::Tensor& table,
                              const torch::Tensor& reference,
                              const char* operation) {
  // Unshared cache operators accept [batch] and [batch, 1] mappings.
  check_tensor(table, "block_table", operation);
  CHECK(table.dim() == 1 || (table.dim() == 2 && table.size(1) == 1))
      << operation << ": block_table must have shape [batch] or [batch, 1]";
  check_onerec_tensor(
      table, reference, "block_table", operation, torch::kInt32, table.dim());
}

void check_onerec_decode_step(const torch::Tensor& step,
                              const torch::Tensor& reference,
                              const char* operation) {
  check_onerec_tensor(
      step, reference, "decode_step", operation, torch::kInt32, /*rank=*/1);
  CHECK_EQ(step.numel(), 1) << operation << ": decode_step must be a scalar";
}

}  // namespace

void onerec_cache_unshared_kv(const torch::Tensor& key_cache,
                              const torch::Tensor& value_cache,
                              const torch::Tensor& key,
                              const torch::Tensor& value,
                              const torch::Tensor& block_table,
                              const torch::Tensor& decode_step) {
  constexpr const char* kOperation = "onerec_cache_unshared_kv";
  check_onerec_fp_tensor(
      key_cache, key_cache, "key_cache", kOperation, /*rank=*/5);
  check_onerec_fp_tensor(
      value_cache, key_cache, "value_cache", kOperation, /*rank=*/5);
  check_onerec_fp_tensor(key, key_cache, "key", kOperation, /*rank=*/3);
  check_onerec_fp_tensor(value, key_cache, "value", kOperation, /*rank=*/3);
  CHECK(key_cache.sizes() == value_cache.sizes());
  CHECK(key.sizes() == value.sizes());
  check_onerec_block_table(block_table, key_cache, kOperation);
  check_onerec_decode_step(decode_step, key_cache, kOperation);
  CHECK_EQ(key.size(0), block_table.size(0) * key_cache.size(1));
  CHECK_EQ(key.size(1), key_cache.size(2));
  CHECK_EQ(key.size(2), key_cache.size(4));
  enqueue("aclnnCacheUnsharedKv",
          aclnnCacheUnsharedKvGetWorkspaceSize,
          aclnnCacheUnsharedKv,
          key_cache,
          value_cache,
          key,
          value,
          block_table,
          decode_step,
          key_cache,
          value_cache);
}

torch::Tensor onerec_x_attention(const torch::Tensor& query,
                                 const torch::Tensor& shared_key,
                                 const torch::Tensor& shared_value,
                                 const torch::Tensor& unshared_key,
                                 const torch::Tensor& unshared_value,
                                 const torch::Tensor& block_table,
                                 const torch::Tensor& shared_lengths,
                                 const torch::Tensor& decode_step,
                                 double scale) {
  constexpr const char* kOperation = "onerec_x_attention";
  check_onerec_fp_tensor(query, query, "query", kOperation, /*rank=*/3);
  check_onerec_fp_tensor(
      shared_key, query, "shared_key", kOperation, /*rank=*/3);
  check_onerec_fp_tensor(
      shared_value, query, "shared_value", kOperation, /*rank=*/3);
  check_onerec_fp_tensor(
      unshared_key, query, "unshared_key", kOperation, /*rank=*/5);
  check_onerec_fp_tensor(
      unshared_value, query, "unshared_value", kOperation, /*rank=*/5);
  CHECK(shared_key.sizes() == shared_value.sizes());
  CHECK(unshared_key.sizes() == unshared_value.sizes());
  check_onerec_block_table(block_table, query, kOperation);
  check_onerec_tensor(shared_lengths,
                      query,
                      "shared_lengths",
                      kOperation,
                      torch::kInt32,
                      /*rank=*/1);
  check_onerec_decode_step(decode_step, query, kOperation);
  CHECK_EQ(shared_lengths.numel(), block_table.size(0));
  CHECK_EQ(query.size(0), shared_lengths.numel() * unshared_key.size(1));
  CHECK_EQ(shared_key.size(1), unshared_key.size(2));
  CHECK_EQ(query.size(1) % shared_key.size(1), 0);
  CHECK_EQ(query.size(2), shared_key.size(2));
  CHECK_EQ(query.size(2), unshared_key.size(4));
  CHECK(std::isfinite(scale));
  auto output = torch::empty_like(query);
  enqueue("aclnnXAttention",
          aclnnXAttentionGetWorkspaceSize,
          aclnnXAttention,
          query,
          shared_key,
          shared_value,
          unshared_key,
          unshared_value,
          block_table,
          shared_lengths,
          decode_step,
          /*shared_block_table=*/nullptr,
          scale,
          output);
  return output;
}

torch::Tensor onerec_cross_attention(const torch::Tensor& query,
                                     const torch::Tensor& key,
                                     const torch::Tensor& value,
                                     const torch::Tensor& block_table,
                                     const torch::Tensor& lengths,
                                     double scale) {
  constexpr const char* kOperation = "onerec_cross_attention";
  // CrossAttention declares AutoContiguous for all inputs. Preserve that
  // supported strided-input contract instead of requiring a caller-side copy.
  check_onerec_fp_tensor(query,
                         query,
                         "query",
                         kOperation,
                         /*rank=*/4,
                         /*require_contiguous=*/false);
  check_onerec_fp_tensor(key,
                         query,
                         "key",
                         kOperation,
                         /*rank=*/4,
                         /*require_contiguous=*/false);
  check_onerec_fp_tensor(value,
                         query,
                         "value",
                         kOperation,
                         /*rank=*/4,
                         /*require_contiguous=*/false);
  CHECK(key.sizes() == value.sizes());
  check_onerec_tensor(block_table,
                      query,
                      "block_table",
                      kOperation,
                      torch::kInt32,
                      /*rank=*/2,
                      /*require_contiguous=*/false);
  check_onerec_tensor(lengths,
                      query,
                      "lengths",
                      kOperation,
                      torch::kInt64,
                      /*rank=*/1,
                      /*require_contiguous=*/false);
  CHECK_EQ(block_table.size(0), query.size(0));
  CHECK_EQ(lengths.numel(), query.size(0));
  CHECK_EQ(query.size(2) % key.size(2), 0);
  CHECK_EQ(query.size(3), key.size(3));
  CHECK(std::isfinite(scale));
  auto output = torch::empty_like(query);
  enqueue("aclnnCrossAttention",
          aclnnCrossAttentionGetWorkspaceSize,
          aclnnCrossAttention,
          query,
          key,
          value,
          block_table,
          lengths,
          scale,
          output);
  return output;
}

void beam_search_rec(const torch::Tensor& logprobs,
                     const torch::Tensor& top_tokens,
                     const torch::Tensor& top_logprobs,
                     torch::Tensor& sequence_group,
                     int64_t current_step,
                     torch::Tensor& out_token_ids,
                     torch::Tensor& out_token_index,
                     torch::Tensor& out_log_probs,
                     torch::Tensor& out_beam_count_prefix_sums,
                     torch::Tensor& out_sequence) {
  check_tensor(logprobs, "logprobs", "beam_search_rec");
  check_tensor(top_tokens, "top_tokens", "beam_search_rec");
  check_tensor(top_logprobs, "top_logprobs", "beam_search_rec");
  check_tensor(sequence_group, "sequence_group", "beam_search_rec");
  if (top_tokens.dim() < 2) {
    LOG(FATAL) << "beam_search_rec: top_tokens must be at least 2D, got "
               << top_tokens.sizes();
  }
  const int64_t top_k = top_tokens.size(1);

  enqueue("aclnnBeamSearchGroup",
          aclnnBeamSearchGroupGetWorkspaceSize,
          aclnnBeamSearchGroup,
          logprobs,
          top_tokens,
          top_logprobs,
          sequence_group,
          current_step,
          top_k,
          out_token_ids,
          out_token_index,
          out_log_probs,
          out_beam_count_prefix_sums,
          out_sequence);
}

void select_unshared_kv(const torch::Tensor& beam_index,
                        const std::vector<torch::Tensor>& x_key_block,
                        const std::vector<torch::Tensor>& x_value_block,
                        const torch::Tensor& block_table,
                        const torch::Tensor& group_offset,
                        int64_t decode_step,
                        int64_t beam_size,
                        int64_t layer_num) {
  check_tensor(beam_index, "beam_index", "select_unshared_kv");
  check_tensor(block_table, "block_table", "select_unshared_kv");
  check_tensor(group_offset, "group_offset", "select_unshared_kv");
  for (const auto& t : x_key_block) {
    check_tensor(t, "x_key_block[i]", "select_unshared_kv");
  }
  for (const auto& t : x_value_block) {
    check_tensor(t, "x_value_block[i]", "select_unshared_kv");
  }

  const torch::TensorList key_blocks(x_key_block);
  const torch::TensorList value_blocks(x_value_block);
  enqueue("aclnnSelectUnsharedKV",
          aclnnSelectUnsharedKVGetWorkspaceSize,
          aclnnSelectUnsharedKV,
          beam_index,
          block_table,
          key_blocks,
          value_blocks,
          group_offset,
          decode_step,
          beam_size,
          layer_num,
          key_blocks,
          value_blocks);
}

}  // namespace xllm::kernel::npu
