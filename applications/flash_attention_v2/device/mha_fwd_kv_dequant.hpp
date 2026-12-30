/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ***************************************************************************************************/
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "cute/arch/xe_util.hpp"
#include "device/mha_fwd_dispatch.hpp"
#include "kernel/mha_fwd_kv_dequant.hpp"
#include "kernel/mha_fwd_kernel.hpp"

namespace MHA_NAMESPACE::device::detail {

inline constexpr int kKvDequantQueryThreshold = 1024;
inline constexpr int kKvDequantBf16MinQueryRows = 96;
inline constexpr int kKvDequantMxMinQueryRows = 512;
inline constexpr int64_t kKvDequantMxMinKeyRows = 768;
inline constexpr int64_t kKvDequantMxMinQueryReuse = 6144;
inline constexpr int64_t kKvDequantMxMinQueryReuseDoubled = 4096;
inline constexpr int64_t kKvDequantMaxKeyRows = 65536;

// The pre-pass streams 16-bit K/V: twice the bytes per FLOP of FP8 for the same FLOPs.
// - BF16 MMA (qbf16_kvfp8_e4m3_mmabf16): Xe3p lacks a native FP8 E4M3 -> BF16 fcvt, so
//   pre-converting K/V once wins even for short queries and very long KV.
// - Folded MXFP8 (qfp16_kvmxfp8_e4m3_mmafp16): folding E8M0 block scales into FP16 once
//   removes scale loads and runs plain FP16 DPAS; amortization scales with query rows per KV head.
// - Unscaled FP8 + FP16 MMA (qfp16_kvfp8_e4m3_mmafp16): pays for long query runs, including
//   very long KV on the doubled-rate device; on other devices, very long KV keeps FP8 traffic.
// Explicit modes override these rules.
template <class ElementMma = cutlass::half_t, bool BlockScale = false>
inline FmhaKvDequant fmha_select_kv_dequant(
    int query_rows, int64_t key_rows, bool doubled_rate, FmhaKvDequant requested,
    int gqa_group = 1) {
  if (requested != FmhaKvDequant::kAutomatic) {
    return requested;
  }
  if constexpr (cute::is_same_v<ElementMma, cutlass::bfloat16_t>) {
    return query_rows >= kKvDequantBf16MinQueryRows
        ? FmhaKvDequant::kPrePass : FmhaKvDequant::kInKernel;
  } else if constexpr (BlockScale) {
    int const group = gqa_group > 0 ? gqa_group : 1;
    int64_t const min_reuse = doubled_rate
        ? kKvDequantMxMinQueryReuseDoubled : kKvDequantMxMinQueryReuse;
    bool const enough_reuse = query_rows >= kKvDequantMxMinQueryRows
        && key_rows >= kKvDequantMxMinKeyRows
        && int64_t(query_rows) * group >= min_reuse;
    return enough_reuse ? FmhaKvDequant::kPrePass : FmhaKvDequant::kInKernel;
  } else {
    bool const long_query = query_rows > kKvDequantQueryThreshold;
    bool const within_key_limit = key_rows <= kKvDequantMaxKeyRows;
    return long_query && (within_key_limit || doubled_rate)
        ? FmhaKvDequant::kPrePass : FmhaKvDequant::kInKernel;
  }
}

template <class ElementMma = cutlass::half_t, bool BlockScale = false>
inline bool fmha_use_kv_dequant(FmhaFwdArguments const& args) {
  int64_t const key_rows = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
  bool const doubled_rate = args.queue != nullptr && cute::is_cri_sku1(*args.queue);
  int const gqa_group = args.num_heads_kv > 0 ? args.num_heads_q / args.num_heads_kv : 1;
  return fmha_select_kv_dequant<ElementMma, BlockScale>(
             args.seq_len_qo, key_rows, doubled_rate, args.kv_dequant, gqa_group)
      == FmhaKvDequant::kPrePass;
}

#if INTEL_TARGET_XE35
struct FmhaKvDequantWorkspace {
  DeviceBuffer<uint16_t> k, v;
  DeviceBuffer<int> pages;
  DeviceBuffer<int> pages_before;

  template <class T>
  static void grow(DeviceBuffer<T>& buffer, sycl::queue const& queue, std::size_t count) {
    if (buffer.size() < count) {
      buffer.reset(queue, count);
    }
  }
};

template <class ElementOut, bool ApplyBlockScale>
class FmhaKvDequantOperation : public FmhaFwdOperation {
public:
  FmhaKvDequantOperation(FmhaFwdArguments const& args, int kv_tile_size)
      : args_(args) {
    initialize_(kv_tile_size);
  }

private:
  // Preparation owns and grows the buffers; run() only enqueues kernels.
  void initialize_(int kv_tile_size) {
    auto const& args = args_;
    int const length = args.seq_len_kv_cache + args.seq_len_kv;
    bool const paged = args.page_table != nullptr;
    // Dense tensors pad each sequence to whole KV pages; compact pools reserve one page
    // per page-table slot. Padding is written as zero without reading the source.
    int const sequence_rows = paged ? args.max_pages_per_seq * args.page_size
        : kernel::paged_kv_rows(length, args.page_size > 0 ? args.page_size : kv_tile_size);
    int const rows = args.batch * sequence_rows;
    auto& ws = workspace_;
    FmhaKvDequantWorkspace::grow(ws.k, *args.queue, std::size_t(rows) * args.num_heads_kv * args.head_size_qk);
    FmhaKvDequantWorkspace::grow(ws.v, *args.queue, std::size_t(rows) * args.num_heads_kv * args.head_size_vo);
    if (paged) {
      FmhaKvDequantWorkspace::grow(ws.pages, *args.queue, std::size_t(args.batch) * args.max_pages_per_seq);
    }
    bool const is_varlen = args.cu_seqlens_kv != nullptr;
    if (is_varlen && !(paged && args.kv_pool_rows > 0) && args.batch > 1) {
      FmhaKvDequantWorkspace::grow(ws.pages_before, *args.queue, std::size_t(args.batch));
    }
    params_ = {};
    params_.out_k = ws.k.get();
    params_.out_v = ws.v.get();
    params_.out_pages = ws.pages.get();
    params_.pages_before = ws.pages_before.get();
    auto to_stride32 = [&](FmhaFwdStride const& s) {
      constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
      return kernel::FmhaKvDequantParams::Stride32{
          int(s.seq), int(s.head),
          (args.batch <= 1 && s.batch > kMaxInt) ? 0 : int(s.batch)};
    };
    params_.stride_k = to_stride32(args.stride_k);
    params_.stride_v = to_stride32(args.stride_v);
    params_.cu_seqlens_kv = args.cu_seqlens_kv;
    params_.cu_seqlens_kv_cache = args.cu_seqlens_kv_cache;
    params_.batch = args.batch;
    params_.heads = args.num_heads_kv;
    params_.length = length;
    params_.dim_k = args.head_size_qk;
    params_.dim_v = args.head_size_vo;
    params_.rows = rows;
    params_.page_size = is_varlen
        ? (args.page_size > 0 ? args.page_size : kernel::paged_kv_rows(length, kv_tile_size))
        : args.page_size;
    params_.max_pages = args.max_pages_per_seq;
    params_.pool_rows = args.kv_pool_rows;
    params_.kv_nhd = is_varlen && fmha_is_nhd(args.stride_k, args.num_heads_kv);
    int const source_rows = args.kv_pool_rows > 0 ? args.kv_pool_rows
        : (paged ? kernel::paged_kv_rows(length, args.page_size) : sequence_rows);
    params_.source_scale_rows = kernel::fmha_scale_kv_rows(source_rows);
  }

public:
  FmhaFwdArguments converted_arguments() const {
    auto converted = args_;
    auto const& ws = workspace_;
    bool const paged = args_.page_table != nullptr;
    int64_t const sequence_rows = params_.rows / args_.batch;
    converted.k = ws.k.get();
    converted.v = ws.v.get();
    converted.stride_k = {args_.head_size_qk, (paged ? params_.rows : sequence_rows) * args_.head_size_qk,
        paged ? 0 : args_.num_heads_kv * sequence_rows * args_.head_size_qk};
    converted.stride_v = {args_.head_size_vo, (paged ? params_.rows : sequence_rows) * args_.head_size_vo,
        paged ? 0 : args_.num_heads_kv * sequence_rows * args_.head_size_vo};
    if (paged) {
      converted.page_table = ws.pages.get();
      converted.kv_pool_rows = params_.rows;
    }
    if constexpr (ApplyBlockScale) {
      converted.block_scale_k = nullptr;
      converted.block_scale_v = nullptr;
      converted.descale_k = nullptr;
      converted.descale_v = nullptr;
    }
    return converted;
  }

  void set_attention(std::unique_ptr<FmhaFwdOperation> attention) { attention_ = std::move(attention); }

  void update(FmhaFwdArguments const& args) override {
    args_ = args;
    attention_->update(converted_arguments());
  }

  void run() override {
    auto& queue = *args_.queue;
    // Attention launchers enqueue directly on the queue. In-order queues need no host wait;
    // on other queues finish prior users of this workspace and wait for the pre-pass explicitly.
    if (!queue.is_in_order()) queue.wait();
    auto p = params_;
    p.k = static_cast<uint8_t const*>(args_.k);
    p.v = static_cast<uint8_t const*>(args_.v);
    p.pages = args_.page_table;
    p.cu_seqlens_kv = args_.cu_seqlens_kv;
    p.cu_seqlens_kv_cache = args_.cu_seqlens_kv_cache;
    if constexpr (ApplyBlockScale) {
      p.scale_k = static_cast<uint8_t const*>(args_.block_scale_k);
      p.scale_v = static_cast<uint8_t const*>(args_.block_scale_v);
    }
    auto conversion = kernel::fmha_launch_kv_dequant<ElementOut, ApplyBlockScale>(queue, p);
    if (!queue.is_in_order()) conversion.wait();
    attention_->run();
  }

private:
  FmhaFwdArguments args_;
  FmhaKvDequantWorkspace workspace_;
  kernel::FmhaKvDequantParams params_;
  std::unique_ptr<FmhaFwdOperation> attention_;
};
#endif
} // namespace MHA_NAMESPACE::device::detail
