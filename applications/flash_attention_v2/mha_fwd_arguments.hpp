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
/*! \file
    \brief Arguments of the Xe FMHA forward device layer.

    FmhaFwdArguments fully describes one call: problem shape, attention parameters and
    caller-owned device buffers. Internal workspaces are owned by the API.
*/
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <sycl/sycl.hpp>

#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

// Element strides of the sequence, head and batch modes; the head-dim mode is contiguous.
struct FmhaFwdStride {
  int64_t seq = 0;
  int64_t head = 0;
  int64_t batch = 0;
};

// K/V conversion selection for fixed-length mixed-precision prefill
// (qfp16_kvfp8_e4m3_mmafp16, qfp16_kvmxfp8_e4m3_mmafp16, qbf16_kvfp8_e4m3_mmabf16).
// Other formats, variable-length prefill and decode ignore this policy.
enum class FmhaKvDequant { kAutomatic, kInKernel, kPrePass };

// Complete description of one FMHA forward call.
//
// Naming: the operands are q, k, v and o; a field about one of them ends in _q, _k, _v or _o,
// and in _kv / _qk / _qo / _vo when it is shared by both operands. Every pointer is a
// caller-owned device pointer on the device of `queue`.
struct FmhaFwdArguments {
  FmhaKvDequant kv_dequant = FmhaKvDequant::kAutomatic;
  // Data format. An empty dtype_q selects the first format built in; an empty dtype_kv
  // means K/V use dtype_q. For bf16 Q with fp8_e4m3 K/V, mma_dtype ("bf16" or
  // "fp8_e4m3"/"fp8"; empty defaults to "bf16") selects the MMA compute type.
  std::string dtype_q;
  std::string dtype_kv;
  std::string mma_dtype;

  // Problem shape. Variable-length problems give the maximum sequence lengths.
  int batch = 0;
  int num_heads_q = 0;
  int num_heads_kv = 0;
  int seq_len_qo = 0;
  // New KV rows, appended after seq_len_kv_cache cached rows.
  int seq_len_kv = 0;
  int seq_len_kv_cache = 0;
  int head_size_qk = 0;
  int head_size_vo = 0;

  bool is_causal = false;
  // Sliding window of a causal call: a query sees itself and the window_left KV rows before it.
  // -1 is unbounded. A window needs is_causal; the kernels apply it only through the causal mask.
  // The last query sits on the last KV row, whose key it sees. Without new KV rows (seq_len_kv == 0,
  // e.g. the caller appended the current token to the cache first) that is the last cached row.
  int window_left = -1;
  float softmax_scale = 1.f;

  // Opt-in Schraudolph exponent-field approximation for the fp8 softmax P producer.
  // Honoured by base/varlen prefill entry points when Q, K and V are all fp8
  // e4m3/e5m2; ignored silently otherwise. These entry points instantiate both
  // variants for eligible formats; false selects the native-exp2 variant.
  bool fast_exp = false;

  // Operands with the element strides of their sequence, head and batch modes. Kernel selection
  // reads the layout from the Q strides: NHD (BLHD) when stride.seq >= heads * stride.head, HND
  // (BHLD) otherwise. With num_heads_q == 1 and seq_len_qo == 1 both layouts address the same
  // Q memory, and the K strides decide instead.
  void const* q = nullptr;
  void const* k = nullptr;
  void const* v = nullptr;
  void* o = nullptr;
  FmhaFwdStride stride_q, stride_k, stride_v, stride_o;

  // Per-tensor dequantization scales: one fp32 each, null means 1.
  float const* descale_q = nullptr;
  float const* descale_k = nullptr;
  float const* descale_v = nullptr;
  // Block-scale factors of block-scaled (MX) formats (E8M0, one per 32 elements). For fixed-length
  // paged KV with page_table != nullptr and kv_pool_rows > 0, K/V scales use global pool rows and
  // carry no batch mode: block_scale_k [num_heads_kv, ceil(head_size_qk / 32), R],
  // block_scale_v [num_heads_kv, R / 32, head_size_vo], R = round_up(kv_pool_rows, 64).
  // Fixed-length non-pooled scales instead have a leading batch mode and use
  // R = round_up(ceil(L / page_size) * page_size, 64), L = seq_len_kv_cache + seq_len_kv, i.e. one
  // sequence's KV rows padded to whole pages (page_size 0 means round_up(L, KV tile size)).
  // Varlen scales pack all sequences with no batch mode, R = round_up(total pages * page_size, 64).
  void const* block_scale_q = nullptr;
  void const* block_scale_k = nullptr;
  void const* block_scale_v = nullptr;

  // Variable length: cumulative sequence lengths with batch + 1 entries.
  // cu_seqlens_kv_cache may be null when no sequence has a KV cache.
  // The Q strides select the layout as above; only the BLHD (NHD) varlen kernels accept NHD
  // data. Varlen kernels pack each sequence in that layout (K/V padded to whole pages) and
  // rebuild the K/V/O strides from it, so a call whose K/V/O strides describe the other layout
  // is rejected (unset strides, and strides of a one-head or one-row tensor, fit both).
  int const* cu_seqlens_q = nullptr;
  int const* cu_seqlens_kv = nullptr;
  int const* cu_seqlens_kv_cache = nullptr;
  // Decode varlen only: batch KV lengths read directly. Replaces cu_seqlens_kv when set.
  int const* seqused_kv = nullptr;

  // Paged KV. A page_size of 0 selects one page covering the complete KV sequence.
  // Paged KV requires the page size to be the selected kernel's minimum page rows (the KV tile size,
  // or 64 for tiles whose subgroup K/V slices fit in 64 rows) times a power of two.
  int page_size = 0;
  // Row-major [batch, max_pages_per_seq] page ids.
  int const* page_table = nullptr;
  int max_pages_per_seq = 0;
  // KV rows of the whole physical pool that page ids index into.
  int kv_pool_rows = 0;

  // Queue the call runs on; the device memory the API allocates internally (paging metadata,
  // workspace) lives on its device and in its context.
  sycl::queue* queue = nullptr;
  // Optional sink for the reason a call was rejected; not written when null.
  std::string* error_message = nullptr;
};

// Most rows one block-2D load surface addresses.
inline constexpr int kFmhaMaxBlock2DRows = (1 << 24) - 1;

inline bool fmha_valid_softmax_scale(float scale) {
  return std::isfinite(scale) && scale > 0.0f;
}

inline bool fmha_kv_length_fits(FmhaFwdArguments const& args, int tile_rows = 0) {
  int64_t const total = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
  return total >= 0 && total + std::max(args.page_size, tile_rows) <= std::numeric_limits<int>::max();
}

// Role partitioning and work-stealing schedule for the single-kernel PD-mixed attention launch.
enum class FmhaPdMixedSchedule {
  // Selects static partitioning, split-KV or work-stealing based on the workload balance.
  kAutomatic,
  // 2 * sm_count WGs: 1:1 Decode:Prefill static zero-atomic partition.
  kStaticBalanced,
  // 8-SG: 3 * sm_count WGs (1:2 D:P static); 16-SG: 2 * sm_count WGs (1:1 D:P static).
  kStaticPrefillHeavy,
  // 8-SG: 4 * sm_count WGs; 16-SG: 2 * sm_count WGs. Both start 1:3 D:P with D -> P stealing.
  kStealDecodeToPrefill,
  // 8-SG: 4 * sm_count WGs (1:1 D:P); 16-SG: 2 * sm_count WGs (1:1 D:P); bidirectional stealing.
  kStealBidirectional,
  // Short causal BF16 d256: one WG per Mono tile and 4-8 decode WGs per batch/KV head.
  kStaticSplitKV
};

// Prefill mainloop backend selected inside the unified PD-mixed kernel.
enum class FmhaPdMixedPrefillMode {
  kAutomatic,
  kMono,
  kCute
};

// Complete description of one single-kernel Prefill + Decode mixed attention call.
// Both prefill and decode execute concurrently inside one unified 8-SG or 16-SG/WG kernel on a
// single in-order queue (prefill.queue when set, otherwise decode.queue).
struct FmhaFwdPdMixedArguments {
  FmhaFwdArguments prefill;
  FmhaFwdArguments decode;
  FmhaPdMixedSchedule schedule = FmhaPdMixedSchedule::kAutomatic;
  FmhaPdMixedPrefillMode prefill_mode = FmhaPdMixedPrefillMode::kAutomatic;
  // Optional sink for the reason a call was rejected; not written when null.
  std::string* error_message = nullptr;
};

} // namespace MHA_NAMESPACE::device
