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
    \brief Dispatch eligibility and configuration of the BLHD flat decode kernel: the config
    plays the role of XeFmhaFwdConfig for the dispatch `select()` functions.
*/
#pragma once

#include "cutlass/cutlass.h"

#if INTEL_TARGET_XE35

#include <memory>

#include "mha_fwd_arguments.hpp"
#include "device/mha_fwd_dispatch.hpp"
#include "device/decode/mha_fwd_decode_blhd_flat.hpp"

namespace MHA_NAMESPACE::device::detail {

inline bool fmha_blhd_flat_packed_strides(FmhaFwdArguments const& args, int dim) {
  if (args.stride_k.head != dim || args.stride_k.seq != args.num_heads_kv * dim) return false;
  if ((args.stride_v.head != 0 || args.stride_v.seq != 0) &&
      (args.stride_v.head != dim || args.stride_v.seq != args.num_heads_kv * dim)) return false;
  if (args.stride_q.head != 0 && args.stride_q.head != dim) return false;
  if (args.stride_o.head != 0 && args.stride_o.head != dim) return false;
  return true;
}

inline bool fmha_blhd_flat_decode_common_eligible(
    FmhaFwdArguments const& args, int dim, bool require_paged) {
  // The flat kernel has no sliding-window variant.
  if (args.window_left >= 0) return false;
  if (!fmha_blhd_layout(args)) return false;
  if (args.batch < 16) return false;
  if (args.seq_len_qo != 1) return false;
  if (args.head_size_qk != dim || args.head_size_vo != dim) return false;
  if (require_paged) {
    if (args.page_size < 64 || args.page_size % 64 != 0) return false;
  } else if (args.page_size > 0 && (args.page_size < 64 || args.page_size % 64 != 0)) {
    return false;
  }
  int const kv_len = args.seq_len_kv + args.seq_len_kv_cache;
  if (kv_len < 512) return false;
  if (args.num_heads_kv <= 0 || args.num_heads_q % args.num_heads_kv != 0) return false;
  return fmha_blhd_flat_packed_strides(args, dim);
}

inline bool fmha_blhd_flat_decode_eligible(FmhaFwdArguments const& args) {
  if (args.is_causal && args.seq_len_kv > 1) return false;
  if (!fmha_blhd_flat_decode_common_eligible(args, 256, /*require_paged=*/false)) return false;
  int const g = args.num_heads_q / args.num_heads_kv;
  // Flat loses to the packed BLHD kernel when batch * kv_len is small and wins only above a per-shape threshold.
  int64_t const tokens = int64_t(args.batch) * (args.seq_len_kv + args.seq_len_kv_cache);
  if (args.num_heads_kv == 4 && g == 4) return tokens >= 100000;
  if (args.num_heads_kv == 4 && g == 16) return tokens >= 500000;
  if (args.num_heads_kv == 2 && g == 8) return args.batch >= 32 && tokens >= 250000;
  return false;
}

// bf16 Q + bf16 KV flat (hdim 256), vs the packed / persistent NHD paths:
// G = 4 is faster everywhere; G = 8 is faster at batch >= 64 and at batch 32 from KV ~4000
// but slower at batch 16; G = 16 stays on the persistent NHD kernel (flat is slower).
inline bool fmha_blhd_flat_bf16kv_eligible(FmhaFwdArguments const& args) {
  if (args.is_causal && args.seq_len_kv > 1) return false;
  if (!fmha_blhd_flat_decode_common_eligible(args, 256, /*require_paged=*/false)) return false;
  int const g = args.num_heads_q / args.num_heads_kv;
  int const kv_len = args.seq_len_kv + args.seq_len_kv_cache;
  if (args.num_heads_kv == 4 && g == 4) return true;
  if (args.num_heads_kv == 2 && g == 8) return args.batch >= 64 || (args.batch >= 32 && kv_len >= 4000);
  return false;
}

// Varlen (paged) decode: bf16 Q + fp8 KV on the bf16 MMA, Hkv 4 / GQA 4, batch >= 32, max KV >= 8000: faster with
// uniform lengths and with random ones, but slower when random lengths average ~4000 (only the max is visible).
inline bool fmha_blhd_flat_varlen_mmabf16_eligible(FmhaFwdArguments const& args) {
  if (args.cu_seqlens_q == nullptr || args.cu_seqlens_kv == nullptr) return false;
  if (args.is_causal && args.seq_len_kv > 1) return false;
  if (!fmha_blhd_flat_decode_common_eligible(args, 256, /*require_paged=*/true)) return false;
  return args.num_heads_kv == 4 && args.num_heads_q == 4 * args.num_heads_kv && args.batch >= 32 &&
         args.seq_len_kv + args.seq_len_kv_cache >= 8000;
}

// bf16 MMA flat: the K/V fp8 -> bf16 conversion is repeated by each of the G / 4 query subgroups, so only G = 4 wins
// (G = 8 and G = 16 are slower than packed). At G = 4 it wins from KV ~4000.
inline bool fmha_blhd_flat_bf16_decode_eligible(FmhaFwdArguments const& args) {
  if (args.is_causal && args.seq_len_kv > 1) return false;
  if (!fmha_blhd_flat_decode_common_eligible(args, 256, /*require_paged=*/false)) return false;
  return args.num_heads_kv == 4 && args.num_heads_q == 4 * args.num_heads_kv &&
         args.seq_len_kv + args.seq_len_kv_cache >= 4000;
}

template <int Hkv, int G, int D = 256, class ElementQ = cutlass::bfloat16_t, bool Bf16Mma = false,
          bool KvBf16 = false>
struct XeFmhaFwdBlhdFlatDecodeConfig {
  using TileConfiguration = XeFmhaFwdBlhdFlatDecodeConfig;
  static constexpr int kKvTileSize = blhd_flat::kTileK;
  static constexpr bool kDisableGqaKVPrefetch = true;
  static constexpr bool kKvDequantEnabled = false;
  static constexpr bool kKvDequantOnly = false;
  static constexpr bool kFullFp8Qkv = false;
  struct Traits {
    static constexpr bool kGqaFusion = true;
  };

  template <bool isVarLen, class Scheduler, bool DisableGqaKVPrefetch = true,
            bool BlhdLayout = true, bool PagedKVOnly = false,
            bool DisableSplitKVPrefetch = false, bool DecodeVarLen = false,
            bool FastExp = false>
  static cutlass::Status make_operation(FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation) {
    // fast_exp is not implemented for the flat decode kernel.
    if constexpr (FastExp) return cutlass::Status::kErrorNotSupported;
    // This launcher does not go through XeFmhaFwdLauncher's window check.
    if (args.window_left >= 0) {
      return fmha_reject(args, "BLHD flat decode has no sliding-window variant",
                         cutlass::Status::kErrorNotSupported);
    }
    auto op = std::make_unique<blhd_flat::BlhdFlatDecodeOperation<Hkv, G, D, ElementQ, isVarLen, Bf16Mma, KvBf16>>();
    cutlass::Status status = op->initialize(args);
    if (status != cutlass::Status::kSuccess) return status;
    operation = std::move(op);
    return cutlass::Status::kSuccess;
  }
};

} // namespace MHA_NAMESPACE::device::detail

#endif // INTEL_TARGET_XE35
