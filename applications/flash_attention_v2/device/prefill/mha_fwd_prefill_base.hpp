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
    \brief Flash Attention V2 forward prefill: definition of
    xe_fmha_fwd_prefill_base<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "utils/mha_port.hpp"
#if INTEL_TARGET_XE35
#include "device/prefill/mha_fwd_prefill_xe35_mono.hpp"
#endif

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Configuration selection of xe_fmha_fwd_prefill_base<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdPrefillBase;

template <>
struct XeFmhaFwdPrefillBase<64> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

#if !INTEL_TARGET_XE35
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _64>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
#else
    using ShapeQK = Shape<_256, _64, _32>;
    using ShapePV = Shape<_256, _32, _64>;
    using ShapeOut = Shape<_256, _64>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
#endif

    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillBase<72> {
  using Formats = dtype::Bf16Dtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Head size 72 runs on the hdim96 tile (DPAS K-chunks of 16 need a multiple of 16).
    // With BLHD data, K/V heads are read through 64 B-aligned 96-wide
    // windows of the token row (AlignedHeadWindow), which removes the unaligned 144 B head segments
    // and the messages crossing the 72-wide surface edge. Q, O and K/V heads without a window use their
    // own surface with the base moved back to 64 B (fmha_align_head_base), as block 2D requires.
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;

    constexpr int PipelineStages = 2;

    // XeFmhaFwdConfig's default strides, copies and store policy, then AlignedHeadWindow.
    using StrideQKO = Stride<int, _1, int, int>;
    using StrideV = Stride<_1, int, int, int>;
    using StrideScale = Stride<_1, int, int, int>;
    using FMHACausal = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
        PipelineStages, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, cutlass::bfloat16_t,
        /*MMAOperation=*/void, StrideQKO, StrideQKO, StrideV, StrideQKO, StrideScale, StrideScale, StrideScale,
        void, void, void, void, XeStoreCachePolicy::kWT_WB_WB, /*AlignedHeadWindow=*/true>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
        PipelineStages, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, cutlass::bfloat16_t,
        /*MMAOperation=*/void, StrideQKO, StrideQKO, StrideV, StrideQKO, StrideScale, StrideScale, StrideScale,
        void, void, void, void, XeStoreCachePolicy::kWT_WB_WB, /*AlignedHeadWindow=*/true>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillBase<96> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

#if INTEL_TARGET_XE35
// Q tile rows (64, 128 or 256) for causal seq_len_qo from 257 to 2048.
// The 256-row tile halves the K/V reads, the 64-row tile doubles the work-groups but also the K iterations per row:
// it helps when 128-row work-groups fill at most one wave and little KV is cached.
inline int causal_prefill_tile_rows(bool fp8, FmhaFwdArguments const& args, int num_xe_cores) {
  int const q = args.seq_len_qo;
  // The paged API passes the whole KV in seq_len_kv: count the KV before the new tokens as cache.
  int const total_kv = args.seq_len_kv_cache + args.seq_len_kv;
  int const cache = total_kv - std::min(q, args.seq_len_kv);
  int const new_kv = total_kv - cache;
  int64_t const cores = num_xe_cores;
  int64_t const heads = int64_t(args.batch) * args.num_heads_q;
  int64_t const wgs128 = heads * cute::ceil_div(q, 128);
  int64_t const wgs256 = heads * cute::ceil_div(q, 256);
  int64_t const wave128 = 4 * cores;
  // n / ceil_waves(n) is how evenly n work-groups keep the XeCores busy.
  auto ceil_waves = [&](int64_t n) { return (n + cores - 1) / cores; };
  bool const even256 = wgs256 >= cores && 10 * wgs256 >= 9 * cores * ceil_waves(wgs256);
  bool const full256 = 20ll * q >= 17ll * 256 * cute::ceil_div(q, 256);
  if (wgs128 >= 4 * wave128 || (cache >= 2048 && full256 && even256)) {
    return 256;
  }
  bool const one_wave = wgs128 <= wave128;
  if (fp8) {
    if (one_wave && cache == 0) {
      return 64;
    }
    if (one_wave && wgs256 >= cores && wgs256 * ceil_waves(wgs128) >= wgs128 * ceil_waves(wgs256)) {
      return 256;
    }
    return 128;
  }
  bool const little_cache = 10ll * cache < 3ll * (cache + new_kv);
  bool const partial_tile = 10ll * q < 9ll * 128 * cute::ceil_div(q, 128);
  if (2 * wgs128 < wave128 || (one_wave && little_cache)
      || (partial_tile && wgs128 < 2 * wave128 && cache < new_kv)) {
    return 64;
  }
  return 128;
}
#endif

template <>
struct XeFmhaFwdPrefillBase<128> {
#if defined(CUTLASS_FMHA_INTEL_BMG) && !INTEL_TARGET_XE35
  using Formats = dtype::BaseDtypes::Append<dtype::Fp16>;
#else
  using Formats = dtype::BaseDtypes;
#endif

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using QKTileK = std::conditional_t<D::kv_storage_16bit, _64, _128>;

#if !INTEL_TARGET_XE35
    using ShapeQK = Shape<_256, _32, _32>;
    using ShapePV = Shape<_256, _32, _32>;
    using ShapeOut = Shape<_256, _128>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
#else
    using ShapeQK = Shape<_512, _64, QKTileK>;
    using ShapePV = Shape<_512, _64, _64>;
    using ShapeOut = Shape<_512, _128>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

    using ShapeQK_Causal = Shape<_256, _64, QKTileK>;
    using ShapePV_Causal = Shape<_256, _64, _64>;
    using ShapeOut_Causal = Shape<_256, _128>;
    using SubgroupLayoutQK_Causal = Layout<Shape<_16, _1, _1>>;

    // Best-known short-path tile for 64/8 GQA at 128x128 (prefill, TARGET==35).
    using ShapeQK8 = Shape<_64, _32, QKTileK>;
    using ShapePV8 = Shape<_64, _64, _32>;
    using ShapeOut8 = Shape<_64, _128>;
    using SubgroupLayoutQK8 = Layout<Shape<_8, _1, _1>>;
#endif

    constexpr int PipelineStages = 2;

#if defined(CUTLASS_FMHA_INTEL_BMG) && !INTEL_TARGET_XE35
    if constexpr (dtype::is_fp16<D>) {
      // BMG fp16, tuned at Wan 2.2 shapes (40 heads, 8192 to 75600 tokens). 8 Q rows per subgroup:
      // with 16 rows the kernel spills registers and was slower in testing.
      using ShapeQKBmg = Shape<_128, _32, _32>;
      using ShapePVBmg = Shape<_128, _32, _32>;
      using ShapeOutBmg = Shape<_128, _128>;
      using SubgroupLayoutBmg = Layout<Shape<_16, _1, _1>>;
      using FMHABmgNonCausal = XeFmhaFwdConfig<false, false, ShapeQKBmg, ShapePVBmg, ShapeOutBmg, SubgroupLayoutBmg,
          void, 1, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, /*ElementO=*/cute::half_t>;
      // Causal keeps the common BMG tile; only the output element type differs from bf16.
      using FMHABmgCausal = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
          void, PipelineStages, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, /*ElementO=*/cute::half_t>;
      if (args.is_causal) {
        return visit(FMHABmgCausal{});
      }
      return visit(FMHABmgNonCausal{});
    } else {
#endif

#if INTEL_TARGET_XE35
    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal, SubgroupLayoutQK_Causal, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    using FMHACausal8    = XeFmhaFwdConfig<true, false, ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, void, 1, ElementQ, ElementK, ElementV>;
    using FMHANonCausal8 = XeFmhaFwdConfig<false, false, ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, void, 1, ElementQ, ElementK, ElementV>;

    using FMHABf16Mono512  = XeFmhaFwdBf16MonoConfig<16>;
    using FMHABf16Mono1024 = XeFmhaFwdBf16MonoConfig<32>;
    using FMHAFp8Mono512   = XeFmhaFwdFp8MonoConfig<16>;
    using FMHAFp8Mono1024  = XeFmhaFwdFp8MonoConfig<32>;

    using ShapeQK128 = Shape<_128, _64, QKTileK>;
    using ShapePV128 = Shape<_128, _64, _64>;
    using ShapeOut128 = Shape<_128, _128>;
    using SubgroupLayoutQK128 = Layout<Shape<_8, _1, _1>>;

    using FMHACausal128 = XeFmhaFwdConfig<true, false, ShapeQK128, ShapePV128, ShapeOut128, SubgroupLayoutQK128, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using HeadPackedScheduler = MHA_NAMESPACE::kernel::XeFHMAHeadPackedTileScheduler<true, FMHACausal128::SGTileQ>;
    constexpr int PackedTileQ = get<0>(ShapeQK128{});

    // Adaptive smaller Q tile to ensure >=2 waves: if too few WGs with BLK_Q=256,
    // use BLK_Q=128 for more waves and finer scheduling granularity.
    const int num_xe_cores = query_sm_count(*args.queue);
    int num_q_tiles_256 = (args.seq_len_qo + 255) / 256;
    int total_wgs_256 = num_q_tiles_256 * args.num_heads_q * args.batch;
    // These magic numbers are from an empirical fit based on observed performance data.
    bool use_small = (args.seq_len_kv_cache + args.seq_len_kv - 576) * args.num_heads_q <= 11840 ||
                     total_wgs_256 < 2 * num_xe_cores;

    if (args.is_causal) {
      // pack the heads of each KV when seq_len_qo <= 256
      if constexpr (D::kv_storage_16bit || dtype::is_fp8<D>) {
        bool const packs_heads = args.num_heads_q % args.num_heads_kv == 0
            && HeadPackedScheduler::max_heads_per_tile(args.num_heads_q / args.num_heads_kv, PackedTileQ) > 1
            && args.seq_len_qo <= 256
            && HeadPackedScheduler::num_work_groups(args.batch, args.num_heads_q, args.num_heads_kv,
                                                    args.seq_len_qo, PackedTileQ) >= 2 * num_xe_cores;
        if (packs_heads) {
          // fmha-split-label: causal128_headpacked
          return visit(FMHACausal128{}, XeFmhaFwdSchedule<HeadPackedScheduler>{});
        }
        if (args.seq_len_qo > 256 && args.seq_len_qo <= 2048) {
          int const rows = causal_prefill_tile_rows(dtype::is_fp8<D>, args, num_xe_cores);
          if (rows == 64) {
            return visit(FMHACausal8{});
          }
          if (rows == 128) {
            return visit(FMHACausal128{});
          }
          return visit(FMHACausal{});
        }
      }
      if (use_small) {
        return visit(FMHACausal8{});
      }
      if constexpr (dtype::is_bf16<D>) {
        if (xe35_bf16_mono_tile_rows(args, num_xe_cores) == 512) {
          return visit(FMHABf16Mono512{});
        }
      }
      if constexpr (is_same_v<D, dtype::Fp8E4M3>) {
        int const mono_rows = xe35_fp8_mono_tile_rows(args, num_xe_cores);
        if (mono_rows == 1024) {
          return visit(FMHAFp8Mono1024{});
        }
        if (mono_rows == 512) {
          return visit(FMHAFp8Mono512{});
        }
      }
      return visit(FMHACausal{});
    } else {
      if (use_small) {
        return visit(FMHANonCausal8{});
      }
      if constexpr (dtype::is_bf16<D>) {
        int const mono_rows = xe35_bf16_mono_tile_rows(args, num_xe_cores);
        if (mono_rows == 1024) {
          return visit(FMHABf16Mono1024{});
        }
        if (mono_rows == 512) {
          return visit(FMHABf16Mono512{});
        }
      }
      if constexpr (is_same_v<D, dtype::Fp8E4M3>) {
        int const mono_rows = xe35_fp8_mono_tile_rows(args, num_xe_cores);
        if (mono_rows == 1024) {
          return visit(FMHAFp8Mono1024{});
        }
        if (mono_rows == 512) {
          return visit(FMHAFp8Mono512{});
        }
      }
      return visit(FMHANonCausal{});
    }
#else
    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
#endif
#if defined(CUTLASS_FMHA_INTEL_BMG) && !INTEL_TARGET_XE35
    }
#endif
  }
};

template <>
struct XeFmhaFwdPrefillBase<192> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using ShapeQK = Shape<_256, _64, _32>;
    using ShapePV = Shape<_256, _32, _64>;
    using ShapeOut = Shape<_256, _192>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillBase<256> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    constexpr bool kv_storage_16bit = D::kv_storage_16bit;
#if INTEL_TARGET_XE35
    constexpr bool kFp8 = dtype::is_fp8<D>;
#else
    constexpr bool kFp8 = false;
#endif
    using ShapeQK = std::conditional_t<kv_storage_16bit, Shape<_512, _16, _64>,
                    std::conditional_t<kFp8,  Shape<_256, _32, _128>, Shape<_256, _64, _64>>>;
    using ShapePV = std::conditional_t<kv_storage_16bit, Shape<_512, _64, _16>,
                    std::conditional_t<kFp8,  Shape<_256, _128, _32>, Shape<_256, _64, _64>>>;
    using ShapeOut = std::conditional_t<kv_storage_16bit, Shape<_512, _256>, Shape<_256, _256>>;
    using SubgroupLayoutQK = std::conditional_t<kFp8, Layout<Shape<_16, _1, _1>>, Layout<Shape<_32, _1, _1>>>;

#if INTEL_TARGET_XE35
    using ShapeQK_Causal = std::conditional_t<kv_storage_16bit, Shape<_128, _16, _64>, ShapeQK>;
    using ShapePV_Causal = std::conditional_t<kv_storage_16bit, Shape<_128, _64, _16>, ShapePV>;
    using ShapeOut_Causal = std::conditional_t<kv_storage_16bit, Shape<_128, _256>, ShapeOut>;
    using SubgroupLayoutQK_Causal = std::conditional_t<kv_storage_16bit, Layout<Shape<_8, _1, _1>>, SubgroupLayoutQK>;

    using ShapeQKLowWave = std::conditional_t<kv_storage_16bit, Shape<_64, _64, _64>, Shape<_256, _64, _64>>;
    using ShapePVLowWave = std::conditional_t<kv_storage_16bit, Shape<_64, _64, _64>, Shape<_256, _64, _64>>;
    using ShapeOutLowWave = std::conditional_t<kv_storage_16bit, Shape<_64, _256>, Shape<_256, _256>>;
    using SubgroupLayoutQKLowWave = std::conditional_t<kv_storage_16bit, Layout<Shape<_8, _1, _1>>, Layout<Shape<_32, _1, _1>>>;
#else
    using ShapeQK_Causal = ShapeQK;
    using ShapePV_Causal = ShapePV;
    using ShapeOut_Causal = ShapeOut;
    using SubgroupLayoutQK_Causal = SubgroupLayoutQK;
#endif

    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal, SubgroupLayoutQK_Causal, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

#if INTEL_TARGET_XE35
    using FMHABf16D256Mono64  = XeFmhaFwdBf16D256MonoConfig<4>;
    using FMHABf16D256Mono128 = XeFmhaFwdBf16D256MonoConfig<8>;
    using FMHABf16D256Mono256 = XeFmhaFwdBf16D256MonoConfig<16>;
    using FMHABf16D256Mono512 = XeFmhaFwdBf16D256MonoConfig<32>;
    using FMHACausalLowWave    = XeFmhaFwdConfig<true, false, ShapeQKLowWave, ShapePVLowWave, ShapeOutLowWave, SubgroupLayoutQKLowWave, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausalLowWave = XeFmhaFwdConfig<false, false, ShapeQKLowWave, ShapePVLowWave, ShapeOutLowWave, SubgroupLayoutQKLowWave, void, PipelineStages, ElementQ, ElementK, ElementV>;

    int const num_xe_cores = query_sm_count(*args.queue);
    if constexpr (dtype::is_bf16<D>) {
      int const mono_rows = xe35_bf16_d256_mono_tile_rows(args, num_xe_cores);
      if (mono_rows == 512) {
        return visit(FMHABf16D256Mono512{});
      }
      if (mono_rows == 256) {
        return visit(FMHABf16D256Mono256{});
      }
      if (mono_rows == 128) {
        return visit(FMHABf16D256Mono128{});
      }
      if (mono_rows == 64) {
        return visit(FMHABf16D256Mono64{});
      }
    }
    int64_t const original_wgs = ((int64_t(args.seq_len_qo) + 511) / 512) *
        args.num_heads_q * args.batch;
    if (original_wgs <= num_xe_cores) {
      if (args.is_causal) {
        return visit(FMHACausalLowWave{});
      }
      return visit(FMHANonCausalLowWave{});
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    }
    return visit(FMHANonCausal{});
  }
};

template <>
struct XeFmhaFwdPrefillBase<512> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    constexpr bool kv_storage_16bit = D::kv_storage_16bit;
    using ShapeQK = std::conditional_t<kv_storage_16bit, Shape<_256, _16, _64>, Shape<_256, _64, _64>>;
    using ShapePV = std::conditional_t<kv_storage_16bit, Shape<_256, _64, _16>, Shape<_256, _64, _64>>;
    using ShapeOut = Shape<_256, _512>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    }
    return visit(FMHANonCausal{});
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_prefill_base(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillBase<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select, false, true>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
