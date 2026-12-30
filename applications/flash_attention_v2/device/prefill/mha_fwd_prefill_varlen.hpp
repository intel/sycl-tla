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
    \brief Flash Attention V2 forward prefill (variable sequence length): definition of
    xe_fmha_fwd_prefill_varlen<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/prefill/mha_fwd_prefill_mixed_precision.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Configuration selection of xe_fmha_fwd_prefill_varlen<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdPrefillVarlen;

template <>
struct XeFmhaFwdPrefillVarlen<64> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;

    constexpr bool kMixed = dtype::is_qfp16_kvfp8_mmafp16<D>;
#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<64, D>(args, visit);
      }
    }
#endif
    // Keep 128x64x32 on varlen d64: on Xe35 CRI, 256x64x32 + varlen cu_seqlens arithmetic
    // reduces subgroup occupancy relative to 128x64x32.
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _64>;
    using SubgroupLayoutQK = std::conditional_t<kMixed, Layout<Shape<_16, _1, _1>>, Layout<Shape<_8, _1, _1>>>;

    constexpr int PipelineStages = 2;

    using BaseCausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                       void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using BaseNonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                          void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHACausal = std::conditional_t<kMixed, XeFmhaFwdPrefillMmaOpts<BaseCausal, D>, BaseCausal>;
    using FMHANonCausal = std::conditional_t<kMixed, XeFmhaFwdPrefillMmaOpts<BaseNonCausal, D>, BaseNonCausal>;
    if (args.is_causal)
      return visit(FMHACausal{});
    return visit(FMHANonCausal{});
  }
};

template <>
struct XeFmhaFwdPrefillVarlen<72> {
  using Formats = dtype::Bf16Dtypes;

  // Calls `visit(Config{}[, Schedule{}])` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Head size 72 runs on the hdim96 tile (DPAS K-chunks of 16 need a multiple of 16; 80 was
    // measured slower than 96). With BLHD data, K/V heads are read through 64 B-aligned 96-wide
    // windows of the token row (AlignedHeadWindow), which removes the unaligned 144 B head segments
    // and the messages crossing the 72-wide surface edge. Q, O and K/V heads without a window use their
    // own surface with the base moved back to 64 B (fmha_align_head_base), as block 2D requires.
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;

    constexpr int PipelineStages = 2;

    // XeFmhaFwdConfig's default strides, copies and store policy, then AlignedHeadWindow.
    using StrideQKO = FmhaStrideQKO;
    using StrideV = FmhaStrideV;
    using StrideScale = FmhaStrideV;
    using FMHACausal = XeFmhaFwdConfig<true, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
        PipelineStages, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, cutlass::bfloat16_t,
        /*MMAOperation=*/void, StrideQKO, StrideQKO, StrideV, StrideQKO, StrideScale, StrideScale, StrideScale,
        void, void, void, void, XeStoreCachePolicy::kWT_WB_WB, /*AlignedHeadWindow=*/true>;
    using FMHANonCausal = XeFmhaFwdConfig<false, false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
        PipelineStages, ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false, cutlass::bfloat16_t,
        /*MMAOperation=*/void, StrideQKO, StrideQKO, StrideV, StrideQKO, StrideScale, StrideScale, StrideScale,
        void, void, void, void, XeStoreCachePolicy::kWT_WB_WB, /*AlignedHeadWindow=*/true>;
    // BLHD data runs the varlen kernel of BLHD ([tokens, heads, head size]) Q/K/V/O.
    using BlhdSchedule = XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,
                                           /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>;

    if (fmha_blhd_layout(args)) {
      if (args.is_causal) {
        // fmha-split-label: blhd_causal
        return visit(FMHACausal{}, BlhdSchedule{});
      }
      // fmha-split-label: blhd_noncausal
      return visit(FMHANonCausal{}, BlhdSchedule{});
    }
    if (args.is_causal)
      return visit(FMHACausal{});
    return visit(FMHANonCausal{});
  }
};

template <>
struct XeFmhaFwdPrefillVarlen<96> {
  using Formats = dtype::VarlenDtypesNoE2M1;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;

    constexpr bool kMixed = dtype::is_qfp16_kvfp8_mmafp16<D>;
    using ShapeQK = std::conditional_t<kMixed, Shape<_128, _32, _32>, Shape<_128, _64, _32>>;
    using ShapePV = std::conditional_t<kMixed, Shape<_128, _32, _32>, Shape<_128, _32, _64>>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = std::conditional_t<kMixed, Layout<Shape<_16, _1, _1>>, Layout<Shape<_8, _1, _1>>>;

    constexpr int PipelineStages = 2;

    using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                       void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                          void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    if (args.is_causal)
      return visit(FMHACausal{});
    return visit(FMHANonCausal{});
  }
};

template <>
struct XeFmhaFwdPrefillVarlen<128> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;

    constexpr bool kMixed = dtype::is_qfp16_kvfp8_mmafp16<D>;
    constexpr bool kMx = dtype::is_mx<D>;

    constexpr int PipelineStages = 2;

#if INTEL_TARGET_XE35
    if constexpr (!kMixed && !kMx) {
      using QKTileK = std::conditional_t<D::kv_storage_16bit, _64, _128>;
      using ShapeQK = Shape<_512, _64, QKTileK>;
      using ShapePV = Shape<_512, _64, _64>;
      using ShapeOut = Shape<_512, _128>;
      using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

      using ShapeQK_Causal = Shape<_256, _64, QKTileK>;
      using ShapePV_Causal = Shape<_256, _64, _64>;
      using ShapeOut_Causal = Shape<_256, _128>;
      using SubgroupLayoutQK_Causal = Layout<Shape<_16, _1, _1>>;

      using ShapeQK8 = Shape<_64, _32, QKTileK>;
      using ShapePV8 = Shape<_64, _64, _32>;
      using ShapeOut8 = Shape<_64, _128>;
      using SubgroupLayoutQK8 = Layout<Shape<_8, _1, _1>>;

      using ShapeQK128 = Shape<_128, _64, QKTileK>;
      using ShapePV128 = Shape<_128, _64, _64>;
      using ShapeOut128 = Shape<_128, _128>;
      using SubgroupLayoutQK128 = Layout<Shape<_8, _1, _1>>;

      using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal,
                                         SubgroupLayoutQK_Causal, void, PipelineStages,
                                         ElementQ, ElementK, ElementV, ElementScale>;
      using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut,
                                            SubgroupLayoutQK, void, PipelineStages,
                                            ElementQ, ElementK, ElementV, ElementScale>;
      using FMHACausal8 = XeFmhaFwdConfig<true, BlockScale, ShapeQK8, ShapePV8, ShapeOut8,
                                          SubgroupLayoutQK8, void, 1,
                                          ElementQ, ElementK, ElementV, ElementScale>;
      using FMHANonCausal8 = XeFmhaFwdConfig<false, BlockScale, ShapeQK8, ShapePV8, ShapeOut8,
                                             SubgroupLayoutQK8, void, 1,
                                             ElementQ, ElementK, ElementV, ElementScale>;
      using FMHACausal128 = XeFmhaFwdConfig<true, BlockScale, ShapeQK128, ShapePV128, ShapeOut128,
                                            SubgroupLayoutQK128, void, PipelineStages,
                                            ElementQ, ElementK, ElementV, ElementScale>;
      using HeadPackedScheduler = MHA_NAMESPACE::kernel::XeFHMAHeadPackedTileScheduler<true, FMHACausal128::SGTileQ>;
      constexpr int PackedTileQ = get<0>(ShapeQK128{});

      const int num_xe_cores = query_sm_count(*args.queue);
      // Single-sequence varlen (batch == 1) routes eligible BF16 and FP8 E4M3 prefill through
      // the Xe35 monolithic vISA kernels (exact device lengths read from cu_seqlens_*).
      if (args.batch == 1 && (args.is_causal || args.seq_len_qo > 2048)) {
        using FMHABf16Mono512  = XeFmhaFwdBf16MonoConfig<16>;
        using FMHABf16Mono1024 = XeFmhaFwdBf16MonoConfig<32>;
        using FMHAFp8Mono512   = XeFmhaFwdFp8MonoConfig<16>;
        using FMHAFp8Mono1024  = XeFmhaFwdFp8MonoConfig<32>;
        if constexpr (is_same_v<D, dtype::Bf16>) {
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
      }
      const int64_t num_q_tiles_256 = (int64_t(args.seq_len_qo) + 255) / 256;
      const int64_t total_wgs_256 = num_q_tiles_256 * args.num_heads_q * args.batch;
      const bool use_small = (int64_t(args.seq_len_kv_cache) + args.seq_len_kv - 576) * args.num_heads_q <= 11840 ||
                             total_wgs_256 < 2 * num_xe_cores;

      if (args.is_causal) {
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
        return visit(FMHACausal{});
      }
      if (use_small) {
        return visit(FMHANonCausal8{});
      }
      return visit(FMHANonCausal{});
    }
    else if constexpr (kMixed) {
      if constexpr (dtype::supports_kv_dequant<D>) {
        if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
          // fmha-split-label: kv_preconverted
          return fmha_fwd_prefill_select_kv_dequant<128, D>(args, visit);
        }
      }

      using ShapeQK = Shape<_512, _64, _64>;
      using ShapePV = Shape<_512, _64, _64>;
      using ShapeOut = Shape<_512, _128>;
      using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

      using ShapeQK_Causal = Shape<_256, _64, _64>;
      using ShapePV_Causal = Shape<_256, _32, _64>;
      using ShapeOut_Causal = Shape<_256, _128>;
      using SubgroupLayoutQK_Causal = Layout<Shape<_16, _1, _1>>;

      using ShapeQK128 = Shape<_128, _64, _64>;
      using ShapePV128 = Shape<_128, _64, _64>;
      using ShapeOut128 = Shape<_128, _128>;
      using SubgroupLayoutQK128 = Layout<Shape<_8, _1, _1>>;

      using ShapeQK8 = Shape<_64, _64, _64>;
      using ShapePV8 = Shape<_64, _64, _64>;
      using ShapeOut8 = Shape<_64, _128>;
      using SubgroupLayoutQK8 = Layout<Shape<_8, _1, _1>>;

      using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut,
                                                                    SubgroupLayoutQK, void, PipelineStages,
                                                                    ElementQ, ElementK, ElementV, ElementScale>, D>;
      using FMHACausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal,
                                                                 SubgroupLayoutQK_Causal, void, PipelineStages,
                                                                 ElementQ, ElementK, ElementV, ElementScale>, D>;
      using FMHACausal8 = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK8, ShapePV8, ShapeOut8,
                                                                  SubgroupLayoutQK8, void, PipelineStages,
                                                                  ElementQ, ElementK, ElementV, ElementScale>, D>;
      using FMHACausal128 = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK128, ShapePV128, ShapeOut128,
                                                                    SubgroupLayoutQK128, void, PipelineStages,
                                                                    ElementQ, ElementK, ElementV, ElementScale>, D>;

      const int num_xe_cores = query_sm_count(*args.queue);
      const int64_t num_heads = int64_t(args.num_heads_q) * args.batch;
      const int64_t total_wgs_256 = ceil_div(args.seq_len_qo, 256) * num_heads;
      const int64_t total_wgs_128 = ceil_div(args.seq_len_qo, 128) * num_heads;
      const int total_kv = args.seq_len_kv_cache + args.seq_len_kv;
      const int kv_cache = total_kv - std::min(args.seq_len_qo, args.seq_len_kv);
      const bool use_256 = args.seq_len_qo >= 4096 ||
                           (kv_cache >= 2 * args.seq_len_qo && args.seq_len_qo > 128 &&
                            (total_wgs_256 % (2 * num_xe_cores) == 0 || total_wgs_256 >= 4 * num_xe_cores)) ||
                           (args.seq_len_qo >= 512 && kv_cache >= args.seq_len_qo && total_wgs_256 == 2 * num_xe_cores);
      const bool use_64 = !use_256 && (total_wgs_128 <= 128 || (total_wgs_128 <= 160 && args.seq_len_qo < 512));

      if (args.is_causal) {
        if (use_256) {
          return visit(FMHACausal{});
        }
        if (use_64) {
          return visit(FMHACausal8{});
        }
        return visit(FMHACausal128{});
      }
      return visit(FMHANonCausal{});
    }
    else
#endif
    {
#if INTEL_TARGET_XE35
      constexpr bool kMxLarge = dtype::is_mxfp8<D>;
#else
      constexpr bool kMxLarge = false;
#endif
      // Mixed (non-CRI): 128x32x32; MXFP8 on CRI: 512x64x128; other MX: 128x64x32; otherwise (non-CRI): 256x32x32.
      using ShapeQK = std::conditional_t<kMixed, Shape<_128, _32, _32>,
                      std::conditional_t<kMxLarge, Shape<_512, _64, _128>,
                      std::conditional_t<kMx, Shape<_128, _64, _32>, Shape<_256, _32, _32>>>>;
      using ShapePV = std::conditional_t<kMixed, Shape<_128, _32, _32>,
                      std::conditional_t<kMxLarge, Shape<_512, _64, _64>,
                      std::conditional_t<kMx, Shape<_128, _32, _64>, Shape<_256, _32, _32>>>>;
      using ShapeOut = std::conditional_t<kMixed, Shape<_128, _128>,
                       std::conditional_t<kMxLarge, Shape<_512, _128>,
                       std::conditional_t<kMx, Shape<_128, _128>, Shape<_256, _128>>>>;
      using SubgroupLayoutQK = std::conditional_t<kMxLarge, Layout<Shape<_32, _1, _1>>, Layout<Shape<_16, _1, _1>>>;

      using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                         void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
      using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                            void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
      if (args.is_causal)
        return visit(FMHACausal{});
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillVarlen<192> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;

    constexpr bool kMixed = dtype::is_qfp16_kvfp8_mmafp16<D>;
    using ShapeQK = std::conditional_t<kMixed, Shape<_128, _32, _32>, Shape<_256, _64, _32>>;
    using ShapePV = std::conditional_t<kMixed, Shape<_128, _32, _32>, Shape<_256, _32, _64>>;
    using ShapeOut = std::conditional_t<kMixed, Shape<_128, _192>, Shape<_256, _192>>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                       void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                          void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    if (args.is_causal)
      return visit(FMHACausal{});
    return visit(FMHANonCausal{});
  }
};

template <>
struct XeFmhaFwdPrefillVarlen<256> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;

    constexpr int PipelineStages = 2;

#if INTEL_TARGET_XE35
    if constexpr (dtype::is_bf16<D> && !BlockScale) {
      if (args.batch == 1) {
        using FMHABf16D256Mono64  = XeFmhaFwdBf16D256MonoConfig<4>;
        using FMHABf16D256Mono128 = XeFmhaFwdBf16D256MonoConfig<8>;
        using FMHABf16D256Mono256 = XeFmhaFwdBf16D256MonoConfig<16>;
        using FMHABf16D256Mono512 = XeFmhaFwdBf16D256MonoConfig<32>;
        int const mono_rows =
            xe35_bf16_d256_mono_tile_rows(args, query_sm_count(*args.queue));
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
    }
    if constexpr (dtype::is_bf16<D> || dtype::is_fp8<D>) {
      constexpr bool kBf16 = dtype::is_bf16<D>;
      using ShapeQK = std::conditional_t<kBf16, Shape<_128, _16, _64>, Shape<_256, _32, _128>>;
      using ShapePV = std::conditional_t<kBf16, Shape<_128, _64, _16>, Shape<_256, _128, _32>>;
      using ShapeOut = std::conditional_t<kBf16, Shape<_128, _256>, Shape<_256, _256>>;
      using SubgroupLayoutQK = std::conditional_t<kBf16, Layout<Shape<_8, _1, _1>>, Layout<Shape<_16, _1, _1>>>;

      using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                         void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
      using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                            void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

      int64_t const original_wgs = ((int64_t(args.seq_len_qo) + 511) / 512) *
          args.num_heads_q * args.batch;
      if (args.num_heads_q > args.num_heads_kv &&
          original_wgs > query_sm_count(*args.queue)) {
        // Smaller KV tiles favor head reuse; retain the original tile for MHA.
        if (args.is_causal)
          return visit(FMHACausal{});
        return visit(FMHANonCausal{});
      }
    }
#endif

    constexpr bool kMixed = dtype::is_qfp16_kvfp8_mmafp16<D>;
#if INTEL_TARGET_XE35
    constexpr bool kSmall64 = kMixed || (dtype::is_bf16<D> && !BlockScale);
#else
    constexpr bool kSmall64 = kMixed;
#endif
    using ShapeQK = std::conditional_t<kSmall64, Shape<_64, _64, _64>, Shape<_256, _64, _64>>;
    using ShapePV = std::conditional_t<kSmall64, Shape<_64, _64, _64>, Shape<_256, _64, _64>>;
    using ShapeOut = std::conditional_t<kSmall64, Shape<_64, _256>, Shape<_256, _256>>;
    using SubgroupLayoutQK = std::conditional_t<kSmall64, Layout<Shape<_8, _1, _1>>, Layout<Shape<_32, _1, _1>>>;

    using FMHACausal = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                       void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                                          void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    if (args.is_causal)
      return visit(FMHACausal{});
    return visit(FMHANonCausal{});
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_prefill_varlen(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillVarlen<HeadDim>;
  return detail::fmha_fwd_run_select<true, Select, false, true>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
