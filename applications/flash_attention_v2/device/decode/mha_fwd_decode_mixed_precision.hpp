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
    \brief Flash Attention V2 forward decode (mixed-precision Q and FP8 K/V): definitions of
    xe_fmha_fwd_decode_mixed_precision<HeadDim>() and the format-specific entry points.

    Covers:
    - FP16 Q with FP8 / MX FP8 K/V on the FP16 MMA (qfp16_kvfp8_e4m3_mmafp16, qfp16_kvmxfp8_e4m3_mmafp16)
    - BF16 Q with FP8 K/V on the BF16 MMA (qbf16_kvfp8_e4m3_mmabf16)
    - BF16 Q with FP8 K/V on the FP8 MMA (qbf16_kvfp8_e4m3_mmafp8, Q quantized to FP8 in-kernel)

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "device/decode/mha_fwd_decode_blhd_flat_config.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Whether a decode problem splits the KV sequence across work-groups (dynamic split-KV) instead
// of giving each (batch, KV head) one work-group that packs its GQA group into the Q rows.
inline bool fmha_mixed_precision_decode_use_split(FmhaFwdArguments const& args, int kv_tile) {
  int const total_rows = args.num_heads_q / args.num_heads_kv * args.seq_len_qo;
  int const kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
  int const base_units = args.batch * args.num_heads_kv;
  int const saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(
      MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks));
  // Only dispatch to dynamic split-KV when num_partitions >= 2.
  return total_rows <= 64 && saturation_cores >= 2 * base_units
      && base_units * kv_blocks > saturation_cores;
}

// Configuration selection of xe_fmha_fwd_decode_mixed_precision<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdDecodeMixedPrecision;

template <>
struct XeFmhaFwdDecodeMixedPrecision<64> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = cute::conditional_t<kFp8Mma, _128, _64>;
    using SubgroupsK  = _4;
    using PVTileN     = _64;
    using QKTileK     = _64;
    using HeadDimSize = _64;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using SubgroupsKLargeRows = _4;

    using ShapeQK40  = Shape<_40, KVTileSize, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSize>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSize, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSize>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSize, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSize>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int total_rows = (args.num_heads_q / args.num_heads_kv) * args.seq_len_qo;
    const bool use_split = fmha_mixed_precision_decode_use_split(args, int(KVTileSize::value));

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (!kFp8Mma && total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (!kFp8Mma && total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (!kFp8Mma && total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
  }
};

template <>
struct XeFmhaFwdDecodeMixedPrecision<96> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = cute::conditional_t<kFp8Mma, _128, _64>;
    using SubgroupsK  = _4;
    using PVTileN     = _32;
    using QKTileK     = _32;
    using HeadDimSize = _96;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using SubgroupsKLargeRows = _4;

    using ShapeQK40  = Shape<_40, KVTileSize, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSize>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSize, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSize>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSize, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSize>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int total_rows = (args.num_heads_q / args.num_heads_kv) * args.seq_len_qo;
    const bool use_split = fmha_mixed_precision_decode_use_split(args, int(KVTileSize::value));

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (!kFp8Mma && total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (!kFp8Mma && total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (!kFp8Mma && total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
  }
};

template <>
struct XeFmhaFwdDecodeMixedPrecision<128> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = cute::conditional_t<kFp8Mma, _256, _128>;
    using SubgroupsK  = _8;
    using PVTileN     = cute::conditional_t<kFp8Mma, _128, _64>;
    using QKTileK     = _128;
    using HeadDimSize = _128;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;
    using SubgroupLayoutQK8_4SG = Layout<Shape<_1, _4, _1>>;

    using QKTileK16 = _64;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    // 256-row KV steps (32 KB of fp8 K) keep enough in flight when one work-group runs per XeCore.
    using ShapeQK8KV256  = Shape<_8, _256, QKTileK>;
    using ShapePV8KV256  = Shape<_8, cute::conditional_t<BlockScale, _64, _128>, _256>;
    using ShapeQK16KV256 = Shape<_16, _256, QKTileK16>;
    using ShapePV16KV256 = Shape<_16, _64, _256>;
    using ShapePV16KV256_V128 = Shape<_16, cute::conditional_t<BlockScale, _64, _128>, _256>;
    // Full-head-dim K tiles (DTiles == 1) enable mixed_preload_v in FMHAFwdMainloop.
    using ShapeQK16FullD      = Shape<_16, _128, QKTileK>;
    using ShapePV16_V128      = Shape<_16, cute::conditional_t<BlockScale, _64, _128>, _128>;
    using ShapeQK16KV256FullD = Shape<_16, _256, QKTileK>;
    using SubgroupLayoutQK16_8SG = Layout<Shape<_2, _4, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSize32  = cute::conditional_t<kFp8Mma, _128, _256>;
    using SubgroupsK32  = cute::conditional_t<kFp8Mma, _4, _8>;
    using ShapeQK32  = Shape<_32, KVTileSize32, _128>;
    using ShapePV32  = Shape<_32, _128, KVTileSize32>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<_4, SubgroupsK32, _1>>;
    using SubgroupLayoutQK32_2x8 = Layout<Shape<_2, _8, _1>>;

    // V-split (V=64, 2 V-tiles per KV head; V=32, 4 V-tiles for short-cache bu=16 r<=8)
    // and zero-SLM shapes for non-block-scaled mixed-precision decode
    using ShapeQK8_KV64       = Shape<_8,  _64, _128>;
    using ShapePV8_KV64_V128  = Shape<_8,  _128, _64>;
    using ShapeQK8_1SG        = Shape<_8,  _32, _128>;
    using ShapePV8_1SG_V128   = Shape<_8,  _128, _32>;
    using SubgroupLayoutQK8_1SG = Layout<Shape<_1, _1, _1>>;
    using ShapeQK16_2SG       = Shape<_16, _32, _128>;
    using ShapePV16_2SG       = Shape<_16, _64, _32>;
    using SubgroupLayoutQK16_2SG = Layout<Shape<_2, _1, _1>>;
    using ShapePV8_V64_KV128  = Shape<_8,  _64, _128>;
    using ShapeOut8_V32       = Shape<_8,  _32>;
    using ShapePV8_V64_KV256  = Shape<_8,  _64, _256>;
    using ShapeOut8_V64       = Shape<_8,  _64>;
    using ShapePV16_V64_KV256 = Shape<_16, _64, _256>;
    using ShapeOut16_V64      = Shape<_16, _64>;
    using ShapePV32_V64       = Shape<_32, _64, KVTileSize32>;
    using ShapeOut32_V64      = Shape<_32, _64>;
    using ShapeQK8KV512       = Shape<_8,  _512, _128>;
    using ShapePV8KV512_V32   = Shape<_8,  _32,  _512>;
    using ShapePV8KV512_V64   = Shape<_8,  _64,  _512>;

    using ShapeQK32_16SG = Shape<_32, _128, _128>;
    using ShapePV32_16SG = Shape<_32, _128, _128>;
    using SubgroupLayoutQK32_16SG = Layout<Shape<_4, _4, _1>>;

    using ShapeQK32_4SG = Shape<_32, _32, _128>;
    using ShapePV32_4SG = Shape<_32, _64, _32>;
    using ShapePV32_4SG_V128 = Shape<_32, _128, _32>;
    using SubgroupLayoutQK32_4SG = Layout<Shape<_4, _1, _1>>;

    using ShapeQK32_8SG = Shape<_32, _64, _128>;
    using ShapePV32_8SG = Shape<_32, _128, _64>;
    using SubgroupLayoutQK32_8SG = Layout<Shape<_4, _2, _1>>;

    using ShapeQK40  = Shape<_40, _128, _128>;
    using ShapePV40  = Shape<_40, _128, _128>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<_5, _4, _1>>;

    using KVTileSize40Short = cute::conditional_t<kFp8Mma, _128, _64>;
    using ShapeQK40ShortKV = Shape<_40, KVTileSize40Short, _128>;
    using ShapePV40ShortKV = Shape<_40, _64, KVTileSize40Short>;

    using ShapeQK40_10SG = Shape<_40, _64, _128>;
    using ShapePV40_10SG = Shape<_40, _128, _64>;
    using SubgroupLayoutQK40_10SG = Layout<Shape<_5, _2, _1>>;

    using ShapeQK40_5SG = Shape<_40, _32, _128>;
    using ShapePV40_5SG = Shape<_40, _64, _32>;
    using ShapePV40_5SG_V128 = Shape<_40, _128, _32>;
    using SubgroupLayoutQK40_5SG = Layout<Shape<_5, _1, _1>>;

    using ShapeQK48  = Shape<_48, _128, _128>;
    using ShapePV48  = Shape<_48, _128, _128>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<_6, _4, _1>>;

    using KVTileSize64 = _128;
    using ShapeQK64  = Shape<_64, KVTileSize64, _128>;
    using ShapePV64  = Shape<_64, _128, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<_8, _4, _1>>;

    constexpr int PipelineStages = 1;
    constexpr int SmallGridPrefetchStages = 1;

    const int total_rows = (args.num_heads_q / args.num_heads_kv) * args.seq_len_qo;
    const int base_units = args.batch * args.num_heads_kv;
    const int kv_len_early = args.seq_len_kv + args.seq_len_kv_cache;
    const bool lockstep_q_split = !kFp8Mma && !fmha_blhd_layout(args)
        && base_units >= 8 && base_units < 32 && total_rows > 8 && total_rows <= 64
        && !(total_rows <= 16 && kv_len_early > 512)
        && (kv_len_early <= 2048 || total_rows > 48);
    const bool use_split = !lockstep_q_split
        && fmha_mixed_precision_decode_use_split(args, int(KVTileSize::value));

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    const int kv_len = args.seq_len_kv + args.seq_len_kv_cache;

    // Packed BLHD keeps the GQA group in the Q rows (GQA-fused or split-K). Q is loaded by atoms of
    // kBlhdQCopyRows rows that must stay inside one run of logical rows evenly spaced in memory: the
    // heads of a position when the group is a multiple of that, else the positions of a head, which
    // needs one position or a multiple (see fmha_blhd_gqa_rows).
    const int gqa_group = args.num_heads_q / args.num_heads_kv;
    const bool blhd_packed = fmha_blhd_layout(args)
        && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, args.seq_len_qo);

    #define FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                            \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,                              \
                              /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})

    #define FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                          \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,                      \
                              /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})

    // GQA-fused or split-K, causal or not.
    #define FMHA_RUN_PACKED_BLHD(QK, PV, OUT, SGL)                                                                 \
      (use_split                                                                                                   \
         ? (args.is_causal ? FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, true)                                           \
                  : FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, false))                                                  \
         : (args.is_causal ? FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, true)                                             \
                  : FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, false)))

    #undef FMHA_RUN_Q
    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (blhd_packed                                                                                        \
         ? FMHA_RUN_PACKED_BLHD(QK, PV, OUT, SGL)                                                         \
         : fmha_blhd_layout(args)                                                           \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))


    constexpr bool kMixedPreloadV = !kFp8Mma;
    const bool mixed_preload_v = kMixedPreloadV && !fmha_blhd_layout(args) && !use_split;
    const bool lone_last_wg16 = mixed_preload_v && total_rows > 8 && total_rows <= 16
        && cute::ceil_div(args.batch * args.num_heads_kv, query_sm_count(*args.queue)) % 2 == 1;
    const bool rows24_as_32 = mixed_preload_v && total_rows > 16 && total_rows <= 24 && kv_len > 2048;

    const int short_q_tiles = cute::ceil_div(32, cute::max(1, base_units));
    const int short_target_rows = cute::max(cute::max(8, args.seq_len_qo), cute::ceil_div(total_rows, short_q_tiles));
    const bool short_q8  = lockstep_q_split && short_target_rows <= 8;
    const bool short_q16 = lockstep_q_split && short_target_rows > 8 && short_target_rows <= 16;
    const bool short_q32 = lockstep_q_split && short_target_rows > 16 && short_target_rows <= 32;

    const bool target_is_q8  = (!lockstep_q_split && total_rows <= 8) || short_q8;
    const bool target_is_q16 = (!lockstep_q_split && total_rows > 8 && total_rows <= 16) || short_q16;
    const bool short_kv256 = !kFp8Mma && !use_split && !fmha_blhd_layout(args)
        && (target_is_q8 || target_is_q16) && kv_len <= 512;
    const bool small_grid_kv256 = !kFp8Mma && !use_split
        && (!fmha_blhd_layout(args) || blhd_packed)
        && base_units <= 32
        && ((target_is_q8 && kv_len > 1024)
            || (target_is_q16 && ((base_units < 32 && kv_len > 1024) || kv_len > 4096)));
    const bool one_wg_per_xecore = (!kFp8Mma && total_rows <= 16 && !lockstep_q_split
        && (!fmha_blhd_layout(args) || blhd_packed)
        && fmha_decode_one_wg_per_xecore(args.batch, args.num_heads_kv, kv_len)
        && kv_len > (total_rows <= 8 ? 4096 : lone_last_wg16 ? 6144 : 16384))
        || small_grid_kv256 || short_kv256;

    using DefaultScheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>;
    using Q32Scheduler = cute::conditional_t<
        BlockScale,
        MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
            false, false, false, false, /*DisablePrefetchV=*/true,
            /*DisableKVPrefetch=*/false, /*InterleaveCausalQTiles=*/false>,
        DefaultScheduler>;

    #define FMHA_RUN_ONE_SCHED(QK, PV, OUT, SGL, CAUSAL, SCHED)                                                    \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<SCHED>{})

    #define FMHA_RUN_Q_SCHED(QK, PV, OUT, SGL, SCHED)                                                     \
      (blhd_packed                                                                                        \
         ? FMHA_RUN_PACKED_BLHD(QK, PV, OUT, SGL)                                                         \
         : (!kFp8Mma && fmha_blhd_layout(args))                                                           \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE_SCHED(QK, PV, OUT, SGL, true, SCHED)                            \
                  : FMHA_RUN_ONE_SCHED(QK, PV, OUT, SGL, false, SCHED)))

    using CoLocateScheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
        false, false, false, false, false, true, false, /*CoLocateQV=*/true>;

    #define FMHA_RUN_ONE_PREFETCH(QK, PV, OUT, SGL, CAUSAL)                                                        \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, SmallGridPrefetchStages,  \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,                              \
                              /*DisableGqaKVPrefetch=*/0>{})

    #define FMHA_RUN_ONE_COLOCATE_PREFETCH(QK, PV, OUT, SGL, CAUSAL)                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, SmallGridPrefetchStages,  \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<CoLocateScheduler, /*DisableGqaKVPrefetch=*/0>{})

    #define FMHA_RUN_ONE_COLOCATE_NOPREFETCH(QK, PV, OUT, SGL, CAUSAL)                                             \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<CoLocateScheduler, /*DisableGqaKVPrefetch=*/1>{})

    const bool kv_prefetch_small_grid = !kFp8Mma && !BlockScale && !use_split
        && !fmha_blhd_layout(args) && base_units <= 32 && kv_len <= 4096;

    #define FMHA_RUN_KV256(QK, PV, OUT, SGL)                                                              \
      (blhd_packed                                                                                        \
         ? (args.is_causal ? FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, true)                                    \
                  : FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, false))                                           \
         : kv_prefetch_small_grid                                                                         \
         ? (args.is_causal ? FMHA_RUN_ONE_PREFETCH(QK, PV, OUT, SGL, true)                                \
                  : FMHA_RUN_ONE_PREFETCH(QK, PV, OUT, SGL, false))                                       \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    #define FMHA_RUN_BHLD(QK, PV, OUT, SGL)                                                               \
      (kv_prefetch_small_grid                                                                             \
         ? (args.is_causal ? FMHA_RUN_ONE_PREFETCH(QK, PV, OUT, SGL, true)                                \
                  : FMHA_RUN_ONE_PREFETCH(QK, PV, OUT, SGL, false))                                       \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    // No flat-SLM BLHD kernel here: for bf16 Q + fp8 KV on the fp8 MMA it is slower than the
    // packed BLHD kernel at head size 128 (Hkv 4, GQA 4/8/16).
#if INTEL_TARGET_XE35
    if constexpr (!kFp8Mma && !BlockScale) {
      if (!fmha_blhd_layout(args)) {
        const bool mixed_k_fits_l2 = (1ll * base_units * kv_len) <= (256ll * 1024);
        const bool mixed_bu16      = base_units >= 16 && base_units < 32;
        if (kv_len > 256 && kv_len <= 512) {
          // fmha-split-label: mixed_kv512_v32_rows8
          if (mixed_bu16 && total_rows <= 8)
            return args.is_causal
              ? FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V32, ShapeOut8_V32, SubgroupLayoutQK8, true)
              : FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V32, ShapeOut8_V32, SubgroupLayoutQK8, false);
          // fmha-split-label: mixed_kv512_v64_rows16
          if (mixed_bu16 && total_rows > 8 && total_rows <= 16 && args.seq_len_qo <= 8)
            return args.is_causal
              ? FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V64, ShapeOut8_V64, SubgroupLayoutQK8, true)
              : FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V64, ShapeOut8_V64, SubgroupLayoutQK8, false);
        }
        // Single-kernel V-split doubles WG occupancy without a split-K reduction pass while keeping K in L2.
        if (mixed_bu16 && mixed_k_fits_l2) {
          // fmha-split-label: mixed_v64_rows16
          if (total_rows <= 16 && kv_len > 512)
            return args.is_causal
              ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK16KV256FullD, ShapePV16_V64_KV256, ShapeOut16_V64, SubgroupLayoutQK16, true)
              : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK16KV256FullD, ShapePV16_V64_KV256, ShapeOut16_V64, SubgroupLayoutQK16, false);
          // fmha-split-label: mixed_v64_rows32
          if (total_rows <= 32 && kv_len > 4096)
            return args.is_causal
              ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32, ShapePV32_V64, ShapeOut32_V64, SubgroupLayoutQK32_2x8, true)
              : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32, ShapePV32_V64, ShapeOut32_V64, SubgroupLayoutQK32_2x8, false);
          // fmha-split-label: mixed_r64_q32_16sg_split
          if (total_rows > 48 && total_rows <= 64 && kv_len > 4096 && args.seq_len_qo <= 32)
            return args.is_causal
              ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32_2x8, true)
              : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32_2x8, false);
        }
        // fmha-split-label: mixed_kv256_v64_rows8_nopf
        if (total_rows <= 8 && (base_units == 32 || base_units == 64) && kv_len <= 512)
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV256, ShapePV8_V64_KV256, ShapeOut8_V64, SubgroupLayoutQK8, true)
            : FMHA_RUN_ONE_COLOCATE_NOPREFETCH(ShapeQK8KV256, ShapePV8_V64_KV256, ShapeOut8_V64, SubgroupLayoutQK8, false);
        // fmha-split-label: mixed_kv128_v64_rows8_pf
        if (total_rows <= 8 && base_units == 32 && kv_len > 512)
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK8, ShapePV8_V64_KV128, ShapeOut8_V64, SubgroupLayoutQK8_4SG, true)
            : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK8, ShapePV8_V64_KV128, ShapeOut8_V64, SubgroupLayoutQK8_4SG, false);
        // fmha-split-label: mixed_kv32_v128_rows8_1sg_pf
        if (base_units >= 128 && args.seq_len_qo <= 8
            && ((total_rows <= 8 && kv_len > 512 && kv_len <= 2048)
                || (total_rows > 8 && total_rows <= 16 && kv_len <= 512)
                || (base_units == 128 && total_rows > 8 && total_rows <= 12 && kv_len > 512 && kv_len <= 2048)))
          return args.is_causal
            ? FMHA_RUN_ONE_PREFETCH(ShapeQK8_1SG, ShapePV8_1SG_V128, ShapeOut8, SubgroupLayoutQK8_1SG, true)
            : FMHA_RUN_ONE_PREFETCH(ShapeQK8_1SG, ShapePV8_1SG_V128, ShapeOut8, SubgroupLayoutQK8_1SG, false);
        // fmha-split-label: mixed_kv64_v128_rows8_4sg_pf
        if (total_rows <= 8 && ((base_units == 64 && kv_len > 512) || (base_units >= 128 && kv_len <= 512)))
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK8_KV64, ShapePV8_KV64_V128, ShapeOut8, SubgroupLayoutQK8_4SG, true)
            : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK8_KV64, ShapePV8_KV64_V128, ShapeOut8, SubgroupLayoutQK8_4SG, false);
        // fmha-split-label: mixed_kv128_v128_rows32_16sg_pf
        if ((base_units == 32 && total_rows > 16 && total_rows <= 32)
            || (mixed_bu16 && mixed_k_fits_l2 && total_rows > 48 && total_rows <= 64
                && kv_len <= 512 && args.seq_len_qo <= 32))
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32_16SG, ShapePV32_16SG, ShapeOut32, SubgroupLayoutQK32_16SG, true)
            : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32_16SG, ShapePV32_16SG, ShapeOut32, SubgroupLayoutQK32_16SG, false);
        // fmha-split-label: mixed_kv32_pv64_rows16_2sg_pf
        if (base_units == 128 && args.seq_len_qo <= 16 && total_rows > 16 && total_rows <= 32 && kv_len <= 2048)
          return args.is_causal
            ? FMHA_RUN_ONE_PREFETCH(ShapeQK16_2SG, ShapePV16_2SG, ShapeOut16, SubgroupLayoutQK16_2SG, true)
            : FMHA_RUN_ONE_PREFETCH(ShapeQK16_2SG, ShapePV16_2SG, ShapeOut16, SubgroupLayoutQK16_2SG, false);
        // fmha-split-label: mixed_kv32_v128_rows32_4sg_pf
        if (base_units >= 128 && kv_len > 512 && kv_len <= 4096 && total_rows > 16 && total_rows <= 32)
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32_4SG, ShapePV32_4SG_V128, ShapeOut32, SubgroupLayoutQK32_4SG, true)
            : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK32_4SG, ShapePV32_4SG_V128, ShapeOut32, SubgroupLayoutQK32_4SG, false);
        // fmha-split-label: mixed_kv32_v128_rows40_5sg_pf
        if (base_units >= 128 && kv_len > 512 && kv_len <= 4096 && total_rows > 32 && total_rows <= 40)
          return args.is_causal
            ? FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK40_5SG, ShapePV40_5SG_V128, ShapeOut40, SubgroupLayoutQK40_5SG, true)
            : FMHA_RUN_ONE_COLOCATE_PREFETCH(ShapeQK40_5SG, ShapePV40_5SG_V128, ShapeOut40, SubgroupLayoutQK40_5SG, false);
      }
    }
#endif

    if constexpr (kMixedPreloadV) {
      const bool q16_use_8sg = !BlockScale && mixed_preload_v && !lockstep_q_split
          && total_rows > 8 && total_rows <= 16
          && ((base_units >= 64 && kv_len > 512 && kv_len <= 2048)
              || (base_units >= 128 && kv_len <= 512));
      if constexpr (!BlockScale) {
        // fmha-split-label: rows16_8sg
        if (q16_use_8sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK16FullD, ShapePV16_V128, ShapeOut16, SubgroupLayoutQK16_8SG, true)
            : FMHA_RUN_ONE(ShapeQK16FullD, ShapePV16_V128, ShapeOut16, SubgroupLayoutQK16_8SG, false);
      }
      // fmha-split-label: rows16kv256_preload_v
      if (mixed_preload_v && one_wg_per_xecore && target_is_q16)
        return FMHA_RUN_BHLD(ShapeQK16KV256FullD, ShapePV16KV256_V128, ShapeOut16, SubgroupLayoutQK16);
      // fmha-split-label: rows16_preload_v
      if (mixed_preload_v && ((total_rows > 8 && total_rows <= 16 && !lockstep_q_split && (lone_last_wg16 || kv_len <= 2560)) || short_q16))
        return FMHA_RUN_BHLD(ShapeQK16FullD, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    }

    // fmha-split-label: rows8kv256
    if (one_wg_per_xecore && target_is_q8)
      return FMHA_RUN_KV256(ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8);
    // fmha-split-label: rows16kv256
    if (one_wg_per_xecore && target_is_q16)
      return FMHA_RUN_KV256(ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16);
    if (total_rows <= 8 || short_q8)
      return kv_prefetch_small_grid
        ? FMHA_RUN_BHLD(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8)
        : FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (!kFp8Mma && total_rows <= 24 && !rows24_as_32)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32 || short_q32) {
      const bool q32_use_4sg = !kFp8Mma && !BlockScale && !use_split && !fmha_blhd_layout(args)
          && !short_q32 && base_units >= 128 && kv_len <= 512;
      const bool q32_use_8sg = !kFp8Mma && !BlockScale && !use_split && !fmha_blhd_layout(args)
          && !short_q32 && !q32_use_4sg && base_units >= 64 && kv_len <= 4096;
      const bool q32_use_16sg = !kFp8Mma && !BlockScale && !use_split && !fmha_blhd_layout(args)
          && !short_q32 && base_units == 32 && kv_len > 512;
      if constexpr (!kFp8Mma && !BlockScale) {
        // fmha-split-label: rows32_4sg
        if (q32_use_4sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK32_4SG, ShapePV32_4SG, ShapeOut32, SubgroupLayoutQK32_4SG, true)
            : FMHA_RUN_ONE(ShapeQK32_4SG, ShapePV32_4SG, ShapeOut32, SubgroupLayoutQK32_4SG, false);
        // fmha-split-label: rows32_8sg
        if (q32_use_8sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK32_8SG, ShapePV32_8SG, ShapeOut32, SubgroupLayoutQK32_8SG, true)
            : FMHA_RUN_ONE(ShapeQK32_8SG, ShapePV32_8SG, ShapeOut32, SubgroupLayoutQK32_8SG, false);
        // fmha-split-label: rows32_16sg
        if (q32_use_16sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK32_16SG, ShapePV32_16SG, ShapeOut32, SubgroupLayoutQK32_16SG, true)
            : FMHA_RUN_ONE(ShapeQK32_16SG, ShapePV32_16SG, ShapeOut32, SubgroupLayoutQK32_16SG, false);
      }
      // fmha-split-label: rows32
      return FMHA_RUN_Q_SCHED(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32, Q32Scheduler);
    }
    else if (!kFp8Mma && total_rows <= 40) {
      const bool q40_use_5sg = !BlockScale && !use_split && !fmha_blhd_layout(args)
          && base_units >= 128 && kv_len <= 512;
      const bool q40_use_10sg = !BlockScale && !use_split && !fmha_blhd_layout(args)
          && !q40_use_5sg && base_units == 64;
      if constexpr (!kFp8Mma && !BlockScale) {
        // fmha-split-label: rows40_5sg
        if (q40_use_5sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK40_5SG, ShapePV40_5SG, ShapeOut40, SubgroupLayoutQK40_5SG, true)
            : FMHA_RUN_ONE(ShapeQK40_5SG, ShapePV40_5SG, ShapeOut40, SubgroupLayoutQK40_5SG, false);
        // fmha-split-label: rows40_10sg
        if (q40_use_10sg)
          return args.is_causal
            ? FMHA_RUN_ONE(ShapeQK40_10SG, ShapePV40_10SG, ShapeOut40, SubgroupLayoutQK40_10SG, true)
            : FMHA_RUN_ONE(ShapeQK40_10SG, ShapePV40_10SG, ShapeOut40, SubgroupLayoutQK40_10SG, false);
      }
      // fmha-split-label: rows40
      return args.seq_len_kv_cache == 384
        ? FMHA_RUN_Q(ShapeQK40ShortKV, ShapePV40ShortKV, ShapeOut40, SubgroupLayoutQK40)
        : FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    }
    else if (!kFp8Mma && total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_ONE_COLOCATE_NOPREFETCH
    #undef FMHA_RUN_ONE_COLOCATE_PREFETCH
    #undef FMHA_RUN_ONE_PREFETCH
    #undef FMHA_RUN_BHLD
    #undef FMHA_RUN_KV256
    #undef FMHA_RUN_Q_SCHED
    #undef FMHA_RUN_ONE_SCHED
    #undef FMHA_RUN_PACKED_BLHD
    #undef FMHA_RUN_SPLIT_BLHD
    #undef FMHA_RUN_ONE_BLHD
    #undef FMHA_RUN_Q
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
  }
};

template <>
struct XeFmhaFwdDecodeMixedPrecision<192> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = _128;
    using SubgroupsK  = cute::conditional_t<kFp8Mma, _4, _8>;
    using PVTileN     = _32;
    using QKTileK     = _64;
    using HeadDimSize = _192;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using SubgroupsKLargeRows = _4;

    using ShapeQK40  = Shape<_40, KVTileSize, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSize>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSize, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSize>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using KVTileSize64 = cute::conditional_t<kFp8Mma, _128, _64>;
    using ShapeQK64  = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int total_rows = (args.num_heads_q / args.num_heads_kv) * args.seq_len_qo;
    const bool use_split = fmha_mixed_precision_decode_use_split(args, int(KVTileSize::value));

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (!kFp8Mma && total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (!kFp8Mma && total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (!kFp8Mma && total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
  }
};

template <>
struct XeFmhaFwdDecodeMixedPrecision<256> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = cute::conditional_t<kFp8Mma, _256, _64>;
    using SubgroupsK  = _4;
    using PVTileN     = cute::conditional_t<kFp8Mma, _64, _32>;
    using QKTileK     = cute::conditional_t<kFp8Mma, _128, _64>;
    using HeadDimSize = _256;

    using SGTileQ = cute::conditional_t<kFp8Mma, _4, _8>;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<_3, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using SubgroupsKLargeRows = _2;

    using ShapeQK40  = Shape<_40, KVTileSize, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSize>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<_5, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSize, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSize>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<_6, SubgroupsKLargeRows, _1>>;

    // 64 rows: 8 subgroups of 8 rows each walk all of a 32-row KV block, so that four
    // work-groups share an XeCore.
    using ShapeQK64  = Shape<_64, _32, _128>;
    using ShapePV64  = Shape<_64, _64, _32>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<_8, _1, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;
    const int kv_tile = kFp8Mma ? (total_rows <= 32 ? 256 : int(get<1>(ShapeQK64{}))) : int(KVTileSize::value);
    const int kv_blocks = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
#if INTEL_TARGET_XE35
    const bool decode_persistent = !kFp8Mma && !BlockScale && !args.is_causal &&
        gqa_group >= 2 && total_rows <= 64 && base_units <= 32 && kv_blocks > 1;
#else
    const bool decode_persistent = false;
#endif
    const bool use_split = fmha_mixed_precision_decode_use_split(args, kv_tile) || decode_persistent;

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    // Packed BLHD (GQA group in the Q rows) is instantiated for bf16 Q with the fp8 or the bf16 MMA (much
    // faster than the one-head-per-work-group BLHD kernel for the latter); fp16 Q and MX formats keep it.
    const bool blhd_packed = (kFp8Mma || dtype::is_qbf16_kvfp8_mmabf16<D>) && fmha_blhd_layout(args)
        && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, q_len);

    #define FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                            \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>,     \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,                              \
                              /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})

    #define FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                          \
      visit(XeFmhaFwdMmaOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>,    \
                             ElementMma>{},                                                                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,                      \
                              /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (blhd_packed                                                                                        \
         ? (use_split                                                                                     \
              ? (args.is_causal ? FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, true)                             \
                       : FMHA_RUN_SPLIT_BLHD(QK, PV, OUT, SGL, false))                                    \
              : (args.is_causal ? FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, true)                               \
                       : FMHA_RUN_ONE_BLHD(QK, PV, OUT, SGL, false)))                                     \
         : fmha_blhd_layout(args)                                                                         \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

#if INTEL_TARGET_XE35
    if constexpr (kFp8Mma) {
      if (fmha_blhd_flat_decode_eligible(args)) {
        // fmha-split-label: blhd_flat_hkv4_g16
        if (args.num_heads_kv == 4 && gqa_group == 16)
          return visit(XeFmhaFwdBlhdFlatDecodeConfig<4, 16>{});
        // fmha-split-label: blhd_flat_hkv4_g4
        if (args.num_heads_kv == 4 && gqa_group == 4)
          return visit(XeFmhaFwdBlhdFlatDecodeConfig<4, 4>{});
        // fmha-split-label: blhd_flat_hkv2_g8
        if (args.num_heads_kv == 2 && gqa_group == 8)
          return visit(XeFmhaFwdBlhdFlatDecodeConfig<2, 8>{});
      }
    } else if constexpr (dtype::is_qbf16_kvfp8_mmabf16<D>) {
      if (fmha_blhd_flat_bf16_decode_eligible(args)) {
        // fmha-split-label: blhd_flat_bf16_hkv4_g4
        return visit(XeFmhaFwdBlhdFlatDecodeConfig<4, 4, 256, cutlass::bfloat16_t, true>{});
      }
    }
#endif

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (!kFp8Mma && total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    // The FP8 MMA never selects the 40 / 48 row tiles, whose 128-row KV slices cannot address
    // 64-row pages; keep them out of its instantiations.
    if constexpr (!kFp8Mma) {
      if (total_rows <= 40)
        return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if (total_rows <= 48)
        return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_SPLIT_BLHD
    #undef FMHA_RUN_ONE_BLHD
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
  }
};

template <>
struct XeFmhaFwdDecodeMixedPrecision<512> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    using ElementMma   = typename D::ElementMma;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using KVTileSize  = cute::conditional_t<kFp8Mma, _128, _64>;
    using SubgroupsK  = _4;
    using PVTileN     = cute::conditional_t<kFp8Mma, _64, _32>;
    using QKTileK     = _64;
    using HeadDimSize = _512;

    using SGTileQ = std::conditional_t<BlockScale, _8, _4>;

    using ShapeQK8  = cute::conditional_t<kFp8Mma, Shape<_8, _128, _128>, Shape<_8, KVTileSize, QKTileK>>; // (q,k,d)
    using ShapePV8  = cute::conditional_t<kFp8Mma, Shape<_8, _256, _128>, Shape<_8, PVTileN, KVTileSize>>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;                                                               // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK8Gqa = cute::conditional_t<kFp8Mma, Shape<_8, _128, _128>, Shape<_8, _128, _64>>;
    using ShapePV8Gqa = cute::conditional_t<kFp8Mma, Shape<_8, _128, _128>, Shape<_8, _64, _128>>;
    using SubgroupLayoutQK8Gqa = Layout<Shape<_4, _4, _1>>;

    using ShapeQK16  = cute::conditional_t<kFp8Mma, Shape<_16, _256, _128>, Shape<_16, KVTileSize, QKTileK>>;
    using ShapePV16  = cute::conditional_t<kFp8Mma, Shape<_16, _64, _256>, Shape<_16, PVTileN, KVTileSize>>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = cute::conditional_t<kFp8Mma, Layout<Shape<_4, _8, _1>>,
                                                   Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>>;

    using SubgroupsKLargeRows = _2;
    using SubgroupsK32 = std::conditional_t<BlockScale, _4, SubgroupsKLargeRows>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK32, _1>>;

    using ShapeQK64  = cute::conditional_t<kFp8Mma, Shape<_64, _128, _128>, Shape<_64, KVTileSize, QKTileK>>;
    using ShapePV64  = cute::conditional_t<kFp8Mma, Shape<_64, _128, _128>, Shape<_64, PVTileN, KVTileSize>>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;
    constexpr bool StreamQ = BlockScale;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;
    const int kv_tile = kFp8Mma ? ((total_rows > 8 && total_rows <= 16) ? 256 : 128) : int(KVTileSize::value);
    const bool use_split = fmha_mixed_precision_decode_use_split(args, kv_tile);

    #define FMHA_SPLIT_KV_PREFETCH_OPT(QK) \
      (kFp8Mma && MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<QK>() ? 1 : -1)

    #define FMHA_RUN_ONE(QK, PV, OUT, SGL, CAUSAL)                                                                 \
      visit(XeFmhaFwdMainloopOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,      \
                                                  ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>, \
                                  StreamQ, ElementMma>{},                                                          \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_SPLIT(QK, PV, OUT, SGL, CAUSAL)                                                               \
      visit(XeFmhaFwdMainloopOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,      \
                                                  ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>, \
                                  StreamQ, ElementMma>{},                                                          \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,                      \
                              FMHA_SPLIT_KV_PREFETCH_OPT(QK)>{})

    #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                \
      visit(XeFmhaFwdMainloopOpts<XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,      \
                                                  ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>, \
                                  StreamQ, ElementMma>{},                                                          \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_NO_SPLIT(QK, PV, OUT, SGL)                                                           \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                               \
         ? (args.is_causal ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                        \
                  : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                               \
         : use_split                                                                                      \
         ? (args.is_causal ? FMHA_RUN_SPLIT(QK, PV, OUT, SGL, true)                                       \
                  : FMHA_RUN_SPLIT(QK, PV, OUT, SGL, false))                                              \
         : (args.is_causal ? FMHA_RUN_ONE(QK, PV, OUT, SGL, true)                                         \
                  : FMHA_RUN_ONE(QK, PV, OUT, SGL, false)))

    if (total_rows <= 8) {
      if constexpr (!BlockScale) {
        // fmha-split-label: rows8_kvfp8
        return fmha_blhd_layout(args)
            ? (args.is_causal ? FMHA_RUN_BLHD(ShapeQK8Gqa, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa, true)
                              : FMHA_RUN_BLHD(ShapeQK8Gqa, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa, false))
            : use_split
            ? (args.is_causal ? FMHA_RUN_SPLIT(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, true)
                              : FMHA_RUN_SPLIT(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, false))
            : (args.is_causal ? FMHA_RUN_ONE(ShapeQK8Gqa, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa, true)
                              : FMHA_RUN_ONE(ShapeQK8Gqa, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa, false));
      } else {
        return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
      }
    }
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    // Split-KV epilogue spills with the 64-row BDPAS tile, so cap it at 32 Q rows.
    else if (total_rows <= 32 || (BlockScale && !fmha_blhd_layout(args) && use_split))
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if constexpr (BlockScale)
      // fmha-split-label: rows64_gqa
      return FMHA_RUN_NO_SPLIT(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_NO_SPLIT
    #undef FMHA_RUN_BLHD
    #undef FMHA_RUN_SPLIT
    #undef FMHA_RUN_ONE
    #undef FMHA_SPLIT_KV_PREFETCH_OPT
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_decode_mixed_precision(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_decode_qfp16_kvfp8_mmafp16(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qfp16KvFp8MmaFp16Dtypes{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_decode_qbf16_kvfp8_mmabf16(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qbf16KvFp8MmaBf16Dtypes{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_decode_qbf16_kvfp8_mmafp8(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qbf16KvFp8MmaFp8Dtypes{}, args);
}

} // namespace MHA_NAMESPACE::device
