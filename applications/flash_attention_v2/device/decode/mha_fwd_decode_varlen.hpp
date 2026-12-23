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
    \brief Flash Attention V2 forward decode (variable KV length): definition of
    xe_fmha_fwd_decode_varlen<HeadDim>().

    Every request has one query token and its own KV length (cache + new tokens). The dynamic
    split-KV kernel packs the GQA group of a KV head into the Q tile and splits each request's
    KV sequence over the partitions it needs; a reduction kernel combines the partitions.

    Causal masking is a no-op here: the launcher rejects any request whose query length is not 1,
    and the single query token is aligned to the end of its KV sequence, so it attends to every
    KV row. Causal calls therefore run the non-causal kernels, which return the same bits, and
    no causal kernel is instantiated.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "device/decode/mha_fwd_decode_blhd_flat_config.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Configuration selection of xe_fmha_fwd_decode_varlen<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdDecodeVarlen;

template <>
struct XeFmhaFwdDecodeVarlen<64> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{}, Schedule{})` with the dynamic split-KV configuration selected for
  // `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr int PipelineStages = 1;

    using HeadDimSize = _64;

    using KVTileSizeBase = std::conditional_t<dtype::is_fp8<D> || dtype::is_bf16<D>, _128, _64>;
    using KVTileSize = std::conditional_t<dtype::is_mx<D>, _256, KVTileSizeBase>;
    using PVTileN = std::conditional_t<dtype::is_mx<D>, _32, _64>;
    using QKTileK = _64;
    using QKTileK16 = QKTileK;
    using SGTileQ = _8;
    using SubgroupsK = std::conditional_t<dtype::is_mx<D> || dtype::is_bf16<D>, _8, _4>;

    using KVTileSizeLargeBase = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using KVTileSizeLargeRows = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _64, KVTileSizeLargeBase>;
    using SubgroupsKLargeRows = _4;
    using KVTileSize64 = KVTileSizeLargeRows;
    using SubgroupsK64 = std::conditional_t<dtype::is_mx<D>, _1, SubgroupsKLargeRows>;

    using ShapeQK8 = Shape<_8, KVTileSize, QKTileK>;
    using ShapePV8 = Shape<_8, PVTileN, KVTileSize>;
    using ShapeOut8 = Shape<_8, HeadDimSize>;
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16 = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16 = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24 = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24 = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32 = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32 = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK40 = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40 = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48 = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48 = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64 = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64 = Shape<_64, PVTileN, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    #define FMHA_RUN_VARLEN(CAUSAL, QK, PV, OUT, SGL)                                      \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, true>{}) \
         : visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))

    // One query token sees its whole KV sequence, so causal calls run the non-causal kernel.
    #define FMHA_RUN_Q(QK, PV, OUT, SGL) FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL)

    // Packed Q rows = GQA group * Q length; decode varlen requires Q length = 1.
    const int total_rows = args.num_heads_q / args.num_heads_kv;

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 24)
        return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 40)
        return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if (total_rows <= 48)
        return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_VARLEN
  }
};

template <>
struct XeFmhaFwdDecodeVarlen<96> {
  using Formats = dtype::VarlenDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the dynamic split-KV configuration selected for
  // `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr int PipelineStages = 1;

    using HeadDimSize = _96;

    using KVTileSizeBase = std::conditional_t<dtype::is_fp8<D>, _128, _64>;
    using KVTileSize = std::conditional_t<dtype::is_mx<D>, _256, KVTileSizeBase>;
    using PVTileN = _32;
    using QKTileK = _32;
    using QKTileK16 = QKTileK;
    using SGTileQ = _8;
    using SubgroupsK = std::conditional_t<dtype::is_mx<D>, _8, _4>;

    using KVTileSizeLargeBase = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using KVTileSizeLargeRows = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _64, KVTileSizeLargeBase>;
    using SubgroupsKLargeRows = _4;
    using KVTileSize64 = KVTileSizeLargeRows;
    using SubgroupsK64 = std::conditional_t<dtype::is_mx<D>, _1, SubgroupsKLargeRows>;

    using ShapeQK8 = Shape<_8, KVTileSize, QKTileK>;
    using ShapePV8 = Shape<_8, PVTileN, KVTileSize>;
    using ShapeOut8 = Shape<_8, HeadDimSize>;
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16 = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16 = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24 = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24 = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32 = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32 = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK40 = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40 = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48 = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48 = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64 = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64 = Shape<_64, PVTileN, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    #define FMHA_RUN_VARLEN(CAUSAL, QK, PV, OUT, SGL)                                      \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, true>{}) \
         : visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))

    // One query token sees its whole KV sequence, so causal calls run the non-causal kernel.
    #define FMHA_RUN_Q(QK, PV, OUT, SGL) FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL)

    // Packed Q rows = GQA group * Q length; decode varlen requires Q length = 1.
    const int total_rows = args.num_heads_q / args.num_heads_kv;

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 24)
        return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 40)
        return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if (total_rows <= 48)
        return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_VARLEN
  }
};

template <>
struct XeFmhaFwdDecodeVarlen<128> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{}, Schedule{})` with the dynamic split-KV configuration selected for
  // `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr int PipelineStages = 1;

    using HeadDimSize = _128;

    using KVTileSizeBase = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using KVTileSize = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _128, KVTileSizeBase>;
    using PVTileNBase = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using PVTileNNonMx = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _64, PVTileNBase>;
#if INTEL_TARGET_XE35
    using PVTileNMx = std::conditional_t<dtype::is_mxfp8<D>, _64, _32>;
#else
    using PVTileNMx = _32;
#endif
    using PVTileN = std::conditional_t<dtype::is_mx<D>, PVTileNMx, PVTileNNonMx>;
    using QKTileK = std::conditional_t<dtype::is_mx<D>, _64, _128>;
    using QKTileK16 = std::conditional_t<dtype::is_fp8<D>, QKTileK, _64>;
    using SGTileQ = _8;
    using SubgroupsK = _8;

    using KVTileSize32 = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _256, KVTileSize>;
    using PVTileN32 = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _128, PVTileN>;
    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using PVTileNLargeRows = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _128, PVTileN>;
    using SubgroupsKLargeRows = _4;
    using KVTileSize64 = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _64, KVTileSizeLargeRows>;
    using SubgroupsK64 = std::conditional_t<dtype::is_mx<D>, _1, SubgroupsKLargeRows>;

    using ShapeQK8 = Shape<_8, KVTileSize, QKTileK>;
    using ShapePV8 = Shape<_8, PVTileN, KVTileSize>;
    using ShapeOut8 = Shape<_8, HeadDimSize>;
    using ShapeOut8_V32 = Shape<_8, _32>;
    using ShapePV8_V64 = Shape<_8, _64, KVTileSize>;
    using ShapeOut8_V64 = Shape<_8, _64>;
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;
    using SubgroupLayoutQK8_1SG = Layout<Shape<_1, _1, _1>>;
    using SubgroupLayoutQK8_4SG = Layout<Shape<Int<8 / SGTileQ::value>, _4, _1>>;

    using ShapeQK8_1SG = Shape<_8, _32, QKTileK>;
    using ShapePV8_1SG_V64 = Shape<_8, _64, _32>;
    using ShapePV8_1SG_V128 = Shape<_8, _128, _32>;
    using ShapeQK8KV64 = Shape<_8, _64, QKTileK>;
    using ShapePV8KV64_V128 = Shape<_8, _128, _64>;
    using ShapeQK8KV128 = Shape<_8, _128, _128>;
    using ShapePV8KV128_V64 = Shape<_8, _64, _128>;
    using ShapePV8KV128_V128 = Shape<_8, _128, _128>;
    using ShapeQK8KV256 = Shape<_8, _256, _128>;
    using ShapePV8KV256 = Shape<_8, std::conditional_t<BlockScale && !dtype::is_mxfp8<D>, _64, _128>, _256>;
    using ShapePV8KV256_V64 = Shape<_8, _64, _256>;
    using ShapeQK8KV512 = Shape<_8, _512, QKTileK>;
    using ShapePV8KV512_V32 = Shape<_8, _32, _512>;
    using ShapePV8KV512_V64 = Shape<_8, _64, _512>;

    using ShapeQK16 = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16 = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using ShapePV16_V64 = Shape<_16, _64, KVTileSize>;
    using ShapeOut16_V64 = Shape<_16, _64>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;
    using SubgroupLayoutQK16_2SG = Layout<Shape<_2, _1, _1>>;
    using SubgroupLayoutQK16_8SG = Layout<Shape<Int<16 / SGTileQ::value>, _4, _1>>;

    using ShapeQK16_2SG = Shape<_16, _32, QKTileK>;
    using ShapePV16_2SG_V64 = Shape<_16, _64, _32>;
    using ShapeQK16FullD = Shape<_16, _128, _128>;
    using ShapePV16KV128_V64 = Shape<_16, _64, _128>;
    using ShapePV16KV128_V128 = Shape<_16, _128, _128>;
    using ShapeQK16KV256 = Shape<_16, _256, std::conditional_t<BlockScale && !dtype::is_mxfp8<D>, _64, _128>>;
    using ShapePV16KV256 = Shape<_16, std::conditional_t<BlockScale && !dtype::is_mxfp8<D>, _64, _128>, _256>;
    using ShapePV16KV256_V64 = Shape<_16, _64, _256>;
    using ShapeQK16KV512 = Shape<_16, _512, QKTileK>;
    using ShapePV16KV512_V64 = Shape<_16, _64, _512>;

    using ShapeQK16Small = Shape<_16, KVTileSizeLargeRows, QKTileK16>;
    using ShapePV16Small = Shape<_16, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK16Small = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK24 = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24 = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32 = Shape<_32, KVTileSize32, QKTileK>;
    using ShapePV32 = Shape<_32, PVTileN32, KVTileSize32>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK40 = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40 = Shape<_40, PVTileNLargeRows, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48 = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48 = Shape<_48, PVTileNLargeRows, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64 = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64 = Shape<_64, PVTileNLargeRows, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    #define FMHA_RUN_VARLEN_PF(CAUSAL, QK, PV, OUT, SGL, DIS_PF)                           \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                   DIS_PF, true>{})                                        \
         : visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                   DIS_PF>{}))

    #define FMHA_RUN_VARLEN(CAUSAL, QK, PV, OUT, SGL)                                      \
      FMHA_RUN_VARLEN_PF(CAUSAL, QK, PV, OUT, SGL,                                         \
                         (dtype::is_fp8<D> && cute::get<0>(QK{}) <= 8 ? 1 : -1))

    #define FMHA_RUN_PERSISTENT_NOPF(QK, PV, OUT, SGL)                                     \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                   1, true>{})                                              \
         : visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                   1>{}))

    #define FMHA_RUN_GQA_VARLEN(QK, PV, OUT, SGL, DISABLE_PF, STAGES)                               \
      (fmha_blhd_layout(args)                                                                       \
         ? visit(XeFmhaFwdConfig<false, /*BlockScale=*/false, QK, PV, OUT, SGL, void, STAGES,       \
                                 ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{}, \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,          \
                                   DISABLE_PF, /*BlhdLayout=*/true, /*DecodeVarLen=*/true>{})       \
         : visit(XeFmhaFwdConfig<false, /*BlockScale=*/false, QK, PV, OUT, SGL, void, STAGES,       \
                                 ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{}, \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>,          \
                                   DISABLE_PF, /*BlhdLayout=*/false, /*DecodeVarLen=*/true>{}))

    // One query token sees its whole KV sequence, so causal calls run the non-causal kernel.
    #define FMHA_RUN_Q(QK, PV, OUT, SGL) FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL)

    // Packed Q rows = GQA group * Q length; decode varlen requires Q length = 1.
    const int total_rows = args.num_heads_q / args.num_heads_kv;

#if INTEL_TARGET_XE35
    int64_t const base_units = int64_t(args.batch) * args.num_heads_kv;
    int64_t const total_kv_len = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
    bool const strided_nhd = fmha_blhd_layout(args) && args.num_heads_kv >= 2;

    if constexpr (dtype::is_fp8<D>) {
      bool const fp8_k_fits_l2 = (base_units * total_kv_len) <= (256ll * 1024);
      bool const fp8_bu16 = base_units >= 16 && base_units < 32;

      if (total_kv_len > 256 && total_kv_len <= 512) {
        // fmha-split-label: fp8_kv512_v32_rows8
        if (fp8_bu16 && total_rows <= 8)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV512, ShapePV8KV512_V32, ShapeOut8_V32, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: fp8_kv512_v64_rows16
        if ((fp8_bu16 || base_units == 32) && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16KV512, ShapePV16KV512_V64, ShapeOut16_V64, SubgroupLayoutQK16, 1, PipelineStages);
        // fmha-split-label: fp8_kv512_v64_rows8
        if (base_units == 32 && total_rows <= 8)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV512, ShapePV8KV512_V64, ShapeOut8_V64, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: fp8_kv256_v128_rows16_8sg
        if (base_units == 64 && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16_8SG, 1, PipelineStages);
      }

      // Zero-SLM (ReduceK == 1) 1-SG Q8 and 2-SG Q16 with prefetch + preload_v on high-batch grids.
      if (base_units >= 128) {
        // fmha-split-label: fp8_kv32_rows8_1sg
        if (total_rows <= 8 && total_kv_len > 512 && total_kv_len <= 2048)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8_1SG, ShapePV8_1SG_V64, ShapeOut8, SubgroupLayoutQK8_1SG, 0, PipelineStages);
        // fmha-split-label: fp8_kv32_rows16_2sg
        if (total_rows > 8 && total_rows <= 16 && total_kv_len <= 2048)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16_2SG, ShapePV16_2SG_V64, ShapeOut16, SubgroupLayoutQK16_2SG, 0, PipelineStages);
      }

      // Single-kernel V-split doubles WG occupancy without a split-K reduction pass.
      if (fp8_bu16 && total_kv_len > 512 && fp8_k_fits_l2) {
        // fmha-split-label: fp8_v64_rows8
        if (total_rows <= 8)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8, ShapePV8_V64, ShapeOut8_V64, SubgroupLayoutQK8, 0, PipelineStages);
        // fmha-split-label: fp8_v64_rows16
        if (total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16_V64, ShapeOut16_V64, SubgroupLayoutQK16, 0, PipelineStages);
      }

      // Multi-wave KV=128 tiles for medium caches on saturated grids.
      // fmha-split-label: fp8_rows8_kv128
      if (total_rows <= 8
          && ((base_units == 32 && total_kv_len > 512)
              || (base_units >= 64 && total_kv_len > 512 && total_kv_len <= 2048)))
        return FMHA_RUN_GQA_VARLEN(ShapeQK8KV128, ShapePV8KV128_V128, ShapeOut8, SubgroupLayoutQK8_4SG, 1, PipelineStages);
      // fmha-split-label: fp8_rows16_kv128
      if (total_rows > 8 && total_rows <= 16 && base_units >= 64 && total_kv_len <= 2048)
        return FMHA_RUN_GQA_VARLEN(ShapeQK16FullD, ShapePV16KV128_V128, ShapeOut16, SubgroupLayoutQK16_8SG, 1, PipelineStages);

      // Saturated grids (P=1): direct GQA kernel avoids split-K overhead and engages the
      // 1-WG/XeCore SLM cap on long caches (> 4096) for both HND and NHD layouts.
      if (base_units >= 32 && total_rows <= 16) {
        bool const fp8_nhd_pf = strided_nhd && total_kv_len > 4096;
        // fmha-split-label: fp8_gqa_rows8
        if (total_rows <= 8)
          return fp8_nhd_pf
              ? FMHA_RUN_GQA_VARLEN(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, 0, PipelineStages)
              : FMHA_RUN_GQA_VARLEN(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: fp8_gqa_rows16
        return fp8_nhd_pf
            ? FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, 0, PipelineStages)
            : FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, 1, PipelineStages);
      }
    }

    if constexpr (dtype::is_bf16<D>) {
      // fmha-split-label: bf16_kv256_v64_rows8_8sg
      if (total_rows <= 8 && base_units >= 16
          && ((base_units < 64 && total_kv_len <= 512)
              || (base_units < 32 && total_kv_len <= 2048)))
        return FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256_V64, ShapeOut8_V64, SubgroupLayoutQK8, 1, PipelineStages);
      if (total_kv_len <= 512) {
        // fmha-split-label: bf16_kv256_v64_rows8_4sg
        if (base_units >= 64 && total_rows <= 8)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256_V64, ShapeOut8_V64, SubgroupLayoutQK8_4SG, 1, PipelineStages);
        // fmha-split-label: bf16_kv256_v128_rows8_8sg
        if (base_units >= 16 && base_units < 32 && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: bf16_kv256_v64_rows16_8sg
        if (base_units == 32 && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16KV256, ShapePV16KV256_V64, ShapeOut16_V64, SubgroupLayoutQK16_8SG, 1, PipelineStages);
        // fmha-split-label: bf16_kv256_v128_rows16_8sg
        if (base_units >= 64 && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16_8SG, 1, PipelineStages);
      }
      // fmha-split-label: bf16_v64_rows16
      if (total_rows <= 16
          && ((base_units >= 16 && base_units < 32 && total_kv_len <= 16384)
              || (base_units >= 128 && total_rows > 8 && total_kv_len > 512 && total_kv_len <= 2048)))
        return FMHA_RUN_GQA_VARLEN(ShapeQK16FullD, ShapePV16KV128_V64, ShapeOut16_V64, SubgroupLayoutQK16, 0, PipelineStages);
      // Saturated grids (P=1): direct GQA avoids split-K launch/partition overhead;
      // enable KV prefetch on strided NHD (e.g. Hkv >= 2) to hide 2D load latency.
      if (base_units >= 32 && total_rows <= 16) {
        // fmha-split-label: bf16_gqa_rows8
        if (total_rows <= 8)
          return strided_nhd
              ? FMHA_RUN_GQA_VARLEN(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, 0, PipelineStages)
              : FMHA_RUN_GQA_VARLEN(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: bf16_gqa_rows16
        return strided_nhd
            ? FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, 0, PipelineStages)
            : FMHA_RUN_GQA_VARLEN(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, 1, PipelineStages);
      }
    }

    if constexpr (dtype::is_mxfp8<D>) {
      // Short-to-medium cache MXFP8 decode benefits from 4-SG KV=128 multi-wave occupancy over 8-SG KV=256.
      // On strided NHD (Hkv >= 2), switch to 8-SG KV=256 above 2K so 4K avoids 4-SG latency stalls.
      // fmha-split-label: mxfp8_rows8_kv128
      if (base_units >= 64 && total_kv_len <= (strided_nhd ? 2064 : 4100) && total_rows <= 8)
        return FMHA_RUN_VARLEN_PF(false, ShapeQK8KV128, ShapePV8KV128_V128, ShapeOut8, SubgroupLayoutQK8_4SG, 1);
      // Match Fixed MXFP8 (QKTileK=128, PVTileN=128, VTiles=1); keep KV prefetch on strided NHD
      // up to 16K and suppress it above 16K to avoid L2 thrashing at ultra-long KV (24k-128k).
      bool const mxfp8_nhd_nopf = strided_nhd && total_kv_len > 16384;
      if (total_rows <= 8)
        // fmha-split-label: mxfp8_rows8_kv256
        return mxfp8_nhd_nopf
            ? FMHA_RUN_VARLEN_PF(false, ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8, 1)
            : FMHA_RUN_VARLEN_PF(false, ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8, -1);
      if (total_rows <= 16)
        // fmha-split-label: mxfp8_rows16_kv256
        return mxfp8_nhd_nopf
            ? FMHA_RUN_VARLEN_PF(false, ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16, 1)
            : FMHA_RUN_VARLEN_PF(false, ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16, -1);
    }

    if constexpr (dtype::is_qfp16_kvfp8_mmafp16<D>) {
      // On long strided NHD caches, limit V-split to grids that tolerate
      // uneven request lengths. Larger batches can leave most V tiles idle.
      bool const long_nhd = strided_nhd && total_kv_len > 16384;
      bool const small_batch_or_rows = args.batch <= 4 || total_rows <= 8;
      if constexpr (BlockScale) {
        // fmha-split-label: mixed_rows8_4sg
        if (base_units >= 64 && total_kv_len > 512 && total_kv_len <= 2064 && total_rows <= 8)
          return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8_4SG);
      } else {
        bool const mixed_k_fits_l2 = (base_units * total_kv_len) <= (256ll * 1024);
        bool const mixed_bu16 = base_units >= 16 && base_units < 32;
        bool const long_vsplit = long_nhd && ((base_units == 16 && args.batch <= 2)
                                           || (base_units == 32 && small_batch_or_rows));
        if (total_kv_len > 256 && total_kv_len <= 512) {
          // fmha-split-label: mixed_kv512_v32_rows8
          if (mixed_bu16 && total_rows <= 8)
            return FMHA_RUN_GQA_VARLEN(ShapeQK8KV512, ShapePV8KV512_V32, ShapeOut8_V32, SubgroupLayoutQK8, 1, PipelineStages);
          // fmha-split-label: mixed_kv512_v64_rows16
          if (mixed_bu16 && total_rows > 8 && total_rows <= 16)
            return FMHA_RUN_GQA_VARLEN(ShapeQK8KV512, ShapePV8KV512_V64, ShapeOut8_V64, SubgroupLayoutQK8, 1, PipelineStages);
        }
        // Single-kernel V-split doubles WG occupancy without a split-K reduction pass while keeping K in L2.
        // fmha-split-label: mixed_v64_rows16
        if (total_rows <= 16 && total_kv_len > 512
            && ((mixed_bu16 && mixed_k_fits_l2) || long_vsplit))
          return FMHA_RUN_GQA_VARLEN(ShapeQK16KV256, ShapePV16KV256_V64, ShapeOut16_V64, SubgroupLayoutQK16, 0, PipelineStages);
        // fmha-split-label: mixed_kv256_v64_rows8_nopf
        if (total_rows <= 8 && (base_units == 32 || base_units == 64) && total_kv_len <= 512)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256_V64, ShapeOut8_V64, SubgroupLayoutQK8, 1, PipelineStages);
        // fmha-split-label: mixed_kv128_v64_rows8_pf
        if (total_rows <= 8 && base_units == 32 && total_kv_len > 512 && total_kv_len <= 16384)
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV128, ShapePV8KV128_V64, ShapeOut8_V64, SubgroupLayoutQK8_4SG, 0, PipelineStages);
        // Zero-SLM 1-SG Q8 with prefetch on high-batch grids.
        // fmha-split-label: mixed_kv32_v128_rows8_1sg_pf
        if (base_units >= 128
            && ((total_rows <= 8 && total_kv_len > 512 && total_kv_len <= 2048)
                || (total_rows > 8 && total_rows <= 16 && total_kv_len <= 512)
                || (base_units == 128 && total_rows > 8 && total_rows <= 12
                    && total_kv_len > 512 && total_kv_len <= 2048)))
          return FMHA_RUN_GQA_VARLEN(ShapeQK8_1SG, ShapePV8_1SG_V128, ShapeOut8, SubgroupLayoutQK8_1SG, 0, PipelineStages);
        // fmha-split-label: mixed_kv64_v128_rows8_4sg_pf
        if (total_rows <= 8
            && ((base_units == 64 && total_kv_len > 512 && total_kv_len <= 16384)
                || (base_units >= 128 && total_kv_len <= 512)))
          return FMHA_RUN_GQA_VARLEN(ShapeQK8KV64, ShapePV8KV64_V128, ShapeOut8, SubgroupLayoutQK8_4SG, 0, PipelineStages);
        // fmha-split-label: mixed_rows16_8sg
        if (total_rows > 8 && total_rows <= 16 && base_units >= 64 && total_kv_len <= 2048)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16FullD, ShapePV16KV128_V128, ShapeOut16, SubgroupLayoutQK16_8SG, 1, PipelineStages);
        // fmha-split-label: mixed_rows16_bu32
        if (total_rows > 8 && total_rows <= 16 && base_units == 32 && total_kv_len <= 2560)
          return FMHA_RUN_GQA_VARLEN(ShapeQK16FullD, ShapePV16KV128_V128, ShapeOut16, SubgroupLayoutQK16, 0, PipelineStages);
        // Saturated grids on long caches: direct GQA KV=256 with 1-WG/XeCore SLM cap matches
        // Fixed HND (prefetch off) and strided NHD (prefetch on) throughput on long KV caches.
        if (base_units >= 64 && total_rows <= 16
            && ((total_rows <= 8 && total_kv_len > 4096)
                || (total_rows > 8 && total_kv_len > (strided_nhd ? 8192 : 16384)))) {
          // fmha-split-label: mixed_gqa_rows8_kv256
          if (total_rows <= 8)
            return strided_nhd
                ? FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8, 0, PipelineStages)
                : FMHA_RUN_GQA_VARLEN(ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8, 1, PipelineStages);
          // fmha-split-label: mixed_gqa_rows16_kv256
          return strided_nhd
              ? FMHA_RUN_GQA_VARLEN(ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16, 0, PipelineStages)
              : FMHA_RUN_GQA_VARLEN(ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16, 1, PipelineStages);
        }
      }
      // Long caches (split-KV / BlockScale): KV=256 engages the 1-WG/XeCore SLM cap while
      // preserving KV prefetch for strided NHD and dynamic split-KV for smaller grids.
      bool const prefer_kv128 = BlockScale && long_nhd && small_batch_or_rows
                             && (base_units == 16 || base_units == 32);
      if (((total_kv_len > 16384 && !prefer_kv128)
           || (total_kv_len >= 4096 && base_units >= 64 && BlockScale && total_rows <= 8)
           || (total_kv_len > 8192 && base_units >= 64 && args.num_heads_kv >= 2
               && (BlockScale || fmha_blhd_layout(args))))
          && total_rows <= 16) {
        // fmha-split-label: mixed_rows8_kv256
        if (total_rows <= 8)
          return FMHA_RUN_Q(ShapeQK8KV256, ShapePV8KV256, ShapeOut8, SubgroupLayoutQK8);
        // fmha-split-label: mixed_rows16_kv256
        return FMHA_RUN_Q(ShapeQK16KV256, ShapePV16KV256, ShapeOut16, SubgroupLayoutQK16);
      }
    }
    if constexpr (dtype::is_bf16<D>) {
      int64_t const base_units = int64_t(args.batch) * args.num_heads_kv;
      int64_t const total_kv_len = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
      if (base_units >= 32 && total_kv_len > 512 && total_rows <= 8)
        // fmha-split-label: bf16_rows8_noprefetch
        return FMHA_RUN_PERSISTENT_NOPF(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    }
#endif

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 24)
        return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 40)
        return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if (total_rows <= 48)
        return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_GQA_VARLEN
    #undef FMHA_RUN_PERSISTENT_NOPF
    #undef FMHA_RUN_VARLEN
    #undef FMHA_RUN_VARLEN_PF
  }
};

template <>
struct XeFmhaFwdDecodeVarlen<192> {
  using Formats = dtype::VarlenDtypes;

  // Calls `visit(Config{}, Schedule{})` with the dynamic split-KV configuration selected for
  // `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr int PipelineStages = 1;

    using HeadDimSize = _192;

    using KVTileSize = std::conditional_t<dtype::is_mx<D>, _256, _128>;
    using PVTileN = _32;
    using QKTileK = _64;
    using QKTileK16 = QKTileK;
    using SGTileQ = _8;
    using SubgroupsK = std::conditional_t<dtype::is_fp8<D>, _4, _8>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using SubgroupsKLargeRows = _4;
    using KVTileSize64 = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _64, KVTileSizeLargeRows>;
    using SubgroupsK64 = std::conditional_t<dtype::is_mx<D>, _1, SubgroupsKLargeRows>;

    using ShapeQK8 = Shape<_8, KVTileSize, QKTileK>;
    using ShapePV8 = Shape<_8, PVTileN, KVTileSize>;
    using ShapeOut8 = Shape<_8, HeadDimSize>;
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16 = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16 = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK24 = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24 = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32 = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32 = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK40 = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40 = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48 = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48 = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64 = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64 = Shape<_64, PVTileN, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    #define FMHA_RUN_VARLEN(CAUSAL, QK, PV, OUT, SGL)                                      \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, true>{}) \
         : visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))

    // One query token sees its whole KV sequence, so causal calls run the non-causal kernel.
    #define FMHA_RUN_Q(QK, PV, OUT, SGL) FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL)

    // Packed Q rows = GQA group * Q length; decode varlen requires Q length = 1.
    const int total_rows = args.num_heads_q / args.num_heads_kv;

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 24)
        return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    if constexpr (!dtype::is_mx<D>) {
      if (total_rows <= 40)
        return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if (total_rows <= 48)
        return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_VARLEN
  }
};

template <>
struct XeFmhaFwdDecodeVarlen<256> {
  using Formats = dtype::DecodeVarlenD256Dtypes;

  template <int Rows>
  using MixedShapeQK = Shape<Int<Rows>, _64, _64>;
  template <int Rows, int Pv>
  using MixedShapePV = Shape<Int<Rows>, Int<Pv>, _64>;
  template <int Rows>
  using MixedShapeOut = Shape<Int<Rows>, _256>;
  template <int Rows>
  using MixedSubgroupLayout = Layout<Shape<Int<Rows / 8>, _4, _1>>;
  template <class D, int Rows, int Pv, bool GqaFusion = false>
  using MixedConfig = XeFmhaFwdMmaOpts<XeFmhaFwdConfig<false, false,
      MixedShapeQK<Rows>, MixedShapePV<Rows, Pv>, MixedShapeOut<Rows>,
      MixedSubgroupLayout<Rows>, void, 1, typename D::ElementQ, typename D::ElementK, typename D::ElementV,
      typename D::ElementScale, GqaFusion>, typename D::ElementMma>;

  // Calls `visit(Config{}, Schedule{})` with the decode configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr int PipelineStages = 1;

    using HeadDimSize = _256;

    using KVTileSizeBase = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using KVTileSize = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _64, KVTileSizeBase>;
    using PVTileN = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _32, _64>;
    using QKTileK = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _64, _128>;
    using QKTileK16 = QKTileK;
    using SGTileQ = std::conditional_t<
        dtype::is_qfp16_kvfp8_mmafp16<D> || dtype::is_mx<D>, _8, _4>;
    using SubgroupsK = std::conditional_t<dtype::is_mx<D>, _8, _4>;

    using KVTileSizeLargeBase = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using KVTileSizeLargeRows = std::conditional_t<dtype::is_qfp16_kvfp8_mmafp16<D>, _64, KVTileSizeLargeBase>;
    using SubgroupsKLargeRows = _2;
    using KVTileSize64 = std::conditional_t<dtype::is_mx<D>, _64, KVTileSizeLargeRows>;
    using SubgroupsK64 = SubgroupsKLargeRows;

    using ShapeQK8 = Shape<_8, KVTileSize, QKTileK>;
    using ShapePV8 = Shape<_8, PVTileN, KVTileSize>;
    using ShapeOut8 = Shape<_8, HeadDimSize>;
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK8Small = Shape<_8, KVTileSizeLargeRows, QKTileK>;
    using ShapePV8Small = Shape<_8, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK8Small = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK16 = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16 = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16Small = Shape<_16, KVTileSizeLargeRows, QKTileK16>;
    using ShapePV16Small = Shape<_16, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK16Small = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK24 = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24 = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<Int<24 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32 = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32 = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32Small = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32Small = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK32Small = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32Short32 = Shape<_32, _32, QKTileK>;
    using ShapePV32Short32 = Shape<_32, PVTileN, _32>;
    using SubgroupLayoutQK32Short32 = Layout<Shape<Int<32 / SGTileQ::value>, _1, _1>>;

    using ShapeQK40 = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40 = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48 = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48 = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64 = Shape<_64, KVTileSize64, QKTileK>;
    using ShapePV64 = Shape<_64, PVTileN, KVTileSize64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    using ShapeQK4 = Shape<_4, KVTileSize, QKTileK>;
    using ShapePV4 = Shape<_4, PVTileN, KVTileSize>;
    using ShapeOut4 = Shape<_4, HeadDimSize>;
    using SubgroupLayoutQK4 = Layout<Shape<Int<4 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK4Short16 = Shape<_4, _16, QKTileK>;
    using ShapePV4Short16 = Shape<_4, PVTileN, _16>;
    using SubgroupLayoutQK4Short = Layout<Shape<Int<4 / SGTileQ::value>, _1, _1>>;

    using ShapeQK8Short16 = Shape<_8, _16, QKTileK>;
    using ShapePV8Short16 = Shape<_8, PVTileN, _16>;
    using SubgroupLayoutQK8Short = Layout<Shape<Int<8 / SGTileQ::value>, _1, _1>>;
    using ShapeQK8Short64 = Shape<_8, _64, QKTileK>;
    using ShapePV8Short64 = Shape<_8, PVTileN, _64>;
    using SubgroupLayoutQK8Short64 = Layout<Shape<Int<8 / SGTileQ::value>, _2, _1>>;

    using ShapeQK16Short16 = Shape<_16, _16, QKTileK16>;
    using ShapePV16Short16 = Shape<_16, PVTileN, _16>;
    using SubgroupLayoutQK16Short = Layout<Shape<Int<16 / SGTileQ::value>, _1, _1>>;
    using ShapeQK16Short64 = Shape<_16, _64, QKTileK16>;
    using ShapePV16Short64 = Shape<_16, PVTileN, _64>;
    using SubgroupLayoutQK16Short64 = Layout<Shape<Int<16 / SGTileQ::value>, _2, _1>>;

    #define FMHA_RUN_VARLEN(CAUSAL, QK, PV, OUT, SGL, BLHD)                                \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,      \
                              ElementQ, ElementK, ElementV, ElementScale>{},              \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, BLHD>{})

    #define FMHA_RUN_PERSISTENT_NOPF(QK, PV, OUT, SGL)                                     \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, 1, true>{}) \
         : visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages, \
                                 ElementQ, ElementK, ElementV, ElementScale>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, 1, false>{}))

    // One query token sees its whole KV sequence, so causal calls run the non-causal kernel.
    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                   \
      (fmha_blhd_layout(args)                                                             \
         ? FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL, true)                                  \
         : FMHA_RUN_VARLEN(false, QK, PV, OUT, SGL, false))

    #define FMHA_RUN_PERHEAD(QK, PV, OUT, SGL)                                             \
      (fmha_blhd_layout(args)                                                              \
         ? visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,  \
                                 ElementQ, ElementK, ElementV, ElementScale>{},            \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, \
                                   -1, true, true>{})                                      \
         : visit(XeFmhaFwdConfig<false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,  \
                                 ElementQ, ElementK, ElementV, ElementScale>{},            \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, \
                                   -1, false, true>{}))

    // Packed Q rows = GQA group * Q length; decode varlen requires Q length = 1.
    const int total_rows = args.num_heads_q / args.num_heads_kv;
    int dispatch_rows = total_rows;

#if INTEL_TARGET_XE35
    // Other flat variants win only with uniform lengths and lose with random ones, which the host cannot tell apart.
    if constexpr (dtype::is_qbf16_kvfp8_mmabf16<D> && std::is_same_v<typename D::ElementK, cutlass::float_e4m3_t>) {
      if (fmha_blhd_flat_varlen_mmabf16_eligible(args))
        // fmha-split-label: blhd_flat_varlen_mmabf16_hkv4_g4
        return visit(XeFmhaFwdBlhdFlatDecodeConfig<4, 4, 256, cutlass::bfloat16_t, true>{});
    }
#endif

#if INTEL_TARGET_XE35
    if constexpr (dtype::is_bf16<D>) {
      int64_t const total_kv = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
      int64_t const base_units = int64_t(args.batch) * args.num_heads_kv;
      if (args.seq_len_qo == 1
          && total_kv > 0 && (total_rows == 8 || total_rows == 16)) {
        // Keep the automatically padded page layout unchanged when no page size is supplied.
        bool const has_page_size = args.page_size > 0;
        if (base_units <= 4 && total_kv <= (total_rows == 8 ? 256 : 128)
            && (fmha_blhd_layout(args) || args.page_table != nullptr)) {
          // Reuse KV16 for short per-head loops instead of specializing KV32.
          if (total_kv <= 64)
            // fmha-split-label: perhead_bf16_short16
            return FMHA_RUN_PERHEAD(ShapeQK4Short16, ShapePV4Short16, ShapeOut4, SubgroupLayoutQK4Short);
          // fmha-split-label: perhead_bf16_short128
          return FMHA_RUN_PERHEAD(ShapeQK4, ShapePV4, ShapeOut4, SubgroupLayoutQK4);
        }
        bool const short_kv_tile = total_kv <= 64 && (total_kv <= 16 || base_units <= 2048);
        bool const large_grid_kv64 = has_page_size && total_rows == 16
            && total_kv > 256 && total_kv <= 512 && base_units > 2048;
        if (short_kv_tile || large_grid_kv64) {
          if (total_kv <= 32) {
            if (total_rows == 8)
              // fmha-split-label: rows8_bf16_short16
              return FMHA_RUN_Q(ShapeQK8Short16, ShapePV8Short16,
                                     ShapeOut8, SubgroupLayoutQK8Short);
            // fmha-split-label: rows16_bf16_short16
            return FMHA_RUN_Q(ShapeQK16Short16, ShapePV16Short16,
                                   ShapeOut16, SubgroupLayoutQK16Short);
          }
          if (total_rows == 8)
            // fmha-split-label: rows8_bf16_short64
            return FMHA_RUN_Q(ShapeQK8Short64, ShapePV8Short64,
                                   ShapeOut8, SubgroupLayoutQK8Short64);
          // fmha-split-label: rows16_bf16_short64
          return FMHA_RUN_Q(ShapeQK16Short64, ShapePV16Short64,
                                 ShapeOut16, SubgroupLayoutQK16Short64);
        }
        if (has_page_size && total_rows == 16 && base_units >= 32
            && total_kv > 64 && total_kv <= 512) {
          // fmha-split-label: rows16_bf16_medium64
          return FMHA_RUN_Q(ShapeQK16Short64, ShapePV16Short64,
                                 ShapeOut16, SubgroupLayoutQK16);
        }
        if (total_rows == 8
            && ((total_kv <= 256 && base_units >= 1024
                 && (args.page_size == 0 || total_kv <= args.page_size))
                || (total_kv >= 4096 && base_units >= 128))) {
          // Q16 retains the one-page offset shortcut and caps residency at 2 WGs/XeCore (64 streams)
          // to prevent DRAM row-locality collapse on long-KV large grids (base_units >= 128).
          dispatch_rows = 16;
        }
      }
      if (args.seq_len_qo == 1 && total_kv > 0 && total_rows > 24 && total_rows <= 32) {
        if (total_kv <= 64)
          // fmha-split-label: rows32_bf16_short32
          return FMHA_RUN_Q(ShapeQK32Short32, ShapePV32Short32, ShapeOut32, SubgroupLayoutQK32Short32);
        if (base_units >= 128 && total_kv > 4096) {
          // 20 SGs/WG enforces 1 WG/XeCore with full L1 cache (no SLM carveout), avoiding L1
          // thrashing on large-grid long-KV workloads while retaining KV=64 latency hiding.
          dispatch_rows = 40;
        } else {
          // fmha-split-label: rows32_bf16_small
          return FMHA_RUN_Q(ShapeQK32Small, ShapePV32Small, ShapeOut32, SubgroupLayoutQK32Small);
        }
      }
      if (args.seq_len_qo == 1 && total_kv > 512 && total_rows <= 8) {
        if (dispatch_rows == 16)
          // fmha-split-label: bf16_rows16_noprefetch
          return FMHA_RUN_PERSISTENT_NOPF(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
        if (base_units >= 16 && base_units < 64)
          // fmha-split-label: bf16_rows8_kv64
          return FMHA_RUN_Q(ShapeQK8Short64, ShapePV8Short64, ShapeOut8, SubgroupLayoutQK8Short64);
        if (base_units >= 64 && base_units < 256)
          // fmha-split-label: bf16_rows8_kv64_noprefetch
          return FMHA_RUN_PERSISTENT_NOPF(ShapeQK8Short64, ShapePV8Short64, ShapeOut8, SubgroupLayoutQK8Short64);
        if (base_units >= 256)
          // fmha-split-label: bf16_rows8_noprefetch
          return FMHA_RUN_PERSISTENT_NOPF(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      }
    }
#else
    // Non-Xe35 BLHD bf16 fallback: 40-row tile (64-row KV tile) hides memory latency better
    // than the 32-row tile on head-interleaved K/V.
    if constexpr (dtype::is_bf16<D>) {
      if (fmha_blhd_layout(args) && dispatch_rows > 24 && dispatch_rows <= 32)
        dispatch_rows = 40;
    }
#endif

    if constexpr (dtype::is_qbf16_kvfp8_mmabf16<D>) {
      using Selector = XeFmhaFwdDecodeVarlen<256>;
      int const rows = total_rows;
      bool const nhd = fmha_blhd_layout(args);
      using ShortSchedule = XeFmhaFwdSchedule<
          MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, 1, true, true>;
      using NhdSchedule = XeFmhaFwdSchedule<
          MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, true>;
      using HndSchedule = XeFmhaFwdSchedule<
          MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>;
      using ShortScheduleHnd = XeFmhaFwdSchedule<
          MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, 1, false, true>;
      using Pv64ScheduleHnd = XeFmhaFwdSchedule<
          MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, false>;

      // The per-head schedules build paged-KV kernels only, so BHLD needs a page table.
      if (rows > 1 && rows <= 32 && (nhd || args.page_table != nullptr)) {
        int const cores = query_sm_count(*args.queue);
        int64_t const total_kv = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
        if (total_kv <= 128) {
          // Per-head scheduling exposes more workgroups on small grids; otherwise pack GQA.
          if (rows <= 16 && int64_t(args.batch) * args.num_heads_q <= 2 * cores) {
            if (rows <= 8)
              // fmha-split-label: mixed_head8
              return nhd ? visit(Selector::MixedConfig<D, 8, 64>{}, ShortSchedule{})
                         : visit(Selector::MixedConfig<D, 8, 64>{}, ShortScheduleHnd{});
            // fmha-split-label: mixed_head16
            return nhd ? visit(Selector::MixedConfig<D, 16, 64>{}, ShortSchedule{})
                       : visit(Selector::MixedConfig<D, 16, 64>{}, ShortScheduleHnd{});
          }
          if (rows <= 8)
            // fmha-split-label: mixed_short8
            return nhd ? visit(Selector::MixedConfig<D, 8, 64, true>{}, ShortSchedule{})
                       : visit(Selector::MixedConfig<D, 8, 64, true>{}, ShortScheduleHnd{});
          if (rows <= 16)
            // fmha-split-label: mixed_short16
            return nhd ? visit(Selector::MixedConfig<D, 16, 64, true>{}, ShortSchedule{})
                       : visit(Selector::MixedConfig<D, 16, 64, true>{}, ShortScheduleHnd{});
          // fmha-split-label: mixed_short32
          return nhd ? visit(Selector::MixedConfig<D, 32, 64, true>{}, ShortSchedule{})
                     : visit(Selector::MixedConfig<D, 32, 64, true>{}, ShortScheduleHnd{});
        }
        if (int64_t(args.batch) * args.num_heads_kv <= cores) {
          if (rows <= 8)
            // fmha-split-label: mixed_pv64_8
            return nhd ? visit(Selector::MixedConfig<D, 8, 64>{}, NhdSchedule{})
                       : visit(Selector::MixedConfig<D, 8, 64>{}, Pv64ScheduleHnd{});
          if (rows <= 16)
            // fmha-split-label: mixed_pv64_16
            return nhd ? visit(Selector::MixedConfig<D, 16, 64>{}, NhdSchedule{})
                       : visit(Selector::MixedConfig<D, 16, 64>{}, Pv64ScheduleHnd{});
          // fmha-split-label: mixed_pv64_32
          return nhd ? visit(Selector::MixedConfig<D, 32, 64>{}, NhdSchedule{})
                     : visit(Selector::MixedConfig<D, 32, 64>{}, Pv64ScheduleHnd{});
        }
      }

      #define FMHA_RUN_MIXED(ROWS) \
        (nhd ? visit(Selector::MixedConfig<D, ROWS, 32>{}, NhdSchedule{}) \
             : visit(Selector::MixedConfig<D, ROWS, 32>{}, HndSchedule{}))
      if (rows <= 8)
        // fmha-split-label: mixed_rows8
        return FMHA_RUN_MIXED(8);
      if (rows <= 16)
        // fmha-split-label: mixed_rows16
        return FMHA_RUN_MIXED(16);
      if (rows <= 32)
        // fmha-split-label: mixed_rows32
        return FMHA_RUN_MIXED(32);
      // fmha-split-label: mixed_rows64
      return FMHA_RUN_MIXED(64);
      #undef FMHA_RUN_MIXED
    } else {
#if INTEL_TARGET_XE35
      if constexpr (dtype::is_fp8<D>) {
        if (dispatch_rows <= 8)
          // fmha-split-label: rows8_fp8_small
          return FMHA_RUN_Q(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
        if (dispatch_rows <= 16)
          // fmha-split-label: rows16_fp8_small
          return FMHA_RUN_Q(ShapeQK16Small, ShapePV16Small, ShapeOut16, SubgroupLayoutQK16Small);
      }
#endif
      if (dispatch_rows <= 8)
        return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      if (dispatch_rows <= 16)
        return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      if constexpr (!dtype::is_mx<D>) {
        if (dispatch_rows <= 24)
          return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
      }
      if (dispatch_rows <= 32)
        return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      if constexpr (!dtype::is_mx<D>) {
        if (dispatch_rows <= 40)
          return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
        if (dispatch_rows <= 48)
          return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
      }
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
    }

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_PERSISTENT_NOPF
    #undef FMHA_RUN_VARLEN
    #undef FMHA_RUN_PERHEAD
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_decode_varlen(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeVarlen<HeadDim>;
  return detail::fmha_fwd_run_select<true, Select>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
