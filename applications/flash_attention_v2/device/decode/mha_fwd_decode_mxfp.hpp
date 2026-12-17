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
    \brief Flash Attention V2 forward decode (MX block-scaled data): definition of
    xe_fmha_fwd_decode_mxfp<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Configuration selection of xe_fmha_fwd_decode_mxfp<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdDecodeMxfp;

template <>
struct XeFmhaFwdDecodeMxfp<64> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul

#define KV_TILE_SIZE _256

    using PVTileN  = _32;
    using QKTileK    = _64;
    using HeadDimSize = _64;

    using SGTileQ = _8;
    using SubgroupsK = _8;

    using ShapeQK8  = Shape<_8,  KV_TILE_SIZE, QKTileK>;   // (q,k,d)
    using ShapePV8  = Shape<_8,  PVTileN, KV_TILE_SIZE>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KV_TILE_SIZE, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KV_TILE_SIZE>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KV_TILE_SIZE, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KV_TILE_SIZE>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK64  = Shape<_64, _64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, _64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupsK64 = _1;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KV_TILE_SIZE::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const bool use_split =  total_rows <= 64 && base_units < MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);

  #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                  \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                          \
                ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                 \
        XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                             \
      (fmha_blhd_layout(args)                                                                                   \
       ? (args.is_causal                                                                                        \
         ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                                             \
         : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                                           \
       : use_split                                                                                              \
         ? (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})          \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))         \
         : (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})                  \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_BLHD
#undef KV_TILE_SIZE
  }
};

template <>
struct XeFmhaFwdDecodeMxfp<96> {
  using Formats = dtype::MxDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul

#define KV_TILE_SIZE _256

    using PVTileN  = _32;
    using QKTileK    = _32;
    using HeadDimSize = _96;

    using SGTileQ = _8;
    using SubgroupsK = _8;

    using ShapeQK8  = Shape<_8,  KV_TILE_SIZE, QKTileK>;   // (q,k,d)
    using ShapePV8  = Shape<_8,  PVTileN, KV_TILE_SIZE>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KV_TILE_SIZE, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KV_TILE_SIZE>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KV_TILE_SIZE, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KV_TILE_SIZE>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK64  = Shape<_64, _64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, _64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupsK64 = _1;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KV_TILE_SIZE::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const bool use_split =  total_rows <= 64 && base_units < MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);

  #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                  \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                          \
                ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                 \
        XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                             \
      (fmha_blhd_layout(args)                                                                                   \
       ? (args.is_causal                                                                                        \
         ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                                             \
         : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                                           \
       : use_split                                                                                              \
         ? (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})          \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))         \
         : (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})                  \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_BLHD
#undef KV_TILE_SIZE
  }
};

template <>
struct XeFmhaFwdDecodeMxfp<128> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;
    const int base_units = args.batch * args.num_heads_kv;

    constexpr bool IsMxFp8 = dtype::is_mxfp8<D>;

    // MXFP8 uses the tiles and split policy of the fp8 decode (mha_fwd_decode_base.hpp); MXFP4 keeps its
    // narrower QK64/PV32 tiles and uses the Q64 tile for every row count above 32.
    using KVTileSize  = _256;
    using SubgroupsK  = _8;
    using PVTileN     = std::conditional_t<IsMxFp8, _128, _32>;
    using QKTileK     = std::conditional_t<IsMxFp8, _128, _64>;
    using QKTileK64   = _64;
    using PVTileN32   = std::conditional_t<IsMxFp8, _64, _32>;
    using HeadDimSize = _128;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK8KV128  = Shape<_8, _128, QKTileK>;
    using ShapePV8KV128  = Shape<_8, PVTileN, _128>;
    using SubgroupLayoutQK8KV128 = Layout<Shape<Int<8 / SGTileQ::value>, _4, _1>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapePV16_V64 = Shape<_16, PVTileN32, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16KV128  = Shape<_16, _128, QKTileK>;
    using ShapePV16KV128  = Shape<_16, PVTileN, _128>;
    using SubgroupLayoutQK16KV128 = Layout<Shape<Int<16 / SGTileQ::value>, _4, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapeQK32Dynamic = Shape<_32, KVTileSize, QKTileK64>;
    using ShapePV32  = Shape<_32, PVTileN32, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32KV64  = Shape<_32, _64, QKTileK>;
    using ShapePV32KV64  = Shape<_32, PVTileN, _64>;
    using SubgroupLayoutQK32KV64 = Layout<Shape<Int<32 / SGTileQ::value>, _2, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<IsMxFp8, _128, _64>;
    using SubgroupsKLargeRows = std::conditional_t<IsMxFp8, _4, _1>;
    // MXFP4 has no Q40/Q48 tiles: those row counts map to the Q64 tile.
    using TileQ40 = std::conditional_t<IsMxFp8, _40, _64>;
    using TileQ48 = std::conditional_t<IsMxFp8, _48, _64>;

    using ShapeQK40  = Shape<TileQ40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<TileQ40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<TileQ40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<TileQ40::value / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<TileQ48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<TileQ48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<TileQ48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<TileQ48::value / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
#if INTEL_TARGET_XE35
    const bool short_cache_q8_candidate = IsMxFp8 &&
                                          args.seq_len_qo <= 8 &&
                                          args.seq_len_kv_cache > 0 &&
                                          args.seq_len_kv_cache <= 1024;
#else
    const bool short_cache_q8_candidate = false;
#endif
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool split_short_cache_q_rows = can_use_dynamic_split
                                       && short_cache_q8_candidate;
    // MXFP4 splits whenever it can; MXFP8 also needs enough KV blocks to amortize the split, unless the cache is short.
    const bool use_dynamic_split = IsMxFp8
        ? (split_short_cache_q_rows || (can_use_dynamic_split && base_units * kv_blocks > saturation_cores))
        : can_use_dynamic_split;

    const bool blhd = fmha_blhd_layout(args);
    const bool blhd_packed = IsMxFp8 && blhd
        && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, q_len);

#define FMHA_RUN_DYNAMIC_MODE(CAUSAL, QK, PV, OUT, SGL, BLHD)                                                    \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                          \
                            ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                 \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, -1, BLHD>{})

#define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                  \
  visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                              \
            ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                                 \
    XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_GQA_ONE_MODE(QK, PV, OUT, SGL, BLHD)                                                            \
  (args.is_causal                                                                                                \
     ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},                 \
             XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, -1, BLHD>{})              \
     : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,           \
                             ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},                 \
             XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>, -1, BLHD>{}))

#define FMHA_RUN_GQA_ONE_MAYBE_BLHD(QK, PV, OUT, SGL)                                                            \
  (blhd_packed ? FMHA_RUN_GQA_ONE_MODE(QK, PV, OUT, SGL, IsMxFp8)                                                \
               : FMHA_RUN_GQA_ONE_MODE(QK, PV, OUT, SGL, false))

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                             \
  (blhd && !blhd_packed                                                                                          \
     ? (args.is_causal                                                                                           \
          ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                                                \
          : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                                              \
     : use_dynamic_split                                                                                         \
       ? (blhd_packed                                                                                            \
            ? (args.is_causal ? FMHA_RUN_DYNAMIC_MODE(true, QK, PV, OUT, SGL, IsMxFp8)                           \
                              : FMHA_RUN_DYNAMIC_MODE(false, QK, PV, OUT, SGL, IsMxFp8))                         \
            : (args.is_causal ? FMHA_RUN_DYNAMIC_MODE(true, QK, PV, OUT, SGL, false)                             \
                              : FMHA_RUN_DYNAMIC_MODE(false, QK, PV, OUT, SGL, false)))                          \
       : FMHA_RUN_GQA_ONE_MAYBE_BLHD(QK, PV, OUT, SGL))

    const int total_kv_len = args.seq_len_kv_cache + args.seq_len_kv;
    const int sm_count = args.queue ? query_sm_count(*args.queue) : 32;
    const bool lone_last_wg8 = base_units > 4 * sm_count
        && cute::ceil_div(base_units, sm_count) % 4 == 1;
    const bool mxfp8_short_multiwave = IsMxFp8 && (!blhd || blhd_packed) && !use_dynamic_split
                                    && base_units >= 64 && total_kv_len <= 4100;
    const bool mxfp8_short_8sg = mxfp8_short_multiwave
                              && !(lone_last_wg8 && total_kv_len > 2064);

    // The block-scaled DPAS atom needs a repeat count of 8, so there is no Q4 tile and <= 8 rows use Q8.
    // Keep Q40/Q48 split-KV for under-occupied 1K-cache grids (base_units <= 4) instead of forcing Q8.
    bool const force_q8_short_cache = split_short_cache_q_rows && total_rows > 32
        && !(base_units <= 4 && args.seq_len_kv_cache >= 1024);
    if (total_rows <= 8 || force_q8_short_cache) {
      if constexpr (IsMxFp8) {
        // On strided NHD (Hkv >= 2), 4-SG KV=128 stalls at 4K; switch to 8-SG KV=256 above 2K.
        // fmha-split-label: rows8_kv128
        if (mxfp8_short_multiwave && total_kv_len > 512
            && (!(blhd_packed && args.num_heads_kv >= 2) || total_kv_len <= 2064))
          return FMHA_RUN_GQA_ONE_MAYBE_BLHD(ShapeQK8KV128, ShapePV8KV128, ShapeOut8, SubgroupLayoutQK8KV128);
      }
      // fmha-split-label: rows8
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    }
    else if (total_rows <= 16) {
      if constexpr (IsMxFp8) {
        // fmha-split-label: rows16_kv128
        if (mxfp8_short_8sg)
          return FMHA_RUN_GQA_ONE_MAYBE_BLHD(ShapeQK16KV128, ShapePV16KV128, ShapeOut16, SubgroupLayoutQK16KV128);
        // For strided NHD beyond 16K, VTiles=1 (PVTileN=128) halves V-loop iterations and
        // avoids the V=64 bandwidth cliff at kv > 16384.
        // fmha-split-label: rows16_v128
        if (blhd_packed && !use_dynamic_split && args.num_heads_kv >= 2 && total_kv_len > 16384)
          return FMHA_RUN_GQA_ONE_MODE(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, IsMxFp8);
      }
      // fmha-split-label: rows16
      return FMHA_RUN_Q(ShapeQK16, ShapePV16_V64, ShapeOut16, SubgroupLayoutQK16);
    }
    // Split Q into 2 WGs/head on under-occupied MXFP8 grids (8 <= base_units <= 16, rows > 32)
    // to double XeCore occupancy without split-K reduction overhead.
    else if (total_rows <= 32
             || (IsMxFp8 && !use_dynamic_split && (!blhd || blhd_packed)
                 && base_units >= 8 && base_units <= 16 && q_len <= 32)) {
      if constexpr (IsMxFp8) {
        // fmha-split-label: rows32_kv64
        if (mxfp8_short_8sg)
          return FMHA_RUN_GQA_ONE_MAYBE_BLHD(ShapeQK32KV64, ShapePV32KV64, ShapeOut32, SubgroupLayoutQK32KV64);
        // fmha-split-label: rows32_split
        if ((!blhd || blhd_packed) && use_dynamic_split)
          return FMHA_RUN_Q(ShapeQK32Dynamic, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
        // fmha-split-label: rows32
        return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      } else {
        // fmha-split-label: rows32_mxfp4
        return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      }
    }
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_GQA_ONE_MAYBE_BLHD
#undef FMHA_RUN_GQA_ONE_MODE
#undef FMHA_RUN_BLHD
#undef FMHA_RUN_DYNAMIC_MODE
  }
};

template <>
struct XeFmhaFwdDecodeMxfp<192> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul

#define KV_TILE_SIZE _256

    using PVTileN  = _32;
    using QKTileK    = _64;
    using HeadDimSize = _192;

    using SGTileQ = _8;
    using SubgroupsK = _8;

    using ShapeQK8  = Shape<_8,  KV_TILE_SIZE, QKTileK>;   // (q,k,d)
    using ShapePV8  = Shape<_8,  PVTileN, KV_TILE_SIZE>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KV_TILE_SIZE, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KV_TILE_SIZE>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KV_TILE_SIZE, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KV_TILE_SIZE>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK64  = Shape<_64, _64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, _64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupsK64 = _1;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KV_TILE_SIZE::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const bool use_split =  total_rows <= 64 && base_units < MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);

  #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                  \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                          \
                ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                 \
        XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                             \
      (fmha_blhd_layout(args)                                                                                   \
       ? (args.is_causal                                                                                        \
         ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                                             \
         : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                                           \
       : use_split                                                                                              \
         ? (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})          \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))         \
         : (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})                  \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_BLHD
#undef KV_TILE_SIZE
  }
};

template <>
struct XeFmhaFwdDecodeMxfp<256> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul

#define KV_TILE_SIZE _256

    using PVTileN    = _64;
    using QKTileK    = _64;
    using HeadDimSize = _256;

    using SGTileQ = _8;
    using SubgroupsK = _8;

    using ShapeQK8  = Shape<_8,  KV_TILE_SIZE, QKTileK>;   // (q,k,d)
    using ShapePV8  = Shape<_8,  PVTileN, KV_TILE_SIZE>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK16  = Shape<_16, KV_TILE_SIZE, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KV_TILE_SIZE>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK32  = Shape<_32, KV_TILE_SIZE, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KV_TILE_SIZE>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;

    using ShapeQK64  = Shape<_64, _64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, _64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupsK64 = _2;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsK64, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KV_TILE_SIZE::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const bool use_split =  total_rows <= 64 && base_units < MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);

  #define FMHA_RUN_BLHD(QK, PV, OUT, SGL, CAUSAL)                                                                  \
      visit(XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                          \
                ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},                 \
        XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                             \
      (fmha_blhd_layout(args)                                                                                   \
       ? (args.is_causal                                                                                        \
         ? FMHA_RUN_BLHD(QK, PV, OUT, SGL, true)                                                             \
         : FMHA_RUN_BLHD(QK, PV, OUT, SGL, false))                                                           \
       : use_split                                                                                              \
         ? (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})          \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/false>{},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))         \
         : (args.is_causal                                                                                         \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})                  \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,     \
                                     ElementQ, ElementK, ElementV, ElementScale, /*kGqaFusion=*/true>{},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_BLHD
#undef KV_TILE_SIZE
  }
};

template <>
struct XeFmhaFwdDecodeMxfp<512> {
  using Formats = dtype::MxDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // 8 Q rows per subgroup (BDPAS); epilogue SLM bounds BLK_Q * SubgroupsK <= 128.
    using PVTileN     = _64;
    using QKTileK     = _64;
    using HeadDimSize = _512;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8,  _256, QKTileK>;   // (q,k,d)
    using ShapePV8  = Shape<_8,  PVTileN, _256>;   // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;     // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, _8, _1>>;

    using ShapeQK16  = Shape<_16, _256, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, _256>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, _8, _1>>;

    using ShapeQK32  = Shape<_32, _128, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, _128>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, _4, _1>>;

    using ShapeQK64  = Shape<_64, _64, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, _64>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, _2, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = 256;
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv + args.seq_len_kv_cache, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const bool use_split =  total_rows <= 64 && base_units < MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);

#define FMHA_CONFIG(CAUSAL, GQA, QK, PV, OUT, SGL)                                                \
      XeFmhaFwdConfig<CAUSAL, BlockScale, QK, PV, OUT, SGL, void, PipelineStages,                 \
                      ElementQ, ElementK, ElementV, ElementScale, GQA>

#define FMHA_RUN_BLHD(CAUSAL, QK, PV, OUT, SGL)                                                   \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_SPLIT(CAUSAL, QK, PV, OUT, SGL)                                                  \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                        \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

#define FMHA_RUN_GQA(CAUSAL, QK, PV, OUT, SGL)                                                    \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/true, QK, PV, OUT, SGL){},                         \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

#define FMHA_RUN_NO_SPLIT(QK, PV, OUT, SGL)                                                       \
      (fmha_blhd_layout(args)                                                                     \
         ? (args.is_causal ? FMHA_RUN_BLHD(true, QK, PV, OUT, SGL)                                \
                           : FMHA_RUN_BLHD(false, QK, PV, OUT, SGL))                              \
         : (args.is_causal ? FMHA_RUN_GQA(true, QK, PV, OUT, SGL)                                 \
                           : FMHA_RUN_GQA(false, QK, PV, OUT, SGL)))

#define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                              \
      (fmha_blhd_layout(args)                                                                     \
         ? (args.is_causal ? FMHA_RUN_BLHD(true, QK, PV, OUT, SGL)                                \
                           : FMHA_RUN_BLHD(false, QK, PV, OUT, SGL))                              \
         : use_split                                                                              \
         ? (args.is_causal ? FMHA_RUN_SPLIT(true, QK, PV, OUT, SGL)                               \
                           : FMHA_RUN_SPLIT(false, QK, PV, OUT, SGL))                             \
         : (args.is_causal ? FMHA_RUN_GQA(true, QK, PV, OUT, SGL)                                 \
                           : FMHA_RUN_GQA(false, QK, PV, OUT, SGL)))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8,  ShapePV8,  ShapeOut8,  SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    // Split-KV epilogue spills with the 64-row tile, so cap it at 32 Q rows.
    else if (total_rows <= 32 || (!fmha_blhd_layout(args) && use_split))
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_NO_SPLIT(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

#undef FMHA_RUN_Q
#undef FMHA_RUN_NO_SPLIT
#undef FMHA_RUN_GQA
#undef FMHA_RUN_SPLIT
#undef FMHA_RUN_BLHD
#undef FMHA_CONFIG
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_decode_mxfp(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeMxfp<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
