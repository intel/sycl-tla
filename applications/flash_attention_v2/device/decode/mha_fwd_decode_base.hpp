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
    \brief Flash Attention V2 forward decode: definition of
    xe_fmha_fwd_decode_base<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "device/decode/mha_fwd_decode_blhd_flat_config.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Lifts the two host-side booleans (causal mask and GQA KV prefetch) into
// template arguments for the individual-scheduler, GQA-fused decode kernels, and calls
// `visit(Config{}, Schedule{})` with the result.
template <class ElementQ, class ElementK, class ElementV, int PipelineStages,
          class ShapeQK, class ShapePV, class ShapeOut, class SubgroupLayoutQK,
          bool BlhdLayout = false, bool CoLocateQV = false, class DisableKVPrefetch, class Visitor>
decltype(auto) xe_fmha_fwd_decode_gqa_individual(FmhaFwdArguments const& args,
                                                 DisableKVPrefetch disable_kv_prefetch,
                                                 Visitor&& visit) {
  using Scheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
      false, false, false, false, false, true, false, CoLocateQV>;
  auto run = [&](auto causal, auto disable_prefetch) {
    return visit(XeFmhaFwdConfig<decltype(causal)::value, /*BlockScale=*/false,
                                 ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                                 PipelineStages, ElementQ, ElementK, ElementV, float,
                                 /*kGqaFusion=*/true>{},
                 XeFmhaFwdSchedule<Scheduler,
                                   decltype(disable_prefetch)::value, BlhdLayout>{});
  };

  constexpr auto kOn  = cute::bool_constant<true>{};
  constexpr auto kOff = cute::bool_constant<false>{};
  // A cute::bool_constant prefetch switch instantiates only its own kernel.
  auto dispatch = [&](auto causal) {
    if constexpr (std::is_same_v<DisableKVPrefetch, bool>) {
      return disable_kv_prefetch ? run(causal, kOn) : run(causal, kOff);
    } else {
      return run(causal, disable_kv_prefetch);
    }
  };
  return args.is_causal ? dispatch(kOn) : dispatch(kOff);
}

// Instantiates the generic `run` only when `Enabled`; the disabled branch is unreachable and
// takes its result type from `fallback`, a launch the caller instantiates anyway.
template <bool Enabled, class Run, class Fallback, class Visitor>
decltype(auto) fmha_decode_if(Run&& run, Fallback&& fallback, Visitor&& visit) {
  if constexpr (Enabled) {
    return run(visit);
  } else {
    using Result = decltype(fallback());
    if constexpr (std::is_same_v<Result, cutlass::Status>) {
      return cutlass::Status::kErrorInternal;
    } else {
      return Result{};
    }
  }
}

template <class ElementQ, class ElementK, class ElementV, int PipelineStages,
          class ShapeQK, class ShapePV, class ShapeOut, class SubgroupLayoutQK,
          class Visitor>
decltype(auto) xe_fmha_fwd_decode_individual(FmhaFwdArguments const& args, Visitor&& visit) {
  auto run = [&](auto causal) {
    return visit(XeFmhaFwdConfig<decltype(causal)::value, /*BlockScale=*/false,
                                 ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                                 PipelineStages, ElementQ, ElementK, ElementV, float,
                                 /*kGqaFusion=*/false>{},
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{});
  };
  return args.is_causal ? run(cute::bool_constant<true>{}) : run(cute::bool_constant<false>{});
}

// Configuration selection of xe_fmha_fwd_decode_base<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdDecodeBase;

template <>
struct XeFmhaFwdDecodeBase<64> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_fp8<D> || dtype::is_bf16<D>, _128, _64>;
    using SubgroupsK = std::conditional_t<dtype::is_bf16<D>, _8, _4>;
    using PVTileN    = _64;
    using QKTileK    = _64;
    using HeadDimSize = _64;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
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

    using KVTileSizeLargeRows = _128;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;
    const bool blhd      = fmha_blhd_layout(args);
    const bool blhd_packed = blhd && D::kind != dtype::Kind::Fp4
        && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, q_len);

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                                 \
      (blhd_packed                                                                                     \
         ? visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,                \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},         \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,     \
                                   /*DisableGqaKVPrefetch=*/-1,                                        \
                                   /*BlhdLayout=*/D::kind != dtype::Kind::Fp4>{})                      \
         : visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,                \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},         \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{}))

    // Split-KV workloads and BLHD workloads that cannot be packed run the kernels without GQA fusion.
    const bool use_unfused = use_dynamic_split || (blhd && !blhd_packed);

    #define FMHA_RUN_UNFUSED(QK, PV, OUT, SGL)                                                            \
      (blhd && !blhd_packed                                                                               \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                     \
                               QK, PV, OUT, SGL>(args, visit)                                             \
        : args.is_causal                                                                                  \
        ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                        \
        : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))

    const bool disable_gqa_kv_prefetch =
        MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch(kv_blocks);

    #define FMHA_RUN_GQA(BLHD, DISABLE_KV_PREFETCH, QK, PV, OUT, SGL)                                     \
      xe_fmha_fwd_decode_gqa_individual<ElementQ, ElementK, ElementV, PipelineStages,                     \
                                        QK, PV, OUT, SGL, BLHD>(args, DISABLE_KV_PREFETCH, visit)

    // The unfused, packed BLHD and other GQA-fused kernels of a row count are separate launches:
    // together they need about 12 GB of compiler memory in one translation unit.
    if (total_rows <= 8) {
      // fmha-split-label: rows8_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows8_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, cute::bool_constant<false>{}, ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      }
      // fmha-split-label: rows8_gqa
      return FMHA_RUN_GQA(false, cute::bool_constant<MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<ShapeQK8>()>{},
                          ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    }
    else if (total_rows <= 16) {
      // fmha-split-label: rows16_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows16_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      }
      // fmha-split-label: rows16_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    }
    else if (total_rows <= 24) {
      // fmha-split-label: rows24_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows24_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
      }
      // fmha-split-label: rows24_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    else if (total_rows <= 32) {
      // fmha-split-label: rows32_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows32_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      }
      // fmha-split-label: rows32_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    }
    else if (total_rows <= 40) {
      // fmha-split-label: rows40_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows40_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      }
      // fmha-split-label: rows40_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    }
    else if (total_rows <= 48) {
      // fmha-split-label: rows48_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows48_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
      }
      // fmha-split-label: rows48_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    else {
      // fmha-split-label: rows64_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
      if constexpr (D::kind != dtype::Kind::Fp4) {
        // fmha-split-label: rows64_gqa_blhd
        if (blhd_packed)
          return FMHA_RUN_GQA(true, disable_gqa_kv_prefetch, ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
      }
      // fmha-split-label: rows64_gqa
      return FMHA_RUN_GQA(false, disable_gqa_kv_prefetch, ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
    }

    #undef FMHA_RUN_GQA
    #undef FMHA_RUN_UNFUSED
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<96> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_fp8<D>, _128, _64>;
    using SubgroupsK = _4;
    using PVTileN    = _32;
    using QKTileK    = _32;
    using HeadDimSize = _96;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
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

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<128> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK = _8;
    using PVTileN    = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using QKTileK    = _128;
    using HeadDimSize = _128;

    using ShapeQK4  = Shape<_4, _256, _128>;
    using ShapePV4  = Shape<_4, _64, _256>;
    using ShapeOut4 = Shape<_4, _128>;
    using SubgroupLayoutQK4 = Layout<Shape<_1, _8, _1>>;

    using ShapeQK4KV128 = Shape<_4, _128, _128>;
    using ShapePV4KV128 = Shape<_4, _64, _128>;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8,  HeadDimSize>;        // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = std::conditional_t<dtype::is_fp8<D>, _128, _64>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    // 4-SG (1x4) Q8 and 8-SG (2x4) Q16 with KV=128 for FP8 multi-wave medium/short caches
    using ShapeQK8KV128  = Shape<_8, _128, QKTileK>;
    using ShapePV8KV128  = Shape<_8, PVTileN, _128>;
    using SubgroupLayoutQK8KV128  = Layout<Shape<Int<8 / SGTileQ::value>, _4, _1>>;
    using ShapeQK16KV128 = Shape<_16, _128, QKTileK>;
    using ShapePV16KV128 = Shape<_16, PVTileN, _128>;
    using SubgroupLayoutQK16KV128 = Layout<Shape<Int<16 / SGTileQ::value>, _4, _1>>;

    // Zero-SLM (ReduceK == 1) 1-SG Q8, 2-SG Q16, 4-SG Q32 and 5-SG Q40 for high-batch short/medium-cache grids
    using ShapeQK8_1SG = Shape<_8, _32, QKTileK>;
    using ShapePV8_1SG = Shape<_8, _64, _32>;
    using SubgroupLayoutQK8_1SG = Layout<Shape<_1, _1, _1>>;
    using ShapeQK16_2SG = Shape<_16, _32, QKTileK>;
    using ShapePV16_2SG = Shape<_16, _64, _32>;
    using ShapePV16_2SG_V128 = Shape<_16, _128, _32>;
    using SubgroupLayoutQK16_2SG = Layout<Shape<_2, _1, _1>>;
    using ShapeQK32_4SG = Shape<_32, _32, QKTileK>;
    using ShapePV32_4SG = Shape<_32, _64, _32>;
    using ShapePV32_4SG_V128 = Shape<_32, _128, _32>;
    using SubgroupLayoutQK32_4SG = Layout<Shape<_4, _1, _1>>;
    using ShapeQK40_5SG = Shape<_40, _32, QKTileK>;
    using ShapePV40_5SG = Shape<_40, _64, _32>;
    using SubgroupLayoutQK40_5SG = Layout<Shape<_5, _1, _1>>;

    using ShapeQK24  = Shape<_24, KVTileSize, QKTileK>;
    using ShapePV24  = Shape<_24, PVTileN, KVTileSize>;
    using ShapeOut24 = Shape<_24, HeadDimSize>;
    using SubgroupLayoutQK24 = Layout<Shape<_3, SubgroupsK, _1>>;
    using ShapeQK24KV128 = Shape<_24, _128, QKTileK>;
    using ShapePV24KV128 = Shape<_24, PVTileN, _128>;
    using SubgroupLayoutQK24KV128 = Layout<Shape<_3, _4, _1>>;

    using ShapeQK32  = Shape<_32, KVTileSize, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSize>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsK, _1>>;
    using SubgroupLayoutQK32_2x8 = Layout<Shape<_2, SubgroupsK, _1>>;

    // V-split (V=64, 2 V-tiles per KV head) and short-cache V=32 shapes for decode
    using ShapePV8_V64       = Shape<_8,  _64, KVTileSize>;
    using ShapeOut8_V64      = Shape<_8,  _64>;
    using ShapePV16_V64      = Shape<_16, _64, KVTileSize>;
    using ShapeOut16_V64     = Shape<_16, _64>;
    using ShapePV32_V64      = Shape<_32, _64, KVTileSize>;
    using ShapeOut32_V64     = Shape<_32, _64>;
    using ShapePV32KV64_V64  = Shape<_32, _64, _64>;
    using ShapeOut8_V32      = Shape<_8,  _32>;
    // Single-pass BLK_K=512 (SG_K=64, 8 KV subgroups -> 1 KV iter for skv <= 512) Q8 / Q16 shapes.
    using ShapeQK8KV512        = Shape<_8,  _512, QKTileK>;
    using ShapePV8KV512_V32    = Shape<_8,  _32,  _512>;
    using ShapePV8KV512_V64    = Shape<_8,  _64,  _512>;
    using ShapeQK16KV512       = Shape<_16, _512, QKTileK>;
    using ShapePV16KV512_V64   = Shape<_16, _64,  _512>;

    // Larger-KV (BLK_K=256) and full-V (V=128) shapes for BF16 short/medium-cache decode.
    using ShapeQK8KV64         = Shape<_8,  _64, _128>;
    using ShapePV8KV64         = Shape<_8,  _64, _64>;
    using ShapeQK8KV256        = Shape<_8,  _256, QKTileK>;
    using ShapePV8KV256_V64    = Shape<_8,  _64,  _256>;
    using ShapePV8KV256_V128   = Shape<_8,  _128, _256>;
    using ShapeQK16KV256       = Shape<_16, _256, QKTileK>;
    using ShapePV16KV256_V64   = Shape<_16, _64,  _256>;
    using ShapePV16KV256_V128  = Shape<_16, _128, _256>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using SubgroupsKLargeRows = _4;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK40KV64 = Shape<_40, _64, QKTileK>;
    using ShapePV40KV64 = Shape<_40, PVTileN, _64>;
    using SubgroupLayoutQK40KV64 = Layout<Shape<Int<40 / SGTileQ::value>, _2, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32LargeRows = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32LargeRows = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK32LargeRows = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32KV64 = Shape<_32, _64, QKTileK>;
    using ShapePV32KV64 = Shape<_32, PVTileN, _64>;
    using SubgroupLayoutQK32KV64 = Layout<Shape<Int<32 / SGTileQ::value>, _2, _1>>;

    constexpr int PipelineStages = 1;
    constexpr int SmallGridPrefetchStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int total_kv_len = args.seq_len_kv_cache + args.seq_len_kv;
    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(total_kv_len, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
#if INTEL_TARGET_XE35
    const bool short_cache_q8_candidate = args.seq_len_qo <= 8 &&
                                          args.seq_len_kv_cache > 0 &&
                                          args.seq_len_kv_cache <= 1024;
#else
    const bool short_cache_q8_candidate = false;
#endif
    // BLHD (NHD) data, read from the Q strides.
    const bool blhd = fmha_blhd_layout(args);
    const bool blhd_packed = blhd && D::kind != dtype::Kind::Fp4
        && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, q_len);
    const bool use_packed_gqa = !blhd || blhd_packed;
    const int short_q_tiles = cute::ceil_div(32, cute::max(1, base_units));
    // Two output tiles per KV head can fill the grid without a split-KV reduction.
    const bool direct_long_kv = dtype::is_bf16<D> && total_kv_len > 16384
                             && args.page_size >= kv_tile
                             && args.stride_k.seq == HeadDimSize::value
                             && args.stride_v.seq == HeadDimSize::value
                             && 2LL * base_units == saturation_cores;
    const bool lockstep_q_split = use_packed_gqa
                               && base_units >= 8 && base_units < 32
                               && total_rows > 8 && total_rows <= 64
                               && ((dtype::is_bf16<D> && total_rows > 16
                                    && (total_kv_len <= (base_units == 16 ? 16384 : 2048)
                                        || (direct_long_kv && short_q_tiles == 2 && total_rows <= 32)))
                                   || (dtype::is_fp8<D> && total_kv_len <= 2048));
    const int q_row_groups = args.batch * args.num_heads_q;
#if INTEL_TARGET_XE35
    // Severely under-occupied 1K-cache FP8 shapes fill 9-18 WGs 
    const bool fp8_split_underoccupied_short = dtype::is_fp8<D> && use_packed_gqa
                                            && args.seq_len_kv_cache >= 1024
                                            && q_row_groups <= 12 && total_rows <= 24;
#else
    const bool fp8_split_underoccupied_short = false;
#endif
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores
                                    && !lockstep_q_split;
    const bool split_short_cache_q_rows = can_use_dynamic_split
                                       && short_cache_q8_candidate
                                       && (base_units < 8 || fp8_split_underoccupied_short
                                           || (blhd && !blhd_packed && total_rows > 8));
    // Only invoke dynamic split-KV when num_partitions >= 2
    const bool split_large_kv_work = can_use_dynamic_split
                                  && saturation_cores >= 2 * base_units
                                  && base_units * kv_blocks > saturation_cores;
    const bool use_dynamic_split = split_short_cache_q_rows || split_large_kv_work;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                                \
      (blhd_packed                                                                                    \
         ? visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},        \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,    \
                                   /*DisableGqaKVPrefetch=*/-1,                                       \
                                   /*BlhdLayout=*/D::kind != dtype::Kind::Fp4>{})                     \
         : visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},        \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,    \
                                   /*DisableGqaKVPrefetch=*/(dtype::is_fp8<D> && cute::get<0>(QK{}) <= 8 ? 1 : -1)>{}))

    #define FMHA_RUN_INDIVIDUAL_Q(CAUSAL, QK, PV, OUT, SGL)                                  \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,           \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},    \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})

    #define FMHA_RUN_GQA_MODE(STAGES, QK, PV, OUT, SGL, COLOCATE, DIS_PF)                                 \
      (blhd_packed                                                                                        \
        ? fmha_decode_if<D::kind != dtype::Kind::Fp4>([&](auto& v) {                                      \
            return xe_fmha_fwd_decode_gqa_individual<ElementQ, ElementK, ElementV, STAGES,                \
                                                     QK, PV, OUT, SGL, /*BlhdLayout=*/true, COLOCATE>(    \
                args, cute::bool_constant<DIS_PF>{}, v); },                                               \
                [&] { return FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL); }, visit)                         \
        : xe_fmha_fwd_decode_gqa_individual<ElementQ, ElementK, ElementV, STAGES,                         \
                                            QK, PV, OUT, SGL, /*BlhdLayout=*/false, COLOCATE>(            \
              args, cute::bool_constant<DIS_PF>{}, visit))

    // Split-KV workloads and BLHD workloads that cannot be packed run the kernels without GQA fusion.
    const bool use_unfused = use_dynamic_split || !use_packed_gqa;

    #define FMHA_RUN_UNFUSED(QK, PV, OUT, SGL)                                                            \
      (blhd && !blhd_packed                                                                               \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                     \
                                        QK, PV, OUT, SGL>(args, visit)                                    \
        : args.is_causal                                                                                  \
        ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                        \
        : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))

    #define FMHA_RUN_GQA_ONE(QK, PV, OUT, SGL)                                                            \
      FMHA_RUN_GQA_MODE(PipelineStages, QK, PV, OUT, SGL, false,                                          \
                        MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<QK>())

    #define FMHA_RUN_SPLIT_ONE(QK, PV, OUT, SGL)                                                          \
      (blhd_packed                                                                                        \
        ? (args.is_causal                                                                                 \
            ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                    \
            : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                  \
        : args.is_causal                                                                                  \
        ? visit(XeFmhaFwdConfig</*CausalMask=*/true,  false, QK, PV, OUT, SGL, void, PipelineStages,      \
                                ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},             \
                XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,         \
                                  /*DisableGqaKVPrefetch=*/(cute::get<0>(QK{}) <= 8 ? 1 : -1)>{})         \
        : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages,      \
                                ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},             \
                XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler,         \
                                  /*DisableGqaKVPrefetch=*/(cute::get<0>(QK{}) <= 8 ? 1 : -1)>{}))

    #define FMHA_RUN_GQA_PREFETCH(QK, PV, OUT, SGL)                                                       \
      FMHA_RUN_GQA_MODE(SmallGridPrefetchStages, QK, PV, OUT, SGL, true, false)

    #define FMHA_RUN_GQA_NOPREFETCH(QK, PV, OUT, SGL)                                                     \
      FMHA_RUN_GQA_MODE(PipelineStages, QK, PV, OUT, SGL, true, true)

    #define FMHA_RUN_GQA_ONE_PREFETCH(QK, PV, OUT, SGL)                                                   \
      FMHA_RUN_GQA_MODE(SmallGridPrefetchStages, QK, PV, OUT, SGL, false, false)

    #define FMHA_RUN_GQA_ONE_NOPREFETCH(QK, PV, OUT, SGL)                                                 \
      FMHA_RUN_GQA_MODE(PipelineStages, QK, PV, OUT, SGL, false, true)

#if INTEL_TARGET_XE35
    // Splitting across Q rows leaves the GQA group unfused, so each of the
    // batch * num_heads_q workgroups re-reads the whole KV cache. Split-K keeps
    // the group packed and reads each KV block once, but pays a full fp32 copy
    // of O per partition. Calibrated on CRI against 44 forced-path
    // A/B points (causal, hdim128, bf16 and fp8, cache 256..1024, seq_len_qo
    // 1/4/8); the rule below matches 42 of them. Both terms are load-bearing:
    //   batch=1 num_heads_q=40 num_heads_kv=4 seq_len_qo=4 cache=256 fp8 has 40
    //   workgroups but only 2.5 MB, and Q rows still win there, so the
    //   workgroup count alone over-predicts split-K.
    //   batch=4 num_heads_q=8 num_heads_kv=1 seq_len_qo=8 cache=1024 bf16 moves
    //   8 MB with 32 workgroups and Q rows win, so the footprint alone
    //   over-predicts split-K too.
    // Known misses, both left as-is because moving either threshold costs more
    // elsewhere: batch=1 num_heads_q=24 num_heads_kv=2 cache=1024 bf16,
    // and batch=1 num_heads_q=64 num_heads_kv=1 seq_len_qo=1 cache=1024 fp8
    // (64 Q heads share a single 0.5 MB KV head, which neither term
    // expresses).
    const long long qrow_kv_bytes =
        1ll * args.batch * args.num_heads_q
            * (args.seq_len_kv + args.seq_len_kv_cache)
            * args.head_size_vo * 2 * sizeof_bits_v<ElementK> / 8;
    const bool qrow_beats_split = (q_row_groups < 34
                                   || qrow_kv_bytes < 3ll * 1024 * 1024)
                               && !fp8_split_underoccupied_short;
    if (split_short_cache_q_rows && base_units < 8 && qrow_beats_split) {
      if constexpr (dtype::is_bf16<D>) {
        const int q_row_work = args.batch * args.num_heads_q * args.seq_len_qo;
        if (q_row_work >= 120)
          return args.is_causal
            ? FMHA_RUN_INDIVIDUAL_Q(
                true, ShapeQK4KV128, ShapePV4KV128, ShapeOut4, SubgroupLayoutQK4)
            : FMHA_RUN_INDIVIDUAL_Q(
                false, ShapeQK4KV128, ShapePV4KV128, ShapeOut4, SubgroupLayoutQK4);
      }
      return args.is_causal
        ? FMHA_RUN_INDIVIDUAL_Q(true, ShapeQK4, ShapePV4, ShapeOut4, SubgroupLayoutQK4)
        : FMHA_RUN_INDIVIDUAL_Q(false, ShapeQK4, ShapePV4, ShapeOut4, SubgroupLayoutQK4);
    }
#endif

    const bool q16_for_small_kv = kv_blocks <= 2
                               && total_rows > 16 && total_rows <= 48;
    const bool q16_for_medium_kv = !use_dynamic_split && kv_blocks > 2 && kv_blocks <= 8
                                && total_rows >= 24 && total_rows <= 48;
    const bool q32_for_many_rows = total_rows > 48;
    const bool q32_for_large_kv = kv_blocks > 40 && total_rows <= 32
                               && !(dtype::is_fp8<D> && use_packed_gqa
                                    && use_dynamic_split && total_rows <= 24);
    const bool q32_rereads_kv = use_dynamic_split && total_rows > 32 && total_rows <= 48;
    const bool needs_more_parallelism = base_units < 32;
    const bool use_q16_tile = !lockstep_q_split && needs_more_parallelism
                           && (q16_for_small_kv || q16_for_medium_kv);
    const bool use_q32_tile = !lockstep_q_split && needs_more_parallelism
                           && (q32_for_many_rows || q32_for_large_kv)
                           && !q32_rereads_kv;

    const bool fp8_bu32_q16_split = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
                                 && base_units == 32 && total_rows > 16 && total_rows <= 32
                                 && q_len <= 16 && total_kv_len <= 512;
    const bool q_split_active = lockstep_q_split
                             || (split_short_cache_q_rows && !fp8_split_underoccupied_short);
    const int short_target_rows = cute::max(cute::max(8, q_len), cute::ceil_div(total_rows, short_q_tiles));
    const bool short_q8  = q_split_active && short_target_rows <= 8;
    const bool short_q16 = (q_split_active && short_target_rows > 8 && short_target_rows <= 16)
                        || fp8_bu32_q16_split;
    const bool short_q32 = q_split_active && short_target_rows > 16 && short_target_rows <= 32;

    const bool one_wg_small_q_prefetch = use_packed_gqa && !use_dynamic_split
        && ((dtype::is_bf16<D> && (base_units < 32 || (base_units == 32 && total_kv_len <= 512)))
            || (dtype::is_fp8<D> && base_units < 32 && total_kv_len > 512)
            || (dtype::is_fp8<D> && blhd_packed && args.num_heads_kv >= 2
                && total_kv_len > 4096 && base_units >= 32
                && (base_units == 32 || base_units >= 64 || total_kv_len > 16384)));

    constexpr bool kFp8E4M3 = std::is_same_v<D, dtype::Fp8E4M3>;
#if INTEL_TARGET_XE35
    if constexpr (dtype::is_fp8<D>) {
      const bool fp8_k_fits_l2 = (1ll * base_units * total_kv_len) <= (256ll * 1024);
      const bool fp8_bu16      = use_packed_gqa && base_units >= 16 && base_units < 32;
      if (use_packed_gqa && total_kv_len > 256 && total_kv_len <= 512) {
        // fmha-split-label: fp8_kv512_v32_rows8
        if (fp8_bu16 && total_rows <= 8)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V32, ShapeOut8_V32, SubgroupLayoutQK8);
        // fmha-split-label: fp8_kv512_v64_rows16
        if ((fp8_bu16 || base_units == 32) && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK16KV512, ShapePV16KV512_V64, ShapeOut16_V64, SubgroupLayoutQK16);
        // fmha-split-label: fp8_kv512_v64_rows8
        if (base_units == 32 && total_rows <= 8)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK8KV512, ShapePV8KV512_V64, ShapeOut8_V64, SubgroupLayoutQK8);
        // fmha-split-label: fp8_kv256_v128_rows16_8sg
        if (((base_units == 32 && total_rows > 16 && total_rows <= 32)
             || (base_units == 64 && total_rows > 8 && total_rows <= 16))
            && q_len <= 16)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16KV128);
      }
      // Zero-SLM (ReduceK == 1) 1-SG Q8 and 2-SG Q16 with prefetch + preload_v on high-batch grids.
      if (use_packed_gqa && base_units >= 128) {
        // fmha-split-label: fp8_kv32_rows8_1sg
        if (total_rows <= 8 && total_kv_len > 512 && total_kv_len <= 2048)
          return FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK8_1SG, ShapePV8_1SG, ShapeOut8, SubgroupLayoutQK8_1SG);
        // fmha-split-label: fp8_kv32_rows16_2sg
        if (((total_rows > 8 && total_rows <= 16 && total_kv_len <= 2048)
             || (total_rows > 16 && total_rows <= 32 && total_kv_len <= 512))
            && q_len <= 16)
          return FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK16_2SG, ShapePV16_2SG, ShapeOut16, SubgroupLayoutQK16_2SG);
      }
      // fmha-split-label: fp8_v64_rows8
      if (fp8_bu16 && total_rows <= 8 && total_kv_len > 512 && fp8_k_fits_l2)
        return FMHA_RUN_GQA_PREFETCH(ShapeQK8, ShapePV8_V64, ShapeOut8_V64, SubgroupLayoutQK8);
      // fmha-split-label: fp8_v64_rows16
      if (fp8_bu16 && total_kv_len > 512 && fp8_k_fits_l2 && total_rows <= 16)
        return FMHA_RUN_GQA_PREFETCH(ShapeQK16, ShapePV16_V64, ShapeOut16_V64, SubgroupLayoutQK16);
      // fmha-split-label: fp8_v64_rows32
      if (fp8_bu16 && total_kv_len > 512 && fp8_k_fits_l2 && total_rows <= 32)
        return FMHA_RUN_GQA_PREFETCH(ShapeQK32, ShapePV32_V64, ShapeOut32_V64, SubgroupLayoutQK32_2x8);
      // fmha-split-label: fp8_r64_q32_2x8
      if (fp8_bu16 && total_rows > 48 && total_rows <= 64
          && total_kv_len > 512 && fp8_k_fits_l2 && q_len <= 32)
        return FMHA_RUN_GQA_PREFETCH(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32_2x8);
    }
    if constexpr (dtype::is_bf16<D>) {
      // Keep the previous tiles for head-major pitches that can concentrate
      // concurrent head accesses on the same memory partitions.
      constexpr int pitch_period = 256 * 1024 / sizeof(ElementK);
      const bool aligned_k = !fmha_is_nhd(args.stride_k, args.num_heads_kv)
                          && args.stride_k.head % pitch_period == 0;
      const bool aligned_v = !fmha_is_nhd(args.stride_v, args.num_heads_kv)
                          && args.stride_v.head % pitch_period == 0;
      if (use_packed_gqa && q_len == 1 && total_kv_len <= 1024 && !aligned_k && !aligned_v) {
        // fmha-split-label: bf16_rows8_kv64_full_v
        if (base_units >= 64 && total_rows <= 8)
          return FMHA_RUN_GQA_ONE_NOPREFETCH(ShapeQK8KV64, ShapePV8KV64, ShapeOut8, SubgroupLayoutQK8KV128);
        if (base_units >= 128 && total_rows > 8 && total_rows <= 16) {
          // fmha-split-label: bf16_rows16_kv128_full_v_8sg
          if (total_kv_len <= 512)
            return FMHA_RUN_GQA_ONE_NOPREFETCH(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16KV128);
          // fmha-split-label: bf16_rows16_kv128_full_v_16sg
          return FMHA_RUN_GQA_ONE_NOPREFETCH(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
        }
      }
      // fmha-split-label: bf16_kv256_v64_rows8_8sg
      if (use_packed_gqa && total_rows <= 8 && base_units >= 16
          && ((base_units < 64 && total_kv_len <= 512)
              || (base_units < 32 && total_kv_len <= 2048)))
        return FMHA_RUN_GQA_NOPREFETCH(ShapeQK8KV256, ShapePV8KV256_V64, ShapeOut8_V64, SubgroupLayoutQK8);
      if (use_packed_gqa && total_kv_len <= 512) {
        // fmha-split-label: bf16_kv256_v64_rows8_4sg
        if (base_units >= 64 && total_rows <= 8)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK8KV256, ShapePV8KV256_V64, ShapeOut8_V64, SubgroupLayoutQK8KV128);
        // fmha-split-label: bf16_kv256_v64_rows16_16sg
        if (base_units >= 16 && base_units < 32 && total_rows > 8 && total_rows <= 16 && q_len <= 8)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK8KV256, ShapePV8KV256_V128, ShapeOut8, SubgroupLayoutQK8);
        // fmha-split-label: bf16_kv256_v64_rows16_8sg
        if (base_units == 32 && total_rows > 8 && total_rows <= 16)
          return FMHA_RUN_GQA_NOPREFETCH(ShapeQK16KV256, ShapePV16KV256_V64, ShapeOut16_V64, SubgroupLayoutQK16KV128);
        // fmha-split-label: bf16_kv256_v128_rows16_8sg
        if (((base_units >= 64 && total_rows > 8 && total_rows <= 16)
             || (base_units == 64 && total_rows > 16 && total_rows <= 32)
             || (base_units == 32 && total_rows > 32 && total_rows <= 40))
            && q_len <= 16)
          return FMHA_RUN_GQA_ONE_NOPREFETCH(ShapeQK16KV256, ShapePV16KV256_V128, ShapeOut16, SubgroupLayoutQK16KV128);
        // fmha-split-label: bf16_kv64_v64_rows32_16sg
        if ((base_units >= 16 && base_units <= 32 && total_rows > 16 && total_rows <= 32)
            || (base_units >= 16 && base_units < 32 && total_rows > 48 && total_rows <= 64 && q_len <= 32))
          return FMHA_RUN_GQA_PREFETCH(ShapeQK32LargeRows, ShapePV32KV64_V64, ShapeOut32_V64, SubgroupLayoutQK32LargeRows);
        // fmha-split-label: bf16_kv32_v128_rows32_4sg
        if (base_units >= 128 && total_rows > 16 && total_rows <= 32)
          return FMHA_RUN_GQA_ONE_NOPREFETCH(ShapeQK32_4SG, ShapePV32_4SG_V128, ShapeOut32, SubgroupLayoutQK32_4SG);
        // fmha-split-label: bf16_kv32_v128_rows16_2sg
        if (base_units == 64 && total_rows > 32 && total_rows <= 40 && q_len <= 16)
          return FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK16_2SG, ShapePV16_2SG_V128, ShapeOut16, SubgroupLayoutQK16_2SG);
      }
      // fmha-split-label: bf16_v64_rows16
      if (use_packed_gqa && total_rows <= 16
          && ((base_units >= 16 && base_units < 32 && (total_kv_len <= 16384 || direct_long_kv))
              || (base_units >= 128 && total_rows > 8 && total_kv_len > 512 && total_kv_len <= 2048)))
        return FMHA_RUN_GQA_PREFETCH(ShapeQK16KV128, ShapePV16_V64, ShapeOut16_V64, SubgroupLayoutQK16);
      // Long-KV single-token GQA 8/16 on NHD data: the persistent packed-GQA kernel (PR #1949).
      const bool short_gqa8 = gqa_group == 8 &&
          ((base_units <= 4 && total_kv_len <= 1024) || (base_units <= 8 && kv_blocks == 1));
      if (blhd && q_len == 1 && (gqa_group == 8 || gqa_group == 16) && !short_gqa8
          && (!args.is_causal || args.seq_len_kv <= 1)) {
        #define FMHA_RUN_NHD128(QK, PV, OUT, SGL)                                              \
          visit(XeFmhaFwdConfig<false, false, QK, PV, OUT, SGL, void, PipelineStages,          \
                                ElementQ, ElementK, ElementV, float>{},                        \
                XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                                  /*DisableGqaKVPrefetch=*/-1, /*BlhdLayout=*/true>{})
        if (gqa_group == 8 && !(total_kv_len >= 4096 && base_units >= 256))
          // fmha-split-label: rows8_bf16_nhd128
          return FMHA_RUN_NHD128(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
        // fmha-split-label: rows16_bf16_nhd128
        return FMHA_RUN_NHD128(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
        #undef FMHA_RUN_NHD128
      }
    }
#endif
    const bool fp8_q8_small_kv = kFp8E4M3 && !lockstep_q_split && needs_more_parallelism && kv_blocks <= 2
                              && total_rows > 8 && total_rows <= 16 && q_len <= 8;
    const bool fp8_q16 = kFp8E4M3 && use_q16_tile;
    if constexpr (kFp8E4M3) {
      if (!fp8_q16 && use_q32_tile) {
        // fmha-split-label: fp8_q32_unfused
        if (use_unfused)
          return FMHA_RUN_UNFUSED(ShapeQK32LargeRows, ShapePV32LargeRows, ShapeOut32, SubgroupLayoutQK32LargeRows);
        // fmha-split-label: fp8_q32_gqa
        return FMHA_RUN_GQA_ONE(ShapeQK32LargeRows, ShapePV32LargeRows, ShapeOut32, SubgroupLayoutQK32LargeRows);
      }
    }

    const int sm_count = args.queue ? query_sm_count(*args.queue) : 32;
    const bool lone_last_wg16 = base_units > sm_count
        && cute::ceil_div(base_units, sm_count) % 2 == 1;
    const bool q32_use_16sg = use_packed_gqa && !use_dynamic_split
        && ((dtype::is_fp8<D> && !(lockstep_q_split && total_kv_len > 512)
             && !(lone_last_wg16 && total_kv_len > 4096))
            || (dtype::is_bf16<D>
                && ((base_units < 32 && total_kv_len <= 512)
                    || (base_units == 32)
                    || (base_units >= 64 && total_kv_len <= 4096))));
    const bool q32_use_4sg = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && base_units >= 128 && total_kv_len <= 2048;
    const bool q32_use_8sg = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && !q32_use_4sg && base_units >= 64 && total_kv_len <= 4096;
    const bool fp8_q8_use_kv128 = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && ((base_units == 32 && total_kv_len > 512)
            || (base_units >= 64 && total_kv_len > 512 && total_kv_len <= 2048));
    const bool fp8_q16_use_kv128 = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && base_units >= 64 && total_kv_len <= 2048;
    const bool q40_use_5sg = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && base_units >= 128 && total_kv_len <= 2048;
    const bool q40_use_10sg = use_packed_gqa && !use_dynamic_split && dtype::is_fp8<D>
        && !q40_use_5sg && base_units == 64 && total_kv_len <= 4096;
    if (!fp8_q16 && (total_rows <= 8 || short_q8 || fp8_q8_small_kv)) {
      if constexpr (dtype::is_fp8<D>) {
        // fmha-split-label: rows8_kv128
        if (fp8_q8_use_kv128)
          return FMHA_RUN_GQA_ONE(ShapeQK8KV128, ShapePV8KV128, ShapeOut8, SubgroupLayoutQK8KV128);
      }
      // fmha-split-label: rows8_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      if constexpr (dtype::is_bf16<D> || dtype::is_fp8<D>) {
        // fmha-split-label: rows8_gqa_prefetch
        if (one_wg_small_q_prefetch)
          return FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
      }
      // fmha-split-label: rows8_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    }
    else if (fp8_q16 || total_rows <= 16 || short_q16) {
      if constexpr (dtype::is_fp8<D>) {
        // fmha-split-label: rows16_kv128
        if (fp8_q16_use_kv128)
          return FMHA_RUN_GQA_ONE(ShapeQK16KV128, ShapePV16KV128, ShapeOut16, SubgroupLayoutQK16KV128);
        // fmha-split-label: rows16_split_kv128
        if (use_packed_gqa && use_dynamic_split)
          return FMHA_RUN_SPLIT_ONE(ShapeQK16KV128, ShapePV16KV128, ShapeOut16, SubgroupLayoutQK16KV128);
      }
      // fmha-split-label: rows16_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      if constexpr (dtype::is_bf16<D> || dtype::is_fp8<D>) {
        // fmha-split-label: rows16_gqa_prefetch
        if (one_wg_small_q_prefetch)
          return FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      }
      // fmha-split-label: rows16_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    }
    else if (total_rows <= 24) {
      if constexpr (dtype::is_fp8<D>) {
        // fmha-split-label: rows24_split_kv128
        if (use_packed_gqa && use_dynamic_split)
          return FMHA_RUN_SPLIT_ONE(ShapeQK24KV128, ShapePV24KV128, ShapeOut24, SubgroupLayoutQK24KV128);
      }
      // fmha-split-label: rows24_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
      // fmha-split-label: rows24_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    }
    else if (total_rows <= 32 || short_q32) {
      if constexpr (dtype::is_fp8<D>) {
        // fmha-split-label: rows32_4sg
        if (q32_use_4sg)
          return FMHA_RUN_GQA_ONE(ShapeQK32_4SG, ShapePV32_4SG, ShapeOut32, SubgroupLayoutQK32_4SG);
        // fmha-split-label: rows32_8sg
        if (q32_use_8sg)
          return FMHA_RUN_GQA_ONE(ShapeQK32KV64, ShapePV32KV64, ShapeOut32, SubgroupLayoutQK32KV64);
      }
      // fmha-split-label: rows32_16sg
      if (q32_use_16sg)
        return (dtype::is_bf16<D> && base_units < 32 && total_kv_len <= 512)
          ? FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK32LargeRows, ShapePV32LargeRows, ShapeOut32, SubgroupLayoutQK32LargeRows)
          : FMHA_RUN_GQA_ONE(ShapeQK32LargeRows, ShapePV32LargeRows, ShapeOut32, SubgroupLayoutQK32LargeRows);
      // fmha-split-label: rows32_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
      // fmha-split-label: rows32_gqa
      return (dtype::is_fp8<D> && lockstep_q_split && short_q32 && total_kv_len > 512)
        ? FMHA_RUN_GQA_ONE_PREFETCH(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32)
        : FMHA_RUN_GQA_ONE(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    }
    else if (total_rows <= 40) {
      if constexpr (dtype::is_fp8<D>) {
        // fmha-split-label: rows40_5sg
        if (q40_use_5sg)
          return FMHA_RUN_GQA_ONE(ShapeQK40_5SG, ShapePV40_5SG, ShapeOut40, SubgroupLayoutQK40_5SG);
        // fmha-split-label: rows40_10sg
        if (q40_use_10sg)
          return FMHA_RUN_GQA_ONE(ShapeQK40KV64, ShapePV40KV64, ShapeOut40, SubgroupLayoutQK40KV64);
      }
      // fmha-split-label: rows40_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
      // fmha-split-label: rows40_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    }
    else if (total_rows <= 48) {
      // fmha-split-label: rows48_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
      // fmha-split-label: rows48_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    }
    else {
      // fmha-split-label: rows64_unfused
      if (use_unfused)
        return FMHA_RUN_UNFUSED(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
      // fmha-split-label: rows64_gqa
      return FMHA_RUN_GQA_ONE(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);
    }

    #undef FMHA_RUN_GQA_ONE_NOPREFETCH
    #undef FMHA_RUN_GQA_ONE_PREFETCH
    #undef FMHA_RUN_GQA_NOPREFETCH
    #undef FMHA_RUN_GQA_PREFETCH
    #undef FMHA_RUN_SPLIT_ONE
    #undef FMHA_RUN_GQA_ONE
    #undef FMHA_RUN_UNFUSED
    #undef FMHA_RUN_GQA_MODE
    #undef FMHA_RUN_INDIVIDUAL_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<192> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = _128;
    using SubgroupsK = std::conditional_t<dtype::is_fp8<D>, _4, _8>;
    using PVTileN    = _32;
    using QKTileK    = _64;
    using HeadDimSize = _192;

    using SGTileQ = _8;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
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

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _4;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, QKTileK>;
    using ShapePV64  = Shape<_64, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                            \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                               QK, PV, OUT, SGL>(args, visit)                                  \
        : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<256> {
  using Formats = dtype::BaseDtypes;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // Define the work-group tile shape depending on the head-size of the second matmul

    using KVTileSize = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK = _4;
    using PVTileN    = _64;
    using QKTileK    = _128;
    using HeadDimSize = _256;

    using SGTileQ = _4;

    using ShapeQK8  = Shape<_8, KVTileSize, QKTileK>; // (q,k,d)
    using ShapePV8  = Shape<_8, PVTileN, KVTileSize>; // (q,v,k)
    using ShapeOut8 = Shape<_8, HeadDimSize>;         // (q,v)
    using SubgroupLayoutQK8 = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsK, _1>>;

    using QKTileK16 = QKTileK;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK16>;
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

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;

    using ShapeQK40  = Shape<_40, KVTileSizeLargeRows, QKTileK>;
    using ShapePV40  = Shape<_40, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut40 = Shape<_40, HeadDimSize>;
    using SubgroupsKLargeRows = _2;
    using SubgroupLayoutQK40 = Layout<Shape<Int<40 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK48  = Shape<_48, KVTileSizeLargeRows, QKTileK>;
    using ShapePV48  = Shape<_48, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut48 = Shape<_48, HeadDimSize>;
    using SubgroupLayoutQK48 = Layout<Shape<Int<48 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, _32, _128>;
    using ShapePV64  = Shape<_64, _64, _32>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<_8, _1, _1>>;

    using ShapeQK8Small  = Shape<_8, KVTileSizeLargeRows, QKTileK>;
    using ShapePV8Small  = Shape<_8, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK8Small = Layout<Shape<Int<8 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK16Small = Shape<_16, KVTileSizeLargeRows, QKTileK>;
    using ShapePV16Small = Shape<_16, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK16Small = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32Small = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32Small = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using SubgroupLayoutQK32Small = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK32Short32 = Shape<_32, _32, QKTileK>;
    using ShapePV32Short32 = Shape<_32, PVTileN, _32>;
    using SubgroupLayoutQK32Short32 = Layout<Shape<Int<32 / SGTileQ::value>, _1, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
#if INTEL_TARGET_XE35
    const bool fp8_single_q_non_causal = dtype::is_fp8<D> && q_len == 1
        && (!args.is_causal || args.seq_len_kv <= 1);
    const bool tune_decode = ((dtype::is_bf16<D> && !args.is_causal)
        || (dtype::is_fp8<D> && (!args.is_causal || fp8_single_q_non_causal)))
        && gqa_group >= 2;
    const int64_t total_kv = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
    const bool decode_persistent = tune_decode && total_rows <= 64 && base_units <= 32 && total_kv > 128;
#else
    const bool decode_persistent = false;
#endif
    const bool use_dynamic_split = (can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores)
                                || decode_persistent;

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{}, \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                             \
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                     \
                               QK, PV, OUT, SGL>(args, visit)                                             \
        : use_dynamic_split                                                                               \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(XeFmhaFwdConfig</*CausalMask=*/true, false, QK, PV, OUT, SGL, void, PipelineStages,  \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages, \
                                     ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},         \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

#if INTEL_TARGET_XE35
    #define FMHA_RUN_NHD_PF(QK, PV, OUT, SGL, DISABLE_PF)                              \
      visit(XeFmhaFwdConfig<false, false, QK, PV, OUT, SGL, void, PipelineStages,        \
                            ElementQ, ElementK, ElementV, float>{},                   \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, \
                              /*DisableGqaKVPrefetch=*/DISABLE_PF, /*BlhdLayout=*/true>{})
    #define FMHA_RUN_NHD(QK, PV, OUT, SGL) FMHA_RUN_NHD_PF(QK, PV, OUT, SGL, -1)
    #define FMHA_RUN_Q_NONCAUSAL(QK, PV, OUT, SGL)                                                        \
      (fmha_blhd_layout(args)                                                                             \
        ? visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages,      \
                                ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/false>{},             \
                XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})              \
        : use_dynamic_split                                                                               \
         ? FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL)                                                      \
         : visit(XeFmhaFwdConfig</*CausalMask=*/false, false, QK, PV, OUT, SGL, void, PipelineStages,     \
                                 ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>{},             \
                 XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{}))
    if constexpr (dtype::is_bf16<D>) {
      if (fmha_blhd_flat_bf16kv_eligible(args)) {
        using Bf = cutlass::bfloat16_t;
        // fmha-split-label: blhd_flat_bf16kv_hkv4_g4
        if (args.num_heads_kv == 4 && gqa_group == 4)
          return visit(XeFmhaFwdBlhdFlatDecodeConfig<4, 4, 256, Bf, true, true>{});
        // fmha-split-label: blhd_flat_bf16kv_hkv2_g8
        if (args.num_heads_kv == 2 && gqa_group == 8)
          return visit(XeFmhaFwdBlhdFlatDecodeConfig<2, 8, 256, Bf, true, true>{});
      }
      if (tune_decode && gqa_group == 8 && total_rows <= 8 && base_units < 32 && total_kv >= 32768) {
        // fmha-split-label: rows8_bf16_small_split
        return FMHA_RUN_DYNAMIC(false, ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
      }

      // Small short-KV GQA8 grids are faster on the existing per-head path.
      const bool short_gqa8 = gqa_group == 8 &&
          ((base_units <= 4 && total_kv <= 1024) || (base_units <= 8 && kv_blocks == 1));
      if (fmha_blhd_layout(args) && q_len == 1 && (gqa_group == 8 || gqa_group == 16)
          && !short_gqa8) {
        if (gqa_group == 8 && total_kv > 512) {
          if (base_units >= 16 && base_units < 64)
            // fmha-split-label: rows8_bf16_nhd_kv64
            return FMHA_RUN_NHD(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
          if (base_units >= 128 && total_kv >= 4096)
            // fmha-split-label: rows16_bf16_nhd_noprefetch
            return FMHA_RUN_NHD_PF(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16, 1);
          if (base_units >= 64 && base_units < 256)
            // fmha-split-label: rows8_bf16_nhd_kv64_noprefetch
            return FMHA_RUN_NHD_PF(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small, 1);
          if (base_units >= 256) {
            // fmha-split-label: rows8_bf16_nhd_noprefetch
            return FMHA_RUN_NHD_PF(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, 1);
          }
        }
        if (gqa_group == 8)
          // fmha-split-label: rows8_bf16_nhd
          return FMHA_RUN_NHD(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
        // fmha-split-label: rows16_bf16_nhd
        return FMHA_RUN_NHD(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
      }
      if (fmha_blhd_layout(args) && q_len == 1 && (!args.is_causal || args.seq_len_kv <= 1)
          && gqa_group > 16 && gqa_group <= 32
          && MHA_NAMESPACE::kernel::fmha_blhd_gqa_packable(gqa_group, q_len)) {
        if (total_kv <= 64)
          // fmha-split-label: rows32_bf16_short32_nhd
          return FMHA_RUN_NHD(ShapeQK32Short32, ShapePV32Short32, ShapeOut32, SubgroupLayoutQK32Short32);
        if (base_units >= 128 && total_kv > 4096)
          // fmha-split-label: rows40_bf16_nhd
          return FMHA_RUN_NHD(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
        // fmha-split-label: rows32_bf16_nhd
        return FMHA_RUN_NHD(ShapeQK32Small, ShapePV32Small, ShapeOut32, SubgroupLayoutQK32Small);
      }
    } else if constexpr (dtype::is_fp8<D>) {
      if (fmha_blhd_layout(args) && fp8_single_q_non_causal
          && gqa_group >= 2 && total_rows <= 16) {
        if (total_rows <= 8)
          // fmha-split-label: rows8_fp8_small_nhd
          return FMHA_RUN_NHD(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
        // fmha-split-label: rows16_fp8_small_nhd
        return FMHA_RUN_NHD(ShapeQK16Small, ShapePV16Small, ShapeOut16, SubgroupLayoutQK16Small);
      }
      if (tune_decode && total_rows <= 16) {
        if (total_rows <= 8)
          // fmha-split-label: rows8_fp8_small
          return FMHA_RUN_Q_NONCAUSAL(ShapeQK8Small, ShapePV8Small, ShapeOut8, SubgroupLayoutQK8Small);
        // fmha-split-label: rows16_fp8_small
        return FMHA_RUN_Q_NONCAUSAL(ShapeQK16Small, ShapePV16Small, ShapeOut16, SubgroupLayoutQK16Small);
      }
    }
    #undef FMHA_RUN_Q_NONCAUSAL
    #undef FMHA_RUN_NHD
    #undef FMHA_RUN_NHD_PF
#endif

    if (total_rows <= 8)
      return FMHA_RUN_Q(ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8);
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 24)
      return FMHA_RUN_Q(ShapeQK24, ShapePV24, ShapeOut24, SubgroupLayoutQK24);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else if (total_rows <= 40)
      return FMHA_RUN_Q(ShapeQK40, ShapePV40, ShapeOut40, SubgroupLayoutQK40);
    else if (total_rows <= 48)
      return FMHA_RUN_Q(ShapeQK48, ShapePV48, ShapeOut48, SubgroupLayoutQK48);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
  }
};

template <>
struct XeFmhaFwdDecodeBase<512> {
  using Formats = dtype::BaseDtypesNoE2M1;

  // Calls `visit(Config{}, Schedule{})` with the tile configuration and scheduler selected
  // for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;

    // 4 Q rows per subgroup (128 GRF O accumulator) keep Q resident in registers.
    using KVTileSize  = std::conditional_t<dtype::is_bf16<D>, _128, _256>;
    using SubgroupsK  = _4;
    using PVTileN     = _64;
    using QKTileK     = _64;
    using HeadDimSize = _512;

    using SGTileQ = _4;

    constexpr bool kFp8 = dtype::is_fp8<D>;
    using ShapeQK8        = std::conditional_t<kFp8, Shape<_8, _128, _128>, Shape<_8, _128, _64>>;   // (q,k,d)
    using ShapePV8Split   = std::conditional_t<kFp8, Shape<_8, _256, _128>, Shape<_8, _64, _128>>;   // (q,v,k)
    using ShapePV8Gqa     = std::conditional_t<kFp8, Shape<_8, _128, _128>, Shape<_8, _64, _128>>;   // (q,v,k)
    using ShapeOut8       = Shape<_8, HeadDimSize>;                                                  // (q,v)
    using SubgroupLayoutQK8Split = std::conditional_t<kFp8, Layout<Shape<_2, _4, _1>>, Layout<Shape<_2, _8, _1>>>;
    using SubgroupLayoutQK8Gqa   = std::conditional_t<kFp8, Layout<Shape<_4, _4, _1>>, Layout<Shape<_2, _8, _1>>>;

    using ShapeQK16  = Shape<_16, KVTileSize, QKTileK>;
    using ShapePV16  = Shape<_16, PVTileN, KVTileSize>;
    using ShapeOut16 = Shape<_16, HeadDimSize>;
    using SubgroupLayoutQK16 = Layout<Shape<Int<16 / SGTileQ::value>, SubgroupsK, _1>>;

    using KVTileSizeLargeRows = std::conditional_t<dtype::is_bf16<D>, _64, _128>;
    using SubgroupsKLargeRows = _2;

    using ShapeQK32  = Shape<_32, KVTileSizeLargeRows, QKTileK>;
    using ShapePV32  = Shape<_32, PVTileN, KVTileSizeLargeRows>;
    using ShapeOut32 = Shape<_32, HeadDimSize>;
    using SubgroupLayoutQK32 = Layout<Shape<Int<32 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    using ShapeQK64  = Shape<_64, KVTileSizeLargeRows, std::conditional_t<kFp8, _128, QKTileK>>;
    using ShapePV64  = Shape<_64, std::conditional_t<kFp8, _128, PVTileN>, KVTileSizeLargeRows>;
    using ShapeOut64 = Shape<_64, HeadDimSize>;
    using SubgroupLayoutQK64 = Layout<Shape<Int<64 / SGTileQ::value>, SubgroupsKLargeRows, _1>>;

    constexpr int PipelineStages = 1;

    const int gqa_group  = args.num_heads_q / args.num_heads_kv;
    const int q_len      = args.seq_len_qo;
    const int total_rows = gqa_group * q_len;

    const int kv_tile    = int(KVTileSize::value);
    const int kv_blocks  = cute::ceil_div(args.seq_len_kv_cache + args.seq_len_kv, kv_tile);
    const int base_units = args.batch * args.num_heads_kv;
    const int saturation_cores_default = MHA_NAMESPACE::kernel::estimate_saturation_cores(base_units, kv_blocks);
    const int saturation_cores = MHA_NAMESPACE::kernel::fmha_split_saturation_cores(saturation_cores_default);
    const bool can_use_dynamic_split = total_rows <= 64
                                    && base_units < saturation_cores;
    const bool use_dynamic_split = can_use_dynamic_split
                                && base_units * kv_blocks > saturation_cores;

    #define FMHA_CONFIG(CAUSAL, GQA, QK, PV, OUT, SGL)                                    \
      XeFmhaFwdConfig<CAUSAL, false, QK, PV, OUT, SGL, void, PipelineStages,               \
                      ElementQ, ElementK, ElementV, float, GQA>

    #define FMHA_RUN_DYNAMIC(CAUSAL, QK, PV, OUT, SGL)                                    \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>{})

    #define FMHA_RUN_Q(QK, PV, OUT, SGL)                                                                  \
      (fmha_blhd_layout(args)                                                                             \
         ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,                    \
                                         QK, PV, OUT, SGL>(args, visit)                                   \
         : use_dynamic_split                                                                              \
         ? (args.is_causal                                                                                \
             ? FMHA_RUN_DYNAMIC(true, QK, PV, OUT, SGL)                                                   \
             : FMHA_RUN_DYNAMIC(false, QK, PV, OUT, SGL))                                                 \
         : (args.is_causal                                                                                \
             ? visit(FMHA_CONFIG(/*CausalMask=*/true, /*kGqaFusion=*/true, QK, PV, OUT, SGL){},           \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})         \
             : visit(FMHA_CONFIG(/*CausalMask=*/false, /*kGqaFusion=*/true, QK, PV, OUT, SGL){},          \
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})))

    #define FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(CAUSAL, QK, PV, OUT, SGL)                     \
      visit(FMHA_CONFIG(CAUSAL, /*kGqaFusion=*/false, QK, PV, OUT, SGL){},                \
            XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler, 1>{})

    if (total_rows <= 8)
      return fmha_blhd_layout(args)
        ? xe_fmha_fwd_decode_individual<ElementQ, ElementK, ElementV, PipelineStages,
                                        ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa>(args, visit)
        : use_dynamic_split
        ? (args.is_causal
             ? FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(true, ShapeQK8, ShapePV8Split, ShapeOut8, SubgroupLayoutQK8Split)
             : FMHA_RUN_DYNAMIC_NO_KV_PREFETCH(false, ShapeQK8, ShapePV8Split, ShapeOut8, SubgroupLayoutQK8Split))
        : (args.is_causal
             ? visit(FMHA_CONFIG(true, /*kGqaFusion=*/true, ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa){},
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{})
             : visit(FMHA_CONFIG(false, /*kGqaFusion=*/true, ShapeQK8, ShapePV8Gqa, ShapeOut8, SubgroupLayoutQK8Gqa){},
                     XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>{}));
    else if (total_rows <= 16)
      return FMHA_RUN_Q(ShapeQK16, ShapePV16, ShapeOut16, SubgroupLayoutQK16);
    else if (total_rows <= 32)
      return FMHA_RUN_Q(ShapeQK32, ShapePV32, ShapeOut32, SubgroupLayoutQK32);
    else
      return FMHA_RUN_Q(ShapeQK64, ShapePV64, ShapeOut64, SubgroupLayoutQK64);

    #undef FMHA_RUN_DYNAMIC_NO_KV_PREFETCH
    #undef FMHA_RUN_Q
    #undef FMHA_RUN_DYNAMIC
    #undef FMHA_CONFIG
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_decode_base(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdDecodeBase<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
