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
    \brief Flash Attention V2 forward prefill (mixed-precision Q and FP8 K/V): definitions of
    xe_fmha_fwd_prefill_mixed_precision<HeadDim>() and the format-specific entry points.

    Covers:
    - FP16 Q with FP8 / MX FP8 K/V on the FP16 MMA (qfp16_kvfp8_e4m3_mmafp16, qfp16_kvmxfp8_e4m3_mmafp16)
    - BF16 Q with FP8 K/V on the BF16 MMA (qbf16_kvfp8_e4m3_mmabf16)
    - BF16 Q with FP8 K/V on the FP8 MMA (qbf16_kvfp8_e4m3_mmafp8, Q quantized to FP8 in-kernel)

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/prefill/mha_fwd_prefill_base.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

template <class Config, class D, bool StreamQ = false>
using XeFmhaFwdPrefillMmaOpts = typename Config::template WithKvFormat<D>::template
    WithMainloop<StreamQ, typename D::ElementMma>;

// Configuration selection of xe_fmha_fwd_prefill_mixed_precision<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdPrefillMixedPrecision;

// Pre-pass converts K/V to 16-bit (and folds MX E8M0 block scales), so all supported
// formats run plain 16-bit DPAS on the full BF16 base tile table (including hdim256/512
// and head-packed schedules).
template <int HeadDim, class D, class Visitor>
decltype(auto) fmha_fwd_prefill_select_kv_dequant(FmhaFwdArguments const& args, Visitor&& visit) {
  using Converted = dtype::PreconvertedFormat<D>;
  return XeFmhaFwdPrefillBase<HeadDim>::template select<Converted>(args,
      [&](auto config, auto... schedule) {
        using Config = decltype(config);
        // Preserve FP8/MX source storage and scale semantics for the pre-pass.
        // fmha_fwd_make_operation replaces K/V storage (and drops folded MX scales)
        // after conversion.
        using Prepass = typename XeFmhaFwdPrefillMmaOpts<Config, D>::WithKvDequant;
        return visit(Prepass{}, schedule...);
      });
}

template <>
struct XeFmhaFwdPrefillMixedPrecision<64> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using ShapeQK = cute::conditional_t<kFp8Mma, Shape<_256, _64, _32>, Shape<_128, _64, _32>>;
    using ShapePV = cute::conditional_t<kFp8Mma, Shape<_256, _32, _64>, Shape<_128, _32, _64>>;
    using ShapeOut = cute::conditional_t<kFp8Mma, Shape<_256, _64>, Shape<_128, _64>>;
    using SubgroupLayoutQK = cute::conditional_t<kFp8Mma, Layout<Shape<_8, _1, _1>>, Layout<Shape<_16, _1, _1>>>;

    constexpr int PipelineStages = 2;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<64, D>(args, visit);
      }
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMixedPrecision<96> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using ShapeQK = cute::conditional_t<kFp8Mma, Shape<_128, _64, _32>, Shape<_128, _32, _32>>;
    using ShapePV = cute::conditional_t<kFp8Mma, Shape<_128, _32, _64>, Shape<_128, _32, _32>>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = cute::conditional_t<kFp8Mma, Layout<Shape<_8, _1, _1>>, Layout<Shape<_16, _1, _1>>>;

    constexpr int PipelineStages = 2;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<96, D>(args, visit);
      }
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMixedPrecision<128> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    constexpr bool BlockScale = D::BlockScale;
    using ElementQ     = typename D::ElementQ;
    using ElementScale = typename D::ElementScale;
    constexpr bool kFp8Mma = dtype::is_qbf16_kvfp8_mmafp8<D>;

#if !INTEL_TARGET_XE35
    // Non-CRI configuration.
    using ShapeQK = Shape<_128, _32, _32>;
    using ShapePV = Shape<_128, _32, _32>;
    using ShapeOut = Shape<_128, _128>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
#else
    using QKTileK = cute::conditional_t<kFp8Mma, _128, _64>;
    using ShapeQK = Shape<_512, _64, QKTileK>;
    using ShapePV = Shape<_512, _64, _64>;
    using ShapeOut = Shape<_512, _128>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

    using ShapeQK_Causal = Shape<_256, _64, QKTileK>;
    // 32-wide V tiles halve the per-subgroup V fragments for 16-bit MMA; FP8 MMA uses 64-wide V tiles.
    using ShapePV_Causal = cute::conditional_t<kFp8Mma, Shape<_256, _64, _64>, Shape<_256, _32, _64>>;
    using ShapeOut_Causal = Shape<_256, _128>;
    using SubgroupLayoutQK_Causal = Layout<Shape<_16, _1, _1>>;

    using ShapeQK128 = Shape<_128, _64, _64>;
    using ShapePV128 = Shape<_128, _64, _64>;
    using ShapeOut128 = Shape<_128, _128>;
    using SubgroupLayoutQK128 = Layout<Shape<_8, _1, _1>>;

    using KVTileSize8 = cute::conditional_t<kFp8Mma, _32, _64>;
    using ShapeQK8 = Shape<_64, KVTileSize8, QKTileK>;
    using ShapePV8 = Shape<_64, _64, KVTileSize8>;
    using ShapeOut8 = Shape<_64, _128>;
    using SubgroupLayoutQK8 = Layout<Shape<_8, _1, _1>>;

    constexpr int PipelineStages = 2;
    constexpr int PipelineStages8 = kFp8Mma ? 1 : 2;

    using FMHANonCausal  = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal     = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal, SubgroupLayoutQK_Causal, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal8    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, void, PipelineStages8, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHANonCausal8 = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK8, ShapePV8, ShapeOut8, SubgroupLayoutQK8, void, PipelineStages8, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal128  = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK128, ShapePV128, ShapeOut128, SubgroupLayoutQK128, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<128, D>(args, visit);
      }
    }
#endif

    const int num_xe_cores = query_sm_count(*args.queue);
    int num_heads = args.num_heads_q * args.batch;
    int total_wgs_256 = ceil_div(args.seq_len_qo, 256) * num_heads;

    if constexpr (kFp8Mma) {
      // The same heuristic as xe_fmha_fwd_prefill_base<128>(): too few 256-row work-groups or a short
      // KV take the 64-row tile.
      bool use_small = (args.seq_len_kv_cache + args.seq_len_kv - 576) * args.num_heads_q <= 11840 ||
                       total_wgs_256 < 2 * num_xe_cores;
      if (args.is_causal) {
        if (use_small) {
          return visit(FMHACausal8{});
        }
        return visit(FMHACausal{});
      }
      if (use_small) {
        return visit(FMHANonCausal8{});
      }
      return visit(FMHANonCausal{});
    } else {
      int total_wgs_128 = ceil_div(args.seq_len_qo, 128) * num_heads;
      int total_kv = args.seq_len_kv_cache + args.seq_len_kv;
      int kv_cache = total_kv - std::min(args.seq_len_qo, args.seq_len_kv);
      // prefer 256 when q is large or cache fills waves; use 128 as fallback for medium q.
      bool use_256 = args.seq_len_qo >= 4096 ||
                     (kv_cache >= 2 * args.seq_len_qo && args.seq_len_qo > 128 &&
                      (total_wgs_256 % (2 * num_xe_cores) == 0 || total_wgs_256 >= 4 * num_xe_cores)) ||
                     (args.seq_len_qo >= 512 && kv_cache >= args.seq_len_qo && total_wgs_256 == 2 * num_xe_cores);
      bool use_64 = !use_256 && (total_wgs_128 <= 128 || (total_wgs_128 <= 160 && args.seq_len_qo < 512));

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
#endif
  }
};

template <>
struct XeFmhaFwdPrefillMixedPrecision<192> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    using ShapeQK = cute::conditional_t<kFp8Mma, Shape<_256, _64, _32>, Shape<_128, _32, _32>>;
    using ShapePV = cute::conditional_t<kFp8Mma, Shape<_256, _32, _64>, Shape<_128, _32, _32>>;
    using ShapeOut = cute::conditional_t<kFp8Mma, Shape<_256, _192>, Shape<_128, _192>>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;

    constexpr int PipelineStages = 2;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<192, D>(args, visit);
      }
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMixedPrecision<256> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    // For FP8 MMA (qbf16_kvfp8_e4m3_mmafp8), 16 subgroups of 16 rows each with 32-row KV blocks and
    // 128-wide V chunks loaded right before their P*V GEMM (PreloadV = false): faster than the FP8
    // tile on causal prefill with a long KV cache.
    using ShapeQK = cute::conditional_t<kFp8Mma, Shape<_256, _32, _128>, Shape<_64, _64, _64>>;
    using ShapePV = cute::conditional_t<kFp8Mma, Shape<_256, _128, _32>, Shape<_64, _64, _64>>;
    using ShapeOut = cute::conditional_t<kFp8Mma, Shape<_256, _256>, Shape<_64, _256>>;
    using SubgroupLayoutQK = cute::conditional_t<kFp8Mma, Layout<Shape<_16, _1, _1>>, Layout<Shape<_8, _1, _1>>>;

    constexpr int PipelineStages = 2;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<256, D>(args, visit);
      }
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMixedPrecision<512> {
  using Formats = dtype::MixedPrecisionDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ     = typename D::ElementQ;
    using ElementK     = typename D::ElementK;
    using ElementV     = typename D::ElementV;
    using ElementScale = typename D::ElementScale;
    constexpr bool BlockScale = D::BlockScale;
    constexpr bool kFp8Mma    = dtype::is_qbf16_kvfp8_mmafp8<D>;

    // A subgroup keeps an fp32 O accumulator of 8 x 512 values (256 GRF) in registers:
    // - FP8 MMA (qbf16_kvfp8_e4m3_mmafp8): keeps its FP8 Q rows (64 GRF) resident with 64-row KV
    //   blocks.
    // - 16-bit MMA: streams Q in head-dim chunks next to the K chunks with 32-row KV blocks.
    using ShapeQK = cute::conditional_t<kFp8Mma, Shape<_256, _64, _64>, Shape<_128, _32, _64>>;
    using ShapePV = cute::conditional_t<kFp8Mma, Shape<_256, _64, _64>, Shape<_128, _64, _32>>;
    using ShapeOut = cute::conditional_t<kFp8Mma, Shape<_256, _512>, Shape<_128, _512>>;
    using SubgroupLayoutQK = cute::conditional_t<kFp8Mma, Layout<Shape<_32, _1, _1>>, Layout<Shape<_16, _1, _1>>>;

    constexpr int PipelineStages = 2;
    constexpr bool StreamQ = !kFp8Mma;

    using FMHANonCausal = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D, StreamQ>;
    using FMHACausal    = XeFmhaFwdPrefillMmaOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, D, StreamQ>;

#if INTEL_TARGET_XE35
    if constexpr (dtype::supports_kv_dequant<D>) {
      if (fmha_use_kv_dequant<typename D::ElementMma, D::BlockScale>(args)) {
        // fmha-split-label: kv_preconverted
        return fmha_fwd_prefill_select_kv_dequant<512, D>(args, visit);
      }
    }
#endif

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_prefill_mixed_precision(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_prefill_qfp16_kvfp8_mmafp16(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qfp16KvFp8MmaFp16Dtypes{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_prefill_qbf16_kvfp8_mmabf16(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qbf16KvFp8MmaBf16Dtypes{}, args);
}

template <int HeadDim>
int xe_fmha_fwd_prefill_qbf16_kvfp8_mmafp8(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillMixedPrecision<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(detail::dtype::Qbf16KvFp8MmaFp8Dtypes{}, args);
}

} // namespace MHA_NAMESPACE::device
