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
    \brief Flash Attention V2 forward prefill (MX block-scaled data): definition of
    xe_fmha_fwd_prefill_mxfp<HeadDim>().

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm.
*/
#pragma once

#include "device/mha_fwd_entry.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device {

namespace detail {

using namespace cute;

// Configuration selection of xe_fmha_fwd_prefill_mxfp<HeadDim>(), specialized for every
// supported head dimension: Formats lists the data formats it dispatches over and
// select<D>(args, visit) chooses the tile configuration of data format D.
template <int HeadDim>
struct XeFmhaFwdPrefillMxfp;

template <>
struct XeFmhaFwdPrefillMxfp<64> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _64>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMxfp<96> {
  using Formats = dtype::MxDtypesNoE2M1;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul
    using ShapeQK = Shape<_128, _64, _32>;
    using ShapePV = Shape<_128, _32, _64>;
    using ShapeOut = Shape<_128, _96>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMxfp<128> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul
    #if !INTEL_TARGET_XE35
      using ShapeQK = Shape<_128, _64, _32>;
      using ShapePV = Shape<_128, _32, _64>;
      using ShapeOut = Shape<_128, _128>;
      using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
    #else
      constexpr bool kMxFp8 = dtype::is_mxfp8<D>;
      using ShapeQK = std::conditional_t<kMxFp8, Shape<_512, _64, _128>, Shape<_128, _64, _32>>;
      using ShapePV = std::conditional_t<kMxFp8, Shape<_512, _64, _64>, Shape<_128, _32, _64>>;
      using ShapeOut = std::conditional_t<kMxFp8, Shape<_512, _128>, Shape<_128, _128>>;
      using SubgroupLayoutQK = std::conditional_t<kMxFp8, Layout<Shape<_32, _1, _1>>, Layout<Shape<_16, _1, _1>>>;
    #endif

#ifndef MXFP_HAS_CAUSAL_TILE
    using ShapeQK_Causal = ShapeQK;
    using ShapePV_Causal = ShapePV;
    using ShapeOut_Causal = ShapeOut;
    using SubgroupLayoutQK_Causal = SubgroupLayoutQK;
#endif

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, BlockScale, ShapeQK_Causal, ShapePV_Causal, ShapeOut_Causal, SubgroupLayoutQK_Causal, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMxfp<192> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul
    using ShapeQK = Shape<_256, _64, _32>;
    using ShapePV = Shape<_256, _32, _64>;
    using ShapeOut = Shape<_256, _192>;
    using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMxfp<256> {
  using Formats = dtype::MxDtypes;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Define the work-group tile shape depending on the head-size of the second matmul
    using ShapeQK = Shape<_256, _64, _64>;
    using ShapePV = Shape<_256, _64, _64>;
    using ShapeOut = Shape<_256, _256>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;

    using FMHACausal    = XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;
    using FMHANonCausal = XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

template <>
struct XeFmhaFwdPrefillMxfp<512> {
  using Formats = dtype::MxDtypesNoE2M1;

  // Calls `visit(Config{})` with the tile configuration selected for `args`.
  template <class D, class Visitor>
  static decltype(auto) select(FmhaFwdArguments const& args, Visitor&& visit) {
    using ElementQ = typename D::ElementQ;
    using ElementK = typename D::ElementK;
    using ElementV = typename D::ElementV;
    using ElementScale = typename D::ElementScale;

    // Stream Q per head-dim chunk to fit 64-row KV blocks.
    using ShapeQK = Shape<_256, _64, _64>;
    using ShapePV = Shape<_256, _64, _64>;
    using ShapeOut = Shape<_256, _512>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;

    constexpr bool BlockScale = true;
    constexpr int PipelineStages = 2;
    constexpr bool StreamQ = true;

    using FMHACausal    = XeFmhaFwdMainloopOpts<XeFmhaFwdConfig<true, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, StreamQ>;
    using FMHANonCausal = XeFmhaFwdMainloopOpts<XeFmhaFwdConfig<false, BlockScale, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, ElementQ, ElementK, ElementV, ElementScale>, StreamQ>;

    if (args.is_causal) {
      return visit(FMHACausal{});
    } else {
      return visit(FMHANonCausal{});
    }
  }
};

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_prefill_mxfp(FmhaFwdArguments const& args) {
  using Select = detail::XeFmhaFwdPrefillMxfp<HeadDim>;
  return detail::fmha_fwd_run_select<false, Select>(typename Select::Formats{}, args);
}

} // namespace MHA_NAMESPACE::device
