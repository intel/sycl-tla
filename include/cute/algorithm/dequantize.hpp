/***************************************************************************************************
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
**************************************************************************************************/

#pragma once

#include <cute/config.hpp>            // CUTE_HOST_DEVICE
#include <cute/atom/dequantize_atom_xe.hpp>
#include <cute/tensor_impl.hpp>
#include <cute/quantization/dequantize.hpp>

namespace cute
{

namespace detail
{

template <class TiledDequantizeType,
          class LowpEngine,  class LowpLayout,
          class HighpEngine, class HighpLayout>
CUTE_HOST_DEVICE
void
lowp2highp(TiledDequantizeType          const& tiled_dequantize,
          Tensor<LowpEngine,LowpLayout>      & lowp,
          Tensor<HighpEngine,HighpLayout>    & highp)
{
  (void)tiled_dequantize;

  using LowpType = typename LowpEngine::element_type;
  using HighpType = typename HighpEngine::element_type;
  using LowpTVLayout = typename TiledDequantizeType::LowpTVLayout;
  using HighpTVLayout = typename TiledDequantizeType::HighpTVLayout;

  static_assert(is_static_v<LowpTVLayout>, "lowp2highp source layout must be static");
  static_assert(is_static_v<HighpTVLayout>, "lowp2highp destination layout must be static");
  CUTE_STATIC_ASSERT_V(size(LowpLayout{}) == size<1>(LowpTVLayout{}),
                       "Lowp tensor value size must match TiledDequantize::LowpTVLayout value size");
  CUTE_STATIC_ASSERT_V(size(HighpLayout{}) == size<1>(HighpTVLayout{}),
                       "Highp tensor value size must match TiledDequantize::HighpTVLayout value size");

  auto sl0 = project_strides(LowpTVLayout{});
  auto dl0 = project_strides(HighpTVLayout{});

  auto sl = detail::subbyte_sg_tv_swizzle<LowpType>(sl0);
  auto dl = detail::subbyte_sg_tv_swizzle<HighpType>(dl0);

  using SwizzledLowpTVLayout = decltype(sl);
  using SwizzledHighpTVLayout = decltype(dl);
  using ReorderLayout = decltype(
      coalesce(composition(right_inverse(SwizzledHighpTVLayout{}), SwizzledLowpTVLayout{})));
  constexpr int SV = 32 / sizeof_bits_v<LowpType>;
  constexpr int DV = 32 / sizeof_bits_v<HighpType>;
  constexpr ReorderKind rclass = classify_xe_reorder<SV, DV, ReorderLayout>();
  static_assert(has_xe_optimized_reorder<rclass, LowpType, HighpType>(),
                "Expected an optimized Xe reorder implementation");

  using ReorderAtom = Xe_Reorder<rclass, LowpType, HighpType>;
  using RegistersSrc = typename ReorderAtom::SRegisters;
  using RegistersDst = typename ReorderAtom::DRegisters;
  using RegTypeSrc   = typename remove_extent<RegistersSrc>::type;
  using RegTypeDst   = typename remove_extent<RegistersDst>::type;
  constexpr int values = size<1>(LowpTVLayout{});
  constexpr int RegNumSrc = extent<RegistersSrc>::value;
  constexpr int RegNumDst = extent<RegistersDst>::value;
  constexpr int vchunk = sizeof_bits_v<RegistersSrc> / sizeof_bits_v<LowpType>;
  static_assert(values % vchunk == 0,
                "lowp2highp requires values to be divisible by reorder chunk size");

  static constexpr auto rlayout =
      coalesce(composition(right_inverse(SwizzledHighpTVLayout{}), SwizzledLowpTVLayout{}));
  static constexpr auto vrlayout = composition(
      composition(Layout<Shape<intel::_SGSize, Int<values>>, Stride<_0, _1>>{}, rlayout),
      Layout<Shape<_1, Int<values>>, Stride<_0, intel::_SGSize>>{});

  CUTE_UNROLL
  for (int sv = 0; sv < values; sv += vchunk) {
    auto pS = recast_ptr<RegTypeSrc>(lowp.data() + sv);
    auto pD = recast_ptr<RegTypeDst>(highp.data() + vrlayout(sv));

    detail::explode(detail::CallReorder<ReorderAtom>{},
                    pS, make_int_sequence<RegNumSrc>{},
                    pD, make_int_sequence<RegNumDst>{});
  }
}

} // namespace detail

template <class TiledDequantizeType,
          class LowpEngine,  class LowpLayout,
          class ScaleEngine, class ScaleLayout,
          class HighpEngine, class HighpLayout>
CUTE_HOST_DEVICE
void
dequantize(TiledDequantizeType          const& tiled_dequantize,
           Tensor<LowpEngine,LowpLayout>     & lowp,
           Tensor<ScaleEngine,ScaleLayout>   & scale,
           Tensor<HighpEngine,HighpLayout>   & highp)
{
  static_assert(!TiledDequantizeType::kTensorWiseScale,
                "Tensor-based scale dequantize is only valid for block-wise scaling");

  CUTE_STATIC_ASSERT_V(size(LowpLayout{}) == size<1>(typename TiledDequantizeType::LowpTVLayout{}),
                       "Lowp tensor value size must match TiledDequantize::LowpTVLayout value size");
  CUTE_STATIC_ASSERT_V(size(ScaleLayout{}) == size<1>(typename TiledDequantizeType::ScaleTVLayout{}),
                       "Scale tensor value size must match TiledDequantize::ScaleTVLayout value size");
  CUTE_STATIC_ASSERT_V(size(HighpLayout{}) == size<1>(typename TiledDequantizeType::HighpTVLayout{}),
                       "Highp tensor value size must match TiledDequantize::HighpTVLayout value size");

  detail::lowp2highp(tiled_dequantize, lowp, highp);

  using HighpType = typename HighpEngine::element_type;
  constexpr int NumLowpVals = size(LowpLayout{});

  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  auto lane_id = sg.get_local_linear_id();
  CUTE_UNROLL
  for (int i = 0; i < NumLowpVals; ++i) {
    auto scale_thread = typename TiledDequantizeType::Highp2ScaleT{}(lane_id, i);
    auto scale_val = typename TiledDequantizeType::Highp2ScaleV{}(lane_id, i);
    auto fetched_scale = sycl::select_from_group(sg, scale(scale_val), scale_thread);
    highp(i) = static_cast<HighpType>(highp(i)) * static_cast<HighpType>(fetched_scale);
  }
}

template <class TiledDequantizeType,
          class LowpEngine,  class LowpLayout,
          class ScaleType,
          class HighpEngine, class HighpLayout>
CUTE_HOST_DEVICE
void
dequantize(TiledDequantizeType            const& tiled_dequantize,
           Tensor<LowpEngine,LowpLayout>       & lowp,
           ScaleType                      const& scale,
           Tensor<HighpEngine,HighpLayout>     & highp)
{
  static_assert(TiledDequantizeType::kTensorWiseScale,
                "Scalar scale dequantize is only valid for tensor-wise scaling");

  CUTE_STATIC_ASSERT_V(size(LowpLayout{}) == size<1>(typename TiledDequantizeType::LowpTVLayout{}),
                       "Lowp tensor value size must match TiledDequantize::LowpTVLayout value size");
  CUTE_STATIC_ASSERT_V(size(HighpLayout{}) == size<1>(typename TiledDequantizeType::HighpTVLayout{}),
                       "Highp tensor value size must match TiledDequantize::HighpTVLayout value size");

  detail::lowp2highp(tiled_dequantize, lowp, highp);

  dequantize(highp, scale);
}

} // end namespace cute
