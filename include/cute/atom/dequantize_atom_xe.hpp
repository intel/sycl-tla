/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <type_traits>

#include <cute/config.hpp>
#include <cute/tensor_impl.hpp>

namespace cute {

enum class DequantizeOperand { MatrixB, MatrixA };

struct BlockWiseScaleTag {};
struct TensorWiseScaleTag {};

template <int BlockSize, class LowpElementTVLayout, class ScaleFactorTVLayout,
          class HighpElementTVLayout, class ScaleTag = BlockWiseScaleTag>
struct TiledDequantize
{
  using LowpTVLayout = LowpElementTVLayout;
  using ScaleTVLayout = ScaleFactorTVLayout;
  using HighpTVLayout = HighpElementTVLayout;

  static constexpr bool kTensorWiseScale = false;
  static constexpr int  kBlockSize = BlockSize;

private:
  static constexpr auto kLowpLogicalShape = atuple_coshape(coalesce(LowpTVLayout{}));
  static constexpr auto kScaleLogicalShape = atuple_coshape(coalesce(ScaleTVLayout{}));
  static constexpr auto kHighpLogicalShape = atuple_coshape(coalesce(HighpTVLayout{}));

  static_assert(BlockSize > 0, "BlockSize must be positive");
  static_assert(!std::is_same_v<ScaleTag, TensorWiseScaleTag>,
                "TensorWiseScaleTag must use the dedicated TiledDequantize specialization");

  static_assert(std::is_same_v<decltype(size<0>(LowpTVLayout{})), intel::_SGSize>,
                "LowpTVLayout thread dimension must equal intel::_SGSize");
  static_assert(std::is_same_v<decltype(size<0>(ScaleTVLayout{})), intel::_SGSize>,
                "ScaleTVLayout thread dimension must equal intel::_SGSize");
  static_assert(std::is_same_v<decltype(size<0>(HighpTVLayout{})), intel::_SGSize>,
                "HighpTVLayout thread dimension must equal intel::_SGSize");

  CUTE_STATIC_ASSERT_V(size<1>(LowpTVLayout{}) == size<1>(HighpTVLayout{}),
                       "LowpTVLayout and HighpTVLayout value sizes must be equal");
  CUTE_STATIC_ASSERT_V(size<1>(ScaleTVLayout{}) == ceil_div(size<1>(HighpTVLayout{}), Int<BlockSize>{}),
                       "ScaleTVLayout value size must be ceil_div(HighpTVLayout value size, scale block N)");

  CUTE_STATIC_ASSERT_V(get<0>(kLowpLogicalShape) == get<0>(kHighpLogicalShape),
                       "LowpTVLayout and HighpTVLayout must have identical logical M dimension");
  CUTE_STATIC_ASSERT_V(get<1>(kLowpLogicalShape) == get<1>(kHighpLogicalShape),
                       "LowpTVLayout and HighpTVLayout must have identical logical N dimension");

  CUTE_STATIC_ASSERT_V(get<0>(kHighpLogicalShape) == get<0>(kScaleLogicalShape),
                       "HighpTVLayout and ScaleTVLayout must have identical logical M dimension");
  CUTE_STATIC_ASSERT_V(get<1>(kScaleLogicalShape) == ceil_div(get<1>(kHighpLogicalShape), Int<BlockSize>{}),
                       "ScaleTVLayout logical N dimension must be ceil_div(HighpTVLayout logical N, scale block N)");

  using GetScaleMN = Layout<
        Shape<Int<decltype(get<0>(kLowpLogicalShape))::value>,
          Shape<Int<BlockSize>, Int<decltype(get<1>(kLowpLogicalShape))::value / BlockSize>>>,
        Stride<_1, Stride<_0, Int<decltype(get<0>(kLowpLogicalShape))::value>>>>;

public:
  using Highp2ScaleT = decltype(composition(
      Layout<Shape<decltype(size<0>(ScaleTVLayout{})), decltype(size<1>(ScaleTVLayout{}))>, Stride<_1, _0>>{},
      composition(right_inverse(project_strides(ScaleTVLayout{})), composition(GetScaleMN{}, HighpTVLayout{}))));
  using Highp2ScaleV = decltype(composition(
      Layout<Shape<decltype(size<0>(ScaleTVLayout{})), decltype(size<1>(ScaleTVLayout{}))>, Stride<_0, _1>>{},
      composition(right_inverse(project_strides(ScaleTVLayout{})), composition(GetScaleMN{}, HighpTVLayout{}))));

  CUTE_HOST_DEVICE
  constexpr TiledDequantize() = default;
};

template <int IgnoredBlockSize, class LowpElementTVLayout,
          class IgnoredScaleFactorTVLayout, class HighpElementTVLayout>
struct TiledDequantize<IgnoredBlockSize, LowpElementTVLayout,
                       IgnoredScaleFactorTVLayout, HighpElementTVLayout,
                       TensorWiseScaleTag>
{
  using LowpTVLayout = LowpElementTVLayout;
  using HighpTVLayout = HighpElementTVLayout;

  static constexpr bool kTensorWiseScale = true;

private:
  static constexpr auto kLowpLogicalShape = atuple_coshape(coalesce(LowpTVLayout{}));
  static constexpr auto kHighpLogicalShape = atuple_coshape(coalesce(HighpTVLayout{}));

  static_assert(std::is_same_v<decltype(size<0>(LowpTVLayout{})), intel::_SGSize>,
                "LowpTVLayout thread dimension must equal intel::_SGSize");
  static_assert(std::is_same_v<decltype(size<0>(HighpTVLayout{})), intel::_SGSize>,
                "HighpTVLayout thread dimension must equal intel::_SGSize");

  CUTE_STATIC_ASSERT_V(size<1>(LowpTVLayout{}) == size<1>(HighpTVLayout{}),
                       "LowpTVLayout and HighpTVLayout value sizes must be equal");
  CUTE_STATIC_ASSERT_V(get<0>(kLowpLogicalShape) == get<0>(kHighpLogicalShape),
                       "LowpTVLayout and HighpTVLayout must have identical logical M dimension");
  CUTE_STATIC_ASSERT_V(get<1>(kLowpLogicalShape) == get<1>(kHighpLogicalShape),
                       "LowpTVLayout and HighpTVLayout must have identical logical N dimension");

public:
  CUTE_HOST_DEVICE
  constexpr TiledDequantize() = default;
};

template <int BlockSize, DequantizeOperand Operand = DequantizeOperand::MatrixB,
          class TiledMMA, class LowpTiledCopy, class ScaleTiledCopy>
CUTE_HOST_DEVICE constexpr auto
make_tiled_dequantize(LowpTiledCopy const &lowp_tiled_copy,
                      ScaleTiledCopy const &scale_tiled_copy,
                      TiledMMA const &tiled_mma)
{
  if constexpr (Operand == DequantizeOperand::MatrixB) {
    using CoordTensor = decltype(make_identity_tensor(select<1, 2>(tiled_mma.tile_mnk())));
    using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
    using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_B(CoordTensor{}));

    using ScaleCoordTensor = decltype(make_identity_tensor(
        make_shape(get<0>(select<1, 2>(tiled_mma.tile_mnk())),
                   ceil_div(get<1>(select<1, 2>(tiled_mma.tile_mnk())), Int<BlockSize>{}))));
    using ScaleFragment = decltype(scale_tiled_copy.get_slice(0).partition_sg_fragment_D(ScaleCoordTensor{}));

    return TiledDequantize<BlockSize, decltype(LowpFragment{}.tv_layout()),
                           decltype(ScaleFragment{}.tv_layout()),
                           decltype(HighpFragment{}.tv_layout()),
                           BlockWiseScaleTag>{};
  } else {
    static_assert(Operand == DequantizeOperand::MatrixA,
                  "Unsupported DequantizeOperand. Expected MatrixA or MatrixB.");
    static_assert(cute::dependent_false<TiledMMA>,
                  "make_tiled_dequantize MatrixA path is not tested yet.");

    using CoordTensor = decltype(make_identity_tensor(select<0, 2>(tiled_mma.tile_mnk())));
    using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
    using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_A(CoordTensor{}));

    using ScaleCoordTensor = decltype(make_identity_tensor(
        make_shape(get<0>(select<0, 2>(tiled_mma.tile_mnk())),
                   ceil_div(get<1>(select<0, 2>(tiled_mma.tile_mnk())), Int<BlockSize>{}))));
    using ScaleFragment = decltype(scale_tiled_copy.get_slice(0).partition_sg_fragment_D(ScaleCoordTensor{}));

    return TiledDequantize<BlockSize, decltype(LowpFragment{}.tv_layout()),
                           decltype(ScaleFragment{}.tv_layout()),
                           decltype(HighpFragment{}.tv_layout()),
                           BlockWiseScaleTag>{};
  }
}

template <DequantizeOperand Operand = DequantizeOperand::MatrixB,
          class TiledMMA, class LowpTiledCopy>
CUTE_HOST_DEVICE constexpr auto
make_tiled_dequantize(LowpTiledCopy const &lowp_tiled_copy,
                      TiledMMA const &tiled_mma)
{
  if constexpr (Operand == DequantizeOperand::MatrixB) {
    using CoordTensor = decltype(make_identity_tensor(select<1, 2>(tiled_mma.tile_mnk())));
    using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
    using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_B(CoordTensor{}));

    return TiledDequantize<0, decltype(LowpFragment{}.tv_layout()), void,
                           decltype(HighpFragment{}.tv_layout()),
                           TensorWiseScaleTag>{};
  } else {
    static_assert(Operand == DequantizeOperand::MatrixA,
                  "Unsupported DequantizeOperand. Expected MatrixA or MatrixB.");
    static_assert(cute::dependent_false<TiledMMA>,
                  "make_tiled_dequantize MatrixA tensor-wise path is not tested yet.");

    using CoordTensor = decltype(make_identity_tensor(select<0, 2>(tiled_mma.tile_mnk())));
    using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
    using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_A(CoordTensor{}));

    return TiledDequantize<0, decltype(LowpFragment{}.tv_layout()), void,
                           decltype(HighpFragment{}.tv_layout()),
                           TensorWiseScaleTag>{};
  }
}

} // end namespace cute
