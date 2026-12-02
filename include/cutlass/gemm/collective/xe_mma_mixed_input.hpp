/***************************************************************************************************
 * Copyright (c) 2025 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_tiled_mma_shape.hpp"
#include "cutlass/fp8_to_fp16.h"

#include "cute/algorithm/functional.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/algorithm/gemm.hpp"

// For get_block_2d_copy_A/B and make_block_2d_prefetch
#include "cute/atom/copy_traits_xe_2d.hpp"

#include "cutlass/gemm/collective/xe_mma_mixed_input_utils.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {
using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  int Stages,
  class TileShape_,
  class ElementAOptionalTuple,
  class StrideA_,
  class ElementBOptionalTuple,
  class StrideB_,
  class TiledMma_,
  class GmemTiledCopyA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
    MainloopXeL1StagedMixedPrecision<Stages>,
    TileShape_,
    ElementAOptionalTuple,
    StrideA_,
    ElementBOptionalTuple,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
private:
  enum class ConversionMode {
    DirectConvert,
    ConvertAndScale,
    ConvertAndScaleWithZero
  };

  enum class QuantMode {
    GroupWise,
    TensorWise
  };

public:
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopXeL1StagedMixedPrecision<Stages>;
  using WorkgroupTileShape = TileShape_;

  static_assert(cute::is_tuple<ElementAOptionalTuple>::value ^ cute::is_tuple<ElementBOptionalTuple>::value, 
    "Either A OR B must be a tuple. It must take the from {ElementOperand, [ElementScale],"
    "[ElementZero]}. Inputs in [] are optional.");

  using ElementA = detail::deduce_mixed_width_dtype_t<0, ElementAOptionalTuple>;
  using ElementB = detail::deduce_mixed_width_dtype_t<0, ElementBOptionalTuple>;

  static constexpr bool IsATransformed = cute::is_tuple<ElementAOptionalTuple>::value;

  using TiledMma = TiledMma_;

  using ElementMMA = typename TiledMma::ValTypeA;
  using ElementQuant = cute::conditional_t<IsATransformed, ElementA, ElementB>;

  using ElementScale = cute::conditional_t<IsATransformed, detail::deduce_mixed_width_dtype_t<1, ElementAOptionalTuple>, detail::deduce_mixed_width_dtype_t<1, ElementBOptionalTuple>>;
  using StrideScale = cute::conditional_t<IsATransformed, detail::deduce_mixed_width_dtype_t<2, ElementAOptionalTuple>, detail::deduce_mixed_width_dtype_t<2, ElementBOptionalTuple>>;

  using ElementZero = cute::conditional_t<IsATransformed, detail::deduce_mixed_width_dtype_t<3, ElementAOptionalTuple>, detail::deduce_mixed_width_dtype_t<3, ElementBOptionalTuple>>;
  using StrideZero = cute::conditional_t<IsATransformed, detail::deduce_mixed_width_dtype_t<4, ElementAOptionalTuple>, detail::deduce_mixed_width_dtype_t<4, ElementBOptionalTuple>>;

  using NonVoidElementScale = cute::conditional_t<cute::is_void_v<ElementScale>, ElementMMA, ElementScale>;
  using NonVoidElementZero = cute::conditional_t<cute::is_void_v<ElementZero>, ElementMMA, ElementZero>;

  using NonVoidStrideScale = cute::remove_pointer_t<cute::conditional_t<cute::is_same_v<StrideScale, void>, cute::Stride<_1, int64_t, int64_t>, StrideScale>>;
  using NonVoidStrideZero = cute::remove_pointer_t<cute::conditional_t<cute::is_same_v<StrideZero, void>, cute::Stride<_1, int64_t, int64_t>, StrideZero>>;
  static constexpr auto zero_elements_packed_along_k = get<0>(NonVoidStrideZero{});

  static constexpr auto quant_mode = is_static_v<NonVoidStrideScale> ? QuantMode::TensorWise : QuantMode::GroupWise;
  static constexpr auto is_groupwise = (quant_mode == QuantMode::GroupWise);
  static constexpr auto is_tensorwise = (quant_mode == QuantMode::TensorWise);

  using StrideA = cute::remove_pointer_t<StrideA_>;
  using StrideB = cute::remove_pointer_t<StrideB_>;

  using ElementAccumulator = typename TiledMma::ValTypeC;

  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;

  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  static_assert(cute::is_same_v<TransformA, cute::identity>, "Transformation for A is not currently supported on Intel PVC");
  static_assert(cute::is_same_v<TransformB, cute::identity>, "Transformation for B is not currently supported on Intel PVC");
  
private:
   
  static constexpr ConversionMode 
  get_conversion_mode() {
    if constexpr (cute::is_void_v<ElementScale>) {
      return ConversionMode::DirectConvert;
    } 
    else if constexpr (cute::is_void_v<ElementZero>) {
      return ConversionMode::ConvertAndScale;
    }
    else {
      return ConversionMode::ConvertAndScaleWithZero;
    }
  }

  static constexpr ConversionMode KernelConversionMode = get_conversion_mode();

  static constexpr bool ModeDirectConvert = (KernelConversionMode == ConversionMode::DirectConvert);
  static constexpr bool ModeScale = (KernelConversionMode == ConversionMode::ConvertAndScale);
  static constexpr bool ModeScaleZero = (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero);

  static constexpr bool ModeHasScales = ModeScale || ModeScaleZero;

public:
  static constexpr int SubgroupSize = DispatchPolicy::SubgroupSize;

  using MmaAtomShape = typename TiledMma::AtomShape_MNK;

  static constexpr int BLK_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_M;
  static constexpr int BLK_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_N;
  static constexpr int BLK_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_K;
  
  static constexpr int ATOM_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_M;
  static constexpr int ATOM_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_N;
  static constexpr int ATOM_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_K;

  static constexpr int SG_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_M;
  static constexpr int SG_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_N;
  static constexpr int SG_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_K;
  using SubgroupTileShape = typename XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SubgroupTileShape;
  
  static constexpr auto SG_QNT_WIDTH = cute::conditional_t<IsATransformed, Int<SG_M>, Int<SG_N>>{};
  using GmemTiledCopyScale = typename scale_zero_copy_traits<NonVoidElementScale, SG_QNT_WIDTH>::type;
  using GmemTiledCopyZero = typename scale_zero_copy_traits<NonVoidElementZero, SG_QNT_WIDTH, NonVoidStrideZero>::type;

  static constexpr auto Num_SGs = ATOM_N * ATOM_M * ATOM_K;
  static constexpr uint32_t MaxThreadsPerBlock = size(TiledMma{});

  using CopyThreadShape = Shape<_1, Int<SubgroupSize>>;
  using CopyThreadShapeRev = decltype(cute::reverse(CopyThreadShape{}));

  using traits_load_scale = Copy_Traits<GmemTiledCopyScale, NonVoidStrideScale>;
  using atom_load_scale = Copy_Atom<traits_load_scale, NonVoidElementScale>;
  using val_layout_load_scale = decltype(make_layout(shape_div(typename traits_load_scale::BlockShape{}, CopyThreadShapeRev{}))); 
  using Copy_Scale = decltype(make_tiled_copy(atom_load_scale{}, Layout<CopyThreadShapeRev>{}, val_layout_load_scale{}));
  using TensorScale = decltype(make_tensor(make_gmem_ptr(static_cast<NonVoidElementScale const*>(nullptr)), make_shape(_1{}, 0, 0), NonVoidStrideScale{}));
  
  using traits_load_zero = Copy_Traits<GmemTiledCopyZero, NonVoidStrideScale>;
  using atom_load_zero = Copy_Atom<traits_load_zero, NonVoidElementZero>;
  using val_layout_load_zero = decltype(make_layout(shape_div(typename traits_load_zero::BlockShape{}, CopyThreadShapeRev{}))); 
  using Copy_Zero = decltype(make_tiled_copy(atom_load_zero{}, Layout<CopyThreadShapeRev>{}, val_layout_load_zero{}));
  using TensorZero = decltype(make_tensor(make_gmem_ptr(static_cast<NonVoidElementZero const*>(nullptr)), make_shape(_1{}, 0, 0), NonVoidStrideZero{}));

  // Typed make_gmem_ptr<T>: a subbyte_iterator for sub-byte T, so mX(_,_,l) steps the batch in bits.
  // Helper to get tensor types
  template<class Element, class Stride>
  using TensorType = decltype(make_tensor(make_gmem_ptr<Element const>(nullptr),
                                        make_layout(make_shape(int{}, int{}, int{}), Stride{})));

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    NonVoidElementScale const* ptr_S = nullptr;
    NonVoidStrideScale dS{};
    NonVoidElementZero const* ptr_Z = nullptr;
    NonVoidStrideZero dZ{};
    int group_size = 1;
  };

  struct Params {
    TensorType<ElementA, StrideA> mA_mkl;
    TensorType<ElementB, StrideB> mB_nkl;
    std::conditional_t<is_groupwise, Copy_Scale, TensorScale> tiled_copy_scale;
    std::conditional_t<is_groupwise, Copy_Zero, TensorZero> tiled_copy_zero;
    int group_size;
  };

  //
  // Methods
  //

  CollectiveMma() = default;

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(ProblemShape const &problem_shape,
                          Arguments const &args, void *workspace) {
    (void)workspace;

    auto [M, N, K, L] = problem_shape;

    auto mA_mkl =
        make_tensor(make_gmem_ptr<ElementA>(args.ptr_A), make_layout(make_shape(M, K, L), args.dA));

    auto mB_nkl =
        make_tensor(make_gmem_ptr<ElementB>(args.ptr_B), make_layout(make_shape(N, K, L), args.dB));

    if constexpr(ModeDirectConvert){
      return Params{mA_mkl, mB_nkl, {}, {}, 0};
    } else if constexpr (ModeScale || ModeScaleZero) {
      auto tiled_copy_scale = [&]() {
        auto [M, N, K, L] = problem_shape;
        if constexpr (is_groupwise) {
          auto scale_k = cute::ceil_div(K, args.group_size);
          auto mScale = make_tensor(make_gmem_ptr(static_cast<NonVoidElementScale const *>(args.ptr_S)),
                                    make_layout(make_shape(IsATransformed ? M : N, scale_k, L), args.dS));
          return Copy_Scale{}.with(mScale);
        } else {
          return make_tensor(
            make_gmem_ptr(static_cast<NonVoidElementScale const *>(args.ptr_S)),
            make_layout(make_shape(_1{}, 1, 1), args.dS));
        }
      }();

      if constexpr (ModeScale) {
        return Params{mA_mkl, mB_nkl, {tiled_copy_scale}, {}, args.group_size};
      } else {
        auto ptr_Z = [&]() {
          if constexpr (sizeof_bits_v<NonVoidElementZero> < 8) {
            return cute::subbyte_iterator<const NonVoidElementZero>(args.ptr_Z);
          } else {
            return make_gmem_ptr(static_cast<NonVoidElementZero const *>(args.ptr_Z));
          }
        }();

        auto tiled_copy_zero = [&](){
          auto [M, N, K, L] = problem_shape;
          if constexpr (is_groupwise) {
            auto scale_k = cute::ceil_div(K, args.group_size);
            auto mZero = make_tensor(ptr_Z,
                                    make_layout(make_shape(zero_elements_packed_along_k * (IsATransformed ? M : N), scale_k / zero_elements_packed_along_k, L),
                                    make_stride(_1{}, zero_elements_packed_along_k * (IsATransformed ? M : N), (IsATransformed ? M : N) * scale_k)));
            return Copy_Zero{}.with(mZero);
          } else {
            return make_tensor(
              make_gmem_ptr(static_cast<NonVoidElementZero const *>(args.ptr_Z)),
              make_layout(make_shape(_1{}, 1, 1), args.dZ));
          }
        }();

        return Params{mA_mkl, mB_nkl, {tiled_copy_scale}, {tiled_copy_zero}, args.group_size};
      }
    }
  }

  template<class ProblemShape>
  static bool
  can_implement(
      ProblemShape problem_shapes,
      Arguments const& args) {
    constexpr int copy_alignment_bits = 128;
    constexpr int batch_alignment_bits = 512;
    auto problem_shape_MNKL = append<4>(problem_shapes, 1);
    auto [M,N,K,L] = problem_shape_MNKL;

    bool implementable = true;

    constexpr int min_aligned_elements_A = copy_alignment_bits / sizeof_bits<ElementA>::value;
    implementable &= cutlass::detail::check_alignment<min_aligned_elements_A>(cute::make_shape(M,K,L), args.dA);
    constexpr int min_aligned_elements_B = copy_alignment_bits / sizeof_bits<ElementB>::value;
    implementable &= cutlass::detail::check_alignment<min_aligned_elements_B>(cute::make_shape(N,K,L), args.dB);

    if (L > 1) {
      constexpr int min_batch_aligned_elements_A = batch_alignment_bits / sizeof_bits<ElementA>::value;
      implementable &= get<2>(args.dA) % min_batch_aligned_elements_A == 0;
      constexpr int min_batch_aligned_elements_B = batch_alignment_bits / sizeof_bits<ElementB>::value;
      implementable &= get<2>(args.dB) % min_batch_aligned_elements_B == 0;
    }

    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Problem Size doesn't meet the minimum alignment requirements for XE 2D copy.\n");
    }

    return implementable;
  }

  // Helper functions to select packing for conversion
  template <class SrcType,
            class DstType,
            int Cosize>
  struct select_packing {
    static constexpr auto value() {
      return Int<cute::gcd(Cosize, 32 / cute::min(sizeof_bits_v<SrcType>, sizeof_bits_v<DstType>))>{};
    }
  };

  template <class EngineIn,
            class EngineOut, 
            class EngineScales, 
            class EngineZeros, 
            class LayoutIn,
            class LayoutOut,
            class LayoutScales,
            class LayoutZeros,
            class... Ts>
  CUTLASS_DEVICE typename std::enable_if_t<sizeof_bits_v<typename EngineIn::value_type> == 4>
  transform_quant(
    Tensor<EngineIn, LayoutIn> const& in,
    Tensor<EngineOut, LayoutOut>& out,
    Tensor<EngineScales, LayoutScales> const& tCrS_input,
    Tensor<EngineZeros, LayoutZeros> const& tCrZ_input
  ) {
    static_assert(is_rmem<EngineIn>::value, "Input tensor for conversion must come from registers");
    static_assert(size_v<LayoutIn> == cosize_v<LayoutIn>);
    static_assert(cute::is_same_v<LayoutOut, LayoutIn>);

    using SrcType = typename EngineIn::value_type;
    using DstType = typename EngineOut::value_type;
    using ZeroType = typename EngineZeros::value_type;
    using ScaleType = typename EngineScales::value_type;

    static constexpr bool is_quantization = cutlass::platform::numeric_limits<SrcType>::is_integer
                                              ^ cutlass::platform::numeric_limits<DstType>::is_integer;

    static constexpr auto DPAS = decltype(size<0>(in))::value;
    static constexpr auto N = decltype(size<1>(in))::value;
    static constexpr auto K = decltype(size<2>(in))::value;

    using format_type = unsigned short;
    static constexpr auto src_bits = sizeof_bits_v<SrcType>;
    static constexpr auto scalar = sizeof_bits_v<format_type> / src_bits;
    static constexpr auto loop_cnt = decltype(size(out))::value / N;
    static_assert((scalar % N) == 0);

    static constexpr auto vec_size = scalar;
    static constexpr auto splits = loop_cnt / vec_size;
    static_assert(vec_size <= scalar);

    static_assert(!cute::is_same_v<SrcType, DstType>);

    auto s_tensor = make_tensor((format_type*)(raw_pointer_cast(in.data())), Shape<Int<loop_cnt / scalar>, Int<N>>{});
    auto d_tensor = make_tensor(out.data(), Shape<Int<vec_size>, Int<splits>, Int<N>>{});

    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < N; n++) {
      const auto scale = tCrS_input(n);
      const auto zero = [&]() {
        if constexpr (sizeof_bits_v<ZeroType> >= 8) {
          return tCrZ_input(n);
        } else {
          return (int8_t)(tCrZ_input(n).get());
        }
      }();

      auto& src = *(cute::intel::vector_t<format_type, loop_cnt / scalar>*)(s_tensor(_, n).data());

      CUTLASS_PRAGMA_UNROLL
      for (int s = 0; s < splits; s++) {
        auto idx =  vec_size * s / scalar;
        auto format_data = src[idx];

        using vector_type = typename general_same_bits<DstType>::type;

        auto& dst = *(cute::intel::vector_t<vector_type, vec_size>*)(d_tensor(_, s, n).data());

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < vec_size; i++) {
          auto data = [&]() {
            if constexpr (cutlass::platform::numeric_limits<SrcType>::is_signed) {
              return static_cast<SrcType>((format_data >> (src_bits * i)) & 0xf);
            } else {
              return (format_data >> (src_bits * i)) & 0xf;
            }
          }();

          if constexpr (ModeHasScales && is_quantization) {
            if constexpr (IsATransformed) {
              static_assert(dependent_false<LayoutIn> && "ATransform not support now");
            } else {
              if constexpr (ModeScale) {
                dst[i] = cutlass::platform::bit_cast<vector_type>(static_cast<DstType>(data * scale));
              } else if constexpr (ModeScaleZero) {
                dst[i] = cutlass::platform::bit_cast<vector_type>(static_cast<DstType>((static_cast<decltype(zero)>(data) - zero) * scale));
              }
            }
          } else {
            dst[i] = cutlass::platform::bit_cast<vector_type>(static_cast<DstType>(data));
          }
        }
      }
    }
  }

  template <class EngineIn,
            class EngineOut, 
            class EngineScales, 
            class EngineZeros, 
            class LayoutIn,
            class LayoutOut,
            class LayoutScales,
            class LayoutZeros,
            class... Ts>
  CUTLASS_DEVICE typename std::enable_if_t<sizeof_bits_v<typename EngineIn::value_type> >= 8>
  transform_quant(
    Tensor<EngineIn, LayoutIn> const& in,
    Tensor<EngineOut, LayoutOut>& out,
    Tensor<EngineScales, LayoutScales> const& tCrS_input,
    Tensor<EngineZeros, LayoutZeros> const& tCrZ_input
  ) {

    static_assert(is_rmem<EngineIn>::value, "Input tensor for A conversion must come from registers");
    static_assert(size_v<LayoutIn> == cosize_v<LayoutIn>);
    static_assert(cute::is_same_v<LayoutOut, LayoutIn>);

    using SrcType = typename EngineIn::value_type;
    using DstType = typename EngineOut::value_type;
    using ZeroType = typename EngineZeros::value_type;
    using ScaleType = typename EngineScales::value_type;

    static_assert(!cute::is_same_v<SrcType, DstType>);

    if constexpr (cute::is_any_of_v<ElementA,bfloat16_t,half_t,float_e4m3_t,float_e5m2_t>
                  && cute::is_any_of_v<ElementB,bfloat16_t,half_t,float_e4m3_t,float_e5m2_t>) {
      convert_FP8_to_FP16<ElementQuant>(make_tensor(reinterpret_cast<const uint8_t*>(in.data()), in.layout()), out);
    } else if constexpr (!ModeHasScales) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < decltype(size(in))::value; ++i) {
        out[i] = static_cast<DstType>(in[i]);
      }
    } else if constexpr (IsATransformed) {
      static constexpr auto M = decltype(size<1>(in))::value;
      static constexpr auto K = decltype(size(in))::value / 8 / M;

      static constexpr auto is_dst_int = cutlass::platform::numeric_limits<DstType>::is_integer;

      if constexpr (!is_dst_int) {
        auto const& src = in(_, _, _);
        auto const& dst = out(_, _, _);
        auto pSrc = const_cast<SrcType*>(raw_pointer_cast(src.data()));
        auto pDst = const_cast<DstType*>(raw_pointer_cast(dst.data()));
        constexpr int num_elements = decltype(size(src))::value;

        constexpr int pack = decltype(select_packing<SrcType, DstType, num_elements>::value())::value;
        using Converter = cutlass::NumericArrayConverter<DstType, SrcType, pack, cutlass::FloatRoundStyle::round_to_nearest>;
        using SrcArray = cutlass::Array<SrcType, pack>;
        using DstArray = cutlass::Array<DstType, pack>;
        constexpr int iters = num_elements / pack;

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < iters; ++i) {
          SrcArray const* pSrcArr = reinterpret_cast<SrcArray const*>(pSrc) + i;
          DstArray* pDstArr = reinterpret_cast<DstArray*>(pDst) + i;
          *pDstArr = Converter::convert(*pSrcArr);
        }
      }

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 16 ; ++i) {
        CUTLASS_PRAGMA_UNROLL
        for (int m = 0; m < M / 2; ++m) {
          const auto scale = shfl_sync(0xFFFFFFFF, tCrS_input(m), i);
          const auto zero = [&]() {
            if constexpr (sizeof_bits_v<ZeroType> >= 8) {
              return shfl_sync(0xFFFFFFFF, tCrZ_input(m), i);
            } else {
              return shfl_sync(0xFFFFFFFF, tCrZ_input(m).get(), i);
            }
          }();

          if constexpr (is_dst_int) {
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < K; k++) {
              out[2 * (m * 16 + i) + k] = in[2 * (m * 16 + i) + k] / scale;
              if constexpr (ModeScaleZero) {
                out[2 * (m * 16 + i) + k] += zero;
              }
            }
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < K; k++) {
              if constexpr (ModeScaleZero) {
                out(_, _, k)[m * 16 + i] -= zero;
              }
              out(_, _, k)[m * 16 + i] *= scale;
            }
          }
        }
      }
    } else {
      static constexpr auto N = decltype(size<1>(in))::value;

      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < N; ++n) {
        auto [zero, scale] = (is_groupwise) ? cute::make_tuple(tCrZ_input(n), tCrS_input(n)) :  cute::make_tuple(tCrZ_input(0), tCrS_input(0));

        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < decltype(size(in))::value / N; ++i) {
          ZeroType minus_zp =  static_cast<ZeroType>(in(_, n, _)[i]);
          if constexpr (ModeScaleZero) {
            minus_zp -= zero;
          }
          out(_, n, _)[i] = static_cast<DstType>(minus_zp) * scale;
        }
      }
    }
  }

  /// Perform a subgroup-scoped matrix multiply-accumulate
  template <class FrgTensorD,
    class TensorA,
    class TensorB,
    class FrgTensorC,
    class KTileIterator,
    class BlkCoord
  >
  CUTLASS_DEVICE void
  operator() (
      FrgTensorD &accum,
      TensorA gA,
      TensorB gB,
      FrgTensorC const &src_accum,
      KTileIterator k_tile_iter, int k_tile_count,
      BlkCoord const &blk_coord,
      int const &K_start,
      int thread_idx,
      Params const& mainloop) 
  {
    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");

    // Construct 2D block copies from tensor metadata
    auto batch_idx = get<3>(blk_coord);
    auto copy_a = get_block_2d_copy_A<GmemTiledCopyA>(TiledMma{}, mainloop.mA_mkl(_,_,batch_idx));
    auto copy_b = get_block_2d_copy_B<GmemTiledCopyB>(TiledMma{}, mainloop.mB_nkl(_,_,batch_idx));

    auto thr_copy_a = copy_a.get_slice(thread_idx);
    auto thr_copy_b = copy_b.get_slice(thread_idx);

    // Instantiate the MMA object and get thread slice
    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_slice(thread_idx);

    /* Register fragments for MMA */
    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_,_,0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gB(_,_,0));

    /* Register fragments for copies */
    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_,_,0));
    auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_,_,0));

    /* Partition global tensor (proxies) for copies */
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tBgB = thr_copy_b.partition_S(gB);

    /* Create prefetch TiledCopy instances */
    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_b = make_block_2d_prefetch(copy_b);

    auto thr_prefetch_A = prefetch_a.get_slice(thread_idx);
    auto thr_prefetch_B = prefetch_b.get_slice(thread_idx);

    /* Partition global tensor (proxies) for prefetch */
    auto pAgA = thr_prefetch_A.partition_S(gA);
    auto pBgB = thr_prefetch_B.partition_S(gB);

    // Scale/zero fragment setup
    static constexpr int scale_traits_size = is_tensorwise ? 1
                                              : decltype(size(typename GmemTiledCopyScale::BlockShape{}))::value / SubgroupSize;
    static constexpr int scale_traits_num = is_tensorwise ? 1
                                              : SG_QNT_WIDTH / size<1>(typename GmemTiledCopyScale::BlockShape{});
    Tensor fragment_scale = [&](){
      if constexpr(is_groupwise) {
        static constexpr int scale_traits_size = decltype(size(typename GmemTiledCopyScale::BlockShape{}))::value / SubgroupSize;
        static constexpr int scale_traits_num = SG_QNT_WIDTH / size<1>(typename GmemTiledCopyScale::BlockShape{});
        using FragScaleLayout = std::conditional_t<IsATransformed,
                                                  Layout<Shape<Int<scale_traits_size>, Int<scale_traits_num>, _1>>,
                                                      Layout<Shape<Int<scale_traits_size>, Int<scale_traits_num>, _1>>>;
        return make_tensor<NonVoidElementScale>(FragScaleLayout{});
      } else {
        return make_tensor<NonVoidElementScale>(make_layout(Shape<_1>{}));
      }
    }();

    static constexpr int zero_traits_size = is_tensorwise ? 1
                                             : decltype(size(typename GmemTiledCopyZero::BlockShape{}))::value / SubgroupSize;
    static constexpr int zero_traits_num = is_tensorwise ? 1
                                            : SG_QNT_WIDTH * zero_elements_packed_along_k / size<1>(typename GmemTiledCopyZero::BlockShape{});
    Tensor fragment_zero = [&](){
      if constexpr(is_groupwise) {
        using FragZeroLayout = std::conditional_t<IsATransformed,
                                              Layout<Shape<Int<zero_traits_size>, Int<zero_traits_num>, _1>>,
                                                  Layout<Shape<Int<zero_traits_size>, Int<zero_traits_num>, _1>>>;
        return make_tensor<NonVoidElementZero> (FragZeroLayout{});
      } else {
        return make_tensor<NonVoidElementZero>(make_layout(Shape<_1>{}));
      }
    }();

    Tensor copy_tCrS = [&](){
      if constexpr(is_groupwise) {
        auto thr_copy_scale = mainloop.tiled_copy_scale.get_slice(thread_idx);
        return thr_copy_scale.retile_D(fragment_scale);
      } else {
        return make_tensor(static_cast<decltype(fragment_scale)&&>(fragment_scale).data(), fragment_scale.layout());
      }
    }();

    Tensor copy_tCrZ = [&](){
      if constexpr(is_groupwise) {
        auto thr_copy_zero = mainloop.tiled_copy_zero.get_slice(thread_idx);
        return thr_copy_zero.retile_D(fragment_zero);
      } else {
        return make_tensor(static_cast<decltype(fragment_zero)&&>(fragment_zero).data(), fragment_zero.layout());
      }
    }();

    // Quant fragments: same layout as copy fragments, but with the quant element type
    Tensor quant_frag_A = make_tensor<ElementA>(tArA.layout());
    Tensor quant_frag_B = make_tensor<ElementB>(tBrB.layout());

    // MMA fragments with MMA element type, using copy-domain layout
    // (reorder will shuffle from copy-domain to MMA-domain later)
    Tensor mma_A = make_tensor<ElementMMA>(tArA.layout());
    Tensor mma_B = make_tensor<ElementMMA>(tBrB.layout());

    //
    // Mainloop
    //
    auto [m_idx, n_idx, k_idx, l_idx] = blk_coord;
    const int m_coord = m_idx * BLK_M + (get_sub_group_id() / ATOM_N) * SG_M;
    const int n_coord = n_idx * BLK_N + (get_sub_group_id() % ATOM_N) * SG_N;
    const int l_coord = l_idx;

    auto copy_iter_s = [&](){
      if constexpr(IsATransformed){
        return make_tensor(make_inttuple_iter(make_coord(m_coord, 0, l_coord)),
                          make_layout(make_shape(Int<scale_traits_size>{}, Int<scale_traits_num>{}, _1{}, k_tile_count),
                                      make_stride(E<0>{} * _16{}, E<0>{} * size<1>(typename GmemTiledCopyScale::BlockShape{}), _0{}, E<1>{} * _1{})));
      }else{
        return make_tensor(make_inttuple_iter(make_coord(n_coord, 0, l_coord)),
                          make_layout(make_shape(Int<scale_traits_size>{}, Int<scale_traits_num>{}, _1{}, k_tile_count),
                                      make_stride(E<0>{} * _16{}, E<0>{} * size<1>(typename GmemTiledCopyScale::BlockShape{}), _0{}, E<1>{} * _1{})));
      }
    }();

    auto copy_iter_z = [&](){
      if constexpr(IsATransformed){
        return make_tensor(make_inttuple_iter(make_coord(m_coord * zero_elements_packed_along_k, 0, l_coord)),
                          make_layout(make_shape(Int<zero_traits_size>{}, Int<zero_traits_num>{}, _1{}, k_tile_count),
                                      make_stride(E<0>{} * _16{}, E<0>{} * size<1>(typename GmemTiledCopyZero::BlockShape{}), _0{}, E<1>{} * _1{})));
      }else{
        return make_tensor(make_inttuple_iter(make_coord(n_coord * zero_elements_packed_along_k, 0, l_coord)),
                          make_layout(make_shape(Int<zero_traits_size>{}, Int<zero_traits_num>{}, _1{}, k_tile_count),
                                      make_stride(E<0>{} * _16{}, E<0>{} * size<1>(typename GmemTiledCopyZero::BlockShape{}), _0{}, E<1>{} * _1{})));
      }
    }();

  #define LOG_GROUP 0
  #define LOG_THREAD 0
  #define CUTLASS_ENABLE_DEBUG_PRINTS 0
  #if CUTLASS_ENABLE_DEBUG_PRINTS
  #define PRINT(x) print(#x ": "); print(x); print("\n");
    if (cutlass::thread(LOG_THREAD, LOG_GROUP)) {
        print("======================= A: \n");
        print("  gA   : "); print(gA);   print("\n");
        print("  tAgA : "); print(tAgA); print("\n");
        print("  tCrA : "); print(tCrA); print("\n");
        print("  tArA : "); print(tArA); print("\n");
        print("  mma_A : "); print(mma_A); print("\n");

        print("=====================  B :\n");
        print("  gB : ");   print(gB);   print("\n");
        print("  tBgB : "); print(tBgB); print("\n");
        print("  tCrB : "); print(tCrB); print("\n");
        print("  tBrB : "); print(tBrB); print("\n");
        print("  mma_B : "); print(mma_B); print("\n");

        print("=====================  Config: \n");
        print("  threads per workgroup : "); print(MaxThreadsPerBlock);  print("\n");
        print("  SubgroupTileShape     : "); print(SubgroupTileShape{}); print("\n");

        print("  copy_a :    "); print(copy_a); print("\n");
        print("  copy_b :    "); print(copy_b); print("\n");
        print("  pAgA :    "); print(pAgA); print("\n");
        print("  pBgB :    "); print(pBgB); print("\n");
      }
  #undef PRINT
  #endif

    if constexpr(is_tensorwise) {
      if constexpr(ModeHasScales) copy(mainloop.tiled_copy_scale(_, 0, l_coord), copy_tCrS);
      if constexpr(ModeScaleZero) copy(mainloop.tiled_copy_zero(_, 0, l_coord), copy_tCrZ);
    }

    const int k_start_idx = crd2idx((*k_tile_iter), make_shape(K_start));
    int prefetch_k = k_start_idx;

    static constexpr auto prefetch_enabled = (DispatchPolicy::Stages > 0);

    if constexpr (prefetch_enabled) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < DispatchPolicy::Stages; i++, prefetch_k++) {
        prefetch(prefetch_a, pAgA(_,_,_,prefetch_k));
        prefetch(prefetch_b, pBgB(_,_,_,prefetch_k));
      }
    }

    for (int k_tile = k_start_idx; k_tile < k_tile_count + k_start_idx; k_tile++) {
      constexpr SPIRVScope barrier_scope = ScopeWorkgroup;

      if constexpr (prefetch_enabled) {
        barrier_arrive(barrier_scope);
      }

      // Copy gmem to rmem
      if constexpr (cute::is_same_v<ElementA, ElementMMA>) {
        copy(copy_a, tAgA(_,_,_,k_tile), tArA);
      } else {
        copy(copy_a, tAgA(_,_,_,k_tile), quant_frag_A);
      }

      if constexpr (cute::is_same_v<ElementB, ElementMMA>) {
        copy(copy_b, tBgB(_,_,_,k_tile), tBrB);
      } else {
        copy(copy_b, tBgB(_,_,_,k_tile), quant_frag_B);
      }

      const int k_reload_factor = mainloop.group_size / BLK_K;

      if constexpr (is_groupwise) {
        if constexpr(ModeHasScales) {
          copy(mainloop.tiled_copy_scale, copy_iter_s(_, _, _, k_tile / k_reload_factor), copy_tCrS);
        }
        if constexpr(ModeScaleZero) {
          copy(mainloop.tiled_copy_zero, copy_iter_z(_, _, _, k_tile / k_reload_factor / zero_elements_packed_along_k), copy_tCrZ);
        }
      }

      if constexpr (prefetch_enabled) {
        prefetch(prefetch_a, pAgA(_,_,_,prefetch_k));
        prefetch(prefetch_b, pBgB(_,_,_,prefetch_k));
        prefetch_k++;
      }

      auto quant_zero = [&]() -> decltype(auto) {
        if constexpr (ModeScaleZero && sizeof_bits_v<NonVoidElementZero> < 8) {
          return fragment_zero((k_tile / k_reload_factor) % zero_traits_size, _, 0);
        } else {
          return fragment_zero;
        }
      }();

      if constexpr (!cute::is_same_v<ElementA, ElementMMA>) {
        transform_quant(quant_frag_A, mma_A, fragment_scale, quant_zero);
        // Wrap mma_A as SubgroupTensor with copy-domain TV layout, then reorder to MMA layout
        auto sg_mma_A = make_subgroup_tensor(mma_A, tArA.tv_layout());
        reorder(sg_mma_A, tCrA);
      } else {
        // Reorder from copy layout to MMA layout
        reorder(tArA, tCrA);
      }

      if constexpr (!cute::is_same_v<ElementB, ElementMMA>) {
        transform_quant(quant_frag_B, mma_B, fragment_scale, quant_zero);
        // Wrap mma_B as SubgroupTensor with copy-domain TV layout, then reorder to MMA layout
        auto sg_mma_B = make_subgroup_tensor(mma_B, tBrB.tv_layout());
        reorder(sg_mma_B, tCrB);
      } else {
        // Reorder from copy layout to MMA layout
        reorder(tBrB, tCrB);
      }

      cute::gemm(tiled_mma, tCrA, tCrB, accum);

      if constexpr (prefetch_enabled) {
        barrier_wait(barrier_scope);
      }
    }
  }
};


} // namespace cutlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
