/***************************************************************************************************
 * Copyright (c) 2026 Intel Corporation. All rights reserved.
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

#include <type_traits>

#include "cutlass/gemm/dispatch_policy.hpp"
#include "flash_attention_v2/utils/mha_varlen.hpp"
#include "flash_attention_v2/kernel/mha_fwd_kernel.hpp"
#include "flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp"

namespace cutlass {
namespace flash_attention {

template <typename ElementQ, typename ElementK, typename ElementV, typename ElementO,
          typename LayoutQ_, typename LayoutK_, typename LayoutV_, typename LayoutO_,
          typename ElementScale,
          typename TileShapeQK, typename TileShapePV, typename TileShapeOutput, 
          typename SubgroupLayoutQK, typename SubgroupLayoutPV_,
          bool Causal_, bool VarLen_, bool Persistent_,
          bool BlockScale, int PipelineStages,
          bool GqaFusion = false,
          // < 0 keeps the tile's default GQA KV prefetch policy; 0 enables it, > 0 disables it.
          int DisableGqaKVPrefetch = -1,
          typename GmemTiledCopyQ = void, 
          typename GmemTiledCopyK = void, 
          typename GmemTiledCopyV = void, 
          typename GmemTiledCopyO = void,
          typename MMAOperation_ = void,
          typename StrideQ = Stride<int, _1, int, int>, 
          typename StrideK = Stride<int, _1, int, int>,
          typename StrideV = Stride<_1, int, int, int>, 
          typename StrideO = Stride<int, _1, int, int>, 
          typename StrideScaleQ = Stride<_1, int, int, int>, 
          typename StrideScaleK = Stride<_1, int, int, int>, 
          typename StrideScaleV = Stride<_1, int, int, int>>          
struct FMHAConfig {
  using LayoutQ = LayoutQ_;
  using LayoutK = LayoutK_;
  using LayoutV = LayoutV_;
  using LayoutO = LayoutO_;
  
  static constexpr bool Causal = Causal_;
  static constexpr bool VarLen = VarLen_;
  static constexpr bool Persistent = Persistent_;
  
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();

  template <typename T>
  static constexpr bool is_f8_v = cute::is_any_of_v<T, cute::float_e5m2_t, cute::float_e4m3_t>;
  template <typename T>
  static constexpr bool is_f16_v = cute::is_any_of_v<T, cute::half_t, cute::bfloat16_t>;
  static constexpr bool F8kvF16mma = is_f16_v<ElementQ> && is_f8_v<ElementK> && cute::is_same_v<ElementScale, float> && !BlockScale;
  // TODO: enable per-tensor scale in fp8 case
  static constexpr bool PerTensorScale = false;

#if !((SYCL_INTEL_TARGET == 35))
  using DefaultMMA = typename cute::conditional_t<
      cute::is_same_v<ElementQ, cutlass::float_e5m2_t> || cute::is_same_v<ElementQ, cutlass::float_e4m3_t>,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, half_t>,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>
  >;
  using MMAOperationPV = DefaultMMA;
#else
  using DefaultDpasOp = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using DefaultBdpasOp = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>;
  using DefaultMMA = cute::conditional_t<BlockScale, DefaultBdpasOp, DefaultDpasOp>;
  using MMAOperationPV = typename cute::conditional_t<
      cute::is_same_v<ElementV, cutlass::float_e5m2_t> || cute::is_same_v<ElementV, cutlass::float_e4m3_t>,
      DefaultMMA,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementV>
  >;
#endif

  using MMAOperation = cute::conditional_t<is_void_v<MMAOperation_>,
                                           DefaultMMA,
                                           MMAOperation_>;

  using SubgroupLayoutPV = cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                                               decltype(cutlass::mha::collective::get_sg_layout_pv(SubgroupLayoutQK{})),
                                               SubgroupLayoutPV_>;

  using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
  static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
      "Output tile and P*V tile have different sizes in Q dimension");    
  static constexpr int HeadDim = decltype(get<1>(TileShapeOutput{}))::value;
    static_assert(HeadDim % decltype(get<1>(TileShapePV{}))::value == 0,
      "Output head dimension must be divisible by the P*V N tile");
  static constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});
  static_assert(!Persistent || DisableGqaKVPrefetch < 0,
      "The persistent tile scheduler has no GQA KV prefetch to set");

  template <typename ElementType, typename Stride>
  static constexpr auto make_dummy_tensor(ElementType val, Stride stride) {
    // recast_ptr yields a subbyte_iterator for sub-byte element types so the
    // resulting tensor type matches the kernel's sub-byte correct addressing.
    return make_tensor(make_gmem_ptr(recast_ptr<ElementType>(&val)),
                        make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
  };

  using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
  using TensorPartialO = decltype(make_dummy_tensor(float{}, StrideO{}));
  using TensorLSE = decltype(make_dummy_tensor(float{}, StrideO{}));
  using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
  using TensorScaleK = decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
  using TensorScaleV = decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));

  using ProblemShapeType = cutlass::mha::kernel::FMHAProblemShape<VarLen>;


  // Mainloop
  using MainloopDispatchPolicy = cutlass::mha::XeDefault<PipelineStages>;
  using CollectiveMainloop = cutlass::mha::collective::FMHAFwdMainloop<
    MainloopDispatchPolicy, Causal, BlockScale, F8kvF16mma, PerTensorScale,
    true, TiledMMAQK, TiledMMAPV, VTiles,
    TensorQ, TensorK, TensorV,
    TensorScaleQ, TensorScaleK, TensorScaleV,
    GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV
  >;

  using CollectiveEpilogue = cutlass::mha::collective::FMHAFwdEpilogue<
    CollectiveMainloop,
    TileShapeOutput,
    TensorO,
    GmemTiledCopyO
  >;
  using CollectiveEpilogueSplit = cutlass::mha::collective::FMHAFwdEpilogue<
    CollectiveMainloop,
    TileShapeOutput,
    TensorPartialO,
    void,
    TensorLSE
  >;

  // GqaFusion transparently forwards to the tile scheduler.  When false the type
  // XeFHMAIndividualTileScheduler<false, false, Causal, false> is identical to the
  // previous XeFHMAIndividualTileScheduler<false, false, Causal>, so all existing
  // benchmark kernels are byte-identical.  When true it enables GQA fusion (NoGQA=true,
  // GqaFusion=true), matching the example's decode path (batch>1 case: BO=false,HGO=true).
  using Scheduler = cute::conditional_t<Persistent,
      cutlass::mha::kernel::XeFHMAIndividualPersistentTileScheduler,
      cutlass::mha::kernel::XeFHMAIndividualTileScheduler<
          false, GqaFusion, Causal, GqaFusion, /*DisablePrefetchV=*/false,
          DisableGqaKVPrefetch < 0
              ? cutlass::mha::kernel::fmha_gqa_disable_kv_prefetch<TileShapeQK>()
              : DisableGqaKVPrefetch != 0>
  >;
  using FMHAKernel = cute::conditional_t<Persistent,
      cutlass::mha::kernel::XeFMHAFwdDynamicSplitKernel<
        ProblemShapeType, CollectiveMainloop, CollectiveEpilogue,
        CollectiveEpilogueSplit, Scheduler>,
      cutlass::mha::kernel::XeFMHAFwdKernel<
        ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler>
  >;
  using ReductionKernel = cute::conditional_t<Persistent,
      cutlass::mha::reduction::kernel::ReduceDynamicSplitK<FMHAKernel>, void>;
};

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

enum class FMHAMode { Decode, Prefill };

template <FMHAMode Mode, int HeadDim, bool Persistent>
struct ShapeConfig;

// Prefill configs
template <bool Persistent>
struct ShapeConfig<FMHAMode::Prefill, 16, Persistent> {
  using ShapeQK = Shape<_16, _16, _32>;
  using ShapePV = Shape<_16, _32, _16>;
  using ShapeOutput = Shape<_16, _16>;
  using SubgroupLayout = Layout<Shape<_1, _1, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Prefill, 64, Persistent> {
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOutput = Shape<_128, _64>;
  using SubgroupLayout = Layout<Shape<_8, _1, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Prefill, 96, Persistent> {
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOutput = Shape<_128, _96>;
  using SubgroupLayout = Layout<Shape<_8, _1, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Prefill, 128, Persistent> {
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOutput = Shape<_128, _128>;
  using SubgroupLayout = Layout<Shape<_16, _1, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Prefill, 192, Persistent> {
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOutput = Shape<_256, _192>;
  using SubgroupLayout = Layout<Shape<_16, _1, _1>>;
};

// Decode configs
template <bool Persistent>
struct ShapeConfig<FMHAMode::Decode, 16, Persistent> {
  using ShapeQK = Shape<_1, _16, _16>;
  using ShapePV = Shape<_1, _16, _16>;
  using ShapeOutput = Shape<_1, _16>;
  using SubgroupLayout = Layout<Shape<_1, _2, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Decode, 64, Persistent> {
  using num_sg = cute::conditional_t<Persistent, _16, _8>;
  using kv_tile_size = cute::conditional_t<Persistent, _256, _512>;
  using ShapeQK = Shape<_1, kv_tile_size, _64>;
  using ShapePV = Shape<_1, _32, kv_tile_size>;
  using ShapeOutput = Shape<_1, _64>;
  using SubgroupLayout = Layout<Shape<_1, num_sg, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Decode, 96, Persistent> {
  using num_sg = cute::conditional_t<Persistent, _16, _8>;
  using kv_tile_size = cute::conditional_t<Persistent, _256, _512>;
  using ShapeQK = Shape<_1, kv_tile_size, _32>;
  using ShapePV = Shape<_1, _32, kv_tile_size>;
  using ShapeOutput = Shape<_1, _96>;
  using SubgroupLayout = Layout<Shape<_1, num_sg, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Decode, 128, Persistent> {
  using num_sg = cute::conditional_t<Persistent, _16, _8>;
  using kv_tile_size = cute::conditional_t<Persistent, _256, _512>;
  using ShapeQK = Shape<_1, kv_tile_size, _64>;
  using ShapePV = Shape<_1, _32, kv_tile_size>;
  using ShapeOutput = Shape<_1, _128>;
  using SubgroupLayout = Layout<Shape<_1, num_sg, _1>>;
};

template <bool Persistent>
struct ShapeConfig<FMHAMode::Decode, 192, Persistent> {
  using num_sg = cute::conditional_t<Persistent, _16, _8>;
  using kv_tile_size = cute::conditional_t<Persistent, _256, _512>;
  using ShapeQK = Shape<_1, kv_tile_size, _64>;
  using ShapePV = Shape<_1, _32, kv_tile_size>;
  using ShapeOutput = Shape<_1, _192>;
  using SubgroupLayout = Layout<Shape<_1, num_sg, _1>>;
};

// Mode-dependent pipeline stages
template <FMHAMode Mode>
struct PipelineStagesConfig;
template <>
struct PipelineStagesConfig<FMHAMode::Decode> { static constexpr int value = 1; };
template <>
struct PipelineStagesConfig<FMHAMode::Prefill> { static constexpr int value = 2; };

// FMHAConfigGen using ShapeConfig lookup table
template<FMHAMode Mode,
         class ElementQ, class ElementK, class ElementV, class ElementO,
         class LayoutQ, class LayoutK, class LayoutV, class LayoutO,
         class ElementScale, bool Causal, bool VarLen, bool Persistent, bool BlockScale, int HeadDim>
struct FMHAConfigGen{
  using TileShapeConfig = ShapeConfig<Mode, HeadDim, Persistent>;
  using type = cutlass::flash_attention::FMHAConfig<
    ElementQ, ElementK, ElementV, ElementO, LayoutQ, LayoutK, LayoutV, LayoutO, ElementScale,
    typename TileShapeConfig::ShapeQK, typename TileShapeConfig::ShapePV, typename TileShapeConfig::ShapeOutput,
    typename TileShapeConfig::SubgroupLayout, void,
    Causal, VarLen, Persistent, BlockScale, PipelineStagesConfig<Mode>::value>;
};

// FMHAConfigGen with explicit tile and subgroup specification
template<FMHAMode Mode,
         class ElementQ, class ElementK, class ElementV, class ElementO,
         class LayoutQ, class LayoutK, class LayoutV, class LayoutO,
         class ElementScale, bool Causal, bool VarLen, bool Persistent, bool BlockScale,
         int WgTileQ, int QKTileN, int PVTileN,
         int SgTileQ, int SgTileK,
         int QKTileK, int HeadDim, bool GqaFusion = false, int DisableGqaKVPrefetch = -1,
         int PipelineStages = PipelineStagesConfig<Mode>::value>
struct FMHAConfigGenWithTileShape{
  static constexpr int PVTileK = QKTileN;
  using ShapeQK = Shape<Int<WgTileQ>, Int<QKTileN>, Int<QKTileK>>;
  using ShapePV = Shape<Int<WgTileQ>, Int<PVTileN>, Int<PVTileK>>;
  using ShapeOutput = Shape<Int<WgTileQ>, Int<HeadDim>>;

  // Derive subgroup counts from tile ratios for QK matmul
  static_assert(WgTileQ % SgTileQ == 0, "WgTileQ must be divisible by SgTileQ");
  static_assert(QKTileN % SgTileK == 0, "QKTileN must be divisible by SgTileK");

  // SubgroupLayoutQK: (num_sg_q, num_sg_k, 1)
  // Head dimension is never split across subgroups (always _1)
  using SubgroupLayoutQK = Layout<Shape<
    Int<WgTileQ / SgTileQ>,
    Int<QKTileN / SgTileK>,
    _1
  >>;

  // SubgroupLayoutPV is intentionally NOT specified here.  FMHAConfig will
  // derive it via `cutlass::mha::collective::get_sg_layout_pv(SubgroupLayoutQK{})`
  // when the template arg is `void`.  Passing an explicit
  // `Layout<Shape<num_sg_p, _1, num_sg_k>>` here would have identical *shape* but
  // a different stride on the size-1 middle axis (compact default `_N` vs the
  // `_0` produced by `get_sg_layout_pv`).  That difference yields a different
  // `TiledMMAPV` type, hence a different compiled kernel from the example
  // runner -- which is observable as a measurable perf delta on CRI even
  // though the math is equivalent.  Keep this `void` to ensure the bench and
  // the example dispatch the byte-identical kernel.

  using type = cutlass::flash_attention::FMHAConfig<
    ElementQ, ElementK, ElementV, ElementO, LayoutQ, LayoutK, LayoutV, LayoutO, ElementScale,
    ShapeQK, ShapePV, ShapeOutput,
    SubgroupLayoutQK, void,
    Causal, VarLen, Persistent, BlockScale, PipelineStages, GqaFusion,
    DisableGqaKVPrefetch>;
};

} // namespace flash_attention
} // namespace cutlass
