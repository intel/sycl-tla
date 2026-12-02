/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The Xe MoE greedy mainloop, for every dtype: a cutlass::gemm::collective::CollectiveMma
           specialization on the MainloopXeMoeGreedy dispatch policy (cutlass/gemm/dispatch_policy.hpp).
           Builds the expert's A, B and scale operands (make_operands) and runs one tile's K loop
           (operator()): loads A (here), B (XeMoeBOperand) and the scales (make_xe_moe_dtype_mma)
           per K-tile, runs the DPAS, and stores D (xe_moe_store_epilogue.hpp).
*/
#pragma once

#include <type_traits>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/trace.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_mma_decl.hpp"
#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"
#include "cutlass/gemm/collective/xe_moe_mma.hpp"
#include "cutlass/epilogue/collective/xe_moe_store_epilogue.hpp"

namespace cutlass::gemm::collective {

using namespace cute;
using cutlass::epilogue::collective::XeMoeNoDefer;
using cutlass::epilogue::collective::xe_moe_last_ktile_bf16_inplace;
using cutlass::epilogue::collective::xe_moe_make_accumulator;
using cutlass::epilogue::collective::xe_moe_same_order;
using cutlass::epilogue::collective::xe_moe_scale_accumulator;
using cutlass::epilogue::collective::xe_moe_spin;
using cutlass::epilogue::collective::xe_moe_store_tile;

// A TiledMMA wrapped in XeMoeNoKloopBarrier runs the K loop without the per-K-tile
// workgroup barrier; plain TiledMMAs keep it.
template <class TiledMMA>
struct XeMoeNoKloopBarrier : TiledMMA {};
template <class T>
inline constexpr bool kXeMoeNoKloopBarrier = false;
template <class T>
inline constexpr bool kXeMoeNoKloopBarrier<XeMoeNoKloopBarrier<T>> = true;

// ---------------------------------------------------------------------------
// Operand A. When the 2D load already leaves A in the MMA order, or in an order that only
// permutes values inside each work-item, the MMA reads the load registers directly and the
// reorder is skipped. The deferred tile's K-tile-0 peel needs this: otherwise IGC
// materialises the peeled tile's A reorder byte by byte.

// Work-item value map of a same-type subgroup reorder LoadFrag -> MmaFrag: MMA value -> load value.
template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr auto xe_moe_value_map() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
      project_strides(cute::declval<LoadFrag>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
      project_strides(cute::declval<MmaFrag>().tv_layout())));
  using SG = intel::_SGSize;
  constexpr int kValues = decltype(size(SL{}))::value / SG::value;
  using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));   // dst idx -> src idx
  return cute::layout<1>(composition(composition(Layout<Shape<SG, Int<kValues>>, Stride<_0, _1>>{}, RL{}),
                               Layout<Shape<_1, Int<kValues>>, Stride<_0, SG>>{}));
}

template <int SG, class Strides, int... I>
CUTE_HOST_DEVICE constexpr bool xe_moe_lane_multiples(Strides, cute::int_sequence<I...>) {
  return ((int(get<I>(Strides{})) % SG == 0) && ...);
}

// True when the reorder only permutes values within each work-item (same type and size).
template <class LoadFrag, class MmaFrag>
CUTE_HOST_DEVICE constexpr bool xe_moe_view_order() {
  using SType = typename LoadFrag::element_type;
  using DType = typename MmaFrag::element_type;
  if constexpr (!cute::is_same_v<SType, DType> ||
                decltype(size(cute::declval<LoadFrag>().layout()))::value !=
                    decltype(size(cute::declval<MmaFrag>().layout()))::value) {
    return false;
  } else {
    using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
        project_strides(cute::declval<LoadFrag>().tv_layout())));
    using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
        project_strides(cute::declval<MmaFrag>().tv_layout())));
    using SG = intel::_SGSize;
    if constexpr (!is_static_v<SL> || !is_static_v<DL> ||
                  decltype(size(SL{}))::value != decltype(size(DL{}))::value) {
      return false;
    } else {
      using RL = decltype(coalesce(composition(right_inverse(SL{}), DL{})));
      using Div = decltype(logical_divide(RL{}, Layout<SG>{}));             // (lane, value)
      using Lane = decltype(coalesce(cute::layout<0>(Div{})));
      using Val = decltype(flatten(cute::layout<1>(Div{})));
      using ValStrides = decltype(wrap(stride(Val{})));
      if constexpr (decltype(rank(Lane{}))::value != 1 ||
                    decltype(size(Lane{}))::value != SG::value) {
        return false;
      } else {
        return is_constant_v<1, decltype(stride<0>(Lane{}))> &&
               xe_moe_lane_multiples<SG::value>(
                   ValStrides{}, make_int_sequence<cute::tuple_size<ValStrides>::value>{});
      }
    }
  }
}

template <class LoadFrag, class MmaFrag>
inline constexpr bool kXeMoeNeedsReorder =
    !xe_moe_same_order<LoadFrag, MmaFrag>() && !xe_moe_view_order<LoadFrag, MmaFrag>();

// The A operand the MMA reads: a view of the load registers, or the reordered MMA fragment.
template <class LoadFrag, class MmaFrag>
CUTE_DEVICE auto xe_moe_mma_operand(LoadFrag &load, MmaFrag &mma_frag) {
  if constexpr (xe_moe_same_order<LoadFrag, MmaFrag>()) {
    return make_tensor(load.data(), mma_frag.layout());
  } else if constexpr (xe_moe_view_order<LoadFrag, MmaFrag>()) {
    return make_tensor(load.data(),
                       composition(xe_moe_value_map<LoadFrag, MmaFrag>(), mma_frag.layout()));
  } else {
    return make_tensor(mma_frag.data(), mma_frag.layout());
  }
}

// ---------------------------------------------------------------------------
// Arguments and Params of the Xe MoE greedy mainloop, factored out of the CollectiveMma
// specialization below (not nested in it) so that the kernel's large, large-deferred and
// small tiles, which share one ElementA/ElementB/ElementS/Scales but build three distinct
// CollectiveMma types (one TilePolicy and TiledMma each), share one Arguments and one Params
// type too: the kernel builds Params once, for every tile kind, instead of duplicating the
// mainloop-owned fields of its own Arguments once per tile kind.
template <class ElementA, class ElementB, class ElementS>
struct XeMoeMainloopArguments {
  const ElementA *activations = nullptr;
  const ElementB *weights = nullptr;
  const ElementS *scales_a = nullptr;
  const ElementS *scales_b = nullptr;
  int32_t weights_k = 0;   // B's K as stored (xe_moe_stored_b_k<ElementB>(K))
  int32_t group_n = 0;
  int32_t group_k = 0;
};

template <class ElementA, class ElementB, class Scales>
struct XeMoeMainloopParams {
  const ElementA *activations = nullptr;
  const ElementB *weights = nullptr;
  int32_t K = 0;
  int32_t N = 0;
  int32_t weights_k = 0;
  Scales launch_scales;
};

// ---------------------------------------------------------------------------
// The Xe MoE greedy mainloop collective: cutlass::gemm::MainloopXeMoeGreedy carries the dtype's
// scale shape (Plain/GroupN/GroupK/BlockFp8), the per-tile store policy (TilePolicy: InPlace /
// ScalesAhead / Defer), the fused-store copy (GmemTiledCopyD), the scale element (ElementS) and
// the TiledMMA the scale surfaces are sized from (ScaleMma). TilePolicy and GmemTiledCopyD ride
// on the dispatch policy, and ElementS and ScaleMma too, because the CollectiveMma primary
// template has no D or scale slots: every other Xe kernel's D store and scale handling live in
// a separate CollectiveEpilogue, but this mainloop fuses the D store (the mxfp4 in-place last
// K-tile) and reads the scale pointers itself.
//
// The three CollectiveMma types a kernel builds for its large, large-deferred and small tiles
// (XeMoeGemmGreedy) differ only in TiledMma (the K-loop's own tile) and TilePolicy (ScaleMma
// stays the large tile's, shared by every tile kind); StrideA/StrideB are the host's LayoutA/
// LayoutB tags, not a cute Stride, because the operand tensors are built per expert, at a
// runtime row and expert offset, not from one launch-wide stride. The smem slots (unused: this
// mainloop stages no operand through shared memory) are void.
template <class TileShape_, class ElementA_, class LayoutA_, class ElementB_, class LayoutB_, class TiledMma_,
          class GmemTiledCopyA_, class GmemTiledCopyB_, bool Plain_, int GroupN_, int GroupK_, bool BlockFp8_,
          class TilePolicy_, class GmemTiledCopyD_, class ElementS_, class ScaleMma_>
struct CollectiveMma<
    MainloopXeMoeGreedy<Plain_, GroupN_, GroupK_, BlockFp8_, TilePolicy_, GmemTiledCopyD_, ElementS_, ScaleMma_>,
    TileShape_, ElementA_, LayoutA_, ElementB_, LayoutB_, TiledMma_, GmemTiledCopyA_, void, void, void,
    GmemTiledCopyB_, void, void, void> {
  using DispatchPolicy = MainloopXeMoeGreedy<Plain_, GroupN_, GroupK_, BlockFp8_, TilePolicy_, GmemTiledCopyD_,
                                             ElementS_, ScaleMma_>;
  using Mainloop = DispatchPolicy;   // the K loop below reads its scale shape as Mainloop::k*
  using WorkgroupTileShape = TileShape_;
  using ElementA = ElementA_;
  using LayoutA = LayoutA_;
  using ElementB = ElementB_;
  using LayoutB = LayoutB_;
  using TiledMMA = TiledMma_;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using GmemTiledCopyD = typename DispatchPolicy::GmemTiledCopyD;
  using TilePolicy = typename DispatchPolicy::TilePolicy;
  using ElementS = typename DispatchPolicy::ElementS;
  using ScaleMma = cute::conditional_t<std::is_void_v<typename DispatchPolicy::ScaleMma>, TiledMMA,
                                       typename DispatchPolicy::ScaleMma>;
  using Scales = XeMoeLaunchScales<Plain_, ScaleMma, ElementA, ElementS>;
  using Arguments = XeMoeMainloopArguments<ElementA, ElementB, ElementS>;
  using Params = XeMoeMainloopParams<ElementA, ElementB, Scales>;

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const &problem_shape, Arguments const &args,
                                        void * /*workspace*/) {
    return Params{args.activations, args.weights, problem_shape.K, problem_shape.N, args.weights_k,
                  Scales(args.scales_a, args.scales_b, problem_shape.N, problem_shape.K, args.group_n,
                        args.group_k)};
  }

  // Checks what the mainloop actually relies on: non-null A/B (and scales when the dtype is not
  // Plain), K > 0 and N > 0 (ceil_div(K, BLK_K) and the N-tile grid need both), and the block 2D
  // load's row pitch in bytes a multiple of 4 (CUTE_ENABLE_XE_BLOCK_2D_ASSERT,
  // cute/atom/copy_traits_xe_2d.hpp: "misaligned block 2D tensor pitch"). group_n/group_k need
  // no extra check here: XeMoeBlockFp8Mma's own static_asserts (xe_moe_mma.hpp) already require
  // group_k a multiple of SG_K and group_n a multiple of SG_N for the kernel's TiledMma, and the
  // MX/tensor scale layouts (xe_moe_scale_layout.hpp) use ceil_div and tolerate any group size.
  template <class ProblemShape>
  static bool can_implement(ProblemShape const &problem_shape, Arguments const &args) {
    constexpr int kPitchAlignBytes = 4;
    constexpr int kBaseAlignBytes = 64;
    // A and its scales are row-sized: null is valid when every expert is empty.
    bool implementable = args.weights != nullptr && problem_shape.K > 0 &&
                         problem_shape.N > 0;
    if constexpr (!Plain_) {
      implementable = implementable && args.scales_b != nullptr;
    }
    const int64_t a_pitch_bytes = int64_t(problem_shape.K) * cute::sizeof_bits_v<ElementA> / 8;
    const int64_t b_pitch_bytes = int64_t(args.weights_k) * cute::sizeof_bits_v<ElementB> / 8;
    implementable = implementable && (a_pitch_bytes % kPitchAlignBytes == 0) &&
                    (b_pitch_bytes % kPitchAlignBytes == 0) &&
                    reinterpret_cast<uintptr_t>(args.activations) % kBaseAlignBytes == 0 &&
                    reinterpret_cast<uintptr_t>(args.weights) % kBaseAlignBytes == 0;
    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: the MoE mainloop needs non-null B (and B scales when the dtype "
                        "is not Plain), K > 0, N > 0, a 4-byte-aligned block 2D row pitch and 64-byte-aligned A/B.\n");
    }
    return implementable;
  }

  // The expert's A, B and scale operands:
  // row_offset/rows locate the expert inside the launch's row-major activations/outputs,
  // scale_row_offset the expert inside the (possibly padded) scale-A rows.
  CUTE_DEVICE auto make_operands(Params const &params, int64_t row_offset, int32_t rows, int64_t expert,
                                 int32_t scale_row_offset) const {
    const int64_t a_bytes = row_offset * params.K * static_cast<int64_t>(cute::sizeof_bits_v<ElementA>) / 8;
    auto A = xe_moe_greedy_tensor<ElementA, LayoutA>(
        const_cast<ElementA *>(reinterpret_cast<const ElementA *>(
            reinterpret_cast<const uint8_t *>(params.activations) + a_bytes)),
        rows, params.K);
    const int64_t b_bytes =
        expert * params.weights_k * params.N * static_cast<int64_t>(cute::sizeof_bits_v<ElementB>) / 8;
    auto B = xe_moe_greedy_tensor<ElementB, LayoutB, /*IsBOperand=*/true>(
        const_cast<ElementB *>(reinterpret_cast<const ElementB *>(
            reinterpret_cast<const uint8_t *>(params.weights) + b_bytes)),
        params.N, params.weights_k);
    auto scales = params.launch_scales.operands(expert, scale_row_offset, rows);
    return cute::make_tuple(A, B, scales);
  }

  // Runs one tile of the greedy schedule. blk_coord get<0> is the tile's M-row origin (m_off),
  // not a tile index: the greedy split mixes tile heights per expert, so A and D are
  // domain_offset by m_off and B is untouched. `scale_operands` is XeMoeNoExpertScales or
  // XeMoeExpertScales (make_operands above); `store` is XeMoeNoDefer or the epilogue's
  // XeMoeDeferredStore.
  template <class ATensor, class BTensor, class ScaleOperands, class DTensor, class Store>
  CUTE_DEVICE void operator()(ATensor const &A,   // (M,K)
                              BTensor const &B,   // (N,K)
                              ScaleOperands const &scale_operands, DTensor &D,   // (M,N)
                              cute::Coord<int, int, cute::Underscore, int> blk_coord,
                              TiledMMA const &mma, Store &store, int32_t store_spins = 0) const {
    using Tile = XeTiledMmaShape<TiledMMA>;
    const int m_off = get<0>(blk_coord);
    const int wg_n = get<1>(blk_coord);
    auto local_id = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_linear_id();
    const int sg_id = cutlass::get_sub_group_id();
    const int subgroup_m = sg_id / Tile::SG_NUMS_N;
    const int m_coord = m_off + subgroup_m * Tile::SG_M;   // A-scale row: absolute M row
    const int n_coord = wg_n * Tile::BLK_N + (sg_id % Tile::SG_NUMS_N) * Tile::SG_N;
    const int k_tile_count = ceil_div(shape<1>(A), Tile::BLK_K);

    auto wg_tile = mma.tile_mnk();
    Tensor cA = domain_offset(make_coord(m_off, 0), make_identity_tensor(A.shape()));
    Tensor cB = make_identity_tensor(B.shape());
    Tensor cD = domain_offset(make_coord(m_off, 0), make_identity_tensor(D.shape()));
    Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(_0{}, _));
    Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
    Tensor gD = local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});
    auto thr_mma = mma.get_slice(local_id);

    auto tiled_copy_a = get_block_2d_copy_A<GmemTiledCopyA>(mma, A);
    auto thr_copy_a = tiled_copy_a.get_slice(local_id);
    Tensor tAgA = thr_copy_a.partition_S(gA);
    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto prefetch_a = make_block_2d_prefetch(tiled_copy_a);
    auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);

    using BOperand = XeMoeBOperand<GmemTiledCopyB, ElementA, TiledMMA, BTensor, decltype(gB)>;
    BOperand b(mma, B, gB, local_id, n_coord, subgroup_m);

    auto tiled_copy_d = get_block_2d_copy_D<GmemTiledCopyD>(mma, D);
    auto thr_copy_d = tiled_copy_d.get_slice(local_id);
    auto tCrD_final = thr_copy_d.partition_sg_fragment_S(gD);
    auto tCgD = thr_copy_d.partition_D(gD);
    auto tCrD = xe_moe_make_accumulator(store, thr_mma, gD);

    constexpr bool kScaled = !std::is_same_v<ScaleOperands, XeMoeNoExpertScales>;
    constexpr bool kInteger = std::is_integral_v<ElementA>;
    constexpr bool kMx = kScaled && !kInteger && !Mainloop::kBlockFp8 && Mainloop::kGroupK != 0;
    constexpr bool kSharedAccumulator = !std::is_same_v<Store, XeMoeNoDefer>;
    constexpr bool kDefer = kSharedAccumulator && TilePolicy::kDefer;
    // The deferring tile runs K-tile 0 without accumulation (null accumulator source) instead
    // of zero-filling the accumulator.
    constexpr bool kPeel = kDefer && Store::kPeelFirstKTile;
    constexpr bool kInPlace =
        TilePolicy::kInPlace && !kDefer && kMx &&
        std::is_same_v<typename TiledMMA::Atom::MMA_Op, XE_BDPAS_TT<8, float, cutlass::float_e2m1_t>> &&
        std::is_same_v<typename DTensor::element_type, bfloat16_t> &&
        xe_moe_same_order<decltype(tCrD), decltype(tCrD_final)>();
    constexpr bool kKLoopBarrier = !kXeMoeNoKloopBarrier<TiledMMA>;
    static_assert(!kPeel || kMx, "the K-tile-0 peel replaces the zero-fill only on the MX block-scale path");
    static_assert(!kSharedAccumulator || !kInteger, "INT4 x INT8 has no shared accumulator");
    static_assert(!kDefer || !BOperand::kNarrow, "deferred D store skips the W4A8 accumulator rescale");

    // A parked tile of this kind is stored before the accumulator is reused; its own basic
    // block (runtime `valid`) keeps the stores out of this tile's DPAS chain.
    if constexpr (kDefer) {
      if (store.parked.valid) {
        store.template store_parked<GmemTiledCopyD>(mma);
      }
      xe_moe_spin(store_spins);
    }
    constexpr bool kFirstKTileNoAcc = kPeel || kInPlace;
    if constexpr (!kFirstKTileNoAcc) {
      clear(tCrD);
    }

    auto dtype_mma = make_xe_moe_dtype_mma<Mainloop, TilePolicy, TiledMMA, ElementA>(
        scale_operands, thr_mma, gD, tCrA, b.fragment(), size<0>(A), m_coord, n_coord, k_tile_count);

    int prefetch_k = 0;
    CUTE_UNROLL
    for (; prefetch_k < Mainloop::kPrefetchDistance; ++prefetch_k) {
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      b.prefetch(prefetch_k);
      dtype_mma.prologue_prefetch(prefetch_k);
    }

    // One K-tile. no_acc: the DPAS ignores the accumulator. last_in_place: the mxfp4 last
    // K-tile, which also stores D (no prefetch past it).
    auto k_step = [&](int k_tile, auto no_acc, auto last_in_place) {
      if constexpr (kKLoopBarrier) {
        barrier_arrive(ScopeWorkgroup);
      }
      copy(tiled_copy_a, tAgA(_, _, _, k_tile), tArA);
      b.load(k_tile);
      dtype_mma.load(k_tile);
      if constexpr (!decltype(last_in_place)::value) {
        if (Mainloop::kPrefetchDistance > 0 && prefetch_k < k_tile_count) {
          prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
          b.prefetch(prefetch_k);
        }
        dtype_mma.prefetch(prefetch_k, k_tile_count);
      }
      if constexpr (kXeMoeNeedsReorder<decltype(tArA), decltype(tCrA)>) {
        reorder(tArA, tCrA);
      }
      b.to_mma();
      auto a = xe_moe_mma_operand(tArA, tCrA);
      // zip_a / zip_b exist on XeMoeMxMma only: the outer kInPlace test is what drops this
      // branch from every other kernel (a condition on last_in_place alone is still checked
      // against XeMoeBf16Mma etc.).
      if constexpr (kInPlace) {
        if constexpr (decltype(last_in_place)::value) {
          xe_moe_last_ktile_bf16_inplace<true>(mma, dtype_mma.zip_a(a), dtype_mma.zip_b(b.fragment()), tCrD,
                                               tiled_copy_d, tCrD_final, tCgD);
        }
      }
      if constexpr (!(kInPlace && decltype(last_in_place)::value)) {
        dtype_mma.mma(mma, a, b.fragment(), tCrD, k_tile, k_tile_count, no_acc);
      }
      if constexpr (kKLoopBarrier) {
        barrier_wait(ScopeWorkgroup);
      }
    };

    // The in-place tile runs its last K-tile after the loop.
    const int loop_end = kInPlace ? k_tile_count - 1 : k_tile_count;
    if constexpr (kFirstKTileNoAcc) {
      if (loop_end > 0) {
        k_step(0, true_type{}, false_type{});
        ++prefetch_k;
        for (int k_tile = 1; k_tile < loop_end; ++k_tile, ++prefetch_k) k_step(k_tile, false_type{}, false_type{});
      } else {
        clear(tCrD);
      }
    } else {
      for (int k_tile = 0; k_tile < loop_end; ++k_tile, ++prefetch_k) k_step(k_tile, false_type{}, false_type{});
    }

    if constexpr (kDefer) {
      store.park(m_off, wg_n, D);
    } else if constexpr (kInPlace) {
      if (k_tile_count > 0) {
        k_step(k_tile_count - 1, false_type{}, true_type{});
      } else {   // no K-tile: store the cleared accumulator
        xe_moe_last_ktile_bf16_inplace<false>(mma, nullptr, nullptr, tCrD, tiled_copy_d, tCrD_final, tCgD);
      }
    } else if constexpr (kInteger) {
      xe_moe_store_tile(tiled_copy_d, dtype_mma.rescale(tCrD, thr_mma, gD, BOperand::kAccumulatorScale), tCrD_final,
                        tCgD);
    } else {
      if constexpr (BOperand::kNarrow) {
        xe_moe_scale_accumulator(tCrD, BOperand::kAccumulatorScale);
      }
      xe_moe_store_tile(tiled_copy_d, tCrD, tCrD_final, tCgD);
    }
    if constexpr (!kDefer) {
      xe_moe_spin(store_spins);
    }
  }
};

} // namespace cutlass::gemm::collective
