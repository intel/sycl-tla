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
#include "cutlass/gemm/collective/xe_padded_layout.hpp"
#include "cutlass/fp8_to_fp16.h"
#include "cutlass/gemm/collective/xe_mma_blockscaled_fallback.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/algorithm/gemm.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass::gemm::collective {
using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  int Stages,
  int GroupSize,
  class KernelSchedule,
  bool Use2DBlockLoadScaleA,
  class TileShape_,
  class ElementPairA_,
  class StridePairA_,
  class ElementPairB_,
  class StridePairB_,
  class TiledMma_,
  class GmemTiledCopyPairA_,
  class SmemLayoutAtomA_,
  class SmemCopyAtomA_,
  class TransformA_,
  class GmemTiledCopyPairB_,
  class SmemLayoutAtomB_,
  class SmemCopyAtomB_,
  class TransformB_>
struct CollectiveMma<
  MainloopIntelXeXMX16BlockScaled<Stages, cute::Int<GroupSize>, KernelSchedule, Use2DBlockLoadScaleA>,
    TileShape_,
    ElementPairA_,
    StridePairA_,
    ElementPairB_,
    StridePairB_,
    TiledMma_,
    GmemTiledCopyPairA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyPairB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_>
{
public:
  //
  // Type Aliases
  //
  using DispatchPolicy = MainloopIntelXeXMX16BlockScaled<Stages, cute::Int<GroupSize>, KernelSchedule, Use2DBlockLoadScaleA>;
  using WorkgroupTileShape = TileShape_;

  using GmemTiledCopyPairA = GmemTiledCopyPairA_;
  using GmemTiledCopyPairB = GmemTiledCopyPairB_;

  using TiledMma = TiledMma_;
  using ElementPairA = ElementPairA_;
  using ElementPairB = ElementPairB_;
  using ElementAMma = typename TiledMma::ValTypeA;
  using ElementBMma = typename TiledMma::ValTypeB;
  using StridePairA = StridePairA_;
  using StridePairB = StridePairB_;

  using ElementMMA = typename TiledMma_::ValTypeA;

    // A and B matrices
  using ElementA = remove_cvref_t<decltype(get<0>(ElementPairA{}))>;
  using StrideA  = cute::remove_pointer_t<remove_cvref_t<decltype(get<0>(StridePairA{}))>>;

  using ElementB = remove_cvref_t<decltype(get<0>(ElementPairB{}))>;
  using StrideB  = cute::remove_pointer_t<remove_cvref_t<decltype(get<0>(StridePairB{}))>>;

    // SFA and SFB
  using ElementSF = remove_cvref_t<decltype(get<1>(ElementPairA{}))>;
  using StrideScaleA = cute::remove_pointer_t<remove_cvref_t<decltype(get<1>(StridePairA{}))>>;
  using StrideScaleB = cute::remove_pointer_t<remove_cvref_t<decltype(get<1>(StridePairB{}))>>;

  using ElementScaleA = ElementSF;
  using ElementScaleB = ElementSF;

  using ElementAccumulator = typename TiledMma::ValTypeC;


  using GmemTiledCopyA = typename std::tuple_element<0, GmemTiledCopyPairA>::type;
  using GmemTiledCopyB = typename std::tuple_element<0, GmemTiledCopyPairB>::type;
  using GmemTiledCopyScaleA = typename std::tuple_element<1, GmemTiledCopyPairA>::type;
  using GmemTiledCopyScaleB = typename std::tuple_element<1, GmemTiledCopyPairB>::type;

  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;
  using MmaType = typename TiledMma::ValTypeA; // ValTypeA and ValTypeB are always same and reflects MMA type on intel Xe

  static constexpr bool kSupportedElementA =
      cute::is_same_v<ElementA, float> ||
      cute::is_same_v<ElementA, cutlass::half_t> ||
      cute::is_same_v<ElementA, cutlass::bfloat16_t> ||
      cute::is_same_v<ElementA, cutlass::float_e5m2_t> ||
      cute::is_same_v<ElementA, cutlass::float_e4m3_t> ||
      cute::is_same_v<ElementA, cutlass::float_e2m1_t>;

  static constexpr bool kSupportedElementB =
      cute::is_same_v<ElementB, cutlass::half_t> ||
      cute::is_same_v<ElementB, cutlass::bfloat16_t> ||
      cute::is_same_v<ElementB, cutlass::float_e5m2_t> ||
      cute::is_same_v<ElementB, cutlass::float_e4m3_t> ||
      cute::is_same_v<ElementB, cutlass::float_e2m1_t>;

   static constexpr bool kScaleALeftmostUnitStride = [] {
    if constexpr (cute::is_same_v<StrideScaleA, void>) {
      return false;
    } else {
      using LeftmostStrideA = remove_cvref_t<decltype(get<0>(StrideScaleA{}))>;
      return cute::is_same_v<LeftmostStrideA, _1>;
    }
  }();

  static constexpr bool kScaleBLeftmostUnitStride = [] {
    if constexpr (cute::is_same_v<StrideScaleB, void>) {
      return false;
    } else {
      using LeftmostStrideB = remove_cvref_t<decltype(get<0>(StrideScaleB{}))>;
      return cute::is_same_v<LeftmostStrideB, _1>;
    }
  }();

  static_assert(std::is_same_v<TransformA, cute::identity>, "Transformation for A is not currently supported on Intel PVC");
  static_assert(std::is_same_v<TransformB, cute::identity>, "Transformation for B is not currently supported on Intel PVC");

  // Compile-time eligibility for native MXFP block-scaled path.
  // Checked via can_implement() rather than static_assert to allow the proxy
  // CollectiveMma to instantiate NativeImpl for runtime dispatch even when
  // the template arguments are incompatible.
  static constexpr bool kNativeEligible =
      kSupportedElementA && kSupportedElementB &&
      kScaleALeftmostUnitStride && kScaleBLeftmostUnitStride &&
      (sizeof_bits_v<ElementSF> == 8) &&
      (!(cute::is_same_v<ElementA, cutlass::float_e2m1_t> ||
         cute::is_same_v<ElementB, cutlass::float_e2m1_t>) || (GroupSize == 32));

public:
  static constexpr int SubgroupSize = DispatchPolicy::SubgroupSize;

  using MmaAtomShape = typename TiledMma::AtomShape_MNK;
  static constexpr int ATOM_M = get<0>(MmaAtomShape{});
  static constexpr int ATOM_N = get<1>(MmaAtomShape{});

  static constexpr int BLK_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_M;
  static constexpr int BLK_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_N;
  static constexpr int BLK_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::BLK_K;

  static constexpr int SG_NUMS_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_M;
  static constexpr int SG_NUMS_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_N;
  static constexpr int SG_NUMS_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_NUMS_K;

  static constexpr int MMA_M = get<0>(typename TiledMma::Shape_MNK{});
  static constexpr int MMA_N = get<1>(typename TiledMma::Shape_MNK{});
  static constexpr int MMA_K = get<2>(typename TiledMma::Shape_MNK{});

  static constexpr int SG_M = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_M;
  static constexpr int SG_N = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_N;
  static constexpr int SG_K = XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SG_K;
  using SubgroupTileShape = typename XeTiledMmaShape<TiledMma, WorkgroupTileShape>::SubgroupTileShape;

  // Rows of M one subgroup's MMAs cover, i.e. the M step from one subgroup row to the next in the
  // TiledMma's permutation. This is SG_M unless SG_M is below the atom's 8 rows: a WG of 8 rows
  // split over 2 subgroup rows still runs an 8-row BDPAS per subgroup, so subgroup row 1 covers
  // rows 8..15 of the work-group's origin (past the tile, the next work-group's rows; redundant,
  // but A, B, the MMA and the epilogue all follow it). The A scales must follow the same rows.
  static constexpr int SG_M_MMA = TiledMma{}.template tile_size_mnk<0>() / SG_NUMS_M;

  static constexpr auto GroupK = GroupSize;

  static_assert(SG_K >= 32, "Intel Xe blockscaled MMA requires SG_K to be at least 32.");

  static constexpr auto Num_SGs = SG_NUMS_M * SG_NUMS_N * SG_NUMS_K;
  static constexpr uint32_t MaxThreadsPerBlock = size(TiledMma{});

  using CopyThreadShape = Shape<_1, Int<SubgroupSize>>;
  using CopyThreadShapeRev = decltype(cute::reverse(CopyThreadShape{}));

  // Typed make_gmem_ptr<T>: a subbyte_iterator for sub-byte T, so mX(_,_,l) steps the batch in bits.
  // Helper to get tensor types
  template<class Element, class Stride>
  using TensorType = decltype(make_tensor(make_gmem_ptr<Element const>(nullptr),
                                        make_layout(make_shape(int{}, int{}, int{}), Stride{})));

  using DefScaleType = cutlass::float_ue8m0_t;
  using NonVoidElementScaleA = cute::conditional_t<cute::is_void_v<ElementScaleA>, DefScaleType, ElementScaleA>;
  using NonVoidElementScaleB = cute::conditional_t<cute::is_void_v<ElementScaleB>, DefScaleType, ElementScaleB>;

  static constexpr bool k8bitScales = sizeof_bits_v<NonVoidElementScaleA> == 8 && sizeof_bits_v<NonVoidElementScaleB> == 8;

  // 2D block load requires surface width to be 4-byte aligned.
  // Physical scale extents must be multiples of ScaleAlignElems; callers may pad scale storage.
  static constexpr int ScaleAlignElems = cute::ceil_div(4, (int)(sizeof_bits_v<NonVoidElementScaleA> / 8));

  // Host side kernel arguments
  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementScaleA const* ptr_SA = nullptr;
    StrideScaleA dSA{};
    ElementScaleB const* ptr_SB = nullptr;
    StrideScaleB dSB{};
  };

  struct Params {
    TensorType<ElementA, StrideA> mA_mkl;
    TensorType<ElementB, StrideB> mB_nkl;
    TensorType<ElementScaleA, StrideScaleA> mAscale;
    TensorType<ElementScaleB, StrideScaleB> mBscale;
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
        make_tensor(make_gmem_ptr<ElementA>(args.ptr_A),
                    cutlass::gemm::collective::make_padded_layout<sizeof_bits<ElementA>::value>(make_shape(M, K, L), args.dA));
    auto mB_nkl =
        make_tensor(make_gmem_ptr<ElementB>(args.ptr_B), cutlass::gemm::collective::make_padded_layout<sizeof_bits<ElementB>::value>(make_shape(N, K, L), args.dB));

    auto scale_k = cute::ceil_div(K, GroupK);
    // The 2D block loads take the surface width from the tensor shape, and it must be a multiple of
    // 4 bytes: use the padded extent (the pitch, validated in can_implement) for them. The scalar
    // ScaleA path keeps the logical M (it bounds-checks rows against it).
    int const scale_m = Use2DBlockLoadScaleA ? int(get<1>(args.dSA)) : int(M);
    int const scale_n = int(get<1>(args.dSB));
    auto mScaleA = make_tensor(make_gmem_ptr(static_cast<ElementScaleA const *>(args.ptr_SA)),
                               make_layout(make_shape(scale_m, scale_k, L), args.dSA));
    auto mScaleB = make_tensor(make_gmem_ptr(static_cast<ElementScaleB const *>(args.ptr_SB)),
                               make_layout(make_shape(scale_n, scale_k, L), args.dSB));

    return Params{mA_mkl, mB_nkl, mScaleA, mScaleB};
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

    if constexpr (!kNativeEligible) {
      return false;
    }

    constexpr int min_aligned_elements_A = copy_alignment_bits / sizeof_bits<ElementA>::value;
    implementable &= cutlass::gemm::collective::check_pitch_alignment<min_aligned_elements_A>(cute::make_shape(M,K,L), args.dA);
    constexpr int min_aligned_elements_B = copy_alignment_bits / sizeof_bits<ElementB>::value;
    implementable &= cutlass::gemm::collective::check_pitch_alignment<min_aligned_elements_B>(cute::make_shape(N,K,L), args.dB);
    // A K-contiguous operand's K must be a whole 4-byte surface width: the 2D block surface then ends exactly
    // at K, the hardware zero-fills the last k tile past it, and the row padding is never read as data.
    implementable &= cutlass::gemm::collective::check_contiguous_k_alignment<sizeof_bits<ElementA>::value, StrideA>(K);
    implementable &= cutlass::gemm::collective::check_contiguous_k_alignment<sizeof_bits<ElementB>::value, StrideB>(K);

    if (L > 1) {
      constexpr int min_batch_aligned_elements_A = batch_alignment_bits / sizeof_bits<ElementA>::value;
      implementable &= get<2>(args.dA) % min_batch_aligned_elements_A == 0;
      constexpr int min_batch_aligned_elements_B = batch_alignment_bits / sizeof_bits<ElementB>::value;
      implementable &= get<2>(args.dB) % min_batch_aligned_elements_B == 0;
    }

    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Problem Size doesn't meet the minimum alignment requirements for XE 2D copy.\n");
    }

    // The 2D block loads of the scales need a 4-byte aligned pitch: the leading dimension of each
    // scale tensor (its K-group stride) must be a multiple of ScaleAlignElems and cover the
    // logical extent. The caller pads M (N) up to it; the logical M and N need no alignment.
    if constexpr (Use2DBlockLoadScaleA) {
      implementable &= get<1>(args.dSA) % ScaleAlignElems == 0 && get<1>(args.dSA) >= M;
    } else {
      implementable &= M >= 1 && M < ScaleAlignElems;
    }
    implementable &= get<1>(args.dSB) % ScaleAlignElems == 0 && get<1>(args.dSB) >= N;

    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: scale extents do not match the selected ScaleA load policy.\n");
    }

    return implementable;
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

    // Partition the copying of A and B tiles across the threads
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

    using GemmIterM = Int<decltype(size<1>(tCrA.shape()))::value>;
    using GemmIterN = Int<decltype(size<1>(tCrB.shape()))::value>;
    using GemmIterK = Int<decltype(size<2>(tCrB.shape()))::value>;

    auto [m_idx, n_idx, k_idx, l_idx] = blk_coord;
    const int m_coord = m_idx * BLK_M + (get_sub_group_id() / SG_NUMS_N) * SG_M_MMA;
    const int n_coord = n_idx * BLK_N + (get_sub_group_id() % SG_NUMS_N) * SG_N;
    const int l_coord = l_idx;

    const int k_start_idx = crd2idx((*k_tile_iter), make_shape(K_start));

    constexpr int k_reload_factor = cute::max(GroupK / BLK_K, 1);

    auto [tiled_copy_scaleA, copy_iter_scaleA, fragment_scaleA] = make_scaled_copy<GmemTiledCopyScaleA, NonVoidElementScaleA,
                                              SG_M, SG_K, GroupK>(mainloop.mAscale, m_coord, l_coord, k_tile_count);
    auto [tiled_copy_scaleB, copy_iter_scaleB, fragment_scaleB] = make_scaled_copy<GmemTiledCopyScaleB, NonVoidElementScaleB,
                                              SG_N, SG_K, GroupK>(mainloop.mBscale, n_coord, l_coord, k_tile_count);
    auto [scale_m_offsets, scale_n_offsets, scale_ak_offsets, scale_bk_offsets] = make_scaled_offsets<
                                                  GemmIterM::value, GemmIterN::value, GemmIterK::value, MMA_K, GroupK,
                                                  typename decltype(tiled_copy_scaleA)::BlockShape,
                                                  typename decltype(tiled_copy_scaleB)::BlockShape>();
    auto [tiled_prefetch_scaleA, prefetch_iter_scaleA] = make_scaled_prefetch<decltype(tiled_copy_scaleA),
                                                           SG_M, SG_K, GroupK>(tiled_copy_scaleA, m_coord, l_coord, k_tile_count);
    auto [tiled_prefetch_scaleB, prefetch_iter_scaleB] = make_scaled_prefetch<decltype(tiled_copy_scaleB),
                                                           SG_N, SG_K, GroupK>(tiled_copy_scaleB, n_coord, l_coord, k_tile_count);

    using scaleA_vec_t = intel::vector_t<ElementScaleA, decltype(size(fragment_scaleA))::value>;
    using scaleB_vec_t = intel::vector_t<ElementScaleB, decltype(size(fragment_scaleB))::value>;

    [[maybe_unused]] const int M_extent = cute::size<0>(mainloop.mAscale.shape());
    // The last A scale group: ceil_div(K, GroupK) - 1. A k tile past the K tail (K % BLK_K != 0)
    // asks for groups beyond it.
    [[maybe_unused]] const int last_scale_group = cute::size<1>(mainloop.mAscale.shape()) - 1;
    [[maybe_unused]] const int lane_id = thread_idx % SubgroupSize;
    [[maybe_unused]] constexpr int k_groups_per_sg = SG_K / GroupK;
    // Scalar ScaleA path packs two M rows per lane: m0 and m1 (= m0 + SubgroupSize).
    [[maybe_unused]] const int m0 = m_coord + lane_id;
    [[maybe_unused]] const int m1 = m0 + SubgroupSize;
    [[maybe_unused]] const bool m0_valid = m0 < M_extent;
    [[maybe_unused]] const bool m1_valid = m1 < M_extent;

    // Pre-fill fragment_scaleA with identity once before the k_tile loop.
    // Out-of-range rows (m0 or m1 >= M_extent) never need updating; valid rows
    // overwrite only their entries inside the loop, eliminating per-tile stores
    // for the majority of lanes that map to out-of-bounds M rows.
    if constexpr (!Use2DBlockLoadScaleA) {
      cute::fill(fragment_scaleA, NonVoidElementScaleA(1));
    }

    int prefetch_k = k_start_idx;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < DispatchPolicy::Stages; i++, prefetch_k++) {
      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      if constexpr (Use2DBlockLoadScaleA) {
        prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, prefetch_k / k_reload_factor));
      }
      prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, prefetch_k / k_reload_factor));
    }

    for (int k_tile = k_start_idx; k_tile < k_tile_count + k_start_idx; k_tile++, prefetch_k++) {
      copy(copy_a, tAgA(_,_,_,k_tile), tArA);
      copy(copy_b, tBgB(_,_,_,k_tile), tBrB);

      if constexpr (Use2DBlockLoadScaleA) {
        copy(tiled_copy_scaleA, copy_iter_scaleA(_, _, _, k_tile / k_reload_factor), fragment_scaleA);
      } else {
        const int k_group_base = (k_tile / k_reload_factor) * k_groups_per_sg;
        // Only update entries for valid rows; identity slots stay from pre-fill. Defensive: a group
        // past the K tail is read at the last group, since a scalar load (unlike the 2D block load)
        // is not bounds-checked. A is zero-filled past K, so only a garbage NaN / Inf scale could
        // ever matter. A clamp rather than a branch keeps the loads unconditional.
        if (m0_valid) {
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < k_groups_per_sg; j++) {
            fragment_scaleA(2 * j, 0, 0) =
                mainloop.mAscale(m0, cute::min(k_group_base + j, last_scale_group), l_coord);
          }
          if (m1_valid) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < k_groups_per_sg; j++) {
              fragment_scaleA(2 * j + 1, 0, 0) =
                  mainloop.mAscale(m1, cute::min(k_group_base + j, last_scale_group), l_coord);
            }
          }
        }
      }
      copy(tiled_copy_scaleB, copy_iter_scaleB(_, _, _, k_tile / k_reload_factor), fragment_scaleB);

      prefetch(prefetch_a, pAgA(_, _, _, prefetch_k));
      prefetch(prefetch_b, pBgB(_, _, _, prefetch_k));
      if constexpr (Use2DBlockLoadScaleA) {
        prefetch(tiled_prefetch_scaleA, prefetch_iter_scaleA(_, _, _, prefetch_k / k_reload_factor));
      }
      prefetch(tiled_prefetch_scaleB, prefetch_iter_scaleB(_, _, _, prefetch_k / k_reload_factor));
      reorder(tArA, tCrA);
      reorder(tBrB, tCrB);

      Tensor scaleA = make_tensor(recast<scaleA_vec_t>(fragment_scaleA).data(), make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
      Tensor scaleB = make_tensor(recast<scaleB_vec_t>(fragment_scaleB).data(), make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));

      cute::gemm(tiled_mma, make_zip_tensor(tCrA, scaleA, scale_m_offsets, scale_ak_offsets),
                make_zip_tensor(tCrB, scaleB, scale_n_offsets, scale_bk_offsets), accum);
    }
  }
};

} // namespace cutlass::gemm::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
