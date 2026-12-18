/***************************************************************************************************
 * Copyright (c) 2024 - 2024 Codeplay Software Ltd. All rights reserved.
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

#include <sycl/sycl.hpp>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/epilogue/fusion/callbacks.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/detail/layout.hpp"
#include "cutlass/gemm/collective/xe_padded_layout.hpp"

#include "cute/tensor.hpp"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace epilogue {
namespace collective {

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  class WGTileMNK_,
  class EpilogueTile_,
  class ElementC_,
  class StrideC_,
  class ElementD_,
  class StrideD_,
  class FusionCallbacks_,
  class CopyOpG2R_,
  class CopyOpR2G_
>
class CollectiveEpilogue<
    IntelXeGeneric,
    WGTileMNK_,
    EpilogueTile_,
    ElementC_,
    StrideC_,
    ElementD_,
    StrideD_,
    FusionCallbacks_,
    CopyOpG2R_,
    CopyOpR2G_
> {
public:
  //
  // Type Aliases
  //
  using DispatchPolicy = IntelXeGeneric;

  using WGTileMNK = WGTileMNK_;
  using ElementC = ElementC_;
  using StrideC = StrideC_;
  using ElementD = ElementD_;
  using StrideD = StrideD_;
  using FusionCallbacks = FusionCallbacks_;
  using CopyOpG2R = CopyOpG2R_;
  using CopyOpR2G = CopyOpR2G_;

  using NonVoidElementC = replace_void_t<ElementC, ElementD>;

  using ThreadEpilogueOp = typename fusion::FusionCallbacksTraits<FusionCallbacks>::Operation;
  using ElementCompute = typename ThreadEpilogueOp::ElementCompute;
  using ElementOutput = ElementD;
  using ElementAccumulator = ElementCompute;

  static constexpr int CopyBitsC = cute::min(sizeof(NonVoidElementC) * 8, 64);
  static constexpr int CopyBitsD = cute::min(sizeof(ElementD) * 8, 64);

  // CopyOpR2G may be void (fully automatic), C<XeStoreCachePolicy>
  // (automatic block shape with explicit cache policy), or an explicit copy op.
  static constexpr bool IsCachePolicyOnly = cute::is_xe_store_cache_v<CopyOpR2G>;
  static constexpr auto StoreCachePolicy = [] {
    if constexpr (IsCachePolicyOnly) {
      return CopyOpR2G::value;
    } else {
      return cute::XeStoreCachePolicy::kDefault;
    }
  }();

  // NOTE: GmemTiledCopy* may not be the actual C/D copy operations. They are declared here only so
  //         that GemmUniversalAdapter can inspect their alignment requirements.
  //       The real C/D copy operations are deduced inside operator() once we have access to
  //         the TiledMMA.
  using GmemTiledCopyC = replace_void_t<CopyOpG2R,  XE_LOAD_2D<CopyBitsC, 8, 512 / CopyBitsC>>;
  using DefaultGmemTiledCopyD = XE_STORE_2D<CopyBitsD, 8, 512 / CopyBitsD, StoreCachePolicy>;
  using GmemTiledCopyD = conditional_t<IsCachePolicyOnly,
                                       DefaultGmemTiledCopyD,
                                       replace_void_t<CopyOpR2G, DefaultGmemTiledCopyD>>;

  static constexpr int SubgroupSize = DispatchPolicy::SubgroupSize;

  static_assert(cute::rank(WGTileMNK{}) == 3, "WGTileMNK must be rank-3: [M, N, K]");
  static_assert(cute::rank(StrideC{}) == 3, "StrideC must be rank-3: [M, N, L]");
  static_assert(cute::rank(StrideD{}) == 3, "StrideD must be rank-3: [M, N, L]");

  static_assert(cute::sizeof_bits_v<ElementOutput> >= 8, "ElementOutput must be at least 8 bits");

  using TensorC = decltype(make_tensor(make_gmem_ptr(static_cast<NonVoidElementC const*>(nullptr)),
                                       Layout<Shape<int,int,int>, StrideC>{}));

  using TensorD = decltype(make_tensor(make_gmem_ptr(static_cast<ElementD*>(nullptr)),
                                       Layout<Shape<int,int,int>, StrideD>{}));

private:
  constexpr static bool is_source_supported      = !is_void_v<ElementC>;
  constexpr static bool is_destination_supported = !is_void_v<ElementD>;

  // SFINAE: detect FusionCallbacks that provide is_identity()
  template <class T, class = void>
  struct has_is_identity : cute::false_type {};
  template <class T>
  struct has_is_identity<T, cute::void_t<decltype(cute::declval<T const&>().is_identity())>> : cute::true_type {};

public:
  struct SharedStorage {
    using FusionSharedStorage = typename FusionCallbacks::SharedStorage;
    FusionSharedStorage thread;
  };
  using TensorStorage = SharedStorage;    // Compatibility with legacy epilogues

  // Host side epilogue arguments
  struct Arguments {
    typename FusionCallbacks::Arguments thread{};
    ElementC const* ptr_C;
    StrideC dC;
    ElementD* ptr_D;
    StrideD dD;
    // Opt-in for a caller that pads the row pitch of C and D to a whole 16 bytes and owns the
    // padding: an unaligned unit-stride extent (N for row-major) is then accepted, and the 2D
    // block copies read and write up to one 4-byte surface width past it. Off (the default), an
    // unaligned extent is rejected as before and nothing is touched beyond column N.
    bool pitch_padded_by_caller = false;
  };

  // Device side epilogue params
  struct Params {
    typename FusionCallbacks::Params thread{};
    TensorC mC;
    TensorD mD;
  };

  //
  // Methods
  //

  template <class ProblemShape>
  static constexpr Params
  to_underlying_arguments(
      ProblemShape const& problem_shape,
      Arguments const& args,
      [[maybe_unused]] void* workspace) {

    // Optionally append 1s until problem shape is rank-4, in case it is only rank-3 (MNK)
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    auto shape_CD = select<0,1,3>(problem_shape_MNKL);        // (M,N,L)

    // Create C/D tensors here; delay TiledCopy creation to the kernel.
    auto non_void_ptr_C = reinterpret_cast<const NonVoidElementC*>(args.ptr_C);
    // With args.pitch_padded_by_caller, an unaligned unit-stride extent (N for row-major C/D) is
    // padded to a whole 4-byte surface width; the caller pads the row pitch (see
    // check_pitch_alignment in can_implement) and owns the bytes between N and the padded width.
    auto mC = make_tensor(make_gmem_ptr(non_void_ptr_C),
        cutlass::gemm::collective::make_padded_layout<sizeof_bits_v<NonVoidElementC>>(
            shape_CD, args.dC, args.pitch_padded_by_caller));
    auto mD = make_tensor(make_gmem_ptr(args.ptr_D),
        cutlass::gemm::collective::make_padded_layout<sizeof_bits_v<ElementD>>(
            shape_CD, args.dD, args.pitch_padded_by_caller));

    return {
      FusionCallbacks::to_underlying_arguments(problem_shape, args.thread, workspace),
      mC,
      mD,
    };
  }

  template <class ProblemShape>
  static size_t
  get_workspace_size(ProblemShape const& problem_shape, Arguments const& args) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const& problem_shape, Arguments const& args, void* workspace, cudaStream_t stream,
                       CudaHostAdapter* cuda_adapter = nullptr) {
    // get_workspace_size() reserves nothing, so fusions that need a workspace are not supported yet.
    if (FusionCallbacks::get_workspace_size(problem_shape, args.thread) != 0) {
      return Status::kErrorNotSupported;
    }
    return FusionCallbacks::initialize_workspace(problem_shape, args.thread, workspace, stream, cuda_adapter);
  }

  template <class ProblemShape>
  CUTLASS_HOST_DEVICE static bool
  can_implement(
      ProblemShape const& problem_shapes,
      Arguments const& args) {

    // TODO: all these checks should be pushed down to individual copy atoms
    constexpr int copy_alignment_bits = 128;
    constexpr int batch_alignment_bits = 512;
    auto problem_shape_MNKL = append<4>(problem_shapes, 1);
    auto [M,N,K,L] = problem_shape_MNKL;

    bool implementable = true;
    bool fusion_implementable = true;

    if constexpr (is_destination_supported) {
      constexpr int min_aligned_elements_D = copy_alignment_bits / sizeof_bits<ElementD>::value;
      implementable &= args.pitch_padded_by_caller
          ? cutlass::gemm::collective::check_pitch_alignment<min_aligned_elements_D>(cute::make_shape(M,N,L), args.dD)
          : cutlass::detail::check_alignment<min_aligned_elements_D>(cute::make_shape(M,N,L), args.dD);
      if (L > 1) {
        constexpr int min_batch_aligned_elements_D = batch_alignment_bits / sizeof_bits<ElementD>::value;
        implementable &= get<2>(args.dD) % min_batch_aligned_elements_D == 0;
      }
    }

    if constexpr (is_source_supported) {
      constexpr int min_aligned_elements_C = copy_alignment_bits / sizeof_bits<ElementC>::value;
      implementable &= args.pitch_padded_by_caller
          ? cutlass::gemm::collective::check_pitch_alignment<min_aligned_elements_C>(cute::make_shape(M,N,L), args.dC)
          : cutlass::detail::check_alignment<min_aligned_elements_C>(cute::make_shape(M,N,L), args.dC);
      if (L > 1) {
        constexpr int min_batch_aligned_elements_C = batch_alignment_bits / sizeof_bits<ElementC>::value;
        implementable &= get<2>(args.dC) % min_batch_aligned_elements_C == 0;
      }
    }

    fusion_implementable = fusion_implementable && FusionCallbacks::can_implement(problem_shape_MNKL, args.thread);

    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Problem size doesn't meet the minimum alignment requirements for Xe 2D copy.\n");
    }

    if (!fusion_implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: Problem size doesn't meet the minimum requirements for FusionCallbacks.\n");
    }

    return implementable && fusion_implementable;
  }

  CUTLASS_HOST_DEVICE
  CollectiveEpilogue(Params const& params_, SharedStorage const& shared_storage_)
      : params(params_), fusion_callbacks(params_.thread, shared_storage_.thread) {}

  CUTLASS_DEVICE
  bool
  is_producer_load_needed() const {
    return fusion_callbacks.is_producer_load_needed();
  }

  template<
    class ProblemShapeMNKL,
    class TileShapeMNK, /* compatibility with legacy epilogues */
    class TileCoordMNKL,
    class Accumulator,
    class TiledMMA
  >
  CUTLASS_DEVICE void
  operator() (
      ProblemShapeMNKL problem_shape_mnkl,
      TileShapeMNK,     /* compatibility with legacy epilogues */
      TileCoordMNKL tile_coord_mnkl,
      Accumulator accumulators,
      TiledMMA,
      int thread_idx) {

    using namespace cute;

    using MMATile = decltype(take<0,2>(typename TiledMMA::AtomShape_MNK{}));

    // Compute the epilogue tile size.
    //
    // When no EpilogueTile is specified (void / EpilogueTileAuto):
    //   Use a default tile whose rows target 8 and columns target one cache line
    //   (512 bits), each clamped to the MMA atom tile via gcd.
    //
    // When the user provides an explicit EpilogueTile:
    //   The requested tile may not evenly divide the per-SG accumulator shape
    //   (which would make flat_divide create phantom iterations that read
    //   out-of-bounds accumulator data).  Instead of falling back to the
    //   default, we *fit* the tile: divide the request by the MMA atom tile,
    //   gcd with the per-SG MMA iteration count, then multiply back.  This
    //   yields the largest tile <= the request that still divides evenly.
    const auto epilogue_tile = [&]() {
      if constexpr (is_void_v<EpilogueTile_> || is_same_v<EpilogueTile_, EpilogueTileAuto>) {
        // Default: gcd(preferred, MMA atom) in each dimension
        static constexpr int RowsPreferred = 8;
        static constexpr int ColsPreferred = 512 / cute::min(sizeof_bits_v<NonVoidElementC>,
                                                             sizeof_bits_v<ElementD>);
        static constexpr int EpiRows = cute::gcd(RowsPreferred, get<0>(MMATile{}));
        static constexpr int EpiCols = cute::gcd(ColsPreferred, get<1>(MMATile{}));
        return Shape<Int<EpiRows>, Int<EpiCols>>{};
      } else {
        // Fit in MMA-tile space to guarantee result is always a multiple of MMATile
        static constexpr auto RequestedPerMMA = shape_div(EpilogueTile_{}, MMATile{});
        static constexpr int EpiRows = cute::gcd(get<0>(RequestedPerMMA),
                                                 size<1>(Accumulator{})) * get<0>(MMATile{});
        static constexpr int EpiCols = cute::gcd(get<1>(RequestedPerMMA),
                                                 size<2>(Accumulator{})) * get<1>(MMATile{});
        return Shape<Int<EpiRows>, Int<EpiCols>>{};
      }
    }();

    // Deduce C load copy atom: use transpose load for column-major C.
    // Transpose load requires >= 32-bit element size; sub-32-bit types are packed.
    constexpr bool IsColMajorC = cutlass::gemm::detail::is_major<0, StrideC>();
    static constexpr int CopyBitsCTranspose = cute::max(CopyBitsC, 32);
    static constexpr int Sub32BitFactor = CopyBitsCTranspose / CopyBitsC;

    using DefaultCopyOpG2RNonTranspose =  XE_LOAD_2D<CopyBitsC, cute::gcd(8, get<0>(epilogue_tile)), cute::gcd(512 / CopyBitsC, get<1>(epilogue_tile))>;
    using DefaultCopyOpG2RTranspose = XE_LOAD_2D_TRANSPOSE<CopyBitsCTranspose, cute::gcd(512 / CopyBitsC, get<1>(epilogue_tile)), cute::gcd(8 / Sub32BitFactor, get<0>(epilogue_tile))>;
    using DefaultCopyOpG2R = conditional_t<IsColMajorC, DefaultCopyOpG2RTranspose, DefaultCopyOpG2RNonTranspose>;

    using DefaultCopyOpR2G = XE_STORE_2D<CopyBitsD,
                       cute::gcd(8, get<0>(epilogue_tile)),
                       cute::gcd(512 / CopyBitsD, get<1>(epilogue_tile)),
                       StoreCachePolicy>;

    using ActualGmemTiledCopyC = replace_void_t<CopyOpG2R, DefaultCopyOpG2R>;
    using ActualGmemTiledCopyD = conditional_t<IsCachePolicyOnly,
                           DefaultCopyOpR2G,
                           replace_void_t<CopyOpR2G, DefaultCopyOpR2G>>;

    auto batch_idx = get<3>(tile_coord_mnkl);

    auto MN = take<0,2>(problem_shape_mnkl);
    auto cCD = make_identity_tensor(MN);                                                // (m,n)
    auto gCD = local_tile(cCD, take<0,2>(WGTileMNK{}), take<0,2>(tile_coord_mnkl));     // (m_in_wg_tile, n_in_wg_tile)

    auto thr_mma = TiledMMA{}.get_slice(thread_idx);
    auto tCDgCD = thr_mma.partition_C(gCD);                                             // (mma_v,mma_m,mma_n) -> coord

    // Tile accumulator into epilogue tiles.
    auto mma_per_epi = shape_div(epilogue_tile, MMATile{});
    auto tiled_acc_layout = group<0,3>(prepend(flat_divide(remove<0>(accumulators.layout()), mma_per_epi),
                                               get<0>(accumulators.layout())));
    auto tiled_acc = make_tensor(accumulators.data(), tiled_acc_layout);                // ((mma_v,mma_m,mma_n),epi_m,epi_n)

    // Tile subgroup's TV coord layout into epilogue tiles.
    auto sg_v_coord = prepend(flat_divide(remove<0>(tCDgCD.layout()), mma_per_epi),
                              get<0>(tCDgCD.layout()));                                 // (mma_v,mma_m,mma_n,epi_m,epi_n) -> coord

    // Prepare D store copy objects (needed by both identity and full paths).
    auto copy_d = make_block_2d_copy(ActualGmemTiledCopyD{}, params.mD(_,_,batch_idx));
    int wi_idx = thread_idx % intel::sg_size;
    auto thr_copy_d = copy_d.get_slice(wi_idx);

    // Partition global coordinate tensors into epilogue tiles,
    // matching the work-division from the TiledMMA.
    auto gCD_epi_layout = append(append(make_identity_layout(epilogue_tile),
                                        get<3>(sg_v_coord)), get<4>(sg_v_coord));
    auto gCD_epi = make_tensor(tCDgCD.data(), gCD_epi_layout);                          // (m,n,epi_m,epi_n) -> coord

    auto tDgD = thr_copy_d.partition_D(gCD_epi);                                        // (atom_v,atom_m,atom_n,epi_m,epi_n)

    auto tDrD = thr_copy_d.partition_sg_fragment_S(gCD_epi(_,_,0,0));                   // (atom_v,atom_m,atom_n)

    // Build the thread-value (TV) layout that maps accumulator elements to coordinates.
    // This layout is used by reorder() to transform between MMA accumulator layout
    // and the 2D block store layout expected by the hardware copy atoms.
    using AccTVLayout = decltype(thr_mma.partition_sg_fragment_C(gCD).tv_layout());
    auto cd_compute_tv = make_layout(get<0>(AccTVLayout{}),
                                     sg_v_coord(_,_,_,_0{},_0{}));

    constexpr auto EpiTilesM = size<2>(gCD_epi);
    constexpr auto EpiTilesN = size<3>(gCD_epi);

    //
    // Identity fast path: when the epilogue is D = Acc (alpha == 1, beta == 0),
    // skip all callback overhead and directly reorder + store.
    // reorder() handles both type conversion and layout transformation.
    //
    // NOTE: We deliberately avoid using recast<Array<ElementD, N>>(accumulator) here.
    //   recast() calls recast_ptr() which internally uses reinterpret_cast to convert
    //   between unrelated pointer types (e.g. float* → half_t*).  Dereferencing the
    //   resulting pointer violates the C++ strict aliasing rule ([basic.lval] p11),
    //   which states that accessing an object through a glvalue of an incompatible type
    //   is undefined behavior.  Compilers may exploit this rule for optimizations,
    //   leading to miscompilation in practice.
    //   See: https://en.cppreference.com/w/cpp/language/reinterpret_cast#Type_aliasing
    //
    //   Instead, we perform element-wise conversion via NumericConverter, which also
    //   guarantees single-step rounding (avoids double-rounding through reorder's
    //   hardware path for narrow types like e4m3).
    //
    if constexpr (has_is_identity<FusionCallbacks>::value) {
      if (fusion_callbacks.is_identity()) {
        auto tDrD_compute_wi = make_fragment_like<ElementD>(tiled_acc(_,_0{},_0{}));
        auto tDrD_compute = make_subgroup_tensor(tDrD_compute_wi, cd_compute_tv);

        static constexpr auto RoundStyle = ThreadEpilogueOp::RoundStyle;
        NumericConverter<ElementD, typename Accumulator::element_type, RoundStyle> convert_output{};

        static_assert(EpiTilesM == size<1>(tiled_acc), "EpiTilesM must match the number of epilogue tiles in the M dimension");
        static_assert(EpiTilesN == size<2>(tiled_acc), "EpiTilesN must match the number of epilogue tiles in the N dimension");

        CUTLASS_PRAGMA_UNROLL
        for (int epi_m = 0; epi_m < EpiTilesM; epi_m++) {
          CUTLASS_PRAGMA_UNROLL
          for (int epi_n = 0; epi_n < EpiTilesN; epi_n++) {
            CUTLASS_PRAGMA_UNROLL
            for (int epi_v = 0; epi_v < size<0>(tiled_acc); ++epi_v) {
              tDrD_compute(epi_v) = convert_output(tiled_acc(epi_v, epi_m, epi_n));
            }

            if constexpr (is_destination_supported) {
              reorder(tDrD_compute, tDrD);
              copy(copy_d, tDrD, tDgD(_,_,_,epi_m,epi_n));
            }
          }
        }
        return;
      }
    }

    //
    // Full epilogue path: C load, fusion callbacks, compute, and D store.
    //

    bool is_C_load_needed = is_source_supported && fusion_callbacks.is_C_load_needed();

    // Prepare C load copy objects.
    auto copy_c = make_block_2d_copy(ActualGmemTiledCopyC{}, params.mC(_,_,batch_idx));
    auto thr_copy_c = copy_c.get_slice(wi_idx);
    auto tCgC = thr_copy_c.partition_S(gCD_epi);                                        // (atom_v,atom_m,atom_n,epi_m,epi_n)
    auto tCrC = thr_copy_c.partition_sg_fragment_D(gCD_epi(_,_,0,0));                   // (atom_v,atom_m,atom_n)

    auto tCrC_compute_wi = make_fragment_like<NonVoidElementC>(tiled_acc(_,_0{},_0{}));
    auto tCrC_compute = make_subgroup_tensor(tCrC_compute_wi, cd_compute_tv);           // (mma_v,mma_m,mma_n)

    // If the C load will be skipped (e.g. beta == 0 or nullptr C with beta == 0),
    // explicitly zero the per-WI fragment so the EVT compute step sees defined
    // zeros instead of uninitialized register contents (which can encode NaN
    // and poison `homogeneous_multiply_add(beta, source, alpha, acc)` with
    // 0 * NaN = NaN). We zero the underlying rmem fragment directly to avoid
    // walking a SubgroupTensor's TV layout, which can have a logical size larger
    // than the per-WI engine and would corrupt unrelated registers.
    if (!is_C_load_needed) {
      // Not cute::clear(): for sub-dword ElementC (e.g. bfloat16_t) IGC coalesces the
      // zero-fill into a dword-typed vISA alias over a word-aligned decl, which the
      // finalizer rejects ("base variable must be at least type-aligned to this variable").
      CUTE_NO_UNROLL
      for (int i = 0; i < cute::size(tCrC_compute_wi); ++i) {
        tCrC_compute_wi(i) = NonVoidElementC(0);
      }
    }

    // Calculate residues for boundary checks.
    auto residue_gCD    = MN - gCD(_0{});                                               // (res_m, res_n)
    auto residue_tCDgCD = MN - tCDgCD(_0{});                                            // (res_m, res_n)

    // Set up fusion visitor callbacks.
    constexpr bool RefSrc = true;
    auto cst_args = cutlass::epilogue::fusion::detail::ConsumerStoreArgs {
        problem_shape_mnkl,
        WGTileMNK{},
        tile_coord_mnkl,
        TiledMMA{},
        epilogue_tile,
        copy_d,
        gCD,
        residue_gCD,
        tDgD,
        residue_tCDgCD,
        tCrC_compute,
        thread_idx,
    };
    auto cst_callbacks = fusion_callbacks.template get_consumer_store_callbacks<RefSrc>(cst_args);

    // Recast accumulator as arrays for vectorized visitor operations.
    using ElementAccumulator = typename Accumulator::element_type;
    constexpr int ComputeVectorLen = size<0>(Accumulator{});
    auto tiled_acc_v = recast<Array<ElementAccumulator, ComputeVectorLen>>(tiled_acc);

    // Create D subgroup fragments for epilogue compute.
    //
    // NOTE: the visit() results live in their own array of FragmentVisit and are
    //   copied element-wise into tDrD_compute_wi, instead of being written through
    //   recast<FragmentVisit>(tDrD_compute_wi) and read back element-wise by
    //   reorder().  That type-punned write/read pair is the pattern removed from the
    //   identity path above; IGC dropped the visit() stores for some tiles (e.g. a
    //   4x16 subgroup tile with a 16-bit D), so reorder() stored zeros.
    using FragmentVisit = decltype(cst_callbacks.visit(tiled_acc_v(0), 0, 0, 0));
    using ElementVisit = typename FragmentVisit::Element;
    constexpr int VisitFrags = size<0>(tiled_acc_v);
    static_assert(FragmentVisit::kElements == ComputeVectorLen,
                  "visit() must return one element per accumulator element");
    static_assert(VisitFrags * ComputeVectorLen == size<0>(tiled_acc),
                  "visit fragments must cover the epilogue tile");
    auto tDrD_compute_wi = make_fragment_like<ElementVisit>(tiled_acc(_,_0{},_0{}));
    auto tDrD_compute = make_subgroup_tensor(tDrD_compute_wi, cd_compute_tv);           // (mma_v,mma_m,mma_n)
    auto tDrD_visit = make_tensor<FragmentVisit>(Int<VisitFrags>{});                    // (epi_v), owns the storage
    // reduce() takes its VTensor argument by value, so a callback that mutates
    // visit_results in place (e.g. a running reduction across epi_m/epi_n) must write
    // through a non-owning view of tDrD_visit's storage, not a copy of it; otherwise the
    // mutation is lost and the D store below reads the unreduced values.
    auto tDrD_visit_view = make_tensor(tDrD_visit.data(), tDrD_visit.layout());         // (epi_v), aliases tDrD_visit

    // Epilogue tile loops with fusion callbacks.
    cst_callbacks.begin();

    CUTLASS_PRAGMA_UNROLL
    for (int epi_m = 0; epi_m < EpiTilesM; epi_m++) {
      CUTLASS_PRAGMA_UNROLL
      for (int epi_n = 0; epi_n < EpiTilesN; epi_n++) {
        cst_callbacks.begin_loop(epi_m, epi_n);

        // Load C and reorder to compute layout.
        if constexpr (is_source_supported) {
          if (is_C_load_needed) {
            copy(copy_c, tCgC(_,_,_,epi_m,epi_n), tCrC);
            reorder(tCrC, tCrC_compute);
          }
        }

        cst_callbacks.previsit(epi_m, epi_n, 0, is_C_load_needed);

        // Apply epilogue compute via visitor, one vector at a time.
        CUTLASS_PRAGMA_UNROLL
        for (int epi_v = 0; epi_v < VisitFrags; ++epi_v) {
          tDrD_visit(epi_v) = cst_callbacks.visit(tiled_acc_v(epi_v, epi_m, epi_n),
                                                  epi_v, epi_m, epi_n);
        }

        bool last_epi = (epi_m == EpiTilesM - 1) && (epi_n == EpiTilesN - 1);
        cst_callbacks.reduce(nullptr, [=]{}, epi_m, epi_n, last_epi, tDrD_visit_view);

        // Reorder D (type conversion + layout) and store. tDrD_compute is otherwise unused
        // when ElementD is void (no D to materialize), so the copy that feeds it is skipped
        // too -- nothing would read it.
        if constexpr (is_destination_supported) {
          // tiled_acc_v(epi_v) holds accumulator elements [epi_v*ComputeVectorLen,
          // +ComputeVectorLen) of tiled_acc(_,epi_m,epi_n), so element i of visit result
          // epi_v is D element epi_v*ComputeVectorLen + i.
          CUTLASS_PRAGMA_UNROLL
          for (int epi_v = 0; epi_v < VisitFrags; ++epi_v) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < ComputeVectorLen; ++i) {
              tDrD_compute(epi_v * ComputeVectorLen + i) = tDrD_visit(epi_v)[i];
            }
          }
          reorder(tDrD_compute, tDrD);
          copy(copy_d, tDrD, tDgD(_,_,_,epi_m,epi_n));
        }

        cst_callbacks.end_loop(epi_m, epi_n);
      }
    }

    cst_callbacks.end();
  }

private:
  Params const& params;
  FusionCallbacks fusion_callbacks;
};


/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace collective
} // namespace epilogue
} // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////
