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
    \brief The Xe MoE greedy grouped-GEMM kernel: the tile scheduler's loop, the current
           expert's operand tensors (CollectiveMainloop::make_operands, CollectiveEpilogue::make_D),
           and one CollectiveMainloop call per tile, picked by the tile's height
           (XeMoeGreedyTileKind::kLarge or ::kSmall).

    Follows the GemmUniversal kernel protocol with one deviation: the decode-plan scheduler's
    shared-memory footprint depends on the runtime expert count, so SharedStorageSize is not a
    compile-time constant. shared_storage_size(Arguments) is the host-callable equivalent; see
    its doc comment.

    The kernel keeps its own template parameters (Mainloop, StorePolicy, the copies, layouts,
    tiles and element types) rather than taking the collectives as template parameters: the
    large, large-deferred and small tiles need three distinct CollectiveMma types built from
    one Mainloop and one StorePolicy, so building them inside the kernel (CollectiveMainloopLarge
    / CollectiveMainloopLargeDeferred / CollectiveMainloopSmall / CollectiveEpilogue below) keeps
    the example's kernel type definition short.
*/
#pragma once

#include <cstdint>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/util/compat.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/trace.h"
#include "cutlass/gpu_generics.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"
#include "cutlass/gemm/collective/xe_moe_mainloop.hpp"
#include "cutlass/gemm/collective/xe_moe_mma.hpp"
#include "cutlass/gemm/kernel/xe_tile_scheduler_moe_greedy.hpp"
#include "cutlass/epilogue/collective/xe_moe_store_epilogue.hpp"

namespace cutlass::gemm::kernel {

using namespace cute;
using cutlass::gemm::collective::XeTiledMmaShape;

// The kernel's problem shape: num_experts/N/K and the device row counts per expert. A plain
// struct, not a cute tuple, because rows_per_expert is a device pointer the tuple shape
// conventions (M, N, K, L) have no slot for.
struct XeMoeGreedyProblemShape {
  int32_t num_experts = 0;
  int32_t N = 0;
  int32_t K = 0;
  const int32_t *rows_per_expert = nullptr;
};

// The greedy MoE GEMM kernel. Mainloop: MainloopXeMoeGreedy instance (dispatch_policy.hpp),
// read here only for its scale shape (kPlain/kGroupN/kGroupK/kBlockFp8); the kernel rebuilds
// the three tile kinds' own dispatch policies from it (CollectiveMainloop* below), filled in
// with the TilePolicy, GmemTiledCopyD, ElementS and ScaleMma those collectives need.
// StorePolicy: the D store policy (XeMoeStorePolicy): Defer opts the large tile into parking
// its accumulator across the tile boundary (XeMoeDeferredStore); InPlace / ScalesAhead are
// the mxfp4 tweaks, applied to every tile. TiledMmaLarge / TiledMmaSmall: this kernel's two
// tile heights (XeMoeGreedyTileScheduler picks per expert).
// The element types come from the pointers; ElementS is the scale element (unread when
// Mainloop::kPlain).
template <class Mainloop, class StorePolicy, class GmemTiledCopyA,
          class GmemTiledCopyB, class GmemTiledCopyD, class LayoutA, class LayoutB, class LayoutD,
          class TiledMmaLarge, class TiledMmaSmall, class ElementA, class ElementB, class ElementS,
          class ElementD>
struct XeMoeGemmGreedy {
  static constexpr int32_t kLargeM = XeTiledMmaShape<TiledMmaLarge>::BLK_M;
  static constexpr int32_t kSmallM = XeTiledMmaShape<TiledMmaSmall>::BLK_M;
  static constexpr int32_t kBlockN = XeTiledMmaShape<TiledMmaLarge>::BLK_N;
  static_assert(kBlockN == XeTiledMmaShape<TiledMmaSmall>::BLK_N,
                "XeMoeGemmGreedy: the large and small tiles share one N-tile width");
  // The threads per workgroup, for the decode plan's subgroup count and the launch block shape.
  static constexpr int32_t kThreads = size(typename TiledMmaLarge::ThrLayoutVMNK{});
  static_assert(kThreads == size(typename TiledMmaSmall::ThrLayoutVMNK{}),
                "XeMoeGemmGreedy: the large and small tiles share one workgroup thread count");
  static constexpr int32_t kSubgroups = kThreads / intel::_SGSize::value;

  // Every tile of this kernel shares the host's InPlace / ScalesAhead tweaks (mxfp4 only) and
  // one scale geometry (the large tile's, ScaleMma below); Defer applies to the large tile
  // alone (CollectiveMainloopLargeDeferred).
  using TilePolicyLarge = cutlass::gemm::XeMoeTilePolicy<StorePolicy::kInPlace, StorePolicy::kScalesAhead, false>;
  using TilePolicyLargeDeferred =
      cutlass::gemm::XeMoeTilePolicy<StorePolicy::kInPlace, StorePolicy::kScalesAhead, true>;
  using TilePolicySmall = TilePolicyLarge;   // the small tile never defers
  using ScaleMma = TiledMmaLarge;            // every tile's scale surfaces are sized from the large tile

  using MainloopDispatchLarge = cutlass::gemm::MainloopXeMoeGreedy<Mainloop::kPlain, Mainloop::kGroupN,
                                                                    Mainloop::kGroupK, Mainloop::kBlockFp8,
                                                                    TilePolicyLarge, GmemTiledCopyD, ElementS, ScaleMma>;
  using MainloopDispatchLargeDeferred =
      cutlass::gemm::MainloopXeMoeGreedy<Mainloop::kPlain, Mainloop::kGroupN, Mainloop::kGroupK, Mainloop::kBlockFp8,
                                         TilePolicyLargeDeferred, GmemTiledCopyD, ElementS, ScaleMma>;
  using MainloopDispatchSmall = cutlass::gemm::MainloopXeMoeGreedy<Mainloop::kPlain, Mainloop::kGroupN,
                                                                    Mainloop::kGroupK, Mainloop::kBlockFp8,
                                                                    TilePolicySmall, GmemTiledCopyD, ElementS, ScaleMma>;

  using CollectiveMainloopLarge =
      cutlass::gemm::collective::CollectiveMma<MainloopDispatchLarge, decltype(TiledMmaLarge{}.tile_mnk()),
                                               ElementA, LayoutA, ElementB, LayoutB, TiledMmaLarge, GmemTiledCopyA,
                                               void, void, void, GmemTiledCopyB, void, void, void>;
  using CollectiveMainloopLargeDeferred =
      cutlass::gemm::collective::CollectiveMma<MainloopDispatchLargeDeferred, decltype(TiledMmaLarge{}.tile_mnk()),
                                               ElementA, LayoutA, ElementB, LayoutB, TiledMmaLarge, GmemTiledCopyA,
                                               void, void, void, GmemTiledCopyB, void, void, void>;
  using CollectiveMainloopSmall =
      cutlass::gemm::collective::CollectiveMma<MainloopDispatchSmall, decltype(TiledMmaSmall{}.tile_mnk()),
                                               ElementA, LayoutA, ElementB, LayoutB, TiledMmaSmall, GmemTiledCopyA,
                                               void, void, void, GmemTiledCopyB, void, void, void>;
  // The canonical mainloop collective: Arguments/Params are identical types across the three
  // tile kinds above (none of their fields depend on TiledMma or TilePolicy), so the kernel
  // builds one Params and reuses it for every tile kind instead of building it three times.
  using CollectiveMainloop = CollectiveMainloopLarge;

  using CollectiveEpilogue =
      cutlass::epilogue::collective::CollectiveEpilogue<StorePolicy, ElementD, LayoutD, GmemTiledCopyD,
                                                         TiledMmaLarge, TiledMmaSmall>;

  using Scheduler = XeMoeGreedyTileScheduler<kBlockN, kLargeM, kSmallM, kSubgroups,
                                             /*TrustHostDivmods=*/!Mainloop::kPlain,
                                             CollectiveMainloop::Scales::kScaleAlign>;
  static constexpr bool kDeferLarge = StorePolicy::kDefer;
  using Store = typename CollectiveEpilogue::Store;

  // Host-side arguments: the problem shape, the mainloop's and epilogue's own Arguments, and
  // the scheduler policy (use_decode_plan, work_stealing, tile_counter, sm_count) the kernel
  // itself owns.
  struct Arguments {
    XeMoeGreedyProblemShape problem_shape{};
    typename CollectiveMainloop::Arguments mainloop{};
    typename CollectiveEpilogue::Arguments epilogue{};
    bool use_decode_plan = false;   // ignored when work_stealing (both use the scratch SLM)
    bool work_stealing = false;     // the atomic tile handout instead of the grid stride
    int32_t *tile_counter = nullptr;
    int sm_count = 0;
  };

  // Device-ready arguments: the collectives' own Params, plus the host's FastDivmods
  // (precomputed once per launch) and the scheduler fields.
  struct Params {
    XeMoeGreedyProblemShape problem_shape{};
    typename CollectiveMainloop::Params mainloop{};
    typename CollectiveEpilogue::Params epilogue{};
    XeMoeGreedyDivmods divmods{};
    bool use_decode_plan = false;
    bool work_stealing = false;
    int32_t *tile_counter = nullptr;
    int sm_count = 0;
  };

  static Params to_underlying_arguments(Arguments const &args, void *workspace = nullptr) {
    return Params{args.problem_shape,
                  CollectiveMainloop::to_underlying_arguments(args.problem_shape, args.mainloop, workspace),
                  CollectiveEpilogue::to_underlying_arguments(args.problem_shape, args.epilogue, workspace),
                  XeMoeGreedyDivmods{cutlass::FastDivmod(ceil_div(args.problem_shape.N, kBlockN))},
                  args.use_decode_plan, args.work_stealing, args.tile_counter, args.sm_count};
  }

  // Problem checks the kernel itself relies on (num_experts > 0, a device rows_per_expert
  // array, and a tile counter when work stealing claims tiles through it), plus every check
  // the mainloop and the epilogue make of their own Arguments.
  static bool can_implement(Arguments const &args) {
    bool implementable = args.problem_shape.num_experts > 0 && args.problem_shape.rows_per_expert != nullptr;
    if (args.work_stealing) {
      implementable = implementable && args.tile_counter != nullptr;
    }
    if (!implementable) {
      CUTLASS_TRACE_HOST("  CAN IMPLEMENT: XeMoeGemmGreedy needs num_experts > 0, a device rows_per_expert "
                        "array, and a tile_counter when work_stealing is set.\n");
    }
    implementable = implementable && CollectiveMainloop::can_implement(args.problem_shape, args.mainloop);
    implementable = implementable && CollectiveEpilogue::can_implement(args.problem_shape, args.epilogue);
    return implementable;
  }

  // One workgroup per subgroup grid; sm_count workgroups, the scheduler's persistent-kernel
  // grid stride (or work-stealing claim) covers every tile regardless of grid size.
  static dim3 get_grid_shape(Params const &params) {
    return dim3(static_cast<unsigned>(cute::max(params.sm_count, 1)), 1, 1);
  }

  static dim3 get_block_shape() { return dim3(static_cast<unsigned>(kThreads), 1, 1); }

  // Work stealing claims its tiles through the scratch SLM, so it never builds the decode plan.
  static CUTLASS_HOST_DEVICE bool builds_decode_plan(bool use_decode_plan, bool work_stealing) {
    return use_decode_plan && !work_stealing;
  }

  static CUTLASS_HOST_DEVICE bool builds_decode_plan(Arguments const &args) {
    return builds_decode_plan(args.use_decode_plan, args.work_stealing);
  }

  // Deviation from the GemmUniversal protocol's compile-time SharedStorageSize: the decode
  // plan is 3 arrays of (num_experts + 1) words plus 3 * kSubgroups chunk-total words, sized
  // from the runtime expert count. Callers size their SLM allocation from this, not a
  // constant. Without the plan: the kXeMoeGreedyClaimWords work-stealing claim words.
  static std::size_t shared_storage_size(Arguments const &args) {
    if (!builds_decode_plan(args)) {
      return kXeMoeGreedyClaimWords * sizeof(int32_t);
    }
    return std::size_t(3 * (args.problem_shape.num_experts + 1) + 3 * kSubgroups) * sizeof(int32_t);
  }

  CUTE_DEVICE void operator()(Params const &params, char *smem) const {
    int32_t *scratch = reinterpret_cast<int32_t *>(smem);
    Scheduler scheduler(params.problem_shape.rows_per_expert, params.problem_shape.num_experts,
                       params.problem_shape.N, builds_decode_plan(params.use_decode_plan, params.work_stealing),
                       scratch, params.divmods, XeMoeGreedySchedule{params.tile_counter, params.work_stealing});

    // Only to give A / B / D / scales their types before the tile loop: current_expert_ starts
    // at -1 (XeMoeGreedyTileScheduler), so the first tile's work.expert_changed is always true
    // and these get overwritten, for the real expert and row offset, before anything reads them.
    auto operands = CollectiveMainloop{}.make_operands(params.mainloop, 0, kLargeM, 0, 0);
    auto A = cute::get<0>(operands);
    auto B = cute::get<1>(operands);
    auto scales = cute::get<2>(operands);
    auto D = CollectiveEpilogue{}.make_D(params.epilogue, 0, kLargeM);

    Store store{};

    for (XeMoeGreedyWork work = scheduler.initial_work(); work.valid; work = scheduler.next_work()) {
      if (work.expert_changed) {
        auto expert_operands =
            CollectiveMainloop{}.make_operands(params.mainloop, work.row_offset, work.rows, work.expert,
                                               work.scale_row_offset);
        A = cute::get<0>(expert_operands);
        B = cute::get<1>(expert_operands);
        scales = cute::get<2>(expert_operands);
        D = CollectiveEpilogue{}.make_D(params.epilogue, work.row_offset, work.rows);
      }
      const auto tile_coord = make_coord(work.m_offset, work.n_tile, _, 0);
      if constexpr (kDeferLarge) {
        if (work.tile_kind != XeMoeGreedyTileKind::kLarge) {
          store.template flush<GmemTiledCopyD>(TiledMmaLarge{});
        }
      }
      if (work.tile_kind == XeMoeGreedyTileKind::kLarge) {
        if constexpr (kDeferLarge) {
          CollectiveMainloopLargeDeferred{}(A, B, scales, D, tile_coord, TiledMmaLarge{}, store);
        } else {
          CollectiveMainloopLarge{}(A, B, scales, D, tile_coord, TiledMmaLarge{}, store);
        }
      } else {
        CollectiveMainloopSmall{}(A, B, scales, D, tile_coord, TiledMmaSmall{}, store);
      }
    }
    scheduler.release_tile_counter();
    if constexpr (kDeferLarge) {   // the last parked tile
      store.template flush<GmemTiledCopyD>(TiledMmaLarge{});
    }
  }
};

} // namespace cutlass::gemm::kernel
