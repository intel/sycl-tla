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
/*! \file
    \brief Options accepted by the Xe GEMM launch API.

    Split out of gemm_launch.hpp so the registry (gemm_registry.hpp) can name this type
    without pulling in any CUTLASS device headers.
*/

#pragma once

#include <climits>
#include <cstddef>

namespace cutlass::apps::gemm {

/// `GemmLaunchOptions::log2_swizzle`'s default: "the launcher resolves it" (from the tile solver's
/// own pick), distinct from an explicit 0 ("force the plain row-by-row launch order"). Out of the
/// `[-kMaxLog2Swizzle, kMaxLog2Swizzle]` range any real order uses, so it can never collide with one.
inline constexpr int kLog2SwizzleAuto = INT_MIN;

/// Pins the solver to one workgroup/subgroup tile instead of letting it pick. A negative
/// field means "don't care". Left at all-`-1` (inactive), `gemm_launch()` picks the tile
/// itself, same as always; once any tile dimension is set, the solver only considers
/// configurations matching every field that is, falling back to a 256x256 workgroup tile with
/// a 4x8 subgroup layout (wg_m=256, wg_n=256, sg_m=64, sg_n=32) if nothing compiled for the
/// type matches the request, and failing the call if even that default isn't compiled either
/// -- an explicit tile request never silently falls back to the solver. `group_size` alone
/// names no tile: the solver still picks, among the tiles of that block-scaling group size, and fails the call (kErrorNotSupported) when no compiled tile has that group size.
struct GemmTileOverride {
  int wg_m = -1, wg_n = -1, wg_k = -1;
  int sg_m = -1, sg_n = -1;
  int group_size = -1;

  /// True once a tile dimension has been set, i.e. the caller wants a specific tile rather
  /// than letting the solver pick. A group-size-only override (no dimension set) still goes
  /// through the solver (see gemm_launch.hpp), so it is deliberately not "active" here.
  bool names_geometry() const {
    return wg_m >= 0 || wg_n >= 0 || wg_k >= 0 || sg_m >= 0 || sg_n >= 0;
  }
};

/// Which built-in tile solver picks an unpinned tile (gemm_solver.hpp built_in_tile_solver()).
/// kDefault (the call names no solver): CUTLASS_GEMM_TILE_SELECTOR if it is set ("hybrid", "model",
/// "cost-model" or "off"), else kHybrid. Any other value is this call's own choice, which wins
/// over the variable. An explicit
/// tile (GemmLaunchOptions::tile) wins over all of them.
enum class GemmTileSolver {
  kDefault,
  /// The learned model, running the cost model's pick when it predicts that pick within
  /// gemm_solver.hpp's kCostModelMargin of its own or when N is narrow and the learned pick is
  /// mostly padding (NarrowNGate); the cost model alone for a problem or tile the learned model
  /// was not trained on.
  kHybrid,
  /// The learned model alone (gemm_tile_nn.hpp).
  kLearnedModel,
  /// The cost-model solver alone (gemm_tile_solver.hpp).
  kCostModel,
  /// No solver: the type's default tile.
  kOff,
};

/// Everything a launch needs beyond the operands and the problem shape. All defaults give
/// the common case: a single non-batched GEMM computing D = A * B.
struct GemmLaunchOptions {
  /// Batch count (the L mode of the problem shape).
  int l = 1;

  /// Epilogue scalars: D = alpha * (A * B) + beta * C.
  float alpha = 1.0f;
  float beta = 0.0f;

  /// Source operand for the beta term. Leave null (with beta == 0) when there is none.
  void const *c = nullptr;

  /// Size of the caller-provided `workspace` buffer, in bytes. Only consulted when a
  /// workspace pointer is passed; the launch fails if it is smaller than required.
  size_t workspace_bytes = 0;

  /// Number of Xe cores to schedule over. 0 queries the device.
  int sm_count = 0;
  int device_id = 0;

  /// Wait for the kernel to finish before returning. Off by default so callers can
  /// pipeline; the SYCL queue orders the launch against their own work either way. A
  /// launch that allocates its own workspace always waits, since that buffer is freed
  /// when the call returns.
  bool synchronize = false;

  /// Explicit tile pin. Inactive by default, which lets the solver in gemm_solver.hpp
  /// choose the tile as it always has.
  GemmTileOverride tile = {};

  /// Which solver picks the tile when `tile` names none (see GemmTileSolver).
  GemmTileSolver tile_solver = GemmTileSolver::kDefault;

  /// Strip order of the work-groups: `kLog2SwizzleAuto` (default) lets the by-name launcher resolve it
  /// from the solver's choice (a launch through a compiled configuration type runs the plain order
  /// then); 0 forces the plain order the grid launches in; s > 0 forces strips of 1 << s M tiles
  /// walked across N; s < 0 forces strips of 1 << -s N tiles walked down M. A caller forcing a
  /// nonzero value outside `[-kMaxLog2Swizzle, kMaxLog2Swizzle]` fails the call. A batched
  /// problem takes the order of a single GEMM of its M x N x K, applied to every batch slice.
  int log2_swizzle = kLog2SwizzleAuto;
};

} // namespace cutlass::apps::gemm
