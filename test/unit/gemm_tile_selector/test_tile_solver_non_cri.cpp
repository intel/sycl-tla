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
    \brief Host-only tests of the non-CRI gate (gemm_solver.hpp kTileSolverTarget): on a build for
    another device every choice of
    built-in tile solver, a per-call one included, is off, and so is the tile selector hook. Its own
    executable: the gate is fixed per build.
*/

// A BMG build: SYCL_INTEL_TARGET defined, __SYCL_TARGET_INTEL_GPU_CRI__ not, and gemm_solver.hpp
// included before cutlass/cutlass.h (the gate must not depend on the include order).
#undef __SYCL_TARGET_INTEL_GPU_CRI__
#undef SYCL_INTEL_TARGET
#define SYCL_INTEL_TARGET 1

#include <vector>

#include <gtest/gtest.h>

#include "gemm/runner/gemm_solver.hpp"
#include "gemm/runner/gemm_tile_list.hpp"
#include "gemm/runner/gemm_tile_selector.hpp"
#include "test_device.hpp"
#include "test_env.hpp"

namespace {

using cutlass::apps::gemm::GemmTileSolver;
using cutlass::apps::gemm::kTileSelectDeclined;
using cutlass::apps::gemm::TileCandidate;
using cutlass::apps::gemm::test::set_env;
using cutlass::apps::gemm::test::unset_env;
using cutlass::apps::gemm::TileQuery;
using cutlass::apps::gemm::detail::kTileSelectorEnv;
using cutlass::apps::gemm::detail::TileSelection;
using cutlass::apps::gemm::detail::TileSelectorSettings;

constexpr GemmTileSolver kEveryChoice[] = {GemmTileSolver::kDefault, GemmTileSolver::kHybrid,
                                           GemmTileSolver::kLearnedModel, GemmTileSolver::kCostModel,
                                           GemmTileSolver::kOff};

struct Entry {
  cutlass::benchmark::TileGeom geom;
  bool is_default;
};
#define NON_CRI_TEST_TILE(wm, wn, wk, sm, sn, gs, is_default) {{wm, wn, wk, sm, sn, 0, gs}, is_default},
std::vector<Entry> const kBf16 = {GEMM_TILES_BF16(NON_CRI_TEST_TILE)};
#undef NON_CRI_TEST_TILE

std::vector<TileCandidate> bf16_tiles() {
  std::vector<TileCandidate> tiles;
  for (Entry const &e : kBf16)
    tiles.push_back({e.geom.wg_m, e.geom.wg_n, e.geom.wg_k, e.geom.sg_m, e.geom.sg_n, e.geom.group_size, nullptr});
  return tiles;
}

}  // namespace

// Every choice resolves to kOff, and the hook's entry point declines it.
TEST(GemmTileSolverNonCri, EveryChoiceIsOff) {
  EXPECT_FALSE(cutlass::benchmark::kTileSolverTarget);
  std::vector<TileCandidate> const tiles = bf16_tiles();
  TileQuery q{};
  q.gemm_type = "GemmBF16_RRR";
  q.m = q.n = q.k = 4096;
  q.batch = 1;
  cutlass::apps::gemm::test::describe_test_device(q);
  for (GemmTileSolver s : kEveryChoice) {
    EXPECT_EQ(cutlass::benchmark::resolve_tile_solver(s), GemmTileSolver::kOff) << int(s);
    EXPECT_EQ(cutlass::benchmark::built_in_tile_solver(s), nullptr) << int(s);
    EXPECT_STREQ(cutlass::benchmark::tile_solver_name(s), "off") << int(s);
    int index = -1;
    EXPECT_EQ(cutlass::benchmark::built_in_select_tile(&q, tiles.data(), int(tiles.size()), &index,
                                                       nullptr, nullptr, s),
              kTileSelectDeclined)
        << int(s);
    EXPECT_EQ(index, -1);
  }
}

// The hook is off (launches run exactly as without it) whatever the variable names, and a
// per-call choice through it gets the built-in (default) tile.
TEST(GemmTileSolverNonCri, TheHookIsOff) {
  unset_env(kTileSelectorEnv);
  unset_env("CUTLASS_GEMM_TILE_SELECTOR_VERBOSE");
  unset_env("CUTLASS_GEMM_DISABLE_TILE_SOLVER");
  for (char const *value :
       {static_cast<char const *>(nullptr), "hybrid", "model", "cost-model", "off", "other"}) {
    if (value) {
      set_env(kTileSelectorEnv, value);
    }
    testing::internal::CaptureStderr();
    TileSelectorSettings const settings = TileSelectorSettings::from_env();
    testing::internal::GetCapturedStderr();
    unset_env(kTileSelectorEnv);
    EXPECT_FALSE(settings.built_in_model) << (value ? value : "(unset)");
    EXPECT_FALSE(TileSelection(settings).enabled()) << (value ? value : "(unset)");
  }

  TileSelection selection(TileSelectorSettings{/*verbose=*/true});
  constexpr int kBuiltIn = 3;
  for (GemmTileSolver s : kEveryChoice) {
    testing::internal::CaptureStderr();
    int const chosen = selection.choose(
        "GemmBF16_RRR", 64, 4096, 4096, 1, 0, 0, -1, bf16_tiles,
        cutlass::apps::gemm::test::describe_test_device,
        [] { return kBuiltIn; }, s);
    testing::internal::GetCapturedStderr();
    EXPECT_EQ(chosen, kBuiltIn) << int(s);
  }
}

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
