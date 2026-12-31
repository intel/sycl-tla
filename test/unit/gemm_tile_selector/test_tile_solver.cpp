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
    \brief Host-only tests of the TileSolver interface (gemm/runner/gemm_tile_solve.hpp): the cost
    model and the learned model behind it, the hybrid composed from them, the solver flag and the
    per-call choice, and the routing of what the learned model was not trained on to the cost model.
*/

#include <cstdlib>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "gemm/runner/gemm_solver.hpp"
#include "gemm/runner/gemm_tile_list.hpp"
#include "gemm/runner/gemm_tile_selector.hpp"
#include "test_device.hpp"
#include "test_env.hpp"

namespace {

using cutlass::apps::gemm::CostModelTileSolver;
using cutlass::apps::gemm::GemmTileSolver;
using cutlass::apps::gemm::LearnedTileSolver;
using cutlass::apps::gemm::NarrowNGate;
using cutlass::apps::gemm::TileCandidate;
using cutlass::apps::gemm::TileDevice;
using cutlass::apps::gemm::TilePick;
using cutlass::apps::gemm::TileProblem;
using cutlass::apps::gemm::TileSolver;
using cutlass::apps::gemm::test::describe_test_device;
using cutlass::apps::gemm::test::test_device;
using cutlass::apps::gemm::test::unset_env;
using cutlass::benchmark::built_in_tile_solver;
using cutlass::benchmark::kTileSolverTarget;
namespace tile_solver = cutlass::benchmark::tile_solver;

#define TILE_SOLVER_TEST_TILE(wm, wn, wk, sm, sn, gs, is_default) {wm, wn, wk, sm, sn, gs, nullptr},
struct TypeTiles {
  char const *type;
  std::vector<TileCandidate> tiles;
};
std::vector<TypeTiles> const &all_types() {
  static std::vector<TypeTiles> const kTypes = {
      {"GemmBF16_RRR", {GEMM_TILES_BF16(TILE_SOLVER_TEST_TILE)}},
      {"GemmFP16_RRR", {GEMM_TILES_FP16(TILE_SOLVER_TEST_TILE)}},
      {"GemmFP32_RRR", {GEMM_TILES_FP32(TILE_SOLVER_TEST_TILE)}},
      {"GemmTF32_RRR", {GEMM_TILES_TF32(TILE_SOLVER_TEST_TILE)}},
      {"GemmE4M3_RRR", {GEMM_TILES_E4M3(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE4M3_RRR", {GEMM_TILES_MX_E4M3(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE2M1_RCR", {GEMM_TILES_MX_E2M1(TILE_SOLVER_TEST_TILE)}},
      {"GemmE5M2_RRR", {GEMM_TILES_E5M2(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE5M2_RRR", {GEMM_TILES_MX_E5M2(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE4M3ScalarScaleA_RRR", {GEMM_TILES_MX_E4M3_SSA(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE2M1ScalarScaleA_RCR", {GEMM_TILES_MX_E2M1_SSA(TILE_SOLVER_TEST_TILE)}},
      {"GemmMxE5M2ScalarScaleA_RRR", {GEMM_TILES_MX_E5M2_SSA(TILE_SOLVER_TEST_TILE)}},
  };
  return kTypes;
}
#undef TILE_SOLVER_TEST_TILE

TileProblem problem_of(char const *type, int64_t m, int64_t n, int64_t k) {
  TileProblem p;
  p.gemm_type = type;
  p.m = m;
  p.n = n;
  p.k = k;
  return p;
}

template <class F>
void for_each_grid_problem(F &&f) {
  for (TypeTiles const &t : all_types())
    for (int m : {1, 4, 16, 64, 200, 1024, 4096, 16384})
      for (int n : {384, 2560, 8192, 32768})
        for (int k : {256, 1024, 5120, 16384}) f(t, problem_of(t.type, m, n, k));
}

int cost_model_list_pick(TypeTiles const &t, TileProblem const &p) {
  tile_solver::Selection sel;
  if (!tile_solver::select_tile(tile_solver::dtype_of_type(t.type), p.m, p.n, p.k, test_device(), &sel)) {
    return -1;
  }
  for (size_t i = 0; i < t.tiles.size(); ++i)
    if (t.tiles[i].wg_m == sel.tile.wg_m && t.tiles[i].wg_n == sel.tile.wg_n && t.tiles[i].wg_k == sel.tile.wg_k &&
        t.tiles[i].sg_m == sel.tile.sg_m && t.tiles[i].sg_n == sel.tile.sg_n &&
        t.tiles[i].group_size == sel.tile.group_size) {
      return int(i);
    }
  return -1;
}

/// A solver for the gate test: picks `pick` and predicts nothing.
struct FixedSolver final : TileSolver {
  char const *label;
  int pick;
  FixedSolver(char const *l, int p) : label(l), pick(p) {}
  char const *name() const override { return label; }
  char const *unsupported(TileProblem const &, TileCandidate const *, int) const override {
    return nullptr;
  }
  bool fitted_for(TileProblem const &, TileDevice const &) const override { return true; }
  TilePick solve(TileProblem const &, TileCandidate const *, int, TileDevice const &,
                 double * = nullptr) const override {
    return TilePick{pick, -1.0, label, ""};
  }
  double predict_us(TileProblem const &, TileCandidate const &, TileDevice const &) const override {
    return -1.0;
  }
};

}  // namespace

// CUTLASS_GEMM_TILE_SELECTOR's values, the deprecated disable variable, and
// GemmLaunchOptions::tile_solver: a call's own choice of built-in solver wins over the process
// default and is cached as its own problem.
TEST(GemmTileSolver, TheSolverChoiceNamesTheSolver) {
  using cutlass::benchmark::parse_tile_solver;
  auto names = [](char const *v, GemmTileSolver solver, bool invalid = false) {
    cutlass::benchmark::TileSolverSetting const s = parse_tile_solver(v);
    EXPECT_EQ(s.solver, solver) << (v ? v : "(unset)");
    EXPECT_EQ(s.invalid, invalid) << (v ? v : "(unset)");
  };
  names(nullptr, GemmTileSolver::kHybrid);
  names("hybrid", GemmTileSolver::kHybrid);
  names("model", GemmTileSolver::kLearnedModel);
  names("cost-model", GemmTileSolver::kCostModel);
  for (char const *off : {"off", "0", "none", ""}) names(off, GemmTileSolver::kOff);
  for (char const *bad : {"Model", "costmodel", "/opt/lib/selector"})
    names(bad, GemmTileSolver::kHybrid, true);
  EXPECT_EQ(built_in_tile_solver(GemmTileSolver::kOff), nullptr);

  using cutlass::benchmark::legacy_disable_means_off;
  EXPECT_FALSE(legacy_disable_means_off(nullptr, nullptr));
  EXPECT_FALSE(legacy_disable_means_off("0", nullptr));
  EXPECT_TRUE(legacy_disable_means_off("1", nullptr));   // = CUTLASS_GEMM_TILE_SELECTOR=off
  EXPECT_FALSE(legacy_disable_means_off("1", "model"));  // the new variable wins

  // Every choice but kOff resolves to a null solver on a non-CRI build (kTileSolverTarget), so the
  // rest of this test, which solves through the built-in models, is CRI-only; the off path is
  // GemmTileSolverNonCri (test_tile_solver_non_cri.cpp).
  if (!kTileSolverTarget) return;
  EXPECT_STREQ(built_in_tile_solver(GemmTileSolver::kHybrid)->name(), "hybrid");

  using cutlass::apps::gemm::detail::TileSelection;
  using cutlass::apps::gemm::detail::TileSelectorSettings;
  TypeTiles const &bf16 = all_types()[0];
  int const n = int(bf16.tiles.size());
  constexpr int kBuiltIn = 0;
  // A shape where the two models disagree and neither picks kBuiltIn, so every case below differs.
  TileProblem p;
  int cost = -1, model = -1;
  for (int m : {1, 4, 16, 32, 64, 128, 200, 512, 1024, 4096}) {
    p = problem_of(bf16.type, m, 1024, 8192);
    cost = built_in_tile_solver(GemmTileSolver::kCostModel)
               ->solve(p, bf16.tiles.data(), n, test_device())
               .index;
    model = built_in_tile_solver(GemmTileSolver::kLearnedModel)
                ->solve(p, bf16.tiles.data(), n, test_device())
                .index;
    if (cost != model && cost != kBuiltIn && model != kBuiltIn) {
      break;
    }
  }
  ASSERT_NE(cost, model);
  int const hybrid = built_in_tile_solver(GemmTileSolver::kHybrid)
                         ->solve(p, bf16.tiles.data(), n, test_device())
                         .index;
  auto choose = [&](TileSelection &s, GemmTileSolver solver) {
    return s.choose(
        bf16.type, int(p.m), int(p.n), int(p.k), 1, 0, 0, -1, [&] { return bf16.tiles; },
        describe_test_device, [] { return kBuiltIn; }, solver);
  };
  TileSelection off(TileSelectorSettings{/*verbose=*/false, /*built_in_model=*/false});
  EXPECT_EQ(choose(off, GemmTileSolver::kCostModel), cost);
  EXPECT_EQ(choose(off, GemmTileSolver::kLearnedModel), model);
  EXPECT_EQ(choose(off, GemmTileSolver::kHybrid), hybrid);
  EXPECT_EQ(choose(off, GemmTileSolver::kOff), kBuiltIn);
  EXPECT_EQ(choose(off, GemmTileSolver::kDefault), kBuiltIn);  // the selector is off
  unset_env("CUTLASS_GEMM_TILE_SELECTOR");  // kDefault below is the process default, read once
  TileSelection on(TileSelectorSettings{/*verbose=*/false, /*built_in_model=*/true});
  EXPECT_EQ(choose(on, GemmTileSolver::kCostModel), cost);
  EXPECT_EQ(choose(on, GemmTileSolver::kDefault), hybrid);
}

TEST(GemmTileSolver, TheDefaultIsTheHybrid) {
  // resolve_tile_solver forces kOff on a non-CRI build (kTileSolverTarget), so the default is only
  // the hybrid on CRI; see GemmTileSolverNonCri in test_tile_solver_non_cri.cpp for the off path.
  if (!kTileSolverTarget) GTEST_SKIP() << "the built-in solver default is CRI-only";
  // The process default is read once; this test reads it with neither variable set.
  unset_env("CUTLASS_GEMM_TILE_SELECTOR");
  unset_env("CUTLASS_GEMM_DISABLE_TILE_SOLVER");
  EXPECT_EQ(cutlass::benchmark::resolve_tile_solver(GemmTileSolver::kDefault), GemmTileSolver::kHybrid);
}

// The hook's query carries every device fact, the class included, so the cost model behind the
// hook reads the same balance as a direct call.
TEST(GemmTileSolver, TheQueryCarriesTheDeviceFacts) {
  TileDevice device = test_device();
  device.dpas_rate = 2.0;
  device.device_class = cutlass::benchmark::tile_solver::DeviceClass::kA;
  cutlass::apps::gemm::TileQuery query{};
  cutlass::apps::gemm::describe_tile_device(device, query);
  EXPECT_TRUE(cutlass::apps::gemm::tile_device_of(query) == device);
}

// The hybrid: the cost model's pick runs exactly when the learned model predicts it within the
// margin of its own pick. The grid has shapes on both sides of the margin.
TEST(GemmTileSolver, HybridDefersToTheCostModelWithinTheMargin) {
  // built_in_tile_solver(kHybrid) is null on a non-CRI build (kTileSolverTarget); covered off-target
  // by GemmTileSolverNonCri in test_tile_solver_non_cri.cpp.
  if (!kTileSolverTarget) GTEST_SKIP() << "the built-in hybrid solver is CRI-only";
  int deferred = 0, kept = 0, agreed = 0;
  LearnedTileSolver const learned;
  for_each_grid_problem([&](TypeTiles const &t, TileProblem const &p) {
    TileDevice const dev = test_device();
    int const n = int(t.tiles.size());
    TilePick const model = learned.solve(p, t.tiles.data(), n, dev);
    int const cost = cost_model_list_pick(t, p);
    ASSERT_GE(cost, 0);
    TilePick const pick = built_in_tile_solver(GemmTileSolver::kHybrid)->solve(p, t.tiles.data(), n, dev);
    bool const within = learned.predict_us(p, t.tiles[cost], dev) <=
                        (1.0 + cutlass::benchmark::kCostModelMargin) * model.predicted_us;
    int const deferred_pick = cost != model.index && within ? cost : model.index;
    bool const narrow = p.n <= 64 && t.tiles[deferred_pick].wg_n >= 4 * p.n;
    EXPECT_EQ(pick.index, narrow ? cost : deferred_pick)
        << t.type << " " << p.m << "x" << p.n << "x" << p.k;
    (cost == model.index ? agreed : within ? deferred : kept) += 1;
  });
  EXPECT_GT(deferred, 0);
  EXPECT_GT(kept, 0);
  EXPECT_GT(agreed, 0);
}

TEST(GemmTileSolver, ANarrowNProblemOnAWideTileGoesToTheFallback) {
  FixedSolver const wide("wide", 1), narrow_pick("narrow", 0);
  std::vector<TileCandidate> tiles = {{128, 64, 32, 32, 16, 0, nullptr},
                                      {256, 256, 64, 64, 64, 0, nullptr}};
  NarrowNGate const gate(wide, narrow_pick, 64, 4, "narrow N");
  EXPECT_EQ(gate.solve(problem_of("T", 8896, 48, 256), tiles.data(), 2, {}).index, 0);    // 256 >= 4 * 48
  EXPECT_STREQ(gate.solve(problem_of("T", 8896, 48, 256), tiles.data(), 2, {}).reason, "narrow N");
  EXPECT_EQ(gate.solve(problem_of("T", 8896, 96, 256), tiles.data(), 2, {}).index, 1);    // N > 64
  EXPECT_EQ(gate.solve(problem_of("T", 8896, 64, 256), tiles.data(), 2, {}).index, 0);    // 256 >= 4 * 64
  std::vector<TileCandidate> mid = {tiles[0], {256, 128, 64, 64, 32, 0, nullptr}};
  EXPECT_EQ(gate.solve(problem_of("T", 8896, 48, 256), mid.data(), 2, {}).index, 1);     // 128 < 4 * 48
}

// A tile added to the compiled list is not in the learned model's training data: the hybrid lets
// the cost model pick for that problem until the model is retrained (gemm_tile_nn.md).
TEST(GemmTileSolver, AnUntrainedCandidateTileGoesToTheCostModel) {
  // built_in_tile_solver(kHybrid) is null on a non-CRI build (kTileSolverTarget); covered
  // off-target by GemmTileSolverNonCri in test_tile_solver_non_cri.cpp.
  if (!kTileSolverTarget) GTEST_SKIP() << "the built-in hybrid solver is CRI-only";
  TypeTiles const &bf16 = all_types()[0];
  ASSERT_STREQ(bf16.type, "GemmBF16_RRR");
  LearnedTileSolver const learned;
  TileProblem const p = problem_of(bf16.type, 4096, 4096, 4096);
  EXPECT_EQ(learned.unsupported(p, bf16.tiles.data(), int(bf16.tiles.size())), nullptr)
      << "every compiled bf16 tile is a trained one";
  std::vector<TileCandidate> tiles = bf16.tiles;
  tiles.push_back({160, 160, 32, 40, 40, 0, nullptr});  // a tile no model was trained on
  ASSERT_NE(learned.unsupported(p, tiles.data(), int(tiles.size())), nullptr);
  TilePick const pick = built_in_tile_solver(GemmTileSolver::kHybrid)->solve(p, tiles.data(), int(tiles.size()),
                                                                            test_device());
  EXPECT_STREQ(pick.solver, "cost model");
  EXPECT_STREQ(pick.reason, "candidate tile the learned model was not trained on");
  EXPECT_EQ(pick.index, cost_model_list_pick(bf16, p));
}

TEST(GemmTileSolver, EveryCompiledTileIsATrainedTile) {
  LearnedTileSolver const learned;
  for (TypeTiles const &t : all_types())
    EXPECT_EQ(learned.unsupported(problem_of(t.type, 1, 1, 1), t.tiles.data(), int(t.tiles.size())), nullptr) << t.type;
}

// A cost-model pick that is not among the candidates (not compiled into the binary): the compiled
// tile the cost model ranks next runs, with one warning per type and tile.
TEST(GemmTileSolver, ACostModelPickThatIsNotCompiledRunsTheNextBest) {
  namespace ts = cutlass::benchmark::tile_solver;
  TypeTiles const &bf16 = all_types()[0];
  TileProblem const p = problem_of(bf16.type, 4096, 4096, 4096);
  int const pick = cost_model_list_pick(bf16, p);
  ASSERT_GE(pick, 0);
  std::vector<TileCandidate> without = bf16.tiles;
  without.erase(without.begin() + pick);
  // The brute-force ranking over the remaining list positions (the list is the type's in order).
  ts::Selection next;
  ASSERT_TRUE(ts::select_tile(ts::dtype_of_type(bf16.type), p.m, p.n, p.k, test_device(), &next, -1,
                              ts::kAllTiles & ~(uint64_t(1) << pick)));
  CostModelTileSolver const cost;
  testing::internal::CaptureStderr();
  TilePick const first_pick = cost.solve(p, without.data(), int(without.size()), test_device());
  EXPECT_EQ(cost.solve(p, without.data(), int(without.size()), test_device()).index, first_pick.index);
  ASSERT_GE(first_pick.index, 0);
  TileCandidate const &got = without[size_t(first_pick.index)];
  EXPECT_TRUE(got.wg_m == next.tile.wg_m && got.wg_n == next.tile.wg_n && got.wg_k == next.tile.wg_k &&
              got.sg_m == next.tile.sg_m && got.sg_n == next.tile.sg_n);
  EXPECT_STREQ(first_pick.reason, "next-best compiled tile");
  std::string const err = testing::internal::GetCapturedStderr();
  std::string const needle = "is not compiled into this binary";
  size_t const first = err.find(needle);
  ASSERT_NE(first, std::string::npos) << err;
  EXPECT_EQ(err.find(needle, first + 1), std::string::npos) << "warned twice: " << err;
  EXPECT_NE(err.find(bf16.type), std::string::npos) << err;
  // The full list: a pick and no warning.
  testing::internal::CaptureStderr();
  EXPECT_EQ(cost.solve(p, bf16.tiles.data(), int(bf16.tiles.size()), test_device()).index, pick);
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");
}

int main(int argc, char *argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
