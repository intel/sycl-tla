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
    \brief Host-only tests of the built-in learned tile selector (gemm/runner/gemm_tile_nn.hpp) and of
    the TileSolver interface (gemm_tile_solve.hpp): the two solvers, the hybrid and the routing of
    what the learned model was not trained on to the cost model (gemm_solver.hpp).
*/

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "gemm/runner/gemm_solver.hpp"
#include "gemm/runner/gemm_tile_list.hpp"
#include "gemm/runner/gemm_tile_nn.hpp"
#include "test_device.hpp"

namespace {

using cutlass::apps::gemm::GemmTileSolver;
using cutlass::apps::gemm::kTileSelectDeclined;
using cutlass::benchmark::kTileSolverTarget;
using cutlass::apps::gemm::LearnedTileSolver;
using cutlass::apps::gemm::TileCandidate;
using cutlass::apps::gemm::TileDevice;
using cutlass::apps::gemm::TileProblem;
using cutlass::apps::gemm::TileQuery;
using cutlass::apps::gemm::test::test_device;

TileProblem problem_of(char const *gemm_type, int64_t m, int64_t n, int64_t k) {
  TileProblem p;
  p.gemm_type = gemm_type;
  p.m = m;
  p.n = n;
  p.k = k;
  return p;
}

TileQuery query_of(char const *gemm_type, int64_t m, int64_t n, int64_t k,
                   TileDevice const &device = test_device()) {
  TileQuery q{};
  q.gemm_type = gemm_type;
  q.m = m;
  q.n = n;
  q.k = k;
  q.batch = 1;
  cutlass::apps::gemm::describe_tile_device(device, q);
  return q;
}

std::vector<TileCandidate> const kSmallAndLarge = {{16, 32, 32, 8, 16, 0, "small"},
                                                   {256, 256, 32, 64, 64, 0, "large"}};

/// The learned model through the hook's entry point (gemm_solver.hpp built_in_select_tile()).
int select_hook(TileQuery const &q, std::vector<TileCandidate> const &tiles, int *index,
                double *us = nullptr) {
  return cutlass::benchmark::built_in_select_tile(&q, tiles.data(), static_cast<int>(tiles.size()), index, us,
                                                  nullptr, GemmTileSolver::kLearnedModel);
}

/// True when LearnedTileSolver will not answer for this problem on this device: outside the
/// device and batch it was fitted on, or a type it was not trained on (no candidate tiles passed,
/// so only the type is checked; the tiles above are not trained tiles).
bool declines(TileProblem const &p, TileDevice const &d = test_device()) {
  LearnedTileSolver const learned;
  return !learned.fitted_for(p, d) || learned.unsupported(p, nullptr, 0) != nullptr;
}

#define GEMM_TILE_NN_TEST_TILE(wm, wn, wk, sm, sn, gs, is_default) {wm, wn, wk, sm, sn, gs, nullptr},
std::vector<TileCandidate> tiles_of(std::string const &tag) {
  if (tag == "BF16") {
    return {GEMM_TILES_BF16(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "FP16") {
    return {GEMM_TILES_FP16(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "FP32") {
    return {GEMM_TILES_FP32(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "TF32") {
    return {GEMM_TILES_TF32(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "E4M3") {
    return {GEMM_TILES_E4M3(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "MX_E4M3") {
    return {GEMM_TILES_MX_E4M3(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "E5M2") {
    return {GEMM_TILES_E5M2(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "MX_E5M2") {
    return {GEMM_TILES_MX_E5M2(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "MX_E4M3_SSA") {
    return {GEMM_TILES_MX_E4M3_SSA(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "MX_E2M1_SSA") {
    return {GEMM_TILES_MX_E2M1_SSA(GEMM_TILE_NN_TEST_TILE)};
  }
  if (tag == "MX_E5M2_SSA") {
    return {GEMM_TILES_MX_E5M2_SSA(GEMM_TILE_NN_TEST_TILE)};
  }
  return {GEMM_TILES_MX_E2M1(GEMM_TILE_NN_TEST_TILE)};
}
#undef GEMM_TILE_NN_TEST_TILE

char const *type_of(std::string const &tag) {
  if (tag == "BF16") {
    return "GemmBF16_RRR";
  }
  if (tag == "FP16") {
    return "GemmFP16_RRR";
  }
  if (tag == "FP32") {
    return "GemmFP32_RRR";
  }
  if (tag == "TF32") {
    return "GemmTF32_RRR";
  }
  if (tag == "E4M3") {
    return "GemmE4M3_RRR";
  }
  if (tag == "MX_E4M3") {
    return "GemmMxE4M3_RRR";
  }
  if (tag == "E5M2") {
    return "GemmE5M2_RRR";
  }
  if (tag == "MX_E5M2") {
    return "GemmMxE5M2_RRR";
  }
  if (tag == "MX_E4M3_SSA") {
    return "GemmMxE4M3ScalarScaleA_RRR";
  }
  if (tag == "MX_E2M1_SSA") {
    return "GemmMxE2M1ScalarScaleA_RCR";
  }
  if (tag == "MX_E5M2_SSA") {
    return "GemmMxE5M2ScalarScaleA_RRR";
  }
  return "GemmMxE2M1_RCR";
}

struct Golden {
  char const *tag;
  int m, n, k, index;
};

}  // namespace

// A device that does not report its XeCore count, EU count, clock or last-level cache size is not
// fitted: the hook declines (pick_best_solution() then picks). The memory facts are optional. Outside
// the trained domain (a fused type, a batched launch, an empty shape) the model declines too.
TEST(GemmTileNN, AnUnreportedFactIsNotFitted) {
  TileProblem const p = problem_of("GemmBF16_RRR", 4096, 4096, 4096);
  EXPECT_FALSE(declines(p));
  TileDevice no_cores = test_device();
  no_cores.xe_cores = 0;
  TileDevice no_eus = test_device();
  no_eus.eus_per_xe_core = 0;
  TileDevice no_clock = test_device();
  no_clock.clock_mhz = 0.0;
  TileDevice no_cache = test_device();
  no_cache.llc_bytes = 0.0;
  for (TileDevice const &d : {no_cores, no_eus, no_clock, no_cache, TileDevice{}}) {
    EXPECT_TRUE(declines(p, d));
    EXPECT_EQ(LearnedTileSolver{}.solve(p, kSmallAndLarge.data(), 2, d).index, -1);
    EXPECT_LT(LearnedTileSolver{}.predict_us(p, kSmallAndLarge[1], d), 0.0);
    int index = -1;
    EXPECT_EQ(select_hook(query_of("GemmBF16_RRR", 4096, 4096, 4096, d), kSmallAndLarge, &index),
              kTileSelectDeclined);
    EXPECT_EQ(index, -1);
  }
  TileDevice no_memory = test_device();
  no_memory.memory_bytes = 0.0;
  EXPECT_FALSE(declines(p, no_memory));
  EXPECT_GE(LearnedTileSolver{}.solve(p, kSmallAndLarge.data(), 2, no_memory).index, 0);

  EXPECT_TRUE(declines(problem_of("GemmBiasReLUBF16_RRR", 4096, 4096, 4096)));  // fused type
  TileProblem batched = p;
  batched.batch = 8;
  EXPECT_TRUE(declines(batched));
  EXPECT_TRUE(declines(problem_of("GemmBF16_RRR", 0, 4096, 4096)));
}

// Two devices that report the same facts but another DPAS rate get their own predictions, through
// the hook too; an unreported rate (0) reads as 1.
TEST(GemmTileNN, ScoresTheDpasRate) {
  TileProblem const p = problem_of("GemmBF16_RRR", 8192, 8192, 8192);
  TileDevice unreported = test_device();
  TileDevice single = test_device();
  single.dpas_rate = 1.0;
  TileDevice doubled = test_device();
  doubled.dpas_rate = 2.0;
  LearnedTileSolver const learned;
  std::vector<TileCandidate> const bf16 = tiles_of("BF16");
  int differing = 0;
  for (TileCandidate const &t : bf16) {
    EXPECT_EQ(learned.predict_us(p, t, unreported), learned.predict_us(p, t, single));
    differing += (learned.predict_us(p, t, doubled) != learned.predict_us(p, t, single)) ? 1 : 0;
  }
  EXPECT_GT(differing, 0);

  // The hook's entry point is CRI-only (kTileSolverTarget): on another target it always
  // declines, whatever the model would have picked, so the pick-matching check below only
  // applies on CRI (see GemmTileSolverNonCri in test_tile_solver_non_cri.cpp for the off path).
  if (kTileSolverTarget) {
    int index = -1;
    ASSERT_EQ(select_hook(query_of("GemmBF16_RRR", 8192, 8192, 8192, doubled), bf16, &index), 0);
    EXPECT_EQ(index, learned.solve(p, bf16.data(), int(bf16.size()), doubled).index);
  }
}

// A tile the model was not trained on: the hook declines, as pick_best_solution() would not ask
// the solver either (TileSolver::unsupported()).
TEST(GemmTileNN, TheHookDeclinesAnUntrainedTile) {
  int index = -1;
  EXPECT_EQ(select_hook(query_of("GemmBF16_RRR", 4096, 4096, 4096), kSmallAndLarge, &index),
            kTileSelectDeclined);
  EXPECT_EQ(index, -1);
}

TEST(GemmTileNN, RejectsABadCall) {
  auto q = query_of("GemmBF16_RRR", 4096, 4096, 4096);
  int index = -1;
  EXPECT_EQ(cutlass::benchmark::built_in_select_tile(&q, nullptr, 0, &index, nullptr, nullptr,
                                                     GemmTileSolver::kLearnedModel), 2);
  EXPECT_EQ(cutlass::benchmark::built_in_select_tile(nullptr, kSmallAndLarge.data(), 2, &index,
                                                     nullptr, nullptr,
                                                     GemmTileSolver::kLearnedModel),
            2);
  EXPECT_EQ(select_hook(q, kSmallAndLarge, nullptr), 2);
  EXPECT_EQ(LearnedTileSolver{}.solve(problem_of("GemmBF16_RRR", 4096, 4096, 4096), nullptr, 0, test_device()).index, -1);
  // A null gemm_type must not reach std::strcmp (dtype_of_type()/CostModelTileSolver, through the
  // default hybrid's RouteBySupport): it is rejected at the hook's entry point instead.
  auto null_type_query = query_of(nullptr, 4096, 4096, 4096);
  EXPECT_EQ(select_hook(null_type_query, kSmallAndLarge, &index), 2);
}

// Picks over the real compiled tile lists, recorded from the model's reference build: the
// built-in model must pick the same tile whatever this binary's floating-point flags.
TEST(GemmTileNN, MatchesTheReferencePicksOnTheCompiledTileLists) {
  static Golden const kGolden[] = {
    {"BF16", 1, 48, 512, 11},
    {"BF16", 1, 48, 4096, 11},
    {"BF16", 1, 640, 512, 11},
    {"BF16", 1, 640, 4096, 10},
    {"BF16", 1, 8192, 512, 0},
    {"BF16", 1, 8192, 4096, 12},
    {"BF16", 16, 48, 512, 11},
    {"BF16", 16, 48, 4096, 11},
    {"BF16", 16, 640, 512, 16},
    {"BF16", 16, 640, 4096, 10},
    {"BF16", 16, 8192, 512, 0},
    {"BF16", 16, 8192, 4096, 12},
    {"BF16", 256, 48, 512, 10},
    {"BF16", 256, 48, 4096, 10},
    {"BF16", 256, 640, 512, 14},
    {"BF16", 256, 640, 4096, 14},
    {"BF16", 256, 8192, 512, 1},
    {"BF16", 256, 8192, 4096, 1},
    {"BF16", 4096, 48, 512, 16},
    {"BF16", 4096, 48, 4096, 16},
    {"BF16", 4096, 640, 512, 15},
    {"BF16", 4096, 640, 4096, 18},
    {"BF16", 4096, 8192, 512, 17},
    {"BF16", 4096, 8192, 4096, 9},
    {"FP16", 1, 48, 512, 1},
    {"FP16", 1, 48, 4096, 1},
    {"FP16", 1, 640, 512, 1},
    {"FP16", 1, 640, 4096, 1},
    {"FP16", 1, 8192, 512, 4},
    {"FP16", 1, 8192, 4096, 8},
    {"FP16", 16, 48, 512, 1},
    {"FP16", 16, 48, 4096, 1},
    {"FP16", 16, 640, 512, 13},
    {"FP16", 16, 640, 4096, 2},
    {"FP16", 16, 8192, 512, 4},
    {"FP16", 16, 8192, 4096, 8},
    {"FP16", 256, 48, 512, 13},
    {"FP16", 256, 48, 4096, 13},
    {"FP16", 256, 640, 512, 10},
    {"FP16", 256, 640, 4096, 12},
    {"FP16", 256, 8192, 512, 0},
    {"FP16", 256, 8192, 4096, 0},
    {"FP16", 4096, 48, 512, 13},
    {"FP16", 4096, 48, 4096, 13},
    {"FP16", 4096, 640, 512, 10},
    {"FP16", 4096, 640, 4096, 15},
    {"FP16", 4096, 8192, 512, 14},
    {"FP16", 4096, 8192, 4096, 5},
    {"FP32", 1, 48, 512, 12},
    {"FP32", 1, 48, 4096, 12},
    {"FP32", 1, 640, 512, 12},
    {"FP32", 1, 640, 4096, 12},
    {"FP32", 1, 8192, 512, 7},
    {"FP32", 1, 8192, 4096, 0},
    {"FP32", 16, 48, 512, 12},
    {"FP32", 16, 48, 4096, 12},
    {"FP32", 16, 640, 512, 12},
    {"FP32", 16, 640, 4096, 8},
    {"FP32", 16, 8192, 512, 7},
    {"FP32", 16, 8192, 4096, 0},
    {"FP32", 256, 48, 512, 12},
    {"FP32", 256, 48, 4096, 12},
    {"FP32", 256, 640, 512, 10},
    {"FP32", 256, 640, 4096, 10},
    {"FP32", 256, 8192, 512, 10},
    {"FP32", 256, 8192, 4096, 0},
    {"FP32", 4096, 48, 512, 12},
    {"FP32", 4096, 48, 4096, 12},
    {"FP32", 4096, 640, 512, 10},
    {"FP32", 4096, 640, 4096, 10},
    {"FP32", 4096, 8192, 512, 0},
    {"FP32", 4096, 8192, 4096, 0},
    {"TF32", 1, 48, 512, 8},
    {"TF32", 1, 48, 4096, 8},
    {"TF32", 1, 640, 512, 8},
    {"TF32", 1, 640, 4096, 10},
    {"TF32", 1, 8192, 512, 7},
    {"TF32", 1, 8192, 4096, 0},
    {"TF32", 16, 48, 512, 8},
    {"TF32", 16, 48, 4096, 10},
    {"TF32", 16, 640, 512, 8},
    {"TF32", 16, 640, 4096, 3},
    {"TF32", 16, 8192, 512, 7},
    {"TF32", 16, 8192, 4096, 7},
    {"TF32", 256, 48, 512, 8},
    {"TF32", 256, 48, 4096, 8},
    {"TF32", 256, 640, 512, 11},
    {"TF32", 256, 640, 4096, 11},
    {"TF32", 256, 8192, 512, 0},
    {"TF32", 256, 8192, 4096, 0},
    {"TF32", 4096, 48, 512, 8},
    {"TF32", 4096, 48, 4096, 8},
    {"TF32", 4096, 640, 512, 1},
    {"TF32", 4096, 640, 4096, 1},
    {"TF32", 4096, 8192, 512, 1},
    {"TF32", 4096, 8192, 4096, 0},
    {"E4M3", 1, 48, 512, 11},
    {"E4M3", 1, 48, 4096, 11},
    {"E4M3", 1, 640, 512, 11},
    {"E4M3", 1, 640, 4096, 11},
    {"E4M3", 1, 8192, 512, 12},
    {"E4M3", 1, 8192, 4096, 15},
    {"E4M3", 16, 48, 512, 11},
    {"E4M3", 16, 48, 4096, 11},
    {"E4M3", 16, 640, 512, 10},
    {"E4M3", 16, 640, 4096, 10},
    {"E4M3", 16, 8192, 512, 10},
    {"E4M3", 16, 8192, 4096, 15},
    {"E4M3", 256, 48, 512, 10},
    {"E4M3", 256, 48, 4096, 10},
    {"E4M3", 256, 640, 512, 4},
    {"E4M3", 256, 640, 4096, 4},
    {"E4M3", 256, 8192, 512, 5},
    {"E4M3", 256, 8192, 4096, 5},
    {"E4M3", 4096, 48, 512, 10},
    {"E4M3", 4096, 48, 4096, 10},
    {"E4M3", 4096, 640, 512, 9},
    {"E4M3", 4096, 640, 4096, 16},
    {"E4M3", 4096, 8192, 512, 9},
    {"E4M3", 4096, 8192, 4096, 6},
    {"MX_E4M3", 1, 48, 512, 17},
    {"MX_E4M3", 1, 48, 4096, 17},
    {"MX_E4M3", 1, 640, 512, 17},
    {"MX_E4M3", 1, 640, 4096, 19},
    {"MX_E4M3", 1, 8192, 512, 5},
    {"MX_E4M3", 1, 8192, 4096, 20},
    {"MX_E4M3", 16, 48, 512, 17},
    {"MX_E4M3", 16, 48, 4096, 19},
    {"MX_E4M3", 16, 640, 512, 19},
    {"MX_E4M3", 16, 640, 4096, 19},
    {"MX_E4M3", 16, 8192, 512, 3},
    {"MX_E4M3", 16, 8192, 4096, 20},
    {"MX_E4M3", 256, 48, 512, 19},
    {"MX_E4M3", 256, 48, 4096, 19},
    {"MX_E4M3", 256, 640, 512, 6},
    {"MX_E4M3", 256, 640, 4096, 3},
    {"MX_E4M3", 256, 8192, 512, 4},
    {"MX_E4M3", 256, 8192, 4096, 4},
    {"MX_E4M3", 4096, 48, 512, 1},
    {"MX_E4M3", 4096, 48, 4096, 1},
    {"MX_E4M3", 4096, 640, 512, 10},
    {"MX_E4M3", 4096, 640, 4096, 8},
    {"MX_E4M3", 4096, 8192, 512, 11},
    {"MX_E4M3", 4096, 8192, 4096, 1},
    {"MX_E2M1", 1, 48, 512, 8},
    {"MX_E2M1", 1, 48, 4096, 10},
    {"MX_E2M1", 1, 640, 512, 10},
    {"MX_E2M1", 1, 640, 4096, 10},
    {"MX_E2M1", 1, 8192, 512, 17},
    {"MX_E2M1", 1, 8192, 4096, 17},
    {"MX_E2M1", 16, 48, 512, 8},
    {"MX_E2M1", 16, 48, 4096, 10},
    {"MX_E2M1", 16, 640, 512, 17},
    {"MX_E2M1", 16, 640, 4096, 8},
    {"MX_E2M1", 16, 8192, 512, 17},
    {"MX_E2M1", 16, 8192, 4096, 18},
    {"MX_E2M1", 256, 48, 512, 9},
    {"MX_E2M1", 256, 48, 4096, 8},
    {"MX_E2M1", 256, 640, 512, 15},
    {"MX_E2M1", 256, 640, 4096, 9},
    {"MX_E2M1", 256, 8192, 512, 1},
    {"MX_E2M1", 256, 8192, 4096, 15},
    {"MX_E2M1", 4096, 48, 512, 9},
    {"MX_E2M1", 4096, 48, 4096, 9},
    {"MX_E2M1", 4096, 640, 512, 16},
    {"MX_E2M1", 4096, 640, 4096, 16},
    {"MX_E2M1", 4096, 8192, 512, 2},
    {"MX_E2M1", 4096, 8192, 4096, 5},
    {"E5M2", 1, 48, 512, 5},
    {"E5M2", 1, 48, 4096, 5},
    {"E5M2", 1, 640, 512, 5},
    {"E5M2", 1, 640, 4096, 5},
    {"E5M2", 1, 8192, 512, 7},
    {"E5M2", 1, 8192, 4096, 3},
    {"E5M2", 16, 48, 512, 5},
    {"E5M2", 16, 48, 4096, 7},
    {"E5M2", 16, 640, 512, 7},
    {"E5M2", 16, 640, 4096, 4},
    {"E5M2", 16, 8192, 512, 4},
    {"E5M2", 16, 8192, 4096, 3},
    {"E5M2", 256, 48, 512, 4},
    {"E5M2", 256, 48, 4096, 4},
    {"E5M2", 256, 640, 512, 2},
    {"E5M2", 256, 640, 4096, 2},
    {"E5M2", 256, 8192, 512, 3},
    {"E5M2", 256, 8192, 4096, 3},
    {"E5M2", 4096, 48, 512, 3},
    {"E5M2", 4096, 48, 4096, 3},
    {"E5M2", 4096, 640, 512, 2},
    {"E5M2", 4096, 640, 4096, 2},
    {"E5M2", 4096, 8192, 512, 3},
    {"E5M2", 4096, 8192, 4096, 3},
    {"MX_E5M2", 1, 48, 512, 4},
    {"MX_E5M2", 1, 48, 4096, 4},
    {"MX_E5M2", 1, 640, 512, 4},
    {"MX_E5M2", 1, 640, 4096, 4},
    {"MX_E5M2", 1, 8192, 512, 4},
    {"MX_E5M2", 1, 8192, 4096, 0},
    {"MX_E5M2", 16, 48, 512, 4},
    {"MX_E5M2", 16, 48, 4096, 4},
    {"MX_E5M2", 16, 640, 512, 4},
    {"MX_E5M2", 16, 640, 4096, 4},
    {"MX_E5M2", 16, 8192, 512, 4},
    {"MX_E5M2", 16, 8192, 4096, 0},
    {"MX_E5M2", 256, 48, 512, 4},
    {"MX_E5M2", 256, 48, 4096, 4},
    {"MX_E5M2", 256, 640, 512, 4},
    {"MX_E5M2", 256, 640, 4096, 2},
    {"MX_E5M2", 256, 8192, 512, 3},
    {"MX_E5M2", 256, 8192, 4096, 7},
    {"MX_E5M2", 4096, 48, 512, 3},
    {"MX_E5M2", 4096, 48, 4096, 3},
    {"MX_E5M2", 4096, 640, 512, 2},
    {"MX_E5M2", 4096, 640, 4096, 2},
    {"MX_E5M2", 4096, 8192, 512, 6},
    {"MX_E5M2", 4096, 8192, 4096, 3},
    {"MX_E4M3_SSA", 1, 48, 512, 3},
    {"MX_E4M3_SSA", 1, 48, 4096, 3},
    {"MX_E4M3_SSA", 1, 640, 512, 3},
    {"MX_E4M3_SSA", 1, 640, 4096, 3},
    {"MX_E4M3_SSA", 1, 8192, 512, 0},
    {"MX_E4M3_SSA", 1, 8192, 4096, 1},
    {"MX_E4M3_SSA", 16, 48, 512, 3},
    {"MX_E4M3_SSA", 16, 48, 4096, 3},
    {"MX_E4M3_SSA", 16, 640, 512, 0},
    {"MX_E4M3_SSA", 16, 640, 4096, 2},
    {"MX_E4M3_SSA", 16, 8192, 512, 0},
    {"MX_E4M3_SSA", 16, 8192, 4096, 0},
    {"MX_E4M3_SSA", 256, 48, 512, 3},
    {"MX_E4M3_SSA", 256, 48, 4096, 2},
    {"MX_E4M3_SSA", 256, 640, 512, 0},
    {"MX_E4M3_SSA", 256, 640, 4096, 0},
    {"MX_E4M3_SSA", 256, 8192, 512, 0},
    {"MX_E4M3_SSA", 256, 8192, 4096, 0},
    {"MX_E4M3_SSA", 4096, 48, 512, 0},
    {"MX_E4M3_SSA", 4096, 48, 4096, 0},
    {"MX_E4M3_SSA", 4096, 640, 512, 0},
    {"MX_E4M3_SSA", 4096, 640, 4096, 0},
    {"MX_E4M3_SSA", 4096, 8192, 512, 0},
    {"MX_E4M3_SSA", 4096, 8192, 4096, 1},
    {"MX_E2M1_SSA", 1, 48, 512, 3},
    {"MX_E2M1_SSA", 1, 48, 4096, 3},
    {"MX_E2M1_SSA", 1, 640, 512, 2},
    {"MX_E2M1_SSA", 1, 640, 4096, 3},
    {"MX_E2M1_SSA", 1, 8192, 512, 0},
    {"MX_E2M1_SSA", 1, 8192, 4096, 3},
    {"MX_E2M1_SSA", 16, 48, 512, 3},
    {"MX_E2M1_SSA", 16, 48, 4096, 3},
    {"MX_E2M1_SSA", 16, 640, 512, 1},
    {"MX_E2M1_SSA", 16, 640, 4096, 1},
    {"MX_E2M1_SSA", 16, 8192, 512, 0},
    {"MX_E2M1_SSA", 16, 8192, 4096, 1},
    {"MX_E2M1_SSA", 256, 48, 512, 3},
    {"MX_E2M1_SSA", 256, 48, 4096, 3},
    {"MX_E2M1_SSA", 256, 640, 512, 0},
    {"MX_E2M1_SSA", 256, 640, 4096, 0},
    {"MX_E2M1_SSA", 256, 8192, 512, 0},
    {"MX_E2M1_SSA", 256, 8192, 4096, 0},
    {"MX_E2M1_SSA", 4096, 48, 512, 0},
    {"MX_E2M1_SSA", 4096, 48, 4096, 0},
    {"MX_E2M1_SSA", 4096, 640, 512, 0},
    {"MX_E2M1_SSA", 4096, 640, 4096, 0},
    {"MX_E2M1_SSA", 4096, 8192, 512, 0},
    {"MX_E2M1_SSA", 4096, 8192, 4096, 0},
    {"MX_E5M2_SSA", 1, 48, 512, 3},
    {"MX_E5M2_SSA", 1, 48, 4096, 3},
    {"MX_E5M2_SSA", 1, 640, 512, 3},
    {"MX_E5M2_SSA", 1, 640, 4096, 3},
    {"MX_E5M2_SSA", 1, 8192, 512, 2},
    {"MX_E5M2_SSA", 1, 8192, 4096, 1},
    {"MX_E5M2_SSA", 16, 48, 512, 3},
    {"MX_E5M2_SSA", 16, 48, 4096, 3},
    {"MX_E5M2_SSA", 16, 640, 512, 2},
    {"MX_E5M2_SSA", 16, 640, 4096, 2},
    {"MX_E5M2_SSA", 16, 8192, 512, 0},
    {"MX_E5M2_SSA", 16, 8192, 4096, 0},
    {"MX_E5M2_SSA", 256, 48, 512, 3},
    {"MX_E5M2_SSA", 256, 48, 4096, 0},
    {"MX_E5M2_SSA", 256, 640, 512, 0},
    {"MX_E5M2_SSA", 256, 640, 4096, 0},
    {"MX_E5M2_SSA", 256, 8192, 512, 0},
    {"MX_E5M2_SSA", 256, 8192, 4096, 0},
    {"MX_E5M2_SSA", 4096, 48, 512, 0},
    {"MX_E5M2_SSA", 4096, 48, 4096, 0},
    {"MX_E5M2_SSA", 4096, 640, 512, 0},
    {"MX_E5M2_SSA", 4096, 640, 4096, 0},
    {"MX_E5M2_SSA", 4096, 8192, 512, 0},
    {"MX_E5M2_SSA", 4096, 8192, 4096, 0},
  };
  for (Golden const &g : kGolden) {
    std::vector<TileCandidate> const tiles = tiles_of(g.tag);
    TileProblem const problem = problem_of(type_of(g.tag), g.m, g.n, g.k);
    ASSERT_TRUE(LearnedTileSolver{}.fitted_for(problem, test_device()));
    EXPECT_EQ(LearnedTileSolver{}.solve(problem, tiles.data(), int(tiles.size()), test_device()).index, g.index)
        << "LearnedTileSolver " << g.tag << " " << g.m << "x" << g.n << "x" << g.k;
    // The same pick through the hook's entry point, CRI-only (kTileSolverTarget): on another
    // target the hook always declines regardless of what the model picks (see GemmTileSolverNonCri
    // in test_tile_solver_non_cri.cpp for the off path).
    if (kTileSolverTarget) {
      int index = -1;
      EXPECT_EQ(select_hook(query_of(type_of(g.tag), g.m, g.n, g.k), tiles, &index), 0);
      EXPECT_EQ(index, g.index) << "hook " << g.tag << " " << g.m << "x" << g.n << "x" << g.k;
    }
  }
}
