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
    \brief Host-side tile selection ("solver") for the 00_gemm benchmarks.

    A config-file line that names a *gemm type* instead of a fully-qualified config gets its tile
    from a built-in tile solver over the tiles the binary carries (built_in_tile_solver() below, for
    the twelve dense types; the TileSolver interface is gemm_tile_solve.hpp). By default the hybrid:
    the learned model of `gemm_tile_nn.hpp` scores every compiled tile and the cost-model solver of
    `gemm_tile_solver.hpp` names its own pick; the learned model's pick runs unless it predicts the
    cost model's pick within kCostModelMargin of its own or N is narrow and its pick mostly padding
    (kNarrowNMaxN), and the cost model picks alone for a problem or tile the learned model was not
    trained on. There is no table of shapes. For a type neither covers, or with the
    tile selector off, a designated per-type default tile is used.

    It lets a config-file line name a *gemm type* instead of a fully-qualified
    config, so one line covers every shape:

        GemmBF16_RRR --m=4096 --n=4096 --k=4096
        ^ solver picks the tile                 ^ the solver keys off these

    instead of having to spell out the tile per shape:

        GemmBF16_RRR_WG256x512x32_SG64x64x32 --m=4096 --n=4096 --k=4096

    Both forms still work — a gemm type never collides with a config name because
    every config name contains `_WG` and no gemm type does.

    Deliberately free of device code and of any CUTLASS/SYCL dependency: it only
    reasons about names and integers, so it costs nothing to compile.

    A type's default tile is the row its tile list (`gemm_tile_list.hpp`) marks IS_DEFAULT; it is
    used when the built-in solver does not choose (the selector is off, or the type is not one of the
    twelve).
    There is no table of shapes or of tiles in this file.
*/

#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "gemm_launch_options.hpp"
#include "gemm_tile_nn.hpp"
#include "gemm_tile_solve.hpp"
#include "gemm_tile_solver.hpp"

namespace cutlass::benchmark {

/////////////////////////////////////////////////////////////////////////////////////////////////
// Config-name grammar
/////////////////////////////////////////////////////////////////////////////////////////////////

// Tile geometry encoded in a config name's `_WG<m>x<n>x<k>_SG<m>x<n>x<k>[_GS<n>]`
// suffix. `group_size` is 0 for the non-block-scaled types, which carry no `_GS`.
struct TileGeom {
  int wg_m, wg_n, wg_k;
  int sg_m, sg_n, sg_k;
  int group_size;
};

// A config name split at `_WG` into the gemm type and the tile suffix, e.g.
//   "GemmBF16_RRR_WG256x512x32_SG64x64x32"
//     -> type "GemmBF16_RRR", tile "_WG256x512x32_SG64x64x32"
struct ParsedConfigName {
  bool valid;
  std::string type;
  std::string tile;
  TileGeom geom;
};

inline ParsedConfigName parse_config_name(std::string const &name) {
  ParsedConfigName out{};
  auto pos = name.find("_WG");
  if (pos == std::string::npos) return out;

  out.type = name.substr(0, pos);
  out.tile = name.substr(pos);

  // "_WG<m>x<n>x<k>_SG<m>x<n>x<k>" then an optional "_GS<n>".
  int n_read = 0;
  if (std::sscanf(out.tile.c_str(), "_WG%dx%dx%d_SG%dx%dx%d%n",
                  &out.geom.wg_m, &out.geom.wg_n, &out.geom.wg_k,
                  &out.geom.sg_m, &out.geom.sg_n, &out.geom.sg_k, &n_read) != 6) {
    return out;
  }
  std::sscanf(out.tile.c_str() + n_read, "_GS%d", &out.geom.group_size);

  out.valid = true;
  return out;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Selection
/////////////////////////////////////////////////////////////////////////////////////////////////

// Command-line overrides that pin the solver to a subset of the compiled configs.
// A negative field means "don't care".
struct TileFilter {
  int wg_m = -1, wg_n = -1, wg_k = -1;
  int sg_m = -1, sg_n = -1;
  int group_size = -1;

  bool active() const {
    return names_geometry() || group_size >= 0;
  }

  /// True when any workgroup or subgroup tile field is set, i.e. more than the group size.
  bool names_geometry() const {
    return wg_m >= 0 || wg_n >= 0 || wg_k >= 0 || sg_m >= 0 || sg_n >= 0;
  }

  bool matches(TileGeom const &g) const {
    return (wg_m < 0 || g.wg_m == wg_m) && (wg_n < 0 || g.wg_n == wg_n) &&
           (wg_k < 0 || g.wg_k == wg_k) &&
           (sg_m < 0 || g.sg_m == sg_m) && (sg_n < 0 || g.sg_n == sg_n) &&
           (group_size < 0 || g.group_size == group_size);
  }

  std::string describe() const {
    std::string s;
    if (names_geometry()) {
      auto dim = [](int v) { return v < 0 ? std::string("*") : std::to_string(v); };
      s += "--tile=" + dim(wg_m) + 'x' + dim(wg_n) + 'x' + dim(wg_k);
      if (sg_m >= 0 || sg_n >= 0) {
        s += 'x' + dim(sg_m) + 'x' + dim(sg_n);
      }
    }
    if (group_size >= 0) {
      if (!s.empty()) s += ' ';
      s += "--group_size=" + std::to_string(group_size);
    }
    return s;
  }
};

// Returns the index of the first candidate satisfying `match`, or -1.
template <class Entry, class Match>
inline int find_kernel(std::vector<Entry> const &candidates, Match match) {
  for (size_t i = 0; i < candidates.size(); ++i)
    if (match(candidates[i])) return int(i);
  return -1;
}

/// True on a build for a device the built-in solvers were fitted for. Both models are fitted on CRI
/// only, so on a non-CRI build every choice of solver, the process default and a per-call one
/// alike, resolves to kOff (resolve_tile_solver()), and the tile selector hook is off
/// (gemm_tile_selector.hpp). The test is the one cutlass/cutlass.h uses to normalize
/// SYCL_INTEL_TARGET, made on __SYCL_TARGET_INTEL_GPU_CRI__ itself so it does not depend on whether
/// cutlass.h was included first. A TU without SYCL_INTEL_TARGET (host tests, host tools) keeps the
/// solvers on.
inline constexpr bool kTileSolverTarget =
#if defined(SYCL_INTEL_TARGET) && !__SYCL_TARGET_INTEL_GPU_CRI__
    false;
#else
    true;
#endif

/// What a value of CUTLASS_GEMM_TILE_SELECTOR or of 00_gemm's --tile_solver= names: the built-in
/// solver, and whether the value is not a known keyword (the solver is then kHybrid).
struct TileSolverSetting {
  apps::gemm::GemmTileSolver solver = apps::gemm::GemmTileSolver::kHybrid;
  bool invalid = false;
};

/// The environment variable naming the process default solver, and the
/// keywords it and --tile_solver= take, for messages.
inline constexpr char const *kTileSelectorEnv = "CUTLASS_GEMM_TILE_SELECTOR";
inline constexpr char const *kTileSolverKeywords = "hybrid|model|cost-model|off";

/// The one parser of those values (the variable, TileSelectorSettings::from_env() and 00_gemm's
/// --tile_solver= all use it):
///   unset (null) or "hybrid"             kHybrid
///   "model"                              kLearnedModel
///   "cost-model"                         kCostModel
///   "off" / "0" / "none" / ""            kOff: each type's default tile
///   anything else                        invalid, kHybrid
inline TileSolverSetting parse_tile_solver(char const *v) {
  using apps::gemm::GemmTileSolver;
  if (v == nullptr || std::strcmp(v, "hybrid") == 0) {
    return {GemmTileSolver::kHybrid, false};
  }
  if (v[0] == '\0' || std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0 ||
      std::strcmp(v, "none") == 0) {
    return {GemmTileSolver::kOff, false};
  }
  if (std::strcmp(v, "model") == 0) {
    return {GemmTileSolver::kLearnedModel, false};
  }
  if (std::strcmp(v, "cost-model") == 0) {
    return {GemmTileSolver::kCostModel, false};
  }
  return {GemmTileSolver::kHybrid, true};
}

/// CUTLASS_GEMM_DISABLE_TILE_SOLVER is a deprecated alias of CUTLASS_GEMM_TILE_SELECTOR=off: set to
/// anything but "0", with CUTLASS_GEMM_TILE_SELECTOR unset, it turns the solvers off; with
/// CUTLASS_GEMM_TILE_SELECTOR set, that wins. Either way one warning names the replacement.
/// Returns true when it turns the solvers off.
inline bool legacy_disable_means_off(char const *legacy, char const *selector) {
  return legacy != nullptr && std::strcmp(legacy, "0") != 0 && selector == nullptr;
}

inline bool legacy_disable_tile_solver() {
  static bool const off = [] {
    char const *legacy = std::getenv("CUTLASS_GEMM_DISABLE_TILE_SOLVER");
    if (legacy == nullptr || std::strcmp(legacy, "0") == 0) {
      return false;
    }
    char const *selector = std::getenv(kTileSelectorEnv);
    bool const selector_set = selector != nullptr;
    std::fprintf(stderr,
                 "[xe-gemm] WARNING: CUTLASS_GEMM_DISABLE_TILE_SOLVER is replaced by %s (%s); %s %s%s.\n",
                 kTileSelectorEnv, kTileSolverKeywords,
                 selector_set ? "ignored," : "taken as", kTileSelectorEnv,
                 selector_set ? " is set" : "=off (each type's default tile)");
    return legacy_disable_means_off(legacy, selector);
  }();
  return off;
}

/// The process default (CUTLASS_GEMM_TILE_SELECTOR, read once; see legacy_disable_tile_solver()).
/// kOff on a non-CRI build (kTileSolverTarget).
inline apps::gemm::GemmTileSolver environment_tile_solver() {
  if constexpr (!kTileSolverTarget) {
    return apps::gemm::GemmTileSolver::kOff;
  } else {
    static const apps::gemm::GemmTileSolver solver =
        legacy_disable_tile_solver()
            ? apps::gemm::GemmTileSolver::kOff
            : parse_tile_solver(std::getenv(kTileSelectorEnv)).solver;
    return solver;
  }
}

/// `choice` with kDefault replaced by the process default. kOff for every choice on a
/// non-CRI build (kTileSolverTarget): a per-call choice does not bring back models fitted for
/// another device.
inline apps::gemm::GemmTileSolver resolve_tile_solver(apps::gemm::GemmTileSolver choice) {
  if constexpr (!kTileSolverTarget) return apps::gemm::GemmTileSolver::kOff;
  return choice == apps::gemm::GemmTileSolver::kDefault ? environment_tile_solver() : choice;
}

/// How close (relative) the learned model must predict the cost model's pick to its own pick for
/// the cost model's pick to run (kHybrid). Chosen on the held-out sets
/// (tools/gemm_tile_selector/evaluate.py): no other margin, or gate on M, the tile size or the cost
/// model's own margin, beat the learned model alone on them.
inline constexpr double kCostModelMargin = 0.01;

/// The solver behind `choice` (kDefault resolved), or null for kOff.
///   kCostModel     CostModelTileSolver (gemm_tile_solver.hpp)
///   kLearnedModel  LearnedTileSolver (gemm_tile_nn.hpp)
///   kHybrid        RouteBySupport(NarrowNGate(DeferWithinMargin(learned, cost, 1 %), cost, N <= 64,
///                  WG_N >= 4 N), check = learned, fallback = cost): the learned model's pick unless it
///                  predicts the cost model's within 1 %, or the problem is narrow-N and that pick's
///                  tile is at least 4x wider than N; the cost model alone for a problem or candidate
///                  tile the learned model was not trained on (a new feature or tile reaches the cost
///                  model first).
/// The default is kHybrid: it is the best of the rules on the held-out sweeps, level with the
/// learned model on hardware, and it is the policy that lets a new feature or tile run before the
/// learned model has seen it.
/// NarrowNGate's thresholds below: a problem with N <= kNarrowNMaxN whose pick is at least
/// kNarrowNWidthFactor times wider than N (WG_N >= 4 N: three quarters or more of each work-group's
/// columns are padding) runs the cost model's pick instead. The cost model times that padding
/// (its partial-N term); the learned model saw few such narrow-N shapes and sometimes picks a wide,
/// mostly empty tile there. It only acts inside its condition, and patches missing training data:
/// the gain on hardware, the training-row share and when to re-check it after a retrain are in
/// gemm_tile_nn.md ("Retraining and updating the weights" -> "NarrowNGate").
inline constexpr int kNarrowNMaxN = 64;
inline constexpr int kNarrowNWidthFactor = 4;

inline apps::gemm::TileSolver const *built_in_tile_solver(apps::gemm::GemmTileSolver choice) {
  using namespace apps::gemm;
  static CostModelTileSolver const cost;
  static LearnedTileSolver const learned;
  // The reasons are static strings (TilePick::reason), built once from the constants.
  static std::string const defer_why = "the learned model predicts the cost model's pick within " +
                                       std::to_string(int(kCostModelMargin * 100 + 0.5)) + " %";
  static std::string const narrow_why = "narrow N: the learned model's tile is at least " +
                                        std::to_string(kNarrowNWidthFactor) + "x wider than N";
  static DeferWithinMargin const defer("hybrid", learned, cost, kCostModelMargin, defer_why.c_str());
  static NarrowNGate const narrow(defer, cost, kNarrowNMaxN, kNarrowNWidthFactor, narrow_why.c_str());
  static RouteBySupport const hybrid(narrow, learned, cost);
  switch (resolve_tile_solver(choice)) {
  case GemmTileSolver::kCostModel: return &cost;
  case GemmTileSolver::kLearnedModel: return &learned;
  case GemmTileSolver::kHybrid: return &hybrid;
  default: return nullptr;
  }
}

/// Printable name of `choice` (resolved): "hybrid", "model", "cost-model", "off".
inline char const *tile_solver_name(apps::gemm::GemmTileSolver choice) {
  using apps::gemm::GemmTileSolver;
  switch (resolve_tile_solver(choice)) {
  case GemmTileSolver::kHybrid: return "hybrid";
  case GemmTileSolver::kLearnedModel: return "model";
  case GemmTileSolver::kCostModel: return "cost-model";
  default: return "off";
  }
}

/// built_in_tile_solver(choice) for the tile selector hook (gemm_tile_selector.hpp): returns 0 with
/// the pick in `*chosen_index`, 2 on a bad call, else kTileSelectDeclined. Declines outside the
/// solver's fitted device and batch (TileSolver::fitted_for()) and where pick_best_solution()
/// would not ask the solver either (TileSolver::unsupported()), so the launch falls back to
/// pick_best_solution().
/// `*source` (if given) names who picked and why.
inline int
built_in_select_tile(apps::gemm::TileQuery const *query, apps::gemm::TileCandidate const *tiles,
                     int n_tiles, int *chosen_index, double *predicted_us,
                     char const **source = nullptr,
                     apps::gemm::GemmTileSolver choice = apps::gemm::GemmTileSolver::kDefault) {
  if (query == nullptr || tiles == nullptr || chosen_index == nullptr) {
    return 2;
  }
  if (query->gemm_type == nullptr) {
    return 2;
  }
  apps::gemm::TileSolver const *solver = built_in_tile_solver(choice);
  if (solver == nullptr || n_tiles <= 0) {
    return apps::gemm::kTileSelectDeclined;
  }
  apps::gemm::TileProblem problem;
  problem.gemm_type = query->gemm_type;
  problem.m = query->m; problem.n = query->n; problem.k = query->k;
  problem.batch = query->batch;
  apps::gemm::TileDevice const device = apps::gemm::tile_device_of(*query);
  if (!solver->fitted_for(problem, device) || solver->unsupported(problem, tiles, n_tiles) != nullptr) {
    return apps::gemm::kTileSelectDeclined;
  }
  apps::gemm::TilePick const pick = solver->solve(problem, tiles, n_tiles, device);
  if (pick.index < 0) {
    return apps::gemm::kTileSelectDeclined;
  }
  *chosen_index = pick.index;
  if (predicted_us != nullptr) {
    *predicted_us = pick.predicted_us;
  }
  if (source != nullptr) {
    *source = pick.reason[0] != '\0' ? pick.reason : pick.solver;
  }
  return 0;
}

// Prints `message` to stderr the first time `key` is seen in the process; a serving loop that hits
// the same uncompiled tile or ignored override on every request logs it once.
inline void warn_once(std::string const &key, std::string const &message) {
  static std::mutex mutex;
  static std::set<std::string> seen;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!seen.insert(key).second) {
      return;
    }
  }
  std::cerr << message;
}

// The one conversion between the registry's tile geometry and the solver's tile (the solver's tile has
// no sub-group K: it follows the work-group K).
inline tile_solver::Tile solver_tile_of(TileGeom const &g) {
  return tile_solver::Tile{uint16_t(g.wg_m), uint16_t(g.wg_n), uint16_t(g.wg_k),
                           uint16_t(g.sg_m), uint16_t(g.sg_n), uint16_t(g.group_size)};
}

// Picks the config to run for `type` at MxNxK out of the configs compiled into
// this binary. `name_of`/`geom_of` project an entry to its config name and tile
// geometry, so the caller owns the entry type.
//
// Keyed on M, N and K only, so a batched problem reuses the tile picked for its MxNxK.
//
// Preference order:
//   1. an explicit --tile override (any tile dimension named) that matches a compiled config;
//      one that matches none is ignored, but its --group_size, if any, still applies below,
//   2. for the twelve dense types: built_in_tile_solver(solver_choice) above (kHybrid by default;
//      CUTLASS_GEMM_TILE_SELECTOR or `solver_choice` names another), on the device facts
//      `device_of()` reports (a --group_size narrows the candidates to that group size),
//   3. a --group_size (alone, or with a --tile that matched nothing), for a type or a build the
//      built-in solver does not cover: the type's default config if it has that group size, else the
//      first config with it (a group size no compiled config has is an error, returns -1),
//   4. the type's default config (the tile its list marks IS_DEFAULT),
//   5. the first registered config for the type.
// Returns -1 when nothing is compiled for the type, or no compiled config has the --group_size.
// The swizzled (strip) raster order for whichever tile is returned is a caller concern, computed
// separately by swizzle_order_for() (gemm_launch.hpp) for that tile.
// `device_of()` returns the device facts (tile_solver::DeviceFacts const &); it is called only when
// step 2 runs, so a disabled solver or a type it does not cover never queries the device.
template <class Entry, class NameOf, class GeomOf, class IsDefaultOf, class DeviceOf>
inline int pick_best_solution(std::vector<Entry> const &candidates, NameOf name_of,
                              GeomOf geom_of, IsDefaultOf is_default_of, std::string const &type, int m, int n,
                              int k, DeviceOf device_of, TileFilter const &filter = TileFilter{},
                              std::string *reason = nullptr,
                              apps::gemm::GemmTileSolver solver_choice = apps::gemm::GemmTileSolver::kDefault) {
  auto note = [&](const char *why) { if (reason) *reason = why; };

  if (candidates.empty()) {
    std::cerr << "[gemm-solver] ERROR: no configs compiled for gemm type '" << type
              << "'.\n";
    return -1;
  }

  // 1. Explicit override wins, so a config file can sweep tiles within a type.
  int group_size_only = -1;
  int solver_group_size = -1;  // the group size the solver below is narrowed to
  if (filter.active()) {
    if (filter.names_geometry()) {
      int chosen = find_kernel(candidates,
                               [&](Entry const &e) { return filter.matches(geom_of(e)); });
      if (chosen >= 0) { note("override"); return chosen; }
      std::ostringstream msg;
      msg << "[gemm-solver] WARNING: no config compiled for '" << type << "' matches "
          << filter.describe() << "; ignoring the --tile override"
          << (filter.group_size >= 0 ? " (the --group_size still applies)" : "") << ".\n";
      warn_once(type + "|ignored|" + filter.describe(), msg.str());
    }
    if (filter.group_size >= 0) {
      // Checked on its own, also when a --tile above missed: dropping the group size along with
      // an uncompiled --tile would let the steps below run a kernel of another group size.
      group_size_only = find_kernel(candidates, [&](Entry const &e) {
        return geom_of(e).group_size == filter.group_size;
      });
      if (group_size_only < 0) {
        // A group size no compiled tile has: any other kernel reads the scales at a different
        // granularity (wrong output, reads past the scale buffers), so this is an error, never
        // a fall back to the type default.
        std::cerr << "[gemm-solver] ERROR: --group_size=" << filter.group_size
                  << " is not supported for '" << type << "'; the compiled group size(s):";
        std::set<int> compiled;  // one pass over the candidates, ascending, each once
        for (Entry const &e : candidates) compiled.insert(geom_of(e).group_size);
        for (int gs : compiled)
          std::cerr << ' ' << (gs == 0 ? std::string("none (no block scaling)") : std::to_string(gs));
        std::cerr << ".\n";
        note("unsupported group size");
        return -1;
      }
      solver_group_size = filter.group_size;  // the solver below may still choose the tile
    }
  }

  // 2. The built-in solver (built_in_tile_solver(): kHybrid by default, the cost model or the
  //    learned model alone, or per call), among the compiled tiles, on the device facts
  //    `device_of()` reports. CUTLASS_GEMM_TILE_SELECTOR=off skips it and keeps the steps below,
  //    and so does a device that reports no usable XeCore or EU count.
  if (apps::gemm::TileSolver const *solver = built_in_tile_solver(solver_choice)) {
    std::vector<apps::gemm::TileCandidate> tiles;
    std::vector<int> index;  // position in `candidates` of each scored tile
    for (size_t i = 0; i < candidates.size(); ++i) {
      TileGeom const g = geom_of(candidates[i]);
      if (solver_group_size >= 0 && g.group_size != solver_group_size) {
        continue;
      }
      tiles.push_back(
          apps::gemm::TileCandidate{g.wg_m, g.wg_n, g.wg_k, g.sg_m, g.sg_n, g.group_size, nullptr});
      index.push_back(int(i));
    }
    apps::gemm::TileProblem problem;
    problem.gemm_type = type.c_str();
    problem.m = m; problem.n = n; problem.k = k;
    apps::gemm::TilePick pick;
    if (!tiles.empty() && solver->unsupported(problem, tiles.data(), int(tiles.size())) == nullptr) {
      apps::gemm::TileDevice const &device = device_of();
      if (device.valid()) {
        pick = solver->solve(problem, tiles.data(), int(tiles.size()), device);
      } else {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
          std::cerr << "[gemm-solver] WARNING: the device reports no usable XeCore or EU "
                    << "count; the tile solver is skipped (the steps after it pick the tile).\n";
        }
      }
    }
    if (pick.index >= 0) {
      note(pick.reason[0] != '\0' ? pick.reason : pick.solver);
      return index[pick.index];
    }
  }

  // 3. --group_size (alone or after a missed --tile), with no tile chosen for it by step 2 (the
  //    selector is off or the type isn't one of the twelve). Prefer the type's
  //    default tile when its group size matches what was asked -- "the default tile" is what
  //    CUTLASS_GEMM_TILE_SELECTOR=off --group_size=<the default's> should mean -- and only
  //    fall back to whichever matching tile registered first when the default's group size
  //    differs (or there is no default).
  if (group_size_only >= 0) {
    int const default_idx = find_kernel(candidates, [&](Entry const &e) {
      return is_default_of(e) && geom_of(e).group_size == filter.group_size;
    });
    note(default_idx >= 0 ? "type default (group size)" : "group size, first compiled");
    return default_idx >= 0 ? default_idx : group_size_only;
  }

  // 4. The type's default config: the tile its list marks IS_DEFAULT.
  {
    int chosen = find_kernel(candidates, [&](Entry const &e) { return is_default_of(e); });
    if (chosen >= 0) { note("type default"); return chosen; }
  }

  // 5. Whatever registered first. Only worth a warning if there was a real choice.
  if (candidates.size() > 1) {
    std::cerr << "[gemm-solver] WARNING: no default tile for '" << type << "' at "
              << m << 'x' << n << 'x' << k << "; using the first of " << candidates.size()
              << " compiled configs (" << name_of(candidates[0]) << ").\n";
  }
  note("first compiled");
  return 0;
}

}  // namespace cutlass::benchmark
