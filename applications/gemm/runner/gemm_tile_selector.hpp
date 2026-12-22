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
    \brief Host side of the tile selector hook: which built-in solver picks the tile of a
    by-type-name gemm_launch(gemm_type, ...), with a per-problem cache of its answer.

      (unset), CUTLASS_GEMM_TILE_SELECTOR=hybrid        the built-in hybrid solver (gemm_solver.hpp
                                                        built_in_tile_solver()): the learned model
                                                        (gemm_tile_nn.hpp + its weights), which
                                                        runs the cost model's pick
                                                        (gemm_tile_solver.hpp) when it predicts
                                                        it within 1 % of its own, and the cost
                                                        model alone where the learned model was
                                                        not trained (a type, feature or tile)
      CUTLASS_GEMM_TILE_SELECTOR=model                  the learned model alone
      CUTLASS_GEMM_TILE_SELECTOR=cost-model             the cost-model solver alone
      CUTLASS_GEMM_TILE_SELECTOR=off                    no model: each type's default tile (also "0", "none", "")
      CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1              print, once per problem, which tile
                                                        ran and who chose it

    Any other value is reported in one warning and the hybrid is used.

    GemmLaunchOptions::tile_solver chooses one of the built-in solvers per call instead (it wins
    over the variable). The built-in solver answers through the hook for batch 1 on a device that
    reports its facts (TileSolver::fitted_for(); the learned model also needs the clock and the cache size).
    Elsewhere it declines and gemm_solver.hpp pick_best_solution() picks: the same solver keyed on
    M, N and K (a batched launch runs its MxNxK tile; the hybrid uses the cost model where the
    learned model lacks the clock), or the type's default tile on a device with no usable XeCore
    or EU count. The active process default is printed once, on the first by-type-name launch,
    when one of these variables is set (with none set, nothing is printed). With the selector off
    and no verbose report, TileSelection::enabled() is false and gemm_launch() calls the built-in
    solver directly, on every launch, with nothing cached. On a non-CRI build (gemm_solver.hpp
    kTileSolverTarget) the built-in solvers are off for every choice, so the hook is off too.

    The launch always runs a compiled configuration of the requested type: a solver only ever
    returns an index into the candidates it was handed, which are exactly the configurations
    compiled for that type.

    Every decision is cached per (gemm type, M, N, K, batch, device, Xe cores, group size, solver),
    a problem with no pick included, so a problem is solved at most once rather than once per
    launch. A repeat launch allocates nothing: each thread's recent answers are checked with no
    lock, the cache under a reader lock.

    Host-only -- no SYCL or CUTLASS device headers -- so it can be tested without a GPU.
*/

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gemm_launch_options.hpp"
#include "gemm_solver.hpp"
#include "gemm_tile_nn.hpp"
#include "gemm_tile_solve.hpp"

namespace cutlass::apps::gemm::detail {

/// Environment variable naming the process default solver: "hybrid", "model", "cost-model" or
/// "off".
using benchmark::kTileSelectorEnv;
/// Environment variable that turns on the once-per-problem report of who chose the tile.
constexpr char const *kTileSelectorVerboseEnv = "CUTLASS_GEMM_TILE_SELECTOR_VERBOSE";

/// What the environment asks for. built_in_model: the process default asks a built-in solver
/// ("hybrid", "model" and "cost-model" choose which, gemm_solver.hpp parse_tile_solver()). Both
/// it and verbose false means the hook is off. announce: a tile selector variable is set, so the
/// active solver is named once on stderr (TileSelection::process()); with none set and verbose
/// off nothing is printed.
struct TileSelectorSettings {
  bool verbose = false;
  bool built_in_model = false;
  bool announce = false;

  /// On a non-CRI build (gemm_solver.hpp kTileSolverTarget) built_in_model is never set: the
  /// solvers are off there, so the hook is off too (launches run exactly as without it).
  static TileSelectorSettings from_env() {
    TileSelectorSettings settings;
    char const *value = std::getenv(kTileSelectorEnv);
    bool const legacy_off = value == nullptr && benchmark::legacy_disable_tile_solver();
    settings.announce =
        value != nullptr ||
        benchmark::legacy_disable_means_off(std::getenv("CUTLASS_GEMM_DISABLE_TILE_SOLVER"), value);
    if (!legacy_off) {
      // CUTLASS_GEMM_DISABLE_TILE_SOLVER alone means off (one warning).
      benchmark::TileSolverSetting const setting = benchmark::parse_tile_solver(value);
      if (setting.invalid) {
        std::fprintf(stderr,
                     "[xe-gemm] WARNING: %s='%s' is not a known keyword; expected %s. Using the "
                     "built-in hybrid.\n",
                     kTileSelectorEnv, value, benchmark::kTileSolverKeywords);
      }
      settings.built_in_model =
          benchmark::kTileSolverTarget && setting.solver != GemmTileSolver::kOff;
    }
    if (char const *verbose = std::getenv(kTileSelectorVerboseEnv)) {
      settings.verbose = verbose[0] != '\0' && std::strcmp(verbose, "0") != 0;
    }
    return settings;
  }
};

/// Asks the built-in solver, per problem, for the tile, and remembers the answer.
class TileSelection {
public:
  explicit TileSelection(TileSelectorSettings settings)
      : verbose_(settings.verbose), built_in_model_(settings.built_in_model) {
    if (built_in_model_ && verbose_) {
      std::fprintf(stderr, "[xe-gemm] tile-select: built-in model %s.\n",
                   benchmark::tile_nn::kModelId);
    }
  }

  /// The instance gemm_launch() uses, configured from the environment on first use. Names the
  /// active process-default solver once, on first use, when a tile selector variable is set or
  /// the report is verbose (TileSelectorSettings::announce); silent otherwise.
  static TileSelection &process() {
    static TileSelectorSettings const settings = TileSelectorSettings::from_env();
    static TileSelection instance(settings);
    [[maybe_unused]] static bool const reported = settings.announce || settings.verbose
                                     ? (instance.report_active_solver(), true)
                                     : false;
    return instance;
  }

  /// One line on stderr naming the solver unpinned launches use by default.
  void report_active_solver() const {
    char const *built_in = benchmark::tile_solver_name(GemmTileSolver::kDefault);
    if (built_in_model_) {
      std::fprintf(stderr,
                   "[xe-gemm] tile-select: tile solver = %s (learned model %s, cost model; "
                   "%s=%s, GemmLaunchOptions::tile_solver per call)\n",
                   built_in, benchmark::tile_nn::kModelId, kTileSelectorEnv,
                   benchmark::kTileSolverKeywords);
    } else {
      std::fprintf(stderr,
                   "[xe-gemm] tile-select: tile solver = off: each type's default tile "
                   "(%s; GemmLaunchOptions::tile_solver overrides per call)\n",
                   kTileSelectorEnv);
    }
  }

  /// False when the selector is off (a non-CRI build, or CUTLASS_GEMM_TILE_SELECTOR=off) and the
  /// report is not verbose: the caller then skips this class and runs the built-in solver directly.
  bool enabled() const { return built_in_model_ || verbose_; }

  /// Index of the candidate to run for this problem. `make_tiles()` returns the candidate
  /// list as a std::vector<TileCandidate>; `describe_device(query)` fills the query's device
  /// fields; `built_in()` returns the built-in solver's index, or -1 if it has none. Each is only
  /// called on the first request for a problem. `group_size` is the MX group size the caller
  /// requires of every candidate, -1 for none: the same shape with another required group size
  /// has another candidate list, so it is another problem. `solver` other than kDefault is the
  /// call's own choice of built-in solver (GemmLaunchOptions::tile_solver): it is asked even with
  /// the selector off, and is part of the problem too. Returns -1 only when the built-in solver
  /// does; that answer is cached too, so a problem with no pick is not solved again on every
  /// launch.
  ///
  /// A repeat request costs no allocation: each thread's own small table of recent answers is
  /// checked first with no lock, then the shared cache under a shared (reader) lock. A new problem
  /// is solved with no lock held (the built-in solvers are stateless and const) and takes the
  /// exclusive lock only to insert its answer, so a lookup of an already cached shape never waits
  /// behind another thread's solve. The cache itself is bounded (kMaxCacheEntries): once full it
  /// is cleared before the next insert, trading its history for a bounded footprint.
  template <class MakeTiles, class DescribeDevice, class BuiltIn>
  int choose(char const *gemm_type, int m, int n, int k, int batch, int device, int sm_count,
             int group_size, MakeTiles &&make_tiles, DescribeDevice &&describe_device,
             BuiltIn &&built_in, GemmTileSolver solver = GemmTileSolver::kDefault) {
    KeyView const view{gemm_type != nullptr ? std::string_view(gemm_type) : std::string_view(),
                       {m, n, k, batch, device, sm_count, group_size, int(solver)}};
    RecentAnswer &last = recent_answer(view);
    if (last.owner == id_ && view == last.key) {
      return last.chosen;
    }
    {
      std::shared_lock<std::shared_mutex> lock(mutex_);
      if (auto it = cache_.find(view); it != cache_.end()) {
        last.remember(id_, view, it->second);
        return it->second;
      }
    }

    std::vector<TileCandidate> const tiles = make_tiles();
    double predicted_us = -1.0;
    char const *source = nullptr;  // which built-in solver picked, and why
    int chosen = -1;
    if (built_in_model_ || solver != GemmTileSolver::kDefault) {
      chosen = ask_built_in(gemm_type, m, n, k, batch, tiles, describe_device, &predicted_us,
                            &source, solver);
    }
    bool const hooked = chosen >= 0;
    if (!hooked) {
      chosen = built_in();
    }
    {
      std::unique_lock<std::shared_mutex> lock(mutex_);
      if (auto it = cache_.find(view); it != cache_.end()) {  // another thread solved it meanwhile
        last.remember(id_, view, it->second);
        return it->second;
      }
      insert_cached(view, chosen);
    }

    if (verbose_) {
      report_device(device, describe_device);
    }
    if (verbose_ && chosen >= 0) {
      char const *name = tiles[chosen].name ? tiles[chosen].name : "?";
      if (hooked) {
        std::fprintf(stderr, "[xe-gemm] tile-select %s %dx%dx%d l=%d: %s (built-in %s", gemm_type,
                     m, n, k, batch, name, benchmark::tile_solver_name(solver));
        if (source != nullptr) {
          std::fprintf(stderr, ", %s", source);
        }
        if (predicted_us >= 0.0) {
          std::fprintf(stderr, ", predicted %.2f us", predicted_us);
        }
        std::fprintf(stderr, ")\n");
      } else {
        std::fprintf(stderr, "[xe-gemm] tile-select %s %dx%dx%d l=%d: %s (built-in)\n",
                     gemm_type, m, n, k, batch, name);
      }
    }

    last.remember(id_, view, chosen);
    return chosen;
  }

private:
  /// Prints, once per device, the device facts the solvers read (the training's collect step
  /// records them from this line).
  template <class DescribeDevice>
  void report_device(int device, DescribeDevice &describe_device) {
    {
      std::unique_lock<std::shared_mutex> lock(mutex_);
      if (!reported_devices_.insert(device).second) {
        return;
      }
    }
    TileQuery query{};
    describe_device(query);
    std::fprintf(stderr,
                 "[xe-gemm] tile-select device %d: xe_cores=%d eus_per_xe_core=%d llc_bytes=%.0f "
                 "clock_mhz=%.0f memory_bytes=%.0f memory_bus_bits=%.0f memory_clock_mhz=%.0f dpas_rate=%g\n",
                 device, int(query.xe_cores), int(query.eus_per_xe_core), query.llc_bytes, query.clock_mhz,
                 query.memory_bytes, query.memory_bus_bits, query.memory_clock_mhz, query.dpas_rate);
  }

  /// (m, n, k, batch, device, Xe cores, group size, solver).
  using Ints = std::array<int, 8>;
  struct Key {
    std::string type;
    Ints ints;
  };
  struct KeyView {
    std::string_view type;
    Ints ints;
    bool operator==(Key const &k) const { return type == k.type && ints == k.ints; }
  };
  /// Orders Key and KeyView alike (the integers first, the cheaper test), so a lookup by KeyView
  /// builds no std::string.
  struct KeyLess {
    using is_transparent = void;
    static std::pair<Ints const &, std::string_view> tie(Key const &k) { return {k.ints, k.type}; }
    static std::pair<Ints const &, std::string_view> tie(KeyView const &k) { return {k.ints, k.type}; }
    template <class A, class B>
    bool operator()(A const &a, B const &b) const { return tie(a) < tie(b); }
  };
  /// One of a thread's recent answers, for whichever TileSelection (by id_) gave it. Entries of
  /// cache_ never change, so it stays right for as long as that instance lives; ids are never
  /// reused.
  struct RecentAnswer {
    uint64_t owner = 0;
    Key key;
    int chosen = -1;
    void remember(uint64_t id, KeyView const &view, int answer) {
      owner = id;
      key.type.assign(view.type.data(), view.type.size());  // reuses its capacity
      key.ints = view.ints;
      chosen = answer;
    }
  };
  /// The slot of `view` in this thread's table of recent answers (direct-mapped, kRecentSlots;
  /// a later problem of the same slot replaces it). The hash reads the integers and the last 8
  /// bytes of the name (where the type names differ); the slot's full key is compared after.
  static constexpr size_t kRecentSlots = 128;
  static RecentAnswer &recent_answer(KeyView const &view) {
    thread_local std::array<RecentAnswer, kRecentSlots> recent;
    uint64_t tail = 0;
    size_t const n = view.type.size() < 8 ? view.type.size() : 8;
    if (n > 0) {
      std::memcpy(&tail, view.type.data() + view.type.size() - n, n);
    }
    uint64_t h = tail ^ view.type.size();
    for (int v : view.ints) h = (h ^ uint32_t(v)) * 0x9e3779b97f4a7c15ull;
    return recent[(h >> 32) % kRecentSlots];
  }
  static uint64_t next_id() {
    static std::atomic<uint64_t> next{0};
    return ++next;
  }

  /// The built-in solver's index for this problem, or -1 if it declined (silently) or failed or
  /// answered outside the candidate list (after one warning).
  template <class DescribeDevice>
  int ask_built_in(char const *gemm_type, int m, int n, int k, int batch,
                   std::vector<TileCandidate> const &tiles, DescribeDevice &describe_device,
                   double *predicted_us, char const **source, GemmTileSolver solver) {
    TileQuery query{};
    query.gemm_type = gemm_type;
    query.m = m;
    query.n = n;
    query.k = k;
    query.batch = batch;
    describe_device(query);

    int index = -1;
    int const status = benchmark::built_in_select_tile(
        &query, tiles.data(), static_cast<int>(tiles.size()), &index, predicted_us, source, solver);
    if (status == kTileSelectDeclined) {
      return -1;
    }
    if (status != 0) {
      std::fprintf(stderr,
                   "[xe-gemm] WARNING: tile selector returned %d for %s %dx%dx%d; "
                   "using the built-in tile selection.\n",
                   status, gemm_type, m, n, k);
      return -1;
    }
    if (index < 0 || static_cast<std::size_t>(index) >= tiles.size()) {
      std::fprintf(stderr,
                   "[xe-gemm] WARNING: tile selector chose tile %d of %zu compiled "
                   "for %s %dx%dx%d; using the built-in tile selection.\n",
                   index, tiles.size(), gemm_type, m, n, k);
      return -1;
    }
    return index;
  }

  /// Upper bound on cache_'s size: once reached, the whole cache is dropped before the next
  /// insert, so a process that keeps seeing new (type, M, N, K, ...) problems (M as the token
  /// count, say) pays the solve cost again for its working set instead of growing host memory
  /// for the rest of the process. Called under mutex_'s exclusive lock.
  static constexpr size_t kMaxCacheEntries = 4096;
  void insert_cached(KeyView const &view, int chosen) {
    if (cache_.size() >= kMaxCacheEntries) {
      cache_.clear();
    }
    cache_.emplace(Key{std::string(view.type), view.ints}, chosen);
  }

  uint64_t const id_ = next_id();
  bool const verbose_ = false;
  bool const built_in_model_ = false;
  std::shared_mutex mutex_;
  std::map<Key, int, KeyLess> cache_;
  std::set<int> reported_devices_;
};

} // namespace cutlass::apps::gemm::detail
