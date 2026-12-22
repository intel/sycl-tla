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
    \brief The one interface every built-in tile solver of the dense GEMM implements, and the two
    policies composed from it.

    A solver gets a problem (gemm type, M, N, K, batch, feature bits), the compiled candidate tiles
    of the type and the device, and returns the index of the candidate it picks, with its predicted
    time when it has one:

      TileSolver::solve(problem, tiles, n_tiles, device[, candidate_us]) -> TilePick
      TileSolver::unsupported(problem, tiles, n_tiles)   -> null, or why the solver cannot model it
      TileSolver::fitted_for(problem, device)            -> inside the device / batch it was fitted on
      TileSolver::predict_us(problem, tile, device)      -> one candidate's predicted time, or -1

    solve() scores the candidates once; with `candidate_us` it also hands back each candidate's
    predicted time (-1 where the solver has none), which is how the hybrid checks its margin
    without scoring the candidates a second time.

    The implementations live next to their models and use nothing but their own model:
    CostModelTileSolver (gemm_tile_solver.hpp, the closed-form cost model) and LearnedTileSolver
    (gemm_tile_nn.hpp). The policies below see only this interface. gemm_solver.hpp
    built_in_tile_solver() builds the three a launch can ask for (GemmTileSolver in
    gemm_launch_options.hpp).

    Feature bits (TileProblem::features) name problem features a solver may not model. None is
    defined yet; one is added with the feature it names (e.g. a stream-K decomposition): the cost
    model models it first, and the learned model claims it only after it has been retrained on
    measurements of it (gemm_tile_nn.md, "Adding a feature or a tile").

    Host-only, header-only, no allocation.
*/

#pragma once

#include <cstdint>
#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "gemm_tile_rules.hpp"

namespace cutlass::apps::gemm {

/// A problem to pick a tile for.
struct TileProblem {
  /// Canonical gemm type name (GEMM_TAG_LIST in gemm_tile_list.hpp), never an alias.
  char const *gemm_type = nullptr;
  int64_t m = 0, n = 0, k = 0;
  /// Batch count (the L mode).
  int32_t batch = 1;
  /// Problem features (bits), none defined yet; see the file comment.
  uint32_t features = 0;
};

/// The device a launch runs on: the facts it reports at run time (gemm_tile_rules.hpp), the same
/// fields as the device fields of TileQuery; 0 = not reported.
using TileDevice = benchmark::tile_solver::DeviceFacts;

/// One compiled configuration of a gemm type: a candidate tile a solver can pick.
struct TileCandidate {
  /// Workgroup tile (M, N, K).
  int32_t wg_m, wg_n, wg_k;
  /// Subgroup tile (M, N); the subgroup K equals wg_k.
  int32_t sg_m, sg_n;
  /// K elements per scale factor for block-scaled types; 0 for the others.
  int32_t group_size;
  /// Full configuration name, e.g. "GemmBF16_RRR_WG256x512x32_SG64x64x32".
  char const *name;
};

/// One problem to choose a tile for, as the tile selector hook (gemm_tile_selector.hpp) hands it
/// to gemm_solver.hpp built_in_select_tile(). The device fields describe the device the launch
/// runs on; each is 0 when the launch API could not determine it.
struct TileQuery {
  /// Canonical gemm type name (GEMM_TAG_LIST in gemm_tile_list.hpp), never an alias.
  char const *gemm_type;
  int64_t m, n, k;
  /// Batch count (the L mode of the problem shape).
  int32_t batch;
  /// Xe cores the kernel is scheduled over.
  int32_t xe_cores;
  /// EUs per Xe core (SYCL max_compute_units / xe_cores).
  int32_t eus_per_xe_core;
  /// Last-level cache bytes (SYCL global_mem_cache_size).
  double llc_bytes;
  /// Maximum GPU clock in MHz (SYCL max_clock_frequency).
  double clock_mhz;
  /// Device memory bytes (SYCL global_mem_size).
  double memory_bytes;
  /// Memory bus width in bits and memory clock in MHz (SYCL ext_intel_memory_bus_width and
  /// ext_intel_memory_clock_rate).
  double memory_bus_bits;
  double memory_clock_mhz;
  /// DPAS issue rate per EU and clock: 2 on CRI SKU1, else 1.
  double dpas_rate;
  /// Device class (gemm_tile_rules.hpp DeviceClass), from the PCI device id.
  benchmark::tile_solver::DeviceClass device_class;
};

/// built_in_select_tile() return value meaning "no pick, use the fallback choice".
inline constexpr int kTileSelectDeclined = 1;

/// The device fields of a query, as a TileDevice.
inline TileDevice tile_device_of(TileQuery const &query) {
  TileDevice device;
  device.xe_cores = query.xe_cores;
  device.eus_per_xe_core = query.eus_per_xe_core;
  device.llc_bytes = query.llc_bytes;
  device.clock_mhz = query.clock_mhz;
  device.memory_bytes = query.memory_bytes;
  device.memory_bus_bits = query.memory_bus_bits;
  device.memory_clock_mhz = query.memory_clock_mhz;
  device.dpas_rate = query.dpas_rate;
  device.device_class = query.device_class;
  return device;
}

/// The device fields of a query, filled from `device`.
inline void describe_tile_device(TileDevice const &device, TileQuery &query) {
  query.xe_cores = device.xe_cores;
  query.eus_per_xe_core = device.eus_per_xe_core;
  query.llc_bytes = device.llc_bytes;
  query.clock_mhz = device.clock_mhz;
  query.memory_bytes = device.memory_bytes;
  query.memory_bus_bits = device.memory_bus_bits;
  query.memory_clock_mhz = device.memory_clock_mhz;
  query.dpas_rate = device.dpas_rate;
  query.device_class = device.device_class;
}

/// A solver's answer.
struct TilePick {
  /// Into the candidate tiles, -1 = no pick.
  int index = -1;
  /// The picking solver's predicted kernel time in us, -1 = none.
  double predicted_us = -1.0;
  /// Which solver picked, and why (static strings).
  char const *solver = "";
  char const *reason = "";
};

/// The interface. Implementations are stateless after construction, so one instance serves every
/// thread.
class TileSolver {
public:
  virtual ~TileSolver() = default;

  /// Short name for logs: "cost model", "learned model", "hybrid".
  virtual char const *name() const = 0;

  /// Null when this solver models the problem's type and features and every candidate tile;
  /// otherwise why not, as a static string.
  virtual char const *unsupported(TileProblem const &problem, TileCandidate const *tiles,
                                  int n_tiles) const = 0;

  /// True when the solver models this batch count on this device (its facts valid). The selector
  /// hook declines outside; gemm_solver.hpp's pick then keys on M, N and K alone.
  virtual bool fitted_for(TileProblem const &problem, TileDevice const &device) const = 0;

  /// The candidate this solver picks, or index -1. `candidate_us`, if given, has room for
  /// `n_tiles` values and receives this solver's predicted time of each candidate (-1 = none).
  virtual TilePick solve(TileProblem const &problem, TileCandidate const *tiles, int n_tiles,
                         TileDevice const &device, double *candidate_us = nullptr) const = 0;

  /// This solver's predicted time of one candidate in us, or -1 when it has no prediction.
  virtual double predict_us(TileProblem const &problem, TileCandidate const &tile,
                            TileDevice const &device) const = 0;
};

/// `first` picks, unless it predicts `second`'s pick within `margin` (relative) of its own pick:
/// then `second`'s pick runs. With no pick from `first`, `second`'s. Inside that margin `first`
/// cannot tell the two apart, and `second` is independent evidence.
class DeferWithinMargin final : public TileSolver {
public:
  DeferWithinMargin(char const *name, TileSolver const &first, TileSolver const &second,
                    double margin, char const *deferred_reason)
      : name_(name), first_(first), second_(second), margin_(margin),
        deferred_reason_(deferred_reason) {}

  char const *name() const override { return name_; }

  /// Supported wherever either solver is: with `first` unsupported, `second` picks.
  char const *unsupported(TileProblem const &problem, TileCandidate const *tiles,
                          int n_tiles) const override {
    char const *a = first_.unsupported(problem, tiles, n_tiles);
    return a == nullptr ? nullptr : second_.unsupported(problem, tiles, n_tiles);
  }

  bool fitted_for(TileProblem const &problem, TileDevice const &device) const override {
    return first_.fitted_for(problem, device);
  }

  /// `first` scores the candidates once; its predicted time of `second`'s pick comes from that
  /// same pass. `candidate_us` receives `first`'s times. With `first` unsupported (unsupported()
  /// above), `first` is never called: `second` alone picks, same as unsupported() promises.
  TilePick solve(TileProblem const &problem, TileCandidate const *tiles, int n_tiles,
                 TileDevice const &device, double *candidate_us = nullptr) const override {
    if (first_.unsupported(problem, tiles, n_tiles) != nullptr) {
      return second_.solve(problem, tiles, n_tiles, device, candidate_us);
    }
    constexpr int kStackTiles = 64;
    double stack[kStackTiles];
    std::vector<double> heap;
    double *us = candidate_us;
    if (us == nullptr) {
      if (n_tiles > kStackTiles) {
        heap.resize(size_t(n_tiles));
      }
      us = n_tiles > kStackTiles ? heap.data() : stack;
    }
    TilePick const s = second_.solve(problem, tiles, n_tiles, device);
    TilePick const f = first_.solve(problem, tiles, n_tiles, device, us);
    if (f.index < 0) {
      return s;
    }
    if (s.index >= 0 && s.index != f.index) {
      double const s_us = us[s.index];
      if (s_us >= 0.0 && s_us <= (1.0 + margin_) * f.predicted_us) {
        return TilePick{s.index, s_us, second_.name(), deferred_reason_};
      }
    }
    return f;
  }

  double predict_us(TileProblem const &problem, TileCandidate const &tile,
                    TileDevice const &device) const override {
    return first_.predict_us(problem, tile, device);
  }

private:
  char const *name_;
  TileSolver const &first_;
  TileSolver const &second_;
  double margin_;
  char const *deferred_reason_;
};

/// `preferred` picks, except for a narrow-N problem where its tile is far wider than N: when
/// N <= `max_n` and the pick's WG_N >= `width_factor` * N (most of each work-group's columns are
/// padding), `fallback`'s pick runs instead. A gate on the problem and the pick, built only from the
/// interface. In the hybrid (gemm_solver.hpp kNarrowNMaxN, which says why and what hardware showed):
/// a cost model times the padding of a mostly empty tile, a learned model with few narrow-N
/// training rows may not.
class NarrowNGate final : public TileSolver {
public:
  NarrowNGate(TileSolver const &preferred, TileSolver const &fallback, int64_t max_n, int width_factor,
              char const *reason)
      : preferred_(preferred), fallback_(fallback), max_n_(max_n), width_factor_(width_factor),
        reason_(reason) {}

  char const *name() const override { return preferred_.name(); }

  char const *unsupported(TileProblem const &problem, TileCandidate const *tiles,
                          int n_tiles) const override {
    return preferred_.unsupported(problem, tiles, n_tiles);
  }

  bool fitted_for(TileProblem const &problem, TileDevice const &device) const override {
    return preferred_.fitted_for(problem, device);
  }

  TilePick solve(TileProblem const &problem, TileCandidate const *tiles, int n_tiles,
                 TileDevice const &device, double *candidate_us = nullptr) const override {
    TilePick const pick = preferred_.solve(problem, tiles, n_tiles, device, candidate_us);
    if (pick.index < 0 || problem.n > max_n_ ||
        int64_t(tiles[pick.index].wg_n) < int64_t(width_factor_) * problem.n) {
      return pick;
    }
    TilePick narrow = fallback_.solve(problem, tiles, n_tiles, device);
    if (narrow.index < 0) {
      return pick;
    }
    narrow.reason = reason_;
    return narrow;
  }

  double predict_us(TileProblem const &problem, TileCandidate const &tile,
                    TileDevice const &device) const override {
    return preferred_.predict_us(problem, tile, device);
  }

private:
  TileSolver const &preferred_;
  TileSolver const &fallback_;
  int64_t max_n_;
  int width_factor_;
  char const *reason_;
};

/// `preferred` solves every problem it supports (TileSolver::unsupported() is null); every other
/// problem goes to `fallback`, with one line on stderr per gemm type and reason. This is how a
/// feature or a tile the learned model was never trained on reaches the cost model first.
class RouteBySupport final : public TileSolver {
public:
  RouteBySupport(TileSolver const &preferred, TileSolver const &check, TileSolver const &fallback)
      : preferred_(preferred), check_(check), fallback_(fallback) {}

  char const *name() const override { return preferred_.name(); }

  char const *unsupported(TileProblem const &problem, TileCandidate const *tiles,
                          int n_tiles) const override {
    char const *a = check_.unsupported(problem, tiles, n_tiles);
    return a == nullptr ? nullptr : fallback_.unsupported(problem, tiles, n_tiles);
  }

  bool fitted_for(TileProblem const &problem, TileDevice const &device) const override {
    return preferred_.fitted_for(problem, device);
  }

  TilePick solve(TileProblem const &problem, TileCandidate const *tiles, int n_tiles,
                 TileDevice const &device, double *candidate_us = nullptr) const override {
    char const *why = check_.unsupported(problem, tiles, n_tiles);
    if (why == nullptr) {
      return preferred_.solve(problem, tiles, n_tiles, device, candidate_us);
    }
    if (fallback_.unsupported(problem, tiles, n_tiles) != nullptr) {
      return TilePick{};
    }
    TilePick pick = fallback_.solve(problem, tiles, n_tiles, device, candidate_us);
    if (pick.index >= 0) {
      pick.reason = why;
      note_once(problem.gemm_type, why);
    }
    return pick;
  }

  double predict_us(TileProblem const &problem, TileCandidate const &tile,
                    TileDevice const &device) const override {
    return check_.unsupported(problem, &tile, 1) == nullptr
               ? preferred_.predict_us(problem, tile, device)
               : fallback_.predict_us(problem, tile, device);
  }

private:
  void note_once(char const *gemm_type, char const *why) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (noted_.emplace(gemm_type ? gemm_type : "?", why).second) {
      std::fprintf(stderr, "[xe-gemm] tile-select: %s: %s; the %s picks instead of the %s.\n",
                   gemm_type ? gemm_type : "?", why, fallback_.name(), preferred_.name());
    }
  }

  TileSolver const &preferred_;
  TileSolver const &check_;
  TileSolver const &fallback_;
  mutable std::mutex mutex_;
  mutable std::set<std::pair<std::string, std::string>> noted_;
};

} // namespace cutlass::apps::gemm
