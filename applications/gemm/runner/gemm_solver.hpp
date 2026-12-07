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
    from the cost-model solver of `gemm_tile_solver.hpp` (bf16, fp16, fp32, tf32, fp8, MX fp8,
    MX fp4), which chooses among the tiles the binary carries. There is no table of shapes. For a
    type the solver does not cover, or with the solver disabled, a designated per-type default tile
    is used.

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

    A type's default tile is the row its tile list (`gemm_tile_list.hpp`) marks IS_DEFAULT; the solver
    uses it when the cost model does not choose (it is disabled, or the type is not one of the twelve
    it covers). There is no table of shapes or of tiles in this file.
*/

#pragma once

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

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

// False when CUTLASS_GEMM_DISABLE_TILE_SOLVER is set to anything but "0" (read once), and on a
// device build that is not CRI: the model coefficients (gemm_tile_rules.hpp) describe the Xe3p
// kernel only. The test is the one cutlass/cutlass.h uses to normalize SYCL_INTEL_TARGET (35 = CRI,
// 20 = anything else), made on __SYCL_TARGET_INTEL_GPU_CRI__ itself so it does not depend on whether
// cutlass.h was included first. A TU without SYCL_INTEL_TARGET keeps the solver on; the CMake build
// defines it for every target, so the host-only gemm_tile_solver_tool #undefs it itself.
inline bool tile_solver_enabled() {
#if defined(SYCL_INTEL_TARGET) && !__SYCL_TARGET_INTEL_GPU_CRI__
  return false;
#else
  static const bool enabled = [] {
    char const *v = std::getenv("CUTLASS_GEMM_DISABLE_TILE_SOLVER");
    return v == nullptr || std::string(v) == "0";
  }();
  return enabled;
#endif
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

inline TileFilter filter_of(tile_solver::Tile const &t) {
  TileFilter f;
  f.wg_m = t.wg_m; f.wg_n = t.wg_n; f.wg_k = t.wg_k;
  f.sg_m = t.sg_m; f.sg_n = t.sg_n; f.group_size = t.group_size;
  return f;
}

// Bit i is set when position i of `dtype`'s tile list is compiled into this binary.
template <class Entry, class GeomOf>
inline uint64_t compiled_tile_mask(tile_solver::Dtype dtype, std::vector<Entry> const &candidates, GeomOf geom_of) {
  tile_solver::DtypeList const list = tile_solver::dtype_list(dtype);
  uint64_t mask = 0;
  for (Entry const &e : candidates) {
    tile_solver::Tile const t = solver_tile_of(geom_of(e));
    for (int i = 0; i < list.count; ++i) {
      if (list.tiles[i] == t) {
        mask |= uint64_t(1) << i;
      }
    }
  }
  return mask;
}

// Warns once per type and missing tile (not per shape: the set of keys stays as small as the type's
// tile list however many distinct M a serving loop sends; the text names the first shape that hit it).
inline void warn_uncompiled(std::string const &type, tile_solver::Tile const &t, int m, int n, int k, bool next_best) {
  std::ostringstream tile;
  tile << t.wg_m << 'x' << t.wg_n << 'x' << t.wg_k << 'x' << t.sg_m << 'x' << t.sg_n << 'g' << t.group_size;
  std::ostringstream msg;
  msg << "[gemm-solver] WARNING: tile " << t.wg_m << 'x' << t.wg_n << 'x' << t.wg_k << " (sub-group " << t.sg_m
      << 'x' << t.sg_n << ") selected for '" << type << "' at " << m << 'x' << n << 'x' << k
      << " is not compiled into this binary; falling back to "
      << (next_best ? "the compiled tile the model ranks next" : "the type default") << ".\n";
  warn_once(type + "|uncompiled|" + tile.str(), msg.str());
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
//   2. for the twelve types gemm_tile_solver.hpp covers: the tile of the type's list that the
//      cost model of gemm_tile_solver.hpp predicts lowest-cost on `device` (a --group_size narrows
//      the list to that group size),
//   3. a --group_size (alone, or with a --tile that matched nothing), for a type or a build the
//      model does not cover: the type's default config if it has that group size, else the
//      first config with it (a group size no compiled config has is an error, returns -1),
//   4. the type's default config (the tile its list marks IS_DEFAULT),
//   5. the first registered config for the type.
// Returns -1 when nothing is compiled for the type, or no compiled config has the --group_size.
// `device_of()` returns the device facts (tile_solver::DeviceFacts const &); it is called only when
// step 2 runs, so a disabled solver or a type it does not cover never queries the device.
template <class Entry, class NameOf, class GeomOf, class IsDefaultOf, class DeviceOf>
inline int pick_best_solution(std::vector<Entry> const &candidates, NameOf name_of,
                              GeomOf geom_of, IsDefaultOf is_default_of, std::string const &type, int m, int n,
                              int k, DeviceOf device_of, TileFilter const &filter = TileFilter{},
                              std::string *reason = nullptr) {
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

  // 2. The cost-model solver, for the twelve dense types it covers (gemm_tile_solver.hpp): the
  //    lowest-cost tile of the type's list, among the compiled configs.
  //    CUTLASS_GEMM_DISABLE_TILE_SOLVER=1 skips it and keeps the steps below.
  if (tile_solver_enabled()) {
    tile_solver::Dtype const dtype = tile_solver::dtype_of_type(type.c_str());
    tile_solver::Selection sel;
    tile_solver::DeviceFacts const *device = nullptr;
    if (dtype != tile_solver::Dtype::kCount) {
      device = &device_of();
      if (!device->valid()) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
          std::cerr << "[gemm-solver] WARNING: the device reports no usable XeCore or EU "
                    << "count; the tile solver is skipped (the steps after it pick the tile).\n";
        }
      }
    }
    if (device != nullptr && device->valid() &&
        tile_solver::select_tile_cached(dtype, m, n, k, *device, &sel, solver_group_size)) {
      TileFilter const solved = filter_of(sel.tile);
      int chosen = find_kernel(candidates,
                               [&](Entry const &e) { return solved.matches(geom_of(e)); });
      if (chosen >= 0) {
        note("tile solver (cost model)");
        return chosen;
      }
      // The model's pick is not compiled into this binary (a sharded or trimmed build): run the
      // compiled tile the model ranks next instead, so a missing tile costs a little, not the
      // whole model. The same select_tile, restricted to the compiled tiles of the list (and to the
      // requested group size, if one was asked for), and cached like the pick itself.
      uint64_t const compiled = compiled_tile_mask(dtype, candidates, geom_of);
      tile_solver::Selection next;
      bool cached = false;
      int best = -1;
      if (tile_solver::select_tile_cached(dtype, m, n, k, *device, &next, solver_group_size, compiled, &cached)) {
        TileFilter const ranked_next = filter_of(next.tile);
        best = find_kernel(candidates, [&](Entry const &e) { return ranked_next.matches(geom_of(e)); });
      }
      // A cache hit means this shape already went through here: no message to build, no lock to take.
      if (!cached || best < 0) {
        warn_uncompiled(type, sel.tile, m, n, k, best >= 0);
      }
      if (best >= 0) {
        note("tile solver (next-best compiled tile)");
        return best;
      }
    }
  }

  // 3. --group_size (alone or after a missed --tile), with no tile chosen for it by step 2 (the
  //    solver is disabled, the type isn't one of the twelve it covers, or its pick wasn't
  //    compiled). Prefer the type's
  //    default tile when its group size matches what was asked -- "the default tile" is what
  //    CUTLASS_GEMM_DISABLE_TILE_SOLVER=1 --group_size=<the default's> should mean -- and only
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
