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

// Host-only checks for the tile solver (gemm_tile_solver.hpp), no device code:
//
//   gemm_tile_solver_tool <device> select <rows.csv>          picks and relative costs for "dtype,M,N,K" rows
//   gemm_tile_solver_tool <device> cost   <rows.csv>          relative cost for "dtype,M,N,K,WGMxWGNxWGKxSGMxSGN" rows
//   gemm_tile_solver_tool list                                the tile list of every type, "dtype,tile"
//   gemm_tile_solver_tool hybrid-gate                         the hybrid's constants (gemm_solver.hpp): the margin
//                                                               within which the cost model's pick runs, and the
//                                                               narrow-N gate, as a CSV header and one row
//   gemm_tile_solver_tool <device> check  [rows.csv]          self-test, exit 1 on a failure: select_tile()
//                                                               equals a brute-force pick over the type's list
//                                                               (whole, per group size, random compiled subsets)
//                                                               on the rows plus 400 generated shapes per type,
//                                                               and pick_best_solution() falls back to the
//                                                               next-best compiled tile as documented
//   gemm_tile_solver_tool <device> time   <rows.csv> [reps]   host time of the solver per call, and of the
//                                                               whole pick_best_solution() path
//
// <device> is the device facts the model reads (gemm_tile_rules.hpp), as the SYCL device of the
// measurements being scored reports them: --xe-cores N --eus-per-xe-core N, both required,
// and --llc-bytes N (global_mem_cache_size; left out = unknown, as the launcher treats a 0).
// The device's class, where it is not the default: --device-class a (DeviceFacts::device_class), or
// --dpas-rate N, the fact a run reports (the class that reports that rate). A class alone sets the rate
// the launcher reports for it (dpas_rate_of); both together must agree, or the tool prints the usage (exit 2).
// dtype is a name of tile_solver::kDtypeNames. A header line is skipped.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

// The CMake build defines SYCL_INTEL_TARGET (as 1) for every target of the tree, this host-only tool
// included, but the tool has no device and compiles without -fsycl-targets. The tool is about the
// model, so it drops the define: the non-CRI gate (kTileSolverTarget) must not depend on its value.
#undef SYCL_INTEL_TARGET

#include "../runner/gemm_solver.hpp"

namespace ts = cutlass::benchmark::tile_solver;

namespace {

struct Row {
  ts::Dtype dtype;
  std::string dtype_name;
  long long m, n, k;
  std::string tile;
};

std::vector<Row> read_rows(char const* path) {
  std::vector<Row> rows;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string f[5];
    for (int i = 0; i < 5 && std::getline(ss, f[i], ','); ++i) {}
    Row r;
    r.dtype = ts::dtype_of_name(f[0].c_str());
    if (r.dtype == ts::Dtype::kCount) continue;  // header or unsupported
    r.dtype_name = f[0];
    r.m = std::atoll(f[1].c_str()); r.n = std::atoll(f[2].c_str()); r.k = std::atoll(f[3].c_str());
    r.tile = f[4];
    rows.push_back(r);
  }
  return rows;
}

std::string tile_text(ts::Tile const& t) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%ux%ux%ux%ux%u", t.wg_m, t.wg_n, t.wg_k, t.sg_m, t.sg_n);
  return buf;
}

struct FakeEntry {
  std::string name;
  cutlass::benchmark::TileGeom geom;
  bool is_default = false;
};

// The configs of one type as the registry holds them: name + geometry.
std::vector<FakeEntry> fake_candidates(ts::Dtype d) {
  std::vector<FakeEntry> out;
  ts::DtypeList const list = ts::dtype_list(d);
  for (int i = 0; i < list.count; ++i) {
    ts::Tile const& t = list.tiles[i];
    FakeEntry e;
    e.geom = {t.wg_m, t.wg_n, t.wg_k, t.sg_m, t.sg_n, t.wg_k, t.group_size};
    e.name = std::string(ts::type_name(d)) + "_WG" + std::to_string(t.wg_m) + "x" +
             std::to_string(t.wg_n) + "x" + std::to_string(t.wg_k) + "_SG" +
             std::to_string(t.sg_m) + "x" + std::to_string(t.sg_n) + "x" + std::to_string(t.wg_k);
    out.push_back(e);
  }
  return out;
}

// Brute force: the position in the type's list of the lowest cost among the tiles of `group_size`
// (any if < 0) whose bit is set in `allowed`, costs within select_tile's 1e-12 relative tolerance
// going to the earlier tile. -1 when no tile qualifies.
int brute_force_pick(ts::Dtype d, long long m, long long n, long long k, ts::DeviceFacts const& device,
                     int group_size, uint64_t allowed, double* best_cost_out) {
  ts::DtypeList const list = ts::dtype_list(d);
  int best = -1;
  double best_cost = 0;
  for (int i = 0; i < list.count; ++i) {
    if (((allowed >> i) & 1) == 0 || (group_size >= 0 && list.tiles[i].group_size != group_size)) {
      continue;
    }
    double const cost = ts::predict_tile_cost(d, m, n, k, list.tiles[i], device);
    if (best < 0 || cost < best_cost * (1.0 - 1e-12)) {
      best = i;
      best_cost = cost;
    }
  }
  *best_cost_out = best_cost;
  return best;
}

// select_tile() against the brute-force pick above, over the whole list or the tiles of `allowed`.
// Returns the number of failures.
int check_select_equals_brute_force(ts::Dtype d, long long m, long long n, long long k, ts::DeviceFacts const& device,
                                    int group_size, uint64_t allowed = ts::kAllTiles) {
  ts::DtypeList const list = ts::dtype_list(d);
  double best_cost = 0;
  int const best = brute_force_pick(d, m, n, k, device, group_size, allowed, &best_cost);
  ts::Selection sel{};
  bool const ok = ts::select_tile(d, m, n, k, device, &sel, group_size, allowed);
  if (best < 0) {
    return ok ? 1 : 0;  // no tile qualifies: select_tile must say so
  }
  if (!ok) {
    return 1;
  }
  double const rel = std::fabs(sel.predicted_cost - best_cost) / best_cost;
  // The same tile, or a tile the brute force also calls a tie.
  if (sel.index == best || rel <= 1e-12) {
    return 0;
  }
  std::fprintf(stderr, "FAIL %s %lldx%lldx%lld gs=%d allowed=%llx: select_tile %s (%.9g) vs brute force %s (%.9g)\n",
               ts::dtype_name(d), m, n, k, group_size, (unsigned long long)allowed, tile_text(sel.tile).c_str(),
               sel.predicted_cost, tile_text(list.tiles[best]).c_str(), best_cost);
  return 1;
}

// pick_best_solution() on the cost model with the model's pick missing from the compiled configs, once
// with no --group_size and once per group size of the type (the solver is then narrowed to that size).
// The hook scores only the compiled tiles, so the tile the model ranks next runs.
int check_fallbacks(ts::DeviceFacts const& device) {
  namespace cb = cutlass::benchmark;
  int failures = 0;
  // Everything below tests the solver's path; a gate that read "off" (a build define the tool did not
  // drop) would make every pick the type default and every comparison meaningless.
  if (!cb::kTileSolverTarget) {
    std::fprintf(stderr, "FAIL kTileSolverTarget is false in the host tool\n");
    return 1;
  }
  auto const cost_model = cutlass::apps::gemm::GemmTileSolver::kCostModel;
  auto name_of = [](FakeEntry const& e) -> std::string const& { return e.name; };
  auto geom_of = [](FakeEntry const& e) { return e.geom; };
  auto is_default_of = [](FakeEntry const& e) { return e.is_default; };
  auto device_of = [&]() -> ts::DeviceFacts const& { return device; };
  for (int di = 0; di < ts::kNumDtypes; ++di) {
    ts::Dtype const d = ts::Dtype(di);
    std::vector<FakeEntry> cands = fake_candidates(d);
    if (cands.size() < 3) {
      continue;
    }
    cands[cands.size() / 2].is_default = true;
    std::string const type = ts::type_name(d);
    int const m = 1536, n = 4096, k = 2048;
    std::set<int> sizes{-1};  // -1: no --group_size
    for (FakeEntry const& e : cands) {
      sizes.insert(e.geom.group_size);
    }
    for (int gs : sizes) {
      cb::TileFilter filter;
      filter.group_size = gs;
      std::string const label = type + (gs >= 0 ? " gs=" + std::to_string(gs) : std::string());
      std::string why;
      int const full = cb::pick_best_solution(cands, name_of, geom_of, is_default_of, type, m, n, k, device_of,
                                              filter, &why, cost_model);
      ts::Selection sel{};
      if (!ts::select_tile(d, m, n, k, device, &sel, gs) || full < 0 ||
          !(cb::solver_tile_of(cands[full].geom) == sel.tile)) {
        std::fprintf(stderr, "FAIL %s: full list did not give the solver's pick\n", label.c_str());
        ++failures;
        continue;
      }
      // Drop the picked tile from the compiled configs: the next-best compiled tile runs, and it is
      // the one a brute force over the list positions still compiled ranks first (of the asked group
      // size, if any). Compared by tile geometry, so the check does not depend on the index mapping.
      std::vector<FakeEntry> trimmed = cands;
      trimmed.erase(trimmed.begin() + full);
      uint64_t const compiled = ts::kAllTiles & ~(uint64_t(1) << full);  // candidates are the list in order
      double expect_cost = 0;
      int const expect_pos = brute_force_pick(d, m, n, k, device, gs, compiled, &expect_cost);
      if (expect_pos < 0) {
        continue;  // the picked tile was the only one of this group size
      }
      int const fb = cb::pick_best_solution(trimmed, name_of, geom_of, is_default_of, type, m, n, k, device_of,
                                            filter, &why, cost_model);
      ts::Tile const want = ts::dtype_list(d).tiles[expect_pos];
      if (fb < 0 || !(cb::solver_tile_of(trimmed[fb].geom) == want)) {
        std::fprintf(stderr, "FAIL %s: tile missing from the compiled configs, got %d (%s), want next-best %s\n",
                     label.c_str(), fb, why.c_str(), tile_text(want).c_str());
        ++failures;
      }
      // The same shape again: the cached answer must be the same pick.
      if (cb::pick_best_solution(trimmed, name_of, geom_of, is_default_of, type, m, n, k, device_of, filter, &why,
                                 cost_model) != fb) {
        std::fprintf(stderr, "FAIL %s: the cached answer changed the pick\n", label.c_str());
        ++failures;
      }
    }
  }
  return failures;
}

double percentile(std::vector<double>& v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min<size_t>(v.size() - 1, size_t(p * v.size()))];
}

// Parses a whole positive finite number into `out`; anything else (inf, 1e999, nan, a value too large
// for an integer fact included) leaves `out` untouched and returns false. icpx compiles host code
// with fast math by default, which may fold std::isfinite and comparisons with NaN, so finiteness is
// checked on the bits, first (tile_nn::finite).
template <class T>
bool parse_positive(char const* text, T* out) {
  char* end = nullptr;
  double const v = std::strtod(text, &end);
  if (end == text || *end != '\0' || !cutlass::benchmark::tile_nn::finite(v) || !(v > 0.0)) return false;
  if constexpr (std::is_integral_v<T>) {
    if (v > double(std::numeric_limits<T>::max())) return false;
  }
  *out = T(v);
  return true;
}

// Takes the device flags and their values out of argv, leaving the program name and the
// positional arguments. A required fact (--xe-cores, --eus-per-xe-core) with a missing or
// non-positive value stays 0, so the facts are invalid and main() prints the usage. A given
// --llc-bytes or --dpas-rate that is not a positive finite number, or a --device-class that is not a
// class name, or a --dpas-rate that is not the rate of the --device-class given with it, sets
// g_bad_device_flag: main() prints the usage too. Left out, they mean "not reported"; a class given
// without a rate takes the rate the launcher reports for it.
bool g_bad_device_flag = false;

ts::DeviceFacts take_device_flags(int& argc, char** argv) {
  ts::DeviceFacts device;
  double dpas_rate = 0.0;
  bool class_given = false;
  bool class_valid = false;
  int out = 1;
  auto optional_positive = [](char const* flag, char const* value, auto* fact) {
    if (parse_positive(value, fact)) return;
    std::fprintf(stderr, "%s %s: expected a positive finite number\n", flag, value);
    g_bad_device_flag = true;
  };
  for (int i = 1; i < argc; ++i) {
    char const* flag = argv[i];
    char const* value = i + 1 < argc ? argv[i + 1] : "";
    if (std::strcmp(flag, "--xe-cores") == 0) parse_positive(value, &device.xe_cores);
    else if (std::strcmp(flag, "--eus-per-xe-core") == 0) parse_positive(value, &device.eus_per_xe_core);
    else if (std::strcmp(flag, "--llc-bytes") == 0) optional_positive(flag, value, &device.llc_bytes);
    else if (std::strcmp(flag, "--dpas-rate") == 0) optional_positive(flag, value, &dpas_rate);
    else if (std::strcmp(flag, "--device-class") == 0) {
      class_given = true;
      class_valid = ts::parse_device_class(value, &device.device_class);
      if (!class_valid) {
        std::fprintf(stderr, "--device-class %s: expected a or default\n", value);
        g_bad_device_flag = true;
      }
    }
    else { argv[out++] = argv[i]; continue; }
    ++i;
  }
  argc = out;
  device.dpas_rate = dpas_rate;
  if (!class_given) {
    device.device_class = ts::device_class_of_dpas_rate(dpas_rate);
  } else if (class_valid) {
    if (dpas_rate == 0.0) {
      device.dpas_rate = ts::dpas_rate_of(device.device_class);
    } else if (ts::device_class_of_dpas_rate(dpas_rate) != device.device_class) {
      std::fprintf(stderr, "--dpas-rate %g is not the rate of the --device-class given\n", dpas_rate);
      g_bad_device_flag = true;
    }
  }
  return device;
}

}  // namespace

int main(int argc, char** argv) {
  ts::DeviceFacts const device = take_device_flags(argc, argv);
  bool const list_mode = argc >= 2 && std::strcmp(argv[1], "list") == 0;
  bool const check_mode = argc >= 2 && std::strcmp(argv[1], "check") == 0;
  bool const gate_mode = argc >= 2 && std::strcmp(argv[1], "hybrid-gate") == 0;
  bool const no_device_mode = list_mode || gate_mode;
  if (g_bad_device_flag || argc < 2 || (!no_device_mode && ((argc < 3 && !check_mode) || !device.valid()))) {
    std::fprintf(stderr,
                 "usage: %s --xe-cores N --eus-per-xe-core N [--llc-bytes N] [--device-class a | --dpas-rate N]"
                 " select|cost|time <rows.csv> [reps]\n"
                 "       %s --xe-cores N --eus-per-xe-core N [--llc-bytes N] [--device-class a | --dpas-rate N]"
                 " check [rows.csv]\n"
                 "       %s list | hybrid-gate\n", argv[0], argv[0], argv[0]);
    return 2;
  }
  std::string const mode = argv[1];
  if (mode == "list") {
    for (int d = 0; d < ts::kNumDtypes; ++d) {
      ts::DtypeList const list = ts::dtype_list(ts::Dtype(d));
      for (int i = 0; i < list.count; ++i)
        std::printf("%s,%s\n", ts::dtype_name(ts::Dtype(d)), tile_text(list.tiles[i]).c_str());
    }
    return 0;
  }
  if (gate_mode) {
    namespace cb = cutlass::benchmark;
    std::printf("margin,narrow_max_n,narrow_width_factor\n%.12g,%lld,%d\n", cb::kCostModelMargin,
                (long long)cb::kNarrowNMaxN, cb::kNarrowNWidthFactor);
    return 0;
  }
  if (check_mode) {
    std::vector<Row> rows;
    if (argc > 2) {
      rows = read_rows(argv[2]);
    }
    // Deterministic generated shapes: M, N, K from 1 up to 32767 on a log scale, so decode, tails and big shapes all appear.
    // Each random draw is its own statement: the operands of one expression are evaluated in an
    // unspecified order, which would give a different shape list on each compiler.
    unsigned long long x = 0x9E3779B97F4A7C15ull;
    auto next = [&] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
    auto dim = [&] {
      long long const high = 1LL << (next() % 15);
      unsigned long long const span = 1ull << (next() % 15);
      long long const low = (long long)(next() % span);
      return high | low;
    };
    for (int d = 0; d < ts::kNumDtypes; ++d) {
      for (int i = 0; i < 400; ++i) {
        rows.push_back(Row{ts::Dtype(d), ts::dtype_name(ts::Dtype(d)), dim(), dim(), dim(), ""});
      }
    }
    int failures = 0;
    long long checked = 0;
    for (auto const& r : rows) {
      failures += check_select_equals_brute_force(r.dtype, r.m, r.n, r.k, device, -1);
      ++checked;
      std::set<int> sizes;  // every group size the type's list has
      ts::DtypeList const list = ts::dtype_list(r.dtype);
      for (int i = 0; i < list.count; ++i) {
        sizes.insert(list.tiles[i].group_size);
      }
      if (sizes.size() > 1 || (sizes.size() == 1 && *sizes.begin() != 0)) {
        for (int gs : sizes) {
          failures += check_select_equals_brute_force(r.dtype, r.m, r.n, r.k, device, gs);
          ++checked;
        }
      }
      // A random non-empty subset of the list, as a build that compiles only part of it (the fallback).
      uint64_t const allowed = (next() & next()) | (uint64_t(1) << (next() % list.count));
      failures += check_select_equals_brute_force(r.dtype, r.m, r.n, r.k, device, -1, allowed);
      ++checked;
    }
    failures += check_fallbacks(device);
    std::printf("check: %lld select-vs-brute-force comparisons, %d failure(s)\n", checked, failures);
    return failures == 0 ? 0 : 1;
  }
  std::vector<Row> rows = read_rows(argv[2]);
  if (rows.empty()) {
    std::fprintf(stderr, "%s: no usable rows in %s\n", argv[0], argv[2]);
    return 2;
  }
  if (mode == "select") {
    std::printf("dtype,M,N,K,tile,cost\n");
    for (auto const& r : rows) {
      ts::Selection s;
      if (!ts::select_tile(r.dtype, r.m, r.n, r.k, device, &s)) continue;
      std::printf("%s,%lld,%lld,%lld,%s,%.12g\n", r.dtype_name.c_str(), r.m, r.n, r.k,
                  tile_text(s.tile).c_str(), s.predicted_cost);
    }
  } else if (mode == "cost") {
    std::printf("dtype,M,N,K,tile,cost\n");
    for (auto const& r : rows) {
      unsigned v[5];
      if (std::sscanf(r.tile.c_str(), "%ux%ux%ux%ux%u", &v[0], &v[1], &v[2], &v[3], &v[4]) != 5) continue;
      ts::Tile t{uint16_t(v[0]), uint16_t(v[1]), uint16_t(v[2]), uint16_t(v[3]), uint16_t(v[4]), 0};
      std::printf("%s,%lld,%lld,%lld,%s,%.12g\n", r.dtype_name.c_str(), r.m, r.n, r.k, r.tile.c_str(),
                  ts::predict_tile_cost(r.dtype, r.m, r.n, r.k, t, device));
    }
  } else if (mode == "time") {
    int const reps = argc > 3 ? std::atoi(argv[3]) : 20;
    using clock = std::chrono::steady_clock;
        std::vector<double> per_call;
    per_call.reserve(rows.size() * reps);
    // Overhead of the timer itself.
    std::vector<double> empty;
    for (int i = 0; i < 100000; ++i) {
      auto a = clock::now(); auto b = clock::now();
      empty.push_back(std::chrono::duration<double, std::micro>(b - a).count());
    }
    double const timer_us = percentile(empty, 0.5);
    ts::Selection s{};
    double sink = 0;
    for (int rep = 0; rep < reps; ++rep) {
      for (auto const& r : rows) {
        auto a = clock::now();
        ts::select_tile(r.dtype, r.m, r.n, r.k, device, &s);
        auto b = clock::now();
        sink += s.predicted_cost;
        per_call.push_back(std::chrono::duration<double, std::micro>(b - a).count());
      }
    }
    // Same loop without the per-call timer: mean from the total.
    auto t0 = clock::now();
    for (int rep = 0; rep < reps; ++rep)
      for (auto const& r : rows) { ts::select_tile(r.dtype, r.m, r.n, r.k, device, &s); sink += s.predicted_cost; }
    auto t1 = clock::now();
    double const mean_total = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double(rows.size()) * reps);
    double sum = 0; for (double v : per_call) sum += v;
    double const per_call_max = *std::max_element(per_call.begin(), per_call.end());
    std::vector<double> sorted = per_call;
    std::printf("solver: calls=%zu  mean=%.3f us (total/N)  per-call timer: mean=%.3f p50=%.3f p99=%.3f p99.9=%.3f max=%.3f us (timer overhead ~%.3f us)\n",
                per_call.size(), mean_total, sum / per_call.size() - timer_us, percentile(sorted, 0.5) - timer_us,
                percentile(sorted, 0.99) - timer_us, percentile(sorted, 0.999) - timer_us, per_call_max - timer_us, timer_us);

    // The per-thread cache: a few distinct shapes repeated (a serving loop), against all rows in turn (always cold).
    for (int asked : {1, 16}) {
      int const distinct = int(std::min<size_t>(size_t(asked), rows.size()));  // fewer rows than asked: say so
      std::vector<double> hot;
      size_t const stride = std::max<size_t>(1, rows.size() / 17);  // 0 below 17 rows collapses every "distinct" case to row 0
      for (int rep = 0; rep < 200000; ++rep) {
        auto const& r = rows[(size_t(rep) % distinct) * stride % rows.size()];
        auto a = clock::now();
        ts::select_tile_cached(r.dtype, r.m, r.n, r.k, device, &s);
        auto b = clock::now();
        sink += s.predicted_cost;
        hot.push_back(std::chrono::duration<double, std::micro>(b - a).count());
      }
      double hsum = 0; for (double v : hot) hsum += v;
      std::printf("select_tile_cached, %d distinct shape(s) repeated: mean=%.3f p50=%.3f p99=%.3f us\n", distinct,
                  hsum / hot.size() - timer_us, percentile(hot, 0.5) - timer_us, percentile(hot, 0.99) - timer_us);
    }

    // The whole solver path (solver + candidate scan), the way gemm_launch calls it.
    std::vector<FakeEntry> cands[ts::kNumDtypes];
    for (int d = 0; d < ts::kNumDtypes; ++d) cands[d] = fake_candidates(ts::Dtype(d));
    auto name_of = [](FakeEntry const& e) -> std::string const& { return e.name; };
    auto geom_of = [](FakeEntry const& e) { return e.geom; };
    auto is_default_of = [](FakeEntry const& e) { return e.is_default; };
    std::vector<double> whole;
    whole.reserve(rows.size() * reps);
    for (int rep = 0; rep < reps; ++rep) {
      for (auto const& r : rows) {
        std::string type = ts::type_name(r.dtype);
        auto a = clock::now();
        int idx = cutlass::benchmark::pick_best_solution(cands[int(r.dtype)], name_of, geom_of, is_default_of, type,
                                                         int(r.m), int(r.n), int(r.k),
                                                         [&]() -> ts::DeviceFacts const& { return device; });
        auto b = clock::now();
        sink += idx;
        whole.push_back(std::chrono::duration<double, std::micro>(b - a).count());
      }
    }
    double wsum = 0; for (double v : whole) wsum += v;
    double const whole_max = *std::max_element(whole.begin(), whole.end());
    std::vector<double> ws = whole;
    std::printf("pick_best_solution (solver + candidate scan, %zu candidates max): mean=%.3f p50=%.3f p99=%.3f max=%.3f us\n",
                cands[int(ts::Dtype::kE4m3)].size(), wsum / whole.size() - timer_us, percentile(ws, 0.5) - timer_us,
                percentile(ws, 0.99) - timer_us, whole_max - timer_us);
    std::printf("(sink %g)\n", sink);
  } else {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
  }
  return 0;
}
