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
    \brief Tile solver for the twelve dense 00_gemm types: picks the compiled tile with the lowest
    predicted cost for (type, M, N, K) on the device. Every rule and coefficient it reads is in
    gemm_tile_rules.hpp; the tiles it scores are in gemm_tile_list.hpp.

    Cost of one tile, in DPAS issues:
      K step    the largest of DPAS issue, L1 line touches, the load -> DPAS chain and L2 lines;
      compute   waves * (K steps * K step + epilogue), a wave = XeCores * work-groups per XeCore;
      DRAM      A, B and D bytes at the DRAM rate, by the segment law; the operand that does not
                stay in the last-level cache is read again per strip of the other;
      cost      sqrt(compute^2 + DRAM^2).
    Only the ranking matters, so no clock enters. Ties go to the earlier tile in the list.
*/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <utility>

#include "gemm_tile_list.hpp"
#include "gemm_tile_rules.hpp"
#include "gemm_tile_solve.hpp"

namespace cutlass::benchmark::tile_solver {

struct Tile {
  uint16_t wg_m, wg_n, wg_k, sg_m, sg_n;
  uint16_t group_size;  // block-scaling group size; 0 = no block scaling
};

inline bool operator==(Tile const& a, Tile const& b) {
  return a.wg_m == b.wg_m && a.wg_n == b.wg_n && a.wg_k == b.wg_k && a.sg_m == b.sg_m && a.sg_n == b.sg_n &&
         a.group_size == b.group_size;
}

// One tile list and one rules::kDtypeRules row per type.
enum class Dtype : uint8_t { kBf16, kFp16, kFp32, kTf32, kE4m3, kMxE4m3, kMxE2m1,
                             kE5m2, kMxE5m2, kMxE4m3Ssa, kMxE2m1Ssa, kMxE5m2Ssa, kCount };
inline constexpr int kNumDtypes = int(Dtype::kCount);
static_assert(sizeof(rules::kDtypeRules) / sizeof(rules::DtypeRules) == kNumDtypes,
              "one rules::kDtypeRules row per Dtype");

/////////////////////////////////////////////////////////////////////////////////////////////////
// Tile lists
/////////////////////////////////////////////////////////////////////////////////////////////////

#define GEMM_SOLVER_ROW(wm, wn, wk, sm, sn, gs, def) {wm, wn, wk, sm, sn, gs},
inline constexpr Tile kListBf16[] = {GEMM_TILES_BF16(GEMM_SOLVER_ROW)};
inline constexpr Tile kListFp16[] = {GEMM_TILES_FP16(GEMM_SOLVER_ROW)};
inline constexpr Tile kListFp32[] = {GEMM_TILES_FP32(GEMM_SOLVER_ROW)};
inline constexpr Tile kListTf32[] = {GEMM_TILES_TF32(GEMM_SOLVER_ROW)};
inline constexpr Tile kListE4m3[] = {GEMM_TILES_E4M3(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE4m3[] = {GEMM_TILES_MX_E4M3(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE2m1[] = {GEMM_TILES_MX_E2M1(GEMM_SOLVER_ROW)};
inline constexpr Tile kListE5m2[] = {GEMM_TILES_E5M2(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE5m2[] = {GEMM_TILES_MX_E5M2(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE4m3Ssa[] = {GEMM_TILES_MX_E4M3_SSA(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE2m1Ssa[] = {GEMM_TILES_MX_E2M1_SSA(GEMM_SOLVER_ROW)};
inline constexpr Tile kListMxE5m2Ssa[] = {GEMM_TILES_MX_E5M2_SSA(GEMM_SOLVER_ROW)};
#undef GEMM_SOLVER_ROW

/// The tiles of one type, as the solver iterates them.
struct DtypeList {
  Tile const* tiles;
  int count;
};

inline DtypeList dtype_list(Dtype dt) {
#define GEMM_SOLVER_LIST(Name) return {kList##Name, int(sizeof(kList##Name) / sizeof(Tile))};
  switch (dt) {
    case Dtype::kBf16: GEMM_SOLVER_LIST(Bf16)
    case Dtype::kFp16: GEMM_SOLVER_LIST(Fp16)
    case Dtype::kFp32: GEMM_SOLVER_LIST(Fp32)
    case Dtype::kTf32: GEMM_SOLVER_LIST(Tf32)
    case Dtype::kE4m3: GEMM_SOLVER_LIST(E4m3)
    case Dtype::kMxE4m3: GEMM_SOLVER_LIST(MxE4m3)
    case Dtype::kE5m2: GEMM_SOLVER_LIST(E5m2)
    case Dtype::kMxE5m2: GEMM_SOLVER_LIST(MxE5m2)
    case Dtype::kMxE4m3Ssa: GEMM_SOLVER_LIST(MxE4m3Ssa)
    case Dtype::kMxE2m1Ssa: GEMM_SOLVER_LIST(MxE2m1Ssa)
    case Dtype::kMxE5m2Ssa: GEMM_SOLVER_LIST(MxE5m2Ssa)
    default: GEMM_SOLVER_LIST(MxE2m1)
  }
#undef GEMM_SOLVER_LIST
}

/// Per dtype: its gemm type name, and its name in the host tool's CSVs.
inline constexpr char const* kTypeNames[kNumDtypes] = {
    "GemmBF16_RRR", "GemmFP16_RRR", "GemmFP32_RRR", "GemmTF32_RRR",
    "GemmE4M3_RRR", "GemmMxE4M3_RRR", "GemmMxE2M1_RCR", "GemmE5M2_RRR", "GemmMxE5M2_RRR",
    "GemmMxE4M3ScalarScaleA_RRR", "GemmMxE2M1ScalarScaleA_RCR", "GemmMxE5M2ScalarScaleA_RRR"};
inline constexpr char const* kDtypeNames[kNumDtypes] = {
    "bfloat16", "float16", "float32", "tfloat32", "float8", "mxfloat8", "mxfloat4", "float8e5m2",
    "mxfloat8e5m2", "mxfloat8ssa", "mxfloat4ssa", "mxfloat8e5m2ssa"};

// kTypeNames names a registered gemm type or the solver silently never runs for it: a type renamed in
// GEMM_TAG_LIST (gemm_tile_list.hpp) without its entry here fails the build instead.
constexpr bool same_text(char const* a, char const* b) {
  if (a == nullptr || b == nullptr) {
    return false;
  }
  while (*a != '\0' && *a == *b) {
    ++a;
    ++b;
  }
  return *a == *b;
}
constexpr bool is_registered_gemm_type(char const* name) {
  bool found = false;
#define GEMM_SOLVER_TAG_NAME(tag, type_name, alias) found = found || same_text(name, type_name);
  GEMM_TAG_LIST(GEMM_SOLVER_TAG_NAME)
#undef GEMM_SOLVER_TAG_NAME
  return found;
}
constexpr bool every_type_name_is_registered() {
  for (int d = 0; d < kNumDtypes; ++d) {
    if (!is_registered_gemm_type(kTypeNames[d])) {
      return false;
    }
  }
  return true;
}
constexpr bool every_dtype_has_both_names() {
  for (int d = 0; d < kNumDtypes; ++d) {
    if (kTypeNames[d] == nullptr || kDtypeNames[d] == nullptr) {
      return false;
    }
  }
  return true;
}
static_assert(every_dtype_has_both_names(), "kTypeNames and kDtypeNames need one entry per Dtype, in the enum's order");
static_assert(every_type_name_is_registered(), "kTypeNames has a gemm type that GEMM_TAG_LIST does not register");

inline char const* type_name(Dtype d) { return kTypeNames[int(d)]; }
inline char const* dtype_name(Dtype d) { return kDtypeNames[int(d)]; }

/// The dtype of gemm type `type`, or kCount (also for null).
inline Dtype dtype_of_type(char const* type) {
  if (type == nullptr) {
    return Dtype::kCount;
  }
  for (int d = 0; d < kNumDtypes; ++d)
    if (std::strcmp(type, kTypeNames[d]) == 0) return Dtype(d);
  return Dtype::kCount;
}

/// The dtype named `name` in the host tool's CSVs, or kCount.
inline Dtype dtype_of_name(char const* name) {
  for (int d = 0; d < kNumDtypes; ++d)
    if (std::strcmp(name, kDtypeNames[d]) == 0) return Dtype(d);
  return Dtype::kCount;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// The model
/////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

inline double ceil_div(int64_t x, int64_t w) { return double((x + w - 1) / w); }

// The alignment a row pitch gives a 2D block load: gcd(pitch bytes, line bytes).
inline double pitch_alignment(int64_t pitch_bytes) {
  if (pitch_bytes <= 0) return rules::kLineBytes;
  int64_t const low = pitch_bytes & -pitch_bytes;
  return double(std::min<int64_t>(low, int64_t(rules::kLineBytes)));
}

}  // namespace detail

/// Relative cost (DPAS issues) of tile `t` of type `dt` at m x n x k (single batch). log2_swizzle < 0: the
/// row-by-row order, as the tile ranking has always costed it. log2_swizzle >= 0 (only for a class with
/// swizzle_raster): the work-groups start in strips of 1 << log2_swizzle M tiles, and the DRAM bytes are
/// those of that order.
inline double predict_tile_cost_at(Dtype dt, int64_t m, int64_t n, int64_t k, Tile const& t, DeviceFacts const& device,
                                   int log2_swizzle, bool swizzle_along_n = false, double* dram_share = nullptr) {
  using namespace rules;
  DtypeRules const& d = kDtypeRules[int(dt)];
  double const eb = d.element_bytes;
  double const wm = t.wg_m, wn = t.wg_n, wk = t.wg_k, sm = t.sg_m, sn = t.sg_n;
  double const xe_cores = device.xe_cores;
  double const eus = device.eus_per_xe_core;

  // Occupancy: sub-groups per work-group, work-groups per XeCore, work-groups per wave.
  double const sub_groups = double((t.wg_m / t.sg_m) * (t.wg_n / t.sg_n));
  int const per_core_limit = int(eus * kThreadsPerEu / sub_groups);
  double const wgs_per_core = std::clamp(per_core_limit, 1, kMaxWorkGroupsPerXeCore);
  double const wave = xe_cores * wgs_per_core;

  // Grid.
  double const tiles_m = detail::ceil_div(m, t.wg_m);
  double const tiles_n = detail::ceil_div(n, t.wg_n);
  double const k_steps = detail::ceil_div(k, t.wg_k);
  double const tiles = tiles_m * tiles_n;
  double const wgs_on_core = std::clamp(std::ceil(tiles / xe_cores), 1.0, wgs_per_core);
  double const waves = std::ceil(tiles / wave);

  // DPAS per sub-group and K step (fewer than 8 rows still issue a full DPAS).
  double const dpas = std::max(sm, kDpasRows) / kDpasRows * (sn / kDpasColumns) * (wk / d.k_per_dpas());

  // L1 line touches per sub-group and K step: A rows x K lines plus B K rows x fragments (paired
  // fragments share a line), each raised when the row pitch misaligns it.
  double const k_lines = std::max(1.0, std::ceil(wk * eb / kLineBytes));
  int const per_line = d.fragments_per_line();
  bool const paired = t.sg_n % int(kDpasColumns * per_line) == 0;
  double const b_fragments = paired ? sn / kDpasColumns / per_line : sn / kDpasColumns;
  double const a_width = std::min(kLineBytes, wk * eb);
  double const b_width = paired ? per_line * kDpasColumns * eb : kDpasColumns * eb;
  int64_t const k_pitch = int64_t(double(k) * eb);
  double const a_align = detail::pitch_alignment(k_pitch);
  double const b_align = detail::pitch_alignment(d.b_is_k_contiguous ? k_pitch : int64_t(double(n) * eb));
  double const a_misaligned = std::max(0.0, (a_width - a_align) / kLineBytes);
  double const b_misaligned = std::max(0.0, (b_width - b_align) / kLineBytes);
  double const prefetch = (wm + wn) * wk * eb / kLineBytes / sub_groups;
  double const touches = (sm * k_lines * (1.0 + kMisalignedTouchCost * a_misaligned) +
                          wk * b_fragments * (1.0 + kMisalignedTouchCost * b_misaligned)) * d.scale_touch_factor +
                         prefetch + (d.block_scaled ? kScaleTouchesPerKStep : 0.0);

  // One K step on the XeCore: the largest of its four limits. The two cache rates follow the
  // device's balance (DeviceFacts::balance()).
  double const l1_touches_per_dpas = kL1TouchesPerDpas * device.balance().l1_rate;
  double const l2_lines_per_dpas = kL2LinesPerDpas * device.balance().l2_rate;
  double const dpas_issue = sub_groups * wgs_on_core / eus * dpas;
  double const l1 = sub_groups * wgs_on_core * touches / l1_touches_per_dpas;
  double const chain = std::max(kLoadToDpasChainDpas + dpas + sub_groups * touches / l1_touches_per_dpas,
                                sub_groups / eus * dpas);
  double const l2 = wgs_on_core * (wm + wn) * wk * eb / (l2_lines_per_dpas * kLineBytes);
  double step = std::max({dpas_issue, l1, chain, l2});
  if (d.scalar_scale_a_slowdown_per_k_group > 0.0) {
    // Ramps in from kScalarScaleABusyStart of the XeCores busy to all busy.
    double const busy = std::clamp((tiles / xe_cores - kScalarScaleABusyStart) / (1.0 - kScalarScaleABusyStart), 0.0, 1.0);
    double const k_groups = t.group_size > 0 ? wk / t.group_size : 0.0;
    step *= 1.0 + d.scalar_scale_a_slowdown_per_k_group * std::max(0.0, k_groups - kScalarScaleAFreeKGroups) * busy;
  }
  double const epilogue = wm * wn * d.output_bytes / (kEpilogueLinesPerDpas * kLineBytes);
  double const compute = waves * (k_steps * step + epilogue);

  // DRAM bytes per DPAS issue, and the cost per byte of a `bytes`-long segment (segment law).
  double const dram_rate = kDramLinesPerDpasPerXeCore * device.balance().dram_rate * kLineBytes * xe_cores;
  auto const cost_per_byte = [&](double bytes) {
    double const segment = std::max(bytes, kMinDramSegmentBytes);
    return (1.0 + kDramSegmentOverheadBytes / segment) /
           (1.0 + kDramSegmentOverheadBytes / kDramReferenceSegmentBytes) / dram_rate;
  };
  double const a_bytes = double(m) * double(k) * eb;
  double const b_bytes = double(n) * double(k) * eb;
  if (log2_swizzle >= 0 && device.balance().swizzle_raster) {
    // Swizzled order: the work-groups are walked in strips; a wave is a block of R M tiles by C N tiles
    // (R * C = wave). Along M a strip is `swizzle` M tiles tall and spans all N tiles; along N it is
    // `swizzle` N tiles wide and spans all M tiles. Swizzle 0 is the order the grid launches in: the
    // scheduler walks the longer side's strips whole (a full column of M tiles when N is the longer
    // side, a full row of N tiles otherwise).
    bool const walks_m = tiles_n > tiles_m;  // the scheduler's raster order for the launched grid
    bool const by_m = log2_swizzle == 0 ? walks_m : !swizzle_along_n;
    double const swizzle = log2_swizzle == 0 ? (walks_m ? tiles_m : tiles_n)
                                         : double(1 << std::clamp(log2_swizzle, 0, kMaxLog2Swizzle));
    double const strip_tiles = by_m ? tiles_m : tiles_n;     // tiles along the strip's short side
    double const span_tiles = by_m ? tiles_n : tiles_m;      // tiles along the strip's long side
    double const strip = std::min({strip_tiles, wave, std::max(swizzle, std::ceil(wave / span_tiles))});
    double const span = std::min(span_tiles, std::floor(wave / strip));
    double const strips = std::ceil(strip_tiles / strip);
    double const waves_per_strip = std::ceil(span_tiles / span);
    // The strip's own operand is shared by its waves if it stays in the last-level cache next to the
    // other operand's wave footprint, else every wave reads it again; the other operand is read once
    // per strip unless it fits whole.
    double const strip_wm = by_m ? wm : wn, span_wm = by_m ? wn : wm;
    double const strip_bytes = strip * strip_wm * double(k) * eb;
    double const span_wave_bytes = span * span_wm * double(k) * eb;
    double const strip_total = by_m ? a_bytes : b_bytes;
    double const span_total = by_m ? b_bytes : a_bytes;
    double strip_reads = 1.0;
    if (strip_bytes + 2.0 * span_wave_bytes > device.llc_bytes) strip_reads = waves_per_strip;
    double span_reads = strips;
    if (span_total + 2.0 * strip_bytes <= device.llc_bytes) span_reads = 1.0;
    double const a_reads = by_m ? strip_reads : span_reads;
    double const b_reads = by_m ? span_reads : strip_reads;
    double const b_cost = cost_per_byte(d.b_is_k_contiguous ? wk * eb : wn * eb);
    double const a_extra = std::max(0.0, cost_per_byte(wk * eb) - b_cost);
    double const write_run = (by_m ? span : strip) * wn * d.output_bytes;
    double const write_law = (1.0 + kDramWriteRunOverheadBytes / write_run) /
                             (1.0 + kDramWriteRunOverheadBytes / kDramReferenceSegmentBytes);
    double const dram = (a_bytes * a_reads + b_bytes * b_reads) * b_cost + a_bytes * (a_reads - 1.0) * a_extra +
                        double(m) * double(n) * d.output_bytes * write_law / (kDramWriteToReadRate * dram_rate);
    if (dram_share != nullptr) *dram_share = dram / compute;
    return std::sqrt(compute * compute + dram * dram);
  }
  // The grid walks its longer side. The shorter side's ("fixed") operand is read once if it fits in
  // the last-level cache next to two strips of the other, else once per strip of the other, less
  // the share one wave spans.
  bool const along_n = tiles_n > tiles_m;
  double const fixed_strips = along_n ? tiles_m : tiles_n;
  double const other_strips = along_n ? tiles_n : tiles_m;
  double const fixed_bytes = along_n ? a_bytes : b_bytes;
  double const other_bytes = along_n ? b_bytes : a_bytes;
  double fixed_reads = 1.0;
  if (fixed_bytes + 2.0 * other_bytes / std::max(other_strips, 1.0) > device.llc_bytes) {
    double const share = std::clamp(wave / std::max(fixed_strips, 1.0) - 1.0, 0.0, 1.0);
    fixed_reads = wave >= fixed_strips ? share * waves + (1.0 - share) * other_strips : other_strips;
  }
  // Every read pays B's segment cost; walking N, A's re-reads also pay its shorter K segments.
  double const b_cost = cost_per_byte(d.b_is_k_contiguous ? wk * eb : wn * eb);
  double const a_extra = std::max(0.0, cost_per_byte(wk * eb) - b_cost);
  double const dram = (fixed_bytes * fixed_reads + other_bytes) * b_cost +
                      (along_n ? (fixed_bytes * fixed_reads - a_bytes) * a_extra : 0.0) +
                      double(m) * double(n) * d.output_bytes / (kDramWriteToReadRate * dram_rate);
  return std::sqrt(compute * compute + dram * dram);
}

/// The lowest cost of tile `t` over the strip orders its device class allows, and that order in
/// *log2_swizzle (0: the order the grid launches in) and *swizzle_along_n (strips of N tiles, walked down M).
inline double predict_tile_cost_swizzled(Dtype dt, int64_t m, int64_t n, int64_t k, Tile const& t, DeviceFacts const& device,
                                        int* log2_swizzle, bool* swizzle_along_n = nullptr, bool* eligible = nullptr) {
  *log2_swizzle = 0;
  if (eligible != nullptr) *eligible = false;
  if (swizzle_along_n != nullptr) *swizzle_along_n = false;
  rules::DtypeRules const& r = rules::kDtypeRules[int(dt)];
  // A device class with swizzle_raster still only swizzles a type whose swizzled order has measured
  // evidence on real hardware (rules::DtypeRules::swizzle_validated); the other types always get the
  // row-by-row order, regardless of swizzle_raster.
  if (!device.balance().swizzle_raster || !r.swizzle_validated) return predict_tile_cost_at(dt, m, n, k, t, device, -1);
  double dram_share = 0.0;
  double const base = predict_tile_cost_at(dt, m, n, k, t, device, 0, false, &dram_share);
  // An order only saves DRAM traffic: it cannot help a tile whose launched order is not DRAM-bound.
  if (dram_share < rules::kSwizzleMinDramShare) return base;
  // ... and only the re-reads of A and B: with D far larger than A and B, there is little to save.
  if (double(m + n) * double(k) * r.element_bytes < rules::kSwizzleMinReadShareOfD * double(m) * double(n) * r.output_bytes) return base;
  if (eligible != nullptr) *eligible = true;
  double best = base;
  for (int along_n = 0; along_n < 2; ++along_n) {
    // A strip as long as the whole side it is cut from is no strip: the walk becomes one column (or row)
    // of the grid. The model counts the operand re-reads such a walk saves, but not what it costs the
    // work-groups of a wave to read the same blocks of the other operand at once, so it is not tried;
    // a strip is always shorter than its side.
    double const side_tiles = detail::ceil_div(along_n != 0 ? n : m, along_n != 0 ? t.wg_n : t.wg_m);
    for (int s = 1; s <= rules::kMaxLog2Swizzle; ++s) {
      if (double(1 << s) >= side_tiles) break;
      double const cost = predict_tile_cost_at(dt, m, n, k, t, device, s, along_n != 0);
      if (cost < best * (1.0 - 1e-12)) {
        best = cost;
        *log2_swizzle = s;
        if (swizzle_along_n != nullptr) *swizzle_along_n = along_n != 0;
      }
    }
  }
  // The order has to beat the launched one by a margin; the model is not exact enough for less.
  if (best >= base * (1.0 - rules::kSwizzleMinGain)) {
    *log2_swizzle = 0;
    if (swizzle_along_n != nullptr) *swizzle_along_n = false;
    return base;
  }
  return best;
}

/// The cost the tile ranking uses: the row-by-row order's.
inline double predict_tile_cost(Dtype dt, int64_t m, int64_t n, int64_t k, Tile const& t, DeviceFacts const& device) {
  return predict_tile_cost_at(dt, m, n, k, t, device, -1);
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Selection
/////////////////////////////////////////////////////////////////////////////////////////////////

struct Selection {
  Tile tile;
  int index;           // position of the tile in the type's list
  double predicted_cost;  // relative cost in DPAS issues; only the ranking matters
  // Strip order of the work-groups: 0 = the order the grid launches in, s > 0 = strips of 1 << s M tiles
  // walked across N, s < 0 = strips of 1 << -s N tiles walked down M.
  int log2_swizzle = 0;
};

/// Bit i of an `allowed` mask stands for position i of the type's list (64 bits cover the longest list).
inline constexpr uint64_t kAllTiles = ~uint64_t(0);

/// The lowest-cost tile of `dt`'s list at m x n x k on `device`; `group_size` >= 0 keeps only tiles
/// of that group size, `allowed` only the list positions whose bit is set (a build that compiles
/// part of the list). False for a degenerate shape, invalid device facts or no qualifying tile.
inline bool select_tile(Dtype dt, int64_t m, int64_t n, int64_t k, DeviceFacts const& device, Selection* out,
                        int group_size = -1, uint64_t allowed = kAllTiles) {
  if (m <= 0 || n <= 0 || k <= 0 || dt == Dtype::kCount || !device.valid()) return false;
  constexpr double kTieTolerance = 1e-12;
  DtypeList const list = dtype_list(dt);
  int best = -1;
  int best_swizzle = 0;
  double best_cost = 0.0;
  // The row-by-row ranking picks the tile; a tile with a strip order replaces it only when its cost in
  // that order is lower by the same margin an order needs, so a model error in the orders cannot
  // reshuffle the tile choice of a shape that no order helps.
  int base = -1;
  double base_cost = 0.0;
  double base_best_cost = 0.0;
  int base_swizzle = 0;
  bool best_eligible = false;
  for (int i = 0; i < list.count; ++i) {
    if (group_size >= 0 && list.tiles[i].group_size != group_size) continue;
    if (((allowed >> i) & 1) == 0) continue;
    double const legacy = predict_tile_cost(dt, m, n, k, list.tiles[i], device);
    int order = 0;
    bool along_n = false;
    bool eligible = false;
    double const cost = predict_tile_cost_swizzled(dt, m, n, k, list.tiles[i], device, &order, &along_n, &eligible);
    if (base < 0 || legacy < base_cost * (1.0 - kTieTolerance)) {
      base = i;
      base_cost = legacy;
      base_best_cost = cost;
      base_swizzle = along_n ? -order : order;
    }
    if (best < 0 || cost < best_cost * (1.0 - kTieTolerance)) {
      best = i;
      best_cost = cost;
      best_swizzle = along_n ? -order : order;
      best_eligible = eligible;
    }
  }
  // A grid one tile wide (in the chosen tile's own geometry) has no strip order at all: test the
  // tile that would replace the row-by-row winner, not the winner's own grid, else a legacy winner
  // that happens to be one tile wide in M or N wrongly vetoes every order a narrower candidate tile
  // would otherwise be eligible for.
  bool const has_orders = best >= 0 && detail::ceil_div(m, list.tiles[best].wg_m) >= 2 &&
                          detail::ceil_div(n, list.tiles[best].wg_n) >= 2;
  // Revert to the row-by-row winner `base` when: the candidate tile is `base` already; its grid (or
  // the gate above) rules out any order at all; the model found it ineligible; its margin over the
  // legacy pick isn't enough; or -- the case a plain cost-formula mismatch could otherwise exploit --
  // its own chosen order is 0, i.e. swizzling bought it nothing, so the only reason it under-cut
  // `base` is the discrepancy between the row-by-row-order-0 branch of predict_tile_cost_at() and
  // predict_tile_cost()'s legacy formula, not a real strip-order gain.
  if (best >= 0 && best != base &&
      (!has_orders || !best_eligible || best_swizzle == 0 || best_cost >= base_best_cost * (1.0 - rules::kSwizzleMinGain))) {
    best = base;
    best_cost = base_best_cost;
    best_swizzle = base_swizzle;
  }
  if (best < 0) return false;
  out->log2_swizzle = best_swizzle;
  out->tile = list.tiles[best];
  out->index = best;
  out->predicted_cost = best_cost;
  return true;
}

/// select_tile() behind a per-thread, direct-mapped 64-entry cache keyed by (device, type, group
/// size, allowed mask, m, n, k); no allocation. `*hit`, if given, says whether the cache answered.
inline bool select_tile_cached(Dtype dt, int64_t m, int64_t n, int64_t k, DeviceFacts const& device, Selection* out,
                               int group_size = -1, uint64_t allowed = kAllTiles, bool* hit = nullptr) {
  struct Entry {
    int64_t m, n, k;
    int32_t key;  // dtype and group size; an empty entry has m == 0, which no query can match
    uint64_t allowed;
    DeviceFacts device;
    Selection selection;
  };
  if (hit != nullptr) *hit = false;
  if (m <= 0 || n <= 0 || k <= 0 || dt == Dtype::kCount) return false;
  constexpr int kEntries = 64;
  static thread_local Entry cache[kEntries] = {};
  int32_t const key = int32_t(dt) | (group_size + 1) << 8;
  uint64_t h = uint64_t(m) * 0x9E3779B97F4A7C15ull ^ (uint64_t(n) + 0x632BE59BD9B4E019ull) * 0xC2B2AE3D27D4EB4Full ^
               (uint64_t(k) + 0x165667B19E3779F9ull) * 0x27D4EB2F165667C5ull ^ uint64_t(key) ^
               allowed * 0xFF51AFD7ED558CCDull;
  Entry& e = cache[(h ^ (h >> 29)) % kEntries];
  if (e.key == key && e.m == m && e.n == n && e.k == k && e.allowed == allowed && e.device == device) {
    *out = e.selection;
    if (hit != nullptr) *hit = true;
    return true;
  }
  if (!select_tile(dt, m, n, k, device, out, group_size, allowed)) return false;
  e.m = m; e.n = n; e.k = k; e.key = key; e.allowed = allowed; e.device = device; e.selection = *out;
  return true;
}

}  // namespace cutlass::benchmark::tile_solver

namespace cutlass::apps::gemm {

/// The cost model above behind the TileSolver interface (gemm_tile_solve.hpp). It searches its own
/// list, which is the compiled tile list (gemm_tile_list.hpp), and its pick counts only if it is one
/// of the candidates (same geometry and group size); a pick that is not is reported once per type
/// and tile on stderr. It models the twelve types and no problem feature bit yet: a new feature is
/// modelled here first (gemm_tile_nn.md, "Adding a feature or a tile"). It ranks tiles by a relative
/// cost, not a time, so it predicts no kernel time (-1).
class CostModelTileSolver final : public TileSolver {
public:
  /// Problem feature bits this model handles (none defined yet).
  static constexpr uint32_t kFeatures = 0;

  char const *name() const override { return "cost model"; }

  char const *unsupported(TileProblem const &problem, TileCandidate const *, int) const override {
    if (benchmark::tile_solver::dtype_of_type(problem.gemm_type) == benchmark::tile_solver::Dtype::kCount) {
      return "gemm type not covered by the cost model";
    }
    if ((problem.features & ~kFeatures) != 0) {
      return "problem feature the cost model does not model";
    }
    return nullptr;
  }

  bool fitted_for(TileProblem const &problem, TileDevice const &device) const override {
    return problem.batch == 1 && device.valid();
  }

  /// `candidate_us` gets -1 for every candidate: the cost model's search prunes rather than scores
  /// every tile, and it gives no per-tile time (predict_us() returns -1).
  TilePick solve(TileProblem const &problem, TileCandidate const *tiles, int n_tiles,
                 TileDevice const &device, double *candidate_us = nullptr) const override {
    namespace ts = benchmark::tile_solver;
    TilePick out;
    out.solver = name();
    if (candidate_us != nullptr) {
      for (int i = 0; i < n_tiles; ++i) candidate_us[i] = -1.0;
    }
    if (tiles == nullptr || n_tiles <= 0 || unsupported(problem, tiles, n_tiles) != nullptr) {
      return out;
    }
    // The candidates' common group size narrows the list the same way (-1 = mixed).
    int group_size = tiles[0].group_size;
    for (int i = 1; i < n_tiles; ++i)
      if (tiles[i].group_size != group_size) {
        group_size = -1;
      }
    ts::Dtype const dtype = ts::dtype_of_type(problem.gemm_type);
    ts::Selection sel;
    if (!ts::select_tile_cached(dtype, problem.m, problem.n, problem.k, device, &sel,
                                group_size > 0 ? group_size : -1)) {
      return out;
    }
    out.index = candidate_of(sel.tile, tiles, n_tiles);
    if (out.index >= 0) {
      return out;
    }
    // The pick is not compiled into this binary (a sharded or trimmed build): run the compiled tile
    // the model ranks next, so a missing tile costs a little, not the whole model.
    warn_not_a_candidate(problem.gemm_type, sel.tile);
    ts::DtypeList const list = ts::dtype_list(dtype);
    uint64_t compiled = 0;
    for (int i = 0; i < list.count; ++i)
      if (candidate_of(list.tiles[i], tiles, n_tiles) >= 0) compiled |= uint64_t(1) << i;
    if (compiled != 0 && ts::select_tile_cached(dtype, problem.m, problem.n, problem.k, device, &sel,
                                                group_size > 0 ? group_size : -1, compiled)) {
      out.index = candidate_of(sel.tile, tiles, n_tiles);
      out.reason = "next-best compiled tile";
    }
    return out;
  }

  double predict_us(TileProblem const &, TileCandidate const &, TileDevice const &) const override {
    return -1.0;
  }

private:
  /// The candidate with the whole tile `t`, group size included (two candidates of one geometry and
  /// another group size read the scales at another granularity), or -1.
  static int candidate_of(benchmark::tile_solver::Tile const &t, TileCandidate const *tiles,
                          int n_tiles) {
    for (int i = 0; i < n_tiles; ++i) {
      TileCandidate const &c = tiles[i];
      if (c.wg_m == t.wg_m && c.wg_n == t.wg_n && c.wg_k == t.wg_k && c.sg_m == t.sg_m && c.sg_n == t.sg_n &&
          c.group_size == t.group_size) {
        return i;
      }
    }
    return -1;
  }

  /// One warning per (gemm type, tile) whose pick is not among the candidates.
  void warn_not_a_candidate(char const *gemm_type, benchmark::tile_solver::Tile const &t) const {
    char tile[96];
    std::snprintf(tile, sizeof tile, "%dx%dx%d (sub-group %dx%d, group size %d)", int(t.wg_m), int(t.wg_n),
                  int(t.wg_k), int(t.sg_m), int(t.sg_n), int(t.group_size));
    std::lock_guard<std::mutex> lock(mutex_);
    if (warned_.emplace(gemm_type ? gemm_type : "?", tile).second) {
      std::fprintf(stderr,
                   "[gemm-solver] WARNING: tile %s selected by the cost model for '%s' is not compiled "
                   "into this binary; the compiled tile the cost model ranks next runs.\n",
                   tile, gemm_type ? gemm_type : "?");
    }
  }

  mutable std::mutex mutex_;
  mutable std::set<std::pair<std::string, std::string>> warned_;
};

}  // namespace cutlass::apps::gemm
