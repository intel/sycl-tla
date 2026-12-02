/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The Xe MoE greedy kernel's tile scheduler: which tile runs next (device only).

    Every expert's M rows split into whole LargeM-row tiles plus at most one tail tile (SmallM,
    padded, if the leftover fits; else one more padded LargeM tile). XeMoeGreedyMPlan::from_rows
    is this rule; it is cheap (two divisions), so the scheduler never caches a per-expert plan.

    The scheduler walks the flat tile index over experts, then M-tiles, then N-tiles, one of
    three ways, picked by the kernel's schedule:
      decode plan    grid stride; a prefix-sum plan over every expert (3 SLM arrays) turns
                      "which expert owns flat tile idx" into a binary search.
      scan           grid stride; a forward cursor over the experts, no SLM.
      work stealing  atomic claim through two SLM slots; forward scan cursor.
*/
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"

namespace cutlass::gemm::kernel {

using namespace cute;

// The height a tile of an expert's M-tile plan runs at.
enum class XeMoeGreedyTileKind : int32_t { kLarge = 0, kSmall = 1 };

// This launch's one shared N-tile divmod (both tile heights use the same BLK_N).
struct XeMoeGreedyDivmods {
  cutlass::FastDivmod n_tiles;
};

struct XeMoeGreedySchedule {
  int32_t *tile_counter = nullptr;
  bool work_stealing = false;
};

// An expert's M rows as whole LargeM tiles plus at most one tail tile: the tail is SmallM
// (padded) when the leftover rows fit in SmallM, else one more LargeM tile (padded). Cheap
// to rebuild from the row count alone, so the scheduler never caches it.
template <int32_t LargeM, int32_t SmallM>
struct XeMoeGreedyMPlan {
  int32_t full_tiles = 0;   // tiles of height LargeM
  int32_t m_tiles = 0;      // full_tiles, plus one more if there is a tail
  bool tail_small = false;  // the tail tile (if any) is SmallM high

  CUTE_HOST_DEVICE static XeMoeGreedyMPlan from_rows(int32_t rows) {
    XeMoeGreedyMPlan plan;
    plan.full_tiles = rows / LargeM;
    const int32_t tail_rows = rows - plan.full_tiles * LargeM;
    plan.tail_small = tail_rows > 0 && tail_rows <= SmallM;
    plan.m_tiles = plan.full_tiles + (tail_rows > 0 ? 1 : 0);
    return plan;
  }

  // Tile `idx` (< m_tiles): its first row within the expert and its height.
  CUTE_DEVICE void m_tile(int32_t idx, int32_t &m_offset, XeMoeGreedyTileKind &kind) const {
    if (idx < full_tiles) {
      m_offset = idx * LargeM;
      kind = XeMoeGreedyTileKind::kLarge;
    } else {
      m_offset = full_tiles * LargeM;
      kind = tail_small ? XeMoeGreedyTileKind::kSmall : XeMoeGreedyTileKind::kLarge;
    }
  }
};

// The host value when it was built for this divisor, else the kernel's own. kTrust skips the
// runtime check and takes the host value as is (set per kernel flavor).
template <bool kTrust = false>
CUTE_DEVICE cutlass::FastDivmod xe_moe_greedy_divmod(cutlass::FastDivmod const &pre, int32_t divisor) {
  if constexpr (kTrust) {
    return pre;
  } else {
    return pre.divisor == divisor ? pre : cutlass::FastDivmod(divisor);
  }
}

inline constexpr int32_t kXeMoeGreedyDecodePlanMaxSubgroups = 32;

// The decode plan's three prefix sums, one entry per expert plus a sentinel at num_experts.
struct XeMoeGreedyDecodePlan {
  uint32_t *tiles = nullptr;
  int32_t *rows = nullptr;
  int32_t *scale_rows = nullptr;
};

// Every subgroup builds its own contiguous chunk of ceil(E / kSubgroups) experts, one pass of
// `lanes` experts at a time: an exclusive scan per pass gives each expert's prefix within its
// chunk. Lane 0 of each subgroup then writes its chunk's three totals to SLM, a barrier, and
// every subgroup adds the sum of the earlier chunks' totals to its own entries, turning the
// per-chunk prefixes into the one plan over all experts. The last subgroup also writes
// plan.*[num_experts] (covers E == 0 and empty chunks). Every work-item must call it (it ends
// on a workgroup barrier). kSubgroups is the workgroup's subgroup count, known at compile
// time from the kernel's tile shape.
template <int32_t kSubgroups, class TilesOfM>
CUTE_DEVICE XeMoeGreedyDecodePlan build_xe_moe_greedy_decode_plan(int32_t *smem, const int32_t *M_per_expert,
                                                                  int32_t num_experts, int32_t scale_align,
                                                                  TilesOfM tiles_of_m) {
  static_assert(kSubgroups > 0 && kSubgroups <= kXeMoeGreedyDecodePlanMaxSubgroups,
                "raise kXeMoeGreedyDecodePlanMaxSubgroups");
  const XeMoeGreedyDecodePlan plan{reinterpret_cast<uint32_t *>(smem), smem + (num_experts + 1),
                                   smem + 2 * (num_experts + 1)};
  int32_t *const chunk_totals = smem + 3 * (num_experts + 1);   // 3 * kSubgroups words
  auto item = compat::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int32_t sg_id = static_cast<int32_t>(sg.get_group_linear_id());
  const int32_t lane = static_cast<int32_t>(sg.get_local_linear_id());
  const int32_t lanes = static_cast<int32_t>(sg.get_local_linear_range());
  const int32_t chunk = (num_experts + kSubgroups - 1) / kSubgroups;
  const int32_t begin = sg_id * chunk < num_experts ? sg_id * chunk : num_experts;
  const int32_t end = begin + chunk < num_experts ? begin + chunk : num_experts;
  auto padded = [&](int32_t m) { return (m + scale_align - 1) & ~(scale_align - 1); };
  uint32_t tiles = 0;
  int32_t rows = 0, scale_rows = 0;
  for (int32_t pass_base = begin; pass_base < end; pass_base += lanes) {
    const int32_t e = pass_base + lane;
    const bool valid = e < end;
    const int32_t m = valid ? M_per_expert[e] : 0;
    const uint32_t expert_tiles = valid ? tiles_of_m(m) : 0u;
    const int32_t expert_rows = valid ? m : 0;
    const int32_t expert_scale_rows = valid ? padded(m) : 0;
    const uint32_t tile_prefix = tiles + sycl::exclusive_scan_over_group(sg, expert_tiles, sycl::plus<uint32_t>());
    const int32_t row_prefix = rows + sycl::exclusive_scan_over_group(sg, expert_rows, sycl::plus<int32_t>());
    const int32_t scale_prefix = scale_rows + sycl::exclusive_scan_over_group(sg, expert_scale_rows, sycl::plus<int32_t>());
    if (valid) {
      plan.tiles[e] = tile_prefix;
      plan.rows[e] = row_prefix;
      plan.scale_rows[e] = scale_prefix;
    }
    tiles += sycl::reduce_over_group(sg, expert_tiles, sycl::plus<uint32_t>());
    rows += sycl::reduce_over_group(sg, expert_rows, sycl::plus<int32_t>());
    scale_rows += sycl::reduce_over_group(sg, expert_scale_rows, sycl::plus<int32_t>());
  }
  if (lane == 0) {
    chunk_totals[sg_id] = static_cast<int32_t>(tiles);
    chunk_totals[kSubgroups + sg_id] = rows;
    chunk_totals[2 * kSubgroups + sg_id] = scale_rows;
  }
  sycl::group_barrier(item.get_group());
  uint32_t tiles_offset = 0;
  int32_t rows_offset = 0, scale_rows_offset = 0;
  if (sg_id > 0) {
    uint32_t t = 0;
    int32_t r = 0, sr = 0;
    for (int32_t i = lane; i < sg_id; i += lanes) {
      t += static_cast<uint32_t>(chunk_totals[i]);
      r += chunk_totals[kSubgroups + i];
      sr += chunk_totals[2 * kSubgroups + i];
    }
    tiles_offset = sycl::reduce_over_group(sg, t, sycl::plus<uint32_t>());
    rows_offset = sycl::reduce_over_group(sg, r, sycl::plus<int32_t>());
    scale_rows_offset = sycl::reduce_over_group(sg, sr, sycl::plus<int32_t>());
  }
  for (int32_t pass_base = begin; pass_base < end; pass_base += lanes) {
    const int32_t e = pass_base + lane;
    if (e < end) {
      plan.tiles[e] += tiles_offset;
      plan.rows[e] += rows_offset;
      plan.scale_rows[e] += scale_rows_offset;
    }
  }
  if (sg_id == kSubgroups - 1) {
    plan.tiles[num_experts] = tiles_offset + tiles;
    plan.rows[num_experts] = rows_offset + rows;
    plan.scale_rows[num_experts] = scale_rows_offset + scale_rows;
  }
  sycl::group_barrier(item.get_group());
  return plan;
}

// Expert owning flat tile `idx` (< plan.tiles[num_experts]), searching forward from the previous
// owner `from`: the last e with plan.tiles[e] <= idx, which skips empty experts.
CUTE_DEVICE int32_t xe_moe_greedy_decode_plan_expert(const XeMoeGreedyDecodePlan &plan, int32_t num_experts,
                                                     int32_t from, uint32_t idx) {
  if (idx < plan.tiles[from + 1]) {
    return from;
  }
  int32_t lo = from + 1, hi = num_experts;
  while (lo + 1 < hi) {
    const int32_t mid = (lo + hi) >> 1;
    if (plan.tiles[mid] <= idx) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

inline constexpr int32_t kXeMoeGreedyClaimWords = 2;

// The work-stealing claim (kXeMoeGreedyClaimWords SLM words). A work-stealing kernel never
// builds the decode plan, and the host never asks for both.
struct XeMoeGreedyTileClaim {
  int32_t *slots = nullptr;
  int phase = 0;
};

// Next tile of this workgroup: the grid stride, or (work stealing) grid_size + the claim count,
// so the first grid_size tiles stay statically assigned and every workgroup's indices only grow.
// Every work-item must call it.
CUTE_DEVICE uint32_t next_xe_moe_greedy_tile(uint32_t current, uint32_t grid_size, int32_t *counter,
                                             bool work_stealing, XeMoeGreedyTileClaim &claim) {
  if (!work_stealing) {
    return current + grid_size;
  }
  int32_t *slot = claim.slots + claim.phase;
  claim.phase ^= 1;
  if (compat::get_nd_item<3>().get_local_linear_id() == 0) {   // work-item 0 does the atomic
    *slot = int32_t(grid_size) + cutlass::atomicAdd(counter, int32_t(1));
  }
  sycl::group_barrier(compat::get_nd_item<3>().get_group());
  return uint32_t(*slot);
}

// Called once per workgroup after its tile loop. Every workgroup leaves on a claim past the
// end, so when the last one is out nothing reads counter[0] again: it zeroes both words for
// the next launch on the queue (no per-launch memset, graph-replay safe).
CUTE_DEVICE void release_xe_moe_greedy_tile_counter(int32_t *counter, uint32_t grid_size) {
  if (compat::get_nd_item<3>().get_local_linear_id() != 0) {
    return;
  }
  using AcqRelRef = sycl::atomic_ref<int32_t, sycl::memory_order::acq_rel,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>;
  using RelaxedRef = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                      sycl::memory_scope::device,
                                      sycl::access::address_space::global_space>;
  if (AcqRelRef(counter[1]).fetch_add(1) == int32_t(grid_size) - 1) {
    RelaxedRef(counter[0]).store(0);
    RelaxedRef(counter[1]).store(0);
  }
}

// One tile for the kernel to run.
struct XeMoeGreedyWork {
  bool valid = false;
  bool expert_changed = false;    // the kernel sets up the expert's tensors
  int32_t expert = 0;
  int32_t rows = 0;               // M of the expert
  int32_t row_offset = 0;         // the expert's first A / D row
  int32_t scale_row_offset = 0;   // the expert's first scale-A row (each expert padded)
  int32_t m_offset = 0;           // the tile's first row within the expert
  int32_t n_tile = 0;
  XeMoeGreedyTileKind tile_kind = XeMoeGreedyTileKind::kLarge;
};

// The greedy kernel's tile scheduler, dynamic M only (every expert's rows differ): the flat
// tile index walks experts, then M-tiles, then N-tiles. BlockN/LargeM/SmallM are the kernel's
// one N tile width and two M tile heights. TrustHostDivmods: xe_moe_greedy_divmod<kTrust>.
// ScaleRowAlign: the per-expert padding of the scale-A rows (1 when the kernel has no scales).
// kSubgroups: the workgroup's subgroup count (decode-plan build only). use_decode_plan and
// schedule.work_stealing are never both set: both use the scratch SLM.
template <int32_t BlockN, int32_t LargeM, int32_t SmallM, int32_t kSubgroups,
          bool TrustHostDivmods, int32_t ScaleRowAlign>
struct XeMoeGreedyTileScheduler {
  using MPlan = XeMoeGreedyMPlan<LargeM, SmallM>;

  CUTE_DEVICE XeMoeGreedyTileScheduler(const int32_t *M_per_expert, int32_t num_experts, int32_t N,
                                       bool use_decode_plan, int32_t *scratch,
                                       XeMoeGreedyDivmods const &host_divmods,
                                       XeMoeGreedySchedule const &schedule)
      : n_divmod_(xe_moe_greedy_divmod<TrustHostDivmods>(host_divmods.n_tiles, ceil_div(N, BlockN))),
        M_per_expert_(M_per_expert),
        num_experts_(num_experts),
        tile_counter_(schedule.tile_counter),
        work_stealing_(schedule.work_stealing) {
    const uint32_t wg_id =
        static_cast<uint32_t>(BlockIdxX()) +
        static_cast<uint32_t>(BlockIdxY()) * static_cast<uint32_t>(GridDimX()) +
        static_cast<uint32_t>(BlockIdxZ()) * static_cast<uint32_t>(GridDimX()) *
            static_cast<uint32_t>(GridDimY());
    grid_size_ = static_cast<uint32_t>(GridDimX()) *
                 static_cast<uint32_t>(GridDimY()) *
                 static_cast<uint32_t>(GridDimZ());
    tile_index_ = wg_id;
    use_decode_plan_ = use_decode_plan;
    if (use_decode_plan_) {
      const int32_t n_tiles = int32_t(n_divmod_.divisor);
      decode_plan_ = build_xe_moe_greedy_decode_plan<kSubgroups>(
          scratch, M_per_expert, num_experts, ScaleRowAlign,
          [n_tiles](int32_t m) -> uint32_t { return uint32_t(MPlan::from_rows(m).m_tiles) * uint32_t(n_tiles); });
    } else if (num_experts > 0) {
      scan_to_expert(0);   // the scan cursor's expert, counted before its first tile
    }
    claim_.slots = scratch;
  }

  CUTE_DEVICE XeMoeGreedyWork initial_work() { return find_work(); }

  // Every work-item must call it (the claim is a workgroup barrier).
  CUTE_DEVICE XeMoeGreedyWork next_work() {
    tile_index_ = next_xe_moe_greedy_tile(tile_index_, grid_size_, tile_counter_, work_stealing_, claim_);
    return find_work();
  }

  // After the tile loop.
  CUTE_DEVICE void release_tile_counter() const {
    if (work_stealing_) {
      release_xe_moe_greedy_tile_counter(tile_counter_, grid_size_);
    }
  }

 private:
  // The grid tile at tile_index_ (valid = false past the last): its expert, then its M-tile
  // and N-tile within the expert's tiles.
  CUTE_DEVICE XeMoeGreedyWork find_work() {
    XeMoeGreedyWork work;
    int32_t within;   // the tile's index within its expert
    work.valid = use_decode_plan_ ? find_planned_expert(work, within) : find_scanned_expert(work, within);
    if (!work.valid) {
      return work;
    }
    work.expert_changed = work.expert != current_expert_;
    if (work.expert_changed) {
      plan_ = MPlan::from_rows(rows_);
    }
    current_expert_ = work.expert;
    work.rows = rows_;
    int32_t m_tile;
    n_divmod_(m_tile, work.n_tile, within);
    plan_.m_tile(m_tile, work.m_offset, work.tile_kind);
    return work;
  }

  CUTE_DEVICE bool find_planned_expert(XeMoeGreedyWork &work, int32_t &within) {
    if (tile_index_ >= decode_plan_.tiles[num_experts_]) {
      return false;
    }
    scan_expert_ = xe_moe_greedy_decode_plan_expert(decode_plan_, num_experts_, scan_expert_, tile_index_);
    work.expert = scan_expert_;
    within = static_cast<int32_t>(tile_index_ - decode_plan_.tiles[work.expert]);
    work.row_offset = decode_plan_.rows[work.expert];
    work.scale_row_offset = decode_plan_.scale_rows[work.expert];
    rows_ = decode_plan_.rows[work.expert + 1] - decode_plan_.rows[work.expert];
    return true;
  }

  // Walks the cursor past every expert whose tiles end before the tile index (it only grows).
  CUTE_DEVICE bool find_scanned_expert(XeMoeGreedyWork &work, int32_t &within) {
    while (scan_expert_ < num_experts_ && tile_index_ >= scan_tiles_ + scan_expert_tiles_) {
      scan_tiles_ += scan_expert_tiles_;
      scan_rows_ += rows_;
      scan_scale_rows_ += (rows_ + ScaleRowAlign - 1) & ~(ScaleRowAlign - 1);
      if (scan_expert_ + 1 < num_experts_) {
        scan_to_expert(scan_expert_ + 1);
      } else {
        ++scan_expert_;
      }
    }
    if (scan_expert_ >= num_experts_) {
      return false;
    }
    work.expert = scan_expert_;
    within = static_cast<int32_t>(tile_index_ - scan_tiles_);
    work.row_offset = scan_rows_;
    work.scale_row_offset = scan_scale_rows_;
    return true;
  }

  // Moves the scan cursor to expert e: only its tile count, not its M-plan, so the scan
  // carries one number per expert it passes; find_work's expert_changed branch builds the
  // plan once it lands on an expert.
  CUTE_DEVICE void scan_to_expert(int32_t e) {
    scan_expert_ = e;
    rows_ = M_per_expert_[e];
    scan_expert_tiles_ = uint32_t(MPlan::from_rows(rows_).m_tiles) * uint32_t(n_divmod_.divisor);
  }

  cutlass::FastDivmod const n_divmod_;
  const int32_t *M_per_expert_;
  int32_t num_experts_;
  int32_t *tile_counter_;
  bool work_stealing_;
  uint32_t grid_size_ = 0;
  uint32_t tile_index_ = 0;
  // The current expert (dynamic M: the scan cursor's): its M and its M-tile plan.
  int32_t current_expert_ = -1;
  int32_t rows_ = 0;
  MPlan plan_{};
  bool use_decode_plan_ = false;
  XeMoeGreedyDecodePlan decode_plan_;
  int32_t scan_expert_ = 0;
  uint32_t scan_expert_tiles_ = 0;   // the cursor expert's tile count
  uint32_t scan_tiles_ = 0;
  int32_t scan_rows_ = 0;
  int32_t scan_scale_rows_ = 0;
  XeMoeGreedyTileClaim claim_;
};

} // namespace cutlass::gemm::kernel
