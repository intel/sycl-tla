/***************************************************************************************************
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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


#pragma once


#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/kernel_hardware_info.h"
#include "cute/layout.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::kernel {
namespace detail {
struct EmptyDivmod {};
}

#ifndef FMHA_SATURATION_CORES
#define FMHA_SATURATION_CORES 0   // 0 => use the caller-provided fallback
#endif

template <int DefaultCores = FMHA_SATURATION_CORES>
inline int fmha_split_saturation_cores(int fallback_cores) {
  // //TODO: remove this after we tuned the saturation cores
  // static const int env_cores = [] {
  //   const char* env = std::getenv("FMHA_SATURATION_CORES");
  //   if (env == nullptr) { return -1; }
  //   int v = std::atoi(env);
  //   return v > 0 ? v : -1;
  // }();
  // if (env_cores > 0) { return env_cores; }
  if constexpr (DefaultCores > 0) { return DefaultCores; }
  return fallback_cores;
}

inline int fmha_dynamic_num_partitions(
    int saturation_cores, int num_batch_heads, int local_k_blocks) {
  if (num_batch_heads <= 0 || local_k_blocks <= 0) {
    return 1;
  }

  int target_partitions = cute::max(1, saturation_cores / num_batch_heads);
  target_partitions = cute::min(target_partitions, local_k_blocks);

  int blocks_per_partition = cute::ceil_div(local_k_blocks, target_partitions);
  return cute::ceil_div(local_k_blocks, blocks_per_partition);
}

CUTLASS_HOST_DEVICE
int fmha_varlen_num_partitions(int local_k_blocks, int partition_capacity) {
  // Both arguments are positive; empty KV requests are rejected by the caller.
  if (partition_capacity <= 1) { return 1; }
  if (local_k_blocks <= partition_capacity) { return local_k_blocks; }
  if (local_k_blocks >= partition_capacity * (partition_capacity - 1)) {
    return partition_capacity;
  }
  int blocks = cute::ceil_div(local_k_blocks, partition_capacity);
  return cute::ceil_div(local_k_blocks, blocks);
}

// First KV block a causal sliding window keeps for a query at KV position first_pos (the first of
// the rows asked about); window_left < 0 keeps every block.
CUTLASS_HOST_DEVICE
int fmha_window_first_block(int window_left, int first_pos, int kv_tile) {
  return window_left < 0 ? 0 : cute::max(first_pos - window_left, 0) / kv_tile;
}

// The last query sits on the last KV row. Without new KV rows the last min(q_len, cache_len) cached
// rows count as the new ones, which puts the queries on the tail of the cache.
CUTLASS_HOST_DEVICE
void fmha_window_resplit(int q_len, int& kv_len, int& cache_len) {
  if (kv_len == 0) {
    int const moved = cute::min(q_len, cache_len);
    kv_len = moved;
    cache_len -= moved;
  }
}

// Upper bound of the KV blocks a sliding window keeps for q_len queries, out of kv_blocks: the
// window_left + q_len keys of the rows start anywhere in a block.
CUTLASS_HOST_DEVICE
int fmha_window_max_blocks(int window_left, int q_len, int kv_blocks, int kv_tile) {
  if (window_left < 0) return kv_blocks;
  long long const keys_minus_one = static_cast<long long>(window_left) + q_len - 1;
  long long const blocks = (keys_minus_one + kv_tile - 1) / kv_tile + 1;
  return blocks < kv_blocks ? static_cast<int>(blocks) : kv_blocks;
}
// Split-K saturation core count ladder
inline int estimate_saturation_cores(int base_units, int kv_blocks) {
  int total = cute::max(1, base_units) * cute::max(1, kv_blocks);
  if      (total < 16)       { return 8;  }
  else if (total < 60)       { return 16; }
  // Long caches (kv_blocks >= 40) with total >= 60 can saturate all 32 cores via split-K.
  else if (kv_blocks >= 40)  { return 32; }
  else if (total < 150)      { return 22; }
  else if (total < 400)      { return 26; }
  else                       { return 32; }
}

// TODO: Need to refine new saturation core estimation strategy for split-K, currently using a simple heuristic based on total.
inline int estimate_saturation_cores_for_shape(
    int batch, int num_heads_kv, int seq_len_qo, int seq_len_kv,
    int seq_len_kv_cache, int kv_tile_size, int num_heads_q,
    bool allow_small_grid_1k_split = false, int window_left = -1) {
  int base_units = batch * num_heads_kv;
  // For small kv length, we will split workgroup across q rows
  if (seq_len_qo <= 8 && seq_len_kv == seq_len_qo &&
      seq_len_kv_cache > 0 && seq_len_kv_cache <= 1024) {
    // Severely under-occupied 1K-cache decode
    int kv_blocks = fmha_window_max_blocks(
        window_left, seq_len_qo, cute::ceil_div(seq_len_kv_cache + seq_len_kv, kv_tile_size), kv_tile_size);
    if (seq_len_kv_cache >= 1024 &&
        ((allow_small_grid_1k_split && base_units <= 4 && kv_blocks >= 4) ||
         (kv_tile_size <= 128 && batch * num_heads_q <= 12 &&
          (num_heads_q / cute::max(1, num_heads_kv)) * seq_len_qo <= 24))) {
      return 32;
    }
    return base_units;
  }
  int kv_blocks = fmha_window_max_blocks(
      window_left, seq_len_qo, cute::ceil_div(seq_len_kv_cache + seq_len_kv, kv_tile_size), kv_tile_size);
  return estimate_saturation_cores(base_units, kv_blocks);
}

// Minimum packed-Q rows (head_group_q * seq_len_qo) for KV prefetch to pay off on
// the GQA-fusion path: on CRI, prefetch loses below 24 rows and wins from 24 up.
inline constexpr int kFmhaGqaKVPrefetchMinRows = 24;

// TODO:
// There is only one heuristic for prefetch switch in previous implementation, 
// but the existing heuristic mainly tuned over hdim128 cases, which can't be 
// benefited by hdim64 decode cases. So we add another different heuristic for 
// hdim64 decode cases, we will do more experiments and unify the heuristic for 
//prefetch switch in the future.
template <class TileShapeQK = void, class... KVBlocks>
CUTLASS_HOST_DEVICE constexpr bool fmha_gqa_disable_kv_prefetch(KVBlocks... kv_blocks) {
  constexpr bool use_runtime_kv_blocks = cute::is_void_v<TileShapeQK>;
  static_assert(use_runtime_kv_blocks ? sizeof...(KVBlocks) == 1 : sizeof...(KVBlocks) == 0,
      "Pass either one kv_blocks argument or one TileShapeQK template argument");

  if constexpr (use_runtime_kv_blocks) {
    // Three KV blocks amortize prefetch overhead on the measured hdim64 path.
    return ((int(kv_blocks) < 3) && ...);
  } else {
    // BLK_Q is the compile-time proxy for the packed-Q row count.
    return int(cute::get<0>(TileShapeQK{})) < kFmhaGqaKVPrefetchMinRows;
  }
}

template <bool OneBatch = false, bool NoGQA = false, bool CausalMask = false,
          bool GqaFusion = false, bool DisablePrefetchV = false,
          bool DisableKVPrefetch = true,
          bool InterleaveCausalQTiles = DisablePrefetchV,
          bool CoLocateQV = false>
struct XeFHMAIndividualTileScheduler {
  static constexpr bool kGqaFusion = GqaFusion;
  static constexpr bool kCoLocateQV = CoLocateQV;
  static constexpr bool kCausalBHInner = CausalMask && !(GqaFusion && CoLocateQV);
  static constexpr bool kPersistentBh = GqaFusion && !OneBatch;
  static constexpr bool kHeadPacked = false;
  static constexpr bool kDisablePrefetchV = DisablePrefetchV;
  static constexpr bool kDisableKVPrefetch = DisableKVPrefetch;
  static constexpr bool kInterleaveCausalQTiles = InterleaveCausalQTiles;
  using NumHeadsDivmod   = cute::conditional_t<OneBatch, detail::EmptyDivmod, cutlass::FastDivmod>;
  using HeadGroupDivmod  = cute::conditional_t<NoGQA || GqaFusion, detail::EmptyDivmod, cutlass::FastDivmod>;

  struct PersistentBhParams {
    int total_bh;
    int bh_stride;
  };
  struct EmptyBhParams {};

  struct Params : cute::conditional_t<kPersistentBh, PersistentBhParams, EmptyBhParams> {
    cutlass::dim3 grid;
    NumHeadsDivmod  divmod_num_heads;
    HeadGroupDivmod divmod_head_group_q;
    int gqa_group_size;
  };

  bool valid_ = true;
  int cur_bh_ = 0;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler(Params const& params) : params(params) {
    if constexpr (kPersistentBh) {
      cur_bh_ = kCausalBHInner ? int(BlockIdxY()) : int(BlockIdxZ());
      valid_ = cur_bh_ < params.total_bh;
    }
  }

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, cutlass::KernelHardwareInfo hw_info,
      TileShape const& tile_shape, int persistent_bh_wgs = 0)
  {
    using namespace cute;

    int heads_in_grid = GqaFusion ? shape.num_heads_kv : shape.num_heads_q;
    int gqa_group_size = shape.num_heads_q / shape.num_heads_kv;
    int q_rows_in_grid = int(shape.seq_len_qo);
    if constexpr (GqaFusion) {
      q_rows_in_grid *= gqa_group_size;
    }

    int const v_tiles = int(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))));
    int const q_tiles = int(size(ceil_div(q_rows_in_grid, get<0>(tile_shape))));
    int const total_bh = int(size(shape.batch * heads_in_grid));
    int grid_bh = total_bh;
    if constexpr (GqaFusion && !OneBatch) {
      if (persistent_bh_wgs > 0 && total_bh > persistent_bh_wgs && v_tiles == 1 && q_tiles == 1) {
        grid_bh = persistent_bh_wgs;
      }
    }

    cutlass::dim3 grid;
    if constexpr (kCausalBHInner) {
      // Causal: grid layout (V, batch*heads, Q) groups all heads for the same
      // Q tile adjacent, enabling wave-level load balancing under causal mask.
      grid = cutlass::dim3(v_tiles, grid_bh, q_tiles);
    } else {
      // Non-causal & CoLocateQV GQA decode: grid (V, Q, batch*heads) keeps
      // all V (and Q, when q_tiles > 1) tiles of the same KV head adjacent.
      grid = cutlass::dim3(v_tiles, q_tiles, grid_bh);
    }
    Params p{};
    p.grid = grid;
    p.gqa_group_size = gqa_group_size;
    if constexpr (kPersistentBh) {
      p.total_bh = total_bh;
      p.bh_stride = grid_bh;
    }
    if constexpr (!OneBatch) {
      p.divmod_num_heads = cutlass::FastDivmod(heads_in_grid);
    }
    if constexpr (!NoGQA && !GqaFusion) {
      p.divmod_head_group_q = cutlass::FastDivmod(shape.num_heads_q / shape.num_heads_kv);
    }
    return p;
  }

  template <int Num_SGs>
  static cutlass::dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  CUTLASS_DEVICE
  bool has_next() const {
    if constexpr (GqaFusion && !OneBatch) {
      return cur_bh_ + params.bh_stride < params.total_bh;
    } else {
      return false;
    }
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int head;
    int idx_b;
    if constexpr (kCausalBHInner) {
      // Causal grid layout: (V, batch*heads, Q).
      if constexpr (OneBatch) {
        // Single batch: grid.y == num_heads_q. No divmod needed.
        head  = BlockIdxY();
        idx_b = 0;
      } else {
        idx_b = GqaFusion ? cur_bh_ : int(BlockIdxY());
        params.divmod_num_heads(idx_b, head, idx_b);
      }

      if constexpr (InterleaveCausalQTiles) {
        // Interleave heavy and light Q tiles.
        int const q_idx = int(BlockIdxZ());
        int const num_q_tiles = params.grid.z;
        int q_tile = 0;
        if ((q_idx & 1) == 0) {
          q_tile = num_q_tiles - 1 - (q_idx >> 1);
        } else {
          q_tile = (q_idx >> 1);
        }
        return make_coord(q_tile, int(BlockIdxX()), head, idx_b);
      } else {
        // Restore the previous causal dispatch
        int q_tile = params.grid.z - 1 - BlockIdxZ();
        return make_coord(q_tile, BlockIdxX(), head, idx_b);
      }
    } else {
      // Non-causal grid layout: (V, Q, batch*heads).
      if constexpr (OneBatch) {
        // Single batch: grid.z == num_heads_q. No divmod needed.
        head  = BlockIdxZ();
        idx_b = 0;
      } else {
        idx_b = GqaFusion ? cur_bh_ : int(BlockIdxZ());
        params.divmod_num_heads(idx_b, head, idx_b);
      }
      // Reverse Q dispatch: last Q tile first.
      int q_tile = params.grid.y - 1 - BlockIdxY();
      return make_coord(q_tile, BlockIdxX(), head, idx_b);
    }
  }

  CUTLASS_DEVICE
  int divide_head_group(int head_q) const {
    if constexpr (NoGQA || GqaFusion) {
      return head_q;
    } else {
      return params.divmod_head_group_q.div(head_q);
    }
  }

  CUTLASS_DEVICE
  int get_gqa_group_size() const { return params.gqa_group_size; }

  CUTLASS_DEVICE
  XeFHMAIndividualTileScheduler& operator++() {
    if constexpr (GqaFusion && !OneBatch) {
      cur_bh_ += params.bh_stride;
      valid_ = cur_bh_ < params.total_bh;
    } else {
      valid_ = false;
    }
    return *this;
  }
};

template <bool CausalMask = false, int SubgroupRows = 16>
struct XeFHMAHeadPackedTileScheduler {
  static constexpr bool kGqaFusion = false;
  static constexpr bool kPersistentBh = false;
  static constexpr bool kHeadPacked = true;
  static constexpr bool kDisablePrefetchV = false;
  static constexpr bool kDisableKVPrefetch = false;
  static constexpr bool kInterleaveCausalQTiles = false;
  static constexpr bool kCoLocateQV = false;

  struct Params {
    cutlass::dim3 grid;
    cutlass::FastDivmod divmod_head_tiles;
    int heads_per_tile;
    int rows_per_head;
    int gqa_group_size;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAHeadPackedTileScheduler(Params const& params) : params(params) {}

  // Most heads of one KV group that a BLK_Q-row tile can hold with every subgroup inside a single head.
  static int max_heads_per_tile(int gqa_group_size, int blk_q) {
    int best = 1;
    for (int h = 2; h <= gqa_group_size && h * SubgroupRows <= blk_q; ++h) {
      if (gqa_group_size % h == 0 && blk_q % h == 0 && (blk_q / h) % SubgroupRows == 0) {
        best = h;
      }
    }
    return best;
  }

  // Work-groups per V tile of a fixed-length problem.
  static int num_work_groups(int batch, int num_heads_q, int num_heads_kv, int seq_len_qo, int blk_q) {
    int const heads_per_tile = max_heads_per_tile(num_heads_q / num_heads_kv, blk_q);
    return batch * (num_heads_q / heads_per_tile) * cute::ceil_div(seq_len_qo, blk_q / heads_per_tile);
  }

  static bool can_implement(int num_heads_q, int num_heads_kv) {
    return num_heads_kv >= 1 && num_heads_q % num_heads_kv == 0;
  }

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, cutlass::KernelHardwareInfo hw_info,
      TileShape const& tile_shape)
  {
    using namespace cute;

    int const blk_q = int(get<0>(tile_shape));
    int const gqa_group_size = shape.num_heads_q / shape.num_heads_kv;
    int const heads_per_tile = max_heads_per_tile(gqa_group_size, blk_q);
    int const rows_per_head = blk_q / heads_per_tile;
    int const head_tiles = shape.num_heads_q / heads_per_tile;
    int const q_tiles = ceil_div(int(shape.seq_len_qo), rows_per_head);
    int const v_tiles = ceil_div(shape.head_size_vo, int(get<1>(tile_shape)));

    Params p{};
    if constexpr (CausalMask) {
      // Same (V, batch*heads, Q) order as the individual scheduler: heaviest causal Q tiles dispatch first.
      p.grid = cutlass::dim3(v_tiles, shape.batch * head_tiles, q_tiles);
    } else {
      p.grid = cutlass::dim3(v_tiles, q_tiles, shape.batch * head_tiles);
    }
    p.divmod_head_tiles = cutlass::FastDivmod(head_tiles);
    p.heads_per_tile = heads_per_tile;
    p.rows_per_head = rows_per_head;
    p.gqa_group_size = gqa_group_size;
    return p;
  }

  template <int Num_SGs>
  static cutlass::dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  // (Q tile, V tile, head tile, batch); the head tile's first query head is head_tile * heads_per_tile.
  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int head_tile;
    int idx_b;
    int q_tile;
    if constexpr (CausalMask) {
      idx_b = BlockIdxY();
      q_tile = params.grid.z - 1 - BlockIdxZ();
    } else {
      idx_b = BlockIdxZ();
      q_tile = params.grid.y - 1 - BlockIdxY();
    }
    params.divmod_head_tiles(idx_b, head_tile, idx_b);
    return make_coord(q_tile, int(BlockIdxX()), head_tile, idx_b);
  }

  CUTLASS_DEVICE
  int heads_per_tile() const { return params.heads_per_tile; }

  CUTLASS_DEVICE
  int rows_per_head() const { return params.rows_per_head; }

  CUTLASS_DEVICE
  int get_gqa_group_size() const { return params.gqa_group_size; }

  CUTLASS_DEVICE
  XeFHMAHeadPackedTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

struct XeFHMAIndividualPersistentTileScheduler {
  static constexpr bool kPersistentBh = false;
  static constexpr bool kHeadPacked = false;

  struct Params {
    cutlass::dim3 grid;
    cutlass::FastDivmod divmod_num_partitions;
    int num_partitions;
  };

  bool valid_ = true;
  Params params;

  CUTLASS_DEVICE
  XeFHMAIndividualPersistentTileScheduler(Params const& params) : params(params) {}

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(
      ProblemShape const& shape, cutlass::KernelHardwareInfo hw_info,
      TileShape const& tile_shape, int saturation_cores_hint,
      int local_k_blocks)
  {
    using namespace cute;

    int head_group_q = shape.num_heads_q / shape.num_heads_kv;
    int packed_q_rows = int(shape.seq_len_qo) * head_group_q;
    int num_batch_heads = shape.batch * shape.num_heads_kv;
    int saturation_cores = fmha_split_saturation_cores(
      saturation_cores_hint > 0 ? saturation_cores_hint : hw_info.sm_count);
    int num_partitions = fmha_dynamic_num_partitions(
        saturation_cores, num_batch_heads, local_k_blocks);
    cutlass::dim3 grid(size(ceil_div(shape.head_size_vo, get<1>(tile_shape))),     // V
              size(ceil_div(packed_q_rows,      get<0>(tile_shape))),     // packed Q
              size(num_batch_heads * num_partitions));                    // (batch_head, partition)

    return Params{grid, {num_partitions}, num_partitions};
  }

  template <int Num_SGs>
  static cutlass::dim3 get_grid_shape(Params const& params) {
    return params.grid;
  }

  CUTLASS_DEVICE
  bool is_valid() {
    return valid_;
  }

  CUTLASS_DEVICE
  auto get_block_coord() {
    using namespace cute;
    int linear_idx = BlockIdxZ();
    int batch_head_id;
    int partition_id;
    params.divmod_num_partitions(batch_head_id, partition_id, linear_idx);
    return make_coord(BlockIdxY(), BlockIdxX(), batch_head_id, partition_id);
  }

  CUTLASS_DEVICE
  XeFHMAIndividualPersistentTileScheduler& operator++() {
    valid_ = false;
    return *this;
  }
};

} // namespace MHA_NAMESPACE::kernel
