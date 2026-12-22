/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
    \brief Shared device-side prologue helpers and HOT/PT register lane ABI for the Xe3p
    monolithic vISA prefill kernels (BF16 32Qx32K and FP8 E4M3 32Qx64K).
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>

namespace MHA_NAMESPACE::device::detail {

// -------------------------------------------------------------------------------------------------
// Shared HOT / PT GRF lane ABI between the C++ SYCL prologue and the monolithic inline vISA bodies.
//
// HOT (1 GRF = 16 x 32-bit lanes, passed as %5 in BF16 and %7 in FP8):
//   lane  0 : unmasked_tiles   (Loop 1 full-tile count)
//   lane  1 : sc_bits          (float: softmax_scale * log2(e) [* descale_q * descale_k])
//   lane  2 : n_tiles (BF16)   / n_tail (FP8)
//   lane  3 : scratch (BF16)   / unmasked_tiles * 64 (FP8: first tail key index)
//   lane  4 : causal_q0_limit  (is_causal ? causal_shift + q0 : kv_total - 1)
//   lane  5 : kv_total - 1     (last valid key index)
//   lane  6 : Oh addr lo32     (output base address for epilogue block2D payload)
//   lane  7 : Oh addr hi32
//   lane  8 : seq_len_qo - 1   (O surface height - 1)
//   lane  9 : q0               (first query row owned by this subgroup)
//   lane 10 : loop tile index  (written inside vISA)
//   lane 11 : unmasked_tiles-1 (written inside vISA)
//   lane 12 : FP8 fast_exp scale * 8.0f (written inside vISA)
//   lane 13 : sv_bits          (FP8 float: descale_v; unused in BF16)
//   lane 14 : FP8 DEN threshold (starts at zero, advances per 64-key tile)
//   lane 15 : pitch_o_bytes-1  (O surface pitch - 1)
//
// PT (1 GRF = 16 x 32-bit lanes, PagedKV only, passed as %6 in BF16 and %8 in FP8):
//   lane  0 : seq_pages addr lo32 (int const* for this batch row)
//   lane  1 : seq_pages addr hi32
//   lane  2 : tile_in_page_mask   (tiles_per_page - 1)
//   lane  3 : page_shift          (ctz(tiles_per_page))
//   lane  4 : page_row_shift      (page_shift + log2(TileK))
//   lane  5 : last_page           (clamped max logical page index)
//   lane  6 : pf_row              (subgroup's cooperative prefetch row offset within a KV tile)
//   lane  9 : has_page_table      (1 if seq_pages != nullptr, else 0)
// -------------------------------------------------------------------------------------------------
inline constexpr int kMonoHotUnmaskedTiles = 0;
inline constexpr int kMonoHotScaleLog2     = 1;
inline constexpr int kMonoHotTileCount2    = 2;
inline constexpr int kMonoHotTailKeyBase   = 3;
inline constexpr int kMonoHotCausalLimit   = 4;
inline constexpr int kMonoHotKvLast        = 5;
inline constexpr int kMonoHotOutAddrLo     = 6;
inline constexpr int kMonoHotOutAddrHi     = 7;
inline constexpr int kMonoHotSeqQoLast     = 8;
inline constexpr int kMonoHotQ0            = 9;
inline constexpr int kMonoHotDescaleV      = 13;
inline constexpr int kMonoHotOutPitchM1    = 15;

inline constexpr int kMonoPtAddrLo         = 0;
inline constexpr int kMonoPtAddrHi         = 1;
inline constexpr int kMonoPtTileMask       = 2;
inline constexpr int kMonoPtPageShift      = 3;
inline constexpr int kMonoPtPageRowShift   = 4;
inline constexpr int kMonoPtLastPage       = 5;
inline constexpr int kMonoPtPrefetchRow    = 6;
inline constexpr int kMonoPtHasTable       = 9;

inline __attribute__((always_inline)) uint32_t xe35_mono_float_bits(float v) {
  uint32_t bits = 0u;
  __builtin_memcpy(&bits, &v, 4);
  return bits;
}

struct Xe35MonoSubgroupWork {
  bool valid;
  int lane;
  int sg_id;
  int b;
  int hq;
  int hkv;
  int q0;
  int kv_total;
  int causal_shift;
  int n_tiles;
  int unmasked_tiles;
  int n_tail;
};

struct Xe35MonoPagedKv {
  int init_kv_y;
  uint32_t pt_in;
};

// Computes this subgroup's (batch, head_q, head_kv, q0) coordinates and KV tile bounds.
// Sets valid = false if this subgroup lies past seq_len_qo and should exit immediately.
template <int NumSGs, int TileK, class Params>
inline __attribute__((always_inline)) Xe35MonoSubgroupWork xe35_mono_compute_work(
    sycl::nd_item<3> const& item, Params const& p) {
  constexpr int kBlkQ = NumSGs * 32;
  auto sg = item.get_sub_group();
  int const lane = int(sg.get_local_id()[0]);
  int const sg_id = int(sg.get_group_id()[0]);
  int const bh = int(item.get_group(1));
  // Tail-first Q tile ordering for causal prefill improves wave balance across XeCores.
  int const q_tile = (p.is_causal != 0)
      ? (int(item.get_group_range(0)) - 1 - int(item.get_group(0)))
      : int(item.get_group(0));
  int const b = bh / p.num_heads_q;
  int const hq = bh - b * p.num_heads_q;
  int const hkv = hq / (p.num_heads_q / p.num_heads_kv);
  int const q0 = q_tile * kBlkQ + sg_id * 32;
  if (q0 >= p.seq_len_qo) {
    return Xe35MonoSubgroupWork{false, lane, sg_id, b, hq, hkv, q0, 0, 0, 0, 0, 0};
  }

  int const kv_total = p.seq_len_kv_total;
  int const seq_len_kv_cur = kv_total - p.seq_len_kv_cache;
  int const discard_seq_coord =
      (p.is_causal != 0) ? std::max(0, p.seq_len_qo - seq_len_kv_cur) : 0;
  int const causal_shift = kv_total - p.seq_len_qo;
  int const sg_max_k = (p.is_causal != 0)
      ? ((q0 + 31 < discard_seq_coord)
             ? 0
             : std::min(kv_total,
                        std::max(0, causal_shift + std::min(p.seq_len_qo, q0 + 32))))
      : kv_total;
  int const n_tiles = (sg_max_k + TileK - 1) / TileK;
  int const unmasked_tiles = (p.is_causal != 0)
      ? ((q0 < discard_seq_coord)
             ? 0
             : std::min(n_tiles, std::max(0, causal_shift + q0) / TileK))
      : (kv_total / TileK);
  int const n_tail = n_tiles - unmasked_tiles;
  return Xe35MonoSubgroupWork{
      true, lane, sg_id, b, hq, hkv, q0, kv_total, causal_shift, n_tiles, unmasked_tiles, n_tail};
}

// Packs PagedKV page-table metadata and initial physical KV row for subgroup `w`.
template <int TileKLog2, class Params>
inline __attribute__((always_inline)) Xe35MonoPagedKv xe35_mono_pack_paged_kv(
    Params const& p, Xe35MonoSubgroupWork const& w, int pf_row) {
  constexpr int kTileK = 1 << TileKLog2;
  int const tiles_per_page = p.page_size >> TileKLog2;
  int const page_shift = sycl::ctz(uint32_t(tiles_per_page));
  int const page_row_shift = page_shift + TileKLog2;
  int const tile_in_page_mask = tiles_per_page - 1;
  int const last_page = std::max(0, ((w.kv_total + kTileK - 1) / kTileK - 1) >> page_shift);
  int const* seq_pages = (p.page_table != nullptr)
      ? (p.page_table + int64_t(w.b) * p.max_pages_per_seq)
      : nullptr;
  int const pid0 = (seq_pages != nullptr) ? seq_pages[0] : 0;
  int const init_kv_y = pid0 << page_row_shift;
  uintptr_t const pt_addr = reinterpret_cast<uintptr_t>(seq_pages);
  uint32_t pt_in = 0u;
  if (w.lane == kMonoPtAddrLo)       pt_in = uint32_t(pt_addr & 0xFFFFFFFFu);
  if (w.lane == kMonoPtAddrHi)       pt_in = uint32_t(pt_addr >> 32);
  if (w.lane == kMonoPtTileMask)     pt_in = uint32_t(tile_in_page_mask);
  if (w.lane == kMonoPtPageShift)    pt_in = uint32_t(page_shift);
  if (w.lane == kMonoPtPageRowShift) pt_in = uint32_t(page_row_shift);
  if (w.lane == kMonoPtLastPage)     pt_in = uint32_t(last_page);
  if (w.lane == kMonoPtPrefetchRow)  pt_in = uint32_t(pf_row);
  if (w.lane == kMonoPtHasTable)     pt_in = (seq_pages != nullptr) ? 1u : 0u;
  return Xe35MonoPagedKv{init_kv_y, pt_in};
}

// Packs the per-subgroup HOT register passed to the monolithic vISA kernel.
template <bool HasFp8TailAndDescale, class Params>
inline __attribute__((always_inline)) uint32_t xe35_mono_pack_hot(
    Xe35MonoSubgroupWork const& w, Params const& p, uint16_t* oh,
    float sc, float sv = 1.0f) {
  uintptr_t const oh_addr = reinterpret_cast<uintptr_t>(oh);
  uint32_t hot_in = 0u;
  if (w.lane == kMonoHotUnmaskedTiles) hot_in = uint32_t(w.unmasked_tiles);
  if (w.lane == kMonoHotScaleLog2)     hot_in = xe35_mono_float_bits(sc);
  if constexpr (HasFp8TailAndDescale) {
    if (w.lane == kMonoHotTileCount2)  hot_in = uint32_t(w.n_tail);
    if (w.lane == kMonoHotTailKeyBase) hot_in = uint32_t(w.unmasked_tiles * 64);
    if (w.lane == kMonoHotDescaleV)    hot_in = xe35_mono_float_bits(sv);
  } else {
    if (w.lane == kMonoHotTileCount2)  hot_in = uint32_t(w.n_tiles);
  }
  if (w.lane == kMonoHotCausalLimit) {
    hot_in = uint32_t((p.is_causal != 0) ? (w.causal_shift + w.q0) : (w.kv_total - 1));
  }
  if (w.lane == kMonoHotKvLast)        hot_in = uint32_t(w.kv_total - 1);
  if (w.lane == kMonoHotOutAddrLo)     hot_in = uint32_t(oh_addr & 0xFFFFFFFFu);
  if (w.lane == kMonoHotOutAddrHi)     hot_in = uint32_t(oh_addr >> 32);
  if (w.lane == kMonoHotSeqQoLast)     hot_in = uint32_t(p.seq_len_qo - 1);
  if (w.lane == kMonoHotQ0)            hot_in = uint32_t(w.q0);
  if (w.lane == kMonoHotOutPitchM1)    hot_in = uint32_t(p.pitch_o_bytes - 1);
  return hot_in;
}

} // namespace MHA_NAMESPACE::device::detail

#endif // INTEL_TARGET_XE35
