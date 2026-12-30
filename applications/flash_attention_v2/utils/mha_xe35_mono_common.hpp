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
    \brief Shared device-side parameters, pointer resolution, prologue helpers, and HOT/PT
    register lane ABI for the Xe3p monolithic vISA prefill kernels (BF16/FP16 32Qx32K hdim128,
    BF16 2-SG D-Split hdim256, and FP8 E4M3 32Qx64K hdim128).
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>

#define MHA_XE35_PRIVATE_GRF(name, input) \
  ".decl " #name "_IN v_type=G type=UD num_elts=16 alias=<" #input ",0>\n" \
  ".decl " #name " v_type=G type=UD num_elts=16 align=wordx32\n"

#define MHA_XE35_DECLARE_INPUTS(hot) \
  MHA_XE35_PRIVATE_GRF(PLK_UD, %0) \
  MHA_XE35_PRIVATE_GRF(PLV_UD, %1) \
  MHA_XE35_PRIVATE_GRF(PFK_UD, %2) \
  MHA_XE35_PRIVATE_GRF(PFV_UD, %3) \
  MHA_XE35_PRIVATE_GRF(HOT, hot) \
  ".decl HOT_D v_type=G type=D num_elts=16 alias=<HOT,0>\n" \
  ".decl HOT_F v_type=G type=F num_elts=16 alias=<HOT,0>\n" \
  ".decl HOT_Q v_type=G type=UQ num_elts=8 alias=<HOT,0>\n" \
  ".decl PLK_Q v_type=G type=UQ num_elts=8 alias=<PLK_UD,0>\n" \
  ".decl PLK_Y v_type=G type=D num_elts=1 alias=<PLK_UD,24>\n" \
  ".decl PLV_H v_type=G type=D num_elts=1 alias=<PLV_UD,12>\n" \
  ".decl PLV_Y v_type=G type=D num_elts=1 alias=<PLV_UD,24>\n" \
  ".decl PFK_Y v_type=G type=D num_elts=1 alias=<PFK_UD,24>\n" \
  ".decl PFV_Y v_type=G type=D num_elts=1 alias=<PFV_UD,24>\n"

#define MHA_XE35_COPY_INPUTS() \
  "mov (M1_NM, 16) PLK_UD(0,0)<1> PLK_UD_IN(0,0)<1;1,0>\n" \
  "mov (M1_NM, 16) PLV_UD(0,0)<1> PLV_UD_IN(0,0)<1;1,0>\n" \
  "mov (M1_NM, 16) PFK_UD(0,0)<1> PFK_UD_IN(0,0)<1;1,0>\n" \
  "mov (M1_NM, 16) PFV_UD(0,0)<1> PFV_UD_IN(0,0)<1;1,0>\n" \
  "mov (M1_NM, 16) HOT(0,0)<1> HOT_IN(0,0)<1;1,0>\n"

namespace MHA_NAMESPACE::device {

// Shared host-to-device parameter block for all Xe3p monolithic vISA prefill kernels.
template <class ElementQKV>
struct Xe35MonoParams {
  ElementQKV const* q;
  ElementQKV const* k;
  ElementQKV const* v;
  uint16_t* o;
  float const* descale_q;
  float const* descale_k;
  float const* descale_v;
  int const* page_table;
  int const* cu_seqlens_q;
  int const* cu_seqlens_kv;
  int const* cu_seqlens_kv_cache;
  int batch;
  int num_heads_q;
  int num_heads_kv;
  int seq_len_qo;
  int seq_len_kv_total;
  int seq_len_kv_cache;
  int kv_rows_surface;
  int pitch_q_bytes;
  int pitch_k_bytes;
  int pitch_v_bytes;
  int pitch_o_bytes;
  int64_t stride_q_head;
  int64_t stride_q_batch;
  int64_t stride_k_head;
  int64_t stride_k_batch;
  int64_t stride_v_head;
  int64_t stride_v_batch;
  int64_t stride_o_head;
  int64_t stride_o_batch;
  int page_size;
  int max_pages_per_seq;
  float softmax_scale_log2;
  int is_causal;
};

using Xe35Bf16MonoParams = Xe35MonoParams<uint16_t>;
using Xe35Fp8MonoParams  = Xe35MonoParams<uint8_t>;

namespace detail {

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
// PT (1 GRF = 16 x 32-bit lanes, PagedKV only, passed as %6 in BF16/FP16 and %8 in FP8):
//   lane  0 : seq_pages addr lo32 (int const* for this batch row)
//   lane  1 : seq_pages addr hi32
//   lane  2 : tile_in_page_mask   (tiles_per_page - 1)
//   lane  3 : page_shift          (ctz(tiles_per_page))
//   lane  4 : page_row_shift      (page_shift + log2(TileK))
//   lane  5 : last_page           (clamped max logical page index)
//   lane  6 : pf_row              (subgroup's cooperative prefetch row offset within a KV tile)
//   lane  7 : last_page_row_max   ((kv_total - 1) & (page_size - 1), for paged-V tail clamping)
//   lane  8 : kv_rows_surface - 1 (full physical KV pool height - 1, for paged-V clamping)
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
inline constexpr int kMonoPtLastPageRowMax = 7;
inline constexpr int kMonoPtKvRowsM1       = 8;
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
  int q_start;
  int seq_len_qo;
  int kv_total;
  int kv_padded_rows;
  int causal_shift;
  int n_tiles;
  int unmasked_tiles;
  int n_tail;
};

struct Xe35MonoPagedKv {
  int init_kv_y;
  uint32_t pt_in;
};

// Computes this subgroup's (batch, head_q, head_kv, q0) coordinates and KV tile bounds
// for an explicit (b, hq, q_tile) coordinate. Sets valid = false if this subgroup lies
// past seq_len_qo and should skip compute.
template <int NumSGs, int TileK, int QPerSg = 32, class Params>
inline __attribute__((always_inline)) Xe35MonoSubgroupWork xe35_mono_make_work(
    Params const& p, int lane, int sg_id, int b, int hq, int q_tile) {
  constexpr int kBlkQ = NumSGs * QPerSg;
  int const hkv = hq / (p.num_heads_q / p.num_heads_kv);
  int const q_start = (p.cu_seqlens_q != nullptr) ? p.cu_seqlens_q[b] : 0;
  int const seq_len_qo = (p.cu_seqlens_q != nullptr)
      ? (p.cu_seqlens_q[b + 1] - q_start)
      : p.seq_len_qo;
  int const q0 = q_tile * kBlkQ + sg_id * QPerSg;
  if (q0 >= seq_len_qo) {
    return Xe35MonoSubgroupWork{false, lane, sg_id, b, hq, hkv, q0, q_start, seq_len_qo, 0, 0, 0, 0, 0, 0};
  }

  int const seq_len_kv_cur = (p.cu_seqlens_kv != nullptr)
      ? (p.cu_seqlens_kv[b + 1] - p.cu_seqlens_kv[b])
      : (p.seq_len_kv_total - p.seq_len_kv_cache);
  int const seq_len_kv_cache = (p.cu_seqlens_kv_cache != nullptr)
      ? (p.cu_seqlens_kv_cache[b + 1] - p.cu_seqlens_kv_cache[b])
      : p.seq_len_kv_cache;
  int const kv_total = seq_len_kv_cache + seq_len_kv_cur;
  int const discard_seq_coord =
      (p.is_causal != 0) ? std::max(0, seq_len_qo - seq_len_kv_cur) : 0;
  int const causal_shift = kv_total - seq_len_qo;
  int const sg_max_k = (p.is_causal != 0)
      ? ((q0 + (QPerSg - 1) < discard_seq_coord)
             ? 0
             : std::min(kv_total,
                        std::max(0, causal_shift + std::min(seq_len_qo, q0 + QPerSg))))
      : kv_total;
  int const n_tiles = (sg_max_k + TileK - 1) / TileK;
  int const unmasked_tiles = (p.is_causal != 0)
      ? ((q0 < discard_seq_coord)
             ? 0
             : std::min(n_tiles, std::max(0, causal_shift + q0) / TileK))
      : (kv_total / TileK);
  int const n_tail = n_tiles - unmasked_tiles;
  return Xe35MonoSubgroupWork{
      true, lane, sg_id, b, hq, hkv, q0, q_start, seq_len_qo, kv_total,
      (kv_total + TileK - 1) / TileK * TileK, causal_shift, n_tiles, unmasked_tiles, n_tail};
}

// Computes this subgroup's (batch, head_q, head_kv, q0) coordinates and KV tile bounds.
// Sets valid = false if this subgroup lies past seq_len_qo and should exit immediately.
template <int NumSGs, int TileK, int QPerSg = 32, class Params>
inline __attribute__((always_inline)) Xe35MonoSubgroupWork xe35_mono_compute_work(
    sycl::nd_item<3> const& item, Params const& p) {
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
  return xe35_mono_make_work<NumSGs, TileK, QPerSg>(p, lane, sg_id, b, hq, q_tile);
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
  int const last_page_row_max = (w.kv_total - 1) & (p.page_size - 1);
  int const kv_rows_m1 = ((seq_pages == nullptr && p.cu_seqlens_kv != nullptr)
                              ? w.kv_total
                              : p.kv_rows_surface) - 1;
  uint32_t pt_in = 0u;
  if (w.lane == kMonoPtAddrLo)         pt_in = uint32_t(pt_addr & 0xFFFFFFFFu);
  if (w.lane == kMonoPtAddrHi)         pt_in = uint32_t(pt_addr >> 32);
  if (w.lane == kMonoPtTileMask)       pt_in = uint32_t(tile_in_page_mask);
  if (w.lane == kMonoPtPageShift)      pt_in = uint32_t(page_shift);
  if (w.lane == kMonoPtPageRowShift)   pt_in = uint32_t(page_row_shift);
  if (w.lane == kMonoPtLastPage)       pt_in = uint32_t(last_page);
  if (w.lane == kMonoPtPrefetchRow)    pt_in = uint32_t(pf_row);
  if (w.lane == kMonoPtLastPageRowMax) pt_in = uint32_t(last_page_row_max);
  if (w.lane == kMonoPtKvRowsM1)       pt_in = uint32_t(kv_rows_m1);
  if (w.lane == kMonoPtHasTable)       pt_in = (seq_pages != nullptr) ? 1u : 0u;
  return Xe35MonoPagedKv{init_kv_y, pt_in};
}

// Packs the per-subgroup HOT register passed to the monolithic vISA kernel.
template <bool HasFp8Tail, class Params>
inline __attribute__((always_inline)) uint32_t xe35_mono_pack_hot(
    Xe35MonoSubgroupWork const& w, Params const& p, uint16_t* oh,
    float sc, float sv = 1.0f) {
  uintptr_t const oh_addr = reinterpret_cast<uintptr_t>(oh);
  uint32_t hot_in = 0u;
  if (w.lane == kMonoHotUnmaskedTiles) hot_in = uint32_t(w.unmasked_tiles);
  if (w.lane == kMonoHotScaleLog2)     hot_in = xe35_mono_float_bits(sc);
  if constexpr (HasFp8Tail) {
    if (w.lane == kMonoHotTileCount2)  hot_in = uint32_t(w.n_tail);
    if (w.lane == kMonoHotTailKeyBase) hot_in = uint32_t(w.unmasked_tiles * 64);
  } else {
    if (w.lane == kMonoHotTileCount2)  hot_in = uint32_t(w.n_tiles);
  }
  if (w.lane == kMonoHotDescaleV)      hot_in = xe35_mono_float_bits(sv);
  if (w.lane == kMonoHotCausalLimit) {
    hot_in = uint32_t((p.is_causal != 0) ? (w.causal_shift + w.q0) : (w.kv_total - 1));
  }
  if (w.lane == kMonoHotKvLast)        hot_in = uint32_t(w.kv_total - 1);
  if (w.lane == kMonoHotOutAddrLo)     hot_in = uint32_t(oh_addr & 0xFFFFFFFFu);
  if (w.lane == kMonoHotOutAddrHi)     hot_in = uint32_t(oh_addr >> 32);
  if (w.lane == kMonoHotSeqQoLast)     hot_in = uint32_t(w.seq_len_qo - 1);
  if (w.lane == kMonoHotQ0)            hot_in = uint32_t(w.q0);
  if (w.lane == kMonoHotOutPitchM1)    hot_in = uint32_t(p.pitch_o_bytes - 1);
  return hot_in;
}

template <class ElementQKV>
struct Xe35MonoPtrs {
  ElementQKV const* q;
  ElementQKV const* k;
  ElementQKV const* v;
  uint16_t* o;
  int kv_rows_surf;
};

// Resolves per-(batch, head) Q/K/V/O base pointers and KV surface height for fixed-length
// and batch==1 varlen (both NHD and HND layouts, contiguous and paged KV).
// Always applies w.b * stride_{k,v}_batch (which is 0 for shared page pools with kv_pool_rows > 0,
// and non-zero for contiguous multi-batch and per-batch paged KV).
template <int HeadDim, bool PagedKV, class ElementQKV>
inline __attribute__((always_inline)) Xe35MonoPtrs<ElementQKV> xe35_mono_resolve_ptrs(
    Xe35MonoParams<ElementQKV> const& p,
    Xe35MonoSubgroupWork const& w,
    int d_off = 0) {
  constexpr int kElemBytes = int(sizeof(ElementQKV));
  int64_t q_off = int64_t(w.b) * p.stride_q_batch + int64_t(w.hq) * p.stride_q_head + d_off;
  int64_t o_off = int64_t(w.b) * p.stride_o_batch + int64_t(w.hq) * p.stride_o_head + d_off;
  int64_t k_off = int64_t(w.b) * p.stride_k_batch + int64_t(w.hkv) * p.stride_k_head + d_off;
  int64_t v_off = int64_t(w.b) * p.stride_v_batch + int64_t(w.hkv) * p.stride_v_head + d_off;
  int kv_rows_surf = p.kv_rows_surface;

  if (__builtin_expect(p.cu_seqlens_q != nullptr, 0)) {
    int64_t const q_row_elems = p.pitch_q_bytes / kElemBytes;
    int64_t const o_row_elems = p.pitch_o_bytes / 2;
    bool const q_nhd = (q_row_elems > 0 && p.stride_q_head > 0 &&
                        q_row_elems >= int64_t(p.num_heads_q) * p.stride_q_head);
    bool const o_nhd = (o_row_elems > 0 && p.stride_o_head > 0 &&
                        o_row_elems >= int64_t(p.num_heads_q) * p.stride_o_head);
    int64_t const q_head_stride = q_nhd ? p.stride_q_head : (int64_t(w.seq_len_qo) * HeadDim);
    int64_t const o_head_stride = o_nhd ? p.stride_o_head : (int64_t(w.seq_len_qo) * HeadDim);
    int64_t const q_varlen_off = q_nhd
        ? (int64_t(w.q_start) * q_row_elems)
        : (int64_t(w.q_start) * int64_t(p.num_heads_q) * HeadDim);
    int64_t const o_varlen_off = o_nhd
        ? (int64_t(w.q_start) * o_row_elems)
        : (int64_t(w.q_start) * int64_t(p.num_heads_q) * HeadDim);
    q_off = q_varlen_off + int64_t(w.b) * p.stride_q_batch + int64_t(w.hq) * q_head_stride + d_off;
    o_off = o_varlen_off + int64_t(w.b) * p.stride_o_batch + int64_t(w.hq) * o_head_stride + d_off;
  }
  if (__builtin_expect((!PagedKV || p.page_table == nullptr) && p.cu_seqlens_kv != nullptr, 0)) {
    kv_rows_surf = w.kv_total;
    int64_t const k_row_elems = p.pitch_k_bytes / kElemBytes;
    int64_t const v_row_elems = p.pitch_v_bytes / kElemBytes;
    bool const k_nhd = (k_row_elems > 0 && p.stride_k_head > 0 &&
                        k_row_elems >= int64_t(p.num_heads_kv) * p.stride_k_head);
    bool const v_nhd = (v_row_elems > 0 && p.stride_v_head > 0 &&
                        v_row_elems >= int64_t(p.num_heads_kv) * p.stride_v_head);
    auto kv_head_stride = [&](int64_t supplied, bool nhd) {
      bool const max_length_stride = w.kv_total < p.seq_len_kv_total && supplied == int64_t(p.seq_len_kv_total) * HeadDim;
      return nhd || (supplied > 0 && !max_length_stride) ? supplied : int64_t(w.kv_padded_rows) * HeadDim;
    };
    int64_t const k_head_stride = kv_head_stride(p.stride_k_head, k_nhd);
    int64_t const v_head_stride = kv_head_stride(p.stride_v_head, v_nhd);
    int const kv_start = p.cu_seqlens_kv[w.b] +
        (p.cu_seqlens_kv_cache != nullptr ? p.cu_seqlens_kv_cache[w.b] : 0);
    int64_t const k_varlen_off = k_nhd
        ? (int64_t(kv_start) * k_row_elems)
        : (int64_t(kv_start) * int64_t(p.num_heads_kv) * HeadDim);
    int64_t const v_varlen_off = v_nhd
        ? (int64_t(kv_start) * v_row_elems)
        : (int64_t(kv_start) * int64_t(p.num_heads_kv) * HeadDim);
    k_off = k_varlen_off + int64_t(w.b) * p.stride_k_batch + int64_t(w.hkv) * k_head_stride + d_off;
    v_off = v_varlen_off + int64_t(w.b) * p.stride_v_batch + int64_t(w.hkv) * v_head_stride + d_off;
  }

  return Xe35MonoPtrs<ElementQKV>{p.q + q_off, p.k + k_off, p.v + v_off, p.o + o_off, kv_rows_surf};
}

} // namespace detail

} // namespace MHA_NAMESPACE::device

#endif // INTEL_TARGET_XE35
