/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

#include <array>
#include <cstddef>

#include "cutlass/cutlass.h"
#include "cutlass/fast_math.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "collective/mha_fwd_mainloop.hpp"
#include "collective/mha_fwd_epilogue.hpp"
#include "cute/util/type_traits.hpp"
#include "cute/util/xe_split_barrier.hpp"
#include "utils/mha_varlen.hpp"
#include "kernel/mha_fwd_tile_scheduler.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::kernel {

using namespace cute;

///////////////////////////////////////////////////////////////////////////////
template <bool IsVarLen_>
struct FMHAVarlenLayoutField {};

template <>
struct FMHAVarlenLayoutField<true> {
  // NHD layout of Q/O and of K/V, inferred from the strides; HND otherwise.
  bool qo_nhd = false;
  bool kv_nhd = false;
};

template <bool IsVarLen_ = false>
struct FMHAProblemShape : FMHAVarlenLayoutField<IsVarLen_> {
  using SeqLenType = cute::conditional_t<IsVarLen_, MHA_NAMESPACE::VariableLength, int>;
  int batch;
  int num_heads_q, num_heads_kv;
  SeqLenType seq_len_qo, seq_len_kv, seq_len_kv_cache;
  int head_size_qk, head_size_vo;
};

// (seq_len_qo, seq_len_kv, seq_len_kv_cache) of sequence `batch`: the per-sequence lengths of a
// variable-length problem, the common lengths otherwise.
template <class ProblemShape>
CUTLASS_HOST_DEVICE
auto fmha_sequence_lengths(ProblemShape const& shape, int batch) {
  if constexpr (MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>) {
    return MHA_NAMESPACE::apply_variable_length(
        make_shape(shape.seq_len_qo, shape.seq_len_kv, shape.seq_len_kv_cache), batch);
  } else {
    return make_shape(shape.seq_len_qo, shape.seq_len_kv, shape.seq_len_kv_cache);
  }
}

// First page of varlen sequence `batch` when every sequence's pages follow those of the sequences
// before it. Must be reached by the whole subgroup.
template <bool UseSinglePageDecodeOffset = false, bool UsePowerOfTwoPageDivision = false, class ProblemShape>
CUTLASS_DEVICE
int fmha_sequence_page_offset(ProblemShape const& shape, int batch, int page_size) {
  if constexpr (UseSinglePageDecodeOffset) {
    if (batch == 0) return 0;
    // Decode lengths are positive: a one-page maximum means exactly one page per request.
    int64_t const max_kv = int64_t(shape.seq_len_kv.max_length) + shape.seq_len_kv_cache.max_length;
    if (max_kv > 0 && max_kv <= page_size) return batch;
  }
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  int pages = 0;
  bool const power_of_two = UsePowerOfTwoPageDivision && cute::has_single_bit(page_size);
  int const shift = power_of_two ? sycl::ctz(page_size) : 0;
  int const mask = page_size - 1;
  for (int b = int(sg.get_local_linear_id()); b < batch; b += intel::sg_size) {
    int const length = shape.seq_len_kv.length(b) + shape.seq_len_kv_cache.length(b);
    if constexpr (UsePowerOfTwoPageDivision) {
      pages += power_of_two ? (length >> shift) + int((length & mask) != 0)
                            : cute::ceil_div(length, page_size);
    } else {
      pages += cute::ceil_div(length, page_size);
    }
  }
  return sycl::reduce_over_group(sg, pages, sycl::plus<>());
}

static constexpr int kBlockScaleRowAlign = 64;

CUTLASS_HOST_DEVICE
int fmha_scaleq_rows(bool packs_gqa_q, int seq_len_qo, int head_group_q) {
  return packs_gqa_q ? cutlass::round_up(head_group_q * seq_len_qo, kBlockScaleRowAlign)
                     : seq_len_qo;
}

CUTLASS_HOST_DEVICE
int fmha_scale_kv_rows(int kv_rows) {
  return cutlass::round_up(kv_rows, kBlockScaleRowAlign);
}

// A per-tensor descale in device memory; null means 1.
CUTLASS_DEVICE
float fmha_load_descale(float const* descale) {
  return descale != nullptr ? *descale : 1.f;
}

// Logical rows of a GQA group packed into one Q/O tile of BLHD data (q_len positions, `group` heads).
// Row m is row m % run of run m / run: the rows of a run are s_in apart in memory, runs are s_out
// apart. Q copy atoms must stay inside a run, so rows run over the heads of a position first
// (m = head + group * position) when the group is a multiple of the atom rows, and over the positions
// of a head (m = position + q_len * head) otherwise. The sequence position of row m is
// (m / pos_div) % pos_mod.
struct FmhaBlhdGqaRows {
  int run;      // Logical rows per run; the rows of one run are evenly spaced in memory.
  int outer;    // Number of runs (run * outer == group * q_len).
  int s_in;     // Memory stride between two consecutive rows of a run.
  int s_out;    // Memory stride between two consecutive runs.
  int pos_div;  // Sequence position of row m is (m / pos_div) % pos_mod:
  int pos_mod;  // pos_div is 1 or group, pos_mod is q_len.
};

CUTLASS_HOST_DEVICE
bool fmha_blhd_gqa_heads_first(int group, int q_len) {
  return q_len == 1 || group % MHA_NAMESPACE::collective::kBlhdQCopyRows == 0;
}

// Whether the Q atoms can load the packed rows of a GQA group: both row orders keep an atom inside one run.
CUTLASS_HOST_DEVICE
bool fmha_blhd_gqa_packable(int group, int q_len) {
  return fmha_blhd_gqa_heads_first(group, q_len)
      || q_len % MHA_NAMESPACE::collective::kBlhdQCopyRows == 0;
}

CUTLASS_HOST_DEVICE
FmhaBlhdGqaRows fmha_blhd_gqa_rows(int group, int q_len, int pos_stride, int head_stride) {
  if (fmha_blhd_gqa_heads_first(group, q_len)) {
    return {group, q_len, head_stride, pos_stride, group, q_len};
  }
  return {q_len, group, pos_stride, head_stride, 1, q_len};
}

// Tensor (row, d) of the packed rows of a GQA group at `data`, with `d_stride` between columns.
template <class Pointer, class DStride>
CUTLASS_DEVICE
auto fmha_blhd_gqa_view(Pointer data, FmhaBlhdGqaRows const& rows, int head_size, DStride d_stride) {
  return make_tensor(
      data,
      make_layout(make_shape(make_shape(rows.run, rows.outer), head_size),
                  make_stride(make_stride(rows.s_in, rows.s_out), d_stride)));
}

template <class TensorScaleQ, class TensorScaleK, class TensorScaleV>
struct FMHABlockScaleTensors {
  TensorScaleQ Q;
  TensorScaleK K;
  TensorScaleV V;

  CUTLASS_DEVICE static FMHABlockScaleTensors make_null() {
    auto null_ptr = make_gmem_ptr(static_cast<typename TensorScaleQ::element_type*>(nullptr));
    auto null_shape = make_shape(0, 0, 0, 0);
    auto null_k = make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleK{})){}));
    auto null_v = make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleV{})){}));
    return {make_tensor(null_ptr, make_layout(null_shape, decltype(stride(TensorScaleQ{})){})),
            null_k, null_v};
  }
};

template <bool PackedStrides = false, class KernelParams>
CUTLASS_DEVICE auto
make_blockscale_tensors(KernelParams const& p, int rows_q, int heads_q,
                        int kv_rows, int batch_dim,
                        int64_t offset_q = 0, int64_t offset_k = 0, int64_t offset_v = 0)
{
  using ElementScale = cute::remove_const_t<cute::remove_pointer_t<decltype(p.scaleQ)>>;
  using StrideScaleQ = cute::remove_cvref_t<decltype(p.dScaleQ)>;
  using StrideScaleK = cute::remove_cvref_t<decltype(p.dScaleK)>;
  using StrideScaleV = cute::remove_cvref_t<decltype(p.dScaleV)>;

  auto const& s = p.shape;
  int groups_qk = cute::ceil_div(s.head_size_qk, p.group_size);
  int groups_v  = cute::ceil_div(kv_rows, p.group_size);

  auto shape_Q = make_shape(rows_q, groups_qk, heads_q, batch_dim);
  auto shape_K = make_shape(kv_rows, groups_qk, s.num_heads_kv, batch_dim);
  auto shape_V = make_shape(s.head_size_vo, groups_v, s.num_heads_kv, batch_dim);

  StrideScaleQ stride_Q = p.dScaleQ;
  StrideScaleK stride_K = p.dScaleK;
  StrideScaleV stride_V = p.dScaleV;
  if constexpr (PackedStrides) {
    stride_Q = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_Q);
    stride_K = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_K);
    stride_V = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_V);
  }

  Tensor ScaleQ = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleQ + offset_q)),
                              make_layout(shape_Q, stride_Q));
  Tensor ScaleK = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleK + offset_k)),
                              make_layout(shape_K, stride_K));
  Tensor ScaleV = make_tensor(make_gmem_ptr(const_cast<ElementScale*>(p.scaleV + offset_v)),
                              make_layout(shape_V, stride_V));

  return FMHABlockScaleTensors<decltype(ScaleQ), decltype(ScaleK), decltype(ScaleV)>{
      ScaleQ, ScaleK, ScaleV};
}

///////////////////////////////////////////////////////////////////////////////

CUTLASS_HOST_DEVICE
int paged_kv_rows(int seq_len_kv, int page_size) {
  return cute::ceil_div(seq_len_kv, page_size) * page_size;
}

// Rows the paged K/V load surface must span. A global page pool is addressed by
// pool-wide page ids, so it needs the whole pool rather than one sequence's rows.
template <class MainloopParams>
CUTLASS_HOST_DEVICE
int paged_kv_surface_rows(MainloopParams const& mainloop, int kv_rows) {
  return mainloop.page_pool_rows > 0 ? mainloop.page_pool_rows : kv_rows;
}

// Single-page KV for non-paged kernels (see FMHAFwdMainloop::Arguments::ptr_page_table): when
// the whole KV of every sequence fits in one page, sequence idx_b is read from the first row of
// its page instead of by batch stride, with the load surface bounded to its own seq_len rows so
// the tile-rounded loads/prefetches never reach into a neighbouring page. Returns the first K/V
// row of the sequence in the pool and adjusts surface_rows; both are left unchanged (0 / as
// given) when no page table is set.
template <class MainloopParams>
CUTLASS_DEVICE
int64_t single_page_kv_row(MainloopParams const& mainloop, int idx_b, int seq_len, int& surface_rows) {
  if (mainloop.ptr_page_table == nullptr) {
    return 0;
  }
  surface_rows = seq_len;
  int const page = mainloop.ptr_page_table[int64_t(idx_b) * mainloop.max_pages_per_seq];
  return int64_t(page) * mainloop.page_size;
}

// cute::make_subbyte_aware_ptr with a 64-bit offset, so that a page-pool row offset
// (rows * row stride) does not wrap past 2^31 elements.
template <class Element>
CUTLASS_HOST_DEVICE
auto fmha_subbyte_aware_ptr(Element const* base, int64_t offset) {
  if constexpr (cute::sizeof_bits_v<Element> < 8) {
    return cute::recast_ptr<Element>(const_cast<Element*>(base)) + offset;
  } else {
    return const_cast<Element*>(base) + offset;
  }
}

// Rows of the K/V block-scale surfaces. The mainloop addresses K/V scales with the same physical
// rows as K/V, so when K/V come from a global page pool (the host marks this with a zero scale
// batch stride) the scale surfaces must span the whole pool rather than one sequence.
template <class KernelParams, class MainloopParams>
CUTLASS_HOST_DEVICE
int blockscale_kv_rows(KernelParams const& p, MainloopParams const& mainloop, int kv_rows) {
  bool const pooled = cute::get<3>(p.dScaleK) == 0 && mainloop.page_pool_rows > 0;
  return fmha_scale_kv_rows(pooled ? mainloop.page_pool_rows : kv_rows);
}

// Same result as T(_,_,i2,i3), but the head/batch offset is accumulated in 64 bits. The packed
// strides are 32-bit, so i3 * stride<3> wraps once a K/V/O tensor exceeds 2^31 elements.
template <class Tensor>
CUTLASS_HOST_DEVICE
auto slice_2d_wide(Tensor const &T, int i2, int i3) {
  using namespace cute;
  auto [sliced_layout, unused_offset] = slice_and_offset(make_coord(_, _, 0, 0), T.layout());
  int64_t const offset = static_cast<int64_t>(i2) * static_cast<int64_t>(stride<2>(T.layout()))
                       + static_cast<int64_t>(i3) * static_cast<int64_t>(stride<3>(T.layout()));
  return make_tensor(T.data() + offset, sliced_layout);
}

// Aligned head base (FMHAFwdMainloop::AlignedHeadWindow). A block 2D surface base must be 64 B
// aligned, but a head packed inside a token row (e.g. bf16 head size 72: head h at h*144 B) may
// start mid cache line. Move the base back to the cache line start and widen the surface by the
// same number of columns: the head then starts at surface column `head_col`, which the caller adds
// to its head-dim coordinates. The surface still ends at the head's last column, so loads past the
// head read zero and stores past it are dropped; columns before head_col belong to the previous
// head and are never written. Loads that start left of head_col (Q read in a K window's columns)
// must zero those columns.
//
// Example: bf16, 4 packed heads, head_size=72, head=1 (starts at 144 B).
//   surface base = 128 B, head_col = 8, surface width = 8 + 72 = 80 columns.
//
// Requires the offset to be a multiple of 16 B (a valid block 2D x offset for any copy width up
// to 32 bits) and a row pitch that holds the widened row.
//
// When the pitch cannot hold the widened row (BHLD: the pitch is one head row; BLHD with a single
// head) and is a multiple of 16 B, the base moves back by whole rows instead, at most
// kAlignedHeadMaxRowOffset: the head then starts at surface row `head_row`, which the caller adds
// to its sequence coordinates. The surface grows by head_row rows, and the rows before the head
// belong to a previous head or sequence and are never written.
//
// Example: bf16 BHLD, head_size=72, 65 tokens per head, head=1 (starts at 9360 B).
//   surface base = 9216 B, head_row = 1, surface height = 1 + 65 rows.
// (AlignedHeadWindowOffsets has a graph of both cases.)
//
// The block 2D height limit applies to the grown surface (see can_implement). If neither way
// aligns the base, returns the head's own surface with head_row = head_col = 0.
template <int HeadDimMode, class Tensor2D>
CUTLASS_DEVICE
auto fmha_align_head_base(Tensor2D const& head_2d, int head_size,
                          int& head_row, int& head_col) {
  using namespace cute;
  using Element = typename Tensor2D::element_type;
  constexpr int kRowMode = 1 - HeadDimMode;
  constexpr int64_t kElementBits = sizeof_bits_v<Element>;
  static_assert(is_constant<1, decltype(stride<HeadDimMode>(head_2d.layout()))>::value,
                "AlignedHeadWindow needs a unit head-dim stride");
  auto const addr = reinterpret_cast<uintptr_t>(raw_pointer_cast(head_2d.data()));
  int64_t const offset_bytes = int64_t(addr % 64);
  int64_t const row_stride = int64_t(stride<kRowMode>(head_2d.layout()));
  int64_t const pitch_bytes = row_stride * kElementBits / 8;
  int64_t const width_bytes = offset_bytes + int64_t(head_size) * kElementBits / 8;
  head_row = 0;
  head_col = 0;
  if (offset_bytes != 0) {
    if (offset_bytes % 16 == 0 && width_bytes <= pitch_bytes) {
      head_col = int(offset_bytes * 8 / kElementBits);
    } else if (pitch_bytes > 0 && pitch_bytes % 16 == 0) {
      // The fewest rows back that reach a 64 B boundary.
      for (int rows = 1; rows <= MHA_NAMESPACE::kAlignedHeadMaxRowOffset; ++rows) {
        if ((int64_t(addr) - rows * pitch_bytes) % 64 == 0) {
          head_row = rows;
          break;
        }
      }
    }
  }
  auto shape_2d = head_2d.shape();
  get<HeadDimMode>(shape_2d) = head_col + head_size;
  get<kRowMode>(shape_2d) = head_row + get<kRowMode>(shape_2d);
  // Step back in bytes: a sub-byte (FP4) iterator wraps a negative element offset.
  auto const base_bytes = recast_ptr<uint8_t>(head_2d.data())
      + (-(int64_t(head_col) * kElementBits / 8 + head_row * pitch_bytes));
  return make_tensor(recast_ptr<Element>(base_bytes),
                     make_layout(shape_2d, head_2d.stride()));
}

// Aligned head window (FMHAFwdMainloop::AlignedHeadWindow). When the heads of a K or V tensor are
// packed inside a token row (BLHD: head-dim stride 1, head stride < row stride), a head whose
// row segment does not start on 64 B (e.g. head size 72: head h at h*144 B) is read through the
// whole row instead: the surface spans the row's head data (64 B-aligned base, row pitch a 64 B
// multiple) and the copies start at column `window_offset`, the head's first column rounded down
// to 64 B, `TileD` columns wide. Every block 2D message then starts on 64 B and stays inside the
// surface. The head's own columns sit at [head_shift, head_shift + head_size) of the window; the
// caller reads Q (with its aligned head base) shifted by -head_shift and the epilogue shifts the
// O accumulator left by head_shift columns in registers before the usual store (a block 2D store
// starting left of the surface is dropped whole, so O cannot be stored at
// -head_shift). Caveat: a non-finite value in a neighbouring head's K
// columns inside the window turns 0 * Inf into NaN for this head.
//
// Example: bf16, 4 packed heads, head_size=72, TileD=96, head=1 (the second head).
// All column numbers below are ELEMENT offsets, not bytes: 64 B = 32 bf16 elements.
//   token row:       head 0 [0,72) | head 1 [72,144) | head 2 [144,216) | head 3 [216,288)
//   head_col = 72;  window = floor(72 / 32) * 32 = 64;  shift = 72 - 64 = 8.
//
//   row columns:          64       72                         144        160
//                        |--------|---------------------------|----------|
//   96-column window:    [ prev 8 |    current head: 72       | next 16 ]
//   window-local cols:   0        8                           80         96
//                                 ^ head starts at head_shift=8
//
// The returned surface spans the WHOLE row [0,288), not just this [64,160) window.
// window_offset=64 tells the caller where to read within that surface; head_shift=8
// tells it where the current head begins within the loaded tile. These are different origins.
// For K, the caller reads Q against the window at x=-8, placing Q in matching columns (Q columns
// before the head are zeroed in registers, those after it read zero):
//   K window:            [ prev 8 |    K of current head     | next 16 ]
//   matching Q tile:     [ zero 8 |    Q of current head     | zero 16 ]
// For V, the resulting O tile has the same column positions as the V window. The epilogue
// shifts O left by 8 so its first 72 columns are this head's output (see
// shift_columns_left function); the store clips the rest.
//
// Rounding down alone is not enough: require the row base/pitch alignment, the Q x-offset
// alignment, and BOTH bounds: shift + head_size <= TileD and window + TileD <= row_width.
// When the layout does not qualify, returns the head's own surface with an aligned base
// (fmha_align_head_base): window_offset and head_row are then the head's column and row in it, and
// head_shift is 0. A window starts at the head's first row: head_row is 0.
template <int TileD, int HeadDimMode, class Tensor4D>
CUTLASS_DEVICE
auto fmha_aligned_head_window(Tensor4D const& T, int head, int l, int num_heads, int head_size,
                              int& head_row, int& window_offset,
                              int& head_shift) {
  using namespace cute;
  using Element = typename Tensor4D::element_type;
  constexpr int kRowMode = 1 - HeadDimMode;
  constexpr int64_t kAlignElems = 512 / sizeof_bits_v<Element>;   // elements per 64 B
  auto head_2d = slice_2d_wide(T, head, l);
  auto row_2d = slice_2d_wide(T, 0, l);
  static_assert(is_constant<1, decltype(stride<HeadDimMode>(head_2d.layout()))>::value,
                "AlignedHeadWindow needs a unit head-dim stride");
  int64_t const head_stride = static_cast<int64_t>(stride<2>(T.layout()));
  int64_t const row_stride = static_cast<int64_t>(stride<kRowMode>(head_2d.layout()));
  // Row-relative coordinates: round the head's start down, not its length up.
  int64_t const head_col = int64_t(head) * head_stride;
  int64_t const window = head_col / kAlignElems * kAlignElems;
  int64_t const row_width = int64_t(num_heads - 1) * head_stride + head_size;
  auto const row_addr = reinterpret_cast<uintptr_t>(raw_pointer_cast(row_2d.data()));
  // Q is read at x = -shift: block 2D x offsets of 16-bit data must be multiples of 4 elements (8 B).
  constexpr int64_t kQXAlignElems = 64 / sizeof_bits_v<Element>;
  // The epilogue shifts O left in registers by up to two 16-column DPAS atoms.
  static_assert(kAlignElems <= 32, "AlignedHeadWindow shifts must stay below 32 columns");
  int64_t const shift = head_col - window;
  // Heads packed inside a token row (BLHD); the head-dim stride is 1 (static_assert above).
  bool const packed_blhd_row = head_stride > 0 && row_width <= row_stride;
  // Block 2D rules: 64 B-aligned surface base, a 64 B-multiple pitch (every row's window start stays
  // aligned) and a Q x offset (-shift) the 2D load accepts.
  bool const aligned_for_block2d = row_addr % 64 == 0
      && (row_stride * sizeof_bits_v<Element> / 8) % 64 == 0
      && shift % kQXAlignElems == 0;
  // The head fits in the tile-wide window and the window stays inside the row.
  bool const window_fits = shift + head_size <= TileD
      && window + TileD <= row_width;
  bool const use_window = packed_blhd_row && aligned_for_block2d && window_fits;
  // Fall back as a unit: the head's own surface, starting at the head (head_shift 0).
  head_shift = use_window ? int(shift) : 0;
  if (!use_window) {
    return fmha_align_head_base<HeadDimMode>(head_2d, head_size, head_row, window_offset);
  }
  head_row = 0;
  window_offset = int(window);
  // Widen the descriptor to include neighbouring heads; the copy still reads TileD columns.
  auto shape_2d = head_2d.shape();
  get<HeadDimMode>(shape_2d) = int(row_width);
  return make_tensor(row_2d.data(), make_layout(shape_2d, head_2d.stride()));
}

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_,
          class TileScheduler_,
          bool InactiveEarlyExit_ = false, bool DecodeVarLen = false>
class XeFMHAFwdKernel {

public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  using VariableLength = MHA_NAMESPACE::VariableLength;
  static constexpr bool is_var_len = MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>;
  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;
  using SubgroupLayoutQK = typename CollectiveMainloop::SubgroupLayoutQK;
  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ = decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(stride(typename CollectiveMainloop::TensorScaleV{}));
  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));
  static constexpr bool BlockScale = CollectiveMainloop::BlockScale;
  using ScaleTensors = FMHABlockScaleTensors<typename CollectiveMainloop::TensorScaleQ,
                                             typename CollectiveMainloop::TensorScaleK,
                                             typename CollectiveMainloop::TensorScaleV>;

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;

  // Tile scheduler derived types
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  static constexpr bool kPacksGqa = TileScheduler::kGqaFusion;
  static constexpr int kThreadsPerXeCore = 32;
  // Exclude multi-D-tile BlockScale tiles to avoid GRF pressure in the persistent outer loop.
  static constexpr bool kPersistentBhActive =
      TileScheduler::kPersistentBh && !is_var_len
      && (SGPerWG::value * 2 > kThreadsPerXeCore)
      && !(BlockScale && CollectiveMainloop::DTiles > 1);

  static_assert(!(BlockScale && kPacksGqa && is_var_len),
                "BlockScale with GQA-fused Q rows does not support variable-length sequences");

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));
  static constexpr bool kReducePhaseSeparate = false;

  using ElementLSE = void;

  // Per-row LSE output: only on the non-causal, non-varlen, non-packed path. Causal is
  // excluded because subgroups whose rows are all masked skip the epilogue (no LSE written).
  static constexpr bool kSupportsLSE = CollectiveEpilogue::EnableLSE && !CollectiveMainloop::CausalMask
                                    && !is_var_len && !TileScheduler::kGqaFusion
                                    && !TileScheduler::kHeadPacked;

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
  };

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0)
                                                                     : sizeof(SharedStorage);

#if INTEL_TARGET_XE35
  static constexpr bool kIndependentSubgroups =
      is_empty_v<MainloopSharedStorage> && is_empty_v<EpilogueSharedStorage>
      && !TileScheduler::kGqaFusion;
#else
  static constexpr bool kIndependentSubgroups = false;
#endif
  static constexpr bool InactiveEarlyExit = InactiveEarlyExit_;

  // Enabled only for the formats and head sizes verified so far: bf16, fp8_e4m3 and mxfp8_e4m3 (Q = K = V) at 128/256/512.
  static constexpr bool kTailFirstFormat = is_same_v<ElementQ, ElementK> && is_same_v<ElementQ, ElementV>
      && (is_same_v<ElementQ, cutlass::bfloat16_t> || is_same_v<ElementQ, cutlass::float_e4m3_t>)
      && (get<1>(TileShapeO{}) == 128 || get<1>(TileShapeO{}) == 256 || get<1>(TileShapeO{}) == 512);

  // Params::causal_tail_first moves the partial last Q tile to tile 0 (short K range) and shifts the others down.
  static constexpr bool kCausalTailFirst = CollectiveMainloop::CausalMask && kTailFirstFormat
      && !TileScheduler::kGqaFusion && !TileScheduler::kHeadPacked
      && kIndependentSubgroups && !CollectiveMainloop::BlhdGqa && !CollectiveMainloop::PagedKV;

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ *Q;
    StrideQ dQ;
    const ElementK *K;
    StrideK dK;
    const ElementV *V;
    StrideV dV;
    ElementO *O;
    StrideO dO;
    // Arguments order affects kernel-entry payload layout and instruction
    // pipeline, keep hot arguments at the front to improve performance.
    float const *descale_k = nullptr;
    float const *descale_v = nullptr;
    float const *descale_q = nullptr;
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    int group_size = 32;
    int smem_size = 0;  // SLM bytes to reserve beyond SharedStorageSize; 0 = none
    // Optional per-row log-sum-exp output, [batch][num_heads_q][seq_len_qo], base 2.
    // Requires an epilogue built with EnableLSE; nullptr skips it. Setting epilogue.lse_ptr
    // instead is equivalent; the kernel fills the layout fields from the problem shape.
    float *Lse = nullptr;
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    cutlass::KernelHardwareInfo hw_info{};
  };

  // Kernel entry point API
  struct ParamsBase {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    TileSchedulerParams scheduler;
    bool causal_tail_first = false;
  };

  struct ParamsEarlyExit : ParamsBase {
    bool single_wave;
  };
  using Params = cute::conditional_t<InactiveEarlyExit, ParamsEarlyExit, ParamsBase>;

  //
  // Methods
  //

  static Params to_underlying_arguments(Arguments const &args, void *workspace) {
    auto epilogue_args = args.epilogue;
    if constexpr (kSupportsLSE) {
      // kernel.Lse and epilogue.lse_ptr are equivalent requests (kernel.Lse wins if both are set);
      // the LSE layout always comes from the problem shape.
      float* lse = args.kernel.Lse != nullptr ? args.kernel.Lse : args.epilogue.lse_ptr;
      if (lse != nullptr) {
        epilogue_args.lse_ptr = lse;
        epilogue_args.seq_len_qo = int(args.kernel.shape.seq_len_qo);
        epilogue_args.num_heads_q = args.kernel.shape.num_heads_q;
      }
    } else {
      // LSE is unsupported here (batch-local / packed-row coordinates, or causal subgroups that
      // skip the epilogue); never let it reach the epilogue.
      epilogue_args.lse_ptr = nullptr;
    }
    auto scheduler_params = [&]() {
      if constexpr (kPersistentBhActive) {
        return TileScheduler::to_underlying_arguments(
            args.kernel.shape, args.hw_info, TileShapeO{}, args.hw_info.sm_count);
      } else {
        return TileScheduler::to_underlying_arguments(
            args.kernel.shape, args.hw_info, TileShapeO{});
      }
    }();
    ParamsBase params{args.kernel,
                      CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
                      CollectiveEpilogue::to_underlying_arguments(epilogue_args, workspace),
                      scheduler_params};
    params.causal_tail_first = use_causal_tail_first(args.kernel.shape, args.hw_info, params.scheduler);
    if constexpr (InactiveEarlyExit) {
      return ParamsEarlyExit{params, single_wave(params.scheduler, args.hw_info)};
    } else {
      return params;
    }
  }

  static int64_t grid_work_groups(TileSchedulerParams const& scheduler) {
    dim3 const grid = TileScheduler::template get_grid_shape<SGPerWG::value>(scheduler);
    return int64_t(grid.x) * grid.y * grid.z;
  }

  static int64_t resident_work_groups(cutlass::KernelHardwareInfo const& hw_info) {
    return int64_t(hw_info.sm_count) * (kThreadsPerXeCore / SGPerWG::value);
  }

  // Below kMinWaves waves the longest work-group sets the time and a full tile 0 slows it down.
  static bool use_causal_tail_first(ProblemShape const& shape, cutlass::KernelHardwareInfo const& hw_info,
                                    TileSchedulerParams const& scheduler) {
    if constexpr (!kCausalTailFirst) {
      return false;
    } else {
      constexpr int kMinWaves = 2;
      constexpr int blk_rows = get<0>(TileShapeQK{});
      constexpr int q_sg_tile = get<0>(shape_div(TileShapeQK{}, cute::shape(SubgroupLayoutQK{})));
      int const q_len = int(shape.seq_len_qo);
      int const kv_len = int(shape.seq_len_kv);
      int const cache_len = int(shape.seq_len_kv_cache);
      if (hw_info.sm_count <= 0 || cache_len != 0
          || shape.head_size_qk != get<1>(TileShapeO{}) || shape.head_size_vo != get<1>(TileShapeO{})
          || q_len <= blk_rows) {
        return false;
      }
      if (!is_var_len || shape.batch == 1) {
        if (kv_len != q_len || q_len % blk_rows == 0) {
          return false;
        }
        // Block-scaled causal prefill does not verify when the tail is not a multiple of the subgroup rows.
        if (BlockScale && (q_len % blk_rows) % q_sg_tile != 0) {
          return false;
        }
      }
      return grid_work_groups(scheduler) >= kMinWaves * resident_work_groups(hw_info);
    }
  }

  static bool single_wave(TileSchedulerParams const& scheduler, cutlass::KernelHardwareInfo const& hw_info) {
    return grid_work_groups(scheduler) <= resident_work_groups(hw_info);
  }

  CUTLASS_HOST_DEVICE
  static bool exits_inactive_early(int q_rows, bool single_wave,
                                   int total_q_rows, int64_t k_blocks_prefetch) {
    constexpr int kMinRaceFullQTiles = 3;
    constexpr int kMaxRaceKPrefetchTiles = 24;
    bool const tail_race_applies =
        total_q_rows >= kMinRaceFullQTiles * get<0>(TileShapeQK{})
        && k_blocks_prefetch <= kMaxRaceKPrefetchTiles;
    return q_rows > 0 && q_rows < get<0>(TileShapeQK{})
        && (2 * q_rows <= get<0>(TileShapeQK{})
            || (single_wave && CollectiveMainloop::kStages == 1))
        && (total_q_rows < get<0>(TileShapeQK{}) || single_wave || tail_race_applies);
  }

  static bool inactive_early_exit_applies(ProblemShape const& shape, cutlass::KernelHardwareInfo const& hw_info) {
    if constexpr (!kIndependentSubgroups || !CollectiveMainloop::CausalMask
                  || TileScheduler::kHeadPacked) {
      return false;
    } else {
      auto const scheduler = TileScheduler::to_underlying_arguments(shape, hw_info, TileShapeO{});
      // The partial tile is then tile 0 with a short K range: its inactive subgroups no longer idle through the KV.
      if (use_causal_tail_first(shape, hw_info, scheduler)) {
        return false;
      }
      int const q_len = int(shape.seq_len_qo);
      int const tail_q_rows = q_len % get<0>(TileShapeQK{});
      int64_t const kv_rows = int64_t(int(shape.seq_len_kv)) + int(shape.seq_len_kv_cache);
      int64_t const k_blocks_prefetch = cute::ceil_div(kv_rows, int(get<1>(TileShapeQK{})));
      return tail_q_rows != 0
          && exits_inactive_early(tail_q_rows, single_wave(scheduler, hw_info),
                                  q_len, k_blocks_prefetch);
    }
  }

  static bool can_implement(Arguments const &args) {
    int const seq_len_kv = int(args.kernel.shape.seq_len_kv);
    int const seq_len_kv_cache = int(args.kernel.shape.seq_len_kv_cache);
    // A head wider than the QK tile would silently drop the extra columns.
    // LSE output (requested via kernel.Lse or epilogue.lse_ptr) is only supported on the
    // non-causal, non-varlen, non-packed path.
    bool const lse_requested = args.kernel.Lse != nullptr || args.epilogue.lse_ptr != nullptr;
    bool const lse_ok = !lse_requested || kSupportsLSE;
    if constexpr (TileScheduler::kHeadPacked) {
      auto const& ps = args.kernel.shape;
      if (!TileScheduler::can_implement(ps.num_heads_q, ps.num_heads_kv)) {
        return false;
      }
    }
    int const page_size = args.mainloop.page_size;
    int64_t const seq_kv_rows = is_var_len && args.mainloop.max_seq_kv_rows > 0
      ? args.mainloop.max_seq_kv_rows
      : page_size > 0
        ? cute::ceil_div(int64_t(seq_len_kv_cache) + seq_len_kv, int64_t(page_size)) * page_size
        : int64_t(seq_len_kv_cache) + seq_len_kv;
    int64_t const kv_surface_rows = args.mainloop.page_pool_rows > 0
        ? int64_t(args.mainloop.page_pool_rows)
        : seq_kv_rows;
    // With AlignedHeadWindow the surface of a K, V, Q or O head may grow by a few rows to start on a
    // 64 B boundary (fmha_align_head_base), and the block 2D height limit applies to the grown
    // surface. Without it Q and O are not checked, as before.
    int64_t const row_growth = CollectiveMainloop::AlignedHeadWindow
        ? MHA_NAMESPACE::kAlignedHeadMaxRowOffset : 0;
    int64_t const qo_rows = CollectiveMainloop::AlignedHeadWindow
        ? int64_t(args.kernel.shape.seq_len_qo) : 0;
    return seq_len_kv >= 0
        && seq_len_kv_cache >= 0
        && seq_len_kv + seq_len_kv_cache > 0
        && kv_surface_rows + row_growth <= CollectiveMainloop::kMaxBlock2DRows
        && qo_rows + row_growth <= CollectiveMainloop::kMaxBlock2DRows
        && args.kernel.shape.head_size_qk <= CollectiveMainloop::kMaxHeadSizeQK
        && lse_ok
        && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue);
  }

  static int get_workspace_size(Arguments const &args) { return 0; }

  static cutlass::Status initialize_workspace(Arguments const &args, void *workspace = nullptr,
                                              cutlass::cudaStream_t stream = nullptr, cutlass::CudaHostAdapter *cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  Shape<int, int, int> get_sequence_length_shape(ProblemShape const& problem_shape, int const& batch) {
    int q_len = int(problem_shape.seq_len_qo);
    int kv_len = int(problem_shape.seq_len_kv);
    int cache_len = int(problem_shape.seq_len_kv_cache);
    if constexpr (is_var_len) {
      auto sequence_lengths = MHA_NAMESPACE::apply_variable_length(
          Shape<VariableLength, VariableLength, VariableLength>{
              problem_shape.seq_len_qo, problem_shape.seq_len_kv, problem_shape.seq_len_kv_cache}, batch);
      q_len = get<0>(sequence_lengths);
      kv_len = get<1>(sequence_lengths);
      cache_len = get<2>(sequence_lengths);
    }
    if constexpr (CollectiveMainloop::LocalMask) {
      fmha_window_resplit(q_len, kv_len, cache_len);
    }
    return Shape<int, int, int>{q_len, kv_len, cache_len};
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf)
  {
    if constexpr (TileScheduler::kHeadPacked) {
      run_head_packed(params, smem_buf);
    } else {
      run_tiles(params, smem_buf);
    }
  }

  CUTLASS_DEVICE
  void run_head_packed(Params const &params, char *smem_buf)
  {
    static_assert(!BlockScale, "Head-packed tiles do not support block-scaled inputs");
    static_assert(is_empty_v<MainloopSharedStorage> && is_empty_v<EpilogueSharedStorage>,
                  "Head-packed tiles need subgroups that share no SLM: they work on different heads");
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const& s = p.shape;
    float const scale_k = fmha_load_descale(p.descale_k);
    float const scale_v = fmha_load_descale(p.descale_v);
    float const scale_q = fmha_load_descale(p.descale_q);

    int thr_id = int(ThreadIdxX());
    constexpr int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    auto cS = make_identity_tensor(take<0,2>(TiledMMAQK{}.tile_mnk()));
    auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    int const q_offset_sg = group_broadcast(get_sub_group(), int(get<0>(tScS(0))), 0);

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_tile, idx_b] = tile_scheduler.get_block_coord(); // (Q,V,head tile,b)

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      MHA_ASSUME(seq_len_qo >= 0);
      MHA_ASSUME(seq_len_kv >= 0);
      MHA_ASSUME(seq_len_kv_cache >= 0);

      int const rows_per_head = tile_scheduler.rows_per_head();
      int const head_in_tile = q_offset_sg / rows_per_head;
      int const q_tile_start = blk_q * rows_per_head;
      if (q_tile_start >= seq_len_qo || (seq_len_kv + seq_len_kv_cache) == 0) continue;
      int const q_row_start = q_tile_start + q_offset_sg - head_in_tile * rows_per_head;
      int const first_head_q = head_tile * tile_scheduler.heads_per_tile();
      int const head_q = first_head_q + head_in_tile;
      int const head_kv = first_head_q / tile_scheduler.get_gqa_group_size();
      // The mainloop and epilogue see the tile as Q tile 0; this shift moves the subgroup's rows onto its positions.
      int const q_row_shift = q_row_start - q_offset_sg;

      bool compute_sg_active = true;
      if constexpr (kIndependentSubgroups) {
        compute_sg_active = q_row_start < seq_len_qo;
      }

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      int seq_len_new_wg = seq_len_kv;
      if constexpr (CollectiveMainloop::CausalMask) {
        if (seq_len_kv > 0) {
          int offset = cute::min(seq_len_qo, seq_len_kv);
          discard_seq_coord = seq_len_qo - offset;
          full_tile_offset = seq_len_kv - offset;
          int seq_coord = cute::min(seq_len_qo, q_row_start);
          if (seq_coord + q_sg_tile <= discard_seq_coord) continue;
          seq_len_new = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile);

          // Every head of the tile covers the same positions, so the tile's last subgroup row bounds its K/V reads.
          int seq_coord_wg = cute::min(seq_len_qo, q_tile_start + rows_per_head - q_sg_tile);
          seq_len_new_wg = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord_wg - discard_seq_coord) + q_sg_tile);
        }
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int k_blocks_prefetch = cute::ceil_div(seq_len_new_wg + seq_len_kv_cache, get<1>(TileShapeQK{}));
      // A sliding window starts the KV loop at the first block the tile's first row sees.
      int blk_k0 = 0;
      if constexpr (CollectiveMainloop::LocalMask) {
        int const first_pos = seq_len_kv_cache + full_tile_offset + cute::max(q_tile_start - discard_seq_coord, 0);
        blk_k0 = cute::min(
            fmha_window_first_block(params.mainloop.window_left, first_pos, get<1>(TileShapeQK{})),
            cute::max(k_blocks - 1, 0));
      }
      int kv_rows = paged_kv_rows(seq_len_kv_cache + seq_len_kv, params.mainloop.page_size);
      int kv_surface_rows = paged_kv_surface_rows(params.mainloop, kv_rows);
      int64_t offset_q = 0, offset_o = 0;
      int64_t offset_k = 0, offset_v = 0;
      int batch_dim = s.batch;
      int l_coord = idx_b;
      if constexpr (is_var_len) {
        batch_dim = 1;
        l_coord = 0;
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        if (s.qo_nhd) {
          offset_q = int64_t(qo_cumulative[idx_b]) * int64_t(get<0>(p.dQ));
          offset_o = int64_t(qo_cumulative[idx_b]) * int64_t(get<0>(p.dO));
        } else {
          offset_q = int64_t(s.num_heads_q) * s.head_size_qk * qo_cumulative[idx_b];
          offset_o = int64_t(s.num_heads_q) * s.head_size_vo * qo_cumulative[idx_b];
        }
        if (s.kv_nhd) {
          int64_t kv_begin = 0;
          if constexpr (!CollectiveMainloop::PagedKV) {
            kv_begin = int64_t(fmha_sequence_page_offset<false, true>(s, idx_b, params.mainloop.page_size))
                     * params.mainloop.page_size;
            kv_surface_rows = seq_len_kv_cache + seq_len_kv;
          } else if (params.mainloop.page_pool_rows == 0) {
            kv_begin = int64_t(fmha_sequence_page_offset<false, false>(s, idx_b, params.mainloop.page_size))
                     * params.mainloop.page_size;
          }
          offset_k = kv_begin * int64_t(get<0>(p.dK));
          offset_v = kv_begin * int64_t(get<1>(p.dV));
        } else {
          int64_t rows_before_batch = 0;
          if (!(CollectiveMainloop::PagedKV && params.mainloop.page_pool_rows > 0)) {
            rows_before_batch = int64_t(fmha_sequence_page_offset<false, false>(s, idx_b, params.mainloop.page_size))
                              * params.mainloop.page_size;
          }
          offset_k = int64_t(s.num_heads_kv) * s.head_size_qk * rows_before_batch;
          offset_v = int64_t(s.num_heads_kv) * s.head_size_vo * rows_before_batch;
        }
      } else if constexpr (!CollectiveMainloop::PagedKV) {
        // Dense K/V of one sequence: clip block loads at its end, not at the whole batch's rows.
        kv_surface_rows = seq_len_kv_cache + seq_len_kv;
        int64_t const page_row = single_page_kv_row(
            params.mainloop, idx_b, seq_len_kv_cache + seq_len_kv, kv_surface_rows);
        offset_k = page_row * int64_t(get<0>(p.dK));
        offset_v = page_row * int64_t(get<1>(p.dV));
      }

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      auto shape_K = make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      StrideQ stride_q = p.dQ;
      StrideK stride_k = p.dK;
      StrideV stride_v = p.dV;
      StrideO stride_o = p.dO;
      if constexpr (is_var_len) {
        if (!s.qo_nhd) {
          stride_q = stride(make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{}));
          stride_o = stride(make_ordered_layout(shape_O, Step<_1, _0, _2, _3>{}));
        }
        if (!s.kv_nhd) {
          stride_k = stride(make_ordered_layout(
              make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim), Step<_1, _0, _2, _3>{}));
          stride_v = stride(make_ordered_layout(
              make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim), Step<_0, _1, _2, _3>{}));
        }
      }

      Tensor Q = make_tensor(make_gmem_ptr(fmha_subbyte_aware_ptr<ElementQ>(p.Q, offset_q)), make_layout(shape_Q, stride_q));
      Tensor K = make_tensor(make_gmem_ptr(fmha_subbyte_aware_ptr<ElementK>(p.K, offset_k)), make_layout(shape_K, stride_k));
      Tensor V = make_tensor(make_gmem_ptr(fmha_subbyte_aware_ptr<ElementV>(p.V, offset_v)), make_layout(shape_V, stride_v));
      Tensor O = make_tensor(make_gmem_ptr(p.O + offset_o), make_layout(shape_O, stride_o));

      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      ScaleTensors scales = ScaleTensors::make_null();
      auto blk_qv = make_coord(0, blk_v);

      mainloop.template operator()<false, TileScheduler::kDisablePrefetchV,
          /*MaskInvalidV=*/false, /*SubgroupBarrier=*/CollectiveMainloop::CausalMask,
          /*InactiveEarlyExit=*/false, /*ShiftQRows=*/true>(
               slice_2d_wide(Q, head_q, l_coord),
               slice_2d_wide(K, head_kv, l_coord),
               slice_2d_wide(V, head_kv, l_coord),
               tArA, tA_max, tA_sum,
               blk_qv, blk_k0, k_blocks, k_blocks, k_blocks_prefetch,
               thr_id, seq_len, seq_len_kv_cache, idx_b,
               full_tile_offset, discard_seq_coord,
               q_row_shift, 1, 0,
               scale_k, scale_v, scale_q,
               scales.Q(_,_,head_q,l_coord),
               scales.K(_,_,head_kv,l_coord),
               scales.V(_,_,head_kv,l_coord),
               compute_sg_active);

      if constexpr (kIndependentSubgroups) {
        if (!compute_sg_active) continue;
      }

      epilogue.template operator()<true>(slice_2d_wide(O, head_q, l_coord),
                                         tArA, tA_max, tA_sum,
                                         blk_qv, thr_id, head_q, idx_b, scale_v,
                                         /*head_window=*/{}, q_row_shift);
    }
  }

  CUTLASS_DEVICE
  void run_tiles(Params const &params, char *smem_buf)
  {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;
    float const scale_k = fmha_load_descale(p.descale_k);
    float const scale_v = fmha_load_descale(p.descale_v);
    float const scale_q = fmha_load_descale(p.descale_q);

    int thr_id = int(ThreadIdxX());
    constexpr int blk_rows = get<0>(TileShapeQK{});
    constexpr int q_sg_tile = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})));

    TileScheduler tile_scheduler{params.scheduler};

    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, head_q, idx_b] = tile_scheduler.get_block_coord(); // (Q,V,h,b)
      auto blk_qv = make_coord(kCausalTailFirst ? 0 : int(blk_q), int(blk_v));
      int head = tile_scheduler.divide_head_group(head_q);

      auto sequence_length_shape = get_sequence_length_shape(s, idx_b);
      auto [seq_len_qo, seq_len_kv, seq_len_kv_cache] = sequence_length_shape;
      MHA_ASSUME(seq_len_qo >= 0);
      MHA_ASSUME(seq_len_kv >= 0);
      MHA_ASSUME(seq_len_kv_cache >= 0);
      int q_rows = seq_len_qo;
      if constexpr (TileScheduler::kGqaFusion) {
        q_rows *= head_group_q;
      }
      if (blk_q * blk_rows >= q_rows) continue;

      // Q rows [q_tile_start, q_tile_end) of this tile; q_tile_rows is its height before clipping at q_rows.
      int q_tile_start = blk_q * blk_rows;
      int q_tile_rows = blk_rows;
      if constexpr (kCausalTailFirst) {
        bool tail_first = params.causal_tail_first;
        if constexpr (is_var_len) {
          int const rem = q_rows % blk_rows;
          tail_first = tail_first && seq_len_kv_cache == 0 && seq_len_kv == seq_len_qo
              && q_rows > blk_rows && rem != 0
              && (!BlockScale || rem % q_sg_tile == 0);
        }
        if (tail_first) {
          int const lead_rows = cute::ceil_div(q_rows % blk_rows, q_sg_tile) * q_sg_tile;
          q_tile_start = blk_q == 0 ? 0 : lead_rows + (blk_q - 1) * blk_rows;
          if (blk_q == 0) {
            q_tile_rows = lead_rows;
          }
        }
      }
      int const q_tile_end = cute::min(q_tile_start + q_tile_rows, q_rows);
      int const q_row_shift = kCausalTailFirst ? q_tile_start : 0;

      int discard_seq_coord = 0;
      int full_tile_offset = 0;
      int seq_len_new = seq_len_kv;
      int seq_len_new_wg = seq_len_kv;

      int q_offset_sg = 0;
      if constexpr ((CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion)
                    || kIndependentSubgroups) {
        auto cS = make_identity_tensor(take<0,2>(TiledMMAQK{}.tile_mnk()));
        auto tScS = TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
        auto q_offset_wi = get<0>(tScS(0));
        q_offset_sg = group_broadcast(sycl::ext::oneapi::this_work_item::get_sub_group(), q_offset_wi, 0);
      }
      bool compute_sg_active = true;
#if INTEL_TARGET_XE35
      if constexpr (kIndependentSubgroups) {
        compute_sg_active = q_tile_start + q_offset_sg < q_tile_end;
      }
#endif

      if constexpr (CollectiveMainloop::CausalMask && !TileScheduler::kGqaFusion) {
        if (seq_len_kv > 0) {
          int offset = cute::min(seq_len_qo, seq_len_kv);
          discard_seq_coord = seq_len_qo - offset;
          full_tile_offset = seq_len_kv - offset;
          int seq_coord = cute::min(seq_len_qo, (q_tile_start + q_offset_sg));
          // Skip only when the whole subgroup Q-tile lies below the causal cutoff.
          // Comparing the subgroup's first row alone would drop a subgroup that
          // straddles discard_seq_coord, zeroing its valid rows.
          if (seq_coord + q_sg_tile <= discard_seq_coord) continue;
          seq_len_new = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord - discard_seq_coord) + q_sg_tile);

          int q_offset_sg_max = q_tile_rows - q_sg_tile;
          int seq_coord_wg = cute::min(seq_len_qo, (q_tile_start + q_offset_sg_max));
          seq_len_new_wg = cute::min(seq_len_kv,
              full_tile_offset + cute::min(seq_len_kv, seq_coord_wg - discard_seq_coord) + q_sg_tile);
        }
      }
      const int seq_len = seq_len_new + seq_len_kv_cache;
      int k_blocks = cute::ceil_div(seq_len, get<1>(TileShapeQK{}));
      int k_blocks_prefetch = cute::ceil_div(seq_len_new_wg + seq_len_kv_cache, get<1>(TileShapeQK{}));
      int kv_rows = paged_kv_rows(seq_len_kv_cache + seq_len_kv, params.mainloop.page_size);

      // A sliding window starts the KV loop at the first block the tile's first row sees.
      int blk_k0 = 0;
      if constexpr (CollectiveMainloop::LocalMask && !TileScheduler::kGqaFusion) {
        int const first_pos = seq_len_kv_cache + full_tile_offset + cute::max(q_tile_start - discard_seq_coord, 0);
        blk_k0 = cute::min(
            fmha_window_first_block(params.mainloop.window_left, first_pos, get<1>(TileShapeQK{})),
            cute::max(k_blocks - 1, 0));
      }

      int64_t offset_q = 0, offset_o = 0;
      int64_t offset_k = 0, offset_v = 0;
      int batch_dim = s.batch;
      int l_coord = idx_b;
      int kv_surface_rows = paged_kv_surface_rows(params.mainloop, kv_rows);
      if constexpr (is_var_len) {
        constexpr bool kPowerOfTwoPageDivision = DecodeVarLen && CollectiveMainloop::PagedKV;
        batch_dim = 1;
        l_coord = 0;
        auto qo_cumulative = s.seq_len_qo.cumulative_length;
        if (s.qo_nhd) {
          offset_q = int64_t(qo_cumulative[idx_b]) * int64_t(get<0>(p.dQ));
          offset_o = int64_t(qo_cumulative[idx_b]) * int64_t(get<0>(p.dO));
        } else {
          offset_q = int64_t(s.num_heads_q) * s.head_size_qk * qo_cumulative[idx_b];
          offset_o = int64_t(s.num_heads_q) * s.head_size_vo * qo_cumulative[idx_b];
        }
        if (DecodeVarLen && !CollectiveMainloop::PagedKV
            && params.mainloop.ptr_page_table != nullptr && params.mainloop.page_pool_rows > 0) {
          // Single-page varlen KV from a caller page pool: each sequence fits in one physical page.
          int64_t const page_row = single_page_kv_row(
              params.mainloop, idx_b, seq_len_kv_cache + seq_len_kv, kv_surface_rows);
          offset_k = page_row * int64_t(get<0>(p.dK));
          offset_v = page_row * int64_t(get<1>(p.dV));
        } else if (s.kv_nhd) {
          // Pool-wide page ids address paged K/V from row 0.
          int64_t kv_begin = 0;
          if constexpr (!CollectiveMainloop::PagedKV) {
            // K/V are padded to whole pages like the HND surfaces: sequence b starts after the
            // pages of sequences 0..b-1, not after their packed lengths. A shift replaces the
            // division per previous sequence, which dominates the loop for large batches.
            kv_begin = int64_t(fmha_sequence_page_offset<DecodeVarLen, true>(s, idx_b, params.mainloop.page_size))
                     * params.mainloop.page_size;
            // Clip block loads at the sequence end instead of reading the next sequence.
            kv_surface_rows = seq_len_kv_cache + seq_len_kv;
          } else if (params.mainloop.page_pool_rows == 0) {
            // Sequence-local page ids: the pages of sequence b follow those of sequences 0..b-1.
            kv_begin = int64_t(fmha_sequence_page_offset<DecodeVarLen, kPowerOfTwoPageDivision>(
                                   s, idx_b, params.mainloop.page_size))
                     * params.mainloop.page_size;
          }
          offset_k = kv_begin * int64_t(get<0>(p.dK));
          offset_v = kv_begin * int64_t(get<1>(p.dV));
        } else {
          // Per-sequence HND surfaces follow each other; pool-wide page ids address one head-major
          // page pool from row 0.
          int64_t rows_before_batch = 0;
          if (!(CollectiveMainloop::PagedKV && params.mainloop.page_pool_rows > 0)) {
            rows_before_batch = int64_t(fmha_sequence_page_offset<DecodeVarLen, kPowerOfTwoPageDivision>(
                                            s, idx_b, params.mainloop.page_size))
                              * params.mainloop.page_size;
          }
          offset_k = s.num_heads_kv * s.head_size_qk * rows_before_batch;
          offset_v = s.num_heads_kv * s.head_size_vo * rows_before_batch;
          if constexpr (DecodeVarLen && !CollectiveMainloop::PagedKV) {
            // Clip block loads at the sequence end so unmasked non-paged V loads do not
            // read padding rows past seq_len while keeping the page-padded head stride below.
            kv_surface_rows = seq_len_kv_cache + seq_len_kv;
          }
        }
      } else if constexpr (!CollectiveMainloop::PagedKV) {
        // Dense K/V of one sequence: clip block loads at its end, not at the whole batch's rows.
        kv_surface_rows = seq_len_kv_cache + seq_len_kv;
        int64_t const page_row = single_page_kv_row(
            params.mainloop, idx_b, seq_len_kv_cache + seq_len_kv, kv_surface_rows);
        offset_k = page_row * int64_t(get<0>(p.dK));
        offset_v = page_row * int64_t(get<1>(p.dV));
      }

      auto shape_Q = make_shape(seq_len_qo, s.head_size_qk, s.num_heads_q, batch_dim);
      auto shape_K = make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim);
      auto shape_O = make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, batch_dim);

      auto dcQ = fmha_subbyte_aware_ptr<ElementQ>(p.Q, offset_q);
      auto dcK = fmha_subbyte_aware_ptr<ElementK>(p.K, offset_k);
      auto dcV = fmha_subbyte_aware_ptr<ElementV>(p.V, offset_v);
      auto ptrO = p.O + offset_o;

      StrideQ stride_q = p.dQ;
      StrideK stride_k = p.dK;
      StrideV stride_v = p.dV;
      StrideO stride_o = p.dO;
      if constexpr (is_var_len) {
        // NHD tensors keep their runtime strides; HND ones are packed per sequence.
        if (!s.qo_nhd) {
          stride_q = stride(make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{}));
          stride_o = stride(make_ordered_layout(shape_O, Step<_1, _0, _2, _3>{}));
        }
        if (!s.kv_nhd && !(DecodeVarLen && !CollectiveMainloop::PagedKV
                           && params.mainloop.ptr_page_table != nullptr
                           && params.mainloop.page_pool_rows > 0)) {
          int const kv_stride_rows = (DecodeVarLen && !CollectiveMainloop::PagedKV)
                                   ? kv_rows : kv_surface_rows;
          stride_k = stride(make_ordered_layout(
              make_shape(kv_stride_rows, s.head_size_qk, s.num_heads_kv, batch_dim), Step<_1, _0, _2, _3>{}));
          stride_v = stride(make_ordered_layout(
              make_shape(s.head_size_vo, kv_stride_rows, s.num_heads_kv, batch_dim), Step<_0, _1, _2, _3>{}));
        }
      }

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, stride_q));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, stride_k));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, stride_v));
      Tensor O = make_tensor(make_gmem_ptr(ptrO), make_layout(shape_O, stride_o));

      // O accumulator types
      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum;

      // Main loop
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      constexpr bool kGqaFusion = TileScheduler::kGqaFusion;
      constexpr bool kDisablePrefetchV = TileScheduler::kDisablePrefetchV;
      constexpr bool kDisableKVPrefetch = TileScheduler::kDisableKVPrefetch;

      [[maybe_unused]] ScaleTensors scales = ScaleTensors::make_null();
      if constexpr (BlockScale) {
        int64_t offset_scaleQ = 0, offset_scaleK = 0, offset_scaleV = 0;
        if constexpr (is_var_len) {
          int scale_d = cute::ceil_div(s.head_size_qk, p.group_size);
          offset_scaleQ = int64_t(s.num_heads_q) * scale_d * s.seq_len_qo.cumulative_length[idx_b];
          int64_t rows_before_batch = 0;
          if (!(CollectiveMainloop::PagedKV && params.mainloop.page_pool_rows > 0)) {
            rows_before_batch = int64_t(fmha_sequence_page_offset(s, idx_b, params.mainloop.page_size))
                              * params.mainloop.page_size;
          }
          offset_scaleK = int64_t(s.num_heads_kv) * scale_d * rows_before_batch;
          offset_scaleV = int64_t(s.num_heads_kv) * s.head_size_vo * cute::ceil_div(rows_before_batch, int64_t(p.group_size));
        }
        int const kv_scale_rows = is_var_len
            ? fmha_scale_kv_rows((CollectiveMainloop::PagedKV && params.mainloop.page_pool_rows > 0)
                                 ? params.mainloop.page_pool_rows : kv_rows)
            : blockscale_kv_rows(p, params.mainloop, kv_rows);
        scales = make_blockscale_tensors<is_var_len>(
            p,
            fmha_scaleq_rows(kGqaFusion, int(seq_len_qo), head_group_q),
            kGqaFusion ? s.num_heads_kv : s.num_heads_q,
            kv_scale_rows,
            batch_dim,
            offset_scaleQ, offset_scaleK, offset_scaleV);
      }

      if constexpr (kGqaFusion) {
        const int head_kv = head;
        const int g = tile_scheduler.get_gqa_group_size();

        const int q_len = seq_len_qo;
        const int total_rows = g * q_len;

        int fusion_seq_len          = seq_len;
        int fusion_k_blocks         = k_blocks;
        int fusion_full_tile_offset = full_tile_offset;
        int fusion_discard          = discard_seq_coord;
        int gqa_row_pos_div         = 1;
        int gqa_row_pos_mod         = 0;
        [[maybe_unused]] const FmhaBlhdGqaRows q_rows = fmha_blhd_gqa_rows(
            g, q_len, int(stride<0>(Q.layout())), int(stride<2>(Q.layout())));
        if constexpr (CollectiveMainloop::BlhdGqa && BlockScale && !CollectiveMainloop::F8kvF16mma) {
          gqa_row_pos_div = q_rows.pos_div;
          gqa_row_pos_mod = q_rows.pos_mod;
        }
        if constexpr (CollectiveMainloop::CausalMask) {
          if constexpr (CollectiveMainloop::BlhdGqa) {
            gqa_row_pos_div = q_rows.pos_div;
            gqa_row_pos_mod = q_rows.pos_mod;
          } else {
            gqa_row_pos_mod = q_len;
          }
          fusion_seq_len          = seq_len_kv_cache + seq_len_kv;
          fusion_full_tile_offset = seq_len_kv - cute::min(q_len, seq_len_kv);
          fusion_discard          = 0;
          fusion_k_blocks = cute::ceil_div(fusion_seq_len, get<1>(TileShapeQK{}));
          if constexpr (CollectiveMainloop::LocalMask) {
            // Queries beyond the new KV rows have no position: they are discarded, as on the other paths.
            fusion_discard = q_len - cute::min(q_len, seq_len_kv);
          }
        }

        // Packed rows wrap through the positions, so the window starts at the first position's.
        int fusion_blk_k0 = 0;
        if constexpr (CollectiveMainloop::LocalMask) {
          fusion_blk_k0 = cute::min(
              fmha_window_first_block(params.mainloop.window_left,
                                      seq_len_kv_cache + fusion_full_tile_offset, get<1>(TileShapeQK{})),
              cute::max(fusion_k_blocks - 1, 0));
        }
        const int idx_b_l = l_coord;
        const int64_t q_group_off = int64_t(head_kv) * g * stride<2>(Q.layout());
        const int64_t o_group_off = int64_t(head_kv) * g * stride<2>(O.layout());
        const int64_t q_offset = int64_t(idx_b_l) * stride<3>(Q.layout()) + q_group_off;
        AlignedHeadWindowOffsets q_window;
        auto q_view = [&]() {
          if constexpr (CollectiveMainloop::BlhdGqa) {
            return fmha_blhd_gqa_view(Q.data() + q_offset, q_rows, int(s.head_size_qk),
                                      stride<1>(Q.layout()));
          } else {
            auto view = make_tensor(
                Q.data() + q_offset,
                make_layout(make_shape(total_rows, int(s.head_size_qk)),
                            make_stride(int(stride<0>(Q.layout())), stride<1>(Q.layout()))));
            // Block 2D needs a 64 B base (e.g. FP8 head size 96 puts odd heads at 32 B).
            return fmha_align_head_base<1>(view, int(s.head_size_qk), q_window.q_row_offset,
                                           q_window.q_head_offset);
          }
        }();
        const int64_t o_offset = int64_t(idx_b_l) * stride<3>(O.layout()) + o_group_off;
        auto o_view = [&]() {
          if constexpr (CollectiveMainloop::BlhdGqa) {
            return fmha_blhd_gqa_view(
                O.data() + o_offset,
                fmha_blhd_gqa_rows(g, q_len, int(stride<0>(O.layout())), int(stride<2>(O.layout()))),
                int(s.head_size_vo), stride<1>(O.layout()));
          } else {
            return make_tensor(
                O.data() + o_offset,
                make_layout(make_shape(total_rows, int(s.head_size_vo)),
                            make_stride(int(stride<0>(O.layout())), stride<1>(O.layout()))));
          }
        }();

        mainloop.template operator()<kDisableKVPrefetch, kDisablePrefetchV,
                /*MaskInvalidV=*/(DecodeVarLen && CollectiveMainloop::PagedKV)>(
                q_view,
                slice_2d_wide(K, head_kv, idx_b_l),
                slice_2d_wide(V, head_kv, idx_b_l),
                tArA, tA_max, tA_sum,
                blk_qv, fusion_blk_k0, fusion_k_blocks, fusion_k_blocks, fusion_k_blocks,
                thr_id,
                fusion_seq_len, seq_len_kv_cache, idx_b,
                fusion_full_tile_offset, fusion_discard,
                0, gqa_row_pos_div, gqa_row_pos_mod,
                scale_k, scale_v, scale_q,
                scales.Q(_,_,head_kv,idx_b_l),
                scales.K(_,_,head_kv,idx_b_l),
                scales.V(_,_,head_kv,idx_b_l),
                /*compute_sg_active=*/true,
                q_window);

        if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
          sycl::group_barrier(get_work_group<3>());
        }

        epilogue(o_view,
                tArA, tA_max, tA_sum,
                blk_qv, thr_id, head_kv * g, idx_b, scale_v);
        if constexpr (kPersistentBhActive) {
          if constexpr (!is_empty_v<MainloopSharedStorage> || !is_empty_v<EpilogueSharedStorage>) {
            if (tile_scheduler.has_next()) {
              sycl::group_barrier(get_work_group<3>());
            }
          }
        } else {
          return;
        }
      } else {
        // Coordinate mappings are documented with AlignedHeadWindowOffsets.
        AlignedHeadWindowOffsets head_window;
        auto K_2D = [&]() {
          if constexpr (CollectiveMainloop::AlignedHeadWindow) {
            // Q is read in the K window's columns.
            return fmha_aligned_head_window<CollectiveMainloop::kMaxHeadSizeQK, 1>(
                K, head, l_coord, s.num_heads_kv, s.head_size_qk,
                head_window.k_row_offset, head_window.k_d_offset,
                head_window.k_shift);
          } else {
            return slice_2d_wide(K, head, l_coord);
          }
        }();
        auto V_2D = [&]() {
          if constexpr (CollectiveMainloop::AlignedHeadWindow) {
            return fmha_aligned_head_window<CollectiveMainloop::VTiles * CollectiveMainloop::BLK_V, 0>(
                V, head, l_coord, s.num_heads_kv, s.head_size_vo,
                head_window.v_row_offset, head_window.v_d_offset,
                head_window.v_shift);
          } else {
            return slice_2d_wide(V, head, l_coord);
          }
        }();
        // Sliced outside the lambdas: a lambda may not capture the structured binding head_q in C++17.
        auto Q_head = slice_2d_wide(Q, head_q, l_coord);
        auto O_head = slice_2d_wide(O, head_q, l_coord);
        auto Q_2D = [&]() {
          if constexpr (CollectiveMainloop::AlignedHeadWindow) {
            return fmha_align_head_base<1>(Q_head, s.head_size_qk, head_window.q_row_offset,
                                           head_window.q_head_offset);
          } else {
            return Q_head;
          }
        }();
        auto O_2D = [&]() {
          if constexpr (CollectiveMainloop::AlignedHeadWindow) {
            return fmha_align_head_base<1>(O_head, s.head_size_vo, head_window.o_row_offset,
                                           head_window.o_d_offset);
          } else {
            return O_head;
          }
        }();

        using InactivePrefetch = typename CollectiveMainloop::InactivePrefetch;
        InactivePrefetch inactive_prefetch = InactivePrefetch::Barrier;
        if constexpr (InactiveEarlyExit) {
          int const q_rows_in_tile = q_tile_end - q_tile_start;
          if (exits_inactive_early(q_rows_in_tile, params.single_wave, q_rows, k_blocks_prefetch)) {
            inactive_prefetch = params.single_wave ? InactivePrefetch::Paced : InactivePrefetch::Race;
          }
        }

        mainloop.template operator()<false, kDisablePrefetchV,
            /*MaskInvalidV=*/(DecodeVarLen && CollectiveMainloop::PagedKV),
            /*SubgroupBarrier=*/(CollectiveMainloop::CausalMask && CollectiveMainloop::ATOM_Q > 1),
            InactiveEarlyExit, /*ShiftQRows=*/kCausalTailFirst>(
            Q_2D,
            K_2D,
            V_2D,
            tArA, tA_max, tA_sum,
            blk_qv, blk_k0, k_blocks, k_blocks, k_blocks_prefetch,
            thr_id, seq_len, seq_len_kv_cache, idx_b,
            full_tile_offset, discard_seq_coord,
            q_row_shift, 1, 0,
            scale_k, scale_v, scale_q,
            scales.Q(_,_,head_q,l_coord),
            scales.K(_,_,head,l_coord),
            scales.V(_,_,head,l_coord),
            compute_sg_active,
            head_window,
            /*kv_shared_across_wgs=*/false,
            inactive_prefetch);

        if constexpr (kIndependentSubgroups) {
          if (!compute_sg_active) continue;
        }

        if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
          sycl::group_barrier(get_work_group<3>());
        }

        // Epilogue
        epilogue.template operator()<kCausalTailFirst>(O_2D,
                 tArA, tA_max, tA_sum,
                 blk_qv, thr_id, head_q, idx_b, scale_v, head_window,
                 q_row_shift);
      }
    }
  }
};

template <class ProblemShape_, class CollectiveMainloop_, class CollectiveEpilogue_,
          class CollectiveEpilogueSplit_, class TileScheduler_,
          bool DisableKVPrefetch_ = false>
class XeFMHAFwdDynamicSplitKernel {

public:
  //
  // Type Aliases
  //
  using ProblemShape = ProblemShape_;
  static constexpr bool is_var_len =
      MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>;

  // Mainloop derived types
  using CollectiveMainloop = CollectiveMainloop_;
  using MainloopArguments = typename CollectiveMainloop::Arguments;
  using MainloopParams = typename CollectiveMainloop::Params;

  using TiledMMAQK = typename CollectiveMainloop::TiledMMAQK;
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapeQK = typename CollectiveMainloop::TileShapeQK;
  using TileShapePV = typename CollectiveMainloop::TileShapePV;

  using ElementQ = typename CollectiveMainloop::TensorQ::element_type;
  using ElementK = typename CollectiveMainloop::TensorK::element_type;
  using ElementV = typename CollectiveMainloop::TensorV::element_type;
  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;

  using StrideQ = decltype(stride(typename CollectiveMainloop::TensorQ{}));
  using StrideK = decltype(stride(typename CollectiveMainloop::TensorK{}));
  using StrideV = decltype(stride(typename CollectiveMainloop::TensorV{}));
  using StrideScaleQ = decltype(stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(stride(typename CollectiveMainloop::TensorScaleV{}));

  using SGPerWG = typename CollectiveMainloop::SGPerWG;

  using FragA = typename CollectiveMainloop::FragA;
  using SingleFragA = typename CollectiveMainloop::SingleFragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using FragSPartialRow = typename CollectiveMainloop::FragSPartialRow;
  // element dtype for MmaPV results
  using ElementA = typename CollectiveMainloop::ElementA;

  // Tile scheduler derived types
  static_assert(is_same_v<TileScheduler_, XeFHMAIndividualPersistentTileScheduler>);
  using TileScheduler = TileScheduler_;
  using TileSchedulerParams = typename TileScheduler::Params;

  // Epilogue derived types
  using CollectiveEpilogue = CollectiveEpilogue_;
  using EpilogueArguments = typename CollectiveEpilogue::Arguments;
  using EpilogueParams = typename CollectiveEpilogue::Params;
  using CollectiveEpilogueSplit = CollectiveEpilogueSplit_;
  using SplitEpilogueArguments = typename CollectiveEpilogueSplit::Arguments;
  using SplitEpilogueParams = typename CollectiveEpilogueSplit::Params;

  using TileShapeO = typename CollectiveEpilogue::TileShapeO;
  using ElementO = typename CollectiveEpilogue::TensorO::element_type;
  using StrideO = decltype(stride(typename CollectiveEpilogue::TensorO{}));
  using ElementPartialO = typename CollectiveEpilogueSplit::TensorO::element_type;
  using StridePartialO = decltype(stride(typename CollectiveEpilogueSplit::TensorO{}));
  using ElementLSE = typename CollectiveEpilogueSplit::ElementLSE;
  static_assert(is_same_v<TileShapeO, typename CollectiveEpilogueSplit::TileShapeO>,
                "Final and split epilogues require the same output tile shape");
  static_assert(is_same_v<StrideO, StridePartialO>,
                "Final and split outputs require the same stride type");
  static_assert(!is_void_v<ElementLSE>,
                "XeFMHAFwdDynamicSplitKernel requires a split-capable epilogue");

  // Kernel level shared memory storage
  using MainloopSharedStorage = typename CollectiveMainloop::SharedStorage;
  using EpilogueSharedStorage = typename CollectiveEpilogue::SharedStorage;
  using SplitEpilogueSharedStorage = typename CollectiveEpilogueSplit::SharedStorage;
  union SharedStorage {
    MainloopSharedStorage mainloop;
    EpilogueSharedStorage epilogue;
    SplitEpilogueSharedStorage split_epilogue;
  };

  static constexpr bool BlockScale = CollectiveMainloop::BlockScale;
  using ScaleTensors = FMHABlockScaleTensors<typename CollectiveMainloop::TensorScaleQ,
                                             typename CollectiveMainloop::TensorScaleK,
                                             typename CollectiveMainloop::TensorScaleV>;

  static constexpr bool kPacksGqa = true;

  static constexpr int SharedStorageSize = is_empty_v<SharedStorage> ? size_t(0)
                                                                     : sizeof(SharedStorage);
  CUTLASS_HOST_DEVICE
  static auto sequence_lengths(ProblemShape const& shape, int batch) {
    return fmha_sequence_lengths(shape, batch);
  }

  // Device side arguments
  struct KernelArguments {
    ProblemShape shape;
    const ElementQ *Q;
    StrideQ dQ;
    const ElementK *K;
    StrideK dK;
    const ElementV *V;
    StrideV dV;
    ElementO *O;
    StrideO dO;
    float const *descale_k = nullptr;
    float const *descale_v = nullptr;
    float const *descale_q = nullptr;
    const ElementScale *scaleQ = nullptr;
    StrideScaleQ dScaleQ{};
    const ElementScale *scaleK = nullptr;
    StrideScaleK dScaleK{};
    const ElementScale *scaleV = nullptr;
    StrideScaleV dScaleV{};
    int group_size = 32;
    int smem_size = 0;  // SLM bytes to reserve beyond SharedStorageSize; 0 = none
  };
  using KernelParams = KernelArguments;

  struct Arguments {
    KernelArguments kernel{};
    MainloopArguments mainloop{};
    EpilogueArguments epilogue{};
    cutlass::KernelHardwareInfo hw_info{};
    // Split-K saturation core count
    int saturation_cores_hint = 0;
    SplitEpilogueArguments split_epilogue{};
  };

  // Kernel entry point API
  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    EpilogueParams epilogue;
    SplitEpilogueParams split_epilogue;
    TileSchedulerParams scheduler;
    ElementPartialO *partial_output_ptr = nullptr;
    ElementLSE *exp_sums_ptr = nullptr;
    ElementLSE *max_logits_ptr = nullptr;
    int num_partitions = 1;
  };

  //
  // Methods
  //

  // KV blocks of the longest sequence; a sliding window bounds them by its own width.
  static int get_local_k_blocks(ProblemShape const& shape, int window_left) {
    constexpr int kv_tile_size = int(get<1>(TileShapeQK{}));
    int blocks = cute::ceil_div(int(shape.seq_len_kv_cache) + int(shape.seq_len_kv), kv_tile_size);
    if constexpr (CollectiveMainloop::LocalMask) {
      blocks = fmha_window_max_blocks(window_left, int(shape.seq_len_qo), blocks, kv_tile_size);
    }
    return blocks;
  }

  static bool has_split_partitions(TileSchedulerParams const& scheduler) {
    return scheduler.num_partitions > 1;
  }

  static size_t partial_output_elements(ProblemShape const& shape, int num_partitions) {
    return size_t(shape.batch) * shape.num_heads_q * int(shape.seq_len_qo) * int(shape.head_size_vo) * num_partitions;
  }

  static size_t stats_elements(ProblemShape const& shape, int num_partitions) {
    return size_t(shape.batch) * shape.num_heads_q * int(shape.seq_len_qo) * num_partitions;
  }

  static size_t align_up(size_t size, size_t alignment) {
    return ((size + alignment - 1) / alignment) * alignment;
  }

  static Params to_underlying_arguments(Arguments const &args, void *workspace) {
    int local_k_blocks = get_local_k_blocks(args.kernel.shape, args.mainloop.window_left);
    auto scheduler = TileScheduler::to_underlying_arguments(
      args.kernel.shape, args.hw_info, TileShapeO{},
      args.saturation_cores_hint, local_k_blocks);
    int num_partitions = scheduler.num_partitions;
    ElementPartialO *partial_output_ptr = nullptr;
    ElementLSE *exp_sums_ptr = nullptr;
    ElementLSE *max_logits_ptr = nullptr;
    if (workspace != nullptr) {
      auto workspace_ptr = reinterpret_cast<uint8_t *>(workspace);
      size_t partial_bytes = partial_output_elements(args.kernel.shape, num_partitions) * sizeof(ElementPartialO);
      size_t stats_offset = align_up(partial_bytes, alignof(ElementLSE));
      size_t stats_bytes = stats_elements(args.kernel.shape, num_partitions) * sizeof(ElementLSE);
      partial_output_ptr = reinterpret_cast<ElementPartialO *>(workspace_ptr);
      exp_sums_ptr = reinterpret_cast<ElementLSE *>(workspace_ptr + stats_offset);
      max_logits_ptr = reinterpret_cast<ElementLSE *>(workspace_ptr + stats_offset + stats_bytes);
    }
    // LSE output is not supported on the split-KV kernel (packed GQA rows, multi-partition
    // reduction); never let a request reach the epilogue, even if can_implement was skipped.
    auto epilogue_args = args.epilogue;
    epilogue_args.lse_ptr = nullptr;
    return {args.kernel,
            CollectiveMainloop::to_underlying_arguments(args.mainloop, workspace),
            CollectiveEpilogue::to_underlying_arguments(epilogue_args, workspace),
            CollectiveEpilogueSplit::to_underlying_arguments(args.split_epilogue, workspace),
            scheduler,
            partial_output_ptr, exp_sums_ptr, max_logits_ptr, num_partitions
          };
  }

  static bool can_implement(Arguments const &args) {
    int const seq_len_kv = int(args.kernel.shape.seq_len_kv);
    int const seq_len_kv_cache = int(args.kernel.shape.seq_len_kv_cache);
    // A head wider than the QK tile would silently drop the extra columns.
    int const page_size = args.mainloop.page_size;
    int64_t const seq_kv_rows = is_var_len && args.mainloop.max_seq_kv_rows > 0
      ? args.mainloop.max_seq_kv_rows
      : page_size > 0
        ? cute::ceil_div(int64_t(seq_len_kv_cache) + seq_len_kv, int64_t(page_size)) * page_size
        : int64_t(seq_len_kv_cache) + seq_len_kv;
    int64_t const kv_surface_rows = args.mainloop.page_pool_rows > 0
        ? int64_t(args.mainloop.page_pool_rows)
        : seq_kv_rows;
    return seq_len_kv >= 0
        && seq_len_kv_cache >= 0
        && seq_len_kv + seq_len_kv_cache > 0
        && kv_surface_rows <= CollectiveMainloop::kMaxBlock2DRows
        && args.kernel.shape.head_size_qk <= CollectiveMainloop::kMaxHeadSizeQK
        && int(args.kernel.shape.head_size_vo) > 0
        && int(args.kernel.shape.head_size_vo) % int(get<1>(TileShapeO{})) == 0
        && CollectiveMainloop::can_implement(args.mainloop)
        && CollectiveEpilogue::can_implement(args.epilogue)
        && args.epilogue.lse_ptr == nullptr  // LSE output is not supported on the split-KV kernel
        && CollectiveEpilogueSplit::can_implement(args.split_epilogue);
  }

  static size_t get_workspace_size(Arguments const &args) {
    int local_k_blocks = get_local_k_blocks(args.kernel.shape, args.mainloop.window_left);
    auto scheduler = TileScheduler::to_underlying_arguments(
      args.kernel.shape, args.hw_info, TileShapeO{},
      args.saturation_cores_hint, local_k_blocks);
    if (!has_split_partitions(scheduler)) {
      return 0;
    }

    int num_partitions = scheduler.num_partitions;
    size_t partial_bytes = partial_output_elements(args.kernel.shape, num_partitions) * sizeof(ElementPartialO);
    size_t stats_offset = align_up(partial_bytes, alignof(ElementLSE));
    return stats_offset + 2 * stats_elements(args.kernel.shape, num_partitions) * sizeof(ElementLSE);
  }

  static cutlass::Status initialize_workspace(Arguments const &args, void *workspace = nullptr,
                                              cutlass::cudaStream_t stream = nullptr, cutlass::CudaHostAdapter *cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }

  static dim3 get_grid_shape(Params const &params) {
    return TileScheduler::template get_grid_shape<SGPerWG::value>(params.scheduler);
  }

  static dim3 get_block_shape() { return dim3(SGPerWG::value * intel::sg_size, 1, 1); }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf)
  {
    using namespace sycl::ext::oneapi::this_work_item;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage *>(smem_buf);

    auto &p = params.kernel;
    ProblemShape const& s = p.shape;
    int head_group_q = s.num_heads_q / s.num_heads_kv;
    float const scale_k = fmha_load_descale(p.descale_k);
    float const scale_v = fmha_load_descale(p.descale_v);
    float const scale_q = fmha_load_descale(p.descale_q);
    int const seq_len_qo = int(s.seq_len_qo);
    int const seq_len_kv = int(s.seq_len_kv);
    int const seq_len_kv_cache = int(s.seq_len_kv_cache);
    MHA_ASSUME(seq_len_qo >= 0);
    MHA_ASSUME(seq_len_kv >= 0);
    MHA_ASSUME(seq_len_kv_cache >= 0);

    int thr_id = int(ThreadIdxX());
    constexpr int kv_tile_size = get<1>(TileShapeQK{});
    int num_partitions = params.num_partitions;

    // Final output tensor and epilogue.
    auto shape_O = make_shape(seq_len_qo, s.head_size_vo, s.num_heads_q, s.batch);
    Tensor O = make_tensor(make_gmem_ptr(p.O), make_layout(shape_O, p.dO));    // (q,v,h,b)
    if constexpr (is_var_len) {
      O = make_tensor(make_gmem_ptr(p.O),
          make_layout(shape_O, cutlass::make_cute_packed_stride(StrideO{}, shape_O)));
    }
    const int total_rows_o = head_group_q * seq_len_qo;

    auto do_epilogue = [&](int bh, FragA &out, FragARow &mx, auto &sm, auto const &bqv) {
      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<EpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }
      int hkv = bh % s.num_heads_kv;
      int idx_b_o = bh / s.num_heads_kv;
      const int64_t o_group_off = int64_t(hkv) * head_group_q * stride<2>(O.layout());
      auto o_view = [&]() {
        auto o_data = O.data() + int64_t(idx_b_o) * stride<3>(O.layout()) + o_group_off;
        if constexpr (CollectiveMainloop::BlhdGqa) {
          return fmha_blhd_gqa_view(
              o_data,
              fmha_blhd_gqa_rows(head_group_q, seq_len_qo, int(stride<0>(O.layout())),
                                 int(stride<2>(O.layout()))),
              int(s.head_size_vo), stride<1>(O.layout()));
        } else {
          return make_tensor(
              o_data,
              make_layout(make_shape(total_rows_o, int(s.head_size_vo)),
                          make_stride(int(stride<0>(O.layout())), stride<1>(O.layout()))));
        }
      }();
      CollectiveEpilogue epilogue{params.epilogue, shared_storage.epilogue};
      epilogue(o_view, out, mx, sm, bqv, thr_id, hkv * head_group_q, idx_b_o, scale_v);
    };

    auto shape_Oaccum = make_shape(total_rows_o, s.head_size_vo, s.num_heads_kv * num_partitions, s.batch);
    auto shape_stats = make_shape(total_rows_o, num_partitions, s.num_heads_kv, s.batch);
    auto stride_Oaccum = cutlass::make_cute_packed_stride(StridePartialO{}, shape_Oaccum);
    auto stride_stats = cutlass::make_cute_packed_stride(StrideO{}, shape_stats);
    Tensor Oaccum = make_tensor(
        make_gmem_ptr(params.partial_output_ptr),
        make_layout(shape_Oaccum, stride_Oaccum));
    Tensor exp_sums = make_tensor(
        make_gmem_ptr(params.exp_sums_ptr),
        make_layout(shape_stats, stride_stats));
    Tensor max_logits = make_tensor(
        make_gmem_ptr(params.max_logits_ptr),
        make_layout(shape_stats, stride_stats));

    auto store_partition = [&](int bh, int part, FragA &out, FragARow &mx,
                   auto &sm, auto const &bqv) {
      if constexpr (!is_empty_v<MainloopSharedStorage> && !is_empty_v<SplitEpilogueSharedStorage>) {
        sycl::group_barrier(get_work_group<3>());
      }
      int hkv = bh % s.num_heads_kv;
      int idx_b_o = bh / s.num_heads_kv;
      CollectiveEpilogueSplit split_epilogue{
          params.split_epilogue, shared_storage.split_epilogue};
      split_epilogue(
          Oaccum(_,_,part * s.num_heads_kv + hkv,idx_b_o),
          out, mx, sm, bqv, thr_id,
          exp_sums(_,_,hkv,idx_b_o),
          max_logits(_,_,hkv,idx_b_o),
          part, total_rows_o, scale_v);
    };

#if INTEL_TARGET_XE35
    constexpr bool kNonCausalBf16D256 = !CollectiveMainloop::CausalMask &&
        is_same_v<ElementQ, bfloat16_t> && is_same_v<ElementK, bfloat16_t> && is_same_v<ElementV, bfloat16_t> &&
        get<1>(TileShapeO{}) == 256;
    constexpr bool kNonCausalBf16Blhd = CollectiveMainloop::BlhdGqa && !CollectiveMainloop::CausalMask &&
        is_same_v<ElementQ, bfloat16_t> && is_same_v<ElementK, bfloat16_t> && is_same_v<ElementV, bfloat16_t> &&
        (get<1>(TileShapeO{}) == 256 || get<1>(TileShapeO{}) == 128);
    // 16-bit Q with 8-bit KV keeps the subgroup barrier: the workgroup barrier gains nothing there.
    constexpr bool kNonCausalFp8Decode = !CollectiveMainloop::CausalMask && !BlockScale &&
        sizeof_bits_v<ElementQ> == 8 && sizeof_bits_v<ElementK> == 8 && sizeof_bits_v<ElementV> == 8;
#else
    constexpr bool kNonCausalBf16D256 = false;
    constexpr bool kNonCausalBf16Blhd = false;
    constexpr bool kNonCausalFp8Decode = false;
#endif
    // Non-causal packed decode has the same KV iteration range in every subgroup of a WG.
    constexpr bool kWorkgroupBarrier = ((kNonCausalBf16Blhd || kNonCausalFp8Decode) &&
        get<0>(TileShapeQK{}) <= 16) || (kNonCausalBf16D256 && get<0>(TileShapeQK{}) >= 32);
    // Q8 and shorter-KV tile families regress with the constant-prefix code path;
    // d256 Q>=32 (e.g. GQA32) benefits across all KV tile sizes for both HND and NHD.
    constexpr bool kSinglePageDecodeOffset = (kNonCausalBf16Blhd &&
        get<0>(TileShapeQK{}) == 16 && get<1>(TileShapeQK{}) >= 64)
        || (kNonCausalBf16D256 && get<0>(TileShapeQK{}) >= 32);
    // Short-KV Q<=16 tiles retain division: the shift path increases their latency.
    constexpr bool kPowerOfTwoPageDivision = ((kNonCausalBf16Blhd || kNonCausalFp8Decode) &&
        get<0>(TileShapeQK{}) <= 16 && get<1>(TileShapeQK{}) >= 128)
        || (kNonCausalBf16D256 && get<0>(TileShapeQK{}) >= 32 && get<1>(TileShapeQK{}) >= 64);

    [[maybe_unused]] ScaleTensors scales = ScaleTensors::make_null();
    if constexpr (BlockScale && !is_var_len) {
      int kv_rows = paged_kv_rows(seq_len_kv_cache + seq_len_kv, params.mainloop.page_size);
      scales = make_blockscale_tensors(
          p,
          fmha_scaleq_rows(kPacksGqa, seq_len_qo, head_group_q),
          s.num_heads_kv, blockscale_kv_rows(p, params.mainloop, kv_rows), s.batch);
    }

    TileScheduler tile_scheduler{params.scheduler};
    CUTLASS_PRAGMA_NO_UNROLL
    for (; tile_scheduler.is_valid(); ++tile_scheduler) {
      auto [blk_q, blk_v, batch_head_id, partition_id] = tile_scheduler.get_block_coord();
      auto blk_qv = make_coord(blk_q, blk_v);
      int head_kv = batch_head_id % s.num_heads_kv;
      int idx_b = batch_head_id / s.num_heads_kv;
      auto [q_len, kv_len, cache_len] = sequence_lengths(s, idx_b);
      MHA_ASSUME(q_len >= 0);
      MHA_ASSUME(kv_len >= 0);
      MHA_ASSUME(cache_len >= 0);
      if constexpr (CollectiveMainloop::LocalMask) {
        fmha_window_resplit(q_len, kv_len, cache_len);
      }
      int local_k_blocks = cute::ceil_div(cache_len + kv_len, kv_tile_size);
      // A sliding window splits only the blocks from the one its first query row sees.
      int first_blk = 0;
      if constexpr (CollectiveMainloop::LocalMask) {
        first_blk = cute::min(
            fmha_window_first_block(params.mainloop.window_left, cache_len + kv_len - q_len, kv_tile_size),
            cute::max(local_k_blocks - 1, 0));
      }
      int const window_blocks = local_k_blocks - first_blk;
      int active_partitions = num_partitions;
      if constexpr (is_var_len) {
        active_partitions = fmha_varlen_num_partitions(window_blocks, num_partitions);
        if (partition_id >= active_partitions) continue;
      }

      int batch_dim = is_var_len ? 1 : s.batch;
      int tensor_batch = is_var_len ? 0 : idx_b;
      auto shape_Q = make_shape(int(q_len), s.head_size_qk, s.num_heads_q, batch_dim);
      int kv_rows = paged_kv_rows(cache_len + kv_len, params.mainloop.page_size);
      int kv_surface_rows = paged_kv_surface_rows(params.mainloop, kv_rows);
      int64_t offset_q = 0, offset_k = 0, offset_v = 0;
      bool const varlen_single_page_pool = is_var_len && !CollectiveMainloop::PagedKV
          && params.mainloop.ptr_page_table != nullptr && params.mainloop.page_pool_rows > 0;
      if constexpr (!CollectiveMainloop::PagedKV) {
        if (!is_var_len || varlen_single_page_pool) {
          int64_t const page_row = single_page_kv_row(
              params.mainloop, idx_b, cache_len + kv_len, kv_surface_rows);
          offset_k = page_row * int64_t(get<0>(p.dK));
          offset_v = page_row * int64_t(get<1>(p.dV));
        } else {
          // Clip block loads at the sequence end so unmasked non-paged V loads do not
          // read padding rows past seq_len while keeping the page-padded head stride below.
          kv_surface_rows = cache_len + kv_len;
        }
      }
      auto shape_K = make_shape(kv_surface_rows, s.head_size_qk, s.num_heads_kv, batch_dim);
      auto shape_V = make_shape(s.head_size_vo, kv_surface_rows, s.num_heads_kv, batch_dim);

      if constexpr (BlockScale && is_var_len) {
        int const scale_d = cute::ceil_div(s.head_size_qk, p.group_size);
        int const q_rows = fmha_scaleq_rows(true, 1, head_group_q);
        int64_t const rows_before = params.mainloop.page_pool_rows == 0
            ? int64_t(fmha_sequence_page_offset<kSinglePageDecodeOffset, kPowerOfTwoPageDivision>(
                  s, idx_b, params.mainloop.page_size)) * params.mainloop.page_size
            : int64_t(0);
        int const kv_scale_rows = fmha_scale_kv_rows(
            (CollectiveMainloop::PagedKV && params.mainloop.page_pool_rows > 0)
                ? params.mainloop.page_pool_rows : kv_rows);
        scales = make_blockscale_tensors<true>(
            p, q_rows, s.num_heads_kv, kv_scale_rows, 1,
            int64_t(idx_b) * s.num_heads_kv * q_rows * scale_d,
            rows_before * s.num_heads_kv * scale_d,
            int64_t(s.num_heads_kv) * s.head_size_vo * cute::ceil_div(rows_before, int64_t(p.group_size)));
      }

      auto dQ = p.dQ;
      auto dK = p.dK;
      auto dV = p.dV;
      if constexpr (is_var_len) {
        offset_q = int64_t(s.seq_len_qo.cumulative_length[idx_b]) * s.num_heads_q * s.head_size_qk;
        if (!varlen_single_page_pool && params.mainloop.page_pool_rows == 0) {
          offset_k = int64_t(fmha_sequence_page_offset<kSinglePageDecodeOffset, kPowerOfTwoPageDivision>(
                        s, idx_b, params.mainloop.page_size))
              * params.mainloop.page_size * s.num_heads_kv * s.head_size_qk;
          offset_v = offset_k;
        }
        bool blhd_layout = int64_t(get<0>(p.dQ)) > 0 && int64_t(get<2>(p.dQ)) > 0
            && int64_t(get<0>(p.dQ)) >= int64_t(s.num_heads_q) * int64_t(get<2>(p.dQ));
        if ((s.num_heads_q == 1 && q_len == 1)
            || (int64_t(get<0>(p.dQ)) == int64_t(get<2>(p.dQ))
                && int64_t(get<3>(p.dQ)) == int64_t(s.num_heads_q) * int64_t(get<2>(p.dQ)))) {
          blhd_layout = int64_t(get<0>(p.dK)) > 0 && int64_t(get<2>(p.dK)) > 0
              && int64_t(get<0>(p.dK)) >= int64_t(s.num_heads_kv) * int64_t(get<2>(p.dK));
        }
        if (!blhd_layout) {
          dQ = stride(make_ordered_layout(shape_Q, Step<_1, _0, _2, _3>{}));
          if (!varlen_single_page_pool) {
            int const kv_stride_rows = !CollectiveMainloop::PagedKV ? kv_rows : kv_surface_rows;
            dK = stride(make_ordered_layout(
                make_shape(kv_stride_rows, s.head_size_qk, s.num_heads_kv, batch_dim), Step<_1, _0, _2, _3>{}));
            dV = stride(make_ordered_layout(
                make_shape(s.head_size_vo, kv_stride_rows, s.num_heads_kv, batch_dim), Step<_0, _1, _2, _3>{}));
          }
        }
      }
      auto dcQ = fmha_subbyte_aware_ptr<ElementQ>(p.Q, offset_q);
      auto dcK = fmha_subbyte_aware_ptr<ElementK>(p.K, offset_k);
      auto dcV = fmha_subbyte_aware_ptr<ElementV>(p.V, offset_v);

      Tensor Q = make_tensor(make_gmem_ptr(dcQ), make_layout(shape_Q, dQ));
      Tensor K = make_tensor(make_gmem_ptr(dcK), make_layout(shape_K, dK));
      Tensor V = make_tensor(make_gmem_ptr(dcV), make_layout(shape_V, dV));
      
      // O accumulator types
      FragA tArA;
      FragARow tA_max;
      FragSPartialRow tA_sum_partial;

      // A sliding window splits only the blocks from the one its first query row sees.
      int start_blk = first_blk + (partition_id * window_blocks) / active_partitions;
      int end_blk = first_blk + ((partition_id + 1) * window_blocks) / active_partitions;

      // Main loop
      CollectiveMainloop mainloop(params.mainloop, shared_storage.mainloop);
      const int total_rows_q = head_group_q * q_len;
      const int64_t q_group_off = int64_t(head_kv) * head_group_q * stride<2>(Q.layout());
      const FmhaBlhdGqaRows q_rows = fmha_blhd_gqa_rows(
          head_group_q, q_len, int(stride<0>(Q.layout())), int(stride<2>(Q.layout())));
      AlignedHeadWindowOffsets q_window;
      auto make_gqa_view_q = [&]() {
        int64_t offset = int64_t(tensor_batch) * stride<3>(Q.layout()) + q_group_off;
        if constexpr (CollectiveMainloop::BlhdGqa) {
          return fmha_blhd_gqa_view(Q.data() + offset, q_rows, int(s.head_size_qk),
                                    stride<1>(Q.layout()));
        } else {
          auto q_view = make_tensor(
            Q.data() + offset,
            make_layout(make_shape(total_rows_q, int(s.head_size_qk)),
                        make_stride(int(stride<0>(Q.layout())), stride<1>(Q.layout()))));
          // Block 2D needs a 64 B base (e.g. FP8 head size 96 puts odd heads at 32 B).
          return fmha_align_head_base<1>(q_view, int(s.head_size_qk), q_window.q_row_offset,
                                         q_window.q_head_offset);
        }
      };

      int split_full_tile_offset = 0;
      int split_discard = 0;
      int split_row_pos_div = 1;
      int split_row_pos_mod = 0;
      if constexpr (CollectiveMainloop::BlhdGqa && BlockScale && !CollectiveMainloop::F8kvF16mma) {
        split_row_pos_div = q_rows.pos_div;
        split_row_pos_mod = q_rows.pos_mod;
      }
      if constexpr (CollectiveMainloop::CausalMask) {
        if constexpr (CollectiveMainloop::BlhdGqa) {
          split_row_pos_div = q_rows.pos_div;
        }
        split_row_pos_mod = q_rows.pos_mod;
        split_full_tile_offset = kv_len - cute::min(q_len, kv_len);
        if constexpr (CollectiveMainloop::LocalMask) {
          split_discard = q_len - cute::min(q_len, kv_len);
        }
      }
      // Adjacent Q tiles of one KV head stream the same KV blocks.
      bool const kv_shared_across_wgs = total_rows_q > int(get<0>(typename CollectiveMainloop::TileShapeQK{}));
      constexpr bool kSubgroupBarrier = is_var_len && CollectiveMainloop::PagedKV && !kWorkgroupBarrier;
      // Built before the mainloop call: it sets q_window, which the call reads.
      auto const gqa_view_q = make_gqa_view_q();
      auto run_mainloop = [&, kv_len = kv_len, cache_len = cache_len](auto mask_invalid_v) {
        mainloop.template operator()<DisableKVPrefetch_, false, decltype(mask_invalid_v)::value, kSubgroupBarrier>(
            gqa_view_q,
            slice_2d_wide(K, head_kv, tensor_batch),
            slice_2d_wide(V, head_kv, tensor_batch),
            tArA, tA_max, tA_sum_partial,
            blk_qv, start_blk, end_blk, local_k_blocks, end_blk,
            thr_id, cache_len + kv_len, cache_len, idx_b,
            split_full_tile_offset, split_discard, 0, split_row_pos_div, split_row_pos_mod,
            scale_k, scale_v, scale_q,
            scales.Q(_,_,head_kv,tensor_batch),
            scales.K(_,_,head_kv,tensor_batch),
            scales.V(_,_,head_kv,tensor_batch),
            /*compute_sg_active=*/true,
            q_window,
            kv_shared_across_wgs);
      };
      if constexpr (is_var_len) {
        // One mainloop serves every partition: when paged, it zeroes the V rows past the sequence
        // end in the last (masked) KV block only; non-paged surfaces are already clipped to seq_len.
        // Called directly rather than through run_mainloop, whose by-value captures make IGC spill
        // registers in the FP8 hdim128 variable-length kernels; keep the arguments in sync with run_mainloop.
        mainloop.template operator()<DisableKVPrefetch_, false, /*MaskInvalidV=*/CollectiveMainloop::PagedKV, kSubgroupBarrier>(
            gqa_view_q,
            slice_2d_wide(K, head_kv, tensor_batch),
            slice_2d_wide(V, head_kv, tensor_batch),
            tArA, tA_max, tA_sum_partial,
            blk_qv, start_blk, end_blk, local_k_blocks, end_blk,
            thr_id, cache_len + kv_len, cache_len, idx_b,
            split_full_tile_offset, split_discard, 0, split_row_pos_div, split_row_pos_mod,
            scale_k, scale_v, scale_q,
            scales.Q(_,_,head_kv,tensor_batch),
            scales.K(_,_,head_kv,tensor_batch),
            scales.V(_,_,head_kv,tensor_batch),
            /*compute_sg_active=*/true,
            q_window,
            kv_shared_across_wgs);
      } else {
        run_mainloop(C<false>{});
      }

      if (num_partitions == 1) {
        do_epilogue(batch_head_id, tArA, tA_max, tA_sum_partial, blk_qv);
      } else {
        store_partition(batch_head_id, partition_id, tArA, tA_max, tA_sum_partial, blk_qv);
      }
    }
  }
};

} // namespace MHA_NAMESPACE::kernel

namespace MHA_NAMESPACE::reduction::kernel {

using namespace cute;

// Device kernel of the split-KV reduction. It reads only the types it is templated on, so the
// FMHA kernels of one configuration that differ only in causal masking or paged KV share one
// reduction kernel. KvTile is the KV tile of a variable-length FMHA kernel (0 for fixed length).
// Tag (the QK TiledMMA of the FMHA kernel) limits the sharing to kernels of one configuration.
// BlhdGqa: the GQA group is packed into BLHD Q rows, so the logical rows of the partial outputs follow
// fmha_blhd_gqa_rows(). Otherwise the logical row of position s and group head j is s + q_len * j.
template <class ProblemShape_, class ElementO_, class StrideO_, class ElementPartialO_,
          class StridePartialO_, class ElementLSE_, int TileCols, int KvTile, class Tag,
          bool BlhdGqa = false>
class ReduceDynamicSplitKKernel {
public:
  using ProblemShape = ProblemShape_;
  using ElementO = ElementO_;
  using StrideO = StrideO_;
  using ElementPartialO = ElementPartialO_;
  using StridePartialO = StridePartialO_;
  using ElementLSE = ElementLSE_;
  static constexpr bool kVarLen =
      MHA_NAMESPACE::is_variable_length_v<typename ProblemShape::SeqLenType>;
  static_assert(!kVarLen || KvTile > 0, "Variable-length reductions need the KV tile size");

  // Each subgroup reduces kColsPerLane * sg_size contiguous columns of an output row
  static constexpr int kTileCols = TileCols;
  static constexpr int kColsPerLane = kTileCols % (4 * intel::sg_size) == 0 ? 4 : 2;
  static constexpr int kColsPerSubgroup = kColsPerLane * intel::sg_size;
  static constexpr int kSubgroupsPerRow = kTileCols / kColsPerSubgroup;
  static constexpr int reduction_wg_size = kSubgroupsPerRow * intel::sg_size;
  static_assert(kTileCols % kColsPerSubgroup == 0, "Output tile width must be a multiple of 32 columns");
  static_assert(sizeof(ElementPartialO) == sizeof(uint32_t), "Partial outputs are read as 32-bit blocks");

  // Loads past the last split are skipped per group of kSplitGroup splits.
  static constexpr int kSplitsPerStep = 2 * intel::sg_size;
  static constexpr int kSplitGroup = 8;
  static constexpr int kStatsPerLane = kSplitsPerStep / intel::sg_size;
  static_assert(kSplitsPerStep % kSplitGroup == 0);

  struct Params {
    ProblemShape shape;
    ElementO *O;
    StrideO dO;
    const ElementPartialO *partial_output_ptr;
    const ElementLSE *exp_sums_ptr;
    const ElementLSE *max_logits_ptr;
    int num_partitions;
    cutlass::FastDivmod col_tiles;
    // Sliding window of the FMHA kernel (-1 for none): it bounds the KV blocks that were split.
    int window_left;
  };

  struct SharedStorage {};

  static constexpr int SharedStorageSize = 0;

  static dim3 get_grid_shape(Params const &params) {
    return dim3(params.shape.seq_len_qo, params.shape.num_heads_q * int(params.col_tiles), params.shape.batch);
  }

  static dim3 get_block_shape() {
    return dim3(reduction_wg_size, 1, 1);
  }

  CUTLASS_DEVICE
  void operator()(Params const &params, char *smem_buf) {
    using namespace sycl::ext::oneapi::this_work_item;

    auto const& s = params.shape;
    int seq_idx = int(BlockIdxX());
    int col_tile;
    int head_q = params.col_tiles.divmod(col_tile, int(BlockIdxY()));
    int idx_b = int(BlockIdxZ());
    int num_partitions = params.num_partitions;
    int active_partitions = num_partitions;
    if constexpr (kVarLen) {
      auto [q_len, kv_len, cache_len] = MHA_NAMESPACE::kernel::fmha_sequence_lengths(s, idx_b);
      constexpr int kv_tile = KvTile;
      int const total_blocks = cute::ceil_div(kv_len + cache_len, kv_tile);
      int const first_blk = cute::min(
          MHA_NAMESPACE::kernel::fmha_window_first_block(params.window_left, kv_len + cache_len - q_len, kv_tile),
          cute::max(total_blocks - 1, 0));
      active_partitions = MHA_NAMESPACE::kernel::fmha_varlen_num_partitions(
          total_blocks - first_blk, num_partitions);
    }

    auto shape_O = make_shape(int(s.seq_len_qo), s.head_size_vo, s.num_heads_q, s.batch);
    // Partial outputs and statistics are stored per packed row of a KV head's GQA group.
    int const group = s.num_heads_q / s.num_heads_kv;
    int rows_dim = int(s.seq_len_qo);
    int heads_dim = s.num_heads_q;
    int row_idx = seq_idx;
    int head_idx = head_q;
    if constexpr (BlhdGqa) {
      int const q_len = int(s.seq_len_qo);
      int const j = head_q - (head_q / group) * group;
      rows_dim = q_len * group;
      heads_dim = s.num_heads_kv;
      head_idx = head_q / group;
      row_idx = MHA_NAMESPACE::kernel::fmha_blhd_gqa_heads_first(group, q_len)
          ? seq_idx * group + j
          : seq_idx + q_len * j;
    }
    auto shape_Oaccum = make_shape(rows_dim, s.head_size_vo, heads_dim * num_partitions, s.batch);
    auto shape_stats = make_shape(rows_dim, num_partitions, heads_dim, s.batch);
    auto stride_Oaccum = cutlass::make_cute_packed_stride(StridePartialO{}, shape_Oaccum);
    auto stride_stats = cutlass::make_cute_packed_stride(StrideO{}, shape_stats);

    Tensor O = make_tensor(make_gmem_ptr(params.O), make_layout(shape_O, params.dO));
    if constexpr (kVarLen) {
      O = make_tensor(make_gmem_ptr(params.O),
          make_layout(shape_O, cutlass::make_cute_packed_stride(StrideO{}, shape_O)));
    }
    Tensor Oaccum = make_tensor(
        make_gmem_ptr(const_cast<ElementPartialO *>(params.partial_output_ptr)),
        make_layout(shape_Oaccum, stride_Oaccum));
    Tensor exp_sums = make_tensor(
        make_gmem_ptr(const_cast<ElementLSE *>(params.exp_sums_ptr)),
        make_layout(shape_stats, stride_stats));
    Tensor max_logits = make_tensor(
        make_gmem_ptr(const_cast<ElementLSE *>(params.max_logits_ptr)),
        make_layout(shape_stats, stride_stats));

    auto sg = get_sub_group();
    int lane = int(sg.get_local_linear_id());
    int sg_col = int(sg.get_group_linear_id()) * kColsPerSubgroup;
    auto split_max = max_logits(row_idx, _, head_idx, idx_b);
    auto split_sum = exp_sums(row_idx, _, head_idx, idx_b);
    int64_t split_stride = int64_t(get<2>(stride_Oaccum)) * heads_dim;
    int col0 = col_tile * kTileCols;

    ElementPartialO const* split0 = &Oaccum(row_idx, col0 + sg_col, head_idx, idx_b);
    ElementLSE output_accum[kColsPerLane] = {};
    ElementLSE lane_exp_sum = 0;

    // The first step's loads are in flight while the statistics are reduced.
    SplitFrag partial;
    StatFrag step_max, step_sum;
    load_step(split0, split_stride, active_partitions, 0, partial);
    load_step_stats(split_max, split_sum, lane, active_partitions, 0, step_max, step_sum);
    ElementLSE lane_max = cutlass::platform::numeric_limits<ElementLSE>::lowest();
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kStatsPerLane; i++) {
      lane_max = lane + i * intel::sg_size < active_partitions ? sycl::max(lane_max, step_max[i]) : lane_max;
    }
    for (int part = lane + kSplitsPerStep; part < active_partitions; part += intel::sg_size) {
      lane_max = sycl::max(lane_max, ElementLSE(split_max(part)));
    }
    ElementLSE global_max = sycl::reduce_over_group(sg, lane_max, sycl::maximum<>());
    accumulate_step(sg, lane, active_partitions, 0, global_max, partial, step_max, step_sum,
                    output_accum, lane_exp_sum);

    // Only reached with more splits than one step holds.
    for (int part0 = kSplitsPerStep; part0 < active_partitions; part0 += kSplitsPerStep) {
      SplitFrag next;
      StatFrag next_max, next_sum;
      load_step(split0, split_stride, active_partitions, part0, next);
      load_step_stats(split_max, split_sum, lane, active_partitions, part0, next_max, next_sum);
      accumulate_step(sg, lane, active_partitions, part0, global_max, next, next_max, next_sum,
                      output_accum, lane_exp_sum);
    }
    ElementLSE global_exp_sum = sycl::reduce_over_group(sg, lane_exp_sum, sycl::plus<>());

    // Fully-masked rows (causal with seq_len_kv < seq_len_qo) have zero sum
    // across all partitions; emit 0 instead of 0/0 = NaN to match the reference.
    ElementLSE inv_sum = global_exp_sum == ElementLSE(0) ? ElementLSE(0) : ElementLSE(1) / global_exp_sum;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kColsPerLane; j++) {
      O(seq_idx, col0 + sg_col + lane + j * intel::sg_size, head_q, idx_b) =
          static_cast<ElementO>(output_accum[j] * inv_sum);
    }
  }

private:
  using PartialBlock = intel::vector_t<uint32_t, kColsPerLane>;
  using SplitFrag = PartialBlock[kSplitsPerStep];
  using StatFrag = ElementLSE[kStatsPerLane];

  CUTLASS_DEVICE static void
  load_split(ElementPartialO const* src, PartialBlock& dst) {
#ifdef __SYCL_DEVICE_ONLY__
    dst = __spirv_SubgroupBlockReadINTEL<PartialBlock>(
        (uint32_t const __attribute__((opencl_global)) *)src);
#else
    for (int j = 0; j < kColsPerLane; j++) {
      dst[j] = sycl::bit_cast<uint32_t>(src[j * intel::sg_size]);
    }
#endif
  }

  CUTLASS_DEVICE static void
  load_step(ElementPartialO const* split0, int64_t split_stride, int num_partitions, int part0,
            SplitFrag& partial) {
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < kSplitsPerStep; g += kSplitGroup) {
      if (g == 0 || part0 + g < num_partitions) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSplitGroup; i++) {
          int part = cute::min(part0 + g + i, num_partitions - 1);
          load_split(split0 + part * split_stride, partial[g + i]);
        }
      }
    }
  }

  template <class StatTensor>
  CUTLASS_DEVICE static void
  load_step_stats(StatTensor const& split_max, StatTensor const& split_sum, int lane, int num_partitions,
                  int part0, StatFrag& step_max, StatFrag& step_sum) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kStatsPerLane; i++) {
      int part = cute::min(part0 + lane + i * intel::sg_size, num_partitions - 1);
      step_max[i] = split_max(part);
      step_sum[i] = split_sum(part);
    }
  }

  CUTLASS_DEVICE static void
  accumulate_step(sycl::sub_group const& sg, int lane, int num_partitions, int part0, ElementLSE global_max,
                  SplitFrag const& partial, StatFrag const& step_max, StatFrag const& step_sum,
                  ElementLSE (&output_accum)[kColsPerLane], ElementLSE& lane_exp_sum) {
    ElementLSE weight[kStatsPerLane];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kStatsPerLane; i++) {
      weight[i] = part0 + lane + i * intel::sg_size < num_partitions
          ? step_sum[i] * sycl::native::exp2(step_max[i] - global_max) : ElementLSE(0);
      lane_exp_sum += weight[i];
    }
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < kSplitsPerStep; g += kSplitGroup) {
      if (g == 0 || part0 + g < num_partitions) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kSplitGroup; i++) {
          int k = g + i;
          ElementLSE w = sycl::group_broadcast(sg, weight[k / intel::sg_size], k % intel::sg_size);
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < kColsPerLane; j++) {
            output_accum[j] += ElementLSE(sycl::bit_cast<ElementPartialO>(uint32_t(partial[k][j]))) * w;
          }
        }
      }
    }
  }
};

namespace detail {
// Tag of the reduction kernel of FMHAKernel: its QK TiledMMA, or void for kernels without one.
template <class FMHAKernel, class = void>
struct fmha_reduce_tag { using type = void; };
template <class FMHAKernel>
struct fmha_reduce_tag<FMHAKernel, cute::void_t<typename FMHAKernel::TiledMMAQK>> {
  using type = typename FMHAKernel::TiledMMAQK;
};

template <class FMHAKernel>
constexpr int fmha_reduce_kv_tile() {
  using SeqLenType = typename FMHAKernel::ProblemShape::SeqLenType;
  if constexpr (MHA_NAMESPACE::is_variable_length_v<SeqLenType>) {
    return get<1>(typename FMHAKernel::TileShapeQK{});
  } else {
    return 0;
  }
}

template <class FMHAKernel, class = void>
struct fmha_reduce_blhd_gqa : std::false_type {};
template <class FMHAKernel>
struct fmha_reduce_blhd_gqa<FMHAKernel, cute::void_t<typename FMHAKernel::CollectiveMainloop>>
    : std::bool_constant<FMHAKernel::CollectiveMainloop::BlhdGqa> {};

template <class FMHAKernel>
using ReduceDynamicSplitKKernelOf = ReduceDynamicSplitKKernel<
    typename FMHAKernel::ProblemShape, typename FMHAKernel::ElementO, typename FMHAKernel::StrideO,
    typename FMHAKernel::ElementPartialO, typename FMHAKernel::StridePartialO,
    typename FMHAKernel::ElementLSE, get<1>(typename FMHAKernel::TileShapeO{}),
    fmha_reduce_kv_tile<FMHAKernel>(), typename fmha_reduce_tag<FMHAKernel>::type,
    fmha_reduce_blhd_gqa<FMHAKernel>::value>;
} // namespace detail

// Split-KV reduction of FMHAKernel: builds the reduction parameters from those of the FMHA
// kernel. Launch Kernel (the shared device kernel) with them.
template <class FMHAKernel_>
class ReduceDynamicSplitK : public detail::ReduceDynamicSplitKKernelOf<FMHAKernel_> {
public:
  using Kernel = detail::ReduceDynamicSplitKKernelOf<FMHAKernel_>;
  using FMHAParams = typename FMHAKernel_::Params;
  using Params = typename Kernel::Params;

  static Params to_underlying_arguments(FMHAParams const &params) {
    return {
      params.kernel.shape,
      params.kernel.O,
      params.kernel.dO,
      params.partial_output_ptr,
      params.exp_sums_ptr,
      params.max_logits_ptr,
      params.num_partitions,
      cutlass::FastDivmod(int(params.kernel.shape.head_size_vo) / Kernel::kTileCols),
      params.mainloop.window_left
    };
  }

  static bool requires_reduction(FMHAParams const &params) {
    return FMHAKernel_::has_split_partitions(params.scheduler);
  }
};

} // namespace MHA_NAMESPACE::reduction::kernel
