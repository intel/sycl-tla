/***************************************************************************************************
* Copyright (c) 2025 - 2025 Codeplay Software Ltd. All rights reserved.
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
#include <cute/tensor.hpp>
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE {

using namespace cute;

// AlignedHeadWindow uses three coordinate spaces, all in elements, not bytes:
//   head:    column d in the current head, starting at 0;
//   tile:    column j loaded into registers;
//   surface: column x in the block 2D memory descriptor.
// A row is one token (sequence position) of one head; a column is a position along the contiguous
// head-dimension axis, so a surface column can also lie in a neighbouring head's data (BLHD: the
// other heads of the same token). Rows add one more value: sequence position t of a head is
// surface row t + {q,k,v,o}_row_offset, nonzero only when the base moved back by rows (below).
//
// K/V copies map tile column j to surface column j + {k,v}_d_offset.
// The current head starts at tile column {k,v}_shift, so its column d is
// tile column d + {k,v}_shift. Q must place its head in the same columns as K:
//   Q surface column = j + q_d_offset() = j + q_head_offset - k_shift.
// After P*V, O column d comes from accumulator column d + o_shift(), then
// stores to O surface column d + o_d_offset. This is a register shift followed
// by a memory-coordinate offset, not two offsets applied to the same origin.
//
// Example: BF16, 4 compact heads, D=72, head 1, 96-column K/V tiles.
// Assume aligned token-row bases/pitches and equal Q/K/V/O layouts.
// 64 B = 32 elements; head 1 starts at row column 72 (byte 144).
//
//   K/V surface = whole token row; tile starts at row column 64:
//     surface x:   64       72                         144       160
//                  |--------|--------------------------|---------|
//     tile j:      0        8                          80        96
//                  [ prev 8 |     current head: 72     | next 16 ]
//     k_d_offset = v_d_offset = 64; k_shift = v_shift = 8.
//
//   Q/O surface bases move back from row column 72 to 64 (byte 128):
//     surface x:    0        8                          80
//                  |--------|--------------------------|
//                  [ prev 8 |     current head: 72     ]  surface ends here
//     q_head_offset = o_d_offset = 8; q_d_offset() = 8 - 8 = 0.
//     Q tile:      [ zero 8 |     current head: 72     | zero 16 ]
//                  ^ masked in registers                ^ outside surface
//     O: accumulator [8,80) -> head columns [0,72) -> surface columns [8,80).
//
// Q and KV can select different heads under GQA, and Q/O layouts can differ:
// do not assume q_head_offset == k_shift or q_head_offset == o_d_offset.
// q_d_offset() may be negative. Without a whole-row K/V window, the helper
// uses the head's own surface (possibly with its base moved back): its shift
// is zero, but its d_offset can still be nonzero.
//
// The example above moves a base back by COLUMNS: in BLHD a token holds all its heads, so the row
// pitch has room for the extra columns. In BHLD (and BLHD with a single head) the pitch is only the
// head's own row, so the surface cannot grow to the left. The base then moves back by whole ROWS
// (fmha_align_head_base); the rows before a head are another head's last tokens, never read or
// written, and the surface grows by that many rows.
//
// Example: BF16 BHLD, D=72, 65 tokens per head. One row = one token = 72 elements = 144 B = pitch.
// Head 1 starts at byte 65 * 144 = 9360, 16 B past the cache line at byte 9216.
//
//   memory (one row per line)                     byte
//     h0  token 63      | 72 elements |           9072
//     h0  token 64      | 72 elements |           9216   64 B boundary
//     h1  token 0       | 72 elements |           9360   head 1 starts here, not aligned
//     h1  token 1       | 72 elements |           9504
//     ...
//     h1  token 64      | 72 elements |
//
//   Q/K/V/O surface of head 1, base moved back ONE row to byte 9216:
//     surface row 0   = h0 token 64     never read or written
//     surface row 1   = h1 token 0      <- {q,k,v,o}_row_offset = 1
//     surface row 2   = h1 token 1
//     ...
//     surface row 65  = h1 token 64     surface height = 1 + 65 rows
//   The columns do not move: q_head_offset = o_d_offset = k_d_offset = v_d_offset = 0 and
//   k_shift = v_shift = 0 (surface width 72, pitch 144).
//
// Token t of head 1 is surface row t + 1. Moving back by columns instead would need a surface
// 8 + 72 elements = 160 B wide, more than the 144 B pitch, which block 2D does not allow.
//
// The base moves back by at most kAlignedHeadMaxRowOffset rows: a pitch that is a multiple of
// 16 B (a block 2D rule) reaches a 64 B boundary within 3 rows.
constexpr int kAlignedHeadMaxRowOffset = 3;

struct AlignedHeadWindowOffsets {
  int q_head_offset = 0; // Current Q head's first column in the Q surface.
  int k_d_offset = 0;    // K tile column 0 in the K surface.
  int v_d_offset = 0;    // V tile column 0 in the V surface.
  int o_d_offset = 0;    // Output head column 0 in the O surface, after register shifting.
  int k_shift = 0;       // Current K head's first tile column; Q matches it.
  int v_shift = 0;       // Current V head's first tile/accumulator column.
  int q_row_offset = 0;  // Q surface row of the head's sequence position 0.
  int k_row_offset = 0;  // K surface row of the head's sequence position 0.
  int v_row_offset = 0;  // V surface row (its second mode) of the head's position 0.
  int o_row_offset = 0;  // O surface row of the head's sequence position 0.

  CUTLASS_HOST_DEVICE
  int q_d_offset() const { return q_head_offset - k_shift; }

  CUTLASS_HOST_DEVICE
  int o_shift() const { return v_shift; }
};

struct VariableLength {
  int max_length;
  int* cumulative_length = nullptr;
  int* cumulative_scale_length = nullptr;
  // Per-sequence lengths (batch entries). When set they replace cumulative_length for length(),
  // so a caller that holds seqused_k needs no cumulative sum; offset() still needs cumulative_length.
  int* lengths = nullptr;

  CUTE_HOST_DEVICE operator int() const {
    return max_length;
  }

  // Without lengths or cumulative lengths every sequence is empty (e.g. no KV cache).
  CUTE_HOST_DEVICE int length(int idx) const {
    if (lengths != nullptr) {
      return lengths[idx];
    }
    return cumulative_length == nullptr ? 0 : cumulative_length[idx + 1] - cumulative_length[idx];
  }

  CUTE_HOST_DEVICE int offset(int idx) const {
    return cumulative_length == nullptr ? 0 : cumulative_length[idx];
  }
};

template<class T> struct is_variable_length : std::false_type {};
template<> struct is_variable_length<VariableLength> : std::true_type {};
template<class T> constexpr bool is_variable_length_v = is_variable_length<T>::value;

template<class Shape, class Idx>
CUTE_HOST_DEVICE
constexpr auto
apply_variable_length(Shape const& shape, Idx const& idx) {
  return transform_leaf(shape, [&](auto const& s) {
    if constexpr (is_variable_length_v<remove_cvref_t<decltype(s)>>) {
      return s.length(idx);
    }
    else {
      return s;
    }
  });
}

template<class Shape, class Coord, class Idx>
CUTE_HOST_DEVICE
constexpr auto
apply_variable_length(Shape const& shape, Coord const& coord, Idx const& idx) {
  auto new_shape = apply_variable_length(shape, idx);
  auto new_coord = transform_leaf(shape, coord, [&](auto const& s, auto const& c) {
    if constexpr (is_variable_length_v<remove_cvref_t<decltype(s)>>) {
      return cute::make_tuple(c, s.offset(idx));
    }
    else {
      return c;
    }
  });
  return cute::make_tuple(new_shape, new_coord);
}

}  // namespace MHA_NAMESPACE

namespace cute {

template<>
struct is_integral<MHA_NAMESPACE::VariableLength> : true_type {};

CUTE_HOST_DEVICE
void print(MHA_NAMESPACE::VariableLength a) {
  printf("Varlen<%d, %p>", a.max_length, a.cumulative_length);
}

}
