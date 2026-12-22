/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
    \brief Pitch checks and padded layouts of the Xe GEMM operands, the one place the Xe GEMM
           mainloop and epilogue collectives and their runner take them from.

    An operand whose unit-stride extent is not aligned is read or written through a row pitch the
    caller pads. These helpers are not general layout utilities: a tensor built with
    make_padded_layout makes the Xe 2D block copies touch elements past the logical extent, which
    is only correct with the handling the Xe GEMM collectives give them. The padding along M and N
    flows only into outputs that are never valid, a K-contiguous K is a whole surface width
    (check_contiguous_k_alignment), and the padding of D belongs to the caller.
*/
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"

#include "cute/layout.hpp"

namespace cutlass::gemm::collective {

// Elements per 4-byte unit of an Xe 2D block surface width (the width must be a whole number of
// them).
template <int ElementBits>
inline constexpr int surface_width_elems = ElementBits >= 32 ? 1 : 32 / ElementBits;

// Which mode of an (X,Y,L) operand stride is the static unit-stride mode: 0, 1, or -1 when
// neither is. The one place that detection lives (check_pitch_alignment, pad_contiguous_extent
// and the runner's padded_packed_stride use it).
template <class Stride>
inline constexpr int unit_stride_mode_v =
    cute::is_constant<1, cute::remove_cvref_t<decltype(cute::get<0>(Stride{}))>>::value ? 0 :
    cute::is_constant<1, cute::remove_cvref_t<decltype(cute::get<1>(Stride{}))>>::value ? 1 : -1;

// True when K, mode 1 of an (X,K,L) operand stride, is the unit-stride mode (row-major A,
// column-major B).
template <class Stride>
inline constexpr bool is_k_contiguous_v = unit_stride_mode_v<Stride> == 1;

// Pitch-padded variant of check_alignment for a rank-3 (X,Y,L) tensor read or written with Xe 2D
// block copies. The logical extent of the unit-stride mode needs no alignment: the caller pads the
// row pitch (the other mode's stride) instead, the way the block-scale tensors are padded. So
// it checks that every dynamic stride is a multiple of Alignment and that the pitch covers the
// contiguous extent. A zero pitch (a broadcast or unused operand) has no padding to use, so it
// keeps check_alignment's requirement: the contiguous extent must be a multiple of Alignment.
// The batch stride is not checked against pitch * rows: a zero (broadcast) or overlapping batch
// stride is a valid read-only layout. Without a static unit stride it falls back to
// check_alignment.
template<int Alignment, class Shape, class Stride>
CUTLASS_HOST_DEVICE constexpr
bool
check_pitch_alignment(Shape const& shape, Stride const& stride) {
  constexpr int mode = unit_stride_mode_v<Stride>;
  auto covers = [](auto pitch, auto extent) {
    return pitch == 0 ? int(extent) % Alignment == 0 : pitch >= extent;
  };
  if constexpr (mode == 0) {
    return cutlass::detail::check_alignment<Alignment>(cute::make_shape(Alignment, cute::get<1>(shape), cute::get<2>(shape)), stride) &&
           covers(cute::get<1>(stride), cute::get<0>(shape));
  }
  else if constexpr (mode == 1) {
    return cutlass::detail::check_alignment<Alignment>(cute::make_shape(cute::get<0>(shape), Alignment, cute::get<2>(shape)), stride) &&
           covers(cute::get<0>(stride), cute::get<1>(shape));
  }
  else {
    return cutlass::detail::check_alignment<Alignment>(shape, stride);
  }
}

// A K-contiguous operand's K must be a whole 4-byte surface width (the 2D block unit needs it, and
// pad_contiguous_extent then leaves K as the surface width). The surface ends exactly at K, so the
// hardware zero-fills the last k tile past it and the row padding between K and the pitch is never
// read as data: it may hold anything, NaN included. A 16-byte multiple is not needed: the row pitch is
// padded separately, see check_pitch_alignment. Any other operand mode (K is the strided one) has no
// such requirement.
template<int ElementBits, class Stride>
CUTLASS_HOST_DEVICE constexpr
bool
check_contiguous_k_alignment(int K) {
  if constexpr (is_k_contiguous_v<Stride>) {
    return K % surface_width_elems<ElementBits> == 0;
  }
  else {
    return true;
  }
}

// Shape to build a 2D-block-copy tensor with when its unit-stride extent is not aligned: that
// extent is rounded up to a whole 4-byte surface width (the 2D block unit needs one). Elements
// between the logical extent and the rounded one are read or written, so the caller's allocation
// must hold them (check_pitch_alignment guarantees the pitch does). A pitch too small for the
// rounded extent (zero for an unused or broadcast operand) keeps the logical extent, and so does
// enable == false (a caller that does not pad its pitch). Returns the shape unchanged when no mode
// has a static unit stride.
template<int ElementBits, class Shape, class Stride>
CUTLASS_HOST_DEVICE constexpr
auto
pad_contiguous_extent(Shape const& shape, Stride const& stride, bool enable = true) {
  constexpr int mode = unit_stride_mode_v<Stride>;
  auto padded = [=](auto extent, auto pitch) {
    int const rounded = cute::round_up(int(extent), surface_width_elems<ElementBits>);
    return enable && rounded <= int(pitch) ? rounded : int(extent);
  };
  if constexpr (mode == 0) {
    return cute::make_shape(padded(cute::get<0>(shape), cute::get<1>(stride)),
                            int(cute::get<1>(shape)), int(cute::get<2>(shape)));
  }
  else if constexpr (mode == 1) {
    return cute::make_shape(int(cute::get<0>(shape)),
                            padded(cute::get<1>(shape), cute::get<0>(stride)),
                            int(cute::get<2>(shape)));
  }
  else {
    return cute::make_shape(int(cute::get<0>(shape)), int(cute::get<1>(shape)),
                            int(cute::get<2>(shape)));
  }
}

// The layout a 2D-block-copy tensor is built with: pad_contiguous_extent's shape over the caller's
// stride.
template<int ElementBits, class Shape, class Stride>
CUTLASS_HOST_DEVICE constexpr
auto
make_padded_layout(Shape const& shape, Stride const& stride, bool enable = true) {
  return cute::make_layout(pad_contiguous_extent<ElementBits>(shape, stride, enable), stride);
}

// The (x, y) extents of an (X,Y,L) operand with the unit-stride mode's extent rounded up to a
// multiple of AlignElems (the rest unchanged): what a caller allocates so its row pitch is a whole
// alignment. The rounding pad_contiguous_extent then reads back, bounded by that pitch.
template<int AlignElems, class Stride>
CUTLASS_HOST_DEVICE constexpr
auto
round_up_unit_stride_extents(Stride const&, int x, int y) {
  constexpr int mode = unit_stride_mode_v<Stride>;
  if constexpr (mode == 0) {
    x = cute::round_up(x, AlignElems);
  }
  else if constexpr (mode == 1) {
    y = cute::round_up(y, AlignElems);
  }
  return cute::make_tuple(x, y);
}

} // namespace cutlass::gemm::collective
