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

#pragma once

#include <cstddef>
#include <utility>

#include "cute/tensor.hpp"
#include "cute/util/sycl_vec.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::collective::detail {
using namespace cute;

// x &= m on 16-bit values, m[j] masking values 2j and 2j + 1: one SIMD32 AND per GRF of x.
// The half-size mask keeps the AND's two sources off the same register bank.
// GRFs of x; 0 = unsupported size (callers fall back).
template <class T, int N>
constexpr int pair_mask_grfs = [] {
  constexpr int kGrfBits = 64 * 8;
  constexpr int kBits = N * intel::sg_size * sizeof_bits_v<T>;
  constexpr int kGrfs = kBits / kGrfBits;
  return (sizeof_bits_v<T> == 16 && kBits % kGrfBits == 0
          && (kGrfs == 8 || kGrfs == 16 || kGrfs == 32 || kGrfs == 64)) ? kGrfs : 0;
}();

#define CUTLASS_FMHA_AND_ROW(r, h, o) \
  "and (M1_NM, 32) AND_D(" #r ",0)<1> AND_X(" #r ",0)<1;1,0> AND_M(" #h "," #o ")<0;16,1>\n"
#define CUTLASS_FMHA_AND_PAIR(h, a, b) \
  CUTLASS_FMHA_AND_ROW(a, h, 0) CUTLASS_FMHA_AND_ROW(b, h, 16)
#define CUTLASS_FMHA_AND_R8 \
  CUTLASS_FMHA_AND_PAIR(0, 0, 1) \
  CUTLASS_FMHA_AND_PAIR(1, 2, 3) \
  CUTLASS_FMHA_AND_PAIR(2, 4, 5) \
  CUTLASS_FMHA_AND_PAIR(3, 6, 7)
#define CUTLASS_FMHA_AND_R16 \
  CUTLASS_FMHA_AND_R8 \
  CUTLASS_FMHA_AND_PAIR(4, 8, 9) \
  CUTLASS_FMHA_AND_PAIR(5, 10, 11) \
  CUTLASS_FMHA_AND_PAIR(6, 12, 13) \
  CUTLASS_FMHA_AND_PAIR(7, 14, 15)
#define CUTLASS_FMHA_AND_R32 \
  CUTLASS_FMHA_AND_R16 \
  CUTLASS_FMHA_AND_PAIR(8, 16, 17) \
  CUTLASS_FMHA_AND_PAIR(9, 18, 19) \
  CUTLASS_FMHA_AND_PAIR(10, 20, 21) \
  CUTLASS_FMHA_AND_PAIR(11, 22, 23) \
  CUTLASS_FMHA_AND_PAIR(12, 24, 25) \
  CUTLASS_FMHA_AND_PAIR(13, 26, 27) \
  CUTLASS_FMHA_AND_PAIR(14, 28, 29) \
  CUTLASS_FMHA_AND_PAIR(15, 30, 31)
#define CUTLASS_FMHA_AND_R64 \
  CUTLASS_FMHA_AND_R32 \
  CUTLASS_FMHA_AND_PAIR(16, 32, 33) \
  CUTLASS_FMHA_AND_PAIR(17, 34, 35) \
  CUTLASS_FMHA_AND_PAIR(18, 36, 37) \
  CUTLASS_FMHA_AND_PAIR(19, 38, 39) \
  CUTLASS_FMHA_AND_PAIR(20, 40, 41) \
  CUTLASS_FMHA_AND_PAIR(21, 42, 43) \
  CUTLASS_FMHA_AND_PAIR(22, 44, 45) \
  CUTLASS_FMHA_AND_PAIR(23, 46, 47) \
  CUTLASS_FMHA_AND_PAIR(24, 48, 49) \
  CUTLASS_FMHA_AND_PAIR(25, 50, 51) \
  CUTLASS_FMHA_AND_PAIR(26, 52, 53) \
  CUTLASS_FMHA_AND_PAIR(27, 54, 55) \
  CUTLASS_FMHA_AND_PAIR(28, 56, 57) \
  CUTLASS_FMHA_AND_PAIR(29, 58, 59) \
  CUTLASS_FMHA_AND_PAIR(30, 60, 61) \
  CUTLASS_FMHA_AND_PAIR(31, 62, 63)
#define CUTLASS_FMHA_AND_ASM(ELTS, MELTS, ROWS) \
  asm("{\n.decl AND_D v_type=G type=UW num_elts=" #ELTS " alias=<%0,0>\n" \
      ".decl AND_X v_type=G type=UW num_elts=" #ELTS " alias=<%0,0>\n" \
      ".decl AND_M v_type=G type=UW num_elts=" #MELTS " alias=<%1,0>\n" ROWS "}\n" \
      : "+rw"(x) : "rw"(m))

// True when CoordLayout (value -> (column, row) offsets) gives values 2j and 2j + 1 the same row,
// so one mask value per pair covers both.
template <class CoordLayout, size_t... J>
constexpr bool value_pairs_share_row(std::index_sequence<J...>) {
  if constexpr (!is_static_v<CoordLayout>) {
    return false;
  } else {
    using C = decltype(make_coord_tensor(CoordLayout{}));
    return (... && [] {
      using R0 = remove_cvref_t<decltype(get<1>(std::declval<C>()(Int<2 * J>{})))>;
      using R1 = remove_cvref_t<decltype(get<1>(std::declval<C>()(Int<2 * J + 1>{})))>;
      return is_static_v<R0> && is_same_v<R0, R1>;
    }());
  }
}

// Requires 16-lane sub-groups with converged lanes (NoMask writes every channel).
template <class T, int N>
CUTE_DEVICE void
apply_pair_mask(intel::vector_t<T, N>& x, intel::vector_t<T, N / 2> const& m) {
  constexpr int Grfs = pair_mask_grfs<T, N>;
  static_assert(Grfs != 0, "apply_pair_mask: unsupported operand size");
  static_assert(intel::sg_size == 16, "apply_pair_mask: one value of 16 lanes must fill half a GRF");
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  if constexpr (Grfs == 8) {
    CUTLASS_FMHA_AND_ASM(256, 128, CUTLASS_FMHA_AND_R8);
  } else if constexpr (Grfs == 16) {
    CUTLASS_FMHA_AND_ASM(512, 256, CUTLASS_FMHA_AND_R16);
  } else if constexpr (Grfs == 32) {
    CUTLASS_FMHA_AND_ASM(1024, 512, CUTLASS_FMHA_AND_R32);
  } else {
    CUTLASS_FMHA_AND_ASM(2048, 1024, CUTLASS_FMHA_AND_R64);
  }
#else
  CUTE_INVALID_CONTROL_PATH("apply_pair_mask requires an Intel Xe SYCL device.");
#endif
}

#undef CUTLASS_FMHA_AND_ASM
#undef CUTLASS_FMHA_AND_R64
#undef CUTLASS_FMHA_AND_R32
#undef CUTLASS_FMHA_AND_R16
#undef CUTLASS_FMHA_AND_R8
#undef CUTLASS_FMHA_AND_PAIR
#undef CUTLASS_FMHA_AND_ROW

} // namespace MHA_NAMESPACE::collective::detail
