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
    \brief Host references for bf16 element-wise arithmetic rounded once.

    fma_rounded_once / mul_rounded_once / add_rounded_once return the exact
    result of a * b + c, a * b or a + b (bf16 operands) rounded once to bf16:
    round to nearest even, IEEE subnormals, signed zeros and infinities. For
    the fma that is not bf16(fp32(a * b + c)): the two
    differ where the fp32 result is a bf16 midpoint. This is what the Xe3p
    XE_MAD / XE_MUL / XE_ADD atoms (cute/arch/alu_xe.hpp) compute.

    The results do not depend on the caller's rounding mode (it rounds to
    nearest and puts the caller's mode back) or on reassociation and
    contraction flags (the arithmetic is compiled with precise semantics, and
    inf/NaN are classified by bit pattern). They need inf and NaN, so a
    translation unit built with -ffinite-math-only (or -ffast-math) is
    rejected at compile time. They assume IEEE subnormals: no flush-to-zero or
    denormals-are-zero mode, which fast-math startup code may turn on.
*/

#pragma once

#include <cfenv>
#include <cstdint>
#include <cstring>

#include "cutlass/numeric_types.h"

// -ffinite-math-only (part of -ffast-math) lets the compiler assume that no
// float value, argument or result is inf or NaN, so inf results could not be
// returned. The default floating-point models of icpx and GCC are fine.
// GCC reports the mode in __FINITE_MATH_ONLY__; clang always defines that as
// 0 and defines __FAST_MATH__ while finite math is on.
#if (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    (defined(__clang__) && defined(__FAST_MATH__))
#error "rounded_once.hpp needs inf and NaN: build this translation unit with -fno-finite-math-only"
#endif

// Precise floating-point semantics and a dynamic rounding mode for a function,
// whatever the translation unit's flags: clang uses the pragmas at the top of
// the function body (host compilation only; this is host code), GCC this attribute.
#if defined(__GNUC__) && !defined(__clang__)
#define CUTLASS_REFERENCE_PRECISE_FP __attribute__((optimize("no-fast-math", "rounding-math")))
#else
#define CUTLASS_REFERENCE_PRECISE_FP
#endif
#if defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
#define CUTLASS_REFERENCE_PRECISE_FP_BODY \
  _Pragma("float_control(precise, on)") _Pragma("STDC FENV_ACCESS ON")
#else
#define CUTLASS_REFERENCE_PRECISE_FP_BODY
#endif

namespace cutlass::reference::host {

namespace detail {

inline uint32_t float_bits(float x) { uint32_t u; std::memcpy(&u, &x, sizeof(u)); return u; }
inline float float_from_bits(uint32_t u) { float x; std::memcpy(&x, &u, sizeof(x)); return x; }

constexpr uint32_t kFloatSignBit = 0x80000000u;
constexpr uint32_t kFloatInfBits = 0x7f800000u;
constexpr uint32_t kFloatQuietNanBits = 0x7fc00000u;

inline bool is_finite(double x) {
  uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  constexpr uint64_t kExponentMask = 0x7ff0000000000000ull;
  return (u & kExponentMask) != kExponentMask;
}

inline bool is_nan(double x) {
  uint64_t u;
  std::memcpy(&u, &x, sizeof(u));
  return (u & ~(uint64_t(1) << 63)) > 0x7ff0000000000000ull;
}

// The neighbouring floats of a float that is not NaN (+-0 count as one value;
// below -inf and above +inf are not needed).
inline float next_float_up(float x) {
  uint32_t const u = float_bits(x);
  if ((u & ~kFloatSignBit) == 0) { return float_from_bits(1); }
  return float_from_bits((u & kFloatSignBit) ? u - 1 : u + 1);
}
inline float next_float_down(float x) {
  uint32_t const u = float_bits(x);
  if ((u & ~kFloatSignBit) == 0) { return float_from_bits(kFloatSignBit | 1); }
  return float_from_bits((u & kFloatSignBit) ? u + 1 : u - 1);
}

// fp32 -> bf16, round to nearest even, for a value that is not NaN (+-inf stays +-inf).
inline cutlass::bfloat16_t bf16_round_to_nearest_even(float x) {
  uint32_t const u = float_bits(x);
  uint32_t const lsb = (u >> 16) & 1;
  return cutlass::bfloat16_t::bitcast(uint16_t((u + 0x7fffu + lsb) >> 16));
}

// Sets round to nearest for its lifetime, then restores the caller's mode.
class RoundToNearestScope {
  int const saved_ = std::fegetround();
 public:
  RoundToNearestScope() { if (saved_ != FE_TONEAREST) { std::fesetround(FE_TONEAREST); } }
  ~RoundToNearestScope() { if (saved_ != FE_TONEAREST) { std::fesetround(saved_); } }
  RoundToNearestScope(RoundToNearestScope const&) = delete;
  RoundToNearestScope& operator=(RoundToNearestScope const&) = delete;
};

// The exact value p + c (p, c doubles) rounded once to bf16, round to nearest
// even. p is exact (a bf16 * bf16 product, or a single operand; a product
// alone passes c = -0.0, the additive identity that keeps a -0); the sum is
// split into s + e exactly (TwoSum) and the rounding direction of a tie or of
// the bf16 step is taken from e.
CUTLASS_REFERENCE_PRECISE_FP inline cutlass::bfloat16_t round_sum_once(double p, double c) {
  CUTLASS_REFERENCE_PRECISE_FP_BODY
  RoundToNearestScope const round_to_nearest;
  double const s = p + c;
  if (!is_finite(s)) {
    if (!is_nan(s)) { return bf16_round_to_nearest_even(static_cast<float>(s)); }  // +-inf
    return cutlass::bfloat16_t::bitcast(uint16_t(kFloatQuietNanBits >> 16));
  }
  double const t = s - p;
  double const e = (p - (s - t)) + (c - t);
  float const f = static_cast<float>(s);
  if (static_cast<double>(f) == s && e == 0) {
    return bf16_round_to_nearest_even(f);
  }
  // The two floats around the exact value (f may have overflowed to +-inf).
  float lo, hi;
  if (static_cast<double>(f) == s) {
    lo = e > 0 ? f : next_float_down(f);
    hi = e > 0 ? next_float_up(f) : f;
  } else if (static_cast<double>(f) < s) {
    lo = f;
    hi = next_float_up(f);
  } else {
    lo = next_float_down(f);
    hi = f;
  }
  // Round to odd into fp32, then to nearest even into bf16: exact, since bf16
  // has at least two fewer significand bits than fp32.
  return bf16_round_to_nearest_even((float_bits(lo) & 1) ? lo : hi);
}

} // namespace detail

/// d = a * b + c, the exact value rounded once to bf16.
CUTLASS_REFERENCE_PRECISE_FP inline cutlass::bfloat16_t
fma_rounded_once(cutlass::bfloat16_t a, cutlass::bfloat16_t b, cutlass::bfloat16_t c) {
  CUTLASS_REFERENCE_PRECISE_FP_BODY
  // A bf16 * bf16 product is exact in double.
  return detail::round_sum_once(double(float(a)) * double(float(b)), double(float(c)));
}

/// d = a * b, the exact value rounded once to bf16.
CUTLASS_REFERENCE_PRECISE_FP inline cutlass::bfloat16_t
mul_rounded_once(cutlass::bfloat16_t a, cutlass::bfloat16_t b) {
  CUTLASS_REFERENCE_PRECISE_FP_BODY
  return detail::round_sum_once(double(float(a)) * double(float(b)), -0.0);
}

/// d = a + b, the exact value rounded once to bf16.
CUTLASS_REFERENCE_PRECISE_FP inline cutlass::bfloat16_t
add_rounded_once(cutlass::bfloat16_t a, cutlass::bfloat16_t b) {
  CUTLASS_REFERENCE_PRECISE_FP_BODY
  return detail::round_sum_once(double(float(a)), double(float(b)));
}

} // namespace cutlass::reference::host

#undef CUTLASS_REFERENCE_PRECISE_FP_BODY
#undef CUTLASS_REFERENCE_PRECISE_FP
