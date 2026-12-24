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

// XE_DPAS_TT with the A operand held as packed 32-bit words (AVector_ of the size of AVector),
// as produced by register shuffles: D = A * B (+ C) for bfloat16 A and B.

#include <cute/tensor.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <vector>

#include "cutlass_unit_test.h"
#include "utils.hpp"

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class DpasPackedAName;

namespace {

constexpr int kSgSize = intel::sg_size;
constexpr int kM = 8;
constexpr int kK = 16;
constexpr int kN = 16;

using Dpas = XE_DPAS_TT<kM, float, bfloat16_t>;
using Words4 = intel::vector_t<uint32_t, 4>;
using Words8 = intel::vector_t<uint32_t, 8>;
using Floats8 = intel::vector_t<float, 8>;
static_assert(sizeof(Words4) == sizeof(Dpas::AVector) && sizeof(Words8) == sizeof(Dpas::BVector));

// a_words: A (8 x 16 bfloat16, row-major) as 64 words; the register image of A is A in row-major
// order, so word j of work-item n is a_words[j * 16 + n]. b_words: B in VNNI order, word k of
// work-item n holds B(2k, n) in the low and B(2k + 1, n) in the high half.
template <bool kWithC>
void dpas_packed_a_kernel(uint32_t const* a_words, uint32_t const* b_words, float const* c_in, float* d_out) {
  const int lane = subgroup_lane();
  Words4 a;
  Words8 b;
  Floats8 c, d;
  CUTE_UNROLL
  for (int j = 0; j < 4; ++j) a[j] = a_words[j * kSgSize + lane];
  CUTE_UNROLL
  for (int k = 0; k < 8; ++k) b[k] = b_words[k * kSgSize + lane];
  CUTE_UNROLL
  for (int m = 0; m < kM; ++m) c[m] = c_in[m * kN + lane];
  if constexpr (kWithC) {
    Dpas::fma(d, a, b, c);
  } else {
    Dpas::fma(d, a, b);
  }
  CUTE_UNROLL
  for (int m = 0; m < kM; ++m) d_out[m * kN + lane] = d[m];
}

// Small integers are exact in bfloat16: the bfloat16 bits are the high half of the float bits.
uint16_t to_bfloat16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}

template <bool kWithC>
void check_dpas_packed_a() {
  std::vector<float> a(kM * kK), b(kK * kN), c(kM * kN, 0.f), expected(kM * kN);
  for (int m = 0; m < kM; ++m)
    for (int k = 0; k < kK; ++k) a[m * kK + k] = float((m + 3 * k) % 5 - 2);
  for (int k = 0; k < kK; ++k)
    for (int n = 0; n < kN; ++n) b[k * kN + n] = float((3 * k + n) % 7 - 3);
  if constexpr (kWithC) {
    for (int i = 0; i < kM * kN; ++i) c[i] = float(i % 11);
  }
  for (int m = 0; m < kM; ++m)
    for (int n = 0; n < kN; ++n) {
      float acc = c[m * kN + n];
      for (int k = 0; k < kK; ++k) acc += a[m * kK + k] * b[k * kN + n];
      expected[m * kN + n] = acc;
    }

  std::vector<uint32_t> a_words(kM * kK / 2), b_words(kK * kN / 2);
  for (int w = 0; w < kM * kK / 2; ++w) {
    a_words[w] = uint32_t(to_bfloat16_bits(a[2 * w])) | (uint32_t(to_bfloat16_bits(a[2 * w + 1])) << 16);
  }
  for (int k = 0; k < kK / 2; ++k)
    for (int n = 0; n < kN; ++n) {
      b_words[k * kN + n] = uint32_t(to_bfloat16_bits(b[2 * k * kN + n])) |
                            (uint32_t(to_bfloat16_bits(b[(2 * k + 1) * kN + n])) << 16);
    }

  auto d_a = to_device(a_words);
  auto d_b = to_device(b_words);
  auto d_c = to_device(c);
  cutlass::device_vector<float> d_d(kM * kN);
  launch<dpas_packed_a_kernel<kWithC>, DpasPackedAName<Int<int(kWithC)>>>(
      single_subgroup_launch(), d_a.data(), d_b.data(), d_c.data(), d_d.data());
  auto got = to_host(d_d);
  for (int i = 0; i < kM * kN; ++i) {
    EXPECT_EQ(got[i], expected[i]) << "D row " << i / kN << " column " << i % kN;
  }
}

} // namespace

TEST(CuTe_Xe_DpasPackedA, accumulating_fma_takes_a_as_packed_words) {
  check_dpas_packed_a<true>();
}

TEST(CuTe_Xe_DpasPackedA, null_accumulator_fma_takes_a_as_packed_words) {
  check_dpas_packed_a<false>();
}
