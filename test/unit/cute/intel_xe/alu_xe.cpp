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
    \brief Unit tests for the element-wise bf16 Xe arithmetic atoms XE_MAD, XE_MUL, XE_ADD.

    Every form must give the exact result rounded once to bf16 (round to
    nearest even). Each form is checked, on the device and in the host
    reference (cutlass/util/reference/host/rounded_once.hpp), against
    hand-computed bits:
      - fma: fp32 results on a bf16 midpoint, and an exact midpoint plus or
        minus 2^-100, where rounding to fp32 first would differ; ties to even;
        a product above FLT_MAX, where an unfused multiply-add would differ;
        underflow and signed zeros.
      - mul and add: ties to even both ways, overflow to inf (including a tie
        at the overflow threshold), underflow to -0 or +0, and signed zeros.
    The device is also checked bit for bit against the reference on random
    inputs that mix normal values, ties, cancellation, product overflow,
    subnormals, zeros, infinities and NaN, with N = 16 (element pairs only),
    N = 5 (pairs plus one element) and a 32-lane sub-group (one element per
    instruction), using XeAluControlFlow::kConverged. The default form,
    kDivergent, is checked inside a lane-divergent branch: the active lanes
    must get the reference result. The reference is also checked under the
    other rounding modes.
*/

#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdint>
#include <random>
#if defined(__x86_64__)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

#include <cute/tensor.hpp>
#include <cute/arch/alu_xe.hpp>
#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "cutlass_unit_test.h"

#include <cutlass/bfloat16.h>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/reference/host/rounded_once.hpp>

using namespace cute;
using namespace compat::experimental;
using cutlass::Array;
using cutlass::bfloat16_t;
namespace ref = cutlass::reference::host;

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous
// namespace, so they carry Op::kId rather than the (internal) Op type.
template <class...> class AluKernelName;

namespace {

// Work-groups per launch: 64 x 16 lanes x N elements per case.
constexpr int kWorkGroups = 64;

// A hand-computed case: operand and result bf16 bits, from exact rational arithmetic.
struct HandCase { uint16_t a, b, c, want; char const* what; };

constexpr std::array<HandCase, 10> kMadCases = {{
  {0xbf36, 0xff40, 0x43db, 0x7f09, "fp32 result is a bf16 midpoint, exact is above"},
  {0xb8bc, 0xff10, 0xbe5f, 0x7853, "fp32 result is a bf16 midpoint, exact is below"},
  {0x3f81, 0x3fc0, 0x0000, 0x3fc2, "exact bf16 midpoint, ties to even"},
  {0x3f81, 0x3fc0, 0x0d80, 0x3fc2, "midpoint plus 2^-100 rounds up"},
  {0x3f81, 0x3fc0, 0x8d80, 0x3fc1, "midpoint minus 2^-100 rounds down"},
  {0x7f7f, 0x4000, 0xff7f, 0x7f7f, "product above FLT_MAX cancels to a finite result"},
  {0x7f7f, 0x4000, 0xff80, 0xff80, "product above FLT_MAX plus -inf is -inf"},
  {0x8080, 0x3a80, 0x0000, 0x8000, "-2^-136 underflows to -0"},
  {0x8000, 0x3f80, 0x0000, 0x0000, "-0 + +0 is +0"},
  {0x8000, 0x3f80, 0x8000, 0x8000, "-0 + -0 is -0"},
}};
constexpr std::array<HandCase, 6> kMulCases = {{
  {0x3f81, 0x3fc0, 0, 0x3fc2, "exact bf16 midpoint, ties up to even"},
  {0x3f83, 0x3fc0, 0, 0x3fc4, "exact bf16 midpoint, ties down to even"},
  {0x7f7f, 0x4000, 0, 0x7f80, "product above the bf16 range is +inf"},
  {0x8080, 0x3a80, 0, 0x8000, "-2^-136 underflows to -0"},
  {0x0001, 0x3f00, 0, 0x0000, "half the smallest subnormal ties to +0"},
  {0x8000, 0x3f80, 0, 0x8000, "-0 * 1 is -0"},
}};
constexpr std::array<HandCase, 8> kAddCases = {{
  {0x3f80, 0x3b80, 0, 0x3f80, "1 + 2^-8 ties down to even"},
  {0x3f81, 0x3b80, 0, 0x3f82, "tie rounds up to even"},
  {0x3f80, 0x3b81, 0, 0x3f81, "just above the tie rounds up"},
  {0x7f7f, 0x7b00, 0, 0x7f80, "max + half an ulp ties to +inf"},
  {0x7f7e, 0x7b00, 0, 0x7f7e, "below max + half an ulp ties to even"},
  {0x8000, 0x8000, 0, 0x8000, "-0 + -0 is -0"},
  {0x0000, 0x8000, 0, 0x0000, "+0 + -0 is +0"},
  {0x3f80, 0xbf80, 0, 0x0000, "1 + -1 is +0"},
}};

template <int N> using Frag = Array<bfloat16_t, N>;

struct Mad {
  static constexpr int kId = 0;
  static constexpr auto const& kCases = kMadCases;
  template <XeAluControlFlow Flow, int N> CUTE_HOST_DEVICE static void
  run(Frag<N>& d, Frag<N> const& a, Frag<N> const& b, Frag<N> const& c) {
    XE_MAD<bfloat16_t>::fma<Flow>(d, a, b, c);
  }
  static bfloat16_t reference(bfloat16_t a, bfloat16_t b, bfloat16_t c) {
    return ref::fma_rounded_once(a, b, c);
  }
};
struct Mul {
  static constexpr int kId = 1;
  static constexpr auto const& kCases = kMulCases;
  template <XeAluControlFlow Flow, int N> CUTE_HOST_DEVICE static void
  run(Frag<N>& d, Frag<N> const& a, Frag<N> const& b, Frag<N> const&) {
    XE_MUL<bfloat16_t>::mul<Flow>(d, a, b);
  }
  static bfloat16_t reference(bfloat16_t a, bfloat16_t b, bfloat16_t) {
    return ref::mul_rounded_once(a, b);
  }
};
struct Add {
  static constexpr int kId = 2;
  static constexpr auto const& kCases = kAddCases;
  template <XeAluControlFlow Flow, int N> CUTE_HOST_DEVICE static void
  run(Frag<N>& d, Frag<N> const& a, Frag<N> const& b, Frag<N> const&) {
    XE_ADD<bfloat16_t>::add<Flow>(d, a, b);
  }
  static bfloat16_t reference(bfloat16_t a, bfloat16_t b, bfloat16_t) {
    return ref::add_rounded_once(a, b);
  }
};

// Work-item g owns elements [g * N, g * N + N) of every operand. Every lane
// is active, so the kConverged form is used.
template <class Op, int N>
void alu_kernel(bfloat16_t const* a, bfloat16_t const* b, bfloat16_t const* c, bfloat16_t* d) {
  const int g = BlockIdxX() * BlockDimX() + ThreadIdxX();
  Frag<N> ra, rb, rc, rd;
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) {
    ra[i] = a[g * N + i];
    rb[i] = b[g * N + i];
    rc[i] = c[g * N + i];
  }
  Op::template run<XeAluControlFlow::kConverged, N>(rd, ra, rb, rc);
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) { d[g * N + i] = rd[i]; }
}

// Odd lanes compute with the default (kDivergent) form, even lanes skip the call.
template <class Op, int N>
void alu_divergent_kernel(bfloat16_t const* a, bfloat16_t const* b, bfloat16_t const* c,
                          bfloat16_t* d) {
  const int g = BlockIdxX() * BlockDimX() + ThreadIdxX();
  Frag<N> ra, rb, rc, rd;
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) {
    ra[i] = a[g * N + i];
    rb[i] = b[g * N + i];
    rc[i] = c[g * N + i];
    rd[i] = d[g * N + i];
  }
  if (ThreadIdxX() % 2 == 1) {
    Op::template run<XeAluControlFlow::kDivergent, N>(rd, ra, rb, rc);
  }
  CUTE_UNROLL
  for (int i = 0; i < N; ++i) { d[g * N + i] = rd[i]; }
}

uint16_t to_bits(bfloat16_t x) { return x.raw(); }
bfloat16_t from_bits(uint16_t u) { return bfloat16_t::bitcast(u); }
// NaN by bit pattern: the test may be built in a fast floating-point mode.
bool is_nan(bfloat16_t x) { return (x.raw() & 0x7fffu) > 0x7f80u; }

// Mostly normal values within 2^+-20, plus subnormals, zeros, the largest
// finite values (overflow), infinities and NaN.
uint16_t random_bf16_bits(std::mt19937& gen) {
  std::uniform_int_distribution<int> kind(0, 99), bit(0, 1), mant(0, 127), exp(127 - 20, 127 + 20);
  const int k = kind(gen);
  const uint16_t sign = uint16_t(bit(gen) << 15);
  if (k < 85) { return sign | uint16_t(exp(gen) << 7) | uint16_t(mant(gen)); }
  if (k < 92) { return sign | uint16_t(mant(gen)); }                       // subnormal or zero
  if (k < 96) { return sign | uint16_t(0xfe << 7) | uint16_t(mant(gen)); } // largest exponent
  if (k < 98) { return sign | 0x7f80; }                                     // infinity
  return sign | 0x7fc0 | uint16_t(mant(gen) & 0x3f);                        // NaN
}

// The reference needs IEEE subnormals; fast-math startup code may have
// turned on flush-to-zero and denormals-are-zero.
void use_ieee_subnormals() {
#if defined(__x86_64__)
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
#endif
}

struct RandomInputs {
  cutlass::host_vector<bfloat16_t> a, b, c;
  explicit RandomInputs(int n, unsigned seed) : a(n), b(n), c(n) {
    std::mt19937 gen(seed);
    for (int i = 0; i < n; ++i) {
      a[i] = from_bits(random_bf16_bits(gen));
      b[i] = from_bits(random_bf16_bits(gen));
      // Every fourth c cancels most of a * b.
      c[i] = (i % 4 == 0) ? bfloat16_t(-(float(a[i]) * float(b[i])))
                          : from_bits(random_bf16_bits(gen));
    }
  }
};

bool same_result(bfloat16_t got, bfloat16_t want) {
  return is_nan(want) ? is_nan(got) : to_bits(got) == to_bits(want);
}

template <class Op, int N, int SgSize>
void run_case() {
  use_ieee_subnormals();
  constexpr int kElems = kWorkGroups * SgSize * N;

  if constexpr (SgSize != intel::sg_size) {
    auto sizes = compat::get_current_device().template get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sizes.begin(), sizes.end(), size_t(SgSize)) == sizes.end()) {
      GTEST_SKIP() << "device has no " << SgSize << "-lane sub-group";
    }
  }

  RandomInputs in(kElems, N * 1000 + SgSize);
  cutlass::device_vector<bfloat16_t> da = in.a;
  cutlass::device_vector<bfloat16_t> db = in.b;
  cutlass::device_vector<bfloat16_t> dc = in.c;
  cutlass::device_vector<bfloat16_t> dd(kElems);

  launch<alu_kernel<Op, N>, AluKernelName<Int<Op::kId>, Int<N>, Int<SgSize>>>(
      launch_policy{compat::dim3(kWorkGroups), compat::dim3(SgSize),
                    kernel_properties{sycl_exp::sub_group_size<SgSize>}},
      da.data(), db.data(), dc.data(), dd.data());
  compat::wait_and_throw();
  cutlass::host_vector<bfloat16_t> hd = dd;

  int mismatches = 0;
  for (int i = 0; i < kElems; ++i) {
    bfloat16_t want = Op::reference(in.a[i], in.b[i], in.c[i]);
    if (!same_result(hd[i], want) && ++mismatches <= 8) {
      ADD_FAILURE() << "element " << i << ": a=" << float(in.a[i]) << " b=" << float(in.b[i])
                    << " c=" << float(in.c[i]) << " got=" << float(hd[i]) << " (0x" << std::hex
                    << to_bits(hd[i]) << ") want=" << float(want) << " (0x" << to_bits(want)
                    << std::dec << ")";
    }
  }
  EXPECT_EQ(mismatches, 0) << "of " << kElems << " elements";
}

// The default form inside a lane-divergent branch, 16 lanes: the odd lanes
// must get the reference result. The even lanes skip the call and must hold
// the NaN sentinel d was loaded with.
template <class Op>
void run_divergent_case() {
  use_ieee_subnormals();
  constexpr int N = 4;
  constexpr int kElems = kWorkGroups * intel::sg_size * N;
  bfloat16_t const sentinel = from_bits(0x7f8b);

  RandomInputs in(kElems, 4242);
  cutlass::host_vector<bfloat16_t> hd0(kElems, sentinel);
  cutlass::device_vector<bfloat16_t> da = in.a;
  cutlass::device_vector<bfloat16_t> db = in.b;
  cutlass::device_vector<bfloat16_t> dc = in.c;
  cutlass::device_vector<bfloat16_t> dd = hd0;

  launch<alu_divergent_kernel<Op, N>, AluKernelName<Int<Op::kId>, Int<N>, Int<-1>>>(
      launch_policy{compat::dim3(kWorkGroups), compat::dim3(intel::sg_size),
                    kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}},
      da.data(), db.data(), dc.data(), dd.data());
  compat::wait_and_throw();
  cutlass::host_vector<bfloat16_t> hd = dd;

  int mismatches = 0;
  for (int i = 0; i < kElems; ++i) {
    bool const active = (i / N) % intel::sg_size % 2 == 1;
    bfloat16_t const want = active ? Op::reference(in.a[i], in.b[i], in.c[i]) : sentinel;
    bool const ok = active ? same_result(hd[i], want) : to_bits(hd[i]) == to_bits(sentinel);
    if (!ok && ++mismatches <= 8) {
      ADD_FAILURE() << "element " << i << (active ? " (active)" : " (inactive)") << ": got 0x"
                    << std::hex << to_bits(hd[i]) << " want 0x" << to_bits(want) << std::dec;
    }
  }
  EXPECT_EQ(mismatches, 0) << "of " << kElems << " elements";
}

// The hand-computed cases in the reference and on the device (element pairs
// in a 16-lane sub-group, each case repeated across the lanes).
template <class Op>
void run_hand_cases() {
  use_ieee_subnormals();
  constexpr int N = 2;
  constexpr int kElems = intel::sg_size * N;
  constexpr int kCount = int(Op::kCases.size());
  static_assert(kElems >= kCount, "one lane element per case");
  cutlass::host_vector<bfloat16_t> ha(kElems), hb(kElems), hc(kElems);
  for (int i = 0; i < kElems; ++i) {
    HandCase const& k = Op::kCases[i % kCount];
    ha[i] = from_bits(k.a);
    hb[i] = from_bits(k.b);
    hc[i] = from_bits(k.c);
  }
  for (int i = 0; i < kCount; ++i) {
    EXPECT_EQ(to_bits(Op::reference(ha[i], hb[i], hc[i])), Op::kCases[i].want)
        << "reference: " << Op::kCases[i].what;
  }
  cutlass::device_vector<bfloat16_t> da = ha;
  cutlass::device_vector<bfloat16_t> db = hb;
  cutlass::device_vector<bfloat16_t> dc = hc;
  cutlass::device_vector<bfloat16_t> dd(kElems);
  launch<alu_kernel<Op, N>, AluKernelName<Int<Op::kId>, Int<N>, Int<0>>>(
      launch_policy{compat::dim3(1), compat::dim3(intel::sg_size),
                    kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}},
      da.data(), db.data(), dc.data(), dd.data());
  compat::wait_and_throw();
  cutlass::host_vector<bfloat16_t> hd = dd;
  for (int i = 0; i < kElems; ++i) {
    EXPECT_EQ(to_bits(hd[i]), Op::kCases[i % kCount].want)
        << "device element " << i << ": " << Op::kCases[i % kCount].what;
  }
}

// The reference rounds to nearest even whatever the caller's rounding mode,
// and leaves that mode in place.
template <class Op>
void check_reference_rounding_mode(int mode) {
  ASSERT_EQ(std::fesetround(mode), 0);
  for (HandCase const& k : Op::kCases) {
    EXPECT_EQ(to_bits(Op::reference(from_bits(k.a), from_bits(k.b), from_bits(k.c))), k.want)
        << "mode " << mode << ": " << k.what;
  }
  EXPECT_EQ(std::fegetround(), mode);
  std::fesetround(FE_TONEAREST);
}

} // namespace

TEST(CuTe_Xe_Alu, reference_rounds_to_nearest_in_every_rounding_mode) {
  use_ieee_subnormals();
  for (int mode : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
    check_reference_rounding_mode<Mad>(mode);
    check_reference_rounding_mode<Mul>(mode);
    check_reference_rounding_mode<Add>(mode);
  }
}

TEST(CuTe_Xe_Alu, bf16_fma_rounds_exact_result_once) { run_hand_cases<Mad>(); }
TEST(CuTe_Xe_Alu, bf16_mul_rounds_exact_result_once) { run_hand_cases<Mul>(); }
TEST(CuTe_Xe_Alu, bf16_add_rounds_exact_result_once) { run_hand_cases<Add>(); }
TEST(CuTe_Xe_Alu, bf16_fma_rounds_once_on_random_inputs) { run_case<Mad, 16, 16>(); }
TEST(CuTe_Xe_Alu, bf16_fma_odd_element_count_rounds_once) { run_case<Mad, 5, 16>(); }
TEST(CuTe_Xe_Alu, bf16_fma_32_lane_sub_group_rounds_once) { run_case<Mad, 16, 32>(); }
TEST(CuTe_Xe_Alu, bf16_mul_rounds_once_on_random_inputs) { run_case<Mul, 16, 16>(); }
TEST(CuTe_Xe_Alu, bf16_mul_odd_element_count_rounds_once) { run_case<Mul, 5, 16>(); }
TEST(CuTe_Xe_Alu, bf16_mul_32_lane_sub_group_rounds_once) { run_case<Mul, 16, 32>(); }
TEST(CuTe_Xe_Alu, bf16_add_rounds_once_on_random_inputs) { run_case<Add, 16, 16>(); }
TEST(CuTe_Xe_Alu, bf16_add_odd_element_count_rounds_once) { run_case<Add, 5, 16>(); }
TEST(CuTe_Xe_Alu, bf16_add_32_lane_sub_group_rounds_once) { run_case<Add, 16, 32>(); }
TEST(CuTe_Xe_Alu, bf16_fma_in_divergent_branch_rounds_once_on_active_lanes) { run_divergent_case<Mad>(); }
TEST(CuTe_Xe_Alu, bf16_mul_in_divergent_branch_rounds_once_on_active_lanes) { run_divergent_case<Mul>(); }
TEST(CuTe_Xe_Alu, bf16_add_in_divergent_branch_rounds_once_on_active_lanes) { run_divergent_case<Add>(); }
