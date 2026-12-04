/* Copyright (C) 2026 Intel Corporation, All rights reserved.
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

// Bit-exact checks of the Xe bfloat16_t <-> float conversions over every encoding: the
// float -> bfloat16_t reorder for each rounding style, and bfloat16_t -> float widening.

#include <cute/tensor.hpp>
#include <cute/algorithm/reorder.hpp>
#include <cute/tensor_sg.hpp>
#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "cutlass_unit_test.h"

#include <cstdint>

using namespace cute;
using namespace cutlass;
using namespace compat::experimental;

// ============================================================================
// float -> bfloat16_t rounding, bit-exact
// ============================================================================
// The staged Xe_Reorder<UU, float, bfloat16_t> rounds to nearest even, and reorder<Round> with
// round_half_ulp_truncate_unguarded adds half an ulp and truncates. These tests hold each bit-exact
// to an integer reference over every fp32 encoding; with round to nearest even a NaN only has to
// stay a NaN, the unguarded style is checked bit for bit on NaNs too.

template<class...> class BfloatRoundingKernelName;

CUTE_HOST_DEVICE constexpr bool
bfloat16_bits_is_nan(uint16_t bits)
{
  return (bits & 0x7f80u) == 0x7f80u && (bits & 0x007fu) != 0;
}

// Round to nearest, ties to even, on the fp32 encoding: add half an ulp of bfloat16_t minus
// one, plus the lowest kept bit, and keep the high 16 bits. Finite values that round past the
// largest bfloat16_t become infinity; infinities and zeros keep their sign.
CUTE_HOST_DEVICE constexpr uint16_t
bfloat16_round_to_nearest_even_reference(uint32_t bits)
{
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Add half an ulp of bfloat16_t to the fp32 encoding and keep the high 16 bits, wrapping at 2^32.
CUTE_HOST_DEVICE constexpr uint16_t
bfloat16_round_half_ulp_unguarded_reference(uint32_t bits)
{
  return uint16_t((bits + 0x8000u) >> 16);
}

// Each subgroup converts ValuesPerThread * 16 consecutive fp32 encodings starting at
// first_encoding + subgroup * (ValuesPerThread * 16), and counts the results that differ
// from the reference. The smallest mismatching encoding goes to first_mismatch, and
// checked_count counts every value compared, so a kernel that never ran can't pass.
template <int ValuesPerThread, cutlass::FloatRoundStyle Round>
void
reorder_float_to_bfloat16_every_encoding_kernel(uint64_t first_encoding,
                                                unsigned long long* checked_count,
                                                unsigned long long* mismatch_count,
                                                unsigned long long* first_mismatch)
{
  constexpr int values_per_subgroup = ValuesPerThread * intel::sg_size;
  int const lane = ThreadIdxX() % intel::sg_size;
  uint64_t const subgroup = (uint64_t(BlockIdxX()) * BlockDimX() + ThreadIdxX()) / intel::sg_size;
  uint32_t const base = uint32_t(first_encoding + subgroup * values_per_subgroup);

  float src_local[ValuesPerThread];
  bfloat16_t dst_local[ValuesPerThread];
  CUTE_UNROLL
  for (int i = 0; i < ValuesPerThread; ++i) {
    src_local[i] = __builtin_bit_cast(float, base + uint32_t(lane + i * intel::sg_size));
  }

  auto src_tensor = make_tensor(make_rmem_ptr(src_local), make_layout(Shape<Int<ValuesPerThread>>{}));
  auto dst_tensor = make_tensor(make_rmem_ptr(dst_local), make_layout(Shape<Int<ValuesPerThread>>{}));
  constexpr auto sg_tv_layout = make_layout(Shape<Int<intel::sg_size>, Int<ValuesPerThread>>{},
                                            Stride<_1, Int<intel::sg_size>>{});
  auto src_sg = make_subgroup_tensor(src_tensor, sg_tv_layout);
  auto dst_sg = make_subgroup_tensor(dst_tensor, sg_tv_layout);
  // Identical src/dst layouts pick the UU float -> bfloat16_t atom, and an even value count per
  // lane takes its staged (coalesced) path, the path under test here.
  constexpr bool kNearestEven = Round == cutlass::FloatRoundStyle::round_to_nearest;
  using StagedAtom = Xe_Reorder<ReorderKind::UU, float, bfloat16_t, Round>;
  static_assert(cute::detail::CoalescedReorderAtom<StagedAtom, float, bfloat16_t>::value &&
                cute::detail::CoalescedReorderStagedAtom<StagedAtom>::value &&
                ValuesPerThread % cute::detail::CoalescedReorderDstStorage<bfloat16_t>::value == 0,
                "this test must reach the staged float -> bfloat16_t reorder");
  reorder<Round>(src_sg, dst_sg);

  unsigned long long local_mismatches = 0;
  unsigned long long local_first = ~0ull;
  CUTE_UNROLL
  for (int i = 0; i < ValuesPerThread; ++i) {
    uint32_t const bits = base + uint32_t(lane + i * intel::sg_size);
    bool const input_is_nan = (bits & 0x7fffffffu) > 0x7f800000u;
    bool matches;
    if constexpr (kNearestEven) {
      matches = input_is_nan
              ? bfloat16_bits_is_nan(dst_local[i].raw())
              : dst_local[i].raw() == bfloat16_round_to_nearest_even_reference(bits);
    } else {
      matches = dst_local[i].raw() == bfloat16_round_half_ulp_unguarded_reference(bits);
    }
    if (!matches) {
      ++local_mismatches;
      local_first = cute::min(local_first, (unsigned long long)bits);
    }
  }
  sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(*checked_count).fetch_add(ValuesPerThread);
  if (local_mismatches != 0) {
    sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*mismatch_count).fetch_add(local_mismatches);
    sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*first_mismatch).fetch_min(local_first);
  }
}

// All 2^32 fp32 encodings (every finite value, both infinities, both zeros, every
// subnormal and every NaN), bit for bit against the reference.
template <cutlass::FloatRoundStyle Round>
void
check_reorder_float_to_bfloat16_every_encoding() {
  constexpr int values_per_thread = 32;
  constexpr int threads_per_group = 256;
  constexpr uint64_t encodings_per_launch = uint64_t(1) << 30;
  constexpr uint64_t groups_per_launch = encodings_per_launch / (values_per_thread * threads_per_group);

  cutlass::device_vector<unsigned long long> checked_count(1, 0ull);
  cutlass::device_vector<unsigned long long> mismatch_count(1, 0ull);
  cutlass::device_vector<unsigned long long> first_mismatch(1, ~0ull);

  for (uint64_t first_encoding = 0; first_encoding < (uint64_t(1) << 32); first_encoding += encodings_per_launch) {
    launch<reorder_float_to_bfloat16_every_encoding_kernel<values_per_thread, Round>,
           BfloatRoundingKernelName<Int<values_per_thread>, Int<int(Round)>>>(
        launch_policy{compat::dim3(groups_per_launch), compat::dim3(threads_per_group),
                      kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}},
        first_encoding, checked_count.data(), mismatch_count.data(), first_mismatch.data());
  }
  compat::wait_and_throw();

  cutlass::host_vector<unsigned long long> host_checked = checked_count;
  cutlass::host_vector<unsigned long long> host_count = mismatch_count;
  cutlass::host_vector<unsigned long long> host_first = first_mismatch;
  EXPECT_EQ(host_checked[0], 1ull << 32);
  EXPECT_EQ(host_count[0], 0ull) << "first mismatch at fp32 bits 0x" << std::hex << host_first[0];
}

TEST(CuTe_Xe_Bfloat16_Conversion, conversion_float_to_bfloat16_rounds_to_nearest_even_on_every_encoding) {
  check_reorder_float_to_bfloat16_every_encoding<cutlass::FloatRoundStyle::round_to_nearest>();
}

TEST(CuTe_Xe_Bfloat16_Conversion, conversion_float_to_bfloat16_rounds_half_ulp_unguarded_on_every_encoding) {
  check_reorder_float_to_bfloat16_every_encoding<cutlass::FloatRoundStyle::round_half_ulp_truncate_unguarded>();
}

// ============================================================================
// bfloat16_t -> float widening, bit-exact
// ============================================================================
// bfloat16_t::operator float() and the per-lane NumericConverter<float, bfloat16_t>::convert(src, dst)
// widen with the native conversion on Xe. Both must give the fp32 encoding with the bfloat16_t bits
// on top and zeros below, for every encoding; a NaN only has to stay a NaN.

template<class...> class BfloatWideningKernelName;

// Each subgroup widens kValuesPerLane * 16 consecutive bfloat16_t encodings, through the scalar
// conversion when Vector is false and through the 8-per-lane register conversion when it is true.
template <bool Vector>
void
widen_bfloat16_every_encoding_kernel(unsigned long long* checked_count,
                                     unsigned long long* mismatch_count,
                                     unsigned long long* first_mismatch)
{
  constexpr int kValuesPerLane = 8;
  int const lane = ThreadIdxX() % intel::sg_size;
  uint32_t const subgroup = (BlockIdxX() * BlockDimX() + ThreadIdxX()) / intel::sg_size;
  uint32_t const base = subgroup * (kValuesPerLane * intel::sg_size);

  intel::ushort8 src;
  intel::float8 dst;
  CUTE_UNROLL
  for (int i = 0; i < kValuesPerLane; ++i) {
    src[i] = uint16_t(base + lane + i * intel::sg_size);
  }
  if constexpr (Vector) {
    NumericConverter<float, bfloat16_t>::convert(src, dst);
  } else {
    CUTE_UNROLL
    for (int i = 0; i < kValuesPerLane; ++i) {
      dst[i] = float(bfloat16_t::bitcast(src[i]));
    }
  }

  unsigned long long local_mismatches = 0;
  unsigned long long local_first = ~0ull;
  CUTE_UNROLL
  for (int i = 0; i < kValuesPerLane; ++i) {
    uint16_t const bits = src[i];
    uint32_t const widened = __builtin_bit_cast(uint32_t, float(dst[i]));
    bool const matches = bfloat16_bits_is_nan(bits)
                       ? (widened & 0x7fffffffu) > 0x7f800000u
                       : widened == (uint32_t(bits) << 16);
    if (!matches) {
      ++local_mismatches;
      local_first = cute::min(local_first, (unsigned long long)bits);
    }
  }
  sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(*checked_count).fetch_add(kValuesPerLane);
  if (local_mismatches != 0) {
    sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*mismatch_count).fetch_add(local_mismatches);
    sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*first_mismatch).fetch_min(local_first);
  }
}

template <bool Vector>
void
widen_bfloat16_every_encoding()
{
  constexpr int kValuesPerLane = 8;
  constexpr int kThreadsPerGroup = 256;
  constexpr uint32_t kEncodings = uint32_t(1) << 16;
  constexpr uint32_t kGroups = kEncodings / (kValuesPerLane * kThreadsPerGroup);

  cutlass::device_vector<unsigned long long> checked_count(1, 0ull);
  cutlass::device_vector<unsigned long long> mismatch_count(1, 0ull);
  cutlass::device_vector<unsigned long long> first_mismatch(1, ~0ull);
  launch<widen_bfloat16_every_encoding_kernel<Vector>, BfloatWideningKernelName<cute::bool_constant<Vector>>>(
      launch_policy{compat::dim3(kGroups), compat::dim3(kThreadsPerGroup),
                    kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}},
      checked_count.data(), mismatch_count.data(), first_mismatch.data());
  compat::wait_and_throw();

  cutlass::host_vector<unsigned long long> host_checked = checked_count;
  cutlass::host_vector<unsigned long long> host_count = mismatch_count;
  cutlass::host_vector<unsigned long long> host_first = first_mismatch;
  EXPECT_EQ(host_checked[0], (unsigned long long)kEncodings);
  EXPECT_EQ(host_count[0], 0ull) << "first mismatch at bfloat16_t bits 0x" << std::hex << host_first[0];
}

TEST(CuTe_Xe_Bfloat16_Conversion, conversion_bfloat16_to_float_is_exact_on_every_encoding) {
  widen_bfloat16_every_encoding<false>();
}

TEST(CuTe_Xe_Bfloat16_Conversion, conversion_bfloat16x8_to_float_is_exact_on_every_encoding) {
  widen_bfloat16_every_encoding<true>();
}
