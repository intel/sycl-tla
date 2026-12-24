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

// Block 2D loads at a static (X, Y) offset from a hoisted payload (XE_LOAD_2D,
// XE_LOAD_2D_VNNI, XE_LOAD_2D_TRANSPOSE ::copy<X, Y>) and the cache policies that reach the
// message. The load at offset (X, Y) from a payload at (X0, Y0) must equal the load at offset
// (0, 0) from a payload created at (X0 + X, Y0 + Y).

#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/arch/copy_xe_2d.hpp>
#include <cute/util/xe_2d_payload.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "cutlass_unit_test.h"

using namespace cute;
using namespace compat::experimental;

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...>
class Load2DOffsetKernelName;

namespace {

constexpr int kSg = 16;
constexpr int kRows = 64;
constexpr int kPitchDwords = 64;  // 256 B rows

// Dwords per lane of one message of Op.
template <class Op>
constexpr int kRegDwords = Op::CopyBits * Op::AtomWidth * Op::AtomHeight / (32 * kSg);

template <class Op, int X, int Y, int X0, int Y0>
void load_offset_kernel(uint32_t const *src, uint32_t *offset_regs, uint32_t *moved_regs) {
  constexpr int N = kRegDwords<Op>;
  const int lane = int(sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id());
  int *payload = intel::block_2d_payload(src, kPitchDwords * 4, kRows, kPitchDwords * 4,
                                         Op::AtomWidth / Op::BlockCount, Op::AtomHeight,
                                         Op::BlockCount, X0, Y0);
  uint32_t a[N];
  Op::template copy<X, Y>(payload, a);

  int *moved_payload = intel::block_2d_payload(src, kPitchDwords * 4, kRows, kPitchDwords * 4,
                                               Op::AtomWidth / Op::BlockCount, Op::AtomHeight,
                                               Op::BlockCount, X0 + X, Y0 + Y);
  uint32_t b[N];
  Op::copy(moved_payload, b);

  CUTE_UNROLL
  for (int w = 0; w < N; ++w) {
    offset_regs[w * kSg + lane] = a[w];
    moved_regs[w * kSg + lane] = b[w];
  }
}

template <class Op, int X, int Y, int X0 = 4, int Y0 = 8>
std::vector<uint32_t> check_load_offset() {
  constexpr int N = kRegDwords<Op>;
  cutlass::host_vector<uint32_t> host_src(kRows * kPitchDwords);
  for (int i = 0; i < kRows * kPitchDwords; ++i) host_src[i] = 0x10000u + uint32_t(i);
  cutlass::device_vector<uint32_t> src = host_src;
  cutlass::device_vector<uint32_t> offset_regs(N * kSg);
  cutlass::device_vector<uint32_t> moved_regs(N * kSg);
  launch<load_offset_kernel<Op, X, Y, X0, Y0>,
         Load2DOffsetKernelName<Op, C<X>, C<Y>, C<X0>, C<Y0>>>(
      launch_policy{compat::dim3(1), compat::dim3(kSg),
                    kernel_properties{sycl_exp::sub_group_size<kSg>}},
      src.data(), offset_regs.data(), moved_regs.data());
  compat::wait_and_throw();
  cutlass::host_vector<uint32_t> a = offset_regs;
  cutlass::host_vector<uint32_t> b = moved_regs;
  for (int i = 0; i < N * kSg; ++i) {
    EXPECT_EQ(a[i], b[i]) << "register dword " << i;
  }
  return std::vector<uint32_t>(a.data(), a.data() + a.size());
}

} // namespace

TEST(CuTe_Xe_Load2DOffset, load_at_offset_reads_shifted_block) {
  using Load = XE_LOAD_2D<32, 8, 16>;
  auto regs = check_load_offset<Load, 2, 3>();
  // Register r, lane n is the dword at row Y0 + Y + r, column X0 + X + n.
  for (int r = 0; r < 8; ++r) {
    for (int n = 0; n < kSg; ++n) {
      EXPECT_EQ(regs[r * kSg + n], 0x10000u + uint32_t((8 + 3 + r) * kPitchDwords + 4 + 2 + n));
    }
  }
  check_load_offset<Load, 0, 0>();
  check_load_offset<Load, 5, 7>();
}

TEST(CuTe_Xe_Load2DOffset, two_block_load_at_offset_reads_shifted_blocks) {
  check_load_offset<XE_LOAD_2D<16, 8, 32, 16>, 4, 2>();
}

TEST(CuTe_Xe_Load2DOffset, vnni_load_at_offset_reads_shifted_block) {
  check_load_offset<XE_LOAD_2D_VNNI<16, 16, 16>, 2, 5>();
  check_load_offset<XE_LOAD_2D_VNNI<16, 16, 16>, 0, 0>();
}

TEST(CuTe_Xe_Load2DOffset, transpose_load_at_offset_reads_shifted_block) {
  check_load_offset<XE_LOAD_2D_TRANSPOSE<32, 16, 8>, 1, 4>();
  check_load_offset<XE_LOAD_2D_TRANSPOSE<32, 16, 8>, 0, 0>();
}

// The cache policy is part of the op type, so the block-2D traits and factory take any policy.
using VnniCaOp = XE_LOAD_2D_VNNI<16, 16, 16, 16, XeLoadCachePolicy::kCA_CA_CA>;
using TransposeCaOp = XE_LOAD_2D_TRANSPOSE<32, 16, 8, XeLoadCachePolicy::kCA_CA_CA>;
static_assert(is_xe_block_2d_atom_v<VnniCaOp>);
static_assert(is_xe_block_2d_atom_v<TransposeCaOp>);
using VnniCaCopy = decltype(make_block_2d_copy<uint16_t>(VnniCaOp{}, Stride<int, _1>{}));
using TransposeCaCopy = decltype(make_block_2d_copy<uint32_t>(TransposeCaOp{}, Stride<_1, int>{}));

#if (SYCL_INTEL_TARGET == 35)
// Non-default cache policies are L1.L2.L3 controls, Xe35 only.
TEST(XE35_CuTe_Xe_Load2DOffset, load_at_offset_with_cache_policies_reads_shifted_block) {
  check_load_offset<XE_LOAD_2D<32, 8, 16, 16, XeLoadCachePolicy::kCA_CA_CA>, 2, 3>();
  check_load_offset<XE_LOAD_2D<32, 8, 16, 16, XeLoadCachePolicy::kST_CA_CA>, 2, 3>();
  check_load_offset<XE_LOAD_2D_VNNI<16, 16, 16, 16, XeLoadCachePolicy::kCA_CA_CA>, 2, 5>();
  check_load_offset<XE_LOAD_2D_TRANSPOSE<32, 16, 8, XeLoadCachePolicy::kCA_CA_CA>, 1, 4>();
}
#endif
