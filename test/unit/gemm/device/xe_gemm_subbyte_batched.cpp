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
    \brief Batched (L > 1) GEMM on packed 4-bit operands (e2m1, plain and MX block-scaled).

    Each batch of an L-batched launch must equal the same GEMM run alone (L = 1) on that
    batch's slice of A, B and the scales. The launch API picks the tile from (M, N, K) only,
    so both launches run the same kernel and the outputs must match bit for bit. A sub-byte
    operand whose batch offset is taken in bytes instead of elements reads the wrong slice
    (or past the buffer) for every batch but the first.
*/

#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"

#include "gemm/runner/gemm_api.hpp"

namespace {

using cutlass::apps::gemm::GemmLaunchOptions;

struct SubbyteGemmType {
  char const *name;
  bool block_scaled;  // MX: one ue8m0 scale per 32 K elements for A and for B
  int d_bytes;        // bytes per D element
};

constexpr int kElementsPerByte = 2;  // e2m1
constexpr int kScaleGroupK = 32;

bool is_registered(char const *gemm_type) {
  for (auto const &t : cutlass::apps::gemm::gemm_types()) {
    if (t == gemm_type) {
      return true;
    }
  }
  return false;
}

std::vector<uint8_t> random_bytes(size_t count, uint32_t seed, int lo = 0, int hi = 255) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> dist(lo, hi);
  std::vector<uint8_t> v(count);
  for (auto &x : v) {
    x = static_cast<uint8_t>(dist(gen));
  }
  return v;
}

void check_batches_match_unbatched(SubbyteGemmType const &type, int m, int n, int k, int l) {
  if (!is_registered(type.name)) {
    GTEST_SKIP() << type.name << " is not compiled into this build";
  }

  size_t const a_batch = size_t(m) * k / kElementsPerByte;
  size_t const b_batch = size_t(n) * k / kElementsPerByte;
  int const scale_k = (k + kScaleGroupK - 1) / kScaleGroupK;
  size_t const sa_batch = type.block_scaled ? size_t(m) * scale_k : 0;
  size_t const sb_batch = type.block_scaled ? size_t(n) * scale_k : 0;
  size_t const d_batch = size_t(m) * n * type.d_bytes;

  // Every 4-bit code is a finite e2m1 value. Scales stay near 2^0 (ue8m0 bias 127).
  auto const a = random_bytes(a_batch * l, 1);
  auto const b = random_bytes(b_batch * l, 2);
  auto const sa = random_bytes(sa_batch * l, 3, 125, 129);
  auto const sb = random_bytes(sb_batch * l, 4, 125, 129);

  cutlass::DeviceAllocation<uint8_t> d_a(a.size()), d_b(b.size()), d_d(d_batch * l);
  cutlass::DeviceAllocation<uint8_t> d_sa(sa.size()), d_sb(sb.size()), d_ref(d_batch);
  d_a.copy_from_host(a.data());
  d_b.copy_from_host(b.data());
  if (type.block_scaled) {
    d_sa.copy_from_host(sa.data());
    d_sb.copy_from_host(sb.data());
  }

  GemmLaunchOptions batched;
  batched.l = l;
  batched.synchronize = true;
  std::string config;
  ASSERT_EQ(cutlass::apps::gemm::gemm_launch(
                type.name, d_a.get(), d_b.get(), d_d.get(), m, n, k,
                type.block_scaled ? d_sa.get() : nullptr, type.block_scaled ? d_sb.get() : nullptr,
                nullptr, nullptr, batched, &config),
            cutlass::Status::kSuccess)
      << type.name << " MNKL=" << m << "x" << n << "x" << k << "x" << l;
  std::vector<uint8_t> out(d_batch * l);
  d_d.copy_to_host(out.data());

  GemmLaunchOptions single;
  single.synchronize = true;
  std::vector<uint8_t> ref(d_batch);
  for (int batch = 0; batch < l; ++batch) {
    ASSERT_EQ(cutlass::apps::gemm::gemm_launch(
                  type.name, d_a.get() + batch * a_batch, d_b.get() + batch * b_batch, d_ref.get(),
                  m, n, k, type.block_scaled ? d_sa.get() + batch * sa_batch : nullptr,
                  type.block_scaled ? d_sb.get() + batch * sb_batch : nullptr, nullptr, nullptr,
                  single),
              cutlass::Status::kSuccess);
    d_ref.copy_to_host(ref.data());
    EXPECT_EQ(std::memcmp(ref.data(), out.data() + batch * d_batch, d_batch), 0)
        << type.name << " (" << config << ") MNKL=" << m << "x" << n << "x" << k << "x" << l
        << ": batch " << batch << " differs from the same GEMM run unbatched";
  }
}

// M*N and the A/B batch strides are multiples of 512 bits, as can_implement requires for L > 1.
struct Shape { int m, n, k; };
constexpr Shape kShapes[] = {{64, 320, 4096}, {128, 256, 1024}};
constexpr int kBatches[] = {2, 3};

void check_all_shapes(SubbyteGemmType const &type) {
  for (auto const &s : kShapes) {
    for (int l : kBatches) {
      check_batches_match_unbatched(type, s.m, s.n, s.k, l);
    }
  }
}

}  // namespace

TEST(XE_Device_Gemm_e2m1_batched, fp32_out_each_batch_matches_unbatched) {
  check_all_shapes({"GemmE2M1FP32_RCR", false, 4});
}

TEST(XE_Device_Gemm_e2m1_batched, bf16_out_each_batch_matches_unbatched) {
  check_all_shapes({"GemmE2M1BF16_RCR", false, 2});
}

TEST(XE_Device_Gemm_mxfp4_batched, fp32_out_each_batch_matches_unbatched) {
  check_all_shapes({"GemmMxE2M1FP32_RCR", true, 4});
}

TEST(XE_Device_Gemm_mxfp4_batched, bf16_out_each_batch_matches_unbatched) {
  check_all_shapes({"GemmMxE2M1BF16_RCR", true, 2});
}
