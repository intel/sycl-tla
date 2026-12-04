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
 *  \brief The 00_gemm benchmark's verification (benchmarks/applications/00_gemm/benchmark_verify.hpp)
 *         against a GEMM whose accumulator is narrower than fp32 (bf16): a kernel output that is
 *         the exact product, rounded once to bf16, has to pass at every K the benchmark runs, in
 *         both the device and the host reference, and an output 25% off has to fail (the
 *         comparison divides by |ref| + |D|, so 25% off reads as 11%, past the bf16 tolerance at
 *         K = 8192; 10% off would read as 4.8% and pass).
 *
 *         Unit products summed one at a time in bf16 stop growing at 256 (256 + 1 rounds back to
 *         256), so a reference that sums in the accumulator type itself fails every such row at
 *         K >= 512. The host test only sees that in a build without oneMKL: with it the host
 *         reference is cblas_sgemm, whatever the compute type.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <sstream>
#include <type_traits>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/util/device_memory.h"

#include "benchmark_verify.hpp"

namespace {

using cutlass::benchmark::ReferenceAccumulator;
using cutlass::benchmark::VerifyMode;

static_assert(std::is_same_v<ReferenceAccumulator<cutlass::bfloat16_t>, float>);
static_assert(std::is_same_v<ReferenceAccumulator<cutlass::half_t>, float>);
static_assert(std::is_same_v<ReferenceAccumulator<float>, float>);
static_assert(std::is_same_v<ReferenceAccumulator<double>, double>);
static_assert(std::is_same_v<ReferenceAccumulator<int32_t>, int32_t>);

using ElementAccumulator = cutlass::bfloat16_t;
using ElementCompute = cutlass::bfloat16_t;
using ElementC = cutlass::bfloat16_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementMMAVerify = float;
using Layout = cutlass::layout::RowMajor;
using ProblemShape = cute::Shape<int, int, int, int>;

/// A, B and D of one M x N x K x L problem, on the device. A and B hold multiples of 0.5 in
/// [0.5, 2], so every product and every partial sum up to K = 8192 is exact in fp32; D is that
/// exact result rounded once to bf16, scaled by `d_scale`, the way a correct kernel with a
/// bf16 accumulator (and bf16 output) would get within one rounding of it.
struct Problem {
  ProblemShape shape;
  cutlass::DeviceAllocation<ElementMMAVerify> A, B;
  cutlass::DeviceAllocation<ElementC> C;
  cutlass::DeviceAllocation<ElementOutput> D, ref_D;

  Problem(int m, int n, int k, int l, float d_scale) : shape(m, n, k, l) {
    std::vector<ElementMMAVerify> host_A(std::size_t(m) * k * l), host_B(std::size_t(k) * n * l);
    for (int b = 0; b < l; ++b) {
      for (int i = 0; i < m; ++i)
        for (int p = 0; p < k; ++p)
          host_A[(std::size_t(b) * m + i) * k + p] = 0.5f * float(1 + (i + p + b) % 4);
      for (int p = 0; p < k; ++p)
        for (int j = 0; j < n; ++j)
          host_B[(std::size_t(b) * k + p) * n + j] = 0.5f * float(1 + (p + 2 * j) % 3);
    }
    std::vector<ElementOutput> host_D(std::size_t(m) * n * l);
    for (int b = 0; b < l; ++b)
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
          double sum = 0;
          for (int p = 0; p < k; ++p)
            sum += double(host_A[(std::size_t(b) * m + i) * k + p]) *
                   double(host_B[(std::size_t(b) * k + p) * n + j]);
          host_D[(std::size_t(b) * m + i) * n + j] = ElementOutput(float(sum) * d_scale);
        }
    std::vector<ElementC> host_C(host_D.size(), ElementC(0));

    A.reset(host_A.size());
    B.reset(host_B.size());
    C.reset(host_C.size());
    D.reset(host_D.size());
    ref_D.reset(host_D.size());
    cutlass::device_memory::copy_to_device(A.get(), host_A.data(), host_A.size());
    cutlass::device_memory::copy_to_device(B.get(), host_B.data(), host_B.size());
    cutlass::device_memory::copy_to_device(C.get(), host_C.data(), host_C.size());
    cutlass::device_memory::copy_to_device(D.get(), host_D.data(), host_D.size());
    compat::wait();
  }

  bool verify(VerifyMode mode) {
    int const k = cute::get<2>(shape);
    auto const tol = cutlass::benchmark::tolerance_for<ElementAccumulator>(
        k, cute::sizeof_bits_v<cutlass::float_e4m3_t>);
    std::ostringstream label;
    auto no_fusion = [](std::vector<ElementOutput>&, int, int, int) {};
    return cutlass::benchmark::run_verify<ProblemShape, ElementCompute, ElementC, ElementOutput,
                                          ElementAccumulator, ElementMMAVerify, Layout, Layout,
                                          Layout, Layout>(
        mode, shape, ElementCompute(1), ElementCompute(0), A, B, C, D, ref_D, no_fusion, tol,
        label);
  }
};

constexpr int kKValues[] = {32, 1024, 4096, 8192};

TEST(XE_Gemm_BenchmarkVerify, bf16_accumulator_exact_result_passes_device_reference) {
  for (int k : kKValues) {
    Problem problem(8, 64, k, 2, 1.0f);
    EXPECT_TRUE(problem.verify(VerifyMode::Device)) << "K=" << k;
  }
}

TEST(XE_Gemm_BenchmarkVerify, bf16_accumulator_exact_result_passes_host_reference) {
  for (int k : kKValues) {
    Problem problem(8, 64, k, 2, 1.0f);
    EXPECT_TRUE(problem.verify(VerifyMode::Host)) << "K=" << k;
  }
}

TEST(XE_Gemm_BenchmarkVerify, bf16_accumulator_wrong_result_fails_both_references) {
  for (int k : kKValues) {
    Problem problem(8, 64, k, 1, 1.25f);
    EXPECT_FALSE(problem.verify(VerifyMode::Device)) << "K=" << k;
    EXPECT_FALSE(problem.verify(VerifyMode::Host)) << "K=" << k;
  }
}

} // namespace
