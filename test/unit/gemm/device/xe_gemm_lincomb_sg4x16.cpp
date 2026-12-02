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
    \brief D = alpha * (A * B) + beta * C on the 00_gemm tiles with a 4x16 subgroup tile and
           a 16-bit D.

    These tiles take the epilogue's full (non-identity) path with one 4-element visit()
    result per epilogue tile. That path once stored D == 0 for every element whenever
    alpha != 1 or beta != 0, while alpha = 1, beta = 0 (the identity path) stayed correct, so
    every case below runs both paths. The kernels are the 00_gemm benchmark's type
    configurations (applications/gemm/runner/gemm_types.hpp) on tiles that are not in
    gemm_tile_list.hpp. The shipped tiles that take this path are MX tiles with a 4x16
    subgroup tile and a bf16 D (e.g. GemmMxE4M3_RRR 4x64x256 SG4x16); the path depends on the
    subgroup tile and D's width, not on the mainloop, so these tiles stand in for them.
*/

#include "cutlass/cutlass.h"

#include "gemm/runner/gemm_types.hpp"

#include "gemm_testbed_3x.hpp"

namespace {

struct Problem {
  int m, n, k;
};

struct Scalars {
  double alpha, beta;
};

// M smaller than the tile, N not a multiple of the tile, a full tile, and several tiles.
constexpr Problem kProblems[] = {
  {8, 240, 4096},
  {4, 128, 256},
  {16, 128, 256},
  {64, 256, 1024},
};

// alpha only (C never loaded), beta only, both, and the identity path as a control.
constexpr Scalars kScalars[] = {
  {2.0, 0.0},
  {1.0, 1.0},
  {2.0, 0.5},
  {1.0, 0.0},
};

template <class Config>
void expect_lincomb_matches_reference() {
  using Gemm = typename Config::Gemm;
  for (auto const& p : kProblems) {
    for (auto const& s : kScalars) {
      EXPECT_TRUE(test::gemm::device::TestXe<Gemm>(p.m, p.n, p.k, 1, s.alpha, s.beta));
    }
  }
}

using cutlass::apps::gemm::GemmBF16_RRR;
using cutlass::apps::gemm::GemmFP16_RRR;

TEST(XE_Device_Gemm_LinComb_SG4x16, bf16_output_applies_alpha_and_beta) {
  expect_lincomb_matches_reference<GemmBF16_RRR<16, 128, 256, 4, 16>>();
}

TEST(XE_Device_Gemm_LinComb_SG4x16, fp16_output_applies_alpha_and_beta) {
  expect_lincomb_matches_reference<GemmFP16_RRR<16, 128, 256, 4, 16>>();
}

#if (SYCL_INTEL_TARGET == 35)

using cutlass::apps::gemm::GemmE4M3_RRR;
using cutlass::apps::gemm::GemmE5M2_RRR;

TEST(XE_Device_Gemm_LinComb_SG4x16, e4m3_input_bf16_output_applies_alpha_and_beta) {
  expect_lincomb_matches_reference<GemmE4M3_RRR<16, 128, 64, 4, 16>>();
}

TEST(XE_Device_Gemm_LinComb_SG4x16, e5m2_input_bf16_output_applies_alpha_and_beta) {
  expect_lincomb_matches_reference<GemmE5M2_RRR<16, 128, 64, 4, 16>>();
}

#endif // SYCL_INTEL_TARGET == 35

} // namespace
