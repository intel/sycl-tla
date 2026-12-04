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
    \brief GEMM + LinCombSplitK epilogue written as an explicit EVT.

      D = alpha * (A*B) + beta * C,   N = num_head * (nope_dim + rope_dim)

    and every head's columns of D are split into two dense outputs:

      D1[m, h * nope_dim + j] = D[m, h * (nope_dim + rope_dim) + j]              j < nope_dim
      D2[m, h * rope_dim + j] = D[m, h * (nope_dim + rope_dim) + nope_dim + j]   j < rope_dim

    EVT (children are evaluated before their parent):

      XeSplitKGeneric                         D -> D1, D2
       `- XeCompute<homogeneous_multiply_add> beta * C + (alpha * acc)
           |- XeScalarBroadcast               beta
           |- XeSrcFetch                      C
           `- XeCompute<multiplies>           alpha * acc
               |- XeScalarBroadcast           alpha
               `- XeAccFetch                  acc

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_splitk
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_splitk

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

// Epilogue tile the Xe epilogue picks by default for FP32 C/D and an 8x16 DPAS atom.
using EpilogueTile = Shape<_8, _16>;
using SplitK = XeSplitKGeneric<TileShape, EpilogueTile, ElementD, ElementCompute, RoundStyle>;

using EVT = XeEVT<SplitK, LinComb<ElementCompute>>;

using Gemm = GemmWithEvt<EVT>::Gemm;

int main(int argc, char const** argv) {
  Options options;
  int num_head = 4, nope_dim = 128, rope_dim = 64;
  options.parse(argc, argv, [&](cutlass::CommandLine& cmd) {
    cmd.get_cmd_line_argument("num-head", num_head, num_head);
    cmd.get_cmd_line_argument("nope-dim", nope_dim, nope_dim);
    cmd.get_cmd_line_argument("rope-dim", rope_dim, rope_dim);
  });

  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinCombSplitK",
        "  --num-head=<int>            Number of heads; N is set to num_head * (nope_dim + rope_dim)\n"
        "  --nope-dim=<int>            Columns per head written to D1 (multiple of 16)\n"
        "  --rope-dim=<int>            Columns per head written to D2 (multiple of 16)\n") << std::endl;
    return 0;
  }
  if (num_head <= 0 || nope_dim <= 0 || rope_dim <= 0 || nope_dim % 16 || rope_dim % 16) {
    std::cerr << "num-head must be positive; nope-dim and rope-dim must be positive multiples of 16" << std::endl;
    return EXIT_FAILURE;
  }
  options.n = num_head * (nope_dim + rope_dim);

  GemmProblem<Gemm> problem(options);
  int const M = problem.M, L = problem.L;
  cutlass::DeviceAllocation<ElementD> d1(size_t(M) * num_head * nope_dim * L);
  cutlass::DeviceAllocation<ElementD> d2(size_t(M) * num_head * rope_dim * L);

  typename EVT::Arguments evt_args{
    lincomb_args<ElementCompute>(options.alpha, options.beta),  // D
    {problem.block_D.get(), d1.get(), d2.get(),                 // split into D1, D2
     size_t(num_head), size_t(nope_dim), size_t(rope_dim)}
  };

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    int const head_dim = nope_dim + rope_dim;
    size_t const d1_n = size_t(num_head) * nope_dim, d2_n = size_t(num_head) * rope_dim;
    std::vector<float> ref_d1(d1.size()), ref_d2(d2.size());
    problem.for_each([&](int m, int n, int l, size_t i) {
      float d = options.alpha * acc[i] + options.beta * c[i];
      int h = n / head_dim, j = n % head_dim;
      if (j < nope_dim) {
        ref_d1[(size_t(l) * M + m) * d1_n + size_t(h) * nope_dim + j] = d;
      } else {
        ref_d2[(size_t(l) * M + m) * d2_n + size_t(h) * rope_dim + (j - nope_dim)] = d;
      }
    });
    bool d1_ok = check("D1", ref_d1, to_host(d1));
    bool d2_ok = check("D2", ref_d2, to_host(d2));
    return d1_ok && d2_ok;
  });
}
