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
    \brief GEMM + LinCombEltAct epilogue written as an explicit EVT.

      D = ReLU(alpha * (A*B) + beta * C)

    EVT (children are evaluated before their parent):

      XeCompute<ReLu>                         ReLU(Z)
       `- XeCompute<homogeneous_multiply_add> Z = beta * C + (alpha * acc)
           |- XeScalarBroadcast               beta
           |- XeSrcFetch                      C
           `- XeCompute<multiplies>           alpha * acc
               |- XeScalarBroadcast           alpha
               `- XeAccFetch                  acc

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_eltact
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_eltact

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

using EVT = XeEVT<
    XeCompute<cutlass::epilogue::thread::ReLu, ElementD, ElementCompute, RoundStyle>,
    LinComb<ElementCompute>>;

using Gemm = GemmWithEvt<EVT>::Gemm;

int main(int argc, char const** argv) {
  Options options;
  options.parse(argc, argv);
  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinCombEltAct", "") << std::endl;
    return 0;
  }

  GemmProblem<Gemm> problem(options);

  typename EVT::Arguments evt_args{
    lincomb_args<ElementCompute>(options.alpha, options.beta),  // Z
    {}                                                          // ReLU
  };

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    std::vector<float> ref(acc.size());
    problem.for_each([&](int, int, int, size_t i) {
      ref[i] = std::max(options.alpha * acc[i] + options.beta * c[i], 0.f);
    });
    return check("D", ref, to_host(problem.block_D));
  });
}
