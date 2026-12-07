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
    \brief GEMM + LinCombDeEltAct epilogue written as an explicit EVT.

      dY = alpha * (A*B) + beta * C
      D  = dReLU(dY, Aux)          (Aux != 0 ? dY : 0, Aux is an M x N x L tensor)

    EVT (children are evaluated before their parent):

      XeCompute<dReLU>                        dReLU(dY, Aux)
       |- XeCompute<homogeneous_multiply_add> dY = beta * C + (alpha * acc)
       |   |- XeScalarBroadcast               beta
       |   |- XeSrcFetch                      C
       |   `- XeCompute<multiplies>           alpha * acc
       |       |- XeScalarBroadcast           alpha
       |       `- XeAccFetch                  acc
       `- XeAuxLoad                           Aux

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_deeltact
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_deeltact

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

using ElementAux = float;
using AuxLoad = XeAuxLoad<ElementAux, StrideAux>;

using EVT = XeEVT<
    XeCompute<cutlass::epilogue::thread::dReLU, ElementD, ElementCompute, RoundStyle>,
    LinComb<ElementCompute>,
    AuxLoad>;

using Gemm = GemmWithEvt<EVT>::Gemm;

int main(int argc, char const** argv) {
  Options options;
  options.parse(argc, argv);
  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinCombDeEltAct", "") << std::endl;
    return 0;
  }

  GemmProblem<Gemm> problem(options);
  int const M = problem.M, N = problem.N, L = problem.L;

  cutlass::DeviceAllocation<ElementAux> aux(size_t(M) * N * L);
  initialize_block(aux, 2020);

  typename EVT::Arguments evt_args{
    lincomb_args<ElementCompute>(options.alpha, options.beta),  // dY
    {aux.get(), ElementAux(0),                                  // Aux
     cutlass::make_cute_packed_stride(StrideAux{}, make_shape(M, N, L))},
    {}                                                          // dReLU
  };

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    auto z = to_host(aux);
    std::vector<float> ref(acc.size());
    problem.for_each([&](int, int, int, size_t i) {
      float dy = options.alpha * acc[i] + options.beta * c[i];
      ref[i] = z[i] != 0.f ? dy : 0.f;
    });
    return check("D", ref, to_host(problem.block_D));
  });
}
