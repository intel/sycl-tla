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
    \brief GEMM + LinCombPerRowBiasEltAct epilogue written as an explicit EVT.

      D = ReLU(alpha * (A*B) + beta * C + bias)     (bias: one value per row, M x L)

    EVT (children are evaluated before their parent):

      XeCompute<ReLu>                             ReLU(Z)
       `- XeCompute<homogeneous_multiply_add>     Z = beta * C + (alpha * acc + bias)
           |- XeScalarBroadcast                   beta
           |- XeSrcFetch                          C
           `- XeCompute<homogeneous_multiply_add> alpha * acc + bias
               |- XeScalarBroadcast               alpha
               |- XeAccFetch                      acc
               `- XeColBroadcast                  bias (M x L)

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_per_row_bias_eltact
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_per_row_bias_eltact

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

// One bias value per row of D, i.e. an M x L column vector broadcast along N.
using StrideBias = Stride<_1, _0, int64_t>;
using Bias = XeColBroadcast<0, TileShape, ElementCompute, ElementCompute, StrideBias>;

// alpha * acc + bias
using AlphaAccBias = XeEVT<
    XeCompute<cutlass::homogeneous_multiply_add, ElementCompute, ElementCompute, RoundStyle>,
    Scalar,
    Accum,
    Bias>;

// beta * C + (alpha * acc + bias)
template <class ElementOutput>
using LinCombPerRowBiasEvt = XeEVT<
    XeCompute<cutlass::homogeneous_multiply_add, ElementOutput, ElementCompute, RoundStyle>,
    Scalar,
    SourceC,
    AlphaAccBias>;

template <class ElementOutput>
typename LinCombPerRowBiasEvt<ElementOutput>::Arguments
lincomb_per_row_bias_args(Options const& options, ElementCompute const* bias) {
  return {
    scalar_args(options.beta),       // beta
    {},                              // C
    {                                // alpha * acc + bias
      scalar_args(options.alpha),    //   alpha
      {},                            //   acc
      {bias, ElementCompute(0), make_stride(_1{}, _0{}, int64_t(options.m))},  // bias
      {}                             //   multiply_add
    },
    {}                               // multiply_add
  };
}

using EVT = XeEVT<
    XeCompute<cutlass::epilogue::thread::ReLu, ElementD, ElementCompute, RoundStyle>,
    LinCombPerRowBiasEvt<ElementCompute>>;

using Gemm = GemmWithEvt<EVT>::Gemm;

int main(int argc, char const** argv) {
  Options options;
  options.parse(argc, argv);
  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinCombPerRowBiasEltAct", "") << std::endl;
    return 0;
  }

  GemmProblem<Gemm> problem(options);
  int const M = problem.M, L = problem.L;

  cutlass::DeviceAllocation<ElementCompute> bias(size_t(M) * L);
  initialize_block(bias, 2020);

  typename EVT::Arguments evt_args{
    lincomb_per_row_bias_args<ElementCompute>(options, bias.get()),  // Z
    {}                                                               // ReLU
  };

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    auto b = to_host(bias);
    std::vector<float> ref(acc.size());
    problem.for_each([&](int m, int, int l, size_t i) {
      ref[i] = std::max(options.alpha * acc[i] + options.beta * c[i] + b[size_t(l) * M + m], 0.f);
    });
    return check("D", ref, to_host(problem.block_D));
  });
}
