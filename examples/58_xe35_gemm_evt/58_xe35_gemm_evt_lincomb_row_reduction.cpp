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
    \brief GEMM + LinComb epilogue followed by a row reduction, written as an explicit EVT.

      D       = alpha * (A*B) + beta * C
      out_row = reduce(D, over M)          (one value per column, N x L; reduce = sum or max)

    EVT (children are evaluated before their parent):

      XeRowReduction                          out_row; passes D through
       `- XeCompute<homogeneous_multiply_add> beta * C + (alpha * acc)
           |- XeScalarBroadcast               beta
           |- XeSrcFetch                      C
           `- XeCompute<multiplies>           alpha * acc
               |- XeScalarBroadcast           alpha
               `- XeAccFetch                  acc

    out_row is accumulated with global atomics (atomic_add / atomic_maximum).

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_row_reduction
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_row_reduction --reduce=max

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

// One output per column of D, i.e. an N x L row vector.
using StrideRow = Stride<_0, _1, int64_t>;

template <template <class> class RegReduceFn, template <class> class GmemReduceFn>
using RowReduce = XeRowReduction<
    RegReduceFn, RegReduceFn, GmemReduceFn, 0, TileShape,
    ElementCompute, ElementCompute, RoundStyle, StrideRow>;

// reduce_M(beta * C + alpha * acc)
template <template <class> class RegReduceFn, template <class> class GmemReduceFn>
using EVT = XeEVT<RowReduce<RegReduceFn, GmemReduceFn>, LinComb<ElementCompute>>;

template <template <class> class RegReduceFn, template <class> class GmemReduceFn, class HostReduceFn>
int run_reduction(Options options, ElementCompute identity, HostReduceFn host_reduce, bool special = false) {
  using Evt = EVT<RegReduceFn, GmemReduceFn>;
  using Gemm = typename GemmWithEvt<Evt>::Gemm;

  GemmProblem<Gemm> problem(options);
  int const N = problem.N, L = problem.L;

  if (special) {
    set_special_inputs(problem, options, [&](int m, int n, int l) {
      return special_value(size_t(l) * N + n, m, problem.M);
    });
  }

  cutlass::DeviceAllocation<ElementCompute> out_row(size_t(N) * L);
  // Poison the output: Gemm::initialize() must fill it with the identity.
  std::vector<float> init(out_row.size(), std::numeric_limits<float>::max());
  out_row.copy_from_host(init.data());

  typename Evt::Arguments evt_args{
    lincomb_args<ElementCompute>(options.alpha, options.beta),
    {out_row.get(), identity, make_stride(_0{}, _1{}, int64_t(N))}  // row reduction
  };

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    if (special) {
      return check_special_max(problem, to_host(out_row), [&](int, int n, int l) { return size_t(l) * N + n; });
    }
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    std::vector<float> ref_d(acc.size());
    problem.for_each([&](int, int, int, size_t i) {
      ref_d[i] = options.alpha * acc[i] + options.beta * c[i];
    });

    // Tolerance scales with sum|D| along the reduced axis: atomics add in any order.
    std::vector<float> ref_row(size_t(N) * L, identity), abs_sum(size_t(N) * L, 0.f);
    problem.for_each([&](int, int n, int l, size_t i) {
      size_t o = size_t(l) * N + n;
      ref_row[o] = host_reduce(ref_row[o], ref_d[i]);
      abs_sum[o] += std::abs(ref_d[i]);
    });
    auto out = to_host(out_row);
    bool passed = check("D", ref_d, to_host(problem.block_D));
    for (size_t o = 0; passed && o < out.size(); ++o) {
      if (!(std::abs(out[o] - ref_row[o]) <= 1e-3f + 1e-5f * abs_sum[o])) {
        std::cerr << "out_row mismatch at " << o << ": expected " << ref_row[o] << ", got " << out[o] << std::endl;
        passed = false;
      }
    }
    return passed;
  });
}

int main(int argc, char const** argv) {
  Options options;
  std::string reduce = "sum";
  int special = 0;
  options.parse(argc, argv, [&](cutlass::CommandLine& cmd) {
    cmd.get_cmd_line_argument("reduce", reduce, reduce);
    cmd.get_cmd_line_argument("special", special, special);
  });
  if (options.help || (reduce != "sum" && reduce != "max") || (special && reduce != "max")) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinComb + row reduction",
      "  --reduce=<sum|max>          Reduction over M (default: sum)\n"
      "  --special=<0|1>             Max only: -0, denormals, +-inf and NaN inputs, checked bit for bit\n") << std::endl;
    return options.help ? 0 : EXIT_FAILURE;
  }

  if (reduce == "sum") {
    return run_reduction<cutlass::plus, cutlass::atomic_add>(
        options, 0.f, [](float a, float b) { return a + b; });
  }
  return run_reduction<cutlass::maximum_with_default_nan_propagation, cutlass::atomic_maximum>(
      options, -std::numeric_limits<float>::infinity(), [](float a, float b) { return std::max(a, b); },
      special != 0);
}
