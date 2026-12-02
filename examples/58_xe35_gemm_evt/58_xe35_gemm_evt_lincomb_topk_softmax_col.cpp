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
    \brief GEMM + XeLinCombTopKSoftmaxCol epilogue written as an explicit EVT.

      Z = alpha * (A*B)
      D = softmax over the top-k values of each row of Z, 0 everywhere else   (k = 2 or 4)

    EVT (children are evaluated before their parent):

      XeTopKSoftmaxColReduction<k>            top-k + softmax over N; stores D itself
       `- XeCompute<homogeneous_multiply_add> beta * C + (alpha * acc), beta = 0
           |- XeScalarBroadcast               beta
           |- XeSrcFetch                      C (not read)
           `- XeCompute<multiplies>           alpha * acc
               |- XeScalarBroadcast           alpha
               `- XeAccFetch                  acc

    NOTE: XeTopKSoftmaxColReduction is only implemented for the legacy Xe pipeline
    (MainloopIntelXeXMX16 + IntelXeXMX16 epilogue with legacy MMA / 2D copy atoms), so unlike the
    other examples in this directory the collectives are assembled by hand rather than through the
    IntelXe CollectiveBuilder. The legacy epilogue also only accepts a FusionCallbacks
    specialization, so the tree above is used through FusionCallbacks<IntelXeXMX16,
    XeLinCombTopKSoftmaxCol>, which inherits it (see XeLinCombTopKSoftmaxColImpl in
    xe_callbacks.hpp). Port this example to IntelXeGeneric with an explicit XeEVT together with
    the visitor when the legacy Xe code is removed.

    The whole row must live in one workgroup tile, so N must not exceed the tile N (256). As in
    05_bmg_gemm_with_topk_and_softmax, C is not passed (beta must be 0) and alpha defaults to 1/k.

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_topk_softmax_col
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_topk_softmax_col

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/gemm/collective/collective_mma.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

// Legacy Xe pipeline configuration, same as 05_bmg_gemm_with_topk_and_softmax.
using TopKEpilogueTile = Shape<_32, _64, _32>;
using TiledMma = typename TiledMMAHelper<
    MMA_Atom<XE_8x16x16_F32BF16BF16F32_TT>, Layout<TileShape>,
    Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>>::TiledMMA;

// XeEVT<XeTopKSoftmaxColReduction<TopK>, LinComb>
template <int TopK>
using EVT = FusionCallbacks<
    cutlass::epilogue::IntelXeXMX16,
    XeLinCombTopKSoftmaxCol<TopK, ElementD, ElementCompute, XE_2D_U32x8x16_ST_N, ElementC, ElementCompute, RoundStyle>,
    TileShape,
    TopKEpilogueTile>;

template <int TopK>
using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
    cutlass::epilogue::IntelXeXMX16,
    TileShape,
    ElementAccumulator, cutlass::gemm::TagToStrideC_t<LayoutC>,
    ElementD, cutlass::gemm::TagToStrideC_t<LayoutD>,
    EVT<TopK>,
    XE_2D_U32x8x16_LD_N,  // C load
    void, void,
    void,                 // D store: done by XeTopKSoftmaxColReduction
    void, void>;

using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    cutlass::gemm::MainloopIntelXeXMX16<3>,
    TileShape,
    ElementA, cutlass::gemm::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::gemm::TagToStrideB_t<LayoutB>,
    TiledMma,
    XE_2D_U16x32x32_LD_N, void, void, cute::identity,   // A
    XE_2D_U16x32x32_LD_V, void, void, cute::identity>;  // B

template <int TopK>
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue<TopK>>>;

template <int TopK>
int run_top_k(Options const& options) {
  GemmProblem<Gemm<TopK>> problem(options);
  int const M = problem.M, N = problem.N, L = problem.L;

  typename EVT<TopK>::Arguments evt_args;
  evt_args.alpha = options.alpha;
  evt_args.beta = 0.f;
  evt_args.ptr_D = problem.block_D.get();

  return run<Gemm<TopK>>(problem.arguments(evt_args, nullptr), options, [&] {
    auto acc = problem.reference_accumulator();
    std::vector<float> ref(acc.size());
    for (int r = 0; r < M * L; ++r) {
      float* row = ref.data() + size_t(r) * N;
      for (int n = 0; n < N; ++n) {
        row[n] = options.alpha * acc[size_t(r) * N + n];
      }
      float top[TopK];
      std::partial_sort_copy(row, row + N, top, top + TopK, std::greater<float>());
      float sum = 0.f;
      for (float v : top) {
        sum += std::exp(v - top[0]);
      }
      for (int n = 0; n < N; ++n) {
        row[n] = row[n] < top[TopK - 1] ? 0.f : std::exp(row[n] - top[0]) / sum;
      }
    }
    return check("D", ref, to_host(problem.block_D), 1e-6f, 1e-4f);
  });
}

int main(int argc, char const** argv) {
  Options options;
  options.m = 16;
  options.n = 8;
  options.k = 64;
  options.l = 1;
  options.beta = 0.f;
  int top_k = 2;
  bool alpha_given = false;
  options.parse(argc, argv, [&](cutlass::CommandLine& cmd) {
    cmd.get_cmd_line_argument("top-k", top_k, top_k);
    alpha_given = cmd.check_cmd_line_flag("alpha");
  });
  if (!alpha_given) {
    options.alpha = 1.f / options.k;
  }
  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT XeLinCombTopKSoftmaxCol (N <= 256, beta = 0)",
        "  --top-k=<int>               Number of values kept per row (2 or 4)\n") << std::endl;
    return 0;
  }
  if (options.n > get<1>(TileShape{}) || options.beta != 0.f || (top_k != 2 && top_k != 4)) {
    std::cerr << "XeLinCombTopKSoftmaxCol requires n <= " << get<1>(TileShape{})
              << ", beta == 0 and top-k of 2 or 4" << std::endl;
    return EXIT_FAILURE;
  }
  return top_k == 2 ? run_top_k<2>(options) : run_top_k<4>(options);
}
