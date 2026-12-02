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
    \brief GEMM + LinCombSoftmaxRow epilogue written as an explicit EVT.

      D = softmax(alpha * (A*B) + beta * C)     (softmax over N, independently for every row)

    EVT (children are evaluated before their parent):

      XeSoftmaxRowReduction                   softmax over each row; stores D itself
       `- XeCompute<homogeneous_multiply_add> beta * C + (alpha * acc)
           |- XeScalarBroadcast               beta
           |- XeSrcFetch                      C
           `- XeCompute<multiplies>           alpha * acc
               |- XeScalarBroadcast           alpha
               `- XeAccFetch                  acc

    NOTE: XeSoftmaxRowReduction is only implemented for the legacy Xe pipeline
    (MainloopIntelXeXMX16 + IntelXeXMX16 epilogue with legacy MMA / 2D copy atoms), so unlike the
    other examples in this directory the collectives are assembled by hand rather than through the
    IntelXe CollectiveBuilder. The legacy epilogue also only accepts a FusionCallbacks
    specialization, so the tree above is used through FusionCallbacks<IntelXeXMX16, LinCombSoftmaxRow>,
    which inherits it (see XeLinCombSoftmaxRow in xe_callbacks.hpp). Port this example to IntelXeGeneric with
    an explicit XeEVT together with the visitor when the legacy Xe code is removed.

    The whole row must live in one workgroup tile, so N must equal the tile N (512).

    To build & run this example (from your build dir):

      $ ninja 58_xe35_gemm_evt_lincomb_softmax_row
      $ ./examples/58_xe35_gemm_evt/58_xe35_gemm_evt_lincomb_softmax_row

    Call with `--help` for information about available options
*/

#include "58_xe35_gemm_evt_common.hpp"

#include <cmath>

#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/gemm/collective/collective_mma.hpp"

using namespace xe_evt_example;
using namespace cutlass::epilogue::fusion;

// Legacy Xe pipeline configuration, same as 05_bmg_gemm_with_epilogue_softmax.
using SoftmaxTileShape    = Shape<_32, _512, _32>;
using SoftmaxEpilogueTile = Shape<_16, _32>;
using TiledMma = typename TiledMMAHelper<
    MMA_Atom<XE_8x16x16_F32BF16BF16F32_TT>, Layout<SoftmaxTileShape>,
    Layout<Shape<_2, _16, _1>, Stride<_16, _1, _0>>>::TiledMMA;

// XeEVT<XeSoftmaxRowReduction, LinComb>
using EVT = FusionCallbacks<
    cutlass::epilogue::IntelXeXMX16,
    LinCombSoftmaxRow<ElementD, ElementCompute, XE_2D_U32x8x16_ST_N, ElementC, ElementCompute, RoundStyle>,
    SoftmaxTileShape,
    SoftmaxEpilogueTile>;

using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
    cutlass::epilogue::IntelXeXMX16,
    SoftmaxTileShape,
    ElementAccumulator, cutlass::gemm::TagToStrideC_t<LayoutC>,
    ElementD, cutlass::gemm::TagToStrideC_t<LayoutD>,
    EVT,
    XE_2D_U32x8x16_LD_N,  // C load
    void, void,
    void,                 // D store: done by XeSoftmaxRowReduction
    void, void>;

using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
    cutlass::gemm::MainloopIntelXeXMX16<3>,
    SoftmaxTileShape,
    ElementA, cutlass::gemm::TagToStrideA_t<LayoutA>,
    ElementB, cutlass::gemm::TagToStrideB_t<LayoutB>,
    TiledMma,
    XE_2D_U16x8x16_LD_N, void, void, cute::identity,   // A
    XE_2D_U16x16x16_LD_V, void, void, cute::identity>; // B

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

int main(int argc, char const** argv) {
  Options options;
  options.m = 512;
  options.k = 64;
  options.parse(argc, argv);
  if (options.help) {
    options.print_usage(std::cout, "Xe GEMM + EVT LinCombSoftmaxRow (N must be 512)") << std::endl;
    return 0;
  }
  if (options.n != get<1>(SoftmaxTileShape{})) {
    std::cerr << "LinCombSoftmaxRow requires n == " << get<1>(SoftmaxTileShape{}) << " (workgroup tile N)" << std::endl;
    return EXIT_FAILURE;
  }

  GemmProblem<Gemm> problem(options);
  int const M = problem.M, N = problem.N, L = problem.L;
  // Inputs in {0, 1} keep the row spread small enough that exp() does not underflow.
  initialize_block(problem.block_A, 2023, ElementA(0), ElementA(1));
  initialize_block(problem.block_B, 2022, ElementB(0), ElementB(1));
  initialize_block(problem.block_C, 2021, ElementC(0), ElementC(1));

  typename EVT::Arguments evt_args;
  evt_args.alpha = options.alpha;
  evt_args.beta = options.beta;
  evt_args.output_ptr = problem.block_D.get();

  return run<Gemm>(problem.arguments(evt_args), options, [&] {
    auto acc = problem.reference_accumulator();
    auto c = to_host(problem.block_C);
    std::vector<float> ref(acc.size());
    for (int l = 0; l < L; ++l) {
      for (int m = 0; m < M; ++m) {
        float* row = ref.data() + problem.index(m, 0, l);
        float row_max = -INFINITY;
        for (int n = 0; n < N; ++n) {
          size_t i = problem.index(m, n, l);
          row[n] = options.alpha * acc[i] + options.beta * c[i];
          row_max = std::max(row_max, row[n]);
        }
        float sum = 0.f;
        for (int n = 0; n < N; ++n) {
          row[n] = std::exp(row[n] - row_max);
          sum += row[n];
        }
        for (int n = 0; n < N; ++n) {
          row[n] /= sum;
        }
      }
    }
    return check("D", ref, to_host(problem.block_D), 1e-6f, 1e-3f);
  });
}
