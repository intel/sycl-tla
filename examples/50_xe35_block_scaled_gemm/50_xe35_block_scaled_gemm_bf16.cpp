/***************************************************************************************************
 * Copyright (c) 2026 - 2026 Intel Corporation, All rights reserved.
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
\brief CUTLASS Intel xe35 Block Scaled BF16 Gemm.

  A and B are bf16 with ue8m0 block scales, computed with bf16 x bf16 BDPAS.

  - Requirements:
      - Group scaled k size must be 32 or 128
      - scales must be MN-major

    To build & run this example (from your build dir):

      $ ninja 50_xe35_block_scaled_gemm_bf16
      $ ./examples/50_xe35_block_scaled_gemm/50_xe35_block_scaled_gemm_bf16

    Call with `--help` for information about available options
*/

#include "50_xe35_block_scaled_gemm_runner.hpp"

// 16-bit data + ue8m0 block scales for Xe BDPAS. Not an OCP MX format, so defined here instead of in cutlass.
template <class F16Type>
struct mx_float16_t {
  static_assert(cute::is_same_v<F16Type, cutlass::bfloat16_t> || cute::is_same_v<F16Type, cutlass::half_t>,
                "Only bfloat16_t, half_t are supported");
  using ScaleFactorType = cutlass::float_ue8m0_t;
  using DataType = F16Type;
};

template <typename ElementType,
          typename TileShape,
          int GroupSize = 32,
          typename ThreadLayout = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>,
          typename LayoutA = cutlass::layout::RowMajor,
          typename LayoutB = cutlass::layout::RowMajor>
cutlass::Status run_mx_case(Options & options){

  using ElementAccumulator = float;
  using ElementComputeEpilogue = float;
  using ElementInputA = typename ElementType::DataType;
  using ElementInputB = typename ElementType::DataType;
  using ElementOutput = float;

  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using ElementScale = typename ElementType::ScaleFactorType;
  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyScaleA = void;
  using GmemTiledCopyScaleB = void;

  using TiledMma = typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementInputA>>, Layout<TileShape>, ThreadLayout>::TiledMMA;

  constexpr int PipelineStages = 2;
  using GEMMDispatchPolicy = cutlass::gemm::MainloopIntelXeXMX16BlockScaled<PipelineStages, Int<GroupSize>>;
  using EpilogueDispatchPolicy = cutlass::epilogue::IntelXeGeneric;

  using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<ElementOutput, ElementComputeEpilogue,
          ElementAccumulator, ElementAccumulator, cutlass::FloatRoundStyle::round_to_nearest>;

  using FusionCallBacks = cutlass::epilogue::fusion::FusionCallbacks<EpilogueDispatchPolicy, EpilogueOp, TileShape,
          decltype(tile_shape(TiledMma()))>;
  using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
          EpilogueDispatchPolicy,
          TileShape,
          void,
          ElementAccumulator,
          cutlass::gemm::TagToStrideC_t<LayoutC>,
          ElementOutput,
          cutlass::gemm::TagToStrideC_t<LayoutD>,
          FusionCallBacks,
          void, void>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
          GEMMDispatchPolicy,
          TileShape,
          cute::tuple<ElementInputA, ElementScale>,
          cute::tuple<cutlass::gemm::TagToStrideA_t<LayoutA>, StrideScale>,
          cute::tuple<ElementInputB, ElementScale>,
          cute::tuple<cutlass::gemm::TagToStrideB_t<LayoutB>, StrideScale>,
          TiledMma,
          cute::tuple<GmemTiledCopyA, GmemTiledCopyScaleA>, void, void, cute::identity,  // A
          cute::tuple<GmemTiledCopyB, GmemTiledCopyScaleB>, void, void, cute::identity   // B
  >;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue
  >;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

  CUTLASS_CHECK(ExampleRunner<Gemm>{}.run(options, hw_info));

  return cutlass::Status::kSuccess;
}

int main(int argc, const char** argv) {
  //
  // Parse options
  //

  Options options;

  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }

  if (options.error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  // BF16 BDPAS path (ue8m0 scales on both A and B)
  CUTLASS_CHECK((run_mx_case<mx_float16_t<bfloat16_t>, Shape<_256, _256, _32>, 32>(options)));
  CUTLASS_CHECK((run_mx_case<mx_float16_t<bfloat16_t>, Shape<_256, _256, _32>, 128>(options)));

  return 0;
}
