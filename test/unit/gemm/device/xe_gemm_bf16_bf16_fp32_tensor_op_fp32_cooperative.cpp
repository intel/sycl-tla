/***************************************************************************************************
 * Copyright (c) 2025 - 2025 Codeplay Software Ltd. All rights reserved.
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
    \brief Tests for Xe bf16_bf16_fp32
*/

#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "xe_default_gemm_configuration.hpp"

#include "gemm_testbed_3x.hpp"
#include "cutlass/util/initialize_block.hpp"
#include "cutlass/util/reference/host/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"

namespace cutlass {
namespace {

template <typename LayoutA, typename LayoutB>
struct XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative {
  using ElementA = cute::bfloat16_t;
  using ElementB = cute::bfloat16_t;

  using Config = gemm::device::DefaultGemmConfigurationToCutlass3Types<
    arch::OpClassTensorOp, arch::IntelXe,
    ElementA, LayoutA,
    ElementB, LayoutB,
    float, layout::RowMajor,
    float>;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, 1,
    ElementB, LayoutB, 1,
    float,
    typename Config::TileShape, Shape<_1, _1, _1>,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::KernelXeCooperative
  >::CollectiveOp;

  using Gemm = gemm::device::GemmUniversalAdapter<
    gemm::kernel::GemmUniversal<
     cute::Shape<int,int,int,int>,
     CollectiveMainloop,
     typename Config::CollectiveEpilogue,
     gemm::StreamKScheduler>>;
};

// Launches a stream-K / split-K GEMM `repeats` times and checks D against a host reference after every
// launch. The scheduler's fixup hands a split tile's partials from peer to peer through the reduction
// workspace, behind a flag (GenericBarrier arrive_inc / wait_eq). The workspace is filled with NaN before
// every launch, so a peer that reads a partial before every subgroup's store of it has landed leaves a NaN
// in D. The inputs are small integers, so every reduction order is exact and D must match bit for bit.
// `sm_count` is the number of persistent work-groups the scheduler may use, fixed so that the schedule and
// its split tiles do not depend on the device's XeCore count.
template <typename Gemm>
bool TestXeStreamKFixupRepeat(
    gemm::kernel::detail::PersistentTileSchedulerXeStreamKParams::DecompositionMode decomposition_mode,
    int splits,
    int sm_count,
    int repeats,
    int M = 512,
    int N = 512,
    int K = 4096) {
  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementC = typename Gemm::ElementC;
  using ElementD = typename Gemm::CollectiveEpilogue::ElementOutput;
  using ElementCompute = typename Gemm::CollectiveEpilogue::ElementCompute;

  typename Gemm::GemmKernel::ProblemShape problem_size{M, N, K, 1};

  auto stride_A = make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));
  auto stride_B = make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));
  auto stride_C = make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));
  auto stride_D = make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, cute::make_shape(M, N, 1));

  DeviceAllocation<ElementA> block_A(static_cast<std::size_t>(M) * K);
  DeviceAllocation<ElementB> block_B(static_cast<std::size_t>(K) * N);
  DeviceAllocation<ElementC> block_C(static_cast<std::size_t>(M) * N);
  DeviceAllocation<ElementD> block_D(static_cast<std::size_t>(M) * N);
  DeviceAllocation<ElementD> block_ref_D(static_cast<std::size_t>(M) * N);
  initialize_block(block_A, 2023);
  initialize_block(block_B, 2022);
  initialize_block(block_C, 2021);

  ElementCompute const alpha(1);
  ElementCompute const beta(0);
  std::vector<ElementA> host_A(block_A.size());
  std::vector<ElementB> host_B(block_B.size());
  std::vector<ElementC> host_C(block_C.size());
  std::vector<ElementD> host_ref_D(block_ref_D.size());
  block_A.copy_to_host(host_A.data());
  block_B.copy_to_host(host_B.data());
  block_C.copy_to_host(host_C.data());
  reference::host::GemmComplex(
      {M, N, K},
      alpha,
      TensorRef(host_A.data(), Gemm::LayoutA::packed({M, K})),
      ComplexTransform::kNone,
      TensorRef(host_B.data(), Gemm::LayoutB::packed({K, N})),
      ComplexTransform::kNone,
      beta,
      TensorRef(host_C.data(), Gemm::LayoutC::packed({M, N})),
      TensorRef(host_ref_D.data(), Gemm::LayoutD::packed({M, N})),
      typename Gemm::ElementAccumulator(0));
  block_ref_D.copy_from_host(host_ref_D.data());

  KernelHardwareInfo hw_info;
  hw_info.sm_count = sm_count;

  typename Gemm::Arguments arguments{
    gemm::GemmUniversalMode::kGemm,
    problem_size,
    {block_A.get(), stride_A, block_B.get(), stride_B},
    {{alpha, beta}, block_C.get(), stride_C, block_D.get(), stride_D},
    hw_info,
    {splits, decomposition_mode}
  };

  Gemm gemm_op;
  std::size_t const workspace_size = Gemm::get_workspace_size(arguments);
  device_memory::allocation<uint8_t> workspace(workspace_size);
  if (gemm_op.can_implement(arguments) != Status::kSuccess) {
    return false;
  }

  // The schedule must split output tiles, else no launch runs the fixup and the test checks nothing:
  // split-K with splits > 1, or stream-K units whose K range does not end on a tile boundary.
  if (gemm_op.initialize(arguments, workspace.get()) != Status::kSuccess) {
    return false;
  }
  auto const& scheduler = gemm_op.params().scheduler;
  int32_t const k_tiles_per_tile = scheduler.divmod_tiles_per_output_tile_.divisor;
  bool const splits_tiles = scheduler.divmod_splits_.divisor > 1 ||
      (scheduler.sk_units_ > 0 &&
       (scheduler.big_units_ > 0 || scheduler.divmod_k_tiles_per_sk_unit_.divisor % k_tiles_per_tile != 0));
  if (!splits_tiles) {
    ADD_FAILURE() << "the schedule splits no output tile, so no launch runs the fixup (sm_count "
                  << hw_info.sm_count << ", splits " << splits << ")";
    return false;
  }

  for (int repeat = 0; repeat < repeats; ++repeat) {
    // All bytes 0xFF: a NaN in every float partial. initialize() zeroes only the flags.
    compat::memset(workspace.get(), 0xFF, workspace_size);
    compat::memset(block_D.get(), 0, block_D.size() * sizeof(ElementD));
    if (gemm_op.initialize(arguments, workspace.get()) != Status::kSuccess ||
        gemm_op.run() != Status::kSuccess) {
      return false;
    }
    compat::wait();
    if (!reference::device::BlockCompareEqual(block_ref_D.get(), block_D.get(), block_D.size())) {
      ADD_FAILURE() << "D mismatch on launch " << repeat << " of " << repeats
                    << " (splits " << splits << ")";
      return false;
    }
  }
  return true;
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_tensor_op_f32_cooperative, 256x256x32) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::RowMajor, layout::RowMajor>::Gemm;
  EXPECT_TRUE(test::gemm::device::TestXe<Gemm>());
}

TEST(XE_Device_Gemm_bf16n_bf16t_f32t_tensor_op_f32_cooperative, 256x256x32) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::ColumnMajor, layout::RowMajor>::Gemm;
  EXPECT_TRUE(test::gemm::device::TestXe<Gemm>());
}

TEST(XE_Device_Gemm_bf16t_bf16n_f32t_tensor_op_f32_cooperative, 256x256x32) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::RowMajor, layout::ColumnMajor>::Gemm;
  EXPECT_TRUE(test::gemm::device::TestXe<Gemm>());
}

TEST(XE_Device_Gemm_bf16n_bf16n_f32t_tensor_op_f32_cooperative, 256x256x32) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::ColumnMajor, layout::ColumnMajor>::Gemm;
  EXPECT_TRUE(test::gemm::device::TestXe<Gemm>());
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_tensor_op_f32_cooperative, 256x256x32_streamk_fixup_repeat) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::RowMajor, layout::RowMajor>::Gemm;
  using DecompositionMode = gemm::kernel::detail::PersistentTileSchedulerXeStreamKParams::DecompositionMode;
  // The race this guards is rare (~1 in 2440 launches on hardware), so 500 launches is already a
  // weak smoke guard rather than a statistical catch (the ISA is the real proof).
  int const repeats = 500;
  // 3 work-groups for the 4 output tiles: the stream-K units cover K tiles [0, 171), [171, 342) and
  // [342, 512) of the 512 (128 per output tile), so output tiles 1 and 2 are each shared by two peers.
  // With a work-group per tile (any device with 4+ XeCores) each unit would own one whole tile and the
  // fixup would never run.
  EXPECT_TRUE(TestXeStreamKFixupRepeat<Gemm>(DecompositionMode::StreamK, 1, 3, repeats));
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_tensor_op_f32_cooperative, 256x256x32_splitk_fixup_repeat) {
  using Gemm = XE_Device_Gemm_bf16_bf16_f32_tensor_op_f32_cooperative<
    layout::RowMajor, layout::RowMajor>::Gemm;
  using DecompositionMode = gemm::kernel::detail::PersistentTileSchedulerXeStreamKParams::DecompositionMode;
  int const repeats = 500;
  // 8 work-groups, one per split (split-K uses at most one split per work-group): the same schedule on every
  // device.
  EXPECT_TRUE(TestXeStreamKFixupRepeat<Gemm>(DecompositionMode::SplitK, 8, 8, repeats));
}
}
} // namespace cutlass
