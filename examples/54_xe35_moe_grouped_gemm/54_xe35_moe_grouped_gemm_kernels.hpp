/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The device side of the example: one greedy MoE grouped-GEMM kernel per data type,
           built from the Xe MoE collective, store epilogue and greedy tile scheduler.

    Contract with the host side:
      - activations : device [total_rows, K] of Dtype::ElementA, experts back to back.
      - weights     : device, num_experts B matrices of Dtype::ElementB. Prepacked
                      (xe_moe_prepack_b) iff kXeMoePrepackedB<ElementB>; else [E, N, K].
      - scales_a / scales_b : device scale surfaces, xe_moe_scale_layout.hpp's layout;
                      null for ScaleKind::kPlain.
      - outputs     : device [total_rows, N] of Dtype::ElementD.
      - rows_per_expert : device [num_experts] int32, the routed rows of each expert.
      - tile_counter: device, 2 int32, zeroed once; every launch leaves it zeroed.
      - sm_count    : Xe cores of the device (one persistent workgroup each).
      - use_decode_plan : finds each tile's expert from a per-launch SLM plan; false: scans
                      rows_per_expert. Ignored when work_stealing.
      - work_stealing : workgroups past the first sm_count claim tiles from tile_counter
                      instead of the grid stride (moe_gemm_wants_work_stealing<Dtype> picks it).
    moe_gemm_launch submits exactly one kernel and does not wait.
*/
#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include "54_xe35_moe_grouped_gemm_dtypes.hpp"

namespace cutlass::moe::example {

struct MoeGemmArguments {
  const void *activations = nullptr;
  const void *weights = nullptr;
  const void *scales_a = nullptr;
  const void *scales_b = nullptr;
  void *outputs = nullptr;
  const int32_t *rows_per_expert = nullptr;
  int32_t num_experts = 0;
  int32_t N = 0;
  int32_t K = 0;
  int32_t *tile_counter = nullptr;
  int sm_count = 0;
  bool use_decode_plan = true;
  bool work_stealing = false;
};

template <class Dtype>
sycl::event moe_gemm_launch(sycl::queue &queue, MoeGemmArguments const &arguments);

// Whether a launch over these host row counts should use work stealing (prefill shapes).
template <class Dtype>
bool moe_gemm_wants_work_stealing(std::vector<int> const &rows_per_expert, int N, int K);

} // namespace cutlass::moe::example

// DEVICE SIDE BELOW (owned by the kernel agent): the definition of moe_gemm_launch<Dtype>
// for each of the seven Dtypes.

#include <cstddef>
#include <stdexcept>

#include <cute/atom/mma_atom.hpp>
#include <cute/tensor.hpp>

#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"
#include "cutlass/gemm/kernel/xe_moe_gemm_greedy.hpp"
#include "cutlass/epilogue/collective/xe_moe_store_epilogue.hpp"

namespace cutlass::moe::example {

using namespace cute;

// The one subgroup layout every dtype's two tiles share: 8 along M, 4 along N.
using XeMoeSubgroupLayout = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;

template <int32_t BlockM, int32_t BlockN, int32_t BlockK>
using XeMoeTile = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;

// Config's DPAS atom: BlockFp8's scale (a software fold after a plain DPAS) does not fit
// BDPAS's scaling operand (E8M0 over 32 elements), so BlockFp8 and INT4 x INT8 (folded the
// same way) use the plain DPAS atom; every other scaled path uses BDPAS. INT4 x INT8 runs
// the int8 DPAS (int32 accumulator).
template <class ElementA, bool BlockScaled, bool BlockFp8>
using XeMoeDpasOp =
    cute::conditional_t<std::is_integral_v<ElementA>, XE_DPAS_TT<8, int32_t, int8_t, int8_t>,
                        cute::conditional_t<BlockScaled && !BlockFp8, XE_BDPAS_TT<8, float, ElementA>,
                                           XE_DPAS_TT<8, float, ElementA, ElementA>>>;

template <class ElementA, bool BlockScaled, bool BlockFp8, class Tile>
using XeMoeTiledMma =
    typename TiledMMAHelper<MMA_Atom<XeMoeDpasOp<ElementA, BlockScaled, BlockFp8>>, Layout<Tile>,
                            XeMoeSubgroupLayout>::TiledMMA;

// One dtype's kernel: mainloop dispatch policy, D store policy, and its two tiles
// (Large=256 rows, Small=192 rows; fp8_block halves both so its 128-wide block-scale
// grid stays a whole number of SG_N (64) tiles). BLK_K is the dtype's own (bf16 32,
// fp8/mxfp8/W4A8 64, mxfp4 128).
template <class Dtype, int32_t BlockK, int32_t LargeM = 256, int32_t SmallM = 192>
struct XeMoeGreedyKernelConfig {
  using ElementA = typename Dtype::ElementA;
  using ElementB = typename Dtype::ElementB;
  using ElementD = typename Dtype::ElementD;
  using ElementScale = typename Dtype::ElementScale;
  static constexpr bool kPlain = Dtype::scale_kind == ScaleKind::kPlain;
  static constexpr bool kBlockFp8 = Dtype::scale_kind == ScaleKind::kBlockFp8;
  static constexpr bool kBlockScaled = !kPlain;
  using Mainloop = cutlass::gemm::MainloopXeMoeGreedy<kPlain, Dtype::group_n, Dtype::group_k,
                                                      kBlockFp8>;
  // mxfp8 / mxfp4 (Block) defer the large tile's D store, peeling K-tile 0 instead of a
  // zero-fill; fp8 tensor / fp8 block defer without the peel (no MX zip operand to peel
  // into); bf16 and W4A8 (converted-B rescale must run before the store) do not defer.
  static constexpr bool kNarrowB = cute::sizeof_bits_v<ElementB> < cute::sizeof_bits_v<ElementA>;
  using StorePolicy = cute::conditional_t<
      kNarrowB, cutlass::epilogue::collective::XeMoeStorePolicyOff,
      cute::conditional_t<Dtype::scale_kind == ScaleKind::kBlock,
                          cutlass::epilogue::collective::XeMoeStorePolicyDeferPeeled,
                          cute::conditional_t<Dtype::scale_kind == ScaleKind::kTensor ||
                                                  Dtype::scale_kind == ScaleKind::kBlockFp8,
                                             cutlass::epilogue::collective::XeMoeStorePolicyDefer,
                                             cutlass::epilogue::collective::XeMoeStorePolicyOff>>>;
  using TiledMmaLarge = XeMoeTiledMma<ElementA, kBlockScaled, kBlockFp8, XeMoeTile<LargeM, 512, BlockK>>;
  using TiledMmaSmall = XeMoeTiledMma<ElementA, kBlockScaled, kBlockFp8, XeMoeTile<SmallM, 512, BlockK>>;
  // W4A8 keeps DeferStore off above but still needs the narrow-B prepacked B operand,
  // handled by XeMoeBOperand on ElementB's own width -- no kernel-config change needed here.
  using Kernel = cutlass::gemm::kernel::XeMoeGemmGreedy<
      Mainloop, StorePolicy, /*GmemTiledCopyA=*/void, /*GmemTiledCopyB=*/void,
      /*GmemTiledCopyD=*/void, typename Dtype::LayoutA, typename Dtype::LayoutB, typename Dtype::LayoutD,
      TiledMmaLarge, TiledMmaSmall, ElementA, ElementB, typename Dtype::ElementScale, ElementD>;
};

// Each dtype's kernel config. A type map, not seven explicit moe_gemm_launch specializations,
// so a translation unit instantiates only the kernel of the dtype it launches.
template <class Dtype> struct XeMoeGreedyKernelFor;
template <> struct XeMoeGreedyKernelFor<Bf16Dtype> : XeMoeGreedyKernelConfig<Bf16Dtype, 32> {};
template <> struct XeMoeGreedyKernelFor<Fp8TensorDtype> : XeMoeGreedyKernelConfig<Fp8TensorDtype, 64> {};
template <> struct XeMoeGreedyKernelFor<Fp8BlockDtype> : XeMoeGreedyKernelConfig<Fp8BlockDtype, 64, 128, 64> {};
template <> struct XeMoeGreedyKernelFor<Mxfp8Dtype> : XeMoeGreedyKernelConfig<Mxfp8Dtype, 64> {};
template <> struct XeMoeGreedyKernelFor<Mxfp4Dtype> : XeMoeGreedyKernelConfig<Mxfp4Dtype, 128> {};
template <> struct XeMoeGreedyKernelFor<Mxfp4Mxfp8Dtype> : XeMoeGreedyKernelConfig<Mxfp4Mxfp8Dtype, 64> {};
template <> struct XeMoeGreedyKernelFor<Int4Int8Dtype> : XeMoeGreedyKernelConfig<Int4Int8Dtype, 64> {};

// Every dtype's launch: builds kernel Arguments from the host's MoeGemmArguments (casting
// the type-erased pointers to the dtype's element types) plus the device-owned scalars
// (B's padded K, the scale grid), sizes SLM from the runtime expert count (the
// SharedStorageSize deviation XeMoeGemmGreedy documents), and submits one
// persistent-workgroup kernel.
template <class Config>
sycl::event xe_moe_greedy_launch(sycl::queue &queue, MoeGemmArguments const &arguments) {
  using Kernel = typename Config::Kernel;
  using ElementA = typename Config::ElementA;
  using ElementB = typename Config::ElementB;
  using ElementD = typename Config::ElementD;
  using ElementS = typename Config::ElementScale;

  typename Kernel::Arguments kernel_args{};
  kernel_args.problem_shape.num_experts = arguments.num_experts;
  kernel_args.problem_shape.N = arguments.N;
  kernel_args.problem_shape.K = arguments.K;
  kernel_args.problem_shape.rows_per_expert = arguments.rows_per_expert;
  kernel_args.mainloop.activations = static_cast<const ElementA *>(arguments.activations);
  kernel_args.mainloop.weights = static_cast<const ElementB *>(arguments.weights);
  kernel_args.mainloop.scales_a = static_cast<const ElementS *>(arguments.scales_a);
  kernel_args.mainloop.scales_b = static_cast<const ElementS *>(arguments.scales_b);
  kernel_args.mainloop.weights_k = cutlass::gemm::collective::xe_moe_stored_b_k<ElementB>(arguments.K);
  kernel_args.mainloop.group_n = Config::Mainloop::kGroupN;
  kernel_args.mainloop.group_k = Config::Mainloop::kGroupK;
  kernel_args.epilogue.outputs = static_cast<ElementD *>(arguments.outputs);
  kernel_args.use_decode_plan = arguments.use_decode_plan;
  kernel_args.work_stealing = arguments.work_stealing;
  kernel_args.tile_counter = arguments.tile_counter;
  kernel_args.sm_count = arguments.sm_count;

  if (!Kernel::can_implement(kernel_args)) {
    throw std::runtime_error("moe_gemm_launch: shape not supported by the MoE kernel");
  }

  auto params = Kernel::to_underlying_arguments(kernel_args, nullptr);
  const dim3 grid = Kernel::get_grid_shape(params);
  const dim3 block = Kernel::get_block_shape();
  const std::size_t smem_words =
      Kernel::shared_storage_size(kernel_args) / sizeof(int32_t);

  return queue.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<int32_t, 1> smem(sycl::range<1>(cute::max(smem_words, std::size_t(1))), cgh);
    const sycl::range<3> global(1, 1, static_cast<std::size_t>(grid.x) * block.x);
    const sycl::range<3> local(1, 1, static_cast<std::size_t>(block.x));
    cgh.parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3>) {
      Kernel kernel{};
      kernel(params, reinterpret_cast<char *>(smem.get_multi_ptr<sycl::access::decorated::no>().get()));
    });
  });
}

template <class Dtype>
sycl::event moe_gemm_launch(sycl::queue &queue, MoeGemmArguments const &arguments) {
  return xe_moe_greedy_launch<XeMoeGreedyKernelFor<Dtype>>(queue, arguments);
}

// Work stealing (an atomic claim per tile) vs the grid stride: pays off when the stride's
// tail (idle Xe cores while one finishes its heavy experts) is a large part of the launch --
// a few tiles per Xe core, K loop long enough to hide the claim's atomic and barrier.
// Decode shapes (up to kDecodeMaxRows rows) keep the stride: nothing to steal. Tile bounds
// were measured in 256x256 tiles; this kernel's tiles are 512 wide, so they are halved.
inline constexpr int64_t kDecodeMaxRows = 128;
inline constexpr int64_t kWorkStealingMinTiles = 32;
inline constexpr int64_t kWorkStealingMaxTiles = 1024;
inline constexpr int kWorkStealingMinK = 1536;

template <class Dtype>
bool moe_gemm_wants_work_stealing(std::vector<int> const &rows_per_expert, int N, int K) {
  using Kernel = typename XeMoeGreedyKernelFor<Dtype>::Kernel;
  using MPlan = typename Kernel::Scheduler::MPlan;
  int64_t rows = 0, m_tiles = 0;
  for (int expert_rows : rows_per_expert) {
    rows += expert_rows;
    m_tiles += MPlan::from_rows(expert_rows).m_tiles;
  }
  const int64_t tiles = m_tiles * ceil_div(N, Kernel::kBlockN);
  return rows > kDecodeMaxRows && K > kWorkStealingMinK && tiles > kWorkStealingMinTiles &&
         tiles <= kWorkStealingMaxTiles;
}

} // namespace cutlass::moe::example
