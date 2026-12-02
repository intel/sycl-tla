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
    \brief Tests that Xe GEMM initialize() fills EVT atomic reduction outputs with the reduction identity
*/

#include <cmath>
#include <limits>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "gemm_testbed_3x.hpp"

namespace cutlass {
namespace {

using namespace cute;
using namespace cutlass::epilogue::fusion;

using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementAccumulator = float;
using ElementCompute = float;
using ElementC = float;
using ElementD = float;
using LayoutA = layout::RowMajor;
using LayoutB = layout::RowMajor;
using LayoutC = layout::RowMajor;
using LayoutD = layout::RowMajor;
using TileShape = Shape<_256, _256, _32>;
constexpr int AlignmentAB = 128 / sizeof_bits_v<ElementA>;
constexpr int AlignmentCD = 128 / sizeof_bits_v<ElementD>;
constexpr auto RoundStyle = FloatRoundStyle::round_to_nearest;

// D = beta * C + alpha * acc
using Scalar = XeScalarBroadcast<ElementCompute, Stride<_0, _0, int64_t>>;
using LinComb = XeEVT<XeCompute<homogeneous_multiply_add, ElementCompute, ElementCompute, RoundStyle>,
                      Scalar, XeSrcFetch<ElementC>,
                      XeEVT<XeCompute<multiplies, ElementCompute, ElementCompute, RoundStyle>, Scalar, XeAccFetch>>;

enum class Axis { Row, Col, Scalar };  // Row reduces over M, Col over N, Scalar over M and N

template <Axis kAxis, template <class> class RegReduceFn, template <class> class GmemReduceFn>
struct Reduction;

template <template <class> class RegReduceFn, template <class> class GmemReduceFn>
struct Reduction<Axis::Row, RegReduceFn, GmemReduceFn> {
  using Stride = cute::Stride<_0, _1, int64_t>;
  using Op = XeRowReduction<RegReduceFn, RegReduceFn, GmemReduceFn, 0, TileShape,
                            ElementD, ElementCompute, RoundStyle, Stride>;
  static Stride stride(int M, int N) { return {_0{}, _1{}, int64_t(N)}; }
};

template <template <class> class RegReduceFn, template <class> class GmemReduceFn>
struct Reduction<Axis::Col, RegReduceFn, GmemReduceFn> {
  using Stride = cute::Stride<_1, _0, int64_t>;
  using Op = XeColReduction<RegReduceFn, RegReduceFn, GmemReduceFn, 0, TileShape,
                            ElementD, ElementCompute, RoundStyle, Stride>;
  static Stride stride(int M, int N) { return {_1{}, _0{}, int64_t(M)}; }
};

template <template <class> class RegReduceFn, template <class> class GmemReduceFn>
struct Reduction<Axis::Scalar, RegReduceFn, GmemReduceFn> {
  using Stride = cute::Stride<_0, _0, int64_t>;
  using Op = XeScalarReduction<RegReduceFn, GmemReduceFn, ElementD, ElementCompute, RoundStyle, Stride>;
  static Stride stride(int, int) { return {_0{}, _0{}, int64_t(1)}; }
};

template <class Mainloop, class TileScheduler, class Evt>
struct GemmWithEvt {
  using CollectiveEpilogue = typename epilogue::collective::CollectiveBuilder<
      arch::IntelXe, arch::OpClassTensorOp, TileShape, Shape<_1, _1, _1>,
      epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute,
      ElementC, LayoutC, AlignmentCD, ElementD, LayoutD, AlignmentCD,
      epilogue::collective::EpilogueScheduleAuto, Evt>::CollectiveOp;
  using CollectiveMainloop = typename gemm::collective::CollectiveBuilder<
      arch::IntelXe, arch::OpClassTensorOp, ElementA, LayoutA, AlignmentAB, ElementB, LayoutB, AlignmentAB,
      ElementAccumulator, TileShape, Shape<_1, _1, _1>, gemm::collective::StageCountAuto, Mainloop>::CollectiveOp;
  using Gemm = gemm::device::GemmUniversalAdapter<gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, TileScheduler>>;
};

// Every D is negative (C = -1000) and the output starts as a huge positive value, so neither sum nor
// max is right unless initialize() fills the identity. Running twice checks that each initialize() resets the output.
// Inputs are small integers, so every reduction order is exact.
template <Axis kAxis, bool kMax, class Mainloop = gemm::collective::KernelScheduleAuto, class TileScheduler = void>
bool test_reduction_init(int M = 300, int N = 520, int K = 64, int L = 2) {
  using Red = std::conditional_t<kMax,
      Reduction<kAxis, maximum_with_default_nan_propagation, atomic_maximum>,
      Reduction<kAxis, plus, atomic_add>>;
  using Evt = XeEVT<typename Red::Op, LinComb>;
  using Gemm = typename GemmWithEvt<Mainloop, TileScheduler, Evt>::Gemm;
  using GemmKernel = typename Gemm::GemmKernel;

  float const identity = kMax ? -std::numeric_limits<float>::infinity() : 0.f;
  auto combine = [](float a, float b) { return kMax ? std::max(a, b) : a + b; };

  std::vector<ElementA> host_A(size_t(L) * M * K);
  std::vector<ElementB> host_B(size_t(L) * K * N);
  std::vector<ElementC> host_C(size_t(L) * M * N, -1000.f);
  for (size_t i = 0; i < host_A.size(); ++i) { host_A[i] = ElementA(float(int(i * 7 % 5) - 2)); }
  for (size_t i = 0; i < host_B.size(); ++i) { host_B[i] = ElementB(float(int(i * 3 % 5) - 2)); }

  size_t const out_size = kAxis == Axis::Row ? size_t(L) * N : kAxis == Axis::Col ? size_t(L) * M : size_t(L);
  std::vector<float> ref_out(out_size, identity);
  for (int l = 0; l < L; ++l) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
          acc += float(host_A[(size_t(l) * M + m) * K + k]) * float(host_B[(size_t(l) * K + k) * N + n]);
        }
        float d = acc + host_C[(size_t(l) * M + m) * N + n];
        size_t o = kAxis == Axis::Row ? size_t(l) * N + n : kAxis == Axis::Col ? size_t(l) * M + m : size_t(l);
        ref_out[o] = combine(ref_out[o], d);
      }
    }
  }

  DeviceAllocation<ElementA> block_A(host_A.size());
  DeviceAllocation<ElementB> block_B(host_B.size());
  DeviceAllocation<ElementC> block_C(host_C.size());
  DeviceAllocation<ElementD> block_D(host_C.size());
  DeviceAllocation<float> block_out(out_size);
  block_A.copy_from_host(host_A.data());
  block_B.copy_from_host(host_B.data());
  block_C.copy_from_host(host_C.data());

  auto scalar = [](float v) { return typename Scalar::Arguments{{v}, {nullptr}, {}}; };
  typename Evt::Arguments evt_args{
    {scalar(1.f), {}, {scalar(1.f), {}, {}}, {}},
    {block_out.get(), identity, Red::stride(M, N)}
  };

  KernelHardwareInfo hw_info;
  hw_info.sm_count = KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
  typename Gemm::Arguments arguments{
    gemm::GemmUniversalMode::kGemm,
    {M, N, K, L},
    {block_A.get(), make_cute_packed_stride(typename GemmKernel::StrideA{}, make_shape(M, K, L)),
     block_B.get(), make_cute_packed_stride(typename GemmKernel::StrideB{}, make_shape(N, K, L))},
    {evt_args,
     block_C.get(), make_cute_packed_stride(typename GemmKernel::StrideC{}, make_shape(M, N, L)),
     block_D.get(), make_cute_packed_stride(typename GemmKernel::StrideD{}, make_shape(M, N, L))},
    hw_info
  };

  Gemm gemm_op;
  device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(arguments));
  if (gemm_op.can_implement(arguments) != Status::kSuccess) {
    ADD_FAILURE() << "can_implement failed";
    return false;
  }

  for (int launch = 0; launch < 2; ++launch) {
    // 0x7F7F7F7F ~ 3.4e38: above every D, unlike an all-ones NaN, which the sign-split atomic max treats as -inf.
    compat::memset(block_out.get(), 0x7F, out_size * sizeof(float));
    if (gemm_op.initialize(arguments, workspace.get()) != Status::kSuccess || gemm_op.run() != Status::kSuccess) {
      ADD_FAILURE() << "launch " << launch << " failed";
      return false;
    }
    compat::wait();
    std::vector<float> out(out_size);
    block_out.copy_to_host(out.data());
    for (size_t o = 0; o < out_size; ++o) {
      if (!(out[o] == ref_out[o])) {
        ADD_FAILURE() << "launch " << launch << ": output " << o << " is " << out[o] << ", expected " << ref_out[o];
        return false;
      }
    }
  }
  return true;
}

} // namespace

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_evt_reduction_init, RowMax) {
  EXPECT_TRUE((test_reduction_init<Axis::Row, true>()));
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_evt_reduction_init, RowSum) {
  EXPECT_TRUE((test_reduction_init<Axis::Row, false>()));
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_evt_reduction_init, ColMax) {
  EXPECT_TRUE((test_reduction_init<Axis::Col, true>()));
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_evt_reduction_init, ScalarMax) {
  EXPECT_TRUE((test_reduction_init<Axis::Scalar, true>()));
}

TEST(XE_Device_Gemm_bf16t_bf16t_f32t_evt_reduction_init, RowMaxCooperative) {
  EXPECT_TRUE((test_reduction_init<Axis::Row, true, gemm::KernelXeCooperative, gemm::StreamKScheduler>()));
}

} // namespace cutlass
