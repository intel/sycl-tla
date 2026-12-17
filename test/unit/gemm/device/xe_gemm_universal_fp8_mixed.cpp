/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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
#include <gtest/gtest.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "xe_default_gemm_configuration.hpp"
#include <cmath>
#include <vector>
#include "cutlass/util/device_memory.h"
#include "gemm_testbed_3x.hpp"

using namespace cutlass;

namespace {

// Convert-only FP8 GEMM: A and B may be different FP8 flavors; each is decoded by its own type.
template<typename OperandA_, typename OperandB_, typename ElementOutput_,
         typename LayoutA, typename LayoutB,
         typename TileShapeT_ = Shape<_256, _256, _32>,
         typename SgLayoutT_ = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>>
struct MainloopIntelXeXMX16FP8Config {
    using OperandA = OperandA_;
    using OperandB = OperandB_;
    using ElementOutput = ElementOutput_;
    using ElementAccumulator = float;
    using ElementComputeEpilogue = float;

    using TileShape = TileShapeT_;
    constexpr static int PipelineStages = 2;

    using TiledMma = typename TiledMMAHelper<
        MMA_Atom<XE_8x16x16_F32F16F16F32_TT>,
        Layout<TileShape>,
        SgLayoutT_
    >::TiledMMA;

    using GmemTiledCopyA = void;
    using GmemTiledCopyB = void;

    using DispatchPolicy = gemm::MainloopXeL1StagedFP8Scaling<PipelineStages>;

    using CollectiveMainloop = gemm::collective::CollectiveMma<
        DispatchPolicy,
        TileShape,
        OperandA,
        cutlass::gemm::TagToStrideA_t<LayoutA>,
        OperandB,
        cutlass::gemm::TagToStrideB_t<LayoutB>,
        TiledMma,
        GmemTiledCopyA, void, void, cute::identity,
        GmemTiledCopyB, void, void, cute::identity
    >;

    using EpilogueOp = cutlass::epilogue::fusion::LinearCombination<
        ElementOutput, ElementComputeEpilogue,
        ElementAccumulator, ElementAccumulator,
        cutlass::FloatRoundStyle::round_to_nearest
    >;

    using FusionCallBacks = cutlass::epilogue::fusion::FusionCallbacks<
        cutlass::epilogue::IntelXeXMX16,
        EpilogueOp,
        TileShape,
        decltype(tile_shape(TiledMma()))
    >;

    // 16-bit D needs the U16 store atom.
    using StoreAtomD = cute::conditional_t<
        cute::is_same_v<ElementOutput, float>,
        XE_2D_U32x8x16_ST_N,
        XE_2D_U16x8x16_ST_N>;

    using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveEpilogue<
        cutlass::epilogue::IntelXeXMX16,
        TileShape,
        ElementAccumulator, cutlass::gemm::TagToStrideC_t<LayoutA>,
        ElementOutput, cutlass::gemm::TagToStrideC_t<LayoutA>,
        FusionCallBacks,
        XE_2D_U32x8x16_LD_N, void, void,
        StoreAtomD, void, void
    >;

    using GemmKernel = gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue
    >;

    using Gemm = gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template<typename ElementA, typename ElementB, typename ElementOutput>
void expect_mixed_fp8_matches_reference() {
    using Gemm = typename MainloopIntelXeXMX16FP8Config<
        cute::tuple<ElementA>, cute::tuple<ElementB>, ElementOutput,
        layout::RowMajor, layout::RowMajor>::Gemm;
    EXPECT_TRUE(test::gemm::device::TestXe<Gemm>(64, 64, 64, 1, 1.0, 0.0));
}

TEST(MainloopIntelXeXMX16FP8Mixed_ConvertOnly, E4M3_E4M3_FP32) {
    expect_mixed_fp8_matches_reference<float_e4m3_t, float_e4m3_t, float>();
}
TEST(MainloopIntelXeXMX16FP8Mixed_ConvertOnly, E4M3_E5M2_FP32) {
    expect_mixed_fp8_matches_reference<float_e4m3_t, float_e5m2_t, float>();
}
TEST(MainloopIntelXeXMX16FP8Mixed_ConvertOnly, E5M2_E4M3_FP32) {
    expect_mixed_fp8_matches_reference<float_e5m2_t, float_e4m3_t, float>();
}
TEST(MainloopIntelXeXMX16FP8Mixed_ConvertOnly, E5M2_E5M2_FP32) {
    expect_mixed_fp8_matches_reference<float_e5m2_t, float_e5m2_t, float>();
}


// Groupwise scale varies per row (A) / column (B) and per K group, so a wrong lane mapping shows up.
float group_scale(float base, int idx, int group) {
    return base * (0.5f + 0.25f * float((idx + 3 * group) % 5));
}

// Tensorwise scale: one FP16 scale per operand, broadcast over the whole tensor (stride 0).
// Groupwise scale: one FP16 scale per row of A / column of B per group_size slice of K.
template<typename ElementA, typename ElementB, typename ElementOutput,
         bool GroupwiseA = false, bool GroupwiseB = false>
void expect_scaled_matches_reference(float scale_a, float scale_b, int K = 64, int group_size = 0) {
    using ScaleA = cute::conditional_t<GroupwiseA, cute::tuple<ElementA, half_t>,
                                       cute::tuple<ElementA, half_t, cute::Stride<_0, _0, _0>>>;
    using ScaleB = cute::conditional_t<GroupwiseB, cute::tuple<ElementB, half_t>,
                                       cute::tuple<ElementB, half_t, cute::Stride<_0, _0, _0>>>;
    using Gemm = typename MainloopIntelXeXMX16FP8Config<
        ScaleA, ScaleB, ElementOutput,
        layout::RowMajor, layout::RowMajor>::Gemm;
    using GemmKernel = typename Gemm::GemmKernel;
    using CollectiveMainloop = typename GemmKernel::CollectiveMainloop;

    const int M = 64, N = 64, L = 1;
    if (group_size == 0) group_size = K;
    const int scale_k = K / group_size;
    typename GemmKernel::ProblemShape problem_size{M, N, K, L};

    std::vector<ElementA> host_A(M * K);
    std::vector<ElementB> host_B(K * N);
    for (int i = 0; i < M * K; ++i) host_A[i] = ElementA(float((i % 7) - 3) * 0.25f);
    for (int i = 0; i < K * N; ++i) host_B[i] = ElementB(float((i % 5) - 2) * 0.25f);
    std::vector<float> host_C(M * N, 0.f);
    std::vector<ElementOutput> host_D(M * N, ElementOutput(0.f));

    cutlass::DeviceAllocation<ElementA> dev_A(host_A.size());
    cutlass::DeviceAllocation<ElementB> dev_B(host_B.size());
    cutlass::DeviceAllocation<float> dev_C(host_C.size());
    cutlass::DeviceAllocation<ElementOutput> dev_D(host_D.size());
    // Groupwise scales are (M|N, scale_k) with the row/column index contiguous.
    std::vector<half_t> host_sA(GroupwiseA ? M * scale_k : 1, half_t(scale_a));
    std::vector<half_t> host_sB(GroupwiseB ? N * scale_k : 1, half_t(scale_b));
    if constexpr (GroupwiseA) {
      for (int g = 0; g < scale_k; ++g)
        for (int m = 0; m < M; ++m) host_sA[m + g * M] = half_t(group_scale(scale_a, m, g));
    }
    if constexpr (GroupwiseB) {
      for (int g = 0; g < scale_k; ++g)
        for (int n = 0; n < N; ++n) host_sB[n + g * N] = half_t(group_scale(scale_b, n, g));
    }
    cutlass::DeviceAllocation<half_t> dev_sA(host_sA.size());
    cutlass::DeviceAllocation<half_t> dev_sB(host_sB.size());
    dev_A.copy_from_host(host_A.data());
    dev_B.copy_from_host(host_B.data());
    dev_C.copy_from_host(host_C.data());
    dev_sA.copy_from_host(host_sA.data());
    dev_sB.copy_from_host(host_sB.data());

    typename CollectiveMainloop::NonVoidStrideScaleA stride_sA{};
    typename CollectiveMainloop::NonVoidStrideScaleB stride_sB{};
    if constexpr (GroupwiseA) stride_sA = {_1{}, int64_t(M), int64_t(M) * scale_k};
    if constexpr (GroupwiseB) stride_sB = {_1{}, int64_t(N), int64_t(N) * scale_k};

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    typename GemmKernel::StrideA stride_A = cutlass::make_cute_packed_stride(typename GemmKernel::StrideA{}, cute::make_shape(M, K, L));
    typename GemmKernel::StrideB stride_B = cutlass::make_cute_packed_stride(typename GemmKernel::StrideB{}, cute::make_shape(N, K, L));
    typename GemmKernel::StrideC stride_C = cutlass::make_cute_packed_stride(typename GemmKernel::StrideC{}, cute::make_shape(M, N, L));
    typename GemmKernel::StrideD stride_D = cutlass::make_cute_packed_stride(typename GemmKernel::StrideD{}, cute::make_shape(M, N, L));

    typename GemmKernel::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      problem_size,
      {dev_A.get(), stride_A, dev_B.get(), stride_B,
       dev_sA.get(), stride_sA,
       dev_sB.get(), stride_sB,
       nullptr, typename CollectiveMainloop::NonVoidStrideZeroA{},
       nullptr, typename CollectiveMainloop::NonVoidStrideZeroB{},
       group_size},
      {{1.0f, 0.0f}, dev_C.get(), stride_C, dev_D.get(), stride_D},
      hw_info
    };

    Gemm gemm_op;
    EXPECT_EQ(gemm_op.can_implement(arguments), cutlass::Status::kSuccess);
    cutlass::DeviceAllocation<uint8_t> workspace(Gemm::get_workspace_size(arguments));
    EXPECT_EQ(gemm_op.initialize(arguments, workspace.get()), cutlass::Status::kSuccess);
    EXPECT_EQ(gemm_op.run(), cutlass::Status::kSuccess);

    dev_D.copy_to_host(host_D.data());

    double err2 = 0.0, ref2 = 0.0;
    double ratio_sum = 0.0;
    int ratio_cnt = 0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
          const int g = k / group_size;
          const float sa = static_cast<float>(host_sA[GroupwiseA ? m + g * M : 0]);
          const float sb = static_cast<float>(host_sB[GroupwiseB ? n + g * N : 0]);
          half_t a_s(static_cast<float>(host_A[m * K + k]) * sa);
          half_t b_s(static_cast<float>(host_B[k * N + n]) * sb);
          acc += static_cast<float>(a_s) * static_cast<float>(b_s);
        }
        double ref = acc;
        double d = static_cast<float>(host_D[m * N + n]);
        err2 += (d - ref) * (d - ref);
        ref2 += ref * ref;
        if (ref > 1e-6 || ref < -1e-6) { ratio_sum += d / ref; ++ratio_cnt; }
      }
    }
    EXPECT_GT(ref2, 0.0);
    EXPECT_LE(std::sqrt(err2 / ref2), 0.05) << "scale_a=" << scale_a << " scale_b=" << scale_b
      << " group_size=" << group_size << " mean(d/ref)=" << (ratio_cnt ? ratio_sum / ratio_cnt : 0.0);
}

TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, E4M3_E4M3_FP32_UnitScale) {
    expect_scaled_matches_reference<float_e4m3_t, float_e4m3_t, float>(1.0f, 1.0f);
}
TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, E4M3_E5M2_FP32_Scaled) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float>(2.0f, 3.0f);
}
TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, E5M2_E4M3_FP32_Scaled) {
    expect_scaled_matches_reference<float_e5m2_t, float_e4m3_t, float>(2.0f, 3.0f);
}
TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, E5M2_E5M2_FP32_Scaled) {
    expect_scaled_matches_reference<float_e5m2_t, float_e5m2_t, float>(2.0f, 3.0f);
}

TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, DiagScaleA_Only_E4M3_E5M2_FP32) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float>(2.0f, 1.0f);
}
TEST(MainloopIntelXeXMX16FP8Mixed_TensorwiseScale, DiagScaleB_Only_E4M3_E5M2_FP32) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float>(1.0f, 3.0f);
}

// Groupwise: K = 128, the other operand tensorwise 1.0 in the *_Only cases.
TEST(MainloopIntelXeXMX16FP8Mixed_GroupwiseScale, A_Only_E4M3_E5M2_FP32_G32) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float, true, false>(2.0f, 1.0f, 128, 32);
}
TEST(MainloopIntelXeXMX16FP8Mixed_GroupwiseScale, B_Only_E4M3_E5M2_FP32_G32) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float, false, true>(1.0f, 3.0f, 128, 32);
}
TEST(MainloopIntelXeXMX16FP8Mixed_GroupwiseScale, AB_E4M3_E5M2_FP32_G32) {
    expect_scaled_matches_reference<float_e4m3_t, float_e5m2_t, float, true, true>(2.0f, 3.0f, 128, 32);
}
TEST(MainloopIntelXeXMX16FP8Mixed_GroupwiseScale, AB_E5M2_E4M3_FP32_G64) {
    expect_scaled_matches_reference<float_e5m2_t, float_e4m3_t, float, true, true>(2.0f, 3.0f, 128, 64);
}
TEST(MainloopIntelXeXMX16FP8Mixed_GroupwiseScale, AB_E4M3_E4M3_FP32_G128) {
    expect_scaled_matches_reference<float_e4m3_t, float_e4m3_t, float, true, true>(2.0f, 3.0f, 128, 128);
}

} // namespace
