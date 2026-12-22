/* Copyright (C) 2026 Intel Corporation, All rights reserved.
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

#include "cutlass/detail/layout.hpp"

#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/mma_atom.hpp>
#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "cutlass_unit_test.h"

using namespace cute;
using namespace cutlass;
using namespace compat::experimental;

// ============================================================================
// Test Helpers
// ============================================================================

template<class...> class DequantizeKernelName;

// Generic dequantize test kernel for SubgroupTensor
template <class SrcType, class DstType, class SrcSGLayout, class DstSGLayout, bool reference>
void dequantize_kernel_subgroup_tensor(SrcType* src_global, DstType* dst_global, float scale)
{
  const int tid = ThreadIdxX();
  constexpr int total_size = size(SrcSGLayout{});
  static_assert(total_size % intel::sg_size == 0, "Total size must be divisible by subgroup size");
  constexpr int values_per_thread = total_size / intel::sg_size;

  // Each thread owns a slice of values (round-robin pattern)
  SrcType src_local[values_per_thread];
  DstType dst_local[values_per_thread];

  // Load from global memory (each thread loads its values)
  for (int i = 0; i < values_per_thread; ++i) {
    src_local[i] = src_global[tid + i * intel::sg_size];
  }

  // Create fragments
  auto src_tensor = make_tensor(make_rmem_ptr(src_local),
                                 make_layout(Shape<Int<values_per_thread>>{}));
  auto dst_tensor = make_tensor(make_rmem_ptr(dst_local),
                                 make_layout(Shape<Int<values_per_thread>>{}));

  // Create SubgroupTensors and perform dequantize
  auto src_sg = make_subgroup_tensor(src_tensor, SrcSGLayout{});
  auto dst_sg = make_subgroup_tensor(dst_tensor, DstSGLayout{});
  reorder(src_sg, dst_sg);
  if constexpr (reference) {
    CUTE_UNROLL
    for (int i = 0; i < dst_sg.size(); ++i) {
      dst_sg(i) = static_cast<DstType>(scale * static_cast<float>(dst_sg(i)));
    }
  } else {
    dequantize(dst_sg, scale);
  }

  // Store back to global memory
  for (int i = 0; i < values_per_thread; ++i) {
    dst_global[tid + i * intel::sg_size] = dst_local[i];
  }
}

// Helper function to run a dequantize test
template <class SrcType, class DstType, class SrcSGLayout, class DstSGLayout, bool reference, int TestID>
void run_dequantize_test(cutlass::host_vector<SrcType>& host_src,
                      cutlass::host_vector<DstType>& host_dst,
                      float scale)
{
  cutlass::device_vector<SrcType> device_src = host_src;
  cutlass::device_vector<DstType> device_dst(size(DstSGLayout{}));

  launch<dequantize_kernel_subgroup_tensor<SrcType, DstType, SrcSGLayout, DstSGLayout, reference>,
         DequantizeKernelName<SrcType, DstType, std::bool_constant<reference>, Int<TestID>>>(
      launch_policy{compat::dim3(1), compat::dim3(intel::sg_size),
                    kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}},
      device_src.data(), device_dst.data(), scale);

  compat::wait_and_throw();
  host_dst = device_dst;
}

// Helper function to initialize source data
template <class SrcType>
void initialize_source(cutlass::host_vector<SrcType>& host_src) {
  for (size_t i = 0; i < host_src.size(); ++i) {
    if constexpr (std::is_same_v<SrcType, cutlass::float_e4m3_t> || std::is_same_v<SrcType, cutlass::float_e5m2_t>) {
      host_src[i] = static_cast<SrcType>(static_cast<float>(i % 17) * 0.5f);
    } else {
      CUTE_INVALID_CONTROL_PATH("Not Implemented");
    }
  }
}

// Generic template-based test helper for dequantize operations
template <class SrcType, class DstType, int TestID>
struct XeDequantizeVVTest {
  static void run() {
    constexpr auto src_sg_tv_layout = make_layout(
      make_shape(
        make_shape(_4{}, _4{}),
        make_shape(
          make_shape(_4{}, _8{}),
          _4{}
        ),
        make_shape(_1{}, _1{})
      ),
      make_stride(
        make_stride(ScaledBasis<Int<1>,1>{}, ScaledBasis<Int<1>,0>{}),
        make_stride(
          make_stride(ScaledBasis<Int<4>,0>{}, ScaledBasis<Int<4>,1>{}),
          ScaledBasis<Int<16>,0>{}
        ),
        make_stride(Int<0>{}, Int<0>{})
      )
    );

    constexpr auto dst_sg_tv_layout = make_layout(
      make_shape(
          make_shape(Int<2>{}, Int<8>{}),
          make_shape(
            make_shape(Int<2>{}, Int<8>{}),
            make_shape(Int<4>{}, Int<2>{})
          )
      ),
      make_stride(
          make_stride(ScaledBasis<Int<1>,1>{}, ScaledBasis<Int<1>,0>{}),
          make_stride(
            make_stride(ScaledBasis<Int<8>,0>{}, ScaledBasis<Int<2>,1>{}),
            make_stride(ScaledBasis<Int<16>,0>{}, ScaledBasis<Int<16>,1>{})
          )
      )
    );

    using SrcSGLayout = decltype(src_sg_tv_layout);
    using DstSGLayout = decltype(dst_sg_tv_layout);
    static_assert(size(SrcSGLayout{}) == size(DstSGLayout{}),
                  "Source and Destination TensorLayouts must have the same number of elements");

    constexpr auto total_elements = size(SrcSGLayout{});
    cutlass::host_vector<SrcType> host_src(total_elements);
    cutlass::host_vector<DstType> host_dst(total_elements);
    cutlass::host_vector<DstType> host_expected(total_elements);

    // Initialize source data
    initialize_source(host_src);

    float scale = 2.0f;

    // Run the dequantize kernel
    run_dequantize_test<SrcType, DstType, SrcSGLayout, DstSGLayout, true, TestID>(host_src, host_expected, scale);
    run_dequantize_test<SrcType, DstType, SrcSGLayout, DstSGLayout, false, TestID>(host_src, host_dst, scale);

    // Verify correctness (with tolerance for floating point)
    for (size_t i = 0; i < host_expected.size(); ++i) {
      EXPECT_NEAR(static_cast<float>(host_dst[i]),
                  static_cast<float>(host_expected[i]), 1e-4f);
    }
  }
};

// Test: dequantize VNNI fp8 to VNNI half/bf16
TEST(CuTe_Xe_Dequantize, VV_e5m2_to_half) {
  XeDequantizeVVTest<cutlass::float_e5m2_t, cutlass::half_t, 0>::run();
}

TEST(CuTe_Xe_Dequantize, VV_e4m3_to_half) {
  XeDequantizeVVTest<cutlass::float_e4m3_t, cutlass::half_t, 1>::run();
}

TEST(CuTe_Xe_Dequantize, VV_e5m2_to_bf16) {
  XeDequantizeVVTest<cutlass::float_e5m2_t, cutlass::bfloat16_t, 2>::run();
}

TEST(CuTe_Xe_Dequantize, VV_e4m3_to_bf16) {
  XeDequantizeVVTest<cutlass::float_e4m3_t, cutlass::bfloat16_t, 3>::run();
}

template <class TVLayout, class LogicalShape, class ElementType>
void remap_tv_to_mn(cutlass::host_vector<ElementType> const& src_tv,
                    cutlass::host_vector<ElementType>& dst_mn,
                    LogicalShape const& logical_shape)
{
  auto tv_shape = shape(TVLayout{});
  int logical_n = int(get<1>(logical_shape));
  for (int tv_idx = 0; tv_idx < static_cast<int>(src_tv.size()); ++tv_idx) {
    auto tv_coord = idx2crd(tv_idx, tv_shape);
    auto mn_coord = TVLayout{}(tv_coord);
    int m = int(get<0>(mn_coord));
    int n = int(get<1>(mn_coord));
    int mn_idx = m * logical_n + n;
    dst_mn[mn_idx] = src_tv[tv_idx];
  }
}

template <class TiledDequantizeType,
          class LowpType,
          class ScaleType,
          class HighpType>
void dequantize_kernel_blockwise(LowpType* lowp_global,
                              ScaleType* scale_global,
                              HighpType* highp_global)
{
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane_id = sg.get_local_linear_id();

  constexpr int SubgroupSize = intel::sg_size;
  using LowpValCount = decltype(size<1>(typename TiledDequantizeType::LowpTVLayout{}));
  using ScaleValCount = decltype(size<1>(typename TiledDequantizeType::ScaleTVLayout{}));
  constexpr int NumLowpVals = LowpValCount::value;
  constexpr int NumScaleVals = ScaleValCount::value;

  LowpType lowp_local[NumLowpVals];
  ScaleType scale_local[NumScaleVals];
  HighpType highp_local[NumLowpVals];

  CUTE_UNROLL
  for (int val = 0; val < NumLowpVals; ++val) {
    int idx = val * SubgroupSize + lane_id;
    lowp_local[val] = lowp_global[idx];
    highp_local[val] = HighpType{};
  }

  CUTE_UNROLL
  for (int val = 0; val < NumScaleVals; ++val) {
    int idx = val * SubgroupSize + lane_id;
    scale_local[val] = scale_global[idx];
  }

  auto lowp = make_tensor(make_rmem_ptr(lowp_local), LowpValCount{});
  auto scale = make_tensor(make_rmem_ptr(scale_local), ScaleValCount{});
  auto highp = make_tensor(make_rmem_ptr(highp_local), LowpValCount{});
  dequantize(TiledDequantizeType{}, lowp, scale, highp);

  CUTE_UNROLL
  for (int val = 0; val < NumLowpVals; ++val) {
    int idx = val * SubgroupSize + lane_id;
    highp_global[idx] = highp_local[val];
  }
}

template <class TiledDequantizeType,
          class LowpType,
          class ScaleType,
          class HighpType>
void dequantize_kernel_tensorwise(LowpType* lowp_global,
                                 ScaleType  scale,
                                 HighpType* highp_global)
{
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane_id = sg.get_local_linear_id();
  constexpr int SubgroupSize = intel::sg_size;
  using LowpValCount = decltype(size<1>(typename TiledDequantizeType::LowpTVLayout{}));
  constexpr int NumLowpVals = LowpValCount::value;

  LowpType lowp_local[NumLowpVals];
  HighpType highp_local[NumLowpVals];

  CUTE_UNROLL
  for (int val = 0; val < NumLowpVals; ++val) {
    int idx = val * SubgroupSize + lane_id;
    lowp_local[val] = lowp_global[idx];
    highp_local[val] = HighpType{};
  }

  auto lowp = make_tensor(make_rmem_ptr(lowp_local), LowpValCount{});
  auto highp = make_tensor(make_rmem_ptr(highp_local), LowpValCount{});
  dequantize(TiledDequantizeType{}, lowp, scale, highp);

  CUTE_UNROLL
  for (int val = 0; val < NumLowpVals; ++val) {
    int idx = val * SubgroupSize + lane_id;
    highp_global[idx] = highp_local[val];
  }
}

TEST(CuTe_Xe_Dequantize, dequantize_blockwise_scale) {
  using HighpType = bfloat16_t;
  using LowpType = cutlass::float_e4m3_t;
  using ScaleType = cutlass::float_ue8m0_t;

  using MMAOperation = XE_DPAS_TT<8, float, HighpType>;
  using TileShape = Shape<_128, _64, _128>;
  using SubgroupLayout = Layout<Shape<_8, _1, _1>>;
  using TiledMMAType = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<TileShape>,
      SubgroupLayout>::TiledMMA;
  auto tiled_mma = TiledMMAType{};

  auto mnk = tiled_mma.tile_mnk();
  auto gmem_b = make_tensor(
      make_gmem_ptr(static_cast<LowpType*>(nullptr)),
      make_layout(make_shape(get<1>(mnk), get<2>(mnk))));
  auto lowp_tiled_copy = make_block_2d_copy_B(tiled_mma, gmem_b);

  constexpr int kBlockSize = 64;
  auto coord_scale = make_identity_tensor(make_shape(
      get<0>(select<1,2>(tiled_mma.tile_mnk())),
      ceil_div(get<1>(select<1,2>(tiled_mma.tile_mnk())), Int<kBlockSize>{})));
  auto gmem_scale = make_tensor(
      make_gmem_ptr(static_cast<ScaleType*>(nullptr)),
      make_layout(shape(coord_scale)));
  auto scale_copy_op = block_2d_selector<ScaleType, ScaleType>(coord_scale.layout(), gmem_scale.stride());
  auto scale_tiled_copy = make_block_2d_copy(scale_copy_op, gmem_scale);

  auto tiled_dequantize = make_tiled_dequantize<kBlockSize>(
      lowp_tiled_copy,
      scale_tiled_copy,
      tiled_mma);

  // define LogicalShapes which are private in TiledDequantize
  using CoordTensor = decltype(make_identity_tensor(select<1, 2>(tiled_mma.tile_mnk())));
  using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
  using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_B(CoordTensor{}));
  using LowpTVLayout = decltype(LowpFragment{}.tv_layout());
  using HighpTVLayout = decltype(HighpFragment{}.tv_layout());
  using ScaleCoordTensor = decltype(coord_scale);
  using ScaleFragment = decltype(scale_tiled_copy.get_slice(0).partition_sg_fragment_D(ScaleCoordTensor{}));
  using ScaleTVLayout = decltype(ScaleFragment{}.tv_layout());
  constexpr auto LowpLogicalShape = atuple_coshape(coalesce(LowpTVLayout{}));
  constexpr auto ScaleLogicalShape = atuple_coshape(coalesce(ScaleTVLayout{}));
  constexpr auto HighpLogicalShape = atuple_coshape(coalesce(HighpTVLayout{}));

  using TiledDequantizeType = decltype(tiled_dequantize);
  using LowpValCount = decltype(size<1>(LowpTVLayout{}));
  using ScaleValCount = decltype(size<1>(ScaleTVLayout{}));
  constexpr int NumLowpVals = LowpValCount::value;
  constexpr int NumScaleVals = ScaleValCount::value;
  constexpr int SubgroupSize = intel::sg_size;
  constexpr int TotalLowpVals = NumLowpVals * SubgroupSize;
  constexpr int TotalScaleVals = NumScaleVals * SubgroupSize;
  constexpr int LogicalM = decltype(get<0>(LowpLogicalShape))::value;
  constexpr int LogicalN = decltype(get<1>(LowpLogicalShape))::value;
  constexpr int ScaleLogicalN = decltype(get<1>(ScaleLogicalShape))::value;

  static_assert(LogicalM * LogicalN == TotalLowpVals,
                "Lowp logical shape must match Lowp TV storage size");
  static_assert(LogicalM * ScaleLogicalN == TotalScaleVals,
                "Scale logical shape must match Scale TV storage size");

  // TV-ordered host buffers
  cutlass::host_vector<LowpType> host_lowp(TotalLowpVals);
  cutlass::host_vector<ScaleType> host_scale(TotalScaleVals);
  cutlass::host_vector<HighpType> host_highp(TotalLowpVals);
  constexpr float kScaleCandidates[] = {0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
  constexpr int kNumScaleCandidates =
      int(sizeof(kScaleCandidates) / sizeof(kScaleCandidates[0]));

  for (int v = 0; v < NumLowpVals; ++v) {
    for (int t = 0; t < SubgroupSize; ++t) {
      int idx = v * SubgroupSize + t;
      host_lowp[idx] = static_cast<LowpType>(((v + t) % 16) * 0.5f + 0.5f);
    }
  }
  for (int v = 0; v < NumScaleVals; ++v) {
    for (int t = 0; t < SubgroupSize; ++t) {
      int idx = v * SubgroupSize + t;
      int candidate_idx = (v + t) % kNumScaleCandidates;
      host_scale[idx] = static_cast<ScaleType>(kScaleCandidates[candidate_idx]);
    }
  }

  cutlass::device_vector<LowpType> device_lowp = host_lowp;
  cutlass::device_vector<ScaleType> device_scale = host_scale;
  cutlass::device_vector<HighpType> device_highp(TotalLowpVals);

  launch<dequantize_kernel_blockwise<TiledDequantizeType, LowpType, ScaleType, HighpType>,
      DequantizeKernelName<TiledDequantizeType, LowpType, ScaleType, HighpType>>(
    launch_policy{compat::dim3(1), compat::dim3(SubgroupSize),
        kernel_properties{sycl_exp::sub_group_size<SubgroupSize>}},
      device_lowp.data(),
      device_scale.data(),
      device_highp.data());

  compat::wait_and_throw();
  host_highp = device_highp;

  cutlass::host_vector<LowpType> host_lowp_mn(TotalLowpVals);
  cutlass::host_vector<ScaleType> host_scale_mn(TotalScaleVals);
  cutlass::host_vector<HighpType> host_highp_mn(TotalLowpVals);

  // Convert TV-ordered host buffers into logical MN order (row-major).
  remap_tv_to_mn<LowpTVLayout>(host_lowp, host_lowp_mn, LowpLogicalShape);
  remap_tv_to_mn<HighpTVLayout>(host_highp, host_highp_mn, HighpLogicalShape);
  remap_tv_to_mn<ScaleTVLayout>(host_scale, host_scale_mn, ScaleLogicalShape);

  for (int m = 0; m < LogicalM; ++m) {
    for (int n = 0; n < LogicalN; ++n) {
      int lowp_idx = m * LogicalN + n;
      int scale_idx = m * ScaleLogicalN + (n / kBlockSize);
      auto expected = static_cast<HighpType>(host_lowp_mn[lowp_idx]) * static_cast<HighpType>(host_scale_mn[scale_idx]);
      EXPECT_NEAR(host_highp_mn[lowp_idx], expected, 1e-3f);
    }
  }
}

TEST(CuTe_Xe_Dequantize, dequantize_tensorwise_scale) {
  using HighpType = bfloat16_t;
  using LowpType = cutlass::float_e4m3_t;
  using ScaleType = cutlass::float_ue8m0_t;

  using MMAOperation = XE_DPAS_TT<8, float, HighpType>;
  using TileShape = Shape<_128, _64, _128>;
  using SubgroupLayout = Layout<Shape<_8, _1, _1>>;
  using TiledMMAType = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<TileShape>,
      SubgroupLayout>::TiledMMA;
  auto tiled_mma = TiledMMAType{};

  auto mnk = tiled_mma.tile_mnk();
  auto gmem_b = make_tensor(
      make_gmem_ptr(static_cast<LowpType*>(nullptr)),
      make_layout(make_shape(get<1>(mnk), get<2>(mnk))));
  auto lowp_tiled_copy = make_block_2d_copy_B(tiled_mma, gmem_b);

  auto tiled_dequantize = make_tiled_dequantize(
      lowp_tiled_copy,
      tiled_mma);

  // define LogicalShape which are private in TiledDequantize
  using CoordTensor = decltype(make_identity_tensor(select<1, 2>(tiled_mma.tile_mnk())));
  using LowpFragment = decltype(lowp_tiled_copy.get_slice(0).partition_sg_fragment_D(CoordTensor{}));
  using HighpFragment = decltype(tiled_mma.get_slice(0).partition_sg_fragment_B(CoordTensor{}));
  using LowpTVLayout = decltype(LowpFragment{}.tv_layout());
  using HighpTVLayout = decltype(HighpFragment{}.tv_layout());
  constexpr auto LowpLogicalShape = atuple_coshape(coalesce(LowpTVLayout{}));

  using TiledDequantizeType = decltype(tiled_dequantize);
  using LowpValCount = decltype(size<1>(LowpTVLayout{}));
  constexpr int NumLowpVals = LowpValCount::value;
  constexpr int SubgroupSize = intel::sg_size;
  constexpr int TotalLowpVals = NumLowpVals * SubgroupSize;

  constexpr int LogicalM = decltype(get<0>(LowpLogicalShape))::value;
  constexpr int LogicalN = decltype(get<1>(LowpLogicalShape))::value;
  static_assert(LogicalM * LogicalN == TotalLowpVals,
                "Lowp logical shape must match Lowp TV storage size");

  constexpr float kScaleValueF = 4.0f;
  ScaleType scale_value = static_cast<ScaleType>(kScaleValueF);

  cutlass::host_vector<LowpType> host_lowp(TotalLowpVals);
  cutlass::host_vector<HighpType> host_highp(TotalLowpVals);

  for (int v = 0; v < NumLowpVals; ++v) {
    for (int t = 0; t < SubgroupSize; ++t) {
      int idx = v * SubgroupSize + t;
      host_lowp[idx] = static_cast<LowpType>(((v + t) % 16) * 0.5f + 0.5f);
    }
  }

  cutlass::device_vector<LowpType> device_lowp = host_lowp;
  cutlass::device_vector<HighpType> device_highp(TotalLowpVals);

  launch<dequantize_kernel_tensorwise<TiledDequantizeType, LowpType, ScaleType, HighpType>,
      DequantizeKernelName<TiledDequantizeType, LowpType, ScaleType, HighpType>>(
    launch_policy{compat::dim3(1), compat::dim3(SubgroupSize),
        kernel_properties{sycl_exp::sub_group_size<SubgroupSize>}},
      device_lowp.data(),
      scale_value,
      device_highp.data());

  compat::wait_and_throw();
  host_highp = device_highp;

  cutlass::host_vector<LowpType> host_lowp_mn(TotalLowpVals);
  cutlass::host_vector<HighpType> host_highp_mn(TotalLowpVals);

  // Convert TV-ordered host buffers into logical MN order (row-major).
  remap_tv_to_mn<LowpTVLayout>(host_lowp, host_lowp_mn, LowpLogicalShape);
  remap_tv_to_mn<HighpTVLayout>(host_highp, host_highp_mn, LowpLogicalShape);

  auto scale_highp = static_cast<HighpType>(scale_value);
  for (int m = 0; m < LogicalM; ++m) {
    for (int n = 0; n < LogicalN; ++n) {
      int lowp_idx = m * LogicalN + n;
      auto expected = static_cast<HighpType>(float(host_lowp_mn[lowp_idx]) * float(scale_highp));
      EXPECT_NEAR(host_highp_mn[lowp_idx], expected, 1e-3f);
    }
  }
}
