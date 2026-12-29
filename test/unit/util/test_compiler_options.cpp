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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"

namespace compiler_options {

// External host compilers must be able to forward declare this type at namespace scope.
struct CustomLinearCombination : cutlass::epilogue::thread::LinearCombination<float, 1> {
  using LinearCombination::LinearCombination;
};

}  // namespace compiler_options

namespace {

using Element = float;
constexpr int kTileSize = 16;
using TileShape = cute::Shape<cute::_16, cute::_16, cute::_16>;
using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
using LayoutA = cutlass::layout::ColumnMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;

using CollectiveMainloop = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Agnostic, cutlass::arch::OpMultiplyAdd,
    Element, LayoutA, 4, Element, LayoutB, 4, Element, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAuto,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using FusionOp = cutlass::epilogue::fusion::LinearCombination<Element, Element, Element, Element>;
using CollectiveEpilogue = cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Agnostic, cutlass::arch::OpMultiplyAdd, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, Element, Element,
    Element, LayoutC, 4, Element, LayoutC, 4,
    cutlass::epilogue::collective::EpilogueScheduleAuto, FusionOp>::CollectiveOp;

using OutputStride = cutlass::detail::TagToStrideC_t<LayoutC>;
using CustomCollectiveEpilogue = cutlass::epilogue::collective::DefaultEpilogue<
    Element, OutputStride, OutputStride, compiler_options::CustomLinearCombination,
    cutlass::gemm::EpilogueDefault>;

void fill_pattern(std::vector<Element>& values, int period) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int>(i % period) - period / 2;
  }
}

template <class Epilogue = CollectiveEpilogue>
void test_device_agnostic_gemm(int m, int n, Element beta) {
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>, CollectiveMainloop, Epilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  constexpr int k = kTileSize;
  constexpr Element alpha = 1.0f;
  constexpr Element sentinel = -1234.0f;
  std::vector<Element> a(m * k), b(k * n), c(m * n);
  // Reserve space for any writes past the final row of a partial tile.
  std::vector<Element> d(c.size() + kTileSize * (n + 1), sentinel);
  fill_pattern(a, 5);
  fill_pattern(b, 7);
  fill_pattern(c, 11);

  cutlass::DeviceAllocation<Element> device_a(a.size()), device_b(b.size());
  cutlass::DeviceAllocation<Element> device_c(c.size()), device_d(d.size());
  device_a.copy_from_host(a.data());
  device_b.copy_from_host(b.data());
  device_c.copy_from_host(c.data());
  device_d.copy_from_host(d.data());

  auto stride_a = cutlass::make_cute_packed_stride(typename GemmKernel::StrideA{}, cute::make_shape(m, k, 1));
  auto stride_b = cutlass::make_cute_packed_stride(typename GemmKernel::StrideB{}, cute::make_shape(n, k, 1));
  auto stride_c = cutlass::make_cute_packed_stride(typename GemmKernel::StrideC{}, cute::make_shape(m, n, 1));
  auto stride_d = cutlass::make_cute_packed_stride(typename GemmKernel::StrideD{}, cute::make_shape(m, n, 1));

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
      {device_a.get(), stride_a, device_b.get(), stride_b},
      {{alpha, beta}, device_c.get(), stride_c, device_d.get(), stride_d}};

  sycl::queue queue = compat::get_default_queue();
  Gemm gemm;
  ASSERT_EQ(gemm.can_implement(args), cutlass::Status::kSuccess);
  cutlass::DeviceAllocation<std::uint8_t> workspace(Gemm::get_workspace_size(args));
  ASSERT_EQ(gemm.initialize(args, workspace.get(), &queue), cutlass::Status::kSuccess);
  ASSERT_EQ(gemm.run(&queue), cutlass::Status::kSuccess);
  queue.wait_and_throw();
  device_d.copy_to_host(d.data());

  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      int const index = row * n + col;
      Element expected = beta * c[index];
      for (int inner = 0; inner < k; ++inner) {
        expected += alpha * a[inner * m + row] * b[inner * n + col];
      }
      EXPECT_EQ(d[index], expected) << "row " << row << ", column " << col;
    }
  }
  for (std::size_t i = c.size(); i < d.size(); ++i) {
    EXPECT_EQ(d[i], sentinel) << "padding index " << i;
  }
}

}  // namespace

TEST(CompilerOptions, DeviceAgnosticFp32Gemm) {
  test_device_agnostic_gemm(kTileSize, kTileSize, 0.0f);
}

TEST(CompilerOptions, DeviceAgnosticFp32GemmPartialTileWithSource) {
  test_device_agnostic_gemm(20, 12, 1.0f);
}

TEST(CompilerOptions, DeviceAgnosticFp32GemmWithCustomEpilogue) {
  test_device_agnostic_gemm<CustomCollectiveEpilogue>(kTileSize, kTileSize, 1.0f);
}
