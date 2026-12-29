/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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
    \brief Regression tests for dynamic FMHA partitioning and split-KV reduction.
*/

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "cutlass_unit_test.h"

#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"
#include "flash_attention_v2/kernel/mha_fwd_kernel.hpp"

using cutlass::mha::kernel::fmha_dynamic_num_partitions;
using cutlass::mha::kernel::fmha_varlen_num_partitions;

TEST(XE_FMHA_Fwd_DynamicPartitions, VarlenCapacityAndCoverage) {
  for (int capacity = 1; capacity <= 128; ++capacity) {
    for (int blocks = 1; blocks <= 1025; ++blocks) {
      int parts = fmha_varlen_num_partitions(blocks, capacity);
      int per_part = cute::ceil_div(blocks, parts);
      EXPECT_GE(parts, 1);
      EXPECT_LE(parts, cute::min(blocks, capacity));
      EXPECT_GE(parts * per_part, blocks);
      EXPECT_LT((parts - 1) * per_part, blocks);
    }
  }
}

TEST(XE_FMHA_Fwd_DynamicPartitions, RepresentativeShapes) {
  EXPECT_EQ(fmha_dynamic_num_partitions(56, 4, 64), 13);
  EXPECT_EQ(fmha_dynamic_num_partitions(64, 4, 64), 16);
  EXPECT_EQ(fmha_dynamic_num_partitions(20, 4, 64), 5);

  EXPECT_EQ(fmha_dynamic_num_partitions(128, 1, 1024), 128);
  EXPECT_EQ(fmha_dynamic_num_partitions(128, 1, 7), 7);
  EXPECT_EQ(fmha_dynamic_num_partitions(8, 16, 64), 1);
  EXPECT_EQ(fmha_dynamic_num_partitions(0, 4, 64), 1);
}

TEST(XE_FMHA_Fwd_DynamicPartitions, EmptyWorkUsesOnePartition) {
  EXPECT_EQ(fmha_dynamic_num_partitions(56, 0, 64), 1);
  EXPECT_EQ(fmha_dynamic_num_partitions(56, 4, 0), 1);
  EXPECT_EQ(fmha_dynamic_num_partitions(56, -1, 64), 1);
  EXPECT_EQ(fmha_dynamic_num_partitions(56, 4, -1), 1);
}

TEST(XE_FMHA_Fwd_DynamicPartitions, ExceedsFormerWorkgroupLimits) {
  for (int partitions : {7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257}) {
    EXPECT_EQ(fmha_dynamic_num_partitions(partitions, 1, 3 * partitions), partitions);
    EXPECT_EQ(fmha_dynamic_num_partitions(2 * partitions, 2, 3 * partitions), partitions);
  }
}

TEST(XE_FMHA_Fwd_DynamicPartitions, ProducesUniformNonEmptySlices) {
  for (int saturation_cores : {0, 1, 8, 20, 56, 128, 129, 257, 1024}) {
    for (int num_batch_heads : {1, 2, 4, 16}) {
      for (int local_k_blocks : {1, 2, 7, 8, 9, 31, 32, 33, 64, 65, 129, 257, 1024}) {
        int target_partitions = cute::max(1, saturation_cores / num_batch_heads);
        target_partitions = cute::min(target_partitions, local_k_blocks);
        int expected_blocks_per_partition = cute::ceil_div(local_k_blocks, target_partitions);
        int expected_partitions = cute::ceil_div(local_k_blocks, expected_blocks_per_partition);

        int num_partitions = fmha_dynamic_num_partitions(
            saturation_cores, num_batch_heads, local_k_blocks);
        EXPECT_EQ(num_partitions, expected_partitions);

        int blocks_per_partition = cute::ceil_div(local_k_blocks, num_partitions);
        EXPECT_GE(num_partitions, 1);
        EXPECT_LE(num_partitions, cute::max(1, saturation_cores / num_batch_heads));
        EXPECT_LE(num_partitions, local_k_blocks);
        EXPECT_GE(num_partitions * blocks_per_partition, local_k_blocks);
        EXPECT_LT((num_partitions - 1) * blocks_per_partition, local_k_blocks);
      }
    }
  }
}

TEST(XE_FMHA_Fwd_DynamicPartitions, SchedulerUsesDynamicPartitionCount) {
  using Scheduler = cutlass::mha::kernel::XeFHMAIndividualPersistentTileScheduler;
  cutlass::mha::kernel::FMHAProblemShape<> shape{{}, 2, 8, 2, 3, 129 * 32, 0, 64, 96};
  cutlass::KernelHardwareInfo hw_info{};
  hw_info.sm_count = 32;

  auto params = Scheduler::to_underlying_arguments(
      shape, hw_info, cute::make_shape(cute::_8{}, cute::_32{}), 4 * 129, 129);
  int num_partitions = fmha_dynamic_num_partitions(
      cutlass::mha::kernel::fmha_split_saturation_cores(4 * 129), 4, 129);

  EXPECT_EQ(params.num_partitions, num_partitions);
  EXPECT_EQ(params.grid.x, 3u);
  EXPECT_EQ(params.grid.y, 2u);
  EXPECT_EQ(params.grid.z, 4u * num_partitions);

  int batch_head, partition;
  params.divmod_num_partitions(batch_head, partition, int(params.grid.z) - 1);
  EXPECT_EQ(batch_head, 3);
  EXPECT_EQ(partition, num_partitions - 1);
}

// Explicit kernel name at namespace scope: a host compiler other than clang
// (-fsycl-host-compiler) needs kernel names forward declarable at namespace scope.
template <int TileCols> class ReductionKernelName;

namespace {

template <int TileCols>
struct ReductionTestFMHA {
  using ProblemShape = cutlass::mha::kernel::FMHAProblemShape<>;
  using ElementO = float;
  using ElementPartialO = float;
  using ElementLSE = float;
  using StrideO = cute::Stride<int, cute::_1, int, int>;
  using StridePartialO = StrideO;
  using TileShapeO = cute::Shape<cute::_1, cute::Int<TileCols>>;
  using Scheduler = cutlass::mha::kernel::XeFHMAIndividualPersistentTileScheduler;

  struct KernelParams {
    ProblemShape shape;
    ElementO *O;
    StrideO dO;
  };

  struct MainloopParams {
    int window_left = -1;
  };

  struct Params {
    KernelParams kernel;
    MainloopParams mainloop;
    ElementPartialO *partial_output_ptr;
    ElementLSE *exp_sums_ptr;
    ElementLSE *max_logits_ptr;
    int num_partitions;
    Scheduler::Params scheduler;
  };

  static bool has_split_partitions(Scheduler::Params const& scheduler) {
    return scheduler.num_partitions > 1;
  }
};

template <class Reduction>
void reduction_kernel(typename Reduction::Params params) {
  Reduction{}(params, nullptr);
}

template <int TileCols>
void check_reduction(int num_partitions) {
  using FMHA = ReductionTestFMHA<TileCols>;
  using Reduction = cutlass::mha::reduction::kernel::ReduceDynamicSplitK<FMHA>;
  using namespace compat::experimental;

  SCOPED_TRACE(::testing::Message() << "tile_cols=" << TileCols << " partitions=" << num_partitions);
  typename FMHA::ProblemShape shape{{}, 2, 4, 2, 3, num_partitions, 0, 64, 2 * TileCols};
  int rows = shape.batch * shape.num_heads_q * shape.seq_len_qo;
  std::vector<float> partial(size_t(rows) * shape.head_size_vo * num_partitions);
  std::vector<float> sums(size_t(rows) * num_partitions);
  std::vector<float> maxima(sums.size());
  std::vector<float> output(size_t(rows) * shape.head_size_vo, std::numeric_limits<float>::quiet_NaN());
  std::vector<double> reference(output.size(), 0);

  for (int batch = 0; batch < shape.batch; ++batch) {
    for (int head = 0; head < shape.num_heads_q; ++head) {
      for (int seq = 0; seq < shape.seq_len_qo; ++seq) {
        int row = (batch * shape.num_heads_q + head) * shape.seq_len_qo + seq;
        float global_max = std::numeric_limits<float>::lowest();
        for (int part = 0; part < num_partitions; ++part) {
          int stat_idx = row * num_partitions + part;
          bool masked = seq == 2 || part % 11 == 0;
          // Row 1 puts the largest logit in a late step; row 2 is fully masked.
          maxima[stat_idx] = masked ? std::numeric_limits<float>::lowest()
              : seq == 1 ? 4.f * part : 0.5f * (part % 7 - 3);
          sums[stat_idx] = masked ? 0.f : float(1 + (part + head + batch) % 5);
          global_max = std::max(global_max, maxima[stat_idx]);
          int partial_row = ((batch * num_partitions + part) * shape.num_heads_q + head)
              * shape.seq_len_qo + seq;
          for (int col = 0; col < shape.head_size_vo; ++col) {
            partial[partial_row * shape.head_size_vo + col] = masked ? 0.f
                : 0.125f * (col % 13 - 6) + 0.03125f * (part % 17 - 8) + 0.25f * head + 0.5f * batch;
          }
        }

        double global_sum = 0;
        for (int part = 0; part < num_partitions; ++part) {
          int stat_idx = row * num_partitions + part;
          double weight = double(sums[stat_idx]) * std::exp2(double(maxima[stat_idx]) - global_max);
          global_sum += weight;
          int partial_row = ((batch * num_partitions + part) * shape.num_heads_q + head)
              * shape.seq_len_qo + seq;
          for (int col = 0; col < shape.head_size_vo; ++col) {
            reference[row * shape.head_size_vo + col] +=
                double(partial[partial_row * shape.head_size_vo + col]) * weight;
          }
        }
        if (global_sum != 0) {
          for (int col = 0; col < shape.head_size_vo; ++col) {
            reference[row * shape.head_size_vo + col] /= global_sum;
          }
        }
      }
    }
  }

  cutlass::DeviceAllocation<float> device_partial(partial.size());
  cutlass::DeviceAllocation<float> device_sums(sums.size());
  cutlass::DeviceAllocation<float> device_maxima(maxima.size());
  cutlass::DeviceAllocation<float> device_output(output.size());
  device_partial.copy_from_host(partial.data());
  device_sums.copy_from_host(sums.data());
  device_maxima.copy_from_host(maxima.data());
  device_output.copy_from_host(output.data());

  auto output_shape = cute::make_shape(
      shape.seq_len_qo, shape.head_size_vo, shape.num_heads_q, shape.batch);
  typename FMHA::Params fmha_params{};
  fmha_params.kernel = {
      shape, device_output.get(), cutlass::make_cute_packed_stride(typename FMHA::StrideO{}, output_shape)};
  fmha_params.partial_output_ptr = device_partial.get();
  fmha_params.exp_sums_ptr = device_sums.get();
  fmha_params.max_logits_ptr = device_maxima.get();
  fmha_params.num_partitions = num_partitions;
  fmha_params.scheduler.num_partitions = num_partitions;
  ASSERT_TRUE(Reduction::requires_reduction(fmha_params));

  auto params = Reduction::to_underlying_arguments(fmha_params);
  launch<reduction_kernel<Reduction>, ReductionKernelName<TileCols>>(
      launch_policy{Reduction::get_grid_shape(params), Reduction::get_block_shape(),
                    kernel_properties{sycl::ext::oneapi::experimental::sub_group_size<cute::intel::sg_size>}},
      params);
  compat::get_default_queue().wait_and_throw();
  device_output.copy_to_host(output.data());

  for (size_t i = 0; i < output.size(); ++i) {
    ASSERT_NEAR(output[i], reference[i], 2e-5) << "output index=" << i;
  }
}

} // namespace

TEST(XE_FMHA_Fwd_DynamicPartitions, ReductionAcrossSplitBoundaries) {
  for (int partitions : {2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257}) {
    check_reduction<32>(partitions);
    check_reduction<64>(partitions);
  }
}

TEST(XE_FMHA_Fwd_DynamicPartitions, ReductionWithMultipleSubgroups) {
  for (int partitions : {33, 129}) {
    check_reduction<96>(partitions);
    check_reduction<128>(partitions);
  }
}