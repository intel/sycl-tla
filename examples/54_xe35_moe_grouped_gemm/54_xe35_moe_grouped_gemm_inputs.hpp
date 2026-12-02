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
    \brief Builds one MoE grouped-GEMM problem's device buffers: random A and B,
           per-expert row counts, packed scale surfaces (scaled dtypes only),
           prepacked B (dtypes the collective prepacks), and the zeroed
           work-stealing tile counter. MoeExampleInputs::build() returns the
           MoeGemmArguments a launch needs.

    Scale-surface geometry and the B prepack come from the Xe MoE collective
    (xe_moe_b_operand.hpp, xe_moe_scale_layout.hpp), not re-derived here, so the
    device side reads the same layout.
*/

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include <cute/numeric/numeric_types.hpp>
#include <cute/util/type_traits.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/initialize_block.hpp"

#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"
#include "cutlass/gemm/collective/xe_moe_scale_layout.hpp"

#include "54_xe35_moe_grouped_gemm_dtypes.hpp"
#include "54_xe35_moe_grouped_gemm_kernels.hpp"

namespace cutlass::moe::example {

// A skewed split of total_rows over num_experts: expert i's share is drawn from
// a Zipf-like weight 1 / (i + 1), so the first few experts carry most of the
// tokens -- the shape a real MoE router produces. Deterministic in seed.
inline std::vector<int> routed_row_counts(int num_experts, int64_t total_rows, uint64_t seed) {
  std::vector<int> counts(num_experts, 0);
  if (num_experts <= 0 || total_rows <= 0) {
    return counts;
  }
  std::mt19937_64 rng(seed);
  std::vector<double> weight(num_experts);
  double weight_sum = 0.0;
  for (int e = 0; e < num_experts; ++e) {
    // A small random jitter keeps experts at the same rank from tying exactly.
    const double jitter = 0.5 + std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    weight[e] = jitter / double(e + 1);
    weight_sum += weight[e];
  }
  int64_t assigned = 0;
  for (int e = 0; e < num_experts; ++e) {
    counts[e] = int((weight[e] / weight_sum) * double(total_rows));
    assigned += counts[e];
  }
  // Rounding leaves a remainder; give it to the busiest expert so total_rows is exact.
  counts[0] += int(total_rows - assigned);
  return counts;
}

// The scale element a Dtype stores: Dtype::ElementScale, or float when
// ScaleKind::kPlain (ElementScale is void there and never read).
template <class Dtype>
using ScaleStoreFor = cute::conditional_t<cute::is_void_v<typename Dtype::ElementScale>,
                                           float, typename Dtype::ElementScale>;

// One problem shape's padded device scale-surface extents (padding itself is
// xe_moe_scale_layout.hpp's). scale_k/scale_n are logical (pre-padding);
// scale_k_store/padded_scale_n are what the device surface's strides use.
struct ScaleSurfaceGeometry {
  int scale_k;
  int scale_n;
  int scale_k_store;
  int padded_scale_n;
};

template <class Dtype>
ScaleSurfaceGeometry scale_surface_geometry(int N, int K) {
  if constexpr (Dtype::scale_kind == ScaleKind::kTensor) {
    return {1, 1, cutlass::gemm::collective::kXeMoeTensorScaleK,
            cutlass::gemm::collective::kXeMoeTensorPaddedScaleN};
  } else {
    const int scale_k = (K + Dtype::group_k - 1) / Dtype::group_k;
    const int scale_n = (N + Dtype::group_n - 1) / Dtype::group_n;
    const int align = cutlass::gemm::collective::kXeMoeScaleAlign;
    const int padded_scale_n = ((scale_n + align - 1) / align) * align;
    return {scale_k, scale_n, scale_k, padded_scale_n};
  }
}

// Packs the logical (unpadded) host scale grids into the padded MN-major
// device surface the collective's scale load reads (xe_moe_scale_surface_offset),
// and uploads both halves. per_token_scale is [total_rows, scale_k]; experts_scale
// is [num_experts, scale_n, scale_k].
template <class Dtype>
void pack_moe_scales(std::vector<ScaleStoreFor<Dtype>> const &per_token_scale,
                      std::vector<ScaleStoreFor<Dtype>> const &experts_scale,
                      std::vector<int> const &counts_host, int num_experts,
                      ScaleSurfaceGeometry const &geom,
                      cutlass::DeviceAllocation<ScaleStoreFor<Dtype>> &scales_a,
                      cutlass::DeviceAllocation<ScaleStoreFor<Dtype>> &scales_b) {
  using Element = ScaleStoreFor<Dtype>;
  using cutlass::gemm::collective::xe_moe_scale_surface_offset;
  constexpr bool kIsTensor = (Dtype::scale_kind == ScaleKind::kTensor);
  const int align = cutlass::gemm::collective::kXeMoeScaleAlign;
  const auto round_up = [&](int v) { return ((v + align - 1) / align) * align; };

  std::vector<int64_t> input_row_base(num_experts), output_row_base(num_experts);
  int64_t input_rows = 0, output_rows = 0;
  for (int e = 0; e < num_experts; ++e) {
    input_row_base[e] = input_rows;
    output_row_base[e] = output_rows;
    input_rows += counts_host[e];
    output_rows += round_up(counts_host[e]);
  }

  std::vector<Element> host_a(output_rows * geom.scale_k_store);
  for (int e = 0; e < num_experts; ++e) {
    const int rows = counts_host[e];
    const int padded_rows = round_up(rows);
    const int64_t src_base = input_row_base[e] * geom.scale_k;
    const int64_t dst_base = output_row_base[e] * geom.scale_k_store;
    for (int row = 0; row < padded_rows; ++row) {
      for (int ks = 0; ks < geom.scale_k_store; ++ks) {
        const int src_k = kIsTensor ? 0 : ks;
        host_a[dst_base + xe_moe_scale_surface_offset(row, ks, padded_rows)] =
            row < rows ? per_token_scale[src_base + int64_t(row) * geom.scale_k + src_k]
                       : Element(0.f);
      }
    }
  }

  const int64_t sb_expert_stride = int64_t(geom.padded_scale_n) * geom.scale_k_store;
  std::vector<Element> host_b(num_experts * sb_expert_stride);
  for (int e = 0; e < num_experts; ++e) {
    const int64_t dst_base = int64_t(e) * sb_expert_stride;
    for (int col = 0; col < geom.padded_scale_n; ++col) {
      for (int ks = 0; ks < geom.scale_k_store; ++ks) {
        const int64_t dst = dst_base + xe_moe_scale_surface_offset(col, ks, geom.padded_scale_n);
        if (!kIsTensor && col >= geom.scale_n) {
          host_b[dst] = Element(0.f);
          continue;
        }
        const int64_t src = kIsTensor
            ? int64_t(e)
            : (int64_t(e) * geom.scale_n + col) * geom.scale_k + ks;
        host_b[dst] = experts_scale[src];
      }
    }
  }

  scales_a.reset(host_a.size());
  scales_b.reset(host_b.size());
  scales_a.copy_from_host(host_a.data());
  scales_b.copy_from_host(host_b.data());
}

// Random dequant scales: powers of two from 2^-12 to 2^-2, exact in every scale
// type. Keeps the FP32 reference's dequantized products exact, so a dot product
// that cancels to 0 there matches the kernel's exact integer accumulation (INT4 x INT8).
template <class Element>
void fill_random_scales(std::vector<Element> &values, uint64_t seed) {
  std::mt19937_64 generator(seed);
  std::uniform_int_distribution<int> exponent(-12, -2);
  for (auto &value : values) {
    value = Element(std::ldexp(1.0f, exponent(generator)));
  }
}

// One grouped-GEMM problem's device buffers, for one Dtype. Owns everything
// MoeGemmArguments points at; must outlive every launch built from it.
template <class Dtype>
struct MoeExampleInputs {
  using ElementA = typename Dtype::ElementA;
  using ElementB = typename Dtype::ElementB;
  using ElementD = typename Dtype::ElementD;
  using ElementScale = ScaleStoreFor<Dtype>;

  static constexpr bool kHasScale = Dtype::scale_kind != ScaleKind::kPlain;
  static constexpr bool kPrepackedB =
      cutlass::gemm::collective::kXeMoePrepackedB<ElementB>;

  cutlass::DeviceAllocation<ElementA> activations;          // [total_rows, K]
  cutlass::DeviceAllocation<ElementB> weights;               // [E, N, K]: verify's B, and the kernel's unless prepacked
  cutlass::DeviceAllocation<ElementB> weights_prepacked;     // the kernel's B, prepacked dtypes only
  cutlass::DeviceAllocation<ElementD> outputs;                // [total_rows, N]
  cutlass::DeviceAllocation<int32_t> rows_per_expert;
  cutlass::DeviceAllocation<int32_t> tile_counter;            // 2 int32, zeroed

  cutlass::DeviceAllocation<ElementScale> scales_a;           // packed device surface
  cutlass::DeviceAllocation<ElementScale> scales_b;           // packed device surface
  std::vector<ElementScale> per_token_scale_host;             // logical, unpadded
  std::vector<ElementScale> experts_scale_host;                // logical, unpadded

  std::vector<int> counts_host;
  int num_experts = 0, N = 0, K = 0;
  int sm_count = 0;

  MoeExampleInputs() = default;
  MoeExampleInputs(MoeExampleInputs const &) = delete;
  MoeExampleInputs &operator=(MoeExampleInputs const &) = delete;

  // Allocates and fills every buffer above, then returns the arguments one
  // launch needs. `counts` gives each expert's row count.
  MoeGemmArguments build(sycl::queue &queue, std::vector<int> const &counts,
                         int N_, int K_, uint64_t seed = 2023) {
    if (counts.empty()) {
      throw std::runtime_error("MoeExampleInputs::build: counts is empty");
    }
    if (N_ <= 0 || K_ <= 0) {
      throw std::runtime_error("MoeExampleInputs::build: N and K must be > 0");
    }
    counts_host = counts;
    num_experts = int(counts.size());
    N = N_;
    K = K_;
    sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);

    int64_t total_rows = 0;
    for (int count : counts_host) {
      if (count < 0) {
        throw std::runtime_error("MoeExampleInputs::build: row counts must be non-negative");
      }
      total_rows += count;
    }

    activations.reset(std::size_t(total_rows * K));
    outputs.reset(std::size_t(total_rows * N));
    if constexpr (std::is_integral_v<ElementA>) {
      cutlass::initialize_block(activations, seed + 1, ElementA(-128), ElementA(127));
    } else {
      cutlass::initialize_block(activations, seed + 1);
    }
    cutlass::initialize_block(outputs, seed + 2);  // overwritten by the kernel; seeded so a partial store shows up in verify

    const int64_t weight_elements = int64_t(num_experts) * N * K;
    weights.reset(std::size_t(weight_elements));
    // int4 x int8 draws the full integer ranges, -128 and -8 included; every
    // other dtype (e2m1 included) takes initialize_block's default range,
    // which is sub-byte-aware (max_for_test<Element>).
    if constexpr (std::is_integral_v<ElementA>) {
      cutlass::initialize_block(weights, seed + 3, ElementB(-8), ElementB(7));
    } else {
      cutlass::initialize_block(weights, seed + 3);
    }

    if constexpr (kPrepackedB) {
      const std::size_t prepacked_bytes =
          cutlass::gemm::collective::xe_moe_prepacked_b_bytes<ElementB>(num_experts, N, K);
      const std::size_t prepacked_elements =
          prepacked_bytes * 8u / cute::sizeof_bits_v<ElementB>;
      weights_prepacked.reset(prepacked_elements);
      // ElementA too: when B is the narrower operand (mxfp4 x mxfp8, int4 x
      // int8), xe_moe_prepack_b's second template argument is what triggers
      // its in-register dequant-place pass; defaulting it to ElementB would
      // silently skip that pass for exactly those two dtypes.
      cutlass::gemm::collective::xe_moe_prepack_b<ElementB, ElementA>(
          queue, weights_prepacked.get(), prepacked_bytes, weights.get(), num_experts, N, K)
          .wait_and_throw();
    }

    rows_per_expert.reset(num_experts);
    {
      std::vector<int32_t> counts32(counts_host.begin(), counts_host.end());
      rows_per_expert.copy_from_host(counts32.data());
    }

    tile_counter.reset(2);
    queue.memset(tile_counter.get(), 0, 2 * sizeof(int32_t)).wait();

    if constexpr (kHasScale) {
      const auto geom = scale_surface_geometry<Dtype>(N, K);
      constexpr bool kIsTensor = (Dtype::scale_kind == ScaleKind::kTensor);
      per_token_scale_host.resize(std::size_t(total_rows * geom.scale_k));
      experts_scale_host.resize(kIsTensor
                                     ? std::size_t(num_experts)
                                     : std::size_t(int64_t(num_experts) * geom.scale_n * geom.scale_k));
      fill_random_scales(per_token_scale_host, seed + 4);
      fill_random_scales(experts_scale_host, seed + 5);
      pack_moe_scales<Dtype>(per_token_scale_host, experts_scale_host, counts_host,
                             num_experts, geom, scales_a, scales_b);
    }

    MoeGemmArguments arguments;
    arguments.activations = activations.get();
    arguments.weights = kPrepackedB ? weights_prepacked.get() : weights.get();
    arguments.scales_a = kHasScale ? static_cast<const void *>(scales_a.get()) : nullptr;
    arguments.scales_b = kHasScale ? static_cast<const void *>(scales_b.get()) : nullptr;
    arguments.outputs = outputs.get();
    arguments.rows_per_expert = rows_per_expert.get();
    arguments.num_experts = num_experts;
    arguments.N = N;
    arguments.K = K;
    arguments.tile_counter = tile_counter.get();
    arguments.sm_count = sm_count;
    return arguments;
  }
};

} // namespace cutlass::moe::example
