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
    \brief Reference check for one finished MoE grouped-GEMM launch, one expert at a
           time: D_e = A_e * B_e on the GPU (GemmComplex, FP32 accumulate) compared
           against the kernel's own output rows with a relative tolerance.
           ScaleKind::kPlain reads the native operands in place; every scaled kind
           dequantizes the expert's A rows and B slab to FP32 on the device, into
           buffers sized for one expert -- a multi-GB FP32 copy of every expert's B at
           once hung the device, so nothing operand-sized is copied in one piece.

    B's reference TensorRef always uses ColumnMajor, because MoeExampleInputs::weights
    is [E, N, K] with K innermost -- the same bytes ColumnMajor::packed({k, n}) addresses.
*/
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <cute/container/array_subbyte.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include "cutlass/layout/matrix.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"

#include "54_xe35_moe_grouped_gemm_dtypes.hpp"
#include "54_xe35_moe_grouped_gemm_inputs.hpp"

namespace cutlass::moe::example {

using ElementAccumulator = float;

struct VerifyTolerance {
  float rtol;
  float atol;
};

// Sub-byte and fp8 operands accumulate more rounding error per term than bf16;
// widen the relative tolerance with K and with the narrower input.
inline VerifyTolerance tolerance_for(int K, int input_bits) {
  const float log2_k = std::log2(float(std::max(K, 1)));
  const bool subbyte = input_bits < 8;
  const float rtol = (subbyte ? 8e-3f : 4e-3f) * (1.0f + 0.1f * log2_k);
  const float atol = subbyte ? 1e-2f : 1e-4f;
  return {rtol, atol};
}

// For each expert with rows: D_e = A_e * B_e on the GPU, FP32 accumulate, B
// read ColumnMajor (K innermost), compared against the expert's rows of
// `output`. `operands_for(expert, row_base, rows)` returns the expert's device
// A ([rows, K]) and B ([N, K]) pointers. Prints one line per mismatching expert.
template <class ElementD, class OperandsFor>
bool device_reference_compare(ElementD const *output, std::vector<int> const &counts, int N,
                               int K, int input_bits, OperandsFor &&operands_for) {
  using Operands = std::invoke_result_t<OperandsFor &, int, int64_t, int>;
  using ElementA = std::remove_cv_t<std::remove_pointer_t<typename Operands::first_type>>;
  using ElementB = std::remove_cv_t<std::remove_pointer_t<typename Operands::second_type>>;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;

  const auto tol = tolerance_for(K, input_bits);
  const int max_rows = counts.empty() ? 0 : *std::max_element(counts.begin(), counts.end());
  cutlass::DeviceAllocation<ElementD> reference(std::size_t(max_rows) * N);
  cutlass::DeviceAllocation<ElementD> unused_c(std::size_t(max_rows) * N);
  compat::get_default_queue().memset(unused_c.get(), 0, unused_c.size() * sizeof(ElementD)).wait();

  bool passed = true;
  int64_t row_base = 0;
  for (int expert = 0; expert < int(counts.size()); ++expert) {
    const int rows = counts[expert];
    if (rows == 0) {
      continue;
    }
    const auto [expert_a, expert_b] = operands_for(expert, row_base, rows);
    cutlass::TensorRef<const ElementA, LayoutA> ref_A(expert_a, LayoutA::packed({rows, K}));
    cutlass::TensorRef<const ElementB, LayoutB> ref_B(expert_b, LayoutB::packed({K, N}));
    cutlass::TensorRef<ElementD, LayoutD> ref_C(unused_c.get(), LayoutD::packed({rows, N}));
    cutlass::TensorRef<ElementD, LayoutD> ref_D(reference.get(), LayoutD::packed({rows, N}));

    // alpha = 1, beta = 0: matches the kernel's own epilogue; only the
    // accumulation order can differ, which the tolerance above covers.
    cutlass::reference::device::GemmComplex(
        {rows, N, K}, ElementAccumulator(1.f), ref_A, cutlass::ComplexTransform::kNone,
        ref_B, cutlass::ComplexTransform::kNone, ElementAccumulator(0.f), ref_C, ref_D,
        ElementAccumulator(0.f), 1, int64_t(rows) * K, int64_t(K) * N, int64_t(rows) * N,
        int64_t(rows) * N);
    compat::wait();

    if (!cutlass::reference::device::BlockCompareRelativelyEqual(
            reference.get(), output + row_base * N, int64_t(rows) * N, ElementD(tol.rtol),
            ElementD(tol.atol))) {
      passed = false;
      std::cerr << "  mismatch expert=" << expert << " (M=" << rows << ", N=" << N
                << ", K=" << K << ", rtol=" << tol.rtol << ", atol=" << tol.atol << ")\n";
    }
    row_base += rows;
  }
  return passed;
}

namespace detail {

// out[i] = float(source[first + i]) * float(scales[scale_index(i)]) for i < count, on the
// device. A sub-byte source is addressed from the byte holding element `first`.
template <class Element, class Scale, class ScaleIndex>
void dequantize_on_device(sycl::queue &queue, Element const *source, int64_t first, int64_t count,
                          Scale const *scales, ScaleIndex scale_index, float *out) {
  constexpr int kBits = cute::sizeof_bits_v<Element>;
  if ((first * kBits) % 8 != 0) {
    throw std::runtime_error("verify: a sub-byte expert slab must start on a byte");
  }
  auto const *bytes = reinterpret_cast<uint8_t const *>(source) + first * kBits / 8;
  queue.parallel_for(sycl::range<1>(std::size_t(count)), [=](sycl::id<1> id) {
    const int64_t i = int64_t(id[0]);
    float value;
    if constexpr (kBits < 8) {
      cute::subbyte_iterator<const Element> it(bytes);
      value = float(Element(it[i]));
    } else {
      value = float(reinterpret_cast<Element const *>(bytes)[i]);
    }
    out[i] = value * float(scales[scale_index(i)]);
  });
}

} // namespace detail

// One expert's A rows and B slab dequantized to FP32 on the device, applying
// `per_token_scale_host` (one row per token, scale_k scales each) to A and
// `experts_scale_host` (one row per expert, scale_n * scale_k scales each) to B.
// Only the expert's scale rows are copied to the device; every buffer holds one
// expert and is reused for the next.
template <class Dtype>
class DequantizedExpertOperands {
 public:
  DequantizedExpertOperands(MoeExampleInputs<Dtype> const &inputs, int max_rows)
      : inputs_(inputs), scale_k_(kIsTensor ? 1 : (inputs.K + Dtype::group_k - 1) / Dtype::group_k),
        scale_n_(kIsTensor ? 1 : (inputs.N + Dtype::group_n - 1) / Dtype::group_n),
        a_(std::size_t(max_rows) * inputs.K), b_(std::size_t(inputs.N) * inputs.K),
        a_scales_(std::size_t(max_rows) * scale_k_), b_scales_(std::size_t(scale_n_) * scale_k_) {}

  std::pair<float const *, float const *> operator()(int expert, int64_t row_base, int rows) {
    const int K = inputs_.K, scale_k = scale_k_;
    sycl::queue queue = compat::get_default_queue();
    queue.memcpy(a_scales_.get(), inputs_.per_token_scale_host.data() + row_base * scale_k,
                 std::size_t(rows) * scale_k * sizeof(Scale));
    const int64_t b_scale_first = kIsTensor ? expert : int64_t(expert) * scale_n_ * scale_k;
    queue.memcpy(b_scales_.get(), inputs_.experts_scale_host.data() + b_scale_first,
                 b_scales_.size() * sizeof(Scale));
    queue.wait();

    detail::dequantize_on_device(
        queue, inputs_.activations.get(), row_base * K, int64_t(rows) * K, a_scales_.get(),
        [=](int64_t i) { return kIsTensor ? i / K : (i / K) * scale_k + (i % K) / Dtype::group_k; },
        a_.get());
    detail::dequantize_on_device(
        queue, inputs_.weights.get(), int64_t(expert) * inputs_.N * K, int64_t(inputs_.N) * K,
        b_scales_.get(),
        [=](int64_t i) {
          return kIsTensor ? int64_t(0) : ((i / K) / Dtype::group_n) * scale_k + (i % K) / Dtype::group_k;
        },
        b_.get());
    queue.wait_and_throw();
    return {a_.get(), b_.get()};
  }

 private:
  using Scale = ScaleStoreFor<Dtype>;
  static constexpr bool kIsTensor = (Dtype::scale_kind == ScaleKind::kTensor);
  MoeExampleInputs<Dtype> const &inputs_;
  int scale_k_, scale_n_;
  cutlass::DeviceAllocation<float> a_, b_;
  cutlass::DeviceAllocation<Scale> a_scales_, b_scales_;
};

// Verifies one MoeExampleInputs<Dtype>::build() launch's output in place.
// Prints PASSED/FAILED and returns the result; `inputs` must be the same
// object the launch ran against (it owns activations/weights/output
// and the unpadded host scale grids the scaled path dequantizes from).
template <class Dtype>
bool verify_moe_output(MoeExampleInputs<Dtype> const &inputs) {
  using ElementA = typename Dtype::ElementA;
  using ElementB = typename Dtype::ElementB;
  using ElementD = typename Dtype::ElementD;

  const int N = inputs.N, K = inputs.K;
  bool passed;
  if constexpr (Dtype::scale_kind == ScaleKind::kPlain) {
    ElementA const *activations = inputs.activations.get();
    ElementB const *weights = inputs.weights.get();
    passed = device_reference_compare(
        inputs.outputs.get(), inputs.counts_host, N, K, cute::sizeof_bits_v<ElementA>,
        [&](int expert, int64_t row_base, int) {
          return std::pair{activations + row_base * K, weights + int64_t(expert) * N * K};
        });
  } else {
    // The dequantized value (quant * scale) is not representable back in
    // ElementA/ElementB, and the device's block-scaled DPAS applies the scale
    // in FP32 too -- so the reference stays FP32 while the tolerance is still
    // the quantized operands' (the narrower one of A and B sets it).
    constexpr int kBitsA = cute::sizeof_bits_v<ElementA>;
    constexpr int kBitsB = cute::sizeof_bits_v<ElementB>;
    constexpr int input_bits = kBitsA < kBitsB ? kBitsA : kBitsB;
    auto const &counts = inputs.counts_host;
    const int max_rows = counts.empty() ? 0 : *std::max_element(counts.begin(), counts.end());
    passed = device_reference_compare(inputs.outputs.get(), counts, N, K, input_bits,
                                      DequantizedExpertOperands<Dtype>(inputs, max_rows));
  }
  std::cerr << "\n=== Verification Summary ===\n  Result: " << (passed ? "PASSED" : "FAILED")
            << "\n============================\n";
  return passed;
}

} // namespace cutlass::moe::example
