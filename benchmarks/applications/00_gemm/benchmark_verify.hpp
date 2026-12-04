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

#pragma once

#include "cutlass/util/device_memory.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/gemm_packed.hpp"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "cutlass/util/reference/host/gemm_complex_mkl.h"
#include "cutlass/relatively_equal.h"
#include "cute/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sstream>
#include <type_traits>
#include <vector>

using namespace cute;

namespace cutlass::benchmark {

// Verification mode enum
enum class VerifyMode {
  None = 0,           // No verification (skip both device and host)
  Device = 1,         // Device verification - uses reference::device::GemmComplex
  Host = 2            // Host verification - uses reference::host::GemmComplexMkl
};

/// A relative term and an absolute floor, the pair every comparison against the reference is
/// held to. Same shape as MoE's VerificationHelper::Tolerance, so the two read alike.
struct Tolerance {
  float rtol;
  float atol;
};

/// A tolerance a comparison over a K-deep reduction, with `input_bits`-wide operands, can
/// actually meet: wider for sub-byte operands and for longer reductions, where rounding
/// accumulates. `ElementAccumulator`'s own epsilon sets the floor a reduction of any length
/// can be held to.
template <class ElementAccumulator>
Tolerance tolerance_for(int k, int input_bits) {
  float const log2_k = std::log2(static_cast<float>(std::max(k, 1)));

  bool const subbyte_input = input_bits < 8;
  float const base = subbyte_input ? 8e-3f : 4e-3f;
  float const atol = subbyte_input ? 1e-2f : 1e-4f;
  float const operand_rtol = base * (1.0f + 0.1f * log2_k);

  float const unit_roundoff =
      0.5f * static_cast<float>(std::numeric_limits<ElementAccumulator>::epsilon());
  float const accumulator_rtol = unit_roundoff * log2_k;

  return {std::max({1e-2f, operand_rtol, accumulator_rtol}), atol};
}

/// The type the reference GEMM sums its products in: at least fp32. A narrower float accumulator
/// (bf16, fp16) summed one product at a time stagnates once half an ulp of the running sum exceeds
/// a product (bf16 at 256 for unit products: 256 + 1 rounds back to 256), so the reference itself
/// would be wrong by K / 256. The kernel's narrower accumulator is accounted for by the tolerance
/// (tolerance_for<ElementAccumulator>), not by summing the reference in it.
template <class ElementAccumulator>
using ReferenceAccumulator = std::conditional_t<
    !std::is_integral_v<ElementAccumulator> && (cute::sizeof_bits_v<ElementAccumulator> < 32),
    float, ElementAccumulator>;

/// How many mismatching elements a failed verification prints before it just counts them.
static constexpr std::size_t kMaxMismatchesPrinted = 32;

///////////////////////////////////////////////////////////////////////////////////////////////////
/// verify_device — runs reference GEMM on device and compares.
///
/// `apply_fusion` folds in whatever a fused epilogue computes beyond alpha * A*B + beta * C
/// (a bias, an activation, ...) — GemmComplex only ever computes the unfused expression, so
/// without it a fused configuration would be compared against the wrong answer. A no-op
/// callable is correct and cheap for an unfused configuration.
///////////////////////////////////////////////////////////////////////////////////////////////////
template <class ProblemShapeType, class ElementCompute,
          class ElementC, class ElementOutput, class ElementAccumulator, class ElementMMAVerify,
          class LayoutA, class LayoutB, class LayoutC, class LayoutD, class ApplyFusionFn>
bool verify_device(
    const ProblemShapeType& problem_size,
    ElementCompute alpha, ElementCompute beta,
    DeviceAllocation<ElementMMAVerify>& block_A_dq,
    DeviceAllocation<ElementMMAVerify>& block_B_dq,
    DeviceAllocation<typename std::remove_const<ElementC>::type>& block_C,
    DeviceAllocation<typename std::remove_const<ElementOutput>::type>& block_D,
    DeviceAllocation<typename std::remove_const<ElementOutput>::type>& block_ref_D,
    ApplyFusionFn&& apply_fusion,
    Tolerance tol,
    std::ostream& label) {

  auto& M = cute::get<0>(problem_size);
  auto& N = cute::get<1>(problem_size);
  auto& K = cute::get<2>(problem_size);
  auto& L = cute::get<3>(problem_size);

  TensorRef ref_C(block_C.get(), LayoutC::packed({M, N}));
  TensorRef ref_D(block_ref_D.get(), LayoutD::packed({M, N}));

  TensorRef ref_A(block_A_dq.get(), LayoutA::packed({M, K}));
  TensorRef ref_B(block_B_dq.get(), LayoutB::packed({K, N}));

  // The tiled kernel covers the float-operand / float-accumulator / plain-layout case every
  // blocked-scaled row is in; anything else keeps the generic GemmComplex.
  constexpr bool use_tiled_ref =
      std::is_same_v<ElementMMAVerify, float> && std::is_same_v<ElementAccumulator, float> &&
      reference::device::is_row_or_column_major_v<LayoutA> && reference::device::is_row_or_column_major_v<LayoutB> &&
      reference::device::is_row_or_column_major_v<LayoutC> && reference::device::is_row_or_column_major_v<LayoutD>;
  if constexpr (use_tiled_ref) {
    reference::device::gemm_packed<LayoutA, LayoutB, LayoutC, LayoutD>(
        M, N, K, L, static_cast<float>(alpha), static_cast<float>(beta),
        block_A_dq.get(), block_B_dq.get(), block_C.get(), block_ref_D.get());
  } else {
  reference::device::GemmComplex(
          {M, N, K},
          alpha,
          ref_A,
          ComplexTransform::kNone,
          ref_B,
          ComplexTransform::kNone,
          beta,
          ref_C,
          ref_D,
          ReferenceAccumulator<ElementAccumulator>(0),
          L,     // batch_count
          M * K, // batch_stride_A
          N * K, // batch_stride_B
          M * N, // batch_stride_C
          M * N  // batch_stride_D
  );
  }

#if defined(CUTLASS_ENABLE_SYCL)
  compat::wait();
#else
  cudaDeviceSynchronize();
#endif

  compat::wait();

  // GemmComplex computes the unfused expression, so fold in whatever the epilogue adds on
  // top. A host round trip, cheap next to the reference GEMM and the kernel it is checking.
  {
    std::vector<ElementOutput> host_ref_D(block_ref_D.size());
    cutlass::device_memory::copy_to_host(host_ref_D.data(), block_ref_D.get(), host_ref_D.size());
    compat::wait();
    apply_fusion(host_ref_D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(L));
    cutlass::device_memory::copy_to_device(block_ref_D.get(), host_ref_D.data(), host_ref_D.size());
    compat::wait();
  }

  // Check if output from CUTLASS kernel and reference kernel are equal or not, to a tolerance
  // this configuration's operands and accumulator can actually meet over a reduction this long.
  ElementOutput const epsilon(tol.rtol);
  ElementOutput const non_zero_floor(tol.atol);
  bool passed = cutlass::reference::device::BlockCompareRelativelyEqual(
    block_ref_D.get(), block_D.get(), block_D.size(), epsilon, non_zero_floor);

  if (!passed) {
    std::vector<ElementOutput> block_ref_D_host(block_ref_D.size());
    std::vector<ElementOutput> block_D_host(block_D.size());
    cutlass::device_memory::copy_bytes(block_ref_D_host.data(), block_ref_D.get(), block_ref_D_host.size() * sizeof(ElementOutput));
    cutlass::device_memory::copy_bytes(block_D_host.data(), block_D.get(), block_D_host.size() * sizeof(ElementOutput));
    // Only the mismatches, and only the first few of them: a 4096-cubed shape has 16.7M
    // elements, and printing every one of them buries the rest of the benchmark output.
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < block_D_host.size(); ++i) {
      if (cutlass::relatively_equal(block_ref_D_host[i], block_D_host[i], epsilon, non_zero_floor)) {
        continue;
      }
      if (mismatches < kMaxMismatchesPrinted) {
        printf("i: %zu , ref: %f, comp: %f\n", i, float(block_ref_D_host[i]), float(block_D_host[i]));
      }
      ++mismatches;
    }
    printf("%zu of %zu elements mismatched", mismatches, block_D_host.size());
    if (mismatches > kMaxMismatchesPrinted) {
      printf(" (first %zu shown)", kMaxMismatchesPrinted);
    }
    printf("\n");
  }

  label << "verify_status=" << (passed ? "passed" : "failed")
        << "_with_device_ref_impl_gemm_complex rtol=" << tol.rtol << " atol=" << tol.atol << " ";
  return passed;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
/// verify_host — runs reference GEMM on host and compares.
///////////////////////////////////////////////////////////////////////////////////////////////////
template <class ProblemShapeType, class ElementCompute,
          class ElementC, class ElementOutput, class ElementAccumulator, class ElementMMAVerify,
          class LayoutA, class LayoutB, class LayoutC, class LayoutD, class ApplyFusionFn>
bool verify_host(
    const ProblemShapeType& problem_size,
    ElementCompute alpha, ElementCompute beta,
    DeviceAllocation<ElementMMAVerify>& block_A_dq,
    DeviceAllocation<ElementMMAVerify>& block_B_dq,
    DeviceAllocation<ElementC>& block_C,
    DeviceAllocation<ElementOutput>& block_D,
    ApplyFusionFn&& apply_fusion,
    Tolerance tol,
    std::ostream& label) {

  auto& M = cute::get<0>(problem_size);
  auto& N = cute::get<1>(problem_size);
  auto& K = cute::get<2>(problem_size);
  auto& L = cute::get<3>(problem_size);

  std::vector<ElementMMAVerify> host_A(block_A_dq.size());
  std::vector<ElementMMAVerify> host_B(block_B_dq.size());
  std::vector<ElementC> host_C(block_C.size());
  std::vector<ElementOutput> host_D(block_D.size());

  cutlass::device_memory::copy_to_host(host_A.data(), block_A_dq.get(), block_A_dq.size());
  cutlass::device_memory::copy_to_host(host_B.data(), block_B_dq.get(), block_B_dq.size());
  cutlass::device_memory::copy_to_host(host_C.data(), block_C.get(), block_C.size());
  cutlass::device_memory::copy_to_host(host_D.data(), block_D.get(), block_D.size());
  compat::wait();

  std::vector<ElementOutput> host_ref_D(block_D.size());

  TensorRef ref_A(host_A.data(), LayoutA::packed({M, K}));
  TensorRef ref_B(host_B.data(), LayoutB::packed({K, N}));
  TensorRef ref_C(host_C.data(), LayoutC::packed({M, N}));
  TensorRef ref_D(host_ref_D.data(), LayoutD::packed({M, N}));

  bool used_mkl = reference::host::GemmComplexMkl(
          {M, N, K},
          alpha,
          ref_A,
          ComplexTransform::kNone,
          ref_B,
          ComplexTransform::kNone,
          beta,
          ref_C,
          ref_D,
          ReferenceAccumulator<ElementAccumulator>(0),
          L,     // batch_count
          M * K, // batch_stride_A
          N * K, // batch_stride_B
          M * N, // batch_stride_C
          M * N  // batch_stride_D
  );

  // Neither reference above knows about the epilogue's fusion; add it here.
  apply_fusion(host_ref_D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(L));

  bool passed = true;
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < host_D.size(); ++i) {
    // Compared in float, as MoE's host_reference_compare does, rather than in ElementOutput:
    // for a narrow output the threshold itself would otherwise be evaluated in that narrow
    // type, so the comparison would round the very quantity it is deciding on.
    float const ref = static_cast<float>(host_ref_D[i]);
    float const got = static_cast<float>(host_D[i]);
    if (cutlass::relatively_equal(ref, got, tol.rtol, tol.atol)) {
      continue;
    }
    passed = false;
    if (mismatches < kMaxMismatchesPrinted) {
      printf("i: %zu , ref: %f, comp: %f, abs_error: %f (rtol=%g, atol=%g)\n",
             i, ref, got, std::abs(got - ref), tol.rtol, tol.atol);
    }
    ++mismatches;
  }
  if (!passed) {
    printf("%zu of %zu elements mismatched", mismatches, host_D.size());
    if (mismatches > kMaxMismatchesPrinted) {
      printf(" (first %zu shown)", kMaxMismatchesPrinted);
    }
    printf("\n");
  }

  label << "verify_status=" << (passed ? "passed" : "failed")
        << "_with_host_ref_impl_" << (used_mkl ? "mkl" : "gemm_complex")
        << " rtol=" << tol.rtol << " atol=" << tol.atol << " ";
  return passed;
}

///////////////////////////////////////////////////////////////////////////////////////////////////
/// run_verify — verifies the GEMM result according to mode.
/// Returns true if verification passed or was skipped.
///////////////////////////////////////////////////////////////////////////////////////////////////
template <class ProblemShapeType, class ElementCompute,
          class ElementC, class ElementOutput, class ElementAccumulator, class ElementMMAVerify,
          class LayoutA, class LayoutB, class LayoutC, class LayoutD, class ApplyFusionFn>
bool run_verify(
    VerifyMode mode,
    const ProblemShapeType& problem_size,
    ElementCompute alpha, ElementCompute beta,
    DeviceAllocation<ElementMMAVerify>& block_A_dq,
    DeviceAllocation<ElementMMAVerify>& block_B_dq,
    DeviceAllocation<ElementC>& block_C,
    DeviceAllocation<ElementOutput>& block_D,
    DeviceAllocation<ElementOutput>& block_ref_D,
    ApplyFusionFn&& apply_fusion,
    Tolerance tol,
    std::ostream& label) {

  if (mode == VerifyMode::None) return true;

  if (mode == VerifyMode::Host) {
    return verify_host<ProblemShapeType, ElementCompute, ElementC, ElementOutput,
                       ElementAccumulator, ElementMMAVerify, LayoutA, LayoutB, LayoutC, LayoutD>(
        problem_size, alpha, beta, block_A_dq, block_B_dq, block_C, block_D,
        apply_fusion, tol, label);
  } else {
    return verify_device<ProblemShapeType, ElementCompute, ElementC, ElementOutput,
                         ElementAccumulator, ElementMMAVerify, LayoutA, LayoutB, LayoutC, LayoutD>(
        problem_size, alpha, beta, block_A_dq, block_B_dq, block_C, block_D, block_ref_D,
        apply_fusion, tol, label);
  }
}

} // namespace cutlass::benchmark
