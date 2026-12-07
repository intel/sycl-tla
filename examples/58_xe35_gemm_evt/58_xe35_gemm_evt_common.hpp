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
    \brief Shared driver for the 58_xe35_gemm_evt examples.

    Every example in this directory runs the same GEMM (BF16 A/B, FP32 accumulate, FP32 C/D,
    all row-major) and differs only in the epilogue. Each epilogue is written out as an explicit
    Epilogue Visitor Tree (EVT) built from the Xe EVT nodes and handed to the Xe epilogue
    CollectiveBuilder. The kernel output is checked against a host reference of the epilogue
    applied to a device reference GEMM.
*/
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/xe_epilogue.hpp"
#include "cutlass/epilogue/fusion/xe_callbacks.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/reference/device/gemm_complex.h"

#include <cute/tensor.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "sycl_common.hpp"
#include "helper.h"

namespace xe_evt_example {

using namespace cute;

using ElementA           = cutlass::bfloat16_t;
using ElementB           = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ElementCompute     = float;
using ElementC           = float;
using ElementD           = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::RowMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementA>::value;
constexpr int AlignmentCD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;

using TileShape = Shape<_256, _256, _32>;

// Stride of an M x N x L row-major auxiliary tensor (same as D).
using StrideAux = cutlass::gemm::TagToStrideC_t<LayoutD>;

/////////////////////////////////////////////////////////////////////////////////////////////////
// EVT leaves and the LinearCombination sub-tree that every example builds on.
/////////////////////////////////////////////////////////////////////////////////////////////////

using Accum   = cutlass::epilogue::fusion::XeAccFetch;                // acc = A * B
using SourceC = cutlass::epilogue::fusion::XeSrcFetch<ElementC>;      // C
using Scalar  = cutlass::epilogue::fusion::XeScalarBroadcast<         // alpha / beta
    ElementCompute, Stride<_0, _0, int64_t>>;

// alpha * acc
using AlphaAcc = cutlass::epilogue::fusion::XeEVT<
    cutlass::epilogue::fusion::XeCompute<cutlass::multiplies, ElementCompute, ElementCompute, RoundStyle>,
    Scalar,
    Accum>;

// beta * C + (alpha * acc)
template <class ElementOutput>
using LinComb = cutlass::epilogue::fusion::XeEVT<
    cutlass::epilogue::fusion::XeCompute<cutlass::homogeneous_multiply_add, ElementOutput, ElementCompute, RoundStyle>,
    Scalar,
    SourceC,
    AlphaAcc>;

inline Scalar::Arguments scalar_args(ElementCompute value) {
  return {{value}, {nullptr}, {}};
}

// Arguments follow the tree: children in order, then the node itself.
template <class ElementOutput>
typename LinComb<ElementOutput>::Arguments lincomb_args(ElementCompute alpha, ElementCompute beta) {
  return {
    scalar_args(beta),     // beta
    {},                    // C
    {                      // alpha * acc
      scalar_args(alpha),  //   alpha
      {},                  //   acc
      {}                   //   multiplies
    },
    {}                     // multiply_add
  };
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// GEMM kernel with a given EVT as its epilogue.
/////////////////////////////////////////////////////////////////////////////////////////////////

template <class EVT, class TileShape_ = TileShape>
struct GemmWithEvt {
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp,
      TileShape_, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementCompute,
      ElementC, LayoutC, AlignmentCD,
      ElementD, LayoutD, AlignmentCD,
      cutlass::epilogue::collective::EpilogueScheduleAuto,
      EVT
    >::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::IntelXe, cutlass::arch::OpClassTensorOp,
      ElementA, LayoutA, AlignmentAB,
      ElementB, LayoutB, AlignmentAB,
      ElementAccumulator,
      TileShape_, Shape<_1, _1, _1>,
      cutlass::gemm::collective::StageCountAuto,
      cutlass::gemm::collective::KernelScheduleAuto
    >::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// Command line options
/////////////////////////////////////////////////////////////////////////////////////////////////

struct Options {
  bool help = false;
  int m = 1024, n = 512, k = 256, l = 2;
  int iterations = 20, verify = 1;
  float alpha = 1.f, beta = 0.5f;

  void parse(int argc, char const** argv) {
    parse(argc, argv, [](cutlass::CommandLine&) {});
  }

  // `extra(cmd)` reads example-specific arguments; CommandLine rejects arguments nobody read.
  template <class Extra>
  void parse(int argc, char const** argv, Extra&& extra) {
    cutlass::CommandLine cmd(argc, argv);
    help = cmd.check_cmd_line_flag("help");
    cmd.get_cmd_line_argument("m", m, m);
    cmd.get_cmd_line_argument("n", n, n);
    cmd.get_cmd_line_argument("k", k, k);
    cmd.get_cmd_line_argument("l", l, l);
    cmd.get_cmd_line_argument("alpha", alpha, alpha);
    cmd.get_cmd_line_argument("beta", beta, beta);
    cmd.get_cmd_line_argument("iterations", iterations, iterations);
    cmd.get_cmd_line_argument("verify", verify, verify);
    extra(cmd);
  }

  std::ostream& print_usage(std::ostream& out, char const* name, char const* extra = "") const {
    return out << name << "\n\n"
      << "Data types (compile time, see 58_xe35_gemm_evt_common.hpp): A/B bf16, accumulator f32, C/D f32\n\n"
      << "Options:\n\n"
      << "  --help                      Display this usage statement\n"
      << "  --m=<int>                   M extent of the GEMM\n"
      << "  --n=<int>                   N extent of the GEMM\n"
      << "  --k=<int>                   K extent of the GEMM\n"
      << "  --l=<int>                   L extent (batch count) of the GEMM\n"
      << "  --alpha=<f32>               Epilogue scalar alpha\n"
      << "  --beta=<f32>                Epilogue scalar beta\n"
      << extra
      << "  --iterations=<int>          Benchmark iterations (0 to skip)\n"
      << "  --verify=<int>              Verify against the host reference (0 to skip)\n";
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// Host helpers
/////////////////////////////////////////////////////////////////////////////////////////////////

template <class T>
std::vector<T> to_host(cutlass::DeviceAllocation<T> const& block) {
  std::vector<T> host(block.size());
  block.copy_to_host(host.data());
  return host;
}

inline bool check(char const* name, std::vector<float> const& ref, std::vector<float> const& out,
                  float atol = 1e-3f, float rtol = 1e-3f) {
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!is_close(out[i], ref[i], atol, rtol)) {
      std::cerr << name << " mismatch at " << i << ": expected " << ref[i] << ", got " << out[i] << std::endl;
      return false;
    }
  }
  return true;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Operands A, B, C, D of one batched GEMM problem
/////////////////////////////////////////////////////////////////////////////////////////////////

template <class Gemm>
struct GemmProblem {
  using GemmKernel = typename Gemm::GemmKernel;
  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;

  int M, N, K, L;
  StrideA stride_A;
  StrideB stride_B;
  StrideC stride_C;
  StrideD stride_D;
  cutlass::DeviceAllocation<ElementA> block_A;
  cutlass::DeviceAllocation<ElementB> block_B;
  cutlass::DeviceAllocation<ElementC> block_C;
  cutlass::DeviceAllocation<ElementD> block_D;

  explicit GemmProblem(Options const& options)
      : M(options.m), N(options.n), K(options.k), L(options.l) {
    stride_A = cutlass::make_cute_packed_stride(StrideA{}, make_shape(M, K, L));
    stride_B = cutlass::make_cute_packed_stride(StrideB{}, make_shape(N, K, L));
    stride_C = cutlass::make_cute_packed_stride(StrideC{}, make_shape(M, N, L));
    stride_D = cutlass::make_cute_packed_stride(StrideD{}, make_shape(M, N, L));
    block_A.reset(size_t(M) * K * L);
    block_B.reset(size_t(K) * N * L);
    block_C.reset(size_t(M) * N * L);
    block_D.reset(size_t(M) * N * L);
    // Signed inputs, so the epilogue sees both positive and negative accumulators.
    initialize_block(block_A, 2023, ElementA(-4), ElementA(4));
    initialize_block(block_B, 2022, ElementB(-4), ElementB(4));
    initialize_block(block_C, 2021);
  }

  size_t index(int m, int n, int l) const { return (size_t(l) * M + m) * N + n; }

  // Calls fn(m, n, l, index) for every element of D.
  template <class Fn>
  void for_each(Fn&& fn) const {
    for (int l = 0; l < L; ++l)
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n)
          fn(m, n, l, index(m, n, l));
  }

  template <class ThreadArgs>
  typename GemmKernel::Arguments arguments(ThreadArgs const& thread) const {
    return arguments(thread, block_C.get());
  }

  template <class ThreadArgs>
  typename GemmKernel::Arguments arguments(ThreadArgs const& thread, ElementC const* ptr_C) const {
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
    return {
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, L},
      {block_A.get(), stride_A, block_B.get(), stride_B},
      {thread, ptr_C, stride_C, block_D.get(), stride_D},
      hw_info
    };
  }

  // acc = A * B on the device reference GEMM, returned on the host.
  std::vector<float> reference_accumulator() const {
    cutlass::DeviceAllocation<float> acc(size_t(M) * N * L);
    cutlass::TensorRef ref_A(block_A.get(), LayoutA::packed({M, K}));
    cutlass::TensorRef ref_B(block_B.get(), LayoutB::packed({K, N}));
    cutlass::TensorRef ref_acc(acc.get(), LayoutD::packed({M, N}));
    cutlass::reference::device::GemmComplex(
        {M, N, K}, 1.f,
        ref_A, cutlass::ComplexTransform::kNone,
        ref_B, cutlass::ComplexTransform::kNone,
        0.f, ref_acc, ref_acc, ElementAccumulator(0),
        L, size_t(M) * K, size_t(K) * N, size_t(M) * N, size_t(M) * N);
    compat::wait();
    return to_host(acc);
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// Special-value inputs for max reductions
/////////////////////////////////////////////////////////////////////////////////////////////////

// Value at position `pos` (of `len`) along reduced line `line`; the pattern cycles over lines.
inline float special_value(size_t line, int pos, int len) {
  float const inf = std::numeric_limits<float>::infinity();
  float const nan = std::numeric_limits<float>::quiet_NaN();
  float const denorm = std::numeric_limits<float>::denorm_min();
  float const r = float((line * 131 + size_t(pos) * 31) % 997 + 1) / 998.f;  // (0, 1)
  switch (line % 10) {
    case 0: return -0.f;                                         // -0 must beat the -inf identity
    case 1: return (pos & 1) ? 0.f : -0.f;
    case 2: return -1.f - 100.f * r;                             // all negative
    case 3: return -denorm * float(1 + pos % 1000);              // all negative denormals
    case 4: return pos % 7 == 3 ? denorm * float(1 + pos % 50) : -r;
    case 5: return pos == len / 2 ? inf : 2.f * r - 1.f;
    case 6: return -inf;
    case 7: return pos % 5 ? 2.f * r - 1.f : std::copysign(nan, (pos % 10) ? -1.f : 1.f);
    case 8: return std::copysign(nan, (pos & 1) ? -1.f : 1.f);  // all NaN
    default: return 2.f * r - 1.f;
  }
}

// A = 0, alpha = -1, beta = 1 makes D = C + (-0), i.e. C bit for bit, so `value(m, n, l)` sets D.
template <class Gemm, class ValueFn>
void set_special_inputs(GemmProblem<Gemm>& problem, Options& options, ValueFn&& value) {
  options.alpha = -1.f;
  options.beta = 1.f;
  std::vector<ElementA> zeros(problem.block_A.size(), ElementA(0));
  problem.block_A.copy_from_host(zeros.data());
  std::vector<ElementC> c(problem.block_C.size());
  problem.for_each([&](int m, int n, int l, size_t i) { c[i] = value(m, n, l); });
  problem.block_C.copy_from_host(c.data());
}

inline uint32_t float_bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

// Max reduction must match, bit for bit, the max over non-NaN D with -inf identity and +0 > -0.
// Lines holding both +0 and -0 may return either zero.
template <class Gemm, class LineFn>
bool check_special_max(GemmProblem<Gemm> const& problem, std::vector<float> const& out, LineFn&& line) {
  auto c = to_host(problem.block_C);
  auto d = to_host(problem.block_D);
  std::vector<float> ref(out.size(), -std::numeric_limits<float>::infinity());
  std::vector<int> zero_signs(out.size(), 0);  // bit 0: +0 seen, bit 1: -0 seen
  size_t flushed = 0, bad_d = 0;
  problem.for_each([&](int m, int n, int l, size_t i) {
    if (float_bits(d[i]) != float_bits(c[i]) && !(std::isnan(d[i]) && std::isnan(c[i]))) {
      if (std::fpclassify(c[i]) == FP_SUBNORMAL && d[i] == 0.f) {
        ++flushed;
      } else if (bad_d++ == 0) {
        std::cerr << "D mismatch at " << i << ": expected " << c[i] << ", got " << d[i] << std::endl;
      }
    }
    size_t o = line(m, n, l);
    float v = d[i];
    if (v == 0.f) {
      zero_signs[o] |= std::signbit(v) ? 2 : 1;
    }
    if (v > ref[o] || (v == 0.f && ref[o] == 0.f && !std::signbit(v))) {
      ref[o] = v;
    }
  });
  if (flushed) {
    std::cout << "Note: " << flushed << " denormal D values flushed to zero" << std::endl;
  }
  size_t bad_out = 0;
  for (size_t o = 0; o < out.size(); ++o) {
    bool either_zero = zero_signs[o] == 3 && ref[o] == 0.f && out[o] == 0.f;
    if (float_bits(out[o]) != float_bits(ref[o]) && !either_zero && bad_out++ < 10) {
      std::cerr << "max mismatch at " << o << ": expected " << ref[o] << " (0x" << std::hex
                << float_bits(ref[o]) << "), got " << out[o] << " (0x" << float_bits(out[o])
                << ")" << std::dec << std::endl;
    }
  }
  if (bad_out) {
    std::cerr << bad_out << " of " << out.size() << " max outputs mismatch" << std::endl;
  }
  return bad_d == 0 && bad_out == 0;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Run, verify and time a GEMM
/////////////////////////////////////////////////////////////////////////////////////////////////

template <class Gemm, class VerifyFn>
int run(typename Gemm::Arguments const& arguments, Options const& options, VerifyFn&& verify) {
  Gemm gemm;
  cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(arguments));

  CUTLASS_CHECK(gemm.can_implement(arguments));
  CUTLASS_CHECK(gemm.initialize(arguments, workspace.get()));
  CUTLASS_CHECK(gemm.run());
  compat::wait();

  if (options.verify) {
    bool passed = verify();
    std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
    if (!passed) {
      return EXIT_FAILURE;
    }
  }

  if (options.iterations > 0) {
    GPU_Clock timer;
    timer.start();
    for (int i = 0; i < options.iterations; ++i) {
      gemm.run();
    }
    compat::wait();
    double seconds = timer.seconds() / options.iterations;
    double tflop = 2.0 * options.m * options.n * options.k * options.l * 1e-12;
    std::cout << "Problem Size: " << options.m << 'x' << options.n << 'x' << options.k << 'x' << options.l << std::endl;
    printf("Cutlass GEMM Performance:     [%4.3f]TFlop/s  (%6.4f)ms\n", tflop / seconds, seconds * 1000);
  }
  return EXIT_SUCCESS;
}

} // namespace xe_evt_example
