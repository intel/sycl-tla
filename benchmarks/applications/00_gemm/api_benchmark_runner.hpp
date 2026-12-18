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
    \brief GEMM benchmark that runs through the Xe GEMM launch API.

    A config-file line names a *gemm type* and a problem shape:

        GemmBF16_RRR --m=4096 --n=4096 --k=4096

    and the GEMM runs through

        cutlass::apps::gemm::gemm_launch(gemm_type, A, B, D, M, N, K, ...)

    which resolves the tile for that shape itself (applications/gemm/runner/gemm_solver.hpp).
    The benchmark therefore measures the API exactly as an application calls it, tile
    selection included, rather than one hand-named configuration.

    BenchmarkRunnerGemm below provides the host-side plumbing every gemm type shares —
    option parsing, allocations, operand initialization, dequantize helpers, cache-flush
    integration, host/device verification, counters and labels — parameterized only on
    `GemmConfiguration` for the host-side facts every tile of a gemm type shares (element
    types, layouts, strides, scale group size); it does not itself launch a kernel.
    ApiBenchmarkRunnerGemm, below it, is the one concrete runner: its `run()` reaches the
    kernels through gemm_launch(<type>, ...), where the solver picks the tile at run time
    from the requested shape (or an explicit --tile on the config-file line). No kernel is
    instantiated from GemmConfiguration here; the kernels come from the linked cutlass_gemm.
*/

#pragma once

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/epilogue/thread/activation.h" // the fused activations the reference re-applies

#include "cutlass/util/host_tensor.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cute/tensor.hpp"

#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/reference/device/tensor_fill.h"
#include "cutlass/util/initialize_block.hpp"

#include "../common.hpp"
#include "benchmark_cache_flush.hpp"
#include "benchmark_verify.hpp"
#include "gemm_solver.hpp"
// Relative rather than <gemm/runner/gemm_api.hpp>: this header is included by targets
// whose include directories we do not control, the same reason gemm_solver.hpp is.
#include "gemm/runner/gemm_api.hpp"
#include "gemm/runner/gemm_traits.hpp"

#include <benchmark/benchmark.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>

using namespace cute;

// The default benchmark name is the SYCL target passed to CMake via
// -DDPCPP_SYCL_TARGET. Falls back to "GEMM" when unset/empty.
// Passed unquoted: the quotes of a string define do not survive -fsycl-host-compiler-options.
#ifndef CUTLASS_BENCHMARK_SYCL_TARGET
#define CUTLASS_BENCHMARK_SYCL_TARGET
#endif
#define CUTLASS_BENCHMARK_STRINGIFY_(...) #__VA_ARGS__
#define CUTLASS_BENCHMARK_STRINGIFY(...) CUTLASS_BENCHMARK_STRINGIFY_(__VA_ARGS__)

namespace cutlass::benchmark {

static inline std::string default_bm_name() {
  std::string const target = CUTLASS_BENCHMARK_STRINGIFY(CUTLASS_BENCHMARK_SYCL_TARGET);
  return target.empty() ? std::string("GEMM") : target;
}

///////////////////////////////////////////////////////////////////////////////////////////////////

template <class T, class = void>
static constexpr auto is_blocked_scaled = false;
template <class T>
static constexpr auto is_blocked_scaled<T, cute::void_t<typename T::ElementScaleA, typename T::ElementScaleB>> = true;

// Block-scaled mainloops (MainloopIntelXeXMX16BlockScaled<Stages, GroupSize>) expose
// the scale group size as CollectiveMainloop::GroupK. Default to 32 otherwise.
template <class T, class = void>
struct GroupKType {
  static constexpr int value = 32;
};
template <class T>
struct GroupKType<T, cute::void_t<decltype(T::GroupK)>> {
  static constexpr int value = static_cast<int>(T::GroupK);
};

template <class T, class = void>
struct ElementScaleAType {
  using type = int;
};
template <class T>
struct ElementScaleAType<T, cute::void_t<typename T::ElementScaleA>> {
  using type = typename T::ElementScaleA;
};

template <class T, class = void>
struct ElementScaleBType {
  using type = int;
};
template <class T>
struct ElementScaleBType<T, cute::void_t<typename T::ElementScaleB>> {
  using type = typename T::ElementScaleB;
};

template <class T, class = void>
struct StrideScaleAType {
  using type = int;
};
template <class T>
struct StrideScaleAType<T, cute::void_t<typename T::StrideScaleA>> {
  using type = typename T::StrideScaleA;
};

template <class T, class = void>
struct StrideScaleBType {
  using type = int;
};
template <class T>
struct StrideScaleBType<T, cute::void_t<typename T::StrideScaleB>> {
  using type = typename T::StrideScaleB;
};

///////////////////////////////////////////////////////////////////////////////////////////////////

// Command line options parsing
struct GEMMOptions {

  bool error;

  int m, n, k, l;
  float alpha, beta;
  std::string bm_name;
  // Operand dtype[:layout] flags, e.g. "bf16:row" -- recorded for the report label; the
  // family-name-to-canonical-type resolution they drive happens earlier, in
  // resolve_gemm_type_line() (api_gemm_type_resolver.hpp), before this line's gemm type is
  // even looked up. Empty when the line names an exact gemm type directly.
  std::string A, B, C, D, ACC;
  // Selects how correctness is checked: on the device with
  // reference::device::GemmComplex, on the host with reference::host::GemmComplexMkl,
  // or skipped entirely. Either reference computes alpha * A*B + beta * C; whatever the
  // epilogue fuses on top of that is added by apply_fusion_to_reference().
  VerifyMode verify_mode;
  CacheFlushMode cache_flush_mode;
  int iterations;
  int warmup;
  // Pins the solver to a particular tile when a config file names a gemm type
  // instead of a fully-qualified config. Unset (all fields negative) by default,
  // which lets the solver choose. Ignored when the line names an exact config.
  TileFilter tile_filter;
  // --tile_solver=hybrid|model|cost-model|off: this line's built-in tile solver; unset follows
  // CUTLASS_GEMM_TILE_SELECTOR (GemmLaunchOptions::tile_solver).
  apps::gemm::GemmTileSolver tile_solver_choice = apps::gemm::GemmTileSolver::kDefault;
  // A --tile_solver= value that names no solver: the row fails instead of running unflagged.
  std::string invalid_tile_solver;

  GEMMOptions():
          error(false),
          m(5120), n(4096), k(4096), l(1),
          alpha(1.f), beta(0.f),
          iterations(CUTLASS_BENCHMARK_DEFAULT_ITERATIONS),
          warmup(CUTLASS_WARMUP_DEFAULT_ITERATIONS),
          bm_name(default_bm_name()),
          verify_mode(VerifyMode::None),
          cache_flush_mode(CacheFlushMode::RotateBuffers)
  { }

  // Parses the command line
  void parse(int argc, char const **args) {
    CommandLine cmd(argc, args);

    cmd.get_cmd_line_argument("m", m, 5120);
    cmd.get_cmd_line_argument("n", n, 4096);
    cmd.get_cmd_line_argument("k", k, 4096);
    cmd.get_cmd_line_argument("l", l, 1);
    cmd.get_cmd_line_argument("alpha", alpha, 1.f);
    cmd.get_cmd_line_argument("beta", beta, 0.f);
    cmd.get_cmd_line_argument("bm_name", bm_name, default_bm_name());
    cmd.get_cmd_line_argument("A", A, std::string(""));
    cmd.get_cmd_line_argument("B", B, std::string(""));
    cmd.get_cmd_line_argument("C", C, std::string(""));
    cmd.get_cmd_line_argument("D", D, std::string(""));
    cmd.get_cmd_line_argument("ACC", ACC, std::string(""));

    // --verify=<0|none|1|device|2|host>, device by default. Any other value is an error.
    if (!cutlass::parse_verify_mode(cmd, verify_mode, VerifyMode::Device)) {
      error = true;
    }

    cmd.get_cmd_line_argument("iterations", iterations, CUTLASS_BENCHMARK_DEFAULT_ITERATIONS);
    cmd.get_cmd_line_argument("warmup", warmup, CUTLASS_WARMUP_DEFAULT_ITERATIONS);

    std::string cache_flush_str = "rotate";
    cmd.get_cmd_line_argument("cache_flush", cache_flush_str, std::string("rotate"));
    if (cache_flush_str == "rotate") {
      cache_flush_mode = CacheFlushMode::RotateBuffers;
    } else {
      cache_flush_mode = CacheFlushMode::FlushKernel;
    }

    // Solver overrides: --tile=<wg_m>x<wg_n>x<wg_k>[x<sg_m>x<sg_n>] pins the workgroup tile,
    // and optionally the subgroup tile too, and --group_size=<n> the block-scaling group
    // size, both selecting among the configs compiled for the requested gemm type.
    std::string tile_str;
    cmd.get_cmd_line_argument("tile", tile_str, std::string(""));
    if (!tile_str.empty()) {
      TileFilter filter;
      if (std::sscanf(tile_str.c_str(), "%dx%dx%dx%dx%d", &filter.wg_m, &filter.wg_n,
                      &filter.wg_k, &filter.sg_m, &filter.sg_n) == 5) {
        tile_filter.wg_m = filter.wg_m;
        tile_filter.wg_n = filter.wg_n;
        tile_filter.wg_k = filter.wg_k;
        tile_filter.sg_m = filter.sg_m;
        tile_filter.sg_n = filter.sg_n;
      } else if (std::sscanf(tile_str.c_str(), "%dx%dx%d", &filter.wg_m, &filter.wg_n,
                             &filter.wg_k) == 3) {
        tile_filter.wg_m = filter.wg_m;
        tile_filter.wg_n = filter.wg_n;
        tile_filter.wg_k = filter.wg_k;
      } else {
        std::cerr << "Invalid --tile=" << tile_str
                  << ", expected <wg_m>x<wg_n>x<wg_k> or <wg_m>x<wg_n>x<wg_k>x<sg_m>x<sg_n>; "
                     "ignoring." << std::endl;
      }
    }
    cmd.get_cmd_line_argument("group_size", tile_filter.group_size, -1);
    std::string solver_str;
    cmd.get_cmd_line_argument("tile_solver", solver_str, std::string(""));
    if (!solver_str.empty()) {
      // The parser of CUTLASS_GEMM_TILE_SELECTOR.
      benchmark::TileSolverSetting const setting = benchmark::parse_tile_solver(solver_str.c_str());
      if (!setting.invalid) {
        tile_solver_choice = setting.solver;
      } else {
        invalid_tile_solver = solver_str;
      }
    }
  }

  std::string benchmark_name() const {
    std::stringstream full_name;
    full_name << bm_name << "/";
    std::string const test_name_suffix = "MNKL_" + std::to_string(m) + "x" +
                                   std::to_string(n) + "x" +
                                   std::to_string(k) + "x" +
                                   std::to_string(l);
    full_name << test_name_suffix;
    // So two config lines that differ only in --tile_solver (what that flag is for) don't give
    // rows with the same name that a name-keyed tool would merge.
    if (tile_solver_choice != apps::gemm::GemmTileSolver::kDefault) {
      full_name << "_" << tile_solver_name(tile_solver_choice);
    }

    return full_name.str();
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

/// The fusion operation a collective epilogue was built from, recovered from its callbacks.
///
/// This is how the runner learns what its epilogue actually computes — the capability flags
/// on the operation (IsPerColBiasSupported, IsEltActSupported, ...) rather than the gemm
/// type's name, so a new fused type is checked correctly the moment it is registered, with
/// no name matching to keep in sync.
///
/// Falls back to cutlass::epilogue::fusion::FusionOperation, whose every flag is false, for
/// callbacks that do not name their Operation. Those then behave exactly as they did before
/// any of this existed: the reference computes alpha * A*B + beta * C and nothing more.
template <class Epilogue, class = void>
struct FusionOperationOf {
  using type = cutlass::epilogue::fusion::FusionOperation;
};

template <class Epilogue>
struct FusionOperationOf<Epilogue, cute::void_t<typename Epilogue::FusionCallbacks::Operation>> {
  using type = typename Epilogue::FusionCallbacks::Operation;
};

template <class Epilogue>
using fusion_operation_t = typename FusionOperationOf<Epilogue>::type;

} // namespace detail

///////////////////////////////////////////////////////////////////////////////////////////////////

/// Host-side plumbing shared by every tile of a gemm type: allocation, operand
/// initialization, dequantize helpers, cache-flush integration, verification, and
/// reporting (counters/labels). Parameterized on `GemmConfiguration` for the host-side
/// facts every tile of that gemm type shares — element types, layouts, strides, scale
/// group size — not for a kernel: nothing here launches one. ApiBenchmarkRunnerGemm
/// (below) is what actually runs a GEMM, through the Xe GEMM launch API's by-type-name
/// entry point.
template <class GemmConfiguration>
struct BenchmarkRunnerGemm {

  using Gemm = typename GemmConfiguration::Gemm;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;

  using LayoutA = typename Gemm::LayoutA;
  using LayoutB = typename Gemm::LayoutB;
  using LayoutC = typename Gemm::LayoutC;
  using LayoutD = typename Gemm::LayoutD;

  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementC = typename Gemm::ElementC;
  using ElementD = typename Gemm::ElementD;

  using ElementAccumulator = typename Gemm::ElementAccumulator;
  using ElementMMAVerify = float;

  using CollectiveMainloop = typename Gemm::GemmKernel::CollectiveMainloop;
  using DispatchPolicy = typename CollectiveMainloop::DispatchPolicy;
  using ElementMma = typename CollectiveMainloop::TiledMma::ValTypeA;

  using ElementScaleA = typename ElementScaleAType<CollectiveMainloop>::type;
  using ElementScaleB = typename ElementScaleBType<CollectiveMainloop>::type;
  using StrideScaleA = typename StrideScaleAType<CollectiveMainloop>::type;
  using StrideScaleB = typename StrideScaleBType<CollectiveMainloop>::type;

  using CollectiveEpilogue = typename Gemm::CollectiveEpilogue;
  using ElementOutput = typename CollectiveEpilogue::ElementOutput;
  using ElementCompute = typename CollectiveEpilogue::ElementCompute;

  // What this configuration's epilogue computes beyond alpha * A*B + beta * C. Both the
  // operands the launch gets and the expression the reference checks against are derived
  // from these, so the two can never disagree about which fusion is in play.
  using FusionOp = detail::fusion_operation_t<CollectiveEpilogue>;
  static constexpr bool HasRowBias = FusionOp::IsPerRowBiasSupported;  // bias is M elements
  static constexpr bool HasColBias = FusionOp::IsPerColBiasSupported;  // bias is N elements
  static constexpr bool HasBias = HasRowBias || HasColBias;
  static constexpr bool HasActivation = FusionOp::IsEltActSupported;
  static_assert(!(HasRowBias && HasColBias), "a fusion has at most one bias orientation");

  /// The bias element type, or ElementCompute as a placeholder when there is no bias — the
  /// operation's own ElementBias is void in that case, which nothing can be allocated as.
  using ElementBias = cute::conditional_t<cute::is_void_v<typename FusionOp::ElementBias>,
                                          ElementCompute, typename FusionOp::ElementBias>;

  /// How many mismatching elements a failed verification prints before it just counts them.
  static constexpr std::size_t kMaxMismatchesPrinted = 32;

  using ProblemShapeType = typename Gemm::GemmKernel::ProblemShape;

  static constexpr int GROUP_SIZE = GroupKType<CollectiveMainloop>::value;

  //
  // Data members
  //

  /// Initialization
  StrideA stride_A;
  StrideB stride_B;
  StrideC stride_C;
  StrideD stride_D;
  StrideScaleA stride_SA;
  StrideScaleB stride_SB;


  uint64_t seed = 0;

  DeviceAllocation<ElementA> block_A;
  DeviceAllocation<ElementB> block_B;
  DeviceAllocation<ElementC> block_C;
  DeviceAllocation<ElementOutput> block_D;
  DeviceAllocation<ElementOutput> block_ref_D;
  DeviceAllocation<ElementOutput> block_Aux;
  // Only allocated when the epilogue fusion has a bias operand: M elements for a per-row
  // bias, N for a per-column one. Left empty otherwise, and the launch passes null.
  DeviceAllocation<ElementBias> block_bias;

  cutlass::DeviceAllocation<ElementScaleA> block_scaleA;
  cutlass::DeviceAllocation<ElementScaleB> block_scaleB;
  cutlass::DeviceAllocation<ElementMMAVerify> block_A_dq; // Dequantized copy of A for validation
  cutlass::DeviceAllocation<ElementMMAVerify> block_B_dq; // Dequantized copy of B for validation

  CacheFlushHelper<ElementA, ElementB, ElementC, ElementScaleA, ElementScaleB,
                   is_blocked_scaled<CollectiveMainloop>> cache_flush_;

  /// Set by ApiBenchmarkRunnerGemm. The API launch strides A, B, C and D with row pitches
  /// rounded up to 16 bytes (padded_packed_stride), so an unaligned shape needs allocations with
  /// that pitch. Off, every buffer is the tight M*N*L-style allocation the tile-named runners use.
  bool pad_pitch = false;

  /// With pad_pitch and an operand whose padded pitch differs from the tight one: the buffer the
  /// launch reads (written), holding the operand's values at the padded offsets and zero bytes
  /// in the padding (make_padded_operand). Empty when the operand is aligned. The tight
  /// block_A/B/C/D stay what verification reads and compares. D's padded buffer is the one
  /// exception to zero fill: it is poisoned with 0xFF bytes before the launch (make_padded_operands),
  /// so a launch that does not write an element leaves it visibly wrong.
  DeviceAllocation<ElementA> block_A_pad;
  DeviceAllocation<ElementB> block_B_pad;
  DeviceAllocation<ElementC> block_C_pad;
  DeviceAllocation<ElementOutput> block_D_pad;

  BenchmarkRunnerGemm() : seed(0) {};

  //
  // Methods
  //

  template <
  class QuantizedElement,
  class DequantizedElement,
  class OperandLayout,
  class ElementScale,
  class ElementZero,
  class ScaleLayout,
  class ZeroLayout>
  static auto dequantize_A(DequantizedElement* dq_buffer,
                       QuantizedElement const* q_buffer,
                       OperandLayout const operand_layout,
                       ElementScale const* scale_buffer,
                       ElementZero const* zero_buffer,
                       ScaleLayout const scale_layout,
                       ZeroLayout const zero_layout,
                       int const group_size) {
    if constexpr (std::is_same_v<DequantizedElement, QuantizedElement>) {
      return dq_buffer;
    }

    // size(layout) returns int (the layouts here are Shape<int,int,int>), so
    // the byte count must be widened before multiplying: at the served shapes
    // (e.g. M=131072, K=8192) M*K*sizeof_bits/8 overflows 32-bit int and wraps,
    // undersizing the vector and segfaulting the write loop below.
    std::vector<uint8_t> dst(static_cast<std::size_t>(size(operand_layout)) * sizeof_bits_v<DequantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(dst.data(), (uint8_t*)dq_buffer, dst.size());

    std::vector<uint8_t> src(static_cast<std::size_t>(size(operand_layout)) * sizeof_bits_v<QuantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(src.data(), (uint8_t*)q_buffer, src.size());

    std::vector<uint8_t> scale(static_cast<std::size_t>(size(scale_layout)) * sizeof_bits_v<ElementScale> / 8, 0);
    cutlass::device_memory::copy_to_host(scale.data(), (uint8_t*)scale_buffer, scale.size());

    std::vector<uint8_t> zero(static_cast<std::size_t>(size(zero_layout)) * sizeof_bits_v<ElementZero> / 8, 0);
    cutlass::device_memory::copy_to_host(zero.data(), (uint8_t*)zero_buffer, zero.size());

    compat::wait();

    auto dst_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<DequantizedElement*>(dst.data())), select<1, 0, 2>(operand_layout));

    auto src_tensor = [&]() {
      if constexpr (sizeof_bits_v<QuantizedElement> < 8) {
        return make_tensor(cute::subbyte_iterator<const QuantizedElement>(src.data()), operand_layout);
      } else {
        return make_tensor(make_gmem_ptr(reinterpret_cast<QuantizedElement const *>(src.data())), select<1, 0, 2>(operand_layout));
      }
    }();

    auto scale_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<ElementScale const *>(scale.data())), scale_layout);

    auto zero_tensor = [&]() {
      if constexpr (sizeof_bits_v<ElementZero> < 8) {
        auto flatten_tensor = flatten(make_tensor(cute::subbyte_iterator<const ElementZero>(zero.data()), zero_layout));
        static_assert(rank(flatten_tensor.layout()) == 4);
        return make_tensor(flatten_tensor.data(), select<1, 0, 2, 3>(flatten_tensor.layout()));
      } else {
        return make_tensor(make_gmem_ptr(reinterpret_cast<ElementZero const *>(zero.data())), zero_layout);
      }
    }();

    auto M = size<1>(src_tensor);
    auto K = size<0>(src_tensor);
    auto L = size<2>(src_tensor);

    static constexpr bool is_qnt = cutlass::platform::numeric_limits<DequantizedElement>::is_integer;

    for (int l = 0; l < L; l++) {
      for (int k= 0; k < K; k++) {
        for (int m = 0; m < M; m++) {
          auto src_data = [&]() {
            if constexpr (is_qnt) {
              if constexpr (sizeof_bits_v<QuantizedElement> >= 8) {
                return  src_tensor(k, m, l);
              } else {
                return src_tensor(k, m, l).get();
              }
            } else {
              using ret_type = cute::conditional_t<sizeof_bits_v<ElementZero> >= 8, ElementZero, int8_t>;
              if constexpr (sizeof_bits_v<QuantizedElement> >= 8) {
                return  (ret_type)(src_tensor(k, m, l));
              } else {
                return (ret_type)(src_tensor(k, m, l).get());
              }
            }
          }();

          auto scale_data = scale_tensor(m, k / group_size, l);

          using ret_type = cute::conditional_t<sizeof_bits_v<ElementZero> >= 8, ElementZero, int8_t>;
          ret_type zero_data = [&]() {
            if constexpr (sizeof_bits_v<ElementZero> >= 8) {
              return zero_tensor(m, k / group_size, l);
            } else {
              auto zero_elements_packed_along_k = get<0>(zero_tensor.shape());
              return (ret_type)(zero_tensor((k / group_size) % zero_elements_packed_along_k, m, k / group_size / zero_elements_packed_along_k, l).get());
            }
          }();

          if constexpr (is_qnt) {
            dst_tensor(k, m, l) = ((int)(src_data / scale_data)) + zero_data;
          } else {
            dst_tensor(k, m, l) = (src_data - zero_data) * scale_data;
          }
        }
      }
    }

    cutlass::device_memory::copy_to_device(dq_buffer, (DequantizedElement*)(raw_pointer_cast(dst_tensor.data())), dst_tensor.size());
    compat::wait();
    return dq_buffer;
  }

  template <
  class QuantizedElement,
  class DequantizedElement,
  class OperandLayout,
  class ElementScale,
  class ElementZero,
  class ScaleLayout,
  class ZeroLayout>
  static auto dequantize_B(DequantizedElement* dq_buffer,
                       QuantizedElement const* q_buffer,
                       OperandLayout const operand_layout,
                       ElementScale const* scale_buffer,
                       ElementZero const* zero_buffer,
                       ScaleLayout const scale_layout,
                       ZeroLayout const zero_layout,
                       int const group_size) {
    // size(layout) returns int (the layouts here are Shape<int,int,int>), so
    // the byte count must be widened before multiplying: at the served shapes
    // (e.g. M=131072, K=8192) M*K*sizeof_bits/8 overflows 32-bit int and wraps,
    // undersizing the vector and segfaulting the write loop below.
    std::vector<uint8_t> dst(static_cast<std::size_t>(size(operand_layout)) * sizeof_bits_v<DequantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(dst.data(), (uint8_t*)dq_buffer, dst.size());

    std::vector<uint8_t> src(static_cast<std::size_t>(size(operand_layout)) * sizeof_bits_v<QuantizedElement> / 8, 0);
    cutlass::device_memory::copy_to_host(src.data(), (uint8_t*)q_buffer, src.size());

    std::vector<uint8_t> scale(static_cast<std::size_t>(size(scale_layout)) * sizeof_bits_v<ElementScale> / 8, 0);
    cutlass::device_memory::copy_to_host(scale.data(), (uint8_t*)scale_buffer, scale.size());

    std::vector<uint8_t> zero(static_cast<std::size_t>(size(zero_layout)) * sizeof_bits_v<ElementZero> / 8, 0);
    cutlass::device_memory::copy_to_host(zero.data(), (uint8_t*)zero_buffer, zero.size());

    compat::wait();

    auto dst_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<DequantizedElement*>(dst.data())), operand_layout);

    auto src_tensor = [&]() {
      if constexpr (sizeof_bits_v<QuantizedElement> < 8) {
        return make_tensor(cute::subbyte_iterator<const QuantizedElement>(src.data()), operand_layout);
      } else {
        return make_tensor(make_gmem_ptr(reinterpret_cast<QuantizedElement const *>(src.data())), operand_layout);
      }
    }();

    auto scale_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<ElementScale const *>(scale.data())), scale_layout);

    auto zero_tensor = [&]() {
      if constexpr (sizeof_bits_v<ElementZero> < 8) {
        auto flatten_tensor = flatten(make_tensor(cute::subbyte_iterator<const ElementZero>(zero.data()), zero_layout));
        static_assert(rank(flatten_tensor.layout()) == 4);
        return make_tensor(flatten_tensor.data(), select<1, 0, 2, 3>(flatten_tensor.layout()));
      } else {
        return make_tensor(make_gmem_ptr(reinterpret_cast<ElementZero const *>(zero.data())), zero_layout);
      }
    }();

    auto N = size<0>(src_tensor);
    auto K = size<1>(src_tensor);
    auto L = size<2>(src_tensor);

    for (int l = 0; l < L; l++) {
      for (int k= 0; k < K; k++) {
        for (int n = 0; n < N; n++) {
          using ret_type = cute::conditional_t<sizeof_bits_v<ElementZero> >= 8, ElementZero, int8_t>;
          ret_type a = [&]() {
            if constexpr (sizeof_bits_v<QuantizedElement> >= 8) {
              return  (ret_type)(src_tensor(n, k, l));
            } else {
              return (ret_type)(src_tensor(n, k, l).get());
            }}();

          ret_type b = [&]() {
            if constexpr (sizeof_bits_v<ElementZero> >= 8) {
              return (ret_type)(zero_tensor(n, k / group_size, l));
            } else {
              auto k_packed = get<0>(zero_tensor.shape());
              return (ret_type)(zero_tensor((k / group_size) % k_packed, n, k / group_size / k_packed, l).get());
            }
          }();

          dst_tensor(n, k, l) = ((ElementScale)(a - b)) * scale_tensor(n, k / group_size, l);
        }
      }
    }

    cutlass::device_memory::copy_to_device(dq_buffer, (DequantizedElement*)(raw_pointer_cast(dst_tensor.data())), dst_tensor.size());
    compat::wait();
    return dq_buffer;
  }


  template <
  class DstElement,
  class SrcElement,
  class Layout,
  class ElementScale,
  class ScaleLayout>
  static void apply_scale(DstElement* dq_buffer,
                       SrcElement const* q_buffer,
                       Layout const operand_layout,
                       ElementScale const* scale_buffer,
                       ScaleLayout const scale_layout,
                       int const group_size) {

    // One work-item per element, straight from the quantized operand and its scales into the
    // dequantized buffer (src * scale in float). Indices are widened to size_t before the
    // multiplies: M*K overflows a 32-bit int at the served shapes (e.g. M=131072, K=8192).
    static_assert(sizeof_bits_v<DstElement> >= 8);
    static_assert(std::is_same_v<DstElement, float>);

    auto src_tensor = [&]() {
      if constexpr (sizeof_bits_v<SrcElement> < 8) {
        return make_tensor(cute::subbyte_iterator<const SrcElement>(q_buffer), operand_layout);
      } else {
        return make_tensor(make_gmem_ptr(q_buffer), operand_layout);
      }
    }();
    auto scale_tensor = make_tensor(make_gmem_ptr(scale_buffer), scale_layout);
    auto dst_tensor = make_tensor(make_gmem_ptr(dq_buffer), operand_layout);

    std::size_t const MN = size<0>(operand_layout);
    std::size_t const K  = size<1>(operand_layout);
    std::size_t const total = MN * K * size<2>(operand_layout);

    compat::get_default_queue().parallel_for<cutlass::benchmark::apply_scale_name<DstElement, SrcElement, ElementScale, Layout, ScaleLayout,
                                                    BenchmarkRunnerGemm>>(
        sycl::range<1>(total), [=](sycl::id<1> id) {
      std::size_t const i = id[0];
      int const mn = static_cast<int>(i % MN);
      int const k  = static_cast<int>((i / MN) % K);
      int const l  = static_cast<int>(i / (MN * K));
      float const src_data = [&]() {
        if constexpr (sizeof_bits_v<SrcElement> >= 8) {
          return static_cast<float>(src_tensor(mn, k, l));
        } else {
          return static_cast<float>(src_tensor(mn, k, l).get());
        }
      }();
      // group_size, not a hardcoded 32: the scale tensor's K extent is ceil_div(K, group_size),
      // so indexing it by k/32 for a GS128 configuration runs 4x off the end of it.
      dst_tensor(mn, k, l) = src_data * static_cast<float>(scale_tensor(mn, k / group_size, l));
    }).wait();
  }


  /// Copies the (X, Y, L) operand at `src` with strides `src_stride` to `dst` with strides
  /// `dst_stride`, element by element. One work-item per row of the unit-stride mode, so two
  /// work-items never write the same byte of a sub-byte type when the destination rows are
  /// byte-aligned (padded rows are; a tight sub-byte destination is not, see gather_output).
  template <class Element, class Stride>
  static void repack_pitch(Element const* src, Stride const& src_stride,
                           Element* dst, Stride const& dst_stride, int X, int Y, int L) {
    using S0 = cute::remove_cvref_t<decltype(cute::get<0>(Stride{}))>;
    using S1 = cute::remove_cvref_t<decltype(cute::get<1>(Stride{}))>;
    constexpr bool unit0 = cute::is_constant<1, S0>::value;
    static_assert(unit0 || cute::is_constant<1, S1>::value, "an operand has a unit-stride mode");

    auto const shape = cute::make_shape(X, Y, L);
    auto const src_layout = cute::make_layout(shape, src_stride);
    auto const dst_layout = cute::make_layout(shape, dst_stride);
    auto src_tensor = [&]() {
      if constexpr (sizeof_bits_v<Element> < 8) {
        return cute::make_tensor(cute::subbyte_iterator<const Element>(src), src_layout);
      } else {
        return cute::make_tensor(cute::make_gmem_ptr(src), src_layout);
      }
    }();
    auto dst_tensor = [&]() {
      if constexpr (sizeof_bits_v<Element> < 8) {
        return cute::make_tensor(cute::subbyte_iterator<Element>(dst), dst_layout);
      } else {
        return cute::make_tensor(cute::make_gmem_ptr(dst), dst_layout);
      }
    }();

    std::size_t const extent = unit0 ? X : Y;  // along the unit-stride mode
    std::size_t const rows = (unit0 ? std::size_t(Y) : std::size_t(X)) * L;
    int const other = unit0 ? Y : X;
    compat::get_default_queue().parallel_for<cutlass::benchmark::repack_pitch_name<
        Element, Stride, cute::bool_constant<unit0>, BenchmarkRunnerGemm>>(
        sycl::range<1>(rows), [=](sycl::id<1> id) {
      int const o = static_cast<int>(id[0] % other);
      int const l = static_cast<int>(id[0] / other);
      for (std::size_t e = 0; e < extent; ++e) {
        auto const coord = unit0 ? cute::make_coord(int(e), o, l) : cute::make_coord(o, int(e), l);
        if constexpr (sizeof_bits_v<Element> >= 8) {
          dst_tensor(coord) = src_tensor(coord);
        } else {
          dst_tensor(coord) = src_tensor(coord).get();
        }
      }
    }).wait();
  }

  /// Allocates `padded` with the padded row pitch of an (X, Y, L) operand of `tight_stride`'s
  /// kind, zero-fills all of it (the padding bytes read as 0), then writes the operand's values
  /// into it. Leaves `padded` empty when the padded stride is the tight one (an aligned shape), so those shapes
  /// run exactly the buffers they always did.
  template <class StrideElement, class Element, class Stride>
  static void make_padded_operand(DeviceAllocation<Element>& padded,
                                  DeviceAllocation<Element> const& tight,
                                  Stride const& tight_stride, int X, int Y, int L) {
    auto const padded_stride =
        cutlass::apps::gemm::padded_packed_stride<StrideElement>(Stride{}, X, Y, L);
    if (padded_stride == tight_stride) {
      return;
    }
    padded.reset(static_cast<std::size_t>(
        cute::cosize(cute::make_layout(cute::make_shape(X, Y, L), padded_stride))));
    compat::memset(padded.get(), 0x00, (padded.size() * sizeof_bits_v<Element> + 7) / 8);
    compat::wait();
    repack_pitch(tight.get(), tight_stride, padded.get(), padded_stride, X, Y, L);
  }

  /// Builds the padded A, B, C and D allocations for `problem_size` (no-op unless pad_pitch).
  void make_padded_operands(const ProblemShapeType& problem_size) {
    if (!pad_pitch) {
      return;
    }
    auto [M, N, K, L] = cute::append<4>(problem_size, 1);
    make_padded_operand<ElementA>(block_A_pad, block_A, stride_A, M, K, L);
    make_padded_operand<ElementB>(block_B_pad, block_B, stride_B, N, K, L);
    make_padded_operand<cute::replace_void_t<ElementC, ElementD>>(block_C_pad, block_C, stride_C, M, N, L);
    // D is only written by the launch; the tight block_D is filled from it (gather_output).
    auto const stride_D_pad = cutlass::apps::gemm::padded_packed_stride<ElementD>(StrideD{}, M, N, L);
    if (!(stride_D_pad == stride_D)) {
      block_D_pad.reset(static_cast<std::size_t>(
          cute::cosize(cute::make_layout(cute::make_shape(M, N, L), stride_D_pad))));
      compat::memset(block_D_pad.get(), 0xFF, (block_D_pad.size() * sizeof_bits_v<ElementOutput> + 7) / 8);
      compat::wait();
    }
  }

  /// What the launch is handed, and how many elements it holds when that is more than the tight
  /// count (0: the tight count). The padded allocation where the operand has one.
  ElementA const* operand_A() const { return block_A_pad.size() ? block_A_pad.get() : block_A.get(); }
  ElementB const* operand_B() const { return block_B_pad.size() ? block_B_pad.get() : block_B.get(); }
  ElementC const* operand_C() const { return block_C_pad.size() ? block_C_pad.get() : block_C.get(); }
  ElementOutput* output_D() { return block_D_pad.size() ? block_D_pad.get() : block_D.get(); }

  /// Copies what a launch wrote into the padded D (if there is one) to the tight block_D that
  /// verification and the written-check read. Run after the launch has finished.
  void gather_output(const ProblemShapeType& problem_size) {
    if (!block_D_pad.size()) {
      return;
    }
    auto [M, N, K, L] = cute::append<4>(problem_size, 1);
    if constexpr (sizeof_bits_v<ElementOutput> >= 8) {
      repack_pitch(static_cast<ElementOutput const*>(block_D_pad.get()),
                   cutlass::apps::gemm::padded_packed_stride<ElementD>(StrideD{}, M, N, L),
                   block_D.get(), stride_D, M, N, L);
    } else {
      throw std::runtime_error("an unaligned shape with a sub-byte D is not supported by the benchmark");
    }
  }

  /// Applies whatever the epilogue fuses on top of alpha * A*B + beta * C to a host copy of
  /// the reference output, in place. Both reference implementations compute the unfused
  /// expression only, so without this the fused types are compared against the wrong answer.
  ///
  /// The order matters and follows the epilogue: the bias is added to the already-scaled sum,
  /// then the activation is applied to that. A no-op, compiled away, for an unfused fusion.
  void apply_fusion_to_reference(std::vector<ElementOutput>& ref, int M, int N, int L) {
    if constexpr (!HasBias && !HasActivation) {
      return;
    } else {
      std::vector<ElementBias> host_bias;
      if constexpr (HasBias) {
        host_bias.resize(block_bias.size());
        cutlass::device_memory::copy_to_host(host_bias.data(), block_bias.get(), host_bias.size());
        compat::wait();
      }

      auto layout_D = make_layout(cute::make_shape(M, N, L), stride_D);
      for (int l = 0; l < L; ++l) {
        for (int m = 0; m < M; ++m) {
          for (int n = 0; n < N; ++n) {
            auto const off = layout_D(m, n, l);
            ElementCompute value = static_cast<ElementCompute>(ref[off]);
            if constexpr (HasRowBias) {
              value += static_cast<ElementCompute>(host_bias[m]);
            } else if constexpr (HasColBias) {
              value += static_cast<ElementCompute>(host_bias[n]);
            }
            if constexpr (HasActivation) {
              value = typename FusionOp::ActivationFn{}(value);
            }
            ref[off] = static_cast<ElementOutput>(value);
          }
        }
      }
    }
  }

  /// The tolerance every comparison against the reference is held to for this configuration,
  /// derived from K and the input operand width — shared by both verify_device and verify_host
  /// so a device run and a host run of the same shape are never held to different standards.
  Tolerance tolerance_for_shape(int k) const {
    return cutlass::benchmark::tolerance_for<ElementAccumulator>(k, cute::sizeof_bits_v<ElementA>);
  }

  template <class Element>
  bool initialize_scale(
    cutlass::DeviceAllocation<Element>& block) {
    const float elt_max_f = float(cutlass::platform::numeric_limits<Element>::max());
    // Need to fix max_dequant_val and min_dequant_val?
    const float max_dequant_val = elt_max_f * 0.25f;
    const float min_dequant_val = 0.5f;
    const float scale_max = max_dequant_val / elt_max_f;
    const float scale_min = min_dequant_val / elt_max_f;
    cutlass::reference::device::BlockFillRandomUniform(
        block.get(), block.size(), seed, Element(scale_max), Element(scale_min));
    return true;
  }

  /// Initialize operands to be used in the GEMM and reference GEMM
  /// `verify`: also build what verification reads (the dequantized A and B, the reference D).
  /// A --verify=none run skips them: they cost two operand-sized conversions per row.
  void initialize(::benchmark::State& state, const ProblemShapeType& problem_size, bool verify) {
    auto problem_shape_MNKL = cute::append<4>(problem_size, 1);
    auto [M, N, K, L] = problem_shape_MNKL;

    const int scale_k = cute::ceil_div(K, GROUP_SIZE);
    auto shape_A = cute::make_shape(M, K, L);
    auto shape_B = cute::make_shape(N, K, L);
    auto shape_CD = cute::make_shape(M, N, L);
    auto shape_scale_A = cute::make_shape(M, scale_k, L);
    auto shape_scale_B = cute::make_shape(N, scale_k, L);

    stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, L));
    stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, L));
    stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, L));
    stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, L));

    // The scale tensors are stored with a leading dimension padded up to the 2D block load's
    // alignment (the padding rows are never read for a valid output); the logical shape stays M x N.
    auto const scale_ext = cutlass::apps::gemm::scale_extents<CollectiveMainloop>(M, N);
    int const scale_m_pad = scale_ext.m;
    int const scale_n_pad = scale_ext.n;
    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      stride_SA = cutlass::make_cute_packed_stride(StrideScaleA{}, cute::make_shape(scale_m_pad, scale_k, L));
      stride_SB = cutlass::make_cute_packed_stride(StrideScaleB{}, cute::make_shape(scale_n_pad, scale_k, L));
    }

    block_A.reset(static_cast<std::size_t>(M) * K * L);
    block_B.reset(static_cast<std::size_t>(K) * N * L);
    block_C.reset(static_cast<std::size_t>(M) * N * L);
    block_D.reset(static_cast<std::size_t>(M) * N * L);
    if (verify) {
      block_A_dq.reset(static_cast<std::size_t>(M) * K * L);
      block_B_dq.reset(static_cast<std::size_t>(K) * N * L);
      block_ref_D.reset(static_cast<std::size_t>(M) * N * L);
    }

    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      block_scaleA.reset(static_cast<std::size_t>(scale_k) * L * scale_m_pad);
      block_scaleB.reset(static_cast<std::size_t>(scale_k) * L * scale_n_pad);
    }

    // One bias vector shared by every L batch, matching the fusion's batch stride of 0.
    if constexpr (HasBias) {
      block_bias.reset(HasRowBias ? static_cast<std::size_t>(M) : static_cast<std::size_t>(N));
    }

    initialize_block(block_A, seed + 2023);
    initialize_block(block_B, seed + 2022);
    initialize_block(block_C, seed + 2021);
    if constexpr (HasBias) {
      initialize_block(block_bias, seed + 2020);
    }

    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      initialize_scale(block_scaleA);
      initialize_scale(block_scaleB);
    }
    // The tight blocks above are what verification reads; the launch gets padded copies of them.
    make_padded_operands(problem_size);
    if (not verify) {
      return;
    }

    cutlass::benchmark::convert_dtype<ElementA, ElementMMAVerify, BenchmarkRunnerGemm>(
        block_A,
        block_A_dq
    );
    cutlass::benchmark::convert_dtype<ElementB, ElementMMAVerify, BenchmarkRunnerGemm>(
        block_B,
        block_B_dq
    );

    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      auto layout_A = make_layout(shape_A, stride_A);
      auto layout_B = make_layout(shape_B, stride_B);
      auto layout_scale_A = make_layout(shape_scale_A, stride_SA);
      auto layout_scale_B = make_layout(shape_scale_B, stride_SB);
      apply_scale(block_A_dq.get(), block_A.get(), layout_A, block_scaleA.get(),  layout_scale_A, GROUP_SIZE);
      apply_scale(block_B_dq.get(), block_B.get(), layout_B, block_scaleB.get(),  layout_scale_B, GROUP_SIZE);
    }
  }

  // Reporting: what a row says about the shape it ran, independent of how it ran it.
  // Protected rather than private so ApiBenchmarkRunnerGemm reports exactly the same
  // counters and label every launch reaches through the by-type-name entry point.
protected:
  /// The bias operand to hand a launch: the allocated vector where the fusion takes one, null
  /// where it does not. Shared with ApiBenchmarkRunnerGemm so both entry points pass the same
  /// operand and so verify against the same reference.
  void const* bias_ptr() const {
    if constexpr (HasBias) {
      return block_bias.get();
    } else {
      return nullptr;
    }
  }

  static void set_shape_counters(::benchmark::State& state, const GEMMOptions& options) {
    state.counters["m"] = options.m;
    state.counters["n"] = options.n;
    state.counters["k"] = options.k;
    state.counters["l"] = options.l;
    state.counters["alpha"] = options.alpha;
    state.counters["beta"] = options.beta;
  }

  /// The A / B / C layouts, as baked into the configuration's strides.
  static void append_layout_label(std::ostream& label) {
    if constexpr (cute::size<0>(StrideA{}) == 1) {
      label << "layoutA=ColumnMajor ";
    } else if constexpr (cute::size<1>(StrideA{}) == 1) {
      label << "layoutA=RowMajor ";
    }
    if constexpr (cute::size<0>(StrideB{}) == 1) {
      label << "layoutB=RowMajor ";
    } else if constexpr (cute::size<1>(StrideB{}) == 1) {
      label << "layoutB=ColumnMajor ";
    }
    if constexpr (cute::size<0>(StrideC{}) == 1) {
      label << "layoutC=ColumnMajor ";
    } else if constexpr (cute::size<1>(StrideC{}) == 1) {
      label << "layoutC=RowMajor ";
    }
  }

  /// Numerator of the avg_tflops / best_tflops counters.
  static double gflop_count(const GEMMOptions& options) {
    return 2.0 * options.m * options.n * options.k * options.l * 1e-9;
  }

  /// Numerator of the avg_bandwidth_gbs / best_bandwidth_gbs counters.
  static double mega_bytes_moved(const GEMMOptions& options) {
    // Compatible with data types smaller than 8 bits here
    constexpr double bits_per_byte = static_cast<double>(sizeof_bits_v<char>);
    constexpr double sizeof_a = sizeof_bits_v<ElementA> / bits_per_byte;
    constexpr double sizeof_b = sizeof_bits_v<ElementB> / bits_per_byte;
    constexpr double sizeof_o = sizeof_bits_v<ElementOutput> / bits_per_byte;
    double scale_bytes_transferred = 0.0;
    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      constexpr double sizeof_scale_a = sizeof_bits_v<ElementScaleA> / bits_per_byte;
      constexpr double sizeof_scale_b = sizeof_bits_v<ElementScaleB> / bits_per_byte;
      auto const scale_k = cute::ceil_div(options.k, GROUP_SIZE);
      scale_bytes_transferred = static_cast<double>(
          options.m * scale_k * sizeof_scale_a +
          options.n * scale_k * sizeof_scale_b) * options.l;  // logical bytes; the padding is not counted
    }
    return static_cast<double>(
        options.m * options.k * sizeof_a +
        options.k * options.n * sizeof_b +
        (options.beta != 0 ? 2 : 1) * options.m * options.n * sizeof_o
      ) * 1e-6 * options.l + scale_bytes_transferred * 1e-6;
  }

  static void initialize_counters(::benchmark::State& state) {
    state.counters["avg_runtime_ms"] = 0;
    state.counters["best_runtime_ms"] = std::numeric_limits<double>::max();
    state.counters["worst_runtime_ms"] = std::numeric_limits<double>::lowest();
  }

  static void update_counters(::benchmark::State& state, double ms_elapsed) {
    state.PauseTiming();
    state.counters["total_runtime_ms"] += ms_elapsed;
    state.counters["best_runtime_ms"] = std::min<double>(state.counters["best_runtime_ms"], ms_elapsed);
    state.counters["worst_runtime_ms"] = std::max<double>(state.counters["worst_runtime_ms"], ms_elapsed);
    state.ResumeTiming();
  }

  static void finalize_counters(::benchmark::State& state,  double gflop, double mega_bytes_transferred) {
    state.counters["avg_runtime_ms"] =
      (state.counters["total_runtime_ms"] -state.counters["best_runtime_ms"] - state.counters["worst_runtime_ms"] ) / static_cast<double>(state.iterations() - 2);
    state.counters["avg_tflops"] = gflop / state.counters["avg_runtime_ms"];
    state.counters["avg_bandwidth_gbs"] = mega_bytes_transferred / state.counters["avg_runtime_ms"];
    state.counters["best_tflops"] = gflop / state.counters["best_runtime_ms"];
    state.counters["best_bandwidth_gbs"] = mega_bytes_transferred / state.counters["best_runtime_ms"];
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

template <class GemmConfiguration>
struct ApiBenchmarkRunnerGemm : BenchmarkRunnerGemm<GemmConfiguration> {

  using Base = BenchmarkRunnerGemm<GemmConfiguration>;
  using ProblemShapeType = typename Base::ProblemShapeType;
  using ElementCompute = typename Base::ElementCompute;
  using CollectiveMainloop = typename Base::CollectiveMainloop;

  /// The gemm type passed to the API, e.g. "GemmBF16_RRR". One of
  /// cutlass::apps::gemm::gemm_types().
  std::string gemm_type;

  explicit ApiBenchmarkRunnerGemm(std::string type) : gemm_type(std::move(type)) {
    // gemm_launch() strides every operand with a 16-byte-rounded row pitch (gemm_api.hpp), so
    // the buffers it is handed must have that pitch whatever the shape.
    this->pad_pitch = true;
  }

  void run(::benchmark::State& state, const GEMMOptions& options, const KernelHardwareInfo& hw_info) {
    auto wall_start = std::chrono::steady_clock::now();
    ProblemShapeType problem_size = ProblemShapeType{options.m, options.n, options.k, options.l};
    if (!options.invalid_tile_solver.empty()) {
      report_error(state, options, "invalid --tile_solver=" + options.invalid_tile_solver +
                                       ", expected " + benchmark::kTileSolverKeywords);
      return;
    }

    // Device allocations here are sized directly off M/N/K/L (operands, dequantized copies,
    // scale tensors), so a large-enough shape can legitimately exceed device memory. Skip
    // just this benchmark case instead of letting an uncaught std::bad_alloc take down the
    // whole run, matching how the workspace allocation below is handled.
    try {
      this->initialize(state, problem_size, options.verify_mode != VerifyMode::None);
    } catch (std::exception const &e) {
      report_error(state, options, std::string("initialization failed: ") + e.what());
      return;
    }

    {
      auto problem_shape_MNKL = cute::append<4>(problem_size, 1);
      auto [M_cf, N_cf, K_cf, L_cf] = problem_shape_MNKL;
      const int scale_k_cf = cute::ceil_div(K_cf, Base::GROUP_SIZE);
      auto const scale_ext_cf = cutlass::apps::gemm::scale_extents<CollectiveMainloop>(M_cf, N_cf);
      // C is read only when beta != 0, so only then is it rotated.
      this->cache_flush_.initialize(
          options.cache_flush_mode, options.iterations,
          M_cf, N_cf, K_cf, L_cf, scale_k_cf,
          scale_ext_cf.m, scale_ext_cf.n,
          this->operand_A(), this->operand_B(),
          options.beta != 0.f ? this->operand_C() : nullptr,
          this->block_scaleA.get(), this->block_scaleB.get(),
          this->block_A_pad.size(), this->block_B_pad.size(), this->block_C_pad.size());
    }

    apps::gemm::GemmLaunchOptions launch_options;
    launch_options.l = options.l;
    launch_options.alpha = options.alpha;
    launch_options.beta = options.beta;
    // Set fresh by launch() on every call, since cache-flush rotation changes which
    // buffer it points to.
    launch_options.sm_count = hw_info.sm_count;
    launch_options.device_id = hw_info.device_id;
    // An explicit --tile on the config-file line pins the tile the API launches instead of
    // letting it solve for one; unset (all fields negative) by default, which changes
    // nothing here.
    launch_options.tile.wg_m = options.tile_filter.wg_m;
    launch_options.tile.wg_n = options.tile_filter.wg_n;
    launch_options.tile.wg_k = options.tile_filter.wg_k;
    launch_options.tile.sg_m = options.tile_filter.sg_m;
    launch_options.tile.sg_n = options.tile_filter.sg_n;
    launch_options.tile.group_size = options.tile_filter.group_size;
    launch_options.tile_solver = options.tile_solver_choice;
    // The timer waits on the queue either way, and a launch that owns its workspace would
    // wait inside the timed region.
    launch_options.synchronize = false;

    // Allocated once and reused by every launch, so no timed call allocates device memory.
    size_t const workspace_size = apps::gemm::gemm_workspace_size(
        gemm_type.c_str(), options.m, options.n, options.k, launch_options);
    launch_options.workspace_bytes = workspace_size;
    device_memory::allocation<uint8_t> workspace;
    try {
      workspace.reset(workspace_size);
    } catch (std::exception const &e) {
      report_error(state, options, std::string("workspace allocation failed: ") + e.what());
      return;
    }

    std::stringstream extra_label;

    // First launch doubles as the can-this-run check: the API validates the operands and
    // the shape, and reports which configuration the solver picked. D is poisoned first, so a
    // launch that reports success but writes nothing is an error too, not a timed row.
    poison_output();
    std::string chosen_config;
    Status const first_status = launch(options, workspace, launch_options, &chosen_config);
    if (first_status != Status::kSuccess) {
      std::string error = "launch API rejected gemm type '" + gemm_type + "'" +
                          (chosen_config.empty() ? std::string(" (no config compiled for it)")
                                                 : " (config " + chosen_config + ")") +
                          " at this shape: " + status_text(first_status);
      report_error(state, options, error);
      return;
    }
    compat::wait();
    try {
      this->gather_output(problem_size);
    } catch (std::exception const& e) {
      report_error(state, options, std::string("cannot gather D: ") + e.what());
      return;
    }
    if (std::string const unwritten = unwritten_output(); !unwritten.empty()) {
      report_error(state, options,
                   "launch of config " + chosen_config +
                       " returned success but left D unwritten (" + unwritten + ")");
      return;
    }
    extra_label << "config=" << chosen_config << " ";

    // The solver ran on the first launch above. Pin its choice for the timed launches, so the
    // timed region sees the same explicit-tile path a --tile line does and none of the host-side
    // tile selection (events bracket the whole launch call): a row's time is the kernel's time
    // whichever way its tile was chosen.
    if (!options.tile_filter.names_geometry()) {
      auto const chosen = cutlass::benchmark::parse_config_name(chosen_config);
      if (chosen.valid) {
        launch_options.tile.wg_m = chosen.geom.wg_m;
        launch_options.tile.wg_n = chosen.geom.wg_n;
        launch_options.tile.wg_k = chosen.geom.wg_k;
        launch_options.tile.sg_m = chosen.geom.sg_m;
        launch_options.tile.sg_n = chosen.geom.sg_n;
        launch_options.tile.group_size = chosen.geom.group_size;
      }
    }

    if (options.verify_mode != VerifyMode::None) {
      // Verify the output of the launch above against the same tolerance and the same
      // bias/activation fold-in Base::run() checks against, so the two entry points can
      // never quietly disagree about what counts as correct.
      bool passed = cutlass::benchmark::run_verify<ProblemShapeType, ElementCompute,
          typename Base::ElementC, typename Base::ElementOutput,
          typename Base::ElementAccumulator, typename Base::ElementMMAVerify,
          typename Base::LayoutA, typename Base::LayoutB,
          typename Base::LayoutC, typename Base::LayoutD>(
          options.verify_mode, problem_size,
          ElementCompute(options.alpha), ElementCompute(options.beta),
          this->block_A_dq, this->block_B_dq, this->block_C, this->block_D, this->block_ref_D,
          [this](auto& ref, int M, int N, int L) { this->apply_fusion_to_reference(ref, M, N, L); },
          this->tolerance_for_shape(options.k), extra_label);
      if (not passed) {
        report_error(state, options,
                     "verification failed against the reference (config " + chosen_config +
                         "); the mismatches are printed above");
        return;
      }
    }

    Base::set_shape_counters(state, options);
    Base::append_layout_label(extra_label);
    state.SetLabel(extra_label.str());

    auto gflop = Base::gflop_count(options);
    auto mega_bytes_transferred = Base::mega_bytes_moved(options);

    Base::initialize_counters(state);
    for (auto _ : state) {
      state.PauseTiming();
      this->cache_flush_.prepare();
      state.ResumeTiming();

      GPU_Clock timer;
      timer.start();
      Status status = launch(options, workspace, launch_options);
      auto ms_elapsed = timer.milliseconds();
      if (status != Status::kSuccess) {
        report_error(state, options,
                     std::string("launch API failed mid-benchmark: ") + status_text(status));
        return;
      }
      Base::update_counters(state, ms_elapsed);
      state.SetIterationTime(ms_elapsed / 1000);
    }
    auto wall_end = std::chrono::steady_clock::now();
    Base::finalize_counters(state, gflop, mega_bytes_transferred);
    state.counters["execution_time_s"] =
        (std::chrono::duration<double, std::milli>(wall_end - wall_start).count())/1000;
  }

private:
  /// Fails this row with `error`, and says so on stderr as well: the row alone used to be the
  /// only trace (and the console reporter printed a skipped row as a blank, all-zero one).
  void report_error(::benchmark::State& state, const GEMMOptions& options,
                    std::string const& error) const {
    std::cerr << "[gemm-api-bench] ERROR " << gemm_type << " MNKL=" << options.m << "x"
              << options.n << "x" << options.k << "x" << options.l << ": " << error
              << std::endl;
    state.SkipWithError(error.c_str());
  }

  /// `status` in words. GemmUniversalAdapter::can_implement() reports a problem the kernel
  /// cannot run as Status::kInvalid, which cutlassGetStatusString() spells "Invalid status".
  static std::string status_text(Status status) {
    if (status == Status::kInvalid) {
      return "the kernel's can_implement() rejected the problem";
    }
    return cutlassGetStatusString(status);
  }

  /// The D elements unwritten_output() samples: the first, the last and evenly spaced ones
  /// between them, so a launch that skips every tile, or the first or last one, is caught.
  static constexpr std::size_t kOutputSamples = 64;

  /// Fills D with all-ones bytes, a NaN in every floating-point output type, which no finite
  /// inputs produce. Only for those types; anything else is left alone and never checked.
  static constexpr bool kCheckOutputWritten =
      cute::sizeof_bits_v<typename Base::ElementOutput> >= 16;

  void poison_output() {
    if constexpr (kCheckOutputWritten) {
      // What the launch writes: the padded D where the shape has one.
      std::size_t const count = this->block_D_pad.size() ? this->block_D_pad.size()
                                                         : this->block_D.size();
      compat::memset(this->output_D(), 0xFF, count * sizeof(typename Base::ElementOutput));
    }
  }

  /// Which sampled D element still holds the poison poison_output() left in it, or empty.
  std::string unwritten_output() const {
    if constexpr (kCheckOutputWritten) {
      using ElementOutput = typename Base::ElementOutput;
      std::size_t const count = this->block_D.size();
      std::size_t const samples = std::min(count, kOutputSamples);
      std::size_t unwritten = 0;
      std::size_t first_unwritten = 0;
      for (std::size_t s = 0; s < samples; ++s) {
        std::size_t const index = samples == 1 ? 0 : s * (count - 1) / (samples - 1);
        unsigned char bytes[sizeof(ElementOutput)];
        compat::memcpy(bytes, this->block_D.get() + index, sizeof(ElementOutput));
        if (std::all_of(std::begin(bytes), std::end(bytes),
                        [](unsigned char b) { return b == 0xFF; })) {
          if (unwritten++ == 0) {
            first_unwritten = index;
          }
        }
      }
      if (unwritten != 0) {
        return std::to_string(unwritten) + " of " + std::to_string(samples) +
               " sampled elements, the first at index " + std::to_string(first_unwritten) +
               " of " + std::to_string(count);
      }
    }
    return {};
  }

  /// One call to the solver-driven entry point. The scale tensors go along only for the
  /// block-scaled types, which are the ones that allocated them, and the bias only for the
  /// types whose fusion has one; the others must pass null.
  Status launch(const GEMMOptions& options, device_memory::allocation<uint8_t>& workspace,
                apps::gemm::GemmLaunchOptions launch_options,
                std::string* chosen_config = nullptr) {
    void const* scale_a = nullptr;
    void const* scale_b = nullptr;
    if constexpr (is_blocked_scaled<CollectiveMainloop>) {
      scale_a = this->cache_flush_.ptr_SA();
      scale_b = this->cache_flush_.ptr_SB();
    }
    // this->cache_flush_'s C pointer, not a fixed one: it is what rotates (or stays
    // put) between iterations depending on the cache-flush mode.
    launch_options.c = this->cache_flush_.ptr_C();

    return apps::gemm::gemm_launch(gemm_type.c_str(), this->cache_flush_.ptr_A(),
                                this->cache_flush_.ptr_B(),
                                this->output_D(), options.m, options.n, options.k,
                                scale_a, scale_b, this->bias_ptr(), workspace.get(),
                                launch_options, chosen_config);
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

/// The gemm types register_api_type() has been called for, so the driver can check them
/// against what the linked API actually exposes.
inline std::set<std::string>& registered_api_types() {
  static std::set<std::string> instance;
  return instance;
}

/// Registers one benchmark under `gemm_type`, the long name gemm_launch() registers it under
/// (e.g. "GemmBF16_RRR"). A config-file line can name it directly, or name a family
/// (e.g. "gemm") plus `--A=/--B=/--C=/--D=/--ACC=` operand flags that
/// resolve_gemm_type_line() (api_gemm_type_resolver.hpp) resolves to this name before the
/// line ever reaches the registry below. No tile suffix on the name either way: the API
/// picks the tile per shape, or per an explicit --tile on the line. `GemmConfiguration`
/// supplies that type's element types and layouts.
template <class GemmConfiguration>
void register_api_type(std::string const& gemm_type) {
  auto const runner = [gemm_type](::benchmark::State& state, GEMMOptions const& options,
                                  KernelHardwareInfo const& hw_info) {
    ApiBenchmarkRunnerGemm<GemmConfiguration>(gemm_type).run(state, options, hw_info);
  };
  BenchmarkRegistry<GEMMOptions>::Register(gemm_type, runner);
  registered_api_types().insert(gemm_type);
}

}
