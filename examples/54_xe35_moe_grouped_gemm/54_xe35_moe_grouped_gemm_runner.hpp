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
    \brief Shared driver for the MoE grouped-GEMM example: builds one problem's
           inputs, launches moe_gemm_launch<Dtype> some number of times under a
           timer, optionally verifies the last launch, and reports GFLOP/s and
           memory bandwidth. One of these per dtype is built; each .cpp just
           names a Dtype and calls run_moe_example<Dtype>().

    Usage:
      54_xe35_moe_grouped_gemm_bf16 --num_experts=32 --total_rows=16384 --n=4096 --k=4096
      54_xe35_moe_grouped_gemm_bf16 --rows_per_expert=300,0,1,4096 --n=4096 --k=4096 --iterations=50
*/
#pragma once

#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include <cute/numeric/numeric_types.hpp>
#include <cute/util/compat.hpp>

#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/command_line.h"

#include "54_xe35_moe_grouped_gemm_inputs.hpp"
#include "54_xe35_moe_grouped_gemm_kernels.hpp"
#include "54_xe35_moe_grouped_gemm_verify.hpp"

namespace cutlass::moe::example {

///////////////////////////////////////////////////////////////////////////////////////////////////

struct Options {
  bool help = false;

  int num_experts = 32;
  int64_t total_rows = 16384;
  std::vector<int> rows_per_expert;  // when given: these row counts, one per expert, instead of a routed split
  int n = 4096;
  int k = 4096;
  int iterations = 20;
  int verify = 1;
  uint64_t seed = 2023;
  int decode_plan = 1;
  int work_stealing = -1;

  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);

    if (cmd.check_cmd_line_flag("help")) {
      help = true;
      return;
    }

    cmd.get_cmd_line_argument("num_experts", num_experts, 32);
    cmd.get_cmd_line_argument("total_rows", total_rows, int64_t(16384));
    cmd.get_cmd_line_arguments("rows_per_expert", rows_per_expert);
    cmd.get_cmd_line_argument("n", n, 4096);
    cmd.get_cmd_line_argument("k", k, 4096);
    cmd.get_cmd_line_argument("iterations", iterations, 20);
    cmd.get_cmd_line_argument("verify", verify, 1);
    cmd.get_cmd_line_argument("seed", seed, uint64_t(2023));
    cmd.get_cmd_line_argument("decode_plan", decode_plan, 1);
    cmd.get_cmd_line_argument("work_stealing", work_stealing, -1);
  }

  std::ostream &print_usage(std::ostream &out) const {
    out << "MoE grouped-GEMM example\n\n"
        << "Options:\n\n"
        << "  --help                         Display this usage statement\n"
        << "  --num_experts=<int>            Number of experts (default: 32)\n"
        << "  --total_rows=<int>             Rows routed over the experts, skewed like a real router (default: 16384)\n"
        << "  --rows_per_expert=<int,...>    Each expert's row count instead of a routed split; sets the expert count\n"
        << "  --n=<int>                      N (default: 4096)\n"
        << "  --k=<int>                      K (default: 4096)\n"
        << "  --iterations=<int>             Timed launches to average (default: 20)\n"
        << "  --verify=<0|1>                 Check the last launch against a device reference (default: 1)\n"
        << "  --seed=<uint64>                 Random seed for operands and scales (default: 2023)\n"
        << "  --decode_plan=<0|1>            Find each tile's expert from a plan in SLM; 0: scan the row counts (default: 1)\n"
        << "  --work_stealing=<-1|0|1>       Claim tiles atomically instead of the grid stride; -1: on for prefill shapes (default: -1)\n";
    return out;
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

// GFLOP/s and memory bandwidth for one problem shape. FLOPs are ragged-aware
// (2 * sum_e(rows_e * N * K)); bytes come from sizeof_bits, so a 4-bit operand
// (e2m1, int4) is not charged a whole byte per element, plus the logical
// (unpadded) scale grids for a scaled Dtype.
template <class Dtype>
void report(MoeExampleInputs<Dtype> const &inputs, double runtime_ms) {
  using ElementA = typename Dtype::ElementA;
  using ElementB = typename Dtype::ElementB;
  using ElementD = typename Dtype::ElementD;

  const double runtime_s = runtime_ms / 1000.0;

  int64_t total_rows = 0;
  uint64_t fmas = 0;
  for (int rows : inputs.counts_host) {
    total_rows += rows;
    fmas += uint64_t(rows) * uint64_t(inputs.N) * uint64_t(inputs.K);
  }
  const double flop = double(uint64_t(2) * fmas);

  const uint64_t a_bytes = uint64_t(total_rows) * uint64_t(inputs.K) *
                            cute::sizeof_bits_v<ElementA> / 8;
  const uint64_t b_bytes = uint64_t(inputs.num_experts) * uint64_t(inputs.N) *
                            uint64_t(inputs.K) * cute::sizeof_bits_v<ElementB> / 8;
  const uint64_t d_bytes = uint64_t(total_rows) * uint64_t(inputs.N) *
                            cute::sizeof_bits_v<ElementD> / 8;
  double scale_bytes = 0.0;
  if constexpr (Dtype::scale_kind != ScaleKind::kPlain) {
    scale_bytes = double(inputs.per_token_scale_host.size() + inputs.experts_scale_host.size()) *
                  double(cute::sizeof_bits_v<ScaleStoreFor<Dtype>>) / 8.0;
  }
  const double bytes = double(a_bytes + b_bytes + d_bytes) + scale_bytes;

  std::cout << "  Avg runtime : " << runtime_ms << " ms\n"
            << "  GFLOPS      : " << (flop / 1.0e9) / runtime_s << "\n"
            << "  Memory BW   : " << bytes / 1024 / 1024 / 1024 / runtime_s << " GiB/s\n";
}

// Builds one problem, launches it `iterations` times under a timer, verifies
// the last launch if asked, and reports. Returns false only on a verification
// failure (an allocation or launch exception propagates to the caller).
template <class Dtype>
bool run_one(sycl::queue &queue, std::vector<int> const &counts, int N, int K,
             int iterations, bool verify, uint64_t seed, bool decode_plan, int work_stealing) {
  MoeExampleInputs<Dtype> inputs;
  MoeGemmArguments arguments = inputs.build(queue, counts, N, K, seed);
  arguments.use_decode_plan = decode_plan;
  arguments.work_stealing = work_stealing < 0 ? moe_gemm_wants_work_stealing<Dtype>(counts, N, K)
                                              : work_stealing != 0;

  GPU_Clock timer;
  timer.start();
  for (int i = 0; i < iterations; ++i) {
    // GPU_Clock sums the profiled events registered here: an unregistered launch times as 0 ms.
    sycl::event launch = moe_gemm_launch<Dtype>(queue, arguments);
    EventManager::getInstance().addEvent(launch);
    launch.wait();
  }
  const double runtime_ms = double(timer.milliseconds()) / iterations;

  std::cout << "  num_experts : " << inputs.num_experts << "\n"
            << "  N           : " << N << "\n"
            << "  K           : " << K << "\n"
            << "  schedule    : " << (arguments.work_stealing ? "work stealing" : "grid stride") << "\n";
  report<Dtype>(inputs, runtime_ms);

  if (!verify) {
    return true;
  }
  const bool passed = verify_moe_output<Dtype>(inputs);
  if (!passed) {
    std::cout << "\nFailed accuracy verification :(\n";
  }
  return passed;
}

// Parses argv, builds the row-count distribution, and runs one problem.
// Returns a process exit code.
template <class Dtype>
int run_moe_example(int argc, char const **argv, char const *dtype_name) {
  Options options;
  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }
  if (options.iterations < 1) {
    std::cerr << "Error: --iterations must be >= 1.\n";
    return -1;
  }
  std::vector<int> counts = options.rows_per_expert;
  if (counts.empty()) {
    if (options.num_experts <= 0) {
      std::cerr << "Error: --num_experts must be > 0.\n";
      return -1;
    }
    counts = routed_row_counts(options.num_experts, options.total_rows, options.seed);
  }

  std::cout << "MoE grouped GEMM, dtype " << dtype_name << ", " << counts.size() << " experts\n";

  bool passed = true;
  try {
    sycl::queue queue = compat::get_default_queue();
    passed = run_one<Dtype>(queue, counts, options.n, options.k, options.iterations,
                             options.verify != 0, options.seed, options.decode_plan != 0, options.work_stealing);
  } catch (std::exception const &e) {
    std::cerr << "\nError: " << e.what() << std::endl;
    return 1;
  }
  return passed ? 0 : 1;
}

} // namespace cutlass::moe::example
