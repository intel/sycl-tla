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
/*!
  \file benchmarks/atoms/conv1d/conv1d_atom_benchmark_runner.hpp
  \brief Google Benchmark layer for the conv1d atom: conv1d_atom_kernel.hpp, block2D
         copies plus cute::conv1d_dw over a flat padded [tokens, channels] surface.

  The benchmark of the CuTe conv1d atom on its own, with no GDN code. Cost models,
  oracle and timing core:

    gflop        2 * num_tokens * conv_dim * W, the convolution proper.
    mbytes       the atom's compulsory traffic, the W-1 halo rows counted once.
    conv_mbytes  conv channels read once and written once, taps read once.

  Timing: GPU_Clock, UseManualTime()/SetIterationTime(), L2 cleaned before every
  launch, the trimmed mean with best and worst removed, and the kMinPlausibleMs guard
  against a profiling interceptor that zeroes the timestamps.
*/

#pragma once

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/GPU_Clock.hpp"

#include "../../applications/common.hpp"

#include "conv1d_atom_benchmark_options.hpp"
#include "conv1d_atom_kernel.hpp"

namespace cutlass::benchmark::conv1d {

template <typename T>
struct BenchmarkRunnerConv1dAtom {

  /* In-order, and profiling-enabled under CUTLASS_SYCL_PROFILING_ENABLED, which is
   * what GPU_Clock reads. */
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  sycl::queue queue{sycl::property_list{sycl::property::queue::in_order(),
                                        sycl::property::queue::enable_profiling()}};
#else
  sycl::queue queue{sycl::property::queue::in_order()};
#endif

  /* x_padded is [(W-1) + num_tokens, conv_dim]: the leading W-1 rows are the conv
   * history, so every tile is one in-bounds block2D load. */
  cutlass::DeviceAllocation<T> d_x_padded;
  /* TAP-MAJOR [W, conv_dim]: cute::conv1d_dw wants all W taps of a channel in one
   * lane's fragment, which a channel-major surface cannot deliver from a block2D load. */
  cutlass::DeviceAllocation<T> d_w_tap_major;
  cutlass::DeviceAllocation<T> d_y;

  std::vector<T> h_x_padded, h_w_tap_major;

  int  num_tokens    = 0;
  int  conv_dim      = 0;
  int  conv_width    = 0;
  int  pos_per_tile  = 1;
  int  blocks_per_sg = 1;
  bool apply_act     = true;

  // =========================================================================
  // Cost models
  // =========================================================================

  /// One MAC per (token, channel, tap), in Gflop.
  double flop_estimate() const {
    return 2.0 * double(num_tokens) * double(conv_dim) * double(conv_width) / 1.0e9;
  }

  /// Conv-channel-only compulsory traffic, in MB.
  double conv_bytes_estimate() const {
    const double e = double(sizeof(T));
    const double io   = 2.0 * double(num_tokens) * double(conv_dim) * e;
    const double taps = double(conv_width) * double(conv_dim) * e;
    return (io + taps) / 1.0e6;
  }

  /* Compulsory traffic, in MB, the halo counted ONCE: the re-read of the W-1 overlap
   * rows by the next tile is L2/L3 traffic, not DRAM. */
  double dram_bytes_estimate() const {
    const double e = double(sizeof(T));
    const double src = double(num_tokens + conv_width - 1) * double(conv_dim) * e;
    const double dst = double(num_tokens) * double(conv_dim) * e;
    const double wgt = double(conv_width) * double(conv_dim) * e;
    return (src + dst + wgt) / 1.0e6;
  }

  /// Subgroup instances launched, exact from the grid.
  double sg_launches() const {
    const double chan_sgs = double(conv_dim) / (32.0 * double(blocks_per_sg));
    const double tok_wgs  = double(num_tokens) / double(pos_per_tile);
    return chan_sgs * tok_wgs;
  }

  // =========================================================================
  // Setup, launch, verification
  // =========================================================================

  void setup() {
    const int src_rows = (conv_width - 1) + num_tokens;
    const size_t src_n = size_t(src_rows)   * size_t(conv_dim);
    const size_t wgt_n = size_t(conv_width) * size_t(conv_dim);
    const size_t dst_n = size_t(num_tokens) * size_t(conv_dim);

    d_x_padded.reset(src_n);
    d_w_tap_major.reset(wgt_n);
    d_y.reset(dst_n);

    /* x in [-1, 1] and taps in [-0.5, 0.5], so the silu argument does not saturate.
     * A saturated silu would make every output 0 or x, and then a wrong channel
     * mapping could pass verification. */
    h_x_padded.resize(src_n);
    h_w_tap_major.resize(wgt_n);
    std::mt19937 gen(kFillSeed);
    std::uniform_real_distribution<float> dx(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dw(-0.5f, 0.5f);
    for (size_t i = 0; i < src_n; ++i) h_x_padded[i]    = static_cast<T>(dx(gen));
    for (size_t i = 0; i < wgt_n; ++i) h_w_tap_major[i] = static_cast<T>(dw(gen));

    d_x_padded.copy_from_host(h_x_padded.data(), src_n);
    d_w_tap_major.copy_from_host(h_w_tap_major.data(), wgt_n);
    // Poisoned rather than zeroed: a tile the kernel fails to write shows up as a mismatch.
    std::vector<T> poison(dst_n, static_cast<T>(-99.0f));
    d_y.copy_from_host(poison.data(), dst_n);
  }

  cutlass::Status launch() {
    return conv1d_atom_dispatch<T>(conv_width, pos_per_tile, blocks_per_sg, queue,
                                   d_x_padded.get(), d_w_tap_major.get(), d_y.get(),
                                   num_tokens, conv_dim, apply_act);
  }

  /// Host oracle: y[t,c] = act(sum_i x_padded[t+i,c] * w[i,c]).
  bool verify() {
    const size_t dst_n = size_t(num_tokens) * size_t(conv_dim);
    std::vector<T> dev_y(dst_n);
    d_y.copy_to_host(dev_y.data(), dst_n);

    size_t mismatches = 0;
    float max_abs_diff = 0.0f;
    for (int t = 0; t < num_tokens; ++t) {
      for (int c = 0; c < conv_dim; ++c) {
        float acc = 0.0f;
        for (int i = 0; i < conv_width; ++i) {
          acc += float(h_x_padded[size_t(t + i) * conv_dim + c]) *
                 float(h_w_tap_major[size_t(i) * conv_dim + c]);
        }
        if (apply_act) acc = acc / (1.0f + std::exp(-acc));
        const float ref = float(static_cast<T>(acc));
        const float dev = float(dev_y[size_t(t) * conv_dim + c]);
        const float diff = std::fabs(dev - ref);
        if (!(diff <= kVerifyRtol + kVerifyRtol * std::fabs(ref))) ++mismatches;
        if (std::isfinite(diff)) max_abs_diff = std::max(max_abs_diff, diff);
      }
    }
    std::cout << "[verify] [conv1d atom] y  max_abs_diff=" << max_abs_diff
              << "  mismatches=" << mismatches << "/" << dst_n << "\n";
    return mismatches == 0;
  }

  // =========================================================================
  // Google Benchmark integration
  // =========================================================================

  void run(::benchmark::State& state, const Conv1dAtomBenchmarkOptions& opts,
           const cutlass::KernelHardwareInfo& hw_info) {
    conv_width    = opts.conv_width;
    conv_dim      = opts.conv_dim();
    num_tokens    = opts.num_tokens();
    pos_per_tile  = opts.pos_per_tile;
    blocks_per_sg = opts.blocks_per_sg;
    apply_act     = (opts.activation != 0);
    setup();
    // Unused: the convolution never touches XMX, so there is no XMX roof to report.
    (void)hw_info;

    // Drain setup off the default queue: SYCLTimer::start() waits on it internally.
    compat::get_default_queue().wait();
    queue.wait_and_throw();

    state.counters["batch"]         = opts.batch;
    state.counters["num_v_heads"]   = opts.num_v_heads;
    state.counters["num_k_heads"]   = opts.num_k_heads;
    state.counters["head_k_dim"]    = opts.head_k_dim;
    state.counters["head_v_dim"]    = opts.head_v_dim;
    state.counters["seq_len"]       = opts.seq_len;
    state.counters["conv_width"]    = conv_width;
    state.counters["num_tokens"]    = num_tokens;
    state.counters["conv_dim"]      = conv_dim;
    state.counters["pos_per_tile"]  = pos_per_tile;
    state.counters["blocks_per_sg"] = blocks_per_sg;
    state.counters["activation"]    = opts.activation;

    initialize_timing_counters(state);

    const double gflop   = flop_estimate();
    const double mbytes  = dram_bytes_estimate();
    const double conv_mb = conv_bytes_estimate();
    const double sgs     = sg_launches();

    state.counters["gflop"]          = gflop;
    state.counters["mbytes"]         = mbytes;
    state.counters["conv_mbytes"]    = conv_mb;
    state.counters["macs_per_token"] = double(conv_dim) * double(conv_width);
    state.counters["sg_launches"]    = sgs;
    state.counters["inst_count"]     = opts.inst_count;
    // Published only when --inst_count is supplied; 0 means "not supplied".
    state.counters["instr_per_token"] =
        (opts.inst_count > 0) ? (double(opts.inst_count) * sgs / double(num_tokens)) : 0.0;

    bool verify_pending = opts.verify;

    for (auto _ : state) {
      state.PauseTiming();
      cutlass::benchmark::clean_l2(queue);
      state.ResumeTiming();

      GPU_Clock timer;
      timer.start();
      auto status = launch();
      queue.wait_and_throw();
      double ms_elapsed = timer.milliseconds();

      if (status != cutlass::Status::kSuccess) {
        // Finalize first, or the best/worst sentinels leak into the report.
        finalize_timing_counters(state, gflop, mbytes, conv_mb);
        state.SkipWithError("conv1d atom launch failed");
        return;
      }

      if (verify_pending) {
        // Iteration 0 only, paused so the host oracle stays out of the accounting.
        state.PauseTiming();
        const bool passed = verify();
        state.ResumeTiming();
        if (!passed) {
          state.SkipWithError("conv1d atom host verification failed");
          return;
        }
        verify_pending = false;
      }

      update_timing_counters(state, ms_elapsed);
      state.SetIterationTime(ms_elapsed / 1000.0);
    }

    finalize_timing_counters(state, gflop, mbytes, conv_mb);
  }

 private:
  /// Floor below which a reported latency is an artifact rather than a measurement.
  static constexpr double kMinPlausibleMs = 1e-3;

  /* bf16 output of an fp32 accumulation over W taps: one bf16 ulp is 1/128 relative,
   * and the silu adds a rounding of its own, so 1/64 is the bound. */
  static constexpr float kVerifyRtol = 1.0f / 64.0f;

  /// Fixed: --verify compares against a host oracle over the same host buffers.
  static constexpr unsigned kFillSeed = 0xC0FFEEu;

  static void initialize_timing_counters(::benchmark::State& state) {
    state.counters["total_runtime_ms"] = 0.0;
    state.counters["avg_runtime_ms"]   = 0.0;
    state.counters["best_runtime_ms"]  = std::numeric_limits<double>::max();
    state.counters["worst_runtime_ms"] = std::numeric_limits<double>::lowest();
  }

  static void update_timing_counters(::benchmark::State& state, double ms) {
    state.PauseTiming();
    state.counters["total_runtime_ms"] += ms;
    state.counters["best_runtime_ms"]  = std::min<double>(state.counters["best_runtime_ms"],  ms);
    state.counters["worst_runtime_ms"] = std::max<double>(state.counters["worst_runtime_ms"], ms);
    state.ResumeTiming();
  }

  static void finalize_timing_counters(::benchmark::State& state, double gflop, double mbytes,
                                       double conv_mb) {
    const auto iters = static_cast<double>(state.iterations());
    // Trimmed mean: remove best + worst once there are enough iterations.
    double denom = (iters > 2) ? (iters - 2) : iters;
    double trimmed_total = state.counters["total_runtime_ms"] - state.counters["best_runtime_ms"] -
                           state.counters["worst_runtime_ms"];
    if (iters <= 2) trimmed_total = state.counters["total_runtime_ms"];
    state.counters["avg_runtime_ms"] = (denom > 0.0) ? (trimmed_total / denom) : 0.0;

    const double avg  = state.counters["avg_runtime_ms"];
    const double best = state.counters["best_runtime_ms"];
    const bool valid = std::isfinite(avg) && avg > kMinPlausibleMs && std::isfinite(best) &&
                       best > kMinPlausibleMs;
    state.counters["timing_valid"] = valid ? 1.0 : 0.0;

    if (!valid) {
      // Clear the sentinels too: an untimed run reports 1.8e308 / -1.8e308.
      for (auto* c : {"avg_runtime_ms", "best_runtime_ms", "worst_runtime_ms", "total_runtime_ms",
                      "avg_tflops", "avg_throughput", "best_bandwidth", "conv_gbs"}) {
        state.counters[c] = 0.0;
      }
      std::fprintf(stderr,
                   "[conv1d atom] device timing unusable (avg=%g ms, best=%g ms): the SYCL "
                   "event timestamps came back below %g ms. Usual cause is a Level Zero "
                   "profiling interceptor -- `unitrace -d` zeroes them. Divide the "
                   "interceptor's own device time into gflop=%.4f / mbytes=%.1f.\n",
                   avg, best, kMinPlausibleMs, gflop, mbytes);
      return;
    }

    state.counters["avg_tflops"]     = gflop / avg;
    state.counters["avg_throughput"] = mbytes / avg;
    state.counters["best_bandwidth"] = mbytes / best;
    state.counters["conv_gbs"]       = conv_mb / avg;
  }
};

}  // namespace cutlass::benchmark::conv1d

#define CUTLASS_CONV1D_ATOM_BENCHMARK(F)                                                         \
  cutlass::benchmark::BenchmarkRegistry<                                                         \
      cutlass::benchmark::conv1d::Conv1dAtomBenchmarkOptions>::Register(#F, &F##_func)

#define CUTLASS_CREATE_CONV1D_ATOM_BENCHMARK(F)                                                  \
  static void F##_func(::benchmark::State& state,                                                \
                       cutlass::benchmark::conv1d::Conv1dAtomBenchmarkOptions const& options,    \
                       cutlass::KernelHardwareInfo const& hw_info) {                             \
    auto bench = cutlass::benchmark::conv1d::BenchmarkRunnerConv1dAtom<typename F::ElementT>();  \
    bench.run(state, options, hw_info);                                                          \
  }
