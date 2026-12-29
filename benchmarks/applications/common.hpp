/***************************************************************************************************
 * Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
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

#pragma once

#include <benchmark/benchmark.h>
#include <iostream>
#include <sstream>
#include <fstream>

#ifndef ITERATIONS
#define ITERATIONS (5)
#define CUTLASS_WARMUP_DEFAULT_ITERATIONS (2)
#define CUTLASS_BENCHMARK_DEFAULT_ITERATIONS (5)
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/sycl_tensor_fill.h"
#include "cutlass/util/initialize_block.hpp"

namespace cutlass {
  static inline std::size_t get_llc_size() {
    #if defined(CUTLASS_ENABLE_SYCL)
      return compat::get_default_queue().get_device().get_info<sycl::info::device::global_mem_cache_size>();   
    #else
      cudaDeviceProp prop_struct;
      auto result = cudaGetDeviceProperties(&prop_struct, 0);
      if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
      }
      return static_cast<std::size_t>(prop_struct.l2CacheSize);
    #endif
  }


namespace benchmark {

  template <class, class, class> class convert_dtype_name;
  // kernel name of the blocked-scaled dequantize in 00_gemm; at namespace scope because a
  // name nested in a still-incomplete class template cannot be put in the integration header
  template <class...> class apply_scale_name;
  // kernel name of the pitch repack (tight <-> padded rows) in the 00_gemm API runner
  template <class...> class repack_pitch_name;

  template <typename SrcT, typename DstT, typename Runner>
  static inline void convert_dtype(const SrcT* d_src, DstT* d_dst, size_t size) {
    compat::get_default_queue().parallel_for<convert_dtype_name<SrcT, DstT, Runner>>(size, [=](auto indx) {
      if constexpr (cute::sizeof_bits_v<SrcT> < 8) {
        d_dst[indx] = static_cast<DstT>(cute::subbyte_iterator<const SrcT>(d_src)[indx].get());
      } else {
        d_dst[indx] = static_cast<DstT>(d_src[indx]);
      }
    }).wait();
  }

  template <typename SrcT, typename DstT, typename Runner>
  static inline void convert_dtype(const cutlass::DeviceAllocation<SrcT>& src, cutlass::DeviceAllocation<DstT>& dst) {
    convert_dtype<SrcT, DstT, Runner>(src.get(), dst.get(), src.size());
  }

#if defined(CUTLASS_ENABLE_SYCL)
  // Bytes clean_l2 reads before every timed launch: several times the CRI and BMG L2, and
  // the same as the serving framework's benchmark clean_l2. A part with a larger L2 needs more.
  constexpr std::size_t kL2CleanBytes = std::size_t(512) << 20;

  class clean_l2_name;

  // The cache step before every timed launch, run outside the timed sample: read
  // kL2CleanBytes on `queue` and wait. Reading more than L2 evicts the launch's
  // inputs and state, and the previous launch's dirty lines are written back during
  // this read rather than inside the next launch, so each launch starts cold with a
  // clean L2. Nothing is written: the store needs a value the zeroed buffer cannot
  // hold, and only keeps the loads alive. One buffer per process (inline, not static).
  inline void clean_l2(sycl::queue& queue) {
    using Vec = sycl::uint4;
    static cutlass::DeviceAllocation<uint8_t> buffer(kL2CleanBytes);
    static bool const zeroed = (queue.memset(buffer.get(), 0, kL2CleanBytes).wait(), true);
    (void)zeroed;
    Vec const* src = reinterpret_cast<Vec const*>(buffer.get());
    uint32_t* sink = reinterpret_cast<uint32_t*>(buffer.get());
    queue.parallel_for<clean_l2_name>(sycl::range<1>(kL2CleanBytes / sizeof(Vec)), [=](sycl::id<1> i) {
      Vec const v = src[i];
      if ((v.x() & v.y() & v.z() & v.w()) == 0xffffffffu) {
        sink[0] = 0;
      }
    }).wait();
  }
#endif

  template<typename Options>
  class BenchmarkRegistry {
    using BM_Lambda = std::function<void(::benchmark::State& state, Options const&, cutlass::KernelHardwareInfo const &)>;
    std::map<const std::string, BM_Lambda> benchmarks;

    static BenchmarkRegistry& get_instance() {
      static BenchmarkRegistry runner;
      return runner;
    }

    BenchmarkRegistry() = default;
  public:
    BenchmarkRegistry(BenchmarkRegistry const&) = delete;
    void operator=(BenchmarkRegistry const&) = delete;

    static auto const& get_benchmark(std::string const& name) {
      auto& benchs = get_instance().benchmarks;
      auto it = benchs.find(name);
      if (it == benchs.end()) {
        std::stringstream message;
        message << "Benchmark not found: " << name;
        throw std::runtime_error(message.str());
      }
      return it->second;
    }

    static void Register(std::string const& key, BM_Lambda const func) {
      auto& benchs = get_instance().benchmarks;
      if (benchs.find(key) == benchs.end()) {
        benchs.insert(std::make_pair(key, func));
      } else {
        std::cerr << "Benchmark " << key << " duplicated." << std::endl;
      }
    }
  };
} // namespace benchmark
} // namespace cutlass



///////////////////////////////////////////////////////////////////////////////////////////////////

// Command line options parsing
struct BenchmarkOptions {

  bool help;
  bool error;
  std::string config_file;

  BenchmarkOptions():
          help(false),
          error(false)
  { }

  // Parses the command line
  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);

    if (cmd.check_cmd_line_flag("help")) {
      help = true;
      return;
    }

    cmd.get_cmd_line_argument("config_file", config_file);
  }

  /// Prints the usage statement.
  std::ostream & print_usage(std::ostream &out) const {

    out << "Benchmark\n\n"
        << "Options:\n\n"
        << "  --config_file=/path/to/config_file.in\n\n";

    return out;
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////

// Per-line iteration count: use options.iterations when the options type exposes
// it (e.g. MoEBenchmarkOptions, configurable via --iterations=N in the .in line),
// otherwise fall back to the ITERATIONS macro. Keeps apps whose options lack the
// field compiling unchanged.
template <typename T>
inline auto bench_iterations(T const &o, int) -> decltype(o.iterations) {
  return o.iterations;
}
template <typename T>
inline int bench_iterations(T const &, long) { return ITERATIONS; }

template <typename BenchOptions>
auto benchmark_main(int argc, const char **argv) -> int {
  BenchOptions options;

  options.parse(argc, argv);

  if (options.error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  cutlass::KernelHardwareInfo hw_info;
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
  const auto benchmark_config = argv[0];
  auto runner = cutlass::benchmark::BenchmarkRegistry<BenchOptions>::get_benchmark(benchmark_config);

  std::stringstream benchmark_name;
  benchmark_name << benchmark_config << "/" << options.benchmark_name();
  // Fixed iteration count (per-line --iterations, else the ITERATIONS default).
  // Iterations() and MinTime() are mutually exclusive in Google Benchmark, so we
  // set only Iterations().
  const int bench_iters = bench_iterations(options, 0);
  ::benchmark::RegisterBenchmark(benchmark_name.str(), runner, options, hw_info)
      ->UseManualTime()->Iterations(bench_iters);

  return 0;
}


template <typename BenchOptions>
int register_benchmarks(std::string line) {
  // Split the line into arguments
  std::istringstream iss(line);
  std::vector<std::string> args;
  std::string arg;

  while (iss >> arg) {
    args.push_back(arg);
  }

  // Prepare argc and argv for secondary_main
  int line_argc = static_cast<int>(args.size());
  std::vector<const char*> line_argv(line_argc);

  for (int i = 0; i < line_argc; ++i) {
    line_argv[i] = args[i].c_str();
  }

  // Call the secondary main function with the parsed arguments
  return benchmark_main<BenchOptions>(line_argc, line_argv.data());
}
