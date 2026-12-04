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
  \file benchmarks/atoms/conv1d/conv1d_atom_main.cpp
  \brief Entry point for the conv1d atom benchmark.

  Usage:
    cutlass_benchmarks_conv1d_atom_xe --config_file=<path/to/atom_bf16.in>

  One benchmark invocation per non-comment line, each starting with the config tag:

    Conv1dConfig_BF16_FP32 --conv_width=4 --pos_per_tile=1 ...
    Conv1dConfig_BF16_FP32 --conv_width=4 --pos_per_tile=8 ...

  See conv1d_atom_benchmark_options.hpp for the flag list.
*/

#include <fstream>
#include <iostream>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/command_line.h"

// Only the options type is needed here; the runner lives in its own TU.
#include "conv1d_atom_benchmark_options.hpp"

// Defined in conv1d_atom_benchmarks_bf16.cpp (compiled into conv1d_atom_lib).
void register_conv1d_atom_benchmarks_bf16();

int main(int argc, const char** argv) {

  BenchmarkOptions options;
  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }

  if (options.config_file.empty()) {
    std::cerr << "Benchmark configuration file not specified." << std::endl;
    options.error = true;
  }

  if (options.error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  std::ifstream file(options.config_file);
  if (!file.is_open()) {
    std::cerr << "Failed to open configuration file: " << options.config_file << std::endl;
    return 1;
  }

  register_conv1d_atom_benchmarks_bf16();

  // A line that fails to register is an error, not a skip.
  std::string line;
  bool registration_error = false;
  while (std::getline(file, line)) {
    if (!line.empty() && line.find('#') != 0) {
      if (register_benchmarks<cutlass::benchmark::conv1d::Conv1dAtomBenchmarkOptions>(line) != 0) {
        registration_error = true;
      }
    }
  }
  file.close();

  if (registration_error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  int argc_bm = 0;
  ::benchmark::SetDefaultTimeUnit(::benchmark::kMillisecond);
  ::benchmark::Initialize(&argc_bm, nullptr);
  ::benchmark::RunSpecifiedBenchmarks();
  ::benchmark::Shutdown();

  return 0;
}
