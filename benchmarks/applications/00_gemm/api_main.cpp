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
    \brief Driver for the GEMM benchmark that runs through the Xe GEMM launch API.

    Same config-file format and the same type-named lines main.cpp accepts:

        GemmBF16_RRR --m=4096 --n=4096 --k=4096

    but the line is run by cutlass::apps::gemm::gemm_launch(<type>, ...), so the tile comes
    from the API rather than from a config compiled into the benchmark. See the
    benchmarks/config_files/00_gemm/cri/api_*.in files, which hold the same type-named lines
    as the files without the api_ prefix: the API exposes every type this benchmark registers.

    Its own executable (cutlass_benchmarks_gemm_api) because it links cutlass_gemm,
    whose kernels are a slow AOT compile that `ninja all` should not pay for.
*/

#include <iostream>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/command_line.h"

#include "api_benchmark_runner.hpp"
#include "api_gemm_type_resolver.hpp"
#include "tabular_console_reporter.hpp"
#include "gemm/runner/gemm_api.hpp"
#include "gemm/runner/gemm_types.hpp"

using namespace cutlass::apps::gemm;

/// One benchmark per gemm type the launch API exposes, named exactly as the API names it.
///
/// The tile in each configuration below is the type's default tile, but any of its tiles
/// would do: a configuration is here only for the element types, layouts and strides the
/// benchmark allocates and verifies against, all of which every tile of a type shares. The
/// tile that actually runs is the one the API picks for the shape on the line.
///
/// A config-file line names the gemm type registered here either directly, or via a family
/// name plus --A=/--B=/--C=/--D=/--ACC= operand flags that resolve_gemm_type_line()
/// (api_gemm_type_resolver.hpp) resolves to it first -- see kGemmTypeDescriptors there for
/// the element types, layouts and family each one of these corresponds to.
static void register_api_benchmarks() {
  cutlass::benchmark::register_api_type<GemmBF16_RRR<256, 512, 32, 64, 64>>("GemmBF16_RRR");
  cutlass::benchmark::register_api_type<GemmBF16FP32_RRR<512, 256, 32, 64, 64>>(
      "GemmBF16FP32_RRR");
  cutlass::benchmark::register_api_type<GemmStreamKBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmStreamKBF16_RRR");
  cutlass::benchmark::register_api_type<GemmReLUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmReLUBF16_RRR");
  cutlass::benchmark::register_api_type<GemmSiLUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmSiLUBF16_RRR");
  cutlass::benchmark::register_api_type<GemmGELUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmGELUBF16_RRR");
  // The bias types get a real randomly-filled bias vector: the runner allocates one whenever
  // the configuration's fusion has a bias operand, and folds it, plus the activation, into
  // the reference. So these rows are verified against what the epilogue actually computes.
  cutlass::benchmark::register_api_type<GemmBiasBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmBiasBF16_RRR");
  cutlass::benchmark::register_api_type<GemmBiasReLUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmBiasReLUBF16_RRR");
  cutlass::benchmark::register_api_type<GemmBiasSiLUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmBiasSiLUBF16_RRR");
  cutlass::benchmark::register_api_type<GemmBiasGELUBF16_RRR<256, 256, 32, 32, 64>>(
      "GemmBiasGELUBF16_RRR");
  cutlass::benchmark::register_api_type<GemmFP16_RRR<256, 512, 32, 64, 64>>("GemmFP16_RRR");
  cutlass::benchmark::register_api_type<GemmFP16FP32_RRR<512, 256, 32, 64, 64>>(
      "GemmFP16FP32_RRR");
  cutlass::benchmark::register_api_type<GemmFP32_RRR<512, 256, 16, 64, 64>>("GemmFP32_RRR");
  cutlass::benchmark::register_api_type<GemmTF32_RRR<512, 256, 16, 64, 64>>("GemmTF32_RRR");
  cutlass::benchmark::register_api_type<GemmTF32FP32_RRR<512, 256, 16, 64, 64>>(
      "GemmTF32FP32_RRR");
#if (SYCL_INTEL_TARGET == 35)
  cutlass::benchmark::register_api_type<GemmE4M3_RRR<512, 256, 64, 64, 64>>("GemmE4M3_RRR");
  cutlass::benchmark::register_api_type<GemmE4M3FP32_RRR<512, 256, 64, 64, 64>>(
      "GemmE4M3FP32_RRR");
  cutlass::benchmark::register_api_type<GemmE4M3BF16_RRR<512, 256, 128, 64, 64>>(
      "GemmE4M3BF16_RRR");
  cutlass::benchmark::register_api_type<GemmE5M2_RRR<512, 256, 64, 64, 64>>("GemmE5M2_RRR");
  cutlass::benchmark::register_api_type<GemmE5M2FP32_RRR<512, 256, 64, 64, 64>>(
      "GemmE5M2FP32_RRR");
  cutlass::benchmark::register_api_type<GemmE5M2BF16_RRR<512, 256, 128, 64, 64>>(
      "GemmE5M2BF16_RRR");
  cutlass::benchmark::register_api_type<GemmE2M1FP32_RCR<512, 256, 128, 64, 64>>(
      "GemmE2M1FP32_RCR");
  cutlass::benchmark::register_api_type<GemmE2M1BF16_RCR<512, 256, 256, 64, 64>>(
      "GemmE2M1BF16_RCR");
  cutlass::benchmark::register_api_type<GemmW8A8E4M3_RRR<256, 256, 32, 32, 64>>(
      "GemmW8A8E4M3_RRR");
  cutlass::benchmark::register_api_type<GemmW8A8E5M2_RRR<256, 256, 32, 32, 64>>(
      "GemmW8A8E5M2_RRR");
  cutlass::benchmark::register_api_type<GemmMxE4M3_RRR<512, 256, 64, 64, 64>>("GemmMxE4M3_RRR");
  cutlass::benchmark::register_api_type<GemmMxE4M3FP32_RRR<512, 256, 64, 64, 64>>(
      "GemmMxE4M3FP32_RRR");
  cutlass::benchmark::register_api_type<GemmMxE4M3BF16_RRR<512, 256, 128, 64, 64>>(
      "GemmMxE4M3BF16_RRR");
  cutlass::benchmark::register_api_type<GemmMxE4M3ScalarScaleA_RRR<8, 256, 64, 8, 32>>(
      "GemmMxE4M3ScalarScaleA_RRR");
  cutlass::benchmark::register_api_type<GemmMxE5M2_RRR<512, 256, 64, 64, 64>>("GemmMxE5M2_RRR");
  cutlass::benchmark::register_api_type<GemmMxE5M2FP32_RRR<512, 256, 64, 64, 64>>(
      "GemmMxE5M2FP32_RRR");
  cutlass::benchmark::register_api_type<GemmMxE5M2BF16_RRR<512, 256, 128, 64, 64>>(
      "GemmMxE5M2BF16_RRR");
  cutlass::benchmark::register_api_type<GemmMxE5M2ScalarScaleA_RRR<8, 256, 64, 8, 32>>(
      "GemmMxE5M2ScalarScaleA_RRR");
  cutlass::benchmark::register_api_type<GemmMxE5M2ScalarScaleAFP32_RRR<512, 256, 64, 64, 64>>(
      "GemmMxE5M2ScalarScaleAFP32_RRR");
  cutlass::benchmark::register_api_type<GemmMxE2M1_RCR<512, 256, 128, 64, 64>>("GemmMxE2M1_RCR");
  cutlass::benchmark::register_api_type<GemmMxE2M1FP32_RCR<512, 256, 128, 64, 64>>(
      "GemmMxE2M1FP32_RCR");
  cutlass::benchmark::register_api_type<GemmMxE2M1BF16_RCR<512, 256, 256, 64, 64>>(
      "GemmMxE2M1BF16_RCR");
  cutlass::benchmark::register_api_type<GemmMxE2M1ScalarScaleA_RCR<8, 256, 128, 8, 32>>(
      "GemmMxE2M1ScalarScaleA_RCR");
#endif

  // The API is the authority on which types it has; flag anything it gained that has no
  // benchmark here rather than letting it go silently unbenchmarked.
  for (auto const& type : gemm_types()) {
    if (cutlass::benchmark::registered_api_types().count(type) == 0) {
      std::cerr << "[gemm-api-bench] WARNING: the launch API exposes gemm type '" << type
                << "' but no benchmark is registered for it; add one in api_main.cpp.\n";
    }
  }
}

/// `--list_gemm_types`: what the linked API can run, straight from the API itself, plus the
/// family + operand dtype/layout signature a config-file line's --A=/--B=/--C=/--D=/--ACC=
/// flags need to resolve to it.
static void print_api_gemm_types(std::ostream& out) {
  auto const types = gemm_types();
  out << types.size() << " gemm types in this binary:\n";
  for (auto const& type : types) {
    auto const configs = gemm_configs(type.c_str());
    out << '\n' << type;
    if (auto const* desc = cutlass::benchmark::find_gemm_type_descriptor(type)) {
      out << "  [" << desc->family << " --A=" << desc->element_ab << ":row --B="
          << desc->element_ab << ":" << desc->layout_b << " --C=" << desc->element_c
          << ":row --D=" << desc->element_d << ":row --ACC=" << desc->element_acc << "]";
    }
    out << " (" << configs.size() << " tile" << (configs.size() == 1 ? "" : "s")
        << " for the solver to pick from)\n";
    for (auto const& config : configs) {
      auto const parsed = cutlass::benchmark::parse_config_name(config);
      out << "    " << (parsed.valid ? parsed.tile.substr(1) : config) << '\n';
    }
  }
  out << std::endl;
}

int main(int argc, const char** argv) {

  BenchmarkOptions options;

  options.parse(argc, argv);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    std::cout <<
        "GEMM benchmark driven through the Xe GEMM launch API.\n\n"
        "  Each line of the config file names a gemm type -- either a family plus operand\n"
        "  dtype/layout flags (CUTLASS-profile style), or an exact gemm type name -- and a\n"
        "  problem shape; the API picks the tile for that shape and runs it:\n\n"
        "    gemm_bias_silu --A=bf16:row --B=bf16:row --C=fp32:row --D=fp32:row --ACC=fp32 \\\n"
        "        --m=4096 --n=4096 --k=4096\n\n"
        "    GemmBiasSiLUBF16_RRR --m=4096 --n=4096 --k=4096   # equivalent, exact type name\n\n"
        "  --A,--B,--C,--D           Operand dtype[:layout], e.g. bf16:row, e2m1:column.\n"
        "  --ACC                     Accumulator dtype, e.g. fp32.\n"
        "  --m,--n,--k,--l           GEMM problem shape.\n"
        "  --alpha,--beta            Epilogue scalars.\n"
        "  --bm_name=<name>          Benchmark name prefix in the report.\n"
        "  --verify=<0|1|2>          0|none, 1|device (default), 2|host\n\n"
        "Command line options:\n\n"
        "  --list_gemm_types         List the gemm types this binary can run, with their\n"
        "                            family, operand dtypes/layouts, and the tiles the API\n"
        "                            may pick from, then exit.\n"
        << std::endl;
    return 0;
  }

  // --list_gemm_types needs no config file, so handle it before the config-file check.
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--list_gemm_types") {
      print_api_gemm_types(std::cout);
      return 0;
    }
  }

  if (options.config_file.empty()) {
    std::cerr << "Benchmark configuration file not found." << std::endl;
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

  register_api_benchmarks();

  std::string line;
  bool registration_error = false;
  while (std::getline(file, line)) {
    if (!line.empty() && line.find("#") != 0) {
      if (register_benchmarks<cutlass::benchmark::GEMMOptions>(
              cutlass::benchmark::resolve_gemm_type_line(line)) != 0) {
        registration_error = true;
      }
    }
  }
  file.close();

  if (registration_error) {
    return -1;
  }

  int argc_bm = 0;
  ::benchmark::SetDefaultTimeUnit(::benchmark::kMillisecond);
  ::benchmark::Initialize(&argc_bm, nullptr);

  cutlass::benchmark::TabularConsoleReporter reporter;
  ::benchmark::RunSpecifiedBenchmarks(&reporter);
  ::benchmark::Shutdown();

  return 0;
}
