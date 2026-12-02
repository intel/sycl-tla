# Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
# Copyright (C) 2025 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Pass these configuration files for the CI

# The Xe GEMM launch API's headers are included as "gemm/runner/...", relative
# to applications/.
set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)

set(CONFIG_FILE_BMG_SMALL --config_file=${CUTLASS_DIR}/benchmarks/config_files/00_gemm/bmg/small.in)
set(GEMM_CONFIG_ARGS CONFIG_FILE_BMG_SMALL)

cutlass_benchmark_add_suite(cutlass_benchmarks_gemm)

if(CUTLASS_ENABLE_SYCL)

if(SYCL_INTEL_TARGET)

# ---------------------------------------------------------------------------
# GEMM benchmark, dispatched through the Xe GEMM launch API: a config line
# names a gemm type (by its short alias) and cutlass::apps::gemm::gemm_launch()
# picks the tile for the shape (applications/gemm) unless the line pins one
# with --tile=/--group_size=. This replaced the old per-type
# (benchmarks_sycl_*.cpp) benchmark, which duplicated the same coverage
# through compile-time-named configs; the launch API is now the only 00_gemm
# SYCL benchmark, so it takes over the cutlass_benchmarks_gemm_sycl name and
# is built by `ninja all` like that target was — accepting the cost of
# linking cutlass_gemm (187 AOT kernel instantiations) on every default
# build, so nothing else has to change to keep finding this binary.
# ---------------------------------------------------------------------------
if(TARGET cutlass_gemm)
  cutlass_benchmark_add_executable(
      cutlass_benchmarks_gemm_sycl
      api_main.cpp
      SUITE cutlass_benchmarks_gemm
      LIBRARIES cutlass_gemm
      TEST_COMMAND_OPTIONS
      ${GEMM_CONFIG_ARGS}
  )
endif()

else()
cutlass_benchmark_add_executable(
    cutlass_benchmarks_gemm_sycl
    main.cpp
    SUITE cutlass_benchmarks_gemm
)
endif()

# Use the SYCL target passed via -DDPCPP_SYCL_TARGET as the default benchmark
# name, so benchmark output is tagged with the target without needing --bm_name.
target_compile_definitions(cutlass_benchmarks_gemm_sycl
    PRIVATE CUTLASS_BENCHMARK_SYCL_TARGET="${DPCPP_SYCL_TARGET}")
# Keep the API target name used by benchmark configs and external runners while
# retaining the suite's existing SYCL target name internally.
add_custom_target(cutlass_benchmarks_gemm_api
  DEPENDS cutlass_benchmarks_gemm_sycl)

else()

cutlass_benchmark_add_executable(
    cutlass_benchmarks_gemm_cuda
    main.cu
    SUITE cutlass_benchmarks_gemm
)

endif()