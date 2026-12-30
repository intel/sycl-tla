# Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
# Copyright (c) 2026 Intel Corporation. All rights reserved.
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

set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)
# Headers under applications/flash_attention_v2 include each other relative to that directory.
include_directories(${CUTLASS_APPLICATIONS_DIR}/flash_attention_v2)
set(CONFIG_FILE_CRI_DECODE_FP8 --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/cri/decode/fp8.in)
set(CONFIG_FILE_CRI_DECODE_FP8KV_FP16MMA --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/cri/decode/fp8kv_fp16mma.in)
set(CONFIG_FILE_CRI_PREFILL_FP8 --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/cri/prefill/fp8.in)
set(CONFIG_FILE_CRI_PREFILL_FP8KV_FP16MMA --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/cri/prefill/fp8kv_fp16mma.in)
set(CONFIG_FILE_BMG_DECODE_BF16 --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/bmg/decode/bf16.in)
set(CONFIG_FILE_BMG_PREFILL_BF16 --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/bmg/prefill/bf16.in)

# Create a parent flash_attention suite
cutlass_benchmark_add_suite(cutlass_benchmarks_flash_attention)

# Pass these configuration files for the CI
set(DECODE_TEST_COMMAND_OPTIONS CONFIG_FILE_BMG_DECODE_BF16 CONFIG_FILE_CRI_DECODE_FP8 CONFIG_FILE_CRI_DECODE_FP8KV_FP16MMA)
set(PREFILL_TEST_COMMAND_OPTIONS CONFIG_FILE_BMG_PREFILL_BF16 CONFIG_FILE_CRI_PREFILL_FP8 CONFIG_FILE_CRI_PREFILL_FP8KV_FP16MMA)
# Model shapes whose kernels exist only in BMG builds.
if(SYCL_TARGET_INTEL_GPU_BMG_ONLY)
  set(CONFIG_FILE_BMG_PREFILL_WAN22 --config_file=${CUTLASS_DIR}/benchmarks/config_files/02_flash_attention/bmg/prefill/wan22_fp16.in)
  list(APPEND PREFILL_TEST_COMMAND_OPTIONS CONFIG_FILE_BMG_PREFILL_WAN22)
endif()

# Create the decode subsuite under flash_attention
cutlass_benchmark_add_suite(cutlass_benchmarks_flash_attention_decode
                            SUPERSUITE cutlass_benchmarks_flash_attention)

set(DECODE_SOURCES
    benchmarks_decode_fp8.cpp
    benchmarks_decode_fp8kv_fp16mma.cpp
    benchmarks_decode_bf16.cpp
)

if(SYCL_TARGET_INTEL_GPU_CRI)
  list(APPEND DECODE_SOURCES
       benchmarks_decode_mxfp8.cpp
  )
endif()

add_library(decode_lib STATIC ${DECODE_SOURCES})

# Create the prefill subsuite under flash_attention
cutlass_benchmark_add_suite(cutlass_benchmarks_flash_attention_prefill
                            SUPERSUITE cutlass_benchmarks_flash_attention)

set(PREFILL_SOURCES
    benchmarks_prefill_fp8.cpp
    benchmarks_prefill_fp8kv_fp16mma.cpp
    benchmarks_prefill_bf16.cpp
)

if(SYCL_TARGET_INTEL_GPU_CRI)
  list(APPEND PREFILL_SOURCES
       benchmarks_prefill_mxfp8.cpp
       benchmarks_prefill_mxfp4.cpp
  )
endif()

add_library(prefill_lib STATIC ${PREFILL_SOURCES})

set(LIB_LIST decode_lib prefill_lib)

foreach(name IN LISTS LIB_LIST)
  target_include_directories(${name} PRIVATE ${CUTLASS_APPLICATIONS_DIR})
  target_link_libraries(${name} PRIVATE CUTLASS cutlass_tools_util_includes benchmark::benchmark)
  add_onemkl_to_target(TARGET ${name})
  # Full SYCL flags so these benchmark TUs emit AOT device code into the archive.
  add_sycl_to_target(TARGET ${name})
endforeach()

cutlass_benchmark_add_executable(
    cutlass_benchmarks_flash_attention_decode_xe
    main.cpp
    TEST_COMMAND_OPTIONS ${DECODE_TEST_COMMAND_OPTIONS}
    LIBRARIES decode_lib
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SUITE cutlass_benchmarks_flash_attention_decode
)
target_compile_definitions(cutlass_benchmarks_flash_attention_decode_xe
    PRIVATE CUTLASS_FMHA_BENCHMARK_DECODE)

cutlass_benchmark_add_executable(
    cutlass_benchmarks_flash_attention_prefill_xe
    main.cpp
    TEST_COMMAND_OPTIONS ${PREFILL_TEST_COMMAND_OPTIONS}
    LIBRARIES prefill_lib
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SUITE cutlass_benchmarks_flash_attention_prefill
)
target_compile_definitions(cutlass_benchmarks_flash_attention_prefill_xe
    PRIVATE CUTLASS_FMHA_BENCHMARK_PREFILL)
