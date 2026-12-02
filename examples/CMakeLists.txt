# Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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


set(CUTLASS_EXAMPLES_COMMON_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/common)

add_custom_target(cutlass_examples)
add_custom_target(test_examples)

# Example ctests only check correctness, so BMG/PVC CI trims the default 100 timing iterations.
set(CUTLASS_CI_EXAMPLE_ITERATIONS 10 CACHE STRING "--iterations prepended to example ctests in BMG/PVC CI (0 = keep example defaults)")

function(cutlass_example_add_executable NAME)

  set(options NO_CI_ITERATIONS)
  set(oneValueArgs DISABLE_TESTS)
  set(multiValueArgs DEPENDS DEPENDEES TEST_COMMAND_OPTIONS)
  cmake_parse_arguments(_ "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if (NOT DEFINED __DISABLE_TESTS)
    set(__DISABLE_TESTS OFF)
  endif()

  cutlass_add_executable(${NAME} ${__UNPARSED_ARGUMENTS} BATCH_SOURCES OFF)

  add_dependencies(cutlass_examples ${NAME})

  if (NOT CUTLASS_ENABLE_SYCL)
    SET(ADD_CUDA ON)
  endif()

  target_link_libraries(
    ${NAME}
    PRIVATE
    CUTLASS
    cutlass_tools_util_includes
    $<$<BOOL:${CUTLASS_ENABLE_CUBLAS}>:nvidia::cublas>
    $<$<BOOL:${ADD_CUDA}>:cuda>
    )

  target_include_directories(
    ${NAME}
    PRIVATE
    ${CUTLASS_EXAMPLES_COMMON_SOURCE_DIR}
    ${CUTLASS_EXAMPLES_UTILS_DIR}
    ${CUTLASS_APPLICATIONS_DIR}
    )

  if (CUTLASS_ENABLE_SYCL)
    add_onemkl_to_target(TARGET ${NAME})
    add_sycl_to_target(TARGET ${NAME})
  endif()

  install(
    TARGETS ${NAME}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

  set(TEST_OPTION_VARS ${__TEST_COMMAND_OPTIONS})
  set(TEST_OPTIONS_PREFIX_ARGS)
  if (CUTLASS_SYCL_RUNNING_CI AND SYCL_INTEL_TARGET AND NOT SYCL_TARGET_INTEL_GPU_CRI
      AND CUTLASS_CI_EXAMPLE_ITERATIONS GREATER 0
      AND NOT __NO_CI_ITERATIONS)
    if (NOT TEST_OPTION_VARS)
      set(TEST_OPTION_VARS NO_TEST_ARGS)
    endif()
    # Prepended so an explicit --iterations in the test's own options still wins.
    foreach(OPTION_VAR IN LISTS TEST_OPTION_VARS)
      set(CI_${OPTION_VAR} --iterations=${CUTLASS_CI_EXAMPLE_ITERATIONS} ${${OPTION_VAR}})
    endforeach()
    set(TEST_OPTIONS_PREFIX_ARGS TEST_COMMAND_OPTIONS_PREFIX CI_)
  endif()

  cutlass_add_executable_tests(
    test_examples_${NAME} ${NAME}
    DEPENDS ${__DEPENDS}
    DEPENDEES test_examples ${__DEPENDEES}
    TEST_COMMAND_OPTIONS ${TEST_OPTION_VARS}
    ${TEST_OPTIONS_PREFIX_ARGS}
    DISABLE_EXECUTABLE_INSTALL_RULE
    DISABLE_TESTS ${__DISABLE_TESTS}
    )

endfunction()

# =============================================================================
# CUTLASS SYCL Examples
# =============================================================================
# This CMakeLists.txt builds SYCL-based examples for CUTLASS.

if (CUTLASS_ENABLE_SYCL)
  message(STATUS "Building CUTLASS SYCL Examples")
  if (SYCL_INTEL_TARGET)
    message(STATUS "Building examples for Intel GPU targets")
    # 06 dominates examples build time; listed first so ninja schedules it early.
    set(XE_EXAMPLES
      06_bmg_flash_attention
      00_bmg_gemm
      01_bmg_gemm_with_collective_builder
      02_bmg_gemm_mixed_dtype
      03_bmg_gemm_streamk
      04_bmg_grouped_gemm
      05_bmg_gemm_with_epilogues
      07_bmg_dual_gemm
      08_bmg_gemm_f8
      09_bmg_grouped_gemm_f8
      10_bmg_grouped_gemm_mixed_dtype
      11_xe20_cutlass_library
      12_bmg_moe_gemm_cute_interface
      13_bmg_gemm_bias
      14_bmg_gemm_multi_payloads
      50_xe35_block_scaled_gemm
      51_xe35_block_scaled_grouped_gemm
      53_xe35_cute_persistent_prefetch_pipeline
      54_xe35_moe_grouped_gemm
      58_xe35_gemm_evt
      )
    # The GDN example that keeps CuTe / CUTLASS changes tested against the
    # vendored GDN kernels (prefill and decode). CRI only. Prepended because
    # the prefill TU is a long single compile, so it starts first.
    if(SYCL_TARGET_INTEL_GPU_CRI)
      list(PREPEND XE_EXAMPLES
        57_xe35_gdn
      )
    endif()
    foreach(EXAMPLE ${XE_EXAMPLES})
      add_subdirectory(${EXAMPLE})
    endforeach()
  endif()
  add_subdirectory(generics)
  add_subdirectory(nv_sycl)
  add_subdirectory(cute)
else()
  message(STATUS "CUTLASS_ENABLE_SYCL is OFF - no examples will be built")
  message(STATUS "Enable SYCL support to build CUTLASS examples")
endif()

