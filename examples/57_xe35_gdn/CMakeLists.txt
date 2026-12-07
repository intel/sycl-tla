# Copyright (C) 2026 Intel Corporation, All rights reserved.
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

# GDN prefill and decode on vendored GDN kernels, copied into vendor/ (see
# README.md). Entered on CRI builds only (examples/CMakeLists.txt).
#
# Targets (bf16 activations):
#   57_xe35_gdn_prefill_bfloat16       chunkwise prefill
#   57_xe35_gdn_prefill_conv_bfloat16  chunkwise prefill with the causal conv1d front-end
#   57_xe35_gdn_decode_bfloat16        decode and multi-token (MTP) decode
#   57_xe35_gdn_decode_conv_bfloat16   the decode-side causal conv1d (update and MTP)
#
# Their ctests are the example's unit test: each one verifies against the fp32
# host reference. On real CRI hardware every driver runs its built-in coverage
# suite, which launches every kernel instance their source builds from these headers.
# A driver's sources are its main file plus its <name>_tu_*.cpp files, which
# split the kernel instantiations over translation units so they compile in parallel.
# Both prefill drivers also link xe35_gdn_prefill_chunk_kernels.cpp.

# Empty args: each ctest runs its driver's built-in coverage suite, verified.
set(GDN_PREFILL_ARGS "")
set(GDN_DECODE_ARGS "")
set(GDN_PREFILL_CONV_ARGS "")
set(GDN_DECODE_CONV_ARGS "")

if(NOT "${DPCPP_HOST_COMPILER}" MATCHES "g\\+\\+")
  # The chunk kernels without the conv, which both prefill drivers launch, in one OBJECT
  # library: the example's longest instantiation compiles once, not once per driver.
  set(CHUNK_KERNELS 57_xe35_gdn_prefill_chunk_kernels)
  cutlass_add_library(${CHUNK_KERNELS} OBJECT xe35_gdn_prefill_chunk_kernels.cpp)
  target_link_libraries(${CHUNK_KERNELS} PRIVATE CUTLASS cutlass_tools_util_includes)
  target_include_directories(${CHUNK_KERNELS} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
  target_compile_definitions(${CHUNK_KERNELS} PRIVATE XPU_ENABLED_XE3P=1)
  add_sycl_to_target(TARGET ${CHUNK_KERNELS})

  foreach(DRIVER prefill prefill_conv decode decode_conv)
    string(TOUPPER "${DRIVER}" DRIVER_UPPER)
    file(GLOB DRIVER_TUS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${DRIVER}_tu_*.cpp)
    set(TARGET_NAME 57_xe35_gdn_${DRIVER}_bfloat16)
    cutlass_example_add_executable(
      ${TARGET_NAME}
      xe35_gdn_${DRIVER}.cpp
      ${DRIVER_TUS}
      TEST_COMMAND_OPTIONS GDN_${DRIVER_UPPER}_ARGS
    )
    # The kernels include each other as "gdn/kernels/..." and
    # "causal_conv1d/kernels/...", as in their source tree.
    target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor)
    # The source's Xe3p build macro (its build passes it). It selects the Xe3p
    # code paths, including grf_size<512> for the prefill; without it the kernels
    # take their non-Xe3p branches, which is not the code that ships on CRI.
    target_compile_definitions(${TARGET_NAME} PRIVATE XPU_ENABLED_XE3P=1)
    if(DRIVER MATCHES "^prefill")
      target_link_libraries(${TARGET_NAME} PRIVATE ${CHUNK_KERNELS})
    endif()
  endforeach()
endif()
