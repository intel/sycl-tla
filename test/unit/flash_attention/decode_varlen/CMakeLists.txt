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


# xe_fmha_fwd_decode_varlen<HeadDim>() through the application entry point: every KV layout,
# causal on/off, poisoned K/V tails and every packed-row bucket. Each "<head dim> <format>
# <dtype::Format>" entry is generated from xe_fmha_fwd_decode_varlen.cpp.in into its own
# translation unit to bound compile memory; the first one also checks the argument validation.
set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)
include_directories(${CUTLASS_APPLICATIONS_DIR}/flash_attention_v2)

set(FMHA_DECODE_VARLEN_TESTS
  "128 bf16 Bf16"
  "128 fp8_e4m3 Fp8E4M3"
  "128 mxfp8_e4m3 MxFp8E4M3"
  "128 fp4_e2m1 Fp4E2M1"
  "128 qfp16_kvfp8_e4m3_mmafp16 Qfp16KvFp8E4M3MmaFp16"
  "64 bf16 Bf16"
  "64 fp4_e2m1 Fp4E2M1"
)

set(FMHA_DECODE_VARLEN_SOURCES)
set(FMHA_REJECT_TEST 1)
set(FMHA_NHD_TEST 0)
foreach(ENTRY IN LISTS FMHA_DECODE_VARLEN_TESTS)
  string(REPLACE " " ";" ENTRY "${ENTRY}")
  list(GET ENTRY 0 FMHA_HEAD_DIM)
  list(GET ENTRY 1 FMHA_FORMAT)
  list(GET ENTRY 2 FMHA_FORMAT_TYPE)
  set(SOURCE ${CMAKE_CURRENT_BINARY_DIR}/xe_fmha_fwd_decode_varlen_hdim${FMHA_HEAD_DIM}_${FMHA_FORMAT}.cpp)
  configure_file(xe_fmha_fwd_decode_varlen.cpp.in ${SOURCE} @ONLY)
  list(APPEND FMHA_DECODE_VARLEN_SOURCES ${SOURCE})
  set(FMHA_REJECT_TEST 0)
endforeach()

cutlass_test_unit_add_executable(
  cutlass_test_unit_flash_attention_decode_varlen_xe
  ${FMHA_DECODE_VARLEN_SOURCES}
  EXTRA_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(cutlass_test_unit_flash_attention_decode_varlen_xe PRIVATE MHA_FWD_DISABLE_SLIDING_WINDOW=1)

set(FMHA_HEAD_DIM 256)
set(FMHA_FORMAT bf16)
set(FMHA_FORMAT_TYPE Bf16)
set(FMHA_NHD_TEST 1)
set(SOURCE ${CMAKE_CURRENT_BINARY_DIR}/xe_fmha_fwd_decode_varlen_hdim256_bf16_nhd.cpp)
configure_file(xe_fmha_fwd_decode_varlen.cpp.in ${SOURCE} @ONLY)
cutlass_test_unit_add_executable(
  cutlass_test_unit_flash_attention_decode_varlen_d256_xe
  ${SOURCE}
  EXTRA_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(cutlass_test_unit_flash_attention_decode_varlen_d256_xe PRIVATE MHA_FWD_DISABLE_SLIDING_WINDOW=1)

set(FMHA_MIXED_SOURCES)
foreach(ENTRY IN ITEMS
    "qbf16_kvfp8_e4m3_mmabf16 Qbf16KvFp8E4M3MmaBf16"
    "qbf16_kvfp8_e5m2_mmabf16 Qbf16KvFp8E5M2MmaBf16")
  string(REPLACE " " ";" ENTRY "${ENTRY}")
  list(GET ENTRY 0 FMHA_FORMAT)
  list(GET ENTRY 1 FMHA_FORMAT_TYPE)
  foreach(FMHA_NHD_TEST IN ITEMS 0 1)
    set(FMHA_REJECT_TEST 0)
    if(NOT FMHA_NHD_TEST AND FMHA_FORMAT STREQUAL "qbf16_kvfp8_e4m3_mmabf16")
      set(FMHA_REJECT_TEST 1)
    endif()
    set(SOURCE ${CMAKE_CURRENT_BINARY_DIR}/xe_fmha_fwd_decode_varlen_hdim256_${FMHA_FORMAT}_${FMHA_NHD_TEST}.cpp)
    configure_file(xe_fmha_fwd_decode_varlen.cpp.in ${SOURCE} @ONLY)
    list(APPEND FMHA_MIXED_SOURCES ${SOURCE})
  endforeach()
endforeach()
cutlass_test_unit_add_executable(
  cutlass_test_unit_flash_attention_decode_varlen_mixed_xe
  ${FMHA_MIXED_SOURCES}
  EXTRA_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(cutlass_test_unit_flash_attention_decode_varlen_mixed_xe PRIVATE MHA_FWD_DISABLE_SLIDING_WINDOW=1)
