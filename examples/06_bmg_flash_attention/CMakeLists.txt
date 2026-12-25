# Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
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


set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)
# Headers under applications/flash_attention_v2 include each other relative to that directory.
include_directories(${CUTLASS_APPLICATIONS_DIR}/flash_attention_v2)

# TODO For Multitarget, these input types may be wrong for non-cri hardware.
# Skip non-supported tests at runtime, keep this flag as well to not increase compile
# time for single target build.

# Data formats (target name suffixes) built for supported head dimensions. The qfp16_*_mmafp16
# formats are fp16 Q with fp8 / MX fp8 K/V; qbf16_* are bf16 Q with fp8 K/V on the bf16 or
# fp8 MMA.
# Head dimension 512 is built for CRI only.
if(DEFINED SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)
  set(FMHA_FWD_FORMATS bf16 fp8_e5m2 fp8_e4m3 fp4_e2m1 mxfp8_e5m2 mxfp8_e4m3 mxfp4_e2m1
                       qfp16_kvfp8_e4m3_mmafp16 qfp16_kvmxfp8_e4m3_mmafp16
                       qbf16_kvfp8_e4m3_mmabf16 qbf16_kvfp8_e4m3_mmafp8)
  set(FMHA_FWD_HEAD_DIMS 512 256 192 128 96 72 64)
else()
  set(FMHA_FWD_FORMATS bf16 fp8_e5m2 fp8_e4m3)
  set(FMHA_FWD_HEAD_DIMS 256 192 128 96 72 64)
endif()

set(TEST_DEFAULT_PREFILL "")
set(TEST_DEFAULT_DECODE "--seq_len_kv=512")
set(TEST_KVCACHE_PREFILL "--seq_len_kv_cache=64")
set(TEST_KVCACHE_PAGE_PREFILL ${TEST_KVCACHE_PREFILL} "--page_size=256")
set(TEST_KVCACHE_DECODE "--seq_len_kv=1 --seq_len_qo=1 --seq_len_kv_cache=512")
set(TEST_KVCACHE_PAGE_DECODE "--seq_len_kv=1 --seq_len_qo=1 --seq_len_kv_cache=512 --page_size=256")
# LSE / sequence-parallel prefill: small problem (the LSE reference runs on the host),
# KV split into 128-token chunks.
set(TEST_LSE_PREFILL "--batch=2 --num_heads_q=4 --num_heads_kv=4 --seq_len_qo=256 --seq_len_kv=256 --seq_chunk_len=128")

set(TEST_VARLEN_PREFILL ${TEST_DEFAULT_PREFILL} "--varlen")
set(TEST_VARLEN_KVCACHE_PREFILL ${TEST_KVCACHE_PREFILL} "--varlen")
set(TEST_VARLEN_KVCACHE_PAGE_PREFILL ${TEST_KVCACHE_PAGE_PREFILL} "--varlen")
set(TEST_CAUSAL_UNALIGNED_PREFILL
  "--batch=1 --num_heads_q=4 --num_heads_kv=4 --seq_len_qo=64 --seq_len_kv=129"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
# 65 query tokens put a head of bf16 head size 72 (144 B per token) off a 64 B boundary in BHLD, the case
# the hdim72 row fallback handles. hdim72 only: 65 tokens would misalign Q for other head sizes (hdim96
# with fp8 Q), where 64 is aligned.
set(TEST_HDIM72_CAUSAL_UNALIGNED_PREFILL
  "--batch=1 --num_heads_q=4 --num_heads_kv=4 --seq_len_qo=65 --seq_len_kv=129"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
set(TEST_CAUSAL_PAGED_UNALIGNED_PREFILL
  "--batch=1 --num_heads_q=16 --num_heads_kv=4 --seq_len_qo=65 --seq_len_kv=2114 --page_size=256"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
# A partial last Q tile (1072 % BLK_Q == 48 for every tile height) of a causal self-attention problem with enough
# work-groups for the kernel's causal tail-first Q tile order. The tail is a multiple of 16: MX FP8 causal prefill
# does not verify for other tails, so MX FP8 keeps the old tile order for them.
set(TEST_CAUSAL_TAIL_FIRST_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1072 --seq_len_kv=1072"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
# Tail 50 (1074 % BLK_Q) is not a multiple of the subgroup tile, which takes the round-up branch of the tail-first
# Q tile order. bf16 and fp8_e4m3 only.
set(TEST_CAUSAL_TAIL_FIRST_UNALIGNED_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1074 --seq_len_kv=1074"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
set(TEST_CAUSAL_GQA_PREFILL
  "--batch=16 --num_heads_q=64 --num_heads_kv=8 --seq_len_qo=64 --seq_len_kv=64"
  "--is_causal --verify=1 --warmup=1 --iterations=1")
set(TEST_FAST_EXP_PREFILL
  "--is_causal --fast_exp --verify=1 --warmup=1 --iterations=1")
set(TEST_PAGED_WINDOW_DECODE
  "--batch=1 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=16 --seq_len_kv=1"
  "--seq_len_kv_cache=4097 --page_size=256 --verify=1 --warmup=1 --iterations=1")
# Causal sliding window (--window_left): non-tile-aligned, zero-width, wider-than-sequence, KV prefix with a
# ragged last page, one query token (decode) and variable-length batches (GQA-fused and persistent decode).
set(FMHA_WINDOW_ARGS "--is_causal --verify=1 --warmup=1 --iterations=1")
set(TEST_WINDOW_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1072 --seq_len_kv=1072 --window_left=200"
  "${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_ZERO_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1072 --seq_len_kv=1072 --window_left=0"
  "${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_COVERING_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1072 --seq_len_kv=1072 --window_left=5000"
  "${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_PAGED_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=256 --seq_len_kv=256 --seq_len_kv_cache=3000"
  "--page_size=64 --window_left=63 ${FMHA_WINDOW_ARGS}")
# hdim128 sequences this long take the monolithic kernels, which have no window: the window falls back.
set(TEST_WINDOW_MONO_FALLBACK_PREFILL
  "--batch=1 --num_heads_q=8 --num_heads_kv=2 --seq_len_qo=4096 --seq_len_kv=4096 --window_left=1500"
  "${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_DECODE
  "--batch=1 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4096"
  "--page_size=64 --window_left=63 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_ZERO_DECODE
  "--batch=1 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4096"
  "--page_size=64 --window_left=0 ${FMHA_WINDOW_ARGS}")
# No new KV rows: the last query sits on the last cached key (window 0 keeps just that key).
set(TEST_WINDOW_NO_NEW_KV_DECODE
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=0 --seq_len_kv_cache=4097"
  "--page_size=64 --window_left=63 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_ZERO_NO_NEW_KV_DECODE
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=0 --seq_len_kv_cache=4097"
  "--page_size=64 --window_left=0 ${FMHA_WINDOW_ARGS}")
# More queries than KV rows: the leading query has no position and outputs zeros.
# seq_len_qo=4 aborts the BMG/PVC hdim256 decode kernels with or without a window, so keep it at 3.
set(TEST_WINDOW_SHORT_KV_DECODE
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=3 --seq_len_kv=0 --seq_len_kv_cache=2"
  "--page_size=64 --window_left=1 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_NO_NEW_KV_PREFILL
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=128 --seq_len_kv=0 --seq_len_kv_cache=4097"
  "--page_size=64 --window_left=63 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_VARLEN_PREFILL
  "--varlen --batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=700 --seq_len_kv=700 --seq_len_kv_cache=2500"
  "--page_size=64 --window_left=200 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_VARLEN_DECODE
  "--varlen --batch=4 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4096"
  "--page_size=64 --window_left=63 ${FMHA_WINDOW_ARGS}")
# Many requests: the GQA-fused decode configurations.
set(TEST_WINDOW_VARLEN_BATCH_DECODE
  "--varlen --batch=20 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4096"
  "--page_size=64 --window_left=300 ${FMHA_WINDOW_ARGS}")
# Sliding window has been verified for bf16 and fp8 e4m3 at these head dimensions.
set(FMHA_WINDOW_HEAD_DIMS 64 128 256)
set(FMHA_WINDOW_FORMATS bf16 fp8_e4m3)
# Block-scaled, fp4, fp8 e5m2 and mixed Q/KV precision formats: paged decode with a ragged cache length
# and a window that is not a multiple of the KV tile (their scale loading and tail masking differ).
set(TEST_WINDOW_RAGGED_DECODE
  "--batch=2 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4097"
  "--page_size=256 --window_left=63 ${FMHA_WINDOW_ARGS}")
set(TEST_WINDOW_RAGGED_VARLEN_DECODE
  "--varlen --batch=4 --num_heads_q=32 --num_heads_kv=4 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=4097"
  "--page_size=256 --window_left=63 ${FMHA_WINDOW_ARGS}")
set(FMHA_WINDOW_RAGGED_DECODE_FORMATS
  mxfp8_e4m3 mxfp8_e5m2 mxfp4_e2m1 fp4_e2m1 fp8_e5m2 qfp16_kvfp8_e4m3_mmafp16
  qfp16_kvmxfp8_e4m3_mmafp16 qbf16_kvfp8_e4m3_mmabf16 qbf16_kvfp8_e4m3_mmafp8)

set(TEST_VARLEN_DECODE
  "--batch=2 --num_heads_q=8 --num_heads_kv=1 --seq_len_qo=1 --seq_len_kv=1 --seq_len_kv_cache=2048 --verify=1 --warmup=1 --iterations=1 --cache_flush=0 --varlen")
set(TEST_VARLEN_PAGE_DECODE ${TEST_VARLEN_DECODE} "--page_size=256")
set(TEST_VARLEN_CAUSAL_DECODE ${TEST_VARLEN_PAGE_DECODE} "--is_causal")
set(TEST_FMHA_DISPATCHER_HELP "--help")
# --verify=2|host: host reference on the last timed result. Small shapes keep the host reference fast.
set(TEST_HOST_VERIFY_PREFILL "--batch=2 --num_heads_q=4 --num_heads_kv=4 --seq_len_qo=256 --seq_len_kv=256 --verify=2 --warmup=1 --iterations=1")
set(TEST_HOST_VERIFY_DECODE "--batch=2 --num_heads_q=4 --num_heads_kv=4 --seq_len_kv=512 --verify=2 --warmup=1 --iterations=1")
set(TEST_HOST_VERIFY_LSE ${TEST_LSE_PREFILL} "--verify=2")

# Keep an NHD (BLHD) counterpart for every HND (BHLD) attention case. Each mode
# has one test list shared by both layouts, and both are registered the same way
# (CI picks which ctests to run by name).
#
# TEMPORARY: until BLHD perf catches up, only the BLHD cases listed in BLHD_CI_TESTS
# below are registered unless this is ON. Remove this option and the check in
# cutlass_fmha_get_blhd_tests once BLHD perf is on par, so every BLHD case is registered.
option(CUTLASS_FMHA_BLHD_FULL_TESTS "Also register the non-CI BLHD FMHA example tests" OFF)

set(FMHA_FWD_PREFILL_TESTS
  TEST_DEFAULT_PREFILL
  TEST_KVCACHE_PREFILL
  TEST_KVCACHE_PAGE_PREFILL
  TEST_CAUSAL_UNALIGNED_PREFILL
  TEST_CAUSAL_TAIL_FIRST_PREFILL)
set(FMHA_FWD_DECODE_TESTS
  TEST_DEFAULT_DECODE
  TEST_KVCACHE_DECODE
  TEST_KVCACHE_PAGE_DECODE)
set(FMHA_FWD_VARLEN_PREFILL_TESTS
  TEST_VARLEN_PREFILL
  TEST_VARLEN_KVCACHE_PREFILL
  TEST_VARLEN_KVCACHE_PAGE_PREFILL)
set(FMHA_FWD_VARLEN_DECODE_TESTS
  TEST_VARLEN_DECODE
  TEST_VARLEN_PAGE_DECODE
  TEST_VARLEN_CAUSAL_DECODE)
set(FMHA_FWD_LSE_TESTS TEST_LSE_PREFILL)

function(cutlass_fmha_get_blhd_tests OUT_VAR)
  set(BLHD_TESTS)
  foreach(TEST_CASE IN LISTS ARGN)
    set(BLHD_TEST_CASE BLHD_${TEST_CASE})
    if(NOT CUTLASS_FMHA_BLHD_FULL_TESTS AND NOT BLHD_TEST_CASE IN_LIST BLHD_CI_TESTS)
      continue()
    endif()
    set(${BLHD_TEST_CASE} ${${TEST_CASE}} "--layout=blhd" PARENT_SCOPE)
    list(APPEND BLHD_TESTS ${BLHD_TEST_CASE})
  endforeach()
  set(${OUT_VAR} ${BLHD_TESTS} PARENT_SCOPE)
endfunction()

if(UNIX)
  cutlass_example_add_executable(
    06_xe_fmha_fwd
    06_xe_fmha_fwd.cpp
    TEST_COMMAND_OPTIONS
    TEST_FMHA_DISPATCHER_HELP
  )
endif()

set(FMHA_FWD_TARGET_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/targets)

# These are CMake configure-time options. Set them with cmake -D... when
# configuring the build directory, not on the ninja command line. For example:
#   cmake -S . -B build -G Ninja -DCUTLASS_FMHA_DECODE_SPLIT_TUS=OFF
#   ninja -C build 06_xe_fmha_fwd_decode_hdim128_bf16
# Prefill and decode target sources are always generated by tools/decode_build_helper.py (it
# keeps the target's data-format and head-dimension branches of
# 06_xe_fmha_fwd_{prefill,decode}.cpp); these options additionally split the decode / prefill
# select() kernel launches into their own translation units.
option(CUTLASS_FMHA_DECODE_SPLIT_TUS
  "Split FMHA decode select() kernel returns into generated translation units"
  ON)
option(CUTLASS_FMHA_PREFILL_SPLIT_TUS
  "Split FMHA prefill select() kernel returns into generated translation units"
  ON)

# Parallelizes the per-image AOT device compile done at link time.
set(CUTLASS_FMHA_PARALLEL_LINK_JOBS 4 CACHE STRING
  "-fsycl-max-parallel-link-jobs for FMHA example targets (0 = compiler default)")

set(FMHA_FWD_DECODE_SPLIT_GENERATOR_DEFAULT
  ${CMAKE_CURRENT_SOURCE_DIR}/tools/decode_build_helper.py)
if(DEFINED FMHA_FWD_DECODE_SPLIT_GENERATOR AND
    FMHA_FWD_DECODE_SPLIT_GENERATOR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/decode/generate_decode_split_tus.py")
  set(FMHA_FWD_DECODE_SPLIT_GENERATOR
    ${FMHA_FWD_DECODE_SPLIT_GENERATOR_DEFAULT}
    CACHE FILEPATH "FMHA decode split generator script" FORCE)
else()
  set(FMHA_FWD_DECODE_SPLIT_GENERATOR
    ${FMHA_FWD_DECODE_SPLIT_GENERATOR_DEFAULT}
    CACHE FILEPATH "FMHA decode split generator script")
endif()
find_package(Python3 3.8 COMPONENTS Interpreter QUIET)
if(NOT Python3_Interpreter_FOUND)
  message(FATAL_ERROR
    "FMHA prefill/decode targets require Python3 to generate their sources from ${FMHA_FWD_DECODE_SPLIT_GENERATOR}.")
endif()
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_DECODE_SPLIT_GENERATOR} --check-deps
  RESULT_VARIABLE FMHA_FWD_DECODE_SPLIT_DEPS_RESULT
  OUTPUT_VARIABLE FMHA_FWD_DECODE_SPLIT_DEPS_OUTPUT
  ERROR_VARIABLE FMHA_FWD_DECODE_SPLIT_DEPS_ERROR
)
if(NOT FMHA_FWD_DECODE_SPLIT_DEPS_RESULT EQUAL 0)
  message(FATAL_ERROR
    "FMHA source generator Python dependency check failed.\n"
    "${FMHA_FWD_DECODE_SPLIT_DEPS_OUTPUT}\n${FMHA_FWD_DECODE_SPLIT_DEPS_ERROR}")
endif()

function(cutlass_fmha_add_target NAME)
  cutlass_example_add_executable(${NAME} ${ARGN})
  set_target_properties(${NAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${FMHA_FWD_TARGET_OUTPUT_DIR})
  if(CUTLASS_FMHA_PARALLEL_LINK_JOBS GREATER 0)
    target_link_options(${NAME} PRIVATE -fsycl-max-parallel-link-jobs=${CUTLASS_FMHA_PARALLEL_LINK_JOBS})
  endif()
endfunction()

# Compiles generated split prepare+run TUs once as an OBJECT library so both the standalone
# prefill/decode target and the PD-mixed benchmark link the exact same compiled kernels.
function(cutlass_fmha_add_ops_library NAME)
  cutlass_add_library(${NAME} OBJECT ${ARGN})
  set_target_properties(${NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${NAME} PRIVATE CUTLASS cutlass_tools_util_includes)
  target_include_directories(${NAME} PRIVATE
    ${CUTLASS_EXAMPLES_COMMON_SOURCE_DIR}
    ${CUTLASS_EXAMPLES_UTILS_DIR}
    ${CUTLASS_APPLICATIONS_DIR})
  if(CUTLASS_ENABLE_SYCL)
    add_onemkl_to_target(TARGET ${NAME})
    add_sycl_to_target(TARGET ${NAME})
  endif()
endfunction()

# Every target 06_xe_fmha_fwd_<mode>_hdim<N>[_varlen]_<format> runs one mode, head dimension and
# data format; the 06_xe_fmha_fwd dispatcher exec()s the target of its command line. All prefill
# (decode) targets are generated from one source that selects the variable-length mode, the data
# format and the head dimension with runtime if/else chains.
#
# A target compiles only the kernels of its head dimension and includes a generated copy of the
# application header that holds only that head dimension's configuration selection, so editing
# one specialization of a flash_attention_v2/device/{prefill,decode} header recompiles and
# relinks (ahead-of-time compiles the device code of) only the targets of that head dimension.
set(FMHA_FWD_PREFILL_SOURCE 06_xe_fmha_fwd_prefill.cpp)
set(FMHA_FWD_DECODE_SOURCE 06_xe_fmha_fwd_decode.cpp)

# Generates the sources of TARGET_NAME (data format FORMAT, head dimension HEAD_DIM) from SOURCE,
# keeping its if/else branches of FORMAT and HEAD_DIM. MODE is prefill or decode; pass VARLEN for
# the variable-length targets.
function(cutlass_fmha_generate_sources OUT_VAR TARGET_NAME SOURCE MODE HEAD_DIM FORMAT)
  cmake_parse_arguments(GEN "VARLEN" "" "" ${ARGN})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE}
    ${FMHA_FWD_DECODE_SPLIT_GENERATOR}
  )
  set(GEN_ARGS --format ${FORMAT} --head-dim ${HEAD_DIM})
  set(GEN_DIR hdim${HEAD_DIM}/${FORMAT})
  if(GEN_VARLEN)
    list(APPEND GEN_ARGS --varlen)
    set(GEN_DIR hdim${HEAD_DIM}/varlen_${FORMAT})
  endif()
  if((MODE STREQUAL "decode" AND NOT CUTLASS_FMHA_DECODE_SPLIT_TUS) OR
     (MODE STREQUAL "prefill" AND NOT CUTLASS_FMHA_PREFILL_SPLIT_TUS))
    list(APPEND GEN_ARGS --no-split-launches)
  endif()

  set(GEN_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/${MODE}/${GEN_DIR})
  set(GEN_SOURCES_CMAKE ${GEN_OUTPUT_DIR}/split_sources.cmake)
  execute_process(
    COMMAND ${Python3_EXECUTABLE} ${FMHA_FWD_DECODE_SPLIT_GENERATOR}
      --source ${CMAKE_CURRENT_SOURCE_DIR}/${SOURCE}
      --output-dir ${GEN_OUTPUT_DIR}
      --target ${TARGET_NAME}
      --source-root ${CMAKE_CURRENT_SOURCE_DIR}
      --build-dir ${CMAKE_BINARY_DIR}
      --app-root ${CUTLASS_APPLICATIONS_DIR}
      ${GEN_ARGS}
    RESULT_VARIABLE GEN_RESULT
    OUTPUT_VARIABLE GEN_OUTPUT
    ERROR_VARIABLE GEN_ERROR
  )

  if(GEN_RESULT EQUAL 0 AND EXISTS ${GEN_SOURCES_CMAKE})
    include(${GEN_SOURCES_CMAKE})
    set(${OUT_VAR} ${FMHA_GENERATED_SOURCES} PARENT_SCOPE)
    set(${OUT_VAR}_ENTRY ${FMHA_GENERATED_ENTRY} PARENT_SCOPE)
    set(${OUT_VAR}_PREPARE_SOURCES ${FMHA_GENERATED_PREPARE_SOURCES} PARENT_SCOPE)
  else()
    message(FATAL_ERROR
      "FMHA source generation failed for ${TARGET_NAME}.\n"
      "${GEN_OUTPUT}\n${GEN_ERROR}")
  endif()
endfunction()

# Heaviest head dims first so their long compile/link chains start early.
foreach(HEAD_DIM ${FMHA_FWD_HEAD_DIMS})
  foreach(FORMAT ${FMHA_FWD_FORMATS})
    # Head size 72 supports only bf16 prefill on the hdim96 tile.
    if(HEAD_DIM EQUAL 72 AND NOT FORMAT STREQUAL "bf16")
      continue()
    endif()

    # FP4 (e2m1) DPAS atom has K=64, so head dim must be a multiple of 64.
    # hdim96 is not divisible by 64 and is therefore unsupported for FP4 inputs.
    if (HEAD_DIM EQUAL 96 AND FORMAT MATCHES "e2m1$")
      continue()
    endif()
    if (HEAD_DIM EQUAL 512 AND FORMAT MATCHES "e2m1$")
      continue()
    endif()

    set(PREFILL_TARGET 06_xe_fmha_fwd_prefill_hdim${HEAD_DIM}_${FORMAT})
    set(VARLEN_TARGET "")
    set(DECODE_TARGET "")
    set(DECODE_VARLEN_TARGET "")
    if(NOT HEAD_DIM EQUAL 72)
      set(DECODE_TARGET 06_xe_fmha_fwd_decode_hdim${HEAD_DIM}_${FORMAT})
    endif()
    if(NOT HEAD_DIM EQUAL 512 AND NOT FORMAT MATCHES "^qbf16_")
      set(VARLEN_TARGET 06_xe_fmha_fwd_prefill_hdim${HEAD_DIM}_varlen_${FORMAT})
      if(NOT HEAD_DIM EQUAL 72)
        set(DECODE_VARLEN_TARGET 06_xe_fmha_fwd_decode_hdim${HEAD_DIM}_varlen_${FORMAT})
      endif()
    endif()

    set(PREFILL_TESTS ${FMHA_FWD_PREFILL_TESTS})
    if(FORMAT STREQUAL "qfp16_kvfp8_e4m3_mmafp16" OR FORMAT STREQUAL "qfp16_kvmxfp8_e4m3_mmafp16"
       OR FORMAT STREQUAL "qbf16_kvfp8_e4m3_mmabf16")
      set(KV_CASES TEST_DEFAULT_PREFILL TEST_KVCACHE_PREFILL TEST_KVCACHE_PAGE_PREFILL
                   TEST_CAUSAL_UNALIGNED_PREFILL TEST_CAUSAL_PAGED_UNALIGNED_PREFILL)
      if(HEAD_DIM EQUAL 128)
        list(APPEND KV_CASES TEST_CAUSAL_GQA_PREFILL)
      endif()
      foreach(KV_CASE ${KV_CASES})
        foreach(KV_MODE prepass inkernel)
          set(KV_TEST ${KV_CASE}_KV_DEQUANT_${KV_MODE})
          set(${KV_TEST} ${${KV_CASE}} "--kv_dequant=${KV_MODE}" "--verify=1")
          list(APPEND PREFILL_TESTS ${KV_TEST})
        endforeach()
        set(KV_TEST ${KV_CASE}_KV_DEQUANT_COMPARISON)
        set(${KV_TEST} ${${KV_CASE}} "--check_kv_dequant" "--verify=1")
        list(APPEND PREFILL_TESTS ${KV_TEST})
      endforeach()
    endif()
    set(DECODE_TESTS ${FMHA_FWD_DECODE_TESTS})
    set(VARLEN_PREFILL_TESTS ${FMHA_FWD_VARLEN_PREFILL_TESTS})
    set(VARLEN_DECODE_TESTS ${FMHA_FWD_VARLEN_DECODE_TESTS})
    set(LSE_TESTS ${FMHA_FWD_LSE_TESTS})
    if(HEAD_DIM IN_LIST FMHA_WINDOW_HEAD_DIMS AND FORMAT IN_LIST FMHA_WINDOW_FORMATS)
      list(APPEND PREFILL_TESTS TEST_WINDOW_PREFILL TEST_WINDOW_ZERO_PREFILL
           TEST_WINDOW_COVERING_PREFILL TEST_WINDOW_PAGED_PREFILL TEST_WINDOW_NO_NEW_KV_PREFILL)
      list(APPEND DECODE_TESTS TEST_WINDOW_DECODE TEST_WINDOW_ZERO_DECODE
           TEST_WINDOW_NO_NEW_KV_DECODE TEST_WINDOW_ZERO_NO_NEW_KV_DECODE TEST_WINDOW_SHORT_KV_DECODE)
      list(APPEND VARLEN_PREFILL_TESTS TEST_WINDOW_VARLEN_PREFILL)
      list(APPEND VARLEN_DECODE_TESTS TEST_WINDOW_VARLEN_DECODE TEST_WINDOW_VARLEN_BATCH_DECODE)
      if(HEAD_DIM EQUAL 128)
        list(APPEND PREFILL_TESTS TEST_WINDOW_MONO_FALLBACK_PREFILL)
      endif()
    endif()
    if(HEAD_DIM EQUAL 128 AND FORMAT IN_LIST FMHA_WINDOW_RAGGED_DECODE_FORMATS)
      list(APPEND DECODE_TESTS TEST_WINDOW_RAGGED_DECODE)
      list(APPEND VARLEN_DECODE_TESTS TEST_WINDOW_RAGGED_VARLEN_DECODE)
    endif()
    # BLHD cases that CI runs; the rest need CUTLASS_FMHA_BLHD_FULL_TESTS.
    set(BLHD_CI_TESTS)
    if(HEAD_DIM EQUAL 128 AND FORMAT STREQUAL "fp8_e4m3")
      list(APPEND PREFILL_TESTS TEST_CAUSAL_PAGED_UNALIGNED_PREFILL)
      list(APPEND DECODE_TESTS TEST_PAGED_WINDOW_DECODE)
      list(APPEND BLHD_CI_TESTS BLHD_TEST_CAUSAL_PAGED_UNALIGNED_PREFILL BLHD_TEST_PAGED_WINDOW_DECODE)
    endif()
    if(HEAD_DIM MATCHES "^(128|256|512)$" AND (FORMAT STREQUAL "bf16" OR FORMAT STREQUAL "fp8_e4m3"))
      list(APPEND PREFILL_TESTS TEST_CAUSAL_TAIL_FIRST_UNALIGNED_PREFILL)
    endif()
    if(HEAD_DIM EQUAL 72 AND FORMAT STREQUAL "bf16")
      list(APPEND PREFILL_TESTS TEST_HDIM72_CAUSAL_UNALIGNED_PREFILL)
      list(APPEND BLHD_CI_TESTS BLHD_TEST_VARLEN_KVCACHE_PAGE_PREFILL)
    endif()
    if(HEAD_DIM EQUAL 128 AND FORMAT STREQUAL "mxfp8_e4m3")
      list(APPEND BLHD_CI_TESTS BLHD_TEST_VARLEN_PAGE_DECODE)
    endif()
    if(HEAD_DIM EQUAL 128 AND FORMAT STREQUAL "bf16")
      list(APPEND BLHD_CI_TESTS BLHD_TEST_LSE_PREFILL)
    endif()
    if(HEAD_DIM EQUAL 128 AND (FORMAT STREQUAL "fp8_e4m3" OR FORMAT STREQUAL "fp8_e5m2"))
      list(APPEND PREFILL_TESTS TEST_FAST_EXP_PREFILL)
    endif()
    if(HEAD_DIM EQUAL 128 AND FORMAT STREQUAL "bf16")
      list(APPEND PREFILL_TESTS TEST_HOST_VERIFY_PREFILL)
      list(APPEND DECODE_TESTS TEST_HOST_VERIFY_DECODE)
      list(APPEND LSE_TESTS TEST_HOST_VERIFY_LSE)
    endif()

    cutlass_fmha_get_blhd_tests(PREFILL_BLHD_TESTS ${PREFILL_TESTS})
    cutlass_fmha_get_blhd_tests(DECODE_BLHD_TESTS ${DECODE_TESTS})
    cutlass_fmha_get_blhd_tests(VARLEN_PREFILL_BLHD_TESTS ${VARLEN_PREFILL_TESTS})
    cutlass_fmha_get_blhd_tests(VARLEN_DECODE_BLHD_TESTS ${VARLEN_DECODE_TESTS})
    cutlass_fmha_get_blhd_tests(LSE_BLHD_TESTS ${LSE_TESTS})

    cutlass_fmha_generate_sources(PREFILL_SOURCES ${PREFILL_TARGET}
      ${FMHA_FWD_PREFILL_SOURCE} prefill ${HEAD_DIM} ${FORMAT})
    if(DECODE_TARGET)
      cutlass_fmha_generate_sources(DECODE_SOURCES ${DECODE_TARGET}
        ${FMHA_FWD_DECODE_SOURCE} decode ${HEAD_DIM} ${FORMAT})
    endif()
    if(VARLEN_TARGET)
      cutlass_fmha_generate_sources(VARLEN_SOURCES ${VARLEN_TARGET}
        ${FMHA_FWD_PREFILL_SOURCE} prefill ${HEAD_DIM} ${FORMAT} VARLEN)
    endif()
    if(DECODE_VARLEN_TARGET)
      cutlass_fmha_generate_sources(DECODE_VARLEN_SOURCES ${DECODE_VARLEN_TARGET}
        ${FMHA_FWD_DECODE_SOURCE} decode ${HEAD_DIM} ${FORMAT} VARLEN)
    endif()

    set(_PD_MIXED_SHARE_OPS OFF)
    if(SYCL_TARGET_INTEL_GPU_CRI AND
       ((HEAD_DIM EQUAL 128 AND (FORMAT STREQUAL "fp8_e4m3" OR FORMAT STREQUAL "bf16")) OR
        (HEAD_DIM EQUAL 256 AND FORMAT STREQUAL "bf16")))
      set(_PD_MIXED_SHARE_OPS ON)
    endif()

    if(_PD_MIXED_SHARE_OPS)
      cutlass_fmha_add_ops_library(${PREFILL_TARGET}_ops ${PREFILL_SOURCES_PREPARE_SOURCES})
      cutlass_fmha_add_target(
        ${PREFILL_TARGET}
        ${PREFILL_SOURCES_ENTRY}
        $<TARGET_OBJECTS:${PREFILL_TARGET}_ops>
        TEST_COMMAND_OPTIONS
        ${PREFILL_TESTS}
        ${PREFILL_BLHD_TESTS}
      )
    else()
      cutlass_fmha_add_target(
        ${PREFILL_TARGET}
        ${PREFILL_SOURCES}
        TEST_COMMAND_OPTIONS
        ${PREFILL_TESTS}
        ${PREFILL_BLHD_TESTS}
      )
    endif()

    if(SYCL_TARGET_INTEL_GPU_CRI AND HEAD_DIM EQUAL 128 AND
       (FORMAT STREQUAL "fp8_e4m3" OR FORMAT STREQUAL "fp8_e5m2"))
      # Rotate acc0..acc7 across the mad -> math.exp pairs in the Xe3p FP8 Q16xK64
      # softmax ring so IGC does not serialize all exp inputs through acc0.
      target_link_options(${PREFILL_TARGET} PRIVATE
        -Xs "-options \"-igc_opts 'VISAOptions=-roundRobinAccSub'\"")
    endif()

    if(DECODE_TARGET)
      if(_PD_MIXED_SHARE_OPS)
        cutlass_fmha_add_ops_library(${DECODE_TARGET}_ops ${DECODE_SOURCES_PREPARE_SOURCES})
        cutlass_fmha_add_target(
          ${DECODE_TARGET}
          ${DECODE_SOURCES_ENTRY}
          $<TARGET_OBJECTS:${DECODE_TARGET}_ops>
          TEST_COMMAND_OPTIONS
          ${DECODE_TESTS}
          ${DECODE_BLHD_TESTS}
        )
      else()
        cutlass_fmha_add_target(
          ${DECODE_TARGET}
          ${DECODE_SOURCES}
          TEST_COMMAND_OPTIONS
          ${DECODE_TESTS}
          ${DECODE_BLHD_TESTS}
        )
      endif()
    endif()

    if(VARLEN_TARGET)
      cutlass_fmha_add_target(
        ${VARLEN_TARGET}
        ${VARLEN_SOURCES}
        TEST_COMMAND_OPTIONS
        ${VARLEN_PREFILL_TESTS}
        ${VARLEN_PREFILL_BLHD_TESTS}
      )
    endif()

    if(DECODE_VARLEN_TARGET)
      cutlass_fmha_add_target(
        ${DECODE_VARLEN_TARGET}
        ${DECODE_VARLEN_SOURCES}
        TEST_COMMAND_OPTIONS
        ${VARLEN_DECODE_TESTS}
        ${VARLEN_DECODE_BLHD_TESTS}
      )
    endif()

    foreach(TARGET ${PREFILL_TARGET} ${DECODE_TARGET} ${VARLEN_TARGET} ${DECODE_VARLEN_TARGET})
      target_compile_definitions(${TARGET} PRIVATE SHOW_DIFF=1)
    endforeach()
    if(HEAD_DIM EQUAL 72)
      continue()
    endif()

    # LSE output / sequence-parallel example (bf16 only; head dims of the original port).
    if (FORMAT STREQUAL "bf16" AND NOT HEAD_DIM EQUAL 256 AND NOT HEAD_DIM EQUAL 512)
      set(LSE_TARGET 06_xe_fmha_fwd_lse_hdim${HEAD_DIM}_${FORMAT})
      cutlass_fmha_add_target(
        ${LSE_TARGET}
        06_xe_fmha_fwd_lse.cpp
        TEST_COMMAND_OPTIONS
        ${LSE_TESTS}
        ${LSE_BLHD_TESTS}
      )
      target_compile_definitions(${LSE_TARGET} PRIVATE HEAD_DIM=${HEAD_DIM} SHOW_DIFF=1)
    endif()
  endforeach()
endforeach()

if(SYCL_TARGET_INTEL_GPU_CRI)
  foreach(FORMAT qbf16_kvfp8_e4m3_mmabf16 qbf16_kvfp8_e5m2_mmabf16)
    set(TARGET 06_xe_fmha_fwd_decode_hdim256_varlen_${FORMAT})
    cutlass_fmha_generate_sources(SOURCES ${TARGET}
      ${FMHA_FWD_DECODE_SOURCE} decode 256 ${FORMAT} VARLEN)
    set(BLHD_CI_TESTS)
    cutlass_fmha_get_blhd_tests(BLHD_TESTS ${FMHA_FWD_VARLEN_DECODE_TESTS})
    cutlass_fmha_add_target(${TARGET} ${SOURCES}
      TEST_COMMAND_OPTIONS ${FMHA_FWD_VARLEN_DECODE_TESTS} ${BLHD_TESTS})
    target_compile_definitions(${TARGET} PRIVATE SHOW_DIFF=1)
  endforeach()

  set(TEST_PD_MIXED_SMOKE
    "--batch=31 --num_heads_q=16 --num_heads_kv=1 --seq_len_qo=1024 --seq_len_kv=1024"
    "--seq_len_kv_cache=5120 --page_size=128 --is_causal --layout=NHD --verify=1 --warmup=1 --iterations=3")
  cutlass_fmha_add_target(
    06_xe_fmha_fwd_pd_mixed_hdim128_fp8_e4m3
    06_xe_fmha_fwd_pd_mixed.cpp
    $<TARGET_OBJECTS:06_xe_fmha_fwd_prefill_hdim128_fp8_e4m3_ops>
    $<TARGET_OBJECTS:06_xe_fmha_fwd_decode_hdim128_fp8_e4m3_ops>
    TEST_COMMAND_OPTIONS
    TEST_PD_MIXED_SMOKE
  )
  target_compile_definitions(06_xe_fmha_fwd_pd_mixed_hdim128_fp8_e4m3 PRIVATE
    FMHA_PD_MIXED_HDIM=128 FMHA_PD_MIXED_BF16=0
    FMHA_PD_MIXED_PREFILL_PREPARE=fmha_prefill_06_xe_fmha_fwd_prefill_hdim128_fp8_e4m3_prepare_op
    FMHA_PD_MIXED_DECODE_PREPARE=fmha_decode_06_xe_fmha_fwd_decode_hdim128_fp8_e4m3_prepare_op)
  target_link_options(06_xe_fmha_fwd_pd_mixed_hdim128_fp8_e4m3 PRIVATE
    -Xs "-options \"-igc_opts 'VISAOptions=-roundRobinAccSub'\"")

  set(TEST_PD_MIXED_BF16_D128_SMOKE
    "--batch=127 --num_heads_q=16 --num_heads_kv=2 --seq_len_qo=1024 --seq_len_kv=1024"
    "--seq_len_kv_cache=5120 --page_size=128 --is_causal --layout=NHD --verify=1 --warmup=1 --iterations=3")
  cutlass_fmha_add_target(
    06_xe_fmha_fwd_pd_mixed_hdim128_bf16
    06_xe_fmha_fwd_pd_mixed.cpp
    $<TARGET_OBJECTS:06_xe_fmha_fwd_prefill_hdim128_bf16_ops>
    $<TARGET_OBJECTS:06_xe_fmha_fwd_decode_hdim128_bf16_ops>
    TEST_COMMAND_OPTIONS
    TEST_PD_MIXED_BF16_D128_SMOKE
  )
  target_compile_definitions(06_xe_fmha_fwd_pd_mixed_hdim128_bf16 PRIVATE
    FMHA_PD_MIXED_HDIM=128 FMHA_PD_MIXED_BF16=1
    FMHA_PD_MIXED_PREFILL_PREPARE=fmha_prefill_06_xe_fmha_fwd_prefill_hdim128_bf16_prepare_op
    FMHA_PD_MIXED_DECODE_PREPARE=fmha_decode_06_xe_fmha_fwd_decode_hdim128_bf16_prepare_op)

  set(TEST_PD_MIXED_BF16_D256_SMOKE
    "--batch=31 --num_heads_q=8 --num_heads_kv=1 --seq_len_qo=1024 --seq_len_kv=1024"
    "--seq_len_kv_cache=5120 --page_size=128 --is_causal --layout=NHD --verify=1 --warmup=1 --iterations=3")
  cutlass_fmha_add_target(
    06_xe_fmha_fwd_pd_mixed_hdim256_bf16
    06_xe_fmha_fwd_pd_mixed.cpp
    $<TARGET_OBJECTS:06_xe_fmha_fwd_prefill_hdim256_bf16_ops>
    $<TARGET_OBJECTS:06_xe_fmha_fwd_decode_hdim256_bf16_ops>
    TEST_COMMAND_OPTIONS
    TEST_PD_MIXED_BF16_D256_SMOKE
  )
  target_compile_definitions(06_xe_fmha_fwd_pd_mixed_hdim256_bf16 PRIVATE
    FMHA_PD_MIXED_HDIM=256 FMHA_PD_MIXED_BF16=1
    FMHA_PD_MIXED_PREFILL_PREPARE=fmha_prefill_06_xe_fmha_fwd_prefill_hdim256_bf16_prepare_op
    FMHA_PD_MIXED_DECODE_PREPARE=fmha_decode_06_xe_fmha_fwd_decode_hdim256_bf16_prepare_op)
  # Isolate per-kernel named_barrier_init counts across 4/8/16/32-SG BF16 d=256 Mono kernels.
  target_link_options(06_xe_fmha_fwd_pd_mixed_hdim256_bf16 PRIVATE
    -fsycl-device-code-split=per_kernel)
endif()
