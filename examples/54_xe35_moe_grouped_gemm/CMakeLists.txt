# Copyright (c) 2025 - 2026 Intel Corporation. All rights reserved.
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

# CRI (Xe3p) only, self-gated like examples/51_xe35_block_scaled_grouped_gemm: the
# greedy kernel configs carry a single tile set (up to 256x512, a 64x64 per-subgroup
# accumulator) sized for CRI's 512-GRF mode; on 256-GRF that accumulator alone is the
# whole register file. A BMG-sized config would need its own validation.
if (DEFINED SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)

# Each binary runs one problem shape, verified by default -- the greedy scheduler's
# per-expert tile split fails numerically, not by crashing, so an unverified run
# would not catch a scheduling regression.
#
# Each dtype's ctests: one launch, verified, small shapes that together reach every
# runtime path of the kernel. LARGE / SMALL are the dtype's two tile heights and
# BLOCK_K its K tile (54_xe35_moe_grouped_gemm_kernels.hpp):
#   m_plan        every M-plan boundary: a SMALL tail, a padded LARGE tail, whole LARGE
#                 tiles, empty experts first and last; a partial last N tile
#   m_plan_scan   the same rows, experts found by scanning the row counts (--decode_plan=0)
#   no_rows       experts that are all empty: no tile at all
#   narrow_n_one_k_tile   N below one subgroup's N; exactly one K tile
#   wide_n_k_tail many N tiles, the last partial; a K tail
#   deferred_store more tiles than workgroups, so a workgroup runs LARGE after LARGE
#                 (stores the parked tile) and SMALL after LARGE (flushes it)
#   work_stealing the deferred_store rows with tiles claimed from the atomic counter
#                 (--work_stealing=1); the shapes above are small enough to keep the stride
#   many_experts  more experts than the decode plan builds in one pass (32 subgroups x 16 lanes)
set(TEST_COMMON "--iterations=1 --verify=1")
# One target per dtype: each .cpp names one Dtype and shares the runner header, so a
# dtype's device code is only compiled into its own binary. Everything is header-only
# and reached from that one .cpp, so there is nothing else to link.
set(MOE_GEMM_DTYPES
  bf16
  fp8_tensor_e4m3
  fp8_block_e4m3
  mxfp8_e4m3
  mxfp4_e2m1
  mxfp4_mxfp8
  int4_int8
)

if(NOT "${DPCPP_HOST_COMPILER}" MATCHES "g\\+\\+")
  foreach(DTYPE IN LISTS MOE_GEMM_DTYPES)
    set(TARGET_NAME 54_xe35_moe_grouped_gemm_${DTYPE})
    set(LARGE 256)
    set(SMALL 192)
    set(BLOCK_K 64)
    if(DTYPE STREQUAL "fp8_block_e4m3")
      set(LARGE 128)
      set(SMALL 64)
    elseif(DTYPE STREQUAL "bf16")
      set(BLOCK_K 32)
    elseif(DTYPE STREQUAL "mxfp4_e2m1")
      set(BLOCK_K 128)
    endif()
    # The K tail stays a whole number of 32-wide MX scale groups (16 for bf16, whose K tile is 32).
    set(K_TAIL_STEP 32)
    if(DTYPE STREQUAL "bf16")
      set(K_TAIL_STEP 16)
    endif()
    math(EXPR SMALL_TAIL "${SMALL} + 1")
    math(EXPR LARGE_TAIL "${LARGE} + 1")
    math(EXPR TWO_LARGE_SMALL "2 * ${LARGE} + ${SMALL}")
    math(EXPR TWO_LARGE_SMALL_TAIL "2 * ${LARGE} + ${SMALL} + 1")
    math(EXPR MANY_LARGE "40 * ${LARGE} + 1")
    math(EXPR K_TAIL "4 * ${BLOCK_K} + ${K_TAIL_STEP}")
    set(M_PLAN_ROWS "0,1,${SMALL},${SMALL_TAIL},${LARGE},${LARGE_TAIL},${TWO_LARGE_SMALL},${TWO_LARGE_SMALL_TAIL},0")
    set(TEST_M_PLAN "--rows_per_expert=${M_PLAN_ROWS} --n=768 --k=256 ${TEST_COMMON}")
    set(TEST_M_PLAN_SCAN "--rows_per_expert=${M_PLAN_ROWS} --n=768 --k=256 --decode_plan=0 ${TEST_COMMON}")
    set(TEST_NO_ROWS "--rows_per_expert=0,0,0 --n=512 --k=256 ${TEST_COMMON}")
    set(TEST_NARROW_N_ONE_K_TILE "--rows_per_expert=${SMALL_TAIL},${LARGE_TAIL} --n=64 --k=${BLOCK_K} ${TEST_COMMON}")
    set(TEST_WIDE_N_K_TAIL "--rows_per_expert=${SMALL_TAIL},${LARGE_TAIL} --n=2880 --k=${K_TAIL} ${TEST_COMMON}")
    set(TEST_DEFERRED_STORE "--rows_per_expert=${MANY_LARGE},${LARGE_TAIL} --n=4096 --k=256 ${TEST_COMMON}")
    set(TEST_WORK_STEALING "--rows_per_expert=${MANY_LARGE},${LARGE_TAIL} --n=4096 --k=256 --work_stealing=1 ${TEST_COMMON}")
    set(TEST_MANY_EXPERTS "--num_experts=600 --total_rows=1200 --n=512 --k=256 ${TEST_COMMON}")
    cutlass_example_add_executable(
      ${TARGET_NAME}
      kernels/${TARGET_NAME}.cpp
      TEST_COMMAND_OPTIONS
      TEST_M_PLAN
      TEST_M_PLAN_SCAN
      TEST_NO_ROWS
      TEST_NARROW_N_ONE_K_TILE
      TEST_WIDE_N_K_TAIL
      TEST_DEFERRED_STORE
      TEST_WORK_STEALING
      TEST_MANY_EXPERTS
    )
    target_compile_definitions(${TARGET_NAME}
      PRIVATE CUTE_ENABLE_XE_BLOCK_2D_ASSERT)
    if(NOT DPCPP_SYCL_TARGET STREQUAL "spir64")
      target_link_options(${TARGET_NAME} PRIVATE -Xs "-options \"-igc_opts 'VectorAliasBBThreshold=10000'\"")
    endif()
  endforeach()
endif()

endif()
