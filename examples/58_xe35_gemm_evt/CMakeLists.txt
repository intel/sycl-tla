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

if (DEFINED SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)

set(TEST_DEFAULT "")
set(TEST_SINGLE_BATCH --l=1 --alpha=2 --beta=0)
set(TEST_RESIDUE --m=1000 --n=520 --k=200 --l=3)

foreach(OP
    lincomb
    lincomb_eltact
    lincomb_deeltact
    lincomb_per_row_bias
    lincomb_per_col_bias
    lincomb_per_row_bias_eltact
    lincomb_per_row_bias_eltact_aux
  )
  cutlass_example_add_executable(
    58_xe35_gemm_evt_${OP}
    58_xe35_gemm_evt_${OP}.cpp
    TEST_COMMAND_OPTIONS
    TEST_DEFAULT
    TEST_SINGLE_BATCH
    TEST_RESIDUE
  )
endforeach()

set(TEST_REDUCE_MAX --reduce=max)
set(TEST_REDUCE_SUM_RESIDUE --reduce=sum --m=1000 --n=520 --k=200 --l=3)
set(TEST_REDUCE_MAX_RESIDUE --reduce=max --m=1000 --n=520 --k=200 --l=3)
set(TEST_REDUCE_MAX_SPECIAL --reduce=max --special=1)
set(TEST_REDUCE_MAX_SPECIAL_RESIDUE --reduce=max --special=1 --m=1000 --n=520 --k=200 --l=3)

foreach(OP
    lincomb_row_reduction
    lincomb_col_reduction
  )
  cutlass_example_add_executable(
    58_xe35_gemm_evt_${OP}
    58_xe35_gemm_evt_${OP}.cpp
    TEST_COMMAND_OPTIONS
    TEST_DEFAULT
    TEST_REDUCE_MAX
    TEST_REDUCE_SUM_RESIDUE
    TEST_REDUCE_MAX_RESIDUE
    TEST_REDUCE_MAX_SPECIAL
    TEST_REDUCE_MAX_SPECIAL_RESIDUE
  )
endforeach()

# N is derived from the head split: N = num_head * (nope_dim + rope_dim).
set(TEST_SPLITK_SMALL_HEADS --num-head=2 --nope-dim=16 --rope-dim=32 --l=1)
set(TEST_SPLITK_RESIDUE_M --m=1000 --l=3)

cutlass_example_add_executable(
  58_xe35_gemm_evt_lincomb_splitk
  58_xe35_gemm_evt_lincomb_splitk.cpp
  TEST_COMMAND_OPTIONS
  TEST_DEFAULT
  TEST_SPLITK_SMALL_HEADS
  TEST_SPLITK_RESIDUE_M
)

# Softmax and Top-K + Softmax still run on the legacy Xe pipeline; see the NOTE in each source.
set(TEST_SOFTMAX_ROW --n=512)
set(TEST_SOFTMAX_ROW_BATCH --n=512 --l=3 --m=96 --k=128 --alpha=0.5 --beta=2)

cutlass_example_add_executable(
  58_xe35_gemm_evt_lincomb_softmax_row
  58_xe35_gemm_evt_lincomb_softmax_row.cpp
  TEST_COMMAND_OPTIONS
  TEST_SOFTMAX_ROW
  TEST_SOFTMAX_ROW_BATCH
)

set(TEST_TOPK_DEFAULT "")
set(TEST_TOPK_BATCH --m=100 --n=200 --k=96 --l=3)
set(TEST_TOPK_4_NEGATIVE --top-k=4 --n=24 --l=2 --alpha=-0.015625)

cutlass_example_add_executable(
  58_xe35_gemm_evt_lincomb_topk_softmax_col
  58_xe35_gemm_evt_lincomb_topk_softmax_col.cpp
  TEST_COMMAND_OPTIONS
  TEST_TOPK_DEFAULT
  TEST_TOPK_BATCH
  TEST_TOPK_4_NEGATIVE
)

endif()
