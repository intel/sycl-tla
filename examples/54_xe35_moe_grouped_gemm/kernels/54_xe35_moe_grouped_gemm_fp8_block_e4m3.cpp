/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief MoE grouped GEMM over a ragged (per-expert) token distribution --
           FP8 E4M3 with DeepSeek-style [128, 128] FP32 block scales
           (ScaleKind::kBlockFp8), folded in software around a plain DPAS (the
           block-scaled DPAS cannot carry a coarse-grid FP32 scale). One of
           three E4M3 scaling targets (see mxfp8_e4m3, fp8_tensor_e4m3). N and
           K should be multiples of 128 so the scale grid divides evenly.

    Build & run (from your build dir):

      $ ninja 54_xe35_moe_grouped_gemm_fp8_block_e4m3
      $ ./examples/54_xe35_moe_grouped_gemm/54_xe35_moe_grouped_gemm_fp8_block_e4m3 \
            --num_experts=32 --total_rows=16384 --n=4096 --k=4096

    Call with `--help` for the full option list.
*/

#include "../54_xe35_moe_grouped_gemm_runner.hpp"

int main(int argc, char const **argv) {
  return cutlass::moe::example::run_moe_example<cutlass::moe::example::Fp8BlockDtype>(
      argc, argv, "fp8_block_e4m3");
}
