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
           mixed-precision MXFP4 x MXFP8: A in E4M3, B in E2M1, one UE8M0
           block scale per 32 K-elements per row on each operand
           (ScaleKind::kBlock), applied through the block-scaled DPAS. The
           narrower operand sets the verification tolerance: B's 4-bit E2M1.

    Build & run (from your build dir):

      $ ninja 54_xe35_moe_grouped_gemm_mxfp4_mxfp8
      $ ./examples/54_xe35_moe_grouped_gemm/54_xe35_moe_grouped_gemm_mxfp4_mxfp8 \
            --num_experts=32 --total_rows=16384 --n=4096 --k=4096

    Call with `--help` for the full option list.
*/

#include "../54_xe35_moe_grouped_gemm_runner.hpp"

int main(int argc, char const **argv) {
  return cutlass::moe::example::run_moe_example<cutlass::moe::example::Mxfp4Mxfp8Dtype>(
      argc, argv, "mxfp4_mxfp8");
}
