/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief Flash Attention V2 Prefill with LSE output & Sequence-Parallel combine

    This example exercises the LSE output feature of the FMHA forward kernel
    (`float *Lse` in the kernel arguments, written by FMHAFwdEpilogue when it is
    built with EnableLSE). It performs a sequence-parallel (SP) validation:

      * The full KV sequence is split into `--seq_chunk_len`-sized chunks.
      * For every chunk the kernel is launched with seq_len_kv = chunk length,
        producing a partial output O_c and a partial base-2 log-sum-exp LSE_c.
      * The partials are combined on the host using only the LSE values:
            M   = max_c  LSE_c
            w_c = 2^(LSE_c - M)
            O   = sum_c (w_c * O_c) / sum_c w_c
      * The combined output is compared against a full-sequence reference, the
        kernel LSE is compared against a host log-sum-exp reference, and the
        performance of the single full launch vs the chunked SP launches is
        reported.

    Supported: bf16, non-causal, non-varlen, HND or NHD layout, no cached/paged KV.

    Build & run (from your build dir):
      $ ninja 06_xe_fmha_fwd_lse_hdim128_bf16
      $ ./examples/06_bmg_flash_attention/targets/06_xe_fmha_fwd_lse_hdim128_bf16 \
            --batch=2 --num_heads_q=4 --seq_len_qo=512 --seq_len_kv=512 --seq_chunk_len=128

    Call with `--help` for information about available options.
*/

#include "06_xe_fmha_fwd_runner.hpp"

#ifndef HEAD_DIM
#error "HEAD_DIM must be defined"
#endif

int main(int argc, const char **argv) {
  Options options;

  options.parse(argc, argv, 512, HEAD_DIM);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }

  if (options.error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  if (options.head_size_qk != HEAD_DIM || options.head_size_vo != HEAD_DIM) {
    std::cerr << "Error: this binary runs head dimension " << HEAD_DIM
              << "; --head_size_qk / --head_size_vo must be " << HEAD_DIM << "." << std::endl;
    return -1;
  }
  if (options.is_causal || options.varlen) {
    std::cerr << "Error: the sequence-parallel LSE example does not support --is_causal or --varlen." << std::endl;
    return -1;
  }
  if (options.seq_len_kv_cache > 0 || options.page_size > 0) {
    std::cerr << "Error: the sequence-parallel LSE example does not support cached/paged KV." << std::endl;
    return -1;
  }
  // bf16 non-causal prefill tiles, matching XeFmhaFwdPrefillBase<HEAD_DIM>
  // (flash_attention_v2/device/prefill/mha_fwd_prefill_base.hpp).
#if HEAD_DIM == 64
#if !(SYCL_INTEL_TARGET == 35)
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
#else
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
#endif
#elif HEAD_DIM == 96
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _96>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
#elif HEAD_DIM == 128
#if !(SYCL_INTEL_TARGET == 35)
  using ShapeQK = Shape<_256, _32, _32>;
  using ShapePV = Shape<_256, _32, _32>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
#else
  using ShapeQK = Shape<_512, _64, _64>;
  using ShapePV = Shape<_512, _64, _64>;
  using ShapeOut = Shape<_512, _128>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
#endif
#elif HEAD_DIM == 192
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _192>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
#else
#error "Unsupported HEAD_DIM"
#endif

  constexpr int PipelineStages = 2;

  SequenceParallelRunner<ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, PipelineStages> runner;
  CUTLASS_CHECK(runner.run_sp(options));
  return 0;
}
