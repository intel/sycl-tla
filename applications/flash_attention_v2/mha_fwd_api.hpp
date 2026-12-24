/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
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
 ***************************************************************************************************/
/*! \file
    \brief Xe FMHA forward API (declarations only).
*/
#pragma once

#include "mha_fwd_arguments.hpp"

namespace MHA_NAMESPACE::device {

// The entry points are function templates on the head dimension, called as
// xe_fmha_fwd_<name><HeadDim>(args): including a definition header then compiles the kernels of
// a head dimension and all its data formats only in a translation unit that calls the entry
// point for that head dimension. The build compiles the prefill entry points one data format
// per translation unit instead (detail::fmha_fwd_run_part / fmha_fwd_dispatch_parts).
//
// Each call selects the kernel, allocates its paging metadata and workspace on args.queue,
// launches and waits for args.queue, so it takes host time on top of the kernel. A caller that
// repeats calls of one shape can prepare once with detail::fmha_fwd_prepare() and launch the
// returned detail::FmhaFwdOperation with update() and run().

// FMHA forward prefill entry points, one per data-format family, with the head dimension
// N = 64, 96, 128, 192, 256 or 512 as template argument (base and varlen also N = 72, bf16 only;
// 512: no FP4 data and no varlen):
//   xe_fmha_fwd_prefill_base<N>                  bf16 / fp8 / fp4 data
//   xe_fmha_fwd_prefill_mxfp<N>                  MX block-scaled data
//   xe_fmha_fwd_prefill_mixed_precision<N>       fp16 / bf16 Q with fp8 / MX fp8 K/V on the fp16 / bf16 / fp8 MMA
//   xe_fmha_fwd_prefill_qfp16_kvfp8_mmafp16<N>   fp16 Q with fp8 / MX fp8 K/V on the fp16 MMA
//   xe_fmha_fwd_prefill_qbf16_kvfp8_mmabf16<N>   bf16 Q with fp8 K/V on the bf16 MMA
//   xe_fmha_fwd_prefill_qbf16_kvfp8_mmafp8<N>    bf16 Q with fp8 K/V on the fp8 MMA (Q quantized in-kernel)
//   xe_fmha_fwd_prefill_varlen<N>                variable sequence lengths (cu_seqlens_*)
// Each launches once on args.queue and waits for completion. Returns 0 on success and -1
// otherwise. xe_fmha_fwd_prefill_base<HeadDim>() is defined in device/prefill/mha_fwd_prefill_base.hpp.
template <int HeadDim> int xe_fmha_fwd_prefill_base(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_mxfp(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_mixed_precision(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_qfp16_kvfp8_mmafp16(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_qbf16_kvfp8_mmabf16(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_qbf16_kvfp8_mmafp8(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_prefill_varlen(FmhaFwdArguments const& args);

// FMHA forward decode entry points, one per data-format family, with the head dimension
// N = 64, 96, 128, 192, 256 or 512 as template argument (512: no FP4 data or varlen):
//   xe_fmha_fwd_decode_base<N>                   bf16 / fp8 / fp4 data
//   xe_fmha_fwd_decode_mxfp<N>                   MX block-scaled data
//   xe_fmha_fwd_decode_mixed_precision<N>        fp16 / bf16 Q with fp8 / MX fp8 K/V on the fp16 / bf16 / fp8 MMA
//   xe_fmha_fwd_decode_qfp16_kvfp8_mmafp16<N>    fp16 Q with fp8 / MX fp8 K/V on the fp16 MMA
//   xe_fmha_fwd_decode_qbf16_kvfp8_mmabf16<N>    bf16 Q with fp8 K/V on the bf16 MMA
//   xe_fmha_fwd_decode_qbf16_kvfp8_mmafp8<N>     bf16 Q with fp8 K/V on the fp8 MMA (Q quantized in-kernel)
//   xe_fmha_fwd_decode_varlen<N>                 one query token per request with variable KV lengths
//                                                (cu_seqlens_*); bf16-Q mixed-KV support is limited to
//                                                CRI N=256, E4M3/E5M2 K/V and bf16 MMA (scalar descales)
// Each launches once on args.queue and waits for completion. Returns 0 on success and -1
// otherwise. xe_fmha_fwd_decode_base<HeadDim>() is defined in device/decode/mha_fwd_decode_base.hpp.
//
// xe_fmha_fwd_decode_varlen<N> requires an in-order args.queue, cu_seqlens_q[b + 1] -
// cu_seqlens_q[b] == 1 and a positive KV length (cu_seqlens_kv or seqused_kv, plus the optional
// cu_seqlens_kv_cache) for every request. Q/O are contiguous [batch, num_heads_q, 1, head_dim]
// (stride_q = stride_o = {head_dim, head_dim, num_heads_q * head_dim}). K/V of request b start
// at its first logical page; with kv_pool_rows > 0 page ids instead index one head-major page
// pool whose head stride is kv_pool_rows * head_dim. This layout is fixed: the strides are
// checked against it rather than read as NHD or HND, so the Q sequence stride, unused for one
// query row, may take any value (e.g. num_heads_q * head_dim for a [batch, 1, heads, dim] view).
// The single query token of a request attends to its whole KV sequence, so args.is_causal does
// not change the result; args.window_left (a sliding window) still does.
template <int HeadDim> int xe_fmha_fwd_decode_base(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_mxfp(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_mixed_precision(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_qfp16_kvfp8_mmafp16(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_qbf16_kvfp8_mmabf16(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_qbf16_kvfp8_mmafp8(FmhaFwdArguments const& args);
template <int HeadDim> int xe_fmha_fwd_decode_varlen(FmhaFwdArguments const& args);

// FMHA forward Prefill + Decode single-kernel co-execution entry point (CRI / Xe3p:
// HeadDim = 128 for FP8 E4M3 and BF16; HeadDim = 256 for BF16). Launches one unified 8-SG or
// 16-SG/WG kernel covering both args.prefill and args.decode on the shared in-order queue and
// waits for completion. Returns 0 on success and -1 otherwise.
// Defined in device/pd_mixed/mha_fwd_pd_mixed.hpp.
template <int HeadDim> int xe_fmha_fwd_pd_mixed_base(FmhaFwdPdMixedArguments const& args);

} // namespace MHA_NAMESPACE::device
