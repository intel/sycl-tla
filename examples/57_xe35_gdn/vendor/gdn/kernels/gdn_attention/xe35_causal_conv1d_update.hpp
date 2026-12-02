/***************************************************************************************************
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
 **************************************************************************************************/
#pragma once

/*!
  \file xe35_causal_conv1d_update.hpp
  \brief Public C++ API for the single-token (decode) causal conv1d state update.

  The decode-step counterpart to xe35_chunk_causal_conv1d.hpp. Prefill consumes a
  packed variable-length batch and leaves a rolling window of the last `taps`
  conv *inputs* in the state pool; this consumes one new token per sequence,
  emits that token's conv output, and rolls the pool forward by one.
*/

#include "cutlass/cutlass.h"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d.hpp"  // ConvAct, kMaxConvWidth
#include <sycl/sycl.hpp>

namespace gdn {

/// Per-launch problem description for the decode-step conv1d update.
///
/// Two input modes, selected by `apply_qkv_split`:
///
///   false -- the plain FlashInfer form. `x` is [batch_size, conv_dim] in the
///            conv channel order [q | k | v], and `y` receives the conv output
///            in the same layout. num_*_heads / head_*_dim are still required,
///            since they define conv_dim and hence the weight and pool layout.
///   true  -- the GDN decode form. `x` is one mixed_qkvz row per sequence and
///            the output is split into q / k / v exactly as prefill writes them
///            (one token each), optionally with the fused q/k L2 norm.
struct GDNConvUpdateArguments {
  // ---- shape ----
  int batch_size;   ///< decode sequences, one new token each
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  int conv_width;   ///< W, in [2, kMaxConvWidth]; taps == W - 1

  /* ---- inputs (device pointers) ----
   * With apply_qkv_split, `x` follows GDNConvArguments::mixed_qkvz's channel
   * order (including the z channels, which are skipped) and `reorder_input`
   * selects between the two accepted orders. Without it, `x` is a dense
   * [batch_size, conv_dim] block in conv channel order. */
  const void* x;             ///< [batch_size, row_elems] T -- see above
  const void* conv_weight;   ///< [conv_dim, conv_width]                            T
  /* The same weights transposed to tap-major, REQUIRED. The step convolves
   * through cute::conv1d_dw, which needs a channel's W taps in one lane (see
   * GDNConvArguments::conv_weight_tap_major); a decode step runs once per token,
   * so it cannot afford a transpose per launch. Build it once at model load. */
  const void* conv_weight_tap_major; ///< [conv_width, conv_dim]                    T
  const void* conv_bias;     ///< [conv_dim] or nullptr                             T
  /* Pool slot per sequence. A slot equal to `pad_slot_id` marks an inactive
   * batch entry: no state is read or written and no output row is produced for
   * it. Unlike prefill, the output row is left UNTOUCHED rather than zeroed --
   * a decode step's consumer indexes by sequence and skips padded entries
   * itself, and zeroing would destroy a caller's persistent q/k/v buffer. */
  const int* conv_state_indices;  ///< [batch_size]                                 int32

  /* ---- conv state pool (in/out) ----
   * Read and rewritten in place: each decode sequence owns its slot for the
   * duration of the launch, so unlike prefill there is no cross-work-group
   * hazard and no commit kernel. Same [slot, tap, channel] layout and the same
   * stride rules as GDNConvArguments::conv_state (stride_chan == 1). */
  void* conv_state;          ///< [pool_slots, taps, conv_dim]                      T
  int conv_state_stride_slot;
  int conv_state_stride_tap;
  int conv_state_stride_chan;

  /* ---- outputs (device pointers) ----
   * With apply_qkv_split, q/k/v receive one token per sequence:
   *   q, k : [batch_size, num_k_heads, head_k_dim]
   *   v    : [batch_size, num_v_heads, head_v_dim]
   * which is the same per-token layout prefill writes, so a decode step can
   * append straight into a chunk-padded buffer at the right row. Without the
   * split, `y` receives [batch_size, conv_dim] and q/k/v are ignored. */
  void* q;
  void* k;
  void* v;
  void* y;

  // ---- knobs ----
  ConvAct activation = ConvAct::silu;
  bool apply_qkv_split = false;
  /* Fused per-head q/k L2 norm + q's 1/sqrt(head_k_dim) scale, the same
   * function stage 0 applies under GDNConvArguments::fuse_l2norm. Requires
   * apply_qkv_split (there are no head boundaries without it). */
  bool apply_l2norm = false;
  bool reorder_input = false;
  int pad_slot_id = -1;
};

/// Convolved channel count for a decode problem: identical to the prefill
/// definition, since both index the same weights and the same pool.
inline int conv_update_channel_count(GDNConvUpdateArguments const& args) {
  return args.num_k_heads * 2 * args.head_k_dim +
         args.num_v_heads * args.head_v_dim;
}

/* Launch the decode-step conv1d update on an in-order queue.
 *   T : activation dtype (bfloat16_t)
 *
 * One kernel, one submit; asynchronous. The state pool is updated in place, so
 * back-to-back decode steps on the same queue chain correctly without a host
 * wait. Returns:
 *   kSuccess             -- submitted (or a no-op for batch_size == 0).
 *   kErrorInvalidProblem -- non-positive shapes, num_v_heads % num_k_heads != 0,
 *                           conv_width outside [2, kMaxConvWidth], apply_l2norm
 *                           without apply_qkv_split, conv_weight_tap_major
 *                           null, and every layout the prefill launcher rejects
 *                           (head_k_dim or kv_ratio * head_v_dim not a multiple
 *                           of 32, a conv_state layout block2D cannot address,
 *                           a fused norm beyond the register bound).
 * Device pointers are NOT validated; nullable ones are called out per field. */
template <typename T>
cutlass::Status causal_conv1d_update_launch(
    sycl::queue& queue,
    GDNConvUpdateArguments const& args);

} // namespace gdn
