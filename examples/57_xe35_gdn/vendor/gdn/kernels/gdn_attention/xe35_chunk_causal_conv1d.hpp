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
  \file xe35_chunk_causal_conv1d.hpp
  \brief Public C++ API for the Xe35 chunkwise GDN causal conv1d front-end
         ("stage 0").

  It runs ahead of the chunk kernel in xe35_chunk_gated_delta_rule.hpp: it takes
  the mixed QKV(Z) projection straight out of the model's in_proj and produces
  exactly the tensors GDNArguments wants:

    mixed_qkvz --> depthwise causal conv1d (width W) --> act --> [optional
                   q/k L2 norm] --> q, k, v  (chunk-padded, token-major)
    mixed_ba   --> raw b, raw a (transposed) ([num_v_heads, tvs])

  and rolls the per-sequence conv state pool forward so a subsequent decode
  step can continue the stream.

  Like the chunk kernel this is a lightweight API surface: it pulls in no
  device code, so host-only consumers (the host reference, shape validators)
  can depend on it freely. To actually launch, include
  xe35_chunk_causal_conv1d_kernels.hpp.

  Two deliberate differences from the upstream Xe2 kernel this was ported from
  (vllm-xpu-kernels csrc/xpu/gdn_attn/xe_2/chunk_causal_conv1d_xe2.hpp):

    - The grid covers *virtual* (chunk-padded) tokens, not just real ones, and
      writes zeros into the padded rows of q/k/v/a/b. Upstream dispatches over
      real tokens only and relies on the caller having zero-filled the output
      tensors; making it self-contained here removes a silent-garbage failure
      mode, and costs at most kChunkSize-1 extra token rows per sequence.
    - The conv state pool slot stride is caller-supplied, so a pool with padded
      slots can be passed without a copy. The layout within a slot is fixed at
      [tap, channel] with unit channel stride, which is what the block2D loads
      need (see GDNConvArguments::conv_state).

  The convolution runs on cute::conv1d_dw over block2D tiles; there is one
  implementation and no fallback, so a layout it cannot handle is rejected at
  launch rather than silently routed to slower code.

*/

#include "cutlass/cutlass.h"
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule.hpp"  // kChunkSize
#include <sycl/sycl.hpp>

namespace gdn {

/// Pointwise activation applied to the conv output before the (optional) L2
/// norm. `swish` with beta == 1 is `silu`; both are kept so the enum maps 1:1
/// onto the activation strings the Python-side contracts accept
/// ("silu" / "swish" / "").
enum class ConvAct { none, silu, swish };

/// Where chunk_gdn_with_conv_launch runs the conv.
///
/// kSeparateKernel (default): stage 0 as its own launches -- the conv kernel,
/// then the conv-state commit -- ahead of the two chunk launches.
///
/// kChunkKernels: inside the chunk kernels, two launches in all. Launch 1
/// convolves its chunk's q/k, stores them and takes the q/k norms from the
/// conv's registers; launch 2 convolves v per chunk straight from mixed_qkvz
/// (v is never stored) and commits the conv state. Launch 1 reads the raw a
/// and b from mixed_ba directly, so they are never stored; a's buffer takes
/// launch 1's gate cumsum when GDNArguments::g_cumsum_workspace is null, and
/// b's its post-sigmoid beta when beta_workspace is null. Launch 2 runs
/// unsplit: a forced GDNArguments::cp_segments is ignored, since one
/// work-group convolves each sequence's v. It runs as kSeparateKernel, never as
/// an error, for every call it cannot run (see GDNConvArguments::placement),
/// for head_k_dim > 128 (its launch 2 does not fit 512 GRF there) and for
/// prefills with fewer chunks x k_heads than half of launch 1's groups, where
/// the in-kernel q/k conv runs on too few sub-groups. get_conv_launch_plan()
/// tells a caller which placement a call runs and which buffers it touches.
enum class ConvPlacement { kSeparateKernel, kChunkKernels };

/// Largest conv width ConvPlacement::kChunkKernels is instantiated for.
constexpr int kMaxChunkKernelConvWidth = 4;

/// Largest conv width the kernel is instantiated for. The taps are fully
/// unrolled against a compile-time width (the register-resident shift window is
/// sized by it), so the launcher dispatches a template instantiation per width
/// and rejects anything outside [2, kMaxConvWidth]. Width 4 is what GDN models
/// use; the rest exist so the kernel is not silently single-purpose.
constexpr int kMaxConvWidth = 8;

namespace detail {
/* bf16 channels one d32 block2D message carries: 16 dwords x 2 bf16. This is
 * the hardware ceiling (XE_Copy_Op_2D_Base asserts Bits * Width <= 8 * 64), and
 * using the same Bits/AtomWidth for src, wgt, bias and dst is what makes all
 * four fragments agree on which lane holds which channel. */
constexpr int kConvChanPerBlock = 32;
}  // namespace detail

/// Per-launch problem description for the conv1d front-end.
///
/// Channel layout. The conv runs over
///   conv_dim = num_k_heads * (2 * head_k_dim) + num_v_heads * head_v_dim
/// channels laid out [q | k | v] (the z channels ride along in mixed_qkvz but
/// are NOT convolved, and the a/b gates are not part of conv_dim at all).
/// head_k_dim and kv_ratio * head_v_dim must be multiples of 32, so that no
/// 32-channel block2D tile straddles two of q / k / v.
struct GDNConvArguments {
  // ---- shape ----
  int batch_size;            ///< number of sequences (== query_start_loc.size - 1)
  int total_seqlen;          ///< total real tokens (unpadded)
  int total_virtual_seqlen;  ///< padded grid extent; packed_outputs permits 0 to infer a safe bound
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  int conv_width;            ///< W, in [2, kMaxConvWidth]; taps == W - 1

  /* ---- inputs (device pointers) ----
   * mixed_qkvz is indexed by REAL token. Two accepted channel orders, selected
   * by `reorder_input`:
   *   false (default, vLLM in_proj order): per k-head groups, i.e.
   *     [token][k_head][q(head_k_dim) | k(head_k_dim) | v(kv_ratio*head_v_dim)
   *             | z(kv_ratio*head_v_dim)]
   *   true  (pre-split): three contiguous blocks, q for all heads, then k for
   *     all heads, then v, then z.
   * where kv_ratio == num_v_heads / num_k_heads. */
  const void* mixed_qkvz;    ///< [total_seqlen, num_k_heads * (2*head_k_dim + 2*kv_ratio*head_v_dim)] T
  const void* mixed_ba;      ///< [total_seqlen, 2 * num_v_heads]                   T
  const void* conv_weight;   ///< [conv_dim, conv_width]                            T
  /* The SAME weights, transposed to tap-major. Optional; nullptr means "the
   * launcher should build it in conv_weight_tap_major_tmp".
   *
   * Why a second layout: the convolution runs through
   * cute::conv1d_dw, which needs all W taps of a channel resident in one lane's
   * register fragment. A block2D load reads a (rows x channels) tile with
   * channels stride-1, so a channel-major [conv_dim, W] surface can only deliver
   * one tap per lane per message -- W separate 1-row loads, or a transpose.
   * Tap-major turns it into a single (W x 32) message.
   * */
  const void* conv_weight_tap_major; ///< [conv_width, conv_dim] or nullptr         T
  const void* conv_bias;     ///< [conv_dim] or nullptr                             T
  const int* query_start_loc;///< [batch_size + 1] packed seq boundaries            int32
  /* Conv-state pool slot per sequence. A slot equal to `pad_slot_id` marks a
   * padded batch entry: the kernel writes no output rows and touches no state
   * for it. Mirrors vLLM's PAD_SLOT_ID convention. */
  const int* cache_indices;  ///< [batch_size]                                      int32
  /* has_initial_state[b] selects whether the leading taps of sequence b come
   * from conv_state[cache_indices[b]] or are zero-padded. nullptr is treated as
   * "every sequence continues an existing stream", matching the same-named
   * field in GDNArguments. */
  const bool* has_initial_state;///< [batch_size] or nullptr                        bool
  /* Reserved; MUST be nullptr. A per-token source gather breaks the contiguous
   * block2D row load, so a non-null value is rejected with kErrorInvalidProblem.
   * Kept in the struct so its layout does not move. */
  const int* token_indx;

  /* ---- conv state pool (in/out, device pointers) ----
   * A rolling window of the last `taps` conv INPUTS per channel, tap 0 oldest,
   * laid out [slot, tap, channel]:
   *   conv_state[slot * stride_slot + tap * stride_tap + chan]
   * stride_chan must be 1, stride_tap a multiple of 16 B and stride_slot a
   * multiple of 64 B (block2D pitch and base alignment). The source library
   * [slot, chan, tap] layout is not supported. Read at the start of each
   * sequence (gated by has_initial_state) and rewritten with that sequence's
   * trailing taps. */
  void* conv_state;          ///< [pool_slots, taps, conv_dim]                      T
  int conv_state_stride_slot;
  int conv_state_stride_tap;
  int conv_state_stride_chan;

  // ---- outputs (device pointers) ----
  /* Token-major: chunk-padded by default, or total_seqlen rows when
   * packed_outputs is true, matching GDNArguments::packed_inputs.
   * Rows belonging to chunk padding are written as zeros. */
  void* q;                   ///< [total_virtual_seqlen, num_k_heads, head_k_dim]   T
  void* k;                   ///< [total_virtual_seqlen, num_k_heads, head_k_dim]   T
  void* v;                   ///< [total_virtual_seqlen, num_v_heads, head_v_dim]   T
  /* Both gates are written RAW: the chunk kernel sigmoids b and softplus/cumsums
   * a at their load sites, so activating here would apply either one twice. */
  float* b;                  ///< [num_v_heads, total_virtual_seqlen]  raw          FP32
  float* a;                  ///< [num_v_heads, total_virtual_seqlen]  raw          FP32
  /* The z gate, reordered but otherwise untouched, indexed by REAL token. The
   * chunk kernel has no fused gated RMSNorm, so nothing in-tree consumes it;
   * pass nullptr to skip the reorder entirely and save the traffic. */
  void* z;                   ///< [total_seqlen, num_v_heads, head_v_dim] or nullptr T

  /* ---- workspace (device pointer, allocated by caller) ----
   * Destination for the tap-major weight transpose. Required when
   * conv_weight_tap_major is nullptr, ignored otherwise; size with
   * get_conv_workspace_sizes(). */
  void* conv_weight_tap_major_tmp; ///< [conv_width, conv_dim] or nullptr           T

  // ---- knobs ----
  ConvAct activation = ConvAct::silu;
  /* Fold the per-head q/k L2 norm (and q's 1/sqrt(head_k_dim) scale) into this
   * stage. When true, set GDNArguments::qk_prenormalized on the follow-on chunk
   * launch so stage 1 skips its own norm prologue -- that is the point of the
   * fusion: stage 1 stops reading q/k to normalize them and stops writing them
   * back. Leaving both false is also valid and numerically equivalent. */
  bool fuse_l2norm = false;
  bool reorder_input = false;///< see the mixed_qkvz note above
  int pad_slot_id = -1;
  /* Elements per mixed_qkvz row. 0 (default) means the documented
   * num_k_heads * (2*head_k_dim + 2*kv_ratio*head_v_dim), i.e. z rides in the
   * row. A nonzero value describes a row that carries no z -- the layout of
   * models whose z comes from a separate projection (vLLM's mixed_qkv) -- and
   * requires reorder_input == true, z == nullptr, a value >= conv_dim and a
   * 16 B multiple. Columns past conv_dim are never read. */
  int mixed_qkvz_row_elems = 0;
  /* Under fuse_l2norm, whether q is also multiplied by 1/sqrt(head_k_dim).
   * true is the GDN pipeline's contract (GDNArguments::scale == 0 then);
   * false emits unit-norm q, and the chunk launch applies its own nonzero
   * GDNArguments::scale to the output instead. */
  bool fuse_l2norm_scale_q = true;
  /* Write q/k/v and head-major a/b at real token offsets. The virtual
   * extent is optional in this mode: 0 uses a safe grid bound, while a
   * supplied extent must cover the per-sequence chunk padding as in padded
   * mode. Output sizing always uses total_seqlen; no host read is needed. */
  bool packed_outputs = false;
  /* false: q/k/v are token-major. true: q/k/v are written chunk-blocked per
   * head, [ceil(T / 16)][heads][16][head_dim] (the layout FlashKDA prefill
   * reads), at element (t / 16) * 16 * row_elems + h * 16 * head_dim
   * + (t % 16) * head_dim + d, with t the real (packed) token. Requires
   * packed_outputs; q/k/v hold round_up(total_seqlen, 16) rows, and the rows
   * past total_seqlen are not written. a, b and z are unaffected. */
  bool chunk_blocked_outputs = false;
  /* Only read by chunk_gdn_with_conv_launch; see ConvPlacement. kChunkKernels
   * runs as kSeparateKernel unless fuse_l2norm == false,
   * chunk_blocked_outputs == false, conv_width <= kMaxChunkKernelConvWidth,
   * the int32 query_start_loc is shared with GDNArguments and the mixed_qkvz
   * row is a 64 B multiple; get_conv_launch_plan() reports the outcome and the
   * buffers it touches. It takes no pad slots, as the chunk kernels take none.
   * The raw a and b are not stored: a's buffer holds launch 1's gate cumsum
   * when GDNArguments::g_cumsum_workspace is null, and b's the post-sigmoid
   * beta when beta_workspace is null (padded inputs only; packed inputs
   * require beta_workspace, as always). With neither b nor beta_workspace the
   * call is kErrorInvalidProblem, as it is on the separate path, which
   * writes b. */
  ConvPlacement placement = ConvPlacement::kSeparateKernel;
  /* kChunkKernels only. true (default) rounds launch 2's in-kernel V to T as
   * stage 0 stores it, so V is bit-identical to kSeparateKernel's (the outputs
   * still differ by launch 1's norm summation order).
   * false keeps it fp32: one rounding fewer, slightly faster end to end, and
   * within the type's tolerance of the reference, but no longer bit-equal to
   * it (about 2x the state error of the bf16 path against the host oracle). */
  bool round_v = true;
};

/// Elements per mixed_qkvz row, resolving the 0 default of mixed_qkvz_row_elems.
inline int conv_src_row_elems(GDNConvArguments const& args) {
  if (args.mixed_qkvz_row_elems != 0) return args.mixed_qkvz_row_elems;
  const int v_dim = (args.num_v_heads / args.num_k_heads) * args.head_v_dim;
  return args.num_k_heads * (2 * args.head_k_dim + 2 * v_dim);
}

/// Convolved channel count: q and k for every k-head, v for every v-head.
/// The z channels are present in mixed_qkvz but are not convolved.
inline int conv_channel_count(GDNConvArguments const& args) {
  return args.num_k_heads * 2 * args.head_k_dim +
         args.num_v_heads * args.head_v_dim;
}

/* Workspace size (in elements of T) required for a given problem. */
struct GDNConvWorkspaceSizes {
  /* Zero if the caller supplies conv_weight_tap_major. */
  size_t conv_weight_tap_major_elems;
};
inline GDNConvWorkspaceSizes get_conv_workspace_sizes(GDNConvArguments const& args) {
  GDNConvWorkspaceSizes out;
  out.conv_weight_tap_major_elems =
      args.conv_weight_tap_major != nullptr
          ? 0
          : static_cast<size_t>(args.conv_width) *
                static_cast<size_t>(conv_channel_count(args));
  return out;
}

/* Launch the conv1d front-end on an in-order queue.
 *   T : activation dtype (bfloat16_t)
 *
 * Submits three to five kernels back-to-back with no host wait (the weight
 * transpose when conv_weight_tap_major is nullptr, the conv, the b/a reorder,
 * the z reorder when z is non-null, and the conv-state commit), so `queue` MUST
 * be in-order. The call is asynchronous. Returns:
 *   kSuccess             -- submitted (or a no-op for an empty problem).
 *   kErrorInvalidProblem -- bad head counts / head dims, conv_width outside
 *                           [2, kMaxConvWidth], num_v_heads % num_k_heads != 0,
 *                           head_k_dim or kv_ratio * head_v_dim not a multiple
 *                           of 32, a conv_state layout block2D cannot address
 *                           (see conv_state), a non-null token_indx, no
 *                           tap-major weights and no workspace to build them
 *                           in, or a fused norm the kernel's register bound
 *                           cannot hold (see conv_fused_norm_ok in
 *                           xe35_chunk_causal_conv1d_kernels.hpp).
 * Device pointers are NOT validated; nullable ones are called out per field.
 * To actually launch, include xe35_chunk_causal_conv1d_kernels.hpp. */
template <typename T>
cutlass::Status chunk_causal_conv1d_launch(
    sycl::queue& queue,
    GDNConvArguments const& args);

} // namespace gdn
