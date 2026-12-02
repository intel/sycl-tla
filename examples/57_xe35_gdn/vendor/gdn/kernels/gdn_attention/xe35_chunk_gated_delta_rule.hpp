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

/*! \file
 *  \brief Public API for the Xe35 chunkwise GDN prefill kernel: arguments,
 *  workspace sizing, the CLI shape helpers, and the launch declaration. Pulls in
 *  no device code, so host-only consumers can depend on it; to launch, include
 *  ..._launch.hpp. */


#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"

namespace gdn {

/// Per-launch problem description.
struct GDNArguments {
  // ---- shape ----
  /* The two totals size every buffer, and must agree with query_start_loc:
   * total_seqlen its last entry, total_virtual_seqlen at least the sum of its
   * lengths each padded to a chunk multiple. The host cannot check that, so a
   * launch that breaks it runs every sequence as empty -- core_attn_out is not
   * written, ssm_state gets the initial state -- instead of overrunning a buffer. */
  int batch_size;            ///< number of sequences (== query_start_loc.size - 1)
  int total_seqlen;          ///< total real tokens (unpadded)
  int total_virtual_seqlen;  ///< total tokens after padding each sequence to a chunk multiple
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  int ssm_state_stride_0;    ///< stride between batch slots in ssm_state

  /* ---- inputs (device pointers) ----
   * Sequence b's tokens sit at padded rows [pre*kChunkSize, pre*kChunkSize +
   * len_b), pre being the chunks of the sequences before it, and the rest of
   * its last chunk is padding. Padding rows may hold any finite values: launch
   * 1 gives them zero decay and zero write strength, so they touch neither the
   * output nor the state. With packed_inputs, q/k/v/a/b instead hold
   * total_seqlen rows at query_start_loc's offsets, like core_attn_out.
   * q/k are read-only. Launch 1 writes the gate cumsum into a unless
   * g_cumsum_workspace is set; a must be writable in that case.
   * The a/b layouts below are the defaults; see "gate form". */
  const void* q;             ///< [total_virtual_seqlen, num_k_heads, head_k_dim]   T
  const void* k;             ///< [total_virtual_seqlen, num_k_heads, head_k_dim]   T
  const void* v;             ///< [total_virtual_seqlen, num_v_heads, head_v_dim]   T
  const float* b;            ///< [num_v_heads, total_virtual_seqlen]               FP32
  float* a;                  ///< [num_v_heads, total_virtual_seqlen]               FP32 (in/out)
  const float* A_log;        ///< [num_v_heads]                                     FP32
  const void* dt_bias;       ///< [num_v_heads]                                     T
  /* nullptr: one sequence [0, total_seqlen]; batch_size must be 1. Either
   * one may be set; the int64 form needs no cast kernel ahead of the launch. */
  const int* query_start_loc;///< [batch_size + 1] packed seq boundaries            int32
  const int64_t* query_start_loc_i64 = nullptr; ///< [batch_size + 1], instead      int64
  const int* cache_indices;  ///< [batch_size] ssm_state slot per batch             int32
  /* nullptr means "every batch carries state", so the caller must pre-zero the
   * slots it wants started from zero. */
  const bool* has_initial_state;///< [batch_size] or nullptr                        bool

  // ---- outputs (device pointers) ----
  void* core_attn_out;       ///< [total_seqlen, num_v_heads, head_v_dim]           T
  /* Loaded and written back per batch. The leading extent is the caller's slot
   * count: batch_id picks slot cache_indices[batch_id]. */
  void* ssm_state;           ///< [cache_batch, num_v_heads, head_v_dim, head_k_dim] StateT
  /* Initial state, at the same slots and stride as ssm_state, which is then
   * only written. Every named slot is written; an empty sequence stores its
   * initial state, or zeros. nullptr reads the initial state from ssm_state. */
  const void* ssm_state_initial = nullptr; ///< same layout as ssm_state, or nullptr  StateT

  /* ---- workspace (device pointers, allocated by caller) ----
   * Size with get_workspace_sizes(); the middle extent is the chunk-padded
   * total_virtual_seqlen, the stride the kernels index by. */
  void* A_workspace;         ///< [num_v_heads, total_virtual_seqlen, kChunkSize]   T
  /* o2 is indexed by k_head, not v_head: the per-v_head factor of its mask is
   * separable, so launch 1 publishes one tile per (k_head, chunk) and all
   * kv_ratio v_heads read it. Hence the leading extent is num_k_heads. */
  void* o2_workspace;        ///< [num_k_heads, total_virtual_seqlen, kChunkSize]   T
  /* Launch 1 derives a per-sequence table from query_start_loc here -- real,
   * input and padded starts -- so launch 2 neither scans nor casts. Required
   * unless there is one unpadded sequence and no query_start_loc. */
  int* seq_info_workspace = nullptr; ///< GDNWorkspaceSizes::seq_info_elems       int32
  /* Launch 1 also leaves the activated beta here, head-major with padding 0,
   * for launch 2, which then reads it contiguously at no sigmoid. Optional;
   * required with packed_inputs. */
  float* beta_workspace = nullptr;   ///< [num_v_heads, total_virtual_seqlen]      FP32
  /* Required row factors: r_k = 1/|k|, then r_q = q_scale/|q|.
   * Launch 1 publishes them; both launches apply them to raw-q/k products. */
  float* qk_norm_workspace = nullptr; ///< [2, num_k_heads, total_virtual_seqlen]  FP32

  /* ---- knobs ----
   * Set when q/k arrive already L2-normalized (and q already scaled by
   * 1/sqrt(head_k_dim)), which is what the conv1d front-end emits with
   * GDNConvArguments::fuse_l2norm set. Launch 1 skips the norm reduction and
   * publishes unit row factors.
   *
   * Must agree with GDNConvArguments::fuse_l2norm; chunk_gdn_with_conv_launch()
   * rejects a mismatch, since either direction silently yields wrong output. */
  bool qk_prenormalized = false;

  /* q/k/v and the gates a/b are packed at real token rows (query_start_loc),
   * not padded to chunk multiples, so a caller with partial chunks copies
   * nothing. A partial chunk then reads its padding rows from the next
   * sequence, or as zeros past the end. Workspaces stay chunk-padded.
   * Requires g_cumsum_workspace and beta_workspace; a head-major a/b is then
   * [num_v_heads, total_seqlen]. Without partial chunks both layouts agree. */
  bool packed_inputs = false;

  /* ---- gate form ----
   * Every default below reproduces the conv1d front-end's contract above:
   * head-major raw a/b, gating derived in launch 1, cumsum written back into a.
   * The alternatives are the layout vLLM-style callers hold their gates in. */

  /* kTokenMajor reads a and b as [total_virtual_seqlen, num_v_heads] instead
   * and requires g_cumsum_workspace, since the cumsum is kept head-major. */
  enum class GateLayout { kHeadMajor, kTokenMajor };
  GateLayout gate_layout = GateLayout::kHeadMajor;

  /* Set when the gates arrive already activated: a then holds the exp-space
   * decay g in (0, 1] and b the post-sigmoid beta. A_log, dt_bias and the
   * softplus knobs are ignored. */
  bool gates_precomputed = false;

  /* Raw gating, g = -exp(A_log) * softplus(a + dt_bias), with
   * softplus(x) = log(1 + exp(beta * x)) / beta below the threshold on beta * x,
   * x above it. The defaults are the plain softplus. */
  const float* dt_bias_f32 = nullptr;  ///< [num_v_heads] FP32; used instead of dt_bias when set
  float softplus_beta = 1.0f;
  float softplus_threshold = 20.0f;

  /* Where launch 1 leaves the gate cumsum for launch 2. nullptr writes it back
   * into a, as above; set, a and b are only read. */
  float* g_cumsum_workspace = nullptr; ///< [num_v_heads, total_virtual_seqlen]  FP32

  /* Retained for source compatibility; unused. Set both or neither. */
  void* q_normalized = nullptr; ///< [total_virtual_seqlen, num_k_heads, head_k_dim] T
  void* k_normalized = nullptr; ///< [total_virtual_seqlen, num_k_heads, head_k_dim] T

  /* Attention scale. 0 uses 1/sqrt(head_k_dim), folded into r_q or already
   * in q when qk_prenormalized. Nonzero overrides it; with qk_prenormalized,
   * q is treated as normalized but unscaled, and scale multiplies the output. */
  float scale = 0.0f;

  /* ---- context-parallel split of launch 2 ----
   * Launch 2 runs one work-group per (batch, v_head, dv tile), each walking its
   * whole sequence serially, so a small batch leaves most of the GPU idle on a
   * long chain. A split cuts each sequence into cp_segments chunk-aligned
   * segments run concurrently, after a state-only pass that walks all but the
   * last to hand each its starting state. Output is bit-identical to unsplit.
   * 0 picks: 2 segments when the grid fills at most a quarter of a resident
   * wave and the sequences are >= 256 chunks, else none. 1 never splits;
   * N >= 2 always cuts N. Off
   * whenever cp_state_workspace is nullptr, which a forced N rejects. Ignored,
   * forced or not, under ConvPlacement::kChunkKernels: launch 2 convolves v in
   * the unsplit walk only. Xe3.5
   * only: elsewhere 0 never splits and N >= 2 returns kErrorNotSupported. */
  int cp_segments = 0;
  float* cp_state_workspace = nullptr; ///< FP32, GDNWorkspaceSizes::cp_state_elems

  /* ---- v_head split of launch 1 ----
   * Launch 1 runs one item per (chunk, k_head), and each item walks the
   * k_head's kv_ratio v_heads in series, so a short prefill leaves most of the
   * GPU idle. A split hands each of launch1_vhead_splits items a disjoint
   * share of those v_heads. Output is bit-identical to unsplit. 0 picks the
   * largest divisor of kv_ratio that keeps one resident round of items, or 2
   * at kv_ratio >= 8 for up to 8 rounds (detail::launch1_vhead_splits); 1
   * never splits; N must divide kv_ratio. With the conv inside the chunk
   * kernels launch 1 runs unsplit and a forced N is ignored. */
  int launch1_vhead_splits = 0;
};

/* Single source of truth for the chunk size; the kernels alias it as
 * detail::chunk_size. Compile-time because every fixed-trip loop is sized by it. */
constexpr int kChunkSize = 64;

/* Compute the per-tensor workspace sizes (in elements of T unless noted)
 * required for a given problem. Allocate A_workspace, o2_workspace and
 * qk_norm_workspace, plus the optional workspaces required by GDNArguments. */
struct GDNWorkspaceSizes {
  size_t A_elems;
  size_t o2_elems;
  size_t g_cumsum_elems;  ///< FP32; only if the caller sets g_cumsum_workspace
  size_t seq_info_elems;  ///< int32; see GDNArguments::seq_info_workspace
  size_t beta_elems;      ///< FP32; only if the caller sets beta_workspace
  size_t qk_norm_elems;   ///< FP32; required
  /* FP32; only if the caller sets cp_state_workspace. One state slice per
   * (batch, segment, v_head), for max(cp_segments, 2) segments. */
  size_t cp_state_elems;
};
inline GDNWorkspaceSizes get_workspace_sizes(GDNArguments const& args) {
  /* Use total_virtual_seqlen directly -- this is the exact stride the kernel
   * uses when indexing A/o2 (e.g., v_head_id * total_virtual_seqlen * chunk_size). */
  const size_t tvs = static_cast<size_t>(args.total_virtual_seqlen);
  GDNWorkspaceSizes out;
  out.A_elems = static_cast<size_t>(args.num_v_heads) * tvs * kChunkSize;
  out.o2_elems = static_cast<size_t>(args.num_k_heads) * tvs * kChunkSize;
  out.g_cumsum_elems = static_cast<size_t>(args.num_v_heads) * tvs;
  /* Three arrays of batch_size + 1; see detail::kSeqInfoArrays. */
  out.seq_info_elems = 3 * (static_cast<size_t>(args.batch_size) + 1);
  out.beta_elems = static_cast<size_t>(args.num_v_heads) * tvs;
  out.qk_norm_elems = 2 * static_cast<size_t>(args.num_k_heads) * tvs;
  const int segments = args.cp_segments > 2 ? args.cp_segments : 2;
  out.cp_state_elems = static_cast<size_t>(args.batch_size) * segments *
                       args.num_v_heads * args.head_v_dim * args.head_k_dim;
  return out;
}

/* Submits both kernels asynchronously; `queue` MUST be in-order, as they run
 * back-to-back with no host wait. Validates shapes, not pointers. */
template <typename T, typename StateT>
cutlass::Status chunk_gated_delta_rule_launch(
    sycl::queue& queue,
    GDNArguments const& args);

} // namespace gdn
