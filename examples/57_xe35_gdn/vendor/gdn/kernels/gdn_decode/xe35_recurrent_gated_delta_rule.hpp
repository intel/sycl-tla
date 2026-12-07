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
  \file xe35_recurrent_gated_delta_rule.hpp
  \brief Public C++ API for the Xe35 fused-recurrent Gated DeltaNet (GDN) decode kernel and
         its multi-token (MTP) mode: gate policies, arguments, shape helpers, launch declarations.

  Tensors are raw device pointers. No device code here; the launches are defined in
  xe35_recurrent_gated_delta_rule_kernels.hpp, so shape-only consumers need not include it.
*/

#include "cutlass/cutlass.h"
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>

namespace gdn {

/// Nonempty shape: Dk in {32, 64, 128}, positive Dv, Hv divisible by Hk.
/// Divides before multiplying so the int state-stride check cannot overflow.
inline bool is_supported_gdn_decode_shape(int batch, int num_v_heads, int num_k_heads,
                                          int head_k_dim, int head_v_dim) {
  if (batch <= 0 || num_v_heads <= 0 || num_k_heads <= 0 || head_k_dim <= 0 || head_v_dim <= 0) {
    return false;
  }
  // Only {32, 64, 128} are instantiated; Dk=16 in particular is excluded here.
  if (num_v_heads % num_k_heads != 0 ||
      (head_k_dim != 32 && head_k_dim != 64 && head_k_dim != 128)) {
    return false;
  }
  return num_v_heads <= std::numeric_limits<int>::max() / head_k_dim / head_v_dim;
}

/* Gate policies: layout and dtype of a, beta_logits and dt_bias. Decode and MTP both accept
 * either, so torch callers (token-major, activation-dtype gates) need no transpose or upcast. */

/// This repo's convention: fp32 gates [num_v_heads, total_seqlen], dt_bias in T.
template <typename T>
struct GatesHeadMajorFp32 {
  using GateT = float;
  using DtBiasT = T;
  static constexpr bool kTokenMajorGates = false;  // idx = vh * total_seqlen + token
  static constexpr bool kPrecomputed = false;
};

/// Source library / FlashInfer convention: T gates [total_seqlen, num_v_heads], fp32 dt_bias.
template <typename T>
struct GatesTokenMajorAct {
  using GateT = T;
  using DtBiasT = float;
  static constexpr bool kTokenMajorGates = true;  // idx = token * num_v_heads + vh
  static constexpr bool kPrecomputed = false;
};

/// Chunked-prefill fused gating: raw fp32 gates [total_seqlen, num_v_heads], fp32 dt_bias.
template <typename T>
struct GatesTokenMajorFp32 {
  using GateT = float;
  using DtBiasT = float;
  static constexpr bool kTokenMajorGates = true;  // idx = token * num_v_heads + vh
  static constexpr bool kPrecomputed = false;
};

/* Activated fp32 gates [total_seqlen, num_v_heads]: a is decay g in (0, 1],
 * beta_logits is post-sigmoid beta. A_log/dt_bias may be nullptr.
 * Decay is floored at 1e-30 to match the chunk kernels. */
template <typename T>
struct GatesTokenMajorPrecomputedFp32 {
  using GateT = float;
  using DtBiasT = float;
  static constexpr bool kTokenMajorGates = true;  // idx = token * num_v_heads + vh
  static constexpr bool kPrecomputed = true;
};

/* Per-launch tensors: token row equals batch index, with contiguous interiors. Gate element
 * types and layout come from GatePolicy (default GatesHeadMajorFp32<T>). */
struct GDNDecodeArguments {
  // ---- shape ----
  int batch_size;    ///< number of sequences (one packed token per sequence)
  int total_seqlen;  ///< total real tokens (== batch_size for T=1 decode)
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  // int64 (matches MTP): state pools may exceed 2^31 elements.
  int64_t ssm_state_stride_0;  ///< element stride >= num_v_heads * head_v_dim * head_k_dim

  /* Inputs: q/k are optionally L2-normalized in FP32 registers, then q is scaled by q_scale.
   * No writeback: GQA v-heads share q/k rows. a is a raw, read-only softplus input (no cumsum). */
  const void* q;  ///< [total_seqlen, num_k_heads, head_k_dim]   T
  const void* k;  ///< [total_seqlen, num_k_heads, head_k_dim]   T
  const void* v;  ///< [total_seqlen, num_v_heads, head_v_dim]   T
  // Raw logits: the kernel applies stable sigmoid(beta_logits).
  const void* beta_logits;     ///< layout per GatePolicy::kTokenMajorGates   GateT
  const void* a;               ///< layout per GatePolicy::kTokenMajorGates   GateT (read-only)
  const float* A_log;          ///< [num_v_heads]                             FP32
  const void* dt_bias;         ///< [num_v_heads]                             DtBiasT
  const int* query_start_loc;  ///< compatibility only: ignored; may be nullptr (token == batch)
  /* Read slot per sequence. Negative: zero the sequence's output, skip the recurrence and the
   * state write. Nonnegative slots must be distinct and in range; those values are unchecked. */
  const int* cache_indices;  ///< [batch_size] ssm_state slot per batch     int32
  /* Write slot per sequence; nullptr writes back to cache_indices[bi], negative skips the
   * write. Nonnegative slots must be distinct, in range, and not another sequence's read
   * slot in the same launch: the pool is read and written in place. */
  const int* out_cache_indices;  ///< [batch_size] or nullptr                int32
  /* True loads the selected slot; false starts from zero. Null means all slots
   * carry over: the caller must initialize them, pre-zeroing any cold slots. */
  const bool* has_initial_state;  ///< [batch_size] or nullptr                bool

  // ---- outputs (device pointers) ----
  void* core_attn_out;  ///< [total_seqlen, num_v_heads, head_v_dim]   T
  /* In-place state: slot cache_indices[batch_id], element stride ssm_state_stride_0,
   * v-row-major [num_v_heads, head_v_dim, head_k_dim] within each slot. All arrays
   * must be device-accessible, big enough, alive through completion, and disjoint
   * except for this intentional state read/write. */
  void* ssm_state;  ///< [cache_batch, num_v_heads, head_v_dim, head_k_dim] StateT

  // ---- runtime knobs (match MTP; defaults reproduce the historical decode behaviour) ----
  /// Multiplier on q after the optional L2-norm; 0 selects rsqrt(head_k_dim), negative or NaN
  /// is rejected.
  float q_scale;
  bool use_qk_l2norm;  ///< L2-normalize q and k per token row
};

/* Launch the fused-recurrent GDN decode kernel.
 *   T          : activation dtype (bfloat16_t)
 *   StateT     : ssm_state dtype (float or bfloat16_t)
 *   GatePolicy : gate layout and dtype; see the policies above
 *
 * Use an in-order queue; order input work from other queues before launch and
 * serialize updates to shared slots. Wait on the queue before reading results
 * or releasing storage. The call is asynchronous. Returns:
 *   kSuccess              -- submitted, or batch_size == total_seqlen == 0
 *                            (no-op; other fields are not inspected).
 *   kErrorInvalidProblem  -- negative batch/token count, unequal batch/token
 *                            counts, unsupported nonempty shape, insufficient
 *                            state stride, negative or NaN q_scale, or a null
 *                            required device pointer.
 * query_start_loc, out_cache_indices and has_initial_state are optional. Pointer nullness is
 * checked, not allocation extents, aliasing, or device-resident cache indices;
 * those remain caller obligations described above. */
template <typename T, typename StateT, typename GatePolicy = GatesHeadMajorFp32<T>>
cutlass::Status recurrent_gated_delta_rule_launch(sycl::queue& queue,
                                                  GDNDecodeArguments const& args);

// =================================================================================================
// Decode MTP (speculative-decode verify): T tokens per sequence with one state read/write.
// T == 1 with default GatePolicy, q_scale == 0, use_qk_l2norm, no capture and the default commit
// is bitwise identical to decode.
// =================================================================================================

/* Sanity cap on num_spec_tokens, not a loop bound; longer sequences belong to chunked prefill.
 * Equals kChunkSize so tests can compare any supported T against one chunk. */
inline constexpr int kMaxSpecTokens = 64;

inline bool is_supported_num_spec_tokens(int num_spec_tokens) {
  return num_spec_tokens >= 1 && num_spec_tokens <= kMaxSpecTokens;
}

/// Nonempty MTP shape: the decode predicate plus 1 <= num_spec_tokens <= kMaxSpecTokens.
inline bool is_supported_gdn_decode_mtp_shape(int batch, int num_spec_tokens, int num_v_heads,
                                              int num_k_heads, int head_k_dim, int head_v_dim) {
  return is_supported_num_spec_tokens(num_spec_tokens) &&
         is_supported_gdn_decode_shape(batch, num_v_heads, num_k_heads, head_k_dim, head_v_dim);
}

/* Per-launch tensors. Packed token id is bi * num_spec_tokens + t (rectangular) or
 * query_start_loc[bi] + t (varlen). Gate element types come from GatePolicy.
 * Caller obligation (unchecked): each written slot (commit, scatter, pool-indexed dense row) is
 * written once and is no other sequence's read slot; otherwise results are order-dependent. */
struct GDNDecodeMtpArguments {
  // ---- shape ----
  int batch_size;       ///< number of sequences
  int num_spec_tokens;  ///< T: tokens per sequence (rectangular); in both layouts, the
                        ///< capture cap and per_token_cache_indices row stride
  int total_seqlen;     ///< packed token count; == batch_size * num_spec_tokens
                        ///< when query_start_loc == nullptr
  int num_k_heads;
  int num_v_heads;
  int head_k_dim;
  int head_v_dim;
  // int64 (decode uses int): state pools may exceed 2^31 elements.
  int64_t ssm_state_stride_0;           ///< >= num_v_heads * head_v_dim * head_k_dim
  int64_t intermediate_state_stride_0;  ///< ignored when intermediate_states == nullptr

  /* q/k are optionally L2-normalized in FP32 registers, then q is scaled by q_scale. No
   * writeback: GQA v-heads share q/k rows. a is a raw, read-only softplus input (no cumsum). */
  const void* q;  ///< [total_seqlen, num_k_heads, head_k_dim]   T
  const void* k;  ///< [total_seqlen, num_k_heads, head_k_dim]   T
  const void* v;  ///< [total_seqlen, num_v_heads, head_v_dim]   T
  // Raw logits: the kernel applies stable sigmoid(beta_logits).
  const void* beta_logits;  ///< layout per GatePolicy::kTokenMajorGates   GateT
  const void* a;            ///< layout per GatePolicy::kTokenMajorGates   GateT (read-only)
  const float* A_log;       ///< [num_v_heads]                             FP32
  const void* dt_bias;      ///< [num_v_heads]                             DtBiasT
  /* CSR token offsets [batch_size + 1]; nullptr selects the rectangular layout. An empty
   * sequence writes nothing (not even the commit); tokens past num_spec_tokens are not captured. */
  const int* query_start_loc;
  /* Read slot per sequence. Negative: zero the sequence's outputs, skip the recurrence and all
   * state writes. */
  const int* cache_indices;  ///< [batch_size]                              int32
  /// Final-commit slot per sequence; nullptr means cache_indices[bi]. Negative skips it.
  const int* out_cache_indices;  ///< [batch_size] or nullptr                int32
  /// Per-token scatter slots, row-major [batch_size, num_spec_tokens]; nullptr disables
  /// scatter. A negative entry skips that write.
  const int* per_token_cache_indices;
  /* True loads the selected slot; false starts from zero. Null means all slots carry over:
   * the caller must initialize them, pre-zeroing any cold slots. */
  const bool* has_initial_state;  ///< [batch_size] or nullptr                bool

  // ---- outputs (device pointers) ----
  void* core_attn_out;  ///< [total_seqlen, num_v_heads, head_v_dim]   T
  /* In-place state pool: slot stride ssm_state_stride_0, v-row-major
   * [num_v_heads, head_v_dim, head_k_dim] within each slot. All arrays must be
   * device-accessible, big enough, alive through completion, and disjoint except for this
   * intentional state read/write. */
  void* ssm_state;  ///< [pool_size, num_v_heads, head_v_dim, head_k_dim] StateT
  /* Optional initial-state pool, indexed by cache_indices with its own slot stride.
   * Must not overlap ssm_state. nullptr reads from ssm_state in place. */
  const void* ssm_state_in = nullptr;  ///< [pool_size, num_v_heads, head_v_dim, head_k_dim]
  int64_t ssm_state_in_stride_0 = 0;   ///< >= num_v_heads * head_v_dim * head_k_dim if set
  /* Dense per-token capture: row `intermediate_by_pool ? cache_indices[bi] : bi` (stride
   * intermediate_state_stride_0) of num_spec_tokens contiguous state planes. nullptr disables
   * it. Exclusive with per_token_cache_indices. */
  void* intermediate_states;
  bool intermediate_by_pool;  ///< select the dense row by pool slot, not batch index
  /// Suppress the final commit only; per-token capture is unaffected.
  bool disable_state_update;
  /// Multiplier on q after the optional L2-norm; 0 selects rsqrt(head_k_dim), negative or NaN
  /// is rejected.
  float q_scale;
  bool use_qk_l2norm;  ///< L2-normalize q and k per token row
};

/* Launch the fused-recurrent GDN decode MTP kernel. Asynchronous.
 *   T          : activation dtype (bfloat16_t)
 *   StateT     : ssm_state / intermediate_states dtype (float or bfloat16_t)
 *   GatePolicy : gate layout and dtype; see the policies above
 *
 * Use an in-order queue; order input work from other queues before launch and
 * serialize updates to shared slots. Wait on the queue before reading results
 * or releasing storage. Returns:
 *   kSuccess              -- submitted; or batch_size == total_seqlen == 0 (no-op, other
 *                            fields not inspected); or varlen with total_seqlen == 0 after
 *                            the checks below pass (nothing launched).
 *   kErrorInvalidProblem  -- negative batch/token count, unsupported nonempty shape
 *                            (including num_spec_tokens outside [1, kMaxSpecTokens]),
 *                            rectangular total_seqlen != batch_size * num_spec_tokens,
 *                            insufficient state or intermediate stride, both capture
 *                            modes set, negative or NaN q_scale, or a null required
 *                            device pointer.
 * query_start_loc, out_cache_indices, per_token_cache_indices, has_initial_state and
 * intermediate_states may be null. Allocation extents, aliasing, CSR offsets and
 * device-resident slot indices are not checked; those are caller obligations. */
template <typename T, typename StateT, typename GatePolicy = GatesHeadMajorFp32<T>>
cutlass::Status recurrent_gated_delta_rule_mtp_launch(sycl::queue& queue,
                                                     GDNDecodeMtpArguments const& args);

}  // namespace gdn
