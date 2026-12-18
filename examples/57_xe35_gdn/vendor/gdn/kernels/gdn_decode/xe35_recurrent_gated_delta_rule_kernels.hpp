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
  \file xe35_recurrent_gated_delta_rule_kernels.hpp
  \brief Xe35 SYCL device kernel for the fused-recurrent Gated DeltaNet (GDN)
         decode pass and its multi-token (MTP) mode, plus both host launchers.

  Work-item mapping for [V, K] state (K contiguous), without DPAS:
    grid = (batch_size, num_v_heads, ceil(head_v_dim/v_dim_per_group)),
    DecodeTile work-items/group of SG16 subgroups, v_dim_per_sg rows per subgroup.
    Lane l owns columns [l*KBucket, (l+1)*KBucket), KBucket = head_k_dim/16.
    State and normalized q/k stay in FP32 registers; pred/o reduce over SG16.
  The kernel is bound by bytes of state in flight against DRAM latency.

  kMultiToken selects the pass:
    false -- decode: one token per sequence. Honors the runtime q_scale /
             use_qk_l2norm knobs, the inactive-sequence (cache_indices < 0)
             convention and the optional out_cache_indices write slot, same as MTP.
    true  -- MTP: T tokens per sequence between one state load and one commit.
             Adds varlen offsets, empty sequences, per-token state capture and
             disable_state_update on top of the shared decode behaviour.
*/

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

// CUTE_DEVICE / CUTE_UNROLL, and the XE_LOAD / XE_STORE atoms of the fp32 state path.
#include <cute/config.hpp>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>

#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule.hpp"

namespace gdn::detail::recurrent {

// Supported Dk values {32, 64, 128} need no K-tail predication.
static constexpr int sub_group_size = 16;

/* Launch geometry, chosen per launch (see recurrent_kernel_launcher):
 *   GroupSize  work-items per group; fewer rows per group spread one head's state over more
 *              groups, i.e. more independent state streams per XeCore.
 *   VDimPerSG  state rows per work-item; scales the bytes each thread keeps in flight
 *              against DRAM latency. Do not use 2: it produces wrong state reads.
 *   GrfSize    Larger register files trade resident threads for fewer spills. */
template <int GroupSize, int VDimPerSG, int GrfSize>
struct DecodeTile {
  static constexpr int group_size = GroupSize;
  static constexpr int sgs_per_group = GroupSize / sub_group_size;
  static constexpr int v_dim_per_sg = VDimPerSG;
  static constexpr int v_dim_per_group = sgs_per_group * VDimPerSG;
  static constexpr int grf_size = GrfSize;
};

// Large decode launches: bandwidth-bound; GQA shapes prefer the larger group.
using DecodeTileLarge = DecodeTile<256, 8, 256>;
/* Small decode launches (batch * num_v_heads < kSmallDecodeHeads): latency-bound, so 4x the
 * groups at 128 GRF. */
using DecodeTileSmall = DecodeTile<128, 4, 128>;
static constexpr int kSmallDecodeHeads = 1024;
using DecodeTileMtp = DecodeTile<256, 8, 128>;
using DecodeTileMtpVectorized = DecodeTile<64, 32, 512>;
static constexpr int64_t kMinVectorizedMtpStateElements = 1024 * 1024;

/* fp32 state message path (decode). Plain C++ accesses let IGC emit two d32x4 messages per
 * lane row slice with the default cache policy. The hinted paths (cute XE_LOAD / XE_STORE,
 * faster here than block 2D) issue one d32x8 message per slice (512 B contiguous per
 * sub-group, so every 64 B line is fetched once) and keep state reads out of L2: a decode
 * step never re-reads its state, and read allocation evicts other kernels' dirty lines into
 * the same DRAM window.
 *   kPlain        default, any StateT / KBucket / alignment.
 *   kL2WriteBack  loads kCA_UC_UC, stores kUC_WB_UC. Small launches: the stores stay in L2.
 *   kL2Bypass     loads kCA_UC_UC, stores kWT_UC_UC. Larger launches: the state is written to
 *                 DRAM under the kernel instead of as a dirty-line burst after it. Full-line
 *                 d32x8 only: an L2-uncached store must write whole 64 B lines, which
 *                 d32x4 does not. */
enum class StateMsg { kPlain, kL2WriteBack, kL2Bypass, kVectorizedMtp };
// B * Hv at or below which kL2WriteBack beats kL2Bypass.
static constexpr int kL2WriteBackMaxHeads = 256;

/* One lane row slice of fp32 state: 8 floats, one d32x8 per lane, 512 B per sub-group. */
using StateSlice = cute::intel::vector_t<float, 8>;
using StateLoadAtom = cute::Copy_Atom<
    cute::XE_LOAD<StateSlice, StateSlice, cute::XeLoadCachePolicy::kCA_UC_UC>, float>;
template <StateMsg kMsg>
using StateStoreAtom = cute::Copy_Atom<
    cute::XE_STORE<StateSlice, StateSlice,
                              kMsg == StateMsg::kL2WriteBack ? cute::XeStoreCachePolicy::kUC_WB_UC
                                                         : cute::XeStoreCachePolicy::kWT_UC_UC>,
    float>;

// L2-norm epsilon.
static constexpr float eps = 1e-6f;
// Above this the linear branch is exact in FP32 and avoids exp() overflow.
static constexpr float softplus_linear_threshold = 20.0f;
CUTE_DEVICE float act_softplus(float x) {
  if (x < softplus_linear_threshold) {
    // Precise exp: exp(A_log) may amplify a tiny softplus value to O(1).
    return sycl::log1p(sycl::exp(x));
  }
  return x;
}

// Stable sigmoid: exp's argument is never positive, so it cannot overflow.
CUTE_DEVICE float act_sigmoid(float x) {
  const float z = sycl::exp(-sycl::fabs(x));
  return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

// Kernel parameters, captured by value. MTP fields are zero and unread in decode.
template <typename T, typename StateT, typename GateT, typename DtBiasT>
struct RecurrentParams {
  // ---- inputs ----
  const T* q;
  const T* k;
  const T* v;
  const GateT* b;      ///< raw beta logits, layout per GatePolicy
  const GateT* a;      ///< raw per-token gate, layout per GatePolicy
  const float* A_log;  ///< [num_v_heads]
  const DtBiasT* dt_bias;
  const int* query_start_loc;          ///< MTP: [batch+1] CSR, or nullptr for rectangular
  const int* cache_indices;            ///< [batch]
  const int* out_cache_indices;        ///< [batch] or nullptr: write slot, negative skips
  const int* per_token_cache_indices;  ///< MTP: [batch, num_spec_tokens] or nullptr
  const bool* has_initial_state;       ///< [batch] or nullptr

  // ---- outputs ----
  T* core_attn_out;
  StateT* ssm_state;
  StateT* intermediate_states;  ///< MTP: nullptr disables dense capture
  /// MTP: separate initial-state source, or nullptr to read ssm_state in place.
  const StateT* ssm_state_in;

  // ---- shape and strides ----
  int64_t ssm_state_stride_0;
  int64_t ssm_state_in_stride_0;  ///< MTP, with ssm_state_in
  int64_t intermediate_state_stride_0;  ///< MTP
  int num_spec_tokens;                  ///< MTP
  int total_seqlen;
  int num_k_heads;
  int head_k_dim;
  int num_v_heads;
  int head_v_dim;

  // ---- MTP flags ----
  float q_scale;  ///< 0 selects rsqrt(head_k_dim)
  bool use_qk_l2norm;
  bool intermediate_by_pool;
  bool disable_state_update;
};

template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg>
class RecurrentGdnKernel;

template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg>
CUTE_DEVICE void recurrent_gdn_kernel(
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const p) {
  constexpr int v_dim_per_sg = Tile::v_dim_per_sg;
  constexpr int v_dim_per_group = Tile::v_dim_per_group;
  // The launcher picks a hinted path only for fp32 state, KBucket 8 and 32 B aligned slots.
  constexpr bool kHinted = kMsg == StateMsg::kL2WriteBack || kMsg == StateMsg::kL2Bypass;
  constexpr bool kVectorizedMtp = kMsg == StateMsg::kVectorizedMtp;
  using MtpStateSlice = cute::intel::vector_t<float, KBucket>;
  using MtpStateLoadAtom = cute::Copy_Atom<cute::XE_LOAD<MtpStateSlice>, float>;
  using MtpStateStoreAtom = cute::Copy_Atom<cute::XE_STORE<MtpStateSlice>, float>;
  static_assert(!kHinted || (std::is_same_v<StateT, float> && KBucket == 8),
                "hinted state messages need fp32 state and head_k_dim 128");
  static_assert(!kVectorizedMtp || (kMultiToken && std::is_same_v<T, cutlass::bfloat16_t> &&
                                   std::is_same_v<StateT, float> &&
                                   v_dim_per_sg == 2 * sub_group_size),
                "vectorized MTP needs bf16 activations, fp32 state and 32 V rows");
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();

  const int batch_idx = item.get_group(0);  // dim 0 -> sequence / cache slot
  const int vh = item.get_group(1);         // dim 1 -> v-head
  const int v_bucket = item.get_group(2);   // dim 2 -> which v_dim_per_group

  const int sg_id = sg.get_group_linear_id();        // [0, sgs_per_group)
  const int sg_local_id = sg.get_local_linear_id();  // [0, sub_group_size)

  // Uniform per sub-group, so this return cannot split a reduce_over_group.
  const int row_base = v_bucket * v_dim_per_group + sg_id * v_dim_per_sg;
  if (row_base >= p.head_v_dim) return;

  const int head_v_dim = p.head_v_dim;
  const int head_k_dim = p.head_k_dim;
  const int num_v_heads = p.num_v_heads;
  const size_t head_state_size = static_cast<size_t>(head_v_dim) * head_k_dim;

  // GQA: this v-head reads k/q head vh / (num_v_heads / num_k_heads).
  const int kv_ratio = num_v_heads / p.num_k_heads;
  const int kh = vh / kv_ratio;

  const int k_col0 = sg_local_id * KBucket;  // first head_k_dim col of this lane

  // Token range: decode one row per batch; MTP rectangular or varlen CSR.
  int seq_bos = batch_idx;
  int seq_len = 1;
  if constexpr (kMultiToken) {
    if (p.query_start_loc != nullptr) {
      seq_bos = p.query_start_loc[batch_idx];
      seq_len = p.query_start_loc[batch_idx + 1] - seq_bos;
    } else {
      seq_bos = batch_idx * p.num_spec_tokens;
      seq_len = p.num_spec_tokens;
    }
  }

  /* Lane j writes output row row_base + j. The vectorized MTP tile has 32 rows, so it writes
   * two SG16 batches, one row per lane each. The other tiles keep the lane's row and mask
   * hoisted out of the token loop: computing them per call costs the 1-3 token prefills
   * 2-8%. */
  static_assert(kVectorizedMtp ? v_dim_per_sg <= 2 * sub_group_size
                               : v_dim_per_sg <= sub_group_size,
                "v_dim_per_sg must fit in the sub-group output batches");
  const int out_row = row_base + sg_local_id;
  const bool out_lane = sg_local_id < v_dim_per_sg && out_row < head_v_dim;
  auto store_out = [&](int token, int row_offset, float value) {
    int row = out_row;
    bool lane = out_lane;
    if constexpr (kVectorizedMtp) {
      row = out_row + row_offset;
      lane = row_offset + sg_local_id < v_dim_per_sg && row < head_v_dim;
    }
    if (lane) {
      p.core_attn_out[static_cast<int64_t>(token) * num_v_heads * head_v_dim +
                      static_cast<int64_t>(vh) * head_v_dim + row] = static_cast<T>(value);
    }
  };

  const int init_slot = p.cache_indices[batch_idx];
  // Negative slot = inactive sequence: zero outputs, no state write (decode and MTP).
  if (init_slot < 0) {
    for (int t = 0; t < seq_len; ++t) {
      if constexpr (kVectorizedMtp) {
        CUTE_UNROLL
        for (int row_offset = 0; row_offset < v_dim_per_sg; row_offset += sub_group_size) {
          store_out(seq_bos + t, row_offset, 0.0f);
        }
      } else {
        store_out(seq_bos + t, 0, 0.0f);
      }
    }
    return;
  }
  if constexpr (kMultiToken) {
    // Empty sequence writes nothing, not even the final commit.
    if (seq_len <= 0) return;
  }

  /* State load issued first so the q/k normalization and gate chain hide its
   * latency. The launcher guarantees
   * ssm_state_stride_0 >= num_v_heads * head_v_dim * head_k_dim. */
  StateT* S_base = p.ssm_state + static_cast<size_t>(init_slot) * p.ssm_state_stride_0 +
                   static_cast<size_t>(vh) * head_state_size;
  // MTP can read a separate initial-state pool; writes still target S_base.
  const StateT* S_load =
      p.ssm_state_in == nullptr
          ? S_base
          : p.ssm_state_in + static_cast<size_t>(init_slot) * p.ssm_state_in_stride_0 +
                static_cast<size_t>(vh) * head_state_size;
  // Null flags mean all selected slots carry over.
  const bool init = (p.has_initial_state == nullptr) || p.has_initial_state[batch_idx];

  /* Scalar reads: IGC coalesces them into d32x4 messages. Decay is applied in the
   * recurrence, not here, so the loads do not wait on the gate chain. */
  float S_reg[v_dim_per_sg][KBucket];
  if constexpr (kVectorizedMtp) {
    // Whole 32-row tiles of a carried-over state: one XE_LOAD per row.
    if (init && head_v_dim - row_base >= v_dim_per_sg) {
      using namespace cute;
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const size_t s_off = static_cast<size_t>(row_base + j) * head_k_dim + k_col0;
        copy(MtpStateLoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<Int<KBucket>>{}),
             make_tensor(make_rmem_ptr(S_reg[j]), Layout<Int<KBucket>>{}));
      }
    } else {
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const int row = row_base + j;
        const bool row_valid = row < head_v_dim;
        const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
        if (row_valid && init) {
          using namespace cute;
          copy(MtpStateLoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<Int<KBucket>>{}),
               make_tensor(make_rmem_ptr(S_reg[j]), Layout<Int<KBucket>>{}));
          continue;
        }
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) S_reg[j][i] = 0.0f;
      }
    }
  } else {
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      const bool row_valid = row < head_v_dim;
      const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
      if constexpr (kHinted) {
        if (row_valid && init) {
          using namespace cute;
          copy(StateLoadAtom{}, make_tensor(make_gmem_ptr(S_load + s_off), Layout<_8>{}),
               make_tensor(make_rmem_ptr(S_reg[j]), Layout<_8>{}));
          continue;
        }
      }
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) {
        S_reg[j][i] = (row_valid && init) ? static_cast<float>(S_load[s_off + i]) : 0.0f;
      }
    }
  }

  // Launch-uniform knobs; both launchers fill them (decode defaults: l2norm on, scale rsqrt).
  const bool use_qk_l2norm = p.use_qk_l2norm;
  const float q_scale =
      (p.q_scale != 0.0f) ? p.q_scale : sycl::rsqrt(static_cast<float>(head_k_dim));

  /* Split load/normalize so MTP can prefetch token t+1 during token t.
   * use_qk_l2norm is launch-uniform, so the reductions it guards are safe. */
  auto load_qk = [&](int token, float (&qd)[KBucket], float (&kd)[KBucket]) {
    const int64_t qk_row = (static_cast<int64_t>(token) * p.num_k_heads + kh) * head_k_dim;
    if constexpr (kVectorizedMtp) {
      using namespace cute;
      using PackedSlice = intel::vector_t<uint32_t, KBucket / 2>;
      using PackedLoadAtom = Copy_Atom<XE_LOAD<PackedSlice>, uint32_t>;
      PackedSlice q_packed, k_packed;
      copy(PackedLoadAtom{},
           make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.q + qk_row + k_col0)),
                       Layout<Int<KBucket / 2>>{}),
           make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&q_packed)),
                       Layout<Int<KBucket / 2>>{}));
      copy(PackedLoadAtom{},
           make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.k + qk_row + k_col0)),
                       Layout<Int<KBucket / 2>>{}),
           make_tensor(make_rmem_ptr(reinterpret_cast<uint32_t*>(&k_packed)),
                       Layout<Int<KBucket / 2>>{}));
      CUTE_UNROLL
      for (int pair = 0; pair < KBucket / 2; ++pair) {
        qd[2 * pair] = static_cast<float>(T::bitcast(static_cast<uint16_t>(q_packed[pair])));
        qd[2 * pair + 1] = static_cast<float>(T::bitcast(static_cast<uint16_t>(q_packed[pair] >> 16)));
        kd[2 * pair] = static_cast<float>(T::bitcast(static_cast<uint16_t>(k_packed[pair])));
        kd[2 * pair + 1] = static_cast<float>(T::bitcast(static_cast<uint16_t>(k_packed[pair] >> 16)));
      }
      return;
    }
    CUTE_UNROLL
    for (int i = 0; i < KBucket; ++i) {
      qd[i] = static_cast<float>(p.q[qk_row + k_col0 + i]);
      kd[i] = static_cast<float>(p.k[qk_row + k_col0 + i]);
    }
  };
  auto sum_normalize_qk = [&](float (&qd)[KBucket], float (&kd)[KBucket]) {
    float q_rnorm = q_scale;
    float k_rnorm = 1.0f;
    if (use_qk_l2norm) {
      float q_ss = 0.0f;
      float k_ss = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) {
        q_ss += qd[i] * qd[i];
        k_ss += kd[i] * kd[i];
      }
      q_ss = sycl::reduce_over_group(sg, q_ss, sycl::plus<>());
      k_ss = sycl::reduce_over_group(sg, k_ss, sycl::plus<>());
      q_rnorm = q_scale * sycl::rsqrt(q_ss + eps);
      k_rnorm = sycl::rsqrt(k_ss + eps);
    }
    CUTE_UNROLL
    for (int i = 0; i < KBucket; ++i) {
      qd[i] *= q_rnorm;
      kd[i] *= k_rnorm;
    }
  };

  /* Same lane->column map as the load. A subgroup block load/store would double the
   * message width but stripes columns across lanes; any bijection works as long as
   * q and k use it too. */
  auto store_state = [&](StateT* base) {
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      if (row >= head_v_dim) continue;
      const size_t s_off = static_cast<size_t>(row) * head_k_dim + k_col0;
      if constexpr (kHinted || kVectorizedMtp) {
        using namespace cute;
        using StoreAtom = std::conditional_t<kHinted, StateStoreAtom<kMsg>, MtpStateStoreAtom>;
        copy(StoreAtom{}, make_tensor(make_rmem_ptr(S_reg[j]), Layout<Int<KBucket>>{}),
             make_tensor(make_gmem_ptr(base + s_off), Layout<Int<KBucket>>{}));
        continue;
      }
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) base[s_off + i] = static_cast<StateT>(S_reg[j][i]);
    }
  };

  // Head-major fp32 gates (decode) or token-major activation-dtype gates (torch).
  auto gate_index = [&](int token) -> int64_t {
    if constexpr (GatePolicy::kTokenMajorGates) {
      return static_cast<int64_t>(token) * num_v_heads + vh;
    } else {
      return static_cast<int64_t>(vh) * p.total_seqlen + token;
    }
  };

  float v_reg[v_dim_per_sg];
  auto load_v = [&](int token) {
    const int64_t vo_base = static_cast<int64_t>(token) * num_v_heads * head_v_dim +
                            static_cast<int64_t>(vh) * head_v_dim;
    if constexpr (kVectorizedMtp) {
      const int row = row_base + 2 * sg_local_id;
      uint32_t v_packed = 0;
      if (reinterpret_cast<uintptr_t>(p.v + vo_base + row_base) % alignof(uint32_t) == 0 &&
          row + 1 < head_v_dim) {
        using namespace cute;
        using PackedLoadAtom = Copy_Atom<XE_LOAD<uint32_t>, uint32_t>;
        copy(PackedLoadAtom{},
             make_tensor(make_gmem_ptr(reinterpret_cast<const uint32_t*>(p.v + vo_base + row)),
                         Layout<_1>{}),
             make_tensor(make_rmem_ptr(&v_packed), Layout<_1>{}));
      } else {
        if (row < head_v_dim) {
          v_packed = sycl::bit_cast<uint16_t>(p.v[vo_base + row]);
        }
        if (row + 1 < head_v_dim) {
          v_packed |= static_cast<uint32_t>(sycl::bit_cast<uint16_t>(p.v[vo_base + row + 1])) << 16;
        }
      }
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        const uint32_t pair = sycl::group_broadcast(sg, v_packed, j / 2);
        v_reg[j] = static_cast<float>(T::bitcast(static_cast<uint16_t>(pair >> (16 * (j % 2)))));
      }
      return;
    }
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      const int row = row_base + j;
      v_reg[j] = (row < head_v_dim) ? static_cast<float>(p.v[vo_base + row]) : 0.0f;
    }
  };

  // Current and prefetched q/k, rotated by copy: a t&1-indexed buffer would spill.
  float q_cur[KBucket], k_cur[KBucket];
  float q_nxt[KBucket], k_nxt[KBucket];
  // First token's v and q/k both in flight before the q/k reduction waits on them.
  load_v(seq_bos);
  load_qk(seq_bos, q_cur, k_cur);
  sum_normalize_qk(q_cur, k_cur);

  // ---- per-v-head gate constants (scalar, identical on every lane) ----
  // Precomputed gates do not require A_log/dt_bias.
  float A_log_exp_h = 0.0f;
  float dt_bias_h = 0.0f;
  if constexpr (!GatePolicy::kPrecomputed) {
    A_log_exp_h = -sycl::native::exp(p.A_log[vh]);
    dt_bias_h = static_cast<float>(p.dt_bias[vh]);
  }

  for (int t = 0; t < seq_len; ++t) {
    const int token = seq_bos + t;
    [[maybe_unused]] const bool have_next = (t + 1) < seq_len;  // uniform per work-group

    if constexpr (kMultiToken) {
      if (t > 0) load_v(token);
      if (have_next) load_qk(token + 1, q_nxt, k_nxt);
    }

    // ---- per-token gates (scalar, identical on every lane) ----
    const int64_t gi = gate_index(token);
    const float a_raw = static_cast<float>(p.a[gi]);
    float alpha, beta;
    if constexpr (GatePolicy::kPrecomputed) {
      // Match the chunk kernels' decay floor.
      alpha = sycl::fmax(a_raw, 1e-30f);
      beta = static_cast<float>(p.b[gi]);
    } else {
      alpha = sycl::native::exp(act_softplus(a_raw + dt_bias_h) * A_log_exp_h);
      beta = act_sigmoid(static_cast<float>(p.b[gi]));
      if constexpr (kVectorizedMtp) {
        beta = sycl::group_broadcast(sg, beta, 0);
      }
    }

    // pred = (alpha*S) @ k; S = alpha*S + beta*(v - pred) (X) k
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      float dot = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) dot += S_reg[j][i] * k_cur[i];
      const float pred = alpha * sycl::reduce_over_group(sg, dot, sycl::plus<>());

      const float w = beta * (v_reg[j] - pred);
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) S_reg[j][i] = alpha * S_reg[j][i] + w * k_cur[i];
    }

    // Output from the FP32 state, before rounding it to StateT.
    float o_reg[v_dim_per_sg];
    CUTE_UNROLL
    for (int j = 0; j < v_dim_per_sg; ++j) {
      float dot = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < KBucket; ++i) dot += S_reg[j][i] * q_cur[i];
      o_reg[j] = sycl::reduce_over_group(sg, dot, sycl::plus<>());
    }

    // Constant-index selects keep o_reg out of scratch across SG16 output batches.
    if constexpr (kVectorizedMtp) {
      CUTE_UNROLL
      for (int row_offset = 0; row_offset < v_dim_per_sg; row_offset += sub_group_size) {
        float o_mine = 0.0f;
        CUTE_UNROLL
        for (int row = 0; row < sub_group_size && row_offset + row < v_dim_per_sg; ++row) {
          if (sg_local_id == row) o_mine = o_reg[row_offset + row];
        }
        store_out(token, row_offset, o_mine);
      }
    } else {
      float o_mine = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < v_dim_per_sg; ++j) {
        if (sg_local_id == j) o_mine = o_reg[j];
      }
      store_out(token, 0, o_mine);
    }

    if constexpr (kMultiToken) {
      /* Per-token state capture. num_spec_tokens is the row stride, so varlen tokens
       * past it are skipped. The launcher rejects both capture modes at once. */
      if (t < p.num_spec_tokens) {
        if (p.intermediate_states != nullptr) {
          // [rows, cache_steps, num_v_heads, head_v_dim, head_k_dim]
          const int dense_row = p.intermediate_by_pool ? init_slot : batch_idx;
          store_state(p.intermediate_states +
                      static_cast<size_t>(dense_row) * p.intermediate_state_stride_0 +
                      (static_cast<size_t>(t) * num_v_heads + vh) * head_state_size);
        } else if (p.per_token_cache_indices != nullptr) {
          const int slot = p.per_token_cache_indices[batch_idx * p.num_spec_tokens + t];
          if (slot >= 0) {
            store_state(p.ssm_state + static_cast<size_t>(slot) * p.ssm_state_stride_0 +
                        static_cast<size_t>(vh) * head_state_size);
          }
        }
      }

      if (have_next) {
        sum_normalize_qk(q_nxt, k_nxt);
        CUTE_UNROLL
        for (int i = 0; i < KBucket; ++i) {
          q_cur[i] = q_nxt[i];
          k_cur[i] = k_nxt[i];
        }
      }
    }
  }

  // out_cache_indices splits the write slot from the read slot; negative skips.
  if (kMultiToken && p.disable_state_update) return;
  if (p.out_cache_indices == nullptr) {
    store_state(S_base);
  } else if (const int out_slot = p.out_cache_indices[batch_idx]; out_slot >= 0) {
    store_state(p.ssm_state + static_cast<size_t>(out_slot) * p.ssm_state_stride_0 +
                static_cast<size_t>(vh) * head_state_size);
  }
}

/* Kernel functor that carries launch-time properties (sub-group size, GRF size)
 * through the get(properties_tag) member the non-deprecated parallel_for reads,
 * instead of passing the property list positionally (deprecated in DPC++). */
template <typename Props, typename Fn>
struct KernelWithProps {
  Props props;
  Fn fn;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props; }
  void operator()(sycl::nd_item<3> it) const { fn(it); }
};
template <typename Props, typename Fn>
KernelWithProps(Props, Fn) -> KernelWithProps<Props, Fn>;

template <bool kMultiToken, typename T, typename StateT, typename GatePolicy, int KBucket,
          class Tile, StateMsg kMsg = StateMsg::kPlain>
void launch_recurrent(
    sycl::queue& queue,
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  // Dk=16 is excluded because this kernel does not produce correct results for it.
  static_assert(KBucket == 2 || KBucket == 4 || KBucket == 8,
                "supported KBucket = head_k_dim/16 is 2, 4, or 8 (Dk 32, 64, 128)");
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  // DPC++ drops grf_size<512> in ahead-of-time builds; maximum_registers<512> reaches IGC.
  auto props = [] {
    if constexpr (Tile::grf_size == 512)
      return syclex::properties{syclex::sub_group_size<sub_group_size>,
                                intelex::maximum_registers<512>};
    else
      return syclex::properties{syclex::sub_group_size<sub_group_size>,
                                intelex::grf_size<Tile::grf_size>};
  }();

  const int num_v_buckets = (p.head_v_dim + Tile::v_dim_per_group - 1) / Tile::v_dim_per_group;
  sycl::range<3> local(1, 1, Tile::group_size);
  sycl::range<3> global(batch_size, p.num_v_heads, num_v_buckets);
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<RecurrentGdnKernel<kMultiToken, T, StateT, GatePolicy, KBucket, Tile, kMsg>>(
        sycl::nd_range<3>{global * local, local}, KernelWithProps{props, [=](auto) {
          recurrent_gdn_kernel<kMultiToken, T, StateT, GatePolicy, KBucket, Tile, kMsg>(p);
        }});
  });
}

// Dispatch over KBucket; callers validate shape, strides, and pointers.
template <bool kMultiToken, typename T, typename StateT, typename GatePolicy>
cutlass::Status recurrent_kernel_launcher(
    sycl::queue& queue,
    RecurrentParams<T, StateT, typename GatePolicy::GateT, typename GatePolicy::DtBiasT> const& p,
    const int batch_size) {
  auto dispatch = [&](auto tile) {
    using Tile = decltype(tile);
    constexpr StateMsg kMsg = kMultiToken && std::is_same_v<Tile, DecodeTileMtpVectorized>
                                  ? StateMsg::kVectorizedMtp : StateMsg::kPlain;
    switch (p.head_k_dim / sub_group_size) {
      case 2:
        launch_recurrent<kMultiToken, T, StateT, GatePolicy, 2, Tile, kMsg>(queue, p, batch_size);
        return cutlass::Status::kSuccess;
      case 4:
        launch_recurrent<kMultiToken, T, StateT, GatePolicy, 4, Tile, kMsg>(queue, p, batch_size);
        return cutlass::Status::kSuccess;
      case 8:
        launch_recurrent<kMultiToken, T, StateT, GatePolicy, 8, Tile, kMsg>(queue, p, batch_size);
        return cutlass::Status::kSuccess;
      default:
        return cutlass::Status::kErrorInvalidProblem;
    }
  };
  if constexpr (kMultiToken) {
#if defined(XPU_ENABLED_XE3P)
    if constexpr (std::is_same_v<T, cutlass::bfloat16_t> && std::is_same_v<StateT, float>) {
      const int64_t heads = static_cast<int64_t>(batch_size) * p.num_v_heads;
      const int64_t full_subgroups = heads * (p.head_v_dim / DecodeTileMtpVectorized::v_dim_per_sg);
        const int64_t full_state_elements =
          full_subgroups * DecodeTileMtpVectorized::v_dim_per_sg * p.head_k_dim;
      const size_t qk_slice_bytes = (p.head_k_dim / sub_group_size) * sizeof(T);
      const size_t slice_bytes = (p.head_k_dim / sub_group_size) * sizeof(float);
      auto aligned_state = [slice_bytes](const float* base, int64_t stride) {
        return base == nullptr ||
               (reinterpret_cast<uintptr_t>(base) % slice_bytes == 0 &&
                (static_cast<size_t>(stride) * sizeof(float)) % slice_bytes == 0);
      };
      const bool aligned = reinterpret_cast<uintptr_t>(p.q) % qk_slice_bytes == 0 &&
                           reinterpret_cast<uintptr_t>(p.k) % qk_slice_bytes == 0 &&
                           aligned_state(p.ssm_state, p.ssm_state_stride_0) &&
                           aligned_state(p.ssm_state_in, p.ssm_state_in_stride_0) &&
                           aligned_state(p.intermediate_states, p.intermediate_state_stride_0);
      if (p.num_spec_tokens >= 4 && full_state_elements >= kMinVectorizedMtpStateElements && aligned) {
        return dispatch(DecodeTileMtpVectorized{});
      }
    }
#endif
    return dispatch(DecodeTileMtp{});
  } else {
    const int64_t heads = static_cast<int64_t>(batch_size) * p.num_v_heads;
    if constexpr (std::is_same_v<StateT, float>) {
      // XE_LOAD d32x8 path: every lane slice (and so every slot base) must be 32 B aligned.
      constexpr size_t kSlice = 8 * sizeof(float);
      const bool aligned = reinterpret_cast<uintptr_t>(p.ssm_state) % kSlice == 0 &&
                           (static_cast<size_t>(p.ssm_state_stride_0) * sizeof(float)) % kSlice == 0;
      if (p.head_k_dim == 128 && aligned) {
        // The 128-thread tile wins at every size on this path.
        if (heads <= kL2WriteBackMaxHeads) {
          launch_recurrent<false, T, StateT, GatePolicy, 8, DecodeTileSmall, StateMsg::kL2WriteBack>(
              queue, p, batch_size);
        } else {
          launch_recurrent<false, T, StateT, GatePolicy, 8, DecodeTileSmall, StateMsg::kL2Bypass>(
              queue, p, batch_size);
        }
        return cutlass::Status::kSuccess;
      }
    }
    const bool small = heads < kSmallDecodeHeads;
    return small ? dispatch(DecodeTileSmall{}) : dispatch(DecodeTileLarge{});
  }
}

// ---- host-side argument helpers shared by the decode and MTP launchers ----

// Contiguous slot size; int64 so the MTP stride check cannot overflow.
template <typename Args>
inline int64_t min_state_stride(Args const& args) {
  return static_cast<int64_t>(args.num_v_heads) * args.head_v_dim * args.head_k_dim;
}

// Validate required pointers; precomputed gates do not require A_log/dt_bias.
template <typename GatePolicy, typename Args>
inline bool has_required_pointers(Args const& args) {
  const bool gate_params = GatePolicy::kPrecomputed || (args.A_log && args.dt_bias);
  return args.q && args.k && args.v && args.beta_logits && args.a && gate_params &&
         args.cache_indices && args.core_attn_out && args.ssm_state;
}

// Fields both argument structs carry; MTP-only fields stay zero for decode.
template <typename T, typename StateT, typename GateT, typename DtBiasT, typename Args>
inline void fill_common_params(RecurrentParams<T, StateT, GateT, DtBiasT>& p, Args const& args) {
  p.q = static_cast<const T*>(args.q);
  p.k = static_cast<const T*>(args.k);
  p.v = static_cast<const T*>(args.v);
  p.b = static_cast<const GateT*>(args.beta_logits);
  p.a = static_cast<const GateT*>(args.a);
  p.A_log = args.A_log;
  p.dt_bias = static_cast<const DtBiasT*>(args.dt_bias);
  p.cache_indices = args.cache_indices;
  p.has_initial_state = args.has_initial_state;
  p.core_attn_out = static_cast<T*>(args.core_attn_out);
  p.ssm_state = static_cast<StateT*>(args.ssm_state);
  p.ssm_state_stride_0 = args.ssm_state_stride_0;
  p.total_seqlen = args.total_seqlen;
  p.num_k_heads = args.num_k_heads;
  p.head_k_dim = args.head_k_dim;
  p.num_v_heads = args.num_v_heads;
  p.head_v_dim = args.head_v_dim;
}

}  // namespace gdn::detail::recurrent

namespace gdn {

/// Validate GDNDecodeArguments and submit decode. See the public header for contracts.
template <typename T, typename StateT, typename GatePolicy>
inline cutlass::Status recurrent_gated_delta_rule_launch(sycl::queue& queue,
                                                         GDNDecodeArguments const& args) {
  using GateT = typename GatePolicy::GateT;
  using DtBiasT = typename GatePolicy::DtBiasT;

  // Exactly one token per batch; only both zero is a valid no-op.
  if (args.batch_size < 0 || args.total_seqlen < 0 || args.total_seqlen != args.batch_size) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.batch_size == 0) {
    return cutlass::Status::kSuccess;
  }
  if (!is_supported_gdn_decode_shape(args.batch_size, args.num_v_heads, args.num_k_heads,
                                     args.head_k_dim, args.head_v_dim)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.ssm_state_stride_0 < detail::recurrent::min_state_stride(args)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // 0 selects the default; negative or NaN is rejected.
  if (!(args.q_scale >= 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!detail::recurrent::has_required_pointers<GatePolicy>(args)) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  detail::recurrent::RecurrentParams<T, StateT, GateT, DtBiasT> p{};
  detail::recurrent::fill_common_params(p, args);
  p.out_cache_indices = args.out_cache_indices;
  p.q_scale = args.q_scale;
  p.use_qk_l2norm = args.use_qk_l2norm;

  return detail::recurrent::recurrent_kernel_launcher</*kMultiToken=*/false, T, StateT,
                                                      GatePolicy>(queue, p, args.batch_size);
}

/// Validate GDNDecodeMtpArguments and submit decode MTP. See the public header for contracts.
template <typename T, typename StateT, typename GatePolicy>
inline cutlass::Status recurrent_gated_delta_rule_mtp_launch(sycl::queue& queue,
                                                            GDNDecodeMtpArguments const& args) {
  using GateT = typename GatePolicy::GateT;
  using DtBiasT = typename GatePolicy::DtBiasT;

  if (args.batch_size < 0 || args.total_seqlen < 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.batch_size == 0 && args.total_seqlen == 0) {
    return cutlass::Status::kSuccess;
  }
  if (!is_supported_gdn_decode_mtp_shape(args.batch_size, args.num_spec_tokens, args.num_v_heads,
                                         args.num_k_heads, args.head_k_dim, args.head_v_dim)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Rectangular mode fixes the token count; varlen offsets are the caller's to bound.
  if (args.query_start_loc == nullptr &&
      static_cast<int64_t>(args.batch_size) * args.num_spec_tokens != args.total_seqlen) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  const int64_t min_state_stride = detail::recurrent::min_state_stride(args);
  if (args.ssm_state_stride_0 < min_state_stride) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.intermediate_states != nullptr && args.per_token_cache_indices != nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.ssm_state_in != nullptr && args.ssm_state_in_stride_0 < min_state_stride) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.intermediate_states != nullptr &&
      args.intermediate_state_stride_0 < min_state_stride * args.num_spec_tokens) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // 0 selects the default; negative or NaN is rejected.
  if (!(args.q_scale >= 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!detail::recurrent::has_required_pointers<GatePolicy>(args)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Varlen with every sequence empty: nothing to write.
  if (args.total_seqlen == 0) {
    return cutlass::Status::kSuccess;
  }

  detail::recurrent::RecurrentParams<T, StateT, GateT, DtBiasT> p{};
  detail::recurrent::fill_common_params(p, args);
  p.query_start_loc = args.query_start_loc;
  p.out_cache_indices = args.out_cache_indices;
  p.per_token_cache_indices = args.per_token_cache_indices;
  p.intermediate_states = static_cast<StateT*>(args.intermediate_states);
  p.intermediate_state_stride_0 = args.intermediate_state_stride_0;
  p.ssm_state_in = static_cast<const StateT*>(args.ssm_state_in);
  p.ssm_state_in_stride_0 = args.ssm_state_in_stride_0;
  p.num_spec_tokens = args.num_spec_tokens;
  p.q_scale = args.q_scale;
  p.use_qk_l2norm = args.use_qk_l2norm;
  p.intermediate_by_pool = args.intermediate_by_pool;
  p.disable_state_update = args.disable_state_update;

  return detail::recurrent::recurrent_kernel_launcher</*kMultiToken=*/true, T, StateT,
                                                      GatePolicy>(queue, p, args.batch_size);
}

}  // namespace gdn
