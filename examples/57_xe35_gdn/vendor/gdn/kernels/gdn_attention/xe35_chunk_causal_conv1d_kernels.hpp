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

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d.hpp"

/* The chunk stages' device header, for the cute macros (CUTE_DEVICE /
 * CUTE_UNROLL) and -- the reason it is this header and not <cute/config.hpp> --
 * for the detail-namespace constants stage 0 has to agree with exactly:
 * sub_group_size, chunk_size, eps and MaxThreadsPerXeCore. Duplicating them here
 * would let the two halves of the pipeline drift apart silently (a different eps
 * would make the fused L2 norm disagree with the prologue it replaces, a
 * different chunk_size would misplace every virtual token). */
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp"
#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/convolution/conv1d.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include "causal_conv1d/kernels/causal_conv1d_kernels.hpp"

/*
  Device helpers and auxiliary kernels shared by the GDN causal conv1d
         front-end ("stage 0") and the decode-step conv1d update.

  The convolution itself lives in xe35_chunk_causal_conv1d_kernels.hpp (prefill)
  and xe35_causal_conv1d_update_kernels.hpp (decode), both on cute::conv1d_dw.
  This header holds what they share, plus the optional z reorder prefill
  submits after the conv (stage 0b'). The a/b gate transpose into the
  [num_v_heads, tvs] layout the chunk kernel indexes them by is folded into the
  tiled conv kernel; values pass through raw, and both consumers activate at
  their load sites.

  Ported from vllm-xpu-kernels csrc/xpu/gdn_attn/xe_2/chunk_causal_conv1d_xe2.hpp
  (the same tree this repo's chunk kernel came from). Translated to this repo's
  conventions: free device functions called from a named-kernel lambda and the
  shared `props` property set. See
  xe35_chunk_causal_conv1d.hpp for the intentional behavioural difference
  (virtual-token grid).

  Placed in namespace gdn::detail.
*/

namespace gdn::detail {

/* ---------------------------------------------------------------------------
 * Virtual-token resolution
 *
 * The chunk kernel indexes q/k/v/a/b by *virtual* token: each sequence is padded
 * up to a kChunkSize multiple, and sequence b owns the virtual range
 * [pre_chunks*kChunkSize, (pre_chunks + ceil(len/kChunkSize))*kChunkSize).
 * Stage 0's grid is one work-group per virtual token, so every work-group has to
 * invert that map: which sequence owns this row, how far into it are we, and is
 * this row chunk padding rather than a real token?
 *
 * Padding rows are real work here, not a skip: they are what makes stage 0
 * self-contained (see the header note). Their q/k/v/a/b are written as zeros,
 * which is also the numerically safe choice downstream -- a zero K row
 * contributes nothing to L = K.K^T and leaves the stage-2 inverse
 * well-conditioned.
 *
 * The inversion is a linear scan over the batch, re-run by every work-group:
 * O(batch_size) loads out of a query_start_loc that stays hot in cache.
 * ------------------------------------------------------------------------- */
struct conv_token_map {
  int batch_id;    ///< owning sequence
  int local_pos;   ///< token index within the sequence
  int seq_len;     ///< that sequence's real token count
  int real_token;  ///< packed index of this token (valid only when !is_pad)
  bool is_pad;     ///< true when this virtual row is chunk padding
  bool valid;      ///< false when no sequence owns the row (grid overhang)
};

CUTE_DEVICE conv_token_map
resolve_virtual_token(const int* query_start_loc, int batch_size, int vt) {
  conv_token_map m{0, 0, 0, 0, true, false};
  int pre_chunks = 0;
  for (int i = 0; i < batch_size; ++i) {
    const int seq_start = query_start_loc[i];
    const int seq_len = query_start_loc[i + 1] - seq_start;
    const int n_chunks = (seq_len + chunk_size - 1) / chunk_size;
    const int v_start = pre_chunks * chunk_size;
    const int v_end = v_start + n_chunks * chunk_size;
    if (vt < v_end) {
      m.batch_id = i;
      m.local_pos = vt - v_start;
      m.seq_len = seq_len;
      m.is_pad = m.local_pos >= seq_len;
      m.real_token = seq_start + m.local_pos;
      m.valid = true;
      return m;
    }
    pre_chunks += n_chunks;
  }
  return m;
}

CUTE_DEVICE void conv_act_apply(ConvAct mode, float& x) {
  /* swish(x, beta) = x * sigmoid(beta*x); silu is swish at beta == 1, so the two
   * arms are identical here and kept separate only to mirror the activation
   * names the Python-side contracts accept. */
  if (mode == ConvAct::silu || mode == ConvAct::swish) {
    x = x / (1.0f + sycl::native::exp(-x));
  }
}

/* ---------------------------------------------------------------------------
 * Stage 0b': the z reorder (optional).
 *
 * z is the output gate of a fused gated RMSNorm. Nothing in this tree consumes
 * it -- the chunk kernel returns the raw delta-rule output -- so this kernel
 * only runs when the caller asks for z, and is indexed by REAL token because
 * that is how a post-attention norm would consume it.
 * ------------------------------------------------------------------------- */
template <typename T>
CUTE_DEVICE void conv_reorder_z_kernel(
    sycl::nd_item<2> const& item,
    T* z_out, const T* mixed_qkvz, const int* token_indx,
    const int total_seqlen, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const int head_v_dim, const bool reorder_input) {
  const int t = static_cast<int>(item.get_global_id(0));
  const int z_chan = static_cast<int>(item.get_global_id(1));
  const int kv_ratio = num_v_heads / num_k_heads;
  const int z_dim_total = num_v_heads * head_v_dim;
  if (t >= total_seqlen || z_chan >= z_dim_total) return;

  const int k_head = z_chan / (kv_ratio * head_v_dim);
  const int head_off = z_chan - k_head * kv_ratio * head_v_dim;
  const int q_dim = head_k_dim, k_dim = head_k_dim;
  const int v_dim = kv_ratio * head_v_dim;
  const int qkvz_dim = q_dim + k_dim + 2 * v_dim;

  const int src_token = token_indx ? token_indx[t] : t;
  size_t src;
  if (!reorder_input) {
    src = static_cast<size_t>(src_token) * num_k_heads * qkvz_dim +
          static_cast<size_t>(k_head) * qkvz_dim + (q_dim + k_dim + v_dim) + head_off;
  } else {
    src = static_cast<size_t>(src_token) * num_k_heads * qkvz_dim +
          2 * static_cast<size_t>(num_k_heads) * head_k_dim +
          static_cast<size_t>(num_v_heads) * head_v_dim +
          static_cast<size_t>(k_head) * v_dim + head_off;
  }
  z_out[static_cast<size_t>(t) * z_dim_total + z_chan] = mixed_qkvz[src];
}

/* Vector form of conv_reorder_z_kernel. The copy is split into 16-byte chunks,
 * total_seqlen * (z_dim_total / kVec) of them; every z run in the source row is
 * head_v_dim long (a multiple of 32, validated at the API), so a chunk never
 * straddles a head and stays 16-byte aligned whenever both base pointers are.
 *
 * A work-group of kGroup lanes owns kGroup * kPerItem consecutive chunks, lane l
 * taking chunks l, l + kGroup, ... so each of its kPerItem loads is coalesced
 * across the sub-group. All loads issue before any store: 512-GRF occupancy
 * leaves few threads per XVE, so the copy needs several loads in flight per
 * work-item to cover memory latency. */

inline constexpr int kReorderZGroup = 256;
inline constexpr int kReorderZPerItem = 8;

template <typename T, int kGroup, int kPerItem>
CUTE_DEVICE void conv_reorder_z_vec_kernel(
    sycl::nd_item<1> const& item,
    T* z_out, const T* mixed_qkvz, const int* token_indx,
    const int total_seqlen, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const int head_v_dim, const bool reorder_input) {
  using Vec = sycl::vec<uint32_t, 4>;
  constexpr int kVec = int(sizeof(Vec) / sizeof(T));
  const int z_dim_total = num_v_heads * head_v_dim;
  const int chunks = z_dim_total / kVec;
  const int n_chunks = total_seqlen * chunks;

  const int kv_ratio = num_v_heads / num_k_heads;
  const int v_dim = kv_ratio * head_v_dim;
  const int qkvz_dim = 2 * head_k_dim + 2 * v_dim;
  const size_t z_base = reorder_input
      ? 2 * static_cast<size_t>(num_k_heads) * head_k_dim + static_cast<size_t>(z_dim_total)
      : static_cast<size_t>(2 * head_k_dim + v_dim);
  const size_t head_pitch = reorder_input ? static_cast<size_t>(v_dim)
                                          : static_cast<size_t>(qkvz_dim);

  const int first = static_cast<int>(item.get_group(0)) * kGroup * kPerItem +
                    static_cast<int>(item.get_local_id(0));
  Vec v[kPerItem];
  size_t dst[kPerItem];
  CUTE_UNROLL
  for (int j = 0; j < kPerItem; ++j) {
    const int c = first + j * kGroup;
    if (c < n_chunks) {
      const int t = c / chunks;
      const int z_chan = (c - t * chunks) * kVec;
      const int k_head = z_chan / v_dim;
      const int head_off = z_chan - k_head * v_dim;
      const int src_token = token_indx ? token_indx[t] : t;
      const size_t src = static_cast<size_t>(src_token) * num_k_heads * qkvz_dim + z_base +
                         static_cast<size_t>(k_head) * head_pitch + head_off;
      v[j] = *reinterpret_cast<const Vec*>(mixed_qkvz + src);
      dst[j] = static_cast<size_t>(t) * z_dim_total + z_chan;
    }
  }
  CUTE_UNROLL
  for (int j = 0; j < kPerItem; ++j) {
    if (first + j * kGroup < n_chunks) {
      *reinterpret_cast<Vec*>(z_out + dst[j]) = v[j];
    }
  }
}

/* ---------------------------------------------------------------------------
 * Named kernel classes -- one per submit, so a profiler can tell the stage-0
 * kernels apart.
 * ------------------------------------------------------------------------- */
template <typename T>
class ChunkConvReorderZKernel;
template <typename T>
class ChunkConvReorderZScalarKernel;

/* ---------------------------------------------------------------------------
 * Per-stage launch entries (one SYCL submit each), following the same contract
 * as the chunk kernel's launch_stage_* family: each is the single source of
 * truth for its stage's grid and SLM setup, so a harness timing one stage in
 * isolation dispatches exactly what the production launcher does.
 * ------------------------------------------------------------------------- */
template <typename T, typename Props>
void launch_stage_reorder_z(
    sycl::queue& queue, Props const& props, GDNConvArguments const& args) {
  constexpr int kVec = 16 / int(sizeof(T));
  const bool vec_ok =
      reinterpret_cast<uintptr_t>(args.z) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(args.mixed_qkvz) % 16 == 0 &&
      args.head_k_dim % kVec == 0 && args.head_v_dim % kVec == 0 &&
      // The kernel indexes chunks in int.
      static_cast<size_t>(args.total_seqlen) * (args.num_v_heads * args.head_v_dim / kVec)
          <= size_t(std::numeric_limits<int>::max());
  if (vec_ok) {
    constexpr int kGroup = kReorderZGroup, kPerItem = kReorderZPerItem;
    const size_t n_chunks = static_cast<size_t>(args.total_seqlen) *
                            (args.num_v_heads * args.head_v_dim / kVec);
    const size_t per_group = size_t(kGroup) * kPerItem;
    const size_t global = (n_chunks + per_group - 1) / per_group * kGroup;
    auto* z = static_cast<T*>(args.z);
    auto* mixed_qkvz = static_cast<const T*>(args.mixed_qkvz);
    const auto a = args;
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<ChunkConvReorderZKernel<T>>(
          sycl::nd_range<1>{global, kGroup}, props,
          [=](sycl::nd_item<1> item) {
            conv_reorder_z_vec_kernel<T, kReorderZGroup, kReorderZPerItem>(
                item, z, mixed_qkvz, a.token_indx, a.total_seqlen, a.num_k_heads,
                a.head_k_dim, a.num_v_heads, a.head_v_dim, a.reorder_input);
          });
    });
    return;
  }

  // Misaligned caller views only: the scalar copy.
  constexpr int kChanPerGroup = 64;
  const int z_dim_total = args.num_v_heads * args.head_v_dim;
  const int chan_groups = (z_dim_total + kChanPerGroup - 1) / kChanPerGroup;
  sycl::range<2> local(1, kChanPerGroup);
  sycl::range<2> global(args.total_seqlen, chan_groups);

  auto* z = static_cast<T*>(args.z);
  auto* mixed_qkvz = static_cast<const T*>(args.mixed_qkvz);
  const auto a = args;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<ChunkConvReorderZScalarKernel<T>>(
        sycl::nd_range<2>{global * local, local}, props,
        [=](sycl::nd_item<2> item) {
          conv_reorder_z_kernel<T>(
              item, z, mixed_qkvz, a.token_indx, a.total_seqlen, a.num_k_heads,
              a.head_k_dim, a.num_v_heads, a.head_v_dim, a.reorder_input);
        });
  });
}

/* Kernel property set for stage 0.
 *
 * sub_group_size is pinned for the same reason the chunk stages pin it: the SLM
 * norm combine and the lane->channel map are both written against it, so letting
 * the compiler pick would silently change the reduction's shape.
 */
/* GRF is pinned too: a host build linked with a larger default (the source library links
 * with -cl-intel-512-GRF-per-thread) halves occupancy of these bandwidth-bound
 * kernels; CRI, H32 N8192 conv goes 479 us -> 719 us at 256 or 512 GRF. */
inline constexpr int kConvGrfSize = 128;
/* The fused q/k norm holds its q/k blocks across the work-group reduction: at
 * 128 GRF its stage-0 kernel spills and runs ~1.3x slower, use 512 in Xe3p; others 256. */
#if defined(XPU_ENABLED_XE3P)
inline constexpr int kConvNormGrfSize = 512;
#else
inline constexpr int kConvNormGrfSize = 256;
#endif
template <int GrfSize = kConvGrfSize>
inline auto make_conv_kernel_props() {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  // DPC++ drops grf_size<512> in ahead-of-time builds; maximum_registers<512> reaches IGC.
  if constexpr (GrfSize == 512)
    return syclex::properties{syclex::sub_group_size<sub_group_size>,
                              intelex::maximum_registers<512>};
  else
    return syclex::properties{syclex::sub_group_size<sub_group_size>,
                              intelex::grf_size<GrfSize>};
}

}  // namespace gdn::detail

/*
  Token-tiled stage 0, convolving through the cute::conv1d_dw atom.

  This is the only prefill conv implementation. conv_tiled_validate() lists the
  layouts it needs; chunk_causal_conv1d_launch() rejects anything else with
  kErrorInvalidProblem.

*/

namespace gdn::detail {

/* Output positions (virtual tokens) per tile.
 *
 * 8 is the block2D STORE height limit, and it is reachable unconditionally
 * here: kChunkSize is 64 so total_virtual_seqlen is always a multiple of 8, and
 * kConvPosPerTile >= kMaxConvWidth - 1 = 7 holds. So there is no per-width
 * dispatch on it and no runtime fallback for the tile size -- one instantiation
 * per conv width, not seven times four. */
static constexpr int kConvPosPerTile = 8;

/* The fused-norm path runs 16-token tiles to amortise its fixed per-tile cost
 * (SLM round, barrier, cross-sub-group broadcast) over more tokens. The plain
 * path has no such cost and stays at the base tile. Both divide the 64-token
 * chunk padding, so total_virtual_seqlen stays exact. */
template <bool FuseNorm>
static constexpr int conv_pos_per_tile = FuseNorm ? 2 * kConvPosPerTile : kConvPosPerTile;

/* Sub-groups per work-group, capped by the channel blocks actually available.
 * 8 x 16 = 128 lanes at the production shape, where a k_head's group is 768
 * channels = 24 blocks, i.e. 3 blocks per sub-group. */
static constexpr int kConvMaxSgPerWg = 8;

/* Channel blocks a sub-group issues before it consumes any of them.
 *
 * A sub-group's blocks are independent, so issuing a whole round's loads back
 * to back keeps them in flight together instead of paying one memory round trip
 * per block. 3 is the production shape's blocks per sub-group (24 blocks over 8
 * sub-groups), so it runs as a single round, and several blocks per sub-group
 * share one per-tile prologue.
 *
 * Must be >= kConvMaxQkBlkPerSg: the fused norm holds its q/k blocks by
 * compile-time slot, which requires them all to land in the first round. */
static constexpr int kConvBlkInFlight = 3;

/* q/k channel blocks one sub-group may hold when the fused L2 norm is on.
 *
 * Those blocks cannot be stored in the first phase -- their scale is not known
 * until every sub-group's partial sums have met in SLM -- so each one costs
 * kConvPosPerTile * 2 = 16 live fp32 registers. The bound keeps that array a
 * compile-time size, so its indexing stays off the register-indirect path.
 *
 * 2 is slack over the production shape, which needs exactly 1: a k_head's q and
 * k together are 2 * 128 / 32 = 8 blocks and there are 8 sub-groups, so the
 * strided walk gives each sub-group one. conv_fused_norm_ok() rejects any
 * shape that would need more, which is not cosmetic -- the walk in the kernel is
 * bounded by this constant, so a shape needing 3 would silently never convolve
 * its third q/k block. */
static constexpr int kConvMaxQkBlkPerSg = 2;
static_assert(kConvBlkInFlight >= kConvMaxQkBlkPerSg,
  "every held q/k block must be issued in the first in-flight round");

/// At width 7/8 three blocks in flight spill at 128 GRF; two do not.
constexpr int conv_blk_in_flight(int width) {
  return width >= 7 ? 2 : kConvBlkInFlight;
}
static_assert(conv_blk_in_flight(kMaxConvWidth) >= kConvMaxQkBlkPerSg,
  "every held q/k block must be issued in the first in-flight round");

/* ---------------------------------------------------------------------------
 * Channel role mapping
 *
 * `lc` is a local channel within one k_head's conv group, ordered
 * [q(head_k_dim) | k(head_k_dim) | v(kv_ratio*head_v_dim)] -- the same order
 * the decode step's split mode walks.
 *
 * Note src_chan == conv_chan in the pre-split (`reorder_input`) case: the
 * pre-split mixed_qkvz order [all q | all k | all v | all z] IS the conv
 * channel order for the first three blocks. That is not a coincidence worth
 * relying on silently, so it is spelled out rather than collapsed.
 * ------------------------------------------------------------------------- */
struct conv_chan_roles {
  int conv_chan;  ///< index into conv channel space [all q | all k | all v]
  int src_chan;   ///< column in mixed_qkvz
  int out_col;    ///< column in the q / k / v output row
  int role;       ///< 0 = q, 1 = k, 2 = v
};

CUTE_DEVICE conv_chan_roles
conv_map_channel(int lc, int k_head, bool reorder_input, int num_k_heads,
                 int head_k_dim, int v_dim) {
  const int q_dim = head_k_dim;
  const int k_dim = head_k_dim;
  const int qkvz_dim = q_dim + k_dim + 2 * v_dim;

  conv_chan_roles m{};
  if (lc < q_dim) {
    m.role = 0;
    m.out_col = k_head * q_dim + lc;
    m.conv_chan = m.out_col;
  } else if (lc < q_dim + k_dim) {
    m.role = 1;
    const int off = lc - q_dim;
    m.out_col = k_head * k_dim + off;
    m.conv_chan = num_k_heads * q_dim + m.out_col;
  } else {
    m.role = 2;
    const int off = lc - q_dim - k_dim;
    m.out_col = k_head * v_dim + off;
    m.conv_chan = num_k_heads * (q_dim + k_dim) + m.out_col;
  }
  m.src_chan = reorder_input ? m.conv_chan : (k_head * qkvz_dim + lc);
  return m;
}

/* ---------------------------------------------------------------------------
 * Stage 0a (tiled): the conv itself.
 *
 * group(0) = k_head, group(1) = token tile. Lanes are one dimension so a
 * sub-group is 16 contiguous lanes, which is what the block2D partitioners
 * assume.
 * ------------------------------------------------------------------------- */
template <typename T, int Width, bool FuseNorm, bool YBlocked>
CUTE_DEVICE void conv_qkv_tiled_kernel(
    sycl::nd_item<2> const& item,
    const sycl::local_accessor<float, 1>& norm_slm,
    T* q, T* k, T* v, const T* mixed_qkvz,
    const T* w_tap_major, const T* conv_bias, const T* conv_state,
    const int conv_state_stride_slot, const int conv_state_stride_tap,
    const int* query_start_loc, const int* cache_indices,
    const bool* has_initial_state, const ConvAct activation,
    const int pad_slot_id, const bool reorder_input, const int batch_size,
    const int total_seqlen, const int total_virtual_seqlen,
    const int num_k_heads, const int head_k_dim, const int num_v_heads,
    const int head_v_dim, const int sg_per_wg, const int src_row_elems,
    const bool packed_outputs, const float q_scale, float* b_out, float* a_out, const T* mixed_ba) {
  using namespace cute;

  constexpr int kW    = Width;
  constexpr int kTok  = conv_pos_per_tile<FuseNorm>;
  constexpr int kRows = kTok + kW - 1;          // halo'd source window
  constexpr int kCPB  = kConvChanPerBlock;
  constexpr int kTaps = kW - 1;

  /* Channels a lane holds per block, and values a destination fragment holds.
   * Both follow from the copy op alone -- d32 over bf16 puts 2 channels in a
   * lane -- so they are known here rather than only after the first fragment is
   * partitioned, which is what lets the deferred-value arrays below have a
   * compile-time size. Each is re-derived from the real fragments inside
   * compute_block() and static_asserted against these. */
  constexpr int kCPL     = kCPB / sub_group_size;
  constexpr int kNumDstV = kTok * kCPL;

  static_assert(kTok >= kW - 1,
    "the first-tile row shift is the compile-time constant Width - 1, which "
    "requires that only local_pos0 == 0 ever needs conv_state");
  static_assert(chunk_size % kTok == 0,
    "a token tile must not straddle two sequences");
  static_assert(kRows <= 32, "block2D load height limit is 32 rows");

  /* Dispatch walks the linear work-group id with group(1) fastest. Taken as
   * (k_head, tile) directly, co-resident work-groups all read one k_head's
   * column strip of mixed_qkvz and camp on a few memory channels. With k_head
   * fastest, consecutive work-groups cover whole rows instead. */
  const int nkh    = static_cast<int>(item.get_group_range(0));
  const int L      = static_cast<int>(item.get_group(0)) *
                         static_cast<int>(item.get_group_range(1)) +
                     static_cast<int>(item.get_group(1));
  const int k_head = L % nkh;
  const int tile   = L / nkh;
  const int lid    = static_cast<int>(item.get_local_id(1));
  const int lane   = lid % sub_group_size;
  const int sg_id  = lid / sub_group_size;

  const int kv_ratio = num_v_heads / num_k_heads;
  const int q_dim = head_k_dim;
  const int v_dim = kv_ratio * head_v_dim;
  const int group_chans = 2 * q_dim + v_dim;
  const int blocks = group_chans / kCPB;

  const int qk_row_elems  = num_k_heads * head_k_dim;
  const int v_row_elems   = num_v_heads * head_v_dim;
  const int conv_dim = num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim;

  /* ---- the tile's place in the varlen layout, resolved once ---- */
  const int vt0 = tile * kTok;
  const conv_token_map map = resolve_virtual_token(query_start_loc, batch_size, vt0);
  if (!map.valid) return;  // grid overhang; unreachable for an aligned grid

  const int lp0 = map.local_pos;
  const int seq_start = map.real_token - lp0;
  if (packed_outputs && lp0 >= map.seq_len) return;
  const int out_row0 = packed_outputs ? map.real_token : vt0;
  const int out_height = packed_outputs ? seq_start + map.seq_len : total_virtual_seqlen;
  const int gate_stride = packed_outputs ? total_seqlen : total_virtual_seqlen;
  const int slot = cache_indices[map.batch_id];
  const bool inactive = (slot == pad_slot_id);
  /* pad_slot_id is -1 by convention, and the state surface's base address is
   * computed unconditionally (a block2D descriptor is built even where the copy
   * is never issued), so the slot has to be clamped rather than trusted. */
  const int safe_slot = inactive ? 0 : slot;
  const bool has_init =
      (has_initial_state == nullptr) || has_initial_state[map.batch_id];

  /* Only the first tile of a sequence needs history from the state pool, per the
   * kTok >= kW - 1 static_assert above. */
  const bool first_tile = (lp0 == 0);
  const bool use_state = first_tile && has_init && !inactive;

  const int x_row0 = first_tile ? seq_start : (seq_start + lp0 - kTaps);
  const bool act_silu = (activation == ConvAct::silu || activation == ConvAct::swish);

  /* ---- surfaces ----
   * Row-major (rows, channels): channels are the stride-1 (x) mode and rows the
   * dynamic-stride (y) mode, which is what make_block_2d_copy infers. */
  Tensor mX = make_tensor(make_gmem_ptr(mixed_qkvz),
                          make_layout(make_shape(total_seqlen, src_row_elems),
                                      make_stride(src_row_elems, _1{})));
  Tensor mW = make_tensor(make_gmem_ptr(w_tap_major),
                          make_layout(make_shape(Int<kW>{}, conv_dim),
                                      make_stride(conv_dim, _1{})));
  Tensor mB = make_tensor(make_gmem_ptr(conv_bias),
                          make_layout(make_shape(_1{}, conv_dim),
                                      make_stride(conv_dim, _1{})));
  Tensor mS = make_tensor(make_gmem_ptr(conv_state +
                                        static_cast<size_t>(safe_slot) * conv_state_stride_slot),
                          make_layout(make_shape(Int<kTaps>{}, conv_dim),
                                      make_stride(conv_state_stride_tap, _1{})));

  auto copy_x = make_block_2d_copy(XE_LOAD_2D<32, kRows, 16>{}, mX);
  auto copy_w = make_block_2d_copy(XE_LOAD_2D<32, kW,    16>{}, mW);
  auto copy_b = make_block_2d_copy(XE_LOAD_2D<32, 1,     16>{}, mB);
  auto copy_s = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mS);

  /* Row origin comes from domain_offset, not from local_tile: consecutive
   * windows overlap by W - 1 rows so the row extent is not the row stride. The
   * channel axis does tile cleanly (every offset below is a multiple of 32), so
   * that one stays local_tile. Same split xe_moe_gemm_greedy.hpp uses. */
  Tensor cX = domain_offset(make_coord(x_row0, 0), make_identity_tensor(mX.shape()));
  Tensor cW = make_identity_tensor(mW.shape());
  Tensor cB = make_identity_tensor(mB.shape());
  Tensor cS = make_identity_tensor(mS.shape());

  /* ---- one channel block's loads ----
   * Everything a block reads, issued with no use of the result, so a caller can
   * issue several blocks before it waits on any. Returned by value: the
   * fragments are register arrays with static layouts, so every block's tuple has
   * the same type. The state tile is only read on a sequence's first tile. */
  auto load_block = [&](int blk) {
    const conv_chan_roles cr = conv_map_channel(blk * kCPB, k_head, reorder_input,
                                                num_k_heads, head_k_dim, v_dim);
    Tensor gX = local_tile(cX, Shape<Int<kRows>, Int<kCPB>>{},
                           make_coord(_0{}, cr.src_chan / kCPB));
    Tensor gW = local_tile(cW, Shape<Int<kW>,    Int<kCPB>>{},
                           make_coord(_0{}, cr.conv_chan / kCPB));
    Tensor gB = local_tile(cB, Shape<_1,         Int<kCPB>>{},
                           make_coord(_0{}, cr.conv_chan / kCPB));
    Tensor gS = local_tile(cS, Shape<Int<kTaps>, Int<kCPB>>{},
                           make_coord(_0{}, cr.conv_chan / kCPB));

    return causal_conv1d::detail::load_conv_block(
        lane, copy_x, gX, copy_w, gW, copy_b, gB, copy_s, gS,
        blk < blocks, conv_bias != nullptr, use_state);
  };

  /* ---- one channel block's whole life, in one definition ----
   * Called three ways, each with compile-time DoCompute / DoStore so no runtime
   * mode branch survives: compute-and-store for blocks the norm does not touch,
   * compute-only for a q/k block whose scale is not known yet, and store-only
   * for that same block once it is. One definition is what stops the padded-row
   * predication and the channel addressing from drifting between two store
   * sites.
   *
   * `vals` is in logical (row, channel slot) order, NOT fragment value order:
   * the caller squares and scales it, and should not have to know the
   * destination fragment's value permutation to do so.
   *
   * `frags` is load_block(blk)'s result when computing, and ignored (any value)
   * for a store-only call. */
  auto process_block = [&](auto do_compute, auto do_store, int blk,
                           float (&vals)[kNumDstV], auto& frags) {
    const int lc0 = blk * kCPB;
    const conv_chan_roles cr =
        conv_map_channel(lc0, k_head, reorder_input, num_k_heads, head_k_dim, v_dim);

    /* A 32-channel block never straddles a q/k/v role: 32 divides head_k_dim and
     * kv_ratio*head_v_dim, which conv_block2d_layout_ok() checks. So one role
     * lookup per block is enough, and it only picks a pointer and a row width. */
    T* out_ptr = (cr.role == 0) ? q : (cr.role == 1) ? k : v;
    const int out_row_elems = (cr.role == 2) ? v_row_elems : qk_row_elems;

    Tensor mY = make_tensor(make_gmem_ptr(out_ptr),
                            make_layout(make_shape(out_height, out_row_elems),
                                        make_stride(out_row_elems, _1{})));
    /* q/k/v go through L2 (Default). WB.UC.UC serialises the write stream on
     * CRI: with a cold L2 the cached store makes this conv faster on
     * mid/large KDA shapes (same finding as causal_conv1d). It
     * also avoids the IGC crash kWB_UC_UC hits at AOT link time for bmg-g21. */
    constexpr auto kYStoreCache = XeStoreCachePolicy::kDefault;
    auto copy_y = make_block_2d_copy(XE_STORE_2D<32, (kTok < 8 ? kTok : 8), 16, kYStoreCache>{}, mY);
    auto thr_y  = copy_y.get_slice(lane);
    Tensor cY = domain_offset(make_coord(out_row0, 0), make_identity_tensor(mY.shape()));
    Tensor gY = local_tile(cY, Shape<Int<kTok>,  Int<kCPB>>{},
                           make_coord(_0{}, cr.out_col / kCPB));
    auto tYgY = thr_y.partition_D(gY);
    auto tYrY = thr_y.partition_sg_fragment_S(gY);

    /* Chunk-blocked output ([ceil(T/16)][heads][16][head_dim], see
     * GDNConvArguments::chunk_blocked_outputs). A tile inside one 16-token
     * chunk and one sequence is a single store into the tensor viewed as a
     * [round_up(total_seqlen, 16) * heads, head_dim] surface. Edge tiles use
     * one surface per (chunk, head), clipped at the sequence end; a tile
     * crossing a chunk boundary takes a second store into the next chunk's
     * surface at a negative row origin, and the hardware drops the rows
     * outside each surface. */
    auto store_y = [&]() {
      if constexpr (!YBlocked) {
        copy(copy_y, tYrY, tYgY);
      } else {
        /* hd is a compile-time 128 on the common path, so the surface shape
         * and the chunk/head row offsets fold into constants. */
        auto store_blocked = [&](auto hd) {
          const int heads = out_row_elems / hd;
          const int head = cr.out_col / hd;
          const int d_blk = (cr.out_col - head * hd) / kCPB;
          const int chunk = out_row0 >> 4;
          const int r0 = out_row0 & 15;
          if (r0 <= 16 - kTok && out_row0 + kTok <= out_height) {
            Tensor mYa = make_tensor(make_gmem_ptr(out_ptr),
                                     make_layout(make_shape((total_seqlen + 15) / 16 * 16 * heads, hd),
                                                 make_stride(hd, _1{})));
            auto copy_ya = make_block_2d_copy(
                XE_STORE_2D<32, (kTok < 8 ? kTok : 8), 16, kYStoreCache>{}, mYa);
            auto thr_ya = copy_ya.get_slice(lane);
            Tensor cYa = domain_offset(make_coord(chunk * 16 * heads + head * 16 + r0, 0),
                                       make_identity_tensor(mYa.shape()));
            Tensor gYa = local_tile(cYa, Shape<Int<kTok>, Int<kCPB>>{}, make_coord(_0{}, d_blk));
            copy(copy_ya, tYrY, thr_ya.partition_D(gYa));
            return;
          }
          auto store_chunk = [&](int c, int row) {
            T* base = out_ptr + static_cast<size_t>(c) * 16 * out_row_elems +
                      static_cast<size_t>(head) * 16 * hd;
            const int rows = out_height - c * 16 < 16 ? out_height - c * 16 : 16;
            Tensor mYb = make_tensor(make_gmem_ptr(base),
                                     make_layout(make_shape(rows, hd), make_stride(hd, _1{})));
            auto copy_yb = make_block_2d_copy(
                XE_STORE_2D<32, (kTok < 8 ? kTok : 8), 16, kYStoreCache>{}, mYb);
            auto thr_yb = copy_yb.get_slice(lane);
            Tensor cYb = domain_offset(make_coord(row, 0), make_identity_tensor(mYb.shape()));
            Tensor gYb = local_tile(cYb, Shape<Int<kTok>, Int<kCPB>>{}, make_coord(_0{}, d_blk));
            copy(copy_yb, tYrY, thr_yb.partition_D(gYb));
        };
        for (int c = chunk; c * 16 < out_row0 + kTok && c * 16 < out_height; ++c) {
          store_chunk(c, out_row0 - c * 16);
        }
        };
        const int hd = (cr.role == 2) ? head_v_dim : head_k_dim;
        if (hd == 128) {
          store_blocked(Int<128>{});
        } else {
          store_blocked(hd);
        }
      }
    };

    using DstTV = decltype(tYrY.tv_layout());
    constexpr int kNumDstVfrag = cosize_v<typename decltype(tYrY)::layout_type>;
    static_assert(kNumDstVfrag == kNumDstV,
      "the destination fragment is not kConvPosPerTile rows x kCPL channels");
    static_assert(kCPL == causal_conv1d::detail::kChanPerLane,
      "d32-over-bf16 carries 2 channels per lane");
    constexpr ::cute::detail::Conv1dFragmentMap<DstTV, kNumDstV, kTok, kCPL> dmap{};

    if constexpr (decltype(do_compute)::value) {
      causal_conv1d::detail::convolve_block<T, kTok, kW, true>(
          frags, tYrY.tv_layout(), first_tile, use_state, conv_bias != nullptr, act_silu, vals);
    }

    if constexpr (decltype(do_store)::value) {
      /* Padding is a predicated register write, not a predicated store: the row
       * index is a compile-time constant so `(lp0 + r) < seq_len` is the only
       * runtime part, and a fully padded tile takes exactly the same path. That
       * is what keeps "every row stage 1 can read was written by stage 0" true
       * with no caller-side memset and no second kernel. */
      for_each(make_seq<kTok>{}, [&](auto r) {
        const bool row_ok = !inactive && (lp0 + int(r) < map.seq_len);
        for_each(make_seq<kCPL>{}, [&](auto s) {
          constexpr int vv = dmap.v_of[int(r) * kCPL + int(s)];
          tYrY(C<vv>{}) = row_ok ? static_cast<T>(vals[int(r) * kCPL + int(s)])
                                 : T(0.0f);
        });
      });
      store_y();
    }
  };

  /* Strided sub-group walk over the k_head's channel blocks, kConvBlkInFlight
   * blocks per round: slot i of round `base` is block base + i * sg_per_wg. A
   * runtime round count rather than a divisibility requirement, so head dims
   * that give an awkward block count still run (slots past `blocks` issue
   * nothing and are skipped). */
  if (inactive || lp0 >= map.seq_len) {
    /* No real row (chunk padding or a pad slot): every output is zero, so the
     * loads and the conv are skipped. */
    float zeros[kNumDstV] = {};
    int no_frags = 0;
    for (int blk = sg_id; blk < blocks; blk += sg_per_wg) {
      process_block(false_type{}, true_type{}, blk, zeros, no_frags);
    }
  } else if constexpr (!FuseNorm) {
    float vals[kNumDstV];
    causal_conv1d::detail::for_each_block_round<conv_blk_in_flight(Width)>(
        sg_id, blocks, sg_per_wg, load_block, [&](int blk, auto, auto& frags) {
          process_block(true_type{}, true_type{}, blk, vals, frags);
        });
  } else {
    /* ---- fused q/k L2 norm: two phases over the same strided walk ----
     * q and k are the first 2 * head_k_dim channels of the k_head's group, so
     * their blocks are [0, qk_blocks) and v owns the rest. The walk is split at
     * that boundary rather than filtered inside one loop, because the q/k half
     * has to be bounded by kConvMaxQkBlkPerSg at compile time -- both to size the
     * held-value array and to keep its indexing off the register-indirect path. */
    const int qk_blocks = 2 * q_dim / kCPB;

    float pend[kConvMaxQkBlkPerSg][kNumDstV];
    float qsq[kTok] = {};
    float ksq[kTok] = {};

    /* One walk over every block. A q/k block in slot pp of the first round is
     * held in pend[pp] -- the same block-to-sub-group assignment as a separate
     * q/k walk, so each sub-group's partial sums are unchanged -- and v needs no
     * scale, so v blocks are finished here and their registers are dead before
     * the barrier. conv_fused_norm_ok() bounds q/k to kConvMaxQkBlkPerSg slots,
     * which the static_assert on kConvBlkInFlight puts in the first round. */
    float vals[kNumDstV];
    causal_conv1d::detail::for_each_block_round<conv_blk_in_flight(Width)>(
        sg_id, blocks, sg_per_wg, load_block, [&](int blk, auto pp, auto& frags) {
          if constexpr (int(pp) < kConvMaxQkBlkPerSg) {
            if (blk < qk_blocks) {
              process_block(true_type{}, false_type{}, blk, pend[int(pp)], frags);

              /* Which accumulator a block feeds is a property of the block, not of
               * the lane: a 32-channel block is entirely q or entirely k. */
              const bool is_q = (blk * kCPB) < q_dim;
              for_each(make_seq<kTok>{}, [&](auto r) {
                float p = 0.0f;
                for_each(make_seq<kCPL>{}, [&](auto s) {
                  const float x = pend[int(pp)][int(r) * kCPL + int(s)];
                  p += x * x;
                });
                if (is_q) { qsq[int(r)] += p; } else { ksq[int(r)] += p; }
              });
              return;
            }
          }
          process_block(true_type{}, true_type{}, blk, vals, frags);
        });

    /* ---- one SLM round, one barrier, all kTok tokens ----
     * norm_slm is (sg_per_wg, kTok, 2). Summing over every sub-group is exact
     * even though most of them hold no q at all: a v-only sub-group's partial is
     * 0, so channel-role boundaries need not align with sub-group boundaries. */
    auto sg = item.get_sub_group();
    const bool sg_leader = (sg.get_local_linear_id() == 0);
    for_each(make_seq<kTok>{}, [&](auto r) {
      const float q_sg = sycl::reduce_over_group(sg, qsq[int(r)], sycl::plus<float>());
      const float k_sg = sycl::reduce_over_group(sg, ksq[int(r)], sycl::plus<float>());
      if (sg_leader) {
        norm_slm[(sg_id * kTok + int(r)) * 2]     = q_sg;
        norm_slm[(sg_id * kTok + int(r)) * 2 + 1] = k_sg;
      }
    });
    sycl::group_barrier(item.get_group());

    /* ---- scale and store the held q/k blocks ----
     * No trailing barrier: norm_slm is read-only from here to the end of the
     * kernel and no other tile reuses this work-group's allocation. */
    /* A sub-group's walk starts at blk == sg_id, so only the first qk_blocks
     * sub-groups can hold q/k; the rest wrote exact zeros. Skipping them adds
     * the same partials in the same order, so the result is bit-identical to
     * summing all sg_per_wg entries, and fewer SLM reads whenever q/k has fewer
     * blocks than there are sub-groups. */
    const int qk_sgs = qk_blocks < sg_per_wg ? qk_blocks : sg_per_wg;

    /* The whole (kConvMaxSgPerWg, kTok, 2) table is 128 floats = 16 lanes x 8,
     * so each lane pulls its own 8 contiguous floats in one coalesced SLM read
     * instead of 64 scalar reads per sub-group. Lane l then holds sub-group
     * i = l / 2 and rows r in [4 * (l % 2), 4 * (l % 2) + 4), both roles; a
     * compile-time-lane broadcast rebuilds each row's sum in sub-group order
     * (i = 0, 1, ...), so the result is deterministic. */
    constexpr int kPer = kConvMaxSgPerWg * kTok * 2 / sub_group_size;
    constexpr int kRowsPerLane = kPer / 2;
    static_assert(kConvMaxSgPerWg * kTok * 2 == sub_group_size * kPer && kRowsPerLane * 2 == kTok,
                  "the norm table must be exactly one kTok-float run per lane, 2 lanes per sub-group");
    float part[kPer];
    for_each(make_seq<kPer>{}, [&](auto j) { part[int(j)] = norm_slm[lane * kPer + int(j)]; });

    for_each(make_seq<kConvMaxQkBlkPerSg>{}, [&](auto pp) {
      const int blk = sg_id + int(pp) * sg_per_wg;
      if (blk >= qk_blocks) return;
      const bool is_q = (blk * kCPB) < q_dim;

      for_each(make_seq<kTok>{}, [&](auto r) {
        constexpr int h  = int(r) / kRowsPerLane;
        constexpr int e0 = (int(r) % kRowsPerLane) * 2;
        const float mine = is_q ? part[e0] : part[e0 + 1];
        float total = 0.0f;
        for_each(make_seq<kConvMaxSgPerWg>{}, [&](auto i) {
          const float p = sycl::select_from_group(sg, mine, 2 * int(i) + h);
          if (int(i) < qk_sgs) total += p;
        });
        /* Divide by the root, then scale -- not multiply by a fused reciprocal.
         * Same expression in the same order as the decode step and the stage-1
         * prologue, so moving the work between stages does not move the result. */
        const float root = sycl::sqrt(total + eps);
        for_each(make_seq<kCPL>{}, [&](auto s) {
          const float x = pend[int(pp)][int(r) * kCPL + int(s)];
          pend[int(pp)][int(r) * kCPL + int(s)] = is_q ? (x / root * q_scale) : (x / root);
        });
      });

      int no_frags = 0;
      process_block(false_type{}, true_type{}, blk, pend[int(pp)], no_frags);
    });
  }

  /* ---- the a/b gate transpose, folded in ----
   * This tile's kTok tokens x kv_ratio v_heads, written [v_head, virtual_token],
   * zeros on pad rows and pad slots. Padding zeros are only tidy, not
   * load-bearing: launch 1 gives padding rows zero decay and zero write
   * strength itself, whatever they hold. */
  if (b_out != nullptr) {
    const int lanes = sg_per_wg * sub_group_size;
    for (int i = lid; i < kTok * kv_ratio; i += lanes) {
      const int r = i % kTok;
      const int e = i / kTok;
      const int v_head = k_head * kv_ratio + e;
      if (packed_outputs && lp0 + r >= map.seq_len) continue;
      const size_t dst = static_cast<size_t>(v_head) * gate_stride + out_row0 + r;
      float bv = 0.0f, av = 0.0f;
      if (!inactive && lp0 + r < map.seq_len) {
        const size_t t = static_cast<size_t>(seq_start + lp0 + r);
        size_t b_idx, a_idx;
        if (!reorder_input) {
          const size_t step = (t * num_v_heads + static_cast<size_t>(k_head) * kv_ratio) * 2;
          b_idx = step + e;
          a_idx = step + kv_ratio + e;
        } else {
          const size_t step = t * num_v_heads * 2;
          b_idx = step + v_head;
          a_idx = step + num_v_heads + v_head;
        }
        bv = static_cast<float>(mixed_ba[b_idx]);
        av = static_cast<float>(mixed_ba[a_idx]);
      }
      b_out[dst] = bv;
      a_out[dst] = av;
    }
  }
}

/* ---------------------------------------------------------------------------
 * The conv inside the chunk kernels (ConvPlacement::kChunkKernels)
 *
 * Launch 1 convolves q/k for its own chunk (ConvQkPrologue) and launch 2
 * convolves v for its own (v_head, dv tile) (ConvVSource), both through the
 * same causal_conv1d core as stage 0, so there is no stage-0 launch, v is never
 * stored, and launch 2 commits the conv state.
 * ------------------------------------------------------------------------- */

/* Everything the in-kernel conv reads and writes, as typed device pointers. */
template <typename T>
struct ConvQkvParams {
  T* q;
  T* k;
  T* conv_state;  // read for a sequence's first chunk, rolled by launch 2
  const T* mixed_qkvz;
  const T* w_tap_major;
  const T* conv_bias;
  const T* mixed_ba;
  const int* query_start_loc;
  const int* cache_indices;
  const bool* has_initial_state;
  ConvAct activation;
  int pad_slot_id;
  bool reorder_input;
  bool packed_outputs;
  int conv_state_stride_slot;
  int conv_state_stride_tap;
  int batch_size;
  int total_seqlen;
  int total_virtual_seqlen;
  int num_k_heads;
  int head_k_dim;
  int num_v_heads;
  int head_v_dim;
  int src_row_elems;

  CUTE_HOST_DEVICE int kv_ratio() const { return num_v_heads / num_k_heads; }
  CUTE_HOST_DEVICE int conv_dim() const {
    return num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim;
  }
  CUTE_HOST_DEVICE bool act_silu() const {
    return activation == ConvAct::silu || activation == ConvAct::swish;
  }
};

template <typename T>
inline ConvQkvParams<T> make_conv_qkv_params(GDNConvArguments const& args) {
  ConvQkvParams<T> p;
  p.q = static_cast<T*>(args.q);
  p.k = static_cast<T*>(args.k);
  p.conv_state = static_cast<T*>(args.conv_state);
  p.mixed_qkvz = static_cast<const T*>(args.mixed_qkvz);
  p.w_tap_major = static_cast<const T*>(args.conv_weight_tap_major != nullptr
                                            ? args.conv_weight_tap_major
                                            : args.conv_weight_tap_major_tmp);
  p.conv_bias = static_cast<const T*>(args.conv_bias);
  p.mixed_ba = static_cast<const T*>(args.mixed_ba);
  p.query_start_loc = args.query_start_loc;
  p.cache_indices = args.cache_indices;
  p.has_initial_state = args.has_initial_state;
  p.activation = args.activation;
  p.pad_slot_id = args.pad_slot_id;
  p.reorder_input = args.reorder_input;
  p.packed_outputs = args.packed_outputs;
  p.conv_state_stride_slot = args.conv_state_stride_slot;
  p.conv_state_stride_tap = args.conv_state_stride_tap;
  p.batch_size = args.batch_size;
  p.total_seqlen = args.total_seqlen;
  p.total_virtual_seqlen = args.total_virtual_seqlen;
  p.num_k_heads = args.num_k_heads;
  p.head_k_dim = args.head_k_dim;
  p.num_v_heads = args.num_v_heads;
  p.head_v_dim = args.head_v_dim;
  p.src_row_elems = conv_src_row_elems(args);
  return p;
}

/* Launch 1's conv prologue, the model of NoConvPrologue's interface: one
 * sub-group convolves one kTok-token slice of a chunk over the k_head's q and k
 * channel blocks with stage 0's copies and core calls, stores q/k as stage 0
 * does, and sums the squares of the stored values per row and lane, over the
 * two channels the lane holds of each block, for the caller's butterfly to
 * finish. That is not the norm loop's operand order, so the sum can differ in
 * the last fp32 bit. */
template <typename T, int Width>
struct ConvQkPrologue {
  static constexpr bool kEnabled = true;
  static constexpr int kTok = chunk_size / 4;  // one slice per sub-group of a group

  ConvQkvParams<T> p;

  CUTE_DEVICE void convolve_rows(const int k_head, const int vt0, const int lane,
                                 float (&q_sum)[kTok], float (&k_sum)[kTok]) const {
    using namespace cute;
    constexpr int kW    = Width;
    constexpr int kRows = kTok + kW - 1;
    constexpr int kTaps = kW - 1;
    constexpr int kCPB  = kConvChanPerBlock;
    constexpr int kCPL  = causal_conv1d::detail::kChanPerLane;
    constexpr int kNumDstV = kTok * kCPL;
    static_assert(kTok >= kTaps && kRows <= 32, "one block2D window per slice");

    const conv_token_map map = resolve_virtual_token(p.query_start_loc, p.batch_size, vt0);
    if (!map.valid) return;
    const int lp0 = map.local_pos;
    const int seq_start = map.real_token - lp0;
    if (p.packed_outputs && lp0 >= map.seq_len) return;  // stage 0 skips it too
    const int out_row0 = p.packed_outputs ? map.real_token : vt0;
    const int out_height = p.packed_outputs ? seq_start + map.seq_len : p.total_virtual_seqlen;
    const int slot = p.cache_indices[map.batch_id];
    const bool inactive = (slot == p.pad_slot_id);
    const int safe_slot = inactive ? 0 : slot;
    const bool has_init = (p.has_initial_state == nullptr) || p.has_initial_state[map.batch_id];
    const bool first_tile = (lp0 == 0);
    const bool use_state = first_tile && has_init && !inactive;
    const int x_row0 = first_tile ? seq_start : (seq_start + lp0 - kTaps);
    const int conv_dim = p.conv_dim();
    const int v_dim = p.kv_ratio() * p.head_v_dim;
    const int qk_row_elems = p.num_k_heads * p.head_k_dim;
    const int qk_blocks = 2 * p.head_k_dim / kCPB;

    Tensor mX = make_tensor(make_gmem_ptr(p.mixed_qkvz),
                            make_layout(make_shape(p.total_seqlen, p.src_row_elems),
                                        make_stride(p.src_row_elems, _1{})));
    Tensor mW = make_tensor(make_gmem_ptr(p.w_tap_major),
                            make_layout(make_shape(Int<kW>{}, conv_dim), make_stride(conv_dim, _1{})));
    Tensor mB = make_tensor(make_gmem_ptr(p.conv_bias),
                            make_layout(make_shape(_1{}, conv_dim), make_stride(conv_dim, _1{})));
    Tensor mS = make_tensor(make_gmem_ptr(static_cast<const T*>(p.conv_state) +
                                          static_cast<size_t>(safe_slot) * p.conv_state_stride_slot),
                            make_layout(make_shape(Int<kTaps>{}, conv_dim),
                                        make_stride(p.conv_state_stride_tap, _1{})));
    auto copy_x = make_block_2d_copy(XE_LOAD_2D<32, kRows, 16>{}, mX);
    auto copy_w = make_block_2d_copy(XE_LOAD_2D<32, kW,    16>{}, mW);
    auto copy_b = make_block_2d_copy(XE_LOAD_2D<32, 1,     16>{}, mB);
    auto copy_s = make_block_2d_copy(XE_LOAD_2D<32, kTaps, 16>{}, mS);
    Tensor cX = domain_offset(make_coord(x_row0, 0), make_identity_tensor(mX.shape()));
    Tensor cW = make_identity_tensor(mW.shape());
    Tensor cB = make_identity_tensor(mB.shape());
    Tensor cS = make_identity_tensor(mS.shape());

    auto load_block = [&](int blk) {
      const conv_chan_roles cr = conv_map_channel(blk * kCPB, k_head, p.reorder_input,
                                                  p.num_k_heads, p.head_k_dim, v_dim);
      return causal_conv1d::detail::load_conv_block(
          lane, copy_x, local_tile(cX, Shape<Int<kRows>, Int<kCPB>>{}, make_coord(_0{}, cr.src_chan / kCPB)),
          copy_w, local_tile(cW, Shape<Int<kW>, Int<kCPB>>{}, make_coord(_0{}, cr.conv_chan / kCPB)),
          copy_b, local_tile(cB, Shape<_1, Int<kCPB>>{}, make_coord(_0{}, cr.conv_chan / kCPB)),
          copy_s, local_tile(cS, Shape<Int<kTaps>, Int<kCPB>>{}, make_coord(_0{}, cr.conv_chan / kCPB)),
          blk < qk_blocks, p.conv_bias != nullptr, use_state);
    };

    /* q and k blocks of this k_head only; v is launch 2's. One sub-group walks
     * them all (sg_per_wg 1), the walk stage 0 spreads over its work-group. */
    float vals[kNumDstV];
    causal_conv1d::detail::for_each_block_round<kConvBlkInFlight>(
        0, qk_blocks, 1, load_block, [&](int blk, auto, auto& frags) {
          const conv_chan_roles cr = conv_map_channel(blk * kCPB, k_head, p.reorder_input,
                                                      p.num_k_heads, p.head_k_dim, v_dim);
          T* out_ptr = (cr.role == 0) ? p.q : p.k;
          Tensor mY = make_tensor(make_gmem_ptr(out_ptr),
                                  make_layout(make_shape(out_height, qk_row_elems),
                                              make_stride(qk_row_elems, _1{})));
          // Through L2, as stage 0 stores q/k (its kYStoreCache note).
          constexpr auto kYStoreCache = XeStoreCachePolicy::kDefault;
          auto copy_y = make_block_2d_copy(XE_STORE_2D<32, 8, 16, kYStoreCache>{}, mY);
          auto thr_y = copy_y.get_slice(lane);
          Tensor cY = domain_offset(make_coord(out_row0, 0), make_identity_tensor(mY.shape()));
          Tensor gY = local_tile(cY, Shape<Int<kTok>, Int<kCPB>>{}, make_coord(_0{}, cr.out_col / kCPB));
          auto tYrY = thr_y.partition_sg_fragment_S(gY);
          using DstTV = decltype(tYrY.tv_layout());
          constexpr ::cute::detail::Conv1dFragmentMap<DstTV, kNumDstV, kTok, kCPL> dmap{};

          causal_conv1d::detail::convolve_block<T, kTok, kW, true>(
              frags, tYrY.tv_layout(), first_tile, use_state, p.conv_bias != nullptr,
              p.act_silu(), vals);

          // Padding rows store zeros, as stage 0's do.
          const bool is_q = (cr.role == 0);
          for_each(make_seq<kTok>{}, [&](auto r) {
            const bool row_ok = !inactive && (lp0 + int(r) < map.seq_len);
            for_each(make_seq<kCPL>{}, [&](auto sl) {
              const T y = row_ok ? static_cast<T>(vals[int(r) * kCPL + int(sl)]) : T(0.0f);
              tYrY(C<dmap.v_of[int(r) * kCPL + int(sl)]>{}) = y;
              const float x = static_cast<float>(y);
              if (is_q) { q_sum[int(r)] += x * x; } else { k_sum[int(r)] += x * x; }
            });
          });
          copy(copy_y, tYrY, thr_y.partition_D(gY));
        });
  }

  /* Real token of virtual row vt; mixed_ba is indexed by it. */
  CUTE_DEVICE int real_token(const int vt) const {
    return resolve_virtual_token(p.query_start_loc, p.batch_size, vt).real_token;
  }

  /* Raw gates of (real token t, v_head), in the mixed_ba layout stage 0's a/b
   * transpose reads. */
  CUTE_DEVICE size_t gate_b_index(const int t, const int v_head) const {
    if (p.reorder_input) return static_cast<size_t>(t) * p.num_v_heads * 2 + v_head;
    const int kv_ratio = p.kv_ratio();
    const int k_head = v_head / kv_ratio;
    return (static_cast<size_t>(t) * p.num_v_heads + static_cast<size_t>(k_head) * kv_ratio) * 2 +
           (v_head - k_head * kv_ratio);
  }
  CUTE_DEVICE float gate_b(const int t, const int v_head) const {
    return static_cast<float>(p.mixed_ba[gate_b_index(t, v_head)]);
  }
  CUTE_DEVICE float gate_a(const int t, const int v_head) const {
    const int a_off = p.reorder_input ? p.num_v_heads : p.kv_ratio();
    return static_cast<float>(p.mixed_ba[gate_b_index(t, v_head) + a_off]);
  }
};

/* Launch 2's V, convolved in the kernel (the model of NoConvVSource).
 *
 * Launch 2's V tile is a C fragment: lane l of sub-group (sg_m, sg_n) holds
 * rows 16 sg_m .. +15 of columns 32 sg_n + l and 32 sg_n + 16 + l, all rows of
 * a column in one lane. So the causal conv along tokens is lane-local: launch
 * 2 loads the chunk's raw mixed_qkvz rows with V's own copy, the Width - 1 rows
 * above the sub-group come as one 16-bit block2D message (same lane map,
 * static_asserted), and the taps run in place on the fp32 fragment, in the
 * order and with the expression of the core's conv1d_dw atom, bias and silu.
 * It does not go through causal_conv1d::detail::convolve_block: on CRI that
 * cost launch 2 5-12% (the window's fragment tuple and its permutation into
 * the C fragment), and launch 2 is the serial chunk chain.
 *
 * Each v channel belongs to one launch-2 work-group, which also commits its
 * conv state; the work-group with v_head % kv_ratio == 0 and dv == 0 commits
 * its k_head's q/k state (launch 1, the other reader, has finished).
 *
 * RoundV rounds V to T as stage 0 stores it: bit-identical to the separate
 * kernel. Otherwise V stays fp32, one rounding fewer, within tolerance. */
template <typename T, int Width, bool RoundV>
struct ConvVSource {
  static constexpr bool kEnabled = true;
  static constexpr int kTaps = Width - 1;
  static constexpr int kCols = 2;  // columns per lane in a 16 x 32 C block

  ConvQkvParams<T> p;

  /* A lane's two channels: weights, bias, and their conv indices. */
  struct Lane {
    float w[Width][kCols];
    float bias[kCols];
    int chan[kCols];
  };

  /* v_head's first v channel, in mixed_qkvz columns and conv channels. */
  CUTE_DEVICE conv_chan_roles first_v(const int v_head) const {
    const int kv_ratio = p.kv_ratio();
    const int lc = 2 * p.head_k_dim + (v_head % kv_ratio) * p.head_v_dim;
    return conv_map_channel(lc, v_head / kv_ratio, p.reorder_input, p.num_k_heads,
                            p.head_k_dim, kv_ratio * p.head_v_dim);
  }

  CUTE_DEVICE Lane setup(const int v_head, const int dv, const int sg_n,
                         const int lane) const {
    const conv_chan_roles cr = first_v(v_head);
    const int conv_dim = p.conv_dim();
    Lane L;
    CUTE_UNROLL
    for (int s = 0; s < kCols; ++s) {
      const int col = chunk_size * dv + 32 * sg_n + sub_group_size * s + lane;
      L.chan[s] = cr.conv_chan + col;
      CUTE_UNROLL
      for (int j = 0; j < Width; ++j) {
        L.w[j][s] = static_cast<float>(p.w_tap_major[static_cast<size_t>(j) * conv_dim + L.chan[s]]);
      }
      L.bias[s] = p.conv_bias != nullptr ? static_cast<float>(p.conv_bias[L.chan[s]]) : 0.0f;
    }
    return L;
  }

  /* mixed_qkvz at real token `tok`, v_head's first v column: V's load base. */
  CUTE_DEVICE const T* x_row(const int tok, const int v_head) const {
    return p.mixed_qkvz + static_cast<int64_t>(tok) * p.src_row_elems + first_v(v_head).src_chan;
  }

  /* Value index of (halo row t, column 16 s + lane) in a 16-bit, 32-wide
   * block2D fragment, checked against the lane map the C fragment uses: lane l
   * holds columns l and l + 16 of every row. */
  template <class TVLayout, int NumValues>
  struct HaloMap {
    int v_of[kTaps][kCols];
    bool ok;
    CUTE_HOST_DEVICE constexpr HaloMap() : v_of{}, ok(true) {
      using namespace cute;
      auto tv = group<1, decltype(rank(TVLayout{}))::value>(TVLayout{});
      int seen = 0;
      for (int v = 0; v < NumValues; ++v) {
        auto c0 = tv(0, C<0>{} + v);
        auto c1 = tv(1, C<0>{} + v);
        const int r = int(get<0>(c0)), col = int(get<1>(c0));
        if (int(get<0>(c1)) != r || int(get<1>(c1)) != col + 1 || (col != 0 && col != 16) ||
            r < 0 || r >= kTaps) {
          ok = false;
          continue;
        }
        v_of[r][col / 16] = v;
        ++seen;
      }
      if (seen != kTaps * kCols) ok = false;
    }
  };

  /* The kTaps input rows above the sub-group's first row (local position lp0):
   * one block2D message from mixed_qkvz, kept raw until apply() so its latency
   * overlaps the chunk's barrier. Only a sequence's first chunk's top
   * sub-group reaches before the sequence; it reads the state pool per lane
   * instead, under one uniform branch. lp0 is a multiple of sub_group_size and
   * kTaps < sub_group_size, so that sub-group has lp0 == 0 and every halo row
   * is a state tap. */
  CUTE_DEVICE auto halo(Lane const& L, const int batch, const int seq_start, const int seq_len,
                        const int lp0, const int v_head, const int dv, const int sg_n,
                        const int lane) const {
    using namespace cute;
    Tensor mX = make_tensor(
        make_gmem_ptr(p.mixed_qkvz + static_cast<int64_t>(seq_start) * p.src_row_elems +
                      first_v(v_head).src_chan),
        make_layout(make_shape(seq_len, p.head_v_dim), make_stride(p.src_row_elems, _1{})));
    auto cp = make_block_2d_copy(XE_LOAD_2D<16, kTaps, 32>{}, mX);
    auto thr = cp.get_slice(lane);
    static_assert(kTaps < sub_group_size, "only lp0 == 0 reaches before the sequence");
    const bool from_state = lp0 == 0;
    Tensor cX = domain_offset(make_coord(from_state ? 0 : lp0 - kTaps, 0),
                              make_identity_tensor(mX.shape()));
    Tensor gX = local_tile(cX, Shape<Int<kTaps>, Int<32>>{},
                           make_coord(_0{}, (chunk_size * dv + 32 * sg_n) / 32));
    using Frag = decltype(thr.partition_sg_fragment_D(gX));
    struct Halo {
      Frag raw;
      float state[kTaps][kCols];
      bool from_state;
    } h{thr.partition_sg_fragment_D(gX), {}, from_state};
    if (!from_state) {
      copy(cp, thr.partition_S(gX), h.raw);  // rows past the sequence load as 0
    } else {
      const int slot = p.cache_indices[batch];
      const bool use_state =
          (p.has_initial_state == nullptr || p.has_initial_state[batch]) && slot != p.pad_slot_id;
      // State tap t holds local position t - kTaps, halo row t here.
      CUTE_UNROLL
      for (int t = 0; t < kTaps; ++t) {
        CUTE_UNROLL
        for (int s = 0; s < kCols; ++s) {
          h.state[t][s] = use_state
              ? static_cast<float>(p.conv_state[static_cast<int64_t>(slot) * p.conv_state_stride_slot +
                                                static_cast<int64_t>(t) * p.conv_state_stride_tap +
                                                L.chan[s]])
              : 0.0f;
        }
      }
    }
    return h;
  }

  /* x holds the raw input of the sub-group's 16 rows as V would (fp32 C
   * fragment, value sn * 16 + sm = row sm, column sn); overwrite it with V.
   * Rows at or past real_rows (chunk-local) are padding and become 0, as stage
   * 0 stores them. */
  template <class Halo, class Frag>
  CUTE_DEVICE void apply(Lane const& L, Halo const& hs, Frag& x,
                         const int m_sg_start, const int real_rows) const {
    using namespace cute;
    constexpr int kRows = sub_group_size;  // SG_M
    using RawFrag = decltype(hs.raw);
    constexpr HaloMap<decltype(hs.raw.tv_layout()), cosize_v<typename RawFrag::layout_type>> hmap{};
    static_assert(hmap.ok, "the halo fragment must give lane l columns l and l + 16, as V's does");
    float h[kTaps][kCols];
    if (hs.from_state) {
      CUTE_UNROLL
      for (int t = 0; t < kTaps; ++t) {
        CUTE_UNROLL
        for (int s = 0; s < kCols; ++s) h[t][s] = hs.state[t][s];
      }
    } else {
      for_each(make_seq<kTaps>{}, [&](auto t) {
        for_each(make_seq<kCols>{}, [&](auto s) {
          h[int(t)][int(s)] = static_cast<float>(hs.raw(C<hmap.v_of[int(t)][int(s)]>{}));
        });
      });
    }
    /* One uniform branch around each whole walk, never a test per value: per
     * value IGC lowers either test to a jmpi ladder (32 per chunk each). */
    auto walk = [&](auto silu) {
      CUTE_UNROLL
      for (int s = 0; s < kCols; ++s) {
        /* Descending, in place: row sm reads rows sm - kTaps .. sm, all still raw. */
        CUTE_UNROLL
        for (int sm = kRows - 1; sm >= 0; --sm) {
          auto in = [&](int r) {  // input row r of this sub-group, r in [-kTaps, kRows)
            return r < 0 ? h[r + kTaps][s] : static_cast<float>(x(s * kRows + r));
          };
          float acc = in(sm - kTaps) * L.w[0][s];
          CUTE_UNROLL
          for (int i = 1; i < Width; ++i) {
            acc += in(sm - kTaps + i) * L.w[i][s];
          }
          float y = acc + L.bias[s];
          if constexpr (decltype(silu)::value) y = causal_conv1d::detail::silu(y);
          /* RoundV: round to T as stage 0 stores V, so V is bit-identical to
           * it. Otherwise V stays fp32: one rounding fewer, within tolerance. */
          if constexpr (RoundV) {
            x(s * kRows + sm) = static_cast<float>(static_cast<T>(y));
          } else {
            x(s * kRows + sm) = y;
          }
        }
      }
    };
    if (p.act_silu()) {
      walk(cute::true_type{});
    } else {
      walk(cute::false_type{});
    }
    // Padding rows, in a partial chunk only.
    if (m_sg_start + kRows > real_rows) {
      CUTE_UNROLL
      for (int s = 0; s < kCols; ++s) {
        CUTE_UNROLL
        for (int sm = 0; sm < kRows; ++sm) {
          if (m_sg_start + sm >= real_rows) x(s * kRows + sm) = 0.0f;
        }
      }
    }
  }

  /* Rolls one channel's conv state past the sequence (the core's rule). */
  CUTE_DEVICE void commit_channel(const int slot, const bool has_init, const int seq_start,
                                  const int seq_len, const int src, const int chan) const {
    causal_conv1d::detail::commit_channel_state<kTaps>(
        p.conv_state + static_cast<int64_t>(slot) * p.conv_state_stride_slot + chan,
        p.conv_state_stride_tap, p.mixed_qkvz + src, p.src_row_elems, seq_start, seq_len,
        has_init);
  }

  CUTE_DEVICE void commit(const int local_id, const int lanes, const int batch,
                          const int seq_start, const int seq_len, const int v_head,
                          const int dv) const {
    if (seq_len <= 0) return;
    const int slot = p.cache_indices[batch];
    if (slot == p.pad_slot_id) return;
    const bool has_init = p.has_initial_state == nullptr || p.has_initial_state[batch];
    const conv_chan_roles cr = first_v(v_head);
    for (int c = local_id; c < chunk_size; c += lanes) {
      const int col = chunk_size * dv + c;
      commit_channel(slot, has_init, seq_start, seq_len, cr.src_chan + col, cr.conv_chan + col);
    }
    const int kv_ratio = p.kv_ratio();
    if (v_head % kv_ratio == 0 && dv == 0) {
      const int k_head = v_head / kv_ratio;
      for (int lc = local_id; lc < 2 * p.head_k_dim; lc += lanes) {
        const conv_chan_roles q = conv_map_channel(lc, k_head, p.reorder_input, p.num_k_heads,
                                                   p.head_k_dim, kv_ratio * p.head_v_dim);
        commit_channel(slot, has_init, seq_start, seq_len, q.src_chan, q.conv_chan);
      }
    }
  }
};

/* ---------------------------------------------------------------------------
 * Stage 0c (tiled): write conv_state directly from mixed_qkvz.
 *
 * A work-group holding an early token of a sequence may still be reading old
 * state columns that the work-group holding the last token wants to overwrite,
 * and there is no ordering between work-groups, so the conv kernel cannot roll
 * the pool itself. This separate kernel publishes it without a staging buffer.
 *
 * The rule: ONE work-item owns one (sequence, channel) and loops all taps. New
 * tap j wants the input at local_pos p = seq_len - taps + j; when p < 0 (decode
 * with width > 2) that value lives in OLD state tap p + taps == seq_len + j,
 * i.e. strictly above tap j. So reading every old tap this item needs before
 * writing any is sufficient, and no other item touches this channel. A
 * per-(batch, tap, channel) grid would not have that property.
 *
 * Grid is (batch, k_head, channel group) so the channel role mapping is the
 * same forward map the conv kernel uses; no inverse is needed. The roll itself
 * is causal_conv1d::detail::commit_channel_state.
 * ------------------------------------------------------------------------- */
template <typename T, int Width>
CUTE_DEVICE void conv_commit_state_direct_kernel(
    sycl::nd_item<3> const& item, T* conv_state,
    const int conv_state_stride_slot, const int conv_state_stride_tap,
    const int conv_state_stride_chan, const T* mixed_qkvz,
    const int* query_start_loc, const int* cache_indices,
    const bool* has_initial_state, const int pad_slot_id,
    const bool reorder_input, const int num_k_heads,
    const int head_k_dim, const int num_v_heads, const int head_v_dim,
    const int src_row_elems) {
  const int batch_id = static_cast<int>(item.get_global_id(0));
  const int k_head = static_cast<int>(item.get_global_id(1));
  const int lc = static_cast<int>(item.get_global_id(2));

  const int kv_ratio = num_v_heads / num_k_heads;
  const int v_dim = kv_ratio * head_v_dim;
  const int group_chans = 2 * head_k_dim + v_dim;
  if (lc >= group_chans) return;

  const int seq_start = query_start_loc[batch_id];
  const int seq_len = query_start_loc[batch_id + 1] - seq_start;
  if (seq_len == 0) return;  // nothing to roll forward
  const int slot = cache_indices[batch_id];
  if (slot == pad_slot_id) return;
  const bool has_init =
      (has_initial_state == nullptr) || has_initial_state[batch_id];

  const conv_chan_roles cr =
      conv_map_channel(lc, k_head, reorder_input, num_k_heads, head_k_dim, v_dim);

  T* st = conv_state + static_cast<size_t>(slot) * conv_state_stride_slot +
          static_cast<size_t>(cr.conv_chan) * conv_state_stride_chan;

  causal_conv1d::detail::commit_channel_state<Width - 1>(
      st, conv_state_stride_tap, mixed_qkvz + cr.src_chan, src_row_elems,
      seq_start, seq_len, has_init);
}

/* ---------------------------------------------------------------------------
 * Named kernel classes
 * ------------------------------------------------------------------------- */
template <typename T>
class ChunkConvWeightTransposeKernel;
template <typename T, int Width, bool FuseNorm, bool YBlocked>
class ChunkConvQKVTiledKernel;
template <typename T, int Width>
class ChunkConvCommitStateDirectKernel;

/* ---------------------------------------------------------------------------
 * Launch entries
 * ------------------------------------------------------------------------- */
template <typename T, typename Props>
void launch_stage_weight_transpose(
    sycl::queue& queue, Props const& props, GDNConvArguments const& args) {
  const int conv_dim = conv_channel_count(args);
  constexpr int kChanPerGroup = 64;
  const int chan_groups = (conv_dim + kChanPerGroup - 1) / kChanPerGroup;

  sycl::range<2> local(1, kChanPerGroup);
  sycl::range<2> global(args.conv_width, chan_groups);

  /* Only submitted when the caller did not supply conv_weight_tap_major. Tiny
   * (49 KB at the production shape): a production caller reorders once at model
   * load and never reaches this. */
  causal_conv1d::ConvWeightPrepArguments<T, T> a;
  a.dim = conv_dim;
  a.width = args.conv_width;
  a.weight = static_cast<const T*>(args.conv_weight);
  a.weight_tap_major = static_cast<T*>(args.conv_weight_tap_major_tmp);

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<ChunkConvWeightTransposeKernel<T>>(
        sycl::nd_range<2>{global * local, local}, props,
        [=](sycl::nd_item<2> item) {
          causal_conv1d::detail::causal_conv1d_prep_weights_kernel<T, T>(item, a);
        });
  });
}

template <typename T, int Width, bool FuseNorm, bool YBlocked>
void launch_stage_conv_tiled(sycl::queue& queue, GDNConvArguments const& args) {
  const int kv_ratio = args.num_v_heads / args.num_k_heads;
  const int group_chans = 2 * args.head_k_dim + kv_ratio * args.head_v_dim;
  const int blocks = group_chans / kConvChanPerBlock;
  /* The fused norm keeps conv_sg_per_wg()'s count (conv_fused_norm_ok). The
   * plain path spreads the blocks evenly instead: 12 blocks (KDA,
   * 3 x 128 channels per head) on 8 sub-groups leave half of them one block
   * and half two, so the work-group runs as long as 6 sub-groups would. 6 x 2
   * fits more work-groups per Xe core and is faster at H>=32. */
  const int per_sg = (blocks + kConvMaxSgPerWg - 1) / kConvMaxSgPerWg;
  const int sg_per_wg = FuseNorm ? (blocks < kConvMaxSgPerWg ? blocks : kConvMaxSgPerWg)
                                 : (blocks + per_sg - 1) / per_sg;
  const int lanes = sg_per_wg * sub_group_size;
  // Without a host copy, sum(ceil(len/64)) <= ceil(total/64) + batch - 1.
  // resolve_virtual_token discards the grid overhang, including empty entries.
  const int virtual_extent = args.packed_outputs && args.total_virtual_seqlen == 0
      ? ((args.total_seqlen + kChunkSize - 1) / kChunkSize + args.batch_size - 1) * kChunkSize
      : args.total_virtual_seqlen;
  const int tiles = virtual_extent / conv_pos_per_tile<FuseNorm>;

  sycl::range<2> local(1, lanes);
  sycl::range<2> global(args.num_k_heads, tiles);

  auto* q = static_cast<T*>(args.q);
  auto* k = static_cast<T*>(args.k);
  auto* v = static_cast<T*>(args.v);
  auto* mixed_qkvz = static_cast<const T*>(args.mixed_qkvz);
  auto* w_tap = static_cast<const T*>(args.conv_weight_tap_major != nullptr
                                          ? args.conv_weight_tap_major
                                          : args.conv_weight_tap_major_tmp);
  auto* conv_bias = static_cast<const T*>(args.conv_bias);
  auto* conv_state = static_cast<const T*>(args.conv_state);
  auto* mixed_ba = static_cast<const T*>(args.mixed_ba);
  const int src_row_elems = conv_src_row_elems(args);
  /* 1.0f, not a skipped multiply, when q is left unscaled: x * 1.0f is exact. */
  const float q_scale = args.fuse_l2norm_scale_q
      ? 1.0f / sycl::sqrt(static_cast<float>(args.head_k_dim)) : 1.0f;
  const auto a = args;

  /* (sg_per_wg, kConvPosPerTile, 2) fp32 partials -- 512 B at the production
   * shape. One float when the norm is off, because a zero-length local_accessor
   * is not worth relying on and the kernel never touches it. */
  /* Sized for kConvMaxSgPerWg regardless of sg_per_wg: the norm reads the
   * table as one 8-float run per lane, and entries past sg_per_wg are loaded
   * but never summed. */
  const size_t slm_floats =
      FuseNorm ? static_cast<size_t>(kConvMaxSgPerWg) * conv_pos_per_tile<FuseNorm> * 2 : 1;
  const auto props =
      make_conv_kernel_props<FuseNorm ? kConvNormGrfSize : kConvGrfSize>();

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> norm_slm(sycl::range<1>(slm_floats), cgh);
    cgh.parallel_for<ChunkConvQKVTiledKernel<T, Width, FuseNorm, YBlocked>>(
        sycl::nd_range<2>{global * local, local}, props,
        [=](sycl::nd_item<2> item) {
          conv_qkv_tiled_kernel<T, Width, FuseNorm, YBlocked>(
              item, norm_slm, q, k, v, mixed_qkvz, w_tap, conv_bias, conv_state,
              a.conv_state_stride_slot, a.conv_state_stride_tap,
              a.query_start_loc, a.cache_indices, a.has_initial_state,
              a.activation, a.pad_slot_id, a.reorder_input, a.batch_size,
              a.total_seqlen, a.total_virtual_seqlen, a.num_k_heads,
              a.head_k_dim, a.num_v_heads, a.head_v_dim, sg_per_wg,
              src_row_elems, a.packed_outputs, q_scale, a.b, a.a, mixed_ba);
        });
  });
}

template <typename T, int Width, typename Props>
void launch_stage_commit_state_direct(
    sycl::queue& queue, Props const& props, GDNConvArguments const& args) {
  const int kv_ratio = args.num_v_heads / args.num_k_heads;
  const int group_chans = 2 * args.head_k_dim + kv_ratio * args.head_v_dim;
  constexpr int kChanPerGroup = 64;
  const int chan_groups = (group_chans + kChanPerGroup - 1) / kChanPerGroup;

  sycl::range<3> local(1, 1, kChanPerGroup);
  sycl::range<3> global(args.batch_size, args.num_k_heads, chan_groups);

  auto* conv_state = static_cast<T*>(args.conv_state);
  auto* mixed_qkvz = static_cast<const T*>(args.mixed_qkvz);
  const int src_row_elems = conv_src_row_elems(args);
  const auto a = args;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<ChunkConvCommitStateDirectKernel<T, Width>>(
        sycl::nd_range<3>{global * local, local}, props,
        [=](sycl::nd_item<3> item) {
          conv_commit_state_direct_kernel<T, Width>(
              item, conv_state, a.conv_state_stride_slot,
              a.conv_state_stride_tap, a.conv_state_stride_chan, mixed_qkvz,
              a.query_start_loc, a.cache_indices, a.has_initial_state,
              a.pad_slot_id, a.reorder_input, a.num_k_heads,
              a.head_k_dim, a.num_v_heads, a.head_v_dim, src_row_elems);
        });
  });
}

/* ---------------------------------------------------------------------------
 * Validation
 *
 * Every condition here is a real capability limit of the block2D path, not a
 * preference, and there is no other path to fall back to: a shape that fails is
 * rejected. The two predicates are shared with the decode step
 * (causal_conv1d_update_launch) so the two phases accept the same layouts.
 * ------------------------------------------------------------------------- */

/* A 32-channel block must not straddle a q/k/v role boundary, which is what
 * makes one role lookup per block correct. block2D also needs the state pool's
 * channel axis stride-1, 16 B-aligned row pitches and 64 B-aligned surface
 * bases; the qkvz, q/k, v and weight pitches follow from the 32-channel
 * divisibility, the caller-supplied state strides do not. */
template <typename T>
inline bool conv_block2d_layout_ok(int head_k_dim, int v_dim, int stride_chan,
                                   int stride_tap, int stride_slot) {
  constexpr int kElemsPer16B = 16 / static_cast<int>(sizeof(T));
  constexpr int kElemsPer64B = 4 * kElemsPer16B;
  return head_k_dim % kConvChanPerBlock == 0 && v_dim % kConvChanPerBlock == 0 &&
         stride_chan == 1 && stride_tap % kElemsPer16B == 0 &&
         stride_slot % kElemsPer64B == 0;
}

/// Sub-groups one k_head's work-group runs: its 32-channel blocks, capped.
inline int conv_sg_per_wg(int head_k_dim, int v_dim) {
  const int blocks = (2 * head_k_dim + v_dim) / kConvChanPerBlock;
  return blocks < kConvMaxSgPerWg ? blocks : kConvMaxSgPerWg;
}

/* The fused norm holds every q/k block a sub-group owns in registers until the
 * reduction lands, and the kernel's walk over them is bounded by the
 * compile-time kConvMaxQkBlkPerSg. So this is not a preference: a shape needing
 * more would silently never convolve its last q/k block. */
inline bool conv_fused_norm_ok(int head_k_dim, int v_dim) {
  const int sg_per_wg = conv_sg_per_wg(head_k_dim, v_dim);
  if (sg_per_wg <= 0) return false;
  const int qk_blocks = 2 * head_k_dim / kConvChanPerBlock;
  return (qk_blocks + sg_per_wg - 1) / sg_per_wg <= kConvMaxQkBlkPerSg;
}

/* Prefill-specific checks on top of the shared ones. Assumes the launcher has
 * already validated positivity and num_v_heads % num_k_heads. */
template <typename T>
inline cutlass::Status conv_tiled_validate(GDNConvArguments const& args) {
  // Reserved: a permuted source token order breaks the contiguous row load.
  if (args.token_indx != nullptr) return cutlass::Status::kErrorInvalidProblem;

  // Tap-major weights must exist, either supplied or transposable in-workspace.
  if (args.conv_weight_tap_major == nullptr &&
      args.conv_weight_tap_major_tmp == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  const int v_dim = (args.num_v_heads / args.num_k_heads) * args.head_v_dim;

  /* A z-less row is only described for the pre-split order: the per-k-head
   * order's group stride is the qkvz width, and z would be read past the row. */
  if (args.mixed_qkvz_row_elems != 0) {
    constexpr int kElemsPer16B = 16 / static_cast<int>(sizeof(T));
    if (!args.reorder_input || args.z != nullptr ||
        args.mixed_qkvz_row_elems < conv_channel_count(args) ||
        args.mixed_qkvz_row_elems % kElemsPer16B != 0) {
      return cutlass::Status::kErrorInvalidProblem;
    }
  }

  if (!conv_block2d_layout_ok<T>(args.head_k_dim, v_dim, args.conv_state_stride_chan,
                                 args.conv_state_stride_tap,
                                 args.conv_state_stride_slot)) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  /* Tiles must not straddle sequences, and the grid must cover exactly. The
   * kChunkSize padding makes the first always hold; it is checked as an
   * invariant, not relied on silently. */
  if (args.total_virtual_seqlen < 0 ||
      args.total_virtual_seqlen % (args.fuse_l2norm ? 2 * kConvPosPerTile : kConvPosPerTile) != 0 ||
      kConvPosPerTile < args.conv_width - 1) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  if (args.fuse_l2norm &&
      (args.conv_width == 8 || !conv_fused_norm_ok(args.head_k_dim, v_dim))) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  /* Chunk-blocked q/k/v index by real token, so they need packed outputs. The
   * single-store fast path views each tensor as one [rows * heads, head_dim]
   * block2D surface, whose height must fit 24 bits. */
  if (args.chunk_blocked_outputs) {
    const int64_t rows = (static_cast<int64_t>(args.total_seqlen) + 15) / 16 * 16;
    const int max_heads = args.num_v_heads > args.num_k_heads ? args.num_v_heads : args.num_k_heads;
    if (!args.packed_outputs || rows * max_heads > (int64_t(1) << 24)) {
      return cutlass::Status::kErrorInvalidProblem;
    }
  }
  return cutlass::Status::kSuccess;
}

/* Width dispatch, once per FuseNorm. The norm is a template parameter, not a
 * runtime bool, so the FuseNorm == false kernel carries no held-value registers;
 * the cost is 13 instantiations instead of 7 (width 8 has no fused-norm one). */
template <typename T, bool FuseNorm, bool YBlocked>
void launch_stage_conv_tiled_by_width(sycl::queue& queue, GDNConvArguments const& args) {
  switch (args.conv_width) {
    case 2: launch_stage_conv_tiled<T, 2, FuseNorm, YBlocked>(queue, args); break;
    case 3: launch_stage_conv_tiled<T, 3, FuseNorm, YBlocked>(queue, args); break;
    case 4: launch_stage_conv_tiled<T, 4, FuseNorm, YBlocked>(queue, args); break;
    case 5: launch_stage_conv_tiled<T, 5, FuseNorm, YBlocked>(queue, args); break;
    case 6: launch_stage_conv_tiled<T, 6, FuseNorm, YBlocked>(queue, args); break;
    case 7: launch_stage_conv_tiled<T, 7, FuseNorm, YBlocked>(queue, args); break;
    case 8:
      /* conv_tiled_validate rejects the fused norm at width 8, so that instance is not
       * built. Reaching here with it would leave q/k/v unwritten for the chunk kernels. */
      if constexpr (FuseNorm) {
        throw std::logic_error("GDN conv: width 8 with the fused L2 norm has no kernel");
      } else {
        launch_stage_conv_tiled<T, 8, FuseNorm, YBlocked>(queue, args);
      }
      break;
    default: break;  // unreachable: validated in chunk_causal_conv1d_launch()
  }
}

/* Stage 0, width-dispatched: optional weight transpose, conv (+ a/b reorder),
 * optional z reorder, direct state commit -- two to four submits. */
template <typename T>
void conv_kernel_launcher_tiled(sycl::queue& queue, GDNConvArguments const& args) {
  auto props = make_conv_kernel_props();

  if (args.conv_weight_tap_major == nullptr) {
    launch_stage_weight_transpose<T>(queue, props, args);
  }

  /* Chunk-blocked output is its own kernel instance, so the token-major
   * kernel carries none of the blocked addressing. */
  if (args.chunk_blocked_outputs) {
    if (args.fuse_l2norm) {
      launch_stage_conv_tiled_by_width<T, true, true>(queue, args);
    } else {
      launch_stage_conv_tiled_by_width<T, false, true>(queue, args);
    }
  } else if (args.fuse_l2norm) {
    launch_stage_conv_tiled_by_width<T, true, false>(queue, args);
  } else {
    launch_stage_conv_tiled_by_width<T, false, false>(queue, args);
  }

  // The a/b gate transpose runs inside the conv kernel.
  if (args.z != nullptr) {
    launch_stage_reorder_z<T>(queue, props, args);
  }
  switch (args.conv_width) {
    case 2: launch_stage_commit_state_direct<T, 2>(queue, props, args); break;
    case 3: launch_stage_commit_state_direct<T, 3>(queue, props, args); break;
    case 4: launch_stage_commit_state_direct<T, 4>(queue, props, args); break;
    case 5: launch_stage_commit_state_direct<T, 5>(queue, props, args); break;
    case 6: launch_stage_commit_state_direct<T, 6>(queue, props, args); break;
    case 7: launch_stage_commit_state_direct<T, 7>(queue, props, args); break;
    case 8: launch_stage_commit_state_direct<T, 8>(queue, props, args); break;
    default: break;  // rejected by chunk_causal_conv1d_launch()
  }
}

}  // namespace gdn::detail

/*
  Header-only launcher for the GDN conv1d front-end, plus the combined
         "conv + chunkwise GDN" entry point.

  Two functions:

    chunk_causal_conv1d_launch<T>()   -- stage 0 on its own (validate, cast,
                                         submit). Use it when the caller drives
                                         the pipeline stage by stage.
    chunk_gdn_with_conv_launch<T,S>() -- stage 0 followed by the existing two
                                         chunkwise launches on the same in-order
                                         queue: mixed projection in,
                                         core_attn_out + ssm_state out.

  Same convention as xe35_chunk_gated_delta_rule_kernels.hpp: inline function
  templates instantiated at the call site, so this header pulls in device code.
  Host-only consumers should include the lightweight
  xe35_chunk_causal_conv1d.hpp instead.

  Supported instantiation in current builds:
    <bfloat16_t, float>  -- bf16 activations, fp32 SSM state.
*/

namespace gdn {

template <typename T>
inline cutlass::Status chunk_causal_conv1d_launch(
    sycl::queue& queue,
    GDNConvArguments const& args) {

  // A negative padded extent is invalid even for an empty packed problem, so it
  // must not reach the empty fast path below.
  if (args.packed_outputs && args.total_virtual_seqlen < 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Empty problem: a valid no-op, matching chunk_gated_delta_rule_launch. A
  // batch with no tokens at all is something varlen callers legitimately hit.
  if (args.batch_size <= 0 || (args.packed_outputs ? args.total_seqlen == 0 : args.total_virtual_seqlen <= 0)) {
    return cutlass::Status::kSuccess;
  }
  // Non-positive shapes first, so the modulo and the group-size division below
  // cannot divide by zero.
  if (args.num_k_heads <= 0 || args.num_v_heads <= 0 ||
      args.head_k_dim <= 0 || args.head_v_dim <= 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.num_v_heads % args.num_k_heads != 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // The taps are unrolled against a compile-time width, so only [2, kMaxConvWidth]
  // is instantiated. Width 1 is not a conv and would make
  // `taps == 0` collapse the state buffer and the commit grid.
  if (args.conv_width < 2 || args.conv_width > kMaxConvWidth) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // total_seqlen must fit inside the padded extent, or the conv would read
  // mixed_qkvz rows that the caller never described.
  if (args.total_seqlen <= 0 || ((!args.packed_outputs || args.total_virtual_seqlen != 0) &&
       args.total_seqlen > args.total_virtual_seqlen)) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  /* The block2D layout, the reserved token_indx, the tap-major weights and the
   * fused-norm register bound. There is one implementation, so a shape it cannot
   * run is rejected here rather than routed anywhere else. */
  if (auto s = detail::conv_tiled_validate<T>(args); s != cutlass::Status::kSuccess) {
    return s;
  }

  // NOTE: device pointers are NOT null-checked, matching
  // chunk_gated_delta_rule_launch. The nullable ones (conv_bias,
  // has_initial_state, z) are documented per field on GDNConvArguments; a null
  // required pointer faults in the kernel.
  detail::conv_kernel_launcher_tiled<T>(queue, args);

  return cutlass::Status::kSuccess;
}

namespace detail {
/* kChunkKernels runs as the separate kernel where it cannot run, would lose or
 * would spill. Every case the separate path supports is a fallback here, never
 * an error, so whether a call succeeds does not depend on the problem size.
 * It reads no buffer pointer but the int32 starts, so get_conv_launch_plan()
 * can size the buffers before they exist. */
template <typename T>
inline bool chunk_kernels_fall_back(sycl::queue& queue, GDNConvArguments const& conv_args,
                                    GDNArguments const& gdn_args) {
  // Features the in-kernel conv does not implement.
  if (conv_args.fuse_l2norm || conv_args.chunk_blocked_outputs ||
      conv_args.conv_width > kMaxChunkKernelConvWidth) {
    return true;
  }
  // The conv addresses sequences through the int32 starts only.
  if (gdn_args.query_start_loc_i64 != nullptr ||
      conv_args.query_start_loc != gdn_args.query_start_loc) {
    return true;
  }
  /* Launch 2's V and halo loads put a sequence's row offset into the block2D
   * base, which must be 64 B aligned; stage 0 keeps it in the y coordinate. */
  constexpr int kElemsPer64B = 64 / static_cast<int>(sizeof(T));
  if (conv_src_row_elems(conv_args) % kElemsPer64B != 0) return true;
  if (gdn_args.head_k_dim > 2 * kChunkSize) return true;
  /* Launch 1 holds kWgsPerXeCore work-groups per Xe-core, one (chunk, k_head)
   * item per group. On CRI, the in-kernel conv loses when the items
   * fill fewer than half the groups and breaks even or wins above that. */
  const int items = gdn_args.total_virtual_seqlen / kChunkSize * gdn_args.num_k_heads;
  const int groups =
      xe_core_count_of(queue.get_device()) * kWgsPerXeCore * compute_A_o2_groups_per_wg<T>();
  return 2 * items < groups;
}

/* ConvPlacement::kChunkKernels: [weight transpose] -> [z reorder] -> launch 1
 * with the q/k conv as its prologue -> launch 2 with the v conv and the
 * conv-state commit. The commit has to follow launch 1, whose first chunk of
 * each sequence reads the old q/k state; launch 2 reads its own v channels'
 * old state on its first chunk and rolls them after its last. */
template <typename T, typename StateT>
inline cutlass::Status chunk_gdn_with_conv_in_chunk_kernels(
    sycl::queue& queue,
    GDNConvArguments const& conv_args,
    GDNArguments const& gdn_args) {
  // q/k are stored token-major for launch 2: no FlashKDA chunk-blocked layout.
  if (conv_args.fuse_l2norm || conv_args.chunk_blocked_outputs || conv_args.conv_width < 2 ||
      conv_args.conv_width > kMaxChunkKernelConvWidth) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Instantiated for at most two dk tiles, and launch 2's block2D bases need a
   * 64 B row pitch; chunk_kernels_fall_back routes both elsewhere first. */
  constexpr int kElemsPer64B = 64 / static_cast<int>(sizeof(T));
  if (gdn_args.head_k_dim > 2 * kChunkSize ||
      conv_src_row_elems(conv_args) % kElemsPer64B != 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (gdn_args.batch_size <= 0 || gdn_args.total_virtual_seqlen <= 0) {
    return cutlass::Status::kSuccess;
  }
  // The conv addresses sequences through the int32 starts only.
  if (gdn_args.query_start_loc_i64 != nullptr ||
      conv_args.query_start_loc != gdn_args.query_start_loc) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (auto s = conv_tiled_validate<T>(conv_args); s != cutlass::Status::kSuccess) {
    return s;
  }

  /* Raw b is never materialized, so launch 2 needs the post-sigmoid beta; b's
   * own buffer (conv_args.b, which gdn_args.b aliases) is head-major
   * [Hv, total_virtual_seqlen] and can hold it. A packed b holds only
   * total_seqlen columns, so packed inputs keep their required beta_workspace:
   * left null, the submitter rejects it as on the separate path. */
  GDNArguments g = gdn_args;
  /* Launch 2 convolves v in its unsplit walk only, so a forced split is
   * ignored here, not validated: the plan told the caller it needs no
   * cp_state_workspace. */
  g.cp_segments = 1;
  if (g.beta_workspace == nullptr && !g.packed_inputs) {
    g.beta_workspace = conv_args.b;
  }
  // With no b buffer and no beta_workspace, launch 2 would have no beta.
  if (g.beta_workspace == nullptr && !g.packed_inputs) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  auto props = make_conv_kernel_props();
  if (conv_args.conv_weight_tap_major == nullptr) {
    launch_stage_weight_transpose<T>(queue, props, conv_args);
  }
  if (conv_args.z != nullptr) {
    launch_stage_reorder_z<T>(queue, props, conv_args);
  }

  const ConvQkvParams<T> p = make_conv_qkv_params<T>(conv_args);
  auto submit = [&](auto width) {
    constexpr int W = decltype(width)::value;
    return conv_args.round_v
        ? chunk_gated_delta_rule_submit<T, StateT>(queue, g, ConvQkPrologue<T, W>{p},
                                                   ConvVSource<T, W, true>{p})
        : chunk_gated_delta_rule_submit<T, StateT>(queue, g, ConvQkPrologue<T, W>{p},
                                                   ConvVSource<T, W, false>{p});
  };
  switch (conv_args.conv_width) {
    case 2: return submit(cute::Int<2>{});
    case 3: return submit(cute::Int<3>{});
    case 4: return submit(cute::Int<4>{});
    default: return cutlass::Status::kErrorInvalidProblem;
  }
}
}  // namespace detail

/* What chunk_gdn_with_conv_launch() runs for these arguments, and which caller
 * buffers that path touches. It reads the shapes, the placement, the int32
 * starts, the workspace pointers and the device, not the other buffers, so a
 * caller can size and allocate only what the path uses. Where the conv runs in
 * the chunk kernels it writes no v and no raw a/b. Those kernels still keep the
 * gate cumsum and beta in GDNArguments::g_cumsum_workspace and beta_workspace,
 * or, with padded inputs, in a and b where a workspace is null. */
struct GDNConvLaunchPlan {
  ConvPlacement placement;  ///< where the conv runs
  size_t v_elems;           ///< T; conv_args.v, 0 when the path never touches v
  size_t gate_elems;        ///< FP32 each; conv_args.a and b, 0 when not used
  /* Segments launch 2 splits each sequence into, given cp_state_workspace;
   * above 1 it needs GDNWorkspaceSizes::cp_state_elems there, and 1 means it
   * reads none. */
  int cp_segments;
};

template <typename T>
inline GDNConvLaunchPlan get_conv_launch_plan(sycl::queue& queue,
                                              GDNConvArguments const& conv_args,
                                              GDNArguments const& gdn_args) {
  GDNConvLaunchPlan plan{};
  const bool in_kernels = conv_args.placement == ConvPlacement::kChunkKernels &&
                          !detail::chunk_kernels_fall_back<T>(queue, conv_args, gdn_args);
  plan.placement = in_kernels ? ConvPlacement::kChunkKernels : ConvPlacement::kSeparateKernel;
  if (in_kernels) {
    // Launch 1 falls back to a and b for a null cumsum or beta workspace.
    const bool gates_in_ab = !gdn_args.packed_inputs &&
                             (gdn_args.g_cumsum_workspace == nullptr ||
                              gdn_args.beta_workspace == nullptr);
    plan.gate_elems =
        gates_in_ab ? size_t(gdn_args.num_v_heads) * size_t(gdn_args.total_virtual_seqlen) : 0;
    // Launch 2 convolves v in its unsplit walk only; see ConvVSource.
    plan.cp_segments = 1;
    return plan;
  }
  const size_t rows = !conv_args.packed_outputs ? size_t(conv_args.total_virtual_seqlen)
                      : conv_args.chunk_blocked_outputs
                          ? (size_t(conv_args.total_seqlen) + 15) / 16 * 16
                          : size_t(conv_args.total_seqlen);
  plan.v_elems = rows * conv_args.num_v_heads * conv_args.head_v_dim;
  // a and b are never chunk-blocked.
  plan.gate_elems = size_t(conv_args.num_v_heads) *
                    (conv_args.packed_outputs ? size_t(conv_args.total_seqlen)
                                              : size_t(conv_args.total_virtual_seqlen));
  plan.cp_segments = detail::fwd_o_segments(
      gdn_args.cp_segments, /*have_workspace=*/true,
      detail::xe_core_count_of(queue.get_device()),
      gdn_args.batch_size, gdn_args.total_virtual_seqlen, gdn_args.num_v_heads,
      gdn_args.head_v_dim);
  return plan;
}

/* Conv front-end + the two chunkwise launches, back-to-back on one in-order
 * queue.
 *
 * `conv_args` must already point at the same q / k / v / a / b buffers as
 * `gdn_args` -- this function does not rewire them, it only orders the two
 * launches, so that the aliasing stays visible at the call site.
 *
 * The L2-norm split is the one thing it does enforce: q/k are normalized exactly
 * once, either here in stage 0 (conv_args.fuse_l2norm) or in the stage-1
 * prologue (GDNArguments::qk_prenormalized == false), and the two flags are the
 * same decision written from both ends. Disagreeing flags would either
 * double-normalize or skip it, both of which produce plausible-looking wrong
 * output rather than a failure, so they are rejected. */
template <typename T, typename StateT>
inline cutlass::Status chunk_gdn_with_conv_launch(
    sycl::queue& queue,
    GDNConvArguments const& conv_args,
    GDNArguments const& gdn_args) {

  if (conv_args.packed_outputs != gdn_args.packed_inputs ||
      conv_args.total_seqlen != gdn_args.total_seqlen) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (conv_args.fuse_l2norm != gdn_args.qk_prenormalized) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Stage 0 emits raw head-major b/a and, fused, a q already scaled by
   * 1/sqrt(head_k_dim) unless fuse_l2norm_scale_q is off; any other gate form
   * would misread them, and the scale must be applied exactly once. */
  const bool q_prescaled = conv_args.fuse_l2norm && conv_args.fuse_l2norm_scale_q;
  if (gdn_args.gate_layout != GDNArguments::GateLayout::kHeadMajor ||
      gdn_args.gates_precomputed ||
      (q_prescaled && gdn_args.scale != 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Shared shape fields must describe one problem, or stage 1 would index the
  // tensors stage 0 wrote with a different geometry. A packed stage 0 may infer
  // its grid (0) or take any extent that covers stage 1's; a shorter one would
  // leave the later sequences unconvolved.
  const bool extent_ok = conv_args.packed_outputs
      ? conv_args.total_virtual_seqlen == 0 ||
        conv_args.total_virtual_seqlen >= gdn_args.total_virtual_seqlen
      : conv_args.total_virtual_seqlen == gdn_args.total_virtual_seqlen;
  if (conv_args.batch_size != gdn_args.batch_size || !extent_ok ||
      conv_args.num_k_heads != gdn_args.num_k_heads ||
      conv_args.num_v_heads != gdn_args.num_v_heads ||
      conv_args.head_k_dim != gdn_args.head_k_dim ||
      conv_args.head_v_dim != gdn_args.head_v_dim) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  if (get_conv_launch_plan<T>(queue, conv_args, gdn_args).placement ==
      ConvPlacement::kChunkKernels) {
    return detail::chunk_gdn_with_conv_in_chunk_kernels<T, StateT>(queue, conv_args, gdn_args);
  }

  cutlass::Status status = chunk_causal_conv1d_launch<T>(queue, conv_args);
  if (status != cutlass::Status::kSuccess) {
    return status;
  }
  /* No wait and no explicit barrier between the two: the queue is required to be
   * in-order, which is the same guarantee the two chunkwise launches already
   * rely on between themselves. */
  return chunk_gated_delta_rule_launch<T, StateT>(queue, gdn_args);
}

} // namespace gdn
