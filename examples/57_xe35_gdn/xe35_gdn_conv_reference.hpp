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
    \brief fp32 host reference of the GDN prefill's causal conv1d front-end: the
           depthwise causal conv over the mixed q/k/v projection, bias, activation,
           the optional q/k L2 norm, the raw gate split, the z copy and the conv
           state roll.

    Layouts are the ones GDNConvArguments documents (xe35_chunk_causal_conv1d.hpp).
    The conv runs over conv_dim = num_k_heads * 2 * head_k_dim + num_v_heads *
    head_v_dim channels ordered [all q | all k | all v]; mixed_qkvz holds them per
    k-head ([q | k | v | z] per k-head) or pre-split ([all q | all k | all v | all z]).
    Outputs are packed at real token rows; the driver maps them to the layout the
    call writes (chunk-padded, packed or chunk-blocked).
*/

#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace gdn_example {

/// Host copy of one conv front-end problem.
struct ConvInput {
  int num_k_heads = 0, num_v_heads = 0, head_k_dim = 0, head_v_dim = 0;
  int width = 0;                 ///< conv taps + 1
  bool reorder_input = false;    ///< pre-split mixed_qkvz order
  int row_elems = 0;             ///< mixed_qkvz row pitch
  std::vector<int> seq_start;    ///< [batch + 1] real token offsets
  std::vector<float> mixed_qkvz; ///< [tokens, row_elems]
  std::vector<float> mixed_ba;   ///< [tokens, 2 * num_v_heads]
  std::vector<float> weight;     ///< [conv_dim, width], tap 0 the oldest
  std::vector<float> bias;       ///< [conv_dim], or empty for none
  /* State pool, element slot * stride_slot + tap * stride_tap + channel; tap 0
   * holds the input width - 1 positions before the sequence. */
  std::vector<float> conv_state;
  int stride_slot = 0, stride_tap = 0;
  std::vector<int> slots;        ///< [batch] pool slot per sequence
  int pad_slot_id = -1;          ///< a slot equal to it marks a padded batch entry
  std::vector<char> has_state;   ///< [batch]; empty = every sequence continues its stream
  gdn::ConvAct activation = gdn::ConvAct::silu;
  bool l2norm = false;           ///< normalize q and k per head after the activation
  float q_scale = 1.0f;          ///< multiplies q after the norm (l2norm only)

  int batch() const { return static_cast<int>(seq_start.size()) - 1; }
  int tokens() const { return seq_start.back(); }
  int kv_ratio() const { return num_v_heads / num_k_heads; }
  int v_dim() const { return kv_ratio() * head_v_dim; }  ///< v channels per k-head
  int conv_dim() const { return num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim; }
  int z_dim() const { return num_v_heads * head_v_dim; }
  int group_elems() const { return 2 * head_k_dim + 2 * v_dim(); }  ///< per-k-head row run

  /// mixed_qkvz column of conv channel c.
  int source_column(int c) const {
    if (reorder_input) return c;
    const int qk = num_k_heads * head_k_dim;
    if (c < qk) return (c / head_k_dim) * group_elems() + c % head_k_dim;
    if (c < 2 * qk) return ((c - qk) / head_k_dim) * group_elems() + head_k_dim + (c - qk) % head_k_dim;
    const int vc = c - 2 * qk;
    return (vc / v_dim()) * group_elems() + 2 * head_k_dim + vc % v_dim();
  }

  /// mixed_qkvz column of z channel zc (z is [num_v_heads, head_v_dim] per token).
  int z_column(int zc) const {
    if (reorder_input) return conv_dim() + zc;
    return (zc / v_dim()) * group_elems() + 2 * head_k_dim + v_dim() + zc % v_dim();
  }

  /// mixed_ba columns of the raw b and a of v-head vh.
  int b_column(int vh) const {
    if (reorder_input) return vh;
    return (vh / kv_ratio()) * 2 * kv_ratio() + vh % kv_ratio();
  }
  int a_column(int vh) const { return b_column(vh) + (reorder_input ? num_v_heads : kv_ratio()); }
};

/// What the conv front-end writes, packed at real token rows.
struct ConvOutput {
  std::vector<float> q, k;        ///< [tokens, num_k_heads * head_k_dim]
  std::vector<float> v;           ///< [tokens, num_v_heads * head_v_dim]
  std::vector<float> b, a;        ///< [tokens, num_v_heads] raw gates
  std::vector<float> z;           ///< [tokens, num_v_heads * head_v_dim]
  std::vector<float> conv_state;  ///< the pool after the call
};

/// silu(x) = x * sigmoid(x); swish at beta == 1 is the same function.
inline float conv_activation(gdn::ConvAct act, float x) {
  if (act == gdn::ConvAct::none) return x;
  return x / (1.0f + std::exp(-x));
}

/* The front-end in fp32. A padded batch entry (slot == pad_slot_id) writes zeros
 * to q/k/v/a/b and leaves the pool alone; a sequence without state reads zeros
 * before its first token, and its committed taps are zero where it is shorter
 * than the taps. z is copied for every real token. */
inline ConvOutput reference_conv(ConvInput const& in) {
  const int dim = in.conv_dim(), W = in.width, taps = W - 1;
  const int qk = in.num_k_heads * in.head_k_dim, vcols = in.num_v_heads * in.head_v_dim;
  const int Hv = in.num_v_heads, Dk = in.head_k_dim;
  const size_t tokens = static_cast<size_t>(in.tokens());
  constexpr float kNormEps = 1e-6f;  // the kernels' eps

  ConvOutput out;
  out.q.assign(tokens * qk, 0.0f);
  out.k.assign(tokens * qk, 0.0f);
  out.v.assign(tokens * vcols, 0.0f);
  out.b.assign(tokens * Hv, 0.0f);
  out.a.assign(tokens * Hv, 0.0f);
  out.z.assign(tokens * in.z_dim(), 0.0f);
  out.conv_state = in.conv_state;

  for (size_t t = 0; t < tokens; ++t) {
    for (int zc = 0; zc < in.z_dim(); ++zc) {
      out.z[t * in.z_dim() + zc] = in.mixed_qkvz[t * in.row_elems + in.z_column(zc)];
    }
  }

  for (int bi = 0; bi < in.batch(); ++bi) {
    const int start = in.seq_start[bi], len = in.seq_start[bi + 1] - start;
    const int slot = in.slots[bi];
    if (slot == in.pad_slot_id || len == 0) continue;
    const bool has_init = in.has_state.empty() || in.has_state[bi];
    const float* state = in.conv_state.data() + static_cast<size_t>(slot) * in.stride_slot;

    for (int c = 0; c < dim; ++c) {
      const int col = in.source_column(c);
      // Input at local position p: the sequence, or the state before it.
      auto x = [&](int p) {
        if (p >= 0) return in.mixed_qkvz[static_cast<size_t>(start + p) * in.row_elems + col];
        return has_init ? state[static_cast<size_t>(p + taps) * in.stride_tap + c] : 0.0f;
      };
      const float bias = in.bias.empty() ? 0.0f : in.bias[c];
      for (int p = 0; p < len; ++p) {
        float acc = 0.0f;
        for (int j = 0; j < W; ++j) acc += x(p - taps + j) * in.weight[static_cast<size_t>(c) * W + j];
        const float y = conv_activation(in.activation, acc + bias);
        const size_t row = static_cast<size_t>(start + p);
        if (c < qk) {
          out.q[row * qk + c] = y;
        } else if (c < 2 * qk) {
          out.k[row * qk + c - qk] = y;
        } else {
          out.v[row * vcols + c - 2 * qk] = y;
        }
      }
      // New tap j is the input at local position len - taps + j.
      float* next = out.conv_state.data() + static_cast<size_t>(slot) * in.stride_slot;
      for (int j = 0; j < taps; ++j) next[static_cast<size_t>(j) * in.stride_tap + c] = x(len - taps + j);
    }

    for (int p = 0; p < len; ++p) {
      const size_t row = static_cast<size_t>(start + p);
      for (int vh = 0; vh < Hv; ++vh) {
        out.b[row * Hv + vh] = in.mixed_ba[row * 2 * Hv + in.b_column(vh)];
        out.a[row * Hv + vh] = in.mixed_ba[row * 2 * Hv + in.a_column(vh)];
      }
      if (!in.l2norm) continue;
      for (int h = 0; h < in.num_k_heads; ++h) {
        float* qh = out.q.data() + row * qk + static_cast<size_t>(h) * Dk;
        float* kh = out.k.data() + row * qk + static_cast<size_t>(h) * Dk;
        float qs = 0.0f, ks = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          qs += qh[d] * qh[d];
          ks += kh[d] * kh[d];
        }
        const float q_root = std::sqrt(qs + kNormEps), k_root = std::sqrt(ks + kNormEps);
        for (int d = 0; d < Dk; ++d) {
          qh[d] = qh[d] / q_root * in.q_scale;
          kh[d] = kh[d] / k_root;
        }
      }
    }
  }
  return out;
}

}  // namespace gdn_example
