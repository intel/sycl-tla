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
    \brief Host side of the decode conv driver: the fp32 reference of the one-token conv
           update and of the multi-token (MTP) conv, the compares, and the MTP case sweep.

    Both convs are a causal depthwise conv1d over a rolling window per channel:
      window = [ history (width - 1 rows, oldest first) | new token rows ]
      out[t][c] = act( sum_j window[t + j][c] * w[j][c] + bias[c] )
    then an optional per-head L2 norm, and the state pool rolled forward. The pool
    holds past conv inputs, [slot, tap, channel] with the channel contiguous.
*/

#include "xe35_gdn_example_common.hpp"

#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_mtp_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d.hpp"

#include <algorithm>
#include <sstream>
#include <string>

namespace gdn_decode_conv {

using T = cutlass::bfloat16_t;

/* Input ranges. The state holds past conv inputs, so it shares the activation range;
 * the weights keep a width-8 sum of order one. */
inline constexpr float kWeightRange = 0.5f;
inline constexpr float kBiasRange = 0.5f;

/// L2-norm epsilon the update kernels fix and the MTP launcher defaults to.
inline constexpr float kL2NormEps = 1e-6f;
/// A second MTP epsilon, the one the source's varlen tests pass.
inline constexpr float kL2NormEpsVarlen = 1e-5f;

/// block2D surface rules of the conv state: tap pitch in 16 B steps, slot stride in 64 B.
inline constexpr int kTapPitchAlignBytes = 16;
inline constexpr int kSlotStrideAlignBytes = 64;

/// Head widths the MTP kernels are instantiated for; the largest of q and v picks one.
inline constexpr int kMtpHeadWidths[] = {32, 64, 128, 256};
inline constexpr int kMtpHeadWidthCount = 4;
/// The token count the MTP launcher specializes rectangular batches for.
inline constexpr int kMtpFixedLength = 4;
/// Most tokens one MTP sequence carries in these cases; also bounds the accepted count.
inline constexpr int kMaxSpecTokens = 4;

/// Sequences per case, and pool slots: two more, which no case may touch.
inline constexpr int kBatch = 4;
inline constexpr int kPoolSlots = kBatch + 2;
/// The source's pad marker, and a second one: any value that is not a pool slot.
inline constexpr int kDefaultPadSlotId = -1;
inline constexpr int kCustomPadSlotId = 99;

/// How the case maps sequences to pool slots.
enum class SlotMode {
  kIdentity,   ///< no slot list: sequence i owns slot i
  kPermuted,   ///< scattered over the pool, sequence 1 padded with -1
  kCustomPad,  ///< scattered, sequence 1 padded with kCustomPadSlotId
};

inline int pad_slot_id(SlotMode m) {
  return m == SlotMode::kCustomPad ? kCustomPadSlotId : kDefaultPadSlotId;
}

/// Pool slot per sequence, the pad entry carrying the mode's pad id.
inline std::vector<int> case_slots(SlotMode m) {
  static_assert(kBatch == 4 && kPoolSlots == 6, "the slot lists below are written for 4 of 6");
  if (m == SlotMode::kIdentity) return {0, 1, 2, 3};
  return {5, pad_slot_id(m), 2, 0};
}

inline char const* slot_mode_name(SlotMode m) {
  switch (m) {
    case SlotMode::kIdentity: return "identity slots";
    case SlotMode::kPermuted: return "scattered slots, pad -1";
    default: return "scattered slots, custom pad id";
  }
}

inline int round_up(int x, int multiple) { return (x + multiple - 1) / multiple * multiple; }

inline float round_to_bf16(float x) { return float(T(x)); }

template <class E>
std::vector<float> to_float(std::vector<E> const& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = float(v[i]);
  return out;
}

/// Host copy of a depthwise conv's parameters.
struct ConvWeights {
  int width = 0, dim = 0;
  std::vector<float> tap_major;  ///< [width, dim]; tap 0 multiplies the oldest sample
  std::vector<float> bias;       ///< [dim], or empty for none
};

/* Convolve `count` new rows `x` ([count, dim]) after `history` ([width - 1, dim], oldest
 * first) as in the file comment, with SiLU when `silu`. Returns [count, dim]. */
inline std::vector<float> causal_conv_rows(ConvWeights const& w, std::vector<float> const& history,
                                           float const* x, int count, bool silu) {
  const int dim = w.dim, taps = w.width - 1;
  std::vector<float> out(size_t(count) * dim);
  auto sample = [&](int row, int c) {
    return row < taps ? history[size_t(row) * dim + c] : x[size_t(row - taps) * dim + c];
  };
  for (int t = 0; t < count; ++t) {
    for (int c = 0; c < dim; ++c) {
      float acc = w.bias.empty() ? 0.0f : w.bias[c];
      for (int j = 0; j < w.width; ++j) acc += sample(t + j, c) * w.tap_major[size_t(j) * dim + c];
      out[size_t(t) * dim + c] = silu ? acc / (1.0f + std::exp(-acc)) : acc;
    }
  }
  return out;
}

/// v[0, n) *= scale / sqrt(sum v^2 + eps).
inline void l2_normalize(float* v, int n, float eps, float scale) {
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += v[i] * v[i];
  const float f = scale / std::sqrt(sum + eps);
  for (int i = 0; i < n; ++i) v[i] *= f;
}

/* Host side of one decode-step update (GDNConvUpdateArguments). Conv channels are
 * [all q | all k | all v]; the input row is either that (plain form) or a mixed_qkvz
 * row (split form) in per-k-head or pre-split order. */
struct ConvUpdateProblem {
  int batch = 0, num_k_heads = 0, num_v_heads = 0, head_k_dim = 0, head_v_dim = 0;
  bool split = false, l2norm = false, reorder_input = false, silu = true;
  ConvWeights weights;
  std::vector<float> x;      ///< [batch, row_elems()]
  std::vector<int> slots;    ///< pool slot per sequence, pad_slot_id for an inactive one
  int pad_slot_id = kDefaultPadSlotId;
  std::vector<float> state;  ///< the whole pool storage at the strides below
  int stride_slot = 0, stride_tap = 0;

  int v_dim() const { return num_v_heads / num_k_heads * head_v_dim; }
  int conv_dim() const { return num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim; }
  int row_elems() const {
    return split ? num_k_heads * (2 * head_k_dim + 2 * v_dim()) : conv_dim();
  }

  /// Column of conv channel c in the input row (the z channels are never read).
  int source_column(int c) const {
    if (!split || reorder_input) return c;
    const int qk = num_k_heads * head_k_dim, group = 2 * head_k_dim + 2 * v_dim();
    if (c < qk) return c / head_k_dim * group + c % head_k_dim;
    if (c < 2 * qk) return (c - qk) / head_k_dim * group + head_k_dim + (c - qk) % head_k_dim;
    c -= 2 * qk;
    return c / v_dim() * group + 2 * head_k_dim + c % v_dim();
  }
};

struct ConvUpdateReference {
  std::vector<float> out;    ///< [batch, conv_dim] in conv channel order
  std::vector<char> active;  ///< [batch], 0 for a padded sequence (output and state untouched)
  std::vector<float> state;  ///< the pool storage after the step
};

/* One decode step: the window is the slot's width - 1 taps and the new sample; the
 * split form's fused norm scales each q head by 1 / (|q| sqrt(head_k_dim)) and each k
 * head by 1 / |k|. The slot then holds taps 1.. of the window. */
inline ConvUpdateReference reference_conv_update(ConvUpdateProblem const& p) {
  const int dim = p.conv_dim(), taps = p.weights.width - 1, row = p.row_elems();
  const int Hk = p.num_k_heads, Dk = p.head_k_dim;
  ConvUpdateReference r;
  r.out.assign(size_t(p.batch) * dim, 0.0f);
  r.active.assign(p.batch, 0);
  r.state = p.state;
  std::vector<float> history(size_t(taps) * dim), x(dim);
  for (int b = 0; b < p.batch; ++b) {
    const int slot = p.slots[b];
    if (slot == p.pad_slot_id) continue;
    r.active[b] = 1;
    float const* s = p.state.data() + size_t(slot) * p.stride_slot;
    for (int t = 0; t < taps; ++t)
      for (int c = 0; c < dim; ++c) history[size_t(t) * dim + c] = s[size_t(t) * p.stride_tap + c];
    for (int c = 0; c < dim; ++c) x[c] = p.x[size_t(b) * row + p.source_column(c)];
    std::vector<float> out = causal_conv_rows(p.weights, history, x.data(), 1, p.silu);
    if (p.l2norm) {
      const float q_scale = 1.0f / std::sqrt(float(Dk));
      for (int kh = 0; kh < Hk; ++kh) {
        l2_normalize(out.data() + kh * Dk, Dk, kL2NormEps, q_scale);
        l2_normalize(out.data() + (Hk + kh) * Dk, Dk, kL2NormEps, 1.0f);
      }
    }
    std::copy(out.begin(), out.end(), r.out.begin() + size_t(b) * dim);
    float* d = r.state.data() + size_t(slot) * p.stride_slot;
    for (int t = 0; t + 1 < taps; ++t)
      for (int c = 0; c < dim; ++c) d[size_t(t) * p.stride_tap + c] = history[size_t(t + 1) * dim + c];
    for (int c = 0; c < dim; ++c) d[size_t(taps - 1) * p.stride_tap + c] = x[c];
  }
  return r;
}

/* Host side of one MTP conv (GDNConvMTPArguments) with every metadata pointer resolved:
 * row offsets per sequence, the accepted count per sequence (1 when the call has none).
 * Channels are [q heads | k heads | v heads], q and k heads of head_k_dim. */
struct ConvMtpProblem {
  int num_k_heads = 0, num_v_heads = 0, head_k_dim = 0, head_v_dim = 0;
  bool l2norm = false, silu = true;
  float eps = kL2NormEps;
  ConvWeights weights;
  std::vector<int> seq_start;  ///< [batch + 1]
  std::vector<int> slots;      ///< pool slot per sequence, pad_slot_id for an inactive one
  int pad_slot_id = kDefaultPadSlotId;
  std::vector<int> accepted;   ///< [batch]
  std::vector<float> x;        ///< [tokens, dim]
  std::vector<float> state;    ///< the whole pool storage, exact state values
  int state_columns = 0;
  int64_t stride_slot = 0, stride_tap = 0;

  int dim() const { return 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim; }
};

struct ConvMtpReference {
  std::vector<float> out;          ///< [tokens, dim], conv channel order
  std::vector<char> written_rows;  ///< [tokens], 0 for rows of padded sequences
  std::vector<float> state;        ///< the pool storage after the call
};

/* A sequence that accepted n tokens of its last step reads its window from columns
 * n - 1 .. n + width - 3, in bf16, and convolves its `count` new tokens; q and k heads
 * are L2-normalized unscaled. The slot then holds columns n .. n + width - 3 of the old
 * state (raw, at the state type's precision) followed by the new tokens; later
 * columns are untouched. Padded and empty sequences touch nothing. */
inline ConvMtpReference reference_conv_mtp(ConvMtpProblem const& p) {
  const int dim = p.dim(), taps = p.weights.width - 1;
  const int batch = static_cast<int>(p.slots.size());
  const int qk_heads = 2 * p.num_k_heads;
  ConvMtpReference r;
  r.out.assign(size_t(p.seq_start.back()) * dim, 0.0f);
  r.written_rows.assign(p.seq_start.back(), 0);
  r.state = p.state;
  std::vector<float> history(size_t(taps) * dim);
  for (int b = 0; b < batch; ++b) {
    const int slot = p.slots[b], start = p.seq_start[b], count = p.seq_start[b + 1] - start;
    if (slot == p.pad_slot_id || count == 0) continue;
    const int rewind = p.accepted[b] - 1;
    float const* old = p.state.data() + slot * p.stride_slot;
    for (int t = 0; t < taps; ++t)
      for (int c = 0; c < dim; ++c)
        history[size_t(t) * dim + c] = round_to_bf16(old[(rewind + t) * p.stride_tap + c]);
    float const* x = p.x.data() + size_t(start) * dim;
    std::vector<float> out = causal_conv_rows(p.weights, history, x, count, p.silu);
    for (int t = 0; t < count; ++t) {
      if (p.l2norm) {
        for (int h = 0; h < qk_heads; ++h)
          l2_normalize(out.data() + size_t(t) * dim + h * p.head_k_dim, p.head_k_dim, p.eps, 1.0f);
      }
      r.written_rows[start + t] = 1;
    }
    std::copy(out.begin(), out.end(), r.out.begin() + size_t(start) * dim);
    float* d = r.state.data() + slot * p.stride_slot;
    for (int t = 0; t + 1 < taps; ++t)
      for (int c = 0; c < dim; ++c) d[t * p.stride_tap + c] = old[(rewind + t + 1) * p.stride_tap + c];
    for (int t = 0; t < count; ++t)
      for (int c = 0; c < dim; ++c) d[(taps - 1 + t) * p.stride_tap + c] = x[size_t(t) * dim + c];
  }
  return r;
}

/* Compare where the kernel writes within kTolerance and everywhere else exactly: an
 * element whose `written` entry is 0 must still hold its initial value. */
template <class DevT>
bool matches_where_written(char const* what, std::vector<DevT> const& got,
                           std::vector<float> const& ref, std::vector<char> const& written) {
  constexpr float kTol = gdn_example::kTolerance;
  size_t bad = 0, worst = 0;
  float worst_err = -1.0f;
  double diff = 0.0, norm = 0.0;  // over the written elements, for the relative L2 bound
  for (size_t i = 0; i < ref.size(); ++i) {
    const float err = std::fabs(float(got[i]) - ref[i]);
    if (written[i]) {
      diff += double(err) * err;
      norm += double(ref[i]) * ref[i];
    }
    const bool ok = written[i] ? err <= kTol + kTol * std::fabs(ref[i]) : err == 0.0f;
    if (!ok) {
      ++bad;
      if (!(err <= worst_err)) {
        worst_err = err;
        worst = i;
      }
    }
  }
  if (bad != 0) {
    std::cout << "  " << what << ": " << bad << " of " << ref.size() << " elements wrong; worst at "
              << worst << (written[worst] ? "" : " (must be untouched)") << ": got "
              << float(got[worst]) << ", reference " << ref[worst] << "\n";
  }
  const bool rel_ok = norm > 0.0 ? std::sqrt(diff / norm) <= gdn_example::kRelL2Tolerance : diff == 0.0;
  if (!rel_ok) {
    std::cout << "  " << what << ": relative L2 error of the written elements "
              << (norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff)) << " (bound "
              << gdn_example::kRelL2Tolerance << ")\n";
  }
  return bad == 0 && rel_ok;
}

/// Bit-exact compare of a state pool (every value is copied, never computed).
template <class DevT>
bool matches_exactly(char const* what, std::vector<DevT> const& got, std::vector<float> const& ref) {
  return matches_where_written(what, got, ref, std::vector<char>(ref.size(), 0));
}

/* ---------------------------------------------------------------------------
 * The MTP sweep
 * ------------------------------------------------------------------------- */

enum class Suite { kCoverage, kSim };

struct SuiteTally {
  int cases = 0, failed = 0, instances = 0;
  SuiteTally& operator+=(SuiteTally const& o) {
    cases += o.cases, failed += o.failed, instances += o.instances;
    return *this;
  }
};

/* The instance a case is meant to reach: the template arguments of mtp_detail::Kernel
 * past <T, TS>. causal_conv1d_mtp_launch() picks it from the arguments: `width`, the
 * largest of head_q_dim and head_v_dim, apply_qkv_split, apply_l2norm, and fixed
 * length kMtpFixedLength for a batch without query_start_loc whose
 * tokens_per_sequence is kMtpFixedLength, 0 for every other batch. run_mtp_instance
 * builds its arguments to satisfy exactly that. */
struct MtpInstance {
  int width, head_width;
  bool split, l2norm;
  int fixed_length;
};

/* causal_conv1d_mtp_launch<bf16, TS>, each defined in its own translation unit
 * (decode_conv_tu_mtp_<state>_state.cpp), which builds that state type's 224 kernels. */
cutlass::Status launch_conv_mtp(sycl::queue& queue, gdn::GDNConvMTPArguments<T, T> const& args);
cutlass::Status launch_conv_mtp(sycl::queue& queue,
                                gdn::GDNConvMTPArguments<T, float> const& args);

/// How an MTP case feeds its tokens.
enum class MtpTokens {
  kDecode,          ///< one token each, no accepted counts: the plain decode step
  kDecodeAccepted,  ///< one token each after a speculative step's accepted counts
  kRectangular,     ///< tokens_per_sequence tokens each, no query_start_loc
  kVarlen,          ///< query_start_loc, including an empty sequence
};

/// Accepted tokens of the previous step per sequence, and varlen lengths per sequence.
inline constexpr int kAcceptedCounts[kBatch] = {2, 1, kMaxSpecTokens, 3};
inline constexpr int kVarlenLengths[kBatch] = {1, 3, 0, 2};

/* The runtime arguments of one MTP case. Each option cycles with its own prime period
 * over the sweep's case index, whose low three bits are split / norm / fixed length,
 * so every option meets every flag combination over the sweep. */
struct HeadGeometry {
  int num_k_heads, num_v_heads, head_k_dim, head_v_dim;
};

struct MtpScenario {
  int num_k_heads, num_v_heads, head_k_dim, head_v_dim;
  MtpTokens tokens;
  int tokens_per_sequence;
  SlotMode slots;
  bool bias, silu, padded_strides;
  float eps;
};

inline MtpScenario mtp_scenario(int index, int head_width, int fixed_length) {
  constexpr int kNarrow = kMtpHeadWidths[0];
  // q, k, v all at the instance width; wide q/k with two narrow v heads; narrow q/k, wide v.
  const HeadGeometry kGeometries[] = {
      {1, 1, head_width, head_width}, {1, 2, head_width, kNarrow}, {2, 2, kNarrow, head_width}};
  const HeadGeometry g = kGeometries[index % 3];
  MtpScenario s{};
  s.num_k_heads = g.num_k_heads;
  s.num_v_heads = g.num_v_heads;
  s.head_k_dim = g.head_k_dim;
  s.head_v_dim = g.head_v_dim;
  if (fixed_length != 0) {
    s.tokens = MtpTokens::kRectangular;
    s.tokens_per_sequence = fixed_length;
  } else {
    constexpr MtpTokens kModes[] = {MtpTokens::kDecode, MtpTokens::kDecodeAccepted,
                                    MtpTokens::kRectangular, MtpTokens::kRectangular,
                                    MtpTokens::kVarlen};
    const int m = index % 5;
    s.tokens = kModes[m];
    s.tokens_per_sequence = m == 2 ? 2 : m == 3 ? 3 : 1;
  }
  const int slot_pick = index % 7;
  s.slots = slot_pick < 3 ? SlotMode::kIdentity : slot_pick < 6 ? SlotMode::kPermuted
                                                                 : SlotMode::kCustomPad;
  s.bias = index % 11 < 6;
  s.silu = index % 13 < 7;
  s.padded_strides = index % 17 < 9;
  s.eps = index % 19 < 10 ? kL2NormEps : kL2NormEpsVarlen;
  return s;
}

inline char const* mtp_tokens_name(MtpTokens t) {
  switch (t) {
    case MtpTokens::kDecode: return "decode";
    case MtpTokens::kDecodeAccepted: return "decode after accepted counts";
    case MtpTokens::kRectangular: return "rectangular";
    default: return "varlen with an empty sequence";
  }
}

template <class TS>
char const* state_type_name() {
  return std::is_same_v<TS, float> ? "fp32 state" : "bf16 state";
}

/* One verified causal_conv1d_mtp_launch call, built to reach the instance `inst`.
 * Returns true when it matches; prints what differed and the case otherwise. */
template <class TS>
bool run_mtp_instance(MtpInstance const& inst, int index, uint32_t seed) {
  using gdn_example::DeviceBuffer;
  const int width = inst.width, head_width = inst.head_width, fixed_length = inst.fixed_length;
  const bool split = inst.split, l2norm = inst.l2norm;
  const MtpScenario sc = mtp_scenario(index, head_width, fixed_length);
  const int taps = width - 1;
  const int Hk = sc.num_k_heads, Hv = sc.num_v_heads, Dk = sc.head_k_dim, Dv = sc.head_v_dim;
  const int dim = 2 * Hk * Dk + Hv * Dv;
  std::mt19937 rng(seed + static_cast<uint32_t>(index));

  std::ostringstream label;
  label << "Kernel<" << state_type_name<TS>() << ", width " << width << ", head width " << head_width
        << (split ? ", split" : "") << (l2norm ? ", l2norm" : "") << ", fixed length "
        << fixed_length << ">: Hk=" << Hk << " Hv=" << Hv << " Dk=" << Dk << " Dv=" << Dv << ", "
        << mtp_tokens_name(sc.tokens);
  if (sc.tokens == MtpTokens::kRectangular) label << " x" << sc.tokens_per_sequence;
  label << ", " << slot_mode_name(sc.slots) << (sc.bias ? ", bias" : "")
        << (sc.silu ? ", silu" : "") << (sc.padded_strides ? ", padded strides" : "");

  ConvMtpProblem p;
  p.num_k_heads = Hk, p.num_v_heads = Hv, p.head_k_dim = Dk, p.head_v_dim = Dv;
  p.l2norm = l2norm, p.silu = sc.silu, p.eps = sc.eps;
  p.slots = case_slots(sc.slots);
  p.pad_slot_id = pad_slot_id(sc.slots);
  const bool varlen = sc.tokens == MtpTokens::kVarlen;
  const bool with_accepted = sc.tokens != MtpTokens::kDecode;
  p.seq_start.assign(1, 0);
  for (int b = 0; b < kBatch; ++b)
    p.seq_start.push_back(p.seq_start.back() + (varlen ? kVarlenLengths[b] : sc.tokens_per_sequence));
  p.accepted.assign(kBatch, 1);
  if (with_accepted) p.accepted.assign(std::begin(kAcceptedCounts), std::end(kAcceptedCounts));
  const int tokens = p.seq_start.back();

  // A call with accepted counts keeps kMaxSpecTokens - 1 columns past the window.
  const int padding = sc.padded_strides ? 1 : 0;
  const int tap_align = kTapPitchAlignBytes / int(sizeof(TS));
  const int slot_align = kSlotStrideAlignBytes / int(sizeof(TS));
  p.state_columns = taps + (with_accepted ? kMaxSpecTokens - 1 : 0) + padding;
  p.stride_tap = dim + padding * tap_align;
  p.stride_slot = round_up(p.state_columns * int(p.stride_tap), slot_align) + padding * slot_align;

  auto x = gdn_example::random_vector<T>(size_t(tokens) * dim, gdn_example::kActRange, rng);
  auto w = gdn_example::random_vector<T>(size_t(width) * dim, kWeightRange, rng);
  auto bias = sc.bias ? gdn_example::random_vector<T>(dim, kBiasRange, rng) : std::vector<T>{};
  auto state = gdn_example::random_vector<TS>(size_t(kPoolSlots) * p.stride_slot,
                                              gdn_example::kActRange, rng);
  // Outputs start from noise, so rows the kernel must skip are checked untouched.
  const size_t qk_out = size_t(tokens) * Hk * Dk, v_out = size_t(tokens) * Hv * Dv;
  auto y_init = gdn_example::random_vector<T>(split ? 0 : size_t(tokens) * dim, gdn_example::kActRange, rng);
  auto q_init = gdn_example::random_vector<T>(split ? qk_out : 0, gdn_example::kActRange, rng);
  auto k_init = gdn_example::random_vector<T>(split ? qk_out : 0, gdn_example::kActRange, rng);
  auto v_init = gdn_example::random_vector<T>(split ? v_out : 0, gdn_example::kActRange, rng);

  DeviceBuffer<T> d_x(x.size()), d_w(w.size()), d_bias(bias.size());
  DeviceBuffer<TS> d_state(state.size());
  DeviceBuffer<T> d_y(y_init.size()), d_q(q_init.size()), d_k(k_init.size()), d_v(v_init.size());
  DeviceBuffer<int> d_slots(kBatch), d_accepted(kBatch), d_starts(kBatch + 1);
  d_x.upload(x), d_w.upload(w), d_state.upload(state);
  if (sc.bias) d_bias.upload(bias);
  if (split) d_q.upload(q_init), d_k.upload(k_init), d_v.upload(v_init);
  else d_y.upload(y_init);
  d_slots.upload(p.slots), d_accepted.upload(p.accepted), d_starts.upload(p.seq_start);

  gdn::GDNConvMTPArguments<T, TS> a;
  a.batch_size = kBatch;
  a.total_tokens = tokens;
  a.tokens_per_sequence = varlen ? 0 : sc.tokens_per_sequence;
  a.num_q_heads = Hk, a.num_k_heads = Hk, a.num_v_heads = Hv;
  a.head_q_dim = Dk, a.head_k_dim = Dk, a.head_v_dim = Dv;
  a.width = width;
  a.state_columns = p.state_columns;
  a.pool_slots = kPoolSlots;
  a.stride_slot = p.stride_slot;
  a.stride_tap = p.stride_tap;
  a.x = d_x.ptr;
  a.weight_tap_major = d_w.ptr;
  a.bias = sc.bias ? d_bias.ptr : nullptr;
  a.state = d_state.ptr;
  a.y = d_y.ptr, a.q = d_q.ptr, a.k = d_k.ptr, a.v = d_v.ptr;
  a.query_start_loc = varlen ? d_starts.ptr : nullptr;
  a.num_accepted_tokens = with_accepted ? d_accepted.ptr : nullptr;
  a.state_indices = sc.slots == SlotMode::kIdentity ? nullptr : d_slots.ptr;
  a.pad_slot_id = p.pad_slot_id;
  a.silu = sc.silu;
  a.apply_qkv_split = split;
  a.apply_l2norm = l2norm;
  a.l2norm_eps = sc.eps;

  sycl::queue queue = compat::get_default_queue();
  const cutlass::Status status = launch_conv_mtp(queue, a);
  if (status != cutlass::Status::kSuccess) {
    std::cout << "  the launcher rejected " << label.str() << " (status " << int(status) << ")\n";
    return false;
  }
  queue.wait_and_throw();

  p.weights.width = width;
  p.weights.dim = dim;
  p.weights.tap_major = to_float(w);
  p.weights.bias = to_float(bias);
  p.x = to_float(x);
  p.state = to_float(state);
  const ConvMtpReference ref = reference_conv_mtp(p);

  bool passed = matches_exactly("state pool", d_state.download(), ref.state);
  /* Rows of [tokens, cols] taken from conv columns [col0, col0 + cols), over `init`
   * where the kernel skips the row. */
  auto expected = [&](std::vector<T> const& init, int col0, int cols, std::vector<char>& written) {
    std::vector<float> e = to_float(init);
    written.assign(e.size(), 0);
    for (int t = 0; t < tokens; ++t) {
      if (!ref.written_rows[t]) continue;
      for (int c = 0; c < cols; ++c) {
        e[size_t(t) * cols + c] = ref.out[size_t(t) * dim + col0 + c];
        written[size_t(t) * cols + c] = 1;
      }
    }
    return e;
  };
  std::vector<char> written;
  if (split) {
    const int qk = Hk * Dk;
    std::vector<float> e = expected(q_init, 0, qk, written);
    passed = matches_where_written("q", d_q.download(), e, written) && passed;
    e = expected(k_init, qk, qk, written);
    passed = matches_where_written("k", d_k.download(), e, written) && passed;
    e = expected(v_init, 2 * qk, Hv * Dv, written);
    passed = matches_where_written("v", d_v.download(), e, written) && passed;
  } else {
    std::vector<float> e = expected(y_init, 0, dim, written);
    passed = matches_where_written("y", d_y.download(), e, written) && passed;
  }
  if (!passed) std::cout << "  in " << label.str() << "\n";
  return passed;
}

/* Every instance of one state type and width: 4 head widths x split x norm x fixed
 * length 0 / 4, one case each. One report line for the 32. */
template <class TS>
SuiteTally run_mtp_group(int width, uint32_t seed) {
  constexpr int kStateTypeIndex = std::is_same_v<TS, float> ? 1 : 0;
  constexpr int kFlagCombos = 8;  // split x norm x fixed length, the case index's low bits
  SuiteTally tally;
  tally.cases = 1;
  std::cout << "MTP conv, " << state_type_name<TS>() << ", width " << width
            << ": head widths 32-256 x split x l2norm x fixed length 0/4\n";
  bool passed = true;
  for (int hi = 0; hi < kMtpHeadWidthCount; ++hi) {
    for (int bits = 0; bits < kFlagCombos; ++bits) {
      const MtpInstance inst{width, kMtpHeadWidths[hi], (bits & 4) != 0, (bits & 2) != 0,
                             (bits & 1) ? kMtpFixedLength : 0};
      const int index = ((kStateTypeIndex * (gdn::kMaxConvWidth - 1) + width - 2) *
                             kMtpHeadWidthCount + hi) * kFlagCombos + bits;
      passed = run_mtp_instance<TS>(inst, index, seed) && passed;
      ++tally.instances;
    }
  }
  tally.failed = passed ? 0 : 1;
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return tally;
}

/* The MTP sweep: both state types at every width. The sim suite runs one varlen
 * fp32-state split + norm case at width 4. */
inline SuiteTally run_mtp_suite(Suite suite, uint32_t seed) {
  SuiteTally tally;
  if (suite == Suite::kSim) {
    constexpr int kVarlenIndex = 4;  // mtp_scenario: index % 5 == 4 is the varlen batch
    std::cout << "MTP conv, fp32 state, width 4, split + l2norm, varlen\n";
    const bool passed = run_mtp_instance<float>({4, 128, true, true, 0}, kVarlenIndex, seed);
    std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
    return {1, passed ? 0 : 1, 1};
  }
  for (int width = 2; width <= gdn::kMaxConvWidth; ++width) {
    tally += run_mtp_group<T>(width, seed);
    tally += run_mtp_group<float>(width, seed);
  }
  return tally;
}

}  // namespace gdn_decode_conv
