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
/*!
  \file causal_conv1d.hpp
  \brief Standalone depthwise causal conv1d + SiLU for linear-attention front-ends

    y[t, c] = act( sum_{i < W} x_hist[t - (W-1) + i, c] * w[c, i] + bias[c] )

  where x_hist is the sequence's own tokens preceded by its conv_state history
  (zeros when the sequence starts fresh). Tokens are packed varlen: sequence b
  owns rows [query_start_loc[b], query_start_loc[b+1]) of x and of y, with no
  chunk padding.
*/

#pragma once

#include <type_traits>

#include "cutlass/cutlass.h"

namespace causal_conv1d {

/// Output activation; swish (beta = 1) is the same function as silu.
enum class Activation { none, silu, swish };

/// Forward y store, chosen at compile time (causal_conv1d_fwd's template parameter).
///   kAligned64  UC.UC.UC: y bypasses the caches so the x halo and weights stay
///               in L2. Every y segment's base and row pitch must be a multiple
///               of 64 B; anything else is rejected, because an uncached store
///               must write whole cache lines.
///   kUnaligned  Default: the caches merge the partial-line writes. For a y row
///               pitch that is not a multiple of 64 B (any 16 B-aligned pitch).
enum class YStore { kAligned64, kUnaligned };

/// Conv widths the kernels are instantiated for.
constexpr int kMinWidth = 2;
constexpr int kMaxWidth = 8;

/// A tensor argument may be split into up to this many channel segments.
constexpr int kMaxSegments = 3;

/// bf16 channels one d32 block2D message carries (16 dwords x 2 bf16). Every
/// segment's channel count is a multiple of it, so a block never straddles two
/// segments.
constexpr int kChanPerBlock = 32;

/// One channel range of a token-major tensor: `chan_count` channels starting at
/// `ptr`, rows `row_elems` elements apart. Segments are concatenated in list
/// order, so segment i covers channels [sum_{j<i} chan_count_j, ... + chan_count_i).
///
/// block2D constraints (validated): ptr 64 B-aligned, chan_count % 32 == 0,
/// row_elems >= chan_count, row_elems * sizeof(T) % 16 == 0.
template <class T>
struct Segment {
  T*  ptr        = nullptr;
  int chan_count = 0;
  int row_elems  = 0;
};

template <class T>
struct SegmentList {
  Segment<T> seg[kMaxSegments] = {};
  int count = 0;

  /// One segment covering all channels.
  static SegmentList single(T* ptr, int chan_count, int row_elems) {
    SegmentList l;
    l.seg[0] = {ptr, chan_count, row_elems};
    l.count = 1;
    return l;
  }

  int total_channels() const {
    int n = 0;
    for (int i = 0; i < count; ++i) n += seg[i].chan_count;
    return n;
  }
};

/// Conv-state pool, SD layout: state[slot][tap][chan] with channels stride-1.
/// A pool stored as [pool, taps, dim] and viewed as [pool, dim, taps] is
/// stride_tap == dim, stride_slot == taps * dim.
/// Tap 0 is the oldest input.
///
/// The element type is the activation type or float. A float pool holds the
/// same values (the inputs it was written from) and is rounded to the
/// activation type when read, so results match a pool of the activation type.
template <class TState>
struct ConvState {
  TState* ptr         = nullptr;  ///< nullptr: no state read or write
  int     stride_slot = 0;        ///< elements, a multiple of 64 B
  int     stride_tap  = 0;        ///< elements, a multiple of 16 B
};

/// State element types the kernels are instantiated for: T itself or float.
template <class T, class TState>
constexpr bool kStateTypeSupported =
    std::is_same_v<TState, T> || std::is_same_v<TState, float>;

/// Prefill / varlen forward: `causal_conv1d_fn`. T is the activation type,
/// TState the conv-state element type.
template <class T, class TState = T>
struct CausalConv1dFwdArguments {
  // ---- shape ----
  int batch_size   = 0;   ///< sequences; query_start_loc has batch_size + 1 entries
  int total_tokens = 0;   ///< query_start_loc[batch_size]
  int dim          = 0;   ///< conv channels, multiple of 32
  int width        = 4;   ///< W in [kMinWidth, kMaxWidth]

  // ---- tensors ----
  SegmentList<T const> x;           ///< [total_tokens, dim] token-major, segmented
  SegmentList<T>       y;           ///< [total_tokens, dim] token-major, segmented; must not alias x
  T const* weight_tap_major = nullptr;  ///< [W, dim], from causal_conv1d_prepare_weights()
  T const* bias             = nullptr;  ///< [dim] or nullptr
  Activation activation     = Activation::silu;

  // ---- state and varlen metadata ----
  ConvState<TState> conv_states;          ///< optional; see ConvState
  int const*  query_start_loc   = nullptr;  ///< [batch_size + 1], required
  int const*  cache_indices     = nullptr;  ///< [batch_size] or nullptr (slot b)
  bool const* has_initial_state = nullptr;  ///< [batch_size] or nullptr (all fresh)
  int pad_slot_id = -1;  ///< a sequence whose slot equals this writes zero rows and no state
};

/// Single-token decode step: `causal_conv1d_update`. Rolls the state in place.
template <class T, class TState = T>
struct CausalConv1dUpdateArguments {
  int batch_size = 0;
  int dim        = 0;
  int width      = 4;

  SegmentList<T const> x;  ///< [batch_size, dim], segmented
  SegmentList<T>       y;  ///< [batch_size, dim], segmented; must not alias x
  T const* weight_tap_major = nullptr;
  T const* bias             = nullptr;
  Activation activation     = Activation::silu;

  ConvState<TState> conv_state;            ///< required
  int const* conv_state_indices = nullptr;  ///< [batch_size] or nullptr (slot b)
  int pad_slot_id = -1;  ///< a pad sequence writes neither output nor state
};

/// One-time weight transform, [dim, W] (fp32 or T) -> tap-major [W, dim] T.
/// Run at model load. fp32 weights are rounded to T here, once.
template <class Tin, class T>
struct ConvWeightPrepArguments {
  int dim   = 0;
  int width = 4;
  Tin const* weight           = nullptr;  ///< [dim, W], contiguous
  T*         weight_tap_major = nullptr;  ///< [W, dim], 64 B-aligned
};

}  // namespace causal_conv1d
