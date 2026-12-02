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
/*! \file
    \brief Depthwise causal 1-D convolution over register-resident SubgroupTensors.

    `cute::conv1d_dw(src, wgt, dst)` convolves a tile of consecutive token rows
    against a per-channel `Width`-tap filter, entirely in registers:

        dst(t, c) = sum_{i < Width} src(t + i, c) * wgt(i, c)

    `src` must already carry the `Width - 1` halo rows that precede the tile, so
    row `t` of `src` is the oldest token contributing to output `t` and row
    `t + Width - 1` is the current token.  That makes tap `Width - 1` the one
    that multiplies the current token, matching the usual PyTorch/vLLM
    causal-conv1d convention.

    All three shapes are deduced from the tensors' TV layouts:

        src : (PosPerTile + Width - 1, Channels)
        wgt : (Width,                  Channels)
        dst : (PosPerTile,             Channels)

    Global memory access is deliberately *not* part of this verb.  Filling `src`
    (including the halo and the first-tile merge from a conv state) and draining
    `dst` is the caller's job, built from the block2D copy atoms in
    cute/atom/copy_traits_xe_2d.hpp.
*/

#pragma once

#include <cute/config.hpp>
#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/atom/conv_atom.hpp>

#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

namespace cute {

namespace detail {

//////////////////////////////////////////////////////////////////////////////
/// Conv1dFragmentMap — maps the atom's canonical (row, channel-slot) order onto
/// a fragment's own value indices.
///
/// The atom wants a flat channel-minor array; a block2D fragment numbers its
/// values however its copy atom happens to. Rather than assume the two agree,
/// read the correspondence off the TV layout, which is the same thing
/// quantize_block_wise() does with `tv_layout(0, v)`.
///
/// `v_of[r * ChanPerLane + s]` is the value index holding logical row `r`,
/// channel slot `s`; `col_of[...]` is that slot's logical channel. Both are
/// compile-time constants, so the gather they drive is register renaming rather
/// than data movement.
///
/// A "channel slot" is a position within the row, not an absolute channel. That
/// is enough for a depthwise convolution, which never mixes channels -- all it
/// needs is that slot `s` means the same channel in every row and in all three
/// tensors. `rows_agree()` checks the first half and `slots_agree()` the second,
/// both as static_asserts in the verb below.
//////////////////////////////////////////////////////////////////////////////
template <class TVLayout, int NumValues, int Rows, int ChanPerLane>
struct Conv1dFragmentMap
{
  static_assert(NumValues == Rows * ChanPerLane,
    "Fragment value count must be exactly Rows * ChanPerLane");

  int v_of[Rows * ChanPerLane];
  int col_of[Rows * ChanPerLane];

  CUTE_HOST_DEVICE constexpr
  Conv1dFragmentMap() : v_of{}, col_of{}
  {
    /* A fragment TV layout is not necessarily rank 2. The block2D partitioners
     * append trailing iteration modes -- `partition_sg_fragment_D` on a
     * single-tile fragment hands back (T, V..., (1,1)) -- and `crd2idx` treats a
     * coord whose rank differs from the shape's as a hard error, not as a
     * partial coord. Fold everything above the thread mode into one value mode
     * so the (thread, value) indexing below is rank-correct for any of them;
     * `v` already enumerates exactly that grouped mode linearly. */
    auto tv = group<1, decltype(rank(TVLayout{}))::value>(TVLayout{});

    int next_slot[Rows] = {};
    for (int v = 0; v < NumValues; ++v) {
      auto coord = tv(0, C<0>{} + v);
      int r = int(get<0>(coord));
      int s = next_slot[r]++;
      v_of  [r * ChanPerLane + s] = v;
      col_of[r * ChanPerLane + s] = int(get<1>(coord));
    }
  }

  // Every row must present the same channels in the same slot order, or slot `s`
  // would name different channels in different rows and the tap sum would mix
  // channels.
  CUTE_HOST_DEVICE constexpr bool rows_agree() const
  {
    for (int r = 1; r < Rows; ++r) {
      for (int s = 0; s < ChanPerLane; ++s) {
        if (col_of[s] != col_of[r * ChanPerLane + s]) { return false; }
      }
    }
    return true;
  }

  // Row 0's slot-to-channel mapping, for cross-tensor comparison.
  CUTE_HOST_DEVICE constexpr int col_at(int s) const { return col_of[s]; }
};

// src / wgt / dst must agree on what slot `s` means, or the weights would be
// applied to the wrong channels -- a silently wrong result, not a failure.
template <class MapA, class MapB>
CUTE_HOST_DEVICE constexpr bool
conv1d_slots_agree(MapA const& a, MapB const& b, int chan_per_lane)
{
  for (int s = 0; s < chan_per_lane; ++s) {
    if (a.col_at(s) != b.col_at(s)) { return false; }
  }
  return true;
}

} // end namespace detail

//////////////////////////////////////////////////////////////////////////////
/// conv1d_dw_impl — Xe path. Hands the canonical fragments to the arch atom.
//////////////////////////////////////////////////////////////////////////////
template <class ElementIn, int Width, int PosPerTile, int ChanPerLane>
CUTE_HOST_DEVICE
void conv1d_dw_impl(
  Conv1DDispatchXeMad const&,
  ElementIn const* src,
  ElementIn const* wgt,
  float* dst)
{
  using Atom = Xe_Conv1D_Dw<ElementIn, float, Width, PosPerTile, ChanPerLane>;
  Atom::conv1d_dw(src, wgt, dst);
}

//////////////////////////////////////////////////////////////////////////////
/// conv1d_dw_impl — portable fallback. Same arithmetic, written out here rather
/// than in an arch header so that a non-Xe host build (and the host-side
/// reference in the unit test) has a path that pulls in nothing target-specific.
//////////////////////////////////////////////////////////////////////////////
template <class ElementIn, int Width, int PosPerTile, int ChanPerLane>
CUTE_HOST_DEVICE
void conv1d_dw_impl(
  Conv1DDispatchGeneric const&,
  ElementIn const* src,
  ElementIn const* wgt,
  float* dst)
{
  CUTE_UNROLL
  for (int t = 0; t < PosPerTile; ++t) {
    CUTE_UNROLL
    for (int c = 0; c < ChanPerLane; ++c) {
      float acc = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < Width; ++i) {
        acc += static_cast<float>(src[(t + i) * ChanPerLane + c]) *
               static_cast<float>(wgt[i * ChanPerLane + c]);
      }
      dst[t * ChanPerLane + c] = acc;
    }
  }
}

//////////////////////////////////////////////////////////////////////////////
/// conv1d_dw — public API.
///
/// @param src  (PosPerTile + Width - 1, Channels) halo'd input window, oldest
///             row first. The caller owns the halo.
/// @param wgt  (Width, Channels) per-channel taps, tap-major. Note this is the
///             *transpose* of the usual model `conv_weight` memory layout
///             (`[conv_dim, conv_width]`), which is channel-major / tap-minor.
/// @param dst  (PosPerTile, Channels) output. Accumulation is always fp32;
///             the result is converted to `dst`'s element type on the way out,
///             so a bf16 `dst` (for the d32-over-bf16 store) works directly.
//////////////////////////////////////////////////////////////////////////////
template <class SrcEngine, class SrcLayout, class SrcTVLayout,
          class WgtEngine, class WgtLayout, class WgtTVLayout,
          class DstEngine, class DstLayout, class DstTVLayout>
CUTE_HOST_DEVICE
void conv1d_dw(
  SubgroupTensor<SrcEngine, SrcLayout, SrcTVLayout> const& src,
  SubgroupTensor<WgtEngine, WgtLayout, WgtTVLayout> const& wgt,
  SubgroupTensor<DstEngine, DstLayout, DstTVLayout>& dst)
{
  using ElementIn  = typename SrcEngine::element_type;
  using ElementWgt = typename WgtEngine::element_type;
  using ElementDst = typename DstEngine::element_type;

  static_assert(is_same_v<ElementIn, ElementWgt>,
    "conv1d_dw: input and weight element types must match");

  // ---------- Shapes, all deduced from the TV layouts ----------
  constexpr auto src_shape = atuple_coshape(SrcTVLayout{});
  constexpr auto wgt_shape = atuple_coshape(WgtTVLayout{});
  constexpr auto dst_shape = atuple_coshape(DstTVLayout{});

  constexpr int kSrcRows    = get<0>(src_shape);
  constexpr int kWidth      = get<0>(wgt_shape);
  constexpr int kPosPerTile = get<0>(dst_shape);
  constexpr int kChannels   = get<1>(dst_shape);

  static_assert(kWidth >= 2, "conv1d_dw: Width 1 is not a convolution");
  static_assert(get<1>(src_shape) == kChannels && get<1>(wgt_shape) == kChannels,
    "conv1d_dw: src, wgt and dst must cover the same channels");
  static_assert(kSrcRows == kPosPerTile + kWidth - 1,
    "conv1d_dw: src must carry Width - 1 halo rows above PosPerTile outputs; "
    "expected src rows == PosPerTile + Width - 1");

  constexpr int kNumSrcValues = cosize_v<SrcLayout>;
  constexpr int kNumWgtValues = cosize_v<WgtLayout>;
  constexpr int kNumDstValues = cosize_v<DstLayout>;

  static_assert(kNumDstValues % kPosPerTile == 0,
    "conv1d_dw: dst fragment must hold whole channel slots per row");
  constexpr int kChanPerLane = kNumDstValues / kPosPerTile;

  static_assert(kNumSrcValues == kSrcRows * kChanPerLane,
    "conv1d_dw: src and dst fragments must agree on channels per work-item");
  static_assert(kNumWgtValues == kWidth * kChanPerLane,
    "conv1d_dw: wgt and dst fragments must agree on channels per work-item");

  // ---------- Value-index maps, and the checks that make them safe ----------
  constexpr detail::Conv1dFragmentMap<SrcTVLayout, kNumSrcValues, kSrcRows,    kChanPerLane> src_map{};
  constexpr detail::Conv1dFragmentMap<WgtTVLayout, kNumWgtValues, kWidth,      kChanPerLane> wgt_map{};
  constexpr detail::Conv1dFragmentMap<DstTVLayout, kNumDstValues, kPosPerTile, kChanPerLane> dst_map{};

  static_assert(src_map.rows_agree(),
    "conv1d_dw: src rows must present the same channels in the same order "
    "(the TV layout's thread mode must map only to the channel dimension)");
  static_assert(wgt_map.rows_agree(), "conv1d_dw: wgt taps must present the same channels per row");
  static_assert(dst_map.rows_agree(), "conv1d_dw: dst rows must present the same channels per row");
  static_assert(detail::conv1d_slots_agree(src_map, wgt_map, kChanPerLane),
    "conv1d_dw: src and wgt disagree on which channel each slot holds");
  static_assert(detail::conv1d_slots_agree(src_map, dst_map, kChanPerLane),
    "conv1d_dw: src and dst disagree on which channel each slot holds");

  // ---------- Gather into the atom's canonical channel-minor order ----------
  // The loop index must be a compile-time constant, not merely a constant after
  // unrolling: `v_of` is a constexpr array, and a runtime index into one is
  // register-indirect addressing. `for_each(make_seq<N>{}, ...)` makes the
  // index an integral constant, so the gather is pure register renaming and
  // folds away entirely when a fragment is already channel-minor.
  ElementIn src_frag[kSrcRows * kChanPerLane];
  ElementIn wgt_frag[kWidth * kChanPerLane];
  float     dst_frag[kPosPerTile * kChanPerLane];

  for_each(make_seq<kSrcRows * kChanPerLane>{}, [&](auto i) {
    src_frag[int(i)] = src.tensor()(C<src_map.v_of[int(i)]>{});
  });
  for_each(make_seq<kWidth * kChanPerLane>{}, [&](auto i) {
    wgt_frag[int(i)] = wgt.tensor()(C<wgt_map.v_of[int(i)]>{});
  });

  // ---------- Dispatch ----------
  auto impl = choose_xe_conv1d_impl<ElementIn, float, kWidth, kPosPerTile, kChanPerLane>();
  conv1d_dw_impl<ElementIn, kWidth, kPosPerTile, kChanPerLane>(
    impl, src_frag, wgt_frag, dst_frag);

  // ---------- Scatter back, converting to dst's element type ----------
  using FloatToDst = cutlass::NumericConverter<ElementDst, float,
                                               cutlass::FloatRoundStyle::round_to_nearest>;
  for_each(make_seq<kPosPerTile * kChanPerLane>{}, [&](auto i) {
    // Indexed through the Tensor base, not through `tensor()`: that accessor is
    // const-qualified and hands back a `Tensor const&`, so a write through it
    // resolves to bfloat16_t's assignment operator on a const object. `dst` is a
    // non-const SubgroupTensor&, and SubgroupTensor derives publicly from
    // Tensor, so the inherited operator() gives a writable reference.
    dst(C<dst_map.v_of[int(i)]>{}) = FloatToDst{}(dst_frag[int(i)]);
  });
}

} // end namespace cute
