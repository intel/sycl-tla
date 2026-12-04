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

#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>

#include <cutlass/numeric_types.h>

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
#define CUTE_ARCH_CONV_XE_ENABLED
#endif

namespace cute {

//////////////////////////////////////////////////////////////////////////////
// Xe_Conv1D_Dw -- depthwise (per-channel) causal 1-D convolution atom.
//
// One call convolves `PosPerTile` consecutive output positions for
// `ChanPerLane` channels, all of which already live in this work-item's
// registers.  The convolution is depthwise, so there is no cross-lane and no
// cross-channel reduction: each output is a Width-tap dot product against
// Width consecutive input rows of the *same* channel.  That absence of a
// shared reduction is why this is a MAD atom and not an MMA atom -- the
// systolic array has nothing to contribute.
//
// Fragment model.  Three flat, work-item-private arrays, all channel-minor so
// that the innermost loop is contiguous and vectorizes across `ChanPerLane`:
//
//   src[t * ChanPerLane + c]   t in [0, PosPerTile + Width - 1)   halo'd window
//   wgt[i * ChanPerLane + c]   i in [0, Width)                    tap-major
//   dst[t * ChanPerLane + c]   t in [0, PosPerTile)
//
//   dst[t][c] = sum_{i < Width} src[t + i][c] * wgt[i][c]
//
// Causality and tap order.  `src` row `t` is the *oldest* token contributing to
// output `t` and row `t + Width - 1` is the current token, which pairs with the
// last tap `wgt[Width - 1]`.  This is the same convention as PyTorch/vLLM
// causal conv1d, whose current token multiplies tap `conv_width - 1`.  Because the halo rows
// are already in `src`, the atom itself has no notion of sequence boundaries,
// initial state or padding -- supplying the correct `Width - 1` leading rows is
// the caller's job.
//
// Weight layout is the caller's job too, and it is not the memory layout.  A
// model (GDN, for one) usually stores `conv_weight` as `[conv_dim, conv_width]`,
// i.e. channel-major / tap-minor.  The atom wants the transpose (tap-major /
// channel-minor) because that is what makes the per-channel vector the
// contiguous one.  A caller loading from that layout must transpose on the way
// into the fragment -- once per tile, not once per token.
//
// The `*Registers` typedefs mirror the reorder/quantize atoms so that
// `extent`/`remove_extent` introspection works, but note this atom is *not*
// invoked through `detail::explode`: its arity is a whole tile rather than a
// fixed vector width, so the algorithm layer calls `conv1d_dw` directly.
//////////////////////////////////////////////////////////////////////////////

template <class ElementIn, class ElementAcc, int Width, int PosPerTile, int ChanPerLane>
struct Xe_Conv1D_Dw {
  using Unimplemented = void;
};

// Any input element that converts to float, accumulating in fp32.
//
// fp32 accumulation matches the fp32 host reference host_conv1d_dw in
// test/unit/cute/intel_xe/conv1d_dw.cpp; a bf16 accumulator would be a numerics change.
template <class ElementIn, int Width, int PosPerTile, int ChanPerLane>
struct Xe_Conv1D_Dw<ElementIn, float, Width, PosPerTile, ChanPerLane>
{
  static_assert(Width >= 2, "Width 1 is not a convolution");
  static_assert(PosPerTile >= 1, "PosPerTile must be positive");
  static_assert(ChanPerLane >= 1, "ChanPerLane must be positive");

  static constexpr int kSrcRows = PosPerTile + Width - 1;
  static constexpr int kNumSrc = kSrcRows * ChanPerLane;
  static constexpr int kNumWeight = Width * ChanPerLane;
  static constexpr int kNumDst = PosPerTile * ChanPerLane;

  using ElementSrc = ElementIn;
  using ElementWeight = ElementIn;
  using ElementDst = float;

  using SRegisters = ElementIn[kNumSrc];
  using WRegisters = ElementIn[kNumWeight];
  using DRegisters = float[kNumDst];

  CUTE_HOST_DEVICE static void
  conv1d_dw(ElementIn const* src, ElementIn const* wgt, float* dst)
  {
    // Tap 0 initializes the accumulator rather than adding into a zeroed one:
    // (PosPerTile * ChanPerLane) `mul` plus (Width - 1) * PosPerTile *
    // ChanPerLane `mad`, with no separate zero-fill.
    CUTE_UNROLL
    for (int t = 0; t < PosPerTile; ++t) {
      CUTE_UNROLL
      for (int c = 0; c < ChanPerLane; ++c) {
        float acc = static_cast<float>(src[t * ChanPerLane + c]) *
                    static_cast<float>(wgt[c]);
        CUTE_UNROLL
        for (int i = 1; i < Width; ++i) {
          acc += static_cast<float>(src[(t + i) * ChanPerLane + c]) *
                 static_cast<float>(wgt[i * ChanPerLane + c]);
        }
        dst[t * ChanPerLane + c] = acc;
      }
    }
  }
};

} // end namespace cute
