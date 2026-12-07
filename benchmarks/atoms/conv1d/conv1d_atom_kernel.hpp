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
  \file benchmarks/atoms/conv1d/conv1d_atom_kernel.hpp
  \brief Clean-room depthwise causal conv1d over a flat [tokens, channels] bf16
         surface, built from block2D copies plus cute::conv1d_dw.

  This is a *microbenchmark* kernel, not a drop-in replacement for a full GDN
  conv front-end. It deliberately implements only the part the atom is meant to make
  fast, so instructions-per-token is attributable:

    y[t, c] = act( sum_{i < W} x_padded[t + i, c] * w[i, c] + bias[c] )

  All three tensors are bf16 and all three copies are XE_LOAD_2D/XE_STORE_2D
  with Bits == 32 and AtomWidth == 16, i.e. 16 dwords == 32 bf16 channels per
  message. Two reasons:

    - XE_Copy_Op_2D_Base asserts Bits * Width <= 8 * 64, so 32 bf16 channels is
      the per-message ceiling either way; d32 reaches it in 16 dwords, as the
      FMHA epilogue's stores do (mha_fwd_epilogue.hpp).
    - Using the same Bits/Width for src, wgt and dst makes all three fragments
      agree on which lane holds which channel. cute::conv1d_dw static_asserts
      that agreement (Conv1dFragmentMap::rows_agree + conv1d_slots_agree), so a
      mismatch here would be a compile error rather than silently convolving a
      channel against another channel's taps.

  32 bf16 channels across 16 lanes is 2 channels per work-item, so ChanPerLane
  is pinned at 2 per message. `BlocksPerSg` is how a subgroup takes on more
  channels: it issues that many independent messages and atom calls, which is
  the practically equivalent knob and keeps each message at the hardware
  ceiling.

  No prefetch. A prefetch only pays inside a loop, and this kernel is a single
  pass: one work-group handles exactly one token tile, so the tile it would
  prefetch belongs to a different work-group.
*/

#pragma once

#include <iostream>
#include <type_traits>

#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/convolution/conv1d.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>

#include "cutlass/cutlass.h"
// EventManager: GPU_Clock sums the profiling intervals of the events registered
// here, so a launch that does not register is timed as 0 ms. See
// conv1d_atom_launch().
#include "cutlass/util/sycl_event_manager.hpp"

namespace cutlass::benchmark::conv1d {

using namespace cute;

/// Compile-time tile shape. Everything derived is a static constant so a bad
/// combination is a static_assert in the copy atoms, not a runtime surprise.
template <int Width_, int PosPerTile_, int BlocksPerSg_, int SgPerWg_>
struct Conv1dTileShape {
  static constexpr int kWidth       = Width_;
  static constexpr int kPosPerTile  = PosPerTile_;
  static constexpr int kBlocksPerSg = BlocksPerSg_;
  static constexpr int kSgPerWg     = SgPerWg_;

  /// bf16 channels one d32 block2D message carries: 16 dwords x 2 bf16.
  static constexpr int kChanPerBlock = 32;
  static constexpr int kChanPerSg    = kChanPerBlock * kBlocksPerSg;
  static constexpr int kChanPerWg    = kChanPerSg * kSgPerWg;

  /// Rows of the padded surface one tile reads: the tile plus its W - 1 halo.
  static constexpr int kSrcRows = kPosPerTile + kWidth - 1;

  static constexpr int kLanesPerWg = kSgPerWg * intel::sg_size;

  static_assert(kWidth >= 2, "Width 1 is not a convolution");
  // XE_STORE_2D asserts Height <= 8; spelling it here names the real cause.
  static_assert(kPosPerTile >= 1 && kPosPerTile <= 8,
    "PosPerTile is capped at 8 by the block2D store height limit");
  static_assert(kSrcRows <= 32, "block2D load height limit is 32 rows");
  static_assert(kBlocksPerSg >= 1 && kBlocksPerSg <= 4, "BlocksPerSg out of range");
};

namespace detail {

template <class...> class Conv1dAtomKernelName;

/// SiLU with the native exp (fp32), as in the vendored conv kernels of example 57,
/// so the row is not slowed by a more precise transcendental.
CUTE_HOST_DEVICE float silu(float v) {   // CUTE_HOST_DEVICE already implies inline
  return v / (1.0f + sycl::native::exp(-v));
}

} // namespace detail

/// One work-group == one token tile x kChanPerWg channels. No SLM, no barrier:
/// depthwise never mixes channels and the halo is already in the surface, so
/// subgroups within a work-group are independent and the work-group size is
/// purely a grid-shaping knob.
///
/// `apply_act` is a runtime flag rather than a template parameter on purpose:
/// it is work-group-uniform, so templating it would double the AOT instantiation
/// count for no structural gain.
template <class T, class Cfg>
void conv1d_atom_kernel(T const* x_padded,      // [(W-1) + num_tokens, conv_dim]
                        T const* w_tap_major,   // [W, conv_dim]
                        T*       y,             // [num_tokens, conv_dim]
                        int num_tokens,
                        int conv_dim,
                        int apply_act)
{
  constexpr int kW    = Cfg::kWidth;
  constexpr int kTok  = Cfg::kPosPerTile;
  constexpr int kRows = Cfg::kSrcRows;
  constexpr int kCPB  = Cfg::kChanPerBlock;

  const int lane     = int(ThreadIdxX()) % intel::sg_size;
  const int sg_id    = int(ThreadIdxX()) / intel::sg_size;
  const int chan_wg  = int(BlockIdxX());
  const int tok_tile = int(BlockIdxY());

  const int src_rows_total = (kW - 1) + num_tokens;

  // Row-major (rows, channels): the channel mode is the stride-1 (x) mode, the
  // token mode is the dynamic-stride (y) mode, which is what make_block_2d_copy
  // infers via find_x_mode/find_y_mode.
  Tensor mX = make_tensor(make_gmem_ptr(x_padded),
                          make_layout(make_shape(src_rows_total, conv_dim),
                                      make_stride(conv_dim, _1{})));
  Tensor mW = make_tensor(make_gmem_ptr(w_tap_major),
                          make_layout(make_shape(Int<kW>{}, conv_dim),
                                      make_stride(conv_dim, _1{})));
  Tensor mY = make_tensor(make_gmem_ptr(y),
                          make_layout(make_shape(num_tokens, conv_dim),
                                      make_stride(conv_dim, _1{})));

  auto copy_x = make_block_2d_copy(XE_LOAD_2D <32, kRows, 16>{}, mX);
  auto copy_w = make_block_2d_copy(XE_LOAD_2D <32, kW,   16>{}, mW);
  auto copy_y = make_block_2d_copy(XE_STORE_2D<32, kTok, 16>{}, mY);

  auto thr_x = copy_x.get_slice(lane);
  auto thr_w = copy_w.get_slice(lane);
  auto thr_y = copy_y.get_slice(lane);

  /* Shift the token origin instead of tiling by it. local_tile steps by the tile
   * extent, but consecutive windows overlap by W - 1 rows, so the row tiling has
   * to come from domain_offset -- the same trick collective/moe_mainloop.hpp uses to
   * start its M tiling at an arbitrary row. On the padded surface, row
   * tok_tile * kTok is exactly the oldest row output token tok_tile * kTok needs. */
  Tensor cX = domain_offset(make_coord(tok_tile * kTok, 0), make_identity_tensor(mX.shape()));
  Tensor cW = make_identity_tensor(mW.shape());
  Tensor cY = domain_offset(make_coord(tok_tile * kTok, 0), make_identity_tensor(mY.shape()));

  // Channel block index, in units of kChanPerBlock. Compile-time unrolled so
  // the per-block payloads are independent and can be issued back to back.
  const int blk_base = chan_wg * (Cfg::kChanPerWg / kCPB) + sg_id * Cfg::kBlocksPerSg;

  CUTE_UNROLL
  for (int b = 0; b < Cfg::kBlocksPerSg; ++b) {
    const int blk = blk_base + b;

    Tensor gX = local_tile(cX, Shape<Int<kRows>, Int<kCPB>>{}, make_coord(_0{}, blk));
    Tensor gW = local_tile(cW, Shape<Int<kW>,    Int<kCPB>>{}, make_coord(_0{}, blk));
    Tensor gY = local_tile(cY, Shape<Int<kTok>,  Int<kCPB>>{}, make_coord(_0{}, blk));

    auto tXgX = thr_x.partition_S(gX);
    auto tWgW = thr_w.partition_S(gW);
    auto tYgY = thr_y.partition_D(gY);

    auto tXrX = thr_x.partition_sg_fragment_D(gX);
    auto tWrW = thr_w.partition_sg_fragment_D(gW);
    auto tYrY = thr_y.partition_sg_fragment_S(gY);

    copy(copy_x, tXgX, tXrX);
    copy(copy_w, tWgW, tWrW);

    // The atom: (kTok + W - 1, 32) x (W, 32) -> (kTok, 32), fp32 accumulation,
    // converted back to bf16 on the way into tYrY.
    conv1d_dw(tXrX, tWrW, tYrY);

    /* Activation, in fp32 on the way out. Folded here rather than into the atom
     * because cute::conv1d_dw has no activation hook yet; when it grows one (the
     * plan's optional silu fold) this loop is what moves into it.
     *
     * Element-wise, so it needs no channel index -- which is exactly why the
     * bias is absent (see the file header). */
    if (apply_act != 0) {
      /* Indexed through tYrY directly, NOT through a copy of tYrY.tensor().
       *
       * `SubgroupTensor::tensor()` is const-qualified and returns `Tensor
       * const&`, so `auto frag = tYrY.tensor()` deduces a by-value Tensor: for a
       * register-backed fragment that copies the values, every write below lands
       * on the copy, and the activation is computed and then discarded. The
       * kernel then stores the raw pre-activation convolution result.
       */
    
      constexpr int kVals = 2 * kTok;
      static_assert(kVals == cosize_v<typename decltype(tYrY)::layout_type>,
        "activation loop and the dst fragment disagree on the value count");
      CUTE_UNROLL
      for (int v = 0; v < kVals; ++v) {
        tYrY(v) = static_cast<T>(detail::silu(float(tYrY(v))));
      }
    }

    copy(copy_y, tYrY, tYgY);
  }
}


/// Asynchronous launch on `queue`. Caller waits.
template <class T, class Cfg>
inline cutlass::Status conv1d_atom_launch(sycl::queue& queue,
                                          T const* x_padded,
                                          T const* w_tap_major,
                                          T*       y,
                                          int num_tokens,
                                          int conv_dim,
                                          bool apply_act) {
  using namespace compat::experimental;

  const int chan_wgs = conv_dim   / Cfg::kChanPerWg;
  const int tok_wgs  = num_tokens / Cfg::kPosPerTile;

  auto policy = launch_policy{
      compat::dim3(chan_wgs, tok_wgs),
      compat::dim3(Cfg::kLanesPerWg),
      kernel_properties{sycl_exp::sub_group_size<intel::sg_size>}};

  /* The returned event must be registered, not discarded.
   *
   * GPU_Clock/SYCLTimer do not time a queue -- they record a begin and an end
   * index into the EventManager singleton and sum the profiling intervals of the
   * events registered between them (sycl_event_manager.hpp:137-150). An
   * unregistered submit leaves that window empty, the sum loop runs zero times,
   * and `milliseconds()` returns exactly 0.0f. That is not a small error: it is
   * indistinguishable from an interceptor zeroing the timestamps, so the row
   * reports timing_valid=0 and every derived rate is cleared.
   *
   * compat::launch only returns the event; registration is the caller's job. */
  auto ev = launch<conv1d_atom_kernel<T, Cfg>, detail::Conv1dAtomKernelName<T, Cfg>>(
      policy, queue, x_padded, w_tap_major, y, num_tokens, conv_dim,
      apply_act ? 1 : 0);
  EventManager::getInstance().addEvent(ev);

  return cutlass::Status::kSuccess;
}

// ---------------------------------------------------------------------------
// Runtime -> compile-time dispatch
//
// One AOT instantiation per (Width, PosPerTile, BlocksPerSg) so a config row can
// select the tile shape without a rebuild. SgPerWg is pinned at kSgPerWgFixed:
// the subgroups in a work-group are fully independent here (no SLM, no barrier),
// so it only shapes the grid, and leaving it free would multiply the device image
// for a knob with no arithmetic effect.
// ---------------------------------------------------------------------------

constexpr int kSgPerWgFixed = 8;   // 128 lanes per work-group

template <class T, int Width, int PosPerTile, int BlocksPerSg, class... Args>
inline cutlass::Status conv1d_atom_launch_cfg(Args&&... args) {
  using Cfg = Conv1dTileShape<Width, PosPerTile, BlocksPerSg, kSgPerWgFixed>;
  return conv1d_atom_launch<T, Cfg>(static_cast<Args&&>(args)...);
}

template <class T, int Width, int PosPerTile, class... Args>
inline cutlass::Status conv1d_atom_dispatch_blocks(int blocks_per_sg, Args&&... args) {
  switch (blocks_per_sg) {
    case 1: return conv1d_atom_launch_cfg<T, Width, PosPerTile, 1>(static_cast<Args&&>(args)...);
    case 2: return conv1d_atom_launch_cfg<T, Width, PosPerTile, 2>(static_cast<Args&&>(args)...);
    default: return cutlass::Status::kErrorInvalidProblem;
  }
}

template <class T, int Width, class... Args>
inline cutlass::Status conv1d_atom_dispatch_pos(int pos_per_tile, int blocks_per_sg, Args&&... args) {
  switch (pos_per_tile) {
    case 1: return conv1d_atom_dispatch_blocks<T, Width, 1>(blocks_per_sg, static_cast<Args&&>(args)...);
    case 2: return conv1d_atom_dispatch_blocks<T, Width, 2>(blocks_per_sg, static_cast<Args&&>(args)...);
    case 4: return conv1d_atom_dispatch_blocks<T, Width, 4>(blocks_per_sg, static_cast<Args&&>(args)...);
    case 8: return conv1d_atom_dispatch_blocks<T, Width, 8>(blocks_per_sg, static_cast<Args&&>(args)...);
    default: return cutlass::Status::kErrorInvalidProblem;
  }
}

/// Full runtime entry point. Returns kErrorInvalidProblem for any (width,
/// pos_per_tile, blocks_per_sg) triple that was not instantiated, which the
/// options parser rejects first so a row fails at registration rather than in
/// the timed loop.
template <class T, class... Args>
inline cutlass::Status conv1d_atom_dispatch(int width, int pos_per_tile, int blocks_per_sg,
                                            Args&&... args) {
  switch (width) {
    case 2: return conv1d_atom_dispatch_pos<T, 2>(pos_per_tile, blocks_per_sg, static_cast<Args&&>(args)...);
    case 4: return conv1d_atom_dispatch_pos<T, 4>(pos_per_tile, blocks_per_sg, static_cast<Args&&>(args)...);
    case 8: return conv1d_atom_dispatch_pos<T, 8>(pos_per_tile, blocks_per_sg, static_cast<Args&&>(args)...);
    default: return cutlass::Status::kErrorInvalidProblem;
  }
}

/// Channels per work-group for a given blocks_per_sg.
inline int atom_chan_per_wg(int blocks_per_sg) {
  return 32 * blocks_per_sg * kSgPerWgFixed;
}

/// Host-side shape validation, so a bad row is rejected with a reason instead of
/// launching something wrong.
///
/// Both divisibility conditions are real: a channel remainder would drop a tail
/// channel (the copies are not predicated in the channel direction here), and a
/// token remainder would make the last tile read past the padded surface.
inline bool conv1d_atom_shape_ok(int num_tokens, int conv_dim,
                                 int width, int pos_per_tile, int blocks_per_sg,
                                 char const* prefix) {
  bool ok = true;
  if (num_tokens <= 0 || conv_dim <= 0) {
    std::cerr << prefix << "Error: num_tokens and conv_dim must be positive\n";
    ok = false;
  }
  if (width != 2 && width != 4 && width != 8) {
    std::cerr << prefix << "Error: --conv_width=" << width
              << " has no atom instantiation; built for 2, 4 and 8\n";
    ok = false;
  }
  if (pos_per_tile != 1 && pos_per_tile != 2 && pos_per_tile != 4 && pos_per_tile != 8) {
    std::cerr << prefix << "Error: --pos_per_tile=" << pos_per_tile
              << " has no atom instantiation; built for 1, 2, 4 and 8 (8 is the "
                 "block2D store height limit)\n";
    ok = false;
  }
  if (blocks_per_sg != 1 && blocks_per_sg != 2) {
    std::cerr << prefix << "Error: --blocks_per_sg=" << blocks_per_sg
              << " has no atom instantiation; built for 1 and 2\n";
    ok = false;
  }
  if (!ok) return false;

  const int chan_per_wg = atom_chan_per_wg(blocks_per_sg);
  if (conv_dim % chan_per_wg != 0) {
    std::cerr << prefix << "Error: conv_dim (" << conv_dim
              << ") must be a multiple of channels-per-work-group (" << chan_per_wg
              << " = 32 * blocks_per_sg " << blocks_per_sg
              << " * sg_per_wg " << kSgPerWgFixed << ")\n";
    ok = false;
  }
  if (num_tokens % pos_per_tile != 0) {
    std::cerr << prefix << "Error: num_tokens (" << num_tokens
              << ") must be a multiple of --pos_per_tile (" << pos_per_tile << ")\n";
    ok = false;
  }
  return ok;
}

} // namespace cutlass::benchmark::conv1d
