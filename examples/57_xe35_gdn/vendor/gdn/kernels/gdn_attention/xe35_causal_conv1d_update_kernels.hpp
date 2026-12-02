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
#include <cute/tensor.hpp>
#include <cute/tensor_sg.hpp>
#include <cute/convolution/conv1d.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_update.hpp"

/* Prefill's block constants, channel map, validation predicates and (through
 * the common header) conv_act_apply / eps / sub_group_size, shared so a decode
 * step stays bit-identical with the prefill it continues. */
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"

/*
  Device kernels for the single-token (decode) causal conv1d state update,
         on cute::conv1d_dw.

  One submit, in one of two shapes chosen by GDNConvUpdateArguments::
  apply_qkv_split:

    conv_update_split_kernel  -- one work-group per (sequence, k_head), its
      sub-groups walking that k-head's [q | k | v] channel group 32 channels at
      a time. Same block walk and the same channel map (conv_map_channel) as
      prefill's conv_qkv_tiled_kernel, so the optional q/k L2 norm reduces in the
      same order and the outputs land in the chunk kernel's q/k/v layout.
    conv_update_plain_kernel  -- one sub-group per (sequence, 32-channel block),
      the plain FlashInfer [batch, dim] -> [batch, dim] form. No head structure,
      so no L2 norm.

  Both delegate one channel block to conv_update_block(): block2D loads of the
  state taps, the new sample, the tap-major weights and the bias; the window
  assembled in registers; cute::conv1d_dw with PosPerTile == 1; and the pool
  rolled forward in place with one block2D store. Prefill leaves the last `taps`
  conv inputs in the pool with tap 0 oldest; the window here reads them in that
  order, and the atom's accumulation order is prefill's, so a sequence's outputs
  and state are bit-identical whichever path its tokens took.

  Ported from the decode branch of vllm-xpu-kernels
  csrc/xpu/gdn_attn/causal_conv1d.hpp. The pool is updated in place because a
  single-token sequence owns its slot outright (prefill cannot: see
  conv_commit_state_direct_kernel). Multi-token (MTP) updates are not supported.

  Placed in namespace gdn::detail; driven by conv_update_kernel_launcher()
  which is exposed through xe35_causal_conv1d_update_kernels.hpp.
*/

namespace gdn::detail {

/// Channels one lane holds per 32-channel block: d32 over bf16 carries 2.
static constexpr int kConvUpdateChanPerLane = kConvChanPerBlock / sub_group_size;

/* ---------------------------------------------------------------------------
 * One 32-channel block of one decode sequence.
 *
 *   win     = [ state[0] .. state[taps-1], x ]          (oldest -> newest)
 *   vals    = act( conv1d_dw(win, w) + bias )
 *   state[] = win[1 .. taps]                            (rolled forward by one)
 *
 * DoCompute / DoStore split the block the same way prefill's process_block does,
 * so the fused norm can hold a q/k block's values until its scale is known.
 * `vals` is in logical channel-slot order, not fragment value order.
 *
 * The roll is in place with no barrier: every window element is in registers
 * before the store issues, and the slot belongs to exactly one work-group.
 * ------------------------------------------------------------------------- */
template <typename T, int Width, bool DoCompute, bool DoStore>
CUTE_DEVICE void conv_update_block(
    int lane, const T* x, int batch_size, int x_row_elems, int b, int src_chan,
    const T* w_tap_major, const T* conv_bias, int conv_dim,
    T* state_slot, int conv_state_stride_tap, int conv_chan, ConvAct activation,
    T* out, int out_row_elems, int out_col,
    float (&vals)[kConvUpdateChanPerLane]) {
  using namespace cute;

  constexpr int kW    = Width;
  constexpr int kTaps = kW - 1;
  constexpr int kCPB  = kConvChanPerBlock;
  constexpr int kCPL  = kConvUpdateChanPerLane;

  Tensor mY = make_tensor(make_gmem_ptr(out),
                          make_layout(make_shape(batch_size, out_row_elems),
                                      make_stride(out_row_elems, _1{})));
  auto copy_y = make_block_2d_copy(XE_STORE_2D<32, 1, 16>{}, mY);
  auto thr_y  = copy_y.get_slice(lane);
  Tensor cY = domain_offset(make_coord(b, 0), make_identity_tensor(mY.shape()));
  Tensor gY = local_tile(cY, Shape<_1, Int<kCPB>>{}, make_coord(_0{}, out_col / kCPB));
  auto tYgY = thr_y.partition_D(gY);
  auto tYrY = thr_y.partition_sg_fragment_S(gY);

  using DstTV = decltype(tYrY.tv_layout());
  static_assert(cosize_v<typename decltype(tYrY)::layout_type> == kCPL,
    "the destination fragment is not 1 row x kCPL channels");
  constexpr ::cute::detail::Conv1dFragmentMap<DstTV, kCPL, 1, kCPL> dmap{};

  if constexpr (DoCompute) {
    Tensor mX = make_tensor(make_gmem_ptr(x),
                            make_layout(make_shape(batch_size, x_row_elems),
                                        make_stride(x_row_elems, _1{})));
    Tensor mW = make_tensor(make_gmem_ptr(w_tap_major),
                            make_layout(make_shape(Int<kW>{}, conv_dim),
                                        make_stride(conv_dim, _1{})));
    Tensor mB = make_tensor(make_gmem_ptr(conv_bias),
                            make_layout(make_shape(_1{}, conv_dim),
                                        make_stride(conv_dim, _1{})));
    Tensor mS = make_tensor(make_gmem_ptr(state_slot),
                            make_layout(make_shape(Int<kTaps>{}, conv_dim),
                                        make_stride(conv_state_stride_tap, _1{})));

    auto copy_x = make_block_2d_copy(XE_LOAD_2D <32, 1,     16>{}, mX);
    auto copy_w = make_block_2d_copy(XE_LOAD_2D <32, kW,    16>{}, mW);
    auto copy_b = make_block_2d_copy(XE_LOAD_2D <32, 1,     16>{}, mB);
    auto copy_s = make_block_2d_copy(XE_LOAD_2D <32, kTaps, 16>{}, mS);
    auto copy_r = make_block_2d_copy(XE_STORE_2D<32, kTaps, 16>{}, mS);

    auto thr_x = copy_x.get_slice(lane);
    auto thr_w = copy_w.get_slice(lane);
    auto thr_b = copy_b.get_slice(lane);
    auto thr_s = copy_s.get_slice(lane);
    auto thr_r = copy_r.get_slice(lane);

    Tensor cX = domain_offset(make_coord(b, 0), make_identity_tensor(mX.shape()));
    Tensor gX = local_tile(cX, Shape<_1, Int<kCPB>>{}, make_coord(_0{}, src_chan / kCPB));
    Tensor gW = local_tile(make_identity_tensor(mW.shape()), Shape<Int<kW>, Int<kCPB>>{},
                           make_coord(_0{}, conv_chan / kCPB));
    Tensor gB = local_tile(make_identity_tensor(mB.shape()), Shape<_1, Int<kCPB>>{},
                           make_coord(_0{}, conv_chan / kCPB));
    Tensor gS = local_tile(make_identity_tensor(mS.shape()), Shape<Int<kTaps>, Int<kCPB>>{},
                           make_coord(_0{}, conv_chan / kCPB));

    auto tXrX = thr_x.partition_sg_fragment_D(gX);
    auto tWrW = thr_w.partition_sg_fragment_D(gW);
    auto tBrB = thr_b.partition_sg_fragment_D(gB);
    auto tSrS = thr_s.partition_sg_fragment_D(gS);
    auto tRrR = thr_r.partition_sg_fragment_S(gS);
    // The window has the weights' (W, 32) shape, so it borrows their layout.
    auto win  = thr_w.partition_sg_fragment_D(gW);

    copy(copy_s, thr_s.partition_S(gS), tSrS);
    copy(copy_x, thr_x.partition_S(gX), tXrX);
    copy(copy_w, thr_w.partition_S(gW), tWrW);

    causal_conv1d::detail::roll_window<kW>(win, tSrS, tXrX, tRrR);
    causal_conv1d::detail::convolve_window(
        win, tWrW, tBrB, tYrY.tv_layout(), conv_bias != nullptr,
        activation == ConvAct::silu || activation == ConvAct::swish, vals,
        [&] { copy(copy_b, thr_b.partition_S(gB), tBrB); });
    copy(copy_r, tRrR, thr_r.partition_D(gS));
  }

  if constexpr (DoStore) {
    for_each(make_seq<kCPL>{}, [&](auto s) {
      tYrY(C<dmap.v_of[int(s)]>{}) = static_cast<T>(vals[int(s)]);
    });
    copy(copy_y, tYrY, tYgY);
  }
}

/* ---------------------------------------------------------------------------
 * Decode, GDN form: mixed_qkvz row in, split q/k/v out, optional fused norm.
 * One work-group per (sequence, k_head); prefill's block walk and norm order.
 * ------------------------------------------------------------------------- */
template <typename T, int Width, bool FuseNorm>
CUTE_DEVICE void conv_update_split_kernel(
    sycl::nd_item<2> const& item,
    const sycl::local_accessor<float, 1>& norm_slm,
    T* q, T* k, T* v, const T* x, const T* w_tap_major, const T* conv_bias,
    T* conv_state, const int conv_state_stride_slot,
    const int conv_state_stride_tap, const int* conv_state_indices,
    const ConvAct activation, const int pad_slot_id, const bool reorder_input,
    const int batch_size, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const int head_v_dim, const int sg_per_wg) {
  using namespace cute;
  constexpr int kCPB = kConvChanPerBlock;
  constexpr int kCPL = kConvUpdateChanPerLane;

  const int b      = static_cast<int>(item.get_group(0));
  const int k_head = static_cast<int>(item.get_group(1));
  const int lid    = static_cast<int>(item.get_local_id(1));
  const int lane   = lid % sub_group_size;
  const int sg_id  = lid / sub_group_size;

  /* An inactive batch entry. Unlike prefill this returns without touching the
   * output: see the pad_slot_id note on GDNConvUpdateArguments. The whole
   * work-group takes it, so the fused norm's barrier is not split. */
  const int slot = conv_state_indices ? conv_state_indices[b] : b;
  if (slot == pad_slot_id) return;

  const int q_dim = head_k_dim;
  const int v_dim = (num_v_heads / num_k_heads) * head_v_dim;
  const int blocks = (2 * q_dim + v_dim) / kCPB;
  const int x_row_elems  = num_k_heads * (2 * q_dim + 2 * v_dim);
  const int qk_row_elems = num_k_heads * head_k_dim;
  const int v_row_elems  = num_v_heads * head_v_dim;
  const int conv_dim = num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim;
  T* state_slot = conv_state + static_cast<size_t>(slot) * conv_state_stride_slot;

  auto block = [&](auto do_compute, auto do_store, int blk, float (&vals)[kCPL]) {
    const conv_chan_roles cr =
        conv_map_channel(blk * kCPB, k_head, reorder_input, num_k_heads, head_k_dim, v_dim);
    T* out = (cr.role == 0) ? q : (cr.role == 1) ? k : v;
    conv_update_block<T, Width, decltype(do_compute)::value, decltype(do_store)::value>(
        lane, x, batch_size, x_row_elems, b, cr.src_chan, w_tap_major, conv_bias,
        conv_dim, state_slot, conv_state_stride_tap, cr.conv_chan, activation, out,
        (cr.role == 2) ? v_row_elems : qk_row_elems, cr.out_col, vals);
  };

  if constexpr (!FuseNorm) {
    float vals[kCPL];
    for (int blk = sg_id; blk < blocks; blk += sg_per_wg) {
      block(true_type{}, true_type{}, blk, vals);
    }
  } else {
    // Same two-phase walk, SLM layout and summation order as prefill with kTok == 1.
    const int qk_blocks = 2 * q_dim / kCPB;
    float pend[kConvMaxQkBlkPerSg][kCPL];
    float qsq = 0.0f, ksq = 0.0f;

    for_each(make_seq<kConvMaxQkBlkPerSg>{}, [&](auto pp) {
      const int blk = sg_id + int(pp) * sg_per_wg;
      if (blk >= qk_blocks) return;
      block(true_type{}, false_type{}, blk, pend[int(pp)]);
      float p = 0.0f;
      for_each(make_seq<kCPL>{}, [&](auto s) {
        const float xv = pend[int(pp)][int(s)];
        p += xv * xv;
      });
      if ((blk * kCPB) < q_dim) { qsq += p; } else { ksq += p; }
    });

    {
      float vals[kCPL];
      for (int blk = qk_blocks + sg_id; blk < blocks; blk += sg_per_wg) {
        block(true_type{}, true_type{}, blk, vals);
      }
    }

    auto sg = item.get_sub_group();
    const float q_sg = sycl::reduce_over_group(sg, qsq, sycl::plus<float>());
    const float k_sg = sycl::reduce_over_group(sg, ksq, sycl::plus<float>());
    if (sg.get_local_linear_id() == 0) {
      norm_slm[sg_id * 2]     = q_sg;
      norm_slm[sg_id * 2 + 1] = k_sg;
    }
    sycl::group_barrier(item.get_group());

    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(head_k_dim));
    for_each(make_seq<kConvMaxQkBlkPerSg>{}, [&](auto pp) {
      const int blk = sg_id + int(pp) * sg_per_wg;
      if (blk >= qk_blocks) return;
      const bool is_q = (blk * kCPB) < q_dim;
      float total = 0.0f;
      for (int i = 0; i < sg_per_wg; ++i) {
        total += norm_slm[i * 2 + (is_q ? 0 : 1)];
      }
      const float root = sycl::sqrt(total + eps);
      for_each(make_seq<kCPL>{}, [&](auto s) {
        const float xv = pend[int(pp)][int(s)];
        pend[int(pp)][int(s)] = is_q ? (xv / root * q_scale) : (xv / root);
      });
      block(false_type{}, true_type{}, blk, pend[int(pp)]);
    });
  }
}

/* ---------------------------------------------------------------------------
 * Decode, plain FlashInfer form: [batch, conv_dim] -> [batch, conv_dim].
 * One sub-group per (sequence, 32-channel block); the channel index is the conv
 * channel directly.
 * ------------------------------------------------------------------------- */
template <typename T, int Width>
CUTE_DEVICE void conv_update_plain_kernel(
    sycl::nd_item<2> const& item, T* y, const T* x, const T* w_tap_major,
    const T* conv_bias, T* conv_state, const int conv_state_stride_slot,
    const int conv_state_stride_tap, const int* conv_state_indices,
    const ConvAct activation, const int pad_slot_id, const int batch_size,
    const int conv_dim, const int sg_per_wg) {
  const int b     = static_cast<int>(item.get_group(0));
  const int lid   = static_cast<int>(item.get_local_id(1));
  const int lane  = lid % sub_group_size;
  const int blk   = static_cast<int>(item.get_group(1)) * sg_per_wg + lid / sub_group_size;
  if (blk >= conv_dim / kConvChanPerBlock) return;  // last work-group's overhang

  const int slot = conv_state_indices ? conv_state_indices[b] : b;
  if (slot == pad_slot_id) return;

  const int chan = blk * kConvChanPerBlock;
  float vals[kConvUpdateChanPerLane];
  conv_update_block<T, Width, true, true>(
      lane, x, batch_size, conv_dim, b, chan, w_tap_major, conv_bias, conv_dim,
      conv_state + static_cast<size_t>(slot) * conv_state_stride_slot,
      conv_state_stride_tap, chan, activation, y, conv_dim, chan, vals);
}

/* ---------------------------------------------------------------------------
 * Named kernel classes -- one per submit, so a profiler can tell the decode
 * step apart from the prefill stages.
 * ------------------------------------------------------------------------- */
template <typename T, int Width, bool FuseNorm>
class ConvUpdateSplitKernel;
template <typename T, int Width>
class ConvUpdatePlainKernel;

/* ---------------------------------------------------------------------------
 * Per-stage launch entries, same contract as the stage-0 launch_stage_* family:
 * the single source of truth for this stage's grid and SLM.
 * ------------------------------------------------------------------------- */
template <typename T, int Width, bool FuseNorm, typename Props>
void launch_stage_conv_update_split(
    sycl::queue& queue, Props const& props,
    GDNConvUpdateArguments const& args) {
  const int v_dim = (args.num_v_heads / args.num_k_heads) * args.head_v_dim;
  const int sg_per_wg = conv_sg_per_wg(args.head_k_dim, v_dim);

  sycl::range<2> local(1, sg_per_wg * sub_group_size);
  sycl::range<2> global(args.batch_size, args.num_k_heads);

  auto* q = static_cast<T*>(args.q);
  auto* k = static_cast<T*>(args.k);
  auto* v = static_cast<T*>(args.v);
  auto* x = static_cast<const T*>(args.x);
  auto* w_tap = static_cast<const T*>(args.conv_weight_tap_major);
  auto* conv_bias = static_cast<const T*>(args.conv_bias);
  auto* conv_state = static_cast<T*>(args.conv_state);
  const auto a = args;  // capture the scalars by value

  queue.submit([&](sycl::handler& cgh) {
    // (sg_per_wg, 2) q/k partial sums; one float when the norm is off.
    sycl::local_accessor<float, 1> norm_slm(
        sycl::range<1>(FuseNorm ? 2 * sg_per_wg : 1), cgh);
    cgh.parallel_for<ConvUpdateSplitKernel<T, Width, FuseNorm>>(
        sycl::nd_range<2>{global * local, local}, props,
        [=](sycl::nd_item<2> item) {
          conv_update_split_kernel<T, Width, FuseNorm>(
              item, norm_slm, q, k, v, x, w_tap, conv_bias, conv_state,
              a.conv_state_stride_slot, a.conv_state_stride_tap,
              a.conv_state_indices, a.activation, a.pad_slot_id,
              a.reorder_input, a.batch_size, a.num_k_heads, a.head_k_dim,
              a.num_v_heads, a.head_v_dim, sg_per_wg);
        });
  });
}

template <typename T, int Width, typename Props>
void launch_stage_conv_update_plain(
    sycl::queue& queue, Props const& props,
    GDNConvUpdateArguments const& args) {
  const int conv_dim = conv_update_channel_count(args);
  const int blocks = conv_dim / kConvChanPerBlock;
  const int sg_per_wg = blocks < kConvMaxSgPerWg ? blocks : kConvMaxSgPerWg;
  const int wgs = (blocks + sg_per_wg - 1) / sg_per_wg;

  sycl::range<2> local(1, sg_per_wg * sub_group_size);
  sycl::range<2> global(args.batch_size, wgs);

  auto* y = static_cast<T*>(args.y);
  auto* x = static_cast<const T*>(args.x);
  auto* w_tap = static_cast<const T*>(args.conv_weight_tap_major);
  auto* conv_bias = static_cast<const T*>(args.conv_bias);
  auto* conv_state = static_cast<T*>(args.conv_state);
  const auto a = args;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<ConvUpdatePlainKernel<T, Width>>(
        sycl::nd_range<2>{global * local, local}, props,
        [=](sycl::nd_item<2> item) {
          conv_update_plain_kernel<T, Width>(
              item, y, x, w_tap, conv_bias, conv_state,
              a.conv_state_stride_slot, a.conv_state_stride_tap,
              a.conv_state_indices, a.activation, a.pad_slot_id,
              a.batch_size, conv_dim, sg_per_wg);
        });
  });
}

template <typename T, bool FuseNorm, typename Props>
void launch_stage_conv_update_split_by_width(
    sycl::queue& queue, Props const& props, GDNConvUpdateArguments const& args) {
  switch (args.conv_width) {
    case 2: launch_stage_conv_update_split<T, 2, FuseNorm>(queue, props, args); break;
    case 3: launch_stage_conv_update_split<T, 3, FuseNorm>(queue, props, args); break;
    case 4: launch_stage_conv_update_split<T, 4, FuseNorm>(queue, props, args); break;
    case 5: launch_stage_conv_update_split<T, 5, FuseNorm>(queue, props, args); break;
    case 6: launch_stage_conv_update_split<T, 6, FuseNorm>(queue, props, args); break;
    case 7: launch_stage_conv_update_split<T, 7, FuseNorm>(queue, props, args); break;
    case 8: launch_stage_conv_update_split<T, 8, FuseNorm>(queue, props, args); break;
    default: break;  // unreachable: validated in causal_conv1d_update_launch()
  }
}

/* Width dispatch: the taps are unrolled against a compile-time Width, so the
 * runtime conv_width picks an instantiation here. Anything the kernels cannot
 * run is rejected by causal_conv1d_update_launch() first. */
template <typename T>
void conv_update_kernel_launcher(
    sycl::queue& queue, GDNConvUpdateArguments const& args) {
  auto props = make_conv_kernel_props();

  if (args.apply_qkv_split) {
    if (args.apply_l2norm) {
      launch_stage_conv_update_split_by_width<T, true>(queue, props, args);
    } else {
      launch_stage_conv_update_split_by_width<T, false>(queue, props, args);
    }
    return;
  }
  switch (args.conv_width) {
    case 2: launch_stage_conv_update_plain<T, 2>(queue, props, args); break;
    case 3: launch_stage_conv_update_plain<T, 3>(queue, props, args); break;
    case 4: launch_stage_conv_update_plain<T, 4>(queue, props, args); break;
    case 5: launch_stage_conv_update_plain<T, 5>(queue, props, args); break;
    case 6: launch_stage_conv_update_plain<T, 6>(queue, props, args); break;
    case 7: launch_stage_conv_update_plain<T, 7>(queue, props, args); break;
    case 8: launch_stage_conv_update_plain<T, 8>(queue, props, args); break;
    default: break;  // unreachable
  }
}

}  // namespace gdn::detail

/*
  Header-only launcher for the decode-step causal conv1d update.

  Same convention as xe35_chunk_causal_conv1d_kernels.hpp: an inline function
  template instantiated at the call site, so this header pulls in device code.
  Host-only consumers should include xe35_causal_conv1d_update.hpp instead.

  Supported instantiation in current builds:
    <bfloat16_t>  -- bf16 activations. There is no state dtype parameter: the
                     conv state is activation-typed, unlike the GDN ssm_state.
*/

namespace gdn {

template <typename T>
inline cutlass::Status causal_conv1d_update_launch(
    sycl::queue& queue,
    GDNConvUpdateArguments const& args) {

  // Empty batch: a valid no-op, matching the prefill launcher.
  if (args.batch_size <= 0) {
    return cutlass::Status::kSuccess;
  }
  // Non-positive shapes first, so the modulo and the divisions below cannot
  // divide by zero.
  if (args.num_k_heads <= 0 || args.num_v_heads <= 0 ||
      args.head_k_dim <= 0 || args.head_v_dim <= 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.num_v_heads % args.num_k_heads != 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // The taps are unrolled against a compile-time width, and width 1 is not a
  // conv: `taps == 0` would leave nothing to roll and collapse the pool.
  if (args.conv_width < 2 || args.conv_width > kMaxConvWidth) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // The fused norm needs head boundaries, and only the split mode has them.
  if (args.apply_l2norm && !args.apply_qkv_split) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.conv_weight_tap_major == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  /* The same predicates the prefill launcher applies, so a shape prefill
   * accepts is exactly a shape decode accepts. */
  const int v_dim = (args.num_v_heads / args.num_k_heads) * args.head_v_dim;
  if (!detail::conv_block2d_layout_ok<T>(args.head_k_dim, v_dim,
                                         args.conv_state_stride_chan,
                                         args.conv_state_stride_tap,
                                         args.conv_state_stride_slot)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.apply_l2norm && !detail::conv_fused_norm_ok(args.head_k_dim, v_dim)) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  // NOTE: device pointers are NOT null-checked, matching the other launchers in
  // this directory. The nullable ones (conv_bias, conv_state_indices) are
  // documented per field on GDNConvUpdateArguments; a null required pointer
  // faults in the kernel.
  detail::conv_update_kernel_launcher<T>(queue, args);

  return cutlass::Status::kSuccess;
}

} // namespace gdn
