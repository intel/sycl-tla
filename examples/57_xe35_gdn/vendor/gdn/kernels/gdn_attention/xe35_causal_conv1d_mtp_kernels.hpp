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

#include <cstdint>
#include <cmath>
#include <limits>
#include <type_traits>
#include "causal_conv1d/kernels/causal_conv1d_kernels.hpp"
#include "cute/arch/conv_xe.hpp"

namespace gdn {

// Contiguous token-major Q|K|V input with independent split/norm flags.
// State is channel-contiguous; strides count TState elements.
// Q/K normalization is unscaled. Input, state and output storage must be
// disjoint, and active sequences must own distinct state slots.
template <class T, class TState = T>
struct GDNConvMTPArguments {
  int batch_size = 0, total_tokens = 0, tokens_per_sequence = 1;
  int num_q_heads = 0, num_k_heads = 0, num_v_heads = 0;
  int head_q_dim = 0, head_k_dim = 0, head_v_dim = 0;
  int width = 4, state_columns = 0, pool_slots = 0;
  int64_t stride_slot = 0, stride_tap = 0;
  const T* x = nullptr;
  const T* weight_tap_major = nullptr;
  const T* bias = nullptr;
  TState* state = nullptr;
  T* y = nullptr;
  T* q = nullptr;
  T* k = nullptr;
  T* v = nullptr;
  const int* query_start_loc = nullptr;
  const int* num_accepted_tokens = nullptr;
  const int* state_indices = nullptr;
  int pad_slot_id = -1;
  bool silu = true, apply_qkv_split = false, apply_l2norm = false;
  float l2norm_eps = 1e-6f;
};

} // namespace gdn

namespace gdn {
namespace mtp_detail {

// The largest register file a kernel can request: 512 GRF on Xe3p, 256 before.
#if defined(XPU_ENABLED_XE3P)
constexpr int kLargeGrf = 512;
#else
constexpr int kLargeGrf = 256;
#endif
// The register file of the smaller head widths.
constexpr int kConvMtpGrfSize = 256;

// Transfer aligned rows: 16 channels per FP32 block, 32 per BF16 block.
// BF16 fragments map lane l to channels l and l+16.
template <class E, int Rows, int HeadWidth, bool Store>
CUTE_DEVICE void rows(E* base, int height, int dim, int pitch, int row, int col,
                      int lane, E* values) {
  using namespace cute;
  constexpr int PerLane = HeadWidth / 16;
  constexpr int BlockChannels = 64 / sizeof(E);
  constexpr int ValuesPerLane = BlockChannels / 16;
  auto surface = make_tensor(make_gmem_ptr(base),
      make_layout(make_shape(height, dim), make_stride(pitch, _1{})));
  for_each(make_seq<HeadWidth / BlockChannels>{}, [&](auto block) {
    const int c = col + int(block) * BlockChannels;
    auto coords = domain_offset(make_coord(row, c), make_identity_tensor(surface.shape()));
    auto tile = local_tile(coords, Shape<Int<Rows>, Int<BlockChannels>>{},
                           make_coord(_0{}, _0{}));
    auto transfer = [&]() {
      if constexpr (Store)
        return make_block_2d_copy(XE_STORE_2D<32, Rows, 16>{}, surface);
      else
        return make_block_2d_copy(XE_LOAD_2D<32, Rows, 16>{}, surface);
    }();
    auto thread = transfer.get_slice(lane);
    auto frag = [&]() {
      if constexpr (Store) return thread.partition_sg_fragment_S(tile);
      else return thread.partition_sg_fragment_D(tile);
    }();
    using TV = decltype(frag.tv_layout());
    constexpr int N = cosize_v<typename decltype(frag)::layout_type>;
    constexpr std::conditional_t<sizeof(E) == 4,
        causal_conv1d::detail::FloatTileRows<TV, Rows>,
        cute::detail::Conv1dFragmentMap<TV, N, Rows, ValuesPerLane>> map{};
    if constexpr (sizeof(E) == 4) {
      static_assert(map.ok, "FP32 transfer must expose exactly one value per row");
    } else {
      static_assert(map.rows_agree() && map.col_at(0) == 0 && map.col_at(1) == 16,
                    "BF16 transfer must put lane l on channels l and l+16");
    }
    if constexpr (!Store) copy(transfer, thread.partition_S(tile), frag);
    for_each(make_seq<Rows>{}, [&](auto r) {
      for_each(make_seq<ValuesPerLane>{}, [&](auto s) {
        constexpr int idx = map.v_of[int(r) * ValuesPerLane + int(s)];
        const int dst = int(r) * PerLane + int(block) * ValuesPerLane + int(s);
        if constexpr (Store) frag(C<idx>{}) = values[dst];
        else values[dst] = frag(C<idx>{});
      });
    });
    if constexpr (Store) copy(transfer, frag, thread.partition_D(tile));
  });
}

// Load-only rows(): reads through a const base, so call sites need no const_cast.
// The block-2D tensor is built on a mutable pointer for both directions; a
// load never writes through it.
template <class E, int Rows, int HeadWidth>
CUTE_DEVICE void load_rows(E const* base, int height, int dim, int pitch, int row,
                           int col, int lane, E* values) {
  rows<E, Rows, HeadWidth, false>(const_cast<E*>(base), height, dim, pitch, row, col,
                                  lane, values);
}

template <class T, class TS, int W, int HeadWidth, bool Split, bool Norm, int FixedLength>
class Kernel;

template <class T, class TS, int W, int HeadWidth, bool Split, bool Norm, int FixedLength>
inline void launch(sycl::queue& queue, GDNConvMTPArguments<T, TS> a) {
  constexpr int C = HeadWidth / 16, Taps = W - 1;
  const int heads = a.num_q_heads + a.num_k_heads + a.num_v_heads;
  // Each lane keeps W * C window and W * C weight values plus Taps * C of state
  // history live. From 160 of them (head width 256 at width 4, 128 at width 7)
  // IGC spills or sits at the edge at 256 GRF, so those take kLargeGrf.
  constexpr int Grf = (2 * W + Taps) * C >= 160 ? kLargeGrf : kConvMtpGrfSize;
  const auto props = causal_conv1d::detail::make_kernel_props<Grf>();
  auto event = queue.submit([&](sycl::handler& h) {
    h.parallel_for<Kernel<T, TS, W, HeadWidth, Split, Norm, FixedLength>>(
        sycl::nd_range<2>{{size_t(a.batch_size), size_t(heads * 16)}, {1, 16}},
        causal_conv1d::detail::KernelWithProps{props,
        [=](sycl::nd_item<2> item) {
      using namespace cute;
      const int b = item.get_group(0), head = item.get_group(1);
      const int lane = item.get_local_id(1);
      const int qs = a.num_q_heads * a.head_q_dim;
      const int ks = a.num_k_heads * a.head_k_dim;
      const int vs = a.num_v_heads * a.head_v_dim;
      const int dim = qs + ks + vs;
      const bool isq = head < a.num_q_heads;
      const bool isk = !isq && head < a.num_q_heads + a.num_k_heads;
      const int hd = isq ? a.head_q_dim : isk ? a.head_k_dim : a.head_v_dim;
      const int local_head = isq ? head : isk ? head - a.num_q_heads
                                           : head - a.num_q_heads - a.num_k_heads;
      const int offset = (isq ? 0 : isk ? qs : qs + ks) + local_head * hd;
      const int slot = a.state_indices ? a.state_indices[b] : b;
      if (slot == a.pad_slot_id) return;
      const int start = a.query_start_loc ? a.query_start_loc[b]
                                         : b * a.tokens_per_sequence;
      const int end = a.query_start_loc ? a.query_start_loc[b + 1]
                                       : start + a.tokens_per_sequence;
      const int count = end - start;
      if (count == 0) return;
      const int accepted = a.num_accepted_tokens ? a.num_accepted_tokens[b] : 1;
      const int rewind = accepted > 1 ? accepted - 1 : 0;
      // Validate device metadata before accessing input or state.
      if (start < 0 || end < start || end > a.total_tokens ||
          slot < 0 || slot >= a.pool_slots || accepted < 1 ||
          rewind > a.state_columns - Taps ||
          count > a.state_columns - Taps + 1) {
        if (head == 0 && lane == 0)
          printf(
              "causal_conv1d_mtp: invalid metadata for sequence %d: start=%d end=%d "
              "total_tokens=%d slot=%d pool_slots=%d accepted=%d rewind=%d "
              "count=%d state_columns=%d taps=%d\n",
              b, start, end, a.total_tokens, slot, a.pool_slots, accepted, rewind,
              count, a.state_columns, Taps);
        return;
      }
      TS* state = a.state + int64_t(slot) * a.stride_slot;
      TS old[Taps * C] = {};
      T weights[W * C] = {}, window[W * C] = {}, bias[C] = {};
      // Load each head at its own width to avoid crossing Q/K/V boundaries.
      auto load_head = [&](auto width) {
        constexpr int H = decltype(width)::value;
        constexpr int HC = H / 16;
        TS history[Taps * HC];
        T wt[W * HC], bv[HC] = {};
        load_rows<TS, Taps, H>(state, a.state_columns, dim, int(a.stride_tap),
                                 rewind, offset, lane, history);
        load_rows<T, W, H>(a.weight_tap_major, W, dim, dim,
                             0, offset, lane, wt);
        if (a.bias) load_rows<T, 1, H>(a.bias, 1, dim, dim,
                                       0, offset, lane, bv);
        for_each(make_seq<Taps>{}, [&](auto r) {
          for_each(make_seq<HC>{}, [&](auto c) {
            old[int(r)*C+int(c)] = history[int(r)*HC+int(c)];
            window[int(r)*C+int(c)] = T(history[int(r)*HC+int(c)]);
          });
        });
        for_each(make_seq<W>{}, [&](auto r) {
          for_each(make_seq<HC>{}, [&](auto c) { weights[int(r)*C+int(c)] = wt[int(r)*HC+int(c)]; });
        });
        for_each(make_seq<HC>{}, [&](auto c) { bias[int(c)] = bv[int(c)]; });
      };
      auto width_dispatch = [&](auto f) {
        if (hd == 32) f(Int<32>{});
        if constexpr (HeadWidth >= 64) { if (hd == 64) f(Int<64>{}); }
        if constexpr (HeadWidth >= 128) { if (hd == 128) f(Int<128>{}); }
        if constexpr (HeadWidth == 256) { if (hd == 256) f(Int<256>{}); }
      };
      width_dispatch(load_head);
      T* output = Split ? (isq ? a.q : isk ? a.k : a.v) : a.y;
      const int out_dim = Split ? (isq ? qs : isk ? ks : vs) : dim;
      const int out_col = Split ? local_head * hd : offset;
      const int length = FixedLength ? FixedLength : count;
      for (int token = 0; token < length; ++token) {
        T current[C] = {};
        width_dispatch([&](auto w) {
          load_rows<T, 1, decltype(w)::value>(a.x,
              a.total_tokens, dim, dim, start + token, offset, lane, current);
        });
        for_each(make_seq<C>{}, [&](auto c) { window[Taps*C+int(c)] = current[int(c)]; });
        float result[C];
        cute::Xe_Conv1D_Dw<T, float, W, 1, C>::conv1d_dw(window, weights, result);
        float sum = 0;
        for_each(make_seq<C>{}, [&](auto c) {
          result[int(c)] += float(bias[int(c)]);
          if (a.silu) result[int(c)] /= 1.0f + sycl::native::exp(-result[int(c)]);
          if constexpr (Norm)
            if (int(c)*16+lane < hd) sum += result[int(c)] * result[int(c)];
        });
        float scale = 1;
        if constexpr (Norm) {
          if (isq || isk)
            scale = sycl::rsqrt(sycl::reduce_over_group(item.get_sub_group(), sum,
                                                       sycl::plus<float>()) + a.l2norm_eps);
        }
        T out[C];
        for_each(make_seq<C>{}, [&](auto c) { out[int(c)] = T(result[int(c)] * scale); });
        width_dispatch([&](auto w) {
          rows<T, 1, decltype(w)::value, true>(output, a.total_tokens,
              out_dim, out_dim, start + token, out_col, lane, out);
        });
        for_each(make_seq<Taps>{}, [&](auto r) {
          for_each(make_seq<C>{}, [&](auto c) {
            window[int(r)*C+int(c)] = window[(int(r)+1)*C+int(c)];
          });
        });
      }
      // Preserve raw FP32 history; all old rows are loaded before state writes.
      for (int r = 0; r < Taps - 1; ++r) {
        width_dispatch([&](auto w) {
          rows<TS, 1, decltype(w)::value, true>(state, a.state_columns, dim,
              int(a.stride_tap), r, offset, lane, old + (r+1)*C);
        });
      }
      for (int token = 0; token < count; ++token) {
        T current[C];
        TS raw[C];
        width_dispatch([&](auto w) {
          load_rows<T, 1, decltype(w)::value>(a.x, a.total_tokens,
              dim, dim, start + token, offset, lane, current);
        });
        for_each(make_seq<C>{}, [&](auto c) {
          if (int(c)*16+lane < hd) raw[int(c)] = TS(float(current[int(c)]));
        });
        width_dispatch([&](auto w) {
          rows<TS, 1, decltype(w)::value, true>(state, a.state_columns, dim,
              int(a.stride_tap), Taps-1+token, offset, lane, raw);
        });
      }
    }});
  });
}

} // namespace mtp_detail

template <class T, class TS>
inline cutlass::Status causal_conv1d_mtp_launch(sycl::queue& queue,
                                               GDNConvMTPArguments<T, TS> a) {
  using namespace causal_conv1d;
  namespace cc_detail = causal_conv1d::detail;
  static_assert(sizeof(T) == 2 && kStateTypeSupported<T, TS>);
  // Empty batches need no input/output storage or state updates.
  if (a.batch_size == 0 || (a.total_tokens == 0 && a.query_start_loc))
    return cutlass::Status::kSuccess;
  auto head_ok = [](int d) { return d == 32 || d == 64 || d == 128 || d == 256; };
  const int64_t dim64 = int64_t(a.num_q_heads)*a.head_q_dim +
      int64_t(a.num_k_heads)*a.head_k_dim + int64_t(a.num_v_heads)*a.head_v_dim;
  const int64_t max_bytes = cc_detail::kBlock2DMax;
  if (a.batch_size < 0 || a.total_tokens < 0 || a.width < 2 || a.width > 8 ||
      a.num_q_heads <= 0 || a.num_q_heads != a.num_k_heads ||
      a.num_v_heads <= 0 || a.num_v_heads % a.num_k_heads ||
      a.head_q_dim != a.head_k_dim || !head_ok(a.head_q_dim) || !head_ok(a.head_v_dim) ||
      dim64*sizeof(TS) > max_bytes || a.total_tokens > max_bytes ||
      a.state_columns < a.width-1 || a.state_columns > max_bytes ||
      (a.pool_slots < a.batch_size && !a.state_indices) ||
      a.stride_tap < dim64 || a.stride_tap*sizeof(TS) > max_bytes ||
      a.stride_tap*sizeof(TS)%16 || a.stride_slot*sizeof(TS)%64 ||
      a.stride_slot < int64_t(a.state_columns)*a.stride_tap ||
      !a.x || !cc_detail::aligned64(a.x) || !a.state || !cc_detail::aligned64(a.state) ||
      !a.weight_tap_major || !cc_detail::aligned64(a.weight_tap_major) ||
      (a.bias && !cc_detail::aligned64(a.bias)) ||
      (a.apply_l2norm && (!(a.l2norm_eps > 0) || !std::isfinite(a.l2norm_eps))))
    return cutlass::Status::kErrorInvalidProblem;
  if (a.apply_qkv_split) {
    if (!a.q || !a.k || !a.v || !cc_detail::aligned64(a.q) ||
        !cc_detail::aligned64(a.k) || !cc_detail::aligned64(a.v))
      return cutlass::Status::kErrorInvalidProblem;
  } else if (!a.y || !cc_detail::aligned64(a.y)) return cutlass::Status::kErrorInvalidProblem;
  if (!a.query_start_loc &&
      (a.tokens_per_sequence < 1 ||
       int64_t(a.batch_size)*a.tokens_per_sequence != a.total_tokens ||
       a.tokens_per_sequence > a.state_columns-a.width+2))
    return cutlass::Status::kErrorInvalidProblem;
  if (!a.num_accepted_tokens && (a.query_start_loc || a.tokens_per_sequence != 1))
    return cutlass::Status::kErrorInvalidProblem;
  if (a.batch_size == 0) return cutlass::Status::kSuccess;
  return cc_detail::dispatch_width(a.width, [&](auto w) {
    constexpr int W = decltype(w)::value;
    auto head = [&](auto hw) {
      constexpr int H = decltype(hw)::value;
      auto flags = [&](auto split, auto norm) {
        constexpr bool S = decltype(split)::value, N = decltype(norm)::value;
        // Specialize rectangular four-token updates with a fixed loop bound.
        if (!a.query_start_loc && a.tokens_per_sequence == 4)
          mtp_detail::launch<T, TS, W, H, S, N, 4>(queue, a);
        else mtp_detail::launch<T, TS, W, H, S, N, 0>(queue, a);
      };
      if (a.apply_qkv_split) {
        if (a.apply_l2norm) flags(std::true_type{}, std::true_type{});
        else flags(std::true_type{}, std::false_type{});
      } else {
        if (a.apply_l2norm) flags(std::false_type{}, std::true_type{});
        else flags(std::false_type{}, std::false_type{});
      }
    };
    const int largest = std::max(a.head_q_dim, a.head_v_dim);
    if (largest == 32) head(cute::Int<32>{});
    else if (largest == 64) head(cute::Int<64>{});
    else if (largest == 128) head(cute::Int<128>{});
    else head(cute::Int<256>{});
  });
}

} // namespace gdn
