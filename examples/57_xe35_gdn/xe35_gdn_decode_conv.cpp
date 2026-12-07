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
    \brief The decode-side causal conv1d of Gated DeltaNet (GDN) on Intel Xe3.5 (CRI): the
           one-token conv update and the multi-token (MTP) conv, with a coverage suite
           over every kernel instance their source builds from them.

    The kernels are vendored, copied into vendor/ (see README.md). Every case
    is one verified launch against the fp32 reference in
    xe35_gdn_decode_conv_reference.hpp: the conv outputs within the bf16 tolerance, the
    state pool bit-exact (it only ever holds copied inputs), and every output row and
    pool slot the call must skip unchanged.

    The coverage suite (the default) runs
      - causal_conv1d_update_launch: the plain form at widths 2-8 and the split form at
        widths 2-8 with and without the fused q/k norm, over no / silu / swish
        activation, both mixed_qkvz orders, with and without bias, identity or scattered
        pool slots with a -1 or a custom pad id, padded state strides, and work-groups
        that loop over channel blocks or hold two q/k blocks for the norm; then the
        launcher's rejections and its empty batch;
      - every mtp_detail::Kernel instance: bf16 and fp32 state x widths 2-8 x head
        widths 32-256 x split x norm x fixed length 0 / 4, over decode, decode after a
        speculative step, rectangular and varlen batches (one sequence empty), q/k and
        v head widths apart, with and without bias and silu, two epsilons, scattered
        slots with pads, and padded tap pitches and slot strides, each launched
        through causal_conv1d_mtp_launch with arguments that select the instance;
        then every rejection of that launcher and its two empty-batch no-ops.
    --suite=sim runs one small case per launcher.

      $ ninja 57_xe35_gdn_decode_conv_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_decode_conv_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_decode_conv_bfloat16 --suite=sim
*/

#include "xe35_gdn_decode_conv_reference.hpp"

#include "gdn/kernels/gdn_attention/xe35_causal_conv1d_update_kernels.hpp"

#include <iterator>
#include <limits>
#include <string>
#include <utility>

using gdn_decode_conv::SlotMode;
using gdn_decode_conv::Suite;
using gdn_decode_conv::SuiteTally;
using gdn_decode_conv::T;

/// Head geometry of an update case: num_k_heads, num_v_heads, head_k_dim, head_v_dim.
using UpdateGeometry = gdn_decode_conv::HeadGeometry;
/// One 32-channel block each of q, k and v: a 3-sub-group work-group.
inline constexpr UpdateGeometry kSmall{1, 1, 32, 32};
/* 12 blocks per k-head: the split form's 8 sub-groups loop, and the plain form's
 * second work-group runs 4 of its 8 sub-groups. */
inline constexpr UpdateGeometry kWide{1, 2, 128, 64};
/// Two k-heads of 6 blocks each, kv_ratio 2.
inline constexpr UpdateGeometry kGrouped{2, 4, 64, 32};
/// 16 q/k blocks over 8 sub-groups: the fused norm holds two per sub-group.
inline constexpr UpdateGeometry kLargeHead{1, 1, 256, 128};

struct UpdateCase {
  int width;
  bool split, l2norm;
  UpdateGeometry geometry;
  gdn::ConvAct activation;
  bool reorder_input, bias;
  SlotMode slots;
  bool padded_strides;
};

/* One case per kernel instance: ConvUpdatePlainKernel<W> and
 * ConvUpdateSplitKernel<W, FuseNorm>, the runtime options spread over them. */
inline constexpr gdn::ConvAct kNone = gdn::ConvAct::none;
inline constexpr gdn::ConvAct kSilu = gdn::ConvAct::silu;
inline constexpr gdn::ConvAct kSwish = gdn::ConvAct::swish;
inline constexpr UpdateCase kUpdateCases[] = {
    // plain
    {2, false, false, kSmall, kNone, false, true, SlotMode::kIdentity, false},
    {3, false, false, kWide, kSilu, false, false, SlotMode::kPermuted, true},
    {4, false, false, kGrouped, kSwish, false, true, SlotMode::kCustomPad, true},
    {5, false, false, kLargeHead, kSilu, false, true, SlotMode::kPermuted, false},
    {6, false, false, kSmall, kSilu, false, false, SlotMode::kCustomPad, true},
    {7, false, false, kWide, kNone, false, true, SlotMode::kIdentity, true},
    {8, false, false, kGrouped, kSilu, false, true, SlotMode::kPermuted, false},
    // split
    {2, true, false, kSmall, kSilu, false, true, SlotMode::kIdentity, false},
    {3, true, false, kGrouped, kNone, true, false, SlotMode::kPermuted, true},
    {4, true, false, kWide, kSilu, false, true, SlotMode::kCustomPad, true},
    {5, true, false, kLargeHead, kSwish, true, true, SlotMode::kPermuted, false},
    {6, true, false, kGrouped, kSilu, false, false, SlotMode::kIdentity, true},
    {7, true, false, kSmall, kNone, true, true, SlotMode::kCustomPad, false},
    {8, true, false, kWide, kSilu, false, true, SlotMode::kPermuted, true},
    // split + fused q/k norm
    {2, true, true, kLargeHead, kSilu, true, true, SlotMode::kPermuted, true},
    {3, true, true, kSmall, kSilu, false, true, SlotMode::kIdentity, false},
    {4, true, true, kGrouped, kSilu, true, false, SlotMode::kCustomPad, true},
    {5, true, true, kWide, kNone, false, true, SlotMode::kPermuted, false},
    {6, true, true, kLargeHead, kSwish, false, true, SlotMode::kIdentity, true},
    {7, true, true, kGrouped, kSilu, true, true, SlotMode::kPermuted, false},
    {8, true, true, kSmall, kNone, false, false, SlotMode::kCustomPad, true},
};

/// The sim suite's update cases: one plain, one split + norm, at the GDN width.
inline constexpr UpdateCase kSimUpdateCases[] = {
    {4, false, false, kSmall, kSilu, false, true, SlotMode::kPermuted, false},
    {4, true, true, kSmall, kSilu, false, true, SlotMode::kPermuted, true},
};

inline char const* activation_name(gdn::ConvAct a) {
  return a == gdn::ConvAct::none ? "no activation" : a == gdn::ConvAct::silu ? "silu" : "swish";
}

/// One verified causal_conv1d_update_launch call.
bool run_update_case(UpdateCase const& c, uint32_t seed) {
  using gdn_example::DeviceBuffer;
  namespace ref = gdn_decode_conv;
  UpdateGeometry const& g = c.geometry;
  std::cout << "Conv update " << (c.split ? "split" : "plain") << ", width " << c.width
            << (c.l2norm ? ", l2norm" : "") << ": Hk=" << g.num_k_heads << " Hv=" << g.num_v_heads
            << " Dk=" << g.head_k_dim << " Dv=" << g.head_v_dim << ", "
            << activation_name(c.activation) << (c.reorder_input ? ", pre-split input" : "")
            << (c.bias ? ", bias" : "") << ", " << ref::slot_mode_name(c.slots)
            << (c.padded_strides ? ", padded strides" : "") << "\n";

  ref::ConvUpdateProblem p;
  p.batch = ref::kBatch;
  p.num_k_heads = g.num_k_heads, p.num_v_heads = g.num_v_heads;
  p.head_k_dim = g.head_k_dim, p.head_v_dim = g.head_v_dim;
  p.split = c.split, p.l2norm = c.l2norm, p.reorder_input = c.reorder_input;
  p.silu = c.activation != gdn::ConvAct::none;
  p.slots = ref::case_slots(c.slots);
  p.pad_slot_id = ref::pad_slot_id(c.slots);
  const int dim = p.conv_dim(), taps = c.width - 1;
  const int padding = c.padded_strides ? 1 : 0;
  constexpr int kTapAlign = ref::kTapPitchAlignBytes / int(sizeof(T));
  constexpr int kSlotAlign = ref::kSlotStrideAlignBytes / int(sizeof(T));
  p.stride_tap = dim + padding * kTapAlign;
  p.stride_slot = ref::round_up(taps * p.stride_tap, kSlotAlign) + padding * kSlotAlign;

  std::mt19937 rng(seed + static_cast<uint32_t>(c.width * 4 + c.split * 2 + c.l2norm));
  auto x = gdn_example::random_vector<T>(size_t(p.batch) * p.row_elems(), gdn_example::kActRange, rng);
  auto w = gdn_example::random_vector<T>(size_t(dim) * c.width, ref::kWeightRange, rng);
  std::vector<T> w_tap(w.size());
  for (int ch = 0; ch < dim; ++ch)
    for (int j = 0; j < c.width; ++j) w_tap[size_t(j) * dim + ch] = w[size_t(ch) * c.width + j];
  auto bias = c.bias ? gdn_example::random_vector<T>(dim, ref::kBiasRange, rng) : std::vector<T>{};
  auto state = gdn_example::random_vector<T>(size_t(ref::kPoolSlots) * p.stride_slot,
                                             gdn_example::kActRange, rng);
  // Outputs start from noise, so the rows of padded sequences are checked untouched.
  const int qk_cols = g.num_k_heads * g.head_k_dim, v_cols = g.num_v_heads * g.head_v_dim;
  auto y_init = gdn_example::random_vector<T>(c.split ? 0 : size_t(p.batch) * dim, gdn_example::kActRange, rng);
  auto q_init = gdn_example::random_vector<T>(c.split ? size_t(p.batch) * qk_cols : 0, gdn_example::kActRange, rng);
  auto k_init = gdn_example::random_vector<T>(q_init.size(), gdn_example::kActRange, rng);
  auto v_init = gdn_example::random_vector<T>(c.split ? size_t(p.batch) * v_cols : 0, gdn_example::kActRange, rng);

  DeviceBuffer<T> d_x(x.size()), d_w(w.size()), d_w_tap(w_tap.size()), d_bias(bias.size());
  DeviceBuffer<T> d_state(state.size());
  DeviceBuffer<T> d_y(y_init.size()), d_q(q_init.size()), d_k(k_init.size()), d_v(v_init.size());
  DeviceBuffer<int> d_slots(p.slots.size());
  d_x.upload(x), d_w.upload(w), d_w_tap.upload(w_tap), d_state.upload(state);
  d_slots.upload(p.slots);
  if (c.bias) d_bias.upload(bias);
  if (c.split) d_q.upload(q_init), d_k.upload(k_init), d_v.upload(v_init);
  else d_y.upload(y_init);

  gdn::GDNConvUpdateArguments args{};
  args.batch_size = p.batch;
  args.num_k_heads = g.num_k_heads;
  args.num_v_heads = g.num_v_heads;
  args.head_k_dim = g.head_k_dim;
  args.head_v_dim = g.head_v_dim;
  args.conv_width = c.width;
  args.x = d_x.ptr;
  args.conv_weight = d_w.ptr;
  args.conv_weight_tap_major = d_w_tap.ptr;
  args.conv_bias = c.bias ? d_bias.ptr : nullptr;
  args.conv_state_indices = c.slots == SlotMode::kIdentity ? nullptr : d_slots.ptr;
  args.conv_state = d_state.ptr;
  args.conv_state_stride_slot = p.stride_slot;
  args.conv_state_stride_tap = p.stride_tap;
  args.conv_state_stride_chan = 1;
  args.q = d_q.ptr;
  args.k = d_k.ptr;
  args.v = d_v.ptr;
  args.y = d_y.ptr;
  args.activation = c.activation;
  args.apply_qkv_split = c.split;
  args.apply_l2norm = c.l2norm;
  args.reorder_input = c.reorder_input;
  args.pad_slot_id = p.pad_slot_id;

  sycl::queue queue = compat::get_default_queue();
  const cutlass::Status status = gdn::causal_conv1d_update_launch<T>(queue, args);
  queue.wait_and_throw();
  bool passed = status == cutlass::Status::kSuccess;
  if (!passed) {
    std::cout << "  the launcher rejected the problem (status " << int(status) << ")\n";
  } else {
    p.weights.width = c.width;
    p.weights.dim = dim;
    p.weights.tap_major = ref::to_float(w_tap);
    p.weights.bias = ref::to_float(bias);
    p.x = ref::to_float(x);
    p.state = ref::to_float(state);
    const ref::ConvUpdateReference r = ref::reference_conv_update(p);
    passed = ref::matches_exactly("state pool", d_state.download(), r.state);
    // Rows of [batch, cols] from conv columns [col0, col0 + cols), `init` where padded.
    std::vector<char> written;
    auto expected = [&](std::vector<T> const& init, int col0, int cols) {
      std::vector<float> e = ref::to_float(init);
      written.assign(e.size(), 0);
      for (int b = 0; b < p.batch; ++b) {
        if (!r.active[b]) continue;
        for (int col = 0; col < cols; ++col) {
          e[size_t(b) * cols + col] = r.out[size_t(b) * dim + col0 + col];
          written[size_t(b) * cols + col] = 1;
        }
      }
      return e;
    };
    if (c.split) {
      std::vector<float> e = expected(q_init, 0, qk_cols);
      passed = ref::matches_where_written("q", d_q.download(), e, written) && passed;
      e = expected(k_init, qk_cols, qk_cols);
      passed = ref::matches_where_written("k", d_k.download(), e, written) && passed;
      e = expected(v_init, 2 * qk_cols, v_cols);
      passed = ref::matches_where_written("v", d_v.download(), e, written) && passed;
    } else {
      std::vector<float> e = expected(y_init, 0, dim);
      passed = ref::matches_where_written("y", d_y.download(), e, written) && passed;
    }
  }
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

/* Problems causal_conv1d_update_launch must reject without launching, the empty batch
 * it must accept as a no-op, and the valid base problem each entry breaks one rule of,
 * which it must accept: otherwise every entry would be rejected for the base's fault. */
bool run_update_rejections() {
  constexpr int kOverWidth = gdn::kMaxConvWidth + 1;
  constexpr int kUnalignedHeadDim = 48;   // not a multiple of the 32-channel block
  constexpr int kOverNormHeadDim = 512;   // 32 q/k blocks over 8 sub-groups: 4 held each
  constexpr int kWidth = 4, kTaps = kWidth - 1;
  constexpr int kDim = 2 * kSmall.num_k_heads * kSmall.head_k_dim + kSmall.num_v_heads * kSmall.head_v_dim;
  constexpr int kSlotAlign = gdn_decode_conv::kSlotStrideAlignBytes / int(sizeof(T));
  constexpr int kSlotStride = (kTaps * kDim + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
  static_assert(kDim * int(sizeof(T)) % gdn_decode_conv::kTapPitchAlignBytes == 0,
                "the base's tap pitch is its row");
  /* Every buffer holds the widest problem an entry describes (the largest head dim, past
   * the widest conv, every batch row), so a launcher that stops rejecting one stays in
   * bounds and fails on its "not rejected" line instead of faulting. */
  constexpr int kMaxDim = 2 * kOverNormHeadDim + kSmall.head_v_dim;
  constexpr size_t kBufferElems = size_t(gdn_decode_conv::kBatch) * kOverWidth * kMaxDim;
  static_assert(kBufferElems >= size_t(gdn_decode_conv::kPoolSlots) * kSlotStride + size_t(kOverWidth) * kMaxDim,
                "the state buffer holds the pool plus the widest slot");
  gdn_example::DeviceBuffer<T> x(kBufferElems), w(kBufferElems), w_tap(kBufferElems);
  gdn_example::DeviceBuffer<T> state(kBufferElems), q(kBufferElems), k(kBufferElems),
      v(kBufferElems), y(kBufferElems);
  /* Noise, not zeros: on zero inputs a stray conv launch would write zeros and pass
   * the unchanged check below. */
  std::mt19937 rng(gdn_example::Options{}.seed);
  const std::pair<char const*, gdn_example::DeviceBuffer<T>*> buffers[] = {
      {"x", &x}, {"weights", &w}, {"tap-major weights", &w_tap}, {"state pool", &state},
      {"q", &q}, {"k", &k}, {"v", &v}, {"y", &y}};
  std::vector<std::vector<float>> initial;
  for (auto const& [what, buffer] : buffers) {
    const std::vector<T> fill = gdn_example::random_vector<T>(kBufferElems, gdn_example::kActRange, rng);
    buffer->upload(fill);
    initial.push_back(gdn_decode_conv::to_float(fill));
  }

  gdn::GDNConvUpdateArguments base{};
  base.batch_size = gdn_decode_conv::kBatch;
  base.num_k_heads = kSmall.num_k_heads;
  base.num_v_heads = kSmall.num_v_heads;
  base.head_k_dim = kSmall.head_k_dim;
  base.head_v_dim = kSmall.head_v_dim;
  base.conv_width = kWidth;
  base.x = x.ptr;
  base.conv_weight = w.ptr;
  base.conv_weight_tap_major = w_tap.ptr;
  base.conv_state = state.ptr;
  base.q = q.ptr, base.k = k.ptr, base.v = v.ptr, base.y = y.ptr;
  base.conv_state_stride_slot = kSlotStride;
  base.conv_state_stride_tap = kDim;
  base.conv_state_stride_chan = 1;
  base.apply_qkv_split = true;

  using Mutate = void (*)(gdn::GDNConvUpdateArguments&);
  const std::pair<char const*, Mutate> invalid[] = {
      {"width 1", [](gdn::GDNConvUpdateArguments& a) { a.conv_width = 1; }},
      {"width past kMaxConvWidth", [](gdn::GDNConvUpdateArguments& a) { a.conv_width = kOverWidth; }},
      {"l2norm without the split",
       [](gdn::GDNConvUpdateArguments& a) {
         a.apply_qkv_split = false;
         a.apply_l2norm = true;
       }},
      {"no tap-major weights",
       [](gdn::GDNConvUpdateArguments& a) { a.conv_weight_tap_major = nullptr; }},
      {"num_v_heads not a multiple of num_k_heads",
       [](gdn::GDNConvUpdateArguments& a) {
         a.num_k_heads = 2;
         a.num_v_heads = 3;
       }},
      {"head_k_dim off the channel block",
       [](gdn::GDNConvUpdateArguments& a) { a.head_k_dim = kUnalignedHeadDim; }},
      {"channel-strided state", [](gdn::GDNConvUpdateArguments& a) { a.conv_state_stride_chan = 2; }},
      {"fused norm past the held q/k blocks",
       [](gdn::GDNConvUpdateArguments& a) {
         a.head_k_dim = kOverNormHeadDim;
         a.apply_l2norm = true;
       }},
  };
  sycl::queue queue = compat::get_default_queue();
  bool passed = true;
  size_t rejected = 0;
  for (auto const& [what, mutate] : invalid) {
    gdn::GDNConvUpdateArguments a = base;
    mutate(a);
    if (gdn::causal_conv1d_update_launch<T>(queue, a) != cutlass::Status::kErrorInvalidProblem) {
      std::cout << "  not rejected: " << what << "\n";
      passed = false;
    } else {
      ++rejected;
    }
  }
  gdn::GDNConvUpdateArguments empty = base;
  empty.batch_size = 0;
  if (gdn::causal_conv1d_update_launch<T>(queue, empty) != cutlass::Status::kSuccess) {
    std::cout << "  the empty batch was not accepted\n";
    passed = false;
  }
  queue.wait_and_throw();
  // Nothing above may have written: every buffer still holds its initial fill.
  for (size_t i = 0; i < std::size(buffers); ++i)
    passed = gdn_decode_conv::matches_exactly(buffers[i].first, buffers[i].second->download(), initial[i]) && passed;
  // The base is accepted, so each rejection above is that entry's alone. It runs last:
  // it writes the state pool and q/k/v.
  const cutlass::Status base_status = gdn::causal_conv1d_update_launch<T>(queue, base);
  queue.wait_and_throw();
  if (base_status != cutlass::Status::kSuccess) {
    std::cout << "  the valid base problem was rejected (status " << int(base_status) << ")\n";
    passed = false;
  }
  std::cout << "Conv update launcher: " << rejected << " of " << std::size(invalid)
            << " invalid problems rejected\n";
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

/* Problems causal_conv1d_mtp_launch must reject, one per check it makes, and the two
 * empty batches it must accept as no-ops. None of them may launch: the state pool and
 * the outputs are checked unchanged afterwards. The base problem is a valid one-token
 * decode; each entry breaks one rule of it. */
template <class TS>
bool run_mtp_rejections(uint32_t seed) {
  using gdn_example::DeviceBuffer;
  namespace ref = gdn_decode_conv;
  using Args = gdn::GDNConvMTPArguments<T, TS>;
  constexpr int kHead = ref::kMtpHeadWidths[0];
  constexpr int kUnsupportedHeadDim = 48;
  constexpr int kWidth = 4, kTaps = kWidth - 1;
  constexpr int kDim = 3 * kHead;                       // one q, one k, one v head
  constexpr int kSlotAlign = ref::kSlotStrideAlignBytes / int(sizeof(TS));
  constexpr int kSlotStride = (kTaps * kDim + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
  constexpr int64_t kPastBlock2D = causal_conv1d::detail::kBlock2DMax + 1;
  constexpr int kOverRowHeads = int(kPastBlock2D / (kHead * int(sizeof(TS)))) + 1;
  // A 4-token batch: the window plus 3 spare columns, the slot stride grown to match.
  constexpr int kSpecColumns = kTaps + ref::kMaxSpecTokens - 1;
  constexpr int kSpecSlotStride = (kSpecColumns * kDim + kSlotAlign - 1) / kSlotAlign * kSlotAlign;

  std::mt19937 rng(seed);
  auto state = gdn_example::random_vector<TS>(size_t(ref::kPoolSlots) * kSpecSlotStride,
                                              gdn_example::kActRange, rng);
  auto out = gdn_example::random_vector<T>(size_t(ref::kMaxSpecTokens) * ref::kBatch * kDim,
                                           gdn_example::kActRange, rng);
  DeviceBuffer<T> x(out.size()), w(size_t(kWidth) * kDim), bias(kDim);
  DeviceBuffer<T> y(out.size()), q(out.size()), k(out.size()), v(out.size());
  DeviceBuffer<TS> d_state(state.size());
  DeviceBuffer<int> slots(ref::kBatch);
  d_state.upload(state), y.upload(out), q.upload(out), k.upload(out), v.upload(out);
  slots.upload(ref::case_slots(SlotMode::kIdentity));

  Args base;
  base.batch_size = ref::kBatch;
  base.total_tokens = ref::kBatch;
  base.tokens_per_sequence = 1;
  base.num_q_heads = base.num_k_heads = base.num_v_heads = 1;
  base.head_q_dim = base.head_k_dim = base.head_v_dim = kHead;
  base.width = kWidth;
  base.state_columns = kTaps;
  base.pool_slots = ref::kPoolSlots;
  base.stride_slot = kSlotStride;
  base.stride_tap = kDim;
  base.x = x.ptr;
  base.weight_tap_major = w.ptr;
  base.bias = bias.ptr;
  base.state = d_state.ptr;
  base.y = y.ptr, base.q = q.ptr, base.k = k.ptr, base.v = v.ptr;
  base.state_indices = slots.ptr;

  using Mutate = void (*)(Args&);
  const std::pair<char const*, Mutate> invalid[] = {
      {"negative batch", [](Args& a) { a.batch_size = -1; }},
      {"negative total_tokens", [](Args& a) { a.total_tokens = -1; }},
      {"width 1", [](Args& a) { a.width = 1; }},
      {"width past kMaxConvWidth", [](Args& a) { a.width = gdn::kMaxConvWidth + 1; }},
      {"no q heads", [](Args& a) { a.num_q_heads = 0; }},
      {"q and k head counts apart", [](Args& a) { a.num_q_heads = 2; }},
      {"no v heads", [](Args& a) { a.num_v_heads = 0; }},
      {"num_v_heads not a multiple of num_k_heads", [](Args& a) {
         a.num_q_heads = a.num_k_heads = 2;
         a.num_v_heads = 3;
       }},
      {"q and k head dims apart", [](Args& a) { a.head_q_dim = 2 * kHead; }},
      {"unsupported q/k head dim", [](Args& a) { a.head_q_dim = a.head_k_dim = kUnsupportedHeadDim; }},
      {"unsupported v head dim", [](Args& a) { a.head_v_dim = kUnsupportedHeadDim; }},
      {"state row past the block2D limit", [](Args& a) { a.num_v_heads = kOverRowHeads; }},
      {"total_tokens past the block2D limit", [](Args& a) { a.total_tokens = int(kPastBlock2D); }},
      {"state_columns below the window", [](Args& a) { a.state_columns = kTaps - 1; }},
      {"state_columns past the block2D limit", [](Args& a) { a.state_columns = int(kPastBlock2D); }},
      {"pool smaller than the batch without slots", [](Args& a) {
         a.state_indices = nullptr;
         a.pool_slots = ref::kBatch - 1;
       }},
      {"tap pitch below the row", [](Args& a) { a.stride_tap = kDim - kHead; }},
      {"tap pitch past the block2D limit", [](Args& a) { a.stride_tap = kPastBlock2D; }},
      {"tap pitch off 16 B", [](Args& a) { a.stride_tap = kDim + 1; }},
      {"slot stride off 64 B", [](Args& a) { a.stride_slot = kSlotStride + 1; }},
      {"slot stride below the slot", [](Args& a) { a.stride_slot = kSlotAlign; }},
      {"no x", [](Args& a) { a.x = nullptr; }},
      {"x off 64 B", [](Args& a) { a.x = a.x + 1; }},
      {"no state", [](Args& a) { a.state = nullptr; }},
      {"state off 64 B", [](Args& a) { a.state = a.state + 1; }},
      {"no tap-major weights", [](Args& a) { a.weight_tap_major = nullptr; }},
      {"weights off 64 B", [](Args& a) { a.weight_tap_major = a.weight_tap_major + 1; }},
      {"bias off 64 B", [](Args& a) { a.bias = a.bias + 1; }},
      {"l2norm with eps 0", [](Args& a) {
         a.apply_l2norm = true;
         a.l2norm_eps = 0.0f;
       }},
      {"l2norm with an infinite eps", [](Args& a) {
         a.apply_l2norm = true;
         a.l2norm_eps = std::numeric_limits<float>::infinity();
       }},
      {"split without q", [](Args& a) { a.apply_qkv_split = true; a.q = nullptr; }},
      {"split without k", [](Args& a) { a.apply_qkv_split = true; a.k = nullptr; }},
      {"split without v", [](Args& a) { a.apply_qkv_split = true; a.v = nullptr; }},
      {"split with q off 64 B", [](Args& a) { a.apply_qkv_split = true; a.q = a.q + 1; }},
      {"split with k off 64 B", [](Args& a) { a.apply_qkv_split = true; a.k = a.k + 1; }},
      {"split with v off 64 B", [](Args& a) { a.apply_qkv_split = true; a.v = a.v + 1; }},
      {"no y", [](Args& a) { a.y = nullptr; }},
      {"y off 64 B", [](Args& a) { a.y = a.y + 1; }},
      {"tokens_per_sequence 0", [](Args& a) { a.tokens_per_sequence = 0; }},
      {"batch x tokens_per_sequence apart from total_tokens", [](Args& a) {
         a.tokens_per_sequence = 2;
         a.state_columns = kSpecColumns;
         a.stride_slot = kSpecSlotStride;
         a.num_accepted_tokens = a.state_indices;
       }},
      {"tokens_per_sequence past the spare columns", [](Args& a) {
         a.tokens_per_sequence = 2;
         a.total_tokens = 2 * ref::kBatch;
         a.num_accepted_tokens = a.state_indices;
       }},
      {"query_start_loc without accepted counts",
       [](Args& a) { a.query_start_loc = a.state_indices; }},
      {"several tokens without accepted counts", [](Args& a) {
         a.tokens_per_sequence = ref::kMaxSpecTokens;
         a.total_tokens = ref::kMaxSpecTokens * ref::kBatch;
         a.state_columns = kSpecColumns;
         a.stride_slot = kSpecSlotStride;
       }},
  };

  sycl::queue queue = compat::get_default_queue();
  bool passed = true;
  size_t rejected = 0;
  for (auto const& [what, mutate] : invalid) {
    Args a = base;
    mutate(a);
    if (ref::launch_conv_mtp(queue, a) != cutlass::Status::kErrorInvalidProblem) {
      std::cout << "  not rejected: " << what << "\n";
      passed = false;
    } else {
      ++rejected;
    }
  }
  Args empty_batch = base;
  empty_batch.batch_size = 0;
  Args empty_varlen = base;
  empty_varlen.total_tokens = 0;
  empty_varlen.query_start_loc = slots.ptr;
  empty_varlen.num_accepted_tokens = slots.ptr;
  for (Args const& a : {empty_batch, empty_varlen}) {
    if (ref::launch_conv_mtp(queue, a) != cutlass::Status::kSuccess) {
      std::cout << "  an empty batch was not accepted\n";
      passed = false;
    }
  }
  queue.wait_and_throw();
  const std::vector<float> state_ref = ref::to_float(state), out_ref = ref::to_float(out);
  passed = ref::matches_exactly("state pool", d_state.download(), state_ref) && passed;
  for (auto const* buffer : {&y, &q, &k, &v})
    passed = ref::matches_exactly("output", buffer->download(), out_ref) && passed;
  // The base is accepted, so each rejection above is that entry's alone. It runs last:
  // it writes the state pool and y.
  const cutlass::Status base_status = ref::launch_conv_mtp(queue, base);
  queue.wait_and_throw();
  if (base_status != cutlass::Status::kSuccess) {
    std::cout << "  the valid base problem was rejected (status " << int(base_status) << ")\n";
    passed = false;
  }
  std::cout << "MTP conv launcher, " << ref::state_type_name<TS>() << ": " << rejected << " of "
            << std::size(invalid) << " invalid problems rejected\n";
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

int main(int argc, char const** argv) {
  cutlass::CommandLine cmd(argc, argv);
  if (cmd.check_cmd_line_flag("help")) {
    std::cout << "57_xe35_gdn_decode_conv\n\n"
              << "  --suite=<coverage|sim>  coverage (default): every kernel instance, verified\n"
              << "                          sim: one small verified case per launcher\n"
              << "  --seed=<int>            input seed\n";
    return 0;
  }
  std::string suite_name;
  int seed = 2026;
  cmd.get_cmd_line_argument("suite", suite_name, std::string("coverage"));
  cmd.get_cmd_line_argument("seed", seed, seed);
  if (suite_name != "coverage" && suite_name != "sim") {
    std::cerr << "Error: --suite must be coverage or sim\n";
    return -1;
  }
  const Suite suite = suite_name == "sim" ? Suite::kSim : Suite::kCoverage;
  const uint32_t useed = static_cast<uint32_t>(seed);

  try {
    SuiteTally tally;
    auto count = [&](bool passed, int instances) {
      tally += SuiteTally{1, passed ? 0 : 1, instances};
    };
    if (suite == Suite::kSim) {
      for (UpdateCase const& c : kSimUpdateCases) count(run_update_case(c, useed), 1);
    } else {
      for (UpdateCase const& c : kUpdateCases) count(run_update_case(c, useed), 1);
      count(run_update_rejections(), 0);
    }
    tally += gdn_decode_conv::run_mtp_suite(suite, useed);
    if (suite == Suite::kCoverage) {
      count(run_mtp_rejections<T>(useed), 0);
      count(run_mtp_rejections<float>(useed), 0);
    }
    std::cout << "\nCases run: " << tally.cases << " (" << tally.instances
              << " kernel launches), failed: " << tally.failed << std::endl;
    return tally.failed == 0 ? 0 : -1;
  } catch (sycl::exception const& e) {
    std::cerr << "Error: SYCL exception: " << e.what() << std::endl;
    return -1;
  }
}
