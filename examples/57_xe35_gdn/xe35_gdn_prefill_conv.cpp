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
    \brief Chunkwise Gated DeltaNet (GDN) prefill with its causal conv1d front-end on
           Intel Xe3.5 (CRI), driven the way the production prefill-with-conv op drives it.

    The kernels are vendored, copied into vendor/ (see README.md). The
    input is the model's mixed q/k/v(/z) projection and its mixed b/a gates;
    chunk_gdn_with_conv_launch() convolves q/k/v, rolls the conv state pool and runs
    the chunk kernels, either after stage 0's own launches (ConvPlacement::
    kSeparateKernel) or with the conv inside the two chunk launches (kChunkKernels).
    Every output the call writes -- core_attn_out, the final SSM state, the conv
    state pool, and q/k/v/a/b/z where that placement stores them -- is checked
    against the fp32 host reference: xe35_gdn_conv_reference.hpp feeding the
    recurrence in xe35_gdn_example_common.hpp.

    With no arguments the coverage suite runs: one case per kernel instance their source
    builds from these headers, each with the arguments that select it, and the
    runtime branches of the conv path (partial last chunk, varlen sequences, an
    empty sequence, a padded batch entry, sequences with and without conv and SSM
    state). --suite=sim runs one small case. A shape flag runs one problem and
    times it.

      $ ninja 57_xe35_gdn_prefill_conv_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_conv_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_conv_bfloat16 --batch=1 --num_v_heads=32 \
          --num_k_heads=16 --seq_len=4096 --placement=chunk_kernels
*/

#include "xe35_gdn_example_common.hpp"
#include "xe35_gdn_conv_reference.hpp"

#include "xe35_gdn_prefill_chunk_kernels.hpp"
#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"

#include <cstring>
#include <functional>
#include <string>

namespace detail = gdn::detail;

using T = cutlass::bfloat16_t;
using StateT = float;

/* The kernel instances compile in the prefill_conv_tu_*.cpp files, a few per
 * translation unit, and the chunk kernels without the conv in
 * xe35_gdn_prefill_chunk_kernels.cpp; these declarations keep this file from
 * compiling them again. */
using ConvProps = decltype(detail::make_conv_kernel_props());

#define GDN_EXAMPLE_KERNEL_LAUNCHER(Prologue, VSource)                                          \
  extern template void detail::kernel_launcher<T, StateT, Prologue, VSource>(                 \
      sycl::queue&, T*, const T*, const T*, const T*, T*, T*, detail::GateSource<T>, float*,  \
      StateT*, const StateT*, int, detail::SeqStarts, int*, float*, float*, const int*,       \
      const bool*, int, int, int, int, int, int, bool, float, float, int, float*, bool, bool,  \
      int, Prologue, VSource);

#define GDN_EXAMPLE_CONV_IN_CHUNK_WIDTH(W)                                                      \
  using QkPrologueW##W = detail::ConvQkPrologue<T, W>;                                          \
  using RoundedVW##W = detail::ConvVSource<T, W, true>;                                         \
  using FloatVW##W = detail::ConvVSource<T, W, false>;                                          \
  GDN_EXAMPLE_KERNEL_LAUNCHER(QkPrologueW##W, RoundedVW##W)                                     \
  GDN_EXAMPLE_KERNEL_LAUNCHER(QkPrologueW##W, FloatVW##W)

#define GDN_EXAMPLE_STAGE0_WIDTH(W)                                                             \
  extern template void detail::launch_stage_conv_tiled<T, W, false, false>(                    \
      sycl::queue&, gdn::GDNConvArguments const&);                                              \
  extern template void detail::launch_stage_conv_tiled<T, W, false, true>(                     \
      sycl::queue&, gdn::GDNConvArguments const&);                                              \
  extern template void detail::launch_stage_commit_state_direct<T, W, ConvProps>(              \
      sycl::queue&, ConvProps const&, gdn::GDNConvArguments const&);

// The fused norm, widths 2-7: the launcher rejects it at width 8, so that instance is not built.
#define GDN_EXAMPLE_STAGE0_NORM_WIDTH(W)                                                        \
  extern template void detail::launch_stage_conv_tiled<T, W, true, false>(                     \
      sycl::queue&, gdn::GDNConvArguments const&);                                              \
  extern template void detail::launch_stage_conv_tiled<T, W, true, true>(                      \
      sycl::queue&, gdn::GDNConvArguments const&);

GDN_EXAMPLE_CONV_IN_CHUNK_WIDTH(2)
GDN_EXAMPLE_CONV_IN_CHUNK_WIDTH(3)
GDN_EXAMPLE_CONV_IN_CHUNK_WIDTH(4)
GDN_EXAMPLE_STAGE0_WIDTH(2)
GDN_EXAMPLE_STAGE0_WIDTH(3)
GDN_EXAMPLE_STAGE0_WIDTH(4)
GDN_EXAMPLE_STAGE0_WIDTH(5)
GDN_EXAMPLE_STAGE0_WIDTH(6)
GDN_EXAMPLE_STAGE0_WIDTH(7)
GDN_EXAMPLE_STAGE0_WIDTH(8)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(2)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(3)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(4)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(5)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(6)
GDN_EXAMPLE_STAGE0_NORM_WIDTH(7)
extern template void detail::launch_stage_weight_transpose<T, ConvProps>(
    sycl::queue&, ConvProps const&, gdn::GDNConvArguments const&);
extern template void detail::launch_stage_reorder_z<T, ConvProps>(
    sycl::queue&, ConvProps const&, gdn::GDNConvArguments const&);

namespace {

/* Input ranges of the conv parameters; the activations, gates and SSM state use the
 * common ones (xe35_gdn_example_common.hpp). Weights in [-0.5, 0.5] keep a width-8
 * conv output of the order of its input. */
constexpr float kConvWeightRange = 0.5f;
constexpr float kConvBiasRange = 0.1f;

/// Chunk-blocked q/k/v rows per block (GDNConvArguments::chunk_blocked_outputs).
constexpr int kBlockedRows = 16;
/* block2D alignment, in elements: row pitches (the conv state's tap pitch, a
 * mixed_qkvz row) 16 B, surface bases (the state's slot pitch) 64 B. The in-kernel
 * conv also puts sequence rows into its surface bases, so it needs 64 B rows. */
constexpr int kPitchAlignElems = 16 / sizeof(T);
constexpr int kBaseAlignElems = 64 / sizeof(T);
/// Pool slots past the batch, never named, so the check sees they stay untouched.
constexpr int kSpareSlots = 2;
/// Sequence length the coverage suite appends to fill launch 2's grid: one partial chunk.
constexpr int kFillSeqLen = gdn::kChunkSize / 2 + 1;
/// A misaligned z view: one element past a 16 B boundary takes the scalar z copy.
constexpr int kMisalignElems = 1;

enum class ZOutput { kNone, kAligned, kMisaligned };
/// Which sequences start from conv and SSM state.
enum class StateMode { kAll, kAlternate, kNone };
/// What the case requires of launch 2's next-chunk prefetch (kChunkKernels only).
enum class Launch2Prefetch { kAny, kOn, kOff };

/// One problem and the arguments that select its kernels.
struct ConvCase {
  std::string name;
  gdn::ConvPlacement placement = gdn::ConvPlacement::kSeparateKernel;  ///< requested
  bool expect_chunk_kernels = false;  ///< the placement the launcher must pick
  bool check_placement = true;        ///< fail the case when the launcher picks the other one
  bool conv_only = false;             ///< chunk_causal_conv1d_launch alone, no chunk kernels
  int width = 4;
  std::vector<int> lengths = {gdn::kChunkSize};
  int num_k_heads = 2, num_v_heads = 4, head_k_dim = 128, head_v_dim = 128;
  gdn::ConvAct activation = gdn::ConvAct::silu;
  bool bias = true;
  bool fuse_l2norm = false;
  bool fuse_l2norm_scale_q = true;
  float scale = 0.0f;                 ///< GDNArguments::scale
  bool reorder_input = false;
  bool packed = false;
  bool infer_extent = false;          ///< packed: stage 0 infers its grid (total_virtual_seqlen 0)
  bool chunk_blocked = false;
  ZOutput z = ZOutput::kNone;
  int row_pad = 0;                    ///< z-less row: elements past conv_dim (mixed_qkvz_row_elems)
  bool tap_major = false;             ///< supply the tap-major weights instead of the transpose
  int state_tap_pad = 0;              ///< conv state pool tap pitch past conv_dim
  StateMode state = StateMode::kAll;
  bool state_flags = false;           ///< pass has_initial_state even when every entry is set
  int pad_entry = -1;                 ///< batch entry given pad_slot_id, or -1
  bool round_v = true;
  bool gate_workspaces = true;        ///< padded inputs: own g_cumsum and beta buffers
  bool fill_launch1 = false;          ///< grow the last sequence to the in-kernel conv's item cut
  Launch2Prefetch prefetch = Launch2Prefetch::kAny;
  bool expect_rejected = false;       ///< the launcher must return kErrorInvalidProblem
};

int round_up(int x, int m) { return (x + m - 1) / m * m; }

template <class D>
void upload(gdn_example::DeviceBuffer<D>& buf, std::vector<D> const& host) {
  if (!host.empty()) buf.upload(host);
}

template <class D>
std::vector<D> download(D const* ptr, size_t n) {
  std::vector<D> host(n);
  if (n > 0) compat::get_default_queue().memcpy(host.data(), ptr, n * sizeof(D)).wait();
  return host;
}

std::vector<T> to_device_type(std::vector<float> const& src) {
  return std::vector<T>(src.begin(), src.end());
}

std::vector<float> to_float(std::vector<T> const& src) {
  return std::vector<float>(src.begin(), src.end());
}

/* Packed rows [tokens, cols] laid out at device rows `row_of[t]` of a `rows`-row
 * tensor; rows no token owns (chunk padding) stay zero, as stage 0 writes them. */
std::vector<float> scatter_rows(std::vector<float> const& packed, int cols,
                                std::vector<int> const& row_of, int rows) {
  std::vector<float> out(size_t(rows) * cols, 0.0f);
  for (size_t t = 0; t < row_of.size(); ++t) {
    std::copy_n(packed.data() + t * cols, cols, out.data() + size_t(row_of[t]) * cols);
  }
  return out;
}

/// The same for a head-major gate [num_v_heads, rows] from packed [tokens, num_v_heads].
std::vector<float> scatter_gate(std::vector<float> const& packed, int heads,
                                std::vector<int> const& row_of, int rows) {
  std::vector<float> out(size_t(heads) * rows, 0.0f);
  for (size_t t = 0; t < row_of.size(); ++t) {
    for (int h = 0; h < heads; ++h) out[size_t(h) * rows + row_of[t]] = packed[t * heads + h];
  }
  return out;
}

/* Packed rows of a chunk-blocked tensor, [ceil(T / 16)][heads][16][head_dim]:
 * token t, head h, element d at (t / 16) * 16 * heads * head_dim + h * 16 * head_dim
 * + (t % 16) * head_dim + d. Rows past the last token are not written. */
std::vector<T> gather_blocked(std::vector<T> const& blocked, int tokens, int heads, int head_dim) {
  const size_t row = size_t(heads) * head_dim;
  std::vector<T> out(size_t(tokens) * row);
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      const size_t src = size_t(t / kBlockedRows) * kBlockedRows * row +
                         size_t(h) * kBlockedRows * head_dim + size_t(t % kBlockedRows) * head_dim;
      std::copy_n(blocked.data() + src, head_dim, out.data() + t * row + size_t(h) * head_dim);
    }
  }
  return out;
}

/// The XeCore count the kernels size their grids by.
int xe_cores(sycl::queue& queue) { return detail::xe_core_count_of(queue.get_device()); }

/* Launch 1's cooperative groups; the in-kernel conv falls back to the separate one
 * below half as many (chunk, k_head) items (detail::chunk_kernels_fall_back). */
int launch1_groups(sycl::queue& queue) {
  return xe_cores(queue) * detail::kWgsPerXeCore * detail::compute_A_o2_groups_per_wg<T>();
}

/// Launch 2's work-groups; it prefetches the next chunk when they fit one resident wave.
int launch2_wgs(int batch, int num_v_heads, int head_v_dim) {
  return batch * num_v_heads * (head_v_dim / gdn::kChunkSize);
}
int launch2_wave(sycl::queue& queue) { return xe_cores(queue) * detail::kFwdOWgsPerXeCore; }

int padded_tokens(std::vector<int> const& lengths) {
  int total = 0;
  for (int len : lengths) total += round_up(len, gdn::kChunkSize);
  return total;
}

/* Sizes the coverage suite reads from the device: sequences appended until launch
 * 2's grid passes one wave, and the last sequence grown by whole chunks until
 * launch 1 has the items the in-kernel conv needs. Returns false when the case
 * cannot reach its target on this device. */
bool fit_to_device(ConvCase& c, sycl::queue& queue) {
  const int wave = launch2_wave(queue);
  if (c.prefetch == Launch2Prefetch::kOff) {
    while (launch2_wgs(int(c.lengths.size()), c.num_v_heads, c.head_v_dim) <= wave) {
      c.lengths.push_back(kFillSeqLen);
    }
  }
  if (c.fill_launch1) {
    const int groups = launch1_groups(queue);
    while (2 * (padded_tokens(c.lengths) / gdn::kChunkSize) * c.num_k_heads < groups) {
      c.lengths.back() += gdn::kChunkSize;
    }
  }
  const bool fits = launch2_wgs(int(c.lengths.size()), c.num_v_heads, c.head_v_dim) <= wave;
  return c.prefetch == Launch2Prefetch::kAny || fits == (c.prefetch == Launch2Prefetch::kOn);
}

char const* placement_name(gdn::ConvPlacement p) {
  return p == gdn::ConvPlacement::kChunkKernels ? "chunk_kernels" : "separate";
}

/// q/k/v/o, both mixed projections read once, the SSM state and the conv state.
double prefill_conv_bytes(ConvCase const& c, int tokens) {
  const double conv_dim = 2.0 * c.num_k_heads * c.head_k_dim + double(c.num_v_heads) * c.head_v_dim;
  const double batch = double(c.lengths.size());
  const double mixed = tokens * (conv_dim + 2.0 * c.num_v_heads) * sizeof(T);
  const double qkv = 2.0 * tokens * conv_dim * sizeof(T);
  const double out = double(tokens) * c.num_v_heads * c.head_v_dim * sizeof(T);
  const double state = 2.0 * batch * c.num_v_heads * c.head_v_dim * c.head_k_dim * sizeof(StateT);
  const double conv_state = 2.0 * batch * (c.width - 1) * conv_dim * sizeof(T);
  return mixed + qkv + out + state + conv_state;
}

/* The conv's taps per channel and token, and the chunkwise work of the prefill
 * driver's prefill_flops. A tracking figure, not a utilization claim. */
double prefill_conv_flops(ConvCase const& c, int tokens) {
  const double conv_dim = 2.0 * c.num_k_heads * c.head_k_dim + double(c.num_v_heads) * c.head_v_dim;
  const double per_token = double(gdn::kChunkSize) * (3.0 * c.head_k_dim + 2.0 * c.head_v_dim) +
                           3.0 * c.head_k_dim * c.head_v_dim;
  return 2.0 * tokens * (per_token * c.num_v_heads + c.width * conv_dim);
}

/* Builds the case's inputs, launches it once, checks every output it writes, and
 * with `timed` times it. Prints the case line and its disposition. */
bool run_case(ConvCase c, gdn_example::Options const& opt, bool timed) {
  using gdn_example::DeviceBuffer;
  sycl::queue queue = compat::get_default_queue();
  const bool fits = fit_to_device(c, queue);

  const int batch = static_cast<int>(c.lengths.size());
  const int Hk = c.num_k_heads, Hv = c.num_v_heads, Dk = c.head_k_dim, Dv = c.head_v_dim;
  std::vector<int> seq_start(batch + 1, 0), virtual_start(batch + 1, 0);
  for (int i = 0; i < batch; ++i) {
    seq_start[i + 1] = seq_start[i] + c.lengths[i];
    virtual_start[i + 1] = virtual_start[i] + round_up(c.lengths[i], gdn::kChunkSize);
  }
  const int tokens = seq_start.back(), virtual_tokens = virtual_start.back();

  std::cout << c.name << ": placement=" << placement_name(c.placement) << " width=" << c.width
            << " batch=" << batch << " tokens=" << tokens << " num_k_heads=" << Hk
            << " num_v_heads=" << Hv << " head_k_dim=" << Dk << " head_v_dim=" << Dv << "\n";
  auto fail = [](char const* why) {
    std::cout << "  " << why << "\nDisposition: Failed" << std::endl;
    return false;
  };
  if (!fits) return fail("this device's XeCore count leaves launch 2's prefetch rule out of reach");

  // ---- host inputs ----
  gdn_example::ConvInput in;
  in.num_k_heads = Hk;
  in.num_v_heads = Hv;
  in.head_k_dim = Dk;
  in.head_v_dim = Dv;
  in.width = c.width;
  in.reorder_input = c.reorder_input;
  in.seq_start = seq_start;
  const int conv_dim = in.conv_dim(), taps = c.width - 1;
  in.row_elems = c.row_pad > 0 ? conv_dim + c.row_pad : Hk * in.group_elems();
  in.stride_tap = conv_dim + c.state_tap_pad;
  in.stride_slot = round_up(taps * in.stride_tap, kBaseAlignElems);
  const int pool_slots = batch + kSpareSlots;
  in.slots.resize(batch);
  in.has_state.resize(batch);
  for (int i = 0; i < batch; ++i) {
    in.slots[i] = i == c.pad_entry ? in.pad_slot_id : pool_slots - 1 - i;
    in.has_state[i] = c.state == StateMode::kAll || (c.state == StateMode::kAlternate && i % 2 == 0);
  }
  const bool pass_state_flags = c.state != StateMode::kAll || c.state_flags;
  if (!pass_state_flags) in.has_state.clear();
  in.activation = c.activation;
  in.l2norm = c.fuse_l2norm;
  in.q_scale = c.fuse_l2norm_scale_q ? 1.0f / std::sqrt(float(Dk)) : 1.0f;

  std::mt19937 rng(opt.seed);
  const std::vector<T> mixed_qkvz =
      gdn_example::random_vector<T>(size_t(tokens) * in.row_elems, gdn_example::kActRange, rng);
  const std::vector<T> mixed_ba =
      gdn_example::random_vector<T>(size_t(tokens) * 2 * Hv, gdn_example::kGateRange, rng);
  const std::vector<T> weight =
      gdn_example::random_vector<T>(size_t(conv_dim) * c.width, kConvWeightRange, rng);
  const std::vector<T> bias = gdn_example::random_vector<T>(conv_dim, kConvBiasRange, rng);
  const std::vector<T> conv_state = gdn_example::random_vector<T>(
      size_t(pool_slots) * in.stride_slot, gdn_example::kActRange, rng);
  const std::vector<float> A_log = gdn_example::random_vector<float>(
      Hv, gdn_example::kALogMin, gdn_example::kALogMax, rng);
  const std::vector<float> dt_bias = gdn_example::random_vector<float>(Hv, gdn_example::kGateRange, rng);
  const size_t state_elems = size_t(batch) * Hv * Dv * Dk;
  const std::vector<float> ssm_state =
      gdn_example::random_vector<float>(state_elems, gdn_example::kStateRange, rng);
  in.mixed_qkvz = to_float(mixed_qkvz);
  in.mixed_ba = to_float(mixed_ba);
  in.weight = to_float(weight);
  if (c.bias) in.bias = to_float(bias);
  in.conv_state = to_float(conv_state);

  std::vector<T> weight_tap_major(weight.size());
  for (int ch = 0; ch < conv_dim; ++ch) {
    for (int j = 0; j < c.width; ++j) weight_tap_major[size_t(j) * conv_dim + ch] = weight[size_t(ch) * c.width + j];
  }
  std::vector<int> identity(batch);
  for (int i = 0; i < batch; ++i) identity[i] = i;
  std::vector<char> state_flags(in.has_state.begin(), in.has_state.end());

  // ---- device inputs ----
  DeviceBuffer<T> d_mixed_qkvz(mixed_qkvz.size()), d_mixed_ba(mixed_ba.size()), d_weight(weight.size()),
      d_weight_tap_major(c.tap_major ? weight.size() : 0), d_weight_tmp(c.tap_major ? 0 : weight.size()),
      d_bias(c.bias ? bias.size() : 0), d_conv_state(conv_state.size());
  DeviceBuffer<int> d_seq_start(seq_start.size()), d_slots(batch), d_identity(batch);
  DeviceBuffer<char> d_state_flags(state_flags.size());
  DeviceBuffer<float> d_A_log(Hv), d_dt_bias(Hv), d_ssm_initial(state_elems), d_ssm_state(state_elems);
  upload(d_mixed_qkvz, mixed_qkvz);
  upload(d_mixed_ba, mixed_ba);
  upload(d_weight, weight);
  if (c.tap_major) upload(d_weight_tap_major, weight_tap_major);
  if (c.bias) upload(d_bias, bias);
  upload(d_conv_state, conv_state);
  upload(d_seq_start, seq_start);
  upload(d_slots, in.slots);
  upload(d_identity, identity);
  upload(d_state_flags, state_flags);
  upload(d_A_log, A_log);
  upload(d_dt_bias, dt_bias);
  upload(d_ssm_initial, ssm_state);
  const bool* has_initial_state =
      pass_state_flags ? reinterpret_cast<const bool*>(d_state_flags.ptr) : nullptr;

  // ---- arguments ----
  gdn::GDNConvArguments conv{};
  conv.batch_size = batch;
  conv.total_seqlen = tokens;
  conv.total_virtual_seqlen = c.packed && c.infer_extent ? 0 : virtual_tokens;
  conv.num_k_heads = Hk;
  conv.num_v_heads = Hv;
  conv.head_k_dim = Dk;
  conv.head_v_dim = Dv;
  conv.conv_width = c.width;
  conv.mixed_qkvz = d_mixed_qkvz.ptr;
  conv.mixed_ba = d_mixed_ba.ptr;
  conv.conv_weight = d_weight.ptr;
  conv.conv_weight_tap_major = c.tap_major ? d_weight_tap_major.ptr : nullptr;
  conv.conv_weight_tap_major_tmp = c.tap_major ? nullptr : d_weight_tmp.ptr;
  conv.conv_bias = c.bias ? d_bias.ptr : nullptr;
  conv.query_start_loc = d_seq_start.ptr;
  conv.cache_indices = d_slots.ptr;
  conv.has_initial_state = has_initial_state;
  conv.token_indx = nullptr;
  conv.conv_state = d_conv_state.ptr;
  conv.conv_state_stride_slot = in.stride_slot;
  conv.conv_state_stride_tap = in.stride_tap;
  conv.conv_state_stride_chan = 1;
  conv.activation = c.activation;
  conv.fuse_l2norm = c.fuse_l2norm;
  conv.fuse_l2norm_scale_q = c.fuse_l2norm_scale_q;
  conv.reorder_input = c.reorder_input;
  conv.pad_slot_id = in.pad_slot_id;
  conv.mixed_qkvz_row_elems = c.row_pad > 0 ? in.row_elems : 0;
  conv.packed_outputs = c.packed;
  conv.chunk_blocked_outputs = c.chunk_blocked;
  conv.placement = c.placement;
  conv.round_v = c.round_v;

  gdn::GDNArguments args{};
  args.batch_size = batch;
  args.total_seqlen = tokens;
  args.total_virtual_seqlen = virtual_tokens;
  args.num_k_heads = Hk;
  args.num_v_heads = Hv;
  args.head_k_dim = Dk;
  args.head_v_dim = Dv;
  args.ssm_state_stride_0 = Hv * Dv * Dk;
  args.packed_inputs = c.packed;
  args.qk_prenormalized = c.fuse_l2norm;
  args.scale = c.scale;
  args.A_log = d_A_log.ptr;
  args.dt_bias = nullptr;
  args.dt_bias_f32 = d_dt_bias.ptr;
  // The conv and the chunk kernels share the int32 starts, as the in-kernel conv requires.
  args.query_start_loc = d_seq_start.ptr;
  // The SSM state is one slot per sequence; has_initial_state gates it as it gates the conv.
  args.cache_indices = d_identity.ptr;
  args.has_initial_state = has_initial_state;
  args.ssm_state_initial = d_ssm_initial.ptr;
  args.ssm_state = d_ssm_state.ptr;

  const gdn::GDNWorkspaceSizes ws = gdn::get_workspace_sizes(args);
  const bool gate_workspaces = c.packed || c.gate_workspaces;
  DeviceBuffer<T> A_ws(ws.A_elems), o2_ws(ws.o2_elems);
  DeviceBuffer<int> seq_info_ws(ws.seq_info_elems);
  DeviceBuffer<float> qk_norm_ws(ws.qk_norm_elems), g_cumsum_ws(gate_workspaces ? ws.g_cumsum_elems : 0),
      beta_ws(gate_workspaces ? ws.beta_elems : 0);
  args.A_workspace = A_ws.ptr;
  args.o2_workspace = o2_ws.ptr;
  args.seq_info_workspace = seq_info_ws.ptr;
  args.qk_norm_workspace = qk_norm_ws.ptr;
  args.g_cumsum_workspace = g_cumsum_ws.ptr;
  args.beta_workspace = beta_ws.ptr;

  // The placement decides which of v, a and b the call touches.
  const gdn::GDNConvLaunchPlan plan = gdn::get_conv_launch_plan<T>(queue, conv, args);
  const bool in_chunk_kernels = !c.conv_only && plan.placement == gdn::ConvPlacement::kChunkKernels;
  if (!c.conv_only && c.check_placement && in_chunk_kernels != c.expect_chunk_kernels) {
    return fail(c.expect_chunk_kernels ? "the launcher ran the conv as the separate kernel"
                                       : "the launcher ran the conv in the chunk kernels");
  }
  const int out_rows = !c.packed ? virtual_tokens : c.chunk_blocked ? round_up(tokens, kBlockedRows) : tokens;
  const int gate_rows = c.packed ? tokens : virtual_tokens;
  const size_t v_elems = c.conv_only ? size_t(out_rows) * Hv * Dv : plan.v_elems;
  const size_t gate_elems = c.conv_only ? size_t(Hv) * gate_rows : plan.gate_elems;
  const size_t z_elems = size_t(tokens) * in.z_dim();
  DeviceBuffer<T> d_q(size_t(out_rows) * Hk * Dk), d_k(size_t(out_rows) * Hk * Dk), d_v(v_elems),
      d_out(size_t(tokens) * Hv * Dv),
      d_z(c.z == ZOutput::kNone ? 0 : z_elems + (c.z == ZOutput::kMisaligned ? kMisalignElems : 0));
  DeviceBuffer<float> d_a(gate_elems), d_b(gate_elems);
  T* z_ptr = c.z == ZOutput::kNone ? nullptr : d_z.ptr + (c.z == ZOutput::kMisaligned ? kMisalignElems : 0);
  conv.q = d_q.ptr;
  conv.k = d_k.ptr;
  conv.v = d_v.ptr;
  conv.a = d_a.ptr;
  conv.b = d_b.ptr;
  conv.z = z_ptr;
  args.q = d_q.ptr;
  args.k = d_k.ptr;
  args.v = d_v.ptr;
  args.a = d_a.ptr;
  args.b = d_b.ptr;
  args.core_attn_out = d_out.ptr;

  const int segments = c.conv_only ? 1 : plan.cp_segments;
  DeviceBuffer<float> cp_state_ws(segments > 1 ? ws.cp_state_elems : 0);
  args.cp_state_workspace = cp_state_ws.ptr;

  cutlass::Status status = cutlass::Status::kSuccess;
  auto launch = [&] {
    if (status != cutlass::Status::kSuccess) return;
    status = c.conv_only ? gdn::chunk_causal_conv1d_launch<T>(queue, conv)
                         : gdn::chunk_gdn_with_conv_launch<T, StateT>(queue, conv, args);
  };

  bool passed = true;
  if (opt.verify) {
    launch();
    queue.wait_and_throw();
    if (c.expect_rejected) {
      if (status != cutlass::Status::kErrorInvalidProblem) return fail("the launcher accepted the problem");
      std::cout << "  rejected, as required\nDisposition: Passed" << std::endl;
      return true;
    }
    if (status != cutlass::Status::kSuccess) return fail("the launcher rejected the problem");

    const gdn_example::ConvOutput ref = gdn_example::reference_conv(in);
    // Where each real token sits in the outputs: chunk-padded or packed rows.
    std::vector<int> row_of(tokens);
    for (int i = 0; i < batch; ++i) {
      for (int t = 0; t < c.lengths[i]; ++t) {
        row_of[seq_start[i] + t] = c.packed ? seq_start[i] + t : virtual_start[i] + t;
      }
    }
    auto check_rows = [&](char const* what, DeviceBuffer<T> const& buf, std::vector<float> const& packed,
                          int heads, int head_dim) {
      if (c.chunk_blocked) {
        return gdn_example::matches(what, gather_blocked(buf.download(), tokens, heads, head_dim), packed);
      }
      return gdn_example::matches(what, buf.download(), scatter_rows(packed, heads * head_dim, row_of, out_rows));
    };
    passed = check_rows("q", d_q, ref.q, Hk, Dk) && passed;
    passed = check_rows("k", d_k, ref.k, Hk, Dk) && passed;
    passed = gdn_example::matches("conv state", d_conv_state.download(), ref.conv_state) && passed;
    if (c.z != ZOutput::kNone) {
      passed = gdn_example::matches("z", download<T>(z_ptr, z_elems), ref.z) && passed;
    }
    /* The separate conv stores v and the raw head-major gates; the chunk launches
     * then only read b, and a too when the cumsum has its own workspace. */
    if (!in_chunk_kernels) {
      passed = check_rows("v", d_v, ref.v, Hv, Dv) && passed;
      passed = gdn_example::matches("b", d_b.download(), scatter_gate(ref.b, Hv, row_of, gate_rows)) && passed;
      if (c.conv_only || gate_workspaces) {
        passed = gdn_example::matches("a", d_a.download(), scatter_gate(ref.a, Hv, row_of, gate_rows)) && passed;
      }
    }

    if (!c.conv_only) {
      // The recurrence reads q/k/v as stage 0 stores them, rounded to T.
      auto rounded = [](std::vector<float> const& x) { return to_float(to_device_type(x)); };
      gdn_example::RecurrenceInput rin;
      rin.num_k_heads = Hk;
      rin.num_v_heads = Hv;
      rin.head_k_dim = Dk;
      rin.head_v_dim = Dv;
      rin.seq_start = seq_start;
      rin.q = rounded(ref.q);
      rin.k = rounded(ref.k);
      rin.v = rounded(ref.v);
      rin.alpha.resize(ref.a.size());
      rin.beta.resize(ref.b.size());
      for (size_t i = 0; i < ref.a.size(); ++i) {
        const int vh = static_cast<int>(i % Hv);
        rin.alpha[i] = gdn_example::fused_alpha(ref.a[i], A_log[vh], dt_bias[vh]);
        rin.beta[i] = gdn_example::sigmoid(ref.b[i]);
      }
      /* q's scale: stage 0's under the fused norm (folded into q, so the
       * recurrence's renorm keeps it), else GDNArguments::scale or its default. */
      rin.l2norm = true;
      rin.q_scale = c.fuse_l2norm ? (c.fuse_l2norm_scale_q ? 0.0f : (c.scale != 0.0f ? c.scale : 1.0f))
                                  : c.scale;
      rin.state = ssm_state;
      rin.has_state = in.has_state;
      const gdn_example::RecurrenceOutput rref = gdn_example::reference_recurrence(rin);
      passed = gdn_example::matches("output", d_out.download(), rref.out) && passed;
      passed = gdn_example::matches("final state", d_ssm_state.download(), rref.state) && passed;
    }
    std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  }

  if (timed) {
    const double seconds = gdn_example::time_launches(opt, launch);
    if (status != cutlass::Status::kSuccess) return fail("the launcher rejected the problem");
    gdn_example::print_performance(seconds, prefill_conv_flops(c, tokens), prefill_conv_bytes(c, tokens));
  }
  return passed;
}

/* ConvPlacement::kChunkKernels at every instance their source builds: widths 2-4, V
 * rounded or fp32, one or two dk tiles, launch 2 with and without its prefetch.
 * The other arguments rotate over the cases so each runtime branch the in-kernel
 * conv has is taken somewhere. */
std::vector<ConvCase> chunk_kernel_cases() {
  /* 16 k-heads reach launch 1's item cut with few chunks. 16 v-heads of 64 keep
   * launch 2 within a wave at batch <= 5; 32 of 128 leave it from batch 2. */
  constexpr int kHeads = 16;
  constexpr int kPrefetchHeadV = 64, kNoPrefetchHeadV = 128;
  const std::vector<std::vector<int>> lengths = {{100}, {70, 1, 130}, {64, 129}};
  constexpr gdn::ConvAct kActs[] = {gdn::ConvAct::silu, gdn::ConvAct::none, gdn::ConvAct::swish};
  constexpr StateMode kStates[] = {StateMode::kAll, StateMode::kAlternate, StateMode::kNone};

  std::vector<ConvCase> cases;
  int i = 0;
  for (int width : {2, 3, 4}) {
    for (bool round_v : {true, false}) {
      for (int dk_tiles : {1, 2}) {
        for (bool prefetch : {true, false}) {
          ConvCase c;
          c.placement = gdn::ConvPlacement::kChunkKernels;
          c.expect_chunk_kernels = true;
          c.fill_launch1 = true;
          c.width = width;
          c.round_v = round_v;
          c.num_k_heads = kHeads;
          c.head_k_dim = dk_tiles * gdn::kChunkSize;
          c.num_v_heads = prefetch ? kHeads : 2 * kHeads;
          c.head_v_dim = prefetch ? kPrefetchHeadV : kNoPrefetchHeadV;
          c.prefetch = prefetch ? Launch2Prefetch::kOn : Launch2Prefetch::kOff;
          c.lengths = lengths[i % lengths.size()];
          c.packed = i % 2 == 1;
          c.reorder_input = i % 3 == 1;
          // A z-less pre-split row, its pitch a 64 B multiple; otherwise z rides in the row.
          c.row_pad = c.reorder_input && i % 4 == 0 ? kBaseAlignElems : 0;
          c.z = c.row_pad == 0 && i % 4 == 2 ? ZOutput::kAligned : ZOutput::kNone;
          c.activation = kActs[i % 3];
          c.bias = i % 4 != 3;
          c.tap_major = i % 5 == 2;
          c.state = kStates[(i / 3) % 3];
          c.state_flags = i % 2 == 0;
          c.state_tap_pad = i % 3 == 2 ? kPitchAlignElems : 0;
          c.gate_workspaces = i % 4 < 2;
          c.scale = i % 7 == 3 ? 0.2f : 0.0f;
          c.name = "chunk_kernels_w" + std::to_string(width) + "_dk" + std::to_string(c.head_k_dim) +
                   (round_v ? "_bf16_v" : "_fp32_v") + (prefetch ? "_prefetch" : "_no_prefetch");
          cases.push_back(c);
          ++i;
        }
      }
    }
  }
  return cases;
}

/* ConvPlacement::kSeparateKernel: stage 0 at every width, plain and with the fused
 * norm, through the whole pipeline; the chunk-blocked layout, which only stage 0
 * writes, through chunk_causal_conv1d_launch alone; and the requests for the
 * in-kernel conv that fall back to the separate one. */
std::vector<ConvCase> separate_cases() {
  std::vector<ConvCase> cases;
  auto add = [&](std::string name, int width) -> ConvCase& {
    cases.emplace_back();
    cases.back().name = std::move(name);
    cases.back().width = width;
    return cases.back();
  };

  // Plain stage 0, one per width.
  {
    ConvCase& c = add("separate_w2", 2);
    c.lengths = {100};
    c.z = ZOutput::kAligned;
  }
  {
    ConvCase& c = add("separate_w3_padded_entry", 3);
    c.lengths = {64, 1, 200};
    c.activation = gdn::ConvAct::none;
    c.bias = false;
    c.state = StateMode::kAlternate;
    c.pad_entry = 1;
    c.z = ZOutput::kMisaligned;
  }
  {
    ConvCase& c = add("separate_w4_packed_empty_sequence", 4);
    c.lengths = {130, 0, 70};
    c.packed = true;
    c.reorder_input = true;
    c.activation = gdn::ConvAct::swish;
    c.state = StateMode::kAlternate;
    c.tap_major = true;
    c.z = ZOutput::kAligned;
  }
  {
    // A z-less row whose pitch is 16 B but not 64 B aligned, and the cumsum written into a.
    ConvCase& c = add("separate_w5_row_pitch_16b", 5);
    c.lengths = {3, 90};
    c.reorder_input = true;
    c.row_pad = kPitchAlignElems;
    c.head_k_dim = c.head_v_dim = gdn::kChunkSize;
    c.num_v_heads = c.num_k_heads;
    c.gate_workspaces = false;
    c.state_tap_pad = kPitchAlignElems;
  }
  {
    // The in-kernel conv is built for widths up to kMaxChunkKernelConvWidth only.
    ConvCase& c = add("chunk_kernels_request_w6_falls_back", 6);
    c.placement = gdn::ConvPlacement::kChunkKernels;
    c.lengths = {150, 40};
    c.packed = true;
    c.pad_entry = 0;
    c.state = StateMode::kNone;
  }
  {
    ConvCase& c = add("separate_w7_packed_inferred_extent", 7);
    c.lengths = {7, 64};
    c.packed = true;
    c.infer_extent = true;
    c.scale = 0.3f;
    c.state = StateMode::kNone;
  }
  {
    ConvCase& c = add("separate_w8", 8);
    c.lengths = {300};
    c.z = ZOutput::kAligned;
    c.state_flags = true;
    c.state_tap_pad = kPitchAlignElems;
  }

  // Stage 0 with the fused q/k norm; width 8 has no fused norm, and the launcher must reject it.
  for (bool blocked : {false, true}) {
    ConvCase& c = add(blocked ? "conv_only_blocked_fused_norm_w8_rejected" : "separate_fused_norm_w8_rejected",
                      gdn::kMaxConvWidth);
    c.fuse_l2norm = true;
    c.conv_only = blocked;
    c.packed = blocked;
    c.chunk_blocked = blocked;
    c.expect_rejected = true;
  }
  {
    ConvCase& c = add("separate_fused_norm_w2", 2);
    c.fuse_l2norm = true;
    c.lengths = {100, 30};
    c.state = StateMode::kAlternate;
  }
  {
    // q left unscaled by stage 0; GDNArguments::scale scales the output instead.
    ConvCase& c = add("separate_fused_norm_w3_unscaled_q", 3);
    c.fuse_l2norm = true;
    c.fuse_l2norm_scale_q = false;
    c.scale = 0.25f;
    c.lengths = {65};
    c.packed = true;
  }
  {
    // The fused norm is one of the features the in-kernel conv does not implement.
    ConvCase& c = add("chunk_kernels_request_fused_norm_w4_falls_back", 4);
    c.placement = gdn::ConvPlacement::kChunkKernels;
    c.fuse_l2norm = true;
    c.lengths = {200, 64};
    c.reorder_input = true;
    c.pad_entry = 1;
  }
  {
    ConvCase& c = add("separate_fused_norm_w5", 5);
    c.fuse_l2norm = true;
    c.lengths = {1, 64, 77};
    c.head_k_dim = c.head_v_dim = gdn::kChunkSize;
    c.num_v_heads = c.num_k_heads;
    c.activation = gdn::ConvAct::none;
    c.z = ZOutput::kMisaligned;
  }
  {
    ConvCase& c = add("separate_fused_norm_w6", 6);
    c.fuse_l2norm = true;
    c.lengths = {128};
    c.packed = true;
    c.bias = false;
    c.state = StateMode::kNone;
  }
  {
    ConvCase& c = add("separate_fused_norm_w7", 7);
    c.fuse_l2norm = true;
    c.lengths = {5, 95};
    c.tap_major = true;
    c.state = StateMode::kAlternate;
  }

  // Chunk-blocked q/k/v (packed by definition), stage 0 alone.
  for (bool fused : {false, true}) {
    for (int width = 2; width <= gdn::kMaxConvWidth; ++width) {
      if (fused && width == gdn::kMaxConvWidth) continue;
      ConvCase& c = add(std::string(fused ? "conv_only_blocked_fused_norm_w" : "conv_only_blocked_w") +
                            std::to_string(width),
                        width);
      c.conv_only = true;
      c.fuse_l2norm = fused;
      c.packed = true;
      c.chunk_blocked = true;
      // Blocks that straddle sequences and a partial last block.
      c.lengths = width % 2 == 0 ? std::vector<int>{21, 40} : std::vector<int>{9, 1, 30};
      // head_dim 128 is the compile-time store path, 64 the runtime one.
      if (width % 3 == 0) {
        c.head_k_dim = c.head_v_dim = gdn::kChunkSize;
        c.num_v_heads = c.num_k_heads;
      }
      c.reorder_input = width % 2 == 1;
      c.state = width % 3 == 1 ? StateMode::kAlternate : StateMode::kAll;
      c.pad_entry = width == 4 ? 1 : -1;
      c.z = width == 5 ? ZOutput::kAligned : ZOutput::kNone;
      c.infer_extent = width % 2 == 0;
    }
  }

  // Too few (chunk, k_head) items for launch 1: the in-kernel conv falls back.
  {
    ConvCase& c = add("chunk_kernels_request_short_prefill_falls_back", 4);
    c.placement = gdn::ConvPlacement::kChunkKernels;
    c.lengths = {100};
  }
  return cases;
}

/// One small separate-placement case: weight transpose, stage 0, its commit and the two chunk launches.
ConvCase sim_case() {
  ConvCase c;
  c.name = "sim_separate_w4";
  c.num_k_heads = 1;
  c.num_v_heads = 2;
  c.lengths = {gdn::kChunkSize};
  return c;
}

/* Problems the conv launchers must reject, one per check, and the empty problems they
 * must accept as no-ops. The base is a valid one-sequence padded prefill; each entry
 * breaks one rule of it, through the launcher that holds the check. No call may write:
 * every buffer the launchers take, outputs, state, the weight-transpose workspace and
 * the chunk workspaces included, is compared bit-exact with its initial fill. Then the
 * base itself must be accepted through both entries, so each rejection is that
 * entry's alone. Rules that only steer get_conv_launch_plan to the separate kernel are
 * checked as such.
 *
 * Unreachable, so not listed: conv_tiled_validate's negative extent (a padded one is
 * the empty no-op, a packed one rejected before) and its kConvPosPerTile < taps check
 * (taps <= kMaxConvWidth - 1 < kConvPosPerTile); conv_fused_norm_ok's empty work-group
 * (32 | head_k_dim > 0 gives a block); and in chunk_gdn_with_conv_in_chunk_kernels the
 * fused-norm, chunk-blocked, width > kMaxChunkKernelConvWidth, head_k_dim, row pitch,
 * int64-starts and shared-starts checks and the empty extent, which
 * chunk_kernels_fall_back routes to the separate kernel first. */
bool run_launcher_rejections(int seed) {
  using gdn_example::DeviceBuffer;
  constexpr int kHk = 1, kHv = 2, kHead = 128, kWidth = 4, kTokens = gdn::kChunkSize;
  constexpr int kTaps = kWidth - 1, kPoolSlots = 2;
  constexpr int kConvDim = 2 * kHk * kHead + kHv * kHead;
  constexpr int kRowElems = kConvDim + kHv * kHead;  // z rides in the row
  constexpr int kSlotStride = kTaps * kConvDim;      // a 64 B multiple
  constexpr int kUnalignedHeadDim = 48;              // a multiple of 16, not of 32
  /* Past kConvMaxQkBlkPerSg q/k blocks per sub-group: 18 blocks over 8 sub-groups. */
  constexpr int kOverNormHeadDim = 9 * detail::kConvChanPerBlock;
  constexpr int kBlockedRowLimit = 1 << 24;          // block2D surface height
  constexpr float kPrescaledScale = 0.5f;
  sycl::queue queue = compat::get_default_queue();

  std::mt19937 rng(seed);
  auto fill = [&](size_t n) { return gdn_example::random_vector<T>(n, gdn_example::kActRange, rng); };
  auto fill_f = [&](size_t n) { return gdn_example::random_vector<float>(n, gdn_example::kActRange, rng); };
  const std::vector<int> seq_start = {0, kTokens}, slots = {1};
  const size_t qk_elems = size_t(kTokens) * kHk * kHead, v_elems = size_t(kTokens) * kHv * kHead;
  const size_t state_elems = size_t(kHv) * kHead * kHead;
  const std::vector<T> h_q = fill(qk_elems), h_k = fill(qk_elems), h_v = fill(v_elems), h_z = fill(v_elems),
                       h_out = fill(v_elems), h_conv_state = fill(size_t(kPoolSlots) * kSlotStride);
  const std::vector<float> h_a = fill_f(size_t(kHv) * kTokens), h_b = fill_f(size_t(kHv) * kTokens),
                           h_state = fill_f(state_elems);

  DeviceBuffer<T> mixed_qkvz(size_t(kTokens) * kRowElems), mixed_ba(size_t(kTokens) * 2 * kHv),
      weight(size_t(kConvDim) * kWidth), weight_tmp(size_t(kConvDim) * kWidth), q(qk_elems), k(qk_elems),
      v(v_elems), z(v_elems), out(v_elems), conv_state(h_conv_state.size());
  DeviceBuffer<int> d_seq_start(seq_start.size()), d_slots(slots.size()), identity(1);
  DeviceBuffer<float> a(h_a.size()), b(h_b.size()), A_log(kHv), dt_bias(kHv), ssm_state(state_elems),
      g_cumsum(h_a.size()), beta(h_b.size()), qk_norm(2 * kHk * kTokens);
  DeviceBuffer<T> A_ws(size_t(kHv) * kTokens * gdn::kChunkSize), o2_ws(size_t(kHk) * kTokens * gdn::kChunkSize);
  DeviceBuffer<int> seq_info(3 * 2);
  q.upload(h_q), k.upload(h_k), v.upload(h_v), z.upload(h_z), out.upload(h_out);
  conv_state.upload(h_conv_state), a.upload(h_a), b.upload(h_b), ssm_state.upload(h_state);
  d_seq_start.upload(seq_start), d_slots.upload(slots), identity.upload({0});
  // Inputs and workspaces start from noise too, so a stray write to any of them shows.
  const std::vector<T> h_mixed_qkvz = fill(mixed_qkvz.count), h_mixed_ba = fill(mixed_ba.count),
                       h_weight = fill(weight.count), h_weight_tmp = fill(weight_tmp.count),
                       h_A_ws = fill(A_ws.count), h_o2_ws = fill(o2_ws.count);
  const std::vector<float> h_g_cumsum = fill_f(g_cumsum.count), h_beta = fill_f(beta.count),
                           h_qk_norm = fill_f(qk_norm.count);
  const std::vector<float> h_A_log(kHv, gdn_example::kALogMin), h_dt_bias(kHv, 0.0f);
  const std::vector<int> h_seq_info(seq_info.count, -1);
  mixed_qkvz.upload(h_mixed_qkvz), mixed_ba.upload(h_mixed_ba), weight.upload(h_weight);
  weight_tmp.upload(h_weight_tmp), A_ws.upload(h_A_ws), o2_ws.upload(h_o2_ws);
  g_cumsum.upload(h_g_cumsum), beta.upload(h_beta), qk_norm.upload(h_qk_norm);
  A_log.upload(h_A_log), dt_bias.upload(h_dt_bias), seq_info.upload(h_seq_info);

  gdn::GDNConvArguments conv{};
  conv.batch_size = 1;
  conv.total_seqlen = conv.total_virtual_seqlen = kTokens;
  conv.num_k_heads = kHk;
  conv.num_v_heads = kHv;
  conv.head_k_dim = conv.head_v_dim = kHead;
  conv.conv_width = kWidth;
  conv.mixed_qkvz = mixed_qkvz.ptr;
  conv.mixed_ba = mixed_ba.ptr;
  conv.conv_weight = weight.ptr;
  conv.conv_weight_tap_major_tmp = weight_tmp.ptr;
  conv.query_start_loc = d_seq_start.ptr;
  conv.cache_indices = d_slots.ptr;
  conv.conv_state = conv_state.ptr;
  conv.conv_state_stride_slot = kSlotStride;
  conv.conv_state_stride_tap = kConvDim;
  conv.conv_state_stride_chan = 1;
  conv.q = q.ptr, conv.k = k.ptr, conv.v = v.ptr, conv.a = a.ptr, conv.b = b.ptr, conv.z = z.ptr;

  gdn::GDNArguments args{};
  args.batch_size = 1;
  args.total_seqlen = args.total_virtual_seqlen = kTokens;
  args.num_k_heads = kHk;
  args.num_v_heads = kHv;
  args.head_k_dim = args.head_v_dim = kHead;
  args.ssm_state_stride_0 = int(state_elems);
  args.q = q.ptr, args.k = k.ptr, args.v = v.ptr, args.a = a.ptr, args.b = b.ptr;
  args.A_log = A_log.ptr;
  args.dt_bias_f32 = dt_bias.ptr;
  args.query_start_loc = d_seq_start.ptr;
  args.cache_indices = identity.ptr;
  args.core_attn_out = out.ptr;
  args.ssm_state = ssm_state.ptr;
  args.A_workspace = A_ws.ptr;
  args.o2_workspace = o2_ws.ptr;
  args.seq_info_workspace = seq_info.ptr;
  args.qk_norm_workspace = qk_norm.ptr;
  args.g_cumsum_workspace = g_cumsum.ptr;
  args.beta_workspace = beta.ptr;

  /* The in-kernel conv's base: the request, and an extent with launch 1's item cut.
   * Nothing launches from it, so the buffers need not cover the extent. */
  const int in_kernel_extent =
      round_up(launch1_groups(queue), 2 * kHk) / (2 * kHk) * gdn::kChunkSize;
  auto in_kernels = [in_kernel_extent](gdn::GDNConvArguments& c, gdn::GDNArguments& g) {
    c.placement = gdn::ConvPlacement::kChunkKernels;
    c.total_virtual_seqlen = g.total_virtual_seqlen = in_kernel_extent;
  };

  enum class Entry { kConv, kPipeline };
  using Mutate = std::function<void(gdn::GDNConvArguments&, gdn::GDNArguments&)>;
  struct Mutation {
    char const* what;
    Entry entry;
    Mutate mutate;
  };
  using C = gdn::GDNConvArguments;
  using G = gdn::GDNArguments;
  const Mutation invalid[] = {
      // chunk_causal_conv1d_launch
      {"packed with a negative extent", Entry::kConv, [](C& c, G&) { c.packed_outputs = true; c.total_virtual_seqlen = -1; }},
      {"no k heads", Entry::kConv, [](C& c, G&) { c.num_k_heads = 0; }},
      {"no v heads", Entry::kConv, [](C& c, G&) { c.num_v_heads = 0; }},
      {"head_k_dim 0", Entry::kConv, [](C& c, G&) { c.head_k_dim = 0; }},
      {"head_v_dim 0", Entry::kConv, [](C& c, G&) { c.head_v_dim = 0; }},
      {"num_v_heads not a multiple of num_k_heads", Entry::kConv, [](C& c, G&) { c.num_k_heads = 2; c.num_v_heads = 3; }},
      {"width 1", Entry::kConv, [](C& c, G&) { c.conv_width = 1; }},
      {"width past kMaxConvWidth", Entry::kConv, [](C& c, G&) { c.conv_width = gdn::kMaxConvWidth + 1; }},
      {"padded, no real tokens", Entry::kConv, [](C& c, G&) { c.total_seqlen = 0; }},
      {"more real tokens than the extent", Entry::kConv, [](C& c, G&) { c.total_seqlen = c.total_virtual_seqlen + 1; }},
      // conv_tiled_validate
      {"token_indx set", Entry::kConv, [](C& c, G&) { c.token_indx = c.query_start_loc; }},
      {"no tap-major weights and no workspace", Entry::kConv, [](C& c, G&) { c.conv_weight_tap_major_tmp = nullptr; }},
      {"z-less row in the per-k-head order", Entry::kConv, [](C& c, G&) { c.mixed_qkvz_row_elems = kConvDim; c.z = nullptr; }},
      {"z-less row with z", Entry::kConv, [](C& c, G&) { c.reorder_input = true; c.mixed_qkvz_row_elems = kConvDim; }},
      {"z-less row shorter than conv_dim", Entry::kConv, [](C& c, G&) {
         c.reorder_input = true; c.z = nullptr; c.mixed_qkvz_row_elems = kConvDim - kPitchAlignElems; }},
      {"z-less row off 16 B", Entry::kConv, [](C& c, G&) {
         c.reorder_input = true; c.z = nullptr; c.mixed_qkvz_row_elems = kConvDim + 1; }},
      {"head_k_dim off the 32-channel block", Entry::kConv, [](C& c, G&) { c.head_k_dim = kUnalignedHeadDim; }},
      {"kv_ratio * head_v_dim off the 32-channel block", Entry::kConv, [](C& c, G&) {
         c.num_v_heads = kHk; c.head_v_dim = kUnalignedHeadDim; }},
      {"channel-strided state", Entry::kConv, [](C& c, G&) { c.conv_state_stride_chan = 2; }},
      {"tap pitch off 16 B", Entry::kConv, [](C& c, G&) { c.conv_state_stride_tap = kConvDim + 1; }},
      {"slot pitch off 64 B", Entry::kConv, [](C& c, G&) { c.conv_state_stride_slot = kSlotStride + kPitchAlignElems; }},
      {"extent off the 8-token tile", Entry::kConv, [](C& c, G&) { c.total_virtual_seqlen = kTokens + detail::kConvPosPerTile / 2; }},
      {"fused-norm extent off the 16-token tile", Entry::kConv, [](C& c, G&) {
         c.fuse_l2norm = true; c.total_virtual_seqlen = kTokens + detail::kConvPosPerTile; }},
      {"fused norm at width 8", Entry::kConv, [](C& c, G&) { c.fuse_l2norm = true; c.conv_width = gdn::kMaxConvWidth; }},
      {"fused norm past the held q/k blocks", Entry::kConv, [](C& c, G&) { c.fuse_l2norm = true; c.head_k_dim = kOverNormHeadDim; }},
      {"chunk-blocked with padded outputs", Entry::kConv, [](C& c, G&) { c.chunk_blocked_outputs = true; }},
      {"chunk-blocked surface past 24 bits", Entry::kConv, [](C& c, G&) {
         c.chunk_blocked_outputs = c.packed_outputs = true;
         c.total_virtual_seqlen = 0;
         c.total_seqlen = kBlockedRowLimit / kHv + kBlockedRows; }},
      // chunk_gdn_with_conv_launch
      {"packed conv, padded chunk inputs", Entry::kPipeline, [](C& c, G&) { c.packed_outputs = true; }},
      {"conv and chunk total_seqlen apart", Entry::kPipeline, [](C& c, G&) { c.total_seqlen = kTokens - 1; }},
      {"fused norm without qk_prenormalized", Entry::kPipeline, [](C& c, G&) { c.fuse_l2norm = true; }},
      {"qk_prenormalized without the fused norm", Entry::kPipeline, [](C&, G& g) { g.qk_prenormalized = true; }},
      {"token-major gates", Entry::kPipeline, [](C&, G& g) { g.gate_layout = G::GateLayout::kTokenMajor; }},
      {"precomputed gates", Entry::kPipeline, [](C&, G& g) { g.gates_precomputed = true; }},
      {"q scaled by stage 0 and by GDNArguments::scale", Entry::kPipeline, [](C& c, G& g) {
         c.fuse_l2norm = g.qk_prenormalized = true; g.scale = kPrescaledScale; }},
      {"batch sizes apart", Entry::kPipeline, [](C&, G& g) { g.batch_size = 2; }},
      {"padded extents apart", Entry::kPipeline, [](C&, G& g) { g.total_virtual_seqlen = 2 * kTokens; }},
      {"packed conv extent below the chunk one", Entry::kPipeline, [](C& c, G& g) {
         c.packed_outputs = g.packed_inputs = true; g.total_virtual_seqlen = 2 * kTokens; }},
      {"num_k_heads apart", Entry::kPipeline, [](C&, G& g) { g.num_k_heads = kHv; }},
      {"num_v_heads apart", Entry::kPipeline, [](C&, G& g) { g.num_v_heads = 2 * kHv; }},
      {"head_k_dim apart", Entry::kPipeline, [](C&, G& g) { g.head_k_dim = gdn::kChunkSize; }},
      {"head_v_dim apart", Entry::kPipeline, [](C&, G& g) { g.head_v_dim = gdn::kChunkSize; }},
      {"stage-0 rejection through the pipeline", Entry::kPipeline, [](C& c, G&) { c.conv_width = 1; }},
      // chunk_gdn_with_conv_in_chunk_kernels
      {"in-kernel conv at width 1", Entry::kPipeline, [&](C& c, G& g) { in_kernels(c, g); c.conv_width = 1; }},
      {"in-kernel conv with token_indx", Entry::kPipeline, [&](C& c, G& g) { in_kernels(c, g); c.token_indx = c.query_start_loc; }},
      {"in-kernel conv, padded, with neither b nor beta_workspace", Entry::kPipeline, [&](C& c, G& g) {
         in_kernels(c, g); c.b = nullptr; g.b = nullptr; g.beta_workspace = nullptr; }},
  };
  const Mutation empty[] = {
      {"stage 0, batch 0", Entry::kConv, [](C& c, G&) { c.batch_size = 0; }},
      {"stage 0, padded extent 0", Entry::kConv, [](C& c, G&) { c.total_seqlen = c.total_virtual_seqlen = 0; }},
      {"stage 0, packed, no real tokens", Entry::kConv, [](C& c, G&) {
         c.packed_outputs = true; c.total_seqlen = c.total_virtual_seqlen = 0; }},
      {"pipeline, batch 0", Entry::kPipeline, [](C& c, G& g) { c.batch_size = g.batch_size = 0; }},
      {"pipeline, packed, no real tokens", Entry::kPipeline, [](C& c, G& g) {
         c.packed_outputs = g.packed_inputs = true;
         c.total_seqlen = g.total_seqlen = c.total_virtual_seqlen = g.total_virtual_seqlen = 0; }},
      {"in-kernel conv, batch 0", Entry::kPipeline, [&](C& c, G& g) { in_kernels(c, g); c.batch_size = g.batch_size = 0; }},
  };
  /* Rules that send a kChunkKernels request to the separate kernel; the base request
   * itself must stay in the chunk kernels. */
  const Mutation fallbacks[] = {
      {"fused norm", Entry::kPipeline, [](C& c, G& g) { c.fuse_l2norm = g.qk_prenormalized = true; }},
      {"chunk-blocked outputs", Entry::kPipeline, [](C& c, G&) { c.chunk_blocked_outputs = true; }},
      {"width past kMaxChunkKernelConvWidth", Entry::kPipeline, [](C& c, G&) { c.conv_width = gdn::kMaxChunkKernelConvWidth + 1; }},
      {"int64 starts", Entry::kPipeline, [](C&, G& g) {
         g.query_start_loc_i64 = reinterpret_cast<const int64_t*>(g.query_start_loc); }},
      {"starts not shared", Entry::kPipeline, [](C& c, G&) { c.query_start_loc = c.cache_indices; }},
      {"row pitch off 64 B", Entry::kPipeline, [](C& c, G&) {
         c.reorder_input = true; c.z = nullptr; c.mixed_qkvz_row_elems = kConvDim + kPitchAlignElems; }},
      {"head_k_dim past two dk tiles", Entry::kPipeline, [](C& c, G& g) {
         c.head_k_dim = g.head_k_dim = 3 * gdn::kChunkSize; }},
      {"too few launch-1 items", Entry::kPipeline, [](C& c, G& g) {
         c.total_virtual_seqlen = g.total_virtual_seqlen = kTokens; }},
  };
  constexpr int kInvalid = sizeof(invalid) / sizeof(invalid[0]);
  constexpr int kEmpty = sizeof(empty) / sizeof(empty[0]);
  constexpr int kFallbacks = sizeof(fallbacks) / sizeof(fallbacks[0]);

  bool passed = true;
  int rejected = 0;
  auto call = [&](Mutation const& m) {
    C c = conv;
    G g = args;
    m.mutate(c, g);
    const cutlass::Status s = m.entry == Entry::kConv ? gdn::chunk_causal_conv1d_launch<T>(queue, c)
                                                      : gdn::chunk_gdn_with_conv_launch<T, StateT>(queue, c, g);
    queue.wait_and_throw();
    return s;
  };
  for (Mutation const& m : invalid) {
    if (call(m) != cutlass::Status::kErrorInvalidProblem) {
      std::cout << "  not rejected: " << m.what << "\n";
      passed = false;
    } else {
      ++rejected;
    }
  }
  for (Mutation const& m : empty) {
    if (call(m) != cutlass::Status::kSuccess) {
      std::cout << "  not accepted: " << m.what << "\n";
      passed = false;
    }
  }
  {
    C c = conv;
    G g = args;
    in_kernels(c, g);
    if (gdn::get_conv_launch_plan<T>(queue, c, g).placement != gdn::ConvPlacement::kChunkKernels) {
      std::cout << "  the base in-kernel request runs as the separate kernel\n";
      passed = false;
    }
  }
  for (Mutation const& m : fallbacks) {
    C c = conv;
    G g = args;
    in_kernels(c, g);
    m.mutate(c, g);
    if (gdn::get_conv_launch_plan<T>(queue, c, g).placement != gdn::ConvPlacement::kSeparateKernel) {
      std::cout << "  not sent to the separate kernel: " << m.what << "\n";
      passed = false;
    }
  }

  // Nothing above may have written.
  auto unchanged = [&](char const* what, auto const& buf, auto const& initial) {
    const auto now = buf.download();
    if (std::memcmp(now.data(), initial.data(), initial.size() * sizeof(initial[0])) == 0) return true;
    std::cout << "  " << what << " was written\n";
    return false;
  };
  passed = unchanged("q", q, h_q) && passed;
  passed = unchanged("k", k, h_k) && passed;
  passed = unchanged("v", v, h_v) && passed;
  passed = unchanged("z", z, h_z) && passed;
  passed = unchanged("a", a, h_a) && passed;
  passed = unchanged("b", b, h_b) && passed;
  passed = unchanged("core_attn_out", out, h_out) && passed;
  passed = unchanged("conv state", conv_state, h_conv_state) && passed;
  passed = unchanged("SSM state", ssm_state, h_state) && passed;
  passed = unchanged("mixed_qkvz", mixed_qkvz, h_mixed_qkvz) && passed;
  passed = unchanged("mixed_ba", mixed_ba, h_mixed_ba) && passed;
  passed = unchanged("conv weight", weight, h_weight) && passed;
  passed = unchanged("weight-transpose workspace", weight_tmp, h_weight_tmp) && passed;
  passed = unchanged("A workspace", A_ws, h_A_ws) && passed;
  passed = unchanged("o2 workspace", o2_ws, h_o2_ws) && passed;
  passed = unchanged("cumsum workspace", g_cumsum, h_g_cumsum) && passed;
  passed = unchanged("beta workspace", beta, h_beta) && passed;
  passed = unchanged("q/k norm workspace", qk_norm, h_qk_norm) && passed;
  passed = unchanged("seq_info workspace", seq_info, h_seq_info) && passed;
  passed = unchanged("A_log", A_log, h_A_log) && passed;
  passed = unchanged("dt_bias", dt_bias, h_dt_bias) && passed;

  // The base is accepted through both entries; it runs last, since it writes.
  for (Entry entry : {Entry::kConv, Entry::kPipeline}) {
    const cutlass::Status s = call(Mutation{"the base problem", entry, [](C&, G&) {}});
    if (s != cutlass::Status::kSuccess) {
      std::cout << "  the valid base problem was rejected by the "
                << (entry == Entry::kConv ? "conv" : "pipeline") << " launcher (status " << int(s) << ")\n";
      passed = false;
    }
  }
  std::cout << "Conv launchers: " << rejected << " of " << kInvalid << " invalid problems rejected, "
            << kEmpty << " empty problems and " << kFallbacks
            << " in-kernel requests sent to the separate kernel checked\n";
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

/// This driver's own flags, read from the same CommandLine as gdn_example::Options.
struct ConvFlags {
  int conv_width = 4;
  std::string placement = "separate";
  int round_v = 1;
  std::string suite = "coverage";

  void parse(cutlass::CommandLine const& cmd) {
    cmd.get_cmd_line_argument("conv_width", conv_width, conv_width);
    cmd.get_cmd_line_argument("placement", placement, placement);
    cmd.get_cmd_line_argument("round_v", round_v, round_v);
    cmd.get_cmd_line_argument("suite", suite, suite);
  }
};

/// The single problem the shape flags describe.
ConvCase shape_case(gdn_example::Options const& opt, ConvFlags const& flags) {
  ConvCase c;
  c.name = "shape";
  c.check_placement = false;
  c.lengths.assign(opt.batch, opt.seq_len);
  c.num_k_heads = opt.num_k_heads;
  c.num_v_heads = opt.num_v_heads;
  c.head_k_dim = opt.head_k_dim;
  c.head_v_dim = opt.head_v_dim;
  c.width = flags.conv_width;
  c.placement = flags.placement == "chunk_kernels" ? gdn::ConvPlacement::kChunkKernels
                                                   : gdn::ConvPlacement::kSeparateKernel;
  c.round_v = flags.round_v != 0;
  // As the production op calls it: packed real-token rows, the pre-split order, no z.
  c.packed = true;
  c.reorder_input = true;
  return c;
}

}  // namespace

int main(int argc, char const** argv) {
  ConvFlags flags;
  gdn_example::Options opt;
  opt.seq_len = 1024;
  {
    // Throws at the end of this scope on any flag left unread.
    cutlass::CommandLine cmd(argc, argv);
    opt.parse(cmd);
    flags.parse(cmd);
  }
  if (opt.help) {
    opt.print_usage(std::cout, "57_xe35_gdn_prefill_conv", /*has_seq_len=*/true)
        << "  --conv_width=<int>     conv taps + 1, 2 to " << gdn::kMaxConvWidth << " (default 4)\n"
        << "  --placement=<separate|chunk_kernels>  where the conv runs (default separate)\n"
        << "  --round_v=<0|1>        chunk_kernels: round the in-kernel V to bf16\n"
        << "  --suite=<coverage|sim> the case list to run without shape flags (default coverage)\n";
    return 0;
  }
  if (flags.placement != "separate" && flags.placement != "chunk_kernels") {
    std::cerr << "Error: --placement must be separate or chunk_kernels\n";
    return -1;
  }
  if (opt.shape_given) {
    ConvCase c = shape_case(opt, flags);
    const bool passed = run_case(c, opt, /*timed=*/true);
    return passed ? 0 : -1;
  }

  std::vector<ConvCase> cases;
  if (flags.suite == "sim") {
    cases.push_back(sim_case());
  } else if (flags.suite == "coverage") {
    cases = chunk_kernel_cases();
    const std::vector<ConvCase> separate = separate_cases();
    cases.insert(cases.end(), separate.begin(), separate.end());
  } else {
    std::cerr << "Error: unknown --suite=" << flags.suite << "\n";
    return -1;
  }

  // A runtime error (a kernel the device image lacks, a launch fault) fails its case only.
  int failures = 0, runs = 0;
  auto count = [&](auto&& run) {
    bool passed = false;
    try {
      passed = run();
    } catch (std::exception const& e) {
      std::cout << "  " << e.what() << "\nDisposition: Failed" << std::endl;
    }
    failures += !passed;
    ++runs;
  };
  for (ConvCase const& c : cases) {
    gdn_example::Options o = opt;
    o.verify = 1;
    count([&] { return run_case(c, o, /*timed=*/false); });
  }
  if (flags.suite == "coverage") count([&] { return run_launcher_rejections(opt.seed); });
  std::cout << runs - failures << " of " << runs << " cases passed" << std::endl;
  return failures == 0 ? 0 : -1;
}
