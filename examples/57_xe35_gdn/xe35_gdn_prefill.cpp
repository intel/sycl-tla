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
 **************************************************************************************************/
/*! \file
    \brief Chunkwise Gated DeltaNet (GDN) prefill on Intel Xe3.5 (CRI) on vendored
           kernel, with a coverage suite over every launch-2 instance and launcher mode.

    The kernel is vendored, copied into vendor/ (see README.md). With a shape
    on the command line the driver runs it the way the production prefill op does: inputs
    packed at real token rows, raw token-major gates, q/k L2-normalized in the kernel,
    the initial state read from its own buffer. One launch is checked against the fp32
    reference in xe35_gdn_example_common.hpp; then --warmup untimed and --iterations
    timed launches run.

    With no shape the coverage suite runs instead, one verified launch per case. Its
    cases reach every launch-2 instance (1 to kMaxDkTiles dk tiles, the state-only
    pass of the context-parallel split, prefetch on and off), every forced launch-1
    v_head split, the exact decay-mask path of strong gates, and the launcher's
    argument forms: precomputed and raw gates, a T-typed or fp32 dt_bias, head-major
    and token-major gates, padded and packed inputs, the cumsum and beta kept in a and
    in workspaces, prenormalized q/k, a nonzero scale, no / int32 / int64
    query_start_loc, varlen batches with empty and partial sequences, mixed and absent
    initial state, the state read in place, and slots scattered in a larger pool. A
    last case checks that the launcher rejects every invalid problem and accepts every
    empty one, writing nothing.

      $ ninja 57_xe35_gdn_prefill_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_bfloat16 --batch=1 --num_v_heads=32 \
          --num_k_heads=16 --seq_len=4096
*/

#include "xe35_gdn_example_common.hpp"

#include "xe35_gdn_prefill_chunk_kernels.hpp"

#include <string>

using T = cutlass::bfloat16_t;
using StateT = float;

/* Nominal chunkwise work per token and v-head: the C x C products K K^T, Q K^T,
 * A (K beta g) and A V, and the D x D state products W S, Q S and K^T V'. A tracking
 * figure, not a utilization claim. */
inline double prefill_flops(gdn_example::Options const& o) {
  const double per_token = double(gdn::kChunkSize) * (3.0 * o.head_k_dim + 2.0 * o.head_v_dim) +
                           3.0 * o.head_k_dim * o.head_v_dim;
  return 2.0 * per_token * o.batch * o.seq_len * o.num_v_heads;
}

/// q/k/v/o, the two fp32 gates, and the state read once and written once.
inline double prefill_bytes(gdn_example::Options const& o) {
  const double tokens = double(o.batch) * o.seq_len;
  const double qk = 2.0 * tokens * o.num_k_heads * o.head_k_dim * sizeof(T);
  const double vo = 2.0 * tokens * o.num_v_heads * o.head_v_dim * sizeof(T);
  const double gates = 2.0 * tokens * o.num_v_heads * sizeof(float);
  const double state = 2.0 * o.batch * o.num_v_heads * o.head_v_dim * o.head_k_dim * sizeof(StateT);
  return qk + vo + gates + state;
}

/* Gate ranges whose chunk decay passes kFactoredDecayMax, so launch 2 takes its
 * exact decay-mask path: A_log in [1.5, 2.5] and a in [2, 4] decay a token by
 * about 9 to 49 nats, a 64-token chunk by far more than 128. The mixed range,
 * A_log in [0, 1] and a in [0, 2], decays a chunk by roughly 45 to 365 nats, so
 * chunks fall on both sides of the bound. */
inline constexpr float kStrongALogMin = 1.5f, kStrongALogMax = 2.5f;
inline constexpr float kStrongGateMin = 2.0f, kStrongGateMax = 4.0f;
inline constexpr float kMixedALogMin = 0.0f, kMixedALogMax = 1.0f;
inline constexpr float kMixedGateMin = 0.0f, kMixedGateMax = 2.0f;
/// Precomputed exp-space decay drawn from [kDecayMin, 1].
inline constexpr float kDecayMin = 0.5f;
/// Written into slots and rows the launch must not touch, then checked.
inline constexpr float kUntouched = 7.0f;

enum class GateForm { kRawF32Bias, kRawTBias, kPrecomputed };
enum class GateRange { kModel, kMixed, kStrong };
enum class StartLoc { kNone, kInt32, kInt64 };
enum class InitialState { kAll, kMixed, kNone };

/// One launch: the shape, the argument forms, and what to force.
struct Case {
  std::string name;
  int num_v_heads = 2, num_k_heads = 1, head_k_dim = 128, head_v_dim = 128;
  std::vector<int> seq_lens = {64};
  GateForm gate_form = GateForm::kRawF32Bias;
  GateRange gate_range = GateRange::kModel;
  bool token_major = true;
  bool packed = true;
  bool cumsum_in_a = false;     ///< no g_cumsum_workspace: launch 1 writes it into a
  bool beta_in_ws = true;       ///< beta_workspace set
  bool prenormalized = false;
  float scale = 0.0f;
  float softplus_beta = 1.0f, softplus_threshold = 20.0f;
  StartLoc start_loc = StartLoc::kInt32;
  InitialState initial = InitialState::kAll;
  bool state_in_place = false;  ///< ssm_state_initial null: read from ssm_state
  int extra_slots = 0;          ///< pool slots beyond the batch; slots are then reversed
  int cp_segments = 0;
  int vhead_splits = 0;
};

inline float softplus_with(float x, float beta, float threshold) {
  return beta * x < threshold ? std::log1p(std::exp(beta * x)) / beta : x;
}

/// Rounds through T, as the device sees a value uploaded in T.
inline float as_t(float x) { return float(T(x)); }

/* One case end to end: inputs in the case's layouts, one launch, and the output, the
 * written slots, the untouched slots and (gates kept in a) nothing else checked. Also
 * runs the timed launches when `opt` asks for them. */
int run_case(Case const& c, gdn_example::Options const& opt) {
  using gdn_example::DeviceBuffer;
  const int Hv = c.num_v_heads, Hk = c.num_k_heads, Dk = c.head_k_dim, Dv = c.head_v_dim;
  const int batch = static_cast<int>(c.seq_lens.size());
  const int C = gdn::kChunkSize;
  std::cout << "GDN prefill: " << c.name << " batch=" << batch << " num_v_heads=" << Hv
            << " num_k_heads=" << Hk << " head_k_dim=" << Dk << " head_v_dim=" << Dv << "\n";

  // Real (packed) and padded row offsets of every sequence.
  std::vector<int> real_start(batch + 1, 0), pad_start(batch + 1, 0);
  for (int b = 0; b < batch; ++b) {
    real_start[b + 1] = real_start[b] + c.seq_lens[b];
    pad_start[b + 1] = pad_start[b] + (c.seq_lens[b] + C - 1) / C * C;
  }
  const int tokens = real_start[batch], tvs = pad_start[batch];
  const int rows = c.packed ? tokens : tvs;  // rows of q/k/v and of the gates
  auto in_row = [&](int b, int t) { return c.packed ? real_start[b] + t : pad_start[b] + t; };

  std::mt19937 rng(opt.seed);
  auto uniform = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };

  // Host values in packed token order; the reference reads these.
  gdn_example::RecurrenceInput ref;
  ref.num_k_heads = Hk;
  ref.num_v_heads = Hv;
  ref.head_k_dim = Dk;
  ref.head_v_dim = Dv;
  ref.seq_start = real_start;
  ref.q.resize(size_t(tokens) * Hk * Dk);
  ref.k.resize(ref.q.size());
  ref.v.resize(size_t(tokens) * Hv * Dv);
  for (auto& x : ref.q) x = as_t(uniform(-gdn_example::kActRange, gdn_example::kActRange));
  for (auto& x : ref.k) x = as_t(uniform(-gdn_example::kActRange, gdn_example::kActRange));
  for (auto& x : ref.v) x = as_t(uniform(-gdn_example::kActRange, gdn_example::kActRange));
  if (c.prenormalized) {
    /* The kernel takes q/k as unit rows, q also scaled by 1/sqrt(Dk) unless a scale is
     * given, which then multiplies the output instead. */
    const float q_scale = c.scale != 0.0f ? 1.0f : 1.0f / std::sqrt(float(Dk));
    for (size_t row = 0; row < ref.q.size() / Dk; ++row) {
      float* q_r = ref.q.data() + row * Dk;
      float* k_r = ref.k.data() + row * Dk;
      float qs = 0.0f, ks = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        qs += q_r[d] * q_r[d];
        ks += k_r[d] * k_r[d];
      }
      for (int d = 0; d < Dk; ++d) {
        q_r[d] = as_t(q_r[d] * q_scale / std::sqrt(qs));
        k_r[d] = as_t(k_r[d] / std::sqrt(ks));
      }
    }
    ref.l2norm = false;
    ref.q_scale = c.scale != 0.0f ? c.scale : 1.0f;
  } else {
    ref.q_scale = c.scale;
  }

  float a_lo = -gdn_example::kGateRange, a_hi = gdn_example::kGateRange;
  float alog_lo = gdn_example::kALogMin, alog_hi = gdn_example::kALogMax;
  if (c.gate_range == GateRange::kMixed) {
    a_lo = kMixedGateMin, a_hi = kMixedGateMax, alog_lo = kMixedALogMin, alog_hi = kMixedALogMax;
  } else if (c.gate_range == GateRange::kStrong) {
    a_lo = kStrongGateMin, a_hi = kStrongGateMax, alog_lo = kStrongALogMin, alog_hi = kStrongALogMax;
  }
  std::vector<float> A_log(Hv), dt_bias(Hv);
  for (auto& x : A_log) x = uniform(alog_lo, alog_hi);
  for (auto& x : dt_bias) {
    x = uniform(-gdn_example::kGateRange, gdn_example::kGateRange);
    if (c.gate_form == GateForm::kRawTBias) x = as_t(x);
  }
  std::vector<float> a_tok(size_t(tokens) * Hv), b_tok(a_tok.size());
  ref.alpha.resize(a_tok.size());
  ref.beta.resize(a_tok.size());
  for (size_t i = 0; i < a_tok.size(); ++i) {
    const int vh = static_cast<int>(i % Hv);
    if (c.gate_form == GateForm::kPrecomputed) {
      a_tok[i] = uniform(kDecayMin, 1.0f);
      b_tok[i] = uniform(0.0f, 1.0f);
      ref.alpha[i] = a_tok[i];
      ref.beta[i] = b_tok[i];
    } else {
      a_tok[i] = uniform(a_lo, a_hi);
      b_tok[i] = uniform(-gdn_example::kGateRange, gdn_example::kGateRange);
      const float g = -std::exp(A_log[vh]) *
                      softplus_with(a_tok[i] + dt_bias[vh], c.softplus_beta, c.softplus_threshold);
      ref.alpha[i] = std::exp(g);
      ref.beta[i] = gdn_example::sigmoid(b_tok[i]);
    }
  }

  // State pool: the batch's slots, reversed into a larger pool when extra_slots > 0.
  const int pool = batch + c.extra_slots;
  const size_t head_state = size_t(Dv) * Dk, slot_elems = size_t(Hv) * head_state;
  std::vector<int> slots(batch);
  for (int b = 0; b < batch; ++b) slots[b] = c.extra_slots > 0 ? pool - 1 - b : b;
  ref.state.resize(size_t(batch) * slot_elems);
  for (auto& x : ref.state) x = uniform(-gdn_example::kStateRange, gdn_example::kStateRange);
  ref.has_state.assign(batch, 1);
  if (c.initial == InitialState::kNone) ref.has_state.assign(batch, 0);
  if (c.initial == InitialState::kMixed) {
    for (int b = 0; b < batch; b += 2) ref.has_state[b] = 0;
  }

  // Device layouts.
  auto pad_fill = [&](size_t n) {
    std::vector<T> out(n);
    for (auto& x : out) x = T(uniform(-gdn_example::kActRange, gdn_example::kActRange));
    return out;
  };
  std::vector<T> q_dev = pad_fill(size_t(rows) * Hk * Dk), k_dev = pad_fill(q_dev.size()),
                 v_dev = pad_fill(size_t(rows) * Hv * Dv);
  std::vector<float> a_dev(size_t(rows) * Hv, 0.0f), b_dev(a_dev.size(), 0.0f);
  for (int bi = 0; bi < batch; ++bi) {
    for (int t = 0; t < c.seq_lens[bi]; ++t) {
      const size_t src = real_start[bi] + t, dst = in_row(bi, t);
      for (int i = 0; i < Hk * Dk; ++i) {
        q_dev[dst * Hk * Dk + i] = T(ref.q[src * Hk * Dk + i]);
        k_dev[dst * Hk * Dk + i] = T(ref.k[src * Hk * Dk + i]);
      }
      for (int i = 0; i < Hv * Dv; ++i) v_dev[dst * Hv * Dv + i] = T(ref.v[src * Hv * Dv + i]);
      for (int vh = 0; vh < Hv; ++vh) {
        const size_t g = c.token_major ? dst * Hv + vh : size_t(vh) * rows + dst;
        a_dev[g] = a_tok[src * Hv + vh];
        b_dev[g] = b_tok[src * Hv + vh];
      }
    }
  }
  std::vector<float> pool_in(size_t(pool) * slot_elems, kUntouched);
  for (int b = 0; b < batch; ++b) {
    std::copy_n(ref.state.data() + b * slot_elems, slot_elems, pool_in.data() + slots[b] * slot_elems);
  }
  std::vector<int> qsl(real_start.begin(), real_start.end());
  std::vector<int64_t> qsl64(real_start.begin(), real_start.end());
  std::vector<char> has_state_dev(ref.has_state.begin(), ref.has_state.end());
  std::vector<T> dt_bias_t(dt_bias.begin(), dt_bias.end());

  DeviceBuffer<T> q(q_dev.size()), k(k_dev.size()), v(v_dev.size()), dt_bias_t_buf(Hv);
  DeviceBuffer<float> a(a_dev.size()), b(b_dev.size()), A_log_buf(Hv), dt_bias_buf(Hv);
  DeviceBuffer<int> query_start_loc(qsl.size()), cache_indices(slots.size());
  DeviceBuffer<int64_t> query_start_loc_i64(qsl64.size());
  DeviceBuffer<bool> has_initial_state(batch);
  DeviceBuffer<StateT> state_in(pool_in.size()), state_out(pool_in.size());
  DeviceBuffer<T> out(size_t(std::max(tokens, 1)) * Hv * Dv);
  q.upload(q_dev); k.upload(k_dev); v.upload(v_dev);
  a.upload(a_dev); b.upload(b_dev); A_log_buf.upload(A_log); dt_bias_buf.upload(dt_bias);
  dt_bias_t_buf.upload(dt_bias_t);
  query_start_loc.upload(qsl); query_start_loc_i64.upload(qsl64); cache_indices.upload(slots);
  compat::get_default_queue().memcpy(has_initial_state.ptr, has_state_dev.data(), batch).wait();
  state_in.upload(pool_in);
  // The written slots start as sentinels too, so a slot the launch skips shows up.
  state_out.upload(c.state_in_place ? pool_in : std::vector<float>(pool_in.size(), kUntouched));

  gdn::GDNArguments args{};
  args.batch_size = batch;
  args.total_seqlen = tokens;
  args.total_virtual_seqlen = tvs;
  args.num_k_heads = Hk;
  args.num_v_heads = Hv;
  args.head_k_dim = Dk;
  args.head_v_dim = Dv;
  args.ssm_state_stride_0 = static_cast<int>(slot_elems);
  args.packed_inputs = c.packed;
  args.q = q.ptr;
  args.k = k.ptr;
  args.v = v.ptr;
  args.gate_layout = c.token_major ? gdn::GDNArguments::GateLayout::kTokenMajor
                                   : gdn::GDNArguments::GateLayout::kHeadMajor;
  args.a = a.ptr;
  args.b = b.ptr;
  args.gates_precomputed = c.gate_form == GateForm::kPrecomputed;
  if (c.gate_form != GateForm::kPrecomputed) {
    args.A_log = A_log_buf.ptr;
    args.softplus_beta = c.softplus_beta;
    args.softplus_threshold = c.softplus_threshold;
    if (c.gate_form == GateForm::kRawTBias) {
      args.dt_bias = dt_bias_t_buf.ptr;
    } else {
      args.dt_bias_f32 = dt_bias_buf.ptr;
    }
  }
  if (c.start_loc == StartLoc::kInt32) args.query_start_loc = query_start_loc.ptr;
  if (c.start_loc == StartLoc::kInt64) args.query_start_loc_i64 = query_start_loc_i64.ptr;
  args.cache_indices = cache_indices.ptr;
  args.has_initial_state = c.initial == InitialState::kAll ? nullptr : has_initial_state.ptr;
  args.core_attn_out = out.ptr;
  args.ssm_state = state_out.ptr;
  args.ssm_state_initial = c.state_in_place ? nullptr : state_in.ptr;
  args.qk_prenormalized = c.prenormalized;
  args.scale = c.scale;
  args.cp_segments = c.cp_segments;
  args.launch1_vhead_splits = c.vhead_splits;

  const gdn::GDNWorkspaceSizes ws = gdn::get_workspace_sizes(args);
  DeviceBuffer<T> A_ws(ws.A_elems), o2_ws(ws.o2_elems);
  DeviceBuffer<int> seq_info_ws(ws.seq_info_elems);
  DeviceBuffer<float> beta_ws(c.beta_in_ws ? ws.beta_elems : 0), qk_norm_ws(ws.qk_norm_elems),
      g_cumsum_ws(c.cumsum_in_a ? 0 : ws.g_cumsum_elems);
  args.A_workspace = A_ws.ptr;
  args.o2_workspace = o2_ws.ptr;
  args.seq_info_workspace = seq_info_ws.ptr;
  args.beta_workspace = beta_ws.ptr;
  args.qk_norm_workspace = qk_norm_ws.ptr;
  args.g_cumsum_workspace = g_cumsum_ws.ptr;

  sycl::queue queue = compat::get_default_queue();
  const int xe_cores = gdn::detail::xe_core_count_of(queue.get_device());
  // The split workspace whenever a split is forced or the launcher's own rule would pick one.
  const int segments = gdn::detail::fwd_o_segments(c.cp_segments, /*have_workspace=*/true,
                                                   xe_cores, batch, tvs, Hv, Dv);
  DeviceBuffer<float> cp_state_ws(segments > 1 ? ws.cp_state_elems : 0);
  args.cp_state_workspace = cp_state_ws.ptr;

  /* Which launch-2 instances this case runs, by the launcher's own rules: dk tiles,
   * the state-only pass and the one-wave prefetch, per pass. */
  const int dv_tiles = Dv / C;
  const int resident = xe_cores * gdn::detail::kFwdOWgsPerXeCore;
  std::cout << "  launch 2: dk_tiles=" << Dk / C << " segments=" << segments;
  if (segments > 1) std::cout << " state_pass_prefetch=" << (batch * Hv * dv_tiles <= resident);
  std::cout << " prefetch=" << (batch * segments * Hv * dv_tiles <= resident) << "\n";

  cutlass::Status status = cutlass::Status::kSuccess;
  auto launch = [&] {
    if (status == cutlass::Status::kSuccess) {
      status = gdn::chunk_gated_delta_rule_launch<T, StateT>(queue, args);
    }
  };

  if (opt.verify) {
    launch();
    queue.wait_and_throw();
    if (status != cutlass::Status::kSuccess) {
      std::cerr << "Error: the launcher rejected the problem (status " << int(status) << ")\n";
      return -1;
    }
    const gdn_example::RecurrenceOutput res = gdn_example::reference_recurrence(ref);
    std::vector<float> ref_pool(pool_in.size(), kUntouched);
    if (c.state_in_place) ref_pool = pool_in;
    for (int bi = 0; bi < batch; ++bi) {
      std::copy_n(res.state.data() + bi * slot_elems, slot_elems, ref_pool.data() + slots[bi] * slot_elems);
    }
    bool passed = gdn_example::matches("output", out.download(), res.out) &&
                  gdn_example::matches("state pool", state_out.download(), ref_pool);
    if (!c.cumsum_in_a) {
      // With the cumsum in its workspace, a and b are only read.
      passed = gdn_example::matches("gate a", a.download(), a_dev) &&
               gdn_example::matches("gate b", b.download(), b_dev) && passed;
    }
    std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
    if (!passed) return -1;
  }

  // A launch that keeps its cumsum in a overwrites its own input, so it is not relaunched.
  if (c.cumsum_in_a) return 0;
  const double seconds = gdn_example::time_launches(opt, launch);
  if (status != cutlass::Status::kSuccess) {
    std::cerr << "Error: the launcher rejected the problem (status " << int(status) << ")\n";
    return -1;
  }
  gdn_example::Options shape = opt;
  shape.batch = batch;
  shape.seq_len = batch > 0 ? tokens / batch : 0;
  gdn_example::print_performance(seconds, prefill_flops(shape), prefill_bytes(shape));
  return 0;
}

/* The launcher's argument checks: every invalid problem it must reject and every
 * empty one it must accept as a no-op, one mutation of a valid problem each. None may
 * write anything, so every output and workspace is checked against its initial fill;
 * the valid problem itself must then launch. */
bool run_rejections() {
  using gdn_example::DeviceBuffer;
  constexpr int Hv = 2, Hk = 1, D = 128, C = gdn::kChunkSize;
  constexpr int tokens = C, batch = 1;
  std::cout << "GDN prefill: launcher rejections\n";
  std::vector<int> qsl = {0, tokens};
  std::vector<int64_t> qsl64 = {0, tokens};
  std::vector<int> slots = {0};
  DeviceBuffer<T> q(size_t(tokens) * Hk * D), k(q.count), v(size_t(tokens) * Hv * D);
  DeviceBuffer<T> out(size_t(tokens) * Hv * D);
  DeviceBuffer<float> a(size_t(tokens) * Hv), b(a.count), A_log(Hv), dt_bias(Hv);
  DeviceBuffer<StateT> state(size_t(Hv) * D * D), state_in(state.count);
  DeviceBuffer<int> query_start_loc(qsl.size()), cache_indices(slots.size());
  DeviceBuffer<int64_t> query_start_loc_i64(qsl64.size());
  query_start_loc.upload(qsl);
  query_start_loc_i64.upload(qsl64);
  cache_indices.upload(slots);
  auto fill = [](auto& buf, auto value) {
    buf.upload(std::vector<std::decay_t<decltype(*buf.ptr)>>(buf.count, value));
  };
  fill(q, T(0.5f)), fill(k, T(0.5f)), fill(v, T(0.5f)), fill(out, T(kUntouched));
  fill(a, 0.5f), fill(b, 0.5f), fill(A_log, -1.0f), fill(dt_bias, 0.0f);
  fill(state, kUntouched), fill(state_in, 0.0f);

  gdn::GDNArguments valid{};
  valid.batch_size = batch;
  valid.total_seqlen = tokens;
  valid.total_virtual_seqlen = tokens;
  valid.num_k_heads = Hk;
  valid.num_v_heads = Hv;
  valid.head_k_dim = D;
  valid.head_v_dim = D;
  valid.ssm_state_stride_0 = Hv * D * D;
  valid.packed_inputs = true;
  valid.q = q.ptr, valid.k = k.ptr, valid.v = v.ptr;
  valid.gate_layout = gdn::GDNArguments::GateLayout::kTokenMajor;
  valid.a = a.ptr, valid.b = b.ptr, valid.A_log = A_log.ptr, valid.dt_bias_f32 = dt_bias.ptr;
  valid.query_start_loc = query_start_loc.ptr;
  valid.cache_indices = cache_indices.ptr;
  valid.core_attn_out = out.ptr;
  valid.ssm_state = state.ptr;
  valid.ssm_state_initial = state_in.ptr;
  const gdn::GDNWorkspaceSizes ws = gdn::get_workspace_sizes(valid);
  DeviceBuffer<T> A_ws(ws.A_elems), o2_ws(ws.o2_elems), qk_dummy(1);
  DeviceBuffer<int> seq_info_ws(ws.seq_info_elems);
  DeviceBuffer<float> beta_ws(ws.beta_elems), qk_norm_ws(ws.qk_norm_elems),
      g_cumsum_ws(ws.g_cumsum_elems);
  fill(A_ws, T(kUntouched)), fill(o2_ws, T(kUntouched)), fill(seq_info_ws, -1);
  fill(beta_ws, kUntouched), fill(qk_norm_ws, kUntouched), fill(g_cumsum_ws, kUntouched);
  valid.A_workspace = A_ws.ptr;
  valid.o2_workspace = o2_ws.ptr;
  valid.seq_info_workspace = seq_info_ws.ptr;
  valid.beta_workspace = beta_ws.ptr;
  valid.qk_norm_workspace = qk_norm_ws.ptr;
  valid.g_cumsum_workspace = g_cumsum_ws.ptr;

  struct Mutation {
    char const* what;
    cutlass::Status expected;
    void (*apply)(gdn::GDNArguments&);
  };
  using S = cutlass::Status;
  constexpr S kInvalid = S::kErrorInvalidProblem, kNoOp = S::kSuccess;
  const Mutation mutations[] = {
      {"empty batch", kNoOp, [](gdn::GDNArguments& m) { m.batch_size = 0; }},
      {"no tokens", kNoOp, [](gdn::GDNArguments& m) { m.total_virtual_seqlen = 0; }},
      {"no k heads", kInvalid, [](gdn::GDNArguments& m) { m.num_k_heads = 0; }},
      {"no v heads", kInvalid, [](gdn::GDNArguments& m) { m.num_v_heads = 0; }},
      {"head_k_dim 0", kInvalid, [](gdn::GDNArguments& m) { m.head_k_dim = 0; }},
      {"head_v_dim 0", kInvalid, [](gdn::GDNArguments& m) { m.head_v_dim = 0; }},
      {"v heads not a multiple of k heads", kInvalid, [](gdn::GDNArguments& m) { m.num_v_heads = 3, m.num_k_heads = 2; }},
      {"head_k_dim not a chunk multiple", kInvalid, [](gdn::GDNArguments& m) { m.head_k_dim = 96; }},
      {"head_v_dim not a chunk multiple", kInvalid, [](gdn::GDNArguments& m) { m.head_v_dim = 96; }},
      {"head_k_dim past kMaxDkTiles", kInvalid,
       [](gdn::GDNArguments& m) { m.head_k_dim = (gdn::detail::kMaxDkTiles + 1) * gdn::kChunkSize; }},
      {"token-major gates, no cumsum workspace", kInvalid, [](gdn::GDNArguments& m) { m.g_cumsum_workspace = nullptr; }},
      {"raw gates, softplus beta 0", kInvalid, [](gdn::GDNArguments& m) { m.softplus_beta = 0.0f; }},
      {"raw gates, softplus beta NaN", kInvalid, [](gdn::GDNArguments& m) { m.softplus_beta = std::nanf(""); }},
      {"padded total not a chunk multiple", kInvalid, [](gdn::GDNArguments& m) { m.total_virtual_seqlen += 1; }},
      {"negative real total", kInvalid, [](gdn::GDNArguments& m) { m.total_seqlen = -1; }},
      {"real total past the padded one", kInvalid, [](gdn::GDNArguments& m) { m.total_seqlen += 1; }},
      {"both query_start_loc forms", kInvalid, [](gdn::GDNArguments& m) { m.query_start_loc_i64 = reinterpret_cast<int64_t const*>(m.query_start_loc); }},
      {"no query_start_loc, batch 2", kInvalid, [](gdn::GDNArguments& m) { m.query_start_loc = nullptr, m.batch_size = 2; }},
      {"query_start_loc, no seq_info workspace", kInvalid, [](gdn::GDNArguments& m) { m.seq_info_workspace = nullptr; }},
      {"partial chunk, no seq_info workspace", kInvalid,
       [](gdn::GDNArguments& m) { m.query_start_loc = nullptr, m.seq_info_workspace = nullptr, m.total_seqlen -= 1; }},
      {"packed, no beta workspace", kInvalid, [](gdn::GDNArguments& m) { m.beta_workspace = nullptr; }},
      {"packed, no cumsum workspace (head-major)", kInvalid,
       [](gdn::GDNArguments& m) { m.gate_layout = gdn::GDNArguments::GateLayout::kHeadMajor, m.g_cumsum_workspace = nullptr; }},
      {"no q/k norm workspace", kInvalid, [](gdn::GDNArguments& m) { m.qk_norm_workspace = nullptr; }},
      {"q_normalized without k_normalized", kInvalid, [](gdn::GDNArguments& m) { m.q_normalized = m.A_workspace; }},
      {"negative cp_segments", kInvalid, [](gdn::GDNArguments& m) { m.cp_segments = -1; }},
      {"forced split, no split workspace", kInvalid, [](gdn::GDNArguments& m) { m.cp_segments = 2, m.cp_state_workspace = nullptr; }},
      {"negative launch-1 split", kInvalid, [](gdn::GDNArguments& m) { m.launch1_vhead_splits = -1; }},
      {"launch-1 split not dividing kv_ratio", kInvalid, [](gdn::GDNArguments& m) { m.launch1_vhead_splits = 3; }},
  };

  sycl::queue queue = compat::get_default_queue();
  bool passed = true;
  int rejected = 0, accepted = 0;
  for (Mutation const& mutation : mutations) {
    gdn::GDNArguments m = valid;
    mutation.apply(m);
    const cutlass::Status status = gdn::chunk_gated_delta_rule_launch<T, StateT>(queue, m);
    if (status != mutation.expected) {
      std::cout << "  " << mutation.what << ": status " << int(status) << ", expected "
                << int(mutation.expected) << "\n";
      passed = false;
    } else {
      (mutation.expected == kNoOp ? accepted : rejected) += 1;
    }
  }
  queue.wait_and_throw();
  // Nothing may have been written, by any of them.
  auto unchanged = [&](char const* what, auto const& buf, float value) {
    return gdn_example::matches(what, buf.download(), std::vector<float>(buf.count, value));
  };
  passed = unchanged("output", out, kUntouched) && unchanged("state", state, kUntouched) &&
           unchanged("A workspace", A_ws, kUntouched) && unchanged("o2 workspace", o2_ws, kUntouched) &&
           unchanged("beta workspace", beta_ws, kUntouched) && unchanged("q/k norm workspace", qk_norm_ws, kUntouched) &&
           unchanged("cumsum workspace", g_cumsum_ws, kUntouched) && unchanged("seq_info workspace", seq_info_ws, -1.0f) &&
           unchanged("gate a", a, 0.5f) && passed;
  // The unmutated problem is accepted, so each rejection above is that mutation's alone.
  const cutlass::Status base = gdn::chunk_gated_delta_rule_launch<T, StateT>(queue, valid);
  queue.wait_and_throw();
  if (base != cutlass::Status::kSuccess) {
    std::cout << "  the valid problem was rejected (status " << int(base) << ")\n";
    passed = false;
  }
  std::cout << "  " << rejected << " invalid problems rejected, " << accepted
            << " empty problems accepted\n";
  std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

/* The coverage suite. Shapes stay small so the fp32 reference keeps the suite short;
 * the launch-2 grids are sized against one resident wave (kFwdOWgsPerXeCore work-groups
 * per XeCore) so each dk-tile count runs with prefetch both on and off. */
std::vector<Case> coverage_cases() {
  std::vector<Case> cases;
  auto add = [&](std::string name, auto&& edit) {
    Case c;
    c.name = std::move(name);
    edit(c);
    cases.push_back(c);
  };
  /* Every launch-2 instance: dk tiles 1..3 x the forced split (state-only pass plus the
   * full pass) x a one-wave grid (prefetch) and a grid past any CRI wave (no prefetch). */
  for (int dk_tiles = 1; dk_tiles <= gdn::detail::kMaxDkTiles; ++dk_tiles) {
    const int Dk = dk_tiles * gdn::kChunkSize;
    add("dk" + std::to_string(Dk) + " split small grid", [&](Case& c) {
      c.head_k_dim = Dk;
      c.seq_lens = {200};
      c.cp_segments = 2;
    });
    add("dk" + std::to_string(Dk) + " split large grid", [&](Case& c) {
      c.num_v_heads = 48, c.num_k_heads = 16, c.head_k_dim = Dk;
      c.seq_lens = {128, 128, 128, 128};
      c.cp_segments = 2;
    });
    add("dk" + std::to_string(Dk) + " unsplit large grid", [&](Case& c) {
      c.num_v_heads = 48, c.num_k_heads = 16, c.head_k_dim = Dk;
      c.seq_lens = {64, 100, 64, 1};
      c.cp_segments = 1;
    });
  }
  // Launch-1 v_head splits, forced (each a divisor of kv_ratio) and by the auto rule.
  for (int split : {1, 2, 4, 8}) {
    add("kv_ratio 8, launch-1 split " + std::to_string(split), [&](Case& c) {
      c.num_v_heads = 8;
      c.seq_lens = {130};
      c.vhead_splits = split;
    });
  }
  add("kv_ratio 3, launch-1 split 3", [](Case& c) { c.num_v_heads = 3, c.vhead_splits = 3; });
  add("kv_ratio 3, auto launch-1 split", [](Case& c) { c.num_v_heads = 3; });
  // Decay: chunks on both sides of the exact-mask bound, and every chunk past it.
  add("mixed decay", [](Case& c) { c.gate_range = GateRange::kMixed, c.seq_lens = {256}; });
  add("strong decay", [](Case& c) { c.gate_range = GateRange::kStrong, c.seq_lens = {192, 70}; });
  // Gate forms and layouts.
  add("precomputed gates", [](Case& c) { c.gate_form = GateForm::kPrecomputed, c.seq_lens = {100, 64}; });
  add("raw gates, T dt_bias, softplus beta 2", [](Case& c) {
    c.gate_form = GateForm::kRawTBias, c.softplus_beta = 2.0f, c.softplus_threshold = 5.0f;
    c.seq_lens = {90};
  });
  add("head-major gates, packed", [](Case& c) { c.token_major = false, c.seq_lens = {70, 33}; });
  add("head-major gates, padded, cumsum in a, no beta workspace", [](Case& c) {
    c.token_major = false, c.packed = false, c.cumsum_in_a = true, c.beta_in_ws = false;
    c.seq_lens = {70, 33};
  });
  add("token-major gates, padded", [](Case& c) { c.packed = false, c.seq_lens = {70, 33}; });
  // q/k forms and the scale.
  add("prenormalized q/k", [](Case& c) { c.prenormalized = true, c.seq_lens = {100}; });
  add("prenormalized q/k, scale", [](Case& c) { c.prenormalized = true, c.scale = 0.2f, c.seq_lens = {100}; });
  add("scale", [](Case& c) { c.scale = 0.2f, c.seq_lens = {100}; });
  // Sequence bounds.
  add("one sequence, no query_start_loc", [](Case& c) { c.start_loc = StartLoc::kNone, c.seq_lens = {128}; });
  add("int64 query_start_loc, varlen", [](Case& c) {
    c.start_loc = StartLoc::kInt64, c.seq_lens = {1, 64, 65, 200};
  });
  add("empty sequence in a batch", [](Case& c) { c.seq_lens = {40, 0, 70}; });
  // State sources and slots.
  add("mixed initial state", [](Case& c) { c.initial = InitialState::kMixed, c.seq_lens = {64, 50, 64, 3}; });
  add("no initial state", [](Case& c) { c.initial = InitialState::kNone, c.seq_lens = {80, 64}; });
  add("state in place, scattered slots", [](Case& c) {
    c.state_in_place = true, c.extra_slots = 3, c.seq_lens = {64, 90};
  });
  add("separate state, scattered slots, mixed initial", [](Case& c) {
    c.extra_slots = 2, c.initial = InitialState::kMixed, c.seq_lens = {64, 90, 10};
  });
  // Representative model shapes, short enough to verify.
  struct ModelShape {
    int batch, num_v_heads, seq_len;
  };
  for (ModelShape shape : {ModelShape{1, 32, 1024}, {2, 48, 512}, {1, 128, 256}, {4, 32, 64},
                              {2, 32, 100}}) {
    add("model Hv" + std::to_string(shape.num_v_heads), [&](Case& c) {
      c.num_v_heads = shape.num_v_heads, c.num_k_heads = 16;
      c.seq_lens.assign(shape.batch, shape.seq_len);
    });
  }
  return cases;
}

int main(int argc, char const** argv) {
  gdn_example::Options opt;
  opt.seq_len = 1024;
  {
    cutlass::CommandLine cmd(argc, argv);
    opt.parse(cmd);
  }
  if (opt.help) {
    opt.print_usage(std::cout, "57_xe35_gdn_prefill", /*has_seq_len=*/true);
    return 0;
  }
  if (opt.shape_given) {
    /* The kernels tile head dims into kChunkSize-wide 2D blocks. */
    if (opt.batch <= 0 || opt.seq_len <= 0 || opt.num_k_heads <= 0 || opt.num_v_heads <= 0 ||
        opt.num_v_heads % opt.num_k_heads != 0 || opt.head_k_dim <= 0 || opt.head_v_dim <= 0 ||
        opt.head_k_dim % gdn::kChunkSize != 0 || opt.head_v_dim % gdn::kChunkSize != 0) {
      std::cerr << "Error: shape must be positive, num_v_heads a multiple of num_k_heads and the "
                << "head dims multiples of " << gdn::kChunkSize << "\n";
      return -1;
    }
    Case c;
    c.name = "seq_len=" + std::to_string(opt.seq_len);
    c.num_v_heads = opt.num_v_heads, c.num_k_heads = opt.num_k_heads;
    c.head_k_dim = opt.head_k_dim, c.head_v_dim = opt.head_v_dim;
    c.seq_lens.assign(opt.batch, opt.seq_len);
    return run_case(c, opt);
  }

  // The suite: one verified, untimed launch per case.
  gdn_example::Options suite = opt;
  suite.verify = 1;
  suite.iterations = 0;
  suite.warmup = 0;
  int failures = 0, count = 0;
  for (Case const& c : coverage_cases()) {
    failures += run_case(c, suite) != 0;
    ++count;
  }
  failures += !run_rejections();
  ++count;
  std::cout << count - failures << " of " << count << " cases passed\n";
  return failures == 0 ? 0 : -1;
}
