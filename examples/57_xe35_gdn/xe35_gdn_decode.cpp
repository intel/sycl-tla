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
    \brief Fused-recurrent Gated DeltaNet (GDN) decode on Intel Xe3.5 (CRI), one token
           per sequence and multi-token (MTP), driven the way the production decode ops
           drive it.

    The kernels are vendored, copied into vendor/ (see README.md). With a
    shape on the command line, one problem runs: gates token-major in the activation
    dtype with an fp32 dt_bias (GatesTokenMajorAct), q/k L2-normalized in the kernel,
    the state updated in place. The first launch is checked against the fp32 reference
    in xe35_gdn_example_common.hpp; then --warmup untimed and --iterations timed
    launches run, each one more decode step.

    With no shape flag, the coverage suite runs: one verified launch per case, together
    launching every kernel instance their source builds from these headers (fp32 and bf16
    state, head_k_dim 32 / 64 / 128, the small and large decode tiles, the hinted
    head_k_dim 128 state paths, the plain and vectorized MTP tiles, all three MTP gate
    forms) and the launchers' runtime options: inactive sequences, separate write
    slots, mixed initial state, q_scale, no in-kernel L2-norm, padded slots, varlen
    MTP with an empty sequence, dense and per-token state capture, a separate
    initial-state pool and a suppressed final commit. Every output a launch writes
    is checked, per element and by relative L2 error, and every state element it
    must not write is checked unchanged. Then each launcher instance gets every
    problem it must reject and every empty problem it must accept as a no-op, and
    no buffer may change.

      $ ninja 57_xe35_gdn_decode_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_decode_bfloat16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_decode_bfloat16 --batch=32 --num_v_heads=32 \
          --num_k_heads=16
      $ ./examples/57_xe35_gdn/57_xe35_gdn_decode_bfloat16 --batch=32 --num_v_heads=32 \
          --num_k_heads=16 --num_spec_tokens=4 --state=bf16
*/

#include "xe35_gdn_decode_reference.hpp"

#include <functional>
#include <limits>
#include <string>
#include <utility>

using gdn_decode_example::ActGates;
using gdn_decode_example::Fp32Gates;
using gdn_decode_example::PrecomputedGates;
using gdn_decode_example::T;

enum class StateType { kFp32, kBf16 };
enum class Gates { kAct, kFp32, kPrecomputed };
/// MTP per-token state capture: none, dense rows by batch index or by pool slot, or pool slots.
enum class Capture { kNone, kDense, kDenseByPool, kPerToken };

/// The q_scale of the cases that set one; 0 selects 1 / sqrt(head_k_dim).
inline constexpr float kQScale = 0.75f;
/* Slot stride padding of the padded-pool cases, in elements: 3 floats take every slot
 * after the first off the 32 B alignment the hinted and vectorized state paths need. */
inline constexpr int kSlotPad = 3;
/// Pool slots no sequence reads or writes, checked unchanged.
inline constexpr int kSpareSlots = 1;
/* k row norms of the cases without the in-kernel L2-norm. Below 1 keeps the delta rule
 * contracting over many tokens; away from 1 tells a skipped norm from an applied one. */
inline constexpr float kKeyNormMin = 0.5f, kKeyNormMax = 1.0f;

/// One launch: the shape, the launcher, and the argument forms it takes.
struct Case {
  std::string name;
  StateType state = StateType::kFp32;
  Gates gates = Gates::kAct;
  int batch = 1, num_v_heads = 2, num_k_heads = 1, head_k_dim = 128, head_v_dim = 128;
  int num_spec_tokens = 0;      ///< 0: the decode launcher; T > 0: MTP, T tokens per sequence
  bool varlen = false;          ///< MTP: query_start_loc, lengths T, 1, 0, T / 2 repeating
  Capture capture = Capture::kNone;
  bool inactive = false;        ///< sequence 1 has cache index -1
  bool out_slots = false;       ///< out_cache_indices to unread slots, the last sequence's -1
  bool mixed_initial = false;   ///< has_initial_state false for the odd sequences
  bool l2norm = true;
  float q_scale = 0.0f;
  bool padded_slots = false;    ///< slot stride padded by kSlotPad
  bool state_in = false;        ///< MTP: initial state from a separate pool
  bool disable_update = false;  ///< MTP: no final commit
  bool scattered = true;        ///< read slots reversed, in a pool with kSpareSlots more
};

/* Rounds through bf16, as the device sees a value uploaded in it. */
inline float as_t(float x) { return float(T(x)); }

/* One case end to end: inputs, one launch, and every output, written slot, untouched
 * slot and capture row checked. Also runs the timed launches when `opt` asks for them.
 * A suite case leaves its pass / fail line to the caller. */
template <class StateT, class GatePolicy>
int run_case(Case const& c, gdn_example::Options const& opt, bool in_suite) {
  using gdn_example::DeviceBuffer;
  using GateT = typename GatePolicy::GateT;
  const bool mtp = c.num_spec_tokens > 0;
  const int batch = c.batch, Hv = c.num_v_heads, Hk = c.num_k_heads;
  const int Dk = c.head_k_dim, Dv = c.head_v_dim;
  const int steps = mtp ? c.num_spec_tokens : 1;

  // Packed token rows of every sequence.
  std::vector<int> seq_len(batch, steps), seq_start(batch + 1, 0);
  if (c.varlen) {
    const int pattern[] = {steps, 1, 0, std::max(1, steps / 2)};
    for (int b = 0; b < batch; ++b) seq_len[b] = pattern[b % 4];
  }
  for (int b = 0; b < batch; ++b) seq_start[b + 1] = seq_start[b] + seq_len[b];
  const int tokens = seq_start[batch];

  /* Pool slots: [0, batch) read, then the out_cache_indices slots, then the per-token
   * scatter slots, then the spare ones. */
  const size_t head_state = size_t(Dv) * Dk, slot_elems = size_t(Hv) * head_state;
  const size_t stride = slot_elems + (c.padded_slots ? kSlotPad : 0);
  int pool = batch;
  const int commit_base = pool;
  if (c.out_slots) pool += batch;
  const int scatter_base = pool;
  if (c.capture == Capture::kPerToken) pool += batch * steps;
  if (c.scattered) pool += kSpareSlots;
  const int inactive_seq = c.inactive ? std::min(1, batch - 1) : -1;
  std::vector<int> read(batch), commit(batch), scatter(size_t(batch) * steps);
  std::vector<char> has_init(batch, 1);
  for (int b = 0; b < batch; ++b) {
    read[b] = b == inactive_seq ? -1 : (c.scattered ? batch - 1 - b : b);
    commit[b] = b == batch - 1 ? -1 : commit_base + b;
    for (int t = 0; t < steps; ++t) scatter[size_t(b) * steps + t] = scatter_base + b * steps + t;
    if (c.mixed_initial && b % 2 == 1) has_init[b] = 0;
  }
  scatter[steps - 1] = -1;  // sequence 0 skips its last capture

  std::mt19937 rng(opt.seed);
  auto uniform = [&](float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
  };
  auto act = [&] { return uniform(-gdn_example::kActRange, gdn_example::kActRange); };

  // Host values in packed token order; the reference reads these.
  gdn_example::RecurrenceInput ref;
  ref.num_k_heads = Hk;
  ref.num_v_heads = Hv;
  ref.head_k_dim = Dk;
  ref.head_v_dim = Dv;
  ref.seq_start = seq_start;
  ref.q.resize(size_t(tokens) * Hk * Dk);
  ref.k.resize(ref.q.size());
  ref.v.resize(size_t(tokens) * Hv * Dv);
  for (auto& x : ref.q) x = as_t(act());
  for (auto& x : ref.v) x = as_t(act());
  for (size_t row = 0; row < ref.k.size() / Dk; ++row) {
    float* k_r = ref.k.data() + row * Dk;
    float ks = 0.0f;
    for (int d = 0; d < Dk; ++d) {
      k_r[d] = act();
      ks += k_r[d] * k_r[d];
    }
    const float scale = c.l2norm ? 1.0f : uniform(kKeyNormMin, kKeyNormMax) / std::sqrt(ks);
    for (int d = 0; d < Dk; ++d) k_r[d] = as_t(k_r[d] * scale);
  }
  ref.l2norm = c.l2norm;
  ref.q_scale = c.q_scale;

  constexpr bool kPrecomputed = GatePolicy::kPrecomputed;
  std::vector<float> A_log(Hv), dt_bias(Hv);
  for (auto& x : A_log) x = uniform(gdn_example::kALogMin, gdn_example::kALogMax);
  for (auto& x : dt_bias) x = uniform(-gdn_example::kGateRange, gdn_example::kGateRange);
  std::vector<GateT> a(size_t(tokens) * Hv), b(a.size());
  ref.alpha.resize(a.size());
  ref.beta.resize(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    const int vh = static_cast<int>(i % Hv);
    if constexpr (kPrecomputed) {
      // Exp-space decay in [0, 1] and post-sigmoid beta.
      a[i] = GateT(uniform(0.0f, 1.0f));
      b[i] = GateT(uniform(0.0f, 1.0f));
      ref.alpha[i] = std::max(float(a[i]), gdn_decode_example::kDecayFloor);
      ref.beta[i] = float(b[i]);
    } else {
      a[i] = GateT(uniform(-gdn_example::kGateRange, gdn_example::kGateRange));
      b[i] = GateT(uniform(-gdn_example::kGateRange, gdn_example::kGateRange));
      ref.alpha[i] = gdn_example::fused_alpha(float(a[i]), A_log[vh], dt_bias[vh]);
      ref.beta[i] = gdn_example::sigmoid(float(b[i]));
    }
  }

  // State pools, every element random so an unwanted write shows up.
  auto random_states = [&](size_t n) {
    std::vector<StateT> out(n);
    for (auto& x : out) x = StateT(uniform(-gdn_example::kStateRange, gdn_example::kStateRange));
    return out;
  };
  const std::vector<StateT> pool_before = random_states(size_t(pool) * stride);
  // A separate initial-state pool gets its own stride, one k row longer.
  const size_t in_stride = stride + Dk;
  const std::vector<StateT> in_before = random_states(c.state_in ? size_t(pool) * in_stride : 0);
  const bool dense = c.capture == Capture::kDense || c.capture == Capture::kDenseByPool;
  const int dense_rows = c.capture == Capture::kDenseByPool ? pool : batch;
  // Dense capture rows of `steps` state planes, also one k row longer than needed.
  const size_t dense_stride = steps * slot_elems + Dk;
  const std::vector<StateT> dense_before = random_states(dense ? dense_rows * dense_stride : 0);

  // Each sequence's initial state, from its read slot; only a verified run needs it.
  std::vector<StateT> const& source = c.state_in ? in_before : pool_before;
  const size_t source_stride = c.state_in ? in_stride : stride;
  if (opt.verify) ref.state.assign(size_t(batch) * slot_elems, 0.0f);
  for (int bi = 0; bi < batch && opt.verify; ++bi) {
    if (read[bi] < 0) continue;
    const StateT* src = source.data() + size_t(read[bi]) * source_stride;
    std::transform(src, src + slot_elems, ref.state.data() + bi * slot_elems,
                   [](StateT x) { return float(x); });
  }
  ref.has_state = has_init;
  ref.keep_token_states = c.capture != Capture::kNone;

  // Device copies.
  auto to_t = [](std::vector<float> const& src) { return std::vector<T>(src.begin(), src.end()); };
  DeviceBuffer<T> q(ref.q.size()), k(ref.k.size()), v(ref.v.size());
  DeviceBuffer<GateT> a_buf(a.size()), b_buf(b.size());
  DeviceBuffer<float> A_log_buf(Hv), dt_bias_buf(Hv);
  DeviceBuffer<int> query_start_loc(seq_start.size()), cache_indices(batch);
  DeviceBuffer<int> out_cache_indices(batch), per_token_cache_indices(scatter.size());
  DeviceBuffer<bool> has_initial_state(batch);
  DeviceBuffer<StateT> state(pool_before.size()), state_in(in_before.size()),
      intermediate(dense_before.size());
  DeviceBuffer<T> out(size_t(tokens) * Hv * Dv);
  q.upload(to_t(ref.q)); k.upload(to_t(ref.k)); v.upload(to_t(ref.v));
  a_buf.upload(a); b_buf.upload(b); A_log_buf.upload(A_log); dt_bias_buf.upload(dt_bias);
  query_start_loc.upload(seq_start); cache_indices.upload(read); out_cache_indices.upload(commit);
  per_token_cache_indices.upload(scatter);
  compat::get_default_queue().memcpy(has_initial_state.ptr, has_init.data(), batch).wait();
  state.upload(pool_before);
  if (c.state_in) state_in.upload(in_before);
  if (dense) intermediate.upload(dense_before);

  // Precomputed gates need neither A_log nor dt_bias.
  const float* A_log_ptr = kPrecomputed ? nullptr : A_log_buf.ptr;
  const float* dt_bias_ptr = kPrecomputed ? nullptr : dt_bias_buf.ptr;
  const bool* has_initial_ptr = c.mixed_initial ? has_initial_state.ptr : nullptr;
  const int* out_cache_ptr = c.out_slots ? out_cache_indices.ptr : nullptr;

  gdn::GDNDecodeArguments args{};
  gdn::GDNDecodeMtpArguments mtp_args{};
  if (mtp) {
    mtp_args.batch_size = batch;
    mtp_args.num_spec_tokens = steps;
    mtp_args.total_seqlen = tokens;
    mtp_args.num_k_heads = Hk;
    mtp_args.num_v_heads = Hv;
    mtp_args.head_k_dim = Dk;
    mtp_args.head_v_dim = Dv;
    mtp_args.ssm_state_stride_0 = static_cast<int64_t>(stride);
    mtp_args.intermediate_state_stride_0 = dense ? static_cast<int64_t>(dense_stride) : 0;
    mtp_args.q = q.ptr;
    mtp_args.k = k.ptr;
    mtp_args.v = v.ptr;
    mtp_args.beta_logits = b_buf.ptr;
    mtp_args.a = a_buf.ptr;
    mtp_args.A_log = A_log_ptr;
    mtp_args.dt_bias = dt_bias_ptr;
    mtp_args.query_start_loc = c.varlen ? query_start_loc.ptr : nullptr;
    mtp_args.cache_indices = cache_indices.ptr;
    mtp_args.out_cache_indices = out_cache_ptr;
    mtp_args.per_token_cache_indices =
        c.capture == Capture::kPerToken ? per_token_cache_indices.ptr : nullptr;
    mtp_args.has_initial_state = has_initial_ptr;
    mtp_args.core_attn_out = out.ptr;
    mtp_args.ssm_state = state.ptr;
    mtp_args.ssm_state_in = c.state_in ? state_in.ptr : nullptr;
    mtp_args.ssm_state_in_stride_0 = c.state_in ? static_cast<int64_t>(in_stride) : 0;
    mtp_args.intermediate_states = dense ? intermediate.ptr : nullptr;
    mtp_args.intermediate_by_pool = c.capture == Capture::kDenseByPool;
    mtp_args.disable_state_update = c.disable_update;
    mtp_args.q_scale = c.q_scale;
    mtp_args.use_qk_l2norm = c.l2norm;
  } else {
    args.batch_size = batch;
    args.total_seqlen = batch;
    args.num_k_heads = Hk;
    args.num_v_heads = Hv;
    args.head_k_dim = Dk;
    args.head_v_dim = Dv;
    args.ssm_state_stride_0 = static_cast<int64_t>(stride);
    args.q = q.ptr;
    args.k = k.ptr;
    args.v = v.ptr;
    args.beta_logits = b_buf.ptr;
    args.a = a_buf.ptr;
    args.A_log = A_log_ptr;
    args.dt_bias = dt_bias_ptr;
    args.query_start_loc = nullptr;
    args.cache_indices = cache_indices.ptr;
    args.out_cache_indices = out_cache_ptr;
    args.has_initial_state = has_initial_ptr;
    args.core_attn_out = out.ptr;
    args.ssm_state = state.ptr;
    args.q_scale = c.q_scale;
    args.use_qk_l2norm = c.l2norm;
  }

  sycl::queue queue = compat::get_default_queue();
  cutlass::Status status = cutlass::Status::kSuccess;
  auto launch = [&] {
    if (status != cutlass::Status::kSuccess) return;
    if (mtp) {
      status = gdn_decode_example::launch_mtp<StateT, GatePolicy>(queue, mtp_args);
    } else if constexpr (std::is_same_v<GatePolicy, ActGates>) {
      status = gdn_decode_example::launch_decode<StateT, GatePolicy>(queue, args);
    } else {
      // The production op decodes one token with token-major bf16 gates only.
      status = cutlass::Status::kErrorInvalidProblem;
    }
  };
  auto rejected = [&] {
    std::cerr << "Error: the launcher rejected the problem (status " << int(status) << ")\n";
    return -1;
  };

  if (opt.verify) {
    launch();
    queue.wait_and_throw();
    if (status != cutlass::Status::kSuccess) return rejected();
    const gdn_example::RecurrenceOutput res = gdn_example::reference_recurrence(ref);
    const float state_tol = gdn_decode_example::state_tolerance<StateT>();
    using gdn_decode_example::ElementCheck;

    // Output rows: the recurrence, or zeros for an inactive sequence.
    ElementCheck out_check("output");
    const std::vector<T> out_got = out.download();
    std::vector<float> out_ref = res.out;
    const size_t row_elems = size_t(Hv) * Dv;
    for (int bi = 0; bi < batch; ++bi) {
      for (size_t i = seq_start[bi] * row_elems; i < seq_start[bi + 1] * row_elems; ++i) {
        if (read[bi] < 0) out_ref[i] = 0.0f;
        out_check.near(i, float(out_got[i]), out_ref[i], gdn_example::kTolerance);
      }
    }
    const bool out_l2_ok = gdn_example::relative_l2_error_ok("output", out_got, out_ref);

    // Which state each written slot and capture plane holds; the rest stay as they were.
    const float* const final_states = res.state.data();
    const float* const token_states = res.token_states.data();
    std::vector<float const*> slot_ref(pool, nullptr);
    std::vector<float const*> plane_ref(dense ? size_t(dense_rows) * steps : 0, nullptr);
    for (int bi = 0; bi < batch; ++bi) {
      if (read[bi] < 0 || seq_len[bi] == 0) continue;  // writes nothing
      for (int t = 0; t < std::min(seq_len[bi], steps); ++t) {
        const float* token_state = token_states + size_t(seq_start[bi] + t) * slot_elems;
        if (c.capture == Capture::kPerToken) {
          const int slot = scatter[size_t(bi) * steps + t];
          if (slot >= 0) slot_ref[slot] = token_state;
        } else if (dense) {
          const int row = c.capture == Capture::kDenseByPool ? read[bi] : bi;
          plane_ref[size_t(row) * steps + t] = token_state;
        }
      }
      const int slot = c.out_slots ? commit[bi] : read[bi];
      if (!c.disable_update && slot >= 0) slot_ref[slot] = final_states + bi * slot_elems;
    }

    ElementCheck pool_check("state pool");
    const std::vector<StateT> pool_got = state.download();
    for (int slot = 0; slot < pool; ++slot) {
      for (size_t e = 0; e < stride; ++e) {
        const size_t i = slot * stride + e;
        if (slot_ref[slot] != nullptr && e < slot_elems) {
          pool_check.near(i, float(pool_got[i]), slot_ref[slot][e], state_tol);
        } else {
          pool_check.unchanged(i, pool_got[i], pool_before[i]);
        }
      }
    }
    ElementCheck in_check("initial-state pool");
    if (c.state_in) {
      const std::vector<StateT> in_got = state_in.download();
      for (size_t i = 0; i < in_got.size(); ++i) in_check.unchanged(i, in_got[i], in_before[i]);
    }
    ElementCheck dense_check("intermediate states");
    if (dense) {
      const std::vector<StateT> dense_got = intermediate.download();
      for (int row = 0; row < dense_rows; ++row) {
        for (size_t e = 0; e < dense_stride; ++e) {
          const size_t i = row * dense_stride + e, t = e / slot_elems;
          float const* plane = t < size_t(steps) ? plane_ref[row * steps + t] : nullptr;
          if (plane != nullptr) {
            dense_check.near(i, float(dense_got[i]), plane[e % slot_elems], state_tol);
          } else {
            dense_check.unchanged(i, dense_got[i], dense_before[i]);
          }
        }
      }
    }
    // Every region reports its own mismatches.
    const bool regions_passed[] = {out_l2_ok, out_check.passed(), pool_check.passed(),
                                   in_check.passed(), dense_check.passed()};
    const bool passed = std::all_of(std::begin(regions_passed), std::end(regions_passed),
                                    [](bool region) { return region; });
    if (!in_suite) std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
    if (!passed) return -1;
  }

  const double seconds = gdn_example::time_launches(opt, launch);
  if (status != cutlass::Status::kSuccess) return rejected();
  // Per token and v-head: decay and S k, the rank-1 update, and S q.
  const double flops = 6.0 * Dk * Dv * tokens * Hv;
  // q/k/v/o, the two gates, and the state read once and written once.
  const double bytes = 2.0 * tokens * Hk * Dk * sizeof(T) + 2.0 * tokens * Hv * Dv * sizeof(T) +
                       2.0 * tokens * Hv * sizeof(GateT) +
                       2.0 * batch * Hv * double(head_state) * sizeof(StateT);
  gdn_example::print_performance(seconds, flops, bytes);
  return 0;
}

/// The run_case instance of a case's state dtype and gate form.
int run(Case const& c, gdn_example::Options const& opt, bool in_suite) {
  if (c.state == StateType::kBf16) {
    if (c.gates == Gates::kAct) return run_case<T, ActGates>(c, opt, in_suite);
    std::cerr << "Error: bf16 state takes token-major bf16 gates only\n";
    return -1;
  }
  switch (c.gates) {
    case Gates::kAct: return run_case<float, ActGates>(c, opt, in_suite);
    case Gates::kFp32: return run_case<float, Fp32Gates>(c, opt, in_suite);
    default: return run_case<float, PrecomputedGates>(c, opt, in_suite);
  }
}

/* The coverage suite. Small shapes except where a tile needs a large launch: the
 * decode large tile from kSmallDecodeHeads batch * num_v_heads, the L2-bypass store
 * above kL2WriteBackMaxHeads, the vectorized MTP tile from 4 tokens and
 * kMinVectorizedMtpStateElements state elements (fp32 state, 32 B aligned slots). */
std::vector<Case> coverage_cases() {
  std::vector<Case> cases;
  auto add = [&](std::string name, auto&& edit) {
    Case c;
    c.name = std::move(name);
    edit(c);
    cases.push_back(c);
  };
  auto shape = [](Case& c, int batch, int hv, int hk, int dk, int dv) {
    c.batch = batch, c.num_v_heads = hv, c.num_k_heads = hk, c.head_k_dim = dk, c.head_v_dim = dv;
  };
  auto branches = [](Case& c) { c.inactive = c.out_slots = c.mixed_initial = true; };

  // Representative model shapes (Hk 16, Dk = Dv = 128): fp32 state, L2 write-back at batch 1, bypass above.
  for (int batch : {1, 32, 256}) {
    for (int hv : {32, 48, 128}) {
      add("model B" + std::to_string(batch) + " Hv" + std::to_string(hv),
          [&](Case& c) { shape(c, batch, hv, 16, 128, 128); });
    }
  }

  // Decode, fp32 state.
  add("decode fp32 dk32 small tile, inactive, out slots, mixed initial", [&](Case& c) {
    shape(c, 4, 8, 2, 32, 64), branches(c);
  });
  add("decode fp32 dk32 large tile, partial v rows, q_scale, no l2norm", [&](Case& c) {
    shape(c, 128, 8, 4, 32, 96), c.q_scale = kQScale, c.l2norm = false;
  });
  add("decode fp32 dk64 small tile, partial v rows, q_scale, mixed initial", [&](Case& c) {
    shape(c, 3, 4, 1, 64, 80), c.q_scale = kQScale, c.mixed_initial = true;
  });
  add("decode fp32 dk64 large tile, inactive, out slots", [&](Case& c) {
    shape(c, 64, 16, 4, 64, 64), c.inactive = c.out_slots = true;
  });
  add("decode fp32 dk128 padded slots, small tile, inactive, out slots, mixed initial",
      [&](Case& c) { shape(c, 4, 8, 2, 128, 128), c.padded_slots = true, branches(c); });
  add("decode fp32 dk128 padded slots, large tile, no l2norm", [&](Case& c) {
    shape(c, 64, 16, 8, 128, 128), c.padded_slots = true, c.l2norm = false;
  });
  add("decode fp32 dk128 L2 write-back, partial v rows, branches, q_scale", [&](Case& c) {
    shape(c, 4, 8, 4, 128, 80), branches(c), c.q_scale = kQScale;
  });
  add("decode fp32 dk128 L2 bypass, branches, no l2norm", [&](Case& c) {
    shape(c, 32, 16, 4, 128, 128), branches(c), c.l2norm = false;
  });

  // Decode, bf16 state.
  auto bf16 = [](Case& c) { c.state = StateType::kBf16; };
  add("decode bf16 dk32 small tile, branches", [&](Case& c) {
    bf16(c), shape(c, 4, 8, 4, 32, 64), branches(c);
  });
  add("decode bf16 dk32 large tile, q_scale", [&](Case& c) {
    bf16(c), shape(c, 128, 8, 2, 32, 64), c.q_scale = kQScale;
  });
  add("decode bf16 dk64 small tile, no l2norm, q_scale", [&](Case& c) {
    bf16(c), shape(c, 2, 16, 16, 64, 64), c.l2norm = false, c.q_scale = kQScale;
  });
  add("decode bf16 dk64 large tile, partial v rows, inactive, out slots", [&](Case& c) {
    bf16(c), shape(c, 64, 16, 4, 64, 80), c.inactive = c.out_slots = true;
  });
  add("decode bf16 dk128 small tile, branches", [&](Case& c) {
    bf16(c), shape(c, 4, 8, 2, 128, 128), branches(c);
  });
  add("decode bf16 dk128 large tile", [&](Case& c) { bf16(c), shape(c, 64, 32, 16, 128, 128); });

  // MTP, fp32 state, token-major bf16 gates.
  auto mtp = [](Case& c, int tokens) { c.num_spec_tokens = tokens; };
  add("mtp fp32 dk32 T3, varlen, per-token, inactive, out slots", [&](Case& c) {
    shape(c, 4, 4, 2, 32, 64), mtp(c, 3), c.varlen = true, c.capture = Capture::kPerToken;
    c.inactive = c.out_slots = true;
  });
  add("mtp fp32 dk64 T64, dense, mixed initial", [&](Case& c) {
    shape(c, 3, 8, 4, 64, 64), mtp(c, 64), c.capture = Capture::kDense, c.mixed_initial = true;
  });
  add("mtp fp32 dk128 T2, dense by pool, no commit, no l2norm, q_scale", [&](Case& c) {
    shape(c, 2, 4, 1, 128, 128), mtp(c, 2), c.capture = Capture::kDenseByPool;
    c.disable_update = true, c.l2norm = false, c.q_scale = kQScale;
  });
  add("mtp fp32 dk128 T1, partial v rows, branches", [&](Case& c) {
    shape(c, 3, 4, 2, 128, 96), mtp(c, 1), branches(c);
  });
  add("mtp fp32 dk128 T4 padded slots", [&](Case& c) {
    shape(c, 4, 16, 8, 128, 128), mtp(c, 4), c.padded_slots = true;
  });
  add("mtp fp32 dk32 T4 vectorized, per-token, inactive, out slots", [&](Case& c) {
    shape(c, 16, 32, 8, 32, 64), mtp(c, 4), c.capture = Capture::kPerToken;
    c.inactive = c.out_slots = true;
  });
  add("mtp fp32 dk64 T8 vectorized, dense by pool, state in, mixed initial", [&](Case& c) {
    shape(c, 8, 16, 4, 64, 128), mtp(c, 8), c.capture = Capture::kDenseByPool;
    c.state_in = c.mixed_initial = true;
  });
  add("mtp fp32 dk128 T6 vectorized, varlen, dense, no commit, no l2norm, q_scale",
      [&](Case& c) {
        shape(c, 4, 16, 8, 128, 128), mtp(c, 6), c.varlen = true, c.capture = Capture::kDense;
        c.disable_update = true, c.l2norm = false, c.q_scale = kQScale;
      });
  add("mtp fp32 dk128 T4 vectorized, odd v rows, inactive, out slots", [&](Case& c) {
    shape(c, 8, 16, 4, 128, 65), mtp(c, 4), c.inactive = c.out_slots = true;
  });

  // MTP, bf16 state, token-major bf16 gates.
  add("mtp bf16 dk32 T8, varlen, per-token, inactive, out slots", [&](Case& c) {
    bf16(c), shape(c, 4, 4, 2, 32, 64), mtp(c, 8), c.varlen = true;
    c.capture = Capture::kPerToken, c.inactive = c.out_slots = true;
  });
  add("mtp bf16 dk64 T4, partial v rows, dense by pool, state in, mixed initial", [&](Case& c) {
    bf16(c), shape(c, 3, 8, 2, 64, 80), mtp(c, 4), c.capture = Capture::kDenseByPool;
    c.state_in = c.mixed_initial = true;
  });
  add("mtp bf16 dk128 T4, dense, no commit, no l2norm, q_scale", [&](Case& c) {
    bf16(c), shape(c, 16, 16, 8, 128, 128), mtp(c, 4), c.capture = Capture::kDense;
    c.disable_update = true, c.l2norm = false, c.q_scale = kQScale;
  });

  // MTP, fp32 state, raw fp32 gates and precomputed gates (the production small prefill).
  for (Gates gates : {Gates::kFp32, Gates::kPrecomputed}) {
    const std::string g = gates == Gates::kFp32 ? "fp32 gates" : "precomputed gates";
    auto with = [gates](Case& c) { c.gates = gates; };
    const bool raw = gates == Gates::kFp32;
    add("mtp " + g + " dk32 T" + (raw ? "2" : "1") + ", state in, mixed initial", [&](Case& c) {
      with(c), shape(c, 4, 4, 2, 32, 64), mtp(c, raw ? 2 : 1), c.state_in = c.mixed_initial = true;
    });
    add("mtp " + g + " dk32 vectorized, " + (raw ? "varlen, state in, mixed initial"
                                                 : "per-token, inactive, out slots"),
        [&](Case& c) {
          with(c), shape(c, 16, 32, 8, 32, 64), mtp(c, raw ? 4 : 6);
          if (raw) {
            c.varlen = c.state_in = c.mixed_initial = true;
          } else {
            c.capture = Capture::kPerToken, c.inactive = c.out_slots = true;
          }
        });
    add("mtp " + g + " dk64, " + (raw ? "T16 per-token, inactive, out slots"
                                      : "T3 partial v rows, varlen, q_scale"),
        [&](Case& c) {
          with(c);
          if (raw) {
            shape(c, 3, 8, 4, 64, 64), mtp(c, 16), c.capture = Capture::kPerToken;
            c.inactive = c.out_slots = true;
          } else {
            shape(c, 3, 8, 2, 64, 80), mtp(c, 3), c.varlen = true, c.q_scale = kQScale;
          }
        });
    add("mtp " + g + " dk64 vectorized, " + (raw ? "T5 dense, no l2norm, q_scale"
                                                 : "T4 dense, state in, mixed initial"),
        [&](Case& c) {
          with(c), shape(c, 8, 16, 4, 64, 128), mtp(c, raw ? 5 : 4), c.capture = Capture::kDense;
          if (raw) {
            c.l2norm = false, c.q_scale = kQScale;
          } else {
            c.state_in = c.mixed_initial = true;
          }
        });
    add("mtp " + g + " dk128, " + (raw ? "T3 state in, mixed initial"
                                       : "T32 dense by pool, no commit, no l2norm"),
        [&](Case& c) {
          with(c);
          if (raw) {
            shape(c, 2, 8, 2, 128, 128), mtp(c, 3), c.state_in = c.mixed_initial = true;
          } else {
            shape(c, 2, 4, 2, 128, 128), mtp(c, 32), c.capture = Capture::kDenseByPool;
            c.disable_update = true, c.l2norm = false;
          }
        });
    add("mtp " + g + " dk128 vectorized, " + (raw ? "T8 dense by pool, state in, no commit"
                                                  : "T4 varlen, state in, mixed initial"),
        [&](Case& c) {
          with(c), shape(c, 4, 16, raw ? 16 : 8, 128, 128), mtp(c, raw ? 8 : 4);
          c.state_in = true;
          if (raw) {
            c.capture = Capture::kDenseByPool, c.disable_update = c.mixed_initial = true;
          } else {
            c.varlen = c.mixed_initial = true;
          }
        });
  }
  return cases;
}

/* The launcher rejection checks. The base is one valid problem, small enough to keep
 * every buffer on the device: kRejectBatch sequences of kRejectTokens tokens, one k head
 * and two v heads of kRejectHeadDim. Each entry breaks one rule of it. */
inline constexpr int kRejectBatch = 2, kRejectTokens = 2, kRejectHeadDim = 32;
inline constexpr int kRejectVHeads = 2;
/// head_k_dim values the launchers refuse: 16 is excluded, 96 has no instance.
inline constexpr int kExcludedHeadDim = 16, kUninstantiatedHeadDim = 96;

template <class Args>
using Mutations = std::vector<std::pair<std::string, std::function<void(Args&)>>>;

/* Buffers of the base problem, every output and state element random, so a launch that
 * should not have happened shows up as a changed element. */
template <class StateT, class GateT>
struct RejectionBuffers {
  static constexpr int kTokens = kRejectBatch * kRejectTokens;
  static constexpr int64_t kSlotElems = int64_t(kRejectVHeads) * kRejectHeadDim * kRejectHeadDim;

  std::mt19937 rng{gdn_example::Options{}.seed};
  std::vector<T> out_before = gdn_example::random_vector<T>(
      size_t(kTokens) * kRejectVHeads * kRejectHeadDim, gdn_example::kActRange, rng);
  std::vector<StateT> state_before = gdn_example::random_vector<StateT>(
      size_t(kRejectBatch) * kSlotElems, gdn_example::kStateRange, rng);
  std::vector<StateT> state_in_before = gdn_example::random_vector<StateT>(
      state_before.size(), gdn_example::kStateRange, rng);
  std::vector<StateT> intermediate_before = gdn_example::random_vector<StateT>(
      size_t(kRejectBatch) * kRejectTokens * kSlotElems, gdn_example::kStateRange, rng);

  gdn_example::DeviceBuffer<T> q{size_t(kTokens) * kRejectHeadDim}, k{q.count},
      v{out_before.size()}, out{out_before.size()};
  gdn_example::DeviceBuffer<GateT> a{size_t(kTokens) * kRejectVHeads}, b{a.count};
  gdn_example::DeviceBuffer<float> A_log{kRejectVHeads}, dt_bias{kRejectVHeads};
  gdn_example::DeviceBuffer<int> query_start_loc{kRejectBatch + 1}, cache_indices{kRejectBatch},
      per_token_cache_indices{size_t(kRejectBatch) * kRejectTokens};
  gdn_example::DeviceBuffer<StateT> state{state_before.size()}, state_in{state_before.size()},
      intermediate{intermediate_before.size()};

  RejectionBuffers() {
    q.upload(gdn_example::random_vector<T>(q.count, gdn_example::kActRange, rng));
    k.upload(gdn_example::random_vector<T>(k.count, gdn_example::kActRange, rng));
    v.upload(gdn_example::random_vector<T>(v.count, gdn_example::kActRange, rng));
    a.upload(gdn_example::random_vector<GateT>(a.count, gdn_example::kGateRange, rng));
    b.upload(gdn_example::random_vector<GateT>(b.count, gdn_example::kGateRange, rng));
    A_log.upload(std::vector<float>(kRejectVHeads, gdn_example::kALogMin));
    dt_bias.upload(std::vector<float>(kRejectVHeads, 0.0f));
    query_start_loc.upload(std::vector<int>(kRejectBatch + 1, 0));  // every sequence empty
    std::vector<int> slots(kRejectBatch), scatter(per_token_cache_indices.count, -1);
    for (int i = 0; i < kRejectBatch; ++i) slots[i] = i;
    cache_indices.upload(slots);
    per_token_cache_indices.upload(scatter);
    out.upload(out_before);
    state.upload(state_before);
    state_in.upload(state_in_before);
    intermediate.upload(intermediate_before);
  }

  /// The base problem's fields both argument structs share.
  template <class Args>
  void fill_shared(Args& args) const {
    args.batch_size = kRejectBatch;
    args.num_k_heads = 1;
    args.num_v_heads = kRejectVHeads;
    args.head_k_dim = kRejectHeadDim;
    args.head_v_dim = kRejectHeadDim;
    args.ssm_state_stride_0 = kSlotElems;
    args.q = q.ptr;
    args.k = k.ptr;
    args.v = v.ptr;
    args.beta_logits = b.ptr;
    args.a = a.ptr;
    args.A_log = A_log.ptr;
    args.dt_bias = dt_bias.ptr;
    args.cache_indices = cache_indices.ptr;
    args.core_attn_out = out.ptr;
    args.ssm_state = state.ptr;
    args.q_scale = 0.0f;
    args.use_qk_l2norm = true;
  }

  /// True when no output or state element changed; reports the regions that did.
  bool unchanged() const {
    using gdn_decode_example::ElementCheck;
    ElementCheck checks[] = {ElementCheck("output"), ElementCheck("state pool"),
                             ElementCheck("initial-state pool"),
                             ElementCheck("intermediate states")};
    auto compare = [](ElementCheck& check, auto const& got, auto const& before) {
      for (size_t i = 0; i < got.size(); ++i) check.unchanged(i, got[i], before[i]);
      return check.passed();
    };
    const bool regions_passed[] = {
        compare(checks[0], out.download(), out_before),
        compare(checks[1], state.download(), state_before),
        compare(checks[2], state_in.download(), state_in_before),
        compare(checks[3], intermediate.download(), intermediate_before)};
    return std::all_of(std::begin(regions_passed), std::end(regions_passed),
                       [](bool region) { return region; });
  }
};

/// Rejections both launchers make, on the fields their argument structs share.
template <class GatePolicy, class Args>
Mutations<Args> shared_rejections() {
  // The fewest v heads whose state no longer fits the int range.
  const int over_int_heads =
      std::numeric_limits<int>::max() / kRejectHeadDim / kRejectHeadDim + 1;
  Mutations<Args> m = {
      {"negative batch", [](Args& a) { a.batch_size = -1; }},
      {"negative total_seqlen", [](Args& a) { a.total_seqlen = -1; }},
      {"no v heads", [](Args& a) { a.num_v_heads = 0; }},
      {"no k heads", [](Args& a) { a.num_k_heads = 0; }},
      {"num_v_heads not a multiple of num_k_heads",
       [](Args& a) {
         a.num_k_heads = 2;
         a.num_v_heads = 3;
       }},
      {"excluded head_k_dim", [](Args& a) { a.head_k_dim = kExcludedHeadDim; }},
      {"uninstantiated head_k_dim", [](Args& a) { a.head_k_dim = kUninstantiatedHeadDim; }},
      {"no head_v_dim", [](Args& a) { a.head_v_dim = 0; }},
      {"state past the int range", [=](Args& a) { a.num_v_heads = over_int_heads; }},
      {"state stride below the slot", [](Args& a) { a.ssm_state_stride_0 -= 1; }},
      {"negative q_scale", [](Args& a) { a.q_scale = -1.0f; }},
      {"NaN q_scale", [](Args& a) { a.q_scale = std::numeric_limits<float>::quiet_NaN(); }},
      {"no q", [](Args& a) { a.q = nullptr; }},
      {"no k", [](Args& a) { a.k = nullptr; }},
      {"no v", [](Args& a) { a.v = nullptr; }},
      {"no beta_logits", [](Args& a) { a.beta_logits = nullptr; }},
      {"no a", [](Args& a) { a.a = nullptr; }},
      {"no cache_indices", [](Args& a) { a.cache_indices = nullptr; }},
      {"no core_attn_out", [](Args& a) { a.core_attn_out = nullptr; }},
      {"no ssm_state", [](Args& a) { a.ssm_state = nullptr; }},
  };
  // Precomputed gates need neither; the coverage suite launches them without.
  if constexpr (!GatePolicy::kPrecomputed) {
    m.push_back({"no A_log", [](Args& a) { a.A_log = nullptr; }});
    m.push_back({"no dt_bias", [](Args& a) { a.dt_bias = nullptr; }});
  }
  return m;
}

/* Runs every mutation through `launch`: the invalid ones must return kErrorInvalidProblem
 * and the empty ones kSuccess, and none may write a buffer. Then the base itself must
 * return kSuccess. Prints the case line. */
template <class Args, class Buffers, class Launch>
bool check_rejections(std::string const& launcher, Args const& base,
                      Mutations<Args> const& invalid, Mutations<Args> const& empty,
                      Buffers const& buffers, Launch&& launch) {
  bool passed = true;
  size_t rejected = 0;
  for (auto const& [what, mutate] : invalid) {
    Args a = base;
    mutate(a);
    if (launch(a) != cutlass::Status::kErrorInvalidProblem) {
      std::cout << "    not rejected: " << what << "\n";
      passed = false;
    } else {
      ++rejected;
    }
  }
  for (auto const& [what, mutate] : empty) {
    Args a = base;
    mutate(a);
    if (launch(a) != cutlass::Status::kSuccess) {
      std::cout << "    not accepted: " << what << "\n";
      passed = false;
    }
  }
  compat::get_default_queue().wait_and_throw();
  passed = buffers.unchanged() && passed;
  // The base is accepted, so each rejection above is that entry's alone. It runs after
  // the unchanged check: it writes the output and the state pool.
  const cutlass::Status base_status = launch(base);
  compat::get_default_queue().wait_and_throw();
  if (base_status != cutlass::Status::kSuccess) {
    std::cout << "    the valid base problem was rejected (status " << int(base_status) << ")\n";
    passed = false;
  }
  std::cout << launcher << ": " << rejected << " of " << invalid.size()
            << " invalid problems rejected: " << (passed ? "Passed" : "Failed") << std::endl;
  return passed;
}

/// Every rejection and empty-batch no-op of recurrent_gated_delta_rule_launch.
template <class StateT>
bool run_decode_rejections(std::string const& launcher) {
  using Args = gdn::GDNDecodeArguments;
  RejectionBuffers<StateT, ActGates::GateT> buffers;
  Args base{};
  buffers.fill_shared(base);
  base.total_seqlen = kRejectBatch;
  Mutations<Args> invalid = shared_rejections<ActGates, Args>();
  invalid.push_back({"total_seqlen off batch_size", [](Args& a) { a.total_seqlen += 1; }});
  const Mutations<Args> empty = {
      {"empty batch, every pointer null", [](Args& a) { a = Args{}; }},
  };
  sycl::queue queue = compat::get_default_queue();
  return check_rejections(launcher, base, invalid, empty, buffers, [&](Args const& a) {
    return gdn_decode_example::launch_decode<StateT, ActGates>(queue, a);
  });
}

/// Every rejection and no-op of recurrent_gated_delta_rule_mtp_launch, for one gate form.
template <class StateT, class GatePolicy>
bool run_mtp_rejections(std::string const& launcher) {
  using Args = gdn::GDNDecodeMtpArguments;
  using Buffers = RejectionBuffers<StateT, typename GatePolicy::GateT>;
  Buffers buffers;
  Args base{};
  buffers.fill_shared(base);
  base.num_spec_tokens = kRejectTokens;
  base.total_seqlen = Buffers::kTokens;
  constexpr int64_t kSlotElems = Buffers::kSlotElems;
  void* const intermediate = buffers.intermediate.ptr;
  StateT const* const state_in = buffers.state_in.ptr;
  int const* const scatter = buffers.per_token_cache_indices.ptr;
  int const* const empty_starts = buffers.query_start_loc.ptr;

  Mutations<Args> invalid = shared_rejections<GatePolicy, Args>();
  const Mutations<Args> mtp_only = {
      {"no tokens per sequence", [](Args& a) { a.num_spec_tokens = 0; }},
      {"tokens per sequence past kMaxSpecTokens",
       [](Args& a) {
         a.num_spec_tokens = gdn::kMaxSpecTokens + 1;
         a.total_seqlen = a.batch_size * a.num_spec_tokens;
       }},
      {"no sequences, some tokens", [](Args& a) { a.batch_size = 0; }},
      {"rectangular total_seqlen off batch * tokens", [](Args& a) { a.total_seqlen += 1; }},
      {"dense and per-token capture both",
       [=](Args& a) {
         a.intermediate_states = intermediate;
         a.intermediate_state_stride_0 = kSlotElems * a.num_spec_tokens;
         a.per_token_cache_indices = scatter;
       }},
      {"initial-state stride below the slot",
       [=](Args& a) {
         a.ssm_state_in = state_in;
         a.ssm_state_in_stride_0 = kSlotElems - 1;
       }},
      {"intermediate stride below the tokens' slots",
       [=](Args& a) {
         a.intermediate_states = intermediate;
         a.intermediate_state_stride_0 = kSlotElems * a.num_spec_tokens - 1;
       }},
  };
  invalid.insert(invalid.end(), mtp_only.begin(), mtp_only.end());
  const Mutations<Args> empty = {
      {"empty batch, every pointer null", [](Args& a) { a = Args{}; }},
      {"varlen, every sequence empty",
       [=](Args& a) {
         a.query_start_loc = empty_starts;
         a.total_seqlen = 0;
       }},
  };
  sycl::queue queue = compat::get_default_queue();
  return check_rejections(launcher, base, invalid, empty, buffers, [&](Args const& a) {
    return gdn_decode_example::launch_mtp<StateT, GatePolicy>(queue, a);
  });
}

/// The rejection checks of every launcher instance the suite runs; returns the failures.
int run_rejection_cases() {
  const bool passed[] = {
      run_decode_rejections<float>("decode launcher, fp32 state"),
      run_decode_rejections<T>("decode launcher, bf16 state"),
      run_mtp_rejections<float, ActGates>("MTP launcher, fp32 state"),
      run_mtp_rejections<T, ActGates>("MTP launcher, bf16 state"),
      run_mtp_rejections<float, Fp32Gates>("MTP launcher, fp32 gates"),
      run_mtp_rejections<float, PrecomputedGates>("MTP launcher, precomputed gates"),
  };
  return static_cast<int>(std::count(std::begin(passed), std::end(passed), false));
}

int main(int argc, char const** argv) {
  gdn_example::Options opt;
  int num_spec_tokens = 0;
  std::string state = "fp32";
  bool own_flags = false;
  {
    // Throws at the end of this scope on any flag left unread.
    cutlass::CommandLine cmd(argc, argv);
    opt.parse(cmd);
    own_flags = cmd.check_cmd_line_flag("num_spec_tokens") || cmd.check_cmd_line_flag("state");
    cmd.get_cmd_line_argument("num_spec_tokens", num_spec_tokens, num_spec_tokens);
    cmd.get_cmd_line_argument("state", state, state);
  }
  if (opt.help) {
    opt.print_usage(std::cout, "57_xe35_gdn_decode", /*has_seq_len=*/false);
    std::cout << "  --num_spec_tokens=<int>  tokens per sequence, through the MTP launcher\n"
              << "                           (default 0: one-token decode)\n"
              << "  --state=<fp32|bf16>      state dtype (default fp32)\n";
    return 0;
  }
  if (state != "fp32" && state != "bf16") {
    std::cerr << "Error: --state must be fp32 or bf16\n";
    return -1;
  }
  if (opt.shape_given || own_flags) {
    const bool shape_ok =
        num_spec_tokens > 0
            ? gdn::is_supported_gdn_decode_mtp_shape(opt.batch, num_spec_tokens, opt.num_v_heads,
                                                     opt.num_k_heads, opt.head_k_dim,
                                                     opt.head_v_dim)
            : gdn::is_supported_gdn_decode_shape(opt.batch, opt.num_v_heads, opt.num_k_heads,
                                                 opt.head_k_dim, opt.head_v_dim);
    if (num_spec_tokens < 0 || !shape_ok) {
      std::cerr << "Error: shape must be positive, num_v_heads a multiple of num_k_heads, "
                << "head_k_dim one of {32, 64, 128}, num_spec_tokens at most "
                << gdn::kMaxSpecTokens << " and the state within the int range\n";
      return -1;
    }
    std::cout << "GDN decode: batch=" << opt.batch << " num_v_heads=" << opt.num_v_heads
              << " num_k_heads=" << opt.num_k_heads << " head_k_dim=" << opt.head_k_dim
              << " head_v_dim=" << opt.head_v_dim;
    if (num_spec_tokens > 0) std::cout << " num_spec_tokens=" << num_spec_tokens;
    std::cout << " state=" << state << "\n";
    Case c;
    c.name = "shape";
    c.state = state == "bf16" ? StateType::kBf16 : StateType::kFp32;
    c.batch = opt.batch, c.num_v_heads = opt.num_v_heads, c.num_k_heads = opt.num_k_heads;
    c.head_k_dim = opt.head_k_dim, c.head_v_dim = opt.head_v_dim;
    c.num_spec_tokens = num_spec_tokens;
    c.scattered = false;
    return run(c, opt, /*in_suite=*/false);
  }

  // The suite: one verified, untimed launch per case.
  gdn_example::Options suite = opt;
  suite.verify = 1;
  suite.iterations = 0;
  suite.warmup = 0;
  int failures = 0;
  for (Case const& c : coverage_cases()) {
    const bool passed = run(c, suite, /*in_suite=*/true) == 0;
    std::cout << c.name << ": " << (passed ? "Passed" : "Failed") << std::endl;
    failures += !passed;
  }
  failures += run_rejection_cases();
  std::cout << "Disposition: " << (failures == 0 ? "Passed" : "Failed") << std::endl;
  return failures == 0 ? 0 : -1;
}
