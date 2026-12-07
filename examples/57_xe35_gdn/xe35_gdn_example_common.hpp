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
#pragma once

/*! \file
    \brief Host side shared by the GDN prefill and decode drivers: options, device
           buffers, the fp32 reference recurrence, the compare and the report line.

    Inputs are laid out as the production ops hold them: q/k/v and the gates packed at
    real token rows ([total_tokens, heads, dim] and [total_tokens, num_v_heads]),
    every sequence the same length, one state slot per sequence.
*/

#include "cutlass/cutlass.h"
#include "cutlass/bfloat16.h"
#include "cutlass/util/command_line.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace gdn_example {

/* Per-element tolerance (atol == rtol) of bf16 output against the fp32 reference,
 * the same bound FMHA's bf16 examples use. */
inline constexpr float kTolerance = 5e-2f;

/* Bound on the relative L2 error of a whole tensor, ||got - ref|| / ||ref||. The
 * per-element bound alone accepts an all-zero result where every reference value is
 * below kTolerance (a single decode token's output, for instance); this one does not. */
inline constexpr double kRelL2Tolerance = 2e-2;

/* Uniform input ranges, the GDN benchmark's (gdn_prefill_runner.hpp). They matter
 * for perf, not only for accuracy: launch 2 takes its exact decay-mask path for a
 * chunk whose decay passes kFactoredDecayMax (128 nats), and these keep a 64-token
 * chunk well below it, as in a trained model. With A_log up to +1 instead of 0,
 * launch 2 ran 1.83x slower at batch 1, 32 v-heads, 32K tokens. The initial state
 * is small so a long sequence is dominated by its own tokens. */
inline constexpr float kActRange = 1.0f;
inline constexpr float kGateRange = 2.0f;      ///< a, b and dt_bias in [-2, 2]
inline constexpr float kALogMin = -4.0f;       ///< A_log in [-4, 0]: exp(A_log) <= 1
inline constexpr float kALogMax = 0.0f;
inline constexpr float kStateRange = 0.1f;

struct Options {
  bool help = false;
  int batch = 1;
  int num_v_heads = 32;
  int num_k_heads = 16;
  int head_k_dim = 128;
  int head_v_dim = 128;
  int seq_len = 1;   ///< tokens per sequence; decode is fixed at 1
  int iterations = 20;
  int warmup = 2;
  int verify = 1;
  int seed = 2026;

  /// True when the command line names a shape; otherwise the driver runs its case list.
  bool shape_given = false;

  /* Reads the shared flags from the driver's one CommandLine; the driver reads its own
   * flags from the same one. A flag nobody read makes the CommandLine throw when it goes
   * out of scope, so a misspelled flag fails the run. */
  void parse(cutlass::CommandLine const& cmd) {
    help = cmd.check_cmd_line_flag("help");
    for (char const* flag : {"batch", "num_v_heads", "num_k_heads", "head_k_dim", "head_v_dim",
                             "seq_len"}) {
      shape_given = shape_given || cmd.check_cmd_line_flag(flag);
    }
    cmd.get_cmd_line_argument("batch", batch, batch);
    cmd.get_cmd_line_argument("num_v_heads", num_v_heads, num_v_heads);
    cmd.get_cmd_line_argument("num_k_heads", num_k_heads, num_k_heads);
    cmd.get_cmd_line_argument("head_k_dim", head_k_dim, head_k_dim);
    cmd.get_cmd_line_argument("head_v_dim", head_v_dim, head_v_dim);
    cmd.get_cmd_line_argument("seq_len", seq_len, seq_len);
    cmd.get_cmd_line_argument("iterations", iterations, iterations);
    cmd.get_cmd_line_argument("warmup", warmup, warmup);
    cmd.get_cmd_line_argument("verify", verify, verify);
    cmd.get_cmd_line_argument("seed", seed, seed);
  }

  std::ostream& print_usage(std::ostream& out, char const* name, bool has_seq_len) const {
    out << name << "\n\n"
        << "  --batch=<int>          sequences\n"
        << "  --num_v_heads=<int>    value heads (a multiple of num_k_heads)\n"
        << "  --num_k_heads=<int>    query/key heads\n"
        << "  --head_k_dim=<int>     query/key head dim\n"
        << "  --head_v_dim=<int>     value head dim\n";
    if (has_seq_len) {
      out << "  --seq_len=<int>        tokens per sequence\n";
    }
    return out << "  --iterations=<int>     timed launches (0 skips timing)\n"
               << "  --warmup=<int>         untimed launches before timing\n"
               << "  --verify=<0|1>         check one launch against the fp32 reference\n"
               << "  --seed=<int>           input seed\n\n"
               << "With no shape flag, the built-in case list runs.\n";
  }
};

/// Device allocation on the default queue, freed on destruction.
template <class T>
struct DeviceBuffer {
  T* ptr = nullptr;
  size_t count = 0;

  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) : count(n) {
    if (n > 0) ptr = sycl::malloc_device<T>(n, compat::get_default_queue());
  }
  DeviceBuffer(DeviceBuffer const&) = delete;
  DeviceBuffer& operator=(DeviceBuffer const&) = delete;
  ~DeviceBuffer() {
    if (ptr != nullptr) sycl::free(ptr, compat::get_default_queue());
  }

  void upload(std::vector<T> const& host) {
    compat::get_default_queue().memcpy(ptr, host.data(), count * sizeof(T)).wait();
  }
  std::vector<T> download() const {
    std::vector<T> host(count);
    compat::get_default_queue().memcpy(host.data(), ptr, count * sizeof(T)).wait();
    return host;
  }
};

template <class T>
std::vector<T> random_vector(size_t n, float lo, float hi, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<T> out(n);
  for (auto& x : out) x = static_cast<T>(dist(rng));
  return out;
}

template <class T>
std::vector<T> random_vector(size_t n, float range, std::mt19937& rng) {
  return random_vector<T>(n, -range, range, rng);
}

inline float softplus(float x) { return x < 20.0f ? std::log1p(std::exp(x)) : x; }

inline float sigmoid(float x) {
  const float e = std::exp(-std::fabs(x));
  return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

/// Host copy of one problem, packed as described in the file comment.
template <class T, class GateT>
struct Problem {
  int batch, seq_len, num_v_heads, num_k_heads, head_k_dim, head_v_dim;
  std::vector<T> q, k, v;         ///< [tokens, heads, dim]
  std::vector<GateT> a, b;        ///< [tokens, num_v_heads], raw gate and raw beta logit
  std::vector<float> A_log;       ///< [num_v_heads]
  std::vector<float> dt_bias;     ///< [num_v_heads]
  std::vector<float> state;       ///< [batch, num_v_heads, head_v_dim, head_k_dim] initial

  size_t tokens() const { return size_t(batch) * seq_len; }
  size_t state_elems() const { return size_t(batch) * num_v_heads * head_v_dim * head_k_dim; }

  Problem(Options const& opt)
      : batch(opt.batch), seq_len(opt.seq_len), num_v_heads(opt.num_v_heads),
        num_k_heads(opt.num_k_heads), head_k_dim(opt.head_k_dim), head_v_dim(opt.head_v_dim) {
    std::mt19937 rng(opt.seed);
    q = random_vector<T>(tokens() * num_k_heads * head_k_dim, kActRange, rng);
    k = random_vector<T>(tokens() * num_k_heads * head_k_dim, kActRange, rng);
    v = random_vector<T>(tokens() * num_v_heads * head_v_dim, kActRange, rng);
    a = random_vector<GateT>(tokens() * num_v_heads, kGateRange, rng);
    b = random_vector<GateT>(tokens() * num_v_heads, kGateRange, rng);
    A_log = random_vector<float>(num_v_heads, kALogMin, kALogMax, rng);
    dt_bias = random_vector<float>(num_v_heads, kGateRange, rng);
    state = random_vector<float>(state_elems(), kStateRange, rng);
  }
};

/* Inputs of the fp32 reference recurrence, all on the host, token-major and packed:
 * token t of sequence i is row seq_start[i] + t. The caller resolves its own layout,
 * gate form and state source into these, so every driver checks against one recurrence. */
struct RecurrenceInput {
  int num_k_heads = 0, num_v_heads = 0, head_k_dim = 0, head_v_dim = 0;
  std::vector<int> seq_start;   ///< [batch + 1] row offsets
  std::vector<float> q, k;      ///< [tokens, num_k_heads, head_k_dim]
  std::vector<float> v;         ///< [tokens, num_v_heads, head_v_dim]
  std::vector<float> alpha;     ///< [tokens, num_v_heads] decay, already exp(g)
  std::vector<float> beta;      ///< [tokens, num_v_heads] already activated
  bool l2norm = true;           ///< L2-normalize q and k per head before use
  float q_scale = 0.0f;         ///< multiplies q after the norm; 0 = 1 / sqrt(head_k_dim)
  /* [batch, num_v_heads, head_v_dim, head_k_dim] initial state per sequence; a sequence
   * whose has_state entry is 0 starts from zeros. Empty has_state = every one has state. */
  std::vector<float> state;
  std::vector<char> has_state;
  bool keep_token_states = false;  ///< also return the state after every token
};

struct RecurrenceOutput {
  std::vector<float> out;           ///< [tokens, num_v_heads, head_v_dim]
  std::vector<float> state;         ///< final state, same layout as the input state
  std::vector<float> token_states;  ///< [tokens, num_v_heads, head_v_dim, head_k_dim] if kept
};

/* The GDN recurrence in fp32, token by token, per (sequence, v-head):
 *   q, k <- L2-normalized (if l2norm); q <- q * q_scale
 *   S <- alpha * S;  S <- S + beta * outer(v - S k, k);  o = S q
 * The chunkwise prefill computes the same function in another order, so its
 * output and final state are compared against this too. */
inline RecurrenceOutput reference_recurrence(RecurrenceInput const& in) {
  const int Dk = in.head_k_dim, Dv = in.head_v_dim, Hv = in.num_v_heads, Hk = in.num_k_heads;
  const int kv_ratio = Hv / Hk;
  const int batch = static_cast<int>(in.seq_start.size()) - 1;
  const size_t tokens = static_cast<size_t>(in.seq_start.back());
  const size_t head_state = size_t(Dv) * Dk;
  const float q_scale = in.q_scale != 0.0f ? in.q_scale : 1.0f / std::sqrt(float(Dk));
  constexpr float kNormEps = 1e-6f;
  RecurrenceOutput res;
  res.out.assign(tokens * Hv * Dv, 0.0f);
  res.state.assign(size_t(batch) * Hv * head_state, 0.0f);
  if (in.keep_token_states) res.token_states.assign(tokens * Hv * head_state, 0.0f);

  auto run_pair = [&](int pair) {
    const int bi = pair / Hv, vh = pair % Hv, kh = vh / kv_ratio;
    float* S = res.state.data() + (size_t(bi) * Hv + vh) * head_state;
    if (in.has_state.empty() || in.has_state[bi]) {
      std::copy_n(in.state.data() + (size_t(bi) * Hv + vh) * head_state, head_state, S);
    }
    std::vector<float> qn(Dk), kn(Dk), pred(Dv);
    for (int row = in.seq_start[bi]; row < in.seq_start[bi + 1]; ++row) {
      const float* q_t = in.q.data() + (size_t(row) * Hk + kh) * Dk;
      const float* k_t = in.k.data() + (size_t(row) * Hk + kh) * Dk;
      const float* v_t = in.v.data() + (size_t(row) * Hv + vh) * Dv;
      float qs = 0.0f, ks = 0.0f;
      for (int d = 0; d < Dk; ++d) {
        qn[d] = q_t[d];
        kn[d] = k_t[d];
        qs += qn[d] * qn[d];
        ks += kn[d] * kn[d];
      }
      const float q_rnorm = in.l2norm ? q_scale / std::sqrt(qs + kNormEps) : q_scale;
      const float k_rnorm = in.l2norm ? 1.0f / std::sqrt(ks + kNormEps) : 1.0f;
      for (int d = 0; d < Dk; ++d) {
        qn[d] *= q_rnorm;
        kn[d] *= k_rnorm;
      }
      const size_t gate = size_t(row) * Hv + vh;
      const float alpha = in.alpha[gate], beta = in.beta[gate];
      for (int dv = 0; dv < Dv; ++dv) {
        float* S_row = S + size_t(dv) * Dk;
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          S_row[d] *= alpha;
          acc += S_row[d] * kn[d];
        }
        pred[dv] = acc;
      }
      float* o_t = res.out.data() + (size_t(row) * Hv + vh) * Dv;
      for (int dv = 0; dv < Dv; ++dv) {
        float* S_row = S + size_t(dv) * Dk;
        const float w = beta * (v_t[dv] - pred[dv]);
        float acc = 0.0f;
        for (int d = 0; d < Dk; ++d) {
          S_row[d] += w * kn[d];
          acc += S_row[d] * qn[d];
        }
        o_t[dv] = acc;
      }
      if (in.keep_token_states) {
        std::copy_n(S, head_state, res.token_states.data() + (size_t(row) * Hv + vh) * head_state);
      }
    }
  };

  // Every (sequence, v-head) pair is independent; spread them over the host threads.
  const int pairs = batch * Hv;
  const int threads = std::max(1, std::min<int>(pairs, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (int w = 0; w < threads; ++w) {
    pool.emplace_back([&, w] {
      for (int pair = w; pair < pairs; pair += threads) run_pair(pair);
    });
  }
  for (auto& th : pool) th.join();
  return res;
}

/// Fused gating: alpha = exp(-exp(A_log) * softplus(a + dt_bias)), per v-head A_log and dt_bias.
inline float fused_alpha(float a, float A_log, float dt_bias) {
  return std::exp(-std::exp(A_log) * softplus(a + dt_bias));
}

/// The reference input of a Problem: equal-length sequences, fused gating, every sequence with state.
template <class T, class GateT>
RecurrenceInput recurrence_input(Problem<T, GateT> const& p) {
  RecurrenceInput in;
  in.num_k_heads = p.num_k_heads;
  in.num_v_heads = p.num_v_heads;
  in.head_k_dim = p.head_k_dim;
  in.head_v_dim = p.head_v_dim;
  in.seq_start.resize(p.batch + 1);
  for (int b = 0; b <= p.batch; ++b) in.seq_start[b] = b * p.seq_len;
  auto to_float = [](auto const& src) { return std::vector<float>(src.begin(), src.end()); };
  in.q = to_float(p.q);
  in.k = to_float(p.k);
  in.v = to_float(p.v);
  in.alpha.resize(p.a.size());
  in.beta.resize(p.b.size());
  for (size_t i = 0; i < p.a.size(); ++i) {
    const int vh = static_cast<int>(i % p.num_v_heads);
    in.alpha[i] = fused_alpha(float(p.a[i]), p.A_log[vh], p.dt_bias[vh]);
    in.beta[i] = sigmoid(float(p.b[i]));
  }
  in.state = p.state;
  return in;
}

/// The recurrence of a Problem; updates `state` in place.
template <class T, class GateT>
void reference(Problem<T, GateT> const& p, std::vector<float>& out, std::vector<float>& state) {
  RecurrenceInput in = recurrence_input(p);
  in.state = state;
  RecurrenceOutput res = reference_recurrence(in);
  out = std::move(res.out);
  state = std::move(res.state);
}

/* True when the relative L2 error of `got` against `ref` is within kRelL2Tolerance;
 * prints it otherwise. An all-zero reference only matches an all-zero result. */
template <class DevT>
bool relative_l2_error_ok(char const* what, std::vector<DevT> const& got, std::vector<float> const& ref) {
  double diff = 0.0, norm = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = double(float(got[i])) - ref[i];
    diff += d * d;
    norm += double(ref[i]) * ref[i];
  }
  const bool ok = norm > 0.0 ? std::sqrt(diff / norm) <= kRelL2Tolerance : diff == 0.0;
  if (!ok) {
    std::cout << "  " << what << ": relative L2 error "
              << (norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff)) << " (bound "
              << kRelL2Tolerance << ")\n";
  }
  return ok;
}

/* Every element within atol + rtol * |ref| (prints the worst one otherwise), and the
 * whole tensor within kRelL2Tolerance. */
template <class DevT>
bool matches(char const* what, std::vector<DevT> const& got, std::vector<float> const& ref) {
  size_t bad = 0, worst = 0;
  float worst_err = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float g = float(got[i]);
    const float err = std::fabs(g - ref[i]);
    if (!(err <= kTolerance + kTolerance * std::fabs(ref[i]))) ++bad;
    if (!(err <= worst_err)) {
      worst_err = err;
      worst = i;
    }
  }
  if (bad != 0) {
    std::cout << "  " << what << ": " << bad << " of " << ref.size()
              << " elements out of tolerance; worst at " << worst << ": got "
              << float(got[worst]) << ", reference " << ref[worst] << "\n";
  }
  return relative_l2_error_ok(what, got, ref) && bad == 0;
}

/* Untimed warmup launches, then one span over `iterations` back-to-back launches,
 * timed on the host between two waits on the queue the kernels run on. Returns the
 * mean in seconds, or 0 when not timed; every launch has finished on return.
 * GPU_Clock is not used: in a CUTLASS_SYCL_PROFILING_ENABLED build it sums the
 * events registered with EventManager, and the vendored launchers register none. */
template <class Launch>
double time_launches(Options const& opt, Launch&& launch) {
  sycl::queue queue = compat::get_default_queue();
  for (int i = 0; i < opt.warmup; ++i) launch();
  queue.wait_and_throw();
  if (opt.iterations <= 0) return 0.0;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < opt.iterations; ++i) launch();
  queue.wait_and_throw();
  const std::chrono::duration<double> span = std::chrono::steady_clock::now() - start;
  return span.count() / opt.iterations;
}

/// The FMHA report line.
inline void print_performance(double seconds, double flops, double bytes) {
  if (seconds <= 0.0) return;
  std::printf("\nPerformance:   %4.3f  GB/s,    %4.3f  TFlop/s,   %6.4f  ms\n\n",
              bytes / seconds * 1e-9, flops / seconds * 1e-12, seconds * 1e3);
}

}  // namespace gdn_example
