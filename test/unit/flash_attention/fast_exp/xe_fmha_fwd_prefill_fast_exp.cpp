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
    \brief Full-FP8 prefill with fast_exp against the host reference, and fast_exp must change the
    output bits. Parameters: 1 head, D=128, 256 query
    and KV rows, causal, paged KV with block size 128 and 4 blocks, per-tensor descales, bf16 output,
    tolerance 0.2. The inputs come from std::mt19937 (seed 42), not torch, so the data differs.
*/

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "cutlass_unit_test.h"

#include "cutlass/util/device_memory.h"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_base.hpp"

namespace xe_fmha_prefill_fast_exp_test {

namespace detail = cutlass::mha::device::detail;
namespace dtype = cutlass::mha::device::detail::dtype;

constexpr int kSeq = 256;
constexpr int kHeadDim = 128;
constexpr int kBlockSize = 128;
constexpr int kNumBlocks = 4;
constexpr int kPoolRows = kNumBlocks * kBlockSize;
constexpr int kPages = kSeq / kBlockSize;
constexpr float kQuantRange = 200.f;
constexpr float kAtol = 0.2f;
constexpr float kRtol = 0.2f;

// Physical block of each logical page; logical page 0 maps to block 1 and page 1 to block 0.
constexpr int kPageTable[kPages] = {1, 0};

int physical_row(int r) {
  return kPageTable[r / kBlockSize] * kBlockSize + r % kBlockSize;
}

template <class Fp8>
struct Quantized {
  std::vector<Fp8> values;
  float descale = 1.f;
};

// Per-tensor quantization with one descale.
template <class Fp8>
Quantized<Fp8> quantize(std::vector<float> const& x) {
  float amax = 0.f;
  for (float v : x) amax = std::max(amax, std::fabs(v));
  Quantized<Fp8> out;
  out.descale = amax / kQuantRange;
  out.values.reserve(x.size());
  for (float v : x) out.values.push_back(Fp8(v / out.descale));
  return out;
}

// Causal attention over the dequantized operands; K/V rows are read through the page table.
template <class Fp8Q, class Fp8K, class Fp8V>
std::vector<float> reference(Quantized<Fp8Q> const& q, Quantized<Fp8K> const& k,
                             Quantized<Fp8V> const& v) {
  std::vector<float> out(kSeq * kHeadDim);
  float const scale = 1.f / std::sqrt(float(kHeadDim));
  for (int i = 0; i < kSeq; ++i) {
    std::vector<float> score(i + 1);
    float max_score = -INFINITY;
    for (int j = 0; j <= i; ++j) {
      float dot = 0.f;
      for (int d = 0; d < kHeadDim; ++d) {
        dot += float(q.values[i * kHeadDim + d]) * float(k.values[physical_row(j) * kHeadDim + d]);
      }
      score[j] = dot * q.descale * k.descale * scale;
      max_score = std::max(max_score, score[j]);
    }
    float sum = 0.f;
    for (float& s : score) {
      s = std::exp(s - max_score);
      sum += s;
    }
    for (int d = 0; d < kHeadDim; ++d) {
      float acc = 0.f;
      for (int j = 0; j <= i; ++j) {
        acc += score[j] * float(v.values[physical_row(j) * kHeadDim + d]);
      }
      out[i * kHeadDim + d] = acc / sum * v.descale;
    }
  }
  return out;
}

void check_reference(std::vector<cutlass::bfloat16_t> const& out, std::vector<float> const& ref) {
  int failures = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    float const got = float(out[i]);
    if (!(std::fabs(got - ref[i]) <= kAtol + kRtol * std::fabs(ref[i]))) ++failures;
  }
  EXPECT_EQ(failures, 0) << "outputs outside the tolerance of the reference";
}

template <class Format>
void run_fast_exp_check() {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "Full-FP8 fast_exp is XE3-only.";
#endif
  using Fp8Q = typename Format::ElementQ;
  using Fp8K = typename Format::ElementK;
  using Fp8V = typename Format::ElementV;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  auto random_values = [&](std::size_t n) {
    std::vector<float> x(n);
    for (float& v : x) v = dist(rng);
    return x;
  };
  auto q = quantize<Fp8Q>(random_values(kSeq * kHeadDim));
  auto k = quantize<Fp8K>(random_values(kPoolRows * kHeadDim));
  auto v = quantize<Fp8V>(random_values(kPoolRows * kHeadDim));
  std::vector<float> const ref = reference(q, k, v);

  cutlass::DeviceAllocation<Fp8Q> d_q(q.values.size());
  cutlass::DeviceAllocation<Fp8K> d_k(k.values.size());
  cutlass::DeviceAllocation<Fp8V> d_v(v.values.size());
  d_q.copy_from_host(q.values.data());
  d_k.copy_from_host(k.values.data());
  d_v.copy_from_host(v.values.data());

  float const descales[3] = {q.descale, k.descale, v.descale};
  cutlass::DeviceAllocation<float> d_descales(3);
  d_descales.copy_from_host(descales);
  cutlass::DeviceAllocation<int> d_page_table(kPages);
  d_page_table.copy_from_host(kPageTable);
  cutlass::DeviceAllocation<cutlass::bfloat16_t> d_o(kSeq * kHeadDim);

  sycl::queue queue = compat::get_default_queue();

  auto run = [&](bool fast_exp, std::vector<cutlass::bfloat16_t>& out) {
    cutlass::mha::device::FmhaFwdArguments args;
    // Empty dtype_kv: K/V take dtype_q; a set dtype_kv selects a mixed-precision format.
    args.dtype_q = Format::name;
    args.batch = 1;
    args.num_heads_q = 1;
    args.num_heads_kv = 1;
    args.seq_len_qo = kSeq;
    args.seq_len_kv = kSeq;
    args.seq_len_kv_cache = 0;
    args.head_size_qk = kHeadDim;
    args.head_size_vo = kHeadDim;
    args.is_causal = true;
    args.softmax_scale = 1.f / std::sqrt(float(kHeadDim));
    args.fast_exp = fast_exp;
    args.q = d_q.get();
    args.k = d_k.get();
    args.v = d_v.get();
    args.o = d_o.get();
    // NHD: one head, so the sequence stride is the head stride.
    args.stride_q = {kHeadDim, kHeadDim, kSeq * kHeadDim};
    args.stride_o = args.stride_q;
    args.stride_k = {kHeadDim, kHeadDim, kPoolRows * kHeadDim};
    args.stride_v = args.stride_k;
    args.descale_q = d_descales.get();
    args.descale_k = d_descales.get() + 1;
    args.descale_v = d_descales.get() + 2;
    args.page_table = d_page_table.get();
    args.max_pages_per_seq = kPages;
    args.page_size = kBlockSize;
    args.kv_pool_rows = kPoolRows;
    args.queue = &queue;

    int const status = detail::fmha_fwd_run_select<false, detail::XeFmhaFwdPrefillBase<kHeadDim>,
                                                   false, true>(dtype::List<Format>{}, args);
    EXPECT_EQ(status, 0) << "fast_exp=" << fast_exp;
    out.resize(kSeq * kHeadDim);
    d_o.copy_to_host(out.data());
    return status;
  };

  std::vector<cutlass::bfloat16_t> native_out, fast_out;
  ASSERT_EQ(run(false, native_out), 0);
  ASSERT_EQ(run(true, fast_out), 0);
  check_reference(native_out, ref);
  check_reference(fast_out, ref);
  EXPECT_NE(std::memcmp(native_out.data(), fast_out.data(),
                        native_out.size() * sizeof(native_out[0])), 0)
      << "fast_exp=true is bit-identical to fast_exp=false; approximation not applied";
}

} // namespace xe_fmha_prefill_fast_exp_test

using namespace xe_fmha_prefill_fast_exp_test;

TEST(XE_FMHA_Fwd_PrefillFastExp, fp8_e4m3) {
  run_fast_exp_check<dtype::Fp8E4M3>();
}

TEST(XE_FMHA_Fwd_PrefillFastExp, fp8_e5m2) {
  run_fast_exp_check<dtype::Fp8E5M2>();
}
