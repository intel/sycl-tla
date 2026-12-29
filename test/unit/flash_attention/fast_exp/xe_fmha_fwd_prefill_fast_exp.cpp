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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "cutlass_unit_test.h"

#include "cutlass/util/device_memory.h"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_base.hpp"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_varlen.hpp"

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
  if constexpr (std::is_same_v<Format, dtype::Fp8E4M3>) {
    for (int col = 0; col < kHeadDim; ++col) {
      float const expected = float(cutlass::bfloat16_t(float(v.values[physical_row(0) * kHeadDim + col]) * v.descale));
      EXPECT_EQ(float(fast_out[col]), expected) << "single visible key, column=" << col;
    }
  }
  EXPECT_NE(std::memcmp(native_out.data(), fast_out.data(),
                        native_out.size() * sizeof(native_out[0])), 0)
      << "fast_exp=true is bit-identical to fast_exp=false; approximation not applied";
}

#if INTEL_TARGET_XE35
void check_bf16_visible_prefix(int queries, int keys, bool causal, int used = 0) {
  using Element = cutlass::bfloat16_t;
  using cutlass::mha::DeviceBuffer;
  auto queue = compat::get_default_queue();
  constexpr int heads = 32;
  constexpr int kv_heads = 4;
  bool const paged = causal || used != 0;
  int const pages = (keys + kBlockSize - 1) / kBlockSize;
  int const rows = paged ? pages * kBlockSize : keys;
  int const length = used ? used : keys;
  std::vector<Element> host_value(rows * kv_heads * kHeadDim, Element(32.f));
  for (int row = 0; row < length; ++row) {
    for (int head = 0; head < kv_heads; ++head) {
      float const value = row == length - 1 ? 1024.f : float(head + 1);
      std::fill_n(host_value.begin() + (row * kv_heads + head) * kHeadDim, kHeadDim, Element(value));
    }
  }
  DeviceBuffer<Element> zeros, values, output;
  output.reset(queue, queries * heads * kHeadDim);
  zeros.reset(queue, std::max(output.size(), host_value.size()));
  zeros.zero();
  values.reset(queue, host_value.size());
  values.copy_from_host(host_value.data(), host_value.size());
  cutlass::mha::device::FmhaFwdArguments args;
  args.queue = &queue;
  args.dtype_q = dtype::Bf16::name;
  args.batch = 1;
  args.num_heads_q = heads;
  args.num_heads_kv = kv_heads;
  args.seq_len_qo = queries;
  args.seq_len_kv = keys;
  args.seq_len_kv_cache = 0;
  args.head_size_qk = args.head_size_vo = kHeadDim;
  args.is_causal = causal;
  args.softmax_scale = 1.f / std::sqrt(float(kHeadDim));
  args.q = args.k = zeros.get();
  args.v = values.get();
  args.o = output.get();
  args.stride_q = args.stride_o = {heads * kHeadDim, kHeadDim, queries * heads * kHeadDim};
  args.stride_k = args.stride_v = {kv_heads * kHeadDim, kHeadDim, rows * kv_heads * kHeadDim};
  DeviceBuffer<int> table, lengths;
  if (paged) {
    std::vector<int> indices(pages);
    for (int page = 0; page < pages; ++page) indices[page] = page;
    table.reset(queue, pages);
    table.copy_from_host(indices.data(), pages);
    args.page_table = table.get();
    args.max_pages_per_seq = pages;
    args.page_size = kBlockSize;
    args.kv_pool_rows = rows;
  }
  queue.memset(args.o, 0xff, output.size() * sizeof(Element)).wait_and_throw();
  if (used) {
    int const sizes[] = {0, queries, 0, keys, used};
    lengths.reset(queue, 5);
    lengths.copy_from_host(sizes, 5);
    args.cu_seqlens_q = lengths.get();
    args.cu_seqlens_kv = lengths.get() + 2;
    args.seqused_kv = lengths.get() + 4;
    ASSERT_EQ((detail::fmha_fwd_run_select<true, detail::XeFmhaFwdPrefillVarlen<kHeadDim>, false, true>(
                  dtype::List<dtype::Bf16>{}, args)), 0);
  } else {
    ASSERT_EQ((detail::fmha_fwd_run_select<false, detail::XeFmhaFwdPrefillBase<kHeadDim>, false, true>(
                  dtype::List<dtype::Bf16>{}, args)), 0);
  }
  std::vector<Element> actual(output.size());
  queue.memcpy(actual.data(), output.get(), output.size() * sizeof(Element)).wait_and_throw();
  for (int row = 0; row < queries; ++row) {
    int const visible = causal ? length - queries + row + 1 : length;
    for (int head = 0; head < heads; ++head) {
      float const base = float(head / (heads / kv_heads) + 1);
      float const expected = visible == length ? base + (1024.f - base) / length : base;
      for (int col = 0; col < kHeadDim; ++col) {
        float const result = float(actual[(row * heads + head) * kHeadDim + col]);
        if (!(std::abs(result - expected) <= 0.02f)) {
          FAIL() << "row=" << row << " head=" << head << " col=" << col << " got=" << result
                 << " expected=" << expected;
        }
      }
    }
  }
}

template <class Format>
void check_mono_extreme_negative_logits() {
  constexpr int queries = 4096;
  constexpr int heads = 16;
  constexpr bool bf16 = dtype::is_bf16<Format>;
  using Input = typename Format::ElementQ;
  float const magnitude = bf16 ? 0x1p50f : 1.f;
  constexpr float expected = 1.f;
  std::vector<Input> query(queries * heads * kHeadDim, Input(-magnitude));
  std::vector<Input> key(queries * kHeadDim, Input(magnitude));
  std::vector<Input> value(key.size(), Input(expected));
  cutlass::DeviceAllocation<Input> device_query(query.size()), device_key(key.size()), device_value(value.size());
  cutlass::DeviceAllocation<cutlass::bfloat16_t> device_output(query.size());
  device_query.copy_from_host(query.data());
  device_key.copy_from_host(key.data());
  device_value.copy_from_host(value.data());
  auto queue = compat::get_default_queue();
  cutlass::mha::device::FmhaFwdArguments args;
  args.queue = &queue;
  args.dtype_q = Format::name;
  args.batch = args.num_heads_kv = 1;
  args.num_heads_q = heads;
  args.seq_len_qo = args.seq_len_kv = queries;
  args.seq_len_kv_cache = 0;
  args.head_size_qk = args.head_size_vo = kHeadDim;
  args.is_causal = true;
  args.softmax_scale = 1.f / std::sqrt(float(kHeadDim));
  args.q = device_query.get();
  args.k = device_key.get();
  args.v = device_value.get();
  args.o = device_output.get();
  args.stride_q = args.stride_o = {heads * kHeadDim, kHeadDim, queries * heads * kHeadDim};
  args.stride_k = args.stride_v = {kHeadDim, kHeadDim, queries * kHeadDim};
  cutlass::DeviceAllocation<float> descales(3);
  if constexpr (!bf16) {
    float const scales[] = {0x1p50f, 0x1p50f, 1.f};
    descales.copy_from_host(scales);
    args.descale_q = descales.get();
    args.descale_k = descales.get() + 1;
    args.descale_v = descales.get() + 2;
  }
  std::vector<cutlass::bfloat16_t> output(heads * kHeadDim);
  for (bool fast : {false, true}) {
    if (bf16 && fast) continue;
    args.fast_exp = fast;
    queue.memset(args.o, 0xff, output.size() * sizeof(output[0])).wait_and_throw();
    ASSERT_EQ((detail::fmha_fwd_run_select<false, detail::XeFmhaFwdPrefillBase<kHeadDim>, false, true>(
                  dtype::List<Format>{}, args)), 0);
    device_output.copy_to_host(output.data(), output.size());
    for (size_t index = 0; index < output.size(); ++index) {
      float const actual = float(output[index]);
      if (!(std::abs(actual / expected - 1.f) <= 0.01f)) {
        FAIL() << "index=" << index << " fast_exp=" << fast << " got=" << actual << " expected=" << expected;
      }
    }
  }
}

template <class Format>
void check_peak_weights(int queries, int keys, int heads, int dot, bool causal, bool fast_exp,
                        int subsequent_tile_dot = 0, int peak_keys = 1) {
  constexpr int kKeysPerTile = 64;
  constexpr int kRowsPerHalf = 16;
  using Input = typename Format::ElementQ;
  auto queue = compat::get_default_queue();
  auto active_query = [](int row, int head) {
    return head == 0 || row % kRowsPerHalf == (row / kRowsPerHalf) % kRowsPerHalf;
  };
  std::vector<Input> query(queries * heads * kHeadDim);
  for (int row = 0; row < queries; ++row) {
    for (int head = 0; head < heads; ++head) {
      std::fill_n(query.begin() + (row * heads + head) * kHeadDim, kHeadDim, Input(float(active_query(row, head))));
    }
  }
  std::vector<Input> key(keys * kHeadDim), value(keys * kHeadDim);
  std::vector<cutlass::bfloat16_t> output(query.size());
  cutlass::DeviceAllocation<Input> device_query(query.size()), device_key(key.size()), device_value(value.size());
  cutlass::DeviceAllocation<cutlass::bfloat16_t> device_output(output.size());
  cutlass::DeviceAllocation<float> descales(3);
  float const units[] = {1.f, 1.f, 1.f};
  descales.copy_from_host(units);
  device_query.copy_from_host(query.data());

  cutlass::mha::device::FmhaFwdArguments args;
  args.queue = &queue;
  args.dtype_q = Format::name;
  args.batch = args.num_heads_kv = 1;
  args.num_heads_q = heads;
  args.seq_len_qo = args.seq_len_kv = queries;
  args.seq_len_kv_cache = keys - queries;
  args.head_size_qk = args.head_size_vo = kHeadDim;
  args.is_causal = causal;
  args.fast_exp = fast_exp;
  args.softmax_scale = 1.f / std::sqrt(float(kHeadDim));
  args.q = device_query.get();
  args.k = device_key.get();
  args.v = device_value.get();
  args.o = device_output.get();
  args.stride_q = args.stride_o = {heads * kHeadDim, kHeadDim, queries * heads * kHeadDim};
  args.stride_k = args.stride_v = {kHeadDim, kHeadDim, keys * kHeadDim};
  args.descale_q = descales.get();
  args.descale_k = descales.get() + 1;
  args.descale_v = descales.get() + 2;

  for (int peak : {0, keys - peak_keys}) {
    if (peak != 0 && (causal || subsequent_tile_dot)) continue;
    SCOPED_TRACE(::testing::Message() << "peak=" << peak << " dot=" << dot << " fast_exp=" << fast_exp
                                      << " subsequent_tile_dot=" << subsequent_tile_dot << " peak_keys=" << peak_keys);
    std::fill(key.begin(), key.end(), Input(0.f));
    for (int row = 0; row < keys; ++row) {
      bool const in_peak = row >= peak && row < peak + peak_keys;
      int const score = in_peak ? dot : row % kKeysPerTile == 0 ? subsequent_tile_dot : 0;
      std::fill_n(key.begin() + row * kHeadDim, score / 2, Input(2.f));
      std::fill_n(value.begin() + row * kHeadDim, kHeadDim, Input(float(score != 0)));
      value[row * kHeadDim] = Input(float(score == 0));
      value[row * kHeadDim + 1] = Input(1.f);
    }
    device_key.copy_from_host(key.data());
    device_value.copy_from_host(value.data());
    int const status = detail::fmha_fwd_run_select<false, detail::XeFmhaFwdPrefillBase<kHeadDim>,
                                                   false, true>(dtype::List<Format>{}, args);
    ASSERT_EQ(status, 0);
    device_output.copy_to_host(output.data());
    double const first = std::exp(double(dot) * args.softmax_scale);
    double const subsequent = std::exp(double(subsequent_tile_dot) * args.softmax_scale);
    for (int row = 0; row < queries; ++row) {
      int const visible = causal ? keys - queries + row + 1 : keys;
      int const repeated = subsequent_tile_dot ? (visible - 1) / kKeysPerTile : 0;
      int const background = visible - peak_keys - repeated;
      double const peaks = peak_keys * first + repeated * subsequent;
      for (int head = 0; head < heads; ++head) {
        double const peak_weight = active_query(row, head) ? peaks / (peaks + background)
                                                          : double(peak_keys + repeated) / visible;
        for (int col = 0; col < kHeadDim; ++col) {
          double const expected = col == 0 ? 1. - peak_weight : col == 1 ? 1. : peak_weight;
          float const actual = float(output[(row * heads + head) * kHeadDim + col]);
          if (!(std::abs(actual - expected) <= 0.01)) {
            FAIL() << "row=" << row << " head=" << head << " col=" << col << " got=" << actual
                   << " expected=" << expected;
          }
        }
      }
    }
  }
}
#endif

} // namespace xe_fmha_prefill_fast_exp_test

using namespace xe_fmha_prefill_fast_exp_test;

TEST(XE_FMHA_Fwd_PrefillFastExp, fp8_e4m3) {
  run_fast_exp_check<dtype::Fp8E4M3>();
}

TEST(XE_FMHA_Fwd_PrefillFastExp, fp8_e5m2) {
  run_fast_exp_check<dtype::Fp8E5M2>();
}

#if INTEL_TARGET_XE35
TEST(XE_FMHA_Fwd_PrefillFastExp, bf16_dense_and_paged_tails) {
  check_bf16_visible_prefix(1025, 1027, false);
  check_bf16_visible_prefix(2049, 2049, true);
}

TEST(XE_FMHA_Fwd_PrefillFastExp, bf16_varlen_used_kv_prefix) {
  check_bf16_visible_prefix(2560, 2560, false, 256);
}

TEST(XE_FMHA_Fwd_PrefillFastExp, mono_extreme_negative_logits) {
  check_mono_extreme_negative_logits<dtype::Fp8E4M3>();
  check_mono_extreme_negative_logits<dtype::Bf16>();
}

TEST(XE_FMHA_Fwd_PrefillFastExp, q16_small_probabilities) {
  check_peak_weights<dtype::Fp8E4M3>(512, 4096, 1, 80, true, false);
  check_peak_weights<dtype::Fp8E4M3>(512, 65536, 1, 144, true, false);
  check_peak_weights<dtype::Fp8E5M2>(512, 4096, 1, 80, true, false);
}

TEST(XE_FMHA_Fwd_PrefillFastExp, mono_key_permutation) {
  for (bool fast_exp : {false, true}) {
    check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 96, false, fast_exp);
  }
}

TEST(XE_FMHA_Fwd_PrefillFastExp, mono_masked_first_tile) {
  check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 10, true, true);
}

TEST(XE_FMHA_Fwd_PrefillFastExp, repeated_tile_peaks) {
  check_peak_weights<dtype::Fp8E4M3>(512, 65536, 1, 126, true, false, 80);
  check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 126, false, false, 80);
  check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 102, false, true, 56);
  check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 134, false, true, 88);
}

TEST(XE_FMHA_Fwd_PrefillFastExp, dense_peak_tile) {
  for (bool fast_exp : {false, true}) {
    check_peak_weights<dtype::Fp8E4M3>(32768, 32768, 2, 96, false, fast_exp, 0, 64);
  }
}
#endif
