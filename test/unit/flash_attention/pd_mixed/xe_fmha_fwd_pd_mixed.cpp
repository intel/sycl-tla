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
    \brief Unit tests for single-kernel Prefill + Decode (PD-mixed) FMHA forward on CRI (Xe3p):
           host-reference accuracy across Mono and CuTe prefill backends, FP8 d=128 and BF16
           d=128/d=256, GQA=8 and GQA=16 decode, HND and NHD layouts, multi-batch per-batch paged
           KV, batch==1 varlen prefill (actual_seq < max_seq), static and work-stealing schedules,
           per-tensor descales, repeated launches with pointer rebinding, and argument validation.
*/

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "cutlass_unit_test.h"

#include "cutlass/bfloat16.h"
#include "cutlass/float8.h"
#include "cutlass/util/device_memory.h"
#include "flash_attention_v2/device/pd_mixed/mha_fwd_pd_mixed.hpp"

namespace xe_fmha_pd_mixed_test {

using cutlass::mha::device::FmhaFwdArguments;
using cutlass::mha::device::FmhaFwdPdMixedArguments;
using cutlass::mha::device::FmhaPdMixedPrefillMode;
using cutlass::mha::device::FmhaPdMixedSchedule;
namespace detail = cutlass::mha::device::detail;

template <class ElementQKV>
struct HostTensor {
  std::vector<ElementQKV> data;
  float descale = 1.0f;
};

template <class ElementQKV>
HostTensor<ElementQKV> make_host_tensor(std::mt19937& rng, size_t n, float quant_range = 120.0f) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  HostTensor<ElementQKV> out;
  out.data.reserve(n);
  if constexpr (std::is_same_v<ElementQKV, cutlass::float_e4m3_t>) {
    std::vector<float> raw(n);
    float amax = 0.0f;
    for (float& v : raw) {
      v = dist(rng);
      amax = std::max(amax, std::fabs(v));
    }
    out.descale = (amax > 0.0f) ? (amax / quant_range) : 1.0f;
    for (float v : raw) {
      out.data.push_back(ElementQKV(v / out.descale));
    }
  } else {
    out.descale = 1.0f;
    for (size_t i = 0; i < n; ++i) {
      out.data.push_back(ElementQKV(dist(rng)));
    }
  }
  return out;
}

// Unified host reference for HND ([B, H, S, D]) and NHD ([B, S, H, D]) attention
// with optional paging and per-tensor descales.
template <class ElementQKV, int HeadDim, bool IsNhd>
std::vector<float> host_paged_attention(
    int batch, int hq, int hkv, int sq, int skv_new, int skv_cache,
    int page_size, int max_pages, bool is_causal,
    HostTensor<ElementQKV> const& q,
    HostTensor<ElementQKV> const& k,
    HostTensor<ElementQKV> const& v,
    std::vector<int> const& page_table,
    int kv_rows_override = 0) {
  int const gqa = hq / hkv;
  int const kv_total = skv_cache + skv_new;
  int const kv_rows = (kv_rows_override > 0) ? kv_rows_override : (max_pages * page_size);
  float const scale = (1.0f / std::sqrt(float(HeadDim))) * q.descale * k.descale;
  std::vector<float> out(size_t(batch) * hq * sq * HeadDim, 0.0f);

  auto q_offset = [&](int b, int h, int qi) -> size_t {
    if constexpr (IsNhd) {
      return ((size_t(b) * sq + qi) * hq + h) * HeadDim;
    } else {
      return ((size_t(b) * hq + h) * sq + qi) * HeadDim;
    }
  };
  auto kv_offset = [&](int b, int hk, int pr) -> size_t {
    if constexpr (IsNhd) {
      return ((size_t(b) * kv_rows + pr) * hkv + hk) * HeadDim;
    } else {
      return ((size_t(b) * hkv + hk) * kv_rows + pr) * HeadDim;
    }
  };
  auto phys_row = [&](int b, int logical_row) {
    if (page_table.empty()) return logical_row;
    int const lp = logical_row / page_size;
    int const off = logical_row % page_size;
    return page_table[b * max_pages + lp] * page_size + off;
  };

  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < hq; ++h) {
      int const hk = h / gqa;
      for (int qi = 0; qi < sq; ++qi) {
        int const k_limit = is_causal
            ? std::min(kv_total, kv_total - sq + qi + 1)
            : kv_total;
        size_t const q_off = q_offset(b, h, qi);
        if (k_limit <= 0) {
          continue;
        }
        std::vector<float> scores(k_limit);
        float max_s = -INFINITY;
        for (int ki = 0; ki < k_limit; ++ki) {
          int const pr = phys_row(b, ki);
          size_t const k_off = kv_offset(b, hk, pr);
          float dot = 0.0f;
          for (int d = 0; d < HeadDim; ++d) {
            dot += float(q.data[q_off + d]) * float(k.data[k_off + d]);
          }
          scores[ki] = dot * scale;
          max_s = std::max(max_s, scores[ki]);
        }
        float sum = 0.0f;
        for (float& s : scores) {
          s = std::exp(s - max_s);
          sum += s;
        }
        float const inv_sum = v.descale / sum;
        for (int d = 0; d < HeadDim; ++d) {
          float acc = 0.0f;
          for (int ki = 0; ki < k_limit; ++ki) {
            int const pr = phys_row(b, ki);
            size_t const v_off = kv_offset(b, hk, pr);
            acc += scores[ki] * float(v.data[v_off + d]);
          }
          out[q_off + d] = acc * inv_sum;
        }
      }
    }
  }
  return out;
}

void check_against_ref(
    std::vector<cutlass::bfloat16_t> const& got,
    std::vector<float> const& ref,
    float atol, float rtol,
    char const* label) {
  ASSERT_EQ(got.size(), ref.size()) << label;
  int bad = 0;
  float worst = 0.0f;
  for (size_t i = 0; i < ref.size(); ++i) {
    float const g = float(got[i]);
    float const r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      ++bad;
      continue;
    }
    float const diff = std::fabs(g - r);
    worst = std::max(worst, diff);
    if (!(diff <= atol + rtol * std::fabs(r))) {
      ++bad;
    }
  }
  EXPECT_EQ(bad, 0) << label << " max_abs_diff=" << worst << " failures=" << bad;
}

#if INTEL_TARGET_XE35

template <class ElementQKV, int HeadDim, bool IsNhd>
void run_pd_mixed_suite(
    int p_batch, int hq, int hkv, int p_seq, int d_batch, int d_kv_cache, int page_size,
  bool p_causal, bool fast_exp, bool use_page_table, bool full_schedule_sweep, bool check_split_kv = false) {
  constexpr bool kIsFp8 = std::is_same_v<ElementQKV, cutlass::float_e4m3_t>;
  char const* kDtypeStr = kIsFp8 ? "fp8_e4m3" : "bf16";
  std::mt19937 rng(2026 + HeadDim + p_batch * 5 + hq * 17 + hkv * 31 + p_seq + d_batch
                   + int(p_causal) * 3 + int(fast_exp) * 7 + int(IsNhd) * 11);
  sycl::queue q{sycl::property::queue::in_order{}};

  auto poison_v_tail = [&](auto& values, std::vector<int> const& table, int batch_idx, int pages, int length) {
    int const padding = pages * page_size - length;
    if (!check_split_kv || !IsNhd || padding == 0) return;
    int const last_page = table[(batch_idx + 1) * pages - 1];
    size_t const row = (size_t(batch_idx) * pages + last_page + 1) * page_size - padding;
    std::fill_n(values.begin() + row * hkv * HeadDim, size_t(padding) * hkv * HeadDim,
                ElementQKV(std::numeric_limits<float>::quiet_NaN()));
  };

  // Prefill host tensors
  int const p_pages = (p_seq + page_size - 1) / page_size;
  int const p_kv_rows = use_page_table ? (p_pages * page_size) : p_seq;
  constexpr float kTinyValue = 0x1p-110f;
  bool const check_tiny_pv = check_split_kv && IsNhd && p_causal && use_page_table &&
                             hq / hkv >= 3 && p_seq >= 512 && p_seq % 64 == 0;
  size_t const tiny_row = (size_t(p_seq - 1) * hq + 2) * HeadDim;
  auto pq = make_host_tensor<ElementQKV>(rng, size_t(p_batch) * hq * p_seq * HeadDim);
  auto pk = make_host_tensor<ElementQKV>(rng, size_t(p_batch) * hkv * p_kv_rows * HeadDim);
  auto pv = make_host_tensor<ElementQKV>(rng, size_t(p_batch) * hkv * p_kv_rows * HeadDim);
  std::vector<int> p_pt;
  if (use_page_table) {
    p_pt.resize(p_batch * p_pages);
    for (int b = 0; b < p_batch; ++b) {
      for (int p = 0; p < p_pages; ++p) p_pt[b * p_pages + p] = p;
      std::shuffle(p_pt.begin() + b * p_pages, p_pt.begin() + (b + 1) * p_pages, rng);
      poison_v_tail(pv.data, p_pt, b, p_pages, p_seq);
      // Inject extreme positive/negative causal scores to exercise Loop 1 overflow and underflow
      // fallback restarts into exact Loop 2 in the BF16 d=256 split-KV Mono prefill path.
      if (check_split_kv && IsNhd && p_causal && hq >= 2 * hkv && p_seq >= 64 && p_seq % 32 == 0) {
        for (int row : {p_seq - 2, p_seq - 1}) {
          auto query = pq.data.begin() + (size_t(b) * p_seq + row) * hq * HeadDim;
          std::fill_n(query, HeadDim, ElementQKV(0.0f));
          *query = ElementQKV(std::sqrt(float(HeadDim)));
        }
        size_t const page = size_t(b) * p_pages + p_pt[(b + 1) * p_pages - 1];
        size_t const last_key = (page * page_size + (p_seq - 1) % page_size) * hkv * HeadDim;
        pk.data[last_key] = ElementQKV(192.0f);
        pv.data[last_key] = ElementQKV(1.0f);
        auto negative_query = pq.data.begin() + ((size_t(b) * p_seq + p_seq - 1) * hq + 1) * HeadDim;
        std::fill_n(negative_query, HeadDim, ElementQKV(0.0f));
        negative_query[1] = ElementQKV(-192.0f * std::sqrt(float(HeadDim)));
        if (check_tiny_pv && b == 0) {
          std::fill_n(pq.data.begin() + tiny_row, HeadDim, ElementQKV(0.0f));
          pq.data[tiny_row + 1] = ElementQKV(-16.0f * std::sqrt(float(HeadDim)));
        }
        for (int row = 0; row < p_seq; ++row) {
          size_t const physical = size_t(b) * p_pages + p_pt[b * p_pages + row / page_size];
          size_t const offset = (physical * page_size + row % page_size) * hkv * HeadDim;
          pk.data[offset + 1] = ElementQKV(1.0f);
          pv.data[offset + 1] = ElementQKV(1.0f);
          if (check_tiny_pv && b == 0) pv.data[offset + 2] = ElementQKV(kTinyValue);
        }
      }
    }
  }
  auto p_ref = host_paged_attention<ElementQKV, HeadDim, IsNhd>(
      p_batch, hq, hkv, p_seq, p_seq, 0, page_size, p_pages, p_causal, pq, pk, pv, p_pt, p_kv_rows);

  // Decode host tensors
  int const d_kv_total = d_kv_cache + 1;
  int const d_pages = (d_kv_total + page_size - 1) / page_size;
  int const d_kv_rows = d_pages * page_size;
  auto dq = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hq * 1 * HeadDim);
  auto dk = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hkv * d_kv_rows * HeadDim);
  auto dv = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hkv * d_kv_rows * HeadDim);
  std::vector<int> d_pt(d_batch * d_pages);
  for (int b = 0; b < d_batch; ++b) {
    for (int p = 0; p < d_pages; ++p) d_pt[b * d_pages + p] = p;
    std::shuffle(d_pt.begin() + b * d_pages, d_pt.begin() + (b + 1) * d_pages, rng);
    poison_v_tail(dv.data, d_pt, b, d_pages, d_kv_total);
    if (check_split_kv && IsNhd) {
      size_t const last_page = size_t(b) * d_pages + d_pt[(b + 1) * d_pages - 1];
      size_t const last_token = (last_page * page_size + d_kv_cache % page_size) * hkv * HeadDim;
      auto first_query = dq.data.begin() + size_t(b) * hq * HeadDim;
      std::fill_n(first_query, HeadDim, ElementQKV(0.0f));
      *first_query = ElementQKV(std::sqrt(float(HeadDim)));
      dk.data[last_token] = ElementQKV(std::log(float(d_kv_cache)));
      dv.data[last_token] = ElementQKV(1.0f);
    }
  }
  auto d_ref = host_paged_attention<ElementQKV, HeadDim, IsNhd>(
      d_batch, hq, hkv, 1, 1, d_kv_cache, page_size, d_pages, true, dq, dk, dv, d_pt);

  auto alloc_copy = [&](auto const& vec) {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    T* ptr = sycl::aligned_alloc_device<T>(64, vec.size() + 256, q);
    q.memcpy(ptr, vec.data(), vec.size() * sizeof(T));
    return ptr;
  };
  auto* d_pq = alloc_copy(pq.data);
  auto* d_pk = alloc_copy(pk.data);
  auto* d_pv = alloc_copy(pv.data);
  auto* d_po = sycl::aligned_alloc_device<cutlass::bfloat16_t>(64, p_ref.size() + 256, q);
  int* d_ppt = use_page_table ? alloc_copy(p_pt) : nullptr;
  float* d_pdesc = nullptr;
  if constexpr (kIsFp8) {
    float const p_desc_h[3] = {pq.descale, pk.descale, pv.descale};
    d_pdesc = sycl::malloc_device<float>(3, q);
    q.memcpy(d_pdesc, p_desc_h, sizeof(p_desc_h)).wait_and_throw();
  }

  auto* d_dq = alloc_copy(dq.data);
  auto* d_dk = alloc_copy(dk.data);
  auto* d_dv = alloc_copy(dv.data);
  auto* d_do = sycl::aligned_alloc_device<cutlass::bfloat16_t>(64, d_ref.size() + 256, q);
  int* d_dpt = alloc_copy(d_pt);
  float* d_ddesc = nullptr;
  if constexpr (kIsFp8) {
    float const d_desc_h[3] = {dq.descale, dk.descale, dv.descale};
    d_ddesc = sycl::malloc_device<float>(3, q);
    q.memcpy(d_ddesc, d_desc_h, sizeof(d_desc_h)).wait_and_throw();
  }
  q.wait();

  auto set_strides = [](FmhaFwdArguments& a, int nhq, int nhkv, int sq, int kv_rows) {
    if constexpr (IsNhd) {
      a.stride_q = {nhq * HeadDim, HeadDim, sq * nhq * HeadDim};
      a.stride_k = {nhkv * HeadDim, HeadDim, kv_rows * nhkv * HeadDim};
      a.stride_v = {nhkv * HeadDim, HeadDim, kv_rows * nhkv * HeadDim};
      a.stride_o = {nhq * HeadDim, HeadDim, sq * nhq * HeadDim};
    } else {
      a.stride_q = {HeadDim, HeadDim * sq, HeadDim * sq * nhq};
      a.stride_k = {HeadDim, HeadDim * kv_rows, HeadDim * kv_rows * nhkv};
      a.stride_v = {HeadDim, HeadDim * kv_rows, HeadDim * kv_rows * nhkv};
      a.stride_o = {HeadDim, HeadDim * sq, HeadDim * sq * nhq};
    }
  };

  FmhaFwdArguments pa;
  pa.dtype_q = kDtypeStr; pa.dtype_kv = kDtypeStr;
  pa.batch = p_batch; pa.num_heads_q = hq; pa.num_heads_kv = hkv;
  pa.seq_len_qo = p_seq; pa.seq_len_kv = p_seq; pa.seq_len_kv_cache = 0;
  pa.head_size_qk = HeadDim; pa.head_size_vo = HeadDim;
  pa.is_causal = p_causal;
  pa.softmax_scale = 1.0f / std::sqrt(float(HeadDim));
  pa.fast_exp = fast_exp;
  pa.q = d_pq; pa.k = d_pk; pa.v = d_pv; pa.o = d_po;
  set_strides(pa, hq, hkv, p_seq, p_kv_rows);
  if constexpr (kIsFp8) {
    pa.descale_q = d_pdesc; pa.descale_k = d_pdesc + 1; pa.descale_v = d_pdesc + 2;
  }
  pa.page_size = use_page_table ? page_size : 0;
  pa.page_table = d_ppt;
  pa.max_pages_per_seq = use_page_table ? p_pages : 0;
  pa.queue = &q;

  FmhaFwdArguments da;
  da.dtype_q = kDtypeStr; da.dtype_kv = kDtypeStr;
  da.batch = d_batch; da.num_heads_q = hq; da.num_heads_kv = hkv;
  da.seq_len_qo = 1; da.seq_len_kv = 1; da.seq_len_kv_cache = d_kv_cache;
  da.head_size_qk = HeadDim; da.head_size_vo = HeadDim;
  da.is_causal = true;
  da.softmax_scale = 1.0f / std::sqrt(float(HeadDim));
  da.q = d_dq; da.k = d_dk; da.v = d_dv; da.o = d_do;
  set_strides(da, hq, hkv, 1, d_kv_rows);
  if constexpr (kIsFp8) {
    da.descale_q = d_ddesc; da.descale_k = d_ddesc + 1; da.descale_v = d_ddesc + 2;
  }
  da.page_size = page_size;
  da.page_table = d_dpt;
  da.max_pages_per_seq = d_pages;
  da.queue = &q;

  float const p_tol = kIsFp8 ? (fast_exp ? 0.25f : 0.15f) : 0.03f;
  float const d_tol = kIsFp8 ? 0.15f : 0.03f;

  std::vector<FmhaPdMixedSchedule> scheds;
  if (full_schedule_sweep) {
    scheds = {
        FmhaPdMixedSchedule::kStaticBalanced,
        FmhaPdMixedSchedule::kStaticPrefillHeavy,
        FmhaPdMixedSchedule::kStealDecodeToPrefill,
        FmhaPdMixedSchedule::kStealBidirectional};
  } else {
    scheds = {
        FmhaPdMixedSchedule::kStaticPrefillHeavy,
        FmhaPdMixedSchedule::kStealBidirectional};
  }

  std::vector<cutlass::bfloat16_t> hp(p_ref.size()), hd(d_ref.size());
  cutlass::mha::DeviceBuffer<cutlass::bfloat16_t> rebound;
  rebound.reset(q, hp.size() + hd.size());
  auto poison_outputs = [&](FmhaFwdPdMixedArguments const& args) {
    q.memset(args.prefill.o, 0xff, hp.size() * sizeof(hp[0]));
    q.memset(args.decode.o, 0xff, hd.size() * sizeof(hd[0]));
  };
  auto check_outputs = [&](FmhaFwdPdMixedArguments const& args) {
    q.memcpy(hp.data(), args.prefill.o, hp.size() * sizeof(hp[0]));
    q.memcpy(hd.data(), args.decode.o, hd.size() * sizeof(hd[0]));
    q.wait_and_throw();
    check_against_ref(hp, p_ref, p_tol, p_tol, "prefill");
    check_against_ref(hd, d_ref, d_tol, d_tol, "decode");
    if (check_tiny_pv) {
      EXPECT_NEAR(float(hp[tiny_row + 2]) / kTinyValue, 1.0f, p_tol);
    }
  };
  std::vector<FmhaPdMixedPrefillMode> modes{FmhaPdMixedPrefillMode::kMono, FmhaPdMixedPrefillMode::kCute};
  bool candidate = false;
  bool fits = false;
  if (check_split_kv) {
    modes.push_back(FmhaPdMixedPrefillMode::kAutomatic);
    scheds.push_back(FmhaPdMixedSchedule::kAutomatic);
    scheds.push_back(FmhaPdMixedSchedule::kStaticSplitKV);
    using Split = cutlass::mha::kernel::detail::PdMixedDecodeBf16D256SplitTypes;
    using Kernel = cutlass::mha::kernel::XeFmhaFwdPdMixedMonoKernel<detail::Xe35MonoBf16D256Tag, Split, false>;
    int const cores = cutlass::mha::query_sm_count(q);
    int const min_prefill_wgs = p_batch * hq * cute::ceil_div(p_seq, Kernel::kBlkQ);
    int const min_decode_wgs = Split::kSplits * d_batch * hkv;
    candidate = min_prefill_wgs <= 4 * cores && min_decode_wgs <= cores;
    auto const* patched = detail::pd_mixed_patched_kernel<Kernel, false>(q);
    fits = size_t(min_prefill_wgs + min_decode_wgs) <= detail::pd_mixed_cooperative_capacity<Kernel>(q, patched);
  }
  for (auto mode : modes) {
    for (auto sched : scheds) {
      std::string reason;
      FmhaFwdPdMixedArguments args{pa, da, sched, mode, &reason};
      std::unique_ptr<detail::FmhaFwdPdMixedOperation> op;
      bool const try_split = candidate && mode != FmhaPdMixedPrefillMode::kCute &&
          (sched == FmhaPdMixedSchedule::kAutomatic || sched == FmhaPdMixedSchedule::kStaticSplitKV);
      bool const split = try_split && fits;
      if (!split && sched == FmhaPdMixedSchedule::kStaticSplitKV) {
        EXPECT_EQ((detail::fmha_fwd_pd_mixed_prepare_typed<HeadDim, ElementQKV>(args, op)),
                  cutlass::Status::kErrorNotSupported);
        EXPECT_EQ(op, nullptr);
        if (try_split) EXPECT_NE(reason.find("cooperative"), std::string::npos);
        continue;
      }
      SCOPED_TRACE(::testing::Message() << "prefill=" << int(mode) << " schedule=" << int(sched));
      ASSERT_EQ((detail::fmha_fwd_pd_mixed_prepare_typed<HeadDim, ElementQKV>(args, op)),
                cutlass::Status::kSuccess);
      EXPECT_EQ(op->resolved_schedule() == FmhaPdMixedSchedule::kStaticSplitKV, split);
      EXPECT_EQ(op->uses_mono_prefill(), try_split || mode == FmhaPdMixedPrefillMode::kMono);
      if (op->uses_mono_prefill() && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        EXPECT_TRUE(op->uses_patched_zebin());
      }
      if (split) {
        EXPECT_EQ(op->num_subgroups(), 8);
      } else if (try_split) {
        EXPECT_EQ(op->num_subgroups(), 16);
        EXPECT_EQ(op->resolved_schedule(), FmhaPdMixedSchedule::kStealDecodeToPrefill);
      }

      // Run two back-to-back launches with rebound output buffers (no host sync between them)
      // to verify async parameter staging and prologue counter reset.
      auto updated = args;
      updated.prefill.o = rebound.get();
      updated.decode.o = rebound.get() + hp.size();
      poison_outputs(args);
      poison_outputs(updated);
      op->run();
      op->update(updated);
      op->run();
      check_outputs(args);
      check_outputs(updated);
    }
  }

  // Also test the public one-shot entry point xe_fmha_fwd_pd_mixed_base<HeadDim>.
  FmhaFwdPdMixedArguments const args{pa, da};
  poison_outputs(args);
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<HeadDim>(args), 0);
  check_outputs(args);

  sycl::free(d_pq, q); sycl::free(d_pk, q); sycl::free(d_pv, q); sycl::free(d_po, q);
  if (d_ppt != nullptr) sycl::free(d_ppt, q);
  if (d_pdesc != nullptr) sycl::free(d_pdesc, q);
  sycl::free(d_dq, q); sycl::free(d_dk, q); sycl::free(d_dv, q); sycl::free(d_do, q);
  sycl::free(d_dpt, q);
  if (d_ddesc != nullptr) sycl::free(d_ddesc, q);
}

// Verifies batch==1 varlen prefill where actual device sequence length < host max_seq
// across both HND and NHD layouts (contiguous and paged KV).
template <class ElementQKV, int HeadDim, bool IsNhd>
void run_varlen_batch1_sublength_test(
  int hq, int hkv, int max_seq, int actual_seq, int page_size, bool use_page_table, int d_batch = 4) {
  constexpr bool kIsFp8 = std::is_same_v<ElementQKV, cutlass::float_e4m3_t>;
  char const* kDtypeStr = kIsFp8 ? "fp8_e4m3" : "bf16";
  std::mt19937 rng(9001 + HeadDim + hq * 7 + actual_seq + int(IsNhd) * 19 + int(use_page_table) * 29);
  sycl::queue q{sycl::property::queue::in_order{}};

  int const max_pages = (max_seq + page_size - 1) / page_size;
  int const actual_pages = (actual_seq + page_size - 1) / page_size;
  using MonoTag = typename detail::PdMixedMonoTagHelper<HeadDim, ElementQKV>::Tag;
  constexpr int kTileRows = detail::Xe35MonoTraits<MonoTag>::kKvTileSize;
  int const p_kv_rows = use_page_table ? (max_pages * page_size) : cutlass::round_up(actual_seq, kTileRows);
  auto pq = make_host_tensor<ElementQKV>(rng, size_t(hq) * actual_seq * HeadDim);
  auto pk = make_host_tensor<ElementQKV>(rng, size_t(hkv) * p_kv_rows * HeadDim);
  auto pv = make_host_tensor<ElementQKV>(rng, size_t(hkv) * p_kv_rows * HeadDim);
  std::vector<int> p_pt;
  if (use_page_table) {
    p_pt.resize(max_pages);
    std::iota(p_pt.begin(), p_pt.end(), 0);
    std::shuffle(p_pt.begin(), p_pt.begin() + actual_pages, rng);
  }
  auto p_ref = host_paged_attention<ElementQKV, HeadDim, IsNhd>(
      1, hq, hkv, actual_seq, actual_seq, 0, page_size, max_pages, true, pq, pk, pv, p_pt, p_kv_rows);

  int const d_kv_cache = 256;
  int const d_pages = (d_kv_cache + 1 + page_size - 1) / page_size;
  int const d_kv_rows = d_pages * page_size;
  auto dq = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hq * HeadDim);
  auto dk = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hkv * d_kv_rows * HeadDim);
  auto dv = make_host_tensor<ElementQKV>(rng, size_t(d_batch) * hkv * d_kv_rows * HeadDim);
  std::vector<int> d_pt(d_batch * d_pages);
  for (int b = 0; b < d_batch; ++b) {
    for (int p = 0; p < d_pages; ++p) d_pt[b * d_pages + p] = p;
    std::shuffle(d_pt.begin() + b * d_pages, d_pt.begin() + (b + 1) * d_pages, rng);
  }
  auto d_ref = host_paged_attention<ElementQKV, HeadDim, IsNhd>(
      d_batch, hq, hkv, 1, 1, d_kv_cache, page_size, d_pages, true, dq, dk, dv, d_pt);

  auto alloc_copy = [&](auto const& vec) {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    T* ptr = sycl::aligned_alloc_device<T>(64, vec.size() + 256, q);
    q.memcpy(ptr, vec.data(), vec.size() * sizeof(T));
    return ptr;
  };
  auto* d_pq = alloc_copy(pq.data);
  auto* d_pk = alloc_copy(pk.data);
  auto* d_pv = alloc_copy(pv.data);
  auto* d_po = sycl::aligned_alloc_device<cutlass::bfloat16_t>(64, p_ref.size() + 256, q);
  int* d_ppt = use_page_table ? alloc_copy(p_pt) : nullptr;
  std::vector<int> cu_h = {0, actual_seq};
  int* d_cu_q = alloc_copy(cu_h);
  int* d_cu_kv = alloc_copy(cu_h);
  float* d_pdesc = nullptr;
  float* d_ddesc = nullptr;
  if constexpr (kIsFp8) {
    float const p_desc_h[3] = {pq.descale, pk.descale, pv.descale};
    float const d_desc_h[3] = {dq.descale, dk.descale, dv.descale};
    d_pdesc = sycl::malloc_device<float>(3, q);
    d_ddesc = sycl::malloc_device<float>(3, q);
    q.memcpy(d_pdesc, p_desc_h, sizeof(p_desc_h));
    q.memcpy(d_ddesc, d_desc_h, sizeof(d_desc_h)).wait_and_throw();
  }

  auto* d_dq = alloc_copy(dq.data);
  auto* d_dk = alloc_copy(dk.data);
  auto* d_dv = alloc_copy(dv.data);
  auto* d_do = sycl::aligned_alloc_device<cutlass::bfloat16_t>(64, d_ref.size() + 256, q);
  int* d_dpt = alloc_copy(d_pt);
  q.memset(d_po, 0xff, p_ref.size() * sizeof(cutlass::bfloat16_t));
  q.memset(d_do, 0xff, d_ref.size() * sizeof(cutlass::bfloat16_t));
  q.wait();

  FmhaFwdArguments pa;
  pa.dtype_q = kDtypeStr; pa.dtype_kv = kDtypeStr;
  pa.batch = 1; pa.num_heads_q = hq; pa.num_heads_kv = hkv;
  pa.seq_len_qo = max_seq; pa.seq_len_kv = max_seq; pa.seq_len_kv_cache = 0;
  pa.head_size_qk = HeadDim; pa.head_size_vo = HeadDim;
  pa.is_causal = true;
  pa.softmax_scale = 1.0f / std::sqrt(float(HeadDim));
  pa.q = d_pq; pa.k = d_pk; pa.v = d_pv; pa.o = d_po;
  pa.cu_seqlens_q = d_cu_q; pa.cu_seqlens_kv = d_cu_kv;
  int const host_kv_rows = use_page_table ? (max_pages * page_size) : cutlass::round_up(max_seq, kTileRows);
  if constexpr (IsNhd) {
    pa.stride_q = {hq * HeadDim, HeadDim, max_seq * hq * HeadDim};
    pa.stride_k = {hkv * HeadDim, HeadDim, host_kv_rows * hkv * HeadDim};
    pa.stride_v = {hkv * HeadDim, HeadDim, host_kv_rows * hkv * HeadDim};
    pa.stride_o = {hq * HeadDim, HeadDim, max_seq * hq * HeadDim};
  } else {
    // Deliberately pass host max_seq strides to verify Mono rebuilds HND head strides from cu_seqlens.
    pa.stride_q = {HeadDim, HeadDim * max_seq, HeadDim * max_seq * hq};
    pa.stride_k = {HeadDim, HeadDim * host_kv_rows, HeadDim * host_kv_rows * hkv};
    pa.stride_v = {HeadDim, HeadDim * host_kv_rows, HeadDim * host_kv_rows * hkv};
    pa.stride_o = {HeadDim, HeadDim * max_seq, HeadDim * max_seq * hq};
  }
  if constexpr (kIsFp8) {
    pa.descale_q = d_pdesc; pa.descale_k = d_pdesc + 1; pa.descale_v = d_pdesc + 2;
  }
  pa.page_size = use_page_table ? page_size : 0;
  pa.page_table = d_ppt;
  pa.max_pages_per_seq = use_page_table ? max_pages : 0;
  pa.queue = &q;

  FmhaFwdArguments da;
  da.dtype_q = kDtypeStr; da.dtype_kv = kDtypeStr;
  da.batch = d_batch; da.num_heads_q = hq; da.num_heads_kv = hkv;
  da.seq_len_qo = 1; da.seq_len_kv = 1; da.seq_len_kv_cache = d_kv_cache;
  da.head_size_qk = HeadDim; da.head_size_vo = HeadDim;
  da.is_causal = true;
  da.softmax_scale = 1.0f / std::sqrt(float(HeadDim));
  da.q = d_dq; da.k = d_dk; da.v = d_dv; da.o = d_do;
  if constexpr (IsNhd) {
    da.stride_q = {hq * HeadDim, HeadDim, hq * HeadDim};
    da.stride_k = {hkv * HeadDim, HeadDim, d_kv_rows * hkv * HeadDim};
    da.stride_v = {hkv * HeadDim, HeadDim, d_kv_rows * hkv * HeadDim};
    da.stride_o = {hq * HeadDim, HeadDim, hq * HeadDim};
  } else {
    da.stride_q = {HeadDim, HeadDim, HeadDim * hq};
    da.stride_k = {HeadDim, HeadDim * d_kv_rows, HeadDim * d_kv_rows * hkv};
    da.stride_v = {HeadDim, HeadDim * d_kv_rows, HeadDim * d_kv_rows * hkv};
    da.stride_o = {HeadDim, HeadDim, HeadDim * hq};
  }
  if constexpr (kIsFp8) {
    da.descale_q = d_ddesc; da.descale_k = d_ddesc + 1; da.descale_v = d_ddesc + 2;
  }
  da.page_size = page_size; da.page_table = d_dpt; da.max_pages_per_seq = d_pages;
  da.queue = &q;

  // Automatic mode must route varlen batch==1 to kMono, while explicit kCute must be rejected.
  std::string err;
  FmhaFwdPdMixedArguments cute_args{
      pa, da, FmhaPdMixedSchedule::kAutomatic, FmhaPdMixedPrefillMode::kCute, &err};
  std::unique_ptr<detail::FmhaFwdPdMixedOperation> bad_op;
  EXPECT_EQ((detail::fmha_fwd_pd_mixed_prepare_typed<HeadDim, ElementQKV>(cute_args, bad_op)),
            cutlass::Status::kErrorNotSupported);
  EXPECT_NE(err.find("varlen"), std::string::npos);

  FmhaFwdPdMixedArguments auto_args{
      pa, da, FmhaPdMixedSchedule::kAutomatic, FmhaPdMixedPrefillMode::kAutomatic, nullptr};
  auto_args.prefill.queue = nullptr;
  std::unique_ptr<detail::FmhaFwdPdMixedOperation> op;
  ASSERT_EQ((detail::fmha_fwd_pd_mixed_prepare_typed<HeadDim, ElementQKV>(auto_args, op)),
            cutlass::Status::kSuccess);
  EXPECT_TRUE(op->uses_mono_prefill());
  if (HeadDim == 256 && max_seq >= 2048) {
    EXPECT_EQ(op->resolved_schedule(), FmhaPdMixedSchedule::kStealDecodeToPrefill);
  }
  EXPECT_EQ(auto_args.prefill.queue, nullptr);
  op->run();

  std::vector<cutlass::bfloat16_t> hp(p_ref.size()), hd(d_ref.size());
  q.memcpy(hp.data(), d_po, hp.size() * sizeof(cutlass::bfloat16_t));
  q.memcpy(hd.data(), d_do, hd.size() * sizeof(cutlass::bfloat16_t));
  q.wait();
  float const tol = kIsFp8 ? 0.15f : 0.03f;
  check_against_ref(hp, p_ref, tol, tol, "varlen_prefill");
  check_against_ref(hd, d_ref, tol, tol, "varlen_decode");

  sycl::free(d_pq, q); sycl::free(d_pk, q); sycl::free(d_pv, q); sycl::free(d_po, q);
  if (d_ppt != nullptr) sycl::free(d_ppt, q);
  sycl::free(d_cu_q, q); sycl::free(d_cu_kv, q);
  if (d_pdesc != nullptr) sycl::free(d_pdesc, q);
  if (d_ddesc != nullptr) sycl::free(d_ddesc, q);
  sycl::free(d_dq, q); sycl::free(d_dk, q); sycl::free(d_dv, q); sycl::free(d_do, q);
  sycl::free(d_dpt, q);
}

#endif // INTEL_TARGET_XE35

} // namespace xe_fmha_pd_mixed_test

using namespace xe_fmha_pd_mixed_test;

TEST(XE_FMHA_Fwd_PdMixed, gqa8_paged_causal_native_exp) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::float_e4m3_t, 128, false>(
      /*p_batch=*/1, /*hq=*/16, /*hkv=*/2, /*p_seq=*/512, /*d_batch=*/8, /*d_kv_cache=*/512,
      /*page_size=*/128, /*p_causal=*/true, /*fast_exp=*/false, /*use_page_table=*/true,
      /*full_schedule_sweep=*/true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, gqa16_paged_causal_native_exp) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::float_e4m3_t, 128, false>(
      /*p_batch=*/1, /*hq=*/16, /*hkv=*/1, /*p_seq=*/512, /*d_batch=*/8, /*d_kv_cache=*/512,
      /*page_size=*/128, /*p_causal=*/true, /*fast_exp=*/false, /*use_page_table=*/true,
      /*full_schedule_sweep=*/true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, gqa8_contiguous_noncausal_and_fast_exp) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::float_e4m3_t, 128, false>(
      /*p_batch=*/1, /*hq=*/8, /*hkv=*/1, /*p_seq=*/384, /*d_batch=*/4, /*d_kv_cache=*/384,
      /*page_size=*/128, /*p_causal=*/false, /*fast_exp=*/true, /*use_page_table=*/false,
      /*full_schedule_sweep=*/true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d128_gqa8_paged_causal_nhd) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::bfloat16_t, 128, true>(
      /*p_batch=*/1, /*hq=*/16, /*hkv=*/2, /*p_seq=*/512, /*d_batch=*/8, /*d_kv_cache=*/512,
      /*page_size=*/128, /*p_causal=*/true, /*fast_exp=*/false, /*use_page_table=*/true,
      /*full_schedule_sweep=*/false);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d256_gqa8_paged_causal_nhd) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      /*p_batch=*/1, /*hq=*/8, /*hkv=*/1, /*p_seq=*/512, /*d_batch=*/8, /*d_kv_cache=*/512,
      /*page_size=*/128, /*p_causal=*/true, /*fast_exp=*/false, /*use_page_table=*/true,
      /*full_schedule_sweep=*/false);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d256_split_kv_nhd) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      1, 16, 2, 129, 2, 5120, 128, true, false, true, false, true);
  // Exercises 2-way Intra-WG Prefill Split-K (seq_len_qo >= 512) and dynamic Decode splits (> 4).
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      1, 8, 1, 512, 1, 5120, 128, true, false, true, false, true);
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      1, 8, 1, 576, 7, 2047, 128, true, false, true, false, true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d256_split_kv_selection) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  FmhaFwdPdMixedArguments args{};
  auto& prefill = args.prefill;
  auto& decode = args.decode;
  prefill.batch = 1;
  prefill.num_heads_q = 16;
  prefill.num_heads_kv = 2;
  prefill.is_causal = true;
  prefill.seq_len_qo = prefill.seq_len_kv = 1024;
  decode.batch = 4;
  decode.num_heads_q = 16;
  decode.num_heads_kv = 2;
  decode.seq_len_qo = decode.seq_len_kv = 1;
  decode.seq_len_kv_cache = 2047;
  using Schedule = FmhaPdMixedSchedule;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kStaticSplitKV);
  auto const full = detail::resolve_pd_mixed_split_kv(args, 32, 192);
  EXPECT_EQ(full.num_wgs, 192);
  EXPECT_EQ(full.p_split_q_blocks, 4);
  auto const reduced = detail::resolve_pd_mixed_split_kv(args, 32, 176);
  EXPECT_EQ(reduced.num_wgs, 176);
  EXPECT_EQ(reduced.p_split_q_blocks, 2);
  EXPECT_EQ(reduced.p_unsplit_q_tiles, 7);
  EXPECT_EQ(reduced.d_splits, 4);
  auto const minimum = detail::resolve_pd_mixed_split_kv(args, 32, 160);
  EXPECT_EQ(minimum.num_wgs, 160);
  EXPECT_FALSE(minimum.exceeds_capacity());
  EXPECT_TRUE(detail::resolve_pd_mixed_split_kv(args, 32, 159).exceeds_capacity());
  EXPECT_TRUE(detail::resolve_pd_mixed_split_kv(args, 32, 128).exceeds_capacity());
  auto smaller = args;
  smaller.prefill.seq_len_qo = smaller.prefill.seq_len_kv = 512;
  smaller.decode.batch = 1;
  for (int splits = 4; splits <= 8; ++splits) {
    int const capacity = 80 + 2 * splits;
    auto const plan = detail::resolve_pd_mixed_split_kv(smaller, 32, capacity);
    EXPECT_EQ(plan.d_splits, splits);
    EXPECT_EQ(plan.num_wgs, capacity);
  }
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 31), Schedule::kAutomatic);
  decode.batch = 5;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kAutomatic);
  decode.batch = 4;
  decode.seq_len_kv_cache = 2046;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kStealDecodeToPrefill);
  args.schedule = Schedule::kStaticSplitKV;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kAutomatic);
  args.schedule = Schedule::kAutomatic;
  prefill.seq_len_qo = prefill.seq_len_kv = 1023;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kAutomatic);
  decode.seq_len_kv_cache = 5120;
  prefill.seq_len_qo = prefill.seq_len_kv = 1025;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kStealDecodeToPrefill);
  prefill.seq_len_qo = prefill.seq_len_kv = 2048;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 64), Schedule::kAutomatic);
  prefill.seq_len_qo = prefill.seq_len_kv = 1024;
  args.schedule = FmhaPdMixedSchedule::kStaticPrefillHeavy;
  EXPECT_EQ(detail::pd_mixed_d256_short_schedule(args, 32), Schedule::kAutomatic);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d256_split_kv_auto_capacity) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      1, 16, 2, 1024, 4, 2047, 128, true, false, true, false, true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, bf16_d256_multibatch_perbatch_paged_nhd) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_pd_mixed_suite<cutlass::bfloat16_t, 256, true>(
      /*p_batch=*/2, /*hq=*/8, /*hkv=*/1, /*p_seq=*/256, /*d_batch=*/4, /*d_kv_cache=*/256,
      /*page_size=*/128, /*p_causal=*/true, /*fast_exp=*/false, /*use_page_table=*/true,
      /*full_schedule_sweep=*/false);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, varlen_batch1_nhd_and_hnd_sublength) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  // FP8 d=128 HND contiguous varlen (actual < max)
  run_varlen_batch1_sublength_test<cutlass::float_e4m3_t, 128, false>(
      /*hq=*/16, /*hkv=*/2, /*max_seq=*/512, /*actual_seq=*/384, /*page_size=*/128, false);
  // BF16 d=128 HND contiguous varlen (actual < max)
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 128, false>(
      /*hq=*/16, /*hkv=*/2, /*max_seq=*/512, /*actual_seq=*/384, /*page_size=*/128, false);
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 128, false>(8, 2, 129, 129, 128, false);
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 128, false>(8, 2, 512, 385, 128, false);
  // Multi-KV-head 16-SG causal GQA8 mapping (max_seq >= 2048) with partial Q/KV tail.
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 128, false>(16, 2, 2048, 545, 128, false);
  // BF16 d=256 HND contiguous varlen (actual < max)
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 256, false>(
      /*hq=*/8, /*hkv=*/2, /*max_seq=*/512, /*actual_seq=*/384, /*page_size=*/128, false);
  // BF16 d=256 NHD paged varlen (actual < max)
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 256, true>(
      /*hq=*/8, /*hkv=*/1, /*max_seq=*/512, /*actual_seq=*/384, /*page_size=*/128, true);
  run_varlen_batch1_sublength_test<cutlass::bfloat16_t, 256, true>(16, 2, 2048, 289, 256, true, 17);
#endif
}

#if INTEL_TARGET_XE35
template <class Element, int HeadDim, int Heads>
static void run_cute_kv_tail_test(bool causal, bool fast_exp) {
  using cutlass::mha::DeviceBuffer;
  constexpr bool kIsFp8 = std::is_same_v<Element, cutlass::float_e4m3_t>;
  constexpr int kQueries = 128;
  constexpr int kKvRows = 640;
  constexpr int kPrefillSize = Heads * kQueries * HeadDim;
  SCOPED_TRACE(::testing::Message() << "fp8=" << kIsFp8 << " dim=" << HeadDim
                                   << " heads=" << Heads << " fast_exp=" << fast_exp);
  sycl::queue queue{sycl::property::queue::in_order{}};
  DeviceBuffer<Element> zeros, values;
  DeviceBuffer<cutlass::bfloat16_t> output;
  DeviceBuffer<int> pages;
  zeros.reset(queue, kPrefillSize);
  zeros.zero();
  values.reset(queue, kKvRows * HeadDim);
  output.reset(queue, kPrefillSize + Heads * HeadDim);
  pages.reset(queue, 2);
  int const page_ids[] = {1, 0};
  pages.copy_from_host(page_ids, 2);

  for (bool paged : {true, false}) {
    int const length = paged ? 129 : 513;
    std::vector<Element> host_values(values.size(), Element(0.f));
    if (paged) {
      std::fill(host_values.begin(), host_values.end(), Element(1.f));
      std::fill(host_values.begin() + HeadDim, host_values.begin() + 128 * HeadDim,
                Element(std::numeric_limits<float>::quiet_NaN()));
    } else {
      std::fill_n(host_values.begin() + (length - 1) * HeadDim, HeadDim, Element(256.f));
    }
    values.copy_from_host(host_values.data(), host_values.size());
    output.zero();
    FmhaFwdPdMixedArguments args;
    args.prefill_mode = FmhaPdMixedPrefillMode::kCute;
    auto& prefill = args.prefill;
    prefill.queue = &queue;
    prefill.dtype_q = prefill.dtype_kv = kIsFp8 ? "fp8_e4m3" : "bf16";
    prefill.batch = prefill.num_heads_kv = 1;
    prefill.num_heads_q = Heads;
    prefill.head_size_qk = prefill.head_size_vo = HeadDim;
    prefill.seq_len_qo = kQueries;
    prefill.seq_len_kv = length;
    prefill.is_causal = paged && causal;
    prefill.fast_exp = fast_exp;
    prefill.q = prefill.k = zeros.get();
    prefill.v = values.get();
    prefill.o = output.get();
    prefill.stride_q = prefill.stride_o = {HeadDim, kQueries * HeadDim, kPrefillSize};
    prefill.stride_k = prefill.stride_v = {HeadDim, kKvRows * HeadDim, kKvRows * HeadDim};
    prefill.page_table = paged ? pages.get() : nullptr;
    prefill.page_size = paged ? 128 : 0;
    prefill.max_pages_per_seq = paged ? 2 : 0;
    auto& decode = args.decode;
    decode = prefill;
    decode.seq_len_qo = decode.seq_len_kv = 1;
    decode.seq_len_kv_cache = length - 1;
    decode.is_causal = true;
    decode.o = output.get() + kPrefillSize;
    decode.stride_q = decode.stride_o = {HeadDim, HeadDim, Heads * HeadDim};
    ASSERT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<HeadDim>(args), 0);
    std::vector<cutlass::bfloat16_t> result(output.size());
    queue.memcpy(result.data(), output.get(), result.size() * sizeof(result[0])).wait_and_throw();
    std::vector<float> expected(result.size(), paged ? 1.f : 256.f / length);
    check_against_ref(result, expected, 0.01f, fast_exp ? 0.04f : 0.f,
              paged ? "NaN padding" : "contiguous last row");
  }
}
#endif

TEST(XE_FMHA_Fwd_PdMixed, cute_partial_page_and_contiguous_kv) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  run_cute_kv_tail_test<cutlass::bfloat16_t, 128, 8>(false, false);
  run_cute_kv_tail_test<cutlass::bfloat16_t, 256, 8>(true, false);
  run_cute_kv_tail_test<cutlass::float_e4m3_t, 128, 16>(true, false);
  run_cute_kv_tail_test<cutlass::float_e4m3_t, 128, 8>(true, false);
  run_cute_kv_tail_test<cutlass::float_e4m3_t, 128, 8>(true, true);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, validation_rejects_invalid_arguments) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  sycl::queue q{sycl::property::queue::in_order{}};
  sycl::queue ooo_q{};
  std::string err;
  FmhaFwdPdMixedArguments args{};
  args.error_message = &err;

  // Missing queue
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<128>(args), -1);
  EXPECT_FALSE(err.empty());

  // Out-of-order queue rejected
  err.clear();
  args.prefill.queue = &ooo_q;
  args.decode.queue = &ooo_q;
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<128>(args), -1);
  EXPECT_NE(err.find("in-order"), std::string::npos);

  // Unsupported head dimension
  err.clear();
  args.prefill.queue = &q;
  args.decode.queue = &q;
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<64>(args), -1);
  EXPECT_NE(err.find("128"), std::string::npos);

  // Unsupported dtype
  err.clear();
  args.prefill.dtype_q = "fp16";
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<128>(args), -1);
  EXPECT_NE(err.find("fp8_e4m3"), std::string::npos);

  sycl::queue other{sycl::context{q.get_device()}, q.get_device(), sycl::property::queue::in_order{}};
  ASSERT_NE(q.get_context(), other.get_context());
  args.prefill.dtype_q = args.decode.dtype_q = "bf16";
  args.decode.queue = &other;
  EXPECT_EQ(cutlass::mha::device::xe_fmha_fwd_pd_mixed_base<128>(args), -1);
  EXPECT_NE(err.find("context"), std::string::npos);
#endif
}

TEST(XE_FMHA_Fwd_PdMixed, resolved_backend_limits) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "PD-mixed FMHA requires Xe3p (CRI)";
#else
  namespace dispatch = cutlass::mha::device::detail;
  sycl::queue queue{sycl::property::queue::in_order{}};
  cutlass::mha::DeviceBuffer<cutlass::bfloat16_t> buffer;
  buffer.reset(queue, 256);
  FmhaFwdPdMixedArguments args;
  auto& prefill = args.prefill;
  prefill.dtype_q = prefill.dtype_kv = "bf16";
  prefill.batch = prefill.num_heads_kv = 1;
  prefill.num_heads_q = 8;
  prefill.head_size_qk = prefill.head_size_vo = 256;
  prefill.is_causal = true;
  prefill.seq_len_qo = prefill.seq_len_kv = 128;
  prefill.q = prefill.k = prefill.v = prefill.o = buffer.get();
  prefill.stride_q = prefill.stride_o = {256, 128 * 256, 8 * 128 * 256};
  prefill.stride_k = prefill.stride_v = {256, 128 * 256, 128 * 256};
  auto& decode = args.decode;
  decode = prefill;
  decode.queue = &queue;
  decode.seq_len_qo = decode.seq_len_kv = 1;
  decode.seq_len_kv_cache = 127;
  decode.stride_q = decode.stride_o = {256, 256, 8 * 256};
  auto prepare = [&] {
    std::unique_ptr<dispatch::FmhaFwdPdMixedOperation> operation;
    auto status = dispatch::fmha_fwd_pd_mixed_prepare<256>(args, operation);
    EXPECT_EQ(operation != nullptr, status == cutlass::Status::kSuccess);
    return status;
  };
  prefill.page_size = 32;
  args.prefill_mode = FmhaPdMixedPrefillMode::kMono;
  EXPECT_EQ(prepare(), cutlass::Status::kSuccess);
  args.prefill_mode = FmhaPdMixedPrefillMode::kCute;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorInvalidProblem);
  prefill.page_size = 64;
  decode.page_size = 32;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorInvalidProblem);
  decode.page_size = 64;
  EXPECT_EQ(prepare(), cutlass::Status::kSuccess);

  for (auto* input : {&prefill, &decode}) {
    for (float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
      input->softmax_scale = scale;
      EXPECT_EQ(prepare(), cutlass::Status::kErrorInvalidProblem);
    }
    input->softmax_scale = 1.0f;
  }

  // Causal Q > KV prefill must be rejected during validation (both kCute and kAutomatic).
  prefill.seq_len_qo = 65;
  prefill.seq_len_kv = 32;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorNotSupported);
  args.prefill_mode = FmhaPdMixedPrefillMode::kAutomatic;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorNotSupported);

  // Decode total_rows > 8 must be rejected when CuTe backend is selected (explicit or automatic fallback).
  prefill.seq_len_qo = prefill.seq_len_kv = 128;
  prefill.q = buffer.get() + 1; // unaligned -> forces kAutomatic to fall back from Mono to CuTe
  decode.num_heads_q = 16;
  decode.stride_q = decode.stride_o = {256, 256, 16 * 256};
  args.prefill_mode = FmhaPdMixedPrefillMode::kCute;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorNotSupported);
  args.prefill_mode = FmhaPdMixedPrefillMode::kAutomatic;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorNotSupported);
  prefill.q = buffer.get();

  // Multi-token GQA decode must reject unpacked (padded) HND Q/O head strides.
  prefill.seq_len_qo = prefill.seq_len_kv = 128;
  prefill.page_size = decode.page_size = 64;
  decode.num_heads_q = 4;
  decode.num_heads_kv = 2;
  decode.seq_len_qo = 2;
  decode.seq_len_kv = 2;
  decode.seq_len_kv_cache = 126;
  decode.is_causal = true;
  decode.stride_q = decode.stride_o = {256, 4 * 256, 16 * 256}; // unpacked: head stride != 2 * 256
  args.prefill_mode = FmhaPdMixedPrefillMode::kCute;
  EXPECT_EQ(prepare(), cutlass::Status::kErrorNotSupported);
  decode.stride_q = decode.stride_o = {256, 2 * 256, 8 * 256};  // packed: head stride == 2 * 256
  EXPECT_EQ(prepare(), cutlass::Status::kSuccess);

  // Block-2D surface bounds must reject oversized kv_pool_rows or byte pitch.
  decode.seq_len_qo = decode.seq_len_kv = 1;
  decode.seq_len_kv_cache = 127;
  decode.num_heads_q = 8;
  decode.num_heads_kv = 1;
  decode.stride_q = decode.stride_o = {256, 256, 8 * 256};
  int const pt_dummy = 0;
  decode.page_table = &pt_dummy;
  decode.max_pages_per_seq = 4;
  decode.kv_pool_rows = (1 << 24); // exceeds (1 << 24) - 1
  EXPECT_EQ(prepare(), cutlass::Status::kErrorInvalidProblem);
  decode.kv_pool_rows = 0;
  decode.page_table = nullptr;
  decode.max_pages_per_seq = 0;
#endif
}
