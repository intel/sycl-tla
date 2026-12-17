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
    \brief Test bed for xe_fmha_fwd_decode_varlen<HeadDim>(): drives the decode varlen entry point
    the way an inference runtime does and checks it against a host reference.

    Every case runs the four KV layouts the entry point accepts (non-paged, paged with the
    internal page table, paged with a caller page table that permutes each request's pages, and
    a global page pool), with causal masking off and on, and with the K/V rows the
    kernel must not read zeroed and poisoned with NaN/Inf (FP4 has no NaN: its largest values).
    Requests mix new-KV lengths of 0, 1 and 3 tokens with cached lengths around KV tile
    boundaries, and the GQA groups cover every packed-row bucket of the configuration selection.

    Checks:
      - the output is finite and every output row is close to the host reference,
      - a causal call returns the bit-identical output of the non-causal call (one query token
        attends to its whole KV sequence),
      - poisoned K/V rows past the sequence end do not change a single output bit,
      - the paged layouts, which run the same kernel, agree bit for bit,
      - a request with more than one query token is rejected.
*/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "cutlass_unit_test.h"

#include "cutlass/util/device_memory.h"
#include "flash_attention_v2/device/decode/mha_fwd_decode_varlen.hpp"

namespace xe_fmha_decode_varlen_test {

namespace fmha = cutlass::mha::device;
namespace dtype = cutlass::mha::device::detail::dtype;

// Raw bit encoding of the element types of the data formats.
template <class T>
struct Codec {
  static constexpr int bits = cute::sizeof_bits_v<T>;
  static uint32_t encode(float x) { return uint32_t(T(x).raw()); }
  static float decode(uint32_t raw) { return float(T::bitcast(raw)); }
  // A value the kernel must never read: NaN where the type has one (Inf on odd rows when it
  // also has Inf), otherwise its largest magnitude.
  static uint32_t poison(int row) {
    if constexpr (cute::is_same_v<T, cutlass::bfloat16_t>) {
      return (row & 1) ? 0x7F80u : 0x7FC0u;
    } else if constexpr (cute::is_same_v<T, cutlass::float_e5m2_t>) {
      return (row & 1) ? 0x7Cu : 0x7Fu;
    } else if constexpr (cute::is_same_v<T, cutlass::float_e4m3_t>) {
      return 0x7Fu;
    } else {
      static_assert(cute::is_same_v<T, cutlass::float_e2m1_t>, "unexpected K/V element type");
      return (row & 1) ? 0xFu : 0x7u;
    }
  }
};

// Host image of a packed element buffer; FP4 packs element 2i in the low nibble of byte i.
template <class T>
struct HostBuffer {
  static constexpr int bits = Codec<T>::bits;
  std::vector<uint8_t> bytes;

  explicit HostBuffer(std::size_t count) : bytes((count * bits + 7) / 8, 0) {}

  void set(std::size_t i, uint32_t raw) {
    if constexpr (bits == 4) {
      uint8_t& byte = bytes[i / 2];
      byte = (i & 1) ? uint8_t((byte & 0x0F) | (raw << 4)) : uint8_t((byte & 0xF0) | (raw & 0xF));
    } else if constexpr (bits == 8) {
      bytes[i] = uint8_t(raw);
    } else {
      static_assert(bits == 16);
      bytes[2 * i] = uint8_t(raw);
      bytes[2 * i + 1] = uint8_t(raw >> 8);
    }
  }
};

enum class Layout { NonPaged, PagedInternalTable, PagedPermutedTable, PagedSubTilePages, PagePool };

inline char const* layout_name(Layout layout) {
  switch (layout) {
    case Layout::NonPaged: return "non_paged";
    case Layout::PagedInternalTable: return "paged_internal_table";
    case Layout::PagedPermutedTable: return "paged_permuted_table";
    case Layout::PagedSubTilePages: return "paged_sub_tile_pages";
    default: return "page_pool";
  }
}

struct Case {
  char const* name;
  int num_heads_kv;
  int group;                   // num_heads_q / num_heads_kv
  std::vector<int> kv_total;   // cache + new KV rows of every request
  std::vector<int> kv_new;     // new KV rows of every request (the rest is cached)
  bool nhd = false;
};

inline int max_kv_cache_length(Case const& c) {
  int maximum = 0;
  for (std::size_t b = 0; b < c.kv_total.size(); ++b) {
    maximum = std::max(maximum, c.kv_total[b] - c.kv_new[b]);
  }
  return maximum;
}

// Physical placement of the logical K/V rows of every request for one layout.
struct KvPlacement {
  int page_size = 0;           // FmhaFwdArguments::page_size
  int kv_pool_rows = 0;
  int max_pages_per_seq = 0;
  std::vector<int> page_table; // empty: no caller page table
  std::size_t elements = 0;    // elements of the K (and V) buffer
  int head_dim = 0;
  int num_heads = 0;
  bool nhd = false;
  // Without a pool, request b owns rows [request_base[b], +heads * request_rows[b] * head_dim).
  std::vector<std::size_t> request_base;
  std::vector<int> request_rows;

  // Element offset of (request b, KV head h, logical row r, column 0).
  std::size_t offset(int b, int h, int r) const {
    std::size_t row = std::size_t(r);
    if (!page_table.empty()) {
      int const page = page_table[std::size_t(b) * max_pages_per_seq + r / page_size];
      row = std::size_t(page) * page_size + r % page_size;
    }
    if (kv_pool_rows > 0) {
      return (nhd ? row * num_heads + h : std::size_t(h) * kv_pool_rows + row) * head_dim;
    }
    if (nhd) {
      return request_base[b] + (row * num_heads + h) * head_dim;
    }
    return request_base[b] + (std::size_t(h) * request_rows[b] + row) * head_dim;
  }

  // K/V head stride for FmhaFwdArguments. Without a pool it differs per request and the entry
  // point derives it from the page offsets; it must still be nonzero, since a zero head stride
  // makes the head-major buffers read as BLHD.
  int head_stride() const {
    if (nhd) return head_dim;
    return (kv_pool_rows > 0 ? kv_pool_rows : request_rows.front()) * head_dim;
  }
};

inline KvPlacement make_placement(Layout layout, Case const& c, int head_dim, int kv_tile,
                                  std::mt19937& rng) {
  KvPlacement p;
  p.head_dim = head_dim;
  p.num_heads = c.num_heads_kv;
  p.nhd = c.nhd;
  int const batch = int(c.kv_total.size());
  // Match the declared bound even when the cache/new maxima belong to different requests.
  int const max_total = max_kv_cache_length(c)
                      + *std::max_element(c.kv_new.begin(), c.kv_new.end());
  // Rows per page. Without paging the kernel pads every request to one page holding the longest
  // request rounded up to the KV tile; paged layouts need the kernel's minimum page rows (the KV
  // tile, or 64 rows for larger tiles) times a power of two.
  int const page_rows = layout == Layout::NonPaged ? cute::round_up(max_total, kv_tile)
                      : layout == Layout::PagedInternalTable ? 256
                      : layout == Layout::PagedPermutedTable ? kv_tile
                      : layout == Layout::PagedSubTilePages ? cute::min(kv_tile, 64)
                      : 2 * kv_tile;
  p.page_size = layout == Layout::NonPaged ? 0 : page_rows;

  std::vector<int> pages(batch);
  for (int b = 0; b < batch; ++b) {
    pages[b] = cute::ceil_div(c.kv_total[b], page_rows);
  }
  p.max_pages_per_seq = cute::ceil_div(max_total, page_rows);

  if (layout == Layout::PagePool) {
    // Shuffled global page ids with unused pages in between.
    int const pool_pages = 2 * std::accumulate(pages.begin(), pages.end(), 0) + 3;
    std::vector<int> ids(pool_pages);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    // Table entries past a request's pages are never followed.
    p.page_table.assign(std::size_t(batch) * p.max_pages_per_seq, -1);
    int next = 0;
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < pages[b]; ++i) {
        p.page_table[std::size_t(b) * p.max_pages_per_seq + i] = ids[next++];
      }
    }
    p.kv_pool_rows = pool_pages * page_rows;
    p.elements = std::size_t(c.num_heads_kv) * p.kv_pool_rows * head_dim;
    return p;
  }

  p.request_base.resize(batch);
  p.request_rows.resize(batch);
  std::size_t base = 0;
  for (int b = 0; b < batch; ++b) {
    p.request_base[b] = base;
    p.request_rows[b] = pages[b] * page_rows;
    base += std::size_t(c.num_heads_kv) * p.request_rows[b] * head_dim;
  }
  p.elements = base;

  if (layout == Layout::PagedPermutedTable || layout == Layout::PagedSubTilePages) {
    // Request-local page ids in shuffled order.
    p.page_table.assign(std::size_t(batch) * p.max_pages_per_seq, -1);
    for (int b = 0; b < batch; ++b) {
      std::vector<int> ids(pages[b]);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      std::copy(ids.begin(), ids.end(), p.page_table.begin() + std::size_t(b) * p.max_pages_per_seq);
    }
  }
  return p;
}

template <int HeadDim, class Format>
class DecodeVarlenTestbed {
public:
  using ElementQ = typename Format::ElementQ;
  using ElementK = typename Format::ElementK;
  using ElementV = typename Format::ElementV;
  using ElementO = cutlass::bfloat16_t;
  using ElementP = std::conditional_t<dtype::is_qbf16_kvfp8_mmabf16<Format>,
      cutlass::bfloat16_t, ElementV>;
  using Select = cutlass::mha::device::detail::XeFmhaFwdDecodeVarlen<HeadDim>;

  // Relative L2 error allowed per output row. It covers the rounding of P to its MMA input type
  // (relative half-ulp 2^-8 for BF16, 2^-4 for E4M3, 2^-3 for E5M2) at the running row maxima the
  // kernel uses; reading a wrong or masked-out K/V row gives errors of order 1.
  static constexpr double kRowTolerance =
      cute::is_same_v<ElementP, cutlass::float_e5m2_t> ? 0.2
    : Codec<ElementP>::bits == 8 ? 0.1 : 0.03;

  void run_case(Case const& c) {
    SCOPED_TRACE(::testing::Message() << Format::name << " hdim" << HeadDim << " case=" << c.name);
    int const batch = int(c.kv_total.size());
    int const heads_q = c.num_heads_kv * c.group;
    std::mt19937 rng(0x5eed + heads_q * 131 + batch);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);

    // Logical data, already rounded to the element types.
    std::vector<uint32_t> q_raw(std::size_t(batch) * heads_q * HeadDim);
    for (auto& x : q_raw) x = Codec<ElementQ>::encode(dist(rng));
    std::vector<std::vector<uint32_t>> k_raw(batch), v_raw(batch);
    for (int b = 0; b < batch; ++b) {
      std::size_t const n = std::size_t(c.num_heads_kv) * c.kv_total[b] * HeadDim;
      k_raw[b].resize(n);
      v_raw[b].resize(n);
      for (auto& x : k_raw[b]) x = Codec<ElementK>::encode(dist(rng));
      for (auto& x : v_raw[b]) x = Codec<ElementV>::encode(dist(rng));
    }
    std::vector<float> reference = host_reference(c, q_raw, k_raw, v_raw);

    std::vector<int> cu_q(batch + 1, 0), cu_kv(batch + 1, 0), cu_cache(batch + 1, 0);
    for (int b = 0; b < batch; ++b) {
      cu_q[b + 1] = cu_q[b] + 1;
      cu_kv[b + 1] = cu_kv[b] + c.kv_new[b];
      cu_cache[b + 1] = cu_cache[b] + (c.kv_total[b] - c.kv_new[b]);
    }

    fmha::FmhaFwdArguments args = base_arguments(c);
    int const kv_tile = cutlass::mha::device::detail::fmha_fwd_kv_tile_size(
        [&](auto&& visit) { return Select::template select<Format>(args, visit); });

    std::vector<uint8_t> paged_output;
    for (Layout layout : {Layout::NonPaged, Layout::PagedInternalTable,
                          Layout::PagedPermutedTable, Layout::PagedSubTilePages,
                          Layout::PagePool}) {
      SCOPED_TRACE(layout_name(layout));
      KvPlacement placement = make_placement(layout, c, HeadDim, kv_tile, rng);
      std::vector<uint8_t> clean;
      for (bool poison : {false, true}) {
        for (bool causal : {false, true}) {
          std::vector<uint8_t> out;
          ASSERT_EQ(launch(c, args, placement, q_raw, k_raw, v_raw, cu_q, cu_kv, cu_cache,
                           causal, poison, out), 0)
              << "poison=" << poison << " causal=" << causal;
          if (clean.empty()) {
            clean = out;
            check_reference(out, reference);
          } else {
            EXPECT_TRUE(out == clean) << "poison=" << poison << " causal=" << causal
                << ": output differs from the clean non-causal output";
          }
        }
      }
      // Per-request KV lengths read directly (no cumulative lengths) must give the output of the
      // cumulative-length launch bit for bit, also when the rows past each length are poisoned.
      {
        std::vector<uint8_t> out;
        ASSERT_EQ(launch(c, args, placement, q_raw, k_raw, v_raw, cu_q, cu_kv, cu_cache,
                         /*causal=*/false, /*poison=*/true, out, /*use_seqused_kv=*/true), 0)
            << "seqused_kv";
        EXPECT_TRUE(out == clean) << "seqused_kv: output differs from the cu_seqlens_kv output";
      }
      if (layout != Layout::NonPaged) {
        if (paged_output.empty()) {
          paged_output = clean;
        } else {
          EXPECT_TRUE(clean == paged_output) << "paged layouts disagree";
        }
      }
    }
  }

  // A request with two query tokens is not a decode request; causal masking would apply to it.
  // The lengths stay on the device, so the rejection comes from the maximum query length.
  void run_rejects_multi_token_query() {
    Case c{"two_query_tokens", 1, 8, {64, 64}, {1, 1}};
    fmha::FmhaFwdArguments args = base_arguments(c);
    args.seq_len_qo = 2;
    std::vector<int> cu_q{0, 2, 3}, cu_kv{0, 1, 2}, cu_cache{0, 63, 126};
    cutlass::DeviceAllocation<int> d_cu_q(3), d_cu_kv(3), d_cu_cache(3);
    d_cu_q.copy_from_host(cu_q.data());
    d_cu_kv.copy_from_host(cu_kv.data());
    d_cu_cache.copy_from_host(cu_cache.data());
    std::size_t const bytes = std::size_t(2) * 8 * 256 * HeadDim * 2;
    cutlass::DeviceAllocation<uint8_t> q(bytes), o(bytes), k(bytes), v(bytes), scales(bytes);
    args.q = q.get();
    args.o = o.get();
    args.k = k.get();
    args.v = v.get();
    args.block_scale_q = args.block_scale_k = args.block_scale_v = scales.get();
    args.cu_seqlens_q = d_cu_q.get();
    args.cu_seqlens_kv = d_cu_kv.get();
    args.cu_seqlens_kv_cache = d_cu_cache.get();
    args.stride_k = {HeadDim, 0, 0};
    args.stride_v = args.stride_k;
    args.is_causal = true;
    std::string reason;
    args.error_message = &reason;
    EXPECT_EQ(run(args), -1);
    EXPECT_FALSE(reason.empty());
  }

  void run_rejects_nhd_decode_arguments() {
    Case const c{"nhd_decode_validation", 2, 8, {16}, {1}, true};
    auto const valid = base_arguments(c);
    std::vector<int> cu_q{0, 1}, cu_kv{0, 1}, cu_cache{0, 15}, pages{0};
    cutlass::DeviceAllocation<int> d_cu_q(2), d_cu_kv(2), d_cu_cache(2), d_pages(1);
    d_cu_q.copy_from_host(cu_q.data());
    d_cu_kv.copy_from_host(cu_kv.data());
    d_cu_cache.copy_from_host(cu_cache.data());
    d_pages.copy_from_host(pages.data());
    std::size_t const bytes = std::size_t(16) * 2 * HeadDim * 2;
    cutlass::DeviceAllocation<uint8_t> q(bytes), o(bytes), k(bytes), v(bytes);
    for (int malformed = 0; malformed < 6; ++malformed) {
      auto args = valid;
      args.q = q.get();
      args.o = o.get();
      args.k = k.get();
      args.v = v.get();
      args.cu_seqlens_q = d_cu_q.get();
      args.cu_seqlens_kv = d_cu_kv.get();
      args.cu_seqlens_kv_cache = d_cu_cache.get();
      args.stride_k = {2 * HeadDim, HeadDim, 0};
      args.stride_v = args.stride_k;
      args.page_size = 256;
      switch (malformed) {
        case 0: args.seq_len_kv = 0; break;
        case 1: ++args.stride_q.batch; break;
        case 2: ++args.stride_o.head; break;
        case 3: ++args.stride_k.seq; break;
        case 4: args.page_table = d_pages.get(); args.max_pages_per_seq = 0; break;
        case 5: args.cu_seqlens_kv = nullptr; break;  // neither cu_seqlens_kv nor seqused_kv
      }
      std::string reason;
      args.error_message = &reason;
      std::unique_ptr<cutlass::mha::device::detail::FmhaFwdOperation> operation;
      auto select = [&](auto&& visit) { return Select::template select<Format>(args, visit); };
      EXPECT_EQ(cutlass::mha::device::detail::fmha_fwd_prepare<true>(args, select, operation),
                cutlass::Status::kErrorInvalidProblem) << "malformed=" << malformed;
      EXPECT_NE(reason.find("varlen"), std::string::npos) << reason;
      EXPECT_EQ(operation, nullptr);
    }
  }

private:
  sycl::queue queue_{compat::get_default_queue()};

  static int run(fmha::FmhaFwdArguments const& args) {
    return cutlass::mha::device::detail::fmha_fwd_run_select<true, Select>(dtype::List<Format>{}, args);
  }

  fmha::FmhaFwdArguments base_arguments(Case const& c) {
    int const batch = int(c.kv_total.size());
    int const heads_q = c.num_heads_kv * c.group;
    fmha::FmhaFwdArguments args;
    args.batch = batch;
    args.num_heads_q = heads_q;
    args.num_heads_kv = c.num_heads_kv;
    args.seq_len_qo = 1;
    args.seq_len_kv = *std::max_element(c.kv_new.begin(), c.kv_new.end());
    args.seq_len_kv_cache = max_kv_cache_length(c);
    args.head_size_qk = HeadDim;
    args.head_size_vo = HeadDim;
    args.softmax_scale = 1.f / std::sqrt(float(HeadDim));
    args.stride_q = {c.nhd ? heads_q * HeadDim : HeadDim, HeadDim, heads_q * HeadDim};
    args.stride_o = args.stride_q;
    args.queue = &queue_;
    return args;
  }

  int launch(Case const& c, fmha::FmhaFwdArguments args, KvPlacement const& placement,
             std::vector<uint32_t> const& q_raw,
             std::vector<std::vector<uint32_t>> const& k_raw,
             std::vector<std::vector<uint32_t>> const& v_raw,
             std::vector<int> const& cu_q, std::vector<int> const& cu_kv,
             std::vector<int> const& cu_cache, bool causal, bool poison,
             std::vector<uint8_t>& out, bool use_seqused_kv = false) {
    int const batch = int(c.kv_total.size());
    int const heads_q = c.num_heads_kv * c.group;

    HostBuffer<ElementQ> q(q_raw.size());
    for (std::size_t i = 0; i < q_raw.size(); ++i) q.set(i, q_raw[i]);

    // Rows the kernel must not read keep the zero or poison they are filled with.
    HostBuffer<ElementK> k(placement.elements);
    HostBuffer<ElementV> v(placement.elements);
    if (poison) {
      for (std::size_t i = 0; i < placement.elements; ++i) {
        int const row = int(i / HeadDim);
        k.set(i, Codec<ElementK>::poison(row));
        v.set(i, Codec<ElementV>::poison(row));
      }
    }
    for (int b = 0; b < batch; ++b) {
      for (int h = 0; h < c.num_heads_kv; ++h) {
        for (int r = 0; r < c.kv_total[b]; ++r) {
          std::size_t const dst = placement.offset(b, h, r);
          std::size_t const src = (std::size_t(h) * c.kv_total[b] + r) * HeadDim;
          for (int d = 0; d < HeadDim; ++d) {
            k.set(dst + d, k_raw[b][src + d]);
            v.set(dst + d, v_raw[b][src + d]);
          }
        }
      }
    }

    cutlass::DeviceAllocation<uint8_t> d_q(q.bytes.size()), d_k(k.bytes.size()),
        d_v(v.bytes.size()), d_o(std::size_t(batch) * heads_q * HeadDim * sizeof(ElementO));
    d_q.copy_from_host(q.bytes.data());
    d_k.copy_from_host(k.bytes.data());
    d_v.copy_from_host(v.bytes.data());
    std::vector<uint8_t> o_init(d_o.size(), 0xFF);
    d_o.copy_from_host(o_init.data());

    // Block scales of 1.0 (E8M0 127), sized past every row a scale tensor can address.
    std::size_t const scale_count = placement.elements + std::size_t(64) * c.num_heads_kv * HeadDim
                                  + q_raw.size();
    std::vector<uint8_t> scale_host(scale_count, 127);
    cutlass::DeviceAllocation<uint8_t> d_scale_q(scale_count), d_scale_k(scale_count),
        d_scale_v(scale_count);
    d_scale_q.copy_from_host(scale_host.data());
    d_scale_k.copy_from_host(scale_host.data());
    d_scale_v.copy_from_host(scale_host.data());

    cutlass::DeviceAllocation<int> d_cu_q(batch + 1), d_cu_kv(batch + 1), d_cu_cache(batch + 1);
    d_cu_q.copy_from_host(cu_q.data());
    d_cu_kv.copy_from_host(cu_kv.data());
    d_cu_cache.copy_from_host(cu_cache.data());
    cutlass::DeviceAllocation<int> d_seqused(batch);
    d_seqused.copy_from_host(c.kv_new.data());
    cutlass::DeviceAllocation<int> d_pages(std::max<std::size_t>(placement.page_table.size(), 1));
    if (!placement.page_table.empty()) {
      d_pages.copy_from_host(placement.page_table.data());
    }

    args.q = d_q.get();
    args.k = d_k.get();
    args.v = d_v.get();
    args.o = d_o.get();
    if constexpr (Format::BlockScale) {
      args.block_scale_q = d_scale_q.get();
      args.block_scale_k = d_scale_k.get();
      args.block_scale_v = d_scale_v.get();
    }
    args.cu_seqlens_q = d_cu_q.get();
    if (use_seqused_kv) {
      args.seqused_kv = d_seqused.get();
    } else {
      args.cu_seqlens_kv = d_cu_kv.get();
    }
    args.cu_seqlens_kv_cache = d_cu_cache.get();
    args.page_size = placement.page_size;
    if (!placement.page_table.empty()) {
      args.page_table = d_pages.get();
      args.max_pages_per_seq = placement.max_pages_per_seq;
    }
    args.kv_pool_rows = placement.kv_pool_rows;
    args.stride_k = {placement.nhd ? c.num_heads_kv * HeadDim : HeadDim, placement.head_stride(), 0};
    args.stride_v = args.stride_k;
    args.is_causal = causal;

    int const status = run(args);
    out.resize(d_o.size());
    d_o.copy_to_host(out.data());
    return status;
  }

  // Softmax(q k^T * scale) v per request and query head. Like the kernel, the unnormalized
  // probabilities exp(s - max) are rounded to the V element type for the P*V product and the
  // row sum is accumulated unrounded.
  std::vector<float> host_reference(Case const& c, std::vector<uint32_t> const& q_raw,
                                    std::vector<std::vector<uint32_t>> const& k_raw,
                                    std::vector<std::vector<uint32_t>> const& v_raw) const {
    int const batch = int(c.kv_total.size());
    int const heads_q = c.num_heads_kv * c.group;
    double const scale = 1.0 / std::sqrt(double(HeadDim));
    std::vector<float> out(std::size_t(batch) * heads_q * HeadDim, 0.f);
    for (int b = 0; b < batch; ++b) {
      int const len = c.kv_total[b];
      std::vector<float> kf(k_raw[b].size()), vf(v_raw[b].size());
      for (std::size_t i = 0; i < kf.size(); ++i) {
        kf[i] = Codec<ElementK>::decode(k_raw[b][i]);
        vf[i] = Codec<ElementV>::decode(v_raw[b][i]);
      }
      std::vector<double> s(len);
      std::vector<float> qf(HeadDim);
      std::vector<double> acc(HeadDim);
      for (int hq = 0; hq < heads_q; ++hq) {
        int const hk = hq / c.group;
        for (int d = 0; d < HeadDim; ++d) {
          qf[d] = Codec<ElementQ>::decode(q_raw[(std::size_t(b) * heads_q + hq) * HeadDim + d]);
        }
        double mx = -INFINITY;
        for (int r = 0; r < len; ++r) {
          float const* kr = kf.data() + (std::size_t(hk) * len + r) * HeadDim;
          double dot = 0;
          for (int d = 0; d < HeadDim; ++d) dot += double(qf[d]) * kr[d];
          s[r] = dot;
          mx = std::max(mx, dot);
        }
        double sum = 0;
        for (int r = 0; r < len; ++r) {
          s[r] = std::exp((s[r] - mx) * scale);
          sum += s[r];
        }
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int r = 0; r < len; ++r) {
          float const p = Codec<ElementP>::decode(Codec<ElementP>::encode(float(s[r])));
          float const* vr = vf.data() + (std::size_t(hk) * len + r) * HeadDim;
          for (int d = 0; d < HeadDim; ++d) acc[d] += double(p) * vr[d];
        }
        float* o = out.data() + (std::size_t(b) * heads_q + hq) * HeadDim;
        for (int d = 0; d < HeadDim; ++d) o[d] = float(acc[d] / sum);
      }
    }
    return out;
  }

  // Every output element is finite and every output row (one request and query head) is within
  // kRowTolerance relative L2 error of the reference.
  void check_reference(std::vector<uint8_t> const& out, std::vector<float> const& reference) const {
    int failures = 0;
    double worst = 0;
    for (std::size_t row = 0; row < reference.size() / HeadDim; ++row) {
      double err = 0, norm = 0;
      bool finite = true;
      for (int d = 0; d < HeadDim; ++d) {
        std::size_t const i = row * HeadDim + d;
        float const got = float(ElementO::bitcast(uint16_t(out[2 * i] | (out[2 * i + 1] << 8))));
        finite = finite && std::isfinite(got);
        err += (double(got) - reference[i]) * (double(got) - reference[i]);
        norm += double(reference[i]) * reference[i];
      }
      double const rel = std::sqrt(err / std::max(norm, 1e-30));
      worst = std::max(worst, finite ? rel : INFINITY);
      if ((!finite || rel > kRowTolerance) && ++failures <= 5) {
        ADD_FAILURE() << "output row " << row << ": relative L2 error " << rel
                      << (finite ? "" : " (non-finite output)");
      }
    }
    EXPECT_EQ(failures, 0) << "output rows outside the tolerance (worst " << worst << ")";
  }
};

// Cases shared by every data format and head dimension.
inline std::vector<Case> decode_varlen_cases() {
  // Totals straddle KV tile boundaries (tiles are 64, 128 or 256 rows); new-KV lengths of 0
  // (token already in the cache), 1 and 3.
  std::vector<int> const mixed_total{1, 63, 64, 65, 257, 1500};
  std::vector<int> const mixed_new{1, 0, 1, 3, 0, 1};
  std::vector<Case> cases;
  // One GQA group per packed-row bucket (8, 16, 24, 32, 40, 48 and 64 rows).
  for (auto [name, group] : {std::pair{"gqa1_mixed", 1}, {"gqa8_mixed", 8}, {"gqa13_mixed", 13},
                             {"gqa24_mixed", 24}, {"gqa32_mixed", 32}, {"gqa40_mixed", 40},
                             {"gqa48_mixed", 48}, {"gqa64_mixed", 64}}) {
    cases.push_back({name, 2, group, mixed_total, mixed_new});
  }
  // Long sequences split over many partitions (reduction kernel).
  cases.push_back({"gqa8_long", 1, 8, {12289, 4097}, {0, 1}});
  cases.push_back({"gqa64_long", 1, 64, {8191}, {1}});
  // One Q head per KV head on 8 heads: at hdim64 FP4 a Q head is 32 B, so every odd head's base
  // is moved back to 64 B by a column offset.
  cases.push_back({"gqa1_kv8_mixed", 8, 1, {1, 17, 300}, {1, 1, 1}});
  cases.push_back({"gqa1_kv8_ragged", 8, 1, {128, 1000, 64, 5000, 3}, {1, 1, 1, 1, 1}});
  // Many short requests on many KV heads: one partition each (no reduction).
  cases.push_back({"gqa8_many_short", 8, 8,
                   {5, 17, 33, 64, 65, 70, 1, 2, 31, 128, 129, 3, 9, 63, 100, 40},
                   {1, 0, 1, 1, 3, 0, 1, 1, 0, 1, 1, 3, 1, 1, 0, 1}});
  return cases;
}

template <int HeadDim, class Format>
void run_decode_varlen_suite() {
  DecodeVarlenTestbed<HeadDim, Format> testbed;
  for (Case const& c : decode_varlen_cases()) {
    testbed.run_case(c);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
}

template <int HeadDim, class Format>
void run_decode_varlen_nhd_suite() {
  DecodeVarlenTestbed<HeadDim, Format> testbed;
  if constexpr (dtype::is_qbf16_kvfp8_mmabf16<Format>) {
    for (int group : {4, 8, 16, 32}) {
      testbed.run_case({"nhd_mixed_short_packed_padding", 2, group,
                       {1, 17, 31, 63, 64, 65, 127, 128, 1}, {1, 0, 3, 1, 3, 0, 3, 3, 0}, true});
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  for (int group : {8, 16}) {
    testbed.run_case({"nhd_single_page_positive_ragged", group == 8 ? 2 : 4, group,
                     {256, 1, 17, 63, 128, 255, 256}, {3, 0, 1, 3, 0, 3, 3}, true});
    if (::testing::Test::HasFatalFailure()) return;
    int const maximum = group == 8 ? 256 : 128;
    testbed.run_case({"nhd_perhead_single_page_bound", 2, group,
                     {maximum, 1}, {3, 0}, true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  testbed.run_case({"nhd_medium_kv64_multiple_pages", 4, 16,
                   {1, 127, 128, 129, 257, 511, 512, 65}, {1, 0, 1, 3, 0, 3, 3, 1}, true});
  if (::testing::Test::HasFatalFailure()) return;
  for (auto [name, heads, group] : {
      std::tuple{"nhd_gqa1_mixed", 2, 1}, {"nhd_gqa4_mixed", 4, 4},
      {"nhd_gqa8_mixed", 2, 8}, {"nhd_gqa13_mixed", 2, 13}, {"nhd_gqa16_mixed", 4, 16}}) {
    testbed.run_case({name, heads, group, {1, 127, 128, 129, 257, 1025}, {1, 0, 1, 3, 0, 1}, true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  for (int group : {8, 16}) {
    testbed.run_case({"nhd_long", 1, group, {12289, 4097}, {0, 1}, true});
    if (::testing::Test::HasFatalFailure()) return;
    for (int length : {16, 32, 64, 65}) {
      testbed.run_case({"nhd_short_boundaries", group == 8 ? 2 : 4, group,
                       {1, 2, length / 2 - 1, length / 2, length / 2 + 1, length - 1, length},
                       {1, 0, 0, 1, 3, 2, 3}, true});
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  for (int batch : {16, 17}) {
    testbed.run_case({"nhd_short_grid_boundary", 2, 8,
                     std::vector<int>(batch, 32), std::vector<int>(batch, 1), true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  for (int group : {8, 16}) {
    for (int batch : {17, 65}) {
      for (int length : {16, 32, 64, 65}) {
        std::vector<int> totals(batch), new_lengths(batch);
        for (int b = 0; b < batch; ++b) {
          int const total_pattern[] = {1, length / 2, length - 1, length};
          int const new_pattern[] = {1, 0, 2, 3};
          totals[b] = total_pattern[b % 4];
          new_lengths[b] = new_pattern[b % 4];
        }
        testbed.run_case({"nhd_large_grid_short_mixed", group == 8 ? 2 : 4, group,
                         totals, new_lengths, true});
        if (::testing::Test::HasFatalFailure()) return;
      }
    }
  }
  for (int group : {8, 16}) {
    for (int length : {1, 2, 8, 15, 16, 17}) {
      testbed.run_case({"nhd_tiny_grid_single", group == 8 ? 2 : 4, group,
                       {length}, {1}, true});
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  for (int batch : {2, 3}) {
    testbed.run_case({"nhd_tiny_grid_boundary", 2, 8,
                     std::vector<int>(batch, 16), std::vector<int>(batch, 1), true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  testbed.run_case({"nhd_tiny_grid_mixed", 2, 8, {1, 16}, {1, 1}, true});
  if (::testing::Test::HasFatalFailure()) return;
  testbed.run_case({"nhd_tiny_grid_mixed_new", 2, 8, {5, 16}, {0, 3}, true});
  if (::testing::Test::HasFatalFailure()) return;
  for (int group : {8, 16}) {
    for (int length : {31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513}) {
      testbed.run_case({"nhd_small_grid_boundaries", group == 8 ? 2 : 4, group,
                       {length}, {1}, true});
      if (::testing::Test::HasFatalFailure()) return;
    }
  }
  for (int length : {32, 64, 128, 256, 512}) {
    testbed.run_case({"nhd_small_grid_mixed", 2, 8, {length / 2 - 1, length}, {0, 3}, true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  for (int length : {128, 256}) {
    testbed.run_case({"nhd_small_grid_independent_maxima", 2, 8,
                     {length - 1, length}, {3, 0}, true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  for (int group : {8, 16}) {
    testbed.run_case({"nhd_small_grid_one_kv_head", 1, group, {1, 64, 127}, {1, 0, 3}, true});
    if (::testing::Test::HasFatalFailure()) return;
    testbed.run_case({"nhd_small_grid_four_requests", 1, group,
                     {17, 31, 63, 64}, {1, 0, 3, 1}, true});
    if (::testing::Test::HasFatalFailure()) return;
  }
  testbed.run_rejects_nhd_decode_arguments();
}

template <int HeadDim, class Format>
void run_decode_varlen_rejects_multi_token_query() {
  DecodeVarlenTestbed<HeadDim, Format>{}.run_rejects_multi_token_query();
}

} // namespace xe_fmha_decode_varlen_test
