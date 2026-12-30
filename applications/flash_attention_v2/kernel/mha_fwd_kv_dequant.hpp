/****************************************************************************************************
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
 ***************************************************************************************************/
// Streaming FP8/MXFP8 K/V conversion to 16-bit (FP16 or BF16), optionally folding E8M0 block scales.
#pragma once

#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/float8.h"
#include "cute/arch/reorder_xe.hpp"
#include "cutlass/util/sycl_event_manager.hpp"
#include "mha_fwd_arguments.hpp"

namespace MHA_NAMESPACE::kernel {

#if INTEL_TARGET_XE35
struct FmhaKvDequantParams {
  struct Stride32 {
    int seq = 0;
    int head = 0;
    int batch = 0;
  };
  uint8_t const* k;
  uint8_t const* v;
  uint16_t* out_k;
  uint16_t* out_v;
  Stride32 stride_k, stride_v;
  int const* pages;
  int* out_pages;
  uint8_t const* scale_k;
  uint8_t const* scale_v;
  int const* cu_seqlens_kv = nullptr;
  int const* cu_seqlens_kv_cache = nullptr;
  int* pages_before = nullptr;
  int batch, heads, length, dim_k, dim_v;
  int rows, page_size, max_pages, pool_rows, source_scale_rows;
  bool kv_nhd = false;
};

template <class ElementOut, bool ApplyBlockScale = false>
inline sycl::event fmha_launch_kv_dequant(sycl::queue& queue, FmhaKvDequantParams p) {
  static_assert(std::is_same_v<ElementOut, cutlass::half_t> ||
                    std::is_same_v<ElementOut, cutlass::bfloat16_t>,
                "KV dequantization outputs half_t or bfloat16_t");
  static_assert(!ApplyBlockScale || std::is_same_v<ElementOut, cutlass::half_t>,
                "MX block-scale folding in KV dequantization outputs half_t");
  // Output is HND: dense [batch, heads, padded rows, dim], or [heads, compact pool rows, dim].
  // One work-item converts 16 contiguous values; the same native conversion as the mainloop
  // preserves E4M3 encodings, including signed zero and NaN handling.
  // Partition K and V into separate workgroups per head so K/V control flow and scale loads
  // are uniform across every subgroup and consecutive rows coalesce scale_k / reuse scale_v.
  constexpr uint32_t kWorkgroupSize = 128;
  uint32_t const chunks_k = static_cast<uint32_t>(p.dim_k / 16);
  uint32_t const chunks_v = static_cast<uint32_t>(p.dim_v / 16);
  uint32_t const total_k = static_cast<uint32_t>(p.rows) * chunks_k;
  uint32_t const total_v = static_cast<uint32_t>(p.rows) * chunks_v;
  uint32_t const wg_k = (total_k + kWorkgroupSize - 1) / kWorkgroupSize;
  uint32_t const wg_v = (total_v + kWorkgroupSize - 1) / kWorkgroupSize;
  int const groups_k = (p.dim_k + 31) / 32;
  int const scale_groups_v = p.source_scale_rows / 32;
  int const sequence_rows = p.pages != nullptr ? p.max_pages * p.page_size : p.rows / p.batch;
  bool const power_of_two_page = (p.page_size > 0) && ((p.page_size & (p.page_size - 1)) == 0);
  int page_shift = 0;
  for (int s = p.page_size; power_of_two_page && s > 1; s >>= 1) {
    ++page_shift;
  }
  int const page_mask = p.page_size - 1;
  bool const launch_prefix = p.cu_seqlens_kv != nullptr
      && !(p.pages != nullptr && p.pool_rows > 0)
      && p.batch > 1 && p.pages_before != nullptr;
  sycl::event prefix_event;
  if (launch_prefix) {
    // Compute per-request page offsets once so conversion work-items read them in O(1).
    prefix_event = queue.parallel_for(
        sycl::nd_range<1>({16}, {16}),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
      auto sg = item.get_sub_group();
      int const lane = static_cast<int>(sg.get_local_linear_id());
      int running = 0;
      for (int base = 0; base < p.batch; base += 16) {
        int const idx = base + lane;
        int pages = 0;
        if (idx < p.batch) {
          int const li = (p.cu_seqlens_kv[idx + 1] - p.cu_seqlens_kv[idx])
              + (p.cu_seqlens_kv_cache != nullptr
                 ? (p.cu_seqlens_kv_cache[idx + 1] - p.cu_seqlens_kv_cache[idx]) : 0);
          pages = power_of_two_page
              ? ((li >> page_shift) + int((li & page_mask) != 0))
              : ((li + p.page_size - 1) / p.page_size);
        }
        int const offset = running + sycl::exclusive_scan_over_group(sg, pages, 0, sycl::plus<int>{});
        if (idx < p.batch) {
          p.pages_before[idx] = offset;
        }
        running = sycl::group_broadcast(sg, offset + pages, 15);
      }
    });
  }
  auto range = sycl::nd_range<2>({static_cast<std::size_t>(p.heads),
                                  static_cast<std::size_t>(wg_k + wg_v) * kWorkgroupSize},
                                 {1, kWorkgroupSize});
  auto conversion_kernel = [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
    int const head = static_cast<int>(item.get_group(0));
    uint32_t const wg = static_cast<uint32_t>(item.get_group(1));
    bool const is_k = wg < wg_k;
    uint32_t const local_wg = is_k ? wg : (wg - wg_k);
    uint32_t const linear = local_wg * kWorkgroupSize + static_cast<uint32_t>(item.get_local_id(1));
    uint32_t const chunks = is_k ? chunks_k : chunks_v;
    uint32_t const total = is_k ? total_k : total_v;
    bool const in_bounds = linear < total;
    uint32_t const safe_linear = in_bounds ? linear : 0u;
    int const row = static_cast<int>(safe_linear / chunks);
    int const chunk = static_cast<int>(safe_linear - static_cast<uint32_t>(row) * chunks);
    int const dim = is_k ? p.dim_k : p.dim_v;
    int const col = chunk * 16;
    bool const paged = p.pages != nullptr;
    bool const varlen = p.cu_seqlens_kv != nullptr;
    int const b = p.batch == 1 ? 0 : row / sequence_rows;
    int const local_row = p.batch == 1 ? row : row - b * sequence_rows;
    int seq_len_b = p.length;
    int64_t rows_before_batch = 0;
    int seq_kv_rows = p.pool_rows;
    if (varlen) {
      seq_len_b = (p.cu_seqlens_kv[b + 1] - p.cu_seqlens_kv[b])
          + (p.cu_seqlens_kv_cache != nullptr
             ? (p.cu_seqlens_kv_cache[b + 1] - p.cu_seqlens_kv_cache[b]) : 0);
      if (!(paged && p.pool_rows > 0)) {
        int pages_before = 0;
        if (p.batch > 1) {
          if (p.pages_before != nullptr) {
            pages_before = p.pages_before[b];
          } else {
            for (int i = 0; i < b; ++i) {
              int const li = (p.cu_seqlens_kv[i + 1] - p.cu_seqlens_kv[i])
                  + (p.cu_seqlens_kv_cache != nullptr
                     ? (p.cu_seqlens_kv_cache[i + 1] - p.cu_seqlens_kv_cache[i]) : 0);
              pages_before += power_of_two_page
                  ? ((li >> page_shift) + int((li & page_mask) != 0))
                  : ((li + p.page_size - 1) / p.page_size);
            }
          }
        }
        rows_before_batch = int64_t(pages_before) * p.page_size;
        int const seq_pages = power_of_two_page
            ? ((seq_len_b >> page_shift) + int((seq_len_b & page_mask) != 0))
            : ((seq_len_b + p.page_size - 1) / p.page_size);
        seq_kv_rows = seq_pages * p.page_size;
      }
    }
    int physical_row = local_row;
    bool const valid = in_bounds && local_row < seq_len_b;
    if (paged && valid) {
      int const j = local_row / p.page_size;
      physical_row = p.pages[b * p.max_pages + j] * p.page_size + local_row - j * p.page_size;
    }
    if (paged && in_bounds && is_k && head == 0 && chunk == 0 && local_row % p.page_size == 0) {
      p.out_pages[b * p.max_pages + local_row / p.page_size] = row / p.page_size;
    }
    auto stride = is_k ? p.stride_k : p.stride_v;
    auto src = is_k ? p.k : p.v;
    auto dst = is_k ? p.out_k : p.out_v;
    int const src_batch = paged && p.pool_rows > 0 ? 0 : b;
    std::size_t src_offset;
    std::size_t dst_offset;
    bool store_out = in_bounds;
    if (varlen) {
      if (p.kv_nhd) {
        src_offset = std::size_t(rows_before_batch + physical_row) * stride.seq
            + std::size_t(head) * stride.head + col;
      } else {
        src_offset = (std::size_t(rows_before_batch) * p.heads
            + std::size_t(head) * seq_kv_rows + physical_row) * dim + col;
      }
      if (paged) {
        dst_offset = (std::size_t(head) * p.rows + row) * dim + col;
      } else {
        store_out = in_bounds && local_row < seq_kv_rows;
        dst_offset = (std::size_t(rows_before_batch) * p.heads
            + std::size_t(head) * seq_kv_rows + local_row) * dim + col;
      }
    } else {
      src_offset = std::size_t(src_batch) * stride.batch
          + std::size_t(head) * stride.head + std::size_t(physical_row) * stride.seq + col;
      dst_offset = paged
          ? (std::size_t(head) * p.rows + row) * dim + col
          : ((std::size_t(b) * p.heads + head) * sequence_rows + local_row) * dim + col;
    }
    sycl::uchar16 bytes(0);
    // Keep E8M0 identity (127 -> 1.0f) for padded rows so conversion runs uniformly across lanes.
    uint8_t k_scale_byte = 127;
    sycl::uchar16 v_scales(127);
    if (valid) {
      bytes.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
          sycl::access::decorated::no>(src + src_offset));
      if constexpr (ApplyBlockScale) {
        int const scale_rows_b = varlen ? ((seq_kv_rows + 63) / 64) * 64 : p.source_scale_rows;
        int const scale_groups_v_b = varlen ? (scale_rows_b / 32) : scale_groups_v;
        if (is_k) {
          // 16 contiguous elements at a 16-aligned column share one 32-element group.
          std::size_t const sk_offset = varlen
              ? std::size_t(rows_before_batch) * p.heads * groups_k
                  + (std::size_t(head) * groups_k + col / 32) * scale_rows_b + physical_row
              : ((std::size_t(src_batch) * p.heads + head) * groups_k + col / 32)
                  * p.source_scale_rows + physical_row;
          k_scale_byte = p.scale_k[sk_offset];
        } else {
          std::size_t const sv_offset = varlen
              ? std::size_t(p.heads) * p.dim_v * ((rows_before_batch + 31) / 32)
                  + (std::size_t(head) * scale_groups_v_b + physical_row / 32) * p.dim_v + col
              : ((std::size_t(src_batch) * p.heads + head) * scale_groups_v + physical_row / 32)
                  * p.dim_v + col;
          v_scales.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
              sycl::access::decorated::no>(p.scale_v + sv_offset));
        }
      }
    }
    sycl::ushort16 out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 4; ++i) {
      cute::intel::uchar4 packed;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) packed[j] = bytes[4 * i + j];
      cute::intel::ushort4 converted;
      cute::Xe_Reorder<cute::ReorderKind::UU, cutlass::float_e4m3_t, ElementOut>::reorder(packed, converted);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 4; ++j) out[4 * i + j] = converted[j];
    }
    if constexpr (ApplyBlockScale) {
      auto e8m0_to_float = [](uint32_t s) -> float {
        uint32_t const bits =
            s == 0u ? 0x00400000u : (s == 0xFFu ? 0x7FC00000u : (s << 23));
        return sycl::bit_cast<float>(bits);
      };
      if (is_k) {
        float const k_scale = e8m0_to_float(k_scale_byte);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 16; ++i) {
          sycl::half const val = sycl::bit_cast<sycl::half>(out[i]);
          sycl::half const scaled = static_cast<sycl::half>(static_cast<float>(val) * k_scale);
          out[i] = sycl::bit_cast<uint16_t>(scaled);
        }
      } else {
        sycl::uint4 const v_words = sycl::bit_cast<sycl::uint4>(v_scales);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          uint32_t const word = v_words[i];
          CUTLASS_PRAGMA_UNROLL
          for (int j = 0; j < 4; ++j) {
            float const scale = e8m0_to_float((word >> (8 * j)) & 0xFFu);
            sycl::half const val = sycl::bit_cast<sycl::half>(out[4 * i + j]);
            sycl::half const scaled = static_cast<sycl::half>(static_cast<float>(val) * scale);
            out[4 * i + j] = sycl::bit_cast<uint16_t>(scaled);
          }
        }
      }
    }
    if (store_out) {
      out.store(0, sycl::address_space_cast<sycl::access::address_space::global_space,
          sycl::access::decorated::no>(dst + dst_offset));
    }
  };
  auto event = queue.submit([&](sycl::handler& h) {
    if (launch_prefix && !queue.is_in_order()) {
      h.depends_on(prefix_event);
    }
    h.parallel_for(range, conversion_kernel);
  });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  if (launch_prefix) {
    EventManager::getInstance().addEvent(prefix_event);
  }
  EventManager::getInstance().addEvent(event);
#endif
  return event;
}
#endif
} // namespace MHA_NAMESPACE::kernel
