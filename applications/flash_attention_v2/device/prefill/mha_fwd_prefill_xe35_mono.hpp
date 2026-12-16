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
/*! \file
    \brief Host-side eligibility, operation wrappers, tile configurations, and dispatch
    selectors for the Xe3p (CRI) monolithic vISA hdim128 prefill kernels (BF16 and FP8 E4M3).
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <cute/tensor.hpp>
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#include "cutlass/util/sycl_event_manager.hpp"
#endif

#include "mha_fwd_arguments.hpp"
#include "device/mha_fwd_dispatch.hpp"
#include "utils/mha_xe35_bf16_mono_isa.hpp"
#include "utils/mha_xe35_fp8_mono_isa.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace MHA_NAMESPACE::device {

namespace detail {

struct Xe35MonoBf16Tag {};
struct Xe35MonoFp8Tag {};

inline bool xe35_mono_shape_ok(FmhaFwdArguments const& a) {
  return a.head_size_qk == 128 && a.head_size_vo == 128 && a.batch > 0 &&
         a.num_heads_q > 0 && a.num_heads_kv > 0 && a.num_heads_q % a.num_heads_kv == 0 &&
         a.seq_len_qo > 2048 && a.seq_len_kv > 0 && a.seq_len_kv_cache >= 0 &&
         (!a.is_causal || a.seq_len_qo <= a.seq_len_kv || ((a.seq_len_qo - a.seq_len_kv) & 31) == 0);
}

inline int64_t xe35_mono_kv_rows(FmhaFwdArguments const& a, int64_t kv_total) {
  if (a.kv_pool_rows > 0) return a.kv_pool_rows;
  if (a.page_size > 0 && a.max_pages_per_seq > 0) return int64_t(a.max_pages_per_seq) * a.page_size;
  return kv_total;
}

template <class MonoTag>
struct Xe35MonoTraits;

template <>
struct Xe35MonoTraits<Xe35MonoBf16Tag> {
  static constexpr int kKvTileSize = 32;
  static constexpr int kMinPageSize = 32;
  static constexpr int64_t kQkvElemBytes = 2;
  static constexpr bool kFullFp8Qkv = false;
  static constexpr size_t kSlmBytesPerSg = 0;
  static constexpr char const* kVarLenRejectMsg =
      "Xe35 BF16 monolithic prefill does not support variable-length sequences";
  static constexpr char const* kInvalidArgsMsg =
      "Invalid arguments for Xe35 BF16 monolithic prefill";

  using Params = Xe35Bf16MonoParams;

  template <int NumSGs, bool PagedKV, bool FastExp>
  using Kernel = Xe35Bf16MonoKernel<NumSGs, PagedKV>;

  template <bool FastExp>
  static int patch_zebin(std::vector<uint8_t>& bin, char const* kernel_name) {
    return xe35_patch_zebin_bf16_emvec32(bin, kernel_name);
  }

  static Params make_params(FmhaFwdArguments const& args) {
    constexpr double kLog2e = 1.4426950408889634074;
    int const kv_total = args.seq_len_kv_cache + args.seq_len_kv;
    Params p{};
    p.q = static_cast<uint16_t const*>(args.q);
    p.k = static_cast<uint16_t const*>(args.k);
    p.v = static_cast<uint16_t const*>(args.v);
    p.o = static_cast<uint16_t*>(args.o);
    p.page_table = args.page_table;
    p.batch = args.batch;
    p.num_heads_q = args.num_heads_q;
    p.num_heads_kv = args.num_heads_kv;
    p.seq_len_qo = args.seq_len_qo;
    p.seq_len_kv_total = kv_total;
    p.seq_len_kv_cache = args.seq_len_kv_cache;
    p.kv_rows_surface = static_cast<int>(xe35_mono_kv_rows(args, kv_total));
    p.pitch_q_bytes = args.stride_q.seq * 2;
    p.pitch_k_bytes = args.stride_k.seq * 2;
    p.pitch_v_bytes = args.stride_v.seq * 2;
    p.pitch_o_bytes = args.stride_o.seq * 2;
    p.stride_q_head = args.stride_q.head;
    p.stride_q_batch = args.stride_q.batch;
    p.stride_k_head = args.stride_k.head;
    p.stride_k_batch = args.stride_k.batch;
    p.stride_v_head = args.stride_v.head;
    p.stride_v_batch = args.stride_v.batch;
    p.stride_o_head = args.stride_o.head;
    p.stride_o_batch = args.stride_o.batch;
    p.page_size = args.page_size;
    p.max_pages_per_seq = args.max_pages_per_seq;
    p.softmax_scale_log2 = static_cast<float>(double(args.softmax_scale) * kLog2e);
    p.is_causal = args.is_causal ? 1 : 0;
    return p;
  }

  static void update_params(Params& p, FmhaFwdArguments const& args) {
    p.q = static_cast<uint16_t const*>(args.q);
    p.k = static_cast<uint16_t const*>(args.k);
    p.v = static_cast<uint16_t const*>(args.v);
    p.o = static_cast<uint16_t*>(args.o);
    p.page_table = args.page_table;
  }
};

template <>
struct Xe35MonoTraits<Xe35MonoFp8Tag> {
  static constexpr int kKvTileSize = 64;
  static constexpr int kMinPageSize = 64;
  static constexpr int64_t kQkvElemBytes = 1;
  static constexpr bool kFullFp8Qkv = true;
  static constexpr size_t kSlmBytesPerSg = 2048;
  static constexpr char const* kVarLenRejectMsg =
      "Xe35 FP8 monolithic prefill does not support variable-length sequences";
  static constexpr char const* kInvalidArgsMsg =
      "Invalid arguments for Xe35 FP8 monolithic prefill";

  using Params = Xe35Fp8MonoParams;

  template <int NumSGs, bool PagedKV, bool FastExp>
  using Kernel = Xe35Fp8MonoKernel<NumSGs, PagedKV, FastExp>;

  template <bool FastExp>
  static int patch_zebin(std::vector<uint8_t>& bin, char const* kernel_name) {
    return FastExp ? xe35_patch_zebin_acc_atomic(bin, kernel_name)
                   : xe35_patch_zebin_math_emvec(bin, kernel_name);
  }

  static Params make_params(FmhaFwdArguments const& args) {
    constexpr double kLog2e = 1.4426950408889634074;
    int const kv_total = args.seq_len_kv_cache + args.seq_len_kv;
    Params p{};
    p.q = static_cast<uint8_t const*>(args.q);
    p.k = static_cast<uint8_t const*>(args.k);
    p.v = static_cast<uint8_t const*>(args.v);
    p.o = static_cast<uint16_t*>(args.o);
    p.descale_q = args.descale_q;
    p.descale_k = args.descale_k;
    p.descale_v = args.descale_v;
    p.page_table = args.page_table;
    p.batch = args.batch;
    p.num_heads_q = args.num_heads_q;
    p.num_heads_kv = args.num_heads_kv;
    p.seq_len_qo = args.seq_len_qo;
    p.seq_len_kv_total = kv_total;
    p.seq_len_kv_cache = args.seq_len_kv_cache;
    p.kv_rows_surface = static_cast<int>(xe35_mono_kv_rows(args, kv_total));
    p.pitch_q = args.stride_q.seq;
    p.pitch_k = args.stride_k.seq;
    p.pitch_v = args.stride_v.seq;
    p.pitch_o_bytes = args.stride_o.seq * 2;
    p.stride_q_head = args.stride_q.head;
    p.stride_q_batch = args.stride_q.batch;
    p.stride_k_head = args.stride_k.head;
    p.stride_k_batch = args.stride_k.batch;
    p.stride_v_head = args.stride_v.head;
    p.stride_v_batch = args.stride_v.batch;
    p.stride_o_head = args.stride_o.head;
    p.stride_o_batch = args.stride_o.batch;
    p.page_size = args.page_size;
    p.max_pages_per_seq = args.max_pages_per_seq;
    p.softmax_scale_log2 = static_cast<float>(double(args.softmax_scale) * kLog2e);
    p.is_causal = args.is_causal ? 1 : 0;
    return p;
  }

  static void update_params(Params& p, FmhaFwdArguments const& args) {
    p.q = static_cast<uint8_t const*>(args.q);
    p.k = static_cast<uint8_t const*>(args.k);
    p.v = static_cast<uint8_t const*>(args.v);
    p.o = static_cast<uint16_t*>(args.o);
    p.descale_q = args.descale_q;
    p.descale_k = args.descale_k;
    p.descale_v = args.descale_v;
    p.page_table = args.page_table;
  }
};

template <class MonoTag>
inline bool xe35_mono_can_implement(FmhaFwdArguments const& args) {
  using Traits = Xe35MonoTraits<MonoTag>;
  if (!xe35_mono_shape_ok(args) || args.queue == nullptr || args.q == nullptr ||
      args.k == nullptr || args.v == nullptr || args.o == nullptr) {
    return false;
  }
  if (args.page_size < 0 || args.kv_pool_rows < 0 ||
      (args.kv_pool_rows > 0 && args.page_table == nullptr)) {
    return false;
  }
  int64_t const kv_total = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
  if (args.page_table != nullptr &&
      (args.page_size < Traits::kMinPageSize || (args.page_size & (args.page_size - 1)) != 0 ||
       args.max_pages_per_seq <= 0 ||
       kv_total > int64_t(args.max_pages_per_seq) * args.page_size)) {
    return false;
  }
  if (args.stride_q.seq < 128 || args.stride_k.seq < 128 ||
      args.stride_v.seq < 128 || args.stride_o.seq < 128) {
    return false;
  }
  constexpr int64_t kB = Traits::kQkvElemBytes;
  if (((int64_t(args.stride_q.seq) * kB) & 15) != 0 ||
      ((int64_t(args.stride_k.seq) * kB) & 15) != 0 ||
      ((int64_t(args.stride_v.seq) * kB) & 15) != 0 ||
      ((int64_t(args.stride_o.seq) * 2) & 15) != 0) {
    return false;
  }
  if ((reinterpret_cast<uintptr_t>(args.q) & 63) != 0 ||
      (reinterpret_cast<uintptr_t>(args.k) & 63) != 0 ||
      (reinterpret_cast<uintptr_t>(args.v) & 63) != 0 ||
      (reinterpret_cast<uintptr_t>(args.o) & 63) != 0) {
    return false;
  }
  if ((args.num_heads_q > 1 && (((int64_t(args.stride_q.head) * kB) & 63) != 0 ||
                                ((int64_t(args.stride_o.head) * 2) & 63) != 0)) ||
      (args.num_heads_kv > 1 && (((int64_t(args.stride_k.head) * kB) & 63) != 0 ||
                                 ((int64_t(args.stride_v.head) * kB) & 63) != 0)) ||
      (args.batch > 1 && (((int64_t(args.stride_q.batch) * kB) & 63) != 0 ||
                          ((int64_t(args.stride_k.batch) * kB) & 63) != 0 ||
                          ((int64_t(args.stride_v.batch) * kB) & 63) != 0 ||
                          ((int64_t(args.stride_o.batch) * 2) & 63) != 0))) {
    return false;
  }
  constexpr int64_t kMax2D = (1LL << 24) - 1;
  int64_t const kv_rows = xe35_mono_kv_rows(args, kv_total);
  if (kv_rows <= 0 || kv_rows > kMax2D || args.seq_len_qo > kMax2D ||
      int64_t(args.stride_q.seq) * kB > kMax2D ||
      int64_t(args.stride_k.seq) * kB > kMax2D ||
      int64_t(args.stride_v.seq) * kB > kMax2D ||
      int64_t(args.stride_o.seq) * 2 > kMax2D) {
    return false;
  }
  return true;
}

template <class MonoTag>
inline bool xe35_mono_eligible(FmhaFwdArguments const& args) {
  using Traits = Xe35MonoTraits<MonoTag>;
  if (args.q != nullptr) {
    return xe35_mono_can_implement<MonoTag>(args);
  }
  return xe35_mono_shape_ok(args) &&
         (args.page_size == 0 ||
          (args.page_size >= Traits::kMinPageSize &&
           (args.page_size & (args.page_size - 1)) == 0));
}

template <class MonoTag, int NumSGs, bool PagedKV, bool FastExp = false>
class Xe35MonoOperation final : public FmhaFwdOperation {
  using Traits = Xe35MonoTraits<MonoTag>;
  using KernelT = typename Traits::template Kernel<NumSGs, PagedKV, FastExp>;
  using ParamsT = typename Traits::Params;

public:
  explicit Xe35MonoOperation(FmhaFwdArguments const& args)
      : queue_(*args.queue), params_(Traits::make_params(args)) {
    patched_kernel_ = get_cached_patched_kernel<KernelT>(
        queue_, [](std::vector<uint8_t>& bin, char const* kernel_name) {
          return Traits::template patch_zebin<FastExp>(bin, kernel_name);
        });
  }

  void update(FmhaFwdArguments const& args) override {
    Traits::update_params(params_, args);
  }

  void run() override {
    constexpr int kBlkQ = NumSGs * 32;
    size_t const wg_q = size_t((params_.seq_len_qo + kBlkQ - 1) / kBlkQ);
    size_t const wg_bh = size_t(params_.batch) * size_t(params_.num_heads_q);
    sycl::nd_range<3> const nd({wg_q, wg_bh, size_t(NumSGs * 16)},
                               {1, 1, size_t(NumSGs * 16)});
    auto ev = queue_.submit([&](sycl::handler& h) {
      if constexpr (Traits::kSlmBytesPerSg > 0) {
        sycl::local_accessor<uint8_t, 1> slm(size_t(NumSGs) * Traits::kSlmBytesPerSg, h);
        if (patched_kernel_ != nullptr) {
          h.set_args(params_, slm);
          h.parallel_for(nd, *patched_kernel_);
        } else {
          h.parallel_for(nd, KernelT{params_, slm});
        }
      } else {
        if (patched_kernel_ != nullptr) {
          h.set_args(params_);
          h.parallel_for(nd, *patched_kernel_);
        } else {
          h.parallel_for(nd, KernelT{params_});
        }
      }
    });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
    EventManager::getInstance().addEvent(ev);
#else
    (void)ev;
#endif
  }

private:
  sycl::queue queue_;
  ParamsT params_;
  sycl::kernel const* patched_kernel_ = nullptr;
};

template <class MonoTag, int NumSGs>
struct XeFmhaFwdMonoConfig {
  using TileConfiguration = XeFmhaFwdMonoConfig;
  using MonoTraits = Xe35MonoTraits<MonoTag>;
  static constexpr int kKvTileSize = MonoTraits::kKvTileSize;
  static constexpr bool kDisableGqaKVPrefetch = true;
  static constexpr bool kKvDequantEnabled = false;
  static constexpr bool kKvDequantOnly = false;
  static constexpr bool kFullFp8Qkv = MonoTraits::kFullFp8Qkv;
  struct Traits {
    static constexpr bool kGqaFusion = false;
  };

  template <bool isVarLen, class Scheduler, bool DisableGqaKVPrefetch = true,
            bool BlhdLayout = false, bool PagedKVOnly = false,
            bool DisableSplitKVPrefetch = false, bool DecodeVarLen = false,
            bool FastExp = false>
  static cutlass::Status make_operation(FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation) {
    if constexpr (isVarLen) {
      return fmha_reject(args, MonoTraits::kVarLenRejectMsg,
                         cutlass::Status::kErrorNotSupported);
    }
    if constexpr (PagedKVOnly) {
      if (args.page_table == nullptr) {
        return fmha_reject(args,
                           "This entry point is built for paged KV only and needs a page table",
                           cutlass::Status::kErrorNotSupported);
      }
    }
    if (!xe35_mono_can_implement<MonoTag>(args)) {
      return fmha_reject(args, MonoTraits::kInvalidArgsMsg);
    }
    if constexpr (PagedKVOnly) {
      operation = std::make_unique<Xe35MonoOperation<MonoTag, NumSGs, true, FastExp>>(args);
    } else if (args.page_size > 0 && args.page_table != nullptr) {
      operation = std::make_unique<Xe35MonoOperation<MonoTag, NumSGs, true, FastExp>>(args);
    } else {
      operation = std::make_unique<Xe35MonoOperation<MonoTag, NumSGs, false, FastExp>>(args);
    }
    return cutlass::Status::kSuccess;
  }
};

template <int NumSGs>
using XeFmhaFwdBf16MonoConfig = XeFmhaFwdMonoConfig<Xe35MonoBf16Tag, NumSGs>;

template <int NumSGs>
using XeFmhaFwdFp8MonoConfig = XeFmhaFwdMonoConfig<Xe35MonoFp8Tag, NumSGs>;

// Monolithic Q-tile selector for BF16 hdim128 prefill (returns 0, 512, or 1024).
// Targets doubled-DPAS-rate Xe3p parts; on half-rate parts the standard 256-GRF tile
// already saturates BF16 DPAS throughput.
inline int xe35_bf16_mono_tile_rows(FmhaFwdArguments const& args, int num_xe_cores) {
  if (!cute::is_cri_sku1(*args.queue) || !xe35_mono_eligible<Xe35MonoBf16Tag>(args)) {
    return 0;
  }
  int64_t const heads = int64_t(args.batch) * args.num_heads_q;
  int64_t const total_wgs_512 = int64_t(cute::ceil_div(args.seq_len_qo, 512)) * heads;
  if (args.is_causal) {
    bool const causal_wave_ok = total_wgs_512 >= 3 * num_xe_cores ||
        (total_wgs_512 >= 2 * num_xe_cores && args.seq_len_kv_cache >= 2 * args.seq_len_qo);
    return causal_wave_ok ? 512 : 0;
  }
  int64_t const kv_total = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
  int64_t const total_wgs_1024 = int64_t(cute::ceil_div(args.seq_len_qo, 1024)) * heads;
  bool const contiguous = (args.page_size == 0 || args.page_table == nullptr);
  if (contiguous && kv_total >= 32768 && total_wgs_1024 >= num_xe_cores) {
    return 1024;
  }
  return 512;
}

// Monolithic Q-tile selector for FP8 E4M3 hdim128 prefill (returns 0, 512, or 1024).
inline int xe35_fp8_mono_tile_rows(FmhaFwdArguments const& args, int num_xe_cores) {
  if (!xe35_mono_eligible<Xe35MonoFp8Tag>(args)) {
    return 0;
  }
  int64_t const heads = int64_t(args.batch) * args.num_heads_q;
  int64_t const kv_total = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
  int64_t const total_wgs_512 = int64_t(cute::ceil_div(args.seq_len_qo, 512)) * heads;
  int64_t const total_wgs_1024 = int64_t(cute::ceil_div(args.seq_len_qo, 1024)) * heads;
  if (args.is_causal) {
    bool const causal_wave_ok = total_wgs_512 >= 3 * num_xe_cores ||
        (total_wgs_512 >= 2 * num_xe_cores && args.seq_len_kv_cache >= 2 * args.seq_len_qo);
    if (!causal_wave_ok) {
      return 0;
    }
    if ((args.seq_len_qo >= 32768 || kv_total >= 32768) && total_wgs_1024 >= 2 * num_xe_cores) {
      return 1024;
    }
    return 512;
  }
  if (total_wgs_512 < 2 * num_xe_cores) {
    return 0;
  }
  if (total_wgs_1024 >= num_xe_cores &&
      (kv_total >= 32768 || (total_wgs_512 % (2 * num_xe_cores)) != 0)) {
    return 1024;
  }
  return 512;
}

} // namespace detail

} // namespace MHA_NAMESPACE::device

#endif // INTEL_TARGET_XE35
