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
    \brief Flash Attention V2 single-kernel Prefill + Decode (PD-mixed) device layer:
    validation, schedule/backend selection, prepared operation wrappers, and
    xe_fmha_fwd_pd_mixed_base<HeadDim>() for FP8 E4M3 (d=128) and BF16 (d=128, d=256).
*/
#pragma once

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>

#include <cute/tensor.hpp>
#include "cutlass/cutlass.h"
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
#include "cutlass/util/sycl_event_manager.hpp"
#endif

#include "mha_fwd_arguments.hpp"
#include "device/mha_fwd_dispatch.hpp"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35
#include "device/prefill/mha_fwd_prefill_xe35_mono.hpp"
#include "kernel/mha_fwd_pd_mixed_kernel.hpp"
#endif

namespace MHA_NAMESPACE::device {

namespace detail {

// Prepared single-kernel operation. Counters and optional split-KV storage belong to the in-order queue.
class FmhaFwdPdMixedOperation {
public:
  virtual ~FmhaFwdPdMixedOperation() = default;

  // Rebinds Q/K/V/O, descales, cu_seqlens and page_table pointers for both prefill and decode.
  // All shapes, strides, page sizes and schedule options must match those passed to prepare().
  virtual void update(FmhaFwdPdMixedArguments const& args) = 0;

  // Enqueues the single unified PD-mixed kernel on the prepared queue.
  virtual void run() = 0;

  // Enqueues the single unified PD-mixed kernel and returns its SYCL event.
  virtual sycl::event run_async() = 0;

  // Diagnostic metadata describing the resolved schedule, WG subgroup count, and prefill engine.
  virtual FmhaPdMixedSchedule resolved_schedule() const = 0;
  virtual int num_subgroups() const = 0;
  virtual bool uses_mono_prefill() const = 0;
  virtual bool uses_patched_zebin() const = 0;
};

inline cutlass::Status fmha_pd_mixed_reject(
    FmhaFwdPdMixedArguments const& args,
    std::string const& reason,
    cutlass::Status status = cutlass::Status::kErrorInvalidProblem) {
  std::string* sink = args.error_message != nullptr
      ? args.error_message
      : (args.prefill.error_message != nullptr ? args.prefill.error_message
                                               : args.decode.error_message);
  if (sink != nullptr) {
    *sink = reason;
  }
  std::cerr << reason << std::endl;
  return status;
}

inline sycl::queue* fmha_pd_mixed_queue(FmhaFwdPdMixedArguments const& args) {
  return args.prefill.queue != nullptr ? args.prefill.queue : args.decode.queue;
}

inline bool fmha_pd_mixed_is_fp8_e4m3(FmhaFwdArguments const& a) {
  if (!a.mma_dtype.empty() && a.mma_dtype != "fp8_e4m3" && a.mma_dtype != "fp8") {
    return false;
  }
  bool const q_ok = a.dtype_q.empty() || a.dtype_q == "fp8_e4m3";
  bool const kv_ok = a.dtype_kv.empty() || a.dtype_kv == "fp8_e4m3";
  return q_ok && kv_ok;
}

inline bool fmha_pd_mixed_is_bf16(FmhaFwdArguments const& a) {
  if (!a.mma_dtype.empty() && a.mma_dtype != "bf16" && a.mma_dtype != "bfloat16") {
    return false;
  }
  bool const q_ok = (a.dtype_q == "bf16" || a.dtype_q == "bfloat16");
  bool const kv_ok = a.dtype_kv.empty() || a.dtype_kv == "bf16" || a.dtype_kv == "bfloat16";
  return q_ok && kv_ok;
}

struct PdMixedLaunchPlan {
  FmhaPdMixedSchedule schedule = FmhaPdMixedSchedule::kStealDecodeToPrefill;
  int num_wgs = 128;
  int role_mod = 4;
  int role_decode_count = 1;
  bool allow_steal = true;
  bool allow_p_steal_d = false;
};

inline PdMixedLaunchPlan resolve_pd_mixed_schedule(
    FmhaFwdPdMixedArguments const& args, int sm_count, int num_sgs = 8) {
  int const cores = std::max(1, sm_count);
  int64_t const p_total_q =
      int64_t(args.prefill.batch) * args.prefill.num_heads_q * args.prefill.seq_len_qo;
  int64_t const d_units = int64_t(args.decode.batch) * args.decode.num_heads_kv;

  // 16-SG/WG (BF16 d=128/d=256 Mono) reaches 100% occupancy at 2 WGs/XeCore (64 WGs on SKU1).
  if (num_sgs >= 16) {
    PdMixedLaunchPlan plan{};
    FmhaPdMixedSchedule sched = args.schedule;
    if (sched == FmhaPdMixedSchedule::kAutomatic) {
      sched = (args.prefill.seq_len_qo >= 2048)
          ? FmhaPdMixedSchedule::kStealDecodeToPrefill
          : FmhaPdMixedSchedule::kStealBidirectional;
    }
    plan.schedule = sched;
    plan.num_wgs = 2 * cores;
    plan.role_decode_count = 1;
    if (sched == FmhaPdMixedSchedule::kStaticBalanced ||
        sched == FmhaPdMixedSchedule::kStaticPrefillHeavy) {
      plan.role_mod = 2;
      plan.allow_steal = false;
      plan.allow_p_steal_d = false;
    } else if (sched == FmhaPdMixedSchedule::kStealDecodeToPrefill) {
      plan.role_mod = 4;
      plan.allow_steal = true;
      plan.allow_p_steal_d = false;
    } else {
      plan.role_mod = 2;
      plan.allow_steal = true;
      plan.allow_p_steal_d = true;
    }
    return plan;
  }

  FmhaPdMixedSchedule sched = args.schedule;
  if (sched == FmhaPdMixedSchedule::kAutomatic) {
    bool const long_prefill =
        (args.prefill.seq_len_qo > 2048) || (p_total_q >= 1536LL * cores);
    if (long_prefill) {
      sched = (d_units < cores) ? FmhaPdMixedSchedule::kStealBidirectional
                                : FmhaPdMixedSchedule::kStealDecodeToPrefill;
    } else {
      sched = (d_units >= 4LL * cores) ? FmhaPdMixedSchedule::kStaticBalanced
                                       : FmhaPdMixedSchedule::kStaticPrefillHeavy;
    }
  }

  PdMixedLaunchPlan plan{};
  plan.schedule = sched;
  switch (sched) {
    case FmhaPdMixedSchedule::kStaticSplitKV:
      plan.allow_steal = false;
      break;
    case FmhaPdMixedSchedule::kStaticBalanced:
      plan.num_wgs = 2 * cores;
      plan.role_mod = 2;
      plan.role_decode_count = 1;
      plan.allow_steal = false;
      plan.allow_p_steal_d = false;
      break;
    case FmhaPdMixedSchedule::kStaticPrefillHeavy:
      plan.num_wgs = 3 * cores;
      plan.role_mod = 3;
      plan.role_decode_count = 1;
      plan.allow_steal = false;
      plan.allow_p_steal_d = false;
      break;
    case FmhaPdMixedSchedule::kStealBidirectional:
      plan.num_wgs = 4 * cores;
      plan.role_mod = 2;
      plan.role_decode_count = 1;
      plan.allow_steal = true;
      plan.allow_p_steal_d = true;
      break;
    case FmhaPdMixedSchedule::kStealDecodeToPrefill:
    case FmhaPdMixedSchedule::kAutomatic:
    default:
      plan.schedule = FmhaPdMixedSchedule::kStealDecodeToPrefill;
      plan.num_wgs = 4 * cores;
      plan.role_mod = 4;
      plan.role_decode_count = 1;
      plan.allow_steal = true;
      plan.allow_p_steal_d = false;
      break;
  }
  return plan;
}

#if INTEL_TARGET_XE35

template <int HeadDim, class ElementQKV>
struct PdMixedMonoTagHelper;

template <>
struct PdMixedMonoTagHelper<128, cutlass::float_e4m3_t> { using Tag = Xe35MonoFp8Tag; };

template <>
struct PdMixedMonoTagHelper<128, cutlass::bfloat16_t> { using Tag = Xe35MonoBf16Tag; };

template <>
struct PdMixedMonoTagHelper<256, cutlass::bfloat16_t> { using Tag = Xe35MonoBf16D256Tag; };

inline bool pd_mixed_d256_split_kv(FmhaFwdPdMixedArguments const& args, int sm_count) {
  using Split = MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256SplitTypes;
  auto const& prefill = args.prefill;
  auto const& decode = args.decode;
  if (prefill.seq_len_qo <= 0 || prefill.seq_len_qo >= 2048) {
    return false;
  }
  int64_t const d_units = int64_t(decode.batch) * decode.num_heads_kv;
  int64_t const kv_rows = int64_t(decode.seq_len_kv_cache) + decode.seq_len_kv;
  constexpr int tile_rows = Split::kNumSGs * Xe35MonoTraits<Xe35MonoBf16D256Tag>::kQPerSg;
  int const q_tiles = cute::ceil_div(prefill.seq_len_qo, tile_rows);
  return (args.schedule == FmhaPdMixedSchedule::kAutomatic || args.schedule == FmhaPdMixedSchedule::kStaticSplitKV) &&
      args.prefill_mode != FmhaPdMixedPrefillMode::kCute && prefill.is_causal &&
      prefill.cu_seqlens_q == nullptr && prefill.seq_len_kv == prefill.seq_len_qo && prefill.seq_len_kv_cache == 0 &&
      int64_t(prefill.batch) * prefill.num_heads_q <= 4LL * sm_count / q_tiles &&
      decode.seq_len_qo == 1 && decode.num_heads_q == int64_t(decode.num_heads_kv) * Split::kRows &&
      d_units <= sm_count / Split::kSplits && kv_rows >= 4 * Split::kSplits * Split::Mainloop::BLK_K;
}

template <int HeadDim, class ElementQKV>
inline FmhaPdMixedPrefillMode resolve_pd_mixed_prefill_mode(
    FmhaFwdPdMixedArguments const& args, int sm_count, bool split_kv) {
  using MonoTag = typename PdMixedMonoTagHelper<HeadDim, ElementQKV>::Tag;
  int const d_total_rows =
      (args.decode.num_heads_q / args.decode.num_heads_kv) * args.decode.seq_len_qo;

  if (args.prefill_mode != FmhaPdMixedPrefillMode::kAutomatic) {
    return args.prefill_mode;
  }
  // Varlen batch==1 prefill reads device cu_seqlens_* in the Mono prologue; CuTe is fixed-length only.
  if (args.prefill.cu_seqlens_q != nullptr || args.prefill.cu_seqlens_kv != nullptr) {
    return FmhaPdMixedPrefillMode::kMono;
  }
  if (!xe35_mono_can_implement<MonoTag>(args.prefill)) {
    return FmhaPdMixedPrefillMode::kCute;
  }
  if constexpr (HeadDim == 256) {
    // For BF16 hdim256:
    //   - Long prefill (seq_len_qo >= 2048): 16-SG 2-SG D-Split Mono + 16-SG Decode.
    //   - High-batch decode (base_units >= 128, e.g. DB=255): 16-SG ShapeQK16 Decode.
    //   - GQA > 8 (d_total_rows > 8): requires 16-SG ShapeQK16 Decode.
    //   - Short prefill: 8-SG Mono for split-KV, otherwise CuTe Q64xK64 + 8-SG ShapeQK8 Decode.
    int64_t const d_units = int64_t(args.decode.batch) * args.decode.num_heads_kv;
    if (split_kv || args.prefill.seq_len_qo >= 2048 || d_units >= 128 || d_total_rows > 8) {
      return FmhaPdMixedPrefillMode::kMono;
    }
    return FmhaPdMixedPrefillMode::kCute;
  } else {
    int64_t const p_total_q =
        int64_t(args.prefill.batch) * args.prefill.num_heads_q * args.prefill.seq_len_qo;
    if (args.prefill.seq_len_qo >= 1024 && p_total_q >= 1024LL * std::max(1, sm_count)) {
      return FmhaPdMixedPrefillMode::kMono;
    }
    return FmhaPdMixedPrefillMode::kCute;
  }
}

template <int HeadDim, class ElementQKV>
inline cutlass::Status fmha_fwd_pd_mixed_validate_typed(
    FmhaFwdPdMixedArguments const& args, std::string& reason) {
  static_assert((HeadDim == 128 && (std::is_same_v<ElementQKV, cutlass::float_e4m3_t> ||
                                    std::is_same_v<ElementQKV, cutlass::bfloat16_t>)) ||
                (HeadDim == 256 && std::is_same_v<ElementQKV, cutlass::bfloat16_t>),
                "Unsupported PD-mixed (HeadDim, ElementQKV) combination");
  using MonoTag = typename PdMixedMonoTagHelper<HeadDim, ElementQKV>::Tag;

  sycl::queue* q = fmha_pd_mixed_queue(args);
  if (q == nullptr) {
    reason = "PD-mixed FMHA requires a non-null SYCL queue";
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!q->is_in_order()) {
    reason = "PD-mixed FMHA requires an in-order SYCL queue";
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (args.prefill.queue != nullptr && args.decode.queue != nullptr &&
      (args.prefill.queue->get_device() != args.decode.queue->get_device() ||
       args.prefill.queue->get_context() != args.decode.queue->get_context())) {
    reason = "PD-mixed prefill and decode must use the same SYCL device and context";
    return cutlass::Status::kErrorInvalidProblem;
  }
  auto const& pa = args.prefill;
  auto const& da = args.decode;
  if (pa.q == nullptr || pa.k == nullptr || pa.v == nullptr || pa.o == nullptr ||
      da.q == nullptr || da.k == nullptr || da.v == nullptr || da.o == nullptr) {
    reason = "PD-mixed FMHA requires non-null Q/K/V/O buffers for both prefill and decode";
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Support fixed-length prefill as well as single-sequence (batch == 1) varlen prefill (Mono only).
  bool const p_is_varlen = (pa.cu_seqlens_q != nullptr || pa.cu_seqlens_kv != nullptr);
  bool const p_varlen_ok = (!p_is_varlen && pa.seqused_kv == nullptr) ||
                           (pa.batch == 1 && pa.cu_seqlens_q != nullptr &&
                            pa.cu_seqlens_kv != nullptr && pa.seqused_kv == nullptr);
  if (!p_varlen_ok || da.cu_seqlens_q != nullptr || da.cu_seqlens_kv != nullptr ||
      da.seqused_kv != nullptr) {
    reason = "PD-mixed FMHA supports fixed-length sequences and batch==1 varlen prefill only";
    return cutlass::Status::kErrorNotSupported;
  }
  if (p_is_varlen && args.prefill_mode == FmhaPdMixedPrefillMode::kCute) {
    reason = "PD-mixed varlen prefill is supported only in kMono or kAutomatic prefill mode";
    return cutlass::Status::kErrorNotSupported;
  }
  if (pa.head_size_qk != HeadDim || pa.head_size_vo != HeadDim ||
      da.head_size_qk != HeadDim || da.head_size_vo != HeadDim) {
    reason = "PD-mixed FMHA head_size mismatch";
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (pa.batch <= 0 || pa.num_heads_q <= 0 || pa.num_heads_kv <= 0 ||
      pa.num_heads_q % pa.num_heads_kv != 0 ||
      pa.seq_len_qo <= 0 || pa.seq_len_kv <= 0 || pa.seq_len_kv_cache < 0 ||
      da.batch <= 0 || da.num_heads_q <= 0 || da.num_heads_kv <= 0 ||
      da.num_heads_q % da.num_heads_kv != 0 ||
      da.seq_len_qo <= 0 || da.seq_len_kv <= 0 || da.seq_len_kv_cache < 0) {
    reason = "Invalid PD-mixed prefill or decode problem dimensions";
    return cutlass::Status::kErrorInvalidProblem;
  }
  int const d_gqa = da.num_heads_q / da.num_heads_kv;
  int64_t const d_total_rows = int64_t(d_gqa) * da.seq_len_qo;
  if (d_total_rows > 16) {
    reason = "PD-mixed decode requires (num_heads_q / num_heads_kv) * seq_len_qo <= 16";
    return cutlass::Status::kErrorNotSupported;
  }
  if (da.seq_len_qo > 1 && !da.is_causal) {
    reason = "PD-mixed multi-token decode requires is_causal == true";
    return cutlass::Status::kErrorNotSupported;
  }
  if (da.seq_len_qo > 1 && fmha_blhd_layout(da)) {
    reason = "PD-mixed multi-token decode requires HND (BHLD) Q/O layout";
    return cutlass::Status::kErrorNotSupported;
  }
  auto check_paging = [&](FmhaFwdArguments const& a, char const* tag) -> bool {
    if (a.page_size < 0 || a.kv_pool_rows < 0 ||
        (a.kv_pool_rows > 0 && (a.page_table == nullptr || a.page_size <= 0 ||
                                a.kv_pool_rows % a.page_size != 0))) {
      reason = std::string("Invalid PD-mixed ") + tag + " paging pool configuration";
      return false;
    }
    int64_t const kv_total = int64_t(a.seq_len_kv_cache) + a.seq_len_kv;
    if (a.page_table != nullptr &&
        (a.page_size <= 0 || a.max_pages_per_seq <= 0 ||
         kv_total > int64_t(a.max_pages_per_seq) * a.page_size)) {
      reason = std::string("Invalid PD-mixed ") + tag + " page_table capacity";
      return false;
    }
    return true;
  };
  if (!check_paging(pa, "prefill") || !check_paging(da, "decode")) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if ((args.prefill_mode == FmhaPdMixedPrefillMode::kMono || p_is_varlen) &&
      !xe35_mono_can_implement<MonoTag>(pa)) {
    reason = p_is_varlen
        ? "PD-mixed varlen prefill arguments do not meet Xe35 mono constraints"
        : "Explicit kMono prefill mode rejected: prefill arguments do not meet Xe35 mono constraints";
    return cutlass::Status::kErrorInvalidProblem;
  }
  return cutlass::Status::kSuccess;
}

template <class Types>
inline void fill_pd_cute_kernel_params(
    FmhaFwdArguments const& a,
    typename Types::Kernel::KernelParams& k_params,
    typename Types::Mainloop::Params& m_params,
    typename Types::Epilogue::Params& e_params) {
  using namespace cute;
  using ElemQ = typename Types::ElementQ;
  using ElemK = typename Types::ElementK;
  using ElemV = typename Types::ElementV;
  using ElemO = typename Types::ElementO;
  using StrQ  = MHA_NAMESPACE::kernel::detail::PdStrideQ;
  using StrK  = MHA_NAMESPACE::kernel::detail::PdStrideK;
  using StrV  = MHA_NAMESPACE::kernel::detail::PdStrideV;
  using StrO  = MHA_NAMESPACE::kernel::detail::PdStrideO;
  using StrS  = MHA_NAMESPACE::kernel::detail::PdStrideS;

  typename Types::ProblemShape ps{};
  ps.batch = a.batch;
  ps.num_heads_q = a.num_heads_q;
  ps.num_heads_kv = a.num_heads_kv;
  ps.seq_len_qo = a.seq_len_qo;
  ps.seq_len_kv = a.seq_len_kv;
  ps.seq_len_kv_cache = a.seq_len_kv_cache;
  ps.head_size_qk = a.head_size_qk;
  ps.head_size_vo = a.head_size_vo;

  constexpr int kBlkK = Types::Mainloop::BLK_K;
  int const total_kv = a.seq_len_kv_cache + a.seq_len_kv;
  int const page_size = a.page_size > 0 ? a.page_size : kBlkK;
  int const pages_per_seq = cute::ceil_div(total_kv, page_size);
  int const max_pages = (a.page_table != nullptr) ? a.max_pages_per_seq : std::max(pages_per_seq, 1);
  int const kv_rows = pages_per_seq * page_size;

  StrQ dQ = make_stride(a.stride_q.seq, _1{}, a.stride_q.head, a.stride_q.batch);
  StrK dK = make_stride(a.stride_k.seq, _1{}, a.stride_k.head, a.stride_k.batch);
  StrV dV = make_stride(_1{}, a.stride_v.seq, a.stride_v.head, a.stride_v.batch);
  StrO dO = make_stride(a.stride_o.seq, _1{}, a.stride_o.head, a.stride_o.batch);

  k_params = {
    ps,
    static_cast<ElemQ const*>(a.q), dQ,
    static_cast<ElemK const*>(a.k), dK,
    static_cast<ElemV const*>(a.v), dV,
    static_cast<ElemO*>(a.o), dO,
    a.descale_k, a.descale_v, a.descale_q,
    nullptr, StrS{}, nullptr, StrS{}, nullptr, StrS{},
    kFmhaBlockScaleGroupSize
  };
  typename Types::Mainloop::Arguments ma{
      a.softmax_scale, a.page_table, max_pages, page_size, a.kv_pool_rows, kv_rows};
  m_params = Types::Mainloop::to_underlying_arguments(ma, nullptr);
  e_params = Types::Epilogue::to_underlying_arguments({}, nullptr);
}

template <class Types>
inline void update_pd_cute_kernel_params(
    FmhaFwdArguments const& a,
    typename Types::Kernel::KernelParams& k_params,
    typename Types::Mainloop::Params& m_params) {
  k_params.Q = static_cast<typename Types::ElementQ const*>(a.q);
  k_params.K = static_cast<typename Types::ElementK const*>(a.k);
  k_params.V = static_cast<typename Types::ElementV const*>(a.v);
  k_params.O = static_cast<typename Types::ElementO*>(a.o);
  k_params.descale_q = a.descale_q;
  k_params.descale_k = a.descale_k;
  k_params.descale_v = a.descale_v;
  m_params.ptr_page_table = a.page_table;
}

template <class ParamsT>
inline void init_pd_common_sched_params(
    ParamsT& params,
    FmhaFwdArguments const& pa,
    FmhaFwdArguments const& da,
    int blk_q,
    int* counters,
    PdMixedLaunchPlan const& plan) {
  int const q_tiles = (pa.seq_len_qo + blk_q - 1) / blk_q;
  int const total_bh = pa.batch * pa.num_heads_q;
  params.p_s = {
    counters,
    q_tiles * total_bh,
    q_tiles,
    total_bh,
    pa.num_heads_q,
    pa.num_heads_q / pa.num_heads_kv,
    pa.is_causal ? 1 : 0
  };
  params.d_s = {
    counters + 1,
    da.batch * da.num_heads_kv,
    da.num_heads_kv,
    da.num_heads_q / da.num_heads_kv
  };
  params.counters = counters;
  params.role_mod = plan.role_mod;
  params.role_decode_count = plan.role_decode_count;
  params.allow_steal = plan.allow_steal;
  params.allow_p_steal_d = plan.allow_p_steal_d;
}

template <class KernelT>
inline sycl::event launch_pd_mixed_kernel(
    sycl::queue& queue,
    PdMixedLaunchPlan const& plan,
    typename KernelT::Params const* dev_params,
    sycl::kernel const* patched_kernel) {
  constexpr size_t kWgThreads = size_t(KernelT::kNumSGs) * 16;
  sycl::nd_range<3> const nd(
      {1, 1, size_t(plan.num_wgs) * kWgThreads},
      {1, 1, kWgThreads});
  auto ev = queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> slm(KernelT::kSmemBytes, h);
    if (patched_kernel != nullptr) {
      h.set_args(dev_params, slm);
      h.parallel_for(nd, *patched_kernel);
    } else {
      h.parallel_for(nd, KernelT{dev_params, slm});
    }
  });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
  EventManager::getInstance().addEvent(ev);
#endif
  return ev;
}

template <class MonoTag, class DTypes, bool FastExp>
class XeFmhaFwdPdMixedMonoOperation final : public FmhaFwdPdMixedOperation {
  using KernelT    = MHA_NAMESPACE::kernel::XeFmhaFwdPdMixedMonoKernel<MonoTag, DTypes, FastExp>;
  using ParamsT    = typename KernelT::Params;
  using MonoTraits = Xe35MonoTraits<MonoTag>;

public:
  XeFmhaFwdPdMixedMonoOperation(
      FmhaFwdPdMixedArguments const& args, sycl::queue& queue, PdMixedLaunchPlan const& plan)
      : queue_(queue), plan_(plan) {
    int const d_units = args.decode.batch * args.decode.num_heads_kv;
    counters_.reset(queue_, DTypes::kSplits > 1 ? 1 + d_units : 3);
    counters_.zero();

    params_.p_mono = MonoTraits::make_params(args.prefill);
    if (params_.p_mono.page_size <= 0) {
      params_.p_mono.page_size = 1 << 20;
    }
    fill_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m, params_.d_e);
    init_pd_common_sched_params(
        params_, args.prefill, args.decode, KernelT::kBlkQ, counters_.get(), plan_);
    if constexpr (DTypes::kSplits > 1) {
      int const kv_rows = args.decode.seq_len_kv_cache + args.decode.seq_len_kv;
      int const k_blocks = cute::ceil_div(kv_rows, DTypes::Mainloop::BLK_K);
      int const sm_count = query_sm_count(queue_);
      // Split the heaviest causal 1/4 of 64-row Q-tiles 2-way along K inside each 8-SG WG to trim
      // the serial causal tail while fitting Prefill + Decode into one 3-WG/XeCore wave.
      int const q_tiles64 = cute::ceil_div(args.prefill.seq_len_qo, 64);
      bool const use_p_split2 =
          (args.prefill.seq_len_qo >= 512) && ((args.prefill.seq_len_qo & 63) == 0);
      if (use_p_split2) {
        int const unsplit_even = (q_tiles64 - q_tiles64 / 4) & ~1;
        params_.p_q_blocks = q_tiles64;
        params_.p_unsplit_q_tiles = unsplit_even / 2;
        params_.p_split_q_blocks = q_tiles64 - unsplit_even;
      } else {
        params_.p_q_blocks = q_tiles64;
        params_.p_unsplit_q_tiles = cute::ceil_div(args.prefill.seq_len_qo, KernelT::kBlkQ);
        params_.p_split_q_blocks = 0;
      }
      params_.p_s.total_tiles =
          (params_.p_split_q_blocks + params_.p_unsplit_q_tiles) * params_.p_s.total_bh;
      int const wave_budget = 3 * sm_count;
      int const free_d_wgs = std::max(DTypes::kSplits * d_units, wave_budget - params_.p_s.total_tiles);
      int const d_splits = std::max(
          DTypes::kSplits,
          std::min({8, std::max(DTypes::kSplits, k_blocks / 2),
                    free_d_wgs / std::max(1, d_units)}));
      params_.d_splits = d_splits;
      partials_.reset(queue_, size_t(d_units) * size_t(d_splits) * DTypes::kPartialFloatsPerSplit);
      params_.partials = partials_.get();
      plan_.num_wgs = params_.p_s.total_tiles + d_units * d_splits;
    }

    d_params_.reset(queue_, 1);
    d_params_.copy_from_host(&params_, 1);

    patched_kernel_ = get_cached_patched_kernel<KernelT>(
        queue_, [](std::vector<uint8_t>& bin, char const* kernel_name) {
          return MonoTraits::template patch_zebin<FastExp>(bin, kernel_name);
        });
  }

  void update(FmhaFwdPdMixedArguments const& args) override {
    MonoTraits::update_params(params_.p_mono, args.prefill);
    update_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m);
    d_params_.copy_from_host(&params_, 1);
  }

  sycl::event run_async() override {
    return launch_pd_mixed_kernel<KernelT>(queue_, plan_, d_params_.get(), patched_kernel_);
  }

  void run() override { (void)run_async(); }

  FmhaPdMixedSchedule resolved_schedule() const override { return plan_.schedule; }
  int num_subgroups() const override { return KernelT::kNumSGs; }
  bool uses_mono_prefill() const override { return true; }
  bool uses_patched_zebin() const override { return patched_kernel_ != nullptr; }

private:
  sycl::queue queue_;
  PdMixedLaunchPlan plan_;
  MHA_NAMESPACE::DeviceBuffer<int> counters_;
  MHA_NAMESPACE::DeviceBuffer<float> partials_;
  MHA_NAMESPACE::DeviceBuffer<ParamsT> d_params_;
  ParamsT params_{};
  sycl::kernel const* patched_kernel_ = nullptr;
};

template <class DTypes, bool CausalPrefill, bool FastExp>
class XeFmhaFwdPdMixedCuteOperation final : public FmhaFwdPdMixedOperation {
  using KernelT = MHA_NAMESPACE::kernel::XeFmhaFwdPdMixedCuteKernel<DTypes, CausalPrefill, FastExp>;
  using PTypes  = typename KernelT::PTypes;
  using ParamsT = typename KernelT::Params;

public:
  XeFmhaFwdPdMixedCuteOperation(
      FmhaFwdPdMixedArguments const& args, sycl::queue& queue, PdMixedLaunchPlan const& plan)
      : queue_(queue), plan_(plan) {
    counters_.reset(queue_, 3);
    counters_.zero();

    fill_pd_cute_kernel_params<PTypes>(args.prefill, params_.p_k, params_.p_m, params_.p_e);
    fill_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m, params_.d_e);
    init_pd_common_sched_params(
        params_, args.prefill, args.decode, KernelT::kBlkQ, counters_.get(), plan_);

    d_params_.reset(queue_, 1);
    d_params_.copy_from_host(&params_, 1);
  }

  void update(FmhaFwdPdMixedArguments const& args) override {
    update_pd_cute_kernel_params<PTypes>(args.prefill, params_.p_k, params_.p_m);
    update_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m);
    d_params_.copy_from_host(&params_, 1);
  }

  sycl::event run_async() override {
    return launch_pd_mixed_kernel<KernelT>(queue_, plan_, d_params_.get(), nullptr);
  }

  void run() override { (void)run_async(); }

  FmhaPdMixedSchedule resolved_schedule() const override { return plan_.schedule; }
  int num_subgroups() const override { return KernelT::kNumSGs; }
  bool uses_mono_prefill() const override { return false; }
  bool uses_patched_zebin() const override { return false; }

private:
  sycl::queue queue_;
  PdMixedLaunchPlan plan_;
  MHA_NAMESPACE::DeviceBuffer<int> counters_;
  MHA_NAMESPACE::DeviceBuffer<ParamsT> d_params_;
  ParamsT params_{};
};

// Typed prepare helper so dtype-specialized executables compile only their own kernels.
template <int HeadDim, class ElementQKV>
inline cutlass::Status fmha_fwd_pd_mixed_prepare_typed(
    FmhaFwdPdMixedArguments args,
    std::unique_ptr<FmhaFwdPdMixedOperation>& operation) {
  args.prefill.queue = fmha_pd_mixed_queue(args);
  if (args.prefill.window_left >= 0 || args.decode.window_left >= 0) {
    return fmha_pd_mixed_reject(args, "PD-mixed FMHA has no sliding-window variant",
                                cutlass::Status::kErrorNotSupported);
  }
  std::string reason;
  cutlass::Status status = fmha_fwd_pd_mixed_validate_typed<HeadDim, ElementQKV>(args, reason);
  if (status != cutlass::Status::kSuccess) {
    return fmha_pd_mixed_reject(args, reason, status);
  }

  using MonoTag = typename PdMixedMonoTagHelper<HeadDim, ElementQKV>::Tag;
  sycl::queue& queue = *args.prefill.queue;
  int const sm_count = query_sm_count(queue);
  bool const split_candidate = HeadDim == 256 && pd_mixed_d256_split_kv(args, sm_count);
  FmhaPdMixedPrefillMode const mode =
      resolve_pd_mixed_prefill_mode<HeadDim, ElementQKV>(args, sm_count, split_candidate);
  bool const split_kv = split_candidate && mode == FmhaPdMixedPrefillMode::kMono;
  if (split_kv) {
    args.schedule = FmhaPdMixedSchedule::kStaticSplitKV;
  } else if (args.schedule == FmhaPdMixedSchedule::kStaticSplitKV) {
    return fmha_pd_mixed_reject(args, "StaticSplitKV requires short causal BF16 d256 Mono and low-batch GQA8 decode",
                                cutlass::Status::kErrorNotSupported);
  }
  bool const use_bf16_16sg =
      std::is_same_v<ElementQKV, cutlass::bfloat16_t> && mode == FmhaPdMixedPrefillMode::kMono && !split_kv;
  int const num_sgs = use_bf16_16sg ? 16 : 8;
  PdMixedLaunchPlan const plan = resolve_pd_mixed_schedule(args, sm_count, num_sgs);

  int const d_total_rows =
      (args.decode.num_heads_q / args.decode.num_heads_kv) * args.decode.seq_len_qo;
  bool const use_gqa8 = (d_total_rows <= 8);
  bool const fast_exp = std::is_same_v<ElementQKV, cutlass::float_e4m3_t> && args.prefill.fast_exp;

  auto check_backend = [&](auto d_tag, int min_prefill_rows) {
    using DTypes = decltype(d_tag);
    constexpr int kDecodeRows = cute::get<0>(typename DTypes::ShapeQK{});
    if (d_total_rows > kDecodeRows) {
      reason = "Selected PD-mixed backend supports decode total_rows <= " + std::to_string(kDecodeRows);
      return cutlass::Status::kErrorNotSupported;
    }
    auto page_fits = [&](int page_size, int min_rows, char const* tag) {
      if (page_size == 0 || MHA_NAMESPACE::collective::fmha_page_size_fits(page_size, min_rows)) {
        return true;
      }
      reason = std::string("Invalid PD-mixed ") + tag + " page_size " + std::to_string(page_size) +
               ": must be " + std::to_string(min_rows) + " times a power of two";
      return false;
    };
    if (!page_fits(args.prefill.page_size, min_prefill_rows, "prefill") ||
        !page_fits(args.decode.page_size, DTypes::Mainloop::kMinPageRows, "decode")) {
      return cutlass::Status::kErrorInvalidProblem;
    }
    return cutlass::Status::kSuccess;
  };

  auto make_mono = [&](auto d_tag) {
    using DTypes = decltype(d_tag);
    status = check_backend(d_tag, Xe35MonoTraits<MonoTag>::kMinPageSize);
    if (status != cutlass::Status::kSuccess) return;
    if constexpr (std::is_same_v<ElementQKV, cutlass::float_e4m3_t>) {
      if (fast_exp) {
        operation = std::make_unique<
            XeFmhaFwdPdMixedMonoOperation<MonoTag, DTypes, true>>(args, queue, plan);
      } else {
        operation = std::make_unique<
            XeFmhaFwdPdMixedMonoOperation<MonoTag, DTypes, false>>(args, queue, plan);
      }
    } else {
      operation = std::make_unique<
          XeFmhaFwdPdMixedMonoOperation<MonoTag, DTypes, false>>(args, queue, plan);
    }
  };

  auto make_cute = [&](auto d_tag) {
    using DTypes = decltype(d_tag);
    auto make = [&](auto causal, auto fast) {
      using Kernel = MHA_NAMESPACE::kernel::XeFmhaFwdPdMixedCuteKernel<DTypes, causal.value, fast.value>;
      status = check_backend(d_tag, Kernel::PTypes::Mainloop::kMinPageRows);
      if (status != cutlass::Status::kSuccess) return;
      operation = std::make_unique<XeFmhaFwdPdMixedCuteOperation<DTypes, causal.value, fast.value>>(
          args, queue, plan);
    };
    auto select_exp = [&](auto causal) {
      if constexpr (std::is_same_v<ElementQKV, cutlass::float_e4m3_t>) {
        if (fast_exp) return make(causal, std::true_type{});
      }
      make(causal, std::false_type{});
    };
    if (args.prefill.is_causal) {
      select_exp(std::true_type{});
    } else {
      select_exp(std::false_type{});
    }
  };

  if constexpr (HeadDim == 128 && std::is_same_v<ElementQKV, cutlass::float_e4m3_t>) {
    if (use_gqa8) {
      if (mode == FmhaPdMixedPrefillMode::kMono) {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeFp8D128Gqa8Types{});
      } else {
        make_cute(MHA_NAMESPACE::kernel::detail::PdMixedDecodeFp8D128Gqa8Types{});
      }
    } else {
      if (mode == FmhaPdMixedPrefillMode::kMono) {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeFp8D128Gqa16Types{});
      } else {
        make_cute(MHA_NAMESPACE::kernel::detail::PdMixedDecodeFp8D128Gqa16Types{});
      }
    }
  } else if constexpr (HeadDim == 128 && std::is_same_v<ElementQKV, cutlass::bfloat16_t>) {
    if (mode == FmhaPdMixedPrefillMode::kMono) {
      // 16-SG Mono (BLK_Q=512, 448 TF) + 16-SG Decode (2 WGs/XeCore = 100% occupancy).
      // For long-prefill GQA<=8, 1x16 BlkK=256 avoids half-empty Q rows and doubles KV per step.
      if (use_gqa8 && args.prefill.seq_len_qo >= 2048) {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D128Gqa8_16SGTypes{});
      } else {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D128Gqa16_16SGTypes{});
      }
    } else if (use_gqa8) {
      make_cute(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D128Gqa8Types{});
    } else {
      make_cute(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D128Gqa16Types{});
    }
  } else if constexpr (HeadDim == 256 && std::is_same_v<ElementQKV, cutlass::bfloat16_t>) {
    if (split_kv) {
      make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256SplitTypes{});
    } else if (mode == FmhaPdMixedPrefillMode::kMono) {
      // For long-prefill GQA<=8, 2x8 BlkK=256 eliminates 50% padded Q rows while high-batch
      // short-prefill decode (e.g. DB=255, P=1024) retains BlkK=128 4x4 for peak decode BW.
      if (use_gqa8 && args.prefill.seq_len_qo >= 2048) {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256Gqa8_16SGTypes{});
      } else {
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256Gqa16_16SGTypes{});
      }
    } else {
      make_cute(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256Gqa8_8SGTypes{});
    }
  }
  return status == cutlass::Status::kSuccess ? status : fmha_pd_mixed_reject(args, reason, status);
}

template <int HeadDim>
inline cutlass::Status fmha_fwd_pd_mixed_prepare(
    FmhaFwdPdMixedArguments const& args,
    std::unique_ptr<FmhaFwdPdMixedOperation>& operation) {
  if constexpr (HeadDim == 128) {
    if (fmha_pd_mixed_is_bf16(args.prefill) && fmha_pd_mixed_is_bf16(args.decode)) {
      return fmha_fwd_pd_mixed_prepare_typed<128, cutlass::bfloat16_t>(args, operation);
    }
    if (fmha_pd_mixed_is_fp8_e4m3(args.prefill) && fmha_pd_mixed_is_fp8_e4m3(args.decode)) {
      return fmha_fwd_pd_mixed_prepare_typed<128, cutlass::float_e4m3_t>(args, operation);
    }
    return fmha_pd_mixed_reject(
        args,
        "PD-mixed FMHA hdim128 supports fp8_e4m3 or bf16 Q/K/V only",
        cutlass::Status::kErrorNotSupported);
  } else if constexpr (HeadDim == 256) {
    if (fmha_pd_mixed_is_bf16(args.prefill) && fmha_pd_mixed_is_bf16(args.decode)) {
      return fmha_fwd_pd_mixed_prepare_typed<256, cutlass::bfloat16_t>(args, operation);
    }
    return fmha_pd_mixed_reject(
        args,
        "PD-mixed FMHA hdim256 supports bf16 Q/K/V only",
        cutlass::Status::kErrorNotSupported);
  } else {
    return fmha_pd_mixed_reject(
        args,
        "PD-mixed FMHA currently supports head_dim 128 and 256 only",
        cutlass::Status::kErrorNotSupported);
  }
}

#else // !INTEL_TARGET_XE35

template <int HeadDim, class ElementQKV>
inline cutlass::Status fmha_fwd_pd_mixed_prepare_typed(
    FmhaFwdPdMixedArguments const& args,
    std::unique_ptr<FmhaFwdPdMixedOperation>&) {
  return fmha_pd_mixed_reject(
      args,
      "PD-mixed FMHA is only supported for Xe3p (CRI) targets",
      cutlass::Status::kErrorNotSupported);
}

template <int HeadDim>
inline cutlass::Status fmha_fwd_pd_mixed_prepare(
    FmhaFwdPdMixedArguments const& args,
    std::unique_ptr<FmhaFwdPdMixedOperation>&) {
  return fmha_pd_mixed_reject(
      args,
      "PD-mixed FMHA is only supported for Xe3p (CRI) targets",
      cutlass::Status::kErrorNotSupported);
}

#endif // INTEL_TARGET_XE35

} // namespace detail

template <int HeadDim>
int xe_fmha_fwd_pd_mixed_base(FmhaFwdPdMixedArguments const& args) {
  std::unique_ptr<detail::FmhaFwdPdMixedOperation> operation;
  if (detail::fmha_fwd_pd_mixed_prepare<HeadDim>(args, operation) != cutlass::Status::kSuccess) {
    return -1;
  }
  operation->run();
  MHA_NAMESPACE::sync_after_launch(*detail::fmha_pd_mixed_queue(args));
  return 0;
}

} // namespace MHA_NAMESPACE::device
