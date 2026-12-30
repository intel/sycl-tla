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
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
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
  int num_wgs = 0;
  size_t cooperative_capacity = std::numeric_limits<size_t>::max();
  int role_mod = 4;
  int role_decode_count = 1;
  int p_unsplit_q_tiles = 0;
  int p_split_q_blocks = 0;
  int d_splits = 1;
  bool allow_steal = true;
  bool allow_p_steal_d = false;
  bool patched_kernel_has_slm_range = false;

  bool exceeds_capacity() const { return size_t(num_wgs) > cooperative_capacity; }
};

inline PdMixedLaunchPlan pd_mixed_16sg_plan(FmhaPdMixedSchedule schedule, int cores) {
  PdMixedLaunchPlan plan{};
  plan.schedule = schedule;
  plan.num_wgs = 2 * cores;
  plan.role_mod = schedule == FmhaPdMixedSchedule::kStealDecodeToPrefill ? 4 : 2;
  plan.allow_p_steal_d = schedule == FmhaPdMixedSchedule::kStealBidirectional;
  plan.allow_steal = plan.allow_p_steal_d || schedule == FmhaPdMixedSchedule::kStealDecodeToPrefill;
  return plan;
}

inline PdMixedLaunchPlan resolve_pd_mixed_schedule(
    FmhaFwdPdMixedArguments const& args, int sm_count, int num_sgs = 8) {
  int const cores = std::max(1, sm_count);
  FmhaPdMixedSchedule sched = args.schedule;

  // 16-SG/WG (BF16 d=128/d=256 Mono) reaches 100% occupancy at 2 WGs/XeCore (64 WGs on SKU1).
  if (num_sgs >= 16) {
    if (sched == FmhaPdMixedSchedule::kAutomatic) {
      sched = (args.prefill.seq_len_qo >= 2048)
          ? FmhaPdMixedSchedule::kStealDecodeToPrefill
          : FmhaPdMixedSchedule::kStealBidirectional;
    }
    return pd_mixed_16sg_plan(sched, cores);
  }

  if (sched == FmhaPdMixedSchedule::kAutomatic) {
    int64_t const p_total_q =
        int64_t(args.prefill.batch) * args.prefill.num_heads_q * args.prefill.seq_len_qo;
    int64_t const d_units = int64_t(args.decode.batch) * args.decode.num_heads_kv;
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

inline FmhaPdMixedSchedule pd_mixed_d256_short_schedule(FmhaFwdPdMixedArguments const& args, int sm_count) {
  using Schedule = FmhaPdMixedSchedule;
  using Split = MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256SplitTypes;
  auto const& prefill = args.prefill;
  auto const& decode = args.decode;
  int64_t const d_units = int64_t(decode.batch) * decode.num_heads_kv;
  if ((args.schedule != Schedule::kAutomatic && args.schedule != Schedule::kStaticSplitKV) ||
      args.prefill_mode == FmhaPdMixedPrefillMode::kCute || !prefill.is_causal ||
      prefill.seq_len_qo <= 0 || prefill.seq_len_qo >= 2048 || prefill.cu_seqlens_q != nullptr ||
      prefill.seq_len_kv != prefill.seq_len_qo || prefill.seq_len_kv_cache != 0 ||
      decode.seq_len_qo != 1 || decode.num_heads_q != int64_t(decode.num_heads_kv) * Split::kRows ||
      d_units > sm_count / Split::kSplits) {
    return Schedule::kAutomatic;
  }
  constexpr int kTileRows = Split::kNumSGs * Xe35MonoTraits<Xe35MonoBf16D256Tag>::kQPerSg;
  int64_t const p_heads = int64_t(prefill.batch) * prefill.num_heads_q;
  int64_t const kv_rows = int64_t(decode.seq_len_kv_cache) + decode.seq_len_kv;
  int const q_tiles = cute::ceil_div(prefill.seq_len_qo, kTileRows);
  if (p_heads <= 4LL * sm_count / q_tiles && kv_rows >= 4 * Split::kSplits * Split::Mainloop::BLK_K) {
    return Schedule::kStaticSplitKV;
  }
  int64_t const wave_rows = 4LL * sm_count * kTileRows;
  if (args.schedule == Schedule::kAutomatic && prefill.seq_len_qo >= 512 &&
      p_heads >= cute::ceil_div(wave_rows, int64_t(prefill.seq_len_qo))) {
    return Schedule::kStealDecodeToPrefill;
  }
  return Schedule::kAutomatic;
}

inline PdMixedLaunchPlan resolve_pd_mixed_split_kv(
    FmhaFwdPdMixedArguments const& args, int sm_count, size_t capacity) {
  using Split = MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256SplitTypes;
  constexpr int kTileRows = Split::kNumSGs * Xe35MonoTraits<Xe35MonoBf16D256Tag>::kQPerSg;
  constexpr int kSplitRows = kTileRows / 2;
  int const limit = int(std::min<size_t>(capacity, std::numeric_limits<int>::max()));
  int const p_heads = args.prefill.batch * args.prefill.num_heads_q;
  int const d_units = args.decode.batch * args.decode.num_heads_kv;
  int const q_rows = args.prefill.seq_len_qo;
  int const kv_rows = args.decode.seq_len_kv_cache + args.decode.seq_len_kv;
  int const k_blocks = cute::ceil_div(kv_rows, Split::Mainloop::BLK_K);
  PdMixedLaunchPlan plan{};
  plan.schedule = FmhaPdMixedSchedule::kStaticSplitKV;
  plan.cooperative_capacity = capacity;
  plan.allow_steal = false;
  plan.p_unsplit_q_tiles = cute::ceil_div(q_rows, kTileRows);
  int const min_d_wgs = Split::kSplits * d_units;
  int const max_p_tiles = (limit - min_d_wgs) / p_heads;
  if (q_rows >= 512 && q_rows % kSplitRows == 0 && max_p_tiles >= plan.p_unsplit_q_tiles) {
    int const blocks = q_rows / kSplitRows;
    int const target_unsplit = (blocks - blocks / 4) / 2;
    plan.p_unsplit_q_tiles = std::max(target_unsplit, blocks - max_p_tiles);
    plan.p_split_q_blocks = blocks - 2 * plan.p_unsplit_q_tiles;
  }
  int const p_wgs = (plan.p_unsplit_q_tiles + plan.p_split_q_blocks) * p_heads;
  int const d_budget = std::min(limit, 3 * sm_count) - p_wgs;
  plan.d_splits = std::max(Split::kSplits, std::min({Split::kMaxSplits, k_blocks / 2, d_budget / d_units}));
  plan.num_wgs = p_wgs + d_units * plan.d_splits;
  return plan;
}

template <int HeadDim, class ElementQKV>
inline FmhaPdMixedPrefillMode resolve_pd_mixed_prefill_mode(
  FmhaFwdPdMixedArguments const& args, int sm_count, bool prefer_short_mono) {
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
    //   - Short low-batch GQA8: 8-SG split-KV or 16-SG D -> P for a full prefill wave.
    int64_t const d_units = int64_t(args.decode.batch) * args.decode.num_heads_kv;
    if (prefer_short_mono || args.prefill.seq_len_qo >= 2048 || d_units >= 128 || d_total_rows > 8) {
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
  if (!MHA_NAMESPACE::is_current_stream_queue(*q) ||
      (args.prefill.queue != nullptr && !MHA_NAMESPACE::is_current_stream_queue(*args.prefill.queue)) ||
      (args.decode.queue != nullptr && !MHA_NAMESPACE::is_current_stream_queue(*args.decode.queue))) {
    reason = "PD-mixed prefill and decode queues must match the current execution stream";
    return cutlass::Status::kErrorInvalidProblem;
  }
  auto const& pa = args.prefill;
  auto const& da = args.decode;
  if (!fmha_valid_softmax_scale(pa.softmax_scale) || !fmha_valid_softmax_scale(da.softmax_scale)) {
    reason = "PD-mixed prefill and decode softmax_scale must both be finite and positive";
    return cutlass::Status::kErrorInvalidProblem;
  }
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
      int64_t(pa.batch) * pa.num_heads_q > std::numeric_limits<int>::max() ||
      pa.seq_len_qo <= 0 || pa.seq_len_kv <= 0 || pa.seq_len_kv_cache < 0 ||
      da.batch <= 0 || da.num_heads_q <= 0 || da.num_heads_kv <= 0 ||
      da.num_heads_q % da.num_heads_kv != 0 ||
      int64_t(da.batch) * da.num_heads_kv > std::numeric_limits<int>::max() ||
      da.seq_len_qo <= 0 || da.seq_len_kv <= 0 || da.seq_len_kv_cache < 0) {
    reason = "Invalid PD-mixed prefill or decode problem dimensions";
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (pa.is_causal && pa.seq_len_qo > pa.seq_len_kv) {
    reason = "PD-mixed causal prefill requires seq_len_qo <= seq_len_kv";
    return cutlass::Status::kErrorNotSupported;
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
  auto check_strides = [&](FmhaFwdArguments const& a, char const* tag) -> bool {
    constexpr int64_t kMaxQkvPitch = kFmhaMaxBlock2DRows / sizeof(ElementQKV);
    if (a.stride_q.seq < HeadDim || a.stride_k.seq < HeadDim ||
        a.stride_v.seq < HeadDim || a.stride_o.seq < HeadDim ||
        a.stride_q.seq > kMaxQkvPitch || a.stride_o.seq > kFmhaMaxBlock2DRows / 2 ||
        a.stride_k.seq > kMaxQkvPitch || a.stride_v.seq > kMaxQkvPitch ||
        a.stride_q.head < 0 || a.stride_k.head < 0 ||
        a.stride_v.head < 0 || a.stride_o.head < 0 ||
        a.stride_q.batch < 0 || a.stride_k.batch < 0 ||
        a.stride_v.batch < 0 || a.stride_o.batch < 0) {
      reason = std::string("Invalid PD-mixed ") + tag + " tensor strides";
      return false;
    }
    return true;
  };
  if (!check_strides(pa, "prefill") || !check_strides(da, "decode")) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (da.seq_len_qo > 1 && fmha_blhd_layout(da)) {
    reason = "PD-mixed multi-token decode requires HND (BHLD) Q/O layout";
    return cutlass::Status::kErrorNotSupported;
  }
  if (da.seq_len_qo > 1 && d_gqa > 1 &&
      (da.stride_q.head != int64_t(da.seq_len_qo) * da.stride_q.seq ||
       da.stride_o.head != int64_t(da.seq_len_qo) * da.stride_o.seq)) {
    reason = "PD-mixed multi-token GQA decode requires packed HND Q/O head strides (seq_len_qo * stride.seq)";
    return cutlass::Status::kErrorNotSupported;
  }
  auto check_paging = [&](FmhaFwdArguments const& a, char const* tag) -> bool {
    if (a.page_size < 0 || a.kv_pool_rows < 0 || !fmha_kv_length_fits(a) ||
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
  constexpr bool kReadDescales = Types::Mainloop::PerTensorScale;
  int const total_kv = a.seq_len_kv_cache + a.seq_len_kv;
  int const page_size = a.page_size > 0 ? a.page_size : kBlkK;
  int const pages_per_seq = cute::ceil_div(total_kv, page_size);
  int const max_pages = (a.page_table != nullptr) ? a.max_pages_per_seq : std::max(pages_per_seq, 1);
  int const kv_rows = pages_per_seq * page_size;

  StrQ dQ = make_stride(a.stride_q.seq, _1{}, a.stride_q.head, a.stride_q.batch);
  StrK dK = make_stride(a.stride_k.seq, _1{}, a.stride_k.head, a.kv_pool_rows > 0 ? int64_t(0) : a.stride_k.batch);
  StrV dV = make_stride(_1{}, a.stride_v.seq, a.stride_v.head, a.kv_pool_rows > 0 ? int64_t(0) : a.stride_v.batch);
  StrO dO = make_stride(a.stride_o.seq, _1{}, a.stride_o.head, a.stride_o.batch);

  k_params = {
    ps,
    static_cast<ElemQ const*>(a.q), dQ,
    static_cast<ElemK const*>(a.k), dK,
    static_cast<ElemV const*>(a.v), dV,
    static_cast<ElemO*>(a.o), dO,
    kReadDescales ? a.descale_k : nullptr,
    kReadDescales ? a.descale_v : nullptr,
    kReadDescales ? a.descale_q : nullptr,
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
  if constexpr (Types::Mainloop::PerTensorScale) {
    k_params.descale_q = a.descale_q;
    k_params.descale_k = a.descale_k;
    k_params.descale_v = a.descale_v;
  }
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
    counters ? counters + 1 : nullptr,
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

namespace pd_exp = sycl::ext::oneapi::experimental;

// Device counter layout in the prepared operation's workspace:
//   non-split: [0] = prefill claim, [1] = decode claim;
//   split-KV:  [1..decode_units] = per-(batch, head_kv) arrival counts.
template <class KernelT>
constexpr size_t pd_mixed_counter_count(int decode_units) {
  return KernelT::kSplitKV ? size_t(decode_units) + 1 : 2;
}

// Single-launch wrapper eliminating host Params H2D and counters.zero() memsets.
// Persistent kernels stage Params and reset both queues before the root-group barrier.
// StaticSplitKV reads Params directly. Only its first launch initializes arrival counters;
// the last WG for each decode unit resets its counter for the next in-order launch.
// Cooperative=false (static CuTe) passes Params directly by value without device workspace.
template <class KernelT, bool Cooperative = true>
struct PdMixedSingleLaunch {
  typename KernelT::Params params;
  sycl::local_accessor<uint8_t, 1> slm;
  typename KernelT::Params* workspace;

  auto get(pd_exp::properties_tag) const {
    if constexpr (Cooperative) {
      return pd_exp::properties{pd_exp::sub_group_size<16>, MHA_MAX_REGISTERS(512), pd_exp::use_root_sync};
    } else {
      return pd_exp::properties{pd_exp::sub_group_size<16>, MHA_MAX_REGISTERS(512)};
    }
  }

  void operator()(sycl::nd_item<3> item) const {
    if constexpr (KernelT::kSplitKV) {
      if (workspace != nullptr) {
        size_t const gid = item.get_global_linear_id();
        if (gid < size_t(params.d_s.total_bh)) params.d_s.counter[gid] = 0;
        sycl::group_barrier(item.ext_oneapi_get_root_group());
      }
      KernelT{&params, slm}(item);
    } else if constexpr (Cooperative) {
      size_t const gid = item.get_global_linear_id();
      if (gid < 2) params.counters[gid] = 0;
      if (gid == 0) *workspace = params;
      sycl::group_barrier(item.ext_oneapi_get_root_group());
      KernelT{workspace, slm}(item);
    } else {
      KernelT{&params, slm}.template run_cute<true>(item);
    }
  }
};

template <class KernelT, bool FastExp>
inline sycl::kernel const* pd_mixed_patched_kernel(sycl::queue& queue) {
  using Traits = typename KernelT::MonoTraits;
  return get_cached_patched_kernel<PdMixedSingleLaunch<KernelT>>(
      queue, [](std::vector<uint8_t>& bin, char const* name) {
        return Traits::template patch_zebin<FastExp>(bin, name);
      });
}

template <class KernelT>
inline size_t pd_mixed_cooperative_capacity(sycl::queue& queue, sycl::kernel const* patched) {
  auto const device = queue.get_device();
  auto const id = sycl::get_kernel_id<PdMixedSingleLaunch<KernelT>>();
  auto kernel = patched ? *patched : sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      queue.get_context(), {device}, {id}).get_kernel(id);
  return kernel.template ext_oneapi_get_info<pd_exp::info::kernel::max_num_work_groups_sync>(
      device, sycl::range<3>(1, 1, KernelT::kNumSGs * 16), pd_exp::properties{pd_exp::use_root_sync},
      KernelT::kSmemBytes);
}

template <class KernelT>
inline cutlass::Status check_pd_mixed_cooperative(
    sycl::queue& queue, FmhaFwdPdMixedArguments const& args, int sm_count,
    PdMixedLaunchPlan& plan, sycl::kernel const* patched, std::string& reason) {
  size_t const limit = pd_mixed_cooperative_capacity<KernelT>(queue, patched);
  if constexpr (KernelT::kSplitKV) {
    plan = resolve_pd_mixed_split_kv(args, sm_count, limit);
  } else {
    plan.cooperative_capacity = limit;
    if (args.schedule == FmhaPdMixedSchedule::kAutomatic &&
        plan.exceeds_capacity() && limit >= size_t(plan.role_mod)) {
      plan.num_wgs = int(limit) / plan.role_mod * plan.role_mod;
    }
  }
  if (plan.exceeds_capacity()) {
    reason = "Single-launch PD requires " + std::to_string(plan.num_wgs) +
             " work-groups but this kernel supports " + std::to_string(limit) + " cooperative work-groups";
    return cutlass::Status::kErrorNotSupported;
  }
  if (patched) {
    // AOT SYCL local_accessor lowering either elides (3 args) or retains (4 args) the SLM range arg.
    auto const count = patched->get_info<sycl::info::kernel::num_args>();
    if (count != 3 && count != 4) {
      reason = "Unexpected single-launch PD kernel argument count: " + std::to_string(count);
      return cutlass::Status::kErrorNotSupported;
    }
    plan.patched_kernel_has_slm_range = count == 4;
  }
  return cutlass::Status::kSuccess;
}

template <class KernelT>
inline int* allocate_pd_mixed_workspace(
    sycl::queue& queue, int decode_units, MHA_NAMESPACE::DeviceBuffer<typename KernelT::Params>& dev_params) {
  size_t const count = pd_mixed_counter_count<KernelT>(decode_units);
  size_t const counter_slots = cute::ceil_div(count * sizeof(int), sizeof(typename KernelT::Params));
  dev_params.reset(queue, 1 + counter_slots);
  return reinterpret_cast<int*>(dev_params.get() + 1);
}

template <class KernelT>
inline sycl::event launch_pd_mixed_kernel(
    sycl::queue& queue,
    PdMixedLaunchPlan const& plan,
    typename KernelT::Params const& params,
    typename KernelT::Params* dev_params,
    sycl::kernel const* patched_kernel) {
  constexpr size_t kWgThreads = size_t(KernelT::kNumSGs) * 16;
  sycl::nd_range<3> const nd(
      {1, 1, size_t(plan.num_wgs) * kWgThreads},
      {1, 1, kWgThreads});
  auto ev = queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint8_t, 1> slm(KernelT::kSmemBytes, h);
    if constexpr (!KernelT::kMonoPrefill) {
      if (!plan.allow_steal) {
        h.parallel_for(nd, PdMixedSingleLaunch<KernelT, false>{params, slm, nullptr});
        return;
      }
    }
    if (!patched_kernel) {
      h.parallel_for(nd, PdMixedSingleLaunch<KernelT>{params, slm, dev_params});
      return;
    }
    auto config = pd_exp::launch_config{nd, pd_exp::properties{pd_exp::use_root_sync}};
    if (plan.patched_kernel_has_slm_range) {
      pd_exp::nd_launch(h, config, *patched_kernel, params, slm, slm.get_range(), dev_params);
    } else {
      pd_exp::nd_launch(h, config, *patched_kernel, params, slm, dev_params);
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
      FmhaFwdPdMixedArguments const& args, sycl::queue& queue, PdMixedLaunchPlan const& plan,
      sycl::kernel const* patched_kernel)
      : queue_(queue), plan_(plan), patched_kernel_(patched_kernel) {
    int const d_units = args.decode.batch * args.decode.num_heads_kv;
    int* counters = allocate_pd_mixed_workspace<KernelT>(queue_, d_units, d_params_);

    params_.p_mono = MonoTraits::make_params(args.prefill);
    if (params_.p_mono.page_size <= 0) {
      params_.p_mono.page_size = 1 << 20;
    }
    fill_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m, params_.d_e);
    init_pd_common_sched_params(
        params_, args.prefill, args.decode, KernelT::kBlkQ, counters, plan_);
    if constexpr (KernelT::kSplitKV) {
      params_.p_unsplit_q_tiles = plan_.p_unsplit_q_tiles;
      params_.p_split_q_blocks = plan_.p_split_q_blocks;
      params_.p_q_blocks = 2 * plan_.p_unsplit_q_tiles + plan_.p_split_q_blocks;
      params_.p_s.total_tiles = plan_.num_wgs - d_units * plan_.d_splits;
      params_.d_splits = plan_.d_splits;
      partials_.reset(queue_, size_t(d_units) * plan_.d_splits * DTypes::kPartialFloatsPerSplit);
      params_.partials = partials_.get();
    }
  }

  void update(FmhaFwdPdMixedArguments const& args) override {
    MonoTraits::update_params(params_.p_mono, args.prefill);
    update_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m);
  }

  sycl::event run_async() override {
    auto* workspace = KernelT::kSplitKV && !initialize_arrivals_ ? nullptr : d_params_.get();
    auto event = launch_pd_mixed_kernel<KernelT>(queue_, plan_, params_, workspace, patched_kernel_);
    if constexpr (KernelT::kSplitKV) initialize_arrivals_ = false;
    return event;
  }

  void run() override { (void)run_async(); }

  FmhaPdMixedSchedule resolved_schedule() const override { return plan_.schedule; }
  int num_subgroups() const override { return KernelT::kNumSGs; }
  bool uses_mono_prefill() const override { return KernelT::kMonoPrefill; }
  bool uses_patched_zebin() const override { return patched_kernel_ != nullptr; }

private:
  sycl::queue queue_;
  PdMixedLaunchPlan plan_;
  MHA_NAMESPACE::DeviceBuffer<float> partials_;
  MHA_NAMESPACE::DeviceBuffer<ParamsT> d_params_;
  ParamsT params_{};
  sycl::kernel const* patched_kernel_ = nullptr;
  bool initialize_arrivals_ = true;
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
    assert(!CausalPrefill || args.prefill.seq_len_qo <= args.prefill.seq_len_kv);
    int* counters = plan_.allow_steal
      ? allocate_pd_mixed_workspace<KernelT>(queue_, args.decode.batch * args.decode.num_heads_kv, d_params_)
      : nullptr;

    fill_pd_cute_kernel_params<PTypes>(args.prefill, params_.p_k, params_.p_m, params_.p_e);
    fill_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m, params_.d_e);
    init_pd_common_sched_params(
        params_, args.prefill, args.decode, KernelT::kBlkQ, counters, plan_);
  }

  void update(FmhaFwdPdMixedArguments const& args) override {
    update_pd_cute_kernel_params<PTypes>(args.prefill, params_.p_k, params_.p_m);
    update_pd_cute_kernel_params<DTypes>(args.decode, params_.d_k, params_.d_m);
  }

  sycl::event run_async() override {
    return launch_pd_mixed_kernel<KernelT>(queue_, plan_, params_, d_params_.get(), nullptr);
  }

  void run() override { (void)run_async(); }

  FmhaPdMixedSchedule resolved_schedule() const override { return plan_.schedule; }
  int num_subgroups() const override { return KernelT::kNumSGs; }
  bool uses_mono_prefill() const override { return KernelT::kMonoPrefill; }
  bool uses_patched_zebin() const override { return false; }

private:
  sycl::queue queue_;
  PdMixedLaunchPlan plan_;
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
  auto const short_schedule = HeadDim == 256 ? pd_mixed_d256_short_schedule(args, sm_count)
                                             : FmhaPdMixedSchedule::kAutomatic;
  bool const prefer_short_mono = short_schedule != FmhaPdMixedSchedule::kAutomatic;
  FmhaPdMixedPrefillMode const mode =
      resolve_pd_mixed_prefill_mode<HeadDim, ElementQKV>(args, sm_count, prefer_short_mono);
  bool const short_mono = prefer_short_mono && mode == FmhaPdMixedPrefillMode::kMono;
  bool const split_kv = short_mono && short_schedule == FmhaPdMixedSchedule::kStaticSplitKV;
  if (!split_kv && args.schedule == FmhaPdMixedSchedule::kStaticSplitKV) {
    return fmha_pd_mixed_reject(args, "StaticSplitKV requires short causal BF16 d256 Mono and low-batch GQA8 decode",
                                cutlass::Status::kErrorNotSupported);
  }
  bool const use_bf16_16sg =
      std::is_same_v<ElementQKV, cutlass::bfloat16_t> && mode == FmhaPdMixedPrefillMode::kMono;
  int const num_sgs = use_bf16_16sg ? 16 : 8;
  PdMixedLaunchPlan plan = short_mono ? PdMixedLaunchPlan{} : resolve_pd_mixed_schedule(args, sm_count, num_sgs);

  int const d_total_rows =
      (args.decode.num_heads_q / args.decode.num_heads_kv) * args.decode.seq_len_qo;
  bool const use_gqa8 = (d_total_rows <= 8);
  bool const fast_exp = std::is_same_v<ElementQKV, cutlass::float_e4m3_t> && args.prefill.fast_exp;

  auto check_backend = [&](auto d_tag, int min_prefill_rows, int prefill_blk_k, int prefill_blk_q) {
    using DTypes = decltype(d_tag);
    constexpr int kDecodeRows = cute::get<0>(typename DTypes::ShapeQK{});
    constexpr int64_t kMaxQkvPitch = kFmhaMaxBlock2DRows / sizeof(ElementQKV);
    constexpr int64_t kMaxOutPitch = kFmhaMaxBlock2DRows / 2;
    int64_t const max_work = std::numeric_limits<int>::max() - plan.num_wgs;
    int64_t const q_tiles = cute::ceil_div(int64_t(args.prefill.seq_len_qo), prefill_blk_q);
    if (int64_t(args.prefill.batch) * args.prefill.num_heads_q * q_tiles > max_work ||
        int64_t(args.decode.batch) * args.decode.num_heads_kv > max_work) {
      reason = "PD-mixed work count exceeds the scheduler counter range";
      return cutlass::Status::kErrorInvalidProblem;
    }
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
    auto check_surface_bounds = [&](FmhaFwdArguments const& a, int blk_k, bool is_decode, char const* tag) {
      int64_t const kv_total = int64_t(a.seq_len_kv_cache) + a.seq_len_kv;
      int64_t const eff_page = a.page_size > 0 ? int64_t(a.page_size) : int64_t(blk_k);
      int64_t const kv_surf_rows = a.kv_pool_rows > 0
          ? int64_t(a.kv_pool_rows)
          : ((kv_total + eff_page - 1) / eff_page) * eff_page;
      int64_t const q_row_stride = (is_decode && a.seq_len_qo == 1) ? a.stride_q.head : a.stride_q.seq;
      int64_t const o_row_stride = (is_decode && a.seq_len_qo == 1) ? a.stride_o.head : a.stride_o.seq;
      if (!fmha_kv_length_fits(a, blk_k) || a.seq_len_qo > kFmhaMaxBlock2DRows ||
          kv_surf_rows <= 0 || kv_surf_rows > kFmhaMaxBlock2DRows ||
          q_row_stride < HeadDim || o_row_stride < HeadDim ||
          q_row_stride > kMaxQkvPitch || o_row_stride > kMaxOutPitch) {
        reason = std::string("PD-mixed ") + tag + " exceeds block-2D surface bounds";
        return false;
      }
      return true;
    };
    if (!check_surface_bounds(args.prefill, prefill_blk_k, false, "prefill") ||
        !check_surface_bounds(args.decode, DTypes::Mainloop::BLK_K, true, "decode")) {
      return cutlass::Status::kErrorInvalidProblem;
    }
    return cutlass::Status::kSuccess;
  };

  auto make_mono = [&](auto d_tag) {
    using DTypes = decltype(d_tag);
    status = check_backend(d_tag, Xe35MonoTraits<MonoTag>::kMinPageSize,
                           Xe35MonoTraits<MonoTag>::kKvTileSize,
                           DTypes::kNumSGs * Xe35MonoTraits<MonoTag>::kQPerSg);
    if (status != cutlass::Status::kSuccess) return;
    auto make = [&](auto fast) {
      using Kernel = MHA_NAMESPACE::kernel::XeFmhaFwdPdMixedMonoKernel<MonoTag, DTypes, fast.value>;
      auto const* patched = pd_mixed_patched_kernel<Kernel, fast.value>(queue);
      status = check_pd_mixed_cooperative<Kernel>(queue, args, sm_count, plan, patched, reason);
      if (status != cutlass::Status::kSuccess) return;
      operation = std::make_unique<XeFmhaFwdPdMixedMonoOperation<MonoTag, DTypes, fast.value>>(
          args, queue, plan, patched);
    };
    if constexpr (std::is_same_v<ElementQKV, cutlass::float_e4m3_t>) {
      if (fast_exp) return make(std::true_type{});
    }
    make(std::false_type{});
  };

  auto make_cute = [&](auto d_tag) {
    using DTypes = decltype(d_tag);
    auto make = [&](auto causal, auto fast) {
      using Kernel = MHA_NAMESPACE::kernel::XeFmhaFwdPdMixedCuteKernel<DTypes, causal.value, fast.value>;
      status = check_backend(d_tag, Kernel::PTypes::Mainloop::kMinPageRows,
                             Kernel::PTypes::Mainloop::BLK_K, Kernel::kBlkQ);
      if (status != cutlass::Status::kSuccess) return;
      if (plan.allow_steal) {
        status = check_pd_mixed_cooperative<Kernel>(queue, args, sm_count, plan, nullptr, reason);
        if (status != cutlass::Status::kSuccess) return;
      }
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
    if (short_mono) {
      if (split_kv) make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256SplitTypes{});
      if (!split_kv || (args.schedule == FmhaPdMixedSchedule::kAutomatic && plan.exceeds_capacity())) {
        plan = pd_mixed_16sg_plan(FmhaPdMixedSchedule::kStealDecodeToPrefill, sm_count);
        make_mono(MHA_NAMESPACE::kernel::detail::PdMixedDecodeBf16D256Gqa8_16SGTypes{});
      }
    } else if (mode == FmhaPdMixedPrefillMode::kMono) {
      // For long-prefill GQA<=8, 2x8 BlkK=256 eliminates 50% padded Q rows while high-batch
      // short-prefill decode (e.g. DB=255, P=1024) retains BlkK=128 4x4 for peak decode BW.
      if (use_gqa8 && args.prefill.seq_len_qo >= 2048 &&
          plan.schedule == FmhaPdMixedSchedule::kStealDecodeToPrefill) {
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
