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
    \brief Entry point helpers of the Xe FMHA forward API: they select the data format and the
    configuration an entry point chooses for FmhaFwdArguments, prepare and run the launch, and split
    the build of one entry point into one translation unit per data format.
*/
#pragma once

#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

#include "cutlass/cutlass.h"
#include "cute/arch/xe_util.hpp"

#include "mha_fwd_arguments.hpp"
#include "kernel/mha_fwd_tile_scheduler.hpp"
#include "utils/mha_port.hpp"

#include "device/mha_fwd_dispatch.hpp"
#include "device/mha_fwd_config.hpp"
#include "device/mha_fwd_kv_dequant.hpp"

namespace MHA_NAMESPACE::device::detail {

using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Entry point helpers. `select(visit)` calls visit(Config{}) or visit(Config{}, Schedule{}) with
// the XeFmhaFwdConfig (and XeFmhaFwdSchedule) an entry point chooses for the arguments it was
// given. Without a schedule the individual tile scheduler is used.
/////////////////////////////////////////////////////////////////////////////////////////////////

// Tile scheduler selected along with a configuration. DisableGqaKVPrefetch < 0 keeps the
// configuration's default GQA KV prefetch policy; BlhdLayout identifies NHD (BLHD) tensors
// (independently of variable-length mode). DecodeVarLen retains decode validation and padding
// masks when an ordinary scheduler is selected.
template <class Scheduler_, int DisableGqaKVPrefetch_ = -1, bool BlhdLayout_ = false,
          bool DecodeVarLen_ = false>
struct XeFmhaFwdSchedule {
  using Scheduler = Scheduler_;
  static constexpr int DisableGqaKVPrefetch = DisableGqaKVPrefetch_;
  static constexpr bool BlhdLayout = BlhdLayout_;
  static constexpr bool DecodeVarLen = DecodeVarLen_;
};

// Defining MHA_FWD_DISABLE_SLIDING_WINDOW leaves the windowed kernels uninstantiated (window_left >= 0
// is then rejected at launch); targets that never use a window build faster.
#ifdef MHA_FWD_DISABLE_SLIDING_WINDOW
inline constexpr bool kSlidingWindowEnabled = false;
#else
inline constexpr bool kSlidingWindowEnabled = true;
#endif

// True for the XeFmhaFwdConfig of a causal kernel, which has a sliding-window variant.
template <class Config, class = void>
inline constexpr bool kHasLocalVariant = false;
template <class Config>
inline constexpr bool kHasLocalVariant<Config, std::void_t<typename Config::WithLocal>> = Config::kCausal;

// One query token sees all its keys, so decode selectors run a non-causal kernel for it; the causal
// windowed kernel of the same configuration serves a window.
template <class Config, class = void>
inline constexpr bool kHasCausalLocalVariant = false;
template <class Config>
inline constexpr bool kHasCausalLocalVariant<Config, std::void_t<typename Config::WithCausalLocal>> = true;

// KV tile size of the selected configuration; the default page size is a multiple of it.
template <class Select>
int fmha_fwd_kv_tile_size(Select&& select) {
  return select([](auto config, auto...) { return decltype(config)::kKvTileSize; });
}

template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Config,
          class Schedule = XeFmhaFwdSchedule<MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>>
cutlass::Status fmha_fwd_make_operation(Config, FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation,
                                        Schedule = {}) {
  using Scheduler = typename Schedule::Scheduler;
  constexpr bool DisableGqaKVPrefetch = Schedule::DisableGqaKVPrefetch < 0
      ? Config::kDisableGqaKVPrefetch
      : Schedule::DisableGqaKVPrefetch != 0;
  constexpr bool DisableSplitKVPrefetch = Schedule::DisableGqaKVPrefetch > 0;
#if INTEL_TARGET_XE35
  if constexpr (Config::kKvDequantEnabled && !Schedule::DecodeVarLen) {
    if (fmha_use_kv_dequant<typename Config::Traits::ElementMma, Config::Traits::BlockScale>(args)) {
      int64_t const length = int64_t(args.seq_len_kv_cache) + args.seq_len_kv;
      int const row_alignment = args.page_size > 0 ? args.page_size : Config::kKvTileSize;
      int64_t const sequence_rows = args.page_table != nullptr
          ? int64_t(args.max_pages_per_seq) * args.page_size
          : (length + row_alignment - 1) / row_alignment * row_alignment;
      constexpr int64_t kMaxKvRows = (1 << 24) - 1;
      int64_t const rows = args.batch > 0 && sequence_rows > 0
          && sequence_rows <= kMaxKvRows / args.batch ? int64_t(args.batch) * sequence_rows : 0;
      auto stride_fits_i32 = [&](FmhaFwdStride const& s) {
        constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
        return s.seq >= 0 && s.head >= 0 && s.batch >= 0
            && s.seq <= kMaxInt && s.head <= kMaxInt
            && (args.batch <= 1 || s.batch <= kMaxInt);
      };
      if (args.queue == nullptr || args.k == nullptr || args.v == nullptr || args.batch <= 0
          || args.num_heads_kv <= 0 || length <= 0 || args.seq_len_kv_cache < 0
          || args.head_size_qk <= 0 || args.head_size_vo <= 0
          || args.head_size_qk % 16 != 0 || args.head_size_vo % 16 != 0
          || args.page_size < 0 || args.kv_pool_rows < 0
          || (args.kv_pool_rows > 0 && args.page_table == nullptr)
          || (args.page_table != nullptr && (args.page_size <= 0 || args.max_pages_per_seq <= 0
              || length > sequence_rows))
          || (isVarLen && (args.cu_seqlens_kv == nullptr
              || fmha_is_nhd(args.stride_k, args.num_heads_kv)
                  != fmha_is_nhd(args.stride_v, args.num_heads_kv)))
          || !stride_fits_i32(args.stride_k) || !stride_fits_i32(args.stride_v)
          || rows <= 0
          || rows > std::numeric_limits<int>::max() / args.num_heads_kv
              / std::max(args.head_size_qk, args.head_size_vo)
          || (Config::Traits::BlockScale && (args.block_scale_k == nullptr || args.block_scale_v == nullptr))) {
        return fmha_reject(args, "Invalid KV dequantization shape, buffers or page capacity");
      }
      using Preconverted = typename Config::PreconvertedFormat;
      constexpr bool kFoldBlockScale = Config::Traits::BlockScale && !Preconverted::BlockScale;
      auto dequant = std::make_unique<
          FmhaKvDequantOperation<typename Preconverted::ElementK, kFoldBlockScale>>(
              args, Config::kKvTileSize);
      using Converted = typename Config::template WithKvFormat<Preconverted>;
      std::unique_ptr<FmhaFwdOperation> attention;
      auto const status = Converted::template make_operation<isVarLen, Scheduler, DisableGqaKVPrefetch,
          Schedule::BlhdLayout, PagedKVOnly, DisableSplitKVPrefetch, Schedule::DecodeVarLen>(
              dequant->converted_arguments(), attention);
      if (status != cutlass::Status::kSuccess) return status;
      dequant->set_attention(std::move(attention));
      operation = std::move(dequant);
      return cutlass::Status::kSuccess;
    }
  }
#endif
  if constexpr (Config::kKvDequantOnly) {
    return fmha_reject(args, "This tile configuration requires the KV dequantization pre-pass");
  } else {
    auto make = [&](auto fast) {
      return Config::template make_operation<isVarLen, Scheduler, DisableGqaKVPrefetch,
                           Schedule::BlhdLayout, PagedKVOnly, DisableSplitKVPrefetch,
                           Schedule::DecodeVarLen, decltype(fast)::value>(args, operation);
    };
    if constexpr (FastExp && Config::kFullFp8Qkv) {
      if (args.fast_exp) {
        return make(std::true_type{});
      }
    }
    return make(std::false_type{});
  }
}

// Builds the launch of the selected configuration in `operation`.
template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Select>
cutlass::Status fmha_fwd_prepare(FmhaFwdArguments const& args, Select&& select,
                                 std::unique_ptr<FmhaFwdOperation>& operation) {
  if (!fmha_valid_softmax_scale(args.softmax_scale)) {
    return fmha_reject(args, "FMHA softmax_scale must be finite and positive");
  }
  if (!fmha_kv_length_fits(args) || args.seq_len_qo > kFmhaMaxBlock2DRows ||
      int64_t(args.batch) * args.num_heads_q > std::numeric_limits<int>::max()) {
    return fmha_reject(args, "FMHA sequence length or batch-head count exceeds the kernel range");
  }
  // A sliding window runs the windowed variant of a causal configuration.
  auto make = [&](auto config, auto... schedule) {
    using Config = decltype(config);
    if constexpr (kSlidingWindowEnabled && kHasLocalVariant<Config>) {
      if (args.window_left >= 0) {
        return fmha_fwd_make_operation<isVarLen, PagedKVOnly, FastExp>(
            typename Config::WithLocal{}, args, operation, schedule...);
      }
    } else if constexpr (kSlidingWindowEnabled && kHasCausalLocalVariant<Config>) {
      if (args.window_left >= 0 && args.is_causal && args.seq_len_qo == 1) {
        return fmha_fwd_make_operation<isVarLen, PagedKVOnly, FastExp>(
            typename Config::WithCausalLocal{}, args, operation, schedule...);
      }
    }
    return fmha_fwd_make_operation<isVarLen, PagedKVOnly, FastExp>(config, args, operation, schedule...);
  };
  return select([&](auto config, auto... schedule) {
    if constexpr (isVarLen && sizeof...(schedule) == 0) {
      if constexpr (decltype(config)::Traits::kGqaFusion) {
        if (fmha_blhd_layout(args)) {
          using Scheduler = MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>;
          return make(config, XeFmhaFwdSchedule<Scheduler, -1, true>{});
        }
      }
    }
    return make(config, schedule...);
  });
}

// Selects the format from args.dtype_q / args.dtype_kv / args.mma_dtype among `formats`, then
// prepares the launch of the configuration `select_for(Format{}, visit)` chooses, runs it on
// args.queue and waits. Returns 0 on success and -1 otherwise.
template <bool isVarLen, bool PagedKVOnly = false, bool FastExp = false, class Formats, class SelectFor>
int fmha_fwd_run(Formats formats, FmhaFwdArguments const& args, SelectFor&& select_for) {
  return fmha_dispatch_dtype(formats, args.dtype_q, args.dtype_kv, args.mma_dtype, [&](auto format) {
    std::unique_ptr<FmhaFwdOperation> operation;
    auto select = [&](auto&& visit) { return select_for(format, visit); };
    if (fmha_fwd_prepare<isVarLen, PagedKVOnly, FastExp>(args, select, operation) != cutlass::Status::kSuccess) {
      return -1;
    }
    operation->run();
    MHA_NAMESPACE::sync_after_launch(*args.queue);
    return 0;
  }, args.error_message);
}

template <class Select, class Format, class Visit, class = void>
struct has_select_sku1 : std::false_type {};

template <class Select, class Format, class Visit>
struct has_select_sku1<Select, Format, Visit,
    std::void_t<decltype(Select::template select_sku1<Format>(
        std::declval<FmhaFwdArguments const&>(), std::declval<Visit&>()))>> : std::true_type {};

// Select::select_sku1 on CRI SKU1 when Select has it, Select::select otherwise. A function
// template so that the discarded branch is not instantiated for a Select without select_sku1.
template <class Select, class Format, class Visit>
auto fmha_fwd_select(FmhaFwdArguments const& args, Visit&& visit) {
  if constexpr (has_select_sku1<Select, Format, Visit>::value) {
    if (cute::is_cri_sku1(*args.queue)) {
      return Select::template select_sku1<Format>(args, visit);
    }
  }
  return Select::template select<Format>(args, visit);
}

// fmha_fwd_run() over `formats` with the configurations of the entry point selector `Select`.
template <bool isVarLen, class Select, bool PagedKVOnly = false, bool FastExp = false, class Formats>
int fmha_fwd_run_select(Formats formats, FmhaFwdArguments const& args) {
  return fmha_fwd_run<isVarLen, PagedKVOnly, FastExp>(formats, args, [&](auto format, auto&& visit) {
    return fmha_fwd_select<Select, decltype(format)>(args, visit);
  });
}

// Runs `Select` restricted to the Part-th format of Select::Formats. Parts past the end of the
// list are never dispatched to and return -1.
template <bool isVarLen, class Select, int Part, bool PagedKVOnly = false, bool FastExp = false>
int fmha_fwd_run_part(FmhaFwdArguments const& args) {
  using Formats = FormatList<typename Select::Formats>;
  if constexpr (Part < Formats::size) {
    using Format = typename Formats::template at<Part>;
    return fmha_fwd_run_select<isVarLen, Select, PagedKVOnly, FastExp>(dtype::List<Format>{}, args);
  } else {
    return -1;
  }
}

} // namespace MHA_NAMESPACE::device::detail
