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
    \brief Example driver for the FMHA forward application API.

    Initializes the problem described by the command line options (device buffers, page table,
    scales), runs it through an application API from applications/flash_attention_v2/device,
    then verifies the result and measures performance.
*/
#pragma once

#include "flash_attention_v2/device/mha_fwd_entry.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include <cute/tensor.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "helper.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "cutlass/util/reference/host/gemm_complex.h"
#include "sycl_common.hpp"
#include "06_xe_fmha_fwd_options.hpp"

// Helpers only this example uses; the application headers carry what the API itself needs.
namespace cutlass::mha::device::detail {

namespace dtype {

template <class F, class L> inline constexpr bool contains = false;
template <class F, class... Formats>
inline constexpr bool contains<F, List<Formats...>> = (std::is_same_v<F, Formats> || ...);

} // namespace dtype

// Whether the selected kernel packs the GQA group into its Q rows, which sets the scaleQ layout.
template <class Select>
bool fmha_fwd_packs_gqa_q(Select&& select) {
  return select([](auto config, auto... schedule) {
    return (decltype(config)::Traits::kGqaFusion || ... ||
            is_same_v<typename decltype(schedule)::Scheduler,
                      MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>);
  });
}

} // namespace cutlass::mha::device::detail

using namespace cute;

///////////////////////////////////////////////////////////////////////////////////////////////////

// 3 input matrices: (K)eys, (Q)ueries and (V)alues.
using LayoutQ = cutlass::layout::RowMajor;
using LayoutK = cutlass::layout::ColumnMajor;
using LayoutV = cutlass::layout::RowMajor;
using LayoutO = cutlass::layout::RowMajor;

using HNDQLayoutStep = Step<_1, _0, _2, _3>;
using HNDVLayoutStep = Step<_0, _1, _2, _3>;
using NHDQLayoutStep = Step<_2, _0, _1, _3>;
using NHDVLayoutStep = Step<_0, _2, _1, _3>;

static constexpr int GROUP_SIZE = cutlass::mha::device::detail::kFmhaBlockScaleGroupSize;

// `Format` is a data format of cutlass::mha::device::detail::dtype. DecodeVarLen generates
// single-token decode requests with variable KV cache lengths instead of variable prefill lengths.
template <class Format, bool isVarLen = false, bool DecodeVarLen = false,
          bool EnableFastExp = false>
struct FmhaFwdExampleRunner {
  static_assert(!DecodeVarLen || isVarLen, "DecodeVarLen requires isVarLen");

  using FmhaFwdArguments = cutlass::mha::device::FmhaFwdArguments;
  using FmhaFwdOperation = cutlass::mha::device::detail::FmhaFwdOperation;

  using Traits = cutlass::mha::device::detail::XeFmhaFwdTraits<
      Format::BlockScale, typename Format::ElementQ, typename Format::ElementK,
      typename Format::ElementV, typename Format::ElementScale,
      /*kGqaFusion=*/false, bfloat16_t, typename Format::ElementMma>;

  using StrideQ = Stride<int, _1, int, int>;
  using StrideK = Stride<int, _1, int, int>;
  using StrideV = Stride<_1, int, int, int>;
  using StrideO = Stride<int, _1, int, int>;

  using ElementQ = typename Traits::ElementQ;
  using ElementK = typename Traits::ElementK;
  using ElementV = typename Traits::ElementV;
  using ElementO = typename Traits::ElementO;
  static constexpr bool QuantizeQ = Traits::QuantizeQ;
  using ElementS = typename Traits::ElementS;
  using ElementMma = typename Traits::ElementMma;
  static constexpr bool FP4Input = sizeof_bits_v<ElementQ> < 8;
  static constexpr bool F8kvF16mma = Traits::F8kvF16mma;
  static constexpr bool PerTensorScale = Traits::PerTensorScale;

  using ProblemShapeType = cutlass::mha::kernel::FMHAProblemShape<isVarLen>;

  //
  // Data members
  //

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;

  static constexpr bool BlockScale = Traits::BlockScale;

  // Whether the selected kernel packs the GQA group into its Q rows (sets the scaleQ layout).
  bool packs_gqa_q = false;
  bool use_fast_exp = false;

  using ElementScale = typename Traits::ElementScale;

  cutlass::DeviceAllocation<ElementScale> block_scaleQ;
  cutlass::DeviceAllocation<ElementScale> block_scaleK;
  cutlass::DeviceAllocation<ElementScale> block_scaleV;

  ElementScale scale_k = ElementScale(1);
  ElementScale scale_v = ElementScale(1);
  ElementScale scale_q = ElementScale(1);
  // Device copies of scale_q, scale_k and scale_v, the per-tensor descales the kernel reads.
  cutlass::DeviceAllocation<float> block_descale;

  std::vector<int> cumulative_scale_q;

  uint64_t seed = 0;

  cutlass::DeviceAllocation<ElementQ> block_Q;
  cutlass::DeviceAllocation<ElementK> block_K;
  cutlass::DeviceAllocation<ElementV> block_V;
  cutlass::DeviceAllocation<ElementO> block_O;

  // Cache busting: for small problem shapes the whole working set (Q/K/V/caches/O) fits in
  // the GPU caches, so every benchmark iteration after the first one reads from L1/L2 and the
  // reported bandwidth/TFlops are far too optimistic. When the working set is below
  // kMinWorkingSetBytes we allocate several independently initialized samples and rotate through
  // them, so each iteration touches different data in a different (cold) memory region. Verification
  // uses the inputs belonging to the sample that produced the checked output.
  // kMaxReplicas bounds the number of samples. The allocation is also capped by the number of
  // warmup and timed launches, since samples beyond that count cannot be used.
  static constexpr std::size_t kMinWorkingSetBytes = 128ull * 1024 * 1024;
  static constexpr int kMaxReplicas = 100;
  int num_of_samples = 1;
  int verify_replica = 0;  // replica whose output buffer holds the most recent kernel result
  std::size_t count_Q = 0;
  std::size_t count_K = 0;
  std::size_t count_V = 0;
  std::size_t count_O = 0;
  std::size_t count_scaleK = 0;
  std::size_t count_scaleV = 0;

  // BLHD (NHD) strides for Q/K/V/O. The kernels read the layout from the strides.
  static bool use_blhd_strides(Options const& options) {
    return options.layout == "blhd";
  }

  /// Pointer to replica `r` of a buffer holding `num_of_samples` copies of `count` elements.
  template <class Element>
  static Element* replica_ptr(cutlass::DeviceAllocation<Element>& block, std::size_t count, int r) {
    auto* base = reinterpret_cast<char*>(block.get());
    return reinterpret_cast<Element*>(base + std::size_t(r) * cutlass::DeviceAllocation<Element>::bytes(count));
  }

  std::vector<int> cumulative_seqlen_q;
  std::vector<int> cumulative_seqlen_kv;
  // --cu_seqlens_q / --cu_seqlens_kv: caller-given cumulative lengths instead of generated ones.
  std::vector<int> given_cu_seqlens_q;
  std::vector<int> given_cu_seqlens_kv;
  bool uniform_decode_lengths = false;
  std::vector<int> cumulative_seqlen_kv_cache;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_q;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_kv;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_kv_cache;

  // Paged KV: page size, physical page of every logical page (sequence_page_offsets[b] is the
  // first logical page of sequence b) and the page table handed to the API.
  int page_size = 0;
  std::vector<int> page_mapping;
  std::vector<int> sequence_page_offsets;
  cutlass::DeviceAllocation<int> page_table;
  int page_pool_rows = 0;

  //
  // Methods
  //

  // Token multiples, not sequence lengths: round generated lengths up; validate supplied
  // cumulative lengths without changing them. For example, 32 rounds a sampled 729 to 736.
  struct VarlenLengthGranularity {
    int qo_tokens;  // Shared query/output sequence boundaries.
    int kv_tokens;
    int kv_cache_tokens;
  };

  VarlenLengthGranularity varlen_length_granularity(
      int num_heads_q, int head_size_qk, int head_size_vo, bool blhd_layout) const {
    constexpr int cacheline_bytes = 64;
    // Preserve the existing cache-length generation policy independently of layout.
    constexpr int kv_cache_tokens = 128;

    auto tokens_for_byte_alignment = [](int bytes_per_token) {
      return cacheline_bytes / std::gcd(bytes_per_token, cacheline_bytes);
    };
    // BLHD stores all heads of a token together; BHLD keeps the tokens of one head contiguous.
    int const heads = blhd_layout ? num_heads_q : 1;
    int const q_token_bytes = heads * head_size_qk * sizeof_bits_v<ElementQ> / 8;
    int const o_token_bytes = heads * head_size_vo * sizeof_bits_v<ElementO> / 8;
    // Q/O share sequence boundaries; power-of-two granularities combine by taking the maximum.
    int const qo_tokens = std::max(tokens_for_byte_alignment(q_token_bytes),
                                   tokens_for_byte_alignment(o_token_bytes));
    // This runner places K/V sequences of both layouts at page boundaries; page allocation
    // rounds storage capacity, so logical lengths need no extra rounding here.
    return {qo_tokens, 1, kv_cache_tokens};
  }

  // Every cumulative length must keep a sequence start aligned (what the generator's rounding guarantees).
  bool check_given_cu_seqlens(int num_heads_q, int head_size_qk, int head_size_vo, bool blhd_layout) const {
    auto const granularity = varlen_length_granularity(num_heads_q, head_size_qk, head_size_vo, blhd_layout);
    auto check = [](std::vector<int> const& cu, int align, char const* name) {
      for (int c : cu) {
        if (c % align != 0) {
          std::cerr << "Invalid --" << name << ": every entry must be a multiple of " << align
                    << " tokens for this layout and head size (got " << c << ")" << std::endl;
          return false;
        }
      }
      return true;
    };
    return check(given_cu_seqlens_q, granularity.qo_tokens, "cu_seqlens_q")
        && check(given_cu_seqlens_kv, granularity.kv_tokens, "cu_seqlens_kv");
  }

  template<class ProblemShape>
  auto initialize_varlen(const ProblemShape& problem_size, bool blhd_layout) {
    int num_batches = get<0>(problem_size);

    cumulative_seqlen_q = {0};
    cumulative_seqlen_kv = {0};
    cumulative_seqlen_kv_cache = {0};

    // Explicit cumulative lengths bypass random generation and are used unchanged.
    if (!given_cu_seqlens_q.empty()) {
      cumulative_seqlen_q = given_cu_seqlens_q;
      cumulative_seqlen_kv = given_cu_seqlens_kv;
      cumulative_seqlen_kv_cache.assign(num_batches + 1, 0);
      return varlen_problem_shapes(problem_size);
    }

    // No explicit lengths: sample each sequence, then round up to its token multiple.
    // generate Q as --b times
    //    gaussian (--Q, --Q / 2) sampled positive
    //    track cumulative 
    std::mt19937 rng(static_cast<std::uint32_t>(0x202305151552ull));  // it uses the low 32 bits
    std::normal_distribution<double> dist_q(get<3>(problem_size), get<3>(problem_size) / 2);
    std::normal_distribution<double> dist_kv(get<4>(problem_size), get<4>(problem_size) / 2);
    std::normal_distribution<double> dist_kv_cache(get<5>(problem_size), get<5>(problem_size) / 2);

    auto const granularity =
        varlen_length_granularity(get<1>(problem_size), get<6>(problem_size), get<7>(problem_size), blhd_layout);
    auto generate_positive_int = [](auto& dist, auto& gen) {
      int result = 0;
      do {
        result = static_cast<int>(dist(gen));
      } while (result <= 0);
      return result;
    };

    for (int i = 0; i < num_batches; i++) {
      int seqlen_q = DecodeVarLen ? 1 : cutlass::round_up(generate_positive_int(dist_q, rng), granularity.qo_tokens);
      int seqlen_kv = DecodeVarLen ? 1 : get<4>(problem_size) == 0
          ? 0
          : cutlass::round_up(generate_positive_int(dist_kv, rng), granularity.kv_tokens);
      int seqlen_kv_cache = get<5>(problem_size) == 0 ? 0
          : DecodeVarLen ? (uniform_decode_lengths ? get<5>(problem_size) : generate_positive_int(dist_kv_cache, rng))
          : cutlass::round_up(generate_positive_int(dist_kv_cache, rng), granularity.kv_cache_tokens);

      cumulative_seqlen_q.push_back(cumulative_seqlen_q.back() + seqlen_q);
      cumulative_seqlen_kv.push_back(cumulative_seqlen_kv.back() + seqlen_kv);
      cumulative_seqlen_kv_cache.push_back(cumulative_seqlen_kv_cache.back() + seqlen_kv_cache);
    }

    return varlen_problem_shapes(problem_size);
  }

  // From the filled cumulative_seqlen_{q,kv,kv_cache}: the init shape (one batch holding the totals) and
  // the launch shape (variable lengths bounded by the longest sequence).
  template<class ProblemShape>
  auto varlen_problem_shapes(const ProblemShape& problem_size) {
    int num_batches = get<0>(problem_size);
    int max_seqlen_q = 0;
    int max_seqlen_kv = 0;
    int max_seqlen_kv_cache = 0;

    if constexpr (BlockScale) {
      cumulative_scale_q = {0};
    }

    for (int i = 0; i < num_batches; i++) {
      int seqlen_q = cumulative_seqlen_q[i + 1] - cumulative_seqlen_q[i];
      max_seqlen_q = std::max(max_seqlen_q, seqlen_q);
      max_seqlen_kv = std::max(max_seqlen_kv, cumulative_seqlen_kv[i + 1] - cumulative_seqlen_kv[i]);
      max_seqlen_kv_cache = std::max(max_seqlen_kv_cache, cumulative_seqlen_kv_cache[i + 1] - cumulative_seqlen_kv_cache[i]);
      if constexpr (BlockScale) {
        int scale_len_q = cute::ceil_div(seqlen_q, GROUP_SIZE);
        cumulative_scale_q.push_back(cumulative_scale_q.back() + scale_len_q);
      }
    }

    ProblemShape problem_size_for_init = problem_size;
    get<0>(problem_size_for_init) = 1;
    get<3>(problem_size_for_init) = cumulative_seqlen_q.back();
    get<4>(problem_size_for_init) = cumulative_seqlen_kv.back();
    get<5>(problem_size_for_init) = cumulative_seqlen_kv_cache.back();

    ProblemShapeType problem_size_for_launch;
    problem_size_for_launch.batch = get<0>(problem_size);
    problem_size_for_launch.num_heads_q = get<1>(problem_size);
    problem_size_for_launch.num_heads_kv = get<2>(problem_size);
    problem_size_for_launch.seq_len_qo = cutlass::mha::VariableLength{max_seqlen_q};
    problem_size_for_launch.seq_len_kv = cutlass::mha::VariableLength{max_seqlen_kv};
    problem_size_for_launch.seq_len_kv_cache = cutlass::mha::VariableLength{max_seqlen_kv_cache};
    problem_size_for_launch.head_size_qk = get<6>(problem_size);
    problem_size_for_launch.head_size_vo = get<7>(problem_size);

    return cute::make_tuple(problem_size_for_init, problem_size_for_launch);
  }

  // Bounded slice + scalar conversion (see sycl_common.hpp convert_dtype / convert_dtype_host).
  // on_host stages the slice through the host, so host verification launches no conversion kernels.
  template <typename SrcT, typename DstT>
  static void convert_dtype_slice(
      bool on_host,
      SrcT const* source,
      std::size_t source_offset,
      std::size_t count,
      DstT* destination,
      float scalar = 1.0f) {
    if (on_host) {
      convert_dtype_host<SrcT, DstT, FmhaFwdExampleRunner>(source, source_offset, count, destination, scalar);
    } else {
      convert_dtype<SrcT, DstT, FmhaFwdExampleRunner>(source, source_offset, count, destination, scalar);
    }
  }

  template <bool GroupRows, typename DstT, typename SrcT, typename ScaleT,
            typename ScaleOffsetFn>
  static void apply_scale_slice(
      DstT* destination,
      SrcT const* source,
      std::size_t rows,
      std::size_t columns,
      ScaleT const* scale,
      ScaleOffsetFn scale_offset) {
    static_assert(cute::sizeof_bits_v<SrcT> >= 8);
    static_assert(cute::sizeof_bits_v<DstT> >= 8);

    std::size_t const element_count = rows * columns;
    std::size_t const scale_outer = GroupRows ? columns : rows;
    std::size_t const scale_groups = cute::ceil_div(GroupRows ? rows : columns, std::size_t(GROUP_SIZE));
    std::vector<SrcT> source_host(element_count);
    std::vector<DstT> destination_host(element_count);
    std::vector<ScaleT> scale_host(scale_outer * scale_groups);
    std::vector<std::size_t> scale_offsets(scale_host.size());
    std::size_t min_scale_offset = std::numeric_limits<std::size_t>::max();
    std::size_t max_scale_offset = 0;

    compat::memcpy<SrcT>(source_host.data(), source, element_count);
    for (std::size_t outer = 0; outer < scale_outer; ++outer) {
      for (std::size_t group = 0; group < scale_groups; ++group) {
        std::size_t const index = outer * scale_groups + group;
        scale_offsets[index] = scale_offset(outer, group);
        min_scale_offset = std::min(min_scale_offset, scale_offsets[index]);
        max_scale_offset = std::max(max_scale_offset, scale_offsets[index]);
      }
    }
    std::vector<ScaleT> scale_storage(max_scale_offset - min_scale_offset + 1);
    compat::memcpy<ScaleT>(
        scale_storage.data(), scale + min_scale_offset, scale_storage.size());
    compat::wait();

    for (std::size_t index = 0; index < scale_host.size(); ++index) {
      scale_host[index] = scale_storage[scale_offsets[index] - min_scale_offset];
    }

    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < columns; ++column) {
        std::size_t const element_index = row * columns + column;
        std::size_t const scale_index = GroupRows
            ? column * scale_groups + row / GROUP_SIZE
            : row * scale_groups + column / GROUP_SIZE;
        destination_host[element_index] = static_cast<DstT>(static_cast<float>(source_host[element_index]) * static_cast<float>(scale_host[scale_index]));
      }
    }

    compat::memcpy<DstT>(destination, destination_host.data(), element_count);
    compat::wait();
  }

  template <typename LowpT, typename DeqT>
  static float make_dequantization_scale() {
    float const lowp_max = float(cutlass::platform::numeric_limits<LowpT>::max());
    float const highp_max = std::min(float(cutlass::platform::numeric_limits<DeqT>::max()),
                                     float(cutlass::platform::numeric_limits<half_t>::max()));
    float const max_scale = highp_max / lowp_max;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> distribution(1.0f, max_scale / 2.0f);
    return distribution(gen);
  }

  template <typename HighpT, typename LowpT>
  static float make_quantization_scale() {
    float const data_max = float(cutlass::max_for_test<HighpT>);
    float const lowp_max = float(cutlass::platform::numeric_limits<LowpT>::max());

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> distribution(1.0f, 16.0f);
    return data_max / lowp_max * distribution(gen);
  }

  // Computes the FP32 attention reference into block_ref_O: Q/K/V are decoded (and dequantized)
  // to FP32, both GEMMs accumulate in FP32, softmax is evaluated in FP32 and the output stays FP32.
  // Only the in-kernel Q quantization of QuantizeQ is modelled, as it changes the operand values;
  // the kernel's other low-precision steps (P rounding, ElementO output) are not. verify_on_device
  // selects, at runtime, whether the QK^T/PV reference
  // GEMMs run on the host (CPU, via cutlass::reference::host::GemmComplex) or on the device
  // (via cutlass::reference::device::GemmComplex).
  bool compute_reference(ProblemShapeType shape, bool is_causal, int window_left, float softmax_scale,
                         bool blhd_layout, bool verify_on_device,
                         cutlass::DeviceAllocation<float>& block_ref_O) {
    if constexpr (isVarLen) {
      int max_seq_len_q = shape.seq_len_qo;
      int max_seq_len_kv = shape.seq_len_kv;
      int max_seq_len_kv_cache = shape.seq_len_kv_cache;
      shape.seq_len_qo = cutlass::mha::VariableLength{max_seq_len_q, cumulative_seqlen_q.data()};
      shape.seq_len_kv = cutlass::mha::VariableLength{max_seq_len_kv, cumulative_seqlen_kv.data()};
      if constexpr (BlockScale) {
        shape.seq_len_qo.cumulative_scale_length = cumulative_scale_q.data();
      }
      shape.seq_len_kv_cache = cutlass::mha::VariableLength{max_seq_len_kv_cache, cumulative_seqlen_kv_cache.data()};
    }

    auto batch = shape.batch;
    auto num_heads_q = shape.num_heads_q;
    auto num_heads_kv = shape.num_heads_kv;
    auto head_size_qk = shape.head_size_qk;
    auto head_size_vo = shape.head_size_vo;
    int seq_len_qo, seq_len_kv, seq_len_kv_cache;

    if (num_heads_kv <= 0 || num_heads_q <= 0 || num_heads_q % num_heads_kv != 0) {
      std::cerr << "Invalid GQA shape: num_heads_q must be divisible by positive num_heads_kv" << std::endl;
      return false;
    }

    // Per-tensor dequantization scales scale the FP32 QK product (s_q * s_k) and the FP32 output
    // (s_v); block scales are applied to the FP32 Q/K/V when they are materialized.
    float qk_alpha = 1.0f;
    float output_scale = 1.0f;
    if constexpr (PerTensorScale) {
      // With QuantizeQ, Q holds real values; scale_q is only the kernel's internal quantization step.
      qk_alpha = (QuantizeQ ? 1.0f : static_cast<float>(scale_q)) * static_cast<float>(scale_k);
      output_scale = static_cast<float>(scale_v);
    } else if constexpr (F8kvF16mma && !BlockScale) {
      qk_alpha = static_cast<float>(scale_k);
      output_scale = static_cast<float>(scale_v);
    }

    block_ref_O.reset(count_O);

    ElementQ* verify_Q = replica_ptr(block_Q, count_Q, verify_replica);
    ElementK* verify_K = replica_ptr(block_K, count_K, verify_replica);
    ElementV* verify_V = replica_ptr(block_V, count_V, verify_replica);
    std::vector<float> host_ref_O;
    if (!verify_on_device) {
      host_ref_O.resize(count_O);
    }

    std::vector<int> const& paged_kv_host = page_mapping;
    std::vector<int> const& sequence_page_offsets_host = sequence_page_offsets;

    if constexpr (BlockScale) {
      // V's scale application below evaluates physical_row_for_logical() once per logical
      // 32-row group and reuses it for the whole group, which is only correct if page
      // boundaries always land on 32-row boundaries.
      assert(page_size % GROUP_SIZE == 0 &&
             "V block-scale verification assumes page_size is a multiple of GROUP_SIZE");
    }

    int q_group_size = num_heads_q / num_heads_kv;
    cutlass::DeviceAllocation<float> block_Q_head;
    cutlass::DeviceAllocation<float> block_K_head;
    cutlass::DeviceAllocation<float> block_V_head;

    // Materialize one batch and one KV head at a time. The K/V workspace is
    // reused by every Q head in the corresponding GQA group.
    for (int b = 0; b < batch; b++) {
      if constexpr (isVarLen) {
        auto logical_seq_shape = cutlass::mha::apply_variable_length(make_shape(shape.seq_len_qo, shape.seq_len_kv, shape.seq_len_kv_cache), b);
        seq_len_qo = get<0>(logical_seq_shape);
        seq_len_kv = get<1>(logical_seq_shape);
        seq_len_kv_cache = get<2>(logical_seq_shape);
      } else {
        seq_len_qo = shape.seq_len_qo;
        seq_len_kv = shape.seq_len_kv;
        seq_len_kv_cache = shape.seq_len_kv_cache;
      }
      int seq_len_kv_total = seq_len_kv + seq_len_kv_cache;
      int physical_kv_rows = page_pool_rows > 0
          ? page_pool_rows
          : ceil_div(seq_len_kv_total, page_size) * page_size;
      std::size_t const rows_before_batch = page_pool_rows > 0
          ? 0
          : static_cast<std::size_t>(sequence_page_offsets_host[b]) * page_size;
      std::size_t q_batch_base;
      if constexpr (isVarLen) {
        // BHLD and BLHD both start sequence b at token cumulative_seqlen_q[b].
        q_batch_base = static_cast<std::size_t>(cumulative_seqlen_q[b]) * num_heads_q * head_size_qk;
      } else {
        q_batch_base = static_cast<std::size_t>(b) * num_heads_q * seq_len_qo * head_size_qk;
      }
      std::size_t const kv_batch_base = rows_before_batch * num_heads_kv * head_size_qk;
      std::size_t o_batch_base;
      if constexpr (isVarLen) {
        o_batch_base = static_cast<std::size_t>(cumulative_seqlen_q[b]) * num_heads_q * head_size_vo;
      } else {
        o_batch_base = static_cast<std::size_t>(b) * num_heads_q * seq_len_qo * head_size_vo;
      }

      std::size_t const q_head_count = static_cast<std::size_t>(seq_len_qo) * head_size_qk;
      std::size_t const kv_head_count = static_cast<std::size_t>(seq_len_kv_total) * head_size_qk;
      std::size_t const v_head_count = static_cast<std::size_t>(seq_len_kv_total) * head_size_vo;
      block_Q_head.reset(q_head_count);
      block_K_head.reset(kv_head_count);
      block_V_head.reset(v_head_count);

      auto physical_row_for_logical = [&](std::size_t logical_row) {
        std::size_t const page_size_ = static_cast<std::size_t>(page_size);
        std::size_t const page_index = logical_row / page_size_;
        std::size_t const page_offset = logical_row % page_size_;
        int const physical_page_id = paged_kv_host[static_cast<std::size_t>(sequence_page_offsets_host[b]) + page_index];
        return static_cast<std::size_t>(physical_page_id) * page_size_ + page_offset;
      };

      for (int kv_head = 0; kv_head < num_heads_kv; ++kv_head) {
        ElementScale const* scale_k_head = nullptr;
        ElementScale const* scale_v_head = nullptr;
        int scale_rows_k = 0;
        int scale_groups_v = 0;
        if constexpr (BlockScale) {
          int const scale_k_groups = cute::ceil_div(head_size_qk, GROUP_SIZE);
          scale_rows_k = cutlass::round_up(
              physical_kv_rows, cutlass::mha::kernel::kBlockScaleRowAlign);
          scale_groups_v = cute::ceil_div(scale_rows_k, GROUP_SIZE);

          std::size_t scale_k_batch_base;
          std::size_t scale_v_batch_base;
          if constexpr (isVarLen) {
            scale_k_batch_base = rows_before_batch * num_heads_kv * scale_k_groups;
            scale_v_batch_base = static_cast<std::size_t>(num_heads_kv) * head_size_vo *
              cute::ceil_div(rows_before_batch, std::size_t(GROUP_SIZE));
          } else {
            std::size_t const scale_batch = page_pool_rows > 0 ? 0 : static_cast<std::size_t>(b);
            scale_k_batch_base = scale_batch * num_heads_kv *
                scale_rows_k * scale_k_groups;
            scale_v_batch_base = scale_batch * num_heads_kv *
                head_size_vo * scale_groups_v;
          }

          scale_k_head = replica_ptr(block_scaleK, count_scaleK, verify_replica) +
              scale_k_batch_base + static_cast<std::size_t>(kv_head) *
              scale_rows_k * scale_k_groups;
          scale_v_head = replica_ptr(block_scaleV, count_scaleV, verify_replica) +
              scale_v_batch_base + static_cast<std::size_t>(kv_head) *
              head_size_vo * scale_groups_v;
        }

        int const num_pages = ceil_div(seq_len_kv_total, page_size);
        for (int page = 0; page < num_pages; ++page) {
          int const physical_page_id = paged_kv_host[
              sequence_page_offsets_host[b] + page];
          int const current_copy_len = std::min(
              page_size, seq_len_kv_total - page * page_size);
          std::size_t const logical_row = static_cast<std::size_t>(page) * page_size;
          std::size_t const physical_row = static_cast<std::size_t>(physical_page_id) * page_size;
          if (!blhd_layout) {
            std::size_t const k_offset = kv_batch_base
                + static_cast<std::size_t>(kv_head) * physical_kv_rows * head_size_qk
                + physical_row * head_size_qk;
            std::size_t const v_offset = rows_before_batch * num_heads_kv * head_size_vo
                + static_cast<std::size_t>(kv_head) * physical_kv_rows * head_size_vo
                + physical_row * head_size_vo;
            convert_dtype_slice<ElementK, float>(
                !verify_on_device, verify_K, k_offset,
                static_cast<std::size_t>(current_copy_len) * head_size_qk,
                block_K_head.get() + logical_row * head_size_qk);
            convert_dtype_slice<ElementV, float>(
                !verify_on_device, verify_V, v_offset,
                static_cast<std::size_t>(current_copy_len) * head_size_vo,
                block_V_head.get() + logical_row * head_size_vo);
          } else {
            for (int row = 0; row < current_copy_len; ++row) {
              std::size_t const source_row = physical_row + row;
              std::size_t const destination_row = logical_row + row;
              std::size_t const k_offset = isVarLen
                  ? kv_batch_base + source_row * num_heads_kv * head_size_qk
                      + static_cast<std::size_t>(kv_head) * head_size_qk
                  : static_cast<std::size_t>(b) * get<3>(stride_K)
                  + source_row * get<0>(stride_K)
                  + static_cast<std::size_t>(kv_head) * get<2>(stride_K);
              std::size_t const v_offset = isVarLen
                  ? rows_before_batch * num_heads_kv * head_size_vo
                      + source_row * num_heads_kv * head_size_vo
                      + static_cast<std::size_t>(kv_head) * head_size_vo
                  : static_cast<std::size_t>(b) * get<3>(stride_V)
                  + source_row * get<1>(stride_V)
                  + static_cast<std::size_t>(kv_head) * get<2>(stride_V);
              convert_dtype_slice<ElementK, float>(
                  !verify_on_device, verify_K, k_offset, head_size_qk,
                  block_K_head.get() + destination_row * head_size_qk);
              convert_dtype_slice<ElementV, float>(
                  !verify_on_device, verify_V, v_offset, head_size_vo,
                  block_V_head.get() + destination_row * head_size_vo);
            }
          }
        }

        if constexpr (BlockScale) {
          // V is fully materialized in logical row order above. Apply its
          // physical-page scale once per (batch, KV head), rather than once
          // per page segment.
          if constexpr (!FP4Input) {
            apply_scale_slice<true>(
                block_V_head.get(), block_V_head.get(),
                static_cast<std::size_t>(seq_len_kv_total), head_size_vo,
                scale_v_head,
                [&](std::size_t column, std::size_t group) {
                  std::size_t const physical_row = physical_row_for_logical(group * GROUP_SIZE);
                  // scale_v_head is laid out (head_size_vo, scale_groups_v, ...) with
                  // head_size_vo as the fastest-varying (stride-1) dimension, matching
                  // StrideScaleV = Stride<_1, int, int, int> in the collective mainloop.
                  return column + (physical_row / GROUP_SIZE) * head_size_vo;
                });
          }

          apply_scale_slice<false>(
              block_K_head.get(), block_K_head.get(),
              static_cast<std::size_t>(seq_len_kv_total), head_size_qk,
              scale_k_head,
              [&](std::size_t row, std::size_t group) {
                std::size_t const physical_row = physical_row_for_logical(row);
                return physical_row + group * scale_rows_k;
              });
        }

        float const* k_ptr = block_K_head.get();
        float const* v_ptr = block_V_head.get();
        std::vector<float> host_K_head;
        std::vector<float> host_V_head;
        if (!verify_on_device) {
          host_K_head.resize(kv_head_count);
          host_V_head.resize(v_head_count);
          compat::memcpy<float>(host_K_head.data(), block_K_head.get(), host_K_head.size());
          compat::memcpy<float>(host_V_head.data(), block_V_head.get(), host_V_head.size());
          compat::wait();
          k_ptr = host_K_head.data();
          v_ptr = host_V_head.data();
        }

        for (int q_in_group = 0; q_in_group < q_group_size; ++q_in_group) {
          int const q_head = kv_head * q_group_size + q_in_group;

          if (!blhd_layout) {
            std::size_t const q_offset = q_batch_base
                + static_cast<std::size_t>(q_head) * q_head_count;
            convert_dtype_slice<ElementQ, float>(
                !verify_on_device, verify_Q, q_offset, q_head_count, block_Q_head.get());
          } else {
            for (int row = 0; row < seq_len_qo; ++row) {
              std::size_t const q_offset = isVarLen
                  ? q_batch_base + static_cast<std::size_t>(row) * num_heads_q * head_size_qk
                      + static_cast<std::size_t>(q_head) * head_size_qk
                  : static_cast<std::size_t>(b) * get<3>(stride_Q)
                  + static_cast<std::size_t>(row) * get<0>(stride_Q)
                  + static_cast<std::size_t>(q_head) * get<2>(stride_Q);
              convert_dtype_slice<ElementQ, float>(
                  !verify_on_device, verify_Q, q_offset, head_size_qk,
                  block_Q_head.get() + static_cast<std::size_t>(row) * head_size_qk);
            }
          }

          if constexpr (BlockScale && !F8kvF16mma) {
            int const scale_q_groups = cute::ceil_div(head_size_qk, GROUP_SIZE);
            int const scale_q_rows = packs_gqa_q
                ? cutlass::round_up(q_group_size * seq_len_qo,
                                    cutlass::mha::kernel::kBlockScaleRowAlign)
                : seq_len_qo;
            std::size_t scale_q_batch_base;
            if (packs_gqa_q) {
              scale_q_batch_base = static_cast<std::size_t>(b) * num_heads_kv *
                  scale_q_rows * scale_q_groups;
            } else if constexpr (isVarLen) {
              scale_q_batch_base = static_cast<std::size_t>(cumulative_seqlen_q[b]) *
                  num_heads_q * scale_q_groups;
            } else {
              scale_q_batch_base = static_cast<std::size_t>(b) * num_heads_q *
                  scale_q_rows * scale_q_groups;
            }

            std::size_t scale_q_head_base;
            if (packs_gqa_q) {
              scale_q_head_base = scale_q_batch_base +
                  static_cast<std::size_t>(kv_head) * scale_q_rows * scale_q_groups +
                  static_cast<std::size_t>(q_in_group) * seq_len_qo;
            } else {
              scale_q_head_base = scale_q_batch_base +
                  static_cast<std::size_t>(q_head) * scale_q_rows * scale_q_groups;
            }
            apply_scale_slice<false>(
                block_Q_head.get(), block_Q_head.get(),
                static_cast<std::size_t>(seq_len_qo), head_size_qk,
                block_scaleQ.get() + scale_q_head_base,
                [&](std::size_t row, std::size_t group) {
                  return row + group * scale_q_rows;
                });
          }

          // QuantizeQ is part of the kernel contract: Q_mma = fp8(fp16(Q / scale_q)), dequantized by scale_q.
          if constexpr (QuantizeQ && PerTensorScale) {
            std::vector<float> q_tmp(q_head_count);
            compat::memcpy<float>(q_tmp.data(), block_Q_head.get(), q_tmp.size());
            compat::wait();
            float const sq = static_cast<float>(scale_q);
            for (float& q : q_tmp) {
              q = static_cast<float>(static_cast<ElementMma>(cutlass::half_t(q / sq))) * sq;
            }
            compat::memcpy<float>(block_Q_head.get(), q_tmp.data(), q_tmp.size());
            compat::wait();
          }

          std::vector<float> host_Q_head;
          if (!verify_on_device) {
            host_Q_head.resize(q_head_count);
            compat::memcpy<float>(host_Q_head.data(), block_Q_head.get(), host_Q_head.size());
            compat::wait();
          }
          std::size_t const offset_o = o_batch_base
              + static_cast<std::size_t>(q_head) * seq_len_qo * head_size_vo;
          cutlass::DeviceAllocation<float> block_ref_O_head;
          std::vector<float> host_ref_O_head;
          if (verify_on_device && blhd_layout) {
            block_ref_O_head.reset(static_cast<std::size_t>(seq_len_qo) * head_size_vo);
          } else if (!verify_on_device && blhd_layout) {
            host_ref_O_head.resize(static_cast<std::size_t>(seq_len_qo) * head_size_vo);
          }

          int q_chunk_size = 128; // Process 128 rows at a time
          for (int q_start = 0; q_start < seq_len_qo; q_start += q_chunk_size) {
            int q_end = std::min(seq_len_qo, q_start + q_chunk_size);
            int current_q_len = q_end - q_start;

            // S always ends up on the host: the device path D2H-copies its result here before the
            // (host-only) softmax below; the host path writes it here directly.
            std::vector<float> host_S(current_q_len * seq_len_kv_total);

            if (!verify_on_device) {
              // Q/K for the whole head were already mirrored to host_Q_head/host_K_head above.
              cutlass::TensorRef ref_Q(host_Q_head.data() + q_start * head_size_qk, LayoutQ::packed({current_q_len, head_size_qk}));
              cutlass::TensorRef ref_K(host_K_head.data(), LayoutK::packed({head_size_qk, seq_len_kv_total}));
              cutlass::TensorRef ref_S(host_S.data(), LayoutQ::packed({current_q_len, seq_len_kv_total}));

              // GEMM 1: S = Q_chunk * K^T (computed on host)
              cutlass::reference::host::GemmComplex({current_q_len, seq_len_kv_total, head_size_qk}, qk_alpha, ref_Q,
                                                      cutlass::ComplexTransform::kNone, ref_K, cutlass::ComplexTransform::kNone,
                                                      0.f, ref_S, ref_S, 0.f,
                                                      1,                               // batch_count
                                                      current_q_len * head_size_qk,    // batch_stride_Q
                                                      seq_len_kv_total * head_size_qk, // batch_stride_K
                                                      current_q_len * seq_len_kv_total,// batch_stride_S
                                                      current_q_len * seq_len_kv_total // batch_stride_S
              );
            } else {
              cutlass::DeviceAllocation<float> block_S;
              block_S.reset(current_q_len * seq_len_kv_total);

              cutlass::TensorRef ref_Q(block_Q_head.get() + q_start * head_size_qk, LayoutQ::packed({current_q_len, head_size_qk}));
              cutlass::TensorRef ref_K(k_ptr, LayoutK::packed({head_size_qk, seq_len_kv_total}));
              cutlass::TensorRef ref_S(block_S.get(), LayoutQ::packed({current_q_len, seq_len_kv_total}));

              // GEMM 1: S = Q_chunk * K^T
              cutlass::reference::device::GemmComplex({current_q_len, seq_len_kv_total, head_size_qk}, qk_alpha, ref_Q,
                                                      cutlass::ComplexTransform::kNone, ref_K, cutlass::ComplexTransform::kNone,
                                                      0.f, ref_S, ref_S, 0.f,
                                                      1,                               // batch_count
                                                      current_q_len * head_size_qk,    // batch_stride_Q
                                                      seq_len_kv_total * head_size_qk, // batch_stride_K
                                                      current_q_len * seq_len_kv_total,// batch_stride_S
                                                      current_q_len * seq_len_kv_total // batch_stride_S
              );

              compat::wait();
              compat::memcpy<float>(host_S.data(), block_S.get(), host_S.size());

              // delete this memory as it is no longer needed
              block_S.reset();
            }

            // The last query sits on the last KV row: with a window and no new KV rows, the last
            // min(seq_len_qo, cache) cached rows play the new ones.
            int ref_kv = seq_len_kv, ref_cache = seq_len_kv_cache;
            if (window_left >= 0 && ref_kv == 0) {
              ref_kv = cute::min(seq_len_qo, ref_cache);
              ref_cache -= ref_kv;
            }
            auto offset = ref_kv == 0 ? 0 : cute::min(seq_len_qo, ref_kv);
            auto discard_seq_coord = ref_kv == 0 ? 0 : seq_len_qo - offset;
            auto full_tile_offset = ref_kv - offset;
            if (is_causal) {
              // apply mask to S: keys after the query, and with a window the keys more than window_left before it
              for (int row = 0; row < current_q_len; row++) {
                int global_row = row + q_start; // Use global row index for masking check
                for (int col = window_left >= 0 ? 0 : seq_len_kv_cache; col < seq_len_kv_total; col++) {
                    int const key_pos = col - ref_cache - full_tile_offset;
                    int const query_pos = global_row - discard_seq_coord;
                    if (key_pos > query_pos || (window_left >= 0 && key_pos < query_pos - window_left))
                      host_S[col + row * seq_len_kv_total] = -INFINITY;
                }
              }
            }

            // compute max element per row of S
            std::vector<float> max_vec(current_q_len, -INFINITY);
            for (int row = 0; row < current_q_len; row++) {
              int idx = row * seq_len_kv_total;
              int max_idx = row;
              max_vec[max_idx] = host_S[idx++];
              for (int col = 1; col < seq_len_kv_total; col++, idx++) {
                if (max_vec[max_idx] < host_S[idx])
                  max_vec[max_idx] = host_S[idx];
              }
            }

            // Softmax in FP32: P = exp((S - row_max) * softmax_scale) / row_sum, computed in place
            // in host_S. Rows discarded by the causal mask, or fully masked, output zeros.
            for (int row = 0; row < current_q_len; row++) {
              int const global_row = row + q_start;
              float* const p_row = host_S.data() + static_cast<std::size_t>(row) * seq_len_kv_total;
              if ((is_causal && global_row < discard_seq_coord) || max_vec[row] == -INFINITY) {
                std::fill_n(p_row, seq_len_kv_total, 0.f);
                continue;
              }
              float sum = 0.f;
              for (int col = 0; col < seq_len_kv_total; col++) {
                p_row[col] = expf((p_row[col] - max_vec[row]) * softmax_scale);
                sum += p_row[col];
              }
              for (int col = 0; col < seq_len_kv_total; col++) {
                p_row[col] /= sum;
              }
            }

            // GEMM 2: O = s_v * (P_chunk * V), written as FP32 into the reference output.
            if (!verify_on_device) {
              float* ref_output = blhd_layout
                ? host_ref_O_head.data() + q_start * head_size_vo
                : host_ref_O.data() + offset_o + q_start * head_size_vo;
              cutlass::TensorRef ref_P(host_S.data(), LayoutQ::packed({current_q_len, seq_len_kv_total}));
              cutlass::TensorRef ref_V(host_V_head.data(), LayoutV::packed({seq_len_kv_total, head_size_vo}));
              cutlass::TensorRef ref_out(ref_output, LayoutO::packed({current_q_len, head_size_vo}));
              cutlass::reference::host::GemmComplex({current_q_len, head_size_vo, seq_len_kv_total}, output_scale, ref_P,
                                                      cutlass::ComplexTransform::kNone, ref_V, cutlass::ComplexTransform::kNone,
                                                      ElementS{0}, ref_out, ref_out, ElementS{0},
                                                      1,                               // batch_count
                                                      current_q_len * seq_len_kv_total,// batch_stride_P
                                                      seq_len_kv_total * head_size_vo, // batch_stride_V
                                                      current_q_len * head_size_vo,    // batch_stride_O
                                                      current_q_len * head_size_vo     // batch_stride_O
              );
            } else {
              float* ref_output = blhd_layout
                ? block_ref_O_head.get() + q_start * head_size_vo
                : block_ref_O.get() + offset_o + q_start * head_size_vo;
              cutlass::DeviceAllocation<float> block_P;
              block_P.reset(host_S.size());
              compat::memcpy<float>(block_P.get(), host_S.data(), host_S.size());
              cutlass::TensorRef ref_P(block_P.get(), LayoutQ::packed({current_q_len, seq_len_kv_total}));
              cutlass::TensorRef ref_V(v_ptr, LayoutV::packed({seq_len_kv_total, head_size_vo}));
              cutlass::TensorRef ref_out(ref_output, LayoutO::packed({current_q_len, head_size_vo}));
              cutlass::reference::device::GemmComplex({current_q_len, head_size_vo, seq_len_kv_total}, output_scale, ref_P,
                                                      cutlass::ComplexTransform::kNone, ref_V, cutlass::ComplexTransform::kNone,
                                                      ElementS{0}, ref_out, ref_out, ElementS{0},
                                                      1,                               // batch_count
                                                      current_q_len * seq_len_kv_total,// batch_stride_P
                                                      seq_len_kv_total * head_size_vo, // batch_stride_V
                                                      current_q_len * head_size_vo,    // batch_stride_O
                                                      current_q_len * head_size_vo     // batch_stride_O
              );
              compat::wait();
            }
          }

          if (blhd_layout) {
            for (int row = 0; row < seq_len_qo; ++row) {
              std::size_t const o_offset = isVarLen
                  ? o_batch_base + static_cast<std::size_t>(row) * num_heads_q * head_size_vo
                      + static_cast<std::size_t>(q_head) * head_size_vo
                  : static_cast<std::size_t>(b) * get<3>(stride_O)
                  + static_cast<std::size_t>(row) * get<0>(stride_O)
                  + static_cast<std::size_t>(q_head) * get<2>(stride_O);
              if (verify_on_device) {
                compat::memcpy<float>(block_ref_O.get() + o_offset,
                    block_ref_O_head.get() + static_cast<std::size_t>(row) * head_size_vo,
                    head_size_vo);
              } else {
                std::copy_n(host_ref_O_head.data() + static_cast<std::size_t>(row) * head_size_vo,
                            head_size_vo, host_ref_O.data() + o_offset);
              }
            }
          }
        }
      }
    }

    if (!verify_on_device) {
      // Copy the fully-computed host reference output to device memory once, then compare on the device below.
      compat::memcpy<float>(block_ref_O.get(), host_ref_O.data(), host_ref_O.size());
    }
    compat::wait();
    return true;
  }

  // Verifies the kernel output against the FP32 reference. The kernel's ElementO output is
  // converted to FP32 (exactly) for the comparison.
  bool verify(ProblemShapeType shape, bool is_causal, int window_left, float softmax_scale,
              bool blhd_layout, bool verify_on_device = true) {
    cutlass::DeviceAllocation<float> block_ref_O;
    if (!compute_reference(shape, is_causal, window_left, softmax_scale, blhd_layout, verify_on_device, block_ref_O)) {
      return false;
    }
    // With cache-busting replicas enabled, compare against the replica the last launch wrote to.
    cutlass::DeviceAllocation<float> block_kernel_O(count_O);
    convert_dtype_slice<ElementO, float>(!verify_on_device, replica_ptr(block_O, count_O, verify_replica), 0, count_O,
                                         block_kernel_O.get());

    // vLLM-style check |out - ref| <= atol * s_v + rtol * |ref|. atol bounds near-zero outputs: FP4 keeps
    // its old 0.5 * 0.5 floor; E4M3 rounds P to 3 mantissa bits and E5M2 to 2;
    // 16-bit MMA paths use the vLLM bf16 level (0.015, scaled by the U[-1,1] V std 1/sqrt(3)).
    // The P rounding error scales with the per-tensor V descale s_v, so atol is in descaled units.
    float const output_scale =
        (PerTensorScale || (F8kvF16mma && !BlockScale)) ? static_cast<float>(scale_v) : 1.0f;
    float const rtol = FP4Input ? 0.5f : 0.05f;
    constexpr float fp8_base_atol = cute::is_same_v<ElementMma, cutlass::float_e5m2_t> ? 0.06f : 0.04f;
    float const fp8_atol = fp8_base_atol + (use_fast_exp ? 0.02f : 0.0f);
    float const atol = output_scale * (FP4Input ? 0.25f : (sizeof_bits_v<ElementMma> <= 8 ? fp8_atol : 0.01f));
    std::vector<float> ref(count_O), out(count_O);
    compat::memcpy<float>(ref.data(), block_ref_O.get(), count_O);
    compat::memcpy<float>(out.data(), block_kernel_O.get(), count_O);
    compat::wait();
    std::size_t mismatches = 0;
    float max_abs_diff = 0.f;
    for (std::size_t i = 0; i < count_O; ++i) {
      float const diff = std::fabs(out[i] - ref[i]);
      max_abs_diff = std::isnan(diff) ? INFINITY : std::max(max_abs_diff, diff);
      if (!(diff <= atol + rtol * std::fabs(ref[i]))) {
        if (mismatches < 10) {
          std::cerr << "[" << i << "]: " << ref[i] << " vs " << out[i] << std::endl;
        }
        ++mismatches;
      }
    }
    std::cout << "Max abs diff " << max_abs_diff << ", mismatches " << mismatches << "/" << count_O
              << " (atol " << atol << ", rtol " << rtol << ")" << std::endl;
    return mismatches == 0;
  }

  // on_host (--verify=2|host) generates the same values on the host and copies them once, so the
  // device work stays the kernel under test (the host reference reads them back anyway).
  template <class Element>
  void initialize_attention_input(
      cutlass::DeviceAllocation<Element>& block, uint64_t seed, bool on_host, int fractional_bits = -1) {
    if constexpr (cute::sizeof_bits_v<Element> >= 8) {
      // 4 fractional bits: values are multiples of 1/16, so few mantissa bits toggle in the MMA.
      if (on_host) {
        initialize_block_on_host(block, seed, Element(-1), Element(1), fractional_bits);
      } else {
        initialize_block(block, seed, Element(-1), Element(1), fractional_bits);
      }
    } else {
      // Sub-byte inputs are always generated on the host.
      initialize_block(block, seed);
    }
  }

  template <class Element>
  bool initialize_scale(
    cutlass::DeviceAllocation<Element>& block,
    Options const& options, bool const_scale = false) {
    const float elt_max_f = float(cutlass::platform::numeric_limits<Element>::max());
    // Need to fix max_dequant_val and min_dequant_val?
    const float max_dequant_val = elt_max_f * 0.25f;
    const float min_dequant_val = 0.5f;
    const float scale_max = max_dequant_val / elt_max_f;
    const float scale_min = min_dequant_val / elt_max_f;
    if (const_scale) {
      std::vector<Element> host(block.size(), Element(1));
      cutlass::device_memory::copy_to_device(block.get(), host.data(), host.size());
      compat::wait();
    } else if (options.verify == cutlass::VerifyMode::Host) {
      // Host verification: generate the scales on the host and copy them once, like Q/K/V.
      cutlass::reference::device::BlockFillRandomUniformCopyFromHost(
        block.get(), block.size(), seed, Element(scale_max), Element(scale_min));
    } else {
      cutlass::reference::device::BlockFillRandomUniform(
        block.get(), block.size(), seed, Element(scale_max), Element(scale_min));
    }
    return true;
  }

  /// Initialize operands to be used in the GEMM and reference GEMM, and complete `args` with them.
  /// `kv_tile_size` is the KV tile size of the kernel the API selects for `args`.
  ProblemShapeType initialize(const Options &options, int kv_tile_size, FmhaFwdArguments& args) {
    auto problem_shape_in = cute::make_tuple(options.batch, options.num_heads_q, options.num_heads_kv, options.seq_len_qo, options.seq_len_kv, options.seq_len_kv_cache, options.head_size_qk, options.head_size_vo);
    ProblemShapeType shape;

    decltype(problem_shape_in) problem_size;

    if constexpr (isVarLen) {
      given_cu_seqlens_q = options.cu_seqlens_q;
      given_cu_seqlens_kv = options.cu_seqlens_kv;
      auto [problem_shape_init, problem_shape_launch] = initialize_varlen(problem_shape_in, options.layout == "blhd");
      problem_size = problem_shape_init;
      shape = problem_shape_launch;
    } else {
      problem_size = problem_shape_in;
      shape.batch        = options.batch;
      shape.num_heads_q  = options.num_heads_q;
      shape.num_heads_kv = options.num_heads_kv;
      shape.seq_len_qo   = options.seq_len_qo;
      shape.seq_len_kv   = options.seq_len_kv;
      shape.seq_len_kv_cache = options.seq_len_kv_cache;
      shape.head_size_qk = options.head_size_qk;
      shape.head_size_vo = options.head_size_vo;
    }

    auto [batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, head_size_qk, head_size_vo] = problem_size;

    int max_seq_len_kv = isVarLen ? int(shape.seq_len_kv) : seq_len_kv;
    int max_seq_len_kv_cache = isVarLen ? int(shape.seq_len_kv_cache) : seq_len_kv_cache;
    int max_seq_len_kv_total = max_seq_len_kv_cache + max_seq_len_kv;
    page_size = options.page_size > 0
        ? options.page_size
        : cutlass::round_up(max_seq_len_kv_total, kv_tile_size);

    sequence_page_offsets = {0};
    int num_pages = 0;
    for (int b = 0; b < shape.batch; b++) {
      int seq_len_cache = isVarLen
          ? cumulative_seqlen_kv_cache[b + 1] - cumulative_seqlen_kv_cache[b]
          : seq_len_kv_cache;
      int seq_len_new = isVarLen
          ? cumulative_seqlen_kv[b + 1] - cumulative_seqlen_kv[b]
          : seq_len_kv;
      int pages_per_seq = ceil_div(seq_len_cache + seq_len_new, page_size);
      sequence_page_offsets.push_back(sequence_page_offsets.back() + pages_per_seq);
      num_pages += pages_per_seq;
    }
    int kv_rows = isVarLen
        ? num_pages * page_size
        : sequence_page_offsets[1] * page_size;

    page_pool_rows = (!isVarLen && options.page_pool_pages > 0) ? options.page_pool_pages * page_size : 0;
    int const kv_alloc_rows = page_pool_rows > 0 ? page_pool_rows : kv_rows;
    int const kv_alloc_batch = page_pool_rows > 0 ? 1 : batch;

    auto shape_Q = cute::make_shape(seq_len_qo, head_size_qk, num_heads_q,  batch);
    auto shape_K = cute::make_shape(kv_alloc_rows, head_size_qk, num_heads_kv, kv_alloc_batch);
    auto shape_V = cute::make_shape(head_size_vo, kv_alloc_rows, num_heads_kv, kv_alloc_batch);
    auto shape_O = cute::make_shape(seq_len_qo, head_size_vo, num_heads_q,  batch);

    // The kernels read the layout from the strides.
    if (use_blhd_strides(options)) {
      stride_Q = stride(make_ordered_layout(shape_Q, NHDQLayoutStep{}));
      stride_K = stride(make_ordered_layout(shape_K, NHDQLayoutStep{}));
      stride_V = stride(make_ordered_layout(shape_V, NHDVLayoutStep{}));
      stride_O = stride(make_ordered_layout(shape_O, NHDQLayoutStep{}));
    } else {
      stride_Q = stride(make_ordered_layout(shape_Q, HNDQLayoutStep{}));
      stride_K = stride(make_ordered_layout(shape_K, HNDQLayoutStep{}));
      stride_V = stride(make_ordered_layout(shape_V, HNDVLayoutStep{}));
      stride_O = stride(make_ordered_layout(shape_O, HNDQLayoutStep{}));
    }
    if (page_pool_rows > 0) {
      get<3>(stride_K) = 0;
      get<3>(stride_V) = 0;
    }

    count_Q = static_cast<std::size_t>(batch) * num_heads_q * seq_len_qo * head_size_qk;
    count_K = static_cast<std::size_t>(kv_alloc_batch) * num_heads_kv * kv_alloc_rows * head_size_qk;
    count_V = static_cast<std::size_t>(kv_alloc_batch) * num_heads_kv * kv_alloc_rows * head_size_vo;
    count_O = static_cast<std::size_t>(batch) * num_heads_q * seq_len_qo * head_size_vo;

    if constexpr (BlockScale) {
      int scale_k = cute::ceil_div(head_size_qk, GROUP_SIZE);
      int scale_rows = cutlass::round_up(kv_alloc_rows, cutlass::mha::kernel::kBlockScaleRowAlign);
      int scale_v = cute::ceil_div(scale_rows, GROUP_SIZE);
      count_scaleK = static_cast<std::size_t>(kv_alloc_batch) * num_heads_kv * scale_rows * scale_k;
      count_scaleV = static_cast<std::size_t>(kv_alloc_batch) * num_heads_kv * head_size_vo * scale_v;
    }

    // Size of the memory a single iteration touches. If it is small enough to stay resident in
    // cache, replicate it so consecutive iterations work on different memory (see kMinWorkingSetBytes).
    std::size_t const batch_memory_bytes =
        cutlass::DeviceAllocation<ElementQ>::bytes(count_Q) +
        cutlass::DeviceAllocation<ElementK>::bytes(count_K) +
        cutlass::DeviceAllocation<ElementV>::bytes(count_V) +
        cutlass::DeviceAllocation<ElementO>::bytes(count_O) +
        cutlass::DeviceAllocation<ElementScale>::bytes(count_scaleK) +
        cutlass::DeviceAllocation<ElementScale>::bytes(count_scaleV);

    num_of_samples = 1;
    verify_replica = 0;
    if (options.cache_flush_mode == FmhaCacheFlushMode::RotateBuffers &&
      batch_memory_bytes > 0 && batch_memory_bytes < kMinWorkingSetBytes) {
      std::size_t replicas = (kMinWorkingSetBytes + batch_memory_bytes - 1) / batch_memory_bytes;
      int const launch_count = std::max(1, options.warmup + options.iterations);
      std::size_t const sample_limit = std::min<std::size_t>(kMaxReplicas, launch_count);
      num_of_samples = static_cast<int>(std::min(replicas, sample_limit));
      std::cout << "[Info] Per-iteration working set is " << (batch_memory_bytes >> 20)
            << " MiB (< " << (kMinWorkingSetBytes >> 20) << " MiB): allocating " << num_of_samples
                << " independent samples (" << ((batch_memory_bytes * num_of_samples) >> 20)
                << " MiB) and using a different copy per iteration to avoid cache-resident timings."
                << std::endl;
    }

    block_Q.reset(count_Q * num_of_samples);
    block_K.reset(count_K * num_of_samples);
    block_V.reset(count_V * num_of_samples);
    block_O.reset(count_O * num_of_samples);
    // Zero-initialize output buffer for the kernel result
    compat::memset(block_O.get(), 0, block_O.size() * sizeof_bits_v<ElementO> / 8);

    page_mapping.assign(num_pages, 0);
    if (page_pool_rows > 0) {
      std::mt19937 rng{std::random_device{}()};
      std::uniform_int_distribution<int> pool_page(0, options.page_pool_pages - 1);
      for (int& physical_page : page_mapping) {
        physical_page = pool_page(rng);
      }
    } else {
      for (int b = 0; b < shape.batch; ++b) {
        std::vector<int> physical_pages(sequence_page_offsets[b + 1] - sequence_page_offsets[b]);
        std::iota(physical_pages.begin(), physical_pages.end(), 0);
        std::shuffle(physical_pages.begin(), physical_pages.end(), std::mt19937{std::random_device{}()});
        for (int page = 0; page < physical_pages.size(); ++page) {
          int logical_idx = sequence_page_offsets[b] + page;
          page_mapping[logical_idx] = physical_pages[page];
        }
      }
    }

    // Row-major [batch, max_pages_per_seq] page table holding page_mapping. A fixed-length KV
    // sequence that fits a single page needs none.
    bool const single_page_kv = !isVarLen && options.page_size >= seq_len_kv_cache + seq_len_kv;
    if (options.page_size > 0 && (!single_page_kv || page_pool_rows > 0)) {
      int max_pages_per_seq = 0;
      for (int b = 0; b < shape.batch; ++b) {
        max_pages_per_seq = std::max(max_pages_per_seq, sequence_page_offsets[b + 1] - sequence_page_offsets[b]);
      }
      std::vector<int> page_table_host(std::size_t(shape.batch) * max_pages_per_seq, 0);
      for (int b = 0; b < shape.batch; ++b) {
        std::copy(page_mapping.begin() + sequence_page_offsets[b],
                  page_mapping.begin() + sequence_page_offsets[b + 1],
                  page_table_host.begin() + std::size_t(b) * max_pages_per_seq);
      }
      page_table.reset(page_table_host.size());
      page_table.copy_from_host(page_table_host.data(), page_table_host.size());
      args.page_table = page_table.get();
      args.max_pages_per_seq = max_pages_per_seq;
      args.kv_pool_rows = page_pool_rows;
    }

    bool const init_on_host = options.verify == cutlass::VerifyMode::Host;

    // WA: CRI smoke tests reproduced intermittent device loss with fractional Q even when
    // K/V were integer-valued. With integer-valued Q and fractional K/V, we saw no failures,
    // so change only Q with fractional bits 4 to preserve fractional K/V coverage.
    // TODO: Restore fractional Q initialization once the device loss is resolved.
    initialize_attention_input(block_Q, seed + 2023, init_on_host, 4);
    initialize_attention_input(block_K, seed + 2022, init_on_host);
    initialize_attention_input(block_V, seed + 2021, init_on_host);

    if constexpr (isVarLen) {
      device_cumulative_seqlen_q.reset(cumulative_seqlen_q.size());
      device_cumulative_seqlen_q.copy_from_host(cumulative_seqlen_q.data(), cumulative_seqlen_q.size());
      device_cumulative_seqlen_kv.reset(cumulative_seqlen_kv.size());
      device_cumulative_seqlen_kv.copy_from_host(cumulative_seqlen_kv.data(), cumulative_seqlen_kv.size());
      device_cumulative_seqlen_kv_cache.reset(cumulative_seqlen_kv_cache.size());
      device_cumulative_seqlen_kv_cache.copy_from_host(cumulative_seqlen_kv_cache.data(), cumulative_seqlen_kv_cache.size());
      args.cu_seqlens_q = device_cumulative_seqlen_q.get();
      args.cu_seqlens_kv = device_cumulative_seqlen_kv.get();
      args.cu_seqlens_kv_cache = device_cumulative_seqlen_kv_cache.get();
    }

    // E4M3 K/V per-tensor scales are a fixed 2: reproducible, and not 1 so a dropped descale fails.
    constexpr bool kFixedScale = cute::is_same_v<ElementK, cutlass::float_e4m3_t>;
    if constexpr (F8kvF16mma && !BlockScale && kFixedScale) {
      scale_k = ElementScale(2);
      scale_v = ElementScale(2);
    } else if constexpr (F8kvF16mma && !BlockScale) {
      scale_k = ElementScale(make_dequantization_scale<ElementK, half_t>());
      scale_v = ElementScale(make_dequantization_scale<ElementV, half_t>());
    } else if constexpr (PerTensorScale && kFixedScale) {
      scale_q = ElementScale(2);
      scale_k = ElementScale(2);
      scale_v = ElementScale(2);
    } else if constexpr (PerTensorScale) {
      if constexpr (QuantizeQ) {
        scale_q = ElementScale(make_quantization_scale<ElementQ, ElementK>());
      } else {
        scale_q = ElementScale(make_dequantization_scale<ElementQ, half_t>());
      }
      scale_k = ElementScale(make_dequantization_scale<ElementK, half_t>());
      scale_v = ElementScale(make_dequantization_scale<ElementV, half_t>());
    } else if constexpr (BlockScale) {
      auto scale_q = cute::ceil_div(head_size_qk, GROUP_SIZE);

      block_scaleK.reset(count_scaleK * num_of_samples);
      block_scaleV.reset(count_scaleV * num_of_samples);

      initialize_scale(block_scaleK, options);
      initialize_scale(block_scaleV, options);

      const int gqa_group = num_heads_q / num_heads_kv;
      // Decode varlen keeps one GQA-packed scaleQ block per request.
      const int q_len     = DecodeVarLen ? 1 : seq_len_qo;
      const int rows_q    = cutlass::mha::kernel::fmha_scaleq_rows(packs_gqa_q, q_len, gqa_group);
      const int heads_q   = packs_gqa_q ? num_heads_kv : num_heads_q;

      auto shape_scale_Q = cute::make_shape(rows_q, scale_q, heads_q,
          DecodeVarLen ? options.batch : batch);

      // FP8 K/V with FP16 MMA does not read scaleQ.
      if constexpr (!F8kvF16mma) {
        block_scaleQ.reset(cute::size(shape_scale_Q));
        initialize_scale(block_scaleQ, options);
      }
    }

    float const descales[3] = {float(scale_q), float(scale_k), float(scale_v)};
    block_descale.reset(3);
    block_descale.copy_from_host(descales, 3);

    args.q = block_Q.get();
    args.k = block_K.get();
    args.v = block_V.get();
    args.o = block_O.get();
    args.stride_q = {get<0>(stride_Q), get<2>(stride_Q), get<3>(stride_Q)};
    args.stride_k = {get<0>(stride_K), get<2>(stride_K), get<3>(stride_K)};
    args.stride_v = {get<1>(stride_V), get<2>(stride_V), get<3>(stride_V)};
    args.stride_o = {get<0>(stride_O), get<2>(stride_O), get<3>(stride_O)};
    if constexpr (DecodeVarLen) {
      // Decode varlen packs Q/O per request: [batch, heads, 1, head_dim].
      args.stride_q = {head_size_qk, head_size_qk, num_heads_q * head_size_qk};
      args.stride_o = {head_size_vo, head_size_vo, num_heads_q * head_size_vo};
    }
    args.descale_q = block_descale.get();
    args.descale_k = block_descale.get() + 1;
    args.descale_v = block_descale.get() + 2;
    args.block_scale_q = block_scaleQ.get();
    args.block_scale_k = block_scaleK.get();
    args.block_scale_v = block_scaleV.get();
    return shape;
  }

  // `select(args, visit)` calls visit(Config{}) or visit(Config{}, Schedule{}) with the
  // configuration the application API selects for `args`.
  template <class SelectFn>
  cutlass::Status run(const Options &options, SelectFn select) {
    return run(options, select,
        [&](FmhaFwdArguments const& args, std::unique_ptr<FmhaFwdOperation>& operation) {
          return cutlass::mha::device::detail::fmha_fwd_prepare<
              isVarLen, false, EnableFastExp>(
              args, [&](auto&& visit) { return select(args, visit); }, operation);
        });
  }

  // `prepare(args, operation)` builds the launch of the selected configuration in `operation`;
  // split decode builds pass one that calls the separately compiled kernels.
  template <class SelectFn, class PrepareFn>
  cutlass::Status run(const Options &options, SelectFn select, PrepareFn prepare) {
    if (options.uniform_decode_lengths &&
        (!DecodeVarLen || !options.cu_seqlens_q.empty())) {
      std::cerr << "Invalid: --uniform_decode_lengths requires decode varlen without explicit cumulative lengths.\n";
      return cutlass::Status::kErrorInvalidProblem;
    }
    uniform_decode_lengths = options.uniform_decode_lengths;
    if constexpr (isVarLen) {
      if (options.page_pool_pages > 0) {
        std::cerr << "Invalid: page_pool_pages is not supported by variable-length examples.\n";
        return cutlass::Status::kErrorInvalidProblem;
      }
    }
    if constexpr (DecodeVarLen) {
      if (options.seq_len_qo != 1 || options.seq_len_kv != 1) {
        std::cerr << "Invalid decode varlen shape: the example generates one query token and one "
                     "new KV token per request (--seq_len_qo=1 --seq_len_kv=1).\n";
        return cutlass::Status::kErrorInvalidProblem;
      }
    }
    sycl::queue queue = compat::get_default_queue();

    FmhaFwdArguments args;
    args.batch = options.batch;
    args.num_heads_q = options.num_heads_q;
    args.num_heads_kv = options.num_heads_kv;
    args.seq_len_qo = options.seq_len_qo;
    args.seq_len_kv = options.seq_len_kv;
    args.seq_len_kv_cache = options.seq_len_kv_cache;
    args.head_size_qk = options.head_size_qk;
    args.head_size_vo = options.head_size_vo;
    args.page_size = options.page_size;
    args.is_causal = options.is_causal;
    args.window_left = options.window_left;
    args.softmax_scale = options.softmax_scale;
    using KvDequant = cutlass::mha::device::FmhaKvDequant;
    args.kv_dequant = options.kv_dequant == "prepass" ? KvDequant::kPrePass
        : options.kv_dequant == "inkernel" ? KvDequant::kInKernel : KvDequant::kAutomatic;
    args.fast_exp = options.fast_exp;
    args.queue = &queue;
    // Kernel selection reads the layout from the strides; initialize() sets the final ones.
    if (use_blhd_strides(options)) {
      args.stride_q = {options.num_heads_q * options.head_size_qk, options.head_size_qk, 0};
      args.stride_k = {options.num_heads_kv * options.head_size_qk, options.head_size_qk, 0};
      args.stride_v = {options.num_heads_kv * options.head_size_vo, options.head_size_vo, 0};
      args.stride_o = {options.num_heads_q * options.head_size_vo, options.head_size_vo, 0};
    }

    if constexpr (isVarLen) {
      given_cu_seqlens_q = options.cu_seqlens_q;
      given_cu_seqlens_kv = options.cu_seqlens_kv;
      if (!given_cu_seqlens_q.empty() &&
          !check_given_cu_seqlens(options.num_heads_q, options.head_size_qk, options.head_size_vo,
                                  options.layout == "blhd")) {
        return cutlass::Status::kErrorInvalidProblem;
      }
      // Varlen arguments carry the longest sequence lengths, before kernel selection reads them.
      auto const problem_shape_in = cute::make_tuple(
          options.batch, options.num_heads_q, options.num_heads_kv, options.seq_len_qo,
          options.seq_len_kv, options.seq_len_kv_cache, options.head_size_qk, options.head_size_vo);
      ProblemShapeType const max_shape =
          cute::get<1>(initialize_varlen(problem_shape_in, options.layout == "blhd"));
      args.seq_len_qo = int(max_shape.seq_len_qo);
      args.seq_len_kv = int(max_shape.seq_len_kv);
      args.seq_len_kv_cache = int(max_shape.seq_len_kv_cache);
    }

    auto select_args = [&](auto&& visit) { return select(args, visit); };
    packs_gqa_q = cutlass::mha::device::detail::fmha_fwd_packs_gqa_q(select_args);
    if constexpr (EnableFastExp) {
      use_fast_exp = args.fast_exp && select_args([](auto config, auto...) {
        return decltype(config)::kFullFp8Qkv;
      });
    }
    int kv_tile_size = cutlass::mha::device::detail::fmha_fwd_kv_tile_size(select_args);
    if constexpr (!DecodeVarLen) {
      if (options.check_kv_dequant) {
        // Both modes read the same source allocation; pad it for both KV tile sizes.
        auto check_args = args;
        check_args.kv_dequant = KvDequant::kInKernel;
        int const in_kernel_tile = select(check_args, [](auto config, auto...) {
          return decltype(config)::kKvTileSize;
        });
        check_args.kv_dequant = KvDequant::kPrePass;
        int const pre_pass_tile = select(check_args, [](auto config, auto...) {
          return decltype(config)::kKvTileSize;
        });
        kv_tile_size = std::lcm(in_kernel_tile, pre_pass_tile);
      }
    }
    ProblemShapeType shape = initialize(options, kv_tile_size, args);
    if constexpr (!DecodeVarLen && cutlass::mha::device::detail::dtype::supports_kv_dequant<Format>) {
      bool const use_prepass = select_args([&](auto config, auto...) {
        return decltype(config)::kKvDequantEnabled &&
            cutlass::mha::device::detail::fmha_use_kv_dequant<typename Traits::ElementMma, BlockScale>(args);
      });
      std::cout << "KV dequant mode: requested=" << options.kv_dequant
                << " selected=" << (use_prepass ? "prepass" : "inkernel")
                << " query_rows=" << args.seq_len_qo
                << " key_rows=" << (int64_t(args.seq_len_kv_cache) + args.seq_len_kv) << "\n";
    }
    if constexpr (DecodeVarLen) {
      int64_t total = 0;
      int minimum = std::numeric_limits<int>::max(), maximum = 0;
      for (int b = 0; b < options.batch; ++b) {
        int const length = cumulative_seqlen_kv[b + 1] - cumulative_seqlen_kv[b] +
            cumulative_seqlen_kv_cache[b + 1] - cumulative_seqlen_kv_cache[b];
        total += length;
        minimum = std::min(minimum, length);
        maximum = std::max(maximum, length);
      }
      std::cout << "Decode KV workload: batch=" << options.batch << " sum=" << total
                << " min=" << minimum << " max=" << maximum << std::endl;
    }

    if (options.check_kv_dequant) {
      // Only the selected prefill configuration enables the two storage paths.
      bool const eligible = !DecodeVarLen && select_args([](auto config, auto...) {
        return decltype(config)::kKvDequantEnabled;
      });
      if (eligible) {
        auto in_kernel_args = args;
        auto pre_pass_args = args;
        in_kernel_args.kv_dequant = KvDequant::kInKernel;
        pre_pass_args.kv_dequant = KvDequant::kPrePass;
        bool const same_tiles = select(in_kernel_args, [&](auto config, auto... schedule) {
          using InKernelTiles = typename decltype(config)::TileConfiguration;
          using InKernelSchedule = cute::tuple<decltype(schedule)...>;
          return select(pre_pass_args, [](auto converted_config, auto... converted_schedule) {
            return std::is_same_v<InKernelTiles, typename decltype(converted_config)::TileConfiguration>
                && std::is_same_v<InKernelSchedule, cute::tuple<decltype(converted_schedule)...>>;
          });
        });

        bool const exact_match = !BlockScale && same_tiles;
        std::vector<ElementO> in_kernel(count_O), pre_pass(count_O);
        auto check_args = args;
        std::unique_ptr<FmhaFwdOperation> check_operation;
        check_args.kv_dequant = KvDequant::kInKernel;
        auto check_status = prepare(check_args, check_operation);
        if (check_status != cutlass::Status::kSuccess) return check_status;
        check_operation->run();
        queue.wait_and_throw();
        queue.memcpy(in_kernel.data(), args.o, count_O * sizeof(ElementO)).wait_and_throw();
        check_operation.reset();
        check_args.kv_dequant = KvDequant::kPrePass;
        check_status = prepare(check_args, check_operation);
        if (check_status != cutlass::Status::kSuccess) return check_status;
        check_operation->run();
        queue.wait_and_throw();
        queue.memcpy(pre_pass.data(), args.o, count_O * sizeof(ElementO)).wait_and_throw();
        // Match the host-reference check's tolerance for 16-bit outputs. Different tiles or
        // folded block scales change rounding points relative to the in-kernel path.
        constexpr float epsilon = 0.05f;
        constexpr float nonzero_floor = 0.05f;
        for (std::size_t i = 0; i < count_O; ++i) {
          float const expected = float(in_kernel[i]);
          float const actual = float(pre_pass[i]);
          bool const matches = exact_match
              ? std::memcmp(&in_kernel[i], &pre_pass[i], sizeof(ElementO)) == 0
              : std::isfinite(expected) && std::isfinite(actual)
                  && cutlass::relatively_equal(expected, actual, epsilon, nonzero_floor);
          if (!matches) {
            std::cerr << "KV dequant mismatch at index " << i << ": in_kernel="
                      << expected << " pre_pass=" << actual << "\n";
            return cutlass::Status::kErrorInternal;
          }
        }
        if (exact_match) {
          std::cout << "KV dequant outputs are bit identical (" << count_O << " elements)\n";
        } else {
          std::cout << "KV dequant outputs agree within tolerance ("
                    << (same_tiles ? "folded block scales" : "different tile configurations")
                    << ", epsilon=" << epsilon
                    << ", nonzero floor=" << nonzero_floor << ")\n";
        }
      }
    }

    std::unique_ptr<FmhaFwdOperation> operation;
    cutlass::Status status = prepare(args, operation);
    if (status != cutlass::Status::kSuccess) {
      return status;
    }

    // Launch the prepared operation, including K/V conversion when selected. `r` selects
    // which copy of the working set this iteration operates on.
    auto launch = [&](int r) {
      args.q = replica_ptr(block_Q, count_Q, r);
      args.k = replica_ptr(block_K, count_K, r);
      args.v = replica_ptr(block_V, count_V, r);
      args.o = replica_ptr(block_O, count_O, r);
      if constexpr (BlockScale) {
        args.block_scale_k = replica_ptr(block_scaleK, count_scaleK, r);
        args.block_scale_v = replica_ptr(block_scaleV, count_scaleV, r);
      }
      operation->update(args);
      operation->run();
    };

    // Rotate through the replicated working sets, one per iteration. The timed loop continues
    // the rotation where warmup left off, so its first iteration does not reuse the (still hot)
    // replica the last warmup iteration just touched.
    auto replica_of = [&](int i) { return i % num_of_samples; };

    // Warmup runs
    for (int i = 0; i < options.warmup; ++i) {
      launch(replica_of(i));
    }
    compat::wait();
    if (options.warmup > 0) {
      verify_replica = replica_of(options.warmup - 1);
    }

    if (options.verify == cutlass::VerifyMode::None) {
      std::cout << "Disposition is skipped." << std::endl;
    } else if (options.verify == cutlass::VerifyMode::Device) {
      // Use results from warmup runs to verify correctness.
      if (options.warmup == 0) {
        std::cerr << "[ERROR] Verify depends on warmup's calculation results, before set --verify = 1 please make sure --warmup > 0." << std::endl;
        return cutlass::Status::kErrorInternal;
      }
      bool passed = verify(shape, options.is_causal, options.window_left, options.softmax_scale,
               options.layout == "blhd");
      std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
      if (!passed) {
        return cutlass::Status::kErrorInternal;
      }
    }

    // run timed iterations loop for performance measurement
    double cute_time = 0.0;
    if (options.iterations > 0) {
      GPU_Clock timer;
      timer.start();
      for (int i = 0; i < options.iterations; ++i) {
        launch(replica_of(options.warmup + i));
      }
      compat::wait();
      cute_time = timer.seconds() / options.iterations;
      verify_replica = replica_of(options.warmup + options.iterations - 1);
    }

    // --verify=2|host: check the most recent result on the host after the timed loop, so the
    // host reference does not sit between warmup and timing.
    if (options.verify == cutlass::VerifyMode::Host) {
      if (options.warmup + options.iterations == 0) {
        std::cerr << "[ERROR] --verify=host needs --warmup > 0 or --iterations > 0." << std::endl;
        return cutlass::Status::kErrorInternal;
      }
      bool passed = verify(shape, options.is_causal, options.window_left, options.softmax_scale,
               options.layout == "blhd", /*verify_on_device=*/false);
      std::cout << "Disposition: " << (passed ? "Passed" : "Failed") << std::endl;
      if (!passed) {
        return cutlass::Status::kErrorInternal;
      }
    }

    if (options.iterations > 0) {
      double batched_qo_x_kv = 0.0;
      double batched_effective_seq_len_qo = 0.0;
      double batched_effective_seq_len_kv = 0.0;
      auto accumulate_work = [&](int seq_len_qo, int seq_len_kv, int seq_len_kv_cache) {
        bool causal_with_new_kv = options.is_causal && seq_len_kv > 0;
        int active_seq_len_qo = causal_with_new_kv
          ? cute::min(seq_len_qo, seq_len_kv)
          : seq_len_qo;
        double effective_seq_len_kv_new = causal_with_new_kv
          ? seq_len_kv - active_seq_len_qo + ((active_seq_len_qo + 1) / 2.0)
          : static_cast<double>(seq_len_kv);
        double effective_seq_len_kv = seq_len_kv_cache + effective_seq_len_kv_new;
        batched_qo_x_kv += active_seq_len_qo * effective_seq_len_kv;
        batched_effective_seq_len_qo += active_seq_len_qo;
        batched_effective_seq_len_kv += effective_seq_len_kv;
      };

      if constexpr (isVarLen) {
        for (int b = 0; b < options.batch; ++b) {
          accumulate_work(
            cumulative_seqlen_q[b + 1] - cumulative_seqlen_q[b],
            cumulative_seqlen_kv[b + 1] - cumulative_seqlen_kv[b],
            cumulative_seqlen_kv_cache[b + 1] - cumulative_seqlen_kv_cache[b]);
        }
      } else {
        accumulate_work(options.seq_len_qo, options.seq_len_kv, options.seq_len_kv_cache);
        batched_qo_x_kv *= options.batch;
        batched_effective_seq_len_qo *= options.batch;
        batched_effective_seq_len_kv *= options.batch;
      }

      double flops_qk = 2.0 * options.num_heads_q * batched_qo_x_kv * options.head_size_qk;
      double flops_pv = 2.0 * options.num_heads_q * batched_qo_x_kv * options.head_size_vo;
      double tflops = ((flops_qk + flops_pv) * 1e-12) / cute_time;

      double gbps_qk = options.num_heads_q * batched_effective_seq_len_qo * options.head_size_qk * sizeof_bits_v<ElementQ> / 8 +
                       options.num_heads_kv * batched_effective_seq_len_kv * options.head_size_qk * sizeof_bits_v<ElementK> / 8;
      double gbps_pv = options.num_heads_kv * batched_effective_seq_len_kv * options.head_size_vo * sizeof_bits_v<ElementV> / 8 +
                       options.num_heads_q * batched_effective_seq_len_qo * options.head_size_vo * sizeof_bits_v<ElementO> / 8;
      if constexpr (BlockScale) {
        double constexpr scale_bytes = sizeof_bits_v<ElementScale> / 8.0;
        if constexpr (!F8kvF16mma) {
          gbps_qk += options.num_heads_q * batched_effective_seq_len_qo *
                     cute::ceil_div(options.head_size_qk, GROUP_SIZE) * scale_bytes;
        }
        gbps_qk += options.num_heads_kv * batched_effective_seq_len_kv *
                   cute::ceil_div(options.head_size_qk, GROUP_SIZE) * scale_bytes;
        if constexpr (!FP4Input) {
          gbps_pv += options.num_heads_kv * (batched_effective_seq_len_kv / GROUP_SIZE) *
                     options.head_size_vo * scale_bytes;
        }
      }
      double gbps = ((gbps_qk + gbps_pv) * 1e-9) / cute_time;
      std::cout << "Batch: " << options.batch << "\tNumHeads_q: " << options.num_heads_q  << "\tNumHeads_kv: " << options.num_heads_kv  << "\tSeq Length QO: " << options.seq_len_qo
                << "\tSeq Length KV: " << options.seq_len_kv << "\tHead Size QK: " << options.head_size_qk << "\tHead Size VO: " << options.head_size_vo
                << "\tCausal Mask: " << (options.is_causal ? "true" : "false") << "\tVariable Sequence Length: " << (options.varlen ? "true" : "false")
                << "\t Scheduler: " << options.scheduler << "\tSeq Length KV Cache: " << options.seq_len_kv_cache
                << "\tPage Size: " << page_size;
      if (options.kv_compression_ratio > 1) {
        std::cout << "\tKV Compression Ratio: " << options.kv_compression_ratio
                  << " (context " << options.seq_len_kv_cache_context << ")";
      }
      printf("\nPerformance:   %4.3f  GB/s,    %4.3f  TFlop/s,   %6.4f  ms\n\n", gbps, tflops, cute_time * 1000);
    }

    return cutlass::Status::kSuccess;
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////
// Sequence-parallel (SP) runner built on top of the FMHA LSE output.
//
// The KV sequence is split into `sp_chunks` contiguous chunks of --seq_chunk_len
// tokens. Each chunk is launched with seq_len_kv = chunk length and K/V pointing
// at the chunk slice of the full buffers (keeping the full-tensor strides),
// producing a partial output O_c plus its base-2 log-sum-exp LSE_c. The partials
// are combined on the host with the exact SP reduction:
//
//     M    = max_c LSE_c
//     w_c  = 2^(LSE_c - M)
//     O    = sum_c (w_c * O_c) / sum_c w_c
//
// Checks: full-launch O vs reference, kernel LSE vs a host log-sum-exp reference,
// and SP-combined O vs reference. Also times the full launch vs the chunked launches.
//
// The application API kernels are built without LSE, so this runner assembles its own
// XeFMHAFwdKernel with an EnableLSE epilogue from the given tile configuration (the MMA
// atoms and the P*V subgroup layout come from XeFmhaFwdConfig) and reuses
// FmhaFwdExampleRunner for data initialization and verification.
//
// Restrictions: bf16, non-causal, non-varlen, no cached/paged KV.
///////////////////////////////////////////////////////////////////////////////////////////////////
template <class TileShapeQK, class TileShapePV, class TileShapeOutput, class SubgroupLayoutQK,
          int PipelineStages>
struct SequenceParallelRunner
    : public FmhaFwdExampleRunner<cutlass::mha::device::detail::dtype::Bf16, /*isVarLen=*/false> {
  using Base = FmhaFwdExampleRunner<cutlass::mha::device::detail::dtype::Bf16, false>;
  using ProblemShapeType = typename Base::ProblemShapeType;
  using ElementQ = typename Base::ElementQ;
  using ElementK = typename Base::ElementK;
  using ElementV = typename Base::ElementV;
  using ElementO = typename Base::ElementO;
  using StrideQ = typename Base::StrideQ;
  using StrideK = typename Base::StrideK;
  using StrideV = typename Base::StrideV;
  using StrideO = typename Base::StrideO;

  // Non-causal bf16 configuration; supplies the MMA atoms and the P*V subgroup layout.
  using Config = cutlass::mha::device::detail::XeFmhaFwdConfig<
      /*Causal=*/false, /*BlockScale=*/false, TileShapeQK, TileShapePV, TileShapeOutput,
      SubgroupLayoutQK, /*SubgroupLayoutPV=*/void, PipelineStages,
      ElementQ, ElementK, ElementV, /*ElementScale=*/float, /*kGqaFusion=*/false, ElementO>;
  using Traits = typename Config::Traits;

  template <class Element, class Stride>
  static auto make_dummy_tensor(Element val, Stride stride) {
    return make_tensor(make_gmem_ptr(recast_ptr<Element>(&val)),
                       make_layout(repeat<rank_v<Stride>>(1), stride));
  }

  using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperation>,
                                             Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
  using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperationPV>,
                                             Layout<TileShapePV>, typename Config::SubgroupLayoutPV>::TiledMMA;
  static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
      "Output tile and P*V tile have different sizes in Q dimension");
  static constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

  using StrideScale = Stride<_1, int, int, int>;
  using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
  using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
  using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
  using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
  using TensorScale = decltype(make_dummy_tensor(float{}, StrideScale{}));

  using CollectiveMainloop = cutlass::mha::collective::FMHAFwdMainloop<
      cutlass::mha::XeDefault<PipelineStages>, /*Causal=*/false, /*BlockScale=*/false,
      Traits::F8kvF16mma, Traits::PerTensorScale, /*PagedKV=*/false,
      TiledMMAQK, TiledMMAPV, VTiles,
      TensorQ, TensorK, TensorV,
      TensorScale, TensorScale, TensorScale,
      /*GmemTiledCopyQ=*/void, /*GmemTiledCopyK=*/void, /*GmemTiledCopyV=*/void>;

  using CollectiveEpilogue = cutlass::mha::collective::FMHAFwdEpilogue<
      CollectiveMainloop, TileShapeOutput, TensorO,
      /*TiledCopyO=*/void, /*TensorLSE=*/void, XeStoreCachePolicy::kWT_WB_WB,
      /*EnableLSE=*/true>;

  using Scheduler = cutlass::mha::kernel::XeFHMAIndividualTileScheduler<
      /*OneBatch=*/false, /*NoGQA=*/false, /*Causal=*/false, /*GqaFusion=*/false,
      /*DisablePrefetchV=*/false, Config::kDisableGqaKVPrefetch>;

  using FMHAKernel = cutlass::mha::kernel::XeFMHAFwdKernel<
      ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler>;

  cutlass::DeviceAllocation<ElementO> partial_O;    // [sp_chunks][B][H][S][V]
  cutlass::DeviceAllocation<float>    partial_lse;  // [sp_chunks][B][H][S]
  cutlass::DeviceAllocation<ElementO> O_full;       // single full-run output
  cutlass::DeviceAllocation<float>    lse_full;     // single full-run LSE

  // K/V point into the chunk slice but keep the full-tensor strides.
  typename FMHAKernel::Arguments
  make_arguments(ProblemShapeType const& shape, int kv_page_size,
                 ElementO* O_ptr, ElementK* K_ptr, ElementV* V_ptr, float* lse_ptr,
                 Options const& options, cutlass::KernelHardwareInfo const& hw_info) {
    typename FMHAKernel::Arguments args{
      {
        shape,
        this->block_Q.get(), this->stride_Q,
        K_ptr, this->stride_K,
        V_ptr, this->stride_V,
        O_ptr, this->stride_O,
        this->block_descale.get() + 1, this->block_descale.get() + 2, this->block_descale.get(),
        nullptr, typename FMHAKernel::StrideScaleQ{},
        nullptr, typename FMHAKernel::StrideScaleK{},
        nullptr, typename FMHAKernel::StrideScaleV{},
        GROUP_SIZE
      },
      // Non-paged KV: page_size only sizes the K/V load surface (one page per sequence).
      { options.softmax_scale, nullptr, 0, kv_page_size, 0 },
      {},
      hw_info
    };
    args.kernel.Lse = lse_ptr;
    return args;
  }

  // Host reference: base-2 LSE = log2(sum_s exp(softmax_scale * Q_q . K_s)) per (b, h, q).
  void compute_reference_lse(ProblemShapeType const& shape, float softmax_scale,
                             std::vector<float>& lse_ref) {
    int const batch = shape.batch;
    int const num_heads_q = shape.num_heads_q;
    int const num_heads_kv = shape.num_heads_kv;
    int const seq_len_qo = shape.seq_len_qo;
    int const seq_len_kv = shape.seq_len_kv;
    int const head_size_qk = shape.head_size_qk;

    std::vector<ElementQ> q_host(this->count_Q);
    std::vector<ElementK> k_host(this->count_K);
    compat::memcpy<ElementQ>(q_host.data(), this->block_Q.get(), q_host.size());
    compat::memcpy<ElementK>(k_host.data(), this->block_K.get(), k_host.size());
    compat::wait();

    auto const sQ = this->stride_Q;
    auto const sK = this->stride_K;
    constexpr float kLog2e = 1.4426950408889634f;
    int const head_group = num_heads_q / num_heads_kv;
    lse_ref.assign(std::size_t(batch) * num_heads_q * seq_len_qo, 0.f);
    std::vector<float> s(seq_len_kv);
    for (int b = 0; b < batch; ++b) {
      for (int h = 0; h < num_heads_q; ++h) {
        int const h_kv = h / head_group;
        int64_t const q_base = int64_t(b) * get<3>(sQ) + int64_t(h) * get<2>(sQ);
        int64_t const k_base = int64_t(b) * get<3>(sK) + int64_t(h_kv) * get<2>(sK);
        for (int q = 0; q < seq_len_qo; ++q) {
          float maxv = -INFINITY;
          for (int kv = 0; kv < seq_len_kv; ++kv) {
            float dot = 0.f;
            for (int d = 0; d < head_size_qk; ++d) {
              dot += float(q_host[q_base + int64_t(q) * get<0>(sQ) + d])
                   * float(k_host[k_base + int64_t(kv) * get<0>(sK) + d]);
            }
            s[kv] = softmax_scale * dot;
            maxv = std::max(maxv, s[kv]);
          }
          float sum_exp = 0.f;
          for (int kv = 0; kv < seq_len_kv; ++kv) sum_exp += expf(s[kv] - maxv);
          lse_ref[(std::size_t(b) * num_heads_q + h) * seq_len_qo + q] = (maxv + logf(sum_exp)) * kLog2e;
        }
      }
    }
  }

  // Exact SP combine of base-2 (O_c, LSE_c) partials over the KV chunks.
  void combine_partials(int sp_chunks, int batch, int num_heads_q, int seq_len_qo,
                        int head_size_vo, bool blhd_layout,
                        std::vector<float> const& lse_host,
                        std::vector<ElementO> const& partial_O_host,
                        std::vector<ElementO>& combined) {
    std::size_t const rows = std::size_t(batch) * num_heads_q * seq_len_qo;
    combined.assign(rows * head_size_vo, ElementO(0));
    std::vector<float> acc(head_size_vo);
    for (std::size_t lse_row = 0; lse_row < rows; ++lse_row) {
      int const q = lse_row % seq_len_qo;
      int const h = (lse_row / seq_len_qo) % num_heads_q;
      int const b = lse_row / (std::size_t(num_heads_q) * seq_len_qo);
      std::size_t const o_row = blhd_layout
          ? (std::size_t(b) * seq_len_qo + q) * num_heads_q + h
          : lse_row;
      float M = -INFINITY;
      for (int c = 0; c < sp_chunks; ++c)
        M = std::max(M, lse_host[std::size_t(c) * rows + lse_row]);
      float sum_w = 0.f;
      std::fill(acc.begin(), acc.end(), 0.f);
      for (int c = 0; c < sp_chunks; ++c) {
        float w = exp2f(lse_host[std::size_t(c) * rows + lse_row] - M);
        sum_w += w;
        ElementO const* Oc = &partial_O_host[
            std::size_t(c) * rows * head_size_vo + o_row * head_size_vo];
        for (int d = 0; d < head_size_vo; ++d) acc[d] += w * float(Oc[d]);
      }
      for (int d = 0; d < head_size_vo; ++d)
        combined[o_row * head_size_vo + d] = ElementO(acc[d] / sum_w);
    }
  }

  cutlass::Status run_sp(Options const& options_in) {
    if (options_in.is_causal || options_in.varlen ||
        options_in.seq_len_kv_cache != 0 || options_in.page_size != 0) {
      std::cerr << "Error: the sequence-parallel LSE example supports only non-causal, non-varlen "
                   "problems without cached/paged KV." << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }

    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
    sycl::queue queue = compat::get_default_queue();

    // Single buffer set: chunk launches address K/V slices of the same buffers.
    Options options = options_in;
    options.cache_flush_mode = FmhaCacheFlushMode::Disabled;

    constexpr int kv_tile = Config::kKvTileSize;
    cutlass::mha::device::FmhaFwdArguments api_args;  // filled by initialize(); not launched
    ProblemShapeType shape = this->initialize(options, kv_tile, api_args);

    int const batch = shape.batch;
    int const num_heads_q = shape.num_heads_q;
    int const seq_len_qo = shape.seq_len_qo;
    int const seq_len_kv = shape.seq_len_kv;
    int const head_size_qk = shape.head_size_qk;
    int const head_size_vo = shape.head_size_vo;

    int chunk_len = options.seq_chunk_len;
    if (chunk_len <= 0 || chunk_len >= seq_len_kv) {
      chunk_len = seq_len_kv;
    } else if (chunk_len % kv_tile != 0) {
      // Keeps every chunk's K/V load surface inside the allocated (tile-padded) rows.
      std::cerr << "Error: --seq_chunk_len must be a multiple of the KV tile size " << kv_tile << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }
    int const sp_chunks = cute::ceil_div(seq_len_kv, chunk_len);

    std::size_t const rows = std::size_t(batch) * num_heads_q * seq_len_qo;
    partial_O.reset(std::size_t(sp_chunks) * this->count_O);
    partial_lse.reset(std::size_t(sp_chunks) * rows);
    O_full.reset(this->count_O);
    lse_full.reset(rows);

    typename FMHAKernel::Arguments full_args =
        make_arguments(shape, this->page_size, O_full.get(),
                       this->block_K.get(), this->block_V.get(), lse_full.get(), options, hw_info);

    // FMHAKernel::Arguments is not copy-assignable (the mainloop Arguments holds a
    // const member), so build the per-chunk arguments via copy construction.
    std::vector<typename FMHAKernel::Arguments> chunk_args;
    chunk_args.reserve(sp_chunks);
    for (int c = 0; c < sp_chunks; ++c) {
      int const kv_start = c * chunk_len;
      int const kv_len = std::min(chunk_len, seq_len_kv - kv_start);
      ProblemShapeType chunk_shape = shape;
      chunk_shape.seq_len_kv = kv_len;
      chunk_args.push_back(make_arguments(
          chunk_shape, cutlass::round_up(kv_len, kv_tile),
          partial_O.get() + std::size_t(c) * this->count_O,
          this->block_K.get() + int64_t(kv_start) * get<0>(this->stride_K),
          this->block_V.get() + int64_t(kv_start) * get<1>(this->stride_V),
          partial_lse.get() + std::size_t(c) * rows,
          options, hw_info));
    }

    bool implementable = FMHAKernel::can_implement(full_args);
    for (auto const& args : chunk_args) implementable = implementable && FMHAKernel::can_implement(args);
    if (!implementable) {
      std::cout << "Invalid Problem Size: " << options.batch << 'x' << options.num_heads_q << 'x' <<
        options.seq_len_qo << 'x' << options.seq_len_kv << 'x' << options.head_size_qk << 'x' << options.head_size_vo << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }

    cutlass::DeviceAllocation<uint8_t> workspace(FMHAKernel::get_workspace_size(full_args));
    CUTLASS_CHECK(FMHAKernel::initialize_workspace(full_args, workspace.get()));

    auto full_params = FMHAKernel::to_underlying_arguments(full_args, workspace.get());
    std::vector<typename FMHAKernel::Params> chunk_params;
    chunk_params.reserve(sp_chunks);
    for (auto const& args : chunk_args)
      chunk_params.push_back(FMHAKernel::to_underlying_arguments(args, workspace.get()));

    auto launch = [&](typename FMHAKernel::Params const& params) {
      cutlass::mha::device::detail::fmha_launch_kernel<FMHAKernel>(params, queue, full_args.kernel.smem_size);
    };
    auto launch_full = [&]() { launch(full_params); };
    auto launch_sp = [&]() { for (auto const& p : chunk_params) launch(p); };

    for (int i = 0; i < options.warmup; ++i) {
      launch_full();
      launch_sp();
    }
    compat::wait();

    // Timed in two alternating orders and averaged to reduce DVFS/ordering bias.
    double ms_full = 0.0, ms_sp = 0.0;
    if (options.iterations > 0) {
      auto time_it = [&](auto&& fn) -> double {
        GPU_Clock t;
        t.start();
        for (int i = 0; i < options.iterations; ++i) fn();
        compat::wait();
        return t.seconds() / options.iterations * 1000.0;
      };
      ms_full += time_it(launch_full);
      ms_sp   += time_it(launch_sp);
      ms_sp   += time_it(launch_sp);
      ms_full += time_it(launch_full);
      ms_full *= 0.5;
      ms_sp   *= 0.5;
    }

    launch_full();
    launch_sp();
    compat::wait();

    bool full_passed = true, lse_passed = true, sp_passed = true;
    if (options.verify != cutlass::VerifyMode::None) {
      bool const verify_on_device = options.verify != cutlass::VerifyMode::Host;
      std::vector<ElementO> O_full_host(O_full.size());
      std::vector<float>    lse_full_host(lse_full.size());
      std::vector<ElementO> partial_O_host(partial_O.size());
      std::vector<float>    partial_lse_host(partial_lse.size());
      compat::memcpy<ElementO>(O_full_host.data(), O_full.get(), O_full.size());
      compat::memcpy<float>(lse_full_host.data(), lse_full.get(), lse_full.size());
      compat::memcpy<ElementO>(partial_O_host.data(), partial_O.get(), partial_O.size());
      compat::memcpy<float>(partial_lse_host.data(), partial_lse.get(), partial_lse.size());
      compat::wait();

      // (1) Single full-launch output vs reference
      compat::memcpy<ElementO>(this->block_O.get(), O_full_host.data(), O_full_host.size());
      compat::wait();
      bool const blhd_layout = options.layout == "blhd";
      full_passed = this->verify(shape, /*is_causal=*/false, /*window_left=*/-1, options.softmax_scale, blhd_layout,
                                 verify_on_device);
      std::cout << "Full kernel (LSE) output vs reference        : " << (full_passed ? "Passed" : "Failed") << std::endl;

      // (2) Kernel LSE vs host log-sum-exp reference
      std::vector<float> lse_ref;
      compute_reference_lse(shape, options.softmax_scale, lse_ref);
      float max_lse_err = 0.f;
      for (std::size_t i = 0; i < lse_ref.size(); ++i) {
        float err = std::fabs(lse_full_host[i] - lse_ref[i]);
        max_lse_err = std::isnan(err) ? INFINITY : std::max(max_lse_err, err);
      }
      lse_passed = (max_lse_err < 0.1f);
      std::cout << "LSE output vs host log-sum-exp reference     : " << (lse_passed ? "Passed" : "Failed")
                << "  (max abs err = " << max_lse_err << ")" << std::endl;

      // (3) Sequence-parallel combined output vs reference
      std::vector<ElementO> combined;
      combine_partials(sp_chunks, batch, num_heads_q, seq_len_qo, head_size_vo, blhd_layout,
               partial_lse_host, partial_O_host, combined);
      compat::memcpy<ElementO>(this->block_O.get(), combined.data(), combined.size());
      compat::wait();
      sp_passed = this->verify(shape, /*is_causal=*/false, /*window_left=*/-1, options.softmax_scale, blhd_layout,
                               verify_on_device);
      std::cout << "Sequence-parallel (" << sp_chunks << " chunks) combined vs reference: "
                << (sp_passed ? "Passed" : "Failed") << std::endl;
    } else {
      std::cout << "Disposition is skipped." << std::endl;
    }

    if (options.iterations > 0) {
      double flops_qk = 2.0 * num_heads_q * double(batch) * seq_len_qo * double(seq_len_kv) * head_size_qk;
      double flops_pv = 2.0 * num_heads_q * double(batch) * seq_len_qo * double(seq_len_kv) * head_size_vo;
      double tflops_full = ((flops_qk + flops_pv) * 1e-12) / (ms_full / 1000.0);
      double tflops_sp   = ((flops_qk + flops_pv) * 1e-12) / (ms_sp   / 1000.0);
      std::cout << "Batch: " << batch << "\tNumHeads_q: " << num_heads_q << "\tNumHeads_kv: " << shape.num_heads_kv
                << "\tSeq Length QO: " << seq_len_qo << "\tSeq Length KV: " << seq_len_kv
                << "\tHead Size QK: " << head_size_qk << "\tHead Size VO: " << head_size_vo
                << "\tSP Chunks: " << sp_chunks << " (chunk len " << chunk_len << ")" << std::endl;
      printf("Performance Full:   %6.4f ms,  %4.3f TFlop/s\n", ms_full, tflops_full);
      printf("Performance SP-%-2d:  %6.4f ms,  %4.3f TFlop/s\n", sp_chunks, ms_sp, tflops_sp);
      printf("SP/FULL time ratio: %4.3f x\n\n", ms_sp / ms_full);
    }

    bool const all_passed = full_passed && lse_passed && sp_passed;
    return all_passed ? cutlass::Status::kSuccess : cutlass::Status::kErrorInternal;
  }
};
