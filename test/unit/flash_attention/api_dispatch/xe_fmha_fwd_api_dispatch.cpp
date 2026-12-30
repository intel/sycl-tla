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
    \brief Host-side tests of the FMHA forward API: per-format part dispatch, layout selection
           from strides, rejection messages and device buffers on the caller's queue. The
           configurations are stand-ins, so no attention kernel is compiled.
*/

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cutlass_unit_test.h"

#include "flash_attention_v2/device/mha_fwd_entry.hpp"
#include "flash_attention_v2/device/decode/mha_fwd_decode_base.hpp"
#include "flash_attention_v2/device/decode/mha_fwd_decode_mixed_precision.hpp"
#include "flash_attention_v2/device/decode/mha_fwd_decode_varlen.hpp"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_varlen.hpp"
#include "flash_attention_v2/utils/mha_xe35_zebin_patch.hpp"
#include "06_xe_fmha_fwd_dispatch.hpp"

namespace {

namespace detail = MHA_NAMESPACE::device::detail;
using MHA_NAMESPACE::device::FmhaFwdArguments;
using MHA_NAMESPACE::device::FmhaFwdStride;

template <int KV, int SubgroupsK>
using DecodePerHeadConfig = detail::XeFmhaFwdConfig<false, false,
    cute::Shape<cute::_4, cute::Int<KV>, cute::_128>,
    cute::Shape<cute::_4, cute::_64, cute::Int<KV>>,
    cute::Shape<cute::_4, cute::_256>,
    cute::Layout<cute::Shape<cute::_1, cute::Int<SubgroupsK>, cute::_1>>,
    void, 1, cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, float>;

struct CountedSequenceLength {
  int max_length;
  int const* cumulative_length;
  int* reads;

  CUTLASS_DEVICE
  int length(int idx) const {
    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
        sycl::access::address_space::global_space>{*reads}.fetch_add(1);
    return cumulative_length[idx + 1] - cumulative_length[idx];
  }
};

struct PageOffsetShape {
  CountedSequenceLength seq_len_kv;
  CountedSequenceLength seq_len_kv_cache;
};

// Names of the formats whose stand-in operation ran, in order.
std::vector<std::string>& run_formats() {
  static std::vector<std::string> formats;
  return formats;
}

template <class Format>
class RecordingOperation : public detail::FmhaFwdOperation {
public:
  void update(FmhaFwdArguments const&) override {}
  void run() override { run_formats().push_back(Format::name); }
};

// Provides the members fmha_fwd_prepare() reads from a configuration, like XeFmhaFwdConfig.
template <class Format>
struct RecordingConfig {
  struct Traits {
    static constexpr bool BlockScale = Format::BlockScale;
    static constexpr bool kGqaFusion = false;
  };
  static constexpr bool kDisableGqaKVPrefetch = false;
  static constexpr bool kKvDequantEnabled = false;
  static constexpr bool kKvDequantOnly = false;
  static constexpr bool kFullFp8Qkv = false;

  template <bool isVarLen, class Scheduler, bool DisableGqaKVPrefetch, bool BlhdLayout,
            bool PagedKVOnly, bool DisableSplitKVPrefetch = false, bool DecodeVarLen = false,
            bool FastExp = false>
  static cutlass::Status make_operation(FmhaFwdArguments const&,
                                        std::unique_ptr<detail::FmhaFwdOperation>& operation) {
    operation = std::make_unique<RecordingOperation<Format>>();
    return cutlass::Status::kSuccess;
  }
};

struct RecordingSelect {
  using Formats = detail::dtype::List<detail::dtype::Bf16, detail::dtype::Fp8E4M3>;

  template <class Format, class Visit>
  static cutlass::Status select(FmhaFwdArguments const&, Visit&& visit) {
    return visit(RecordingConfig<Format>{});
  }
};

// One part more than RecordingSelect has formats: the extra part is never dispatched to.
constexpr detail::FmhaFwdPartEntry kParts[] = {
  detail::fmha_fwd_run_part<false, RecordingSelect, 0>,
  detail::fmha_fwd_run_part<false, RecordingSelect, 1>,
  detail::fmha_fwd_run_part<false, RecordingSelect, 2>,
};

FmhaFwdArguments make_args(sycl::queue& queue, std::string const& dtype_q) {
  FmhaFwdArguments args;
  args.dtype_q = dtype_q;
  args.queue = &queue;
  return args;
}

// Element strides of contiguous [heads, rows, dim] (HND) and [rows, heads, dim] (NHD) tensors.
FmhaFwdStride hnd_stride(int heads, int rows, int dim) {
  return {dim, rows * dim, heads * rows * dim};
}
FmhaFwdStride nhd_stride(int heads, int rows, int dim) {
  return {heads * dim, dim, heads * rows * dim};
}

// The flat decode kernels are dispatched as visit(config) without a schedule. Wraps a
// visitor taking (config, schedule) so that those calls compile and return a
// default-constructed R (an empty vector, false, ...).
template <class R, class Visit>
struct FlatAware {
  Visit visit;

  template <class Config, class Schedule>
  R operator()(Config config, Schedule schedule) const {
    return visit(config, schedule);
  }
  template <class Config>
  R operator()(Config) const {
    return R{};
  }
};
template <class R, class Visit>
FlatAware<R, Visit> flat_aware(Visit visit) {
  return {visit};
}

template <bool Causal, bool BlockScale, class ShapeQK, class ShapePV, class ShapeOut,
          class SubgroupLayoutQK, class SubgroupLayoutPV, int PipelineStages,
          class ElementQ, class ElementK, class ElementV, class ElementScale, bool GqaFusion>
auto prefill_tile(detail::XeFmhaFwdConfig<Causal, BlockScale, ShapeQK, ShapePV, ShapeOut,
    SubgroupLayoutQK, SubgroupLayoutPV, PipelineStages, ElementQ, ElementK, ElementV, ElementScale, GqaFusion>) {
  return std::make_tuple(Causal, int(cute::get<0>(ShapeQK{})), int(cute::get<1>(ShapeQK{})),
      int(cute::get<2>(ShapeQK{})), int(cute::get<1>(ShapePV{})),
      int(cute::size(SubgroupLayoutQK{})), PipelineStages);
}

#if INTEL_TARGET_XE35
template <class MonoTag, int NumSGs>
auto prefill_tile(detail::XeFmhaFwdMonoConfig<MonoTag, NumSGs>) {
  using Traits = detail::Xe35MonoTraits<MonoTag>;
  return std::make_tuple(false, NumSGs * Traits::kQPerSg, Traits::kKvTileSize,
      Traits::kHeadDim, Traits::kHeadDim, NumSGs, 0);
}

constexpr auto decode_tile = [](auto config, auto) {
  auto tile = prefill_tile(config);
  return std::make_tuple(std::get<1>(tile), std::get<2>(tile), std::get<5>(tile));
};
#endif

} // namespace

// Named kernels at namespace scope: a host compiler other than clang
// (-fsycl-host-compiler) rejects unnamed kernel lambdas.
class SinglePageOffsetsKernel;
class PageDivisionKernel;
// Device pass only: a g++ host pass rejects the unknown attribute under -Werror.
#ifdef __SYCL_DEVICE_ONLY__
#define FMHA_TEST_SUB_GROUP_16 [[sycl::reqd_sub_group_size(16)]]
#else
#define FMHA_TEST_SUB_GROUP_16
#endif

#if INTEL_TARGET_XE35
TEST(XE_FMHA_Fwd_Api, xe35_emvec_requires_all_consumers) {
  constexpr size_t kStepBytes = 6 * 16;
  std::array<detail::Xe35EmvecStep, 64> steps{};
  std::vector<uint8_t> text(steps.size() * kStepBytes);
  for (size_t step = 0; step < steps.size(); ++step) {
    auto* inst = text.data() + step * kStepBytes;
    detail::xe35_write_inst16(inst, 0,  0xcd0602a88014115bULL, 0x4805f9170a0acb04ULL);
    detail::xe35_write_inst16(inst, 16, 0xcd0502a080101138ULL, 0x33010cd04ULL);
    detail::xe35_write_inst16(inst, 32, 0xce0502a080100038ULL, 0x33010ce04ULL);
    detail::xe35_write_inst16(inst, 48, 0x48060a908014a061ULL, 0x30010cd04ULL);
    uint64_t const subreg = (step & 1) << 51;
    detail::xe35_write_inst16(inst, 64, 0x4a0709c080100061ULL | subreg, 0x300204804ULL);
    detail::xe35_write_inst16(inst, 80, 0x4a0709c280101961ULL | subreg, 0x300204904ULL);
  }
  auto const offsets = detail::xe35_collect_isa_offsets(text.data(), text.size());
  auto matches = [&] { return detail::xe35_match_emvec(text.data(), text.size(), offsets, steps); };
  ASSERT_TRUE(matches());
  auto* last = text.data() + text.size() - kStepBytes;
  detail::xe35_write_hi(last, 32, 0x33010cd04ULL);
  EXPECT_FALSE(matches());
  detail::xe35_write_hi(last, 32, 0x33010ce04ULL);
  detail::xe35_write_hi(last, 48, 0x30010ce04ULL);
  EXPECT_FALSE(matches());
}
#endif

TEST(XE_FMHA_Fwd_Api, dispatch_parts_runs_the_part_of_the_selected_format) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  for (std::string const dtype : {"bf16", "fp8_e4m3"}) {
    run_formats().clear();
    FmhaFwdArguments args = make_args(queue, dtype);
    EXPECT_EQ(detail::fmha_fwd_dispatch_parts<RecordingSelect>(args, kParts), 0);
    EXPECT_EQ(run_formats(), std::vector<std::string>{dtype});
  }
}

TEST(XE_FMHA_Fwd_Api, dispatch_parts_without_dtype_runs_the_first_format) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  run_formats().clear();
  FmhaFwdArguments args = make_args(queue, "");
  EXPECT_EQ(detail::fmha_fwd_dispatch_parts<RecordingSelect>(args, kParts), 0);
  EXPECT_EQ(run_formats(), std::vector<std::string>{"bf16"});
}

TEST(XE_FMHA_Fwd_Api, dispatch_parts_rejects_a_format_not_built_in) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  run_formats().clear();
  std::string error;
  FmhaFwdArguments args = make_args(queue, "fp4_e2m1");
  args.error_message = &error;
  EXPECT_EQ(detail::fmha_fwd_dispatch_parts<RecordingSelect>(args, kParts), -1);
  EXPECT_TRUE(run_formats().empty());
  EXPECT_NE(error.find("fp4_e2m1"), std::string::npos) << error;
  EXPECT_NE(error.find("bf16"), std::string::npos) << error;
}

TEST(XE_FMHA_Fwd_Api, run_part_past_the_format_list_returns_error) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  run_formats().clear();
  FmhaFwdArguments args = make_args(queue, "bf16");
  EXPECT_EQ((detail::fmha_fwd_run_part<false, RecordingSelect, 2>(args)), -1);
  EXPECT_TRUE(run_formats().empty());
}

TEST(XE_FMHA_Fwd_Api, layout_is_read_from_q_strides) {
  FmhaFwdArguments args;
  args.num_heads_q = 8;
  args.num_heads_kv = 2;
  args.seq_len_qo = 128;
  args.stride_q = hnd_stride(8, 128, 64);
  EXPECT_FALSE(detail::fmha_blhd_layout(args));
  args.stride_q = nhd_stride(8, 128, 64);
  EXPECT_TRUE(detail::fmha_blhd_layout(args));
  // Unset strides select HND.
  args.stride_q = {};
  EXPECT_FALSE(detail::fmha_blhd_layout(args));
}

TEST(XE_FMHA_Fwd_Api, kv_dequant_respects_query_reuse_key_traffic_and_explicit_modes) {
  using KvDequant = MHA_NAMESPACE::device::FmhaKvDequant;
  struct SelectionCase {
    int query_rows;
    int64_t key_rows;
    bool doubled_rate;
    KvDequant requested;
    KvDequant expected;
  };
  int64_t const max_key_rows = int64_t(std::numeric_limits<int>::max()) * 2;
  SelectionCase const cases[] = {
      {896, 4096, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {896, 4096, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {1024, 4096, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {1024, 4096, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {1025, 4096, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {1025, 4096, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 65536, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 65536, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 65537, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {4096, 65537, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {1024, 65537, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {1024, 65537, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {4096, 135168, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {4096, 135168, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, max_key_rows, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {4096, max_key_rows, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {896, 135168, false, KvDequant::kPrePass, KvDequant::kPrePass},
      {896, 135168, true, KvDequant::kPrePass, KvDequant::kPrePass},
      {4096, 4096, false, KvDequant::kInKernel, KvDequant::kInKernel},
      {4096, 4096, true, KvDequant::kInKernel, KvDequant::kInKernel},
      {4096, 135168, false, KvDequant::kInKernel, KvDequant::kInKernel},
      {4096, 135168, true, KvDequant::kInKernel, KvDequant::kInKernel},
  };
  for (auto const& test : cases) {
    SCOPED_TRACE(::testing::Message() << "query_rows=" << test.query_rows
        << " key_rows=" << test.key_rows << " doubled_rate=" << test.doubled_rate
        << " requested=" << static_cast<int>(test.requested));
    EXPECT_EQ(detail::fmha_select_kv_dequant(
        test.query_rows, test.key_rows, test.doubled_rate, test.requested), test.expected);
  }
}

TEST(XE_FMHA_Fwd_Api, kv_dequant_bf16_and_mxfp8_selection) {
  using KvDequant = MHA_NAMESPACE::device::FmhaKvDequant;
  struct Bf16Case {
    int query_rows;
    int64_t key_rows;
    bool doubled_rate;
    KvDequant requested;
    KvDequant expected;
  };
  Bf16Case const bf16_cases[] = {
      {64, 4096, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {95, 4096, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {96, 4096, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {96, 4096, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {128, 135168, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 135168, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {64, 4096, false, KvDequant::kPrePass, KvDequant::kPrePass},
      {4096, 4096, true, KvDequant::kInKernel, KvDequant::kInKernel},
  };
  for (auto const& test : bf16_cases) {
    SCOPED_TRACE(::testing::Message() << "bf16 query_rows=" << test.query_rows
        << " key_rows=" << test.key_rows << " doubled_rate=" << test.doubled_rate
        << " requested=" << static_cast<int>(test.requested));
    EXPECT_EQ((detail::fmha_select_kv_dequant<cutlass::bfloat16_t, false>(
        test.query_rows, test.key_rows, test.doubled_rate, test.requested)), test.expected);
  }

  struct MxCase {
    int query_rows;
    int64_t key_rows;
    int gqa_group;
    bool doubled_rate;
    KvDequant requested;
    KvDequant expected;
  };
  MxCase const mx_cases[] = {
      // Short queries stay in-kernel even with high GQA.
      {192, 5312, 10, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {511, 8704, 8, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      // Tiny total KV length stays in-kernel to avoid launch overhead.
      {512, 512, 8, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      {512, 767, 8, true, KvDequant::kAutomatic, KvDequant::kInKernel},
      // The doubled-rate device lowers the reuse threshold from 6144 to 4096.
      {512, 8704, 8, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {512, 8704, 8, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {768, 768, 8, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {768, 768, 8, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      // GQA=1 crossover differs by doubled_rate (4096 with doubled rate vs 6144 without).
      {4096, 4096, 1, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 4096, 1, false, KvDequant::kAutomatic, KvDequant::kInKernel},
      {6144, 6144, 1, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      // Long context stays in prepass on both devices once query reuse is sufficient.
      {4096, 135168, 8, false, KvDequant::kAutomatic, KvDequant::kPrePass},
      {4096, 135168, 8, true, KvDequant::kAutomatic, KvDequant::kPrePass},
      // Explicit modes always override automatic selection.
      {192, 512, 1, false, KvDequant::kPrePass, KvDequant::kPrePass},
      {4096, 4096, 8, true, KvDequant::kInKernel, KvDequant::kInKernel},
  };
  for (auto const& test : mx_cases) {
    SCOPED_TRACE(::testing::Message() << "mxfp8 query_rows=" << test.query_rows
        << " key_rows=" << test.key_rows << " gqa=" << test.gqa_group
        << " doubled_rate=" << test.doubled_rate
        << " requested=" << static_cast<int>(test.requested));
    EXPECT_EQ((detail::fmha_select_kv_dequant<cutlass::half_t, true>(
        test.query_rows, test.key_rows, test.doubled_rate, test.requested, test.gqa_group)),
        test.expected);
  }

  static_assert(detail::dtype::supports_kv_dequant<detail::dtype::Qfp16KvFp8E4M3MmaFp16>);
  static_assert(detail::dtype::supports_kv_dequant<detail::dtype::Qfp16KvMxFp8E4M3MmaFp16>);
  static_assert(detail::dtype::supports_kv_dequant<detail::dtype::Qbf16KvFp8E4M3MmaBf16>);
  static_assert(!detail::dtype::supports_kv_dequant<detail::dtype::Bf16>);
  static_assert(!detail::dtype::supports_kv_dequant<detail::dtype::Qbf16KvFp8E4M3MmaFp8>);
  static_assert(cute::is_same_v<
      detail::dtype::PreconvertedFormat<detail::dtype::Qfp16KvFp8E4M3MmaFp16>,
      detail::dtype::Qfp16KvFp8E4M3Preconverted>);
  static_assert(cute::is_same_v<
      detail::dtype::PreconvertedFormat<detail::dtype::Qfp16KvMxFp8E4M3MmaFp16>,
      detail::dtype::Qfp16KvMxFp8E4M3Preconverted>);
  static_assert(cute::is_same_v<
      detail::dtype::PreconvertedFormat<detail::dtype::Qbf16KvFp8E4M3MmaBf16>,
      detail::dtype::Qbf16KvFp8E4M3Preconverted>);

  // Folded MXFP8 uses F8kvF16mma = false uniformly across all head dimensions (including hdim == 64).
  using MxHdim64Config = detail::XeFmhaFwdConfig<
      true, true, cute::Shape<cute::_256, cute::_64, cute::_32>,
      cute::Shape<cute::_256, cute::_32, cute::_64>, cute::Shape<cute::_256, cute::_64>,
      cute::Layout<cute::Shape<cute::_8, cute::_1, cute::_1>>, void, 2,
      cutlass::half_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::float_ue8m0_t>;
  static_assert(cute::is_same_v<
      typename MxHdim64Config::PreconvertedFormat,
      detail::dtype::Qfp16KvMxFp8E4M3Preconverted>);
  static_assert(!MxHdim64Config::template WithKvFormat<typename MxHdim64Config::PreconvertedFormat>::F8kvF16mma);
}

TEST(XE_FMHA_Fwd_Api, bf16_q_fp8_kv_defaults_to_bf16_mma_and_rejects_fp16_mma) {
  EXPECT_EQ(detail::fmha_dtype_name("bf16", "fp8_e4m3", ""), "qbf16_kvfp8_e4m3_mmabf16");
  EXPECT_EQ(detail::fmha_dtype_name("bf16", "fp8_e4m3", "bf16"), "qbf16_kvfp8_e4m3_mmabf16");
  EXPECT_EQ(detail::fmha_dtype_name("bf16", "fp8_e4m3", "fp8"), "qbf16_kvfp8_e4m3_mmafp8");
  EXPECT_EQ(detail::fmha_dtype_name("bf16", "fp8_e4m3", "fp8_e4m3"), "qbf16_kvfp8_e4m3_mmafp8");

  std::string dispatched;
  auto record = [&](auto format) {
    dispatched = decltype(format)::name;
    return 0;
  };
  EXPECT_EQ(detail::fmha_dispatch_dtype(
      detail::dtype::MixedPrecisionDtypes{}, "bf16", "fp8_e4m3", "", record), 0);
  EXPECT_EQ(dispatched, "qbf16_kvfp8_e4m3_mmabf16");

  dispatched.clear();
  EXPECT_EQ(detail::fmha_dispatch_dtype(
      detail::dtype::MixedPrecisionDtypes{}, "bf16", "fp8_e4m3", "fp8_e4m3", record), 0);
  EXPECT_EQ(dispatched, "qbf16_kvfp8_e4m3_mmafp8");

  std::string error;
  EXPECT_EQ(detail::fmha_dispatch_dtype(
      detail::dtype::MixedPrecisionDtypes{}, "bf16", "fp8_e4m3", "fp16", record, &error), -1);
  EXPECT_NE(error.find("qbf16_kvfp8_e4m3_mmafp16"), std::string::npos);
}

TEST(XE_FMHA_Fwd_Api, d256_prefill_nhd_gqa_tiles) {
  sycl::queue queue{sycl::property::queue::in_order{}};
#if INTEL_TARGET_XE35
  int const num_xe_cores = MHA_NAMESPACE::query_sm_count(queue);
#endif
  auto tile = [](auto config) { return prefill_tile(config); };
  auto check = [&](auto format) {
    using Format = decltype(format);
    auto check_args = [&](FmhaFwdArguments const& args, bool nhd) {
      SCOPED_TRACE(::testing::Message() << Format::name << " B=" << args.batch
          << " Q=" << args.seq_len_qo << " H=" << args.num_heads_q << "/" << args.num_heads_kv
          << " NHD=" << nhd << " causal=" << args.is_causal);
      bool use_small = false;
      int mono_rows = 0;
#if INTEL_TARGET_XE35
      if constexpr (detail::dtype::is_bf16<Format> && !Format::BlockScale) {
        if (args.batch == 1) {
          mono_rows = detail::xe35_bf16_d256_mono_tile_rows(args, num_xe_cores);
        }
      }
      int64_t const original_wgs = ((int64_t(args.seq_len_qo) + 511) / 512) *
          args.num_heads_q * args.batch;
      use_small = args.num_heads_q > args.num_heads_kv &&
          original_wgs > num_xe_cores;
      constexpr bool kBf16Small64 = detail::dtype::is_bf16<Format> && !Format::BlockScale;
#else
      constexpr bool kBf16Small64 = false;
#endif
      auto expected = kBf16Small64
          ? std::make_tuple(args.is_causal, 64, 64, 64, 64, 8, 2)
          : std::make_tuple(args.is_causal, 256, 64, 64, 64, 32, 2);
      if (mono_rows > 0) {
        expected = std::make_tuple(false, mono_rows, 32, 256, 256, mono_rows / 16, 0);
      } else if (use_small) {
        expected = detail::dtype::is_bf16<Format> ?
            std::make_tuple(args.is_causal, 128, 16, 64, 64, 8, 2) :
            std::make_tuple(args.is_causal, 256, 32, 128, 128, 16, 2);
      }
      EXPECT_EQ((detail::XeFmhaFwdPrefillVarlen<256>::select<Format>(args, tile)), expected);
    };
    for (auto [heads, kv_heads] : {std::pair{1, 1}, {8, 8}, {8, 4}, {12, 3}, {16, 2},
                                  {32, 8}, {64, 1}, {64, 4}, {96, 8}}) {
      for (int batch : {1, 8, 257}) {
        for (int length : {1, 128, 1024, 32768}) {
          FmhaFwdArguments args = make_args(queue, Format::name);
          args.num_heads_q = heads;
          args.num_heads_kv = kv_heads;
          args.batch = batch;
          args.seq_len_qo = args.seq_len_kv = length;
          args.head_size_qk = args.head_size_vo = 256;
          args.page_size = 256;
          for (bool causal : {false, true}) {
            args.is_causal = causal;
            args.stride_q = hnd_stride(heads, length, 256);
            args.stride_k = hnd_stride(kv_heads, length, 256);
            // A single-row, single-KV-head input has no distinct HND storage.
            check_args(args, length == 1 && kv_heads == 1);
            args.stride_q = nhd_stride(heads, length, 256);
            args.stride_k = nhd_stride(kv_heads, length, 256);
            check_args(args, true);
          }
        }
      }
    }
    FmhaFwdArguments args = make_args(queue, Format::name);
    args.num_heads_q = 64;
    args.num_heads_kv = 4;
    args.batch = 8;
    args.seq_len_qo = args.seq_len_kv = 1024;
    args.head_size_qk = args.head_size_vo = 256;
    args.page_size = 256;
    args.stride_q = nhd_stride(64, 1024, 256);
    args.stride_k = nhd_stride(4, 1024, 256);
    for (int control = 0; control < 12; ++control) {
      auto varied = args;
      switch (control) {
        case 0: varied.page_size = 0; break;
        case 1: varied.num_heads_q = 12; varied.num_heads_kv = 3; break;
        case 2: varied.page_size = 128; break;
        case 3: varied.num_heads_kv = 2; break;
        case 4: varied.batch = 257; break;
        case 5: varied.seq_len_qo = varied.seq_len_kv = 32768; break;
        case 6: varied.seq_len_kv_cache = 1; break;
        case 7: varied.kv_pool_rows = 8192; break;
        case 8: varied.batch = 256; break;
        case 9: varied.seq_len_kv = 1023; break;
        case 10: varied.page_size = 64; break;
        case 11: varied.page_size = 512; break;
      }
      for (bool causal : {false, true}) {
        varied.is_causal = causal;
        check_args(varied, true);
      }
    }
  };
  check(detail::dtype::Bf16{});
  check(detail::dtype::Fp8E4M3{});
  check(detail::dtype::Fp8E5M2{});
}

TEST(XE_FMHA_Fwd_Api, one_head_one_row_q_takes_layout_from_k) {
  // With one head and one row the HND and NHD Q strides are equal.
  FmhaFwdArguments args;
  args.num_heads_q = 1;
  args.num_heads_kv = 1;
  args.seq_len_qo = 1;
  args.stride_q = hnd_stride(1, 1, 64);
  args.stride_k = hnd_stride(1, 512, 64);
  EXPECT_FALSE(detail::fmha_blhd_layout(args));
  args.stride_k = nhd_stride(1, 512, 64);
  EXPECT_TRUE(detail::fmha_blhd_layout(args));
}

TEST(XE_FMHA_Fwd_Api, single_query_row_layout) {
  FmhaFwdArguments args;
  args.num_heads_q = 8;
  args.num_heads_kv = 2;
  args.seq_len_qo = 1;

  args.stride_q = hnd_stride(8, 1, 64);
  args.stride_k = hnd_stride(2, 512, 64);
  EXPECT_FALSE(detail::fmha_blhd_layout(args));

  args.stride_q = nhd_stride(8, 1, 64);
  args.stride_k = nhd_stride(2, 512, 64);
  EXPECT_TRUE(detail::fmha_blhd_layout(args));
}

#if INTEL_TARGET_XE35
TEST(XE_FMHA_Fwd_Api, d256_bf16_nhd_decode_packs_gqa_like_varlen) {
  auto selected = flat_aware<std::vector<int>>([](auto config, auto schedule) {
    using Schedule = decltype(schedule);
    constexpr bool persistent = cute::is_same_v<typename Schedule::Scheduler,
        MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>;
    return std::vector<int>{persistent, Schedule::BlhdLayout, Schedule::DisableGqaKVPrefetch,
                            decltype(config)::kKvTileSize, decltype(config)::SGTileQ};
  });
  for (int group : {8, 16}) {
    for (int batch : {1, 2, 4, 8, 16, 32, 128, 2048}) {
      for (int length : {2, 128, 256, 512, 1024, 2048, 4096, 32768, 131072}) {
        FmhaFwdArguments args;
        args.num_heads_kv = group == 8 ? 2 : 4;
        args.num_heads_q = group * args.num_heads_kv;
        args.batch = batch;
        args.seq_len_qo = args.seq_len_kv = 1;
        args.seq_len_kv_cache = length - 1;
        args.stride_q = nhd_stride(args.num_heads_q, 1, 256);
        args.stride_k = nhd_stride(args.num_heads_kv, length, 256);
        for (bool causal : {false, true}) {
          args.is_causal = causal;
          auto fixed = detail::XeFmhaFwdDecodeBase<256>::select<detail::dtype::Bf16>(args, selected);
          auto varlen = detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, selected);
          if (batch * args.num_heads_kv <= 4
              && ((group == 8 && length <= 256) || (group == 16 && length <= 128))) {
            EXPECT_EQ(varlen[0], 0);
            EXPECT_EQ(varlen[1], 1);
            EXPECT_EQ(fixed[0], group == 16);
            EXPECT_EQ(fixed[1], group == 16);
            continue;
          }
          if (group == 8 && ((batch <= 2 && length <= 1024) || (batch == 4 && length <= 128))) {
            EXPECT_EQ(fixed[0], 0);
            EXPECT_EQ(fixed[1], 0);
            continue;
          }
          if (group == 8 && batch * args.num_heads_kv < 32 && length >= 32768 && !causal) {
            EXPECT_EQ(fixed[0], 1);
            EXPECT_EQ(fixed[1], 0);
            EXPECT_EQ(fixed[3], 64);
            continue;
          }
          if (length <= 64 && (length <= 16 || batch * args.num_heads_kv <= 2048)) {
            EXPECT_EQ(fixed[0], 1);
            EXPECT_EQ(fixed[1], 1);
            EXPECT_EQ(varlen[0], 1);
            EXPECT_EQ(varlen[1], 1);
            continue;
          }
          EXPECT_EQ(fixed, varlen);
          EXPECT_EQ(fixed[0], 1);
          EXPECT_EQ(fixed[1], 1);
        }
      }
    }
  }
}

TEST(XE_FMHA_Fwd_Api, d256_nhd_varlen_short_kv_tiles) {
  auto tile = [](auto config, auto) { return decltype(config)::kKvTileSize; };
  for (int group : {4, 8, 13, 16}) {
    for (int batch : {1, 2, 3, 8, 16, 17, 32, 64, 128, 256,
                     511, 512, 513, 1023, 1024, 1025, 2048}) {
      for (int length : {1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 512}) {
        for (bool nhd : {false, true}) {
          FmhaFwdArguments args;
          args.num_heads_kv = group == 16 ? 4 : 2;
          args.num_heads_q = group * args.num_heads_kv;
          args.batch = batch;
          args.seq_len_qo = args.seq_len_kv = 1;
          args.seq_len_kv_cache = length - 1;
          args.stride_q = nhd ? nhd_stride(args.num_heads_q, 1, 256)
                              : hnd_stride(args.num_heads_q, 1, 256);
          args.stride_k = nhd ? nhd_stride(args.num_heads_kv, length, 256)
                              : hnd_stride(args.num_heads_kv, length, 256);
          bool const short_kv = (group == 8 || group == 16) && length <= 64
              && (length <= 16 || batch * args.num_heads_kv <= 2048);
          bool const per_head = nhd && batch * args.num_heads_kv <= 4
              && ((group == 8 && length <= 256) || (group == 16 && length <= 128));
          int const expected = per_head ? (length <= 64 ? 16 : 128)
              : short_kv ? (length <= 32 ? 16 : 64) : 128;
          EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, tile), expected);
          EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Fp8E4M3>(args, tile), 128);
        }
      }
    }
  }
}

TEST(XE_FMHA_Fwd_Api, d256_nhd_varlen_measured_packed_tiles) {
#if !INTEL_TARGET_XE35
  GTEST_SKIP() << "Measured decode tiles target CRI";
#else
  auto selected = decode_tile;
  // BHLD shares the NHD tiles; `bhld` overrides them where the NHD tile is a per-head loop,
  // which needs a page table.
  struct TileCase {
    int group, batch, length, page_size, rows, kv, subgroups;
    std::tuple<int, int, int> bhld = {0, 0, 0};
  };
  for (auto c : {
      TileCase{16, 1, 128, 256, 4, 128, 4, {16, 128, 16}},
      TileCase{16, 1, 129, 256, 16, 128, 16},
      TileCase{16, 4, 256, 256, 16, 128, 16},
      TileCase{8, 1, 64, 256, 4, 16, 1, {8, 64, 4}},
      TileCase{8, 8, 32, 256, 8, 16, 2},
      TileCase{16, 8, 32, 256, 16, 16, 4},
      TileCase{16, 8, 256, 256, 16, 64, 16},
      TileCase{16, 2, 128, 256, 16, 128, 16},
      TileCase{16, 512, 512, 256, 16, 64, 16},
      TileCase{16, 513, 512, 256, 16, 64, 8},
      TileCase{16, 8, 512, 0, 16, 128, 16},
      TileCase{8, 511, 128, 256, 8, 128, 8},
      TileCase{8, 512, 128, 256, 16, 128, 16},
      TileCase{8, 2048, 64, 256, 16, 128, 16},
      TileCase{8, 2048, 128, 64, 8, 128, 8},
      TileCase{8, 128, 4096, 256, 16, 128, 16},
      TileCase{8, 64, 4096, 256, 16, 128, 16}}) {
    SCOPED_TRACE(testing::Message() << "group=" << c.group << " batch=" << c.batch
        << " length=" << c.length << " page_size=" << c.page_size);
    FmhaFwdArguments args;
    args.num_heads_kv = c.group == 8 ? 2 : 4;
    args.num_heads_q = c.group * args.num_heads_kv;
    args.batch = c.batch;
    args.seq_len_qo = args.seq_len_kv = 1;
    args.seq_len_kv_cache = c.length - 1;
    args.page_size = c.page_size;
    args.stride_q = nhd_stride(args.num_heads_q, 1, 256);
    args.stride_k = nhd_stride(args.num_heads_kv, c.length, 256);
    EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, selected),
              std::make_tuple(c.rows, c.kv, c.subgroups));
    EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Fp8E4M3>(args, selected),
              std::make_tuple(c.group, 128, c.group / 2));
    args.stride_q = hnd_stride(args.num_heads_q, 1, 256);
    args.stride_k = hnd_stride(args.num_heads_kv, c.length, 256);
    auto const bhld_expected = std::get<0>(c.bhld) != 0
        ? c.bhld : std::make_tuple(c.rows, c.kv, c.subgroups);
    EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, selected),
              bhld_expected);
  }
#endif
}

#if INTEL_TARGET_XE35
template <class Format>
void check_bf16_kvfp8_decode_format() {
  using Select = detail::XeFmhaFwdDecodeVarlen<256>;
  static_assert(detail::FormatList<Select::Formats>::template index_of<Format>() >= 0);
  static_assert(detail::FormatList<detail::dtype::VarlenDtypes>::template index_of<Format>() < 0);
  static_assert(detail::FormatList<detail::dtype::VarlenDtypesNoE2M1>::template index_of<Format>() < 0);
  static_assert(detail::FormatList<detail::XeFmhaFwdDecodeVarlen<128>::Formats>::template index_of<Format>() < 0);
  sycl::queue queue{sycl::property::queue::in_order{}};
  int const cores = MHA_NAMESPACE::query_sm_count(queue);
  for (int group : {1, 2, 4, 8, 12, 16, 32, 64}) {
    for (int heads : {2, 4}) {
      for (int batch : {1, 2, 4, 5, 8, 9, 16, 17, 64}) {
        for (int kv : {1, 64, 127, 128, 129, 1024}) {
          for (bool nhd : {false, true}) {
            FmhaFwdArguments args = make_args(queue, Format::name);
            args.batch = batch;
            args.num_heads_kv = heads;
            args.num_heads_q = heads * group;
            args.seq_len_qo = args.seq_len_kv = 1;
            args.seq_len_kv_cache = kv - 1;
            args.stride_q = {256, 256, args.num_heads_q * 256};
            args.stride_k = nhd ? nhd_stride(heads, kv, 256) : hnd_stride(heads, kv, 256);
            bool const short_kv = nhd && group > 1 && group <= 32 && kv <= 128;
            bool const fused = short_kv && !(group <= 16 && int64_t(batch) * args.num_heads_q <= 2 * cores);
            bool const wide = short_kv || (nhd && group > 1 && group <= 32 && int64_t(batch) * heads <= cores);
            Select::select<Format>(args, flat_aware<void>([&](auto config, auto schedule) {
              using Config = decltype(config);
              using Schedule = decltype(schedule);
              static_assert(std::is_same_v<typename Config::Traits::ElementQ, cutlass::bfloat16_t>);
              static_assert(std::is_same_v<typename Config::Traits::ElementK, typename Format::ElementK>);
              static_assert(std::is_same_v<typename Config::Traits::ElementV, typename Format::ElementV>);
              static_assert(std::is_same_v<typename Config::Traits::ElementMma, cutlass::bfloat16_t>);
              static_assert(!Config::Traits::QuantizeQ);
              EXPECT_EQ(Config::Traits::kGqaFusion, fused);
              EXPECT_EQ((std::is_same_v<typename Schedule::Scheduler,
                  MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>), short_kv);
              EXPECT_EQ(Schedule::DecodeVarLen, short_kv);
              EXPECT_EQ(Schedule::BlhdLayout, nhd);
              EXPECT_EQ(Schedule::DisableGqaKVPrefetch, short_kv ? 1 : -1);
              EXPECT_EQ((std::is_same_v<Config, Select::MixedConfig<Format, 8, 64>>),
                        wide && !fused && group <= 8);
            }));
          }
        }
      }
    }
  }
}

TEST(XE_FMHA_Fwd_Api, d256_bf16_kvfp8_decode_preserves_mma_and_selects_schedule) {
  check_bf16_kvfp8_decode_format<detail::dtype::Qbf16KvFp8E4M3MmaBf16>();
  check_bf16_kvfp8_decode_format<detail::dtype::Qbf16KvFp8E5M2MmaBf16>();
}

TEST(XE_FMHA_Fwd_Api, mixed_varlen_example_dispatch_matches_api_format) {
  namespace dispatch = fmha_fwd_dispatch;
  using Formats = detail::dtype::DecodeVarlenD256Dtypes;
  for (std::string const kv : {"fp8_e4m3", "fp8_e5m2"}) {
    dispatch::DispatchOptions options;
    options.mode = "decode";
    options.varlen = true;
    options.head_size_qk = 256;
    options.q_dtype = "bf16";
    options.kv_dtype = kv;
    options.mma_dtype = "bf16";
    EXPECT_TRUE(dispatch::validate_options(options));
    std::string const name = detail::fmha_dtype_name("bf16", kv, "bf16");
    EXPECT_EQ(dispatch::dtype_suffix("bf16", kv, "bf16"), name);
    int calls = 0;
    EXPECT_EQ(detail::fmha_dispatch_dtype(Formats{}, "bf16", kv, "bf16", [&](auto format) {
      EXPECT_EQ(decltype(format)::name, name);
      ++calls;
      return 0;
    }), 0);
    EXPECT_EQ(calls, 1);
    for (int head_dim : {64, 96, 128, 192, 512}) {
      options.head_size_qk = head_dim;
      EXPECT_FALSE(dispatch::validate_options(options));
    }
    options.head_size_qk = 256;
    options.mode = "prefill";
    EXPECT_FALSE(dispatch::validate_options(options));
    options.mode = "decode";
    options.varlen = false;
    EXPECT_EQ(dispatch::validate_options(options), kv == "fp8_e4m3");
    options.varlen = true;
    for (std::string const mma : {"", "fp16", "fp8"}) {
      options.mma_dtype = mma;
      EXPECT_FALSE(dispatch::validate_options(options));
    }
  }
  int calls = 0;
  std::string error;
  for (std::string const q : {"bf16", "fp16"}) {
    EXPECT_EQ(detail::fmha_dispatch_dtype(Formats{}, q, "fp8_e5m2", "fp8", [&](auto) {
      ++calls;
      return 0;
    }, &error), -1);
    EXPECT_FALSE(error.empty());
  }
  EXPECT_EQ(calls, 0);
}
#endif

TEST(XE_FMHA_Fwd_Api, d256_nhd_varlen_tiny_grid_q_rows) {
  using TinyConfig = DecodePerHeadConfig<16, 1>;
  auto tiny = [](auto config, auto) { return cute::is_same_v<decltype(config), TinyConfig>; };
  for (int group : {4, 8, 13, 16}) {
    for (int heads : {1, 2, 4, 8}) {
      for (int batch : {1, 2, 3, 4, 8}) {
        for (int length : {0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
          for (bool nhd : {false, true}) {
            for (int query_length : {1, 2}) {
              FmhaFwdArguments args;
              args.num_heads_kv = heads;
              args.num_heads_q = group * heads;
              args.batch = batch;
              args.seq_len_qo = query_length;
              args.seq_len_kv = length > 0 ? 1 : 0;
              args.seq_len_kv_cache = length - args.seq_len_kv;
              args.stride_q = nhd ? nhd_stride(args.num_heads_q, query_length, 256)
                                  : hnd_stride(args.num_heads_q, query_length, 256);
              args.stride_k = nhd ? nhd_stride(heads, length, 256) : hnd_stride(heads, length, 256);
              bool const expected = detail::fmha_blhd_layout(args) && query_length == 1 && (group == 8 || group == 16)
                  && batch * heads <= 4 && length > 0 && length <= 64;
              EXPECT_EQ(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, tiny), expected);
              EXPECT_FALSE(detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Fp8E4M3>(args, tiny));
            }
          }
        }
      }
    }
  }
}

TEST(XE_FMHA_Fwd_Api, d256_nhd_varlen_per_head_selection) {
  auto selected = [](auto config, auto schedule) {
    using Config = decltype(config);
    using Schedule = decltype(schedule);
    bool const ordinary = cute::is_same_v<typename Schedule::Scheduler,
        MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<>>;
    bool const exact = cute::is_same_v<Config, DecodePerHeadConfig<16, 1>>
        || cute::is_same_v<Config, DecodePerHeadConfig<128, 4>>;
    return std::vector<int>{ordinary, Schedule::DecodeVarLen, exact, Config::kKvTileSize};
  };
  for (int group : {4, 8, 13, 16}) {
    for (int heads : {1, 2, 4, 8}) {
      for (int batch : {1, 2, 3, 4, 8}) {
        for (int length : {0, 1, 16, 17, 32, 33, 64, 65, 128, 129, 255, 256, 257, 512}) {
          for (bool nhd : {false, true}) {
            for (int query_length : {1, 2}) {
              SCOPED_TRACE(testing::Message() << "group=" << group << " heads=" << heads
                  << " batch=" << batch << " length=" << length << " nhd=" << nhd
                  << " query_length=" << query_length);
              FmhaFwdArguments args;
              args.num_heads_kv = heads;
              args.num_heads_q = group * heads;
              args.batch = batch;
              args.seq_len_qo = query_length;
              args.seq_len_kv = length > 0 ? 1 : 0;
              args.seq_len_kv_cache = length - args.seq_len_kv;
              args.stride_q = nhd ? nhd_stride(args.num_heads_q, query_length, 256)
                                  : hnd_stride(args.num_heads_q, query_length, 256);
              args.stride_k = nhd ? nhd_stride(heads, length, 256) : hnd_stride(heads, length, 256);
              // Single-head, single-row K has identical HND and NHD strides.
              bool const nhd_or_equivalent = nhd || (heads == 1 && length == 1);
              bool const expected = nhd_or_equivalent && query_length == 1 && batch * heads <= 4 && length > 0
                  && ((group == 8 && length <= 256) || (group == 16 && length <= 128));
              auto bf16 = detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Bf16>(args, selected);
              EXPECT_EQ(bf16[0], expected);
              EXPECT_EQ(bf16[1], expected);
              EXPECT_EQ(bf16[2], expected);
              if (expected) EXPECT_EQ(bf16[3], length <= 64 ? 16 : 128);
              auto fp8 = detail::XeFmhaFwdDecodeVarlen<256>::select<detail::dtype::Fp8E4M3>(args, selected);
              EXPECT_EQ(fp8[0], 0);
              EXPECT_EQ(fp8[1], 0);
              EXPECT_EQ(fp8[2], 0);
            }
          }
        }
      }
    }
  }
}

TEST(XE_FMHA_Fwd_Api, d256_nhd_packed_decode_preserves_other_paths) {
  auto blhd = flat_aware<bool>([](auto, auto schedule) { return decltype(schedule)::BlhdLayout; });
  FmhaFwdArguments args;
  args.num_heads_q = 16;
  args.num_heads_kv = 2;
  args.batch = 128;
  args.seq_len_qo = args.seq_len_kv = 1;
  args.seq_len_kv_cache = 4095;
  args.stride_q = hnd_stride(16, 1, 256);
  args.stride_k = hnd_stride(2, 4096, 256);
  EXPECT_FALSE(detail::XeFmhaFwdDecodeBase<256>::select<detail::dtype::Bf16>(args, blhd));
  args.stride_q = nhd_stride(16, 2, 256);
  args.stride_k = nhd_stride(2, 4096, 256);
  args.seq_len_qo = 2;
  EXPECT_FALSE(detail::XeFmhaFwdDecodeBase<256>::select<detail::dtype::Bf16>(args, blhd));
  args.seq_len_qo = 1;
  EXPECT_TRUE(detail::XeFmhaFwdDecodeBase<256>::select<detail::dtype::Fp8E4M3>(args, blhd));
  args.seq_len_qo = 2;
  EXPECT_FALSE(detail::XeFmhaFwdDecodeBase<256>::select<detail::dtype::Fp8E4M3>(args, blhd));
}
#endif

#if INTEL_TARGET_XE35
// The flat decode kernels are visited with a configuration only.
struct FlatProbe {
  template <class Config, class Schedule>
  bool operator()(Config, Schedule) const { return false; }
  template <class Config>
  bool operator()(Config) const { return true; }
};

TEST(XE_FMHA_Fwd_Api, d256_blhd_decode_selects_flat_kernels) {
  using Base = detail::XeFmhaFwdDecodeBase<256>;
  auto make = [](int hkv, int group, int batch, int length, bool nhd) {
    FmhaFwdArguments args;
    args.num_heads_kv = hkv;
    args.num_heads_q = hkv * group;
    args.batch = batch;
    args.head_size_qk = args.head_size_vo = 256;
    args.seq_len_qo = args.seq_len_kv = 1;
    args.seq_len_kv_cache = length - 1;
    args.stride_q = nhd ? nhd_stride(args.num_heads_q, 1, 256) : hnd_stride(args.num_heads_q, 1, 256);
    args.stride_k = nhd ? nhd_stride(hkv, length, 256) : hnd_stride(hkv, length, 256);
    return args;
  };
  FlatProbe probe;
  // bf16 KV: Hkv 4 / G4 from batch 16; Hkv 2 / G8 from batch 64 (or batch 32 with KV >= 4000); never G16.
  EXPECT_TRUE(Base::select<detail::dtype::Bf16>(make(4, 4, 16, 1024, true), probe));
  EXPECT_FALSE(Base::select<detail::dtype::Bf16>(make(4, 4, 16, 1024, false), probe));
  EXPECT_FALSE(Base::select<detail::dtype::Bf16>(make(4, 4, 8, 1024, true), probe));
  EXPECT_FALSE(Base::select<detail::dtype::Bf16>(make(4, 4, 16, 256, true), probe));
  EXPECT_TRUE(Base::select<detail::dtype::Bf16>(make(2, 8, 64, 1024, true), probe));
  EXPECT_TRUE(Base::select<detail::dtype::Bf16>(make(2, 8, 32, 4096, true), probe));
  EXPECT_FALSE(Base::select<detail::dtype::Bf16>(make(2, 8, 32, 1024, true), probe));
  EXPECT_FALSE(Base::select<detail::dtype::Bf16>(make(4, 16, 64, 4096, true), probe));

  // Varlen bf16 Q + fp8 KV on the bf16 MMA: paged, Hkv 4 / G4, batch >= 32, KV >= 8000.
  int cumulative[2] = {0, 1};
  FmhaFwdArguments args = make(4, 4, 32, 8000, true);
  args.page_size = 64;
  args.cu_seqlens_q = cumulative;
  args.cu_seqlens_kv = cumulative;
  using Varlen = detail::XeFmhaFwdDecodeVarlen<256>;
  EXPECT_TRUE(Varlen::select<detail::dtype::Qbf16KvFp8E4M3MmaBf16>(args, probe));
}
#endif

TEST(XE_FMHA_Fwd_Api, rejects_invalid_softmax_scale_before_selection) {
  cutlass::mha::device::FmhaFwdArguments args;
  std::string reason;
  args.error_message = &reason;
  std::unique_ptr<detail::FmhaFwdOperation> operation;
  bool selected = false;
  auto select = [&](auto&&) {
    selected = true;
    return cutlass::Status::kSuccess;
  };
  for (float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    reason.clear();
    args.softmax_scale = scale;
    EXPECT_EQ(detail::fmha_fwd_prepare<false>(args, select, operation), cutlass::Status::kErrorInvalidProblem);
    EXPECT_NE(reason.find("softmax_scale"), std::string::npos);
    EXPECT_FALSE(selected);
  }
  args.softmax_scale = 0.0625f;
  EXPECT_EQ(detail::fmha_fwd_prepare<true>(args, select, operation), cutlass::Status::kSuccess);
  EXPECT_TRUE(selected);
}

TEST(XE_FMHA_Fwd_Api, decode_varlen_strides_may_read_as_nhd) {
  // Decode varlen checks its strides in validate_decode_varlen() instead of by layout, because
  // valid decode varlen buffers can read as NHD:
  FmhaFwdArguments args;
  args.seq_len_qo = 1;

  // one Q head and one KV head, whose K strides read as NHD,
  args.num_heads_q = 1;
  args.num_heads_kv = 1;
  args.stride_q = {0, 64, 64};
  args.stride_k = {64, 64, 32768};
  EXPECT_TRUE(detail::fmha_blhd_layout(args));

  // and a [batch, 1, heads, dim] Q view, whose unused sequence stride spans all heads.
  args.num_heads_q = 8;
  args.num_heads_kv = 2;
  args.stride_q = {8 * 64, 64, 8 * 64};
  args.stride_k = {64, 4096 * 64, 2 * 4096 * 64};
  EXPECT_TRUE(detail::fmha_blhd_layout(args));
}

TEST(XE_FMHA_Fwd_Api, page_size_is_min_page_rows_times_a_power_of_two) {
  using MHA_NAMESPACE::collective::fmha_page_size_fits;
  // A KV tile of 128 rows whose subgroup slices fit in 64-row pages.
  for (int page_size : {64, 128, 256, 1024}) {
    EXPECT_TRUE(fmha_page_size_fits(page_size, 64)) << page_size;
  }
  for (int page_size : {0, 16, 32, 96, 192, 320}) {
    EXPECT_FALSE(fmha_page_size_fits(page_size, 64)) << page_size;
  }
  // A tile without sub-tile paging keeps the KV tile as its minimum page.
  EXPECT_FALSE(fmha_page_size_fits(64, 128));
  EXPECT_TRUE(fmha_page_size_fits(128, 128));
  EXPECT_TRUE(fmha_page_size_fits(512, 128));
  EXPECT_FALSE(fmha_page_size_fits(384, 128));
}

TEST(XE_FMHA_Fwd_Api, decode_single_page_offsets_skip_length_scan) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  std::vector<int> const lengths{0, 0, 1, 4, 7, 0, 1, 17, 142, 395, 0, 0, 16, 141, 394};
  std::vector<int> const zeroes(3, 0);
  MHA_NAMESPACE::DeviceBuffer<int> cumulative, reads, offsets;
  cumulative.reset(queue, lengths.size());
  reads.reset(queue, 3);
  offsets.reset(queue, 3);
  cumulative.copy_from_host(lengths.data(), lengths.size());
  reads.copy_from_host(zeroes.data(), zeroes.size());
  int const* cu = cumulative.get();
  int* counts = reads.get();
  int* output = offsets.get();
  queue.parallel_for<SinglePageOffsetsKernel>(sycl::nd_range<1>{16, 16},
      [=](sycl::nd_item<1> item) FMHA_TEST_SUB_GROUP_16 {
        PageOffsetShape const single{{3, cu, counts}, {253, cu + 5, counts}};
        PageOffsetShape const multiple{{3, cu, counts + 1}, {253, cu + 5, counts + 1}};
        PageOffsetShape const prefill{{3, cu, counts + 2}, {253, cu + 10, counts + 2}};
        int const one_page = MHA_NAMESPACE::kernel::fmha_sequence_page_offset<true>(single, 3, 256);
        int const many_pages = MHA_NAMESPACE::kernel::fmha_sequence_page_offset<true>(multiple, 3, 64);
        int const empty_first = MHA_NAMESPACE::kernel::fmha_sequence_page_offset(prefill, 3, 256);
        if (item.get_local_linear_id() == 0) {
          output[0] = one_page;
          output[1] = many_pages;
          output[2] = empty_first;
        }
      }).wait_and_throw();
  std::vector<int> actual_offsets(3), actual_reads(3);
  queue.memcpy(actual_offsets.data(), offsets.get(), 3 * sizeof(int)).wait_and_throw();
  queue.memcpy(actual_reads.data(), reads.get(), 3 * sizeof(int)).wait_and_throw();
  EXPECT_EQ(actual_offsets, (std::vector<int>{3, 4, 2}));
  EXPECT_EQ(actual_reads, (std::vector<int>{0, 6, 6}));
}

TEST(XE_FMHA_Fwd_Api, decode_page_division_preserves_ragged_prefixes_and_reads) {
  constexpr int sequences = 33;
  constexpr int width = sequences + 1;
  int const page_sizes[] = {1, 64, 192, 256, 1024};
  int const pattern[] = {0, 1, 17, 63, 64, 127, 128, 255, 256, 257, 511, 512, 1023};
  std::vector<int> cumulative(2 * width, 0);
  for (int b = 0; b < sequences; ++b) {
    int const length = pattern[b % 13], added = std::min(length, b % 4);
    cumulative[b + 1] = cumulative[b] + added;
    cumulative[width + b + 1] = cumulative[width + b] + length - added;
  }
  constexpr int cases = 5 * width;
  std::vector<int> zeroes(2 * cases, 0);
  sycl::queue queue{sycl::property::queue::in_order{}};
  MHA_NAMESPACE::DeviceBuffer<int> lengths, reads, offsets;
  lengths.reset(queue, cumulative.size());
  reads.reset(queue, zeroes.size());
  offsets.reset(queue, zeroes.size());
  lengths.copy_from_host(cumulative.data(), cumulative.size());
  reads.copy_from_host(zeroes.data(), zeroes.size());
  int const* cu = lengths.get();
  int* counts = reads.get();
  int* output = offsets.get();
  queue.parallel_for<PageDivisionKernel>(sycl::nd_range<1>{cases * 16, 16},
      [=](sycl::nd_item<1> item) FMHA_TEST_SUB_GROUP_16 {
        int const index = int(item.get_group_linear_id()), batch = index % width;
        int const page_size = page_sizes[index / width];
        PageOffsetShape const before{{3, cu, counts + index}, {1023, cu + width, counts + index}};
        PageOffsetShape const after{{3, cu, counts + cases + index},
                                    {1023, cu + width, counts + cases + index}};
        int const original = MHA_NAMESPACE::kernel::fmha_sequence_page_offset(before, batch, page_size);
        int const shifted = MHA_NAMESPACE::kernel::fmha_sequence_page_offset<false, true>(after, batch, page_size);
        if (item.get_local_linear_id() == 0) {
          output[index] = original;
          output[cases + index] = shifted;
        }
      }).wait_and_throw();
  std::vector<int> actual(2 * cases), actual_reads(2 * cases);
  queue.memcpy(actual.data(), output, actual.size() * sizeof(int)).wait_and_throw();
  queue.memcpy(actual_reads.data(), counts, actual_reads.size() * sizeof(int)).wait_and_throw();
  for (int p = 0; p < 5; ++p) {
    int expected = 0;
    for (int b = 0; b <= sequences; ++b) {
      int const index = p * width + b;
      EXPECT_EQ(actual[index], expected);
      EXPECT_EQ(actual[cases + index], expected);
      EXPECT_EQ(actual_reads[index], 2 * b);
      EXPECT_EQ(actual_reads[cases + index], 2 * b);
      if (b < sequences) expected += cute::ceil_div(pattern[b % 13], page_sizes[p]);
    }
  }
}

TEST(XE_FMHA_Fwd_Api, reject_stores_the_reason_and_returns_the_status) {
  std::string error;
  FmhaFwdArguments args;
  args.error_message = &error;
  EXPECT_EQ(detail::fmha_reject(args, "bad page size"), cutlass::Status::kErrorInvalidProblem);
  EXPECT_EQ(error, "bad page size");
  EXPECT_EQ(detail::fmha_reject(args, "paged only", cutlass::Status::kErrorNotSupported),
            cutlass::Status::kErrorNotSupported);
  EXPECT_EQ(error, "paged only");

  // Without a sink the reason is only reported.
  args.error_message = nullptr;
  EXPECT_EQ(detail::fmha_reject(args, "ignored"), cutlass::Status::kErrorInvalidProblem);
}

TEST(XE_FMHA_Fwd_Api, device_buffer_lives_in_the_context_of_its_queue) {
  // A queue on a context of its own, as a framework that creates its own queues has.
  sycl::device const device = sycl::queue{}.get_device();
  sycl::context const context{device};
  sycl::queue queue{context, device, sycl::property::queue::in_order{}};

  MHA_NAMESPACE::DeviceBuffer<int> buffer;
  std::vector<int> const host{3, 1, 4, 1, 5, 9, 2, 6};
  buffer.reset(queue, host.size());
  ASSERT_NE(buffer.get(), nullptr);
  EXPECT_EQ(buffer.size(), host.size());
  EXPECT_EQ(sycl::get_pointer_type(buffer.get(), context), sycl::usm::alloc::device);

  buffer.copy_from_host(host.data(), host.size());
  std::vector<int> back(host.size());
  queue.memcpy(back.data(), buffer.get(), back.size() * sizeof(int)).wait();
  EXPECT_EQ(back, host);

  buffer.reset(queue, 0);
  EXPECT_EQ(buffer.get(), nullptr);
  EXPECT_EQ(buffer.size(), 0u);
}

TEST(XE_FMHA_Fwd_Api, layout_detection_avoids_int32_stride_overflow) {
  // Large HND head stride where num_heads * stride.head overflows int32 into a negative value.
  FmhaFwdStride const large_hnd{/*seq=*/128, /*head=*/(1 << 29), /*batch=*/0};
  EXPECT_FALSE(detail::fmha_is_nhd(large_hnd, 8));

  FmhaFwdArguments args;
  args.num_heads_q = 64;
  args.num_heads_kv = 8;
  args.seq_len_qo = 1;
  args.stride_q = {128, 128, 64 * 128};
  args.stride_k = large_hnd;
  EXPECT_FALSE(detail::fmha_blhd_layout(args));
}

#if INTEL_TARGET_XE35
TEST(XE_FMHA_Fwd_Api, d128_bf16_packed_gqa_decode_tiles) {
  auto tile = [](int heads_q, int heads_kv, int length, int pitch = 0) {
    FmhaFwdArguments args;
    args.batch = 16;
    args.num_heads_kv = heads_kv;
    args.num_heads_q = heads_q;
    args.head_size_qk = args.head_size_vo = 128;
    args.seq_len_qo = 1;
    args.seq_len_kv = length;
    args.stride_q = pitch ? hnd_stride(heads_q, 1, 128) : nhd_stride(heads_q, 1, 128);
    args.stride_k = args.stride_v = pitch ? hnd_stride(heads_kv, pitch, 128)
                                          : nhd_stride(heads_kv, length, 128);
    auto selected = [](auto config, auto schedule) {
      using Tiles = typename decltype(config)::TileConfiguration;
      auto output = cute::get<2>(Tiles{});
      return std::tuple_cat(decode_tile(config, schedule), std::make_tuple(int(cute::get<1>(output))));
    };
    return detail::XeFmhaFwdDecodeBase<128>::select<detail::dtype::Bf16>(args, selected);
  };
  // (Q rows, KV columns, subgroups, output width). A 1024-row HND pitch is aligned to 256 KiB.
  EXPECT_EQ(tile(32, 4, 1024), std::make_tuple(8, 64, 4, 128));
  EXPECT_EQ(tile(32, 4, 1025), std::make_tuple(8, 128, 8, 128));
  EXPECT_EQ(tile(128, 8, 512, 1024), std::make_tuple(16, 256, 8, 128));
  EXPECT_EQ(tile(128, 8, 512, 512), std::make_tuple(16, 128, 8, 128));
  EXPECT_EQ(tile(128, 8, 513, 768), std::make_tuple(16, 128, 16, 128));
  EXPECT_EQ(tile(128, 8, 513, 1024), std::make_tuple(16, 128, 16, 64));
}

TEST(XE_FMHA_Fwd_Api, d128_long_kv_decode_tiles) {
  // (Q rows, KV columns, output width) distinguishes Q-split, V-split and full-width tiles.
  auto tile = [](auto config, auto) {
    using Tiles = typename decltype(config)::TileConfiguration;
    auto output = cute::get<2>(Tiles{});
    return std::make_tuple(int(cute::get<0>(output)), decltype(config)::kKvTileSize,
                           int(cute::get<1>(output)));
  };
  FmhaFwdArguments args;
  args.head_size_qk = args.head_size_vo = 128;
  args.page_size = 512;
  args.batch = 4;
  args.num_heads_kv = 4;
  args.num_heads_q = 32;
  args.seq_len_kv = 1;
  args.seq_len_kv_cache = 16384;
  args.stride_k = args.stride_v = hnd_stride(4, 512, 128);
  auto fixed = [&](int q_len) {
    args.seq_len_qo = q_len;
    args.stride_q = hnd_stride(32, q_len, 128);
    return detail::XeFmhaFwdDecodeBase<128>::select<detail::dtype::Bf16>(args, tile);
  };
  EXPECT_EQ(fixed(1), std::make_tuple(16, 128, 64));
  EXPECT_EQ(fixed(4), std::make_tuple(16, 128, 128));

  using Select = detail::XeFmhaFwdDecodeVarlen<128>;
  using Tensor = detail::dtype::Qfp16KvFp8E4M3MmaFp16;
  using Block = detail::dtype::Qfp16KvMxFp8E4M3MmaFp16;
  args.seq_len_qo = 1;
  auto mixed = [&](int batch, int heads, int group, int length) {
    args.batch = batch;
    args.num_heads_kv = heads;
    args.num_heads_q = heads * group;
    args.seq_len_kv_cache = length - 1;
    args.stride_q = nhd_stride(args.num_heads_q, 1, 128);
    args.stride_k = args.stride_v = nhd_stride(heads, 512, 128);
    return std::make_pair(Select::select<Tensor>(args, tile), Select::select<Block>(args, tile));
  };
  auto const vsplit = std::make_tuple(16, 256, 64);
  auto const full8 = std::make_tuple(8, 256, 128);
  auto const full16 = std::make_tuple(16, 256, 128);
  auto const block8 = std::make_tuple(8, 128, 128);
  EXPECT_EQ(mixed(2, 8, 8, 16385), std::make_pair(vsplit, block8));
  EXPECT_EQ(mixed(4, 4, 8, 16385), std::make_pair(full8, block8));
  EXPECT_EQ(mixed(8, 4, 8, 16384), std::make_pair(std::make_tuple(8, 128, 64), block8));
  EXPECT_EQ(mixed(8, 4, 8, 16385), std::make_pair(vsplit, block8));
  EXPECT_EQ(mixed(8, 4, 16, 16385), std::make_pair(full16, full16));
}

TEST(XE_FMHA_Fwd_Api, d128_nhd_decode_selects_expected_kv_tiles) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  auto kv_tile = [](auto config, auto...) { return decltype(config)::kKvTileSize; };

  // Block-scaled mixed precision (q=4, total_rows=32) keeps KV=256 above 10240 on strided NHD,
  // while non-block-scaled fp16 Q + fp8 KV switches to KV=128 to avoid L2 thrashing.
  FmhaFwdArguments args = make_args(queue, "fp16");
  args.batch = 16;
  args.num_heads_q = 64;
  args.num_heads_kv = 8;
  args.seq_len_qo = 4;
  args.seq_len_kv = 4;
  args.seq_len_kv_cache = 12288;
  args.head_size_qk = args.head_size_vo = 128;
  args.is_causal = true;
  args.stride_q = nhd_stride(64, 4, 128);
  args.stride_k = nhd_stride(8, 12292, 128);
  EXPECT_EQ((detail::XeFmhaFwdDecodeMixedPrecision<128>::select<
                 detail::dtype::Qfp16KvMxFp8E4M3MmaFp16>(args, kv_tile)), 256);
  EXPECT_EQ((detail::XeFmhaFwdDecodeMixedPrecision<128>::select<
                 detail::dtype::Qfp16KvFp8E4M3MmaFp16>(args, kv_tile)), 128);

  // Varlen d128 strided NHD switches to KV=256 for large grids (base_units >= 256) above 8192.
  FmhaFwdArguments varlen_args = make_args(queue, "fp16");
  varlen_args.batch = 32;
  varlen_args.num_heads_q = 64;
  varlen_args.num_heads_kv = 8;
  varlen_args.seq_len_qo = 1;
  varlen_args.seq_len_kv = 1;
  varlen_args.seq_len_kv_cache = 12288;
  varlen_args.head_size_qk = varlen_args.head_size_vo = 128;
  varlen_args.stride_q = {128, 128, 64 * 128};
  varlen_args.stride_k = nhd_stride(8, 12289, 128);
  EXPECT_EQ((detail::XeFmhaFwdDecodeVarlen<128>::select<
                 detail::dtype::Qfp16KvFp8E4M3MmaFp16>(varlen_args, kv_tile)), 256);
  EXPECT_EQ((detail::XeFmhaFwdDecodeVarlen<128>::select<
                 detail::dtype::Qfp16KvMxFp8E4M3MmaFp16>(varlen_args, kv_tile)), 256);
}

TEST(XE_FMHA_Fwd_Api, zebin_l0_descriptor_tags_and_live_consumer_rejection) {
  EXPECT_EQ(detail::Xe35L0Api::kZeStructureTypeModuleDesc, 0x1Bu);
  EXPECT_EQ(detail::Xe35L0Api::kZeStructureTypeKernelDesc, 0x1Du);

  auto push_inst = [](std::vector<uint8_t>& buf, uint64_t lo, uint64_t hi) {
    size_t const off = buf.size();
    buf.resize(off + 16);
    std::memcpy(buf.data() + off, &lo, 8);
    std::memcpy(buf.data() + off + 8, &hi, 8);
  };
  auto emit_mad = [&](std::vector<uint8_t>& buf, uint32_t g) {
    uint64_t const lo = 0x000602A88014005BULL | (uint64_t(g & 0xFFu) << 56);
    uint64_t const hi = 0x46053C0402023204ULL | (uint64_t((g >> 8) & 1u) << 32);
    push_inst(buf, lo, hi);
  };
  auto emit_exp = [&](std::vector<uint8_t>& buf, uint32_t r) {
    uint64_t const lo = 0x000502A080100038ULL | (uint64_t(r & 0xFFu) << 56);
    uint64_t const hi = 0x0000000030100004ULL | (uint64_t(r & 0xFFu) << 8)
                      | (uint64_t((r >> 8) & 1u) << 32) | (uint64_t((r >> 8) & 1u) << 33);
    push_inst(buf, lo, hi);
  };
  auto emit_mov = [&](std::vector<uint8_t>& buf, uint32_t dst, uint32_t src) {
    uint64_t const lo = 0x00050AA080100061ULL | (uint64_t(dst & 0xFFu) << 56);
    uint64_t const hi = 0x0000000000100004ULL | (uint64_t(src & 0xFFu) << 8)
                      | (uint64_t((dst >> 8) & 1u) << 32) | (uint64_t((src >> 8) & 1u) << 33);
    push_inst(buf, lo, hi);
  };
  // SIMD16 FP32 add with Dst.HStride=2: flat-regioned Src1 is <2;1,0> (2 GRFs) when scalar=false,
  // or <0;1,0> (1 GRF) when scalar=true (hi[52] == 1).
  auto emit_add_s1_stride2 = [&](std::vector<uint8_t>& buf, uint32_t dst, uint32_t s0, uint32_t s1, bool scalar) {
    uint64_t const lo = 0x000602A000100040ULL | (uint64_t(dst & 0xFFu) << 56);
    uint64_t const hi = 0x000000040A100004ULL | (uint64_t(s0 & 0xFFu) << 8)
                      | (uint64_t((dst >> 8) & 1u) << 32) | (uint64_t((s0 >> 8) & 1u) << 33)
                      | (uint64_t(s1 & 0xFFu) << 40) | (uint64_t((s1 >> 8) & 1u) << 58)
                      | (scalar ? (1ULL << 52) : 0ULL);
    push_inst(buf, lo, hi);
  };

  auto build_stream = [&](int bad_mode) {
    std::vector<uint8_t> code;
    for (uint32_t s = 0; s < 16; ++s) {
      uint32_t const g = 300u + 2u * (s & 3u);
      emit_mad(code, g);
      if (bad_mode == 1 && s == 3) {
        // Extra MOV reading live MAD destination GRF before its EXPs.
        emit_mov(code, 120u, g);
      } else if (bad_mode == 2 && s == 3) {
        // Extra MOV overwriting the second GRF of a live MAD before its second EXP.
        emit_mov(code, g + 1u, 120u);
      } else if (bad_mode == 3 && s == 3) {
        // Unrelated MOV touching disjoint GRFs must still be accepted.
        emit_mov(code, 120u, 122u);
      } else if (bad_mode == 5 && s == 3) {
        // Strided Src1 starting at g-1 with stride 2 reads [g-1, g], hitting live GRF g.
        emit_add_s1_stride2(code, 120u, 124u, g - 1u, false);
      } else if (bad_mode == 6 && s == 3) {
        // Scalar broadcast Src1 at g-1 (<0;1,0>) reads only g-1, disjoint from live [g, g+1].
        emit_add_s1_stride2(code, 120u, 124u, g - 1u, true);
      }
      emit_exp(code, g);
      if (bad_mode == 4 && s == 3) {
        // Extra MOV reading second half GRF g+1 between exp[0] and exp[1].
        emit_mov(code, 120u, g + 1u);
      }
      emit_exp(code, g + 1u);
      // Normal BF16 post-EXP pack MOV reading retired GRF g must remain accepted.
      emit_mov(code, 10u + s, g);
    }
    return code;
  };

  std::array<detail::Xe35EmvecStep, 16> steps{};
  auto good = build_stream(0);
  EXPECT_TRUE(detail::xe35_match_emvec(good.data(), good.size(),
                                       detail::xe35_collect_isa_offsets(good.data(), good.size()), steps));
  auto disjoint_mov = build_stream(3);
  EXPECT_TRUE(detail::xe35_match_emvec(disjoint_mov.data(), disjoint_mov.size(),
                                       detail::xe35_collect_isa_offsets(disjoint_mov.data(), disjoint_mov.size()), steps));
  auto read_live = build_stream(1);
  EXPECT_FALSE(detail::xe35_match_emvec(read_live.data(), read_live.size(),
                                        detail::xe35_collect_isa_offsets(read_live.data(), read_live.size()), steps));
  auto overwrite_live = build_stream(2);
  EXPECT_FALSE(detail::xe35_match_emvec(overwrite_live.data(), overwrite_live.size(),
                                        detail::xe35_collect_isa_offsets(overwrite_live.data(), overwrite_live.size()), steps));
  auto read_second_half = build_stream(4);
  EXPECT_FALSE(detail::xe35_match_emvec(read_second_half.data(), read_second_half.size(),
                                        detail::xe35_collect_isa_offsets(read_second_half.data(), read_second_half.size()), steps));
  auto strided_src1 = build_stream(5);
  EXPECT_FALSE(detail::xe35_match_emvec(strided_src1.data(), strided_src1.size(),
                                        detail::xe35_collect_isa_offsets(strided_src1.data(), strided_src1.size()), steps));
  auto scalar_src1 = build_stream(6);
  EXPECT_TRUE(detail::xe35_match_emvec(scalar_src1.data(), scalar_src1.size(),
                                       detail::xe35_collect_isa_offsets(scalar_src1.data(), scalar_src1.size()), steps));
}

TEST(XE_FMHA_Fwd_Api, mono_shape_excludes_seqused_kv) {
  sycl::queue queue{sycl::property::queue::in_order{}};
  alignas(64) uint8_t dummy[128]{};
  int const seq_dummy[2] = {0, 128};

  FmhaFwdArguments args = make_args(queue, "fp8_e4m3");
  args.batch = 1;
  args.num_heads_q = 8;
  args.num_heads_kv = 2;
  args.seq_len_qo = 512;
  args.seq_len_kv = 512;
  args.head_size_qk = args.head_size_vo = 128;
  args.q = args.k = args.v = args.o = dummy;
  args.stride_q = args.stride_o = {128, 512 * 128, 8 * 512 * 128};
  args.stride_k = args.stride_v = {128, 512 * 128, 2 * 512 * 128};
  args.cu_seqlens_q = seq_dummy;
  args.cu_seqlens_kv = seq_dummy;
  EXPECT_TRUE(detail::xe35_mono_shape_ok<128>(args));
  args.seqused_kv = seq_dummy;
  EXPECT_FALSE(detail::xe35_mono_shape_ok<128>(args));
}
#endif
