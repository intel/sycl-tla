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
    \brief Kernel configuration of the Xe FMHA forward entry points: XeFmhaFwdConfig instantiates
    the kernel for a tile configuration and builds its launch.
*/
#pragma once

#include <memory>
#include <string>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/float8.h"
#include "cutlass/kernel_hardware_info.hpp"

#include "mha_fwd_arguments.hpp"
#include "kernel/mha_fwd_kernel.hpp"
#include "kernel/mha_fwd_tile_scheduler.hpp"
#include "utils/mha_port.hpp"

#include "device/mha_fwd_dispatch.hpp"
#include "device/mha_fwd_launch.hpp"

namespace MHA_NAMESPACE::device::detail {

using namespace cute;

using FmhaStrideQKO = Stride<int, _1, int, int>;
using FmhaStrideV = Stride<_1, int, int, int>;

// Element types and data-format flags of a configuration.
template <bool BlockScale_,
          typename ElementQ_,
          typename ElementK_,
          typename ElementV_,
          typename ElementScale_ = float,
          bool kGqaFusion_ = false,
          typename ElementO_ = bfloat16_t,
          typename ElementMma_ = void,
          bool KvPreconverted = false,
          bool KvScaleFolded = false>
struct XeFmhaFwdTraits {
  using ElementQ = ElementQ_;
  using ElementK = ElementK_;
  using ElementV = ElementV_;
  using ElementO = ElementO_;
  using ElementScale = ElementScale_;
  // Accumulator type of the QK^T MMA.
  using ElementS = float;

  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool kGqaFusion = kGqaFusion_;

  template <typename T>
  static constexpr bool is_f8_v = cute::is_any_of_v<T, cute::float_e5m2_t, cute::float_e4m3_t>;
  template <typename T>
  static constexpr bool is_f16_v = cute::is_any_of_v<T, cute::half_t, cute::bfloat16_t>;
  using ElementMma = cute::conditional_t<cute::is_void_v<ElementMma_>, ElementQ, ElementMma_>;
#if !INTEL_TARGET_XE35
  static constexpr bool QuantizeQ = false;
#else
  static constexpr bool QuantizeQ = is_f16_v<ElementQ> && is_f8_v<ElementMma>
                                 && is_f8_v<ElementK> && is_f8_v<ElementV>
                                 && cute::is_same_v<ElementScale, float> && !BlockScale;
#endif
  static constexpr bool F8kvF16mma = is_f16_v<ElementMma>
                                  && ((is_f8_v<ElementK> && is_f8_v<ElementV>)
                                      || (KvPreconverted && !KvScaleFolded))
                                  && !QuantizeQ;
#if !INTEL_TARGET_XE35
  static constexpr bool PerTensorScale = false;
#else
  static constexpr bool PerTensorScale = (is_f8_v<ElementQ> || QuantizeQ) && is_f8_v<ElementK> && is_f8_v<ElementV>
                                      && cute::is_same_v<ElementScale, float> && !BlockScale;
#endif
};

template <class MMAOperation, class TileShape, class SubgroupLayout, bool CheckK = true>
constexpr bool fmha_mma_tile_fits_subgroups() {
  using AtomShape = typename MMA_Atom<MMAOperation>::Shape_MNK;
  return int(get<0>(TileShape{})) % (int(get<0>(AtomShape{})) * int(size<0>(SubgroupLayout{}))) == 0
      && int(get<1>(TileShape{})) % (int(get<1>(AtomShape{})) * int(size<1>(SubgroupLayout{}))) == 0
      && (!CheckK ||
          int(get<2>(TileShape{})) % (int(get<2>(AtomShape{})) * int(size<2>(SubgroupLayout{}))) == 0);
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Configuration
/////////////////////////////////////////////////////////////////////////////////////////////////

template <bool Causal,
          bool BlockScale,
          typename TileShapeQK,
          typename TileShapePV,
          typename TileShapeOutput,
          typename SubgroupLayoutQK,
          typename SubgroupLayoutPV_,      /* void -> default */
          int PipelineStages,
          typename ElementQ = bfloat16_t,
          typename ElementK = bfloat16_t,
          typename ElementV = bfloat16_t,
          typename ElementScale = float,
          bool kGqaFusion = false,
          typename ElementO = bfloat16_t,
          typename MMAOperation_ = void,    /* void -> default */
          typename StrideQ = FmhaStrideQKO,
          typename StrideK = FmhaStrideQKO,
          typename StrideV = FmhaStrideV,
          typename StrideO = FmhaStrideQKO,
          typename StrideScaleQ = FmhaStrideV,
          typename StrideScaleK = FmhaStrideV,
          typename StrideScaleV = FmhaStrideV,
          typename GmemTiledCopyQ = void,   /* void -> default block 2D */
          typename GmemTiledCopyK = void,
          typename GmemTiledCopyV = void,
          typename GmemTiledCopyO = void,
          XeStoreCachePolicy StoreCachePolicyO = XeStoreCachePolicy::kWT_WB_WB,
          bool AlignedHeadWindow = false,   /* XeDefault: 64 B-aligned K/V head windows (BLHD) */
          bool StreamQ = false,             /* XeDefault: stream Q per head-dim chunk */
          typename ElementMma_ = void,
          bool KvPreconverted = false,
          bool KvDequantEnabled = false,
          bool KvDequantOnly = false,
          bool KvScaleFolded = false,
          bool LocalMask = false>           /* sliding window on the causal mask (FmhaFwdArguments::window_left) */
struct XeFmhaFwdConfig {
  static_assert(!LocalMask || Causal, "A sliding window needs the causal mask");

  using Traits = XeFmhaFwdTraits<BlockScale, ElementQ, ElementK, ElementV, ElementScale, kGqaFusion, ElementO, ElementMma_, KvPreconverted, KvScaleFolded>;
  static constexpr bool F8kvF16mma = Traits::F8kvF16mma;
  static constexpr bool PerTensorScale = Traits::PerTensorScale;

  template <bool StreamQ_, typename ElementMmaOverride_ = ElementMma_,
            bool KvDequantOnly_ = KvDequantOnly>
  using WithMainloop = XeFmhaFwdConfig<Causal, BlockScale, TileShapeQK, TileShapePV, TileShapeOutput,
                                       SubgroupLayoutQK, SubgroupLayoutPV_, PipelineStages,
                                       ElementQ, ElementK, ElementV, ElementScale, kGqaFusion, ElementO,
                                       MMAOperation_, StrideQ, StrideK, StrideV, StrideO,
                                       StrideScaleQ, StrideScaleK, StrideScaleV,
                                       GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV, GmemTiledCopyO,
                                       StoreCachePolicyO, AlignedHeadWindow, StreamQ_,
                                       ElementMmaOverride_, KvPreconverted, KvDequantEnabled, KvDequantOnly_, KvScaleFolded, LocalMask>;

  using WithLocal = XeFmhaFwdConfig<Causal, BlockScale, TileShapeQK, TileShapePV, TileShapeOutput,
                                    SubgroupLayoutQK, SubgroupLayoutPV_, PipelineStages,
                                    ElementQ, ElementK, ElementV, ElementScale, kGqaFusion, ElementO,
                                    MMAOperation_, StrideQ, StrideK, StrideV, StrideO,
                                    StrideScaleQ, StrideScaleK, StrideScaleV,
                                    GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV, GmemTiledCopyO,
                                    StoreCachePolicyO, AlignedHeadWindow, StreamQ,
                                    ElementMma_, KvPreconverted, KvDequantEnabled, KvDequantOnly,
                                    KvScaleFolded, true>;

  // The causal windowed kernel of a non-causal configuration: one query token sees all its keys, so the
  // window of a decode call is all the causal mask adds.
  using WithCausalLocal = XeFmhaFwdConfig<true, BlockScale, TileShapeQK, TileShapePV, TileShapeOutput,
                                    SubgroupLayoutQK, SubgroupLayoutPV_, PipelineStages,
                                    ElementQ, ElementK, ElementV, ElementScale, kGqaFusion, ElementO,
                                    MMAOperation_, StrideQ, StrideK, StrideV, StrideO,
                                    StrideScaleQ, StrideScaleK, StrideScaleV,
                                    GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV, GmemTiledCopyO,
                                    StoreCachePolicyO, AlignedHeadWindow, StreamQ,
                                    ElementMma_, KvPreconverted, KvDequantEnabled, KvDequantOnly,
                                    KvScaleFolded, true>;

  template <typename ElementMmaOverride_>
  using WithElementMma = WithMainloop<StreamQ, ElementMmaOverride_>;

  // Base tiles selected for the pre-pass must not instantiate in-register FP8 conversion.
  using WithKvDequant = WithMainloop<StreamQ, ElementMma_, true>;
  static constexpr bool kKvDequantOnly = KvDequantOnly;

#if INTEL_TARGET_XE35
  static constexpr bool kKvDequantEnabled = KvDequantEnabled;
#else
  static constexpr bool kKvDequantEnabled = false;
#endif

  // Explicit storage provenance, supplied only by fixed-length mixed-precision prefill.
  template <class D>
  using WithKvFormat = XeFmhaFwdConfig<Causal, D::BlockScale, TileShapeQK, TileShapePV, TileShapeOutput,
      SubgroupLayoutQK, SubgroupLayoutPV_, PipelineStages, ElementQ,
      typename D::ElementK, typename D::ElementV, typename D::ElementScale, kGqaFusion, ElementO,
      MMAOperation_, StrideQ, StrideK, StrideV, StrideO, StrideScaleQ, StrideScaleK, StrideScaleV,
      GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV, GmemTiledCopyO,
      StoreCachePolicyO, AlignedHeadWindow, StreamQ, ElementMma_, D::KvPreconverted,
      dtype::supports_kv_dequant<D>, KvDequantOnly, D::KvScaleFolded, LocalMask>;


  using PreconvertedFormat = cute::conditional_t<
      cute::is_same_v<typename Traits::ElementMma, cutlass::bfloat16_t>,
      dtype::Qbf16KvFp8E4M3Preconverted,
      cute::conditional_t<BlockScale,
          dtype::Qfp16KvMxFp8E4M3Preconverted, dtype::Qfp16KvFp8E4M3Preconverted>>;

  static constexpr bool kCausal = Causal;
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();

  // KV rows consumed per mainloop iteration; a default page size is a multiple of it.
  static constexpr int kKvTileSize = get<1>(TileShapeQK{});

  // Default policy for the scheduler's GQA KV prefetch.
  static constexpr bool kDisableGqaKVPrefetch =
      MHA_NAMESPACE::kernel::fmha_gqa_disable_kv_prefetch<TileShapeQK>();

  static constexpr bool kFullFp8Qkv =
      (is_same_v<ElementQ, cutlass::float_e4m3_t> || is_same_v<ElementQ, cutlass::float_e5m2_t>) &&
      (is_same_v<ElementK, cutlass::float_e4m3_t> || is_same_v<ElementK, cutlass::float_e5m2_t>) &&
      (is_same_v<ElementV, cutlass::float_e4m3_t> || is_same_v<ElementV, cutlass::float_e5m2_t>);

#if !INTEL_TARGET_XE35
  using DefaultMMA = typename cute::conditional_t<
      cute::is_same_v<ElementQ, cutlass::float_e5m2_t> || cute::is_same_v<ElementQ, cutlass::float_e4m3_t>,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, half_t>,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>
  >;
  using MMAOperationPV = DefaultMMA;
#else
  using ElementMma = typename Traits::ElementMma;
  using DefaultDpasOp = XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementMma>;
  using DefaultBdpasOp = XE_BDPAS_TT<cute::gcd(SGTileQ, 8), float, ElementMma>;
  using DefaultMMA = cute::conditional_t<BlockScale, DefaultBdpasOp, DefaultDpasOp>;
  using MMAOperationPV = typename cute::conditional_t<
      cute::is_same_v<ElementV, cutlass::float_e5m2_t> || cute::is_same_v<ElementV, cutlass::float_e4m3_t> || KvPreconverted,
      DefaultMMA,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementV>
  >;
#endif

  using MMAOperation = cute::conditional_t<is_void_v<MMAOperation_>,
                                           DefaultMMA,
                                           MMAOperation_>;

  using SubgroupLayoutPV = cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                                               decltype(MHA_NAMESPACE::collective::get_sg_layout_pv(SubgroupLayoutQK{})),
                                               SubgroupLayoutPV_>;

  // Storage and scale semantics are independent of the tile configuration.
  using TileConfiguration = cute::tuple<TileShapeQK, TileShapePV, TileShapeOutput,
      SubgroupLayoutQK, SubgroupLayoutPV, Int<PipelineStages>, bool_constant<StreamQ>,
      bool_constant<AlignedHeadWindow>>;
  static constexpr int qk_depth_per_subgroup =
      get<2>(TileShapeQK{}) / size<2>(SubgroupLayoutQK{});
  static constexpr int pv_depth_per_subgroup =
      get<2>(TileShapePV{}) / size<2>(SubgroupLayoutPV{});

  // Single switch for the scheduler's GQA KV prefetch. It defaults to the
  // shared policy; callers with runtime workload information override it.
  // BlhdLayout identifies NHD (BLHD) tensors independently of variable-length sequences.
  // DisableSplitKVPrefetch turns off the KV prefetch of the split-KV (persistent) kernel.
  template <bool isVarLen, bool PagedKV, class Scheduler,
            bool DisableGqaKVPrefetch = kDisableGqaKVPrefetch,
            bool BlhdLayout = false, bool DisableSplitKVPrefetch = false,
            bool DecodeVarLen = false, bool FastExp = false>
  static cutlass::Status make_operation_mode(FmhaFwdArguments const& args,
                                             std::unique_ptr<FmhaFwdOperation>& operation) {
    constexpr bool PacksGqa = kGqaFusion ||
      is_same_v<Scheduler, MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>;
    constexpr bool BlhdGqa = BlhdLayout && PacksGqa;
    if (isVarLen && PacksGqa && fmha_blhd_layout(args) != BlhdLayout) {
      return fmha_reject(args, std::string("This varlen kernel is built for --layout=") +
                               (BlhdLayout ? "blhd" : "bhld") + " only");
    }
    // The KernelHardwareInfo struct holds the number of EUs on the GPU with a given device ID. This
    // information is used by the underlying kernel.
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = query_sm_count(*args.queue);

    using ProblemShapeType = MHA_NAMESPACE::kernel::FMHAProblemShape<isVarLen>;

    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;

    static_assert(fmha_mma_tile_fits_subgroups<MMAOperation, TileShapeQK, SubgroupLayoutQK, /*CheckK=*/false>(),
        "Q*K tile is not a multiple of the MMA atom shape times the subgroup layout");
    static_assert(fmha_mma_tile_fits_subgroups<MMAOperationPV, TileShapePV, SubgroupLayoutPV>(),
        "P*V tile is not a multiple of the MMA atom shape times the subgroup layout "
        "(e.g. fewer KV rows per KV subgroup than the P*V MMA depth)");

    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
        "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      // recast_ptr yields a subbyte_iterator for sub-byte element types so the
      // resulting tensor type matches the kernel's sub-byte correct addressing.
      return make_tensor(make_gmem_ptr(recast_ptr<decltype(val)>(&val)),
                         make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorPartialO = decltype(make_dummy_tensor(float{}, StrideO{}));
    using TensorScaleQ = decltype(make_dummy_tensor(ElementScale{}, StrideScaleQ{}));
    using TensorScaleK = decltype(make_dummy_tensor(ElementScale{}, StrideScaleK{}));
    using TensorScaleV = decltype(make_dummy_tensor(ElementScale{}, StrideScaleV{}));

    // Mainloop
    using MainloopDispatchPolicy =
        MHA_NAMESPACE::XeDefault<PipelineStages, AlignedHeadWindow, StreamQ>;
    using CollectiveMainloop = MHA_NAMESPACE::collective::FMHAFwdMainloop<
        MainloopDispatchPolicy, Causal, BlockScale, F8kvF16mma, PerTensorScale,
        PagedKV,
        TiledMMAQK, TiledMMAPV, VTiles,
        TensorQ, TensorK, TensorV,
        TensorScaleQ, TensorScaleK, TensorScaleV,
        GmemTiledCopyQ, GmemTiledCopyK, GmemTiledCopyV, BlhdGqa, FastExp, LocalMask
    >;
    static_assert(is_same_v<typename CollectiveMainloop::ElementS, typename Traits::ElementS>,
        "Traits::ElementS must match the QK^T accumulator type");
    static_assert(!PagedKV || CollectiveMainloop::BLK_K <= CollectiveMainloop::kSubTilePageRows
                  || CollectiveMainloop::kSubTilePaging,
        "Paged tiles wider than 64 KV rows must address 64-row pages: each KV subgroup slice "
        "(BLK_K / KV subgroups) must divide 64 rows; pick a KV tile or subgroup layout that does");

    // Epilogue
    using CollectiveEpilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
        CollectiveMainloop,
        TileShapeOutput,
        TensorO,
        GmemTiledCopyO,
        void,
        StoreCachePolicyO
    >;

    // Split-KV epilogue additionally stores per-split softmax statistics (exp
    // sum + max logit) via the optional TensorLSE template parameter.
    using TensorLSE = decltype(make_dummy_tensor(float{}, StrideO{}));
    using CollectiveEpilogueSplit = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
        CollectiveMainloop,
        TileShapeOutput,
        TensorPartialO,
        void,
        TensorLSE,
        StoreCachePolicyO
    >;

    if constexpr (is_same_v<Scheduler, MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>) {
      using FMHAKernel = MHA_NAMESPACE::kernel::XeFMHAFwdDynamicSplitKernel<
          ProblemShapeType, CollectiveMainloop, CollectiveEpilogue,
          CollectiveEpilogueSplit, Scheduler, DisableSplitKVPrefetch>;
      using ReduceKernel = MHA_NAMESPACE::reduction::kernel::ReduceDynamicSplitK<FMHAKernel>;
      return fmha_make_launcher<XeFmhaFwdLauncher<FMHAKernel, isVarLen, ReduceKernel>>(args, hw_info, operation);
    } else {
      if constexpr (kGqaFusion) {
        constexpr int QK_BLK_M = cute::get<0>(TileShapeQK{});
        if (args.seq_len_qo < 1 || args.seq_len_qo > QK_BLK_M) {
          return fmha_reject(args, "[FMHAConfig] kGqaFusion supports 1 <= seq_len_qo <= " +
                                   std::to_string(QK_BLK_M) + " (got " +
                                   std::to_string(args.seq_len_qo) + ")");
        }
      }
      // One generic scheduler covers batch==1 / no-GQA; specializing only multiplies kernels.
      using SchedulerSpec = cute::conditional_t<Scheduler::kHeadPacked,
          MHA_NAMESPACE::kernel::XeFHMAHeadPackedTileScheduler<Causal, SGTileQ>,
          MHA_NAMESPACE::kernel::XeFHMAIndividualTileScheduler<
              /*OneBatch=*/false, /*NoGQA=*/false, Causal, kGqaFusion,
              Scheduler::kDisablePrefetchV, DisableGqaKVPrefetch,
              Scheduler::kInterleaveCausalQTiles, Causal && Scheduler::kCoLocateQV>>;
      auto make_launcher = [&](auto early_exit_t) {
        using FMHAKernel = MHA_NAMESPACE::kernel::XeFMHAFwdKernel<
          ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec,
          decltype(early_exit_t)::value, isVarLen && DecodeVarLen>;
        return fmha_make_launcher<XeFmhaFwdLauncher<FMHAKernel, isVarLen, void, DecodeVarLen>>(
            args, hw_info, operation);
      };

      // Partial-tile launches whose inactive subgroups can exit early run a separate instantiation.
      using EarlyExitKernel = MHA_NAMESPACE::kernel::XeFMHAFwdKernel<
          ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, SchedulerSpec, true>;
      constexpr bool kMayExitEarly = Causal && EarlyExitKernel::kIndependentSubgroups
                                  && !SchedulerSpec::kHeadPacked;
      if constexpr (kMayExitEarly) {
        ProblemShapeType shape{};
        shape.batch = args.batch;
        shape.num_heads_q = args.num_heads_q;
        shape.num_heads_kv = args.num_heads_kv;
        if constexpr (isVarLen) {
          shape.seq_len_qo = MHA_NAMESPACE::VariableLength{args.seq_len_qo};
          shape.seq_len_kv = MHA_NAMESPACE::VariableLength{args.seq_len_kv};
          shape.seq_len_kv_cache = MHA_NAMESPACE::VariableLength{args.seq_len_kv_cache};
        } else {
          shape.seq_len_qo = args.seq_len_qo;
          shape.seq_len_kv = args.seq_len_kv;
          shape.seq_len_kv_cache = args.seq_len_kv_cache;
        }
        shape.head_size_qk = args.head_size_qk;
        shape.head_size_vo = args.head_size_vo;
        return EarlyExitKernel::inactive_early_exit_applies(shape, hw_info)
            ? make_launcher(std::true_type{})
            : make_launcher(std::false_type{});
      } else {
        return make_launcher(std::false_type{});
      }
    }
  }

  // Selects the kernel for `args` and builds its launch in `operation`. PagedKVOnly builds only
  // the paged-KV kernels, for callers that always pass a page table.
  template <bool isVarLen, class Scheduler,
            bool DisableGqaKVPrefetch = kDisableGqaKVPrefetch,
            bool BlhdLayout = false, bool PagedKVOnly = false, bool DisableSplitKVPrefetch = false,
            bool DecodeVarLen = false, bool FastExp = false>
  static cutlass::Status make_operation(FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation) {
    bool const external_pages = args.page_table != nullptr;
    if constexpr (PagedKVOnly) {
      if (!external_pages) {
        return fmha_reject(args, "This entry point is built for paged KV only and needs a page table",
                           cutlass::Status::kErrorNotSupported);
      }
    } else {
      // Every sequence's KV fits in one page, so the non-paged kernel reads it without any
      // paged-KV metadata: by batch stride for internally built buffers, or from the sequence's
      // page of a caller page table (single-page KV, see FMHAFwdMainloop::Arguments::ptr_page_table).
      // Block-scaled KV keeps the paged kernel; its scale tensors are not re-based per page.
      constexpr bool kIsDecodeVarLen = isVarLen && (DecodeVarLen
          || is_same_v<Scheduler, MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>);
      bool const single_page_kv = (!isVarLen || kIsDecodeVarLen) && args.page_size > 0
          && args.page_size >= args.seq_len_kv_cache + args.seq_len_kv
          && !(external_pages && BlockScale)
          && (!isVarLen || !external_pages || args.kv_pool_rows > 0 || args.max_pages_per_seq == 1);
      if (args.page_size == 0 || single_page_kv) {
        return make_operation_mode<isVarLen, false, Scheduler, DisableGqaKVPrefetch, BlhdLayout,
                                   DisableSplitKVPrefetch, DecodeVarLen, FastExp>(args, operation);
      }
    }
    return make_operation_mode<isVarLen, true, Scheduler, DisableGqaKVPrefetch, BlhdLayout,
                               DisableSplitKVPrefetch, DecodeVarLen, FastExp>(args, operation);
  }
};

template <class Config, bool StreamQ, class ElementMma = typename Config::Traits::ElementMma>
using XeFmhaFwdMainloopOpts = typename Config::template WithMainloop<StreamQ, ElementMma>;

template <class Config, class ElementMma>
using XeFmhaFwdMmaOpts = typename Config::template WithElementMma<ElementMma>;

} // namespace MHA_NAMESPACE::device::detail
