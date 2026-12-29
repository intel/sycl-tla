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
    \brief Unified single-kernel Prefill + Decode (PD-mixed) FMHA forward kernels for Intel Xe3p
    (CRI), supporting:
      - FP8 E4M3 hdim128 ( 8-SG/WG: Xe35Fp8Mono / CuTe Q128xK64 Prefill +  8-SG GQA Decode)
      - BF16     hdim128 (16-SG/WG: Xe35Bf16Mono Prefill + 16-SG Decode;
                           8-SG/WG: CuTe Q128xK64 Prefill +  8-SG GQA Decode)
      - BF16     hdim256 (16-SG/WG: Xe35Bf16D256Mono 2-SG D-Split Prefill + 16-SG ShapeQK16 Decode;
                           8-SG/WG: Mono + split-KV Decode or CuTe Q64xK64 + ShapeQK8 Decode)

    Persistent variants use static role partitioning or work-stealing counters reset at launch
    entry by the cooperative single-launch prologue before the root-group barrier.
    Static split-KV assigns one WG per tile or partition; the last WG for each decode head
    merges the partitions in place without a second launch.
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

#include <cute/tensor.hpp>
#include "cutlass/bfloat16.h"
#include "cutlass/float8.h"
#include "cutlass/kernel_hardware_info.h"
#include "cute/util/compat.hpp"

#include "device/mha_fwd_config.hpp"
#include "device/prefill/mha_fwd_prefill_xe35_mono.hpp"
#include "kernel/mha_fwd_kernel.hpp"
#include "utils/mha_xe35_bf16_d256_mono_isa.hpp"
#include "utils/mha_xe35_bf16_mono_isa.hpp"
#include "utils/mha_xe35_fp8_mono_isa.hpp"

namespace MHA_NAMESPACE::kernel {

using namespace cute;

namespace detail {

template <class>
inline constexpr bool kPdMixedDependentFalse = false;

constexpr size_t pd_align_up_64(size_t bytes) {
  return (bytes + 63u) & ~size_t(63u);
}

// Workgroup control block stored in the tail 64 B of SLM so calling register-heavy inner loops
// (485..501 GRF monolithic vISA prefill callees) does not pin outer scheduling scalars in GRFs.
struct PdMixedWgState {
  int slot;          // Atomic claim broadcast slot / static tile cursor
  int num_phases;    // 1 (static or D->P only prefill WG) or 2 (work-stealing)
  int start_decode;  // 1 if this WG starts in Decode role, 0 if Prefill
  int d_start;       // Static initial Decode task index
  int d_stride;      // Static Decode stride (number of Decode WGs)
  int p_start;       // Static initial Prefill tile index
  int p_stride;      // Static Prefill stride (number of Prefill WGs)
};
static_assert(sizeof(PdMixedWgState) <= 64, "PdMixedWgState must fit in the 64 B SLM tail");

struct PdMixedPrefillSchedParams {
  int* counter;
  int total_tiles;
  int q_tiles;
  int total_bh;
  int num_heads_q;
  int gqa_group_size;
  int is_causal;
};

struct PdMixedDecodeSchedParams {
  int* counter;
  int total_bh;
  int num_heads_kv;
  int gqa_group_size;
};

// Minimal scheduler stub used only to derive SharedStorage / KernelParams from XeFMHAFwdKernel.
template <bool GqaFusion, bool DisableKVPrefetch>
struct PdMixedStubScheduler {
  static constexpr bool kGqaFusion = GqaFusion;
  static constexpr bool kPersistentBh = false;
  static constexpr bool kHeadPacked = false;
  static constexpr bool kDisablePrefetchV = false;
  static constexpr bool kDisableKVPrefetch = DisableKVPrefetch;
  static constexpr bool kInterleaveCausalQTiles = false;
  static constexpr bool kCoLocateQV = false;

  struct Params {};

  template <class ProblemShape, class TileShape>
  static Params to_underlying_arguments(ProblemShape const&, cutlass::KernelHardwareInfo, TileShape const&) {
    return {};
  }

  template <int Num_SGs>
  static cutlass::dim3 get_grid_shape(Params const&) {
    return cutlass::dim3(1, 1, 1);
  }
};

using PdElementO = cutlass::bfloat16_t;
using PdStrideQ  = cute::Stride<int64_t, cute::_1, int64_t, int64_t>;
using PdStrideK  = PdStrideQ;
using PdStrideV  = cute::Stride<cute::_1, int64_t, int64_t, int64_t>;
using PdStrideO  = PdStrideQ;
using PdStrideS  = PdStrideV;

template <class Elem, class Str>
auto pd_dummy_tensor(Elem val, Str s) {
  return make_tensor(make_gmem_ptr(recast_ptr<Elem>(&val)), make_layout(repeat<rank_v<Str>>(1), s));
}

using PdTensorO  = decltype(pd_dummy_tensor(PdElementO{}, PdStrideO{}));
using PdTensorSc = decltype(pd_dummy_tensor(float{}, PdStrideS{}));

// -------------------------------------------------------------------------------------------------
// Parameterized CuTe Prefill type bundle (8-SG/WG across FP8 d128, BF16 d128, BF16 d256)
// -------------------------------------------------------------------------------------------------
template <class ElementQKV, int HeadDim, int BlkQ, int BlkK, int QKTileK, int PVTileN,
          int SgQ, bool Causal, bool FastExp>
struct PdMixedPrefillCuteTypesBase {
  using ElementQ = ElementQKV;
  using ElementK = ElementQKV;
  using ElementV = ElementQKV;
  using ElementO = PdElementO;
  static constexpr int kNumSGs = SgQ;
  static constexpr bool kIsFp8 = std::is_same_v<ElementQKV, cutlass::float_e4m3_t>;
  static constexpr bool kFastExp = kIsFp8 && FastExp;

  using TensorQ  = decltype(pd_dummy_tensor(ElementQ{}, PdStrideQ{}));
  using TensorK  = decltype(pd_dummy_tensor(ElementK{}, PdStrideK{}));
  using TensorV  = decltype(pd_dummy_tensor(ElementV{}, PdStrideV{}));
  using ShapeQK  = Shape<Int<BlkQ>, Int<BlkK>, Int<QKTileK>>;
  using ShapePV  = Shape<Int<BlkQ>, Int<PVTileN>, Int<BlkK>>;
  using ShapeOut = Shape<Int<BlkQ>, Int<HeadDim>>;
  using SGLayout = Layout<Shape<Int<SgQ>, _1, _1>>;
  static constexpr int kVTiles = HeadDim / PVTileN;
  static_assert(HeadDim % PVTileN == 0, "HeadDim must be divisible by PVTileN");
  using Config   = MHA_NAMESPACE::device::detail::XeFmhaFwdConfig<
      Causal, false, ShapeQK, ShapePV, ShapeOut, SGLayout, void, 2,
      ElementQ, ElementK, ElementV>;
  using ProblemShape = FMHAProblemShape<false>;
  using TiledMMAQK   = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperation>, Layout<ShapeQK>, SGLayout>::TiledMMA;
  using TiledMMAPV   = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperationPV>, Layout<ShapePV>, typename Config::SubgroupLayoutPV>::TiledMMA;
  using MainloopPolicy = MHA_NAMESPACE::XeDefault<2, false, false>;
  using Mainloop = MHA_NAMESPACE::collective::FMHAFwdMainloop<
      MainloopPolicy, Causal, /*BlockScale=*/false, /*F8kvF16mma=*/false,
      /*PerTensorScale=*/kIsFp8, /*PagedKV=*/true,
      TiledMMAQK, TiledMMAPV, kVTiles,
      TensorQ, TensorK, TensorV, PdTensorSc, PdTensorSc, PdTensorSc,
      void, void, void, /*BlhdGqa=*/false, kFastExp>;
  static_assert(!kIsFp8 || kFastExp || Mainloop::kUseXe35Fp8Q16K64,
                "PD-mixed FP8 CuTe Prefill (native exp2) must activate Xe3p FP8 Q16xK64 mainloop");
  using Epilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
      Mainloop, ShapeOut, PdTensorO, void, void, cute::XeStoreCachePolicy::kWT_WB_WB>;
  using Kernel = XeFMHAFwdKernel<
      ProblemShape, Mainloop, Epilogue, PdMixedStubScheduler<false, false>, false, false>;
};

template <class ElementQKV, int HeadDim, bool Causal, bool FastExp>
struct PdMixedPrefillCuteTypes;

template <bool Causal, bool FastExp>
struct PdMixedPrefillCuteTypes<cutlass::float_e4m3_t, 128, Causal, FastExp>
    : PdMixedPrefillCuteTypesBase<cutlass::float_e4m3_t, 128, 128, 64, 128, 64, 8, Causal, FastExp> {};

template <bool Causal, bool FastExp>
struct PdMixedPrefillCuteTypes<cutlass::bfloat16_t, 128, Causal, FastExp>
    : PdMixedPrefillCuteTypesBase<cutlass::bfloat16_t, 128, 128, 64, 32, 64, 8, Causal, false> {};

template <bool Causal, bool FastExp>
struct PdMixedPrefillCuteTypes<cutlass::bfloat16_t, 256, Causal, FastExp>
    : PdMixedPrefillCuteTypesBase<cutlass::bfloat16_t, 256, 64, 64, 64, 64, 8, Causal, false> {};

// -------------------------------------------------------------------------------------------------
// Parameterized GQA Decode type bundle (8-SG or 16-SG, FP8 or BF16, hdim128 or hdim256)
// -------------------------------------------------------------------------------------------------
template <class ElementQKV, int HeadDim, int BlkQ, int BlkK, int QKTileK, int PVTileN, int SgQ, int SgK>
struct PdMixedDecodeTypes {
  using ElementQ = ElementQKV;
  using ElementK = ElementQKV;
  using ElementV = ElementQKV;
  using ElementO = PdElementO;
  static constexpr int kHeadDim = HeadDim;
  static constexpr int kNumSGs  = SgQ * SgK;
  static constexpr int kSplits = 1;
  static constexpr bool kDecodeToPrefillOnly = false;
  static constexpr bool kPerTensorScale = std::is_same_v<ElementQKV, cutlass::float_e4m3_t>;

  using TensorQ  = decltype(pd_dummy_tensor(ElementQ{}, PdStrideQ{}));
  using TensorK  = decltype(pd_dummy_tensor(ElementK{}, PdStrideK{}));
  using TensorV  = decltype(pd_dummy_tensor(ElementV{}, PdStrideV{}));
  using ShapeQK  = Shape<Int<BlkQ>, Int<BlkK>, Int<QKTileK>>;
  using ShapePV  = Shape<Int<BlkQ>, Int<PVTileN>, Int<BlkK>>;
  using ShapeOut = Shape<Int<BlkQ>, Int<HeadDim>>;
  using SGLayout = Layout<Shape<Int<SgQ>, Int<SgK>, _1>>;
  static constexpr int kVTiles = HeadDim / PVTileN;
  static_assert(HeadDim % PVTileN == 0, "HeadDim must be divisible by PVTileN");
  using Config   = MHA_NAMESPACE::device::detail::XeFmhaFwdConfig<
      true, false, ShapeQK, ShapePV, ShapeOut, SGLayout, void, 1,
      ElementQ, ElementK, ElementV, float, /*kGqaFusion=*/true>;
  using ProblemShape = FMHAProblemShape<false>;
  using TiledMMAQK   = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperation>, Layout<ShapeQK>, SGLayout>::TiledMMA;
  using TiledMMAPV   = typename TiledMMAHelper<MMA_Atom<typename Config::MMAOperationPV>, Layout<ShapePV>, typename Config::SubgroupLayoutPV>::TiledMMA;
  using MainloopPolicy = MHA_NAMESPACE::XeDefault<1, false, false>;
  using Mainloop = MHA_NAMESPACE::collective::FMHAFwdMainloop<
      MainloopPolicy, /*Causal=*/true, /*BlockScale=*/false, /*F8kvF16mma=*/false,
      kPerTensorScale, /*PagedKV=*/true,
      TiledMMAQK, TiledMMAPV, kVTiles,
      TensorQ, TensorK, TensorV, PdTensorSc, PdTensorSc, PdTensorSc,
      void, void, void, /*BlhdGqa=*/false, /*FastExp=*/false>;
  using Epilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
      Mainloop, ShapeOut, PdTensorO, void, void, cute::XeStoreCachePolicy::kWT_WB_WB>;
  using Kernel = XeFMHAFwdKernel<
      ProblemShape, Mainloop, Epilogue, PdMixedStubScheduler<true, true>, false, false>;
};

// Concrete Decode type aliases
using PdMixedDecodeFp8D128Gqa8Types       = PdMixedDecodeTypes<cutlass::float_e4m3_t, 128,  8, 256, 128, 128, 1, 8>;
using PdMixedDecodeFp8D128Gqa16Types      = PdMixedDecodeTypes<cutlass::float_e4m3_t, 128, 16, 128, 128, 128, 2, 4>;
using PdMixedDecodeBf16D128Gqa8Types       = PdMixedDecodeTypes<cutlass::bfloat16_t,   128,  8, 128, 128,  64, 1, 8>;
using PdMixedDecodeBf16D128Gqa16Types      = PdMixedDecodeTypes<cutlass::bfloat16_t,   128, 16, 128,  64,  64, 2, 4>;
using PdMixedDecodeBf16D128Gqa8_16SGTypes  = PdMixedDecodeTypes<cutlass::bfloat16_t,   128,  8, 256, 128,  64, 1, 16>;
using PdMixedDecodeBf16D128Gqa16_16SGTypes = PdMixedDecodeTypes<cutlass::bfloat16_t,   128, 16, 128,  64,  64, 2, 8>;
using PdMixedDecodeBf16D256Gqa8_8SGTypes   = PdMixedDecodeTypes<cutlass::bfloat16_t,   256,  8, 128, 128,  64, 2, 4>;
using PdMixedDecodeBf16D256Gqa16_16SGTypes = PdMixedDecodeTypes<cutlass::bfloat16_t,   256, 16, 128, 128,  64, 4, 4>;

struct PdMixedDecodeBf16D256Gqa8_16SGTypes : PdMixedDecodeTypes<cutlass::bfloat16_t, 256, 8, 256, 128, 64, 2, 8> {
  static constexpr bool kDecodeToPrefillOnly = true;
};

struct PdMixedDecodeBf16D256SplitTypes : PdMixedDecodeBf16D256Gqa8_8SGTypes {
  static constexpr int kSplits = 4;
  static constexpr int kMaxSplits = 8;
  static constexpr int kRows = get<0>(ShapeQK{});
  static constexpr int kPartialFloatsPerSplit = kRows * (kHeadDim + 2);
  using TensorPartial = decltype(pd_dummy_tensor(float{}, PdStrideO{}));
  using SplitEpilogue = MHA_NAMESPACE::collective::FMHAFwdEpilogue<
      Mainloop, ShapeOut, TensorPartial, void, TensorPartial, cute::XeStoreCachePolicy::kWT_WB_WB>;
};

using PdLocalWgStatePtr = sycl::multi_ptr<
    PdMixedWgState, sycl::access::address_space::local_space, sycl::access::decorated::yes>;

// Shared WG-wide atomic claim helper using decorated SLM pointer (avoids generic addrspace).
CUTLASS_DEVICE int pd_claim_atomic(
    sycl::nd_item<3> const& item, int* counter, PdLocalWgStatePtr st) {
  auto wg = item.get_group();
  if (int(item.get_local_id(2)) == 0) {
    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> next(*counter);
    st->slot = next.fetch_add(1);
  }
  sycl::group_barrier(wg);
  int const idx = st->slot;
  sycl::group_barrier(wg);
  return idx;
}

CUTLASS_DEVICE int pd_claim_tail(
    sycl::nd_item<3> const& item, int* counter, PdLocalWgStatePtr st, int reserved, int total) {
  return total <= reserved ? total : reserved + pd_claim_atomic(item, counter, st);
}

// Initializes WG role/partition state in SLM tail.
CUTLASS_DEVICE void pd_init_wg_state(
    sycl::nd_item<3> const& item,
    PdLocalWgStatePtr st,
    int role_mod,
    int role_decode_count,
    bool allow_steal,
    bool allow_p_steal_d) {
  if (int(item.get_local_id(2)) == 0) {
    int const wg_id = int(item.get_group(2));
    int const total_wgs = int(item.get_group_range(2));
    int const block = wg_id / role_mod;
    int const rem = wg_id - block * role_mod;
    int const start_decode = (rem < role_decode_count) ? 1 : 0;
    int const d_wgs = (total_wgs / role_mod) * role_decode_count + cute::min(total_wgs % role_mod, role_decode_count);
    int const p_wgs = total_wgs - d_wgs;
    st->num_phases = (!allow_steal) ? 1 : ((start_decode != 0 || allow_p_steal_d) ? 2 : 1);
    st->start_decode = start_decode;
    st->d_start = block * role_decode_count + rem;
    st->d_stride = d_wgs;
    st->p_start = block * (role_mod - role_decode_count) + (rem - role_decode_count);
    st->p_stride = p_wgs;
  }
  sycl::group_barrier(item.get_group());
}

// Shared two-phase persistent driver (Phase 0 = primary role, Phase 1 = steal opposite queue).
template <bool StaticSchedule = false, bool DecodeToPrefillOnly = false, class ParamsT, class RunDecodeFn, class RunPrefillFn>
inline __attribute__((always_inline)) void pd_run_persistent_phases(
    sycl::nd_item<3> const& item,
    ParamsT const* params_ptr,
    PdLocalWgStatePtr st,
    RunDecodeFn&& run_decode_fn,
    RunPrefillFn&& run_prefill_fn) {
  pd_init_wg_state(
      item, st, params_ptr->role_mod, params_ptr->role_decode_count,
      !StaticSchedule && params_ptr->allow_steal, !StaticSchedule && params_ptr->allow_p_steal_d);

  if constexpr (StaticSchedule) {
    if (st->start_decode) {
      run_decode_fn();
    } else {
      run_prefill_fn(true);
    }
    return;
  }

  if constexpr (DecodeToPrefillOnly) {
    if (st->start_decode) {
      run_decode_fn();
      sycl::group_barrier(item.get_group());
    }
    run_prefill_fn(false);
    return;
  }

  CUTLASS_PRAGMA_NO_UNROLL
  for (int phase = 0; phase < st->num_phases; ++phase) {
    if (phase != 0) {
      sycl::group_barrier(item.get_group());
    }
    if (st->start_decode != phase) {
      run_decode_fn();
    } else {
      run_prefill_fn(!params_ptr->allow_steal);
    }
  }
}

template <class DTypes, class Output>
CUTLASS_DEVICE void pd_finish_split_decode(
    sycl::nd_item<3> const& item, PdLocalWgStatePtr st, char* smem,
    float* partials, int& arrivals, int part, int splits, Output const& output,
    typename DTypes::Mainloop::FragA& accum, typename DTypes::Mainloop::FragARow& maxima,
    typename DTypes::Mainloop::FragSPartialRow& sums) {
  using SplitEpilogue = typename DTypes::SplitEpilogue;
  static_assert(sizeof(typename SplitEpilogue::SharedStorage) <= sizeof(typename DTypes::Kernel::SharedStorage));
  constexpr int rows = DTypes::kRows;
  constexpr int cols = DTypes::kHeadDim;
  static_assert(rows == DTypes::kNumSGs);
  auto tile = make_tensor(make_gmem_ptr(partials + part * rows * cols),
                          make_layout(make_shape(int(rows), int(cols)), make_stride(int64_t(cols), _1{})));
  auto stats_layout = make_layout(make_shape(int(rows), int(splits)), make_stride(int64_t(splits), _1{}));
  auto exp_sums = make_tensor(make_gmem_ptr(partials + splits * rows * cols), stats_layout);
  auto max_logits = make_tensor(exp_sums.data() + rows * splits, stats_layout);
  typename SplitEpilogue::Params epilogue_params{};
  SplitEpilogue epilogue(epilogue_params, *reinterpret_cast<typename SplitEpilogue::SharedStorage*>(smem));
  epilogue(tile, accum, maxima, sums, make_coord(0, 0), int(item.get_local_id(2)),
           exp_sums, max_logits, part, rows);

  sycl::group_barrier(item.get_group(), sycl::memory_scope::device);
  if (item.get_local_id(2) == 0) {
    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> done(arrivals);
    bool const last = done.fetch_add(1) == splits - 1;
    if (last) done.store(0, sycl::memory_order::relaxed);
    st->slot = last;
  }
  sycl::group_barrier(item.get_group(), sycl::memory_scope::device);
  if (!st->slot) {
    return;
  }

  auto sg = item.get_sub_group();
  int const row = int(sg.get_group_linear_id());
  int const lane = int(sg.get_local_linear_id());
  // Overlap the first 4-split subgroup block-read batch with softmax weight reduction.
  constexpr int kVecCols = cols / intel::sg_size;
  constexpr int kStep = 4;
  constexpr int kBlock = 8;
  static_assert(kVecCols % kBlock == 0 && DTypes::kMaxSplits <= intel::sg_size);
  using PartialBlock = intel::vector_t<uint32_t, kBlock>;
  PartialBlock data[kStep][kVecCols / kBlock];
  auto load_step = [&](int first) {
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < kStep; ++index) {
      int const split = first + index;
      if (split >= splits) break;
      float const* src = partials + (split * rows + row) * cols;
      CUTLASS_PRAGMA_UNROLL
      for (int block = 0; block < kVecCols / kBlock; ++block) {
        auto const* ptr = src + block * kBlock * intel::sg_size;
#ifdef __SYCL_DEVICE_ONLY__
        data[index][block] = __spirv_SubgroupBlockReadINTEL<PartialBlock>(
            (uint32_t const __attribute__((opencl_global)) *)ptr);
#else
        for (int elem = 0; elem < kBlock; ++elem) {
          data[index][block][elem] = sycl::bit_cast<uint32_t>(ptr[lane + elem * intel::sg_size]);
        }
#endif
      }
    }
  };
  load_step(0);

  float const neg_inf = -std::numeric_limits<float>::infinity();
  float const split_max = (lane < splits) ? max_logits(row, lane) : neg_inf;
  float const split_sum = (lane < splits) ? exp_sums(row, lane) : 0.0f;
  float const max_logit = sycl::reduce_over_group(sg, split_max, sycl::maximum<float>{});
  float const mass = split_sum > 0.0f ? split_sum * sycl::native::exp2(split_max - max_logit) : 0.0f;
  float const total = sycl::reduce_over_group(sg, mass, sycl::plus<float>{});
  float const lane_weight = (total == 0.0f) ? 0.0f : mass * (1.0f / total);

  float acc[kVecCols] = {};
  for (int first = 0; first < splits; first += kStep) {
    CUTLASS_PRAGMA_UNROLL
    for (int index = 0; index < kStep; ++index) {
      if (first + index >= splits) break;
      float const weight = sycl::select_from_group(sg, lane_weight, uint32_t(first + index));
      CUTLASS_PRAGMA_UNROLL
      for (int col = 0; col < kVecCols; ++col) {
        acc[col] += sycl::bit_cast<float>(data[index][col / kBlock][col % kBlock]) * weight;
      }
    }
    if (first + kStep < splits) load_step(first + kStep);
  }
  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < kVecCols; ++c) {
    output(row, c * intel::sg_size + lane) = PdElementO(acc[c]);
  }
}

// Shared GQA Decode worker body called by both Mono and CuTe unified PD-mixed kernels.
template <class DTypes, class ParamsT>
CUTLASS_DEVICE void pd_run_decode_queue_impl(
    sycl::nd_item<3> const& item,
    ParamsT const* params_ptr,
    char* smem,
    PdLocalWgStatePtr st,
    int split_wg_idx = 0) {
  using ElemQ     = typename DTypes::ElementQ;
  using ElemK     = typename DTypes::ElementK;
  using ElemV     = typename DTypes::ElementV;
  using DMainloop = typename DTypes::Mainloop;
  using DEpilogue = typename DTypes::Epilogue;

  auto const& d_k = params_ptr->d_k;
  auto const& d_m = params_ptr->d_m;
  auto const& d_e = params_ptr->d_e;
  auto const& d_s = params_ptr->d_s;
  bool const static_mode = !DTypes::kDecodeToPrefillOnly && !params_ptr->allow_steal;

  auto const& s = d_k.shape;
  int const thr_id = int(item.get_local_id(2));
  int const g = int(s.num_heads_q) / int(s.num_heads_kv);
  int const q_len = int(s.seq_len_qo);
  int const total_rows = g * q_len;
  int const fusion_seq_len = int(s.seq_len_kv_cache) + int(s.seq_len_kv);
  int const fusion_full_tile_offset = int(s.seq_len_kv) - cute::min(q_len, int(s.seq_len_kv));
  int const kv_rows = paged_kv_rows(fusion_seq_len, d_m.page_size);
  int const kv_surf_rows = paged_kv_surface_rows(d_m, kv_rows);
  constexpr int blk_k = get<1>(typename DTypes::ShapeQK{});
  int const k_blocks = cute::ceil_div(fusion_seq_len, blk_k);

  float const scale_k = fmha_load_descale(d_k.descale_k);
  float const scale_v = fmha_load_descale(d_k.descale_v);
  float const scale_q = fmha_load_descale(d_k.descale_q);

  auto Q = make_tensor(make_gmem_ptr(const_cast<ElemQ*>(d_k.Q)),
                       make_layout(make_shape(s.seq_len_qo, s.head_size_qk, s.num_heads_q, s.batch), d_k.dQ));
  auto K = make_tensor(make_gmem_ptr(const_cast<ElemK*>(d_k.K)),
                       make_layout(make_shape(kv_surf_rows, s.head_size_qk, s.num_heads_kv, s.batch), d_k.dK));
  auto V = make_tensor(make_gmem_ptr(const_cast<ElemV*>(d_k.V)),
                       make_layout(make_shape(s.head_size_vo, kv_surf_rows, s.num_heads_kv, s.batch), d_k.dV));
  auto O = make_tensor(make_gmem_ptr(d_k.O),
                       make_layout(make_shape(s.seq_len_qo, s.head_size_vo, s.num_heads_q, s.batch), d_k.dO));
  auto dummy_sc = make_tensor(make_gmem_ptr(const_cast<float*>(d_k.scaleQ)),
                              make_layout(make_shape(1, 1, 1, 1), PdStrideS{}));

  DMainloop mainloop(d_m, *reinterpret_cast<typename DMainloop::SharedStorage*>(smem));
  DEpilogue epilogue(d_e, *reinterpret_cast<typename DEpilogue::SharedStorage*>(smem));

  int64_t const q_row_stride = (q_len == 1) ? stride<2>(Q.layout()) : stride<0>(Q.layout());
  int64_t const o_row_stride = (q_len == 1) ? stride<2>(O.layout()) : stride<0>(O.layout());

  constexpr bool kIsSplit = (DTypes::kSplits > 1);
  int splits = 1;
  int bh_idx;
  if constexpr (kIsSplit) {
    splits = params_ptr->d_splits;
    bh_idx = split_wg_idx / splits;
  } else if (DTypes::kDecodeToPrefillOnly || static_mode) {
    bh_idx = st->d_start;
  } else {
    bh_idx = pd_claim_atomic(item, d_s.counter, st);
  }
  CUTLASS_PRAGMA_NO_UNROLL
  while (bh_idx < d_s.total_bh) {
    int const idx_b = bh_idx / d_s.num_heads_kv;
    int const head_kv = bh_idx - idx_b * d_s.num_heads_kv;

    int64_t const q_offset = int64_t(idx_b) * int64_t(stride<3>(Q.layout()))
                           + int64_t(head_kv) * g * stride<2>(Q.layout());
    int64_t const o_offset = int64_t(idx_b) * int64_t(stride<3>(O.layout()))
                           + int64_t(head_kv) * g * stride<2>(O.layout());
    auto q_view = make_tensor(
        Q.data() + q_offset,
        make_layout(make_shape(total_rows, int(s.head_size_qk)),
                    make_stride(q_row_stride, _1{})));
    auto o_view = make_tensor(
        O.data() + o_offset,
        make_layout(make_shape(total_rows, int(s.head_size_vo)),
                    make_stride(o_row_stride, _1{})));

    typename DMainloop::FragA tArA;
    typename DMainloop::FragARow tA_max;
    typename DMainloop::FragSPartialRow tA_sum;
    auto blk_qv = make_coord(0, 0);
    int const part = kIsSplit ? (split_wg_idx - bh_idx * splits) : 0;
    int const start_blk = part * k_blocks / splits;
    int const end_blk = (part + 1) * k_blocks / splits;

    // Overlap V block loads with softmax/rescale on non-split 8-SG BF16 GQA8 decode tiles.
    constexpr bool kPreloadDecodeV = cute::is_any_of_v<
        DTypes, PdMixedDecodeBf16D128Gqa8Types, PdMixedDecodeBf16D256Gqa8_8SGTypes>;
    mainloop.template operator()<
        /*DisableKVPrefetch=*/true, /*DisableVPrefetch=*/false, /*MaskInvalidV=*/true,
        /*SubgroupBarrier=*/false, /*InactiveEarlyExit=*/false, /*ShiftQRows=*/false,
        decltype(blk_qv), DMainloop::kIsDecodeTile, kPreloadDecodeV>(
        q_view,
        slice_2d_wide(K, head_kv, idx_b),
        slice_2d_wide(V, head_kv, idx_b),
        tArA, tA_max, tA_sum,
        blk_qv, start_blk, end_blk, k_blocks, end_blk,
        thr_id, fusion_seq_len, int(s.seq_len_kv_cache), idx_b,
        fusion_full_tile_offset, 0, 0, 1, q_len,
        scale_k, scale_v, scale_q,
        dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0));

    sycl::group_barrier(item.get_group());
    if constexpr (kIsSplit) {
      pd_finish_split_decode<DTypes>(item, st, smem,
          params_ptr->partials + size_t(bh_idx) * size_t(splits) * DTypes::kPartialFloatsPerSplit,
          d_s.counter[bh_idx], part, splits, o_view, tArA, tA_max, tA_sum);
      return;
    }
    epilogue(o_view, tArA, tA_max, tA_sum, blk_qv, thr_id, head_kv * g, idx_b, scale_v);
    sycl::group_barrier(item.get_group());

    if constexpr (DTypes::kDecodeToPrefillOnly) {
      bh_idx = pd_claim_tail(item, d_s.counter, st, st->d_stride, d_s.total_bh);
    } else {
      bh_idx = static_mode ? (bh_idx + st->d_stride) : pd_claim_atomic(item, d_s.counter, st);
    }
  }
}

// Out-of-line Decode wrapper used by XeFmhaFwdPdMixedMonoKernel so the 485..501-GRF monolithic
// vISA prefill callee keeps 0 B spill inside its hot loop.
template <class DTypes, class ParamsT>
[[gnu::noinline]] inline void pd_run_decode_queue_noinline(
    sycl::nd_item<3> const& item,
    ParamsT const* params_ptr,
    char* smem,
    PdLocalWgStatePtr st) {
  pd_run_decode_queue_impl<DTypes>(item, params_ptr, smem, st);
}

} // namespace detail

// =========================================================================
// Unified PD-Mixed Kernel — Monolithic vISA Prefill + GQA Decode
//   Always compiles the PagedKV=true Mono variant (handles both paged and
//   contiguous KV via PT.has_table in one binary to halve AOT compile time).
//   Supports:
//     - Xe35MonoFp8Tag      ( 8-SG, hdim128 FP8  Mono +  8-SG FP8  Decode)
//     - Xe35MonoBf16Tag     (16-SG, hdim128 BF16 Mono + 16-SG BF16 Decode)
//     - Xe35MonoBf16D256Tag (hdim256 BF16 2-SG D-Split Mono + 16-SG Decode or 8-SG split-KV Decode)
// =========================================================================
template <class MonoTag, class DTypes, bool FastExp>
struct XeFmhaFwdPdMixedMonoKernel {
  using MonoTraits = MHA_NAMESPACE::device::detail::Xe35MonoTraits<MonoTag>;
  using MonoParams = typename MonoTraits::Params;
  using DMainloop  = typename DTypes::Mainloop;
  using DEpilogue  = typename DTypes::Epilogue;

  static constexpr bool kMonoPrefill = true;
  static constexpr bool kSplitKV = DTypes::kSplits > 1;
  static constexpr int kNumSGs = DTypes::kNumSGs;
  static constexpr int kBlkQ   = kNumSGs * MonoTraits::kQPerSg;
  static constexpr size_t kMonoSlmBytes = size_t(kNumSGs) * MonoTraits::kSlmBytesPerSg;
  static constexpr size_t kSmemBaseBytes = detail::pd_align_up_64(
      kMonoSlmBytes > sizeof(typename DTypes::Kernel::SharedStorage)
          ? kMonoSlmBytes
          : sizeof(typename DTypes::Kernel::SharedStorage));
  static constexpr size_t kSmemBytes = kSmemBaseBytes + 64;

  struct Params {
    MonoParams p_mono;
    detail::PdMixedPrefillSchedParams p_s;
    typename DTypes::Kernel::KernelParams d_k;
    typename DMainloop::Params d_m;
    typename DEpilogue::Params d_e;
    detail::PdMixedDecodeSchedParams d_s;
    int* counters;
    int role_mod;
    int role_decode_count;
    bool allow_steal;
    bool allow_p_steal_d;
    float* partials = nullptr;
    int d_splits = 1;
    int p_q_blocks = 0;
    int p_split_q_blocks = 0;
    int p_unsplit_q_tiles = 0;
  };

  Params const* params_ptr;
  sycl::local_accessor<uint8_t, 1> slm;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  // Inline tile runner used by Xe35MonoBf16D256Tag (IGC rejects noinline callees with barriers
  // inside a kernel that calls named_barrier_init).
  static inline __attribute__((always_inline)) void run_one_mono_tile_impl(
      Params const* params_ptr,
      sycl::nd_item<3> const& item,
      int tile_idx,
      uint32_t slm_base_offset) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    int const total_bh = params_ptr->p_s.total_bh;
    int const num_heads_q = params_ptr->p_s.num_heads_q;
    int const q_local = tile_idx / total_bh;
    int const bh_idx  = tile_idx - q_local * total_bh;
    int const idx_b   = bh_idx / num_heads_q;
    int const head_q  = bh_idx - idx_b * num_heads_q;
    int const q_tile  = (params_ptr->p_mono.is_causal != 0)
                            ? (params_ptr->p_s.q_tiles - 1 - q_local)
                            : q_local;

    auto sg = item.get_sub_group();
    int const lane = int(sg.get_local_id()[0]);
    int const sg_id = int(sg.get_group_id()[0]);
    constexpr int kQRowsPerSlot = 32;
    static_assert(kQRowsPerSlot % MonoTraits::kQPerSg == 0);
    constexpr int kSgsPerSlot = kQRowsPerSlot / MonoTraits::kQPerSg;
    int q_slot = sg_id / kSgsPerSlot;
    int mono_head = head_q;
    if constexpr (cute::is_any_of_v<DTypes, detail::PdMixedDecodeBf16D128Gqa8_16SGTypes,
                                    detail::PdMixedDecodeBf16D256Gqa8_16SGTypes>) {
      // For causal 16-SG BF16 GQA8 prefill, transpose (head-in-KV-group, q_slot) so SGs in a WG
      // span all 8 Q heads of the same KV head at matched causal depth (max K-tile spread drops
      // from 15->1 on d=128 and 7->0 on d=256) while preserving KV sharing and tail-first order.
      constexpr int kHeadsPerKv = 8;
      constexpr int kHeadMask = kHeadsPerKv - 1;
      constexpr int kSlotsPerHead = kBlkQ / (kHeadsPerKv * kQRowsPerSlot);
      static_assert((kHeadsPerKv & kHeadMask) == 0 && kBlkQ % (kHeadsPerKv * kQRowsPerSlot) == 0);
      if (params_ptr->p_s.gqa_group_size == kHeadsPerKv && params_ptr->p_mono.is_causal) {
        int const tail_first = kHeadMask - (head_q & kHeadMask);
        mono_head = (head_q & ~kHeadMask) + (q_slot & kHeadMask);
        q_slot = tail_first * kSlotsPerHead + (kSlotsPerHead == 1 ? 0 : q_slot / kHeadsPerKv);
      }
    }

    if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoFp8Tag>) {
      auto const w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs, 64, 32>(
          params_ptr->p_mono, lane, sg_id, idx_b, head_q, q_tile);
      if (w.valid) {
        MHA_NAMESPACE::device::detail::xe35_fp8_mono_run_tile<kNumSGs, true, FastExp, true>(
            params_ptr->p_mono, w, slm_base_offset);
      }
    } else if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16Tag>) {
      (void)slm_base_offset;
      auto w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs, 32, 32>(
          params_ptr->p_mono, lane, q_slot, idx_b, mono_head, q_tile);
      if (w.valid) {
        // Restore physical sg_id for cooperative KV prefetch slicing.
        w.sg_id = sg_id;
        MHA_NAMESPACE::device::detail::xe35_bf16_mono_run_tile<kNumSGs, true>(
            params_ptr->p_mono, w);
      }
    } else if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16D256Tag>) {
      if constexpr (kSplitKV) {
        int const pair_id = sg_id >> 1;
        int const split_total = params_ptr->p_split_q_blocks * total_bh;
        bool const split_prefill = (tile_idx < split_total);
        int const local_idx = split_prefill ? tile_idx : (tile_idx - split_total);
        int const q_loc = local_idx / total_bh;
        int const bh_loc = local_idx - q_loc * total_bh;
        int const b_loc = bh_loc / num_heads_q;
        int const hq_loc = bh_loc - b_loc * num_heads_q;
        MHA_NAMESPACE::device::detail::Xe35MonoSubgroupWork w;
        int k_start = 0;
        int k_split = 1;
        if (split_prefill) {
          // 2-way Intra-WG Split-K: 64 Q-rows/WG (Group 0 = pairs 0,1; Group 1 = pairs 2,3).
          int const q_tile64 = (params_ptr->p_q_blocks - 1) - q_loc;
          int const grp = pair_id >> 1;
          int const sp  = pair_id & 1;
          w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<2, 32, 32>(
              params_ptr->p_mono, lane, grp, b_loc, hq_loc, q_tile64);
          int const total_k = w.n_tiles;
          k_start = (sp * total_k) / 2;
          int const k_end = ((sp + 1) * total_k) / 2;
          w.unmasked_tiles = (w.unmasked_tiles < k_end) ? w.unmasked_tiles : k_end;
          w.n_tiles = k_end;
          k_split = 2;
        } else {
          int const qt = (params_ptr->p_unsplit_q_tiles - 1) - q_loc;
          w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs / 2, 32, 32>(
              params_ptr->p_mono, lane, pair_id, b_loc, hq_loc, qt);
        }
        if (w.valid) {
          w.sg_id = sg_id;
          MHA_NAMESPACE::device::detail::xe35_bf16_d256_mono_run_tile_splitk(
              params_ptr->p_mono, w, slm_base_offset, k_start, k_split);
        }
      } else {
        auto w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs / 2, 32, 32>(
            params_ptr->p_mono, lane, q_slot, idx_b, mono_head, q_tile);
        if (w.valid) {
          w.sg_id = sg_id;
          // Use compact wordx32/98-GRF layout (AlignBank=false) in the always_inline PD-mixed
          // caller so outer-loop register pressure does not spill into the inner prefill loop.
          MHA_NAMESPACE::device::detail::xe35_bf16_d256_mono_run_tile<kNumSGs, true, false>(
              params_ptr->p_mono, w, slm_base_offset);
        }
      }
    } else {
      static_assert(detail::kPdMixedDependentFalse<MonoTag>,
                    "Unsupported MonoTag for XeFmhaFwdPdMixedMonoKernel");
    }
#else
    (void)params_ptr; (void)item; (void)tile_idx; (void)slm_base_offset;
#endif
  }

  // Out-of-line static single-tile monolithic vISA helper (FP8/BF16 d128): isolates the
  // 485-GRF vISA register allocation (0 B spill in Mono) and keeps kernel args to (params_ptr, slm).
  [[gnu::noinline]] static void run_one_mono_tile(
      Params const* params_ptr,
      sycl::nd_item<3> const& item,
      int tile_idx,
      uint32_t slm_base_offset) {
    run_one_mono_tile_impl(params_ptr, item, tile_idx, slm_base_offset);
  }

  CUTLASS_DEVICE void run_prefill_mono(
      sycl::nd_item<3> const& item,
      uint32_t slm_base_offset,
      detail::PdLocalWgStatePtr st,
      bool static_mode) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    // Keep the static tile cursor in SLM (st->slot) rather than a live GRF so the
    // 485..501-GRF monolithic vISA inner loop never spills around the outer loop state.
    if (static_mode) {
      if (int(item.get_local_id(2)) == 0) {
        st->slot = st->p_start;
      }
      sycl::group_barrier(item.get_group());
    }

    bool first_prefill = DTypes::kDecodeToPrefillOnly && !st->start_decode;
    CUTLASS_PRAGMA_NO_UNROLL
    for (;;) {
      int tile_idx;
      if (static_mode) {
        tile_idx = st->slot;
        sycl::group_barrier(item.get_group());
        if (tile_idx >= params_ptr->p_s.total_tiles) {
          break;
        }
        if (int(item.get_local_id(2)) == 0) {
          st->slot = tile_idx + st->p_stride;
        }
        sycl::group_barrier(item.get_group());
      } else {
        auto const& prefill = params_ptr->p_s;
        if constexpr (DTypes::kDecodeToPrefillOnly) {
          tile_idx = first_prefill ? st->p_start
                                   : detail::pd_claim_tail(item, prefill.counter, st, st->p_stride, prefill.total_tiles);
          first_prefill = false;
        } else {
          tile_idx = detail::pd_claim_atomic(item, prefill.counter, st);
        }
        if (tile_idx >= params_ptr->p_s.total_tiles) {
          break;
        }
      }

      if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16D256Tag>) {
        run_one_mono_tile_impl(params_ptr, item, tile_idx, slm_base_offset);
        // Ensure all 2-SG pairs finish using their SLM slice before the WG transitions to Decode
        // or starts the next tile's SLM exchange.
        sycl::group_barrier(item.get_group());
      } else {
        run_one_mono_tile(params_ptr, item, tile_idx, slm_base_offset);
      }
    }
#else
    (void)item; (void)slm_base_offset; (void)st; (void)static_mode;
#endif
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16D256Tag>) {
      cute::named_barrier_init<kNumSGs / 2>();
    }
    auto slm_local = slm.get_multi_ptr<sycl::access::decorated::yes>();
    uint32_t const slm_base_offset = uint32_t(reinterpret_cast<uintptr_t>(slm_local.get()));
    char* smem = reinterpret_cast<char*>(
        slm.get_multi_ptr<sycl::access::decorated::no>().get());
    auto st = detail::PdLocalWgStatePtr(
        reinterpret_cast<detail::PdLocalWgStatePtr::pointer>(slm_local.get() + kSmemBaseBytes));

    if constexpr (kSplitKV) {
      int const wg = int(item.get_group(2));
      int const d_wgs = params_ptr->d_s.total_bh * params_ptr->d_splits;
      if (wg < d_wgs) {
        detail::pd_run_decode_queue_impl<DTypes>(item, params_ptr, smem, st, wg);
      } else {
        run_one_mono_tile_impl(params_ptr, item, wg - d_wgs, slm_base_offset);
      }
      return;
    }

    detail::pd_run_persistent_phases<false, DTypes::kDecodeToPrefillOnly>(
        item, params_ptr, st,
        [&]() __attribute__((always_inline)) {
          if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16D256Tag>) {
            detail::pd_run_decode_queue_impl<DTypes>(item, params_ptr, smem, st);
          } else {
            detail::pd_run_decode_queue_noinline<DTypes>(item, params_ptr, smem, st);
          }
        },
        [&](bool static_mode) __attribute__((always_inline)) {
          run_prefill_mono(item, slm_base_offset, st, static_mode);
        });
#else
    (void)item;
#endif
  }
};

// =========================================================================
// Unified 8-SG/WG PD-Mixed Kernel — CuTe Prefill + GQA Decode
//   Supports FP8 hdim128 (Q128xK64), BF16 hdim128 (Q128xK64), and BF16 hdim256 (Q64xK64).
// =========================================================================
template <class DTypes, bool CausalPrefill, bool FastExp>
struct XeFmhaFwdPdMixedCuteKernel {
  using ElementQ  = typename DTypes::ElementQ;
  using ElementK  = typename DTypes::ElementK;
  using ElementV  = typename DTypes::ElementV;
  using PTypes    = detail::PdMixedPrefillCuteTypes<ElementQ, DTypes::kHeadDim, CausalPrefill, FastExp>;
  using PMainloop = typename PTypes::Mainloop;
  using PEpilogue = typename PTypes::Epilogue;
  using DMainloop = typename DTypes::Mainloop;
  using DEpilogue = typename DTypes::Epilogue;

  static constexpr bool kMonoPrefill = false;
  static constexpr bool kSplitKV = false;
  static constexpr int kNumSGs = DTypes::kNumSGs;
  static_assert(PTypes::kNumSGs == DTypes::kNumSGs,
                "CuTe Prefill and Decode must use the same subgroup count per WG");
  static constexpr int kBlkQ = cute::get<0>(typename PTypes::ShapeQK{});
  static constexpr int kBlkK = cute::get<1>(typename PTypes::ShapeQK{});

  static constexpr size_t kSmemBaseBytes = detail::pd_align_up_64(
      sizeof(typename PTypes::Kernel::SharedStorage) > sizeof(typename DTypes::Kernel::SharedStorage)
          ? sizeof(typename PTypes::Kernel::SharedStorage)
          : sizeof(typename DTypes::Kernel::SharedStorage));
  static constexpr size_t kSmemBytes = kSmemBaseBytes + 64;

  struct Params {
    typename PTypes::Kernel::KernelParams p_k;
    typename PMainloop::Params p_m;
    typename PEpilogue::Params p_e;
    detail::PdMixedPrefillSchedParams p_s;
    typename DTypes::Kernel::KernelParams d_k;
    typename DMainloop::Params d_m;
    typename DEpilogue::Params d_e;
    detail::PdMixedDecodeSchedParams d_s;
    int* counters;
    int role_mod;
    int role_decode_count;
    bool allow_steal;
    bool allow_p_steal_d;
  };

  Params const* params_ptr;
  sycl::local_accessor<uint8_t, 1> slm;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  CUTLASS_DEVICE void run_prefill_cute(
      sycl::nd_item<3> const& item,
      char* smem,
      detail::PdLocalWgStatePtr st,
      bool static_mode) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    auto const& p = params_ptr->p_k;
    auto const& s = p.shape;
    int const thr_id = int(item.get_local_id(2));
    constexpr int blk_rows = kBlkQ;
    constexpr int q_sg_tile = blk_rows / kNumSGs;

    float const scale_k = fmha_load_descale(p.descale_k);
    float const scale_v = fmha_load_descale(p.descale_v);
    float const scale_q = fmha_load_descale(p.descale_q);

    auto cS = make_identity_tensor(take<0, 2>(typename PTypes::TiledMMAQK{}.tile_mnk()));
    auto tScS = typename PTypes::TiledMMAQK{}.get_slice(thr_id).partition_C(cS);
    int const q_offset_sg = sycl::group_broadcast(
        item.get_sub_group(), int(cute::get<0>(tScS(0))), 0);

    int const kv_rows = paged_kv_rows(int(s.seq_len_kv_cache) + int(s.seq_len_kv), params_ptr->p_m.page_size);
    int const kv_surf_rows = paged_kv_surface_rows(params_ptr->p_m, kv_rows);
    auto Q = make_tensor(make_gmem_ptr(const_cast<ElementQ*>(p.Q)),
                         make_layout(make_shape(s.seq_len_qo, s.head_size_qk, s.num_heads_q, s.batch), p.dQ));
    auto K = make_tensor(make_gmem_ptr(const_cast<ElementK*>(p.K)),
                         make_layout(make_shape(kv_surf_rows, s.head_size_qk, s.num_heads_kv, s.batch), p.dK));
    auto V = make_tensor(make_gmem_ptr(const_cast<ElementV*>(p.V)),
                         make_layout(make_shape(s.head_size_vo, kv_surf_rows, s.num_heads_kv, s.batch), p.dV));
    auto O = make_tensor(make_gmem_ptr(p.O),
                         make_layout(make_shape(s.seq_len_qo, s.head_size_vo, s.num_heads_q, s.batch), p.dO));
    auto dummy_sc = make_tensor(make_gmem_ptr(const_cast<float*>(p.scaleQ)),
                                make_layout(make_shape(1, 1, 1, 1), detail::PdStrideS{}));

    PMainloop mainloop(params_ptr->p_m, *reinterpret_cast<typename PMainloop::SharedStorage*>(smem));
    PEpilogue epilogue(params_ptr->p_e, *reinterpret_cast<typename PEpilogue::SharedStorage*>(smem));

    int tile_idx = static_mode ? st->p_start : detail::pd_claim_atomic(item, params_ptr->p_s.counter, st);
    CUTLASS_PRAGMA_NO_UNROLL
    while (tile_idx < params_ptr->p_s.total_tiles) {
      int const q_local = tile_idx / params_ptr->p_s.total_bh;
      int const bh_idx  = tile_idx - q_local * params_ptr->p_s.total_bh;
      int const idx_b   = bh_idx / params_ptr->p_s.num_heads_q;
      int const head_q  = bh_idx - idx_b * params_ptr->p_s.num_heads_q;
      int const head_kv = head_q / params_ptr->p_s.gqa_group_size;
      int const q_tile  = CausalPrefill ? (params_ptr->p_s.q_tiles - 1 - q_local) : q_local;
      int const q_tile_start = q_tile * blk_rows;

      if (q_tile_start < int(s.seq_len_qo)) {
        // Validation enforces seq_len_qo <= seq_len_kv for causal prefill (discard == 0).
        int full_off = 0;
        int seq_len_new = int(s.seq_len_kv);
        int seq_len_new_wg = int(s.seq_len_kv);

        if constexpr (CausalPrefill) {
          full_off = int(s.seq_len_kv) - int(s.seq_len_qo);
          int const seq_coord = cute::min(int(s.seq_len_qo), q_tile_start + q_offset_sg);
          seq_len_new = cute::min(int(s.seq_len_kv), full_off + seq_coord + q_sg_tile);
          int const q_tile_rows = cute::min(blk_rows, int(s.seq_len_qo) - q_tile_start);
          int const seq_coord_wg = cute::min(int(s.seq_len_qo), q_tile_start + q_tile_rows - q_sg_tile);
          seq_len_new_wg = cute::min(int(s.seq_len_kv), full_off + seq_coord_wg + q_sg_tile);
        }

        int const seq_len = seq_len_new + int(s.seq_len_kv_cache);
        int const k_blocks = cute::ceil_div(seq_len, kBlkK);
        int const k_blocks_pf = cute::ceil_div(seq_len_new_wg + int(s.seq_len_kv_cache), kBlkK);

        typename PMainloop::FragA tArA;
        typename PMainloop::FragARow tA_max;
        typename PMainloop::FragSPartialRow tA_sum;
        auto blk_qv = make_coord(q_tile, 0);

        mainloop.template operator()<false, false, true, CausalPrefill, false, false, decltype(blk_qv), true>(
            slice_2d_wide(Q, head_q, idx_b),
            slice_2d_wide(K, head_kv, idx_b),
            slice_2d_wide(V, head_kv, idx_b),
            tArA, tA_max, tA_sum,
            blk_qv, 0, k_blocks, k_blocks, k_blocks_pf,
            thr_id, seq_len, int(s.seq_len_kv_cache), idx_b,
            full_off, /*discard=*/0, 0, 1, 0,
            scale_k, scale_v, scale_q,
            dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0));

        epilogue.template operator()<false>(
            slice_2d_wide(O, head_q, idx_b), tArA, tA_max, tA_sum,
            blk_qv, thr_id, head_q, idx_b, scale_v);
      }

      tile_idx = static_mode ? (tile_idx + st->p_stride) : detail::pd_claim_atomic(item, params_ptr->p_s.counter, st);
    }
#else
    (void)item; (void)smem; (void)st; (void)static_mode;
#endif
  }

  template <bool StaticSchedule>
  CUTLASS_DEVICE void run_cute(sycl::nd_item<3> const& item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    auto slm_local = slm.get_multi_ptr<sycl::access::decorated::yes>();
    char* smem = reinterpret_cast<char*>(
        slm.get_multi_ptr<sycl::access::decorated::no>().get());
    auto st = detail::PdLocalWgStatePtr(
        reinterpret_cast<detail::PdLocalWgStatePtr::pointer>(slm_local.get() + kSmemBaseBytes));

    detail::pd_run_persistent_phases<StaticSchedule>(
        item, params_ptr, st,
        [&]() __attribute__((always_inline)) {
          detail::pd_run_decode_queue_impl<DTypes>(item, params_ptr, smem, st);
        },
        [&](bool static_mode) __attribute__((always_inline)) {
          run_prefill_cute(item, smem, st, static_mode);
        });
#else
    (void)item;
#endif
  }

  void operator()(sycl::nd_item<3> item) const {
    run_cute<false>(item);
  }
};

} // namespace MHA_NAMESPACE::kernel

#endif // INTEL_TARGET_XE35
