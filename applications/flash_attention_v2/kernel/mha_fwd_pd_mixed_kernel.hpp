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

    Persistent variants use static role partitioning or self-resetting work-stealing counters.
    Static split-KV assigns one WG per tile or partition. The last WG for a decode head merges
    the partitions and resets that head's arrival counter without a second launch.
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
  int phase;         // Current phase (0 or 1)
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
using PdStrideQ  = Stride<int, _1, int, int>;
using PdStrideK  = Stride<int, _1, int, int>;
using PdStrideV  = Stride<_1, int, int, int>;
using PdStrideO  = Stride<int, _1, int, int>;
using PdStrideS  = Stride<_1, int, int, int>;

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
using PdMixedDecodeBf16D256Gqa8_16SGTypes  = PdMixedDecodeTypes<cutlass::bfloat16_t,   256,  8, 256, 128,  64, 2, 8>;
using PdMixedDecodeBf16D256Gqa16_16SGTypes = PdMixedDecodeTypes<cutlass::bfloat16_t,   256, 16, 128, 128,  64, 4, 4>;

struct PdMixedDecodeBf16D256SplitTypes : PdMixedDecodeBf16D256Gqa8_8SGTypes {
  static constexpr int kSplits = 4;
  static constexpr int kMaxSplits = 32;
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
                     sycl::access::address_space::global_space> a(*counter);
    st->slot = a.fetch_add(1);
  }
  sycl::group_barrier(wg);
  int const idx = st->slot;
  sycl::group_barrier(wg);
  return idx;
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
    int const d_wgs = (total_wgs / role_mod) * role_decode_count;
    int const p_wgs = total_wgs - d_wgs;
    st->slot = 0;
    st->phase = 0;
    st->num_phases = (!allow_steal) ? 1 : ((start_decode != 0 || allow_p_steal_d) ? 2 : 1);
    st->start_decode = start_decode;
    st->d_start = block * role_decode_count + rem;
    st->d_stride = d_wgs;
    st->p_start = block * (role_mod - role_decode_count) + (rem - role_decode_count);
    st->p_stride = p_wgs;
  }
  sycl::group_barrier(item.get_group());
}

// Self-resetting completion barrier: the last WG to exit resets all 3 device counters to 0.
CUTLASS_DEVICE void pd_finalize_counters(
    sycl::nd_item<3> const& item, int* counters, bool allow_steal) {
  if (!allow_steal) {
    return;
  }
  sycl::group_barrier(item.get_group());
  if (int(item.get_local_id(2)) == 0) {
    int const total_wgs = int(item.get_group_range(2));
    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> done(counters[2]);
    if (done.fetch_add(1) + 1 == total_wgs) {
      using RelaxedDevAtomic = sycl::atomic_ref<
          int, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>;
      RelaxedDevAtomic(counters[0]).store(0);
      RelaxedDevAtomic(counters[1]).store(0);
      RelaxedDevAtomic(counters[2]).store(0);
    }
  }
}

// Shared two-phase persistent driver (Phase 0 = primary role, Phase 1 = steal opposite queue).
template <class ParamsT, class RunDecodeFn, class RunPrefillFn>
inline __attribute__((always_inline)) void pd_run_persistent_phases(
    sycl::nd_item<3> const& item,
    ParamsT const* params_ptr,
    PdLocalWgStatePtr st,
    RunDecodeFn&& run_decode_fn,
    RunPrefillFn&& run_prefill_fn) {
  pd_init_wg_state(
      item, st, params_ptr->role_mod, params_ptr->role_decode_count,
      params_ptr->allow_steal, params_ptr->allow_p_steal_d);

  CUTLASS_PRAGMA_NO_UNROLL
  for (;;) {
    int const phase = st->phase;
    int const num_phases = st->num_phases;
    if (phase >= num_phases) {
      break;
    }
    bool const start_decode = (st->start_decode != 0);
    bool const run_decode = (phase == 0) ? start_decode : !start_decode;
    bool const static_mode = !params_ptr->allow_steal;

    if (run_decode) {
      run_decode_fn();
    } else {
      run_prefill_fn(static_mode);
    }

    sycl::group_barrier(item.get_group());
    if (int(item.get_local_id(2)) == 0) {
      st->phase = phase + 1;
    }
    sycl::group_barrier(item.get_group());
  }

  pd_finalize_counters(item, params_ptr->counters, params_ptr->allow_steal);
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
                          make_layout(make_shape(int(rows), int(cols)), make_stride(int(cols), _1{})));
  auto stats_layout = make_layout(make_shape(int(rows), int(splits)), make_stride(int(splits), _1{}));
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
    st->slot = last;
    if (last) {
      done.store(0, sycl::memory_order::relaxed);
    }
  }
  sycl::group_barrier(item.get_group(), sycl::memory_scope::device);
  if (!st->slot) {
    return;
  }

  auto sg = item.get_sub_group();
  int const row = int(sg.get_group_linear_id());
  int const lane = int(sg.get_local_linear_id());
  // Sub-group parallel softmax merge supporting up to 32 runtime splits without local arrays.
  float const neg_inf = -std::numeric_limits<float>::infinity();
  float const m0 = (lane < splits) ? max_logits(row, lane) : neg_inf;
  float const s0 = (lane < splits) ? exp_sums(row, lane) : 0.0f;
  float const m1 = (lane + intel::sg_size < splits) ? max_logits(row, lane + intel::sg_size) : neg_inf;
  float const s1 = (lane + intel::sg_size < splits) ? exp_sums(row, lane + intel::sg_size) : 0.0f;
  float const max_logit = sycl::reduce_over_group(sg, sycl::max(m0, m1), sycl::maximum<float>{});
  float w0 = (lane < splits && s0 > 0.0f) ? s0 * sycl::native::exp2(m0 - max_logit) : 0.0f;
  float w1 = (lane + intel::sg_size < splits && s1 > 0.0f) ? s1 * sycl::native::exp2(m1 - max_logit) : 0.0f;
  float const total = sycl::reduce_over_group(sg, w0 + w1, sycl::plus<float>{});
  float const inv_sum = (total == 0.0f) ? 0.0f : (1.0f / total);
  w0 *= inv_sum;
  w1 *= inv_sum;

  constexpr int kVecCols = cols / intel::sg_size;
  float acc[kVecCols];
  CUTLASS_PRAGMA_UNROLL
  for (int c = 0; c < kVecCols; ++c) {
    acc[c] = 0.0f;
  }
  for (int split = 0; split < splits; ++split) {
    float const w = (split < intel::sg_size)
        ? sycl::select_from_group(sg, w0, uint32_t(split))
        : sycl::select_from_group(sg, w1, uint32_t(split - intel::sg_size));
    float const* p_row = partials + (split * rows + row) * cols + lane;
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < kVecCols; ++c) {
      acc[c] += p_row[c * intel::sg_size] * w;
    }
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
  bool const static_mode = !params_ptr->allow_steal;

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

  int const q_row_stride = (q_len == 1) ? int(stride<2>(Q.layout())) : int(stride<0>(Q.layout()));
  int const o_row_stride = (q_len == 1) ? int(stride<2>(O.layout())) : int(stride<0>(O.layout()));

  constexpr bool kIsSplit = (DTypes::kSplits > 1);
  int splits = 1;
  if constexpr (kIsSplit) {
    splits = params_ptr->d_splits;
  }
  int bh_idx = kIsSplit ? (split_wg_idx / splits)
                        : (static_mode ? st->d_start : pd_claim_atomic(item, d_s.counter, st));
  CUTLASS_PRAGMA_NO_UNROLL
  while (bh_idx < d_s.total_bh) {
    int const idx_b = bh_idx / d_s.num_heads_kv;
    int const head_kv = bh_idx - idx_b * d_s.num_heads_kv;

    int64_t const q_offset = int64_t(idx_b) * int64_t(stride<3>(Q.layout()))
                           + int64_t(head_kv * g) * int64_t(stride<2>(Q.layout()));
    int64_t const o_offset = int64_t(idx_b) * int64_t(stride<3>(O.layout()))
                           + int64_t(head_kv * g) * int64_t(stride<2>(O.layout()));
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

    mainloop.template operator()<true, false, true>(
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

    bh_idx = static_mode ? (bh_idx + st->d_stride) : pd_claim_atomic(item, d_s.counter, st);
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

    if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoFp8Tag>) {
      auto const w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs, 64, 32>(
          params_ptr->p_mono, lane, sg_id, idx_b, head_q, q_tile);
      if (w.valid) {
        MHA_NAMESPACE::device::detail::xe35_fp8_mono_run_tile<kNumSGs, true, FastExp>(
            params_ptr->p_mono, w, slm_base_offset);
      }
    } else if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16Tag>) {
      (void)slm_base_offset;
      auto const w = MHA_NAMESPACE::device::detail::xe35_mono_make_work<kNumSGs, 32, 32>(
          params_ptr->p_mono, lane, sg_id, idx_b, head_q, q_tile);
      if (w.valid) {
        MHA_NAMESPACE::device::detail::xe35_bf16_mono_run_tile<kNumSGs, true>(
            params_ptr->p_mono, w);
      }
    } else if constexpr (std::is_same_v<MonoTag, MHA_NAMESPACE::device::detail::Xe35MonoBf16D256Tag>) {
      int const pair_id = sg_id >> 1;
      if constexpr (DTypes::kSplits > 1) {
        int const split_total = params_ptr->p_split_q_blocks * total_bh;
        bool const is_split4 = (tile_idx < split_total);
        int const local_idx = is_split4 ? tile_idx : (tile_idx - split_total);
        int const q_loc = local_idx / total_bh;
        int const bh_loc = local_idx - q_loc * total_bh;
        int const b_loc = bh_loc / num_heads_q;
        int const hq_loc = bh_loc - b_loc * num_heads_q;
        MHA_NAMESPACE::device::detail::Xe35MonoSubgroupWork w;
        int k_start = 0;
        int k_split = 1;
        if (is_split4) {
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
            params_ptr->p_mono, lane, pair_id, idx_b, head_q, q_tile);
        if (w.valid) {
          w.sg_id = sg_id;
          MHA_NAMESPACE::device::detail::xe35_bf16_d256_mono_run_tile<kNumSGs, true>(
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
        tile_idx = detail::pd_claim_atomic(item, params_ptr->p_s.counter, st);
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

    if constexpr (DTypes::kSplits > 1) {
      int const wg = int(item.get_group(2));
      int const d_wgs = params_ptr->d_s.total_bh * params_ptr->d_splits;
      if (wg < d_wgs) {
        detail::pd_run_decode_queue_impl<DTypes>(item, params_ptr, smem, st, wg);
      } else {
        run_one_mono_tile_impl(params_ptr, item, wg - d_wgs, slm_base_offset);
      }
      return;
    }

    detail::pd_run_persistent_phases(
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
        int discard = 0;
        int full_off = 0;
        int seq_len_new = int(s.seq_len_kv);
        int seq_len_new_wg = int(s.seq_len_kv);
        bool skip_sg = false;

        if constexpr (CausalPrefill) {
          if (int(s.seq_len_kv) > 0) {
            int const offset = cute::min(int(s.seq_len_qo), int(s.seq_len_kv));
            discard = int(s.seq_len_qo) - offset;
            full_off = int(s.seq_len_kv) - offset;
            int const seq_coord = cute::min(int(s.seq_len_qo), q_tile_start + q_offset_sg);
            if (seq_coord + q_sg_tile <= discard) {
              skip_sg = true;
            } else {
              seq_len_new = cute::min(int(s.seq_len_kv),
                  full_off + cute::min(int(s.seq_len_kv), seq_coord - discard) + q_sg_tile);
              int const q_tile_rows = cute::min(blk_rows, int(s.seq_len_qo) - q_tile_start);
              int const seq_coord_wg = cute::min(int(s.seq_len_qo), q_tile_start + q_tile_rows - q_sg_tile);
              seq_len_new_wg = cute::min(int(s.seq_len_kv),
                  full_off + cute::min(int(s.seq_len_kv), seq_coord_wg - discard) + q_sg_tile);
            }
          }
        }

        if (!skip_sg) {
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
              full_off, discard, 0, 1, 0,
              scale_k, scale_v, scale_q,
              dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0), dummy_sc(_, _, 0, 0));

          epilogue.template operator()<false>(
              slice_2d_wide(O, head_q, idx_b), tArA, tA_max, tA_sum,
              blk_qv, thr_id, head_q, idx_b, scale_v);
        }
      }

      tile_idx = static_mode ? (tile_idx + st->p_stride) : detail::pd_claim_atomic(item, params_ptr->p_s.counter, st);
    }
#else
    (void)item; (void)smem; (void)st; (void)static_mode;
#endif
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    auto slm_local = slm.get_multi_ptr<sycl::access::decorated::yes>();
    char* smem = reinterpret_cast<char*>(
        slm.get_multi_ptr<sycl::access::decorated::no>().get());
    auto st = detail::PdLocalWgStatePtr(
        reinterpret_cast<detail::PdLocalWgStatePtr::pointer>(slm_local.get() + kSmemBaseBytes));

    detail::pd_run_persistent_phases(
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
};

} // namespace MHA_NAMESPACE::kernel

#endif // INTEL_TARGET_XE35
