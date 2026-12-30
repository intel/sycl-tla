/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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

#pragma once
#include <array>
#include <cstring>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/sycl_vec.hpp"
#include "utils/mha_varlen.hpp"
#include "utils/mha_pair_mask.hpp"
#include "utils/mha_xe35_fp8_q16_isa.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE {

// Default FMHA mainloop, P in registers.
// AlignedHeadWindow: K/V heads packed inside a token row (BLHD) whose head size is not a 64 B
// multiple (e.g. 72) are read through a 64 B-aligned window of the whole row (see the kernel's
// fmha_aligned_head_window); Q and O are shifted by the window offset so the result is exact.
// StreamQ: stream Q per head-dim chunk in GEMM 1 instead of keeping all Q chunks in registers.
template <int Stages, bool AlignedHeadWindow = false, bool StreamQ = false>
class XeDefault {};

};

namespace MHA_NAMESPACE::collective {

using namespace cute;

// Paged KV page sizes a kernel addresses: its minimum page rows (kMinPageRows) times a power of two.
CUTLASS_HOST_DEVICE constexpr bool
fmha_page_size_fits(int page_size, int min_page_rows) {
  return page_size >= min_page_rows && page_size % min_page_rows == 0
      && cute::has_single_bit(page_size / min_page_rows);
}

namespace detail {

template <int NumValDst, int N, class BaseT, class SEngine, class SLayout>
CUTE_DEVICE void
prepare_blhd_q_payloads_impl(
    BaseT const& base,
    Tensor<SEngine, SLayout> const& src,
    Xe2DPreparedPayloads<N, BaseT>& payloads,
    int& index,
    int run_rows,
    int64_t outer_stride,
    int outer_max) {
  using Op = typename BaseT::CopyOp;
  constexpr int ValBits = BaseT::ValBits;

  if constexpr (SLayout::rank == 1 && decltype(size(SLayout{}))::value == NumValDst) {
#ifdef __SYCL_DEVICE_ONLY__
    using XMode = decltype(BaseT::get_x_mode());
    using YMode = decltype(BaseT::get_y_mode());
    auto coord = src.data().coord_;
    int32_t x = get<XMode::value>(coord) * ValBits / Op::CopyBits;
    int32_t logical_y = get<YMode::value>(coord);
    int32_t y = logical_y % run_rows;
    // Rows past the last run (partial tiles) re-read the last run instead of leaving the tensor.
    int32_t outer = cute::min(logical_y / run_rows, outer_max);
    int64_t head_offset = int64_t(outer) * outer_stride;
    uint64_t block_base = base.base_ptr + ((head_offset * ValBits) >> 3);

    payloads.payloads[index] =
        __builtin_IB_subgroup_copyBlock2DAddressPayload(base.payload);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBase(payloads.payloads[index], block_base);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payloads.payloads[index], x);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payloads.payloads[index], y);
#else
    CUTE_INVALID_CONTROL_PATH("BLHD Q payload preparation requires an Intel Xe SYCL device.");
#endif
    ++index;
  } else if constexpr (SLayout::rank > 1) {
    constexpr int Rank = SLayout::rank;
    auto src_values = group_modes<1, Rank>(src);
    auto src_null = nullspace(cute::layout<1>(src_values));
    auto src_atoms = zipped_divide(
        src_values, make_tile(shape<0>(src_values), src_null));
    auto src_columns = src_atoms(
        make_coord(_, Int<0>{}), make_coord(Int<0>{}, _));
    constexpr int Rest = decltype(size<1>(src_columns))::value;
    CUTE_UNROLL
    for (int i = 0; i < Rest; ++i) {
      prepare_blhd_q_payloads_impl<NumValDst>(
          base, src_columns(_, i), payloads, index, run_rows, outer_stride, outer_max);
    }
  } else {
    static_assert(is_tuple<decltype(shape<0>(SLayout{}))>::value,
                  "Cannot peel BLHD Q copy tensor into copy atoms.");
    prepare_blhd_q_payloads_impl<NumValDst>(
        base, tensor<0>(src), payloads, index, run_rows, outer_stride, outer_max);
  }
}

// A payload loads rows of one run: logical row r reads row r % run_rows of run r / run_rows,
// and run k starts k * outer_stride elements after run 0.
template <class TiledCopy, class Engine, class TensorLayout>
CUTE_DEVICE auto
prepare_blhd_q_payloads(
    TiledCopy const& tiled_copy,
    Tensor<Engine, TensorLayout> const& tensor,
    int run_rows,
    int64_t outer_stride,
    int outer_max = 0x7fffffff) {
  static_assert(is_counting_layout_v<TensorLayout>, "BLHD Q source must be a coordinate tensor.");
  auto const& base = cute::detail::as_xe2d_base(tiled_copy);
  using BaseT = remove_cvref_t<decltype(base)>;
  constexpr int NumValDst =
      decltype(size<1>(typename BaseT::Traits::DstLayout{}))::value / BaseT::ValBits;
  constexpr int Total = decltype(size(TensorLayout{}))::value;
  static_assert(Total % NumValDst == 0,
                "BLHD Q source size must be a multiple of the copy atom size.");
  constexpr int NumPayloads = Total / NumValDst;

  Xe2DPreparedPayloads<NumPayloads, BaseT> payloads{};
  int index = 0;
  prepare_blhd_q_payloads_impl<NumValDst>(
      base, tensor, payloads, index, run_rows, outer_stride, outer_max);
  return payloads;
}

} // namespace detail

// Equal operand layouts share the load storage instead of keeping another live fragment.
template <class LoadFragment, class MmaFragment>
inline constexpr bool fmha_has_same_layout =
    is_same_v<typename LoadFragment::value_type, typename MmaFragment::value_type>
    && is_same_v<decltype(coalesce(LoadFragment{}.tv_layout())),
                 decltype(coalesce(MmaFragment{}.tv_layout()))>;

template <bool ShareStorage, class LoadFragment, class MmaFragment>
CUTE_DEVICE auto fmha_make_mma_operand(LoadFragment& loaded, MmaFragment mma) {
  if constexpr (ShareStorage && fmha_has_same_layout<LoadFragment, MmaFragment>) {
    return make_subgroup_tensor(make_tensor(loaded.data(), mma.layout()), mma.tv_layout());
  } else {
    return mma;
  }
}

template <bool ShareStorage, class LoadFragment, class MmaFragment>
CUTE_DEVICE void fmha_reorder_operand(LoadFragment const& loaded, MmaFragment& mma) {
  if constexpr (!ShareStorage || !fmha_has_same_layout<LoadFragment, MmaFragment>) {
    reorder(loaded, mma);
  }
}

template <bool BlhdGqa, class ElementQ, class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy {
  using type = decltype(make_block_2d_copy_A(TiledMMAQK{}, TensorQ2D{}));
};

// Workaround: BLHD GQA needs per-head payload rebasing, so it cannot use the default copy path
// directly. Keep these explicit atoms aligned with one MMA K-tile. A more robust follow-up should
// derive the atom geometry from TiledMMAQK and retain only the BLHD-specific payload preparation.
template <class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy<true, cutlass::bfloat16_t, TiledMMAQK, TensorQ2D> {
  // The 32-column atom feeds the bf16 MMA (K atom 16) and the fp8 MMA (K atom 32) after in-kernel Q quantization.
  static_assert(32 % decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value == 0,
                "The 32-column BLHD Q atom must hold whole MMA K atoms");
  using type = decltype(make_block_2d_copy_A<cutlass::bfloat16_t>(
      XE_LOAD_2D<16, 4, 32, 16>{}, TiledMMAQK{}, Stride<int, _1>{}));
};

template <class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy<true, cutlass::half_t, TiledMMAQK, TensorQ2D> {
  static_assert(32 % decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value == 0,
                "The 32-column BLHD Q atom must hold whole MMA K atoms");
  using type = decltype(make_block_2d_copy_A<cutlass::half_t>(
      XE_LOAD_2D<16, 4, 32, 16>{}, TiledMMAQK{}, Stride<int, _1>{}));
};

template <class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy<true, cutlass::float_e4m3_t, TiledMMAQK, TensorQ2D> {
  static constexpr int QKDepth = decltype(get<2>(TiledMMAQK{}.tile_mnk()))::value;
  static_assert(QKDepth % 32 == 0, "BLHD FP8 QK depth must be a multiple of 32");
  using CopyOp = conditional_t<QKDepth % 64 == 0,
                               XE_LOAD_2D<8, 4, 64, 32>,
                               XE_LOAD_2D<8, 4, 32, 32>>;
  using type = decltype(make_block_2d_copy_A<cutlass::float_e4m3_t>(
      CopyOp{}, TiledMMAQK{}, Stride<int, _1>{}));
};

template <class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy<true, cutlass::float_e5m2_t, TiledMMAQK, TensorQ2D> {
  static constexpr int QKDepth = decltype(get<2>(TiledMMAQK{}.tile_mnk()))::value;
  static_assert(QKDepth % 32 == 0, "BLHD FP8 QK depth must be a multiple of 32");
  using CopyOp = conditional_t<QKDepth % 64 == 0,
                               XE_LOAD_2D<8, 4, 64, 32>,
                               XE_LOAD_2D<8, 4, 32, 32>>;
  using type = decltype(make_block_2d_copy_A<cutlass::float_e5m2_t>(
      CopyOp{}, TiledMMAQK{}, Stride<int, _1>{}));
};

template <class TiledMMAQK, class TensorQ2D>
struct FMHADefaultQCopy<true, cutlass::float_e2m1_t, TiledMMAQK, TensorQ2D> {
  static constexpr int QKDepth = decltype(get<2>(TiledMMAQK{}.tile_mnk()))::value;
  static_assert(QKDepth % 64 == 0, "BLHD FP4 QK depth must be a multiple of 64");
  using CopyOp = conditional_t<QKDepth % 128 == 0,
                               XE_LOAD_2D<8, 4, 64, 32>,
                               XE_LOAD_2D<8, 4, 32, 32>>;
  using type = decltype(make_block_2d_copy_A<cutlass::float_e2m1_t>(
      CopyOp{}, TiledMMAQK{}, Stride<int, _1>{}));
};

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
uint32_t
subgroup_any_less(float const& lhs, float const& rhs)
{
  uint32_t result;
  asm (
    "{\n"
    ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
    ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
    ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
    ".decl ANY_LESS v_type=P num_elts=16\n"
    "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
    "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
    "}\n"
    : "=rw"(result)
    : "rw"(lhs), "rw"(rhs)
  );
  return result;
}
#else
CUTE_DEVICE
uint32_t
subgroup_any_less(float const& /* lhs */, float const& /* rhs */)
{
  CUTE_INVALID_CONTROL_PATH("subgroup_any_less requires Intel Xe SYCL device target");
}
#endif

// Returns 0 derived from *ptr, so an address built from it waits for the load.
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
int
zero_after_load(uint32_t const* ptr)
{
  uint32_t value = *ptr;
  uint32_t top_bit;
  asm ("shr (M1, 16) %0(0,0)<1> %1(0,0)<1;1,0> 0x1f:ud" : "=rw"(top_bit) : "rw"(value));
  return int(top_bit >> 1);
}
#else
CUTE_DEVICE
int
zero_after_load(uint32_t const* /* ptr */)
{
  CUTE_INVALID_CONTROL_PATH("zero_after_load requires Intel Xe SYCL device target");
}
#endif

/////////////////////////////////////////////////////////////////////////////////////////////////

CUTE_DEVICE float
schraudolph_saturating_bits(float x)
{
#if defined(__SYCL_DEVICE_ONLY__)
  uint32_t bits;
  asm("{\n"
      ".decl MHA_SCH_SRC_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
      ".decl MHA_SCH_DST_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      "mov.sat (M1, 16) MHA_SCH_DST_UD(0,0)<1> MHA_SCH_SRC_F(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(bits)
      : "rw"(x));
  return sycl::bit_cast<float>(bits);
#else
  return sycl::bit_cast<float>(uint32_t(sycl::max(x, 0.0f)));
#endif
}

// Rows of the Q copy atoms of packed BLHD Q: a run of evenly spaced logical rows must be a multiple of it.
inline constexpr int kBlhdQCopyRows = 4;

template <class DispatchPolicy_,
          bool CausalMask_,
          bool BlockScale_,
          bool F8kvF16mma_,
          bool PerTensorScale_,
          bool PagedKV_,
          class TiledMMAQK_,          // Tiling for Q*K GEMM
          class TiledMMAPV_,          // Tiling for P*V GEMM
          int VTiles_,                // # of tiles in V dimension
          class TensorQ_,             // Global Q/K/V tensors
          class TensorK_,
          class TensorV_,
          class TensorScaleQ_,
          class TensorScaleK_,
          class TensorScaleV_,
          class TiledCopyQ_ = void,   // Optional TiledCopy for loading Q
          class TiledCopyK_ = void,   // Optional TiledCopy for loading K
          class TiledCopyV_ = void,   // Optional TiledCopy for loading V
          bool BlhdGqa_ = false,
          bool FastExp_ = false,
          bool LocalMask_ = false>
struct FMHAFwdMainloop {
  static_assert(cutlass::detail::dependent_false<DispatchPolicy_>, "Could not find a mainloop specialization.");
};

/////////////////////////////////////////////////////////////////////////////////////////////////

template <int Stages, bool AlignedHeadWindow_, bool StreamQ_,
          bool CausalMask_, bool BlockScale_, bool F8kvF16mma_, bool PerTensorScale_, bool PagedKV_,
          class TiledMMAQK_, class TiledMMAPV_, int VTiles_,
          class TensorQ_, class TensorK_, class TensorV_,
          class TensorScaleQ_, class TensorScaleK_, class TensorScaleV_,
          class TiledCopyQ_, class TiledCopyK_, class TiledCopyV_, bool BlhdGqa_,
          bool FastExp_, bool LocalMask_>
struct FMHAFwdMainloop<XeDefault<Stages, AlignedHeadWindow_, StreamQ_>,
                       CausalMask_, BlockScale_, F8kvF16mma_,
                       PerTensorScale_, PagedKV_, TiledMMAQK_, TiledMMAPV_, VTiles_,
                       TensorQ_, TensorK_, TensorV_,
                       TensorScaleQ_, TensorScaleK_, TensorScaleV_,
                       TiledCopyQ_, TiledCopyK_, TiledCopyV_, BlhdGqa_, FastExp_, LocalMask_> {
  //
  // Type Aliases
  //
  using TiledMMAQK = TiledMMAQK_;
  using TiledMMAPV = TiledMMAPV_;
  using TileShapeQK = decltype(TiledMMAQK{}.tile_mnk());
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  static constexpr int VTiles = VTiles_;
  static_assert((VTiles * decltype(get<1>(TileShapePV{}))::value)
                    % decltype(get<2>(TileShapeQK{}))::value == 0
                || decltype(get<2>(TileShapeQK{}))::value
                    % (VTiles * decltype(get<1>(TileShapePV{}))::value) == 0,
                "Head size (VTiles * PV N-tile) and QK K-tile (BLK_QK_D) must divide each other; "
                "V-split (VTiles * PV N-tile < BLK_QK_D) currently requires head_size_qk <= BLK_QK_D.");
  static constexpr int DTiles =
      (VTiles * decltype(get<1>(TileShapePV{}))::value) >= decltype(get<2>(TileShapeQK{}))::value
      ? (VTiles * decltype(get<1>(TileShapePV{}))::value) / decltype(get<2>(TileShapeQK{}))::value
      : 1;
  // Widest Q/K head size one work-group covers: the QK GEMM only reads DTiles * BLK_QK_D columns.
  static constexpr int kMaxHeadSizeQK = DTiles * decltype(get<2>(TileShapeQK{}))::value;
  using SubgroupLayoutQK = decltype(TiledMMAQK{}.get_atom_layout_mnk());
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAQK::ThrLayoutVMNK{}))));

  using TensorQ = TensorQ_;
  using TensorK = TensorK_;
  using TensorV = TensorV_;
  // BlhdGqa_: Q/O are BLHD and the GQA group is packed into the Q rows. Q_2D is then ((run, outer), d):
  // logical row m is row m % run of run m / run, the rows of a run are evenly spaced and runs a fixed stride apart.
  static constexpr bool BlhdGqa = BlhdGqa_;
  static constexpr bool AlignedHeadWindow = AlignedHeadWindow_;
  static_assert(!(AlignedHeadWindow && BlhdGqa), "AlignedHeadWindow does not support packed BLHD Q payloads");
  using ElementQ = typename TensorQ::element_type;
  // Schraudolph 2^x P producer; instantiated only for full-fp8 QKV (XeFmhaFwdConfig::kFullFp8Qkv).
  static constexpr bool FastExp = FastExp_;
  static constexpr bool FP4Input = cute::is_same_v<ElementQ, cutlass::float_e2m1_t>;
  using TensorQFlat2D = decltype(TensorQ_{}(append<rank_v<TensorQ_>>(make_coord(_,_),0)));
  using TensorQBlhd2D = decltype(make_tensor(
      TensorQ_{}.data(),
      make_layout(make_shape(make_shape(int{}, int{}), int{}),
                  make_stride(make_stride(int{}, int{}), _1{}))));
  using TensorQ2D = conditional_t<BlhdGqa, TensorQBlhd2D, TensorQFlat2D>;
  using TensorK2D = decltype(TensorK_{}(append<rank_v<TensorK_>>(make_coord(_,_),0)));
  using TensorV2D = decltype(TensorV_{}(append<rank_v<TensorV_>>(make_coord(_,_),0)));
  static constexpr int kAtomsPerD = decltype(get<2>(TileShapeQK{}))::value
                                  / decltype(get<2>(typename TiledMMAQK::AtomShape_MNK{}))::value;
  static constexpr bool kWideBGemmQK = !F8kvF16mma_
                                     && is_void_v<TiledCopyK_>
                                     && sizeof_bits_v<typename TiledMMAQK::ValTypeB> == 8
                                     && DTiles == 1 && (kAtomsPerD == 2 || kAtomsPerD == 4);
  static constexpr bool preload_k = kWideBGemmQK;
  static constexpr bool preload_scale_k = BlockScale_;
  // Rounding of the softmax tile P to bfloat16_t. Single-row (M = 1) PV atoms, the decode tiles,
  // add half an ulp and truncate; all other tiles use the default reorder. With M = 1 the
  // round-to-nearest-even conversion changes the register allocation of the decode kernel, and
  // GQA decode shapes with many work-groups per KV head lose L1 hits and 5-7% device time.
  static constexpr cutlass::FloatRoundStyle kRoundP =
      decltype(get<0>(typename TiledMMAPV_::AtomShape_MNK{}))::value == 1
          && is_same_v<typename TiledMMAPV_::ValTypeA, bfloat16_t>
      ? cutlass::FloatRoundStyle::round_half_ulp_truncate_unguarded
      : cutlass::FloatRoundStyle::round_to_nearest;
  static constexpr bool StreamQ = StreamQ_ && DTiles > 1;
  static_assert(!(AlignedHeadWindow && StreamQ), "AlignedHeadWindow does not support streamed Q");
  static constexpr bool QuantizeQ = sizeof_bits_v<ElementQ> == 16
                                 && sizeof_bits_v<typename TiledMMAQK::ValTypeA> == 8;
  static_assert(!QuantizeQ || (PerTensorScale_ && !BlockScale_),
                "In-kernel Q quantization requires per-tensor scales.");

  static constexpr bool kPreconvertedKv = (F8kvF16mma_ || cute::is_same_v<ElementQ, cutlass::half_t>)
      && sizeof_bits_v<typename TensorK::element_type> == 16
      && sizeof_bits_v<typename TensorV::element_type> == 16;

  using DefaultQCopy = typename FMHADefaultQCopy<BlhdGqa, ElementQ, TiledMMAQK, TensorQ2D>::type;
  using TiledCopyQ = conditional_t<is_void_v<TiledCopyQ_>, DefaultQCopy, TiledCopyQ_>;
  using TiledCopyK = conditional_t<is_void_v<TiledCopyK_>, decltype(make_block_2d_copy_B(TiledMMAQK{}, TensorK2D{})), TiledCopyK_>;
  using TiledCopyV = conditional_t<is_void_v<TiledCopyV_>, decltype(make_block_2d_copy_B(TiledMMAPV{}, TensorV2D{})), TiledCopyV_>;
  static constexpr bool BlockScale = BlockScale_;
  static constexpr bool F8kvF16mma = F8kvF16mma_;
  static constexpr bool PerTensorScale = PerTensorScale_;

  using TensorScaleQ = TensorScaleQ_;
  using TensorScaleK = TensorScaleK_;
  using TensorScaleV = TensorScaleV_;
  using TensorScaleQ2D = decltype(TensorScaleQ_{}(append<rank_v<TensorScaleQ_>>(make_coord(_,_),0)));
  using TensorScaleK2D = decltype(TensorScaleK_{}(append<rank_v<TensorScaleK_>>(make_coord(_,_),0)));
  using TensorScaleV2D = decltype(TensorScaleV_{}(append<rank_v<TensorScaleV_>>(make_coord(_,_),0)));
  using ElementScaleQ = typename TensorScaleQ::element_type;
  using ElementScaleK = typename TensorScaleK::element_type;
  using ElementScaleV = typename TensorScaleV::element_type;
  using StrideScaleQ = decltype(stride(TensorScaleQ{}));
  using StrideScaleK = decltype(stride(TensorScaleK{}));
  using StrideScaleV = decltype(stride(TensorScaleV{}));

  // TODO: static_asserts on TiledMMAPV here...

  //
  // Accumulator types
  //
  // FragS:    accumulator for Q*K MMA
  // FragO:    accumulator for P*V MMAs.
  //           Note: v mode may be split into multiple pieces
  //             to reduce register pressure.
  // Frag*Row types are reductions of the corresponding Frag* types
  //   over rows.
  //
  template <typename TiledMMA>
  using FragC = decltype(TiledMMA{}.get_slice(0).partition_sg_fragment_C(
                           make_identity_tensor(select<0,1>(TiledMMA{}.tile_mnk()))));

  using FragS = FragC<TiledMMAQK>;
  using FragSRow = decltype(reduce<1>(FragS{}, sycl::plus<void>{}));
  using FragSCol = decltype(reduce<0>(FragS{}, sycl::plus<void>{}));
  using ElementS = typename TiledMMAQK::ValTypeD;

  using SingleFragA = FragC<TiledMMAPV>;                          // (atom val,q',v')
  using FragA = expand_sg_fragment_t<SingleFragA, 1, VTiles>;     // (atom val,q',v',VV)
  using FragARow = decltype(reduce<1>(FragA{}, sycl::plus<void>{}));
  using ElementA = typename TiledMMAPV::ValTypeD;

  static constexpr bool CausalMask = CausalMask_;
  // Sliding window on top of the causal mask: Params::window_left KV rows behind each query.
  static constexpr bool LocalMask = LocalMask_;
  static_assert(!LocalMask || CausalMask, "LocalMask is a window of the causal mask");
  static constexpr bool PagedKV = PagedKV_;
  static constexpr int kStages = Stages;

  static constexpr int BLK_Q = get<0>(TileShapeQK{});
  static constexpr int BLK_K = get<1>(TileShapeQK{});
  static constexpr int BLK_QK_D = get<2>(TileShapeQK{});

  static constexpr int BLK_P = get<0>(TileShapePV{});
  static constexpr int BLK_V = get<1>(TileShapePV{});
  static constexpr int BLK_PV_D = get<2>(TileShapePV{});

  static constexpr int ATOM_Q = get<1>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_K = get<2>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_QK_D = get<3>(typename TiledMMAQK::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_Q = get<0>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_K = get<1>(typename TiledMMAQK::Shape_MNK{});
  static constexpr int MMA_QK_D = get<2>(typename TiledMMAQK::Shape_MNK{});

  static constexpr int ATOM_P = get<1>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_V = get<2>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());
  static constexpr int ATOM_PV_D = get<3>(typename TiledMMAPV::ThrLayoutVMNK{}.shape());

  static constexpr int MMA_P = get<0>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_V = get<1>(typename TiledMMAPV::Shape_MNK{});
  static constexpr int MMA_PV_D = get<2>(typename TiledMMAPV::Shape_MNK{});

  static constexpr int SG_Q = ceil_div(BLK_Q, ATOM_Q);
  static constexpr int SG_K = ceil_div(BLK_K, ATOM_K);
  static constexpr int SG_QK_D = ceil_div(BLK_QK_D, ATOM_QK_D);

  static constexpr int SG_P = ceil_div(BLK_P, ATOM_P);
  static constexpr int SG_V = ceil_div(BLK_V, ATOM_V);
  static constexpr int SG_PV_D = ceil_div(BLK_PV_D, ATOM_PV_D);

  static constexpr bool kIsDecodeTile = (ATOM_K > 1) || (Stages == 1 && BLK_Q < 64);

  // Xe3p hdim128 native-exp2 FP8 (E4M3/E5M2) Q16xK64 prefill fast path (contiguous and paged KV,
  // causal and non-causal): SIMD32 bmax, dual-ring 1-GRF F-E-B native exp2 -> FP8 pipeline,
  // and 2-acc XMX row sum from mha_xe35_fp8_q16_isa.hpp.
  static constexpr bool kUseXe35Fp8Q16K64 =
      (INTEL_TARGET_XE35 != 0)
      && !BlockScale
      && !StreamQ
      && !BlhdGqa
      && !AlignedHeadWindow
      && !FastExp
      && (is_same_v<typename TensorQ::element_type, cutlass::float_e4m3_t>
          || is_same_v<typename TensorQ::element_type, cutlass::float_e5m2_t>)
      && is_same_v<typename TensorK::element_type, typename TensorQ::element_type>
      && is_same_v<typename TensorV::element_type, typename TensorQ::element_type>
      && SG_Q == 16 && SG_K == 64 && BLK_K == 64
      && kMaxHeadSizeQK == 128;

  // For single-stage BF16 hdim128 decode on 8-way ReduceK (BLK_K >= 128, SG_Q == 8),
  // 32-SG Q64 tiles, and Xe3p FP8 Q16xK64 prefill, reduce row sums horizontally in the mainloop.
  static constexpr bool kFullSumInMainloop =
      kUseXe35Fp8Q16K64
      || (SG_Q == 8 && !PerTensorScale && !BlockScale
          && kMaxHeadSizeQK == 128
          && ((kIsDecodeTile && !F8kvF16mma
               && sizeof_bits_v<typename TensorK::element_type> == 16
               && (BLK_K >= 128 || BLK_Q >= 64))
              || (F8kvF16mma && BLK_K >= 256 && (BLK_Q == 8 || BLK_Q == 16))));
  using FragSPartialRow = conditional_t<
      kFullSumInMainloop,
      FragSRow,
      decltype(reduce<1, ReduceMode::Vertical>(FragS{}, sycl::plus<void>{}))>;

  static constexpr auto GROUP_K = 32;

  // Pages smaller than the KV tile (down to kSubTilePageRows) work when each subgroup's K/V slice
  // and each prefetch piece of kSubTilePageRows rows lies in one page.
  static constexpr int kSubTilePageRows = 64;
  static constexpr int kSubTilePages = cute::max(BLK_K / kSubTilePageRows, 1);
  static constexpr bool kSubTilePaging = PagedKV_ && BLK_K > kSubTilePageRows
      && BLK_K % kSubTilePageRows == 0 && kSubTilePageRows % SG_K == 0
      && BLK_PV_D == BLK_K && SG_PV_D == SG_K && ATOM_PV_D == ATOM_K && ATOM_P == ATOM_Q && ATOM_V == 1
      && is_void_v<TiledCopyK_> && is_void_v<TiledCopyV_>
      && SGPerWG::value % kSubTilePages == 0;
  // page_size must be kMinPageRows times a power of two.
  static constexpr int kMinPageRows = kSubTilePaging ? kSubTilePageRows : BLK_K;

  // base is the physical tile, or under sub-tile paging the row base: row base + the subgroup's slice
  // offset in the tile is the physical row of the subgroup's slice.
  struct PagedKVTileInfo {
    int base;
    int physical_row_delta;
  };

  static constexpr int kMaxBlock2DRows = (1 << 24) - 1;
  // True: one SIMD16 page-table load covers 16 tiles; False: covers 16 pages with a scalar in-page step.
  // Sub-tile paging needs the per-tile lookup: its tiles span several pages.
  // Decode tiles use per-tile lookup even with 2 pipeline stages to avoid scalar step overhead.
  static constexpr bool kPerTilePageLookup = kSubTilePaging || kIsDecodeTile || !(Stages > 1 && preload_k);

  enum class InactivePrefetch {
    Barrier,  // Lockstep on work-group barriers;
    Race,     // Every tile back to back.
    Paced,    // About one tile per load round trip, near the active subgroups.
  };

  // User-facing arguments
  struct Arguments {
    ElementS const scale;
    // Page table of physical page ids, row-major [batch, max_pages_per_seq].
    //  * Paged kernels: every page of every sequence; nullptr reads each sequence's pages in
    //    logical order (page id = logical page).
    //  * Non-paged kernels (single-page KV): the whole KV of sequence b lies in page
    //    ptr_page_table[b * max_pages_per_seq] of a page pool, so K/V are read from row
    //    page * page_size of the pool instead of by batch stride, and loads are bounded to
    //    the sequence's own rows. Only that first page of each row is read. The K/V batch
    //    stride must then be 0 (the page row replaces it). nullptr keeps batch-stride
    //    addressing. Not supported with block scales: those are still indexed by batch.
    int const* ptr_page_table = nullptr;
    int max_pages_per_seq = 0;
    int page_size = 0;
    // Rows of a page pool shared by all sequences (vLLM-style global page ids); 0 keeps per-sequence surfaces.
    int page_pool_rows = 0;
    int64_t max_seq_kv_rows = 0;
    // Causal sliding window (see FmhaFwdArguments::window_left); -1 is unbounded.
    int window_left = -1;
  };

  // Kernel-facing parameters. The page log2 is computed in the kernel from page_size (see
  // operator()) instead of being stored here: on CRI, storing derived values in Params can cost up to ~20%.
  struct Params {
    ElementS scale;
    int const* ptr_page_table;
    int max_pages_per_seq;
    int page_size;
    int page_pool_rows;
    int window_left;
  };

  // SLM data
  struct SharedStorage {};

  Params params;

  //
  // Methods
  //

  FMHAFwdMainloop(Params const& params_, SharedStorage&) : params(params_) {}

  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    constexpr double kLog2e = 1.4426950408889634074;            // log_2(e)
    ElementS val = args.scale * static_cast<ElementS>(kLog2e);
    return Params{val, args.ptr_page_table, args.max_pages_per_seq, args.page_size,
                  args.page_pool_rows, args.window_left};
  }

  CUTLASS_HOST_DEVICE static
  bool can_implement(Arguments const& args) {
    if constexpr (!PagedKV) {
      // Single-page KV (see Arguments::ptr_page_table).
      return (args.ptr_page_table == nullptr
              || (!BlockScale && args.max_pages_per_seq > 0 && args.page_size > 0))
          && args.page_pool_rows >= 0
          && args.page_pool_rows <= kMaxBlock2DRows;
    }
    return args.max_pages_per_seq > 0
        && fmha_page_size_fits(args.page_size, kMinPageRows)
        && args.page_pool_rows >= 0
        && args.page_pool_rows <= kMaxBlock2DRows;
  }

  template <bool WithoutAcc, int KAtom, class ATensor, class BTensor, class CTensor>
  CUTE_DEVICE static constexpr
  void
  gemm_qk_wide_b(ATensor const& A, BTensor const& B, CTensor& C) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_,m,n));
        auto rA = recast<AVector>(A(_,m));
        auto rC = recast<CVector>(C(_,m,n));
        if constexpr (WithoutAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value]);
        } else {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0]);
        }
      });
    });
  }

  /* Block-scaled counterpart of gemm_qk_wide_b: BDPAS selects each K atom out of the
     preloaded wide fragment by byte offset, so no reorder sits between load and MMA. */
  template <bool NoAcc, int KAtom, class ATensor, class BTensor, class CTensor,
            class SFAVec, class SFBVec,
            class SFAMOff, class SFBNOff, class SFAKOff, class SFBKOff>
  CUTE_DEVICE static constexpr
  void
  gemm_qk_wide_b_scaled(ATensor const& A, BTensor const& B, CTensor& C,
                        SFAVec const& sfa, SFBVec const& sfb,
                        SFAMOff const& sfa_m_off, SFBNOff const& sfb_n_off,
                        SFAKOff const& sfa_k_off, SFBKOff const& sfb_k_off) {
    using MMAOp = typename TiledMMAQK::MMA_Op;
    using DVector = typename remove_extent<typename MMAOp::DRegisters>::type;
    using AVector = typename remove_extent<typename MMAOp::ARegisters>::type;
    using BVector = typename remove_extent<typename MMAOp::BRegisters>::type;
    using BWideVector = typename MMAOp::BWideVector;
    using CVector = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int MAtoms = decltype(size<1>(typename CTensor::layout_type{}))::value;
    constexpr int NAtoms = decltype(size<2>(typename CTensor::layout_type{}))::value;
    constexpr int Owner = NAtoms * (KAtom / 2);
    constexpr int BByteOffset = (KAtom % 2) * sizeof(BVector);

    static_assert(sizeof(BWideVector) == 2 * sizeof(BVector));

    auto rB = recast<BWideVector>(B);
    for_each(make_seq<NAtoms>{}, [&](auto n) {
      for_each(make_seq<MAtoms>{}, [&](auto m) {
        auto rD = recast<DVector>(C(_,m,n));
        auto rA = recast<AVector>(A(_,m));
        auto rC = recast<CVector>(C(_,m,n));
        if constexpr (NoAcc) {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], sfa, sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        } else {
          MMAOp::template fma<BByteOffset>(
              rD[0], rA[0], rB[Owner + decltype(n)::value], rC[0], sfa, sfb,
              static_cast<uint16_t>(sfa_m_off(0, decltype(m)::value, 0) + sfa_k_off(0, 0, KAtom)),
              static_cast<uint16_t>(sfb_n_off(0, decltype(n)::value, 0) + sfb_k_off(0, 0, KAtom)));
        }
      });
    });
  }

  template <bool DisableKVPrefetch = false, bool DisableVPrefetch = false,
            bool MaskInvalidV = false, bool SubgroupBarrier = false,
            bool InactiveEarlyExit = false, bool ShiftQRows = false, typename QVCoord,
            bool AllowVHeightClamp = kIsDecodeTile, bool PreloadDecodeV = false>
  CUTLASS_DEVICE
  void
  operator()(TensorQ2D const& Q_2D,     // (q,d)
             TensorK2D const& K_2D,     // (k,d)
             TensorV2D const& V_2D,     // (d,k)
             FragA          & tArA,     // Output accumulator (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPartialRow & tA_sum,   // Softmax row-wise sum accumulator
             QVCoord          blk_qv,   // WG tile indices: (Q,V)
             int              blk_k0,   // K block range: [K0,K1)
             int              blk_k1,
             int              total_blk, // Total # of K blocks
             int              prefetch_k1, // WG-wide K-block bound for prefetch
             int              thr_id,
             int              seq_len,
             int              seq_len_kv_cache,
             int              l_coord,
             int              full_tile_offset,
             int              discard_seq_coord,
             int              q_pos_base = 0,         // Tile-row offset of this block (GQA fusion / spec-decode)
             int              gqa_row_pos_div = 1,    // Packed GQA row -> sequence position: (row / div) % mod;
             int              gqa_row_pos_mod = 0,    // mod 0: rows are positions
             float            scale_k = 1.0f,
             float            scale_v = 1.0f,
             float            scale_q = 1.0f,
             TensorScaleQ2D    const& scaleQ = TensorScaleQ2D{},
             TensorScaleK2D    const& scaleK = TensorScaleK2D{},
             TensorScaleV2D    const& scaleV = TensorScaleV2D{},
             bool              compute_sg_active = true,
             AlignedHeadWindowOffsets head_window = {},
             bool              kv_shared_across_wgs = false,
             InactivePrefetch  inactive_prefetch = InactivePrefetch::Barrier) {
    using namespace sycl::ext::oneapi::this_work_item;

    // Short dimension names:
    //    q = sequence len dimension for Q
    //    k = sequence len dimension for K
    //    d = head size dimension for K/Q
    //    v = head size dimension for V
    //   VV = MMA tile indices for V
    // Capital letters (Q, K, ...) refer to WG block indices.
    // Primed letters (q', k', ...) refer to atom block indices.

    auto tile_shape_v = make_shape(get<1>(TileShapePV{}) * C<VTiles>{}, get<2>(TileShapePV{}));

    /* Create proxy coordinate tensors for Q/K/P/V */
    static_assert(!(ShiftQRows && BlhdGqa), "Shifted Q rows are not supported with BLHD Q payloads");
    auto cQ = [&]() {
      if constexpr (BlhdGqa) {
        return make_identity_tensor(make_shape(int(size<0>(Q_2D)), int(size<1>(Q_2D))));
      } else if constexpr (AlignedHeadWindow) {
        return domain_offset(make_coord((ShiftQRows ? q_pos_base : 0) + head_window.q_row_offset,
                                        head_window.q_d_offset()),
                             make_identity_tensor(Q_2D.shape()));
      } else if constexpr (ShiftQRows) {
        return domain_offset(make_coord(q_pos_base, 0), make_identity_tensor(Q_2D.shape()));
      } else {
        // Nonzero only for a decode Q base moved back to 64 B (fmha_align_head_base).
        return domain_offset(make_coord(head_window.q_row_offset, head_window.q_head_offset),
                             make_identity_tensor(Q_2D.shape()));
      }
    }();
    auto cK = [&]() {                                           // (k,d)
      if constexpr (AlignedHeadWindow) {
        return domain_offset(make_coord(head_window.k_row_offset, head_window.k_d_offset),
                             make_identity_tensor(K_2D.shape()));
      } else {
        return make_identity_tensor(K_2D.shape());
      }
    }();
    auto cV = [&]() {                                           // (v,k)
      if constexpr (AlignedHeadWindow) {
        return domain_offset(make_coord(head_window.v_d_offset, head_window.v_row_offset),
                             make_identity_tensor(V_2D.shape()));
      } else {
        return make_identity_tensor(V_2D.shape());
      }
    }();
    Tensor cP = make_identity_tensor(take<0,2>(TileShapeQK{})); // (q,k)

    /* Partition global tensors into workgroup tiles */
    Tensor gQ       = local_tile(cQ, TileShapeQK{}, append(blk_qv,_),             Step<_1,X,_1>{});   // (q,d,D)
    Tensor gK       = local_tile(cK, TileShapeQK{}, make_coord(_,_,_),            Step<X,_1,_1>{});   // (k,d,K,D)
    Tensor gV       = local_tile(cV, tile_shape_v,  make_coord(get<1>(blk_qv),_));                    // (v,k,K)
    Tensor gV_split = local_tile(gV, TileShapePV{}, make_coord(_,_,0),            Step<X,_1,_1>{});   // (v,k,VV,K)

    // Sub-tile paging prefetches each kSubTilePageRows piece of a KV tile on its own, within one page.
    constexpr int kPrefetchPieces = kSubTilePaging ? kSubTilePages : 1;
    auto tile_shape_k = make_shape(Int<BLK_K / kPrefetchPieces>{}, get<2>(TileShapeQK{}) * C<DTiles>{});
    auto tile_shape_v_prefetch = make_shape(get<0>(tile_shape_v), Int<BLK_PV_D / kPrefetchPieces>{});
    Tensor gK_prefetch = local_tile(cK, tile_shape_k, make_coord(_,0));                               // (k,d,K)
    Tensor gV_prefetch = local_tile(cV, tile_shape_v_prefetch, make_coord(get<1>(blk_qv),_));         // (v,k,K)
    /* Create global -> register copies */
    auto q_surface = [&]() {
      if constexpr (BlhdGqa) {
        // One run of evenly spaced rows; the payloads rebase to the run of each atom.
        return make_tensor(
            Q_2D.data(),
            make_layout(
                make_shape(int(get<0>(shape<0>(Q_2D))), int(size<1>(Q_2D))),
                make_stride(int(get<0>(stride<0>(Q_2D))), stride<1>(Q_2D))));
      } else {
        return Q_2D;
      }
    }();
    TiledCopyQ copy_q{q_surface};
    TiledCopyK copy_k{K_2D};
    TiledCopyV copy_v{V_2D};

    /* Create MMAs */
    TiledMMAQK mma_qk{};
    TiledMMAPV mma_pv{};
    // "Without accumulation" variant of the QK MMA: elides the accumulator read
    // on the first D-tile so tSrS is initialized without a separate clear().
    auto mma_qk_without_acc = mma_qk.without_acc();

    /* Slice TiledCopy/TiledMMA operations down to to work-item level */
    auto thr_copy_q = copy_q.get_slice(thr_id);
    auto thr_copy_k = copy_k.get_slice(thr_id);
    auto thr_copy_v = copy_v.get_slice(thr_id);
    auto thr_mma_qk = mma_qk.get_slice(thr_id);
    auto thr_mma_pv = mma_pv.get_slice(thr_id);

    /* Partition coordinate tensors for copy */
    auto tQgQ = thr_copy_q.partition_S(gQ);                // (atom_val,q',d',D)
    auto tKgK = thr_copy_k.partition_S(gK);                // (atom_val,k',d',K,D)
    auto tVgV = thr_copy_v.partition_S(gV_split);          // (atom_val,v',k',VV,K)

    /* Create register fragments for MMA and copies */
    auto tQrQ = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0));
    [[maybe_unused]] auto tSrQ = thr_mma_qk.partition_sg_fragment_A(gQ(_,_,0));
    static_assert(decltype(size(typename decltype(tQrQ)::layout_type{}))::value
              == decltype(size(typename decltype(tSrQ)::layout_type{}))::value,
            "Q copy and MMA fragments must have the same size");
    std::array<decltype(tSrQ), StreamQ ? 1 : DTiles> tSrQ_arr;

    auto tKrK = thr_copy_k.partition_sg_fragment_D(gK(_,_,0,0));
    using MmaOperandK = decltype(thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0)));
    constexpr bool kShareKOperand = kPreconvertedKv
        && fmha_has_same_layout<decltype(tKrK), MmaOperandK>;
    using FullDLayoutK = decltype(thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0)).tv_layout());
    using FullLayoutK  = typename MmaOperandK::layout_type;
    constexpr int kAtomsPerDK  = decltype(size<2>(FullLayoutK{}))::value;
    constexpr int kStrideK     = decltype(stride<2>(FullLayoutK{}))::value;
    constexpr int kSliceElemsK = decltype(size(take<0,2>(FullLayoutK{})))::value;

    constexpr bool kStreamF8K = F8kvF16mma && kIsDecodeTile && !BlockScale && !kWideBGemmQK
        && !kShareKOperand && (kStrideK == kSliceElemsK)
        && (((BLK_K >= 512) && (SG_K >= 64))
            || (BLK_K >= 256 && SG_Q >= 16 && BLK_V >= 128));
    auto tSrK = [&]() {
      if constexpr (kStreamF8K) {
        return make_tensor<typename MmaOperandK::value_type>(take<0,2>(FullLayoutK{}));
      } else {
        return fmha_make_mma_operand<kShareKOperand>(tKrK, thr_mma_qk.partition_sg_fragment_B(gK(_,_,0,0)));
      }
    }();
    Tensor cK_mma = make_identity_tensor(select<1,2>(TileShapeQK{}));
    auto tScK = thr_mma_qk.partition_B(cK_mma);

    auto tSrS = thr_mma_qk.partition_sg_fragment_C(cP);
    auto tArP = thr_mma_pv.partition_sg_fragment_A(cP);

    auto tVrV = thr_copy_v.partition_sg_fragment_D(gV_split(_,_,0,0));
    using MmaOperandV = decltype(thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0)));
    // V uses the base copy. Share storage only when its actual gV_split partition matches;
    // otherwise the FP16 load is relaid out into a separate MMA fragment.
    constexpr bool kShareVOperand = kPreconvertedKv
        && fmha_has_same_layout<decltype(tVrV), MmaOperandV>;
    using FullDLayoutV = decltype(thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0)).tv_layout());
    using FullLayoutV  = typename MmaOperandV::layout_type;
    constexpr int kAtomsPerKV  = decltype(size<2>(FullLayoutV{}))::value;
    constexpr int kStrideV     = decltype(stride<2>(FullLayoutV{}))::value;
    constexpr int kSliceElemsV = decltype(size(take<0,2>(FullLayoutV{})))::value;

    constexpr bool kClampPagedTailV = MaskInvalidV && PagedKV && AllowVHeightClamp
        && !AlignedHeadWindow && !BlockScale && is_void_v<TiledCopyV_>
        && (sizeof_bits_v<typename TensorV::element_type> >= 8)
        && (decltype(TiledCopyV::get_y_mode())::value == 1)
        && !TiledCopyV::nontrivial_tiled_strides;
    constexpr bool kSoftwareMaskV = MaskInvalidV && !kClampPagedTailV;

    constexpr bool kStreamF8V = F8kvF16mma && kIsDecodeTile && !BlockScale && !kSoftwareMaskV
        && !kShareVOperand && !(Stages == 1 && ATOM_K == 1 && BLK_V <= 64)
        && (kStrideV == kSliceElemsV)
        && (((BLK_K >= 512) && (SG_K * BLK_V >= 8192))
            || (BLK_K >= 256 && SG_Q >= 16 && BLK_V >= 128));
    auto tArV = [&]() {
      if constexpr (kStreamF8V) {
        return make_tensor<typename MmaOperandV::value_type>(take<0,2>(FullLayoutV{}));
      } else {
        return fmha_make_mma_operand<kShareVOperand>(tVrV, thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0)));
      }
    }();
    // kSoftwareMaskV zeroes the V rows at or past seq_len, which only the last KV block holds;
    // the last block always runs the masked-block body, so only that body calls reorder_v.
    // Not for head size <= 128: there the direct masked-V path makes paged varlen FP8 decode return
    // garbage for sequences after the first (icpx 2026.3 / IGC 2.39); the staged path is exact.
    constexpr bool kDirectMaskV8 = kMaxHeadSizeQK > 128 && kSoftwareMaskV && !kStreamF8V
        && sizeof_bits_v<typename decltype(tVrV)::value_type> == 8
        && fmha_has_same_layout<decltype(tVrV), MmaOperandV>;
    auto mask_v_words = [&](auto& src_v, auto& dst_words, int logical_block, int vtile) {
      auto thread_coords = thr_copy_v.partition_D(gV_split(_,_,vtile,logical_block));
      using VLoadElement = typename std::remove_reference_t<decltype(src_v)>::value_type;
      constexpr int bits = sizeof_bits_v<VLoadElement>;
      static_assert(bits == 8 || bits == 16);
      constexpr int values_per_word = 32 / bits;
      auto words_src = recast<uint32_t>(make_tensor(src_v.data(), src_v.layout()));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < words_src.size(); ++i) {
        uint32_t mask = 0;
        CUTLASS_PRAGMA_UNROLL
        for (int value = 0; value < values_per_word; ++value) {
          // Build the lane mask arithmetically: a conditional `mask |=` here hangs paged BF16
          // decode when built with icpx 2026.3 + IGC 2.39, and per-element selects hang FP4.
          uint32_t const valid = uint32_t(int(get<1>(thread_coords(values_per_word * i + value))) < seq_len);
          mask |= ((uint32_t(0) - valid) & ((uint32_t(1) << bits) - 1)) << (bits * value);
        }
        dst_words(i) = words_src(i) & mask;
      }
    };
    auto mask_v_frag = [&](auto& src_v, int logical_block, int vtile) {
      auto words_dst = recast<uint32_t>(make_tensor(tArV.data(), src_v.layout()));
      mask_v_words(src_v, words_dst, logical_block, vtile);
    };
    auto reorder_v_frag = [&](auto& src_v, int logical_block, int vtile) {
      if constexpr (kSoftwareMaskV) {
        if ((logical_block + 1) * BLK_K > seq_len) {
          auto thread_coords = thr_copy_v.partition_D(gV_split(_,_,vtile,logical_block));
          using VLoadElement = typename std::remove_reference_t<decltype(src_v)>::value_type;
          constexpr int bits = sizeof_bits_v<VLoadElement>;
          static_assert(bits == 8 || bits == 16);
          using VRaw = uint_bit_t<bits>;
          constexpr int kVals = decltype(size(tVrV.tensor()))::value;
          // Same element type and register order in the copy and MMA fragments: mask the load
          // fragment in place, then the reorder is a plain copy (or none when the two share storage).
          // 16-bit only: IGC keeps 8-bit vectors one byte per word, so a byte mask costs repacking.
          using CoordLayout = decltype(thread_coords.layout());
          constexpr bool kFusedMask = bits == 16 && fmha_has_same_layout<decltype(tVrV), decltype(tArV)>
              && is_same_v<decltype(coalesce(tVrV.tensor().layout())), Layout<Int<kVals>, _1>>
              && is_same_v<decltype(coalesce(tArV.tensor().layout())), Layout<Int<kVals>, _1>>
              && detail::pair_mask_grfs<VRaw, kVals> != 0
              && detail::value_pairs_share_row<CoordLayout>(std::make_index_sequence<kVals / 2>{});
          if constexpr (kDirectMaskV8) {
            mask_v_frag(src_v, logical_block, vtile);
          } else if constexpr (kFusedMask) {
            using Vec = intel::vector_t<VRaw, kVals>;
            Vec v;
            std::memcpy(&v, raw_pointer_cast(src_v.data()), sizeof(Vec));
            intel::vector_t<VRaw, kVals / 2> m;
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kVals / 2; ++j) {
              m[j] = VRaw(VRaw(0) - VRaw(int(get<1>(thread_coords(2 * j))) < seq_len));
            }
            detail::apply_pair_mask<VRaw, kVals>(v, m);
            std::memcpy(raw_pointer_cast(src_v.data()), &v, sizeof(Vec));
            fmha_reorder_operand<kShareVOperand>(src_v, tArV);
          } else {
            // Matching operands share the load storage, so mask that storage in place.
            // Other layouts retain a separate masked fragment for the register reorder.
            // Define whole packed words before the native register reorder.
            auto words = recast<uint32_t>(make_tensor(src_v.data(), src_v.layout()));
            auto masked_words = [&]() {
              if constexpr (kShareVOperand) {
                return make_tensor(words.data(), words.layout());
              } else {
                return make_fragment_like(words);
              }
            }();
            mask_v_words(src_v, masked_words, logical_block, vtile);
            if constexpr (!kShareVOperand) {
              auto masked = make_subgroup_tensor(recast<VLoadElement>(masked_words), src_v.tv_layout());
              reorder(masked, tArV);
            }
          }
        } else if constexpr (!kStreamF8V) {
          fmha_reorder_operand<kShareVOperand>(src_v, tArV);
        }
      } else if constexpr (!kStreamF8V) {
        fmha_reorder_operand<kShareVOperand>(src_v, tArV);
      }
    };
    auto reorder_v = [&](int logical_block, int vtile) {
      reorder_v_frag(tVrV, logical_block, vtile);
    };

    /* Create TiledCopy objects for prefetches */
    // Each prefetch piece has its own group of subgroups: those whose K/V slices it holds.
    constexpr int PrefetchPieceSGs = SGPerWG::value / kPrefetchPieces;
    constexpr int RegularKVPrefetchSGs = cute::bit_floor(static_cast<unsigned>(PrefetchPieceSGs));
    constexpr int RegularKVPrefetchThreads = RegularKVPrefetchSGs * intel::sg_size;
    // make_block_2d_prefetch currently requires every SG to execute the same
    // instruction stream. No low-cost way has been found to make different SGs
    // behave differently: both predicates and branches add measurable overhead.
    // Duplicate prefetches are correct and inexpensive in practice, and the
    // duplicate sends improve prefetch timing or cache residency. Therefore,
    // Kernels with non-power-of-two SG counts let the extra SGs reuse existing
    // slices by default. Current prefill kernels use power-of-two SG counts (8,
    // 16, or 32), so they stay on the regular path. If a future prefill tile
    // uses a non-power-of-two SG count, evaluate its performance before relying
    // on this default.
    constexpr bool kUseDuplicatePrefetch = RegularKVPrefetchSGs != PrefetchPieceSGs;
    int prefetch_thr_id = thr_id;
    if constexpr (kPrefetchPieces > 1) {
      prefetch_thr_id %= PrefetchPieceSGs * intel::sg_size;
    }
    if constexpr (kUseDuplicatePrefetch) {
      prefetch_thr_id %= RegularKVPrefetchThreads;
    }
    auto prefetch_k = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_k, K_2D);
    auto prefetch_v = make_block_2d_prefetch<RegularKVPrefetchSGs>(tile_shape_v_prefetch, V_2D);

    /* Partition global tensors for prefetch */
    auto pKgK = prefetch_k.get_slice(prefetch_thr_id).partition_S(gK_prefetch);
    auto pVgV = prefetch_v.get_slice(prefetch_thr_id).partition_S(gV_prefetch);
    const auto subgroup_id = thr_id / intel::sg_size;

    using ScaleCopyQK = void;
    using ScaleCopyPV = void;
    auto scale_context_qk = [&]() {
      if constexpr (BlockScale) {
        auto scale_copy_Q = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleQ, SG_Q, SG_QK_D, GROUP_K>(
                                                      scaleQ, 0, 0, size<4>(tKgK));
        auto scale_copy_K = cutlass::gemm::collective::make_scaled_copy<ScaleCopyQK, ElementScaleK, SG_K, SG_QK_D, GROUP_K>(
                                                      scaleK, 0, 0, size<4>(tKgK));
        auto scale_prefetch_Q = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_Q)), SG_Q, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_Q), 0, l_coord, size<4>(tKgK));
        auto scale_prefetch_K = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_K)), SG_K, SG_QK_D, GROUP_K>(
                                                      get<0>(scale_copy_K), 0, l_coord, size<4>(tKgK));
        auto scale_offsets_qk = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tSrQ.shape()))::value,
                                                      decltype(size<1>(tSrK.shape()))::value,
                                                      decltype(size<2>(tSrK.shape()))::value,
                                                      MMA_QK_D, GROUP_K,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_Q))>::BlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_K))>::BlockShape>();
        return cute::make_tuple(scale_copy_Q, scale_copy_K, scale_prefetch_Q, scale_prefetch_K, scale_offsets_qk);
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scale_context_pv = [&]() {
      if constexpr (BlockScale) {
        using ScalePCopyTraits = cutlass::gemm::collective::ScaleCopyTraits<
            ElementScaleV, cute::ceil_div(SG_PV_D, GROUP_K), SG_P>;
        using ScalePCopy = typename ScalePCopyTraits::Type;
        using ScalePBlockShape = typename decltype(make_block_2d_copy(ScalePCopy{}, scaleV))::BlockShape;
        auto scale_copy_V = cutlass::gemm::collective::make_scaled_copy<ScaleCopyPV, ElementScaleV, SG_V, SG_PV_D, GROUP_K>(
                                                      scaleV, 0, 0, blk_k1);
        auto scale_prefetch_V = cutlass::gemm::collective::make_scaled_prefetch<decltype(get<0>(scale_copy_V)), SG_V, SG_PV_D, GROUP_K>(
                                                      get<0>(scale_copy_V), 0, l_coord, blk_k1);
        auto scale_offsets_pv = cutlass::gemm::collective::make_scaled_offsets<
                                                      decltype(size<1>(tArP.shape()))::value,
                                                      decltype(size<1>(tArV.shape()))::value,
                                                      decltype(size<2>(tArV.shape()))::value,
                                                      MMA_PV_D, GROUP_K,
                                                      ScalePBlockShape,
                                                      typename cute::remove_cvref_t<decltype(get<0>(scale_copy_V))>::BlockShape>();
        return cute::make_tuple(scale_copy_V, scale_prefetch_V, scale_offsets_pv);
      } else {
        return cute::tuple<>{};
      }
    }();

    // ------
    // Kernel
    // ------

    /* Initialization steps for first block: Q/K prefetch, O init */
    /* TODO: limit D prefetch for large head size, and reorder K prefetches */
    constexpr int kv_stride = get<1>(TileShapeQK{});
    auto k_seq_delta = [](auto rows) { return make_coord(rows, _0{}); };
    auto v_seq_delta = [](auto rows) { return make_coord(_0{}, rows); };

    int const* seq_pages = nullptr;
    if constexpr (PagedKV) {
      if (params.ptr_page_table != nullptr) {
        seq_pages = params.ptr_page_table + static_cast<int64_t>(l_coord) * params.max_pages_per_seq;
      }
    }
    int const last_tile = cute::max(cute::max(total_blk, prefetch_k1) - 1, 0);
    // Without sub-tile paging a page holds whole tiles, and the lookups work on physical tiles.
    int const tiles_per_page = (PagedKV && !kSubTilePaging) ? int(uint32_t(params.page_size) / BLK_K) : 1;
    int const page_shift = sycl::ctz(tiles_per_page);
    int const tile_in_page_mask = tiles_per_page - 1;
    // First K/V row of this subgroup's slice in a KV tile (the same rows for K and V).
    int const kv_slice_row = int(get<2>(thr_mma_qk.thr_vmnk_)) * SG_K;
    int const page_row_shift = kSubTilePaging ? sycl::ctz(params.page_size) : 0;
    int const page_row_mask = kSubTilePaging ? params.page_size - 1 : 0;
    // Pages up to the one holding seq_len - 1 or the first row of the last tile belong to the sequence.
    int const last_page = !PagedKV ? 0
        : kSubTilePaging ? (cute::max(last_tile * BLK_K, seq_len - 1) >> page_row_shift)
                         : (last_tile >> page_shift);

    auto const tile_sg = get_sub_group();
    // Lane i: this subgroup's slice row in tile base_tile + i, clamped to the sequence's last tile.
    auto slice_rows_by_tile = [&](int base_tile) {
      int const tile_lane = tile_sg.get_local_linear_id();
      return cute::min(base_tile + tile_lane, last_tile) * BLK_K + kv_slice_row;
    };
    auto load_page_ids_by_tile = [&](int base_tile) {
      int page;
      if constexpr (kSubTilePaging) {
        page = cute::min(slice_rows_by_tile(base_tile) >> page_row_shift, last_page);
      } else {
        int const tile_lane = tile_sg.get_local_linear_id();
        page = cute::min(base_tile + tile_lane, last_tile) >> page_shift;
      }
      return seq_pages != nullptr ? seq_pages[page] : page;
    };
    // Sub-tile paging resolves row bases; otherwise physical tiles (window_tile_info scales them).
    auto resolve_tile_chunk = [&](int base_tile, int page_ids) {
      if constexpr (kSubTilePaging) {
        return (page_ids << page_row_shift) + (slice_rows_by_tile(base_tile) & page_row_mask) - kv_slice_row;
      } else {
        int const tile_lane = tile_sg.get_local_linear_id();
        return (page_ids << page_shift) | (cute::min(base_tile + tile_lane, last_tile) & tile_in_page_mask);
      }
    };
    auto load_page_ids_by_page = [&](int base_page) {
      int const tile_lane = tile_sg.get_local_linear_id();
      int const page = cute::min(base_page + tile_lane, last_page);
      return seq_pages != nullptr ? seq_pages[page] : page;
    };

    static_assert(Stages >= 1 && Stages + 2 <= intel::sg_size);
    int chunk_base_tile = blk_k0;
    int tile_chunk = 0;
    int first_chunk_page_ids = 0;
    int next_chunk_page_ids = 0;
    if constexpr (PagedKV && kPerTilePageLookup) {
      first_chunk_page_ids = load_page_ids_by_tile(chunk_base_tile);
      next_chunk_page_ids = load_page_ids_by_tile(chunk_base_tile + intel::sg_size);
    }

    auto prepare_q_payloads = [&](int d) {
      if constexpr (BlhdGqa) {
        // A single run is a plain strided surface.
        if (int(get<1>(shape<0>(Q_2D))) == 1) {
          return prepare_payloads(copy_q, tQgQ(_,_,_,d));
        }
        return detail::prepare_blhd_q_payloads(
            copy_q, tQgQ(_,_,_,d),
            int(get<0>(shape<0>(Q_2D))),
            int64_t(get<1>(stride<0>(Q_2D))),
            int(get<1>(shape<0>(Q_2D))) - 1);
      } else {
        return prepare_payloads(copy_q, tQgQ(_,_,_,d));
      }
    };

    [[maybe_unused]] auto prepared_q = [&]() {
      if constexpr (StreamQ) {
        std::array<decltype(prepare_q_payloads(0)), DTiles> payloads;
        CUTLASS_PRAGMA_UNROLL
        for (int d = 0; d < DTiles; d++) {
          payloads[d] = prepare_q_payloads(d);
        }
        return payloads;
      } else {
        return cute::tuple<>{};
      }
    }();

    /* Converts a loaded Q chunk to the MMA layout and type. Quantized Q is scaled by 1 / scale_q
       in fp32 first, then rounded like P (fp32 -> fp16 -> fp8). */
    [[maybe_unused]] float const inv_scale_q = [&]() {
      if constexpr (QuantizeQ && DTiles >= 4) {
        return sycl::group_broadcast(tile_sg, 1.0f / scale_q, 0);
      } else {
        return 1.0f / scale_q;
      }
    }();

    constexpr bool kBroadcastQkScale = !PerTensorScale && !(F8kvF16mma && !BlockScale)
        && cute::is_same_v<typename TiledMMAPV::ValTypeA, cutlass::half_t> && SG_Q >= 32;
    [[maybe_unused]] ElementS const broadcast_qk_scale = [&]() {
      if constexpr (kBroadcastQkScale) {
        return sycl::group_broadcast(tile_sg, ElementS(params.scale), 0);
      } else {
        return ElementS(0);
      }
    }();
    auto convert_q = [&](auto const& src, auto& dst) {
      if constexpr (QuantizeQ) {
        auto src_f32 = make_subgroup_tensor(make_fragment_like<float>(src.tensor()), src.tv_layout());
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < src.size(); i++) {
          src_f32(i) = static_cast<float>(src(i)) * inv_scale_q;
        }
        reorder(src_f32, dst);
      } else {
        reorder(src, dst);
      }
    };

    /* Otherwise preload + reorder Q once; reused across all K iterations.
       For decode with DTiles == 1 without AlignedHeadWindow, defer convert_q so Q and K(0) loads travel in parallel. */
    constexpr bool kDeferConvertQ = kIsDecodeTile && !StreamQ && DTiles == 1 && !AlignedHeadWindow;
    if constexpr (!StreamQ) {
      CUTLASS_PRAGMA_UNROLL
      for (int d = 0; d < DTiles; d++) {
        if constexpr (BlhdGqa) {
          copy(copy_q, prepare_q_payloads(d), tQrQ);
        } else {
          copy(copy_q, tQgQ(_,_,_,d), tQrQ);
        }
        if constexpr (!kDeferConvertQ) {
          convert_q(tQrQ, tSrQ_arr[d]);
          if constexpr (AlignedHeadWindow) {
            // The Q tile has the K window's columns: its first q_shift columns face the previous head's K
            // and lie inside the Q surface, so zero them.
            static_assert(512 / sizeof_bits_v<ElementQ> <= decltype(get<2>(TileShapeQK{}))::value,
                          "Q columns before the head must fall in the first D tile");
            if (d == 0 && head_window.k_shift > 0) {
              using ElementQFrag = typename decltype(tSrQ)::element_type;
              auto tQcQ = thr_mma_qk.partition_A(gQ(_,_,0));
              CUTE_STATIC_ASSERT_V(size(tQcQ) == tSrQ_arr[0].size());
              int const head_col = head_window.q_head_offset;
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < tQcQ.size(); ++i) {
                if (get<1>(tQcQ(i)) < head_col) {
                  tSrQ_arr[0](i) = ElementQFrag(0);
                }
              }
            }
          }
        }
      }
    }

    // Tiles K .. K + Stages + 1 (row bases under sub-tile paging); the next chunk's page ids are loaded 16 tiles ahead
    constexpr int page_chunk_mask = intel::sg_size - 1;
    int const start_tile = blk_k0 < last_tile ? blk_k0 : last_tile;
    int cur_page = PagedKV ? (start_tile >> page_shift) : 0;
    int const start_tile_in_page = start_tile & tile_in_page_mask;
    int remaining_tiles = PagedKV ? (last_tile - start_tile) : 0;
    int const start_page_remaining_tiles = tiles_per_page - 1 - start_tile_in_page;
    int page_remaining_tiles = PagedKV
        ? (start_page_remaining_tiles < remaining_tiles ? start_page_remaining_tiles : remaining_tiles)
        : 0;
    int page_id_chunk = (PagedKV && !kPerTilePageLookup)
        ? load_page_ids_by_page(cur_page & ~page_chunk_mask)
        : 0;
    int cur_tile = (PagedKV && !kPerTilePageLookup)
        ? ((group_broadcast(tile_sg, page_id_chunk, cur_page & page_chunk_mask) << page_shift) + start_tile_in_page)
        : blk_k0;
    auto next_paged_tile = [&]() -> PagedKVTileInfo {
      if constexpr (!PagedKV) {
        return {cur_tile++, kv_stride};
      } else {
        int const prev_tile = cur_tile;
        if (page_remaining_tiles == 0 && remaining_tiles != 0) {
          ++cur_page;
          if ((cur_page & page_chunk_mask) == 0) {
            page_id_chunk = load_page_ids_by_page(cur_page);
          }
          int const page_id = group_broadcast(tile_sg, page_id_chunk, cur_page & page_chunk_mask);
          cur_tile = (page_id << page_shift) - 1;
          page_remaining_tiles = tiles_per_page < remaining_tiles ? tiles_per_page : remaining_tiles;
        }
        int const step = remaining_tiles != 0 ? 1 : 0;
        page_remaining_tiles -= step;
        remaining_tiles -= step;
        cur_tile += step;
        return {prev_tile, (cur_tile - prev_tile) * kv_stride};
      }
    };
    using TileWindowEntry = conditional_t<kPerTilePageLookup, int, PagedKVTileInfo>;
    std::array<TileWindowEntry, kPerTilePageLookup ? (Stages + 2) : (Stages + 1)> kv_tile_window;
    if constexpr (PagedKV) {
      if constexpr (kPerTilePageLookup) {
        tile_chunk = resolve_tile_chunk(chunk_base_tile, first_chunk_page_ids);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages + 1; stage++) {
          kv_tile_window[stage] = group_broadcast(tile_sg, tile_chunk, stage);
        }
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage <= Stages; stage++) {
          kv_tile_window[stage] = next_paged_tile();
        }
      }
    }
    auto window_tile_info = [&](int stage) -> PagedKVTileInfo {
      if constexpr (kSubTilePaging) {
        return PagedKVTileInfo{kv_tile_window[stage], kv_tile_window[stage + 1] - kv_tile_window[stage]};
      } else if constexpr (kPerTilePageLookup) {
        return PagedKVTileInfo{kv_tile_window[stage],
                               (kv_tile_window[stage + 1] - kv_tile_window[stage]) * kv_stride};
      } else {
        return kv_tile_window[stage];
      }
    };
    auto tile_row = [&](PagedKVTileInfo const& info) {
      return kSubTilePaging ? info.base : info.base * kv_stride;
    };
    // First K-scale row of this subgroup's slice.
    auto scale_k_coord = [&](int base) {
      return kSubTilePaging ? base + kv_slice_row : base * BLK_K + kv_slice_row;
    };
    // V-scale group of this subgroup's slice; rows are non-negative, so sub-tile paging divides unsigned.
    auto scale_v_group = [&](int base) {
      int const offset = ((subgroup_id / ATOM_P) % ATOM_PV_D) * SG_PV_D;
      if constexpr (kSubTilePaging) {
        return int(uint32_t(base + offset) / GROUP_K);
      } else {
        return (base * BLK_PV_D + offset) / GROUP_K;
      }
    };
    // Every path advances exactly once per logical K, in order.
    auto advance_tile_window = [&](int K) {
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < int(kv_tile_window.size()) - 1; stage++) {
        kv_tile_window[stage] = kv_tile_window[stage + 1];
      }
      if constexpr (kPerTilePageLookup) {
        int const incoming_tile = K + Stages + 2;
        if (incoming_tile == chunk_base_tile + intel::sg_size) {
          chunk_base_tile = incoming_tile;
          tile_chunk = resolve_tile_chunk(incoming_tile, next_chunk_page_ids);
          next_chunk_page_ids = load_page_ids_by_tile(incoming_tile + intel::sg_size);
        }
        kv_tile_window[Stages + 1] = group_broadcast(tile_sg, tile_chunk, incoming_tile - chunk_base_tile);
      } else {
        kv_tile_window[Stages] = next_paged_tile();
      }
    };

    PagedKVTileInfo initial_tile_info{blk_k0, kv_stride};
    if constexpr (PagedKV) {
      initial_tile_info = window_tile_info(0);
    }

    using PreparedK_t = decltype(prepare_payloads(copy_k, tKgK(_,_,_,0,0)));
    using PreparedV_t = decltype(prepare_payloads(copy_v, tVgV(_,_,_,0,0)));
    std::array<PreparedK_t, DTiles> prepared_k;
    std::array<PreparedV_t, VTiles> prepared_v;
    // A subgroup prefetches the piece that holds its own K/V slice, so they share one row base.
    int const prefetch_piece = kPrefetchPieces > 1 ? kv_slice_row / kSubTilePageRows : 0;
    auto prepared_pk = prepare_payloads(prefetch_k, pKgK(_,_,_,prefetch_piece));
    auto prepared_pv = prepare_payloads(prefetch_v, pVgV(_,_,_,prefetch_piece));
    // Sub-tile paging moves payloads from tile 0 by row bases, which need not be tile aligned.
    int const initial_k = kSubTilePaging ? 0 : initial_tile_info.base;
    CUTLASS_PRAGMA_UNROLL
    for (int D = 0; D < DTiles; D++) {
      prepared_k[D] = prepare_payloads(copy_k, tKgK(_,_,_,initial_k,D));
      if constexpr (kSubTilePaging) {
        prepared_k[D] += k_seq_delta(initial_tile_info.base);
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int VV = 0; VV < VTiles; VV++) {
      prepared_v[VV] = prepare_payloads(copy_v, tVgV(_,_,_,VV,initial_k));
      if constexpr (kSubTilePaging) {
        prepared_v[VV] += v_seq_delta(initial_tile_info.base);
      }
    }

    // Subgroups whose K/V slice starts at or past seq_len have all keys masked to -inf
    // on the final partial tile; skipping that tile avoids reading out-of-range paged rows.
    // Only applies when multiple subgroups split the K tile (ATOM_K > 1) without block scales.
    constexpr bool kSkipTailKV = (ATOM_K > 1) && !BlockScale;

    constexpr bool kCanClampPagedTail = PagedKV && kIsDecodeTile && !DisableKVPrefetch
        && !AlignedHeadWindow && !BlockScale && !kSoftwareMaskV && (!F8kvF16mma || BLK_K >= 256);
    int const tail_valid_rows = seq_len - (total_blk - 1) * BLK_K;
    bool const tail_is_partial = (tail_valid_rows > 0) && (tail_valid_rows < BLK_K);
    int const prefetch_piece_row0 = kSubTilePaging ? (prefetch_piece * kSubTilePageRows) : 0;
    constexpr int kPrefetchPieceRows = kSubTilePaging ? kSubTilePageRows : BLK_K;
    bool const clamp_tail_prefetch = kCanClampPagedTail && tail_is_partial
        && ((tail_valid_rows - prefetch_piece_row0) > 0)
        && ((tail_valid_rows - prefetch_piece_row0) < kPrefetchPieceRows);

    int const sg_blk_k1 = [&]() {
      if constexpr (kSkipTailKV) {
        return group_broadcast(tile_sg,
            cute::max(blk_k0, cute::min(blk_k1, cute::ceil_div(cute::max(seq_len - kv_slice_row, 0), BLK_K))), 0);
      } else {
        return blk_k1;
      }
    }();
    int const pk_blk_k1 = [&]() {
      if constexpr (kSkipTailKV && !DisableKVPrefetch) {
        int const pk_row0 = int(get<0>(pKgK(0, 0, 0, prefetch_piece)))
                          - (AlignedHeadWindow ? head_window.k_row_offset : 0);
        return group_broadcast(tile_sg,
            cute::min(prefetch_k1, cute::ceil_div(cute::max(seq_len - pk_row0, 0), BLK_K)), 0);
      } else {
        return prefetch_k1;
      }
    }();
    int const pv_blk_k1 = [&]() {
      if constexpr (kSkipTailKV && !DisableKVPrefetch && !DisableVPrefetch) {
        int const pv_row0 = int(get<1>(pVgV(0, 0, 0, prefetch_piece)))
                          - (AlignedHeadWindow ? head_window.v_row_offset : 0);
        return group_broadcast(tile_sg,
            cute::min(prefetch_k1, cute::ceil_div(cute::max(seq_len - pv_row0, 0), BLK_K)), 0);
      } else {
        return prefetch_k1;
      }
    }();

    if constexpr (!DisableKVPrefetch) {
      if (blk_k0 < prefetch_k1) {
        int const initial_row = tile_row(initial_tile_info);
        prepared_pk += k_seq_delta(initial_row);
        prepared_pv += v_seq_delta(initial_row);
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          int const logical_k = blk_k0 + stage;
          if (logical_k >= pk_blk_k1) break;
          PagedKVTileInfo tile_info{logical_k, kv_stride};
          if constexpr (PagedKV) {
            tile_info = window_tile_info(stage);
          }
          if constexpr (kCanClampPagedTail) {
            if (clamp_tail_prefetch && logical_k == total_blk - 1) {
              prepared_pk.template set_seq_height_minus_one<0>(tile_row(tile_info) + tail_valid_rows - 1);
            }
          }
          prefetch(prefetch_k, prepared_pk);
          prepared_pk += k_seq_delta(tile_info.physical_row_delta);
        }
        if constexpr (!DisableVPrefetch) {
          CUTLASS_PRAGMA_UNROLL
          for (int stage = 0; stage < Stages; stage++) {
            int const logical_k = blk_k0 + stage;
            if (logical_k >= pv_blk_k1) break;
            PagedKVTileInfo tile_info{logical_k, kv_stride};
            if constexpr (PagedKV) {
              tile_info = window_tile_info(stage);
            }
            if constexpr (kCanClampPagedTail) {
              if (clamp_tail_prefetch && logical_k == total_blk - 1) {
                prepared_pv.template set_seq_height_minus_one<1>(tile_row(tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_v, prepared_pv);
            prepared_pv += v_seq_delta(tile_info.physical_row_delta);
          }
        }
      }
    }

    if (!compute_sg_active) {
      // No Q rows are valid for this subgroup, so its compute range is empty
      if constexpr (!DisableKVPrefetch) {
        if constexpr (CausalMask && InactiveEarlyExit) {
          if (inactive_prefetch != InactivePrefetch::Barrier) {
            // Sub-byte elements have no raw address to load from.
            constexpr bool kCanPace = sizeof_bits_v<typename TensorK::element_type> >= 8;
            bool const paced = kCanPace && inactive_prefetch == InactivePrefetch::Paced;
            int pace_offset = 0;
            for (int K = blk_k0; K < prefetch_k1; K++) {
              if constexpr (kCanPace) {
                // One load in flight, of the tile subgroup 0 prefetched last, chained on the previous one.
                if (paced) {
                  int pace_row = cute::min(K + Stages - 1, last_tile) * kv_stride;
                  if constexpr (PagedKV) {
                    pace_row = tile_row(window_tile_info(Stages - 1)) + (kSubTilePaging ? kv_slice_row : 0);
                  }
                  pace_offset = zero_after_load(
                      reinterpret_cast<uint32_t const*>(&K_2D(pace_row, 0)) + pace_offset);
                }
              }
              int const K_next = K + Stages;
              PagedKVTileInfo prefetch_tile_info{K_next, kv_stride};
              if constexpr (PagedKV) {
                prefetch_tile_info = window_tile_info(Stages);
                advance_tile_window(K);
              }
              if constexpr (!DisableVPrefetch) {
                if constexpr (kSkipTailKV) {
                  if (K_next < pv_blk_k1) {
                    if constexpr (kCanClampPagedTail) {
                      if (clamp_tail_prefetch && K_next == total_blk - 1) {
                        prepared_pv.template set_seq_height_minus_one<1>(
                            tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                      }
                    }
                    prefetch(prefetch_v, prepared_pv);
                  }
                } else {
                  if constexpr (kCanClampPagedTail) {
                    if (clamp_tail_prefetch && K_next == total_blk - 1) {
                      prepared_pv.template set_seq_height_minus_one<1>(
                          tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                    }
                  }
                  prefetch(prefetch_v, prepared_pv);
                }
                prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
              }
              if constexpr (kSkipTailKV) {
                if (K_next < pk_blk_k1) {
                  if constexpr (kCanClampPagedTail) {
                    if (clamp_tail_prefetch && K_next == total_blk - 1) {
                      prepared_pk.template set_seq_height_minus_one<0>(
                          tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                    }
                  }
                  prefetch(prefetch_k, prepared_pk);
                }
              } else {
                if constexpr (kCanClampPagedTail) {
                  if (clamp_tail_prefetch && K_next == total_blk - 1) {
                    prepared_pk.template set_seq_height_minus_one<0>(
                        tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                  }
                }
                prefetch(prefetch_k, prepared_pk);
              }
              prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
            }
            return;
          }
        }
        for (int K = blk_k0; K < prefetch_k1; K++) {
          barrier_arrive(ScopeWorkgroup);
          int const K_next = K + Stages;
          PagedKVTileInfo prefetch_tile_info{K_next, kv_stride};
          if constexpr (PagedKV) {
            prefetch_tile_info = window_tile_info(Stages);
            advance_tile_window(K);
          }
          if constexpr (!DisableVPrefetch) {
            if constexpr (kSkipTailKV) {
              if (K_next < pv_blk_k1) {
                if constexpr (kCanClampPagedTail) {
                  if (clamp_tail_prefetch && K_next == total_blk - 1) {
                    prepared_pv.template set_seq_height_minus_one<1>(
                        tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                  }
                }
                prefetch(prefetch_v, prepared_pv);
              }
            } else {
              if constexpr (kCanClampPagedTail) {
                if (clamp_tail_prefetch && K_next == total_blk - 1) {
                  prepared_pv.template set_seq_height_minus_one<1>(
                      tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                }
              }
              prefetch(prefetch_v, prepared_pv);
            }
            prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
          }
          if constexpr (kSkipTailKV) {
            if (K_next < pk_blk_k1) {
              if constexpr (kCanClampPagedTail) {
                if (clamp_tail_prefetch && K_next == total_blk - 1) {
                  prepared_pk.template set_seq_height_minus_one<0>(
                      tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                }
              }
              prefetch(prefetch_k, prepared_pk);
            }
          } else {
            if constexpr (kCanClampPagedTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pk.template set_seq_height_minus_one<0>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_k, prepared_pk);
          }
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
          barrier_wait(ScopeWorkgroup);
        }
      }
      return;
    }

    if constexpr (BlockScale) {
      auto& tiled_prefetch_scaleK = get<0>(get<3>(scale_context_qk));
      auto  prefetch_iter_scaleK = get<1>(get<3>(scale_context_qk));

      // Correct Q-scale mapping with prefetch can trigger DEVICE_LOST. As a
      // workaround, disable it for Q tiles up to 32 rows, which covers the
      // observed failures. TODO: Re-enable it after root-causing the issue.
      constexpr bool EnableQScalePrefetch = BLK_Q > 32;
      if constexpr (!F8kvF16mma && EnableQScalePrefetch) {
        const int q_atom = get<1>(thr_mma_qk.thr_vmnk_);
        const int q_coord = q_pos_base + get<0>(blk_qv) * BLK_Q + q_atom * SG_Q;
        auto& tiled_prefetch_scaleQ = get<0>(get<2>(scale_context_qk));
        auto  prefetch_iter_scaleQ = get<1>(get<2>(scale_context_qk));
        prefetch_iter_scaleQ.data().coord_ = {q_coord, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleQ, prefetch_iter_scaleQ(_, _, _, D));
        }
      }

      if constexpr (!DisableKVPrefetch) {
        CUTLASS_PRAGMA_UNROLL
        for (int stage = 0; stage < Stages; stage++) {
          if (blk_k0 + stage >= prefetch_k1) { break; }
          int k_base = blk_k0 + stage;
          if constexpr (PagedKV) {
            k_base = window_tile_info(stage).base;
          }
          const int k_coord = scale_k_coord(k_base);
          prefetch_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
          for (int D = 0; D < DTiles; D++) {
            prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
          }
        }
      }
    }

    /* Preload scaleQ once; reused across all K iterations (BlockScale only).
     * scaleQ depends on (q_coord, l_coord, D) only -- all KV-loop invariants. */
    auto scaleQ_arr_ctx = [&]() {
      if constexpr (BlockScale && !F8kvF16mma) {
        using FragScaleQ_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_qk)))>;
        std::array<FragScaleQ_t, DTiles> arr{};
        auto& tiled_copy_scaleQ = get<0>(get<0>(scale_context_qk));
        auto  copy_iter_scaleQ = get<1>(get<0>(scale_context_qk));
        const int q_atom = get<1>(thr_mma_qk.thr_vmnk_);
        const int q_coord_sc = q_pos_base + get<0>(blk_qv) * BLK_Q + q_atom * SG_Q;
        if constexpr (BlhdGqa) {
          if (gqa_row_pos_div > 1 && gqa_row_pos_mod > 1) {
            constexpr int kScaleBlockW = decltype(size<1>(
                typename cute::remove_cvref_t<decltype(tiled_copy_scaleQ)>::BlockShape{}))::value;
            constexpr int kScaleGroups = cute::ceil_div(SG_QK_D, GROUP_K);
            constexpr int kTraitsSize = decltype(size<0>(arr[0].shape()))::value;
            constexpr int kTraitsNum = decltype(size<1>(arr[0].shape()))::value;
            int const lane = get_sub_group().get_local_linear_id();
            int const scale_rows = int(size<0>(scaleQ));
            int const scale_cols = int(size<1>(scaleQ));
            int const total_packed = gqa_row_pos_div * gqa_row_pos_mod;
            CUTLASS_PRAGMA_UNROLL
            for (int D = 0; D < DTiles; D++) {
              CUTLASS_PRAGMA_UNROLL
              for (int n = 0; n < kTraitsNum; n++) {
                CUTLASS_PRAGMA_UNROLL
                for (int v = 0; v < kTraitsSize; v++) {
                  int const idx = lane + intel::sg_size * v;
                  int const k_grp = D * kScaleGroups + idx / kScaleBlockW;
                  int const row_in_sg = n * kScaleBlockW + (idx % kScaleBlockW);
                  int const m = q_coord_sc + row_in_sg;
                  ElementScaleQ val = ElementScaleQ(0);
                  if (m < total_packed) {
                    int const h = m % gqa_row_pos_div;
                    int const pos = m / gqa_row_pos_div;
                    int const src_row = h * gqa_row_pos_mod + pos;
                    if (src_row < scale_rows && k_grp < scale_cols) {
                      val = scaleQ(src_row, k_grp);
                    }
                  }
                  arr[D](v, n, 0) = val;
                }
              }
            }
            return arr;
          }
        }
        copy_iter_scaleQ.data().coord_ = {q_coord_sc, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          copy(tiled_copy_scaleQ, copy_iter_scaleQ(_, _, _, D), arr[D]);
        }
        return arr;
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scaleK_arr_ctx = [&]() {
      if constexpr (BlockScale) {
        using FragScaleK_t = cute::remove_cvref_t<decltype(get<2>(get<1>(scale_context_qk)))>;
        return std::array<FragScaleK_t, DTiles>{};
      } else {
        return cute::tuple<>{};
      }
    }();

    auto scaleV_arr_ctx = [&]() {
      if constexpr (BlockScale && !FP4Input) {
        using FragScaleV_t = cute::remove_cvref_t<decltype(get<2>(get<0>(scale_context_pv)))>;
        return std::array<FragScaleV_t, VTiles>{};
      } else {
        return cute::tuple<>{};
      }
    }();

    auto load_scale_k = [&](int base) {
      if constexpr (BlockScale) {
        using FragScaleK_t = cute::remove_cvref_t<decltype(get<2>(get<1>(scale_context_qk)))>;
        auto& scale_copy_K_ctx = get<1>(scale_context_qk);
        auto& tiled_copy_scaleK = get<0>(scale_copy_K_ctx);
        auto copy_iter_scaleK = get<1>(scale_copy_K_ctx);
        int const k_coord = scale_k_coord(base);
        copy_iter_scaleK.data().coord_ = {k_coord, 0, l_coord};
        CUTLASS_PRAGMA_UNROLL
        for (int D = 0; D < DTiles; D++) {
          //TODO: remove this workaround after compiler fix the spill issue
          if constexpr (sizeof(FragScaleK_t) >= 2 * sizeof(uint32_t)) {
            FragScaleK_t tmp;
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), tmp);
            auto src_u32 = recast<uint32_t const>(tmp);
            auto dst_u32 = recast<uint32_t>(scaleK_arr_ctx[D]);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < decltype(size(dst_u32))::value; ++i) {
              dst_u32(i) = src_u32(i);
            }
          } else {
            copy(tiled_copy_scaleK, copy_iter_scaleK(_, _, _, D), scaleK_arr_ctx[D]);
          }
        }
      }
    };

    auto load_scale_v = [&](int base) {
      if constexpr (BlockScale && !FP4Input) {
        static_assert(!kSubTilePaging || BLK_PV_D == BLK_K, "V scales share the K row bases");
        auto& scale_copy_V_ctx = get<0>(scale_context_pv);
        auto& tiled_copy_scaleV = get<0>(scale_copy_V_ctx);
        auto copy_iter_scaleV = get<1>(scale_copy_V_ctx);
        int const kv_group = scale_v_group(base);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          int const v_coord = get<1>(blk_qv) * VTiles * BLK_V
                            + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          copy_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
          copy(tiled_copy_scaleV, copy_iter_scaleV(_, _, _, 0), scaleV_arr_ctx[VV]);
        }
      }
    };

    if constexpr (preload_scale_k) {
      if (blk_k0 < blk_k1) {
        load_scale_k(initial_tile_info.base);
      }
    }
    clear(tArA);
    fill(tA_max, cutlass::platform::numeric_limits<ElementA>::lowest());
    clear(tA_sum);

    // Preload next-tile FP8 K across iterations on mixed-precision decode tiles
    constexpr bool kPreloadF8K =
        F8kvF16mma && !BlockScale && kIsDecodeTile && DTiles == 1 && !StreamQ
        && is_void_v<TiledCopyK_> && (kMaxHeadSizeQK == 128)
        && is_same_v<typename TensorK::element_type, cutlass::float_e4m3_t>
        && is_same_v<typename TiledMMAQK::ValTypeB, cutlass::half_t>
        && !DisableKVPrefetch
        && (SG_Q == 8)
        && ((BLK_K == 32 && ATOM_K == 1 && BLK_V == 128)
            || (BLK_K == 64 && (SGPerWG::value <= 8 || BLK_V == 64))
            || (BLK_K == 128 && SGPerWG::value <= 16 && (!kSoftwareMaskV || SGPerWG::value >= 16))
            || (BLK_K == 256 && SGPerWG::value <= 16));
    // Zero-SLM (ATOM_K == 1) tiles have small K fragments and no SLM reduction barrier,
    // so issuing K[next] right after GEMM 1 hides its latency behind both softmax and GEMM 2.
    constexpr bool kPreloadF8KEarly = kPreloadF8K && (ATOM_K == 1);
    constexpr bool preload_k_op = kWideBGemmQK || kPreloadF8K;
    constexpr int kWideBitsK = []() {
      if constexpr (kPreloadF8K) {
        return decltype(size<1>(typename TiledCopyK::Copy_Atom::ValLayoutDst{}))::value
               * sizeof_bits_v<typename decltype(tKrK)::element_type>;
      } else {
        return 0;
      }
    }();

    if constexpr (preload_k_op) {
      if (blk_k0 < sg_blk_k1) {
        copy(copy_k, prepared_k[0], tKrK);
        prepared_k[0] += k_seq_delta(initial_tile_info.physical_row_delta);
      }
    }
    if constexpr (kDeferConvertQ) {
      convert_q(tQrQ, tSrQ_arr[0]);
    }

    /* Remainder-tile detection is loop-invariant; hoist out of the per-K body. */
    bool const check_remainder_k = (seq_len % get<1>(TileShapeQK{}) != 0);

    // In decode tiles, fold Q*K scale into params.scale once outside the K loop.
    [[maybe_unused]] ElementS const hoisted_qk_scale = [&]() {
      if constexpr (kIsDecodeTile) {
        if constexpr (PerTensorScale) {
          return params.scale * ElementS(scale_q) * ElementS(scale_k);
        } else if constexpr (F8kvF16mma && !BlockScale) {
          return params.scale * ElementS(scale_k);
        } else if constexpr (kBroadcastQkScale) {
          return broadcast_qk_scale;
        }
      }
      return params.scale;
    }();

    // With one stage, shared KV needs GEMM 2's latency between the K prefetch and the next K load.
    bool const stagger_k = preload_k_op && Stages == 1 && kv_shared_across_wgs;

    constexpr bool preload_v = (cute::is_any_of_v<ElementQ, cutlass::float_e4m3_t, cutlass::float_e5m2_t>
                                || QuantizeQ
                                || PreloadDecodeV
                                || (Stages == 1 && F8kvF16mma && ATOM_K == 1))
                            && BLK_V <= 64
                            && !(kIsDecodeTile && PerTensorScale && !QuantizeQ && !BlockScale
                                 && DTiles == 1
                                 && kMaxHeadSizeQK == 128
                                 && ((BLK_V == 64 && SG_Q == 16)
                                     || (BLK_V <= 64 && VTiles == 1 && ATOM_K >= 8)))
                            && (StreamQ || SG_Q * kMaxHeadSizeQK < 8 * 512);

    // Defer V reorder/conversion out of preload_v in decode so copy_v overlaps softmax + rescale
    constexpr bool kDeferPreloadVReorder = kIsDecodeTile
                                        && preload_v && !kShareVOperand && !BlockScale;

    constexpr bool kDecodePreloadVBase = kIsDecodeTile && DTiles == 1
                                      && (!BlhdGqa || BLK_K < 256 || BLK_Q >= 24
                                          || (PerTensorScale && !QuantizeQ && !BlockScale))
                                      && (!kSoftwareMaskV || (F8kvF16mma && BlockScale));

    // Decode tiles that issue V loads right after K loads
    constexpr bool fp8_preload_v = kIsDecodeTile && DTiles == 1
                                && PerTensorScale && !QuantizeQ && !BlockScale
                                && !preload_v && kMaxHeadSizeQK == 128
                                && !(SG_K >= 64 && SG_Q >= 16 && BLK_V > 64)
                                && (BLK_Q == 8 || BLK_Q == 16 || BLK_Q == 24 || BLK_Q == 32 || BLK_Q == 40
                                    || BLK_Q == 48
                                    || (BLK_Q == 64 && (BLK_K == 64 || BLK_K == 128 || BLK_K == 256)));

    constexpr bool bf16_preload_v = kDecodePreloadVBase && !F8kvF16mma && !PerTensorScale && !BlockScale
                                 && !preload_v && kMaxHeadSizeQK == 128
                                 && sizeof_bits_v<typename TensorK::element_type> == 16
                                 && BLK_Q == 8 && BLK_V == 64 && VTiles == 1
                                 && ATOM_K == 8 && SG_K <= 32;

    // Mixed-precision (8-bit KV on 16-bit MMA) decode tiles
    constexpr bool mixed_preload_v = (kDecodePreloadVBase && F8kvF16mma && !preload_v
                                   && !(SG_Q >= 16 && BLK_K >= 256 && BLK_V >= 128)
                                   && ((BLK_Q == 8 && (BLK_K >= 256 || (BLK_K == 128 && BLK_V == 64)))
                                       || (BLK_Q == 16 && ((BLK_K == 64 && VTiles == 1) || BLK_K >= 128))
                                       || (BLK_Q == 32 && ((BLK_K == 64 && VTiles == 1) || BLK_K >= 128))
                                       || (BLK_Q == 40 && BLK_K >= 64)
                                       || (BLK_Q == 64 && (BLK_K == 128 || BLK_K == 256))))
                                  || fp8_preload_v || bf16_preload_v;

    cute::conditional_t<mixed_preload_v, std::array<decltype(tVrV), VTiles>, cute::tuple<>> tVrV_blk;

    // Guard unmasked prefetch_k on smaller mixed_preload_v decode tiles to skip OOB tails and keep it ahead of GEMM 2.
    constexpr bool kGuardUnmaskedPrefetchK =
        kSkipTailKV && mixed_preload_v && !(BLK_K >= 256 && ATOM_Q * ATOM_K >= 32);

    // When KV prefetch is disabled and either ATOM_Q == 1 or F8kvF16mma Q16xKV>=256,
    // subgroups have no cross-SG mainloop dependency so WG barriers are unnecessary.
    constexpr bool kEffectiveSubgroupBarrier = SubgroupBarrier
        || (DisableKVPrefetch && (ATOM_Q == 1 || (F8kvF16mma && BLK_Q == 16 && BLK_K >= 256)));

    /* Main loop body */
    auto mainloop_body = [&](auto is_masked_block, auto clamp_tail_tag, int K,
                 PagedKVTileInfo const& tile_info,
                 PagedKVTileInfo const& next_tile_info,
                 PagedKVTileInfo const& prefetch_tile_info) {
      constexpr bool IsMaskedBlock = decltype(is_masked_block)::value;
      constexpr bool ClampTail = decltype(clamp_tail_tag)::value;
      /* Split barrier to keep threads together */
      constexpr auto barrier_scope = (kEffectiveSubgroupBarrier || (CausalMask && IsMaskedBlock && ATOM_Q > 1))
                                   ? ScopeSubgroup : ScopeWorkgroup;
      barrier_arrive(barrier_scope);

      int const k_base = tile_info.base;
      int const K_next = K + Stages;
      if constexpr (!DisableKVPrefetch && !DisableVPrefetch) {
        if constexpr (kSkipTailKV && (IsMaskedBlock || ClampTail)) {
          if (K_next < pv_blk_k1) {
            if constexpr (kCanClampPagedTail && ClampTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pv.template set_seq_height_minus_one<1>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_v, prepared_pv);
          }
        } else {
          if constexpr (kCanClampPagedTail && ClampTail) {
            if (clamp_tail_prefetch && K_next == total_blk - 1) {
              prepared_pv.template set_seq_height_minus_one<1>(
                  tile_row(prefetch_tile_info) + tail_valid_rows - 1);
            }
          }
          prefetch(prefetch_v, prepared_pv);
        }
        prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
      }
      if constexpr (!DisableKVPrefetch) {
        if (stagger_k) {
          if constexpr (kSkipTailKV && (IsMaskedBlock || ClampTail)) {
            if (K_next < pk_blk_k1) {
              if constexpr (kCanClampPagedTail && ClampTail) {
                if (clamp_tail_prefetch && K_next == total_blk - 1) {
                  prepared_pk.template set_seq_height_minus_one<0>(
                      tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                }
              }
              prefetch(prefetch_k, prepared_pk);
            }
          } else {
            if constexpr (kCanClampPagedTail && ClampTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pk.template set_seq_height_minus_one<0>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_k, prepared_pk);
          }
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        }
      }

      // V-scale is consumed only in GEMM 2, so loading it here hides the latency
      // behind GEMM 1 + softmax without carrying the fragment across the back edge.
      load_scale_v(k_base);

      auto clamp_tail_v_payload = [&](auto& pv) {
        if constexpr (IsMaskedBlock && kClampPagedTailV) {
          if (tail_is_partial && K == total_blk - 1) {
            int const slice_valid = cute::min(tail_valid_rows - kv_slice_row, SG_K);
            int const height_minus_one = group_broadcast(
                tile_sg, tile_row(tile_info) + kv_slice_row + slice_valid - 1, 0);
            pv.template set_seq_height_minus_one<1>(height_minus_one);
          }
        }
      };

      /* GEMM 1: S = K * Q */
      CUTLASS_PRAGMA_UNROLL
      for (int D = 0; D < DTiles; D++) {
        if constexpr (!preload_k_op) {
          copy(copy_k, prepared_k[D], tKrK);
        }
        if constexpr (mixed_preload_v) {
          CUTLASS_PRAGMA_UNROLL
          for (int VV = 0; VV < VTiles; VV++) {
            clamp_tail_v_payload(prepared_v[VV]);
            copy(copy_v, prepared_v[VV], tVrV_blk[VV]);
            prepared_v[VV] += v_seq_delta(tile_info.physical_row_delta);
          }
        }
        if constexpr (StreamQ) {
          copy(copy_q, prepared_q[D], tQrQ);
        }
        if constexpr (!preload_k_op) {
          prepared_k[D] += k_seq_delta(tile_info.physical_row_delta);
        }
        if constexpr (!kWideBGemmQK && !kStreamF8K) {
          if constexpr (kPreloadF8K) {
            cute::reorder<kWideBitsK>(tKrK, tSrK);
          } else {
            fmha_reorder_operand<kShareKOperand>(tKrK, tSrK);
          }
        }
        if constexpr (StreamQ) {
          convert_q(tQrQ, tSrQ_arr[0]);
        }
        auto& tSrQ_D = tSrQ_arr[StreamQ ? 0 : D];

        if constexpr (BlockScale) {
          if constexpr (sizeof_bits_v<ElementQ> <= 8) {
            static_assert(SG_QK_D >= 32, "Intel Xe blockscaled MMA requires SG_QK_D to be at least 32.");
            static_assert(SG_PV_D >= 32, "Intel Xe blockscaled MMA requires SG_PV_D to be at least 32.");
          }

          static_assert(SG_Q == SG_P && SG_K == SG_PV_D && BLK_P == BLK_Q);

          auto [gemm_qm_offsets, gemm_kn_offsets, gemm_qk_offsets, gemm_kk_offsets] = get<4>(scale_context_qk);

          if constexpr (kWideBGemmQK) {
            auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
            using scaleQSize = decltype(size(fragment_scaleQ_d));
            auto& fragment_scaleK = scaleK_arr_ctx[D];
            using scaleKSize = decltype(size(fragment_scaleK));

            auto sfa_vec = recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d);
            auto sfb_vec = recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK);
            // Structured bindings are not lambda-capturable in C++17; index the tuple instead.
            auto const& qk_offsets = get<4>(scale_context_qk);
            for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
              constexpr int KAtom = decltype(k)::value;
              gemm_qk_wide_b_scaled<KAtom == 0, KAtom>(
                  tSrQ_D(_,_,k), tKrK, tSrS, sfa_vec[0], sfb_vec[0],
                  get<0>(qk_offsets), get<1>(qk_offsets),
                  get<2>(qk_offsets), get<3>(qk_offsets));
            });
          } else {
            auto& fragment_scaleK = scaleK_arr_ctx[D];
            using scaleKSize = decltype(size(fragment_scaleK));
            using ScaleQViewLayout = Layout<Shape<_1, decltype(size<1>(tSrQ.shape())), _1>, Stride<_1, _0, _0>>;
            auto scaleQ_view = [&]() {
              if constexpr (F8kvF16mma) {
                return make_tensor<XeBdpasNullScale>(ScaleQViewLayout{});
              } else {
                auto& fragment_scaleQ_d = scaleQ_arr_ctx[D];
                using scaleQSize = decltype(size(fragment_scaleQ_d));
                return make_tensor(recast<intel::vector_t<ElementScaleQ, scaleQSize::value>>(fragment_scaleQ_d).data(),
                                   ScaleQViewLayout{});
              }
            }();
            Tensor scaleK_view = make_tensor(recast<intel::vector_t<ElementScaleK, scaleKSize::value>>(fragment_scaleK).data(),
                                             make_layout(Shape<_1, decltype(size<1>(tSrK.shape())), _1>{}, Stride<_1, _0, _0>{}));

            auto zipped_q = make_zip_tensor(tSrQ_D, scaleQ_view, gemm_qm_offsets, gemm_qk_offsets);
            auto zipped_k = make_zip_tensor(tSrK, scaleK_view, gemm_kn_offsets, gemm_kk_offsets);

            if (D == 0) {
              cute::gemm(mma_qk_without_acc, zipped_q, zipped_k, tSrS);
            } else {
              cute::gemm(mma_qk, zipped_q, zipped_k, tSrS);
            }
          }
        } else {
          if constexpr (kWideBGemmQK) {
            for_each(make_seq<kAtomsPerD>{}, [&](auto k) {
              constexpr int KAtom = decltype(k)::value;
              gemm_qk_wide_b<KAtom == 0, KAtom>(tSrQ_D(_,_,k), tKrK, tSrS);
            });
          } else {
            if constexpr (kStreamF8K) {
              auto tSrK_buf1 = make_tensor<typename MmaOperandK::value_type>(take<0,2>(FullLayoutK{}));
              for_each(make_seq<kAtomsPerDK>{}, [&](auto k_tag) {
                constexpr int k = decltype(k_tag)::value;
                auto& dst_k = (k % 2 == 0) ? tSrK : tSrK_buf1;
                constexpr int k_lo = k * kStrideK;
                cute::reorder_slice<k_lo, k_lo + kSliceElemsK, kWideBitsK>(tKrK, dst_k, FullDLayoutK{});
                if (D == 0 && k == 0) {
                  cute::gemm(mma_qk_without_acc, tSrQ_D(_, _, k), dst_k, tSrS);
                } else {
                  cute::gemm(mma_qk, tSrQ_D(_, _, k), dst_k, tSrS);
                }
              });
            } else if (D == 0) {
              cute::gemm(mma_qk_without_acc, tSrQ_D(_, _, 0), tSrK(_, _, 0), tSrS);
              CUTLASS_PRAGMA_UNROLL
              for (int k = 1; k < kAtomsPerD; k++) {
                cute::gemm(mma_qk, tSrQ_D(_, _, k), tSrK(_, _, k), tSrS);
              }
            } else {
              cute::gemm(mma_qk, tSrQ_D, tSrK, tSrS);
            }
          }
        }
      }

      if constexpr (kPreloadF8KEarly) {
        if (!IsMaskedBlock || K + 1 < sg_blk_k1) {
          copy(copy_k, prepared_k[0], tKrK);
          prepared_k[0] += k_seq_delta(next_tile_info.physical_row_delta);
        }
      }

      if constexpr (PagedKV) {
        advance_tile_window(K);
      }

      if constexpr (!DisableKVPrefetch) {
        if (!stagger_k) {
          if constexpr (kSkipTailKV && (IsMaskedBlock || ClampTail || kGuardUnmaskedPrefetchK)) {
            if (K_next < pk_blk_k1) {
              if constexpr (kCanClampPagedTail && ClampTail) {
                if (clamp_tail_prefetch && K_next == total_blk - 1) {
                  prepared_pk.template set_seq_height_minus_one<0>(
                      tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                }
              }
              prefetch(prefetch_k, prepared_pk);
            }
          } else {
            if constexpr (kCanClampPagedTail && ClampTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pk.template set_seq_height_minus_one<0>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_k, prepared_pk);
          }
          prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        }
      }

      // Prefetch V scale
      if constexpr (BlockScale && !DisableKVPrefetch) {
        auto& scale_prefetch_V_ctx = get<1>(scale_context_pv);
        auto& tiled_prefetch_scaleV = get<0>(scale_prefetch_V_ctx);
        auto  prefetch_iter_scaleV = get<1>(scale_prefetch_V_ctx);
        // The current tile's V-scale is already in registers by now; warm the tile
        // that the prefetch pipeline is running ahead on instead.
        const int kv_group = scale_v_group(prefetch_tile_info.base);
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          const int v_coord = get<1>(blk_qv) * VTiles * BLK_V + VV * BLK_V + (subgroup_id % ATOM_V) * SG_V;
          prefetch_iter_scaleV.data().coord_ = {v_coord, kv_group, l_coord};
          prefetch(tiled_prefetch_scaleV, prefetch_iter_scaleV(_, _, _, 0));
        }
      }
      if constexpr (CausalMask && IsMaskedBlock) {
        // When every packed row shares seq_coord == 0 (seq_len_qo == 1),
        // causal masking reduces to col_idx >= seq_len, which k_rem_mask handles below without fast_div.
        bool causal_covered_by_rem = false;
        if constexpr ((BLK_Q <= 16 || SG_Q >= 16) && !ShiftQRows && !LocalMask) {
          causal_covered_by_rem = (gqa_row_pos_mod == 1) && (discard_seq_coord == 0)
              && (seq_len_kv_cache + full_tile_offset + 1 == seq_len);
        }
        if (!causal_covered_by_rem) {
          /* Causal masking uses logical K coordinates, independent of page mapping. */
          Tensor cPgP = make_identity_tensor(make_shape(seq_len, seq_len));
          Tensor gP = local_tile(cPgP, take<0,2>(TileShapeQK{}), make_coord(get<0>(blk_qv), K));
          auto cS_thread = thr_mma_qk.partition_C(gP);
          float const inv_pos_div = 1.f / float(cute::max(gqa_row_pos_div, 1));
          float const inv_pos_mod = 1.f / float(cute::max(gqa_row_pos_mod, 1));
          // floor(x / d) from a float reciprocal, corrected by one step either way.
          auto fast_div = [](int x, int d, float inv_d) {
            int q = int(float(x) * inv_d);
            int rem = x - q * d;
            q += (rem < 0) ? -1 : 0;
            q += (rem >= d) ? 1 : 0;
            return q;
          };
          auto packed_seq_coord = [&](int row) {
            int const q = fast_div(row, gqa_row_pos_div, inv_pos_div);
            return q - fast_div(q, gqa_row_pos_mod, inv_pos_mod) * gqa_row_pos_mod;
          };
          int const col_shift = seq_len_kv_cache + full_tile_offset;
          // Keys further than window_left behind a row are masked.
          [[maybe_unused]] int const window_span = params.window_left;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            int row_idx = get<0>(cS_thread(i));
            int col_idx = get<1>(cS_thread(i));
            int seq_coord;
            if constexpr (ShiftQRows) {
              seq_coord = q_pos_base + row_idx;
            } else {
              seq_coord = (gqa_row_pos_mod > 0)
                        ? packed_seq_coord(q_pos_base + row_idx)
                        : row_idx;
            }
            int const max_unmasked_col = (seq_coord < discard_seq_coord)
                ? -col_shift - 1
                : seq_coord - discard_seq_coord;
            bool masked = (col_idx - col_shift) > max_unmasked_col;
            if constexpr (LocalMask) {
              masked |= (col_idx - col_shift) < max_unmasked_col - window_span;
            }
            tSrS(i) = sycl::fmin(tSrS(i), masked ? ElementS(-INFINITY) : ElementS(sycl::nan(0u)));
          }
        }
      }
      /* k masking for the remainder of the final tile */
      if constexpr (IsMaskedBlock) {
        if (check_remainder_k) {
          FragSCol k_rem_mask;
          int k_val = get<0>(tKgK(0,0,0,K,0));
          if constexpr (AlignedHeadWindow) {
            // tKgK holds surface rows; the mask compares sequence positions.
            k_val -= head_window.k_row_offset;
          }
          int k = k_val + get_sub_group().get_local_id()[0];
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < k_rem_mask.size(); i++, k += intel::sg_size) {
            k_rem_mask(i) = (k < seq_len) ? ElementS(sycl::nan(0u)) : ElementS(-INFINITY);
          }
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tSrS.size(); i++) {
            tSrS(i) = sycl::fmin(tSrS(i), broadcast<1>(k_rem_mask, tSrS, i));
          }
        }
      }
      ElementS qk_scale = params.scale;
      if constexpr (kIsDecodeTile) {
        qk_scale = hoisted_qk_scale;
      } else if constexpr (PerTensorScale) {
        qk_scale = params.scale * ElementS(scale_q) * ElementS(scale_k);
      } else if constexpr (F8kvF16mma && !BlockScale) {
        qk_scale = params.scale * ElementS(scale_k);
      } else if constexpr (kBroadcastQkScale) {
        qk_scale = broadcast_qk_scale;
      }

      constexpr bool kDoubleBufV16 = kUseXe35Fp8Q16K64 && preload_v && VTiles == 2
          && !kDeferPreloadVReorder && !kStreamF8V && !BlockScale && !kSoftwareMaskV;

      if constexpr (preload_v) {
        clamp_tail_v_payload(prepared_v[0]);
        copy(copy_v, prepared_v[0], tVrV);
        prepared_v[0] += v_seq_delta(tile_info.physical_row_delta);
        if constexpr (!kDeferPreloadVReorder) {
          if constexpr (kSoftwareMaskV && IsMaskedBlock) reorder_v(K, 0);
          else if constexpr (!kStreamF8V) fmha_reorder_operand<kShareVOperand>(tVrV, tArV);
        }
        if constexpr (kDoubleBufV16) {
          detail::xe35_sw_fence();
        }
      }

      // Packed BLHD (BlhdGqa) enables unconditional rescale for 16-bit K and fp16-MMA fp8 KV;
      // bf16 Q + fp8 KV on bf16 MMA keeps conditional rescale (slower for 16-row GQA 16 tiles).
      constexpr bool kAllowBlhdUncondRescale =
          !(F8kvF16mma && is_same_v<typename TiledMMAQK::ValTypeB, cutlass::bfloat16_t>);
      constexpr bool kUnconditionalRescale = !BlockScale
          && ((!BlhdGqa && Stages == 1 && (sizeof_bits_v<typename TensorK::element_type> == 16
                                           || (F8kvF16mma && kMaxHeadSizeQK <= 256)))
              || (kIsDecodeTile && (((!BlhdGqa || kAllowBlhdUncondRescale)
                                     && (sizeof_bits_v<typename TensorK::element_type> == 16
                                         || F8kvF16mma) && kMaxHeadSizeQK <= 256)
                                    || (PerTensorScale && kMaxHeadSizeQK <= 256))));

      FragARow rescale;
      uint32_t subgroup_needs_rescale = 0;

      cute::conditional_t<kDoubleBufV16, decltype(tVrV), cute::tuple<>> tVrV_1;
      auto tArV_1 = [&]() {
        if constexpr (kDoubleBufV16) {
          return fmha_make_mma_operand<kShareVOperand>(
              tVrV_1, thr_mma_pv.partition_sg_fragment_B(gV_split(_,_,0,0)));
        } else {
          return cute::tuple<>{};
        }
      }();

      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      constexpr int kSumSize = decltype(tA_sum.size())::value;
      constexpr bool kSumDivVT = !kFullSumInMainloop && (kSumSize % VTiles == 0);
      constexpr int kSumPerVT = kSumDivVT ? (kSumSize / VTiles) : 0;

      auto preload_next_k = [&]() {
        if constexpr (preload_k_op && !kPreloadF8KEarly) {
          if (!stagger_k && (!IsMaskedBlock || K + 1 < sg_blk_k1)) {
            copy(copy_k, prepared_k[0], tKrK);
            prepared_k[0] += k_seq_delta(next_tile_info.physical_row_delta);
          }
        }
      };

      // Online softmax, P pack, row sum, and next-K preload.
      // Returns vertical partial sums only when !kFullSumInMainloop (used per VTile if kSumDivVT).
      [[maybe_unused]] auto tS_partial_sum = [&]() {
        if constexpr (kUseXe35Fp8Q16K64) {
          using KDVec = typename remove_extent<typename TiledMMAQK::MMA_Op::DRegisters>::type;
          using VAVec = typename remove_extent<typename TiledMMAPV::MMA_Op::ARegisters>::type;
          static_assert(size<1>(tSrS.shape()) == 2 && size<2>(tSrS.shape()) == 4,
                        "Xe35 FP8 Q16xK64 expects 2x4 score atoms (16x64)");
          static_assert(size<1>(tArP.shape()) == 2 && size<2>(tArP.shape()) == 2,
                        "Xe35 FP8 Q16xK64 expects 2x2 P atoms (16x64)");
          static_assert(decltype(tA_max.size())::value == 1 && decltype(tA_sum.size())::value == 1,
                        "Xe35 FP8 Q16xK64 expects 16 rows = 1 subgroup vector");
          static_assert(sizeof(KDVec) == 8 * sizeof(float) && sizeof(VAVec) == 16,
                        "Xe35 FP8 Q16xK64 expects 8x16 FP32 D-reg and 8x32 FP8 A-reg");

          constexpr bool kIsE4M3 = is_same_v<ElementQ, cutlass::float_e4m3_t>;
          auto const& s00 = recast<KDVec const>(tSrS(_, Int<0>{}, Int<0>{}))[0];
          auto const& s01 = recast<KDVec const>(tSrS(_, Int<0>{}, Int<1>{}))[0];
          auto const& s02 = recast<KDVec const>(tSrS(_, Int<0>{}, Int<2>{}))[0];
          auto const& s03 = recast<KDVec const>(tSrS(_, Int<0>{}, Int<3>{}))[0];
          auto const& s10 = recast<KDVec const>(tSrS(_, Int<1>{}, Int<0>{}))[0];
          auto const& s11 = recast<KDVec const>(tSrS(_, Int<1>{}, Int<1>{}))[0];
          auto const& s12 = recast<KDVec const>(tSrS(_, Int<1>{}, Int<2>{}))[0];
          auto const& s13 = recast<KDVec const>(tSrS(_, Int<1>{}, Int<3>{}))[0];
          auto& p00 = recast<VAVec>(tArP(_, Int<0>{}, Int<0>{}))[0];
          auto& p10 = recast<VAVec>(tArP(_, Int<1>{}, Int<0>{}))[0];
          auto& p01 = recast<VAVec>(tArP(_, Int<0>{}, Int<1>{}))[0];
          auto& p11 = recast<VAVec>(tArP(_, Int<1>{}, Int<1>{}))[0];

          float bm = 0.0f;
          detail::bmax_16x64_q16(s00, s01, s02, s03, s10, s11, s12, s13, bm);
          constexpr ElementS kPeakLog2 = 5.0f;
          constexpr ElementS kWindowLog2 = 3.5f;
          constexpr ElementS kRecenterLog2 = 2.0f;
          constexpr ElementS kMaxShift = 32.0f;
          ElementS const tile_ref = qk_scale * ElementS(bm) - kPeakLog2;
          ElementS const old_ref = tA_max(0);
          ElementS const min_ref = tA_sum(0) < 0x1p32f ? old_ref - kMaxShift : old_ref;
          ElementS const delta = tile_ref - old_ref;
          ElementS const target = tile_ref - sycl::copysign(kRecenterLog2, delta);
          ElementS const new_ref = sycl::fabs(delta) > kWindowLog2 ? sycl::max(min_ref, target) : old_ref;
          ElementS const shift = old_ref - new_ref;
          if constexpr (!kUnconditionalRescale) {
            subgroup_needs_rescale = subgroup_any_less(0.0f, sycl::fabs(shift));
          }
          rescale(0) = sycl::native::exp2(shift);
          tA_max(0) = new_ref;
          preload_next_k();
          detail::xe35_sw_fence();

          float const nmx = -float(new_ref);
          float const sc_f = float(qk_scale);
          detail::feb_ring32_exp_cvt_fp8<kIsE4M3>(s00, s01, s10, s11, p00, p10, sc_f, nmx);
          detail::feb_ring32_exp_cvt_fp8<kIsE4M3>(s02, s03, s12, s13, p01, p11, sc_f, nmx);
          float bsum = 0.0f;
          detail::dpas_fp8_rowsum_16x64<kIsE4M3>(p00, p10, p01, p11, bsum);
          tA_sum(0) = tA_sum(0) * rescale(0) + ElementS(bsum);

          if constexpr (kDoubleBufV16) {
            clamp_tail_v_payload(prepared_v[1]);
            copy(copy_v, prepared_v[1], tVrV_1);
            prepared_v[1] += v_seq_delta(tile_info.physical_row_delta);
            fmha_reorder_operand<kShareVOperand>(tVrV_1, tArV_1);
            detail::xe35_sw_fence();
          }
          return int{0};
        } else {
          /* Compute row-wise maxima for this block */
          auto tS_bmax = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tSrS, sycl::maximum<void>{});

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < tA_max.size(); i++) {
            ElementS new_max = sycl::max(tA_max(i), qk_scale * tS_bmax(i));
            if constexpr (!kUnconditionalRescale) {
              subgroup_needs_rescale |= subgroup_any_less(tA_max(i), new_max);
            }
            rescale(i) = sycl::native::exp2(tA_max(i) - new_max);
            tA_max(i) = new_max;
          }

          /* Scale S and subtract maxima, then exponentiate. */
          static_assert(!FastExp || cutlass::sizeof_bits<ElementQ>::value == 8,
                        "fast_exp is instantiated only for fp8 QKV formats");
          // Use compile-time native exp2 on masked FP8 E4M3 prefill blocks (diagonal/tail only)
          // to protect short causal prefix accuracy without introducing a runtime branch diamond
          // over the 64-GRF score fragment (which causes severe register spilling in CuTe 8-SG).
          constexpr bool kProtectMaskedPrefix = IsMaskedBlock && !kIsDecodeTile &&
              is_same_v<ElementQ, cutlass::float_e4m3_t>;
          if constexpr (FastExp && !kProtectMaskedPrefix) {
            ElementS const qk_scale_schraudolph = qk_scale * ElementS(8388608.0f);
            FragARow tA_max_schraudolph;
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tA_max_schraudolph.size(); i++)
              tA_max_schraudolph(i) = tA_max(i) * ElementS(8388608.0f) - ElementS(1064866805.0f);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); i++)
              tSrS(i) = qk_scale_schraudolph * tSrS(i) - broadcast<0>(tA_max_schraudolph, tSrS, i);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); i++)
              tSrS(i) = ElementS(schraudolph_saturating_bits(float(tSrS(i))));
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); i++)
              tSrS(i) = qk_scale * tSrS(i) - broadcast<0>(tA_max, tSrS, i);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < tSrS.size(); i++)
              tSrS(i) = sycl::native::exp2(tSrS(i));
          }

          if constexpr (kFullSumInMainloop) {
            auto tS_sum = reduce<1, ReduceMode::Full, /*EnableFast64Rows=*/!CausalMask>(tSrS, sycl::plus<void>{});
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kSumSize; i++) {
              tA_sum(i) = tA_sum(i) * rescale(i) + tS_sum(i);
            }
            /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
            reorder<kRoundP>(tSrS, tArP);
            preload_next_k();
            return int{0};
          } else {
            auto partial = reduce<1, ReduceMode::Vertical>(tSrS, sycl::plus<void>{});
            // When tA_sum.size() does not divide VTiles, rescale + accumulate sums once here instead of fusing per VTile.
            if constexpr (!kSumDivVT) {
              CUTLASS_PRAGMA_UNROLL
              for (int i = 0; i < kSumSize; i++) {
                tA_sum(i) = tA_sum(i) * group_broadcast(
                    sg, rescale(i / intel::sg_size), i % intel::sg_size) + partial(i);
              }
            }
            /* Apply softmax and scaling (tA rescaling fused into GEMM2 VTile loop) */
            reorder<kRoundP>(tSrS, tArP);
            preload_next_k();
            return partial;
          }
        }
      }();

      // Keep the next tile's K data and scale in the same cross-iteration pipeline.
      if constexpr (preload_scale_k) {
        if (K + 1 < blk_k1) {
          load_scale_k(next_tile_info.base);
        }
      }

      /* GEMM 2: A += P * V, split in v dimension.
        tArA rescaling is fused to per-VTile */
      auto run_pv_loop = [&](auto do_mask_v_tag) {
        constexpr bool DoMaskV = decltype(do_mask_v_tag)::value;
        CUTLASS_PRAGMA_UNROLL
        for (int VV = 0; VV < VTiles; VV++) {
          if constexpr (mixed_preload_v) {
            if constexpr (!kStreamF8V) {
              if constexpr (DoMaskV) {
                if constexpr (kDirectMaskV8) mask_v_frag(tVrV_blk[VV], K, VV);
                else reorder_v_frag(tVrV_blk[VV], K, VV);
              } else {
                reorder(tVrV_blk[VV], tArV);
              }
            }
          } else if constexpr (!preload_v) {
            clamp_tail_v_payload(prepared_v[VV]);
            copy(copy_v, prepared_v[VV], tVrV);
            prepared_v[VV] += v_seq_delta(tile_info.physical_row_delta);
            if constexpr (!kStreamF8V) {
              if constexpr (DoMaskV) {
                if constexpr (kDirectMaskV8) mask_v_frag(tVrV, K, VV);
                else reorder_v(K, VV);
              } else {
                fmha_reorder_operand<kShareVOperand>(tVrV, tArV);
              }
            }
          }

          // Packed BLHD rescales only when the row maximum changes.
          if constexpr (kUnconditionalRescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
          } else if (subgroup_needs_rescale) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = tArA.size() / VTiles - 1; i >= 0; i--)
              tArA(_,_,_,VV)(i) *= broadcast<0>(rescale, tArA, i);
          }
          if constexpr (preload_k_op && !kPreloadF8KEarly) {
            if (stagger_k && VV == 0 && (!IsMaskedBlock || K + 1 < sg_blk_k1)) {
              copy(copy_k, prepared_k[0], tKrK);
              prepared_k[0] += k_seq_delta(next_tile_info.physical_row_delta);
            }
          }

          if constexpr (kSumDivVT) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kSumPerVT; j++) {
              int const i = VV * kSumPerVT + j;
              tA_sum(i) = tA_sum(i) * group_broadcast(
                  sg, rescale(i / intel::sg_size), i % intel::sg_size) + tS_partial_sum(i);
            }
          }
          if constexpr (kDeferPreloadVReorder) {
            if constexpr (!kStreamF8V) {
              if constexpr (DoMaskV) {
                if constexpr (kDirectMaskV8) mask_v_frag(tVrV, K, VV);
                else reorder_v(K, VV);
              } else {
                fmha_reorder_operand<kShareVOperand>(tVrV, tArV);
              }
            }
            if (VV + 1 < VTiles) {
              int next_vv = VV + 1;
              clamp_tail_v_payload(prepared_v[next_vv]);
              copy(copy_v, prepared_v[next_vv], tVrV);
              prepared_v[next_vv] += v_seq_delta(tile_info.physical_row_delta);
            }
          }
          if constexpr (BlockScale && !FP4Input) {
            auto& fragment_scaleV = scaleV_arr_ctx[VV];
            auto [gemm_p_offsets, gemm_v_offsets, gemm_pk_offsets, gemm_vk_offsets] = get<2>(scale_context_pv);

            using scaleVSize = decltype(size(fragment_scaleV));
            using ScalePViewLayout = Layout<Shape<_1, decltype(size<1>(tArP.shape())), _1>, Stride<_1, _0, _0>>;

            auto scaleP_view = make_tensor<XeBdpasNullScale>(ScalePViewLayout{});
            Tensor scaleV_view = make_tensor(recast<intel::vector_t<ElementScaleV, scaleVSize::value>>(fragment_scaleV).data(),
                                             make_layout(Shape<_1, decltype(size<1>(tArV.shape())), _1>{}, Stride<_1, _0, _0>{}));

            auto zipped_p = make_zip_tensor(tArP, scaleP_view, gemm_p_offsets, gemm_pk_offsets);
            auto zipped_v = make_zip_tensor(tArV, scaleV_view, gemm_v_offsets, gemm_vk_offsets);

            cute::gemm(mma_pv, zipped_p, zipped_v, tArA(_,_,_,VV));
          } else if constexpr (kStreamF8V) {
            auto& src_v = [&]() -> auto const& {
              if constexpr (mixed_preload_v) return tVrV_blk[VV];
              else return tVrV;
            }();
            auto tArV_buf1 = make_tensor<typename MmaOperandV::value_type>(take<0,2>(FullLayoutV{}));
            for_each(make_seq<kAtomsPerKV>{}, [&](auto k_tag) {
              constexpr int k = decltype(k_tag)::value;
              auto& dst_v = (k % 2 == 0) ? tArV : tArV_buf1;
              constexpr int k_lo = k * kStrideV;
              cute::reorder_slice<k_lo, k_lo + kSliceElemsV>(src_v, dst_v, FullDLayoutV{});
              cute::gemm(mma_pv, tArP(_, _, k), dst_v, tArA(_, _, _, VV));
            });
          } else if constexpr (kDoubleBufV16) {
            if (VV == 0) {
              cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
            } else {
              cute::gemm(mma_pv, tArP, tArV_1, tArA(_,_,_,VV));
            }
          } else {
            cute::gemm(mma_pv, tArP, tArV, tArA(_,_,_,VV));
          }

          if constexpr (preload_v && !kDeferPreloadVReorder && !kDoubleBufV16) {
            if (VV + 1 < VTiles) {
              int next_vv = VV + 1;
              clamp_tail_v_payload(prepared_v[next_vv]);
              copy(copy_v, prepared_v[next_vv], tVrV);
              prepared_v[next_vv] += v_seq_delta(tile_info.physical_row_delta);
              if constexpr (DoMaskV) reorder_v(K, next_vv);
              else if constexpr (!kStreamF8V) fmha_reorder_operand<kShareVOperand>(tVrV, tArV);
            }
          }
        }
      };

      if constexpr (kSoftwareMaskV && IsMaskedBlock && kDirectMaskV8 && (!preload_v || kDeferPreloadVReorder)) {
        if ((K + 1) * BLK_K > seq_len) {
          run_pv_loop(std::true_type{});
        } else {
          run_pv_loop(std::false_type{});
        }
      } else {
        run_pv_loop(cute::bool_constant<kSoftwareMaskV && IsMaskedBlock>{});
      }

      // Prefetch K scale
      if constexpr (BlockScale && !DisableKVPrefetch) {
        auto& scale_prefetch_K_ctx = get<3>(scale_context_qk);
        auto& tiled_prefetch_scaleK = get<0>(scale_prefetch_K_ctx);
        auto  prefetch_iter_scaleK = get<1>(scale_prefetch_K_ctx);
        const int k_coord_next = scale_k_coord(prefetch_tile_info.base);
        prefetch_iter_scaleK.data().coord_ = {k_coord_next, 0, l_coord};
        for (int D = 0; D < DTiles; D++) {
          prefetch(tiled_prefetch_scaleK, prefetch_iter_scaleK(_, _, _, D));
        }
      }
      barrier_wait(barrier_scope);
    };

    // mainloop_body advances the window, so pass copies of this iteration's entries.
    auto run_mainloop_body = [&](auto is_masked_block, auto clamp_tail_tag, int K) {
      PagedKVTileInfo tile_info{K, kv_stride};
      PagedKVTileInfo next_tile_info{K + 1, kv_stride};
      PagedKVTileInfo prefetch_tile_info{K + Stages, kv_stride};
      if constexpr (PagedKV) {
        tile_info = window_tile_info(0);
        next_tile_info = window_tile_info(1);
        prefetch_tile_info = window_tile_info(Stages);
      }
      mainloop_body(is_masked_block, clamp_tail_tag, K, tile_info, next_tile_info, prefetch_tile_info);
    };

    int masked_k0 = total_blk - 1;
    int first_masked_key = seq_len;
    // First block no row needs the window mask for.
    [[maybe_unused]] int unmasked_k0 = blk_k0;
    if constexpr (CausalMask) {
      int const sg_row0 = get<0>(blk_qv) * BLK_Q + int(get<1>(thr_mma_qk.thr_vmnk_)) * SG_Q;
      int const min_seq_coord = ShiftQRows
          ? q_pos_base + sg_row0
          : (gqa_row_pos_mod > 0 ? 0 : sg_row0);
      int const first_masked_col = (min_seq_coord < discard_seq_coord)
          ? 0
          : seq_len_kv_cache + full_tile_offset + min_seq_coord - discard_seq_coord + 1;
      first_masked_key = cute::min(seq_len, cute::max(first_masked_col, 0));
      masked_k0 = group_broadcast(get_sub_group(),
                                  cute::min(masked_k0, cute::max(first_masked_col, 0) / BLK_K), 0);
      if constexpr (LocalMask) {
        // Packed GQA rows wrap through the positions, so any of them may be the last.
        int const max_seq_coord = ShiftQRows
            ? q_pos_base + sg_row0 + SG_Q - 1
            : (gqa_row_pos_mod > 0 ? gqa_row_pos_mod - 1 : sg_row0 + SG_Q - 1);
        int const last_pos = seq_len_kv_cache + full_tile_offset + max_seq_coord - discard_seq_coord;
        unmasked_k0 = group_broadcast(get_sub_group(),
                                      cute::ceil_div(cute::max(last_pos - params.window_left, 0), BLK_K), 0);
      }
    }
    if constexpr (kEffectiveSubgroupBarrier && ATOM_Q == 1 && !BlockScale && !MaskInvalidV) {
      int const rem = first_masked_key - kv_slice_row - SG_K;
      int const sg_masked_k0 = (rem < 0) ? 0 : (rem / BLK_K + 1);
      masked_k0 = group_broadcast(tile_sg, sg_masked_k0, 0);
    }

    int K = blk_k0;
    if constexpr (LocalMask) {
      // One loop: the masked body runs in the window's first blocks and on the causal diagonal.
      [[maybe_unused]] int unmasked_limit = masked_k0;
      if constexpr (kCanClampPagedTail) {
        unmasked_limit = tail_is_partial
            ? cute::min(masked_k0, cute::max(total_blk - 1 - Stages, 0))
            : masked_k0;
      }
      for (; K < sg_blk_k1; K++) {
        if (K < unmasked_k0 || K >= masked_k0) {
          run_mainloop_body(std::true_type{}, cute::bool_constant<kCanClampPagedTail>{}, K);
        } else {
          bool peel = false;
          if constexpr (kCanClampPagedTail) { peel = K >= unmasked_limit; }
          if (peel) {
            run_mainloop_body(std::false_type{}, std::true_type{}, K);
          } else {
            run_mainloop_body(std::false_type{}, std::false_type{}, K);
          }
        }
      }
    } else if constexpr (kCanClampPagedTail) {
      int const unmasked_limit = tail_is_partial
          ? cute::min(masked_k0, cute::max(total_blk - 1 - Stages, 0))
          : masked_k0;
      for (int const unmasked_k1 = cute::min(sg_blk_k1, unmasked_limit); K < unmasked_k1; K++) {
        run_mainloop_body(std::false_type{}, std::false_type{}, K);
      }
      for (int const peel_k1 = cute::min(sg_blk_k1, masked_k0); K < peel_k1; K++) {
        run_mainloop_body(std::false_type{}, std::true_type{}, K);
      }
      for (; K < sg_blk_k1; K++) {
        run_mainloop_body(std::true_type{}, std::true_type{}, K);
      }
    } else {
      for (int const unmasked_k1 = cute::min(sg_blk_k1, masked_k0); K < unmasked_k1; K++) {
        run_mainloop_body(std::false_type{}, std::false_type{}, K);
      }
      for (; K < sg_blk_k1; K++) {
        run_mainloop_body(std::true_type{}, std::false_type{}, K);
      }
    }
    if constexpr (kSkipTailKV) {
      if (K < blk_k1) {
        constexpr auto masked_barrier_scope = (kEffectiveSubgroupBarrier || (CausalMask && ATOM_Q > 1))
                                            ? ScopeSubgroup : ScopeWorkgroup;
        if constexpr (masked_barrier_scope == ScopeWorkgroup) {
          barrier_arrive(ScopeWorkgroup);
          barrier_wait(ScopeWorkgroup);
        }
      }
    }

    if constexpr (!DisableKVPrefetch) {
      for (int K = blk_k1; K < prefetch_k1; K++) {
        constexpr auto barrier_scope = SubgroupBarrier ? ScopeSubgroup : ScopeWorkgroup;
        barrier_arrive(barrier_scope);
        int const K_next = K + Stages;
        PagedKVTileInfo prefetch_tile_info{K_next, kv_stride};
        if constexpr (PagedKV) {
          prefetch_tile_info = window_tile_info(Stages);
          advance_tile_window(K);
        }
        if constexpr (!DisableVPrefetch) {
          if constexpr (kSkipTailKV) {
            if (K_next < pv_blk_k1) {
              if constexpr (kCanClampPagedTail) {
                if (clamp_tail_prefetch && K_next == total_blk - 1) {
                  prepared_pv.template set_seq_height_minus_one<1>(
                      tile_row(prefetch_tile_info) + tail_valid_rows - 1);
                }
              }
              prefetch(prefetch_v, prepared_pv);
            }
          } else {
            if constexpr (kCanClampPagedTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pv.template set_seq_height_minus_one<1>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_v, prepared_pv);
          }
          prepared_pv += v_seq_delta(prefetch_tile_info.physical_row_delta);
        }
        if constexpr (kSkipTailKV) {
          if (K_next < pk_blk_k1) {
            if constexpr (kCanClampPagedTail) {
              if (clamp_tail_prefetch && K_next == total_blk - 1) {
                prepared_pk.template set_seq_height_minus_one<0>(
                    tile_row(prefetch_tile_info) + tail_valid_rows - 1);
              }
            }
            prefetch(prefetch_k, prepared_pk);
          }
        } else {
          if constexpr (kCanClampPagedTail) {
            if (clamp_tail_prefetch && K_next == total_blk - 1) {
              prepared_pk.template set_seq_height_minus_one<0>(
                  tile_row(prefetch_tile_info) + tail_valid_rows - 1);
            }
          }
          prefetch(prefetch_k, prepared_pk);
        }
        prepared_pk += k_seq_delta(prefetch_tile_info.physical_row_delta);
        barrier_wait(barrier_scope);
      }
    }
  }

};


template <typename SGLayoutQK>
CUTLASS_HOST_DEVICE
constexpr auto
get_sg_layout_pv(SGLayoutQK const&)
{
  return make_layout(
    get<0>(SGLayoutQK{}),
    Layout<_1, _0>{},
    get<1>(SGLayoutQK{})
  );
}

// Get a P*V TiledMMA given K*Q tile size and SG configuration, for mainloops
//   not supporting S data interchange among subgroups (e.g. XeDefault).
template <typename MMAOp,
          typename WGTileQK,
          typename SGLayoutQK,
          typename TileV>
CUTLASS_HOST_DEVICE
constexpr auto
get_tiled_mma_pv(MMAOp const&, WGTileQK const& wg_tile_qk, SGLayoutQK const& sg_layout_qk, TileV const&) {
  using TileQ = decltype(get<0>(wg_tile_qk));
  using TileK = decltype(get<1>(wg_tile_qk));

  using WGTilePV = Shape<TileQ, TileV, TileK>;
  using SGLayoutPV = decltype(get_sg_layout_pv(sg_layout_qk));

  static_assert(size(SGLayoutPV{}) == size(SGLayoutQK{}),
                "Q*K cannot be parallelized in the head size dimension");

  return TiledMMAHelper<MMAOp, WGTilePV, SGLayoutPV>{};
}

} // namespace MHA_NAMESPACE::collective

/////////////////////////////////////////////////////////////////////////////////////////////////
