/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The per-dtype MMA of the Xe MoE greedy mainloop: each kind below is one dtype's
           K-loop MMA plus the scale handling it needs, picked and built by
           make_xe_moe_dtype_mma. The scale objects (XeMoeLaunchScales, XeMoeExpertScales) feed
           it at three lifetimes, in order below: per launch, per expert, and per tile (see the
           section comments). Every kind shares the K-loop interface the mainloop calls:
           load(k), prologue_prefetch(k), prefetch(k, n), mma(...).
*/
#pragma once

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/tensor_zip.hpp>

#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"
#include "cutlass/gemm/collective/xe_moe_scale_layout.hpp"

namespace cutlass::gemm::collective {

using namespace cute;

// K of one DPAS.
template <class TiledMma>
inline constexpr int kXeMoeMmaK = get<2>(typename TiledMma::Shape_MNK{});

// ---------------------------------------------------------------------------
// Per launch: XeMoeLaunchScales, built once by the kernel from the host's scale pointers.
// Plain is true for a dtype with no scales (bf16): it builds XeMoeNoExpertScales and reads
// nothing from the scale pointers.

// The no-scale per-expert object (bf16).
struct XeMoeNoExpertScales {};

template <class SATensor, class SBTensor>
struct XeMoeExpertScales;

// One launch's scale tensors, laid out as cutlass/gemm/collective/xe_moe_scale_layout.hpp
// describes:
//   scale_k: BLOCK -> ceil(K / GroupK); TENSOR -> BLK_K / kXeMoeMmaK (the DPAS K).
//   scale_n / padded_scale_n: BLOCK -> ceil(N / GroupN), padded; TENSOR -> SG_N, kXeMoeTensorPaddedScaleN.
// ScaleMma is the TiledMMA whose tile sizes the surfaces (the kernel picks it: the small
// tile's, if the small tile's geometry differs from the large tile's; otherwise the large
// tile's).
template <bool Plain, class ScaleMma, class ElementA, class ElementS>
struct XeMoeLaunchScales {
  static constexpr int32_t kGroupK = 0;
  static constexpr int32_t kGroupN = 0;
  static constexpr bool kBlockFp8 = false;
  static constexpr int32_t kScaleAlign = 1;
  CUTE_DEVICE XeMoeLaunchScales(const ElementS *, const ElementS *, int32_t, int32_t, int32_t,
                                int32_t) {}
  CUTE_DEVICE XeMoeNoExpertScales operands(int32_t, int32_t, int32_t) const { return {}; }
};

template <class ScaleMma, class ElementA, class ElementS>
struct XeMoeLaunchScales<false, ScaleMma, ElementA, ElementS> {
  static constexpr int32_t kScaleAlign = kXeMoeScaleAlign;
  static constexpr int32_t kBlkK = XeTiledMmaShape<ScaleMma>::BLK_K;
  static constexpr int32_t kSgN = XeTiledMmaShape<ScaleMma>::SG_N;
  static constexpr int32_t kScaleTensorK = kXeMoeTensorScaleK;
  static constexpr int32_t kTensorPaddedN = kXeMoeTensorPaddedScaleN;
  // The host packs the TENSOR B scales into one kXeMoeTensorPaddedScaleN-wide stripe per
  // expert and the load reads SG_N columns of it; a wider SG_N reads the next expert's stripe.
  static_assert(kSgN <= kXeMoeTensorPaddedScaleN,
                "TENSOR scales: SG_N must fit kXeMoeTensorPaddedScaleN (xe_moe_scale_layout.hpp)");

  const ElementS *scales_a;
  const ElementS *scales_b;
  int32_t scale_k, scale_n, padded_scale_n;
  int32_t group_n, group_k;

  CUTE_DEVICE XeMoeLaunchScales(const ElementS *ScalesA, const ElementS *ScalesB, int32_t N,
                                int32_t K, int32_t GroupN, int32_t GroupK)
      : scales_a(ScalesA),
        scales_b(ScalesB),
        scale_k((GroupK > 0) ? ((K + GroupK - 1) / GroupK) : kScaleTensorK),
        scale_n((GroupK > 0)
                    ? ((N + (GroupN > 0 ? GroupN : 1) - 1) / (GroupN > 0 ? GroupN : 1))
                    : kSgN),
        padded_scale_n((GroupK > 0) ? ((scale_n + kScaleAlign - 1) & ~(kScaleAlign - 1))
                                    : kTensorPaddedN),
        group_n(GroupN),
        group_k(GroupK) {}

  // The expert's scale-A rows are padded to kScaleAlign for the DWord-aligned MXFP scale load.
  CUTE_DEVICE auto operands(int32_t expert, int32_t scale_row_offset, int32_t rows) const {
    const int32_t padded_rows = (rows + kScaleAlign - 1) & ~(kScaleAlign - 1);
    auto sA = make_tensor(
        make_gmem_ptr(const_cast<ElementS *>(scales_a + static_cast<int64_t>(scale_row_offset) * scale_k)),
        make_layout(make_shape(padded_rows, int(scale_k), 1),
                    make_stride(_1{}, padded_rows, static_cast<int64_t>(padded_rows) * scale_k)));
    auto sB = make_tensor(
        make_gmem_ptr(const_cast<ElementS *>(scales_b + static_cast<int64_t>(expert) * padded_scale_n * scale_k)),
        make_layout(make_shape(int(scale_n), int(scale_k), 1),
                    make_stride(_1{}, padded_scale_n, static_cast<int64_t>(padded_scale_n) * scale_k)));
    return XeMoeExpertScales<decltype(sA), decltype(sB)>{sA, sB, group_n, group_k};
  }
};

// ---------------------------------------------------------------------------
// Per expert: XeMoeExpertScales, built by XeMoeLaunchScales::operands() at the expert change.

// The scale tensors of one expert: A MN-major [M, scale_k], B MN-major [scale_n, scale_k].
template <class SATensor, class SBTensor>
struct XeMoeExpertScales {
  SATensor sA;
  SBTensor sB;
  int group_n;
  int group_k;
};

// ---------------------------------------------------------------------------
// Per-tile helpers, shared by two or more of the tile scale kinds below.

// One scale per accumulator row, for the subgroup's SG_M rows. The DPAS C fragment is
// row-per-value and every lane holds the same rows, so the 16 lanes load the rows
// cooperatively (row v * 16 + lane in values[v]) and select_from_group broadcasts each:
// ceil(SG_M / 16) live registers instead of SG_M.
// Raw scalar reads have no 2D-copy predication, so rows are clamped: a row past the
// expert's end reads a neighbouring row's finite scale, and its A data loads as zero.
template <class Accumulator>   // (V, MMA_M, MMA_N), V along M
struct XeMoeRowScales {
  static constexpr int kSubgroupSize = intel::_SGSize::value;
  static constexpr int kAccumulatorM0 = decltype(size<0>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kAccumulatorM1 = decltype(size<1>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kAccumulatorN = decltype(size<2>(std::declval<Accumulator const &>().shape()))::value;
  static constexpr int kRows = kAccumulatorM0 * kAccumulatorM1;
  static constexpr int kVectors = ceil_div(kRows, kSubgroupSize);

  float values[kVectors];
  int rows;        // rows of this subgroup inside the expert (at least 1)
  int first_row;   // the subgroup's first row, clamped into the expert
  int subgroup_lane;

  CUTE_DEVICE XeMoeRowScales(int m_rows, int m_coord)
      : rows(cute::min(kRows, cute::max(1, m_rows - m_coord))),
        first_row(cute::max(0, cute::min(m_coord, m_rows - 1))),
        subgroup_lane(int(sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id())) {}

  template <class LoadRow>
  CUTE_DEVICE void load(LoadRow &&load_row) {
    CUTE_UNROLL
    for (int v = 0; v < kVectors; ++v) {
      const int row = v * kSubgroupSize + subgroup_lane;
      values[v] = load_row(first_row + (row < rows ? row : rows - 1));
    }
  }

  template <class Apply>
  CUTE_DEVICE void for_each_row(Apply &&apply) const {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    CUTE_UNROLL
    for (int v = 0; v < kVectors; ++v) {
      CUTE_UNROLL
      for (int lane = 0; lane < kSubgroupSize; ++lane) {
        const int row = v * kSubgroupSize + lane;
        if (row >= kRows) {
          continue;
        }
        apply(row % kAccumulatorM0, row / kAccumulatorM0, sycl::select_from_group(sg, values[v], lane));
      }
    }
  }
};

// Scales the DPAS applies itself: BDPAS with the A and B scale fragments zipped with the
// operands (4-element zip). The scale fragments cover one K group of group_k.
template <int GroupK, class TiledMma, class TCrA, class TCrB, class SATensor, class SBTensor>
struct XeMoeZipScales {
  using Tile = XeTiledMmaShape<TiledMma>;
  using ElementScaleA = typename SATensor::element_type;
  using ElementScaleB = typename SBTensor::element_type;
  static constexpr int MMA_K = kXeMoeMmaK<TiledMma>;
  using GemmIterM = Int<decltype(size<1>(std::declval<TCrA const &>().shape()))::value>;
  using GemmIterN = Int<decltype(size<1>(std::declval<TCrB const &>().shape()))::value>;
  using GemmIterK = Int<decltype(size<2>(std::declval<TCrB const &>().shape()))::value>;
  using CopyA = decltype(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleA, Tile::SG_M, Tile::SG_K, GroupK>(
      std::declval<SATensor const &>(), 0, 0, 0));
  using CopyB = decltype(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleB, Tile::SG_N, Tile::SG_K, GroupK>(
      std::declval<SBTensor const &>(), 0, 0, 0));
  using TiledCopyA = remove_cvref_t<decltype(get<0>(std::declval<CopyA &>()))>;
  using TiledCopyB = remove_cvref_t<decltype(get<0>(std::declval<CopyB &>()))>;
  using Offsets = decltype(cutlass::gemm::collective::make_scaled_offsets<
                           GemmIterM::value, GemmIterN::value, GemmIterK::value, MMA_K, GroupK,
                           typename TiledCopyA::BlockShape, typename TiledCopyB::BlockShape>());
  using VectorA = intel::vector_t<ElementScaleA, decltype(size(get<2>(std::declval<CopyA &>())))::value>;
  using VectorB = intel::vector_t<ElementScaleB, decltype(size(get<2>(std::declval<CopyB &>())))::value>;

  CopyA copy_a;
  CopyB copy_b;
  Offsets offsets;

  CUTE_DEVICE XeMoeZipScales(XeMoeExpertScales<SATensor, SBTensor> const &operands, int m_coord, int n_coord,
                             int k_tile_count)
      : copy_a(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleA, Tile::SG_M, Tile::SG_K, GroupK>(
            operands.sA, m_coord, 0, k_tile_count)),
        copy_b(cutlass::gemm::collective::make_scaled_copy<void, ElementScaleB, Tile::SG_N, Tile::SG_K, GroupK>(
            operands.sB, n_coord, 0, k_tile_count)),
        offsets(cutlass::gemm::collective::make_scaled_offsets<
                GemmIterM::value, GemmIterN::value, GemmIterK::value, MMA_K, GroupK,
                typename TiledCopyA::BlockShape, typename TiledCopyB::BlockShape>()) {}

  CUTE_DEVICE void copy_scales(int k_group) {
    copy(get<0>(copy_a), get<1>(copy_a)(_, _, _, k_group), get<2>(copy_a));
    copy(get<0>(copy_b), get<1>(copy_b)(_, _, _, k_group), get<2>(copy_b));
  }

  template <class AOperand>
  CUTE_DEVICE auto zip_a(AOperand const &a) {
    Tensor scale_a = make_tensor(recast<VectorA>(get<2>(copy_a)).data(),
                                 make_layout(Shape<_1, GemmIterM, _1>{}, Stride<_1, _0, _0>{}));
    return make_zip_tensor(a, scale_a, get<0>(offsets), get<2>(offsets));
  }

  template <class BOperand>
  CUTE_DEVICE auto zip_b(BOperand const &b) {
    Tensor scale_b = make_tensor(recast<VectorB>(get<2>(copy_b)).data(),
                                 make_layout(Shape<_1, GemmIterN, _1>{}, Stride<_1, _0, _0>{}));
    return make_zip_tensor(b, scale_b, get<1>(offsets), get<3>(offsets));
  }

  template <class TiledMmaArg, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMmaArg const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int, int, cute::bool_constant<NoAcc>) {
    if constexpr (NoAcc) {
      cute::gemm(mma.without_acc(), zip_a(a), zip_b(b), acc);
    } else {
      cute::gemm(mma, zip_a(a), zip_b(b), acc);
    }
  }
};

// ---------------------------------------------------------------------------
// Per tile: the five tile scale kinds, named in make_xe_moe_dtype_mma's XeMoeDtypeMmaKind switch.

// bf16: no scales.
struct XeMoeBf16Mma {
  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}

  template <class TiledMma, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMma const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int, int, cute::bool_constant<NoAcc>) {
    static_assert(!NoAcc, "the no-acc first K-tile is MX block-scale only");
    cute::gemm(mma, a, b, acc);
  }
};

// INT4 x INT8, fp32 scales per token and per output channel. Both are constant along K, so
// the K loop is the exact unscaled integer product (int32 accumulator) and the store applies
// D = (acc * A scale) * (B scale * B accumulator scale) once. The B accumulator scale (1/16)
// is a power of two, so folding it into the B scale rounds nothing.
template <class TiledMma, class SATensor, class SBTensor>
struct XeMoeIntegerMma : XeMoeBf16Mma {
  XeMoeExpertScales<SATensor, SBTensor> const &operands;
  int m_rows;
  int m_coord;

  CUTE_DEVICE XeMoeIntegerMma(XeMoeExpertScales<SATensor, SBTensor> const &operands, int m_rows, int m_coord)
      : operands(operands), m_rows(m_rows), m_coord(m_coord) {}

  template <class Accumulator, class ThrMma, class GDTensor>
  CUTE_DEVICE auto rescale(Accumulator const &acc, ThrMma const &thr_mma, GDTensor &gD,
                           float b_accumulator_scale) const {
    using Rows = XeMoeRowScales<Accumulator>;
    static_assert(Rows::kRows == XeTiledMmaShape<TiledMma>::SG_M, "INT4 x INT8: the C fragment's M extent is SG_M");
    auto tCcD = thr_mma.partition_C(gD);
    const int scale_n = size<0>(operands.sB);
    Rows scale_a(m_rows, m_coord);
    float scale_b[Rows::kAccumulatorN];
    scale_a.load([&](int row) { return float(operands.sA(row, 0, 0)); });
    CUTE_UNROLL
    for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2) {
      scale_b[i2] = float(operands.sB(cute::min(int(get<1>(tCcD(0, 0, i2))), scale_n - 1), 0, 0)) *
                    b_accumulator_scale;
    }
    auto tCrF = make_subgroup_tensor(make_tensor<float>(acc.layout()), acc.tv_layout());
    scale_a.for_each_row([&](int i0, int i1, float row_scale) {
      CUTE_UNROLL
      for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2) {
        tCrF(i0, i1, i2) = (float(acc(i0, i1, i2)) * row_scale) * scale_b[i2];
      }
    });
    return tCrF;
  }
};

// fp8 block scales: BF16 on a coarse group_n x group_k grid, which the BDPAS scale operand
// (E8M0, 32-element blocks) cannot carry. The K loop accumulates the unscaled product with
// plain DPAS into `scratch` and folds it into the accumulator once per K group: one
// multiply-add per element every group_k / SG_K K-tiles. The scale is a scalar per row:
// group_n % SG_N == 0 puts the subgroup's N extent in one N group (one B scalar), and the A
// scale is per row (XeMoeRowScales, pre-multiplied by the B scalar).
template <int GroupN, int GroupK, class TiledMma, class Scratch, class SATensor, class SBTensor>
struct XeMoeBlockFp8Mma {
  using Tile = XeTiledMmaShape<TiledMma>;
  using Rows = XeMoeRowScales<Scratch>;
  static_assert(GroupK > 0 && GroupN > 0,
                "BlockFp8 needs both group extents; group_k/group_n == 0 is the tensor-scale encoding.");
  static_assert(GroupK % Tile::SG_K == 0,
                "BlockFp8: group_k must be a whole multiple of SG_K, or a K-tile would straddle two "
                "scale groups.");
  static_assert(GroupN % Tile::SG_N == 0,
                "BlockFp8: group_n must cover a whole subgroup N extent (one B scalar per subgroup).");
  static_assert(Rows::kRows == Tile::SG_M,
                "BlockFp8: the C fragment's M extent must be the subgroup tile's M extent.");
  static constexpr int kTilesPerGroup = GroupK / Tile::SG_K;

  XeMoeExpertScales<SATensor, SBTensor> const &operands;
  Rows scale;           // A row scale x this subgroup's B scale
  Scratch scratch;      // this K group's unscaled partial product
  int k_groups;         // ceil(K / group_k)
  int b_scale_n;        // this subgroup's N group, clamped
  int group = 0;
  int group_tiles = 0;  // K-tiles of the current group done

  CUTE_DEVICE XeMoeBlockFp8Mma(XeMoeExpertScales<SATensor, SBTensor> const &operands, Scratch const &scratch,
                               int m_rows, int m_coord, int n_coord)
      : operands(operands), scale(m_rows, m_coord), scratch(scratch),
        k_groups(size<1>(operands.sA)),
        b_scale_n(cute::max(0, cute::min(n_coord / GroupN, int(size<0>(operands.sB)) - 1))) {
    load_group(0);
  }

  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}

  template <class TiledMmaArg, class AOperand, class BOperand, class Accumulator, bool NoAcc>
  CUTE_DEVICE void mma(TiledMmaArg const &mma, AOperand const &a, BOperand const &b, Accumulator &acc,
                       int k_tile, int k_tile_count, cute::bool_constant<NoAcc>) {
    static_assert(!NoAcc, "the no-acc first K-tile is MX block-scale only");
    if (group_tiles == 0) {
      cute::gemm(mma.without_acc(), a, b, scratch);
    } else {
      cute::gemm(mma, a, b, scratch);
    }
    if (++group_tiles == kTilesPerGroup || k_tile + 1 == k_tile_count) {
      fold(acc);
      group_tiles = 0;
      if (++group < k_groups) {
        load_group(group);
      }
    }
  }

private:
  CUTE_DEVICE void load_group(int k_group) {
    const float scale_b = float(operands.sB(b_scale_n, k_group, 0));
    scale.load([&](int row) { return float(operands.sA(row, k_group, 0)) * scale_b; });
  }

  template <class Accumulator>
  CUTE_DEVICE void fold(Accumulator &acc) {
    scale.for_each_row([&](int i0, int i1, float row_scale) {
      CUTE_UNROLL
      for (int i2 = 0; i2 < Rows::kAccumulatorN; ++i2) {
        acc(i0, i1, i2) += scratch(i0, i1, i2) * row_scale;
      }
    });
  }
};

// Tensor scales: one per token and one per expert, constant along K. The whole slab is
// loaded once, before the K loop; there is nothing ahead to prefetch.
template <class TiledMma, class TCrA, class TCrB, class SATensor, class SBTensor>
struct XeMoeTensorScaledMma
    : XeMoeZipScales<kXeMoeMmaK<TiledMma>, TiledMma, TCrA, TCrB, SATensor, SBTensor> {
  using Base = XeMoeZipScales<kXeMoeMmaK<TiledMma>, TiledMma, TCrA, TCrB, SATensor, SBTensor>;

  CUTE_DEVICE XeMoeTensorScaledMma(XeMoeExpertScales<SATensor, SBTensor> const &operands, int m_coord)
      : Base(operands, m_coord, 0, 1) {
    this->copy_scales(0);
  }

  CUTE_DEVICE void load(int) {}
  CUTE_DEVICE void prologue_prefetch(int) {}
  CUTE_DEVICE void prefetch(int, int) {}
};

// MX block scales: one per group_k of K, reloaded every group_k / BLK_K K-tiles and
// prefetched PrefetchDistance K-tiles ahead with A and B, or with ScalesAhead only one
// K-tile ahead of their load (kScalePrefetchLag K-tiles behind A and B).
template <int GroupK, int PrefetchDistance, bool ScalesAhead, class TiledMma, class TCrA, class TCrB,
          class SATensor, class SBTensor>
struct XeMoeMxMma : XeMoeZipScales<GroupK, TiledMma, TCrA, TCrB, SATensor, SBTensor> {
  using Base = XeMoeZipScales<GroupK, TiledMma, TCrA, TCrB, SATensor, SBTensor>;
  using Tile = typename Base::Tile;
  static constexpr int kReloadFactor = cute::max(GroupK / Tile::BLK_K, 1);
  static constexpr int kScalePrefetchDistance =
      ScalesAhead ? cute::min(1, PrefetchDistance) : PrefetchDistance;
  static constexpr int kScalePrefetchLag = PrefetchDistance - kScalePrefetchDistance;
  using PrefetchA = decltype(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyA, Tile::SG_M,
                                                                             Tile::SG_K, GroupK>(
      std::declval<typename Base::TiledCopyA const &>(), 0, 0, 0));
  using PrefetchB = decltype(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyB, Tile::SG_N,
                                                                             Tile::SG_K, GroupK>(
      std::declval<typename Base::TiledCopyB const &>(), 0, 0, 0));

  PrefetchA prefetch_a;
  PrefetchB prefetch_b;

  CUTE_DEVICE XeMoeMxMma(XeMoeExpertScales<SATensor, SBTensor> const &operands, int m_coord, int n_coord,
                         int k_tile_count)
      : Base(operands, m_coord, n_coord, k_tile_count),
        prefetch_a(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyA, Tile::SG_M, Tile::SG_K,
                                                                   GroupK>(get<0>(this->copy_a), m_coord, 0,
                                                                           k_tile_count)),
        prefetch_b(cutlass::gemm::collective::make_scaled_prefetch<typename Base::TiledCopyB, Tile::SG_N, Tile::SG_K,
                                                                   GroupK>(get<0>(this->copy_b), n_coord, 0,
                                                                           k_tile_count)) {}

  CUTE_DEVICE void load(int k_tile) { this->copy_scales(k_tile / kReloadFactor); }

  CUTE_DEVICE void prologue_prefetch(int prefetch_k) {
    if (kScalePrefetchDistance > 0 && prefetch_k - kScalePrefetchLag >= 0) {
      prefetch_scales(prefetch_k - kScalePrefetchLag);
    }
  }

  CUTE_DEVICE void prefetch(int prefetch_k, int k_tile_count) {
    if constexpr (kScalePrefetchDistance > 0) {
      if (prefetch_k - kScalePrefetchLag < k_tile_count) {
        prefetch_scales(prefetch_k - kScalePrefetchLag);
      }
    }
  }

private:
  CUTE_DEVICE void prefetch_scales(int k_tile) {
    cute::prefetch(get<0>(prefetch_a), get<1>(prefetch_a)(_, _, _, k_tile / kReloadFactor));
    cute::prefetch(get<0>(prefetch_b), get<1>(prefetch_b)(_, _, _, k_tile / kReloadFactor));
  }
};

// ---------------------------------------------------------------------------
// make_xe_moe_dtype_mma: picks the tile scale kind and builds it.

// The device-side scale kind, derived once from the Mainloop's dispatch policy and ElementA.
// Mirrors ScaleKind (54_xe35_moe_grouped_gemm_dtypes.hpp) but is not the same enum: this
// header must not pull the example's host types in. Single source of truth: every kind
// decision below reads this one value.
enum class XeMoeDtypeMmaKind { kNone, kInteger, kBlockFp8, kTensor, kMx };

template <class Mainloop, class ElementA>
inline constexpr XeMoeDtypeMmaKind kXeMoeDtypeMmaKind =
    Mainloop::kPlain                 ? XeMoeDtypeMmaKind::kNone
    : std::is_integral_v<ElementA>   ? XeMoeDtypeMmaKind::kInteger
    : Mainloop::kBlockFp8            ? XeMoeDtypeMmaKind::kBlockFp8
    : Mainloop::kGroupK == 0         ? XeMoeDtypeMmaKind::kTensor
                                      : XeMoeDtypeMmaKind::kMx;

// The scale kind of one tile, from the kernel's mainloop dispatch policy and the operand types.
template <class Mainloop, class TilePolicy, class TiledMma, class ElementA, class Operands, class ThrMma,
          class GDTensor, class TCrA, class TCrB>
CUTE_DEVICE auto make_xe_moe_dtype_mma(Operands const &operands, ThrMma const &thr_mma, GDTensor &gD,
                                       TCrA const &, TCrB const &, int m_rows, int m_coord, int n_coord,
                                       int k_tile_count) {
  constexpr XeMoeDtypeMmaKind kind = kXeMoeDtypeMmaKind<Mainloop, ElementA>;
  if constexpr (kind == XeMoeDtypeMmaKind::kNone) {
    return XeMoeBf16Mma{};
  } else {
    using SATensor = decltype(operands.sA);
    using SBTensor = decltype(operands.sB);
    if constexpr (kind == XeMoeDtypeMmaKind::kInteger) {
      static_assert(Mainloop::kBlockFp8 && Mainloop::kGroupN == 1,
                    "INT4 x INT8: fp32 scales per token and per output channel");
      return XeMoeIntegerMma<TiledMma, SATensor, SBTensor>(operands, m_rows, m_coord);
    } else if constexpr (kind == XeMoeDtypeMmaKind::kBlockFp8) {
      using Scratch = decltype(thr_mma.partition_sg_fragment_C(gD));
      return XeMoeBlockFp8Mma<Mainloop::kGroupN, Mainloop::kGroupK, TiledMma, Scratch, SATensor, SBTensor>(
          operands, thr_mma.partition_sg_fragment_C(gD), m_rows, m_coord, n_coord);
    } else if constexpr (kind == XeMoeDtypeMmaKind::kTensor) {
      return XeMoeTensorScaledMma<TiledMma, TCrA, TCrB, SATensor, SBTensor>(operands, m_coord);
    } else {   // XeMoeDtypeMmaKind::kMx
      constexpr bool kScalesAhead =
          TilePolicy::kScalesAhead && std::is_same_v<ElementA, cutlass::float_e2m1_t>;
      return XeMoeMxMma<Mainloop::kGroupK, Mainloop::kPrefetchDistance, kScalesAhead, TiledMma, TCrA, TCrB, SATensor,
                       SBTensor>(operands, m_coord, n_coord, k_tile_count);
    }
  }
}

} // namespace cutlass::gemm::collective
