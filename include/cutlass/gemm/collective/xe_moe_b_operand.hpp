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
    \brief Operand B of the Xe MoE greedy mainloop: how one K-tile of B gets from gmem into
           the MMA B fragment, and the device-side B prepack that feeds it.

    Three paths behind one interface (XeMoeBOperand): prepacked (2D load straight into the MMA
    fragment), prepacked narrow (prepacked load in B's own narrow type, then dequantize_b), and
    unprepacked (2D copy, then a register reorder). "Narrow" is a 4-bit B under a wider A
    (W4A8, e.g. INT4 x INT8): dequantize_b widens it to A's type and the store multiplies the
    accumulator by kAccumulatorScale.

    kXeMoePrepackedB<ElementB> is this build's prepack default for B's width: on for every
    width on the Xe3.5 (CRI) target, off elsewhere.
*/
#pragma once

#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/util/xe_2d_payload.hpp>
#include <cute/arch/xe_util.hpp>

#include "cutlass/layout/matrix.h"
#include "cutlass/gemm/collective/xe_tiled_mma_shape.hpp"

namespace cutlass::gemm::collective {

using namespace cute;

// Operand-layout tensor builder, shared by the mainloop (A, B) and the store epilogue (D) of
// the Xe MoE greedy kernel. B inverts A/D because it is stored (N,K) with operand shape KxN.
// A/D: Row->(c,1), Col->(1,r); B: Row->(1,r), Col->(c,1).
template <class T, class Layout, bool IsBOperand = false>
CUTE_DEVICE auto xe_moe_greedy_tensor(T *ptr, int r, int c) {
  auto shape = make_shape(r, c);
  constexpr bool is_row = cute::is_same_v<Layout, cutlass::layout::RowMajor>;
  constexpr bool unit_first = IsBOperand ? is_row : !is_row;
  if constexpr (cute::is_subbyte_v<T>) {
    // Sub-byte types (mxfp4) need const pointers for 2D block loads.
    auto const_ptr = const_cast<T const *>(ptr);
    if constexpr (unit_first) {
      return make_tensor(make_gmem_ptr(const_ptr), make_layout(shape, make_stride(_1{}, r)));
    } else {
      return make_tensor(make_gmem_ptr(const_ptr), make_layout(shape, make_stride(c, _1{})));
    }
  } else {
    if constexpr (unit_first) {
      return make_tensor(make_gmem_ptr<T>(ptr), make_layout(shape, make_stride(_1{}, r)));
    } else {
      return make_tensor(make_gmem_ptr<T>(ptr), make_layout(shape, make_stride(c, _1{})));
    }
  }
}

// This build's B-prepack default, by B's bit width: on for every width on the Xe3.5 (CRI)
// target (cute::XeVnniPack, the packed format below, static_asserts off-target), off
// elsewhere. One constant per build, not a runtime or override knob.
#if (SYCL_INTEL_TARGET == 35)
template <class ElementB>
inline constexpr bool kXeMoePrepackedB = true;
#else
template <class ElementB>
inline constexpr bool kXeMoePrepackedB = false;
#endif

// bf16 K-atom groups: a bf16 atom is only 16 K, so at SG_N=32 a per-atom message is 1 KB.
// Instead G atoms of one 16-wide N block are stored back to back,
//   [K/(G*kKAtom)][N/16][G atoms][8 K-dwords][16 N]
// so a subgroup's B for one K group is one contiguous run, loaded in messages of <= 32 rows
// (2 KB). Every other width uses G = 1 (cute::XeVnniPack's own grouping).
inline constexpr int kXeMoePrepackedBAtomGroupBf16 = 2;

template <class ElementB>
inline constexpr int kXeMoePrepackedBAtomGroupFor =
    sizeof_bits_v<ElementB> == 16 ? kXeMoePrepackedBAtomGroupBf16 : 1;

// K extent of one expert's B as stored: a prepacked B pads K to whole atom groups (zeros
// past K), so its expert stride and loader extents use the padded K. Equal to K unless K has
// a tail; the host passes the padded value to the kernel as weights_k.
template <class ElementB>
CUTE_HOST_DEVICE constexpr int xe_moe_stored_b_k(int k) {
  if constexpr (kXeMoePrepackedB<ElementB>) {
    return cute::XeVnniPack<sizeof_bits_v<ElementB>, kXeMoePrepackedBAtomGroupFor<ElementB>>::padded_k(k);
  } else {
    return k;
  }
}

// Loads one prepacked B tile straight into the MMA fragment: the host (xe_moe_prepack_b)
// stores B, for every dtype, as the DPAS B register image, so a plain d32 load per K atom
// lands in the fragment registers with no reorder.
template <class ElementB, int SubgroupN, int TileK, int SubgroupsM>
struct XeMoePrepackedBLoader {
  static constexpr int kBits            = sizeof_bits_v<ElementB>;
  static constexpr int kAtomGroup       = kXeMoePrepackedBAtomGroupFor<ElementB>;
  using Pack                            = cute::XeVnniPack<kBits, kAtomGroup>;   // the host's packed format
  static constexpr int kKAtom           = Pack::kAtomK;        // K per DPAS atom
  static constexpr int kRowBytes        = Pack::kRowBytes;     // one DPAS B register
  static constexpr int kNBlock          = Pack::kLanes;        // N lanes per register
  static constexpr int kRowsPerBlock    = Pack::kRowsPerAtom;  // K-dwords per atom
  static constexpr int kNBlocks         = SubgroupN / kNBlock;
  static constexpr int kAtomsPerTile    = TileK / kKAtom;
  static constexpr int kGroupsPerTile   = kAtomsPerTile / kAtomGroup;
  static constexpr int kRowsPerGroup    = kNBlocks * kAtomGroup * kRowsPerBlock;
  // Largest multiple of 8 rows <= 32 that splits the group evenly (one Load type).
  static constexpr int kRowsPerMessage  =
      kRowsPerGroup % 32 == 0 ? 32 : kRowsPerGroup % 24 == 0 ? 24
      : kRowsPerGroup % 16 == 0 ? 16 : 8;
  static constexpr int kMessagesPerGroup = kRowsPerGroup / kRowsPerMessage;
  static constexpr int kMessagesPerTile  = kGroupsPerTile * kMessagesPerGroup;
  static constexpr int kBytesPerLanePerMessage = kRowsPerMessage * 4;
  static_assert(SubgroupN % kNBlock == 0, "prepacked B: SG_N must be a multiple of 16");
  static_assert(TileK % kKAtom == 0, "prepacked B: BLK_K must be a multiple of the DPAS atom K");
  static_assert(kAtomsPerTile % kAtomGroup == 0,
                "prepacked B: BLK_K must hold a whole number of K-atom groups");
  static_assert(kRowsPerMessage <= 32, "prepacked B: message taller than 32 rows");

  using Storage  = cute::uint_bit_t<cute::max(8, kBits)>;
  using Load     = XE_LOAD_2D<32, kRowsPerMessage, kNBlock>;
  using Prefetch = XE_PREFETCH_2D<32, kRowsPerMessage, kNBlock>;
  using RowLayout = decltype(Pack::row_layout(0, 0));

  int *payload        = nullptr;
  RowLayout rows;            // this expert's B, (N block, K atom) -> surface row
  int first_n_block   = 0;   // this SG's first 16-wide N block
  int subgroup_m      = 0;

  CUTE_DEVICE
  XeMoePrepackedBLoader(void const *b_base, int N, int K, int n_coord, int sg_m)
      : rows(Pack::row_layout(N, K)), first_n_block(n_coord / kNBlock), subgroup_m(sg_m) {
    // Surface: 64 B rows, N*K*bits/512 of them, pitch 64 B. Rows past the end (a K-tile past
    // K) read as zero; N-tail rows belong to the next K group but only feed output columns
    // >= N, which the D store drops.
    const int height = static_cast<int>(Pack::rows(N, K));
    payload = cute::intel::block_2d_payload(b_base, kRowBytes, height, kRowBytes, kNBlock,
                                            kRowsPerMessage);
  }

  // The MMA B fragment, re-strided to the message order [K group][N block][atom][V]
  // (identity when kAtomGroup == 1).
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const &frag) {
    if constexpr (kAtomGroup == 1) {
      return frag;
    } else {
      auto value_layout = cute::layout<0>(frag.layout());
      constexpr int V = decltype(size(value_layout))::value;
      static_assert(decltype(cosize(value_layout))::value == V,
                    "prepacked B: fragment atom values must be compact");
      static_assert(decltype(size<1>(frag.layout()))::value == kNBlocks &&
                        decltype(size<2>(frag.layout()))::value == kAtomsPerTile,
                    "prepacked B: fragment must be (atom values, N blocks, K atoms)");
      auto n_layout = make_layout(Int<kNBlocks>{}, Int<V * kAtomGroup>{});
      auto k_layout = [&] {
        if constexpr (kGroupsPerTile == 1) {
          return make_layout(Int<kAtomGroup>{}, Int<V>{});
        } else {
          return make_layout(make_shape(Int<kAtomGroup>{}, Int<kGroupsPerTile>{}),
                             make_stride(Int<V>{}, Int<V * kAtomGroup * kNBlocks>{}));
        }
      }();
      return make_subgroup_tensor(
          make_tensor<typename Fragment::element_type>(
              make_layout(value_layout, n_layout, k_layout)),
          frag.tv_layout());
    }
  }

  CUTE_DEVICE int message_row(int k_tile, int m) const {
    const int group = k_tile * kGroupsPerTile + m / kMessagesPerGroup;
    return Pack::row(rows, first_n_block, group) + (m % kMessagesPerGroup) * kRowsPerMessage;
  }

  template <class Fragment>
  CUTE_DEVICE void load(int k_tile, Fragment &frag) const {
#ifdef __SYCL_DEVICE_ONLY__
    static_assert(decltype(size(frag.shape()))::value * sizeof_bits_v<typename Fragment::value_type> ==
                      kMessagesPerTile * kRowsPerMessage * 32,
                  "prepacked B: fragment size must equal SG_N x BLK_K per subgroup");
    constexpr int kStoragePerMessage = kBytesPerLanePerMessage / sizeof(Storage);
    Storage *dst = reinterpret_cast<Storage *>(raw_pointer_cast(frag.data()));
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, message_row(k_tile, m));
      Load::copy(payload, dst + m * kStoragePerMessage);
    }
#endif
  }

  // Cooperative: the SubgroupsM M-subgroups sharing this N slice split the messages.
  CUTE_DEVICE void prefetch(int k_tile) const {
#ifdef __SYCL_DEVICE_ONLY__
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      if (m % SubgroupsM != subgroup_m) {
        continue;
      }
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, message_row(k_tile, m));
      Prefetch::copy(payload);
    }
#endif
  }
};

// Stand-in when a dtype's prepack is off, so the loader (and its asserts) is never built.
struct XeMoeNoPrepackedBLoader {
  CUTE_DEVICE XeMoeNoPrepackedBLoader(void const *, int, int, int, int) {}
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const &frag) { return frag; }
};

template <class BTensor, int SG_N, int BLK_K, int SG_NUMS_M>
using XeMoePrepackedBLoaderFor = cute::conditional_t<
    kXeMoePrepackedB<std::remove_cv_t<typename BTensor::value_type>>,
    XeMoePrepackedBLoader<std::remove_cv_t<typename BTensor::value_type>, SG_N, BLK_K, SG_NUMS_M>,
    XeMoeNoPrepackedBLoader>;

// The TiledMMA whose B fragment B is loaded into: for an unprepacked narrow B a sibling of
// TiledMma (same tile and subgroup layout) with the DPAS atom of B's own type, so B's load
// and reorder follow B's own width; otherwise TiledMma itself.
template <class ElementB, class TiledMma, bool kConvert>
struct XeMoeWeightTiledMmaFor { using type = TiledMma; };

template <class ElementB, class Atom, class AtomLayout, class Permutation>
struct XeMoeWeightTiledMmaFor<ElementB, TiledMMA<Atom, AtomLayout, Permutation>, true> {
  using TileShape = decltype(TiledMMA<Atom, AtomLayout, Permutation>{}.tile_mnk());
  using type = typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementB>>,
                                       Layout<TileShape>, AtomLayout>::TiledMMA;
};

// Factor the store multiplies the accumulator by to undo dequantize_b's bit placement.
template <class ElementB, class ElementMma, bool kNarrow>
inline constexpr float kXeMoeAccumulatorScale = 1.0f;
template <class ElementB, class ElementMma>
inline constexpr float kXeMoeAccumulatorScale<ElementB, ElementMma, true> =
    Xe_Dequantize_B<ElementB, ElementMma>::AccumulatorScale;

// Operand B of one tile: construct (allocates the fragments), then per K-tile load(k),
// prefetch(k), to_mma(), and fragment() is the MMA B operand. ElementMma is the type the MMA
// reads B as (A's type).
template <class GmemTiledCopyB, class ElementMma, class TiledMma, class BTensor, class GBTensor>
struct XeMoeBOperand {
  static constexpr int SG_N = XeTiledMmaShape<TiledMma>::SG_N;
  static constexpr int BLK_K = XeTiledMmaShape<TiledMma>::BLK_K;
  using ElementB = std::remove_cv_t<typename BTensor::value_type>;
  static constexpr bool kPrepacked = kXeMoePrepackedB<ElementB>;
  static constexpr bool kNarrow = sizeof_bits_v<ElementB> < sizeof_bits_v<ElementMma>;
  static constexpr bool kNarrowUnprepacked = kNarrow && !kPrepacked;
  static_assert(!std::is_integral_v<ElementMma> || (kNarrow && kPrepacked),
                "INT4 x INT8 needs the prepacked int4 B");
  static constexpr float kAccumulatorScale = kXeMoeAccumulatorScale<ElementB, ElementMma, kNarrow>;
  static constexpr int kNarrowNBlocks = SG_N / 16;   // 4-bit DPAS B atoms are 16 N x 64 K
  static constexpr int kNarrowKAtoms = BLK_K / 64;

  using Loader = XeMoePrepackedBLoaderFor<BTensor, SG_N, BLK_K, XeTiledMmaShape<TiledMma>::SG_NUMS_M>;
  using LoadMma = typename XeMoeWeightTiledMmaFor<ElementB, TiledMma, kNarrowUnprepacked>::type;
  using TiledCopy = decltype(get_block_2d_copy_B<GmemTiledCopyB>(std::declval<LoadMma const &>(),
                                                                 std::declval<BTensor const &>()));
  using ThrCopy = decltype(std::declval<TiledCopy &>().get_slice(std::size_t{}));
  using TiledPrefetch = decltype(make_block_2d_prefetch(std::declval<TiledCopy const &>()));
  using ThrPrefetch = decltype(std::declval<TiledPrefetch &>().get_slice(std::size_t{}));
  using GmemTiles = decltype(std::declval<ThrCopy &>().partition_S(std::declval<GBTensor &>()));
  using PrefetchTiles = decltype(std::declval<ThrPrefetch &>().partition_S(std::declval<GBTensor &>()));
  using LoadFragment = decltype(std::declval<ThrCopy &>().partition_sg_fragment_D(
      std::declval<GBTensor &>()(_, _, 0)));
  using ThrMma = decltype(std::declval<TiledMma const &>().get_slice(std::size_t{}));
  using MmaFragment = decltype(Loader::make_fragment(
      std::declval<ThrMma &>().partition_sg_fragment_B(std::declval<GBTensor &>()(_, _, 0))));
  using WeightFragment = cute::conditional_t<
      kNarrowUnprepacked,
      decltype(std::declval<LoadMma const &>().get_slice(std::size_t{}).partition_sg_fragment_B(
          std::declval<GBTensor &>()(_, _, 0))),
      int>;

  Loader loader;
  TiledCopy tiled_copy;
  TiledPrefetch tiled_prefetch;
  GmemTiles tBgB;
  PrefetchTiles pBgB;
  LoadFragment tBrB;
  WeightFragment tCrB_weight;
  MmaFragment tCrB;

  CUTE_DEVICE XeMoeBOperand(TiledMma const &mma, BTensor const &B, GBTensor &gB,
                            std::size_t local_id, int n_coord, int subgroup_m)
      : loader(raw_pointer_cast(B.data()), int(size<0>(B)), int(size<1>(B)), n_coord, subgroup_m),
        tiled_copy(get_block_2d_copy_B<GmemTiledCopyB>(load_mma(mma), B)),
        tiled_prefetch(make_block_2d_prefetch(tiled_copy)),
        tBgB(tiled_copy.get_slice(local_id).partition_S(gB)),
        pBgB(tiled_prefetch.get_slice(local_id).partition_S(gB)),
        tBrB(tiled_copy.get_slice(local_id).partition_sg_fragment_D(gB(_, _, 0))),
        tCrB_weight(make_weight_fragment(local_id, gB)),
        tCrB(Loader::make_fragment(mma.get_slice(local_id).partition_sg_fragment_B(gB(_, _, 0)))) {}

  CUTE_DEVICE void load(int k_tile) {
    if constexpr (kPrepacked && kNarrow) {
      loader.load(k_tile, tBrB);
    } else if constexpr (kPrepacked) {
      loader.load(k_tile, tCrB);   // lands in the MMA fragment
    } else {
      copy(tiled_copy, tBgB(_, _, _, k_tile), tBrB);
    }
  }

  CUTE_DEVICE void prefetch(int k_tile) {
    if constexpr (kPrepacked) {
      loader.prefetch(k_tile);
    } else {
      cute::prefetch(tiled_prefetch, pBgB(_, _, _, k_tile));
    }
  }

  // The loaded K-tile into MMA order. dequantize_b is the in-lane narrow -> wide conversion
  // (cute's generic e2m1 -> e4m3 reorder recurses, which SYCL cannot call).
  CUTE_DEVICE void to_mma() {
    if constexpr (kPrepacked && kNarrow) {
      dequantize_b<kNarrowNBlocks, kNarrowKAtoms>(tBrB, tCrB);
    } else if constexpr (kNarrow) {
      reorder(tBrB, tCrB_weight);
      dequantize_b<kNarrowNBlocks, kNarrowKAtoms, false>(tCrB_weight, tCrB);
    } else if constexpr (!kPrepacked) {
      reorder(tBrB, tCrB);
    }
  }

  CUTE_DEVICE MmaFragment &fragment() { return tCrB; }

private:
  CUTE_DEVICE static LoadMma load_mma(TiledMma const &mma) {
    if constexpr (kNarrowUnprepacked) {
      return LoadMma{};
    } else {
      return mma;
    }
  }

  CUTE_DEVICE static WeightFragment make_weight_fragment(std::size_t local_id, GBTensor &gB) {
    if constexpr (kNarrowUnprepacked) {
      return LoadMma{}.get_slice(local_id).partition_sg_fragment_B(gB(_, _, 0));
    } else {
      return 0;
    }
  }
};

// ---------------------------------------------------------------------------
// Device-side B prepack: lays out num_experts [N, K] B matrices as the DPAS B register
// image XeMoePrepackedBLoader reads, one dword per (K atom, N lane) with no in-kernel
// reorder. The source is each expert's B as an [N, K] matrix, K-contiguous (matching the
// examples' MoeGemmArguments::weights contract before prepacking).

template <class ElementB> class XeMoePrepackPlaceKernel;

// Bytes of the prepacked image of num_experts N x K matrices (the size dst of
// xe_moe_prepack_b must have). Pads K to whole atom groups; equal to
// num_experts*N*K*sizeof_bits<ElementB>/8 only when K is already a multiple.
template <class ElementB>
inline std::size_t xe_moe_prepacked_b_bytes(int num_experts, int N, int K) {
  constexpr int kBits = cute::sizeof_bits_v<ElementB>;
  using Pack = cute::XeVnniPack<kBits, kXeMoePrepackedBAtomGroupFor<ElementB>>;
  return std::size_t(Pack::bytes(N, K, num_experts));
}

// Packs num_experts B matrices (each [N, K], K-contiguous, expert stride N*K elements) from
// device buffer src into device buffer dst (dst_bytes >=
// xe_moe_prepacked_b_bytes<ElementB>(num_experts, N, K); src/dst must not overlap).
// Sub-byte elements (e2m1) pack two per byte; a K tail packs with zeros up to the padded K.
// ElementA is the kernel's activation element: when B is narrower (W4A8), a second kernel
// places each packed dword's bits for the in-register conversion
// (cute::Xe_Dequantize_B<ElementB, ElementA>::place).
// Submitted to queue, not waited for; throws, writing nothing, on a bad shape or an
// undersized dst_bytes.
template <class ElementB, class ElementA = ElementB>
inline sycl::event xe_moe_prepack_b(sycl::queue &queue, void *dst, std::size_t dst_bytes,
                                    const void *src, int num_experts, int N, int K) {
  constexpr int kBits  = cute::sizeof_bits_v<ElementB>;
  constexpr int kGroup = kXeMoePrepackedBAtomGroupFor<ElementB>;
  const int64_t matrix = int64_t(N) * K;
  auto pointer = cute::make_gmem_ptr<ElementB>(src);
  auto shape   = cute::make_shape(N, K, num_experts);
  auto packed  = cute::xe_vnni_pack<kGroup>(
      queue, cute::make_tensor(pointer, cute::make_layout(
                 shape, cute::make_stride(int64_t(K), cute::_1{}, matrix))), dst, dst_bytes);
  if (!packed) {
    throw std::runtime_error("xe_moe_prepack_b: needs N % 16 == 0, K > 0 and dst_bytes >= "
                             "xe_moe_prepacked_b_bytes(num_experts, N, K)");
  }
  if constexpr (kBits < cute::sizeof_bits_v<ElementA>) {
    using Dequantize = cute::Xe_Dequantize_B<ElementB, ElementA>;
    const std::size_t words = xe_moe_prepacked_b_bytes<ElementB>(num_experts, N, K) / 4;
    auto *packed_words = static_cast<uint32_t *>(dst);
    return queue.submit([&](sycl::handler &cgh) {
      cgh.depends_on(*packed);
      cgh.parallel_for<XeMoePrepackPlaceKernel<ElementB>>(
          sycl::range<1>(words), [=](sycl::id<1> w) {
            packed_words[w] = Dequantize::place(packed_words[w]);
          });
    });
  }
  return *packed;
}

} // namespace cutlass::gemm::collective
