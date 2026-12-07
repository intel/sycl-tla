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
    \brief The D store of the Xe MoE greedy mainloop: the plain 2D store (xe_moe_store_tile),
           the deferred accumulator park/flush (XeMoeDeferredStore), and the mxfp4 bf16
           in-place last K-tile (xe_moe_last_ktile_bf16_inplace). The INT4 x INT8 rescale
           before the store is XeMoeIntegerMma::rescale, in xe_moe_mma.hpp.

           XeMoeStorePolicy doubles as the dispatch policy of this file's
           cutlass::epilogue::collective::CollectiveEpilogue specialization, which owns the D
           store: building the expert's D tensor and the deferred-store state (Store) the
           mainloop's operator() stores into.
*/
#pragma once

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include "cutlass/trace.h"
#include "cutlass/gemm/collective/xe_moe_b_operand.hpp"

namespace cutlass::epilogue::collective {

// Declared by cutlass/epilogue/collective/collective_epilogue.hpp; forward-declared here so
// this header can specialize it without pulling in every other epilogue's includes.
template <class DispatchPolicy, class... Args>
class CollectiveEpilogue;

using namespace cute;
using cutlass::gemm::collective::xe_moe_greedy_tensor;

// A tile's D-store policy, picked per dtype kernel config:
//   Defer:       this tile kind parks its fp32 accumulator in shared storage instead of
//                storing D at its own end; the next tile of the kind stores it as it starts.
//   PeelFirstKTile: the deferring tile runs K-tile 0 without accumulation (null accumulator
//                source) instead of zero-filling the accumulator (MX block-scale paths only).
//   InPlace:     a non-deferring tile's last K-tile writes bf16 D in place.
//   ScalesAhead: mxfp4 tiles prefetch their MX block scales one K-tile ahead.
template <bool Defer, bool PeelFirstKTile, bool InPlace, bool ScalesAhead>
struct XeMoeStorePolicy {
  static constexpr bool kDefer = Defer;
  static constexpr bool kPeelFirstKTile = PeelFirstKTile;
  static constexpr bool kInPlace = InPlace;
  static constexpr bool kScalesAhead = ScalesAhead;
};
using XeMoeStorePolicyOff = XeMoeStorePolicy<false, false, false, false>;
// MX block-scale kernels (mxfp8, mxfp4): defer, peeling the first K-tile instead of a
// zero-fill.
using XeMoeStorePolicyDeferPeeled = XeMoeStorePolicy<true, true, false, false>;
// Tensor- and float-block-scaled kernels (fp8 tensor, fp8 block): defer without the peel.
using XeMoeStorePolicyDefer = XeMoeStorePolicy<true, false, false, false>;

// True when two subgroup fragments hold the tile in the same (thread, value) order.
template <class SrcTensor, class DstTensor>
CUTE_HOST_DEVICE constexpr bool xe_moe_same_order() {
  using SType = typename SrcTensor::element_type;
  using DType = typename DstTensor::element_type;
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<SType>(
      project_strides(cute::declval<SrcTensor>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<DType>(
      project_strides(cute::declval<DstTensor>().tv_layout())));
  using RL = decltype(coalesce(composition(right_inverse(DL{}), SL{})));   // src idx -> dst idx
  if constexpr (!is_static_v<RL> || decltype(rank(RL{}))::value != 1) {
    return false;
  } else {
    return is_constant_v<1, decltype(stride<0>(RL{}))> &&
           decltype(size(RL{}))::value == decltype(size(SL{}))::value;
  }
}

// fp32 accumulator -> D: reorder into the store fragment, then the 2D store.
template <class TiledCopyD, class Accumulator, class StoreFragment, class GTensor>
CUTE_DEVICE void xe_moe_store_tile(TiledCopyD const &tiled_copy_d, Accumulator const &acc,
                                   StoreFragment &tCrD_final, GTensor &tCgD) {
  reorder(acc, tCrD_final);
  copy(tiled_copy_d, tCrD_final, tCgD);
}

// Undo a narrow B's dequantize_b bit placement before the store.
template <class Accumulator>
CUTE_DEVICE void xe_moe_scale_accumulator(Accumulator &acc, float scale) {
  CUTE_UNROLL
  for (int i = 0; i < decltype(size(acc.shape()))::value; ++i) acc(i) *= scale;
}

// ---------------------------------------------------------------------------
// Store atoms in row-major issue order (consecutive stores complete each 64-byte line),
// kSlots at a time through kSlots prepared block-2D payloads; between groups each payload
// moves by the static (dx, dy) from the atom it stored to the one it stores next.

template <int A, class GLayout>
CUTE_HOST_DEVICE constexpr auto xe_moe_atom_offset() {
  return make_arithmetic_tuple(_0{}, _0{}) + GLayout{}(_0{}, Int<A>{});
}

template <int N>
struct XeMoeStoreOrder {
  int atom[N];   // issue slot -> atom
  int row[N];    // atom -> row offset from atom 0
  int col[N];    // atom -> column offset from atom 0
};

template <class GLayout, int XMode, int YMode, int... As>
CUTE_HOST_DEVICE constexpr XeMoeStoreOrder<int(sizeof...(As))>
xe_moe_store_order(cute::int_sequence<As...>) {
  constexpr int N = int(sizeof...(As));
  XeMoeStoreOrder<N> o{{As...},
                      {int(get<YMode>(xe_moe_atom_offset<As, GLayout>()))...},
                      {int(get<XMode>(xe_moe_atom_offset<As, GLayout>()))...}};
  for (int i = 1; i < N; ++i) {
    for (int j = i; j > 0; --j) {
      const int a = o.atom[j - 1], b = o.atom[j];
      if (!(o.row[b] < o.row[a] || (o.row[b] == o.row[a] && o.col[b] < o.col[a]))) {
        break;
      }
      o.atom[j - 1] = b;
      o.atom[j] = a;
    }
  }
  return o;
}

template <class GLayout, int XMode, int YMode, int NAtoms, int... Js>
CUTE_HOST_DEVICE constexpr auto xe_moe_ring_atoms(cute::int_sequence<Js...>) {
  constexpr auto o = xe_moe_store_order<GLayout, XMode, YMode>(cute::make_int_sequence<NAtoms>{});
  return cute::int_sequence<o.atom[Js]...>{};
}

template <int XMode, int YMode, int DX, int DY>
CUTE_HOST_DEVICE constexpr auto xe_moe_xy_delta() {
  static_assert((XMode == 0 && YMode == 1) || (XMode == 1 && YMode == 0),
                "xe_moe_xy_delta: expects a rank-2 store coordinate");
  if constexpr (XMode == 0) {
    return make_coord(Int<DX>{}, Int<DY>{});
  } else {
    return make_coord(Int<DY>{}, Int<DX>{});
  }
}

template <class Layout>
CUTE_HOST_DEVICE constexpr auto xe_moe_atom_columns(Layout const &layout) {
  auto flat = flatten(layout);
  return group<1, decltype(rank(flat))::value>(flat);
}

template <int kSlots, class TiledCopyD, class FragmentAtoms, class GmemAtoms, class Prepared>
struct XeMoeStoreRing {
  static constexpr int kXMode = xe2d_copy_x_mode_v<TiledCopyD>;
  static constexpr int kYMode = xe2d_copy_y_mode_v<TiledCopyD>;
  static constexpr int kAtomValues = decltype(size<0>(FragmentAtoms{}))::value;
  static constexpr int kAtoms = decltype(size<1>(FragmentAtoms{}))::value;
  static constexpr int kGroups = ceil_div(kAtoms, kSlots);
  static_assert(kAtomValues == 8, "store ring: expects 8 bf16 values per lane per store atom");
  static_assert(decltype(size<1>(GmemAtoms{}))::value == kAtoms, "store ring: atom count");
  static_assert(is_static_v<FragmentAtoms> && is_static_v<GmemAtoms>,
                "store ring: store coordinates need a static layout");
  static constexpr auto kOrder = xe_moe_store_order<GmemAtoms, kXMode, kYMode>(make_int_sequence<kAtoms>{});

  Prepared prepared;   // one payload per slot

  static constexpr int group_slots(int group) { return cute::min(kSlots, kAtoms - group * kSlots); }

  static constexpr int chunk(int group, int slot) {
    return FragmentAtoms{}(0, kOrder.atom[group * kSlots + slot]) / kAtomValues;
  }

  template <int Group>
  CUTE_DEVICE void advance() {
    if constexpr (Group > 0) {
      constexpr int g = Group * kSlots;
      for_each(make_seq<group_slots(Group)>{}, [&](auto jj) {
        constexpr int j = decltype(jj)::value;
        constexpr int dy = kOrder.row[kOrder.atom[g + j]] - kOrder.row[kOrder.atom[g + j - kSlots]];
        constexpr int dx = kOrder.col[kOrder.atom[g + j]] - kOrder.col[kOrder.atom[g + j - kSlots]];
        prepared.template advance<j>(xe_moe_xy_delta<kXMode, kYMode, dx, dy>());
      });
    }
  }
};

template <int kSlots, class TiledCopyD, class DstProto, class GTensor>
CUTE_DEVICE auto make_xe_moe_store_ring(TiledCopyD const &tiled_copy_d, DstProto const &dst_proto,
                                        GTensor &tCgD) {
  auto fragment_atoms = xe_moe_atom_columns(dst_proto.layout());
  auto gmem_atoms = make_tensor(tCgD.data(), xe_moe_atom_columns(tCgD.layout()));
  using FragmentAtoms = decltype(fragment_atoms);
  using GmemAtoms = decltype(gmem_atoms.layout());
  constexpr int kAtoms = decltype(size<1>(FragmentAtoms{}))::value;
  auto prepared = prepare_payloads(
      tiled_copy_d, gmem_atoms,
      xe_moe_ring_atoms<GmemAtoms, xe2d_copy_x_mode_v<TiledCopyD>, xe2d_copy_y_mode_v<TiledCopyD>, kAtoms>(
          make_int_sequence<cute::min(kSlots, kAtoms)>{}));
  return XeMoeStoreRing<kSlots, TiledCopyD, FragmentAtoms, GmemAtoms, decltype(prepared)>{prepared};
}

// ---------------------------------------------------------------------------
// Deferred D store: a deferring tile (the Normal kernel's large tile, when its config's
// store policy defers) does not store D at its own end. Its fp32 accumulator stays parked in
// the kernel's shared accumulator storage and the next deferring tile stores it as it
// starts, so the persistent loop's per-tile decode runs while the last DPAS chain drains
// instead of after the epilogue. The kernel flushes the parked tile before a tile of any
// other kind and after its last tile.
inline constexpr int kXeMoeDeferRingSlots = 8;

// Every tile stores D at its own end (XeMoeStorePolicyOff).
struct XeMoeNoDefer {
  static constexpr bool kPeelFirstKTile = false;
};

template <class DTensor>
struct XeMoePendingStore {
  bool valid = false;
  int m_off = 0;    // M-row origin of the parked tile
  int n_tile = 0;   // N tile index of the parked tile
  DTensor D;        // (M,N) output tensor of its expert
};

template <class TiledMMA>
CUTE_HOST_DEVICE constexpr int xe_moe_acc_values() {
  using Tile = decltype(select<0, 1>(TiledMMA{}.tile_mnk()));
  return decltype(size(TiledMMA{}.get_slice(0).partition_fragment_C(
      make_identity_tensor(Tile{}))))::value;
}

template <class... TiledMMAs>
CUTE_HOST_DEVICE constexpr int xe_moe_max_acc_values() {
  int values = 0;
  ((values = cute::max(values, xe_moe_acc_values<TiledMMAs>())), ...);
  return values;
}

template <int NBuf, class TiledCopyD, class AccTensor, class DstProto, class GTensor>
CUTE_DEVICE void xe_moe_store_acc_ring(TiledCopyD const &tiled_copy_d, AccTensor const &acc,
                                       DstProto const &dst_proto, GTensor &tCgD) {
  using DstT = typename DstProto::element_type;
  auto ring = make_xe_moe_store_ring<NBuf>(tiled_copy_d, dst_proto, tCgD);
  using Ring = decltype(ring);
  static_assert(decltype(size(acc.shape()))::value == Ring::kAtoms * Ring::kAtomValues,
                "xe_moe_store_acc_ring: fragment sizes differ");
  using SrcVec = intel::vector_t<float, 8>;
  using DstVec = intel::vector_t<uint16_t, 8>;
  auto rS = make_tensor(recast_ptr<SrcVec>(acc.data()), make_layout(Int<Ring::kAtoms>{}));
  auto buffers = make_tensor<DstT>(Shape<Int<Ring::kAtomValues>, Int<NBuf>>{});
  auto rR = recast<DstVec>(buffers);
  using Converter = cutlass::NumericConverter<cutlass::bfloat16_t, float,
                                              cutlass::FloatRoundStyle::round_to_nearest>;
  for_each(make_seq<Ring::kGroups>{}, [&](auto gi) {
    constexpr int g = decltype(gi)::value;
    CUTE_UNROLL
    for (int j = 0; j < Ring::group_slots(g); ++j) Converter::convert(rS(Ring::chunk(g, j)), rR(j));
    ring.template advance<g>();
    for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      cute::copy(tiled_copy_d, ring.prepared, Int<j>{}, buffers(_, j));
    });
  });
}

template <class GmemTiledCopyD, class TiledMMA, class AccStore, class DTensor>
CUTE_DEVICE void xe_moe_store_parked(TiledMMA const &mma, AccStore &acc_store, DTensor &D,
                                     int m_off, int wg_n, int local_id) {
  auto wg_tile = mma.tile_mnk();
  Tensor cD = domain_offset(make_coord(m_off, 0), make_identity_tensor(D.shape()));
  Tensor gD = local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_d = get_block_2d_copy_D<GmemTiledCopyD>(mma, D);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto acc_proto = thr_mma.partition_sg_fragment_C(gD);          // layout only
  auto tCrD = make_subgroup_tensor(make_tensor(acc_store.data(), acc_proto.layout()),
                                   acc_proto.tv_layout());
  auto dst_proto = thr_copy_d.partition_sg_fragment_S(gD);
  auto tCgD = thr_copy_d.partition_D(gD);
  if constexpr (cute::is_same_v<typename DTensor::element_type, bfloat16_t> &&
                xe_moe_same_order<decltype(tCrD), decltype(dst_proto)>()) {
    xe_moe_store_acc_ring<kXeMoeDeferRingSlots>(tiled_copy_d, tCrD, dst_proto, tCgD);
  } else {
    xe_moe_store_tile(tiled_copy_d, tCrD, dst_proto, tCgD);
  }
}

// Kernel-lifetime deferred-store state: one fp32 accumulator storage sized for the largest
// of TiledMMAs, which every tile of the kernel accumulates in, plus the parked tile.
template <class DTensor, class StorePolicy, class... TiledMMAs>
struct XeMoeDeferredStore {
  using Policy = StorePolicy;
  static constexpr bool kPeelFirstKTile = StorePolicy::kPeelFirstKTile;
  static constexpr int kAccumulatorValues = xe_moe_max_acc_values<TiledMMAs...>();
  using Accumulator = decltype(make_tensor<float>(Int<kAccumulatorValues>{}));

  Accumulator accumulator{};
  XeMoePendingStore<DTensor> parked{};

  template <class ThrMma, class GDTensor>
  CUTE_DEVICE auto accumulator_for(ThrMma const &thr_mma, GDTensor &gD) {
    auto proto = thr_mma.partition_sg_fragment_C(gD);   // layout only
    static_assert(decltype(size(proto.shape()))::value <= kAccumulatorValues,
                  "XeMoeDeferredStore: shared accumulator smaller than this tile's");
    return make_subgroup_tensor(make_tensor(accumulator.data(), proto.layout()), proto.tv_layout());
  }

  template <class GmemTiledCopyD, class ParkedTiledMMA>
  CUTE_DEVICE void store_parked(ParkedTiledMMA const &parked_mma) {
    const int local_id =
        int(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_linear_id());
    xe_moe_store_parked<GmemTiledCopyD>(parked_mma, accumulator, parked.D, parked.m_off, parked.n_tile,
                                       local_id);
  }

  CUTE_DEVICE void park(int m_off, int n_tile, DTensor const &D) {
    parked.valid = true;
    parked.m_off = m_off;
    parked.n_tile = n_tile;
    parked.D = D;
  }

  template <class GmemTiledCopyD, class ParkedTiledMMA>
  CUTE_DEVICE void flush(ParkedTiledMMA const &parked_mma) {
    if (parked.valid) {
      store_parked<GmemTiledCopyD>(parked_mma);
      parked.valid = false;
    }
  }
};

// The tile's fp32 accumulator: its own fragment, or the deferred store's shared storage.
template <class Store, class ThrMma, class GDTensor>
CUTE_DEVICE auto xe_moe_make_accumulator(Store &store, ThrMma const &thr_mma, GDTensor &gD) {
  if constexpr (std::is_same_v<Store, XeMoeNoDefer>) {
    return thr_mma.partition_sg_fragment_C(gD);
  } else {
    return store.accumulator_for(thr_mma, gD);
  }
}

// ---------------------------------------------------------------------------
// MXFP4 last K-tile with the bf16 output in place. The final bdpas of each 8 x 16
// accumulator block writes its bf16 result over the first half of the block's fp32
// registers (the BDPAS atom's in_place<bf16>() variant), and D is block-2D stored from
// there: no fp32 -> bf16 epilogue and no bf16 store fragment.

template <int Chunks>
struct XeMoeChunkBlocks {
  int m[Chunks];
  int n[Chunks];
};

template <class AccLayout>
CUTE_HOST_DEVICE constexpr auto xe_moe_chunk_blocks() {
  constexpr int M = decltype(size<1>(AccLayout{}))::value;
  constexpr int N = decltype(size<2>(AccLayout{}))::value;
  XeMoeChunkBlocks<M * N> t{};
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const int c = AccLayout{}(0, m, n) / 8;
      t.m[c] = m;
      t.n[c] = n;
    }
  }
  return t;
}

// Software scheduling fence: the finalizer moves no instruction across it.
CUTE_DEVICE void xe_moe_sched_fence() {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("fence_sw\n");
#endif
}

// Spins turns of an empty loop: a delay that keeps no register and touches no memory.
CUTE_DEVICE void xe_moe_spin(int32_t spins) {
  for (int32_t spin = 0; spin < spins; ++spin) xe_moe_sched_fence();
}

// The accumulator blocks run in D-store order, kGroup blocks at a time: inner K steps
// 0..KI-2 accumulate in fp32 and step KI-1 writes bf16 in place. Group g is stored once
// group g + kLag has issued its bdpas, so no store waits on the bdpas that produce it;
// software fences keep the finalizer from moving the stores into the bdpas chain.
// kMma == false only stores (no K-tile: `acc` is cleared, and zero fp32 bits read as bf16
// zeros). `acc` is (V, M, N); A / B are the (V, M, K) / (V, N, K) MX zip operands.
template <bool kMma, class TiledMma, class ATensor, class BTensor, class AccTensor,
          class TiledCopyD, class DstProto, class GTensor>
CUTE_DEVICE void xe_moe_last_ktile_bf16_inplace(TiledMma const &mma, ATensor const &A,
                                                BTensor const &B, AccTensor &acc,
                                                TiledCopyD const &tiled_copy_d,
                                                DstProto const &dst_proto, GTensor &tCgD) {
  constexpr int kGroup = 4;
  constexpr int kLag = 1;
  using AccT = typename AccTensor::element_type;
  using DstT = typename DstProto::element_type;
  static_assert(cute::is_same_v<AccT, float> && cute::is_same_v<DstT, bfloat16_t>,
                "xe_moe_last_ktile_bf16_inplace: fp32 accumulator and bf16 output only");
  static_assert(xe_moe_same_order<AccTensor, DstProto>(),
                "xe_moe_last_ktile_bf16_inplace: accumulator and store fragment orders differ");
  auto ring = make_xe_moe_store_ring<kGroup>(tiled_copy_d, dst_proto, tCgD);
  using Ring = decltype(ring);
  using AccL = remove_cvref_t<decltype(acc.layout())>;
  static_assert(is_static_v<AccL>, "xe_moe_last_ktile_bf16_inplace: static accumulator layout");
  static_assert(decltype(rank(acc.layout()))::value == 3 &&
                    decltype(size<0>(acc.layout()))::value == Ring::kAtomValues &&
                    decltype(size<1>(acc.layout()) * size<2>(acc.layout()))::value == Ring::kAtoms,
                "xe_moe_last_ktile_bf16_inplace: one accumulator block per store atom");
  using StoreOp = xe_store_with_src_bits_t<typename xe2d_copy_base_t<TiledCopyD>::CopyOp,
                                           sizeof_bits_v<AccT>>;
  using InPlaceMma = decltype(MMA_Atom<XE_BDPAS_TT<8, AccT, cutlass::float_e2m1_t,
                                                   cutlass::float_e2m1_t, AccT>>{}
                                  .template in_place<DstT>());
  constexpr auto kBlk = xe_moe_chunk_blocks<AccL>();
  auto store_group = [&](auto gi) {
    constexpr int g = decltype(gi)::value;
    ring.template advance<g>();
    for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      StoreOp::copy(ring.prepared.payloads[j],
                    raw_pointer_cast(acc.data()) + Ring::chunk(g, j) * Ring::kAtomValues);
    });
  };
  if constexpr (kMma) {
    constexpr int KI = decltype(size<2>(B))::value;
    auto mma_group = [&](auto gi) {
      constexpr int g = decltype(gi)::value;
      for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
        constexpr int c = Ring::chunk(g, decltype(jj)::value);
        constexpr int m = kBlk.m[c];
        constexpr int n = kBlk.n[c];
        static_assert(AccL{}(0, m, n) == c * Ring::kAtomValues, "xe_moe_last_ktile_bf16_inplace: chunk map");
        auto acc_mn = acc(_, m, n);
        CUTE_UNROLL
        for (int k = 0; k < KI - 1; ++k) {
          cute::gemm(mma, acc_mn, A(_, m, k), B(_, n, k), acc_mn);
        }
        cute::gemm(InPlaceMma{}, acc_mn, A(_, m, KI - 1), B(_, n, KI - 1), acc_mn);
      });
    };
    for_each(make_seq<Ring::kGroups + kLag>{}, [&](auto gi) {
      constexpr int g = decltype(gi)::value;
      if constexpr (g < Ring::kGroups) {
        mma_group(Int<g>{});
        xe_moe_sched_fence();
      }
      if constexpr (g >= kLag) {
        store_group(Int<g - kLag>{});
        xe_moe_sched_fence();
      }
    });
  } else {
    for_each(make_seq<Ring::kGroups>{}, [&](auto gi) { store_group(gi); });
  }
}

// ---------------------------------------------------------------------------
// The Xe MoE greedy D store, a CollectiveEpilogue specialization on the XeMoeStorePolicy
// dispatch policy. ElementD/LayoutD/GmemTiledCopyD build the expert's D tensor (make_D);
// TiledMMAs (the kernel's large and small tiles) size the shared accumulator of Store when
// StorePolicy defers (xe_moe_max_acc_values above).
template <bool Defer, bool PeelFirstKTile, bool InPlace, bool ScalesAhead, class ElementD_, class LayoutD_,
          class GmemTiledCopyD_, class... TiledMMAs>
class CollectiveEpilogue<XeMoeStorePolicy<Defer, PeelFirstKTile, InPlace, ScalesAhead>, ElementD_, LayoutD_,
                         GmemTiledCopyD_, TiledMMAs...> {
public:
  using DispatchPolicy = XeMoeStorePolicy<Defer, PeelFirstKTile, InPlace, ScalesAhead>;
  using ElementD = ElementD_;
  using LayoutD = LayoutD_;
  using GmemTiledCopyD = GmemTiledCopyD_;
  using DTensor = decltype(xe_moe_greedy_tensor<ElementD, LayoutD>(static_cast<ElementD *>(nullptr), 0, 0));
  static constexpr bool kDefer = DispatchPolicy::kDefer;
  using Store = cute::conditional_t<kDefer, XeMoeDeferredStore<DTensor, DispatchPolicy, TiledMMAs...>, XeMoeNoDefer>;

  // Host-side arguments: the epilogue-owned field of the kernel's MoeGemmArguments.
  struct Arguments {
    ElementD *outputs = nullptr;
  };

  // Device-ready arguments: the output pointer and N, the stride make_D needs.
  struct Params {
    ElementD *outputs = nullptr;
    int32_t N = 0;
  };

  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const &problem_shape, Arguments const &args,
                                        void * /*workspace*/) {
    return Params{args.outputs, problem_shape.N};
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const &, Arguments const &) {
    return 0;
  }

  // A 64-byte-aligned D, N > 0, and the block 2D store's row pitch in bytes a
  // multiple of 4 (CUTE_ENABLE_XE_BLOCK_2D_ASSERT,
  // cute/atom/copy_traits_xe_2d.hpp: "misaligned block 2D tensor pitch").
  template <class ProblemShape>
  static bool can_implement(ProblemShape const &problem_shape, Arguments const &args) {
    constexpr int kPitchAlignBytes = 4;
    const int64_t d_pitch_bytes = int64_t(problem_shape.N) * cute::sizeof_bits_v<ElementD> / 8;
    bool implementable = problem_shape.N > 0 &&   // D is row-sized: null when every expert is empty
                         (d_pitch_bytes % kPitchAlignBytes == 0) &&
                         reinterpret_cast<uintptr_t>(args.outputs) % 64 == 0;
    if (!implementable) {
      CUTLASS_TRACE_HOST(
          "  CAN IMPLEMENT: XeMoeStoreEpilogue needs a 64-byte-aligned D and a 4-byte-aligned block 2D row pitch.\n");
    }
    return implementable;
  }

  // The expert's D tensor: row_offset locates the expert inside the
  // launch's row-major outputs.
  CUTE_DEVICE auto make_D(Params const &params, int64_t row_offset, int32_t rows) const {
    return xe_moe_greedy_tensor<ElementD, LayoutD>(params.outputs + row_offset * params.N, rows, params.N);
  }
};

} // namespace cutlass::epilogue::collective
