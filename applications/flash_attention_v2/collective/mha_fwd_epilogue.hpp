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

#include <sycl/sycl.hpp>
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/detail/layout.hpp"

#include "cute/algorithm/reorder.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cute/container/array_aligned.hpp"

#include "utils/mha_copy_slm.hpp"
#include "utils/mha_varlen.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::collective {

using namespace cute;

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_,        // Shape of output tile, may be larger than P*V GEMM
          class TensorO_,           // 2D slice of global output tensor
          class TiledCopyO_ = void, // Optional TiledCopy for storing O
          class TensorLSE_ = void,  // Optional tensor for storing intermediate exp sums and max logits (split-KV)
          XeStoreCachePolicy StoreCachePolicy_ = XeStoreCachePolicy::kDefault,
          bool EnableLSE_ = false>  // Compile-time gate for the optional per-row LSE output;
                                    // keeps the non-LSE instantiation free of any LSE overhead
class FMHAFwdEpilogue {

public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_,_),0)));
  using ElementO = typename TensorO_::value_type;

  using TensorLSE = TensorLSE_;
  // Lazily derive the element type: conditional_t eagerly instantiates
  // both branches, so `typename void::value_type` (non-split path, TensorLSE_ = void)
  // would be a hard error. Wrap the non-void case in a helper that is only
  // instantiated when TensorLSE_ is an actual tensor type.
  template <class T, bool = is_void_v<T>>
  struct LSETraits { using Element = void; };
  template <class T>
  struct LSETraits<T, false> {
    using Element  = typename T::value_type;
  };
  using ElementLSE  = typename LSETraits<TensorLSE_>::Element;

  static constexpr bool EnableLSE = EnableLSE_;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg) : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout = decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO = decltype(shape_div(take<0,2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
    make_layout(select<1,0>(SGTileShapeO{}),
                Stride<E<1>, E<0>>{})
  ));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  template <class TensorOCopy>
  static auto make_default_tiled_copy_O_base(TensorOCopy const& tensor_o) {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D<StoreCachePolicy_>(TiledMMAPV{}, tensor_o);
    else
      return make_block_2d_copy_D_subtiled<StoreCachePolicy_>(
        TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, tensor_o);
  }

  template <bool IsPackedBlhdO = false, class TensorOCopy>
  static auto make_default_tiled_copy_O(TensorOCopy const& tensor_o) {
    auto default_copy = make_default_tiled_copy_O_base(tensor_o);
    // For 16-bit outputs, pack two values into each d32 block2D(d32.16x8nn).
    // This increases bytes per message and avoids the slower d16 store(d16.16x8nn).
    using DefaultStoreOp = typename decltype(default_copy)::CopyOp;
    // Packed BLHD runs are guaranteed multiples of kBlhdQCopyRows (4) rows, so cap store
    // atom height at 4 when ReduceK == 1 (8-row SG tile) to avoid crossing a run boundary.
    constexpr int kAtomH = (IsPackedBlhdO && DefaultStoreOp::AtomHeight > 4)
        ? 4 : DefaultStoreOp::AtomHeight;
    if constexpr (sizeof_bits_v<ElementO> == 16 && DefaultStoreOp::AtomWidth <= 16) {
      static_assert(DefaultStoreOp::CopyBits == 16 && DefaultStoreOp::AtomWidth % 2 == 0);
      using D32StoreOp = XE_STORE_2D<32, kAtomH,
                                    DefaultStoreOp::AtomWidth, StoreCachePolicy_>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(D32StoreOp{}, TiledMMAPV{}, tensor_o);
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
          D32StoreOp{}, TiledMMAPV{}, atuple_coshape(ReduceFragA{}.tv_layout()),
          ReduceSGLayout{}, tensor_o.stride()).with(tensor_o);
      }
    } else if constexpr (kAtomH != DefaultStoreOp::AtomHeight) {
      using ClampedStoreOp = XE_STORE_2D<DefaultStoreOp::CopyBits, kAtomH,
                                         DefaultStoreOp::AtomWidth, StoreCachePolicy_>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(ClampedStoreOp{}, TiledMMAPV{}, tensor_o);
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
          ClampedStoreOp{}, TiledMMAPV{}, atuple_coshape(ReduceFragA{}.tv_layout()),
          ReduceSGLayout{}, tensor_o.stride()).with(tensor_o);
      }
    } else {
      return default_copy;
    }
  }

  static auto default_tiled_copy_O_helper() {
    return make_default_tiled_copy_O(TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Optional LSE output (only used when EnableLSE; lse_ptr == nullptr skips it).
  // Layout: [batch][num_heads_q][seq_len_qo], base-2 (LSE = max + log2(sum)).
  struct Arguments {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
  };
  struct ParamsLSE {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
  };
  struct ParamsNone {};
  // Without EnableLSE the epilogue stays stateless, so the kernel parameters are unchanged.
  using Params = conditional_t<EnableLSE, ParamsLSE, ParamsNone>;

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe block load infrastructure.
  using AlignedSGTileA_Q = C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) * intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array_aligned<ElementA, size(SGTileShapeA{}) * SGPerWG{}, 16> a_data;
    cute::array_aligned<ElementA,   AlignedSGTileA_Q{} * SGPerWG{}, 16> a_sum_data, a_max_data;
  };

  using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK, SharedStorageNone>;

private:
  SharedStorage &shared;
  Params params;

public:
  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    if constexpr (EnableLSE) {
      return {args.lse_ptr, args.seq_len_qo, args.num_heads_q};
    } else {
      return {};
    }
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const& args) {
    return EnableLSE || args.lse_ptr == nullptr;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const& params_, SharedStorage& shared_) : shared(shared_), params(params_) {}

  // AlignedHeadWindow computes O in the V window's column coordinates. Move the current head's
  // first column to column 0 before storing into the head's own output surface:
  //   new_O[row, c] = old_O[row, c + shift],  shift = 16 * Atoms + lanes.
  // Atoms is the number of whole 16-column DPAS atoms; lanes is the remainder in [0, 15].
  // This moves register values, not the global-memory pointer, and never mixes query rows.
  //
  // The PV accumulator fragment has axes (atom val, q', v', VV). For a fixed row position
  // (v, q), flatten its column-atom axes as n = v' + NV * VV. The 16 subgroup lanes
  // jointly hold each atom: lane l owns column 16 * n + l, not an entire row.
  // Thus a shift needs both another atom in the same lane and, for lanes != 0, a lane shuffle.
  //
  // Example: Atoms=0, lanes=8, showing one row and only two atoms (32 columns).
  // Labels c0...c31 denote old column values; Z denotes a zero-filled value.
  //   before: [c0 ... c15] [c16 ... c31]
  //   after:  [c8 ... c23] [c24 ... c31, Z ... Z (8 zeros)]
  // For destination atom n=0:
  //   destination lane    source lane    source atom    old column
  //          0                 8              0              8
  //          7                15              0             15
  //          8                 0              1             16
  //         15                 7              1             23
  // Atoms=1 adds one more atom (16 columns) to every source in this table.
  //
  // Out-of-tile source columns become zero. The caller guarantees that the full head fits
  // after shifting, so these zeros are beyond the head and are clipped by the output store.
  template <int Atoms, class FragA_>
  CUTLASS_DEVICE static void
  shift_columns_left(FragA_& rA, int lanes) {
    using L = typename FragA_::layout_type;
    static_assert(rank_v<L> == 4, "expected an (atom val, q', v', VV) fragment");
    static_assert(intel::sg_size == 16, "the column shift assumes 16-wide DPAS atoms on a 16-lane subgroup");
    constexpr int NVal = decltype(size<0>(L{}))::value;
    constexpr int NQ   = decltype(size<1>(L{}))::value;
    constexpr int NV   = decltype(size<2>(L{}))::value;
    constexpr int NVV  = decltype(size<3>(L{}))::value;
    constexpr int NN   = NV * NVV;
    using T = typename FragA_::element_type;
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    int  const lane = sg.get_local_linear_id();
    // This is a SENDER-side test: source lane j must offer the next atom when j < lanes.
    // The corresponding receiver is lane (j - lanes + 16) % 16, whose source crossed an atom.
    bool const wrap = lane < lanes;
    // Each RECEIVER fetches from this lane. In the example, destination lane 8 reads lane 0.
    int  const src_lane = (lane + lanes) & 15;
    auto at = [&](int n, int v, int q) -> T {
      // Unflatten the column-atom index; missing atoms supply zeros instead of reading rA.
      return n < NN ? rA(v, q, n % NV, n / NV) : T(0);
    };
    CUTLASS_PRAGMA_UNROLL
    // Ascending order is safe in place: sources are in atom n or later. Each subgroup shuffle
    // reads the selected lanes' source values before this iteration overwrites the destination.
    for (int n = 0; n < NN; n++) {
      CUTLASS_PRAGMA_UNROLL
      for (int q = 0; q < NQ; q++) {
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < NVal; v++) {
          T x = at(n + Atoms, v, q);
          if (lanes != 0) {
            // Every sender prepares w; select_from_group returns w from src_lane.
            // Example: sender lane 0 offers atom n+1 to receiver lane 8, not atom n.
            T const w = wrap ? at(n + Atoms + 1, v, q) : x;
            x = sycl::select_from_group(sg, w, src_lane);
          }
          rA(v, q, n % NV, n / NV) = x;
        }
      }
    }
  }

  // ShiftQRows: the tile's O rows start q_row_shift rows into O (head-packed prefill tiles).
  template <bool ShiftQRows = false, typename TensorOView, typename QVCoord, typename FragSPRow>
  CUTLASS_DEVICE
  void
  operator()(TensorOView const& O,      // Global O tensor: (q,v) or ((q,g),v)
             FragA          & tArA,     // O accumulator:   (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,   // Softmax row-wise partial sum (per-lane, deferred hreduce)
             QVCoord          blk_qv,   // WG tile indices: (q,v)
             int              thr_id,   // Work-item ID
             int              head_q,   // Query-head index (for LSE output)
             int              idx_b,    // Batch index (for LSE output)
             float            v_scale = 1.0f,   // Per-tensor V dequant scale (fp8 path)
             AlignedHeadWindowOffsets head_window = {},
             int              q_row_shift = 0) {

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = [&]() {
      if constexpr (CollectiveMainloop::kFullSumInMainloop) {
        return tA_sum;
      } else {
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
      }
    }();

    // Reduce k-blocks of A and A_sum across WG, if needed.
    int const q_tile_base = int(get<0>(blk_qv)) * int(get<0>(TileShapeO{}))
                          + (ShiftQRows ? q_row_shift : 0);
    int const total_q_rows = (!ShiftQRows && !CollectiveMainloop::AlignedHeadWindow)
                           ? int(size<0>(O))
                           : -1;
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id, q_tile_base, total_q_rows);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    if constexpr (EnableLSE) {
      if (params.lse_ptr != nullptr)
        store_lse(O, rA, rA_max, rA_sum, blk_qv, thr_id, head_q, idx_b);
    } else {
      (void) rA_max; (void) head_q; (void) idx_b;
    }

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      // Fully-masked rows only arise with causal masking (seq_len_kv < seq_len_qo);
      // emit 0 instead of 0/0 = NaN to match the reference.
      if constexpr (CollectiveMainloop::CausalMask) {
        if (rA_sum(i) == ElementA(0)) {
          rA_sum(i) = ElementA(0);
          continue;
        }
      }
      ElementA const inv_sum = ElementA(sycl::native::recip(float(rA_sum(i))));
      if constexpr (CollectiveMainloop::PerTensorScale ||
                    (CollectiveMainloop::F8kvF16mma && !CollectiveMainloop::BlockScale))
        rA_sum(i) = ElementA(v_scale) * inv_sum;
      else
        rA_sum(i) = inv_sum;
    }

    constexpr bool IsPackedBlhdO =
        is_tuple<decltype(shape<0>(TensorOView{}))>::value;
    auto copy_surface = [&]() {
      if constexpr (IsPackedBlhdO) {
        // One run of evenly spaced rows; the run index is the third mode.
        return make_tensor(
            O.data(),
            make_layout(
                make_shape(int(get<0>(shape<0>(O))), int(size<1>(O)), _1{}),
                make_stride(int(get<0>(stride<0>(O))), stride<1>(O), int(get<1>(stride<0>(O))))));
      } else {
        return O;
      }
    }();

    /* Tile output */
    Tensor cO = [&]() {                                    // (q*g,v,1)
      Tensor cO_full = make_identity_tensor(make_shape(int(size<0>(O)), int(size<1>(O)), _1{}));
      if constexpr (CollectiveMainloop::AlignedHeadWindow) {
        static_assert(!IsPackedBlhdO, "AlignedHeadWindow does not support packed BLHD O");
        // The head's output starts o_d_offset columns and o_row_offset rows into
        // the (64 B-aligned) O surface.
        return domain_offset(make_coord((ShiftQRows ? q_row_shift : 0) + head_window.o_row_offset,
                                        head_window.o_d_offset, 0), cO_full);
      } else if constexpr (ShiftQRows) {
        return domain_offset(make_coord(q_row_shift, 0, 0), cO_full);
      } else {
        return cO_full;
      }
    }();
    auto tile_shape_o = append(TileShapeO{}, _1{});
    auto tile_coord_o = append(blk_qv, 0);
    Tensor gO = local_tile(cO, tile_shape_o, tile_coord_o);  // (q,v,1)
    auto cO_store = [&]() {
      if constexpr (IsPackedBlhdO) {
        const int run = int(get<0>(shape<0>(O)));
        const int total_rows = int(size<0>(O));
        return cute::lazy::transform(cO, [=](auto coord) {
          const int packed_row = int(get<0>(coord));
          // Rows of a partial tile start past the surface height, so the store drops them.
          return packed_row >= total_rows
              ? make_coord(run, get<1>(coord), 0)
              : make_coord(packed_row % run, get<1>(coord), packed_row / run);
        });
      } else {
        return cO;
      }
    }();
    Tensor gO_store = local_tile(cO_store, tile_shape_o, tile_coord_o);

    /* Prepare slices */
    auto copy_o = [&]() {
      if constexpr (IsPackedBlhdO) {
        static_assert(is_void_v<TiledCopyO_>,
                      "Packed BLHD output requires the default stride-aware copy");
        return make_default_tiled_copy_O<true>(copy_surface);
      } else {
        return TiledCopyO{copy_surface};
      }
    }();
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO_store);

    /* Rescale + reorder */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    if constexpr (CollectiveMainloop::AlignedHeadWindow) {
      static_assert(ReduceK{} == _1{}, "AlignedHeadWindow does not support K-split subgroups");
      int const o_shift = head_window.o_shift();
      // The accumulator columns are the V window's; the head starts o_shift columns in.
      // The kernel keeps o_shift below 32 (one 64 B row segment of 16-bit data).
      // Split o_shift into whole atoms and remaining lanes; e.g. 24 = 1 * 16 + 8.
      if (o_shift >= 16) {
        shift_columns_left<1>(rA, o_shift - 16);
      } else if (o_shift != 0) {
        shift_columns_left<0>(rA, o_shift);
      }
    }
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  // Split-KV version: computes the locally-normalized output for one KV split
  // and stores its softmax statistics (exp sum + max logit). With multiple
  // splits, a subsequent reduction kernel merges these partial outputs with a
  // numerically stable log-sum-exp rescale. Assumes decode with GQA query heads
  // (and, when seq_len_qo > 1, query positions) packed into the Q tile.
  template <typename QVCoord, typename FragSPRow, typename StatsTensor>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,               // Global partial O tensor: (q,v)
             FragA          & tArA,            // O accumulator:   (q,v)
             FragARow       & tA_max,          // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,          // Softmax row-wise partial sum
             QVCoord          blk_qv,          // WG tile indices: (q,v)
             int              thr_id,          // Work-item ID
             StatsTensor     const& exp_sums,    // Global exp sum tensor:   (q,partition)
             StatsTensor     const& max_logits,  // Global max logits tensor:(q,partition)
             int              partition_id,      // Partition computed by this WG
             int              num_packed_rows,  // Total packed Q rows (seq_len_qo * head_group_q)
             float            v_scale = 1.0f) { // Per-tensor V dequant scale (fp8 path)

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = [&]() {
      if constexpr (CollectiveMainloop::kFullSumInMainloop) {
        return tA_sum;
      } else {
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
      }
    }();

    // Reduce k-blocks of A, A_max and A_sum across WG, if needed.
    int const q_tile_base = int(get<0>(blk_qv)) * int(get<0>(TileShapeO{}));
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id, q_tile_base, num_packed_rows);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Tile output and recover each thread's actual output coordinates. */
    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    // Store the softmax statistics per packed Q row directly from the 1D row fragments rA_sum / rA_max,
    // selecting only subgroups whose output tile starts at V coordinate 0.
    {
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      int const lane = int(sg.get_local_linear_id());
      int const q_base = sycl::group_broadcast(sg, int(get<0>(tOgO(0))), 0);
      int const v_base = sycl::group_broadcast(sg, int(get<1>(tOgO(0))), 0);
      constexpr int kSGTileO_Q = decltype(size<0>(SGTileShapeO{}))::value;
      using SumTV = decltype(rA_sum.tv_layout());
      using MaxTV = decltype(rA_max.tv_layout());
      static_assert(rank_v<SumTV> == 1 &&
                    decltype(size(SumTV{}))::value == kSGTileO_Q &&
                    is_same_v<SumTV, MaxTV> &&
                    decltype(rA_sum.size())::value == ceil_div(kSGTileO_Q, intel::sg_size),
                    "Direct split-KV stats store requires 1D subgroup-interleaved row fragments");
      if (v_base == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < rA_sum.size(); i++) {
          int const local_q = i * intel::sg_size + lane;
          int const stats_row = q_base + local_q;
          if (local_q < kSGTileO_Q && stats_row < num_packed_rows) {
            exp_sums(stats_row, partition_id) = static_cast<ElementLSE>(rA_sum(i));
            max_logits(stats_row, partition_id) = static_cast<ElementLSE>(rA_max(i));
          }
        }
      }
    }

    /* Complete local softmax normalization; the reduce kernel multiplies the sum back. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      // Fully-masked rows only arise with causal masking (seq_len_kv < seq_len_qo);
      // emit 0 instead of 0/0 = NaN to match the reference.
      if constexpr (CollectiveMainloop::CausalMask) {
        if (rA_sum(i) == ElementA(0)) {
          rA_sum(i) = ElementA(0);
          continue;
        }
      }
      ElementA const inv_sum = ElementA(sycl::native::recip(float(rA_sum(i))));
      if constexpr (CollectiveMainloop::PerTensorScale ||
                    (CollectiveMainloop::F8kvF16mma && !CollectiveMainloop::BlockScale))
        rA_sum(i) = ElementA(v_scale) * inv_sum;
      else
        rA_sum(i) = inv_sum;
    }

    /* Rescale + reorder */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  // Writes the base-2 log-sum-exp (LSE = max + log2(sum)) of every Q row in this
  // WG tile to params.lse_ptr ([batch][num_heads_q][seq_len_qo]). Must be called
  // with the un-inverted row sums, so the per-tensor V scale does not leak into it.
  template <typename QVCoord, typename RFragA, typename RFragARow>
  CUTLASS_DEVICE
  void
  store_lse(TensorO2D const& O,
            RFragA    const& rA,
            RFragARow const& rA_max,
            RFragARow const& rA_sum,
            QVCoord          blk_qv,
            int              thr_id,
            int              head_q,
            int              idx_b) {
    using namespace cute;

    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);
    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    // rA and tOrO do not necessarily enumerate their values in the same order
    // (the O store reorders rA into tOrO), so build the LSE in rA order and
    // reorder it the same way before pairing it with the tOgO coordinates.
    auto rA_lse = make_subgroup_tensor(make_fragment_like<float>(rA.tensor()), rA.tv_layout());
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++) {
      rA_lse(i) = static_cast<float>(broadcast<0>(rA_max, rA, i))
                + sycl::log2(static_cast<float>(broadcast<0>(rA_sum, rA, i)));
    }
    auto tO_lse = make_subgroup_tensor(make_fragment_like<float>(tOrO.tensor()), tOrO.tv_layout());
    cute::reorder(rA_lse, tO_lse);

    // Each (q,v) element is owned by exactly one work-item; writing only the
    // v == 0 element writes every Q row exactly once.
    int const rows = params.seq_len_qo;
    float* lse = params.lse_ptr + (int64_t(idx_b) * params.num_heads_q + head_q) * int64_t(rows);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tO_lse.size(); i++) {
      auto coord = tOgO(i);
      int q = int(get<0>(coord));
      if (int(get<1>(coord)) == 0 && q < rows)
        lse[q] = tO_lse(i);
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow, typename FragSPRow>
  CUTLASS_DEVICE
  decltype(auto)
  reduce_A(FragA        & tArA,     // O accumulator:   (q,v)
           FragARow     & tA_max,   // Softmax row-wise max accumulator
           FragSPRow    & tA_sum,   // Softmax row-wise partial sum (per-lane)
           int            thr_id,   // Work-item ID
           int            q_tile_base = 0,
           int            total_q_rows = -1) {

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      int sg_thr_id = assert_uniform(thr_id);
      MHA_ASSUME(sg_thr_id >= 0);
      auto thr_vak = group<1,3>(TiledMMAPV{}.get_thr_layout_vmnk()).get_flat_coord(sg_thr_id);
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups */
      auto shape_A     = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{}/ReduceK{});
      auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{}/ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2,4>(flat_divide(make_ordered_layout(shape_A, Step<_1,_0,_2,_3>{}), SGTileShapeO{}));
      auto sA_row_stride = make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                                       AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(append(SGTileShapeO{}, shape(ReduceSGLayout{})),
                                   append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto basis1 = make_basis_like(take<0,1>(SGTileShapeO{}));
      auto sA_row_coords = make_layout(
          append(take<0,1>(SGTileShapeO{}), shape(ReduceSGLayout{})),
          append(basis1, make_stride(get<0>(product_each(zip(take<0,1>(SGTileShapeO{}), basis1))), _0{})));

      auto sA     = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),     sA_layout);      // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile), sA_row_coords);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile), sA_row_coords);
      copy_block_r2s(tArA, sA(_,_,_,k_blk,a_tile), sA_coords);

      bool active = (k_blk      < size(ReduceSGLayout{}))
                 || (ReduceK{} == size(ReduceSGLayout{}));    // help compiler out
      if constexpr (ReduceK{} >= 8 && size<0>(TileShapeO{}) == 16) {
        // On 16-row 8-way reductions (e.g. GQA=10 padded to BLK_Q=16), each active subgroup owns
        // 1 row, so skipping OOB Q rows saves full 8-way SLM reduction + store traffic
        auto thr_vmnk = TiledMMAPV{}.get_thr_layout_vmnk().get_flat_coord(sg_thr_id);
        int const sg_q_base = q_tile_base + int(get<1>(thr_vmnk)) * int(get<0>(SGTileShapeA{}));
        int const sg_q_start = sg_q_base + (int(k_blk) % int(ReduceSGQ{})) * int(get<0>(SGTileShapeO{}));
        active = active && ((total_q_rows < 0) || (sg_q_start < total_q_rows));
      }

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_,k_blk,kr,a_tile), sA_row_coords(_,0), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_max(i) = sycl::max(rA_max(i), rA_kmax[kr](i));
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce. */
        ReduceFragARow rA_sum_read[ReduceK{}];
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_sum(_,k_blk,kr,a_tile), sA_row_coords(_,0), rA_sum_read[kr]);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < rA_sum.size(); i++) {
          rA_sum(i) = rA_sum_read[0](i) * rA_kmax[0](i);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum.size(); i++) {
            rA_sum(i) += rA_sum_read[kr](i) * rA_kmax[kr](i);
          }
        }

        if constexpr (ReduceK{} >= 8) {
          // Double-buffer sA SLM reads on 8-way reductions (ReduceFragA is 1x128 = 8 GRFs)
          // after rA_sum finishes so rA_read does not overlap rA_sum_read live ranges.
          ReduceFragA rA_read[2];
          copy_block_s2r(sA(_,_,k_blk,0,a_tile), sA_coords(_,_,0), rA_read[0]);
          CUTLASS_PRAGMA_UNROLL
          for (int kr = 0; kr < ReduceK{}; kr++) {
            if (kr + 1 < ReduceK{}) {
              copy_block_s2r(sA(_,_,k_blk,kr + 1,a_tile), sA_coords(_,_,0), rA_read[(kr + 1) & 1]);
            }
            auto const& cur = rA_read[kr & 1];
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < cur.size(); i++) {
              if (kr == 0) {
                rA(i) = cur(i) * broadcast<0>(rA_kmax[0], rA, i);
              } else {
                rA(i) += cur(i) * broadcast<0>(rA_kmax[kr], rA, i);
              }
            }
          }
        } else {
          CUTLASS_PRAGMA_UNROLL
          for (int kr = 0; kr < ReduceK{}; kr++) {
            ReduceFragA rA_read;
            copy_block_s2r(sA(_,_,k_blk,kr,a_tile), sA_coords(_,_,0), rA_read);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < rA_read.size(); i++) {
              if (kr == 0) {
                rA(i) = rA_read(i) * broadcast<0>(rA_kmax[0], rA, i);
              } else {
                rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
              }
            }
          }
        }
      }
      return std::make_tuple(rA, rA_max, rA_sum, active);
    }
  }
};


} // namespace MHA_NAMESPACE::collective
