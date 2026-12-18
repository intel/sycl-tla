/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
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
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#include <cute/tensor.hpp>
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/platform/platform.h"
#include "cutlass/tensor_ref.h"
#include <optional>
#include <type_traits>

// Public API header — lightweight (cutlass/cutlass.h + sycl/sycl.hpp only,
// no device code), so it is safe to pull into this device-only path. Provides
// gdn::kChunkSize as the single source of truth for the chunk size.
#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule.hpp"

/*! \file
 *  \brief CuTe GEMM helpers computing C += op(A) * op(B) into the caller's
 *  register fragment, so calls chain with no round trip through memory.
 *  Naming: one letter per operand in A B C order, T = gmem, Q = SLM, S = regs.
 *  Ported from Intel-authored code in vllm-xpu-kernels
 *  csrc/xpu/gdn_attn/xe_2/gemm.hpp. */

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace gdn::detail {

using namespace cute;

/* k-tiles prefetched ahead in the TTS k-loop. Three covers one block2D round
 * trip at the tile sizes here without pinning a fourth descriptor pair. */
static constexpr int kPrefetchDist = 3;

/* Widen/narrow bf16 through the SYCL type, which IGC lowers to one native BF mov;
 * cutlass::bfloat16_t's memcpy bit trick costs two serial ALU ops instead.
 * Both directions are bit-identical to the cutlass path. */
template <class T>
CUTE_DEVICE float widen_to_float(T const& v) {
  if constexpr (cute::is_same_v<cute::remove_cvref_t<T>, cutlass::bfloat16_t>) {
    sycl::ext::oneapi::bfloat16 b;
    __builtin_memcpy(&b, &v, sizeof(b));
    return static_cast<float>(b);
  } else {
    return static_cast<float>(v);
  }
}

template <class T>
CUTE_DEVICE T narrow_from_float(float f) {
  if constexpr (cute::is_same_v<T, cutlass::bfloat16_t>) {
    sycl::ext::oneapi::bfloat16 b = f;
    T r;
    __builtin_memcpy(&r, &b, sizeof(r));
    return r;
  } else {
    return static_cast<T>(f);
  }
}

/* Scale one k-slice of A in place. The three phases are split into batches of
 * kScaleBatch so IGC gets that many independent widen->mul->narrow chains instead
 * of serializing all of them through one scratch register. */
static constexpr int kScaleBatch = 4;

template <int kElems, class ATensor>
CUTE_DEVICE void scale_a_kslice(ATensor& tCrA, int base, float scale) {
  using TA = typename cute::remove_cvref_t<ATensor>::element_type;
  CUTE_UNROLL
  for (int e0 = 0; e0 < kElems; e0 += kScaleBatch) {
    float t[kScaleBatch];
    CUTE_UNROLL
    for (int b = 0; b < kScaleBatch; ++b) {
      if (e0 + b < kElems) t[b] = widen_to_float(tCrA[base + e0 + b]);
    }
    CUTE_UNROLL
    for (int b = 0; b < kScaleBatch; ++b) {
      if (e0 + b < kElems) t[b] *= scale;
    }
    CUTE_UNROLL
    for (int b = 0; b < kScaleBatch; ++b) {
      if (e0 + b < kElems) tCrA[base + e0 + b] = narrow_from_float<TA>(t[b]);
    }
  }
}

template <
    class ATensor,
    class BTensor,
    class SGCTensor,
    class TiledMMA>
/* gemm_TTS_k_multi: C += diag(K_multi[k]) * A(gmem) * B(gmem)^T
 * Each k-slice of A is scaled by K_multi[...] before its DPAS, folding a
 * per-token diagonal weight into the multiply without a separate pass. */
CUTE_DEVICE void gemm_TTS_k_multi(
    ATensor const& A,  // (M,K)
    BTensor const& B,  // (N,K)
    SGCTensor& tCrC,   // (M,N)
    int wg_m,          // m tile start id
    int wg_n,          // n tile start id
    TiledMMA const& mma,
    float* K_multi) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();
  auto sg = item.get_sub_group();
  int sg_local_id = sg.get_local_linear_id();

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());

  auto wg_tile = mma.tile_mnk();

  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));  // (BLK_M,BLK_K,k)
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));  // (BLK_N,BLK_K,k)

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);

  auto thr_prefetch_A = prefetch_a.get_slice(local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(local_id);

  auto pAgA = thr_prefetch_A.partition_S(gA);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  constexpr auto barrier_scope = SPIRVScope::ScopeWorkgroup;

  int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  int k_tile_prefetch = 0;

  CUTE_UNROLL
  for (; k_tile_prefetch < kPrefetchDist && k_tile_prefetch < k_tile_count;
      k_tile_prefetch++) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    barrier_arrive(barrier_scope);

    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    reorder(tBrB, tCrB);

    using TA = typename ATensor::element_type;
    Tensor A_frag = make_tensor<TA>(tCrA.layout());
    static constexpr auto I = decltype(size<0>(A_frag))::value;
    static constexpr auto J = decltype(size<1>(A_frag))::value;
    static constexpr auto K = decltype(size<2>(A_frag))::value;
    static constexpr int mma_K = 16;

    CUTE_UNROLL
    for (int k = 0; k < K; ++k) {
      float scale = K_multi[k_tile * get<2>(wg_tile) + k * mma_K + sg_local_id];
      scale_a_kslice<I * J>(tCrA, k * I * J, scale);
    }

    cute::gemm(mma, tCrA, tCrB, tCrC);

    barrier_wait(barrier_scope);
  }
}

template <
    class A1Tensor,
    class A2Tensor,
    class BTensor,
    class C1SGCTensor,
    class C2SGCTensor,
    class TiledMMA>
/* gemm_TTS_shareB_multi_tile: C1 += A1*B^T and C2 += A2*B^T in one k-loop, so B
 * loads and reorders once per k-tile. Sliced by tile_local_id, no k-loop barrier. */
CUTE_DEVICE void gemm_TTS_shareB_multi_tile(
    int tile_local_id,   // caller-supplied, 0..size(mma)-1
    A1Tensor const& A1,  // (M,K)
    A2Tensor const& A2,  // (M,K)
    BTensor const& B,    // (N,K)
    C1SGCTensor& tCrC1,  // (M,N)
    C2SGCTensor& tCrC2,  // (M,N)
    int wg_m,            // m tile start id
    int wg_n,            // n tile start id
    TiledMMA const& mma) {
  Tensor cA1 = make_identity_tensor(A1.shape());
  Tensor cA2 = make_identity_tensor(A2.shape());
  Tensor cB = make_identity_tensor(B.shape());

  auto wg_tile = mma.tile_mnk();

  Tensor gA1 = local_tile(
      cA1, select<0, 2>(wg_tile), make_coord(wg_m, _));  // (BLK_M,BLK_K,k)
  Tensor gA2 = local_tile(
      cA2, select<0, 2>(wg_tile), make_coord(wg_m, _));  // (BLK_M,BLK_K,k)
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));  // (BLK_N,BLK_K,k)

  auto copy_a1 = get_block_2d_copy_A<void>(mma, A1);
  auto copy_a2 = get_block_2d_copy_A<void>(mma, A2);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);

  auto thr_mma = mma.get_slice(tile_local_id);
  auto thr_copy_a1 = copy_a1.get_slice(tile_local_id);
  auto thr_copy_a2 = copy_a2.get_slice(tile_local_id);
  auto thr_copy_b = copy_b.get_slice(tile_local_id);

  auto tCrA1 = thr_mma.partition_sg_fragment_A(gA1(_, _, 0));
  auto tCrA2 = thr_mma.partition_sg_fragment_A(gA2(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));

  auto tA1rA1 = thr_copy_a1.partition_sg_fragment_D(gA1(_, _, 0));
  auto tA2rA2 = thr_copy_a2.partition_sg_fragment_D(gA2(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tA1gA1 = thr_copy_a1.partition_S(gA1);
  Tensor tA2gA2 = thr_copy_a2.partition_S(gA2);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto prefetch_b = make_block_2d_prefetch(copy_b);

  auto thr_prefetch_A1 = prefetch_a1.get_slice(tile_local_id);
  auto thr_prefetch_A2 = prefetch_a2.get_slice(tile_local_id);
  auto thr_prefetch_B = prefetch_b.get_slice(tile_local_id);

  auto pA1gA1 = thr_prefetch_A1.partition_S(gA1);
  auto pA2gA2 = thr_prefetch_A2.partition_S(gA2);
  auto pBgB = thr_prefetch_B.partition_S(gB);

  int k_tile_count = ceil_div(shape<1>(B), get<2>(wg_tile));
  int k_tile_prefetch = 0;

  CUTE_UNROLL
  for (; k_tile_prefetch < kPrefetchDist && k_tile_prefetch < k_tile_count;
      ++k_tile_prefetch) {
    prefetch(prefetch_a1, pA1gA1(_, _, _, k_tile_prefetch));
    prefetch(prefetch_a2, pA2gA2(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  /* No WG barriers here: the copy/reorder/DPAS are all register-private per
   * lane, so the former split barrier was pure over-sync. */
  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    copy(copy_a1, tA1gA1(_, _, _, k_tile), tA1rA1);
    copy(copy_a2, tA2gA2(_, _, _, k_tile), tA2rA2);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a1, pA1gA1(_, _, _, k_tile_prefetch));
      prefetch(prefetch_a2, pA2gA2(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }

    reorder(tA1rA1, tCrA1);
    reorder(tA2rA2, tCrA2);
    reorder(tBrB, tCrB);

    cute::gemm(mma, tCrA1, tCrB, tCrC1);
    cute::gemm(mma, tCrA2, tCrB, tCrC2);
  }
}

/* ---- Sub-group-scoped tile load / store -----------------------------------
 * For the block inverse, where one sub-group owns a whole matrix: slice by the
 * sub-group-local lane id and take no barrier, since a WG barrier can deadlock
 * across grid-stride streams of different length. */
/* Copy fragments load straight into the MMA fragment's registers: same MMA, so
 * the copy->MMA reorder() is an identity and aliasing skips it and a set of GRFs. */

/* Aliasing a copy fragment onto an MMA fragment is only valid while their
 * TV-layouts agree; a different atom would break it silently. */
template <class MMAFrag, class CopyFrag>
CUTE_DEVICE void assert_aliasable_frag(MMAFrag const& mma_frag,
                                       CopyFrag const& copy_frag) {
  static_assert(
      is_same_v<decltype(coalesce(project_strides(mma_frag.tv_layout()))),
                decltype(coalesce(project_strides(copy_frag.tv_layout())))>,
      "MMA and 2D-copy fragments disagree on their coalesced TV-layout: "
      "cannot alias their registers, use reorder() instead");
  static_assert(cosize_v<decltype(copy_frag.layout())> <=
                    cosize_v<decltype(mma_frag.layout())>,
                "2D-copy fragment is larger than the MMA fragment it aliases: "
                "the load would write past the MMA fragment's registers");
}

/* In-place C = -C on a register fragment: block forward substitution ends
 * every block with a sign flip. */
template <class SGCTensor>
CUTE_DEVICE void negate_frag(SGCTensor& tCrC) {
  CUTE_UNROLL
  for (int i = 0; i < tCrC.size(); ++i) {
    tCrC(i) *= -1.0f;
  }
}

/* A fragment is sub-viewable only while it is one compact run in row order; a
 * gap would make sub_frag() below a copy rather than a view. */
template <class Frag>
CUTE_DEVICE void assert_compact_frag(Frag const&) {
  using Layout_t = decltype(declval<Frag>().layout());
  static_assert(
      is_same_v<decltype(coalesce(declval<Layout_t>())),
                Layout<Int<cosize_v<Layout_t>>, _1>>,
      "fragment is not one compact run: a sub-block of it is not contiguous, "
      "so it cannot be viewed without a copy");
}

/* Sub-block (m,k) of a larger A fragment: a view aliasing `outer`'s registers
 * with `blk`'s TV-layout (shape only), so gemm()/reorder() see a fragment. */
template <class OuterFrag, class BlockFrag, class M, class K>
CUTE_DEVICE auto sub_frag(OuterFrag& outer, BlockFrag const& blk, M m, K k) {
  assert_compact_frag(outer);
  assert_compact_frag(blk);
  auto outer_layout = outer.layout();
  auto blk_layout = blk.layout();
  /* Both are (atom row, m iteration, k iteration), so the sub-block starts
   * where its first iteration does and runs contiguously from there. */
  auto offset =
      outer_layout(_0{}, m * size<1>(blk_layout), k * size<2>(blk_layout));
  return make_subgroup_tensor(make_tensor(outer.data() + offset, blk_layout),
                              blk.tv_layout());
}

/* Store C fragment `src` to tile (i,j) of `cL`'s coordinate space, staging the
 * reorder through `stg`. `mn_tile` is the (M,N) tile, i.e. select<0,1>(mnk). */
template <class Atom, class ThrCopy, class CTensor, class Tile, class SrcFrag,
          class StgFrag, class I, class J>
CUTE_DEVICE void store_sg_tile(Atom const& atom, ThrCopy const& thr_copy,
                               CTensor const& cL, Tile const& mn_tile,
                               SrcFrag const& src, StgFrag& stg, I i, J j) {
  Tensor gD = local_tile(cL, mn_tile, make_coord(i, j));
  reorder(src, stg);
  copy(atom, stg, thr_copy.partition_D(gD));
}

/* Load (M,K) tile (m,k) of `cL` into A fragment `frag`, aliasing the copy layout
 * onto its registers. Payload prepared, else CSE folds two loads into one. */
template <class Atom, class ThrCopy, class CTensor, class Tile, class Frag,
          class M, class K>
CUTE_DEVICE void load_sg_tile_A(Atom const& atom, ThrCopy const& thr_copy,
                                CTensor const& cL, Tile const& mk_tile,
                                Frag& frag, M m, K k) {
  Tensor gA = local_tile(cL, mk_tile, make_coord(m, k));
  auto cpr = thr_copy.partition_sg_fragment_D(gA);
  assert_aliasable_frag(frag, cpr);
  Tensor alias = make_tensor(frag.data(), cpr.layout());
  auto payload = prepare_payloads(atom, thr_copy.partition_S(gA));
  copy(atom, payload, alias);
}

/* Load (N,K) tile (n,k) of `cB` into B fragment `frag`, the B-side twin of
 * load_sg_tile_A. Lets a caller issue B loads well ahead of the DPAS that
 * consumes them. */
template <class Atom, class ThrCopy, class CTensor, class Tile, class Frag,
          class N, class K>
CUTE_DEVICE void load_sg_tile_B(Atom const& atom, ThrCopy const& thr_copy,
                                CTensor const& cB, Tile const& nk_tile,
                                Frag& frag, N n, K k) {
  Tensor gB = local_tile(cB, nk_tile, make_coord(n, k));
  auto cpr = thr_copy.partition_sg_fragment_D(gB);
  assert_aliasable_frag(frag, cpr);
  Tensor alias = make_tensor(frag.data(), cpr.layout());
  auto payload = prepare_payloads(atom, thr_copy.partition_S(gB));
  copy(atom, payload, alias);
}

/* A TiledCopy moving SLM <-> an MMA-shaped register fragment: borrow a block2D
 * atom's TV layout and tiler, swap in UniversalCopy, since block2D cannot
 * address SLM. `BlockCopy` must share the SLM tensor's element type and tiler;
 * the transfer unit is one element (the B fragment has no stride-1 run). */
template <class T, class BlockCopy>
CUTE_DEVICE auto make_slm_copy(BlockCopy const&) {
  return TiledCopy<
      Copy_Atom<UniversalCopy<T>, T>,
      typename BlockCopy::TiledLayout_TV,
      typename BlockCopy::Tiler_MN>{};
}

/* ---- Lane-blocked SLM tiles for DPAS B operands ---------------------------
 * A (64 n, 64 k) bf16 tile stored as the dpas B register image itself: for each
 * (k-atom, 16-wide n-block), lane n holds the 32 B run k = 0..15 of column n,
 * dword j = (k = 2j, 2j+1). Element (n, k) lives at byte
 *   (k/16)*2048 + (n/16)*512 + (n%16)*32 + (k%16)*2.
 * A B operand loads as 8 d32x8 messages per k-tile, 512 contiguous bytes per
 * message, and a C fragment -- whose lane t holds column t + 16h, m = 0..15 --
 * stores into it as two 32 B runs with no cross-lane traffic, instead of the
 * one d16 message per element of make_slm_copy above. */
static constexpr int kSlmBTileBytes = 64 * 64 * 2;
static constexpr int kSlmBAtomBytes = 16 * 64 * 2;   // one k-atom, all 64 n
static constexpr int kSlmBNBlockBytes = 16 * 16 * 2; // one k-atom, 16 n
static constexpr int kSlmBLaneBytes = 32;

/* Decorated local-space pointers: SLM address arithmetic stays 32-bit. */
using SlmPtr = sycl::decorated_local_ptr<char>::pointer;
using SlmCPtr = sycl::decorated_local_ptr<const char>::pointer;

/* One lane's 32 B run. A plain aggregate copied whole, so it moves as vector
 * messages and lands straight in the fragment's registers; 16 B alignment is
 * what a fragment guarantees. */
struct alignas(16) SlmLaneRun {
  uint32_t w[8];
};
using SlmLaneRunCPtr = sycl::decorated_local_ptr<const SlmLaneRun>::pointer;
using SlmLaneRunPtr = sycl::decorated_local_ptr<SlmLaneRun>::pointer;

/* Stores a (16 m, 32 n) fp32 C fragment, narrowed to T, as rows k = m of the
 * B tile: the producer's M index is the consumer's contracted index, and lane
 * t's column t + 16h is one 32 B run. The narrowing is one coalesced reorder. */
template <class T, class CFrag>
CUTE_DEVICE void store_C_frag_slm_B(CFrag const& tSrC, SlmPtr tile, int sg_m,
                                    int sg_n, int lane) {
  static_assert(sizeof(T) == 2, "lane-blocked SLM tiles are 16-bit");
  static_assert(decltype(cute::size(typename CFrag::layout_type{}))::value == 32,
                "C fragment must be (16 m, 32 n) per sub-group");
  auto tSrC_n = make_subgroup_tensor(make_tensor<T>(tSrC.layout()),
                                     tSrC.tv_layout());
  /* Same layout both sides, so this is a pure narrow. Element-wise through the
   * SYCL type, which lowers to one native `mov :bf :f` (RNE); cute::reorder's
   * f32->bf16 path rounds with a three-op add/shift sequence instead. */
  CUTE_UNROLL
  for (int i = 0; i < 32; ++i) {
    tSrC_n(i) = narrow_from_float<T>(tSrC(i));
  }
  CUTE_UNROLL
  for (int h = 0; h < 2; ++h) {
    *reinterpret_cast<SlmLaneRunPtr>(
        tile + sg_m * kSlmBAtomBytes + (2 * sg_n + h) * kSlmBNBlockBytes +
        lane * kSlmBLaneBytes) =
        *reinterpret_cast<const SlmLaneRun*>(&tSrC_n(16 * h));
  }
}

/* ---- Packed DPAS B operands ------------------------------------------------
 * The dpas B source is read as dwords, and a lane-blocked run *is* that dword
 * image. The sub-group's B tile is therefore held as packed dwords,
 * (8 dwords, 2 n-atoms, 4 k-atoms); cute::gemm hands each atom's 8 dwords to
 * the dpas untouched, with no dword -> bf16 re-layout in front of each dpas. */
using RawBVec = intel::vector_t<uint32_t, 8>;
using PackedBFrag = decltype(make_tensor<uint32_t>(Layout<Shape<_8, _2, _4>>{}));

template <class T>
CUTE_DEVICE void load_B_raw_slm(PackedBFrag& B, SlmCPtr tile, int sg_n, int lane) {
  static_assert(sizeof(T) == 2, "lane-blocked SLM tiles are 16-bit");
  static_assert(sizeof(RawBVec) == sizeof(SlmLaneRun));
  auto rB = recast<RawBVec>(B);  // (k-atom ka, n-block h) at rB(2 * ka + h)
  CUTE_UNROLL
  for (int ka = 0; ka < 4; ++ka) {
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      auto src = reinterpret_cast<SlmLaneRunCPtr>(
          tile + ka * kSlmBAtomBytes + (2 * sg_n + h) * kSlmBNBlockBytes +
          lane * kSlmBLaneBytes);
      rB(2 * ka + h) = sycl::bit_cast<RawBVec>(*src);
    }
  }
}

/* scale_B_rows_raw: B(k, n) *= s[k] on a packed B tile, k the contracted index.
 * Dword j of k-atom ka holds k = 16 ka + 2 j in its low half and k + 1 in its
 * high half, the same for both n-blocks (the lane-blocked layout above). */
template <class T>
CUTE_DEVICE void scale_B_rows_raw(PackedBFrag& B, const float* s) {
  static_assert(sizeof(T) == 2, "packed B tiles are 16-bit");
  CUTE_UNROLL
  for (int ka = 0; ka < 4; ++ka) {
    CUTE_UNROLL
    for (int j = 0; j < 8; ++j) {
      const float s_lo = s[16 * ka + 2 * j];
      const float s_hi = s[16 * ka + 2 * j + 1];
      CUTE_UNROLL
      for (int h = 0; h < 2; ++h) {
        const uint32_t w = B(j, h, ka);
        const uint16_t w_lo = static_cast<uint16_t>(w);
        const uint16_t w_hi = static_cast<uint16_t>(w >> 16);
        T lo, hi;
        __builtin_memcpy(&lo, &w_lo, sizeof(lo));
        __builtin_memcpy(&hi, &w_hi, sizeof(hi));
        lo = narrow_from_float<T>(widen_to_float(lo) * s_lo);
        hi = narrow_from_float<T>(widen_to_float(hi) * s_hi);
        uint16_t o_lo, o_hi;
        __builtin_memcpy(&o_lo, &lo, sizeof(o_lo));
        __builtin_memcpy(&o_hi, &hi, sizeof(o_hi));
        B(j, h, ka) = static_cast<uint32_t>(o_lo) | (static_cast<uint32_t>(o_hi) << 16);
      }
    }
  }
}

/* mask_A_exact: A(m, k) *= exp(min(a[m] - a[k], 0)) on an MMA-layout A fragment
 * of the (tile_m, tile_k) tile, each element's (m, k) taken from the same
 * partition of the identity tensor. The min clamps the m < k side, which the
 * callers' operands hold as zeros, so it cannot reach Inf and turn 0 into NaN
 * (as in launch 1's A mask). */
template <class AFrag, class TiledMMA>
CUTE_DEVICE void mask_A_exact(int local_id, AFrag& tCrA, const float* a,
                              TiledMMA const& mma) {
  using T = typename AFrag::element_type;
  Tensor cA = make_identity_tensor(select<0, 2>(mma.tile_mnk()));
  Tensor tCcA = mma.get_slice(local_id).partition_A(cA);
  constexpr int kVals = decltype(cute::size(typename AFrag::layout_type{}))::value;
  static_assert(decltype(cute::size(typename decltype(tCcA)::layout_type{}))::value == kVals,
                "the coordinate partition must match the fragment value for value");
  CUTE_UNROLL
  for (int i = 0; i < kVals; ++i) {
    const auto c = tCcA(i);
    const float e = sycl::native::exp(
        sycl::fmin(a[int(get<0>(c))] - a[int(get<1>(c))], 0.0f));
    tCrA(i) = narrow_from_float<T>(widen_to_float(tCrA(i)) * e);
  }
}

/* scale_C_rows_exp: C(m, :) *= exp(a[m]) on a (16 m, 32 n) C fragment, whose
 * value h * 16 + m is row m of column lane + 16 h; `a` points at its row 0. */
template <class CFrag>
CUTE_DEVICE void scale_C_rows_exp(CFrag& tSrC, const float* a) {
  static_assert(decltype(cute::size(typename CFrag::layout_type{}))::value == 32,
                "C fragment must be (16 m, 32 n) per sub-group");
  float e[16];
  CUTE_UNROLL
  for (int m = 0; m < 16; ++m) {
    e[m] = sycl::native::exp(a[m]);
  }
  CUTE_UNROLL
  for (int h = 0; h < 2; ++h) {
    CUTE_UNROLL
    for (int m = 0; m < 16; ++m) {
      tSrC(h * 16 + m) *= e[m];
    }
  }
}

/* gemm_TQS_raw: C += A(gmem, M x BLK_K) * B^T with B a packed register tile. */
template <class ATensor, class SGCTensor, class TiledMMA>
CUTE_DEVICE void gemm_TQS_raw(int local_id,
                              ATensor const& A,  // (M,K) gmem, K == BLK_K
                              PackedBFrag const& B, int wg_m, SGCTensor& tCrC,
                              TiledMMA const& mma) {
  auto wg_tile = mma.tile_mnk();
  static_assert(decltype(shape<1>(A))::value == decltype(get<2>(wg_tile))::value,
                "gemm_TQS_raw expects A to span exactly one BLK_K");
  Tensor cA = make_identity_tensor(A.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  copy(copy_a, tAgA(_, _, _, 0), tArA);
  reorder(tArA, tCrA);
  cute::gemm(mma, tCrA, B, tCrC);
}

/* stage_A_tile / gemm_staged_raw: the A load of a single-k-tile GEMM, split
 * from its dpas so the block-2D load can be issued ahead of a barrier the GEMM
 * itself must trail. The staging fragment is the copy's own; the reorder into
 * the MMA layout happens at the point of use. */
template <class ATensor, class TiledMMA>
CUTE_DEVICE auto stage_A_tile(int local_id, ATensor const& A, int wg_m,
                              TiledMMA const& mma) {
  auto wg_tile = mma.tile_mnk();
  /* A runtime extent is a surface clipped short of one BLK_K, whose 2D load
   * reads zeros past it; only tile 0 is loaded either way. */
  if constexpr (cute::is_static<decltype(shape<1>(A))>::value) {
    static_assert(decltype(shape<1>(A))::value == decltype(get<2>(wg_tile))::value,
                  "stage_A_tile expects A to span exactly one BLK_K");
  }
  Tensor cA = make_identity_tensor(A.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  copy(copy_a, tAgA(_, _, _, 0), tArA);
  return tArA;
}

/* stage_A_tile_into: stage_A_tile writing into a caller-owned staging fragment,
 * so a tile can be issued in one place (ahead of a barrier or a chunk) and
 * consumed in another without the fragment's type being spelled at the use. */
template <class ATensor, class TiledMMA, class AStage>
CUTE_DEVICE void stage_A_tile_into(int local_id, ATensor const& A, int wg_m,
                                   int k_tile, TiledMMA const& mma,
                                   AStage& tArA) {
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_copy_a = copy_a.get_slice(local_id);
  Tensor tAgA = thr_copy_a.partition_S(gA);
  copy(copy_a, tAgA(_, _, _, k_tile), tArA);
}

/* reorder_A_staged: the MMA-layout A fragment of a staged tile, for callers
 * that want the relayout off the critical path (e.g. inside a barrier's
 * arrive/wait window) and the dpas later. */
template <class AStage, class TiledMMA>
CUTE_DEVICE auto reorder_A_staged(int local_id, AStage const& tArA,
                                  TiledMMA const& mma) {
  Tensor cA = make_identity_tensor(select<0, 2>(mma.tile_mnk()));
  auto tCrA = mma.get_slice(local_id).partition_sg_fragment_A(cA);
  reorder(tArA, tCrA);
  return tCrA;
}

template <class AStage, class SGCTensor, class TiledMMA>
CUTE_DEVICE void gemm_staged_raw(int local_id,
                                 AStage const& tArA, PackedBFrag const& B,
                                 SGCTensor& tCrC, TiledMMA const& mma) {
  Tensor cA = make_identity_tensor(select<0, 2>(mma.tile_mnk()));
  auto tCrA = mma.get_slice(local_id).partition_sg_fragment_A(cA);
  reorder(tArA, tCrA);
  cute::gemm(mma, tCrA, B, tCrC);
}

/* gemm_TTS_shareB_raw: two A operands from gmem against one B per k-tile from
 * lane-blocked SLM tiles at sB_tiles + k_tile * kSlmBTileBytes. */
template <class T, class A1Tensor, class A2Tensor, class C1SGCTensor,
          class C2SGCTensor, class TiledMMA>
CUTE_DEVICE void gemm_TTS_shareB_raw(int local_id, int sg_n,
                                     int lane, A1Tensor const& A1,
                                     A2Tensor const& A2, SlmCPtr sB_tiles,
                                     int k_tile_count, C1SGCTensor& tCrC1,
                                     C2SGCTensor& tCrC2, int wg_m,
                                     TiledMMA const& mma) {
  Tensor cA1 = make_identity_tensor(A1.shape());
  Tensor cA2 = make_identity_tensor(A2.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA1 = local_tile(cA1, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gA2 = local_tile(cA2, select<0, 2>(wg_tile), make_coord(wg_m, _));

  auto copy_a1 = get_block_2d_copy_A<void>(mma, A1);
  auto copy_a2 = get_block_2d_copy_A<void>(mma, A2);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a1 = copy_a1.get_slice(local_id);
  auto thr_copy_a2 = copy_a2.get_slice(local_id);

  auto tCrA1 = thr_mma.partition_sg_fragment_A(gA1(_, _, 0));
  auto tCrA2 = thr_mma.partition_sg_fragment_A(gA2(_, _, 0));
  auto tA1rA1 = thr_copy_a1.partition_sg_fragment_D(gA1(_, _, 0));
  auto tA2rA2 = thr_copy_a2.partition_sg_fragment_D(gA2(_, _, 0));
  Tensor tA1gA1 = thr_copy_a1.partition_S(gA1);
  Tensor tA2gA2 = thr_copy_a2.partition_S(gA2);

  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto pA1gA1 = prefetch_a1.get_slice(local_id).partition_S(gA1);
  auto pA2gA2 = prefetch_a2.get_slice(local_id).partition_S(gA2);

  int k_tile_prefetch = 0;
  CUTE_UNROLL
  for (; k_tile_prefetch < kPrefetchDist && k_tile_prefetch < k_tile_count;
      ++k_tile_prefetch) {
    prefetch(prefetch_a1, pA1gA1(_, _, _, k_tile_prefetch));
    prefetch(prefetch_a2, pA2gA2(_, _, _, k_tile_prefetch));
  }

  PackedBFrag B;
  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    copy(copy_a1, tA1gA1(_, _, _, k_tile), tA1rA1);
    copy(copy_a2, tA2gA2(_, _, _, k_tile), tA2rA2);
    load_B_raw_slm<T>(B, sB_tiles + k_tile * kSlmBTileBytes, sg_n, lane);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a1, pA1gA1(_, _, _, k_tile_prefetch));
      prefetch(prefetch_a2, pA2gA2(_, _, _, k_tile_prefetch));
    }

    reorder(tA1rA1, tCrA1);
    reorder(tA2rA2, tCrA2);
    cute::gemm(mma, tCrA1, B, tCrC1);
    cute::gemm(mma, tCrA2, B, tCrC2);
  }
}

/* gemm_TTS_raw: gemm_TTS_shareB_raw with the second operand dropped, for the
 * state-only pass of launch 2, which needs K.S^T but not Q.S^T. */
template <class T, class ATensor, class SGCTensor, class TiledMMA>
CUTE_DEVICE void gemm_TTS_raw(int local_id, int sg_n, int lane,
                              ATensor const& A, SlmCPtr sB_tiles,
                              int k_tile_count, SGCTensor& tCrC, int wg_m,
                              TiledMMA const& mma) {
  Tensor cA = make_identity_tensor(A.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);

  int k_tile_prefetch = 0;
  CUTE_UNROLL
  for (; k_tile_prefetch < kPrefetchDist && k_tile_prefetch < k_tile_count;
      ++k_tile_prefetch) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
  }

  PackedBFrag B;
  for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    load_B_raw_slm<T>(B, sB_tiles + k_tile * kSlmBTileBytes, sg_n, lane);

    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    }

    reorder(tArA, tCrA);
    cute::gemm(mma, tCrA, B, tCrC);
  }
}

/* gemm_TQS: C += A(gmem, M x K) * B(SLM, N x K)^T. `BProtoTensor` only donates
 * the B-side TV layout; the caller must already have published B with a barrier pair. */
template <
    class ATensor,
    class SBTensor,
    class BProtoTensor,
    class SGCTensor,
    class TiledMMA>
CUTE_DEVICE void gemm_TQS(
    ATensor const& A,               // (M,K) gmem
    SBTensor const& sB,             // (BLK_N,BLK_K) SLM, either view
    BProtoTensor const& B_proto,    // gmem, B-side TV donor
    SGCTensor& tCrC,                // (M,N)
    int wg_m,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();

  auto wg_tile = mma.tile_mnk();
  static_assert(
      decltype(size<1>(sB))::value == decltype(get<2>(wg_tile))::value,
      "an SLM operand must span exactly one BLK_K; the k-loop is one trip");

  Tensor cA = make_identity_tensor(A.shape());
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor cB = make_identity_tensor(sB.shape());

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto copy_b = get_block_2d_copy_B<void>(mma, B_proto);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(cB);
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(cB);

  Tensor tAgA = thr_copy_a.partition_S(gA);

  using TB = typename SBTensor::element_type;
  auto slm_ld_b = make_slm_copy<TB>(copy_b);
  auto thr_ld_b = slm_ld_b.get_slice(local_id);
  Tensor tBrB_v = thr_ld_b.retile_D(tBrB);
  Tensor tBsB = thr_ld_b.partition_S(sB);

  constexpr auto barrier_scope = SPIRVScope::ScopeWorkgroup;
  /* A spans exactly one BLK_K at every call site, so the k-loop is one trip and
   * a prefetch could only front-run the load a few instructions below it. */
  static_assert(decltype(shape<1>(A))::value == decltype(get<2>(wg_tile))::value,
                "gemm_TQS expects A to span exactly one BLK_K");
  constexpr int k_tile_count = 1;

  // B is loaded once: it is one k-tile, and the k-loop is one trip.
  copy(slm_ld_b, tBsB, tBrB_v);
  reorder(tBrB, tCrB);

  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    reorder(tArA, tCrA);
    cute::gemm(mma, tCrA, tCrB, tCrC);
    barrier_wait(barrier_scope);
  }
}

/* gemm_QTS: the mirror of gemm_TQS with the SLM operand on A -- the state update
 * `S += U^T diag(exp(g_last - a)) K`, whose diagonal is already folded into U. */
template <
    class SATensor,
    class AProtoTensor,
    class BTensor,
    class SGCTensor,
    class TiledMMA>
CUTE_DEVICE void gemm_QTS(
    SATensor const& sA,             // (BLK_M,BLK_K) SLM
    AProtoTensor const& A_proto,    // gmem, A-side TV donor
    BTensor const& B,               // (N,K) gmem
    SGCTensor& tCrC,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();

  auto wg_tile = mma.tile_mnk();
  static_assert(
      decltype(size<1>(sA))::value == decltype(get<2>(wg_tile))::value,
      "an SLM operand must span exactly one BLK_K; the k-loop is one trip");

  Tensor cA = make_identity_tensor(sA.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));

  auto copy_a = get_block_2d_copy_A<void>(mma, A_proto);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);

  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(cA);
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(cA);
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  Tensor tBgB = thr_copy_b.partition_S(gB);

  using TA = typename SATensor::element_type;
  auto slm_ld_a = make_slm_copy<TA>(copy_a);
  auto thr_ld_a = slm_ld_a.get_slice(local_id);
  Tensor tArA_v = thr_ld_a.retile_D(tArA);
  Tensor tAsA = thr_ld_a.partition_S(sA);

  constexpr auto barrier_scope = SPIRVScope::ScopeWorkgroup;
  /* B spans exactly one BLK_K at every call site, so the k-loop is one trip and
   * a prefetch could only front-run the load a few instructions below it. */
  static_assert(decltype(shape<1>(B))::value == decltype(get<2>(wg_tile))::value,
                "gemm_QTS expects B to span exactly one BLK_K");
  constexpr int k_tile_count = 1;

  copy(slm_ld_a, tAsA, tArA_v);
  reorder(tArA, tCrA);

  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
    reorder(tBrB, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC);
    barrier_wait(barrier_scope);
  }
}

}  // namespace gdn::detail

/*! \file
 *  \brief Xe35 SYCL device code for the chunkwise GDN forward pass: both
 *  launches and the launcher that submits them, in gdn::detail.
 *  Launch 1 (chunk_compute_A_o2_kernel, parallel over chunks) forms and inverts
 *  A and stores o2; launch 2 (chunk_fwd_o_kernel, serial over chunks) computes
 *  the output and carries the state. Launch 2 uses the U - W.S^T
 *  reassociation, which lets it keep W and U in SLM.
 *  Ported from Intel-authored code in vllm-xpu-kernels
 *  csrc/xpu/gdn_attn/xe_2/chunk_gated_delta_rule_kernels_xe2.hpp. */

namespace gdn::detail {

using namespace cute;

static constexpr int MaxThreadsPerXeCore = 512;
/* Independent work-groups per XeCore. One WG phase-locks all four cooperative
 * groups on the same barrier; four lets them drift and fill each other's stalls. */
static constexpr int kWgsPerXeCore = 4;
/* Launch 1's persistent work index, lifted out so a host test can assert the
 * bijection onto [0, wgs_total * groups_per_wg) -- folding group_id into the
 * re-thread makes a WG's groups claim one item, invisible below seq_len 1024. */
CUTLASS_HOST_DEVICE constexpr int chunk_dispatch_group_index(int wg_id,
                                                            int group_id,
                                                            int groups_per_wg,
                                                            int wgs_total) {
  if constexpr (kWgsPerXeCore > 1) {
    /* Co-resident groups are separate WGs, which a round-robin dispatcher spreads
     * across cores; re-thread the index so one core still gets consecutive items. */
    const int cores = wgs_total / kWgsPerXeCore;
    const int wg_seq = (wg_id % cores) * kWgsPerXeCore + wg_id / cores;
    return wg_seq * groups_per_wg + group_id;
  } else {
    return wg_id * groups_per_wg + group_id;
  }
}
/* Prefill block2D stores (A, O2, O) use L1 write-back and uncached L2/L3 on Xe3p.
 * Other targets use the default policy; kWB_UC_UC causes an IGC AOT-link failure
 * on bmg-g21. */
#if defined(XPU_ENABLED_XE3P)
using StoreCache = cute::C<cute::XeStoreCachePolicy::kWB_UC_UC>;
#else
using StoreCache = cute::C<cute::XeStoreCachePolicy::kDefault>;
#endif

/* Store atom for those block2D stores. On Xe3p each message is a whole 64 B
 * line wide (32 bf16) where the default selector issues 32 B ones, so every
 * line is written by one message, never a half at a time.
 *
 * Why: on Xe3p, block2D stores with L2 uncached (StoreCache) must write whole
 * 64 B lines; whole-line messages never leave a line half-written. Keep it
 * that way: neither get_block_2d_copy_D nor a tile whose per-sub-group width is
 * not a whole number of lines meets the rule. test_prefill_repeats_bit_identical
 * checks relaunches bit for bit. */
template <class TiledMMA, class DTensor>
CUTE_DEVICE auto get_line_copy_D(TiledMMA const& mma, DTensor const& d) {
#if defined(XPU_ENABLED_XE3P)
  constexpr int bits = cute::sizeof_bits_v<typename DTensor::value_type>;
  constexpr int line_elems = 512 / bits;
  constexpr int tile_n = std::decay_t<decltype(get<1>(TiledMMA{}.tile_mnk()))>::value;
  constexpr int sgs_n =
      std::decay_t<decltype(get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape()))>::value;
  // Each sub-group's columns (and so its column offset) must be whole lines.
  static_assert((tile_n / sgs_n) % line_elems == 0,
                "get_line_copy_D: per-sub-group tile width must be a whole number of 64 B lines");
  return make_block_2d_copy_CD(
      XE_STORE_2D<bits, 8, 512 / bits, StoreCache::value>{}, mma, d);
#else
  return get_block_2d_copy_D<StoreCache>(mma, d);
#endif
}
/* Elements each lane owns in the norm loop, so one norm_pack access is one
 * message. Raising it reassociates the fp32 L2 sum -- bit-exact at 2 only. */
static constexpr int elem_per_item = 2;
static constexpr int sub_group_size = 16;
static_assert(
    64 % elem_per_item == 0,
    "elem_per_item must divide the 64-element head_k_dim granularity");
static constexpr float eps = 0.000001f;
/* How much of a row chunk_compute_A_o2 keeps in registers between its reduce and
 * rescale passes. A constant, not head_k_dim, because a runtime index spills. */
static constexpr int kNormCacheHeadKDim = 128;
/* The device-side chunk size is the public gdn::kChunkSize, aliased for
 * the short name. Its value (64) is the Xe2 choice, not retuned for Xe3. */
static constexpr int chunk_size = gdn::kChunkSize;
/* Launch 2 factors the mask exp(a[m]-a[n]) as exp(a[m]-P) * exp(P-a[n]) about a
 * pivot P that slides off g_last by up to kPivotSpan, so that a[0] - P <= kPivotSpan.
 * For a chunk decay D = a[0] - g_last of at most kFactoredDecayMax both factors
 * then lie in [e^-64, e^64]: the n-side one rides U in bf16, whose store stays a
 * normal, finite bf16 for e^-23 <= |U| <= e^24, and the m-side one scales the fp32
 * output rows. The fp32 O and S accumulators carry the same e^64 before their row
 * and state rescales, which leaves them less room than the store (about |U| < e^17
 * for raw q, e^20 for S); real U is many orders below either. Chunks past it take
 * the exact path, which applies the mask to o2 element by element. */
static constexpr float kPivotSpan = 64.0f;
static constexpr float kFactoredDecayMax = 2.0f * kPivotSpan;
/* The O kernel is instantiated per dk-tile count of its register-resident
 * state; head_k_dim <= kMaxDkTiles * chunk_size. */
static constexpr int kMaxDkTiles = 3;
/* Whether the full O pass gives U its own SLM tile instead of overwriting
 * delta: Dk128 single-wave grids only, 8 KiB more SLM per WG for one barrier
 * fewer per chunk. The kernel's tile layout and the launcher's allocation both
 * read this, so they cannot disagree. */
template <bool StateOnly, bool PrefetchNext, int DkTiles>
inline constexpr bool kFwdOSeparateU = !StateOnly && PrefetchNext && DkTiles == 2;

/* GEMM tile policies: WGTile = (M,N,K) per work-group; SGLayout = sub-group
 * arrangement within the work-group.  Each kernel stage picks one policy to
 * control register pressure vs. ILP trade-off. */
/* 4x1 rather than 4x2: a group of 4 sub-groups matches kv_ratio, so stage 2's
 * inverse fills every sub-group in the iteration that stored its tiles. It costs
 * SG_N 32 -> 64, i.e. double the accumulator residency. */
struct chunk_gemm_policy_64x64x32_4x1 {
  using WGTile = Shape<_64, _64, _32>;
  using SGLayout = Layout<Shape<_4, _1, _1>, Stride<_1, _1, _0>>;
};

struct chunk_gemm_policy_64x64x64_4x2 {
  using WGTile = Shape<_64, _64, _64>;
  using SGLayout = Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>;
};

struct chunk_gemm_policy_16x16x16 {
  using WGTile = Shape<_16, _16, _16>;
  using SGLayout = Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>;
};

using chunk_gemm_policy_compute_A_O2 = chunk_gemm_policy_64x64x32_4x1;
using chunk_gemm_policy_inverse = chunk_gemm_policy_16x16x16;
using chunk_gemm_policy_fwd_o = chunk_gemm_policy_64x64x64_4x2;

/* beta arrives pre-activation and `b` is const on device, so sigmoiding at each
 * load cannot double apply. Native exp/recip: every consumer narrows to bf16. */
CUTE_DEVICE float sigmoid_beta(float x) {
  return sycl::native::recip(1.0f + sycl::native::exp(-x));
}

/* gmem goes through .w -- one integer of the pack's exact width, so the access is
 * one message by construction; .e is the same bytes seen as elements. */
/* 16 bytes has no device integer type -- cutlass::uint128_t wraps
 * unsigned __int128, which SPIR-V rejects -- so that width takes a dword vector,
 * which is the same single message. */
template <int Bytes>
struct norm_word {
  using type = cute::uint_byte_t<Bytes>;
};
template <>
struct norm_word<16> {
  using type = sycl::vec<uint32_t, 4>;
};

template <class T, int N>
union norm_pack {
  using word_t = typename norm_word<sizeof(T) * N>::type;
  word_t w;
  T e[N];
  norm_pack() {}
};

/* Narrow a whole pack in one vector convert. Bit-exact: element-wise
 * static_cast<bfloat16_t> lowers to the same __spirv_ConvertFToBF16INTEL. */
template <class Pack, int N>
CUTE_DEVICE typename Pack::word_t norm_vpack(float const (&v)[N]) {
  sycl::vec<float, N> f;
  CUTE_UNROLL
  for (int e = 0; e < N; ++e) f[e] = v[e];
  auto b = f.template convert<sycl::ext::oneapi::bfloat16>();
  typename Pack::word_t w;
  __builtin_memcpy(&w, &b, sizeof(w));
  return w;
}

CUTE_DEVICE float
act_softplus(float& x, float beta = 1.0f, float threshold = 20.0f) {
  if (beta * x < threshold) {
    return sycl::log(1.0f + sycl::native::exp(beta * x)) / beta;
  } else
    return x;
}

/* Floor on a precomputed exp-space gate before its log, so a zero decay reads
 * as a finite -69 nats rather than -Inf. */
static constexpr float kGateFloor = 1e-30f;

/* Where both launches read the per-token gates, and in which form. The
 * default -- head-major raw a/b, T-typed dt_bias -- is GDNArguments' own; see
 * "gate form" there for the rest. */
template <typename T>
struct GateSource {
  const float* a;            // raw a, or the exp-space g when precomputed
  const float* b;            // raw b, or the post-sigmoid beta when precomputed
  int tok_stride;            // 1 head-major, num_v_heads token-major
  int head_stride;           // total_virtual_seqlen head-major, 1 token-major
  bool precomputed;
  const float* A_log;
  const T* dt_bias;
  const float* dt_bias_f32;  // takes precedence over dt_bias when set
  float softplus_beta;
  float softplus_threshold;

  CUTE_DEVICE int index(int tok, int v_head) const {
    return tok * tok_stride + v_head * head_stride;
  }
  /* Per-v_head constants of log_gate, hoisted out of the token loop. */
  CUTE_DEVICE float coeff(int v_head) const {
    return precomputed ? 0.0f : -sycl::native::exp(A_log[v_head]);
  }
  CUTE_DEVICE float bias(int v_head) const {
    if (precomputed) return 0.0f;
    return dt_bias_f32 != nullptr ? dt_bias_f32[v_head]
                                  : static_cast<float>(dt_bias[v_head]);
  }
  /* One token's log-decay, the term launch 1 cumsums. */
  CUTE_DEVICE float log_gate(float raw, float coeff_h, float bias_h) const {
    if (precomputed) {
      return sycl::log(sycl::fmax(raw, kGateFloor));
    }
    float x = raw + bias_h;
    return act_softplus(x, softplus_beta, softplus_threshold) * coeff_h;
  }
  CUTE_DEVICE float beta(int tok, int v_head) const {
    const float raw = b[index(tok, v_head)];
    return precomputed ? raw : sigmoid_beta(raw);
  }
};

/* Block extent of the inversion, pinned to the sub-group size: the diagonal
 * inversion gives each of the 16 lanes one row of a diagonal block. */
static constexpr int inv_block = sub_group_size;
static constexpr int inv_blocks = chunk_size / inv_block;
static_assert(chunk_size % inv_block == 0,
              "inverse kernel needs a whole number of blocks per chunk");

/* Quadrant = 2x2 blocks: the widest 2D load message (32 rows x 64 bytes, see
 * max_h/load_width in copy_traits_xe_2d.hpp) and the off-diagonal GEMM tile. */
static constexpr int inv_quad = 2 * inv_block;
static_assert(inv_blocks % 2 == 0,
              "inverse kernel needs a whole number of 2x2 block quadrants");
static constexpr int inv_quads = inv_blocks / 2;
/* Step 3 is the closed form for a 2x2 quadrant grid; more would need a
 * recurrence. */
static_assert(inv_quads == 2,
              "inverse kernel is written for a 2x2 grid of quadrants");

/* Invert one diagonal 16x16 block into `tCrC`, in registers, no DPAS. An A
 * fragment hands lane l column l indexed by row, so A_col[r] is element (r,l). */
template <class SubGroup, class DiagFrag, class CFrag>
CUTE_DEVICE void invert_diag_block(SubGroup const& sg, int sg_local_id,
                                   DiagFrag const& L_ii, CFrag& tCrC) {
  float A_col[inv_block];
  for_each(make_seq<inv_block>{},
           [&](auto r) { A_col[r] = static_cast<float>(L_ii(r)); });

  /* Forward substitution: row r is minus the dot product of rows 0..r-1
   * against row r of L, broadcast from lane e before lane e writes it. */
  CUTE_UNROLL
  for (int r = 1; r < inv_block; ++r) {
    float L_row_r[inv_block];
    CUTE_UNROLL
    for (int e = 0; e < r; ++e) {
      L_row_r[e] = sycl::group_broadcast(sg, A_col[r], e);
    }

    float dot = 0.0f;
    CUTE_UNROLL
    for (int e = 0; e < r; ++e) {
      dot -= A_col[e] * L_row_r[e];
    }

    if (r != sg_local_id) {
      A_col[r] = dot;
    }
  }

  /* The inverse is unit lower triangular too, so A_col holds the whole column
   * and the block stores in 2 messages, not inv_block - 1. */
  for_each(make_seq<inv_block>{}, [&](auto r) { tCrC(r) = A_col[r]; });
}

/* In place on one fragment: the recurrence reads every element into A_col
 * before it writes any, so source and destination may alias. */
template <class SubGroup, class Frag>
CUTE_DEVICE void invert_diag_block(SubGroup const& sg, int sg_local_id,
                                   Frag& L_ii) {
  invert_diag_block(sg, sg_local_id, L_ii, L_ii);
}

// Picks the fragment quadrant q owns: q == 0 takes `first`, q == 1 `second`.
template <class Frag, class Q>
CUTE_DEVICE Frag& inv_quad_frag(Frag& first, Frag& second, Q) {
  if constexpr (Q::value == 0) {
    return first;
  } else {
    return second;
  }
}

/* Inverts one 64x64 unit-lower-triangular matrix in place, whole within the
 * calling sub-group. Contract: A_ptr's four diagonal blocks are ALREADY inverted,
 * so this resumes at step 2 rather than at forward substitution. */
template <typename T, class TiledMMA>
CUTE_DEVICE void invert_chunk_matrix(T* A_ptr, int sg_local_id) {
  TiledMMA mma{};
  auto wg_tile = mma.tile_mnk();
  auto thr_mma = mma.get_slice(sg_local_id);

  /* Block forward substitution over a 4x4 grid of 16x16 blocks, in a 2x2
   * grid of 32x32 quadrants. */

  /* Two views of the same in-place matrix: L feeds the DPAS A operand
   * (row-major), L_T the B operand. L_T block (n,k) is L block (k,n). */
  auto L_shape = make_shape(Int<chunk_size>{}, Int<chunk_size>{});
  auto L = make_tensor(make_gmem_ptr(A_ptr),
                       make_layout(L_shape, make_stride(chunk_size, _1{})));
  auto L_T =
      make_tensor(make_gmem_ptr(A_ptr),
                  make_layout(L_shape, make_stride(_1{}, chunk_size)));

  /* Step 2 runs one 16x16 block per DPAS, so the MMA tile is one block. */
  CUTE_STATIC_ASSERT_V(get<0>(wg_tile) == Int<inv_block>{});
  CUTE_STATIC_ASSERT_V(get<1>(wg_tile) == Int<inv_block>{});
  CUTE_STATIC_ASSERT_V(get<2>(wg_tile) == Int<inv_block>{});

  /* Every block GEMM has the same MxNxK extent, so the fragments and store
   * atom are built once. */
  Tensor cL = make_identity_tensor(L_shape);
  Tensor c_blk = local_tile(cL, wg_tile, make_coord(_0{}, _0{}, _0{}),
                            Step<_1, _1, X>{});
  auto tCrC = thr_mma.partition_sg_fragment_C(c_blk);

  /* One TiledMMA shapes both the 32x32 quadrant loads and step 3's two
   * 32x32x32 GEMMs, so the loaded fragment is the operand they consume. */
  using MMAQuad = typename TiledMMAHelper<
      MMA_Atom<XE_DPAS_TT<8, float, cutlass::platform::remove_cv_t<T>>>,
      Layout<Shape<Int<inv_quad>, Int<inv_quad>, Int<inv_quad>>>,
      Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>>::TiledMMA;
  MMAQuad mma_quad{};
  auto quad_mnk = mma_quad.tile_mnk();
  CUTE_STATIC_ASSERT_V(get<0>(quad_mnk) == Int<inv_quad>{});
  CUTE_STATIC_ASSERT_V(get<1>(quad_mnk) == Int<inv_quad>{});
  CUTE_STATIC_ASSERT_V(get<2>(quad_mnk) == Int<inv_quad>{});
  auto quad_tile = select<0, 2>(quad_mnk);
  auto thr_mma_quad = mma_quad.get_slice(sg_local_id);
  auto copy_A_quad = get_block_2d_copy_A<void>(mma_quad, L);
  auto thr_copy_A_quad = copy_A_quad.get_slice(sg_local_id);

  /* Step 3 accumulates a whole quadrant: quadrant-sized C fragment and
   * store atom. Step 2 stores its quadrants through the same atom. Quadrant
   * coordinates are cute::Int<> so each offset folds into the 2D-copy
   * descriptor as an immediate, not per-GEMM address math. */
  Tensor c_quad_mn = local_tile(cL, select<0, 1>(quad_mnk),
                                make_coord(_0{}, _0{}));
  auto tQrC = thr_mma_quad.partition_sg_fragment_C(c_quad_mn);
  auto copy_Dq = get_line_copy_D(mma_quad, L);
  auto thr_copy_Dq = copy_Dq.get_slice(sg_local_id);
  auto tQrD = thr_copy_Dq.partition_sg_fragment_S(c_quad_mn);
  auto quad_mn = select<0, 1>(quad_mnk);

  /* Step 3's B quadrants come from the transposed view. B cannot alias the MMA
   * fragment at 32-wide N, so each load needs its own staging fragment and a
   * reorder into tQrB at the point of use. */
  Tensor cLT = make_identity_tensor(L_T.shape());
  Tensor cB_quad = local_tile(cLT, select<1, 2>(quad_mnk),
                              make_coord(_0{}, _0{}));
  auto copy_Bq = get_block_2d_copy_B<void>(mma_quad, L_T);
  auto thr_copy_Bq = copy_Bq.get_slice(sg_local_id);
  auto tQrB = thr_mma_quad.partition_sg_fragment_B(cB_quad);
  auto cprBq = thr_copy_Bq.partition_sg_fragment_D(cB_quad);
  /* Step 3's two B quadrants land in their own copy fragments, because both
   * loads are in flight at once: C from the top of the routine, P^-1 from the
   * moment step 2 stores it. */
  auto cprBq_p = thr_copy_Bq.partition_sg_fragment_D(cB_quad);

  Tensor c_quad = local_tile(cL, quad_tile, make_coord(_0{}, _0{}));
  auto q_tl = thr_mma_quad.partition_sg_fragment_A(c_quad);  // L(0:2, 0:2)
  // L(2:4, 2:4), finished in place into Q^-1 by step 2.
  auto q_br = thr_mma_quad.partition_sg_fragment_A(c_quad);
  // The intermediate -Q^-1 C, in the same 32x32 A form step 3 consumes.
  auto rU = thr_mma_quad.partition_sg_fragment_A(c_quad);
  load_sg_tile_A(copy_A_quad, thr_copy_A_quad, cL, quad_tile, q_tl, _0{}, _0{});
  load_sg_tile_A(copy_A_quad, thr_copy_A_quad, cL, quad_tile, q_br, _1{}, _1{});

  /* Five of the six B operands are stage-1 output no step rewrites, so issue them
   * all here and overlap their latencies; only step 3's P^-1 must wait. */
  auto blk_nk = select<1, 2>(wg_tile);
  Tensor cB_blk = local_tile(cLT, blk_nk, make_coord(_0{}, _0{}));
  auto b_blk = thr_mma.partition_sg_fragment_B(cB_blk);

  /* Each quadrant's b_diag and b_off are adjacent in K here, so one 32-wide K
   * load fetches both and step 2 costs two block2d messages instead of four. */
  using MMAWideK = typename TiledMMAHelper<
      MMA_Atom<XE_DPAS_TT<8, float, cutlass::platform::remove_cv_t<T>>>,
      Layout<Shape<Int<inv_block>, Int<inv_block>, Int<inv_quad>>>,
      Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>>::TiledMMA;
  MMAWideK mma_wk{};
  auto wk_nk = select<1, 2>(mma_wk.tile_mnk());
  auto thr_mma_wk = mma_wk.get_slice(sg_local_id);
  Tensor cB_wk = local_tile(cLT, wk_nk, make_coord(_0{}, _0{}));
  auto copy_B_wk = get_block_2d_copy_B<void>(mma_wk, L_T);
  auto thr_copy_B_wk = copy_B_wk.get_slice(sg_local_id);
  auto b_wk_0 = thr_mma_wk.partition_sg_fragment_B(cB_wk);
  auto b_wk_1 = thr_mma_wk.partition_sg_fragment_B(cB_wk);
  load_sg_tile_B(copy_B_wk, thr_copy_B_wk, cLT, wk_nk, b_wk_0, _0{}, _0{});
  load_sg_tile_B(copy_B_wk, thr_copy_B_wk, cLT, wk_nk, b_wk_1, _2{}, _1{});

  /* Step 3's C quadrant: issued here with the rest, since stage 1 wrote it. */
  Tensor gB_c = local_tile(cLT, select<1, 2>(quad_mnk), make_coord(_0{}, _1{}));
  Tensor gB_p = local_tile(cLT, select<1, 2>(quad_mnk), make_coord(_0{}, _0{}));
  copy(copy_Bq, thr_copy_Bq.partition_S(gB_c), cprBq);

  /* Shape template for sub_frag(): a 16x16 block of a 32x32 A fragment. */
  auto a_frag = thr_mma.partition_sg_fragment_A(c_blk);

  /* The intermediate M = -Inv(b1,b1) L(b1,b0). Inv(b1,b1) needs no
   * fragment: stage 1 published it, so it is already in q_tl / q_br. */
  auto rM = thr_mma.partition_sg_fragment_A(c_blk);

  // tQrC -> quadrant (qi,qj).
  auto store_quad = [&](auto qi, auto qj) {
    store_sg_tile(copy_Dq, thr_copy_Dq, cL, quad_mn, tQrC, tQrD, qi, qj);
  };

  /* Step 2: complete the two diagonal quadrants from the diagonal blocks
   * stage 1 already inverted -- only the off-diagonal block is left. */
  for_each(make_seq<inv_quads>{}, [&](auto q) {
    constexpr bool keep = decltype(q)::value == inv_quads - 1;
    auto b0 = q * _2{};
    auto b1 = b0 + _1{};
    auto& q_frag = inv_quad_frag(q_tl, q_br, q);

    /* The wide load holds both operands: sub-block k=0 is b_diag, k=1 is b_off,
     * because L(p,r) sits at (n,k) = (r,p) in the transposed view. */
    auto& b_wide = inv_quad_frag(b_wk_0, b_wk_1, q);
    /* Every GEMM here is a fresh product, never an accumulation, so the
     * null-src0 DPAS form replaces the accumulator zero-init entirely. */
    cute::gemm(mma.without_acc(), sub_frag(q_frag, a_frag, _1{}, _1{}),
                     sub_frag(b_wide, b_blk, _0{}, _1{}), tCrC);
    negate_frag(tCrC);
    reorder(tCrC, rM);

    cute::gemm(mma.without_acc(), rM, sub_frag(b_wide, b_blk, _0{}, _0{}), tCrC);
    /* Finish the quadrant in registers and store it whole: block (b1,b0)
     * shares its rows' lines with (b1,b1), which stage 1 wrote and q_frag
     * holds, so one message per line writes both. */
    reorder(tCrC, sub_frag(q_frag, a_frag, _1{}, _0{}));
    store_sg_tile(copy_Dq, thr_copy_Dq, cL, quad_mn, q_frag, tQrD, q, q);
    if constexpr (!keep) {
      /* That store completed P^-1, so start step 3's second B load here: it is
       * the one operand the inverse produces itself, and issuing it now hides
       * it behind quadrant 1 instead of exposing it at the very end. */
      copy(copy_Bq, thr_copy_Bq.partition_S(gB_p), cprBq_p);
    }
    if constexpr (keep) {
      /* q_br is now Q^-1, as just stored; its strictly-upper block must
       * read as zero for step 3's GEMM. */
      auto z = sub_frag(q_br, a_frag, _0{}, _1{});
      clear(z);
    }
  });

  /* Step 3: the bottom-left quadrant, -Q^-1 C P^-1. U = -Q^-1 * C, then
   * R = U * P^-1. Both B operands were already loaded, so this is pure DPAS. */
  reorder(cprBq, tQrB);
  cute::gemm(mma_quad.without_acc(), q_br, tQrB, tQrC);
  negate_frag(tQrC);
  reorder(tQrC, rU);

  reorder(cprBq_p, tQrB);
  cute::gemm(mma_quad.without_acc(), rU, tQrB, tQrC);
  store_quad(_1{}, _0{});
}

/* query_start_loc as the caller holds it, int32 or int64, or neither for one
 * sequence of total_seqlen tokens; launch 1 reads it, launch 2 reads the
 * seq_info table launch 1 derives from it. */
struct SeqStarts {
  const int* i32;
  const int64_t* i64;
  int total_seqlen;
  CUTE_DEVICE int operator[](int i) const {
    if (i64 != nullptr) return static_cast<int>(i64[i]);
    if (i32 != nullptr) return i32[i];
    return i == 0 ? 0 : total_seqlen;
  }
};

/* Global chunk `chunk_global`'s real rows -- chunk_size, except in a sequence's
 * last chunk, where the rows past its end are padding -- and its first input
 * row: the padded row, or with packed inputs the sequence's real one. */
CUTE_DEVICE void locate_chunk(SeqStarts query_start_loc, int batch_size,
                              int chunk_global, bool packed_inputs,
                              int& rows, int& in_row) {
  int pre_chunks = 0;
  for (int b = 0; b < batch_size; ++b) {
    const int seq_start = query_start_loc[b];
    const int seq_len = query_start_loc[b + 1] - seq_start;
    const int n_chunks = (seq_len + chunk_size - 1) / chunk_size;
    if (chunk_global < pre_chunks + n_chunks) {
      const int local = (chunk_global - pre_chunks) * chunk_size;
      rows = sycl::min(chunk_size, seq_len - local);
      in_row = packed_inputs ? seq_start + local : chunk_global * chunk_size;
      return;
    }
    pre_chunks += n_chunks;
  }
  rows = chunk_size;
  in_row = chunk_global * chunk_size;
}

/* seq_info, int32, written by launch 1 for launch 2 -- three arrays of
 * batch_size + 1, entry batch_size holding each one's total:
 *   [0, n)   real token starts, which index the packed output
 *   [n, 2n)  input row starts (q/k/v/gates); the total is the input row count
 *   [2n, 3n) padded chunk starts, which index the workspaces
 * Launch 2 takes it through its query_start_loc pointer, so it needs no scan,
 * no int64 path and no packed-input flag. */
static constexpr int kSeqInfoArrays = 3;

/* FP32 row factors [kQkNormArrays, num_k_heads, total_virtual_seqlen]:
 * r_k = 1/|k|, then r_q = q_scale/|q|. Prenormalized inputs use unit factors;
 * packed padding uses zero factors unless the inputs are prenormalized. */
static constexpr int kQkNormArrays = 2;

/* Launch 2's per-chunk gate set in SLM, chunk_size floats each: the U row factor,
 * exp(a)*r_k, beta, the output row factor, then a and exp(g_last-a) for exact
 * chunks only. A factored chunk's U and output factors are g_multi*r_k and
 * r_q/g_multi with g_multi = exp(P-a); an exact chunk's are r_k and r_q, with the
 * mask applied to o2 and exp(g_last-a) to U on its way to the state. */
static constexpr int kGateSetFloats = 6 * chunk_size;
// Array offsets into the gate set, in chunk_size units.
static constexpr int kGateU = 0, kGateKS = 1, kGateBeta = 2, kGateOut = 3, kGateA = 4,
                     kGateState = 5;

/* A chunk takes the exact path when its decay is past the factored range. */
CUTE_DEVICE bool chunk_is_exact(float a_first, float g_last) {
  return a_first - g_last > kFactoredDecayMax;
}

/* A factored chunk's pivot: g_last, slid toward a[0] just far enough that
 * a[0] - P <= kPivotSpan. An exact chunk keeps P = g_last, so its carried state
 * loads on exp(g_last) and needs no exp(g_last - P) after the state GEMM. */
CUTE_DEVICE float chunk_pivot(float a_first, float g_last) {
  return chunk_is_exact(a_first, g_last) ? g_last : sycl::fmax(g_last, a_first - kPivotSpan);
}

/* Token e's entries of the gate set `g`. Up to kPivotSpan nats of chunk decay the
 * pivot is g_last, and those entries are bit-identical to the earlier form's. */
CUTE_DEVICE void fill_gate_row(float* g, int e, float a_e, float g_last, float pivot,
                               bool exact, float r_k, float r_q, float beta) {
  if (exact) {
    g[kGateU * chunk_size + e] = r_k;
    g[kGateOut * chunk_size + e] = r_q;
    g[kGateA * chunk_size + e] = a_e;
    g[kGateState * chunk_size + e] = sycl::native::exp(g_last - a_e);
  } else {
    const float g_multi = sycl::native::exp(pivot - a_e);
    g[kGateU * chunk_size + e] = g_multi * r_k;
    g[kGateOut * chunk_size + e] = sycl::native::recip(g_multi) * r_q;
  }
  g[kGateKS * chunk_size + e] = sycl::native::exp(a_e) * r_k;
  g[kGateBeta * chunk_size + e] = beta;
}

/* Clip the zero upper-right quadrant of lower-triangular A, Ainv and o2.
 * Block2D stores omit it; clipped loads return zeros without reading it.
 * The inverse also leaves this quadrant untouched. */
static constexpr int zero_quad_col = chunk_size / 2;
CUTE_DEVICE int tri_cols(int m_sg_start) {
  return m_sg_start < zero_quad_col ? zero_quad_col : chunk_size;
}

/* One sequence in the three row spaces above. */
struct SeqCoord {
  int seq_start, seq_end;  // real tokens
  int pre_chunks;          // padded chunks before it
  int in_start, in_rows;   // its first input row; the inputs' row count
};
CUTE_DEVICE SeqCoord seq_coord(const int* seq_info, int b, int batch_size,
                               int total_virtual_seqlen) {
  /* No table: one unpadded sequence, see GDNArguments. */
  if (seq_info == nullptr) {
    return {0, total_virtual_seqlen, 0, 0, total_virtual_seqlen};
  }
  const int n = batch_size + 1;
  return {seq_info[b], seq_info[b + 1], seq_info[2 * n + b], seq_info[n + b],
          seq_info[n + batch_size]};
}

/* Launch 1 without a conv prologue: q/k and the gates are read as given. The
 * conv1d front-end's chunk-kernel placement (ConvQkPrologue, in
 * xe35_chunk_causal_conv1d_kernels.hpp) is the other model of this interface. */
struct NoConvPrologue {
  static constexpr bool kEnabled = false;
  static constexpr int kTok = 1;
  template <class... Args>
  CUTE_DEVICE void convolve_rows(Args&&...) const {}
  CUTE_DEVICE int real_token(int vt) const { return vt; }
  CUTE_DEVICE float gate_a(int, int) const { return 0.0f; }
  CUTE_DEVICE float gate_b(int, int) const { return 0.0f; }
};

/* Launch 2 reading v as given. ConvVSource (xe35_chunk_causal_conv1d_kernels.hpp)
 * is the other model: it convolves V from mixed_qkvz in the kernel and commits
 * the conv state. */
struct NoConvVSource {
  static constexpr bool kEnabled = false;
};

/* Stages 1 and 2 for one (chunk, k_head): publish Q/K row norm factors,
 * compute masked KK/QK products on raw rows, and form each v_head's A.
 * Invert A in place; launch 2 applies the remaining row factors to raw o2. */
/* o2 is stored once per k_head: launch 2 applies its per-v_head decay mask. */
template <typename T, class TiledMMA, class TiledMMAInv, class ConvPrologue = NoConvPrologue>
CUTE_DEVICE void chunk_compute_A_o2_kernel(
    const sycl::local_accessor<float, 1>& slm_mem_const,
    T* A,
    T* o2,
    const T* q,
    const T* k,
    const GateSource<T> gate,
    /* [num_v_heads, total_virtual_seqlen]; may alias gate.a when head-major. */
    float* g_cumsum,
    const SeqStarts query_start_loc,
    /* Launch 2's per-sequence table, see kSeqInfoArrays; nullptr only for
     * one unpadded sequence. */
    int* seq_info,
    /* FP32 row factors [2, num_k_heads, total_virtual_seqlen]; see kQkNormArrays. */
    float* qk_rnorm,
    /* [num_v_heads, total_virtual_seqlen] FP32, pad rows 0: the post-sigmoid
     * beta for launch 2, or nullptr when launch 2 reads the gates itself. */
    float* beta_out,
    const int total_virtual_seqlen,
    const int batch_size,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    /* q/k already L2-normalized (and q scaled) by the conv1d front-end, so the
     * norm prologue below is skipped entirely. See GDNArguments. */
    const bool qk_prenormalized,
    /* The norm prologue's q scale; 0 takes 1/sqrt(head_k_dim). */
    const float q_scale_arg,
    /* Some sequence is not a chunk multiple, so chunk rows need counting. */
    const bool has_tail,
    /* q/k/v and the gates sit at real token rows, not padded ones; see
     * GDNArguments::packed_inputs. */
    const bool packed_inputs,
    /* Groups sharing one (chunk, k_head), each owning kv_ratio / vh_splits of
     * its v_heads; divides kv_ratio. See launch1_vhead_splits. */
    const int vh_splits,
    /* With ConvPrologue::kEnabled, each item first convolves its chunk's
     * q/k from mixed_qkvz (stored for this GEMM and launch 2), takes the q/k
     * row norms from the conv's registers instead of re-reading q/k, and reads
     * the raw gates from mixed_ba. */
    const ConvPrologue conv = {}) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int wg_id = item.get_group(1);
  const int wgs_total = item.get_group_range(1);

  TiledMMA mma{};
  auto wg_tile = mma.tile_mnk();

  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);

  static constexpr auto ATOM_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());

  static constexpr auto SG_M = tile_m / ATOM_M;  // BLK_M / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;  // BLK_N / ATOM_N;

  /* Stage 1 inverts diagonal block (am,am) sub-group-privately, which holds only
   * while a sub-group's rows are exactly one inverse block and its columns an
   * integral number of them. */
  static constexpr int n_blocks_per_sg = int(SG_N) / sub_group_size;
  static_assert(int(SG_M) == inv_block,
                "the sub-group-private diagonal inverse needs SG_M == inv_block");
  static_assert(int(SG_N) % sub_group_size == 0,
                "SG_N must be an integral number of inverse blocks");

  /* A *group* is the cooperative sub-group unit owning one (chunk, k_head); this
   * WG hosts groups_per_wg of them (2 on Xe3p). Ids below are group-local. */
  static constexpr int sgs_per_group = ATOM_M * ATOM_N;
  static constexpr int lanes_per_group = sgs_per_group * sub_group_size;
  /* WG size is MaxThreadsPerXeCore; exact divisibility guarantees no remainder
   * lanes, whose group_id would exceed groups_per_wg and index past the SLM. */
  static_assert(
      MaxThreadsPerXeCore % lanes_per_group == 0,
      "MaxThreadsPerXeCore must be an exact multiple of lanes_per_group");
  const int local_id_raw = item.get_local_linear_id();
  const int local_range_raw = item.get_local_range().size();
  const int groups_per_wg = local_range_raw / lanes_per_group;
  const int group_id = local_id_raw / lanes_per_group;
  const int local_id = local_id_raw % lanes_per_group;

  auto sg = item.get_sub_group();
  const int sg_id = sg.get_group_linear_id() % sgs_per_group;
  const int sg_range = sgs_per_group;
  const int sg_local_id = sg.get_local_linear_id();

  float* slm_mem = static_cast<float*>(
      slm_mem_const.template get_multi_ptr<sycl::access::decorated::no>()
          .get());

  auto thr_mma = mma.get_slice(local_id);

  const int sg_local_m_coord = sg_id / ATOM_N;
  const int sg_local_n_coord = sg_id % ATOM_N;
  int m_sg_start = sg_local_m_coord * SG_M;
  int n_sg_start = sg_local_n_coord * SG_N;

  const int kv_ratio = num_v_heads / num_k_heads;
  const float q_scale =
      q_scale_arg != 0.0f
          ? q_scale_arg
          : 1.0f / sycl::sqrt(static_cast<float>(head_k_dim));

  /* Per-group SLM: kv_ratio beta rows, then r_k/r_q, chunk_size floats each;
   * the prologue publishes them for Phase 3. The cumsum gate is not here: the
   * mask reads it back from g_cumsum, which keeps kv_ratio 8 within 4 KB. */
  float* group_beta_slm_ptr = slm_mem + group_id * (kv_ratio + 2) * chunk_size;
  float* group_rk_slm_ptr = group_beta_slm_ptr + kv_ratio * chunk_size;
  float* group_rq_slm_ptr = group_rk_slm_ptr + chunk_size;

  /* One work item per (chunk, k_head). Taking k_head as the fast index keeps
   * consecutive groups on one chunk, so they share its K/Q rows in L1. */
  /* Lane-parallel: every group runs this before its first item, so a serial
   * walk would put batch_size dependent loads on each one's path. */
  int lane_chunks = 0;
  for (int b = sg_local_id; b < batch_size; b += sub_group_size) {
    const int seq_len = query_start_loc[b + 1] - query_start_loc[b];
    lane_chunks += (seq_len + chunk_size - 1) / chunk_size;
  }
  const int total_chunks_all =
      sycl::reduce_over_group(sg, lane_chunks, sycl::plus<int>());
  /* The host checks only the totals, which size every buffer; the offsets live
   * here. Unless their padded chunks fit total_virtual_seqlen and they end at
   * total_seqlen, launch 1 does no work and hands launch 2 empty sequences, so
   * neither touches a row past either total. Uniform over the grid, like the
   * barriers it skips. */
  const bool seqs_fit =
      total_chunks_all * chunk_size <= total_virtual_seqlen &&
      query_start_loc[batch_size] == query_start_loc.total_seqlen;
  /* Sub-group 0 of the last WG writes launch 2's table, one scan step per
   * sub_group_size sequences; launch 2 starts only after this kernel ends. The
   * last WG is the one a small problem leaves idle, so the table stays off
   * the first work items' path. */
  if (seq_info != nullptr && wg_id == wgs_total - 1 &&
      sg.get_group_linear_id() == 0) {
    const int n = batch_size + 1;
    int carry = 0;
    for (int b0 = 0; b0 < n; b0 += sub_group_size) {
      const int b = b0 + sg_local_id;
      const int seq_start = (b < n && seqs_fit) ? query_start_loc[b] : 0;
      const int chunks =
          (b < batch_size && seqs_fit)
              ? (query_start_loc[b + 1] - seq_start + chunk_size - 1) / chunk_size
              : 0;
      const int pre =
          carry + sycl::exclusive_scan_over_group(sg, chunks, sycl::plus<int>());
      if (b < n) {
        seq_info[b] = seq_start;
        seq_info[n + b] = packed_inputs ? seq_start : pre * chunk_size;
        seq_info[2 * n + b] = pre;
      }
      carry += sycl::reduce_over_group(sg, chunks, sycl::plus<int>());
    }
  }

  /* One item per (chunk, k_head, split). A split's v_heads are disjoint from
   * every other split's, so A, g_cumsum and beta_out never race; each split
   * recomputes the k_head's norms and K*K^T/Q*K^T, and only split 0 publishes
   * the per-k_head o2 and qk_rnorm. */
  const int vh_per_item = kv_ratio / vh_splits;
  const int total_work = seqs_fit ? total_chunks_all * num_k_heads * vh_splits : 0;
  const int total_groups = wgs_total * groups_per_wg;
  const int global_group_id =
      chunk_dispatch_group_index(wg_id, group_id, groups_per_wg, wgs_total);

  /* Persistent loop. Every group in a WG runs the same num_iters because they
   * share barriers; work-starved ones idle through with has_work=false. */
  const int num_iters = (total_work + total_groups - 1) / total_groups;

  for (int it = 0; it < num_iters; ++it) {
    const int w = global_group_id + it * total_groups;
    const bool has_work = (w < total_work);

    /* Safe placeholders keep idle groups' address math in-bounds. */
    int kv_head_id = 0;
    int chunk_start_offset = 0;
    /* The chunk's first q/k/v/gate row; chunk_start_offset indexes the
     * workspaces. They differ only for a packed partial chunk's batch. */
    int in_row_offset = 0;
    /* Rows at or past chunk_rows are padding: they get log-decay 0 and beta 0,
     * so the cumsum stays flat across them and they write nothing to A. Launch
     * 2 then reads g_last at the last real row and the state is exact. */
    int chunk_rows = chunk_size;
    /* k_head fastest, then split: a chunk's items stay on consecutive groups. */
    int split = 0;
    if (has_work) {
      kv_head_id = w % num_k_heads;
      split = (w / num_k_heads) % vh_splits;
      const int chunk_global = w / (num_k_heads * vh_splits);
      chunk_start_offset = chunk_global * chunk_size;
      in_row_offset = chunk_start_offset;
      if (has_tail) {
        locate_chunk(query_start_loc, batch_size, chunk_global, packed_inputs,
                     chunk_rows, in_row_offset);
      }
    }

    // Hoist raw Q/K address setup above the gate and norm loops.
    /* The surface ends at the chunk's last real row, so the 2D loads read the
     * padding rows as zeros: with packed inputs those rows belong to the next
     * sequence, or lie past the inputs' end. */
    auto k_ptr = k +
                  static_cast<int64_t>(in_row_offset) * num_k_heads *
                      head_k_dim +
                  kv_head_id * head_k_dim;
    auto K_tensor_shape = make_shape(chunk_rows, head_k_dim);
    auto K_tensor = make_tensor(
        make_gmem_ptr(k_ptr),
        make_layout(
            K_tensor_shape, make_stride(head_k_dim * num_k_heads, _1{})));

    auto q_ptr = q +
                  static_cast<int64_t>(in_row_offset) * num_k_heads *
                      head_k_dim +
                  kv_head_id * head_k_dim;
    auto Q_tensor_shape = make_shape(chunk_rows, head_k_dim);
    auto Q_tensor = make_tensor(
        make_gmem_ptr(q_ptr),
        make_layout(
            Q_tensor_shape, make_stride(head_k_dim * num_k_heads, _1{})));

    /* The gates' first token: the chunk's input row, or with the conv prologue
     * (which reads them from token-major mixed_ba) the chunk's first real token. */
    int gate_row0 = in_row_offset;

    /* Conv prologue. Sub-group s convolves the chunk's 16-token slice s over
     * the k_head's q and k channels (v is launch 2's) and stores it, so it
     * alone holds whole q and k rows and reduces their norms from the stored
     * bf16 values with the norm loop's butterfly. A lane sums the two channels
     * it holds of each 32-channel block, not the norm loop's packs, so a factor
     * can differ from the separate path's in the last fp32 bit. B1 publishes
     * the stores to the GEMM's block2D loads and the factors to the mask. */
    if constexpr (ConvPrologue::kEnabled) {
      static_assert(ConvPrologue::kTok * sgs_per_group == chunk_size,
                    "the group's sub-groups must tile the chunk in conv slices");
      constexpr int kTok = ConvPrologue::kTok;
      if (has_work) {
        gate_row0 = packed_inputs ? in_row_offset : conv.real_token(chunk_start_offset);
        float q_sum[kTok] = {};
        float k_sum[kTok] = {};
        conv.convolve_rows(kv_head_id, chunk_start_offset + sg_id * kTok, sg_local_id,
                           q_sum, k_sum);
        CUTE_UNROLL
        for (int off = sub_group_size / 2; off > 0; off >>= 1) {
          float q_sh[kTok];
          float k_sh[kTok];
          CUTE_UNROLL
          for (int r = 0; r < kTok; ++r) {
            q_sh[r] = sycl::permute_group_by_xor(sg, q_sum[r], off);
            k_sh[r] = sycl::permute_group_by_xor(sg, k_sum[r], off);
          }
          CUTE_UNROLL
          for (int r = 0; r < kTok; ++r) {
            q_sum[r] += q_sh[r];
            k_sum[r] += k_sh[r];
          }
        }
        /* Same rows the norm loop would publish: every row, or with packed
         * inputs only the real ones; the fill below covers the rest. */
        const int conv_norm_rows = packed_inputs ? chunk_rows : chunk_size;
        if (sg_local_id == 0) {
          CUTE_UNROLL
          for (int r = 0; r < kTok; ++r) {
            const int row = sg_id * kTok + r;
            if (row >= conv_norm_rows) continue;
            group_rk_slm_ptr[row] = 1.0f / sycl::sqrt(k_sum[r] + eps);
            group_rq_slm_ptr[row] = q_scale / sycl::sqrt(q_sum[r] + eps);
          }
        }
      }
    }

    /* Cumsum gate  g[t] = cumsum_{i<=t} log_gate(a[i]), one v_head per
     * sub-group; raw, log_gate is softplus(a[i]+dt_bias)*(-exp(A_log)). The total
     * goes to g_cumsum only, and the mask below reads it back from there. */
    /* The item's first v_head; its SLM beta slots are indexed from here. */
    const int vh_lo = kv_head_id * kv_ratio + split * vh_per_item;
    if (has_work) {
      const int vh_hi = vh_lo + vh_per_item;
      for (int vh = vh_lo + sg_id; vh < vh_hi; vh += sg_range) {
        const float coeff_h = gate.coeff(vh);
        const float bias_h = gate.bias(vh);
        float* vh_beta_slm_ptr = group_beta_slm_ptr + (vh - vh_lo) * chunk_size;
        constexpr int local_num = chunk_size / sub_group_size;
        float g_local[local_num] = {};
        float b_local[local_num];
        float g_local_sum = 0.0f;
        /* Packed, a partial chunk's padding rows may lie past the gates' end,
         * so they reread its last real row; their values are discarded below. */
        /* mixed_ba is indexed by real token, so with the conv prologue the
         * padding rows of a padded chunk would read the next sequence too. */
        const int gate_tok_max =
            (packed_inputs || ConvPrologue::kEnabled) ? chunk_rows - 1 : chunk_size - 1;
        if constexpr (ConvPrologue::kEnabled) {
          CUTE_UNROLL
          for (int c = 0; c < local_num; ++c) {
            const int tok = gate_row0 + sycl::min(sg_local_id * local_num + c, gate_tok_max);
            g_local[c] = conv.gate_a(tok, vh);
            b_local[c] = sigmoid_beta(conv.gate_b(tok, vh));
          }
        } else {
          CUTE_UNROLL
          for (int c = 0; c < local_num; ++c) {
            g_local[c] = gate.a[gate.index(
                in_row_offset + sycl::min(sg_local_id * local_num + c, gate_tok_max),
                vh)];
          }
          /* beta once per (token, v_head), with the gates. In the mask each lane
           * would reload and sigmoid SG_M rows, one cache line per row when the
           * gates are token-major. */
          CUTE_UNROLL
          for (int c = 0; c < local_num; ++c) {
            const int tok = sg_local_id * local_num + c;
            b_local[c] = gate.beta(in_row_offset + sycl::min(tok, gate_tok_max), vh);
          }
        }
        CUTE_UNROLL
        for (int c = 0; c < local_num; ++c) {
          g_local[c] = gate.log_gate(g_local[c], coeff_h, bias_h);
        }
        /* Padding rows: zero decay and zero beta. A chunk-uniform pass, as a
         * per-element select above it would cost every full chunk. */
        if (chunk_rows < chunk_size) {
          CUTE_UNROLL
          for (int c = 0; c < local_num; ++c) {
            const int tok = sg_local_id * local_num + c;
            if (tok >= chunk_rows) {
              g_local[c] = 0.0f;
              b_local[c] = 0.0f;
            }
          }
        }
        CUTE_UNROLL
        for (int c = 0; c < local_num; ++c) {
          const int tok = sg_local_id * local_num + c;
          vh_beta_slm_ptr[tok] = b_local[c];
          if (beta_out != nullptr) {
            beta_out[(chunk_start_offset + tok) + vh * total_virtual_seqlen] =
                b_local[c];
          }
        }
        CUTE_UNROLL
        for (int c = 0; c < local_num; ++c) {
          g_local_sum += g_local[c];
        }
        g_local_sum = sycl::inclusive_scan_over_group(
            sg, g_local_sum, sycl::plus<float>());
        CUTE_UNROLL
        for (int c = local_num - 1; c >= 0; --c) {
          const int tok = sg_local_id * local_num + c;
          g_cumsum[(chunk_start_offset + tok) + vh * total_virtual_seqlen] =
              g_local_sum;
          g_local_sum -= g_local[c];
        }
      }
    }

    // Compute Q/K row norms with subgroup reductions and interleaved loads.
    static constexpr int k_elems_per_step = sub_group_size * elem_per_item;
    static constexpr int kNormCacheSteps =
        kNormCacheHeadKDim / k_elems_per_step;
    // head_k_dim is a validated multiple of chunk_size, so the step guards
     // below are scalar branches, not per-lane masks.
    const int k_steps = head_k_dim / k_elems_per_step;
    const int k_steps_cached =
        (k_steps < kNormCacheSteps) ? k_steps : kNormCacheSteps;
    const int k_dim_uncached = k_steps_cached * k_elems_per_step;

    using norm_pack_t = norm_pack<T, elem_per_item>;
    using norm_word_t = typename norm_pack_t::word_t;
    // Load-bearing: a padded pack would widen the message past its elements.
    static_assert(
        sizeof(norm_pack_t) == sizeof(T) * elem_per_item,
        "norm_pack must be exactly its elements");

    // Interleave four independent row reductions and their gathers per subgroup.
    static constexpr int kRowUnroll = 4;
    /* Packed inputs reduce only real rows; duplicate unroll slots do not publish.
     * Prenormalized inputs skip reduction and receive unit factors below.
     * All work-items must still reach the workgroup barrier. */
    const int norm_rows = (has_work && !qk_prenormalized)
                              ? (packed_inputs ? chunk_rows : chunk_size)
                              : 0;
    static_assert(chunk_size % (kRowUnroll * sgs_per_group) == 0,
                  "row unroll must divide the chunk so no slot is out of range");
    // The conv prologue already published the norms of rows < norm_rows.
    const int norm_loop_rows = ConvPrologue::kEnabled ? 0 : norm_rows;
    for (int row0 = sg_id; row0 < norm_loop_rows;
         row0 += kRowUnroll * sg_range) {
      const T* q_row[kRowUnroll];
      const T* k_row[kRowUnroll];
      float q_sum[kRowUnroll] = {};
      float k_sum[kRowUnroll] = {};
      norm_word_t q_w[kRowUnroll][kNormCacheSteps];
      norm_word_t k_w[kRowUnroll][kNormCacheSteps];
      bool row_live[kRowUnroll];
      CUTE_UNROLL
      for (int u = 0; u < kRowUnroll; ++u) {
        const int row_u = row0 + u * sg_range;
        row_live[u] = row_u < norm_rows;
        const int row = row_live[u] ? row_u : row0;
        int64_t handle_idx =
            (static_cast<int64_t>(in_row_offset) + row) * num_k_heads +
            kv_head_id;
        q_row[u] = q + handle_idx * head_k_dim;
        k_row[u] = k + handle_idx * head_k_dim;
      }
      /* One step's gathers for every paired row. Every gather issues before the
       * first and/shl, so the window covers itself instead of each load waiting
       * 4 instructions for its unpack. */
      auto stage_step = [&](int s, int k_dim_idx) {
        CUTE_UNROLL
        for (int u = 0; u < kRowUnroll; ++u) {
          q_w[u][s] =
              *reinterpret_cast<const norm_word_t*>(q_row[u] + k_dim_idx);
          k_w[u][s] =
              *reinterpret_cast<const norm_word_t*>(k_row[u] + k_dim_idx);
        }
      };
      const int lane_off = sg_local_id * elem_per_item;
      CUTE_UNROLL
      for (int s = 0; s < kNormCacheSteps; ++s) {
        if (s >= k_steps_cached) break;
        stage_step(s, s * k_elems_per_step + lane_off);
      }
      // Per-(s,u) body, so either nesting order instantiates it once and each
      // q_sum[u] still accumulates over (s, e) in order -- bit-exact.
      auto reduce_su = [&](int s, int u) {
        norm_pack_t q_pk;
        norm_pack_t k_pk;
        q_pk.w = q_w[u][s];
        k_pk.w = k_w[u][s];
        CUTE_UNROLL
        for (int e = 0; e < elem_per_item; ++e) {
          float q_value = static_cast<float>(q_pk.e[e]);
          float k_value = static_cast<float>(k_pk.e[e]);
          q_sum[u] += q_value * q_value;
          k_sum[u] += k_value * k_value;
        }
      };
      CUTE_UNROLL
      for (int s = 0; s < kNormCacheSteps; ++s) {
        if (s >= k_steps_cached) break;
        CUTE_UNROLL
        for (int u = 0; u < kRowUnroll; ++u) reduce_su(s, u);
      }
      /* Uncached remainder (head_k_dim > kNormCacheHeadKDim only): reduce from
       * gmem, re-read in the matching tail below. Run it even for a duplicate
       * slot, so both slots' norms stay identical. */
      CUTE_UNROLL
      for (int u = 0; u < kRowUnroll; ++u) {
        for (int k_dim_idx = k_dim_uncached + sg_local_id * elem_per_item;
              k_dim_idx < head_k_dim;
              k_dim_idx += k_elems_per_step) {
          CUTE_UNROLL
          for (int e = 0; e < elem_per_item; ++e) {
            float q_value = q_row[u][k_dim_idx + e];
            float k_value = k_row[u][k_dim_idx + e];
            q_sum[u] += q_value * q_value;
            k_sum[u] += k_value * k_value;
          }
        }
      }
      /* Hand-rolled XOR butterfly: reduce_over_group routes every chain through
       * one scratch register pair, serializing them. Bit-exact -- same pairings. */
      CUTE_UNROLL
      for (int off = sub_group_size / 2; off > 0; off >>= 1) {
        float q_sh[kRowUnroll];
        float k_sh[kRowUnroll];
        CUTE_UNROLL
        for (int u = 0; u < kRowUnroll; ++u) {
          q_sh[u] = sycl::permute_group_by_xor(sg, q_sum[u], off);
          k_sh[u] = sycl::permute_group_by_xor(sg, k_sum[u], off);
        }
        CUTE_UNROLL
        for (int u = 0; u < kRowUnroll; ++u) {
          q_sum[u] += q_sh[u];
          k_sum[u] += k_sh[u];
        }
      }
      CUTE_UNROLL
      for (int u = 0; u < kRowUnroll; ++u) {
        q_sum[u] = sycl::sqrt(q_sum[u] + eps);
        k_sum[u] = sycl::sqrt(k_sum[u] + eps);
      }
      /* Lane 0 leaves each live row's factors in SLM only: one lane storing one
       * float per row to gmem made every store a partial cache-line write. */
      CUTE_UNROLL
      for (int u = 0; u < kRowUnroll; ++u) {
        if (!row_live[u] || sg_local_id != 0) continue;
        const int row = row0 + u * sg_range;
        group_rk_slm_ptr[row] = 1.0f / k_sum[u];
        group_rq_slm_ptr[row] = q_scale / q_sum[u];
      }
    }
    // Fill skipped rows: unit factors for prenormalized inputs, otherwise zero.
    if (has_work) {
      const float fill = qk_prenormalized ? 1.0f : 0.0f;
      for (int row = norm_rows + local_id; row < chunk_size; row += lanes_per_group) {
        group_rk_slm_ptr[row] = fill;
        group_rq_slm_ptr[row] = fill;
      }
    }
    item.barrier(sycl::access::fence_space::global_and_local);

    /* The chunk's factors, published for launch 2 as whole lines: each
     * sub-group stores 16 consecutive floats, a full 64 B line, per array. In
     * flight across the GEMM below; nothing in this launch reads them back. */
    if (has_work && split == 0) {
      const int64_t gi =
          static_cast<int64_t>(kv_head_id) * total_virtual_seqlen + chunk_start_offset;
      const int64_t gi_q = gi + static_cast<int64_t>(num_k_heads) * total_virtual_seqlen;
      for (int row = local_id; row < chunk_size; row += lanes_per_group) {
        qk_rnorm[gi + row] = group_rk_slm_ptr[row];
        qk_rnorm[gi_q + row] = group_rq_slm_ptr[row];
      }
    }

    /* One has_work block around the whole span -- accumulators, the shared GEMM
     * and the per-v_head mask/store. Idle groups fall through to the barrier. */
    if (has_work) {
      /* Identity tensor and base accumulators are layout-only — independent
       * of v_head_id since A and o2 share the same per-chunk shape/stride. */
      auto C_tensor_shape = make_shape(chunk_size, chunk_size);
      Tensor cC = make_identity_tensor(C_tensor_shape);
      Tensor gC =
          local_tile(cC, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

      auto tSrA_base = thr_mma.partition_sg_fragment_C(gC);
      auto tSrO2_base = thr_mma.partition_sg_fragment_C(gC);

      clear(tSrA_base);
      clear(tSrO2_base);
      gemm_TTS_shareB_multi_tile(
          local_id, K_tensor, Q_tensor, K_tensor, tSrA_base,
          tSrO2_base, 0, 0, mma);

      /* Mask the upper triangle once for all v_heads. Zero beta masks padding.
       * Apply r_k to both axes of KK; keep QK raw for launch 2's row scaling. */
      float rk_m[SG_M];
      CUTE_UNROLL
      for (int sm = 0; sm < SG_M; ++sm) {
        rk_m[sm] = group_rk_slm_ptr[m_sg_start + sm];
      }
      CUTE_UNROLL
      for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
        const int n_idx = n_sg_start + sn * sub_group_size + sg_local_id;
        const float rk_n = group_rk_slm_ptr[n_idx];
        CUTE_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          const int m_idx = m_sg_start + sm;
          const int idx = sn * SG_M + sm;
          if (m_idx < n_idx) {
            tSrA_base(idx) = 0.0f;
            tSrO2_base(idx) = 0.0f;
          } else {
            tSrA_base(idx) *= rk_m[sm] * rk_n;
          }
        }
      }

      /* Every v_head's o2 is a rank-1 rescaling of this base, so publish it once
       * here, indexed by kv_head_id, and let the g_idx loop handle only A. */
      if (split == 0) {
        auto O2_ptr = o2 +
                      static_cast<int64_t>(kv_head_id) * total_virtual_seqlen *
                          chunk_size +
                      chunk_start_offset * chunk_size;
        auto O2_tensor = make_tensor(
            make_gmem_ptr(O2_ptr),
            make_layout(make_shape(chunk_size, tri_cols(m_sg_start)),
                        make_stride(chunk_size, _1{})));
        auto copy_O2_c = get_line_copy_D(mma, O2_tensor);
        auto thr_copy_O2_c = copy_O2_c.get_slice(local_id);
        auto tCrO2_c = thr_copy_O2_c.partition_sg_fragment_S(gC);
        auto tCgO2_c = thr_copy_O2_c.partition_D(gC);
        reorder(tSrO2_base, tCrO2_c);
        copy(copy_O2_c, tCrO2_c, tCgO2_c);
      }

      for (int g_idx = 0; g_idx < vh_per_item; ++g_idx) {
        const int v_head_id = vh_lo + g_idx;

        /* The gate loop above wrote this v_head's cumsum to g_cumsum, and the
         * post-normalization barrier's global fence published it to the WG. */
        const float* g_row = g_cumsum + chunk_start_offset +
                                 static_cast<int64_t>(v_head_id) * total_virtual_seqlen;

        auto A_ptr = A +
                      static_cast<int64_t>(v_head_id) * total_virtual_seqlen *
                          chunk_size +
                      chunk_start_offset * chunk_size;
        auto A_tensor = make_tensor(
            make_gmem_ptr(A_ptr),
            make_layout(make_shape(chunk_size, tri_cols(m_sg_start)),
                        make_stride(chunk_size, _1{})));

        auto copy_A_c = get_line_copy_D(mma, A_tensor);
        auto thr_copy_A_c = copy_A_c.get_slice(local_id);
        auto tCrA_c = thr_copy_A_c.partition_sg_fragment_S(gC);
        auto tCgA_c = thr_copy_A_c.partition_D(gC);

        /* Per-v_head working copy of the shared A base: the mask mutates it in
         * place while the base stays clean for the next iteration. o2 needs no
         * copy -- it was published once above. */
        auto tSrA_c = thr_mma.partition_sg_fragment_C(gC);
        cute::copy(tSrA_base, tSrA_c);

        /* A's mask, on a base whose strict upper rows already read 0:
         * m>n => *=exp(g[m]-g[n])*beta[m], m==n => 1. o2 is not touched here --
         * its per-v_head factor is separable and launch 2 reapplies it. */
        /* Filled by the prolog, fenced by the post-norm barrier. */
        const float* beta_slm_ptr = group_beta_slm_ptr + g_idx * chunk_size;
        float beta_reg[SG_M];
        CUTE_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          beta_reg[sm] = beta_slm_ptr[m_sg_start + sm];
        }
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          int n_idx = n_sg_start + sn * sub_group_size + sg_local_id;
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            int m_idx = m_sg_start + sm;
            int idx = sn * SG_M + sm;
            float beta_value = beta_reg[sm];
            /* g decreases, so the exponent is <= 0 exactly on the kept m>=n
             * entries; clamping leaves those bit-exact and stops the discarded
             * ones overflowing to Inf, which the zeroed base would turn to NaN. */
            float e = sycl::native::exp(
                sycl::fmin(g_row[m_idx] - g_row[n_idx], 0.0f));

            tSrA_c(idx) *= e * beta_value;
            if (m_idx == n_idx) {
              tSrA_c(idx) = 1.0f;
            }
          }
        }

        /* Publish Inv(i,i) rather than L(i,i): block (am,am) lies wholly inside
         * SG (am, am / n_blocks_per_sg) as one 16-element run, so step 1 is
         * sub-group-private. */
        assert_compact_frag(tSrA_c);
        if (sg_local_n_coord == sg_local_m_coord / n_blocks_per_sg) {
          for_each(make_seq<n_blocks_per_sg>{}, [&](auto sn) {
            if (sn == sg_local_m_coord % n_blocks_per_sg) {
              auto diag = make_tensor(tSrA_c.data() + sn * SG_M,
                                      make_layout(Int<inv_block>{}));
              invert_diag_block(sg, sg_local_id, diag);
            }
          });
        }

        reorder(tSrA_c, tCrA_c);
        copy(copy_A_c, tCrA_c, tCgA_c);
      }
    }

    /* One WAR fence per chunk: each v_head read its own SLM slot, so the only
     * hazard is the next item's gate loop. It also publishes A to the siblings,
     * which is why the fence spans global as well as local. */
    item.barrier(sycl::access::fence_space::global_and_local);

    /* Stage 2: one sub-group per v_head inverts a 64x64 L in place, in the same
     * iteration that stored the tiles so they are still in L1: one trip while
     * the item's v_heads fit sgs_per_group. */
    const int inv_items = has_work ? vh_per_item : 0;
    for (int j = sg_id; j < inv_items; j += sg_range) {
      const int v_head_id = vh_lo + j;
      auto A_ptr = A +
                   static_cast<int64_t>(v_head_id) * total_virtual_seqlen *
                       chunk_size +
                   chunk_start_offset * chunk_size;
      invert_chunk_matrix<T, TiledMMAInv>(A_ptr, sg_local_id);
    }

    /* One WG barrier closes the inverse: one sub-group produced each A but
     * the whole group and its siblings consume it. */
    item.barrier(sycl::access::fence_space::global_and_local);
  }
}

/* One (batch, v_head, dv tile) per work-group, walking its chunks in order:
 * output plus state update, with `Ainv` and `O2` arriving from launch 1. SLM
 * holds the per-token gate set (kGateSetFloats) and one bf16 delta/U tile.
 * PrefetchNext L1-prefetches the next chunk's operands under the state update:
 * it pays only when the grid is too small for other WGs to hide the latency,
 * so the host picks it by grid size (see launch_stage_fwd_o).
 *
 * Context-parallel split (num_segments > 1): each sequence is cut into
 * num_segments chunk-aligned segments of seg_chunks chunks, and two passes run.
 * The StateOnly pass is one WG per (batch, v_head, dv tile) walking every
 * segment but the last without Q, O2 or O, publishing the state entering
 * segment s to cp_state slot s; slot 0 is the initial state, copied so that the
 * second pass never reads ssm_state while its last segment writes it. The full
 * pass is one WG per (batch, segment, v_head, dv tile), grid dim 0 being
 * batch * num_segments: each starts from its slot, writes its own tokens of O,
 * and only the last segment writes ssm_state. The chunk arithmetic is that of
 * the unsplit walk and the slots are fp32 like the register state, so the split
 * is bit-identical to it. */
template <typename T, typename StateT, class TiledMMA, int DkTiles,
          bool StateOnly, bool PrefetchNext, class VConv = NoConvVSource>
CUTE_DEVICE void chunk_fwd_o_kernel(
    const sycl::local_accessor<float, 1>& slm_f32_const,  // [2 * kGateSetFloats]
    const sycl::local_accessor<T, 1>& slm_io_const,       // [2 * chunk*tile_n]
    T* core_attn_out,  // [total_seqlen, num_v_heads, head_v_dim]
    const T* o2,       // [num_k_heads, total_virtual_seqlen, chunk_size]
    const T* A_inv,    // [num_v_heads, total_virtual_seqlen, chunk_size]
    const T* q,        // [input rows, num_k_heads, head_k_dim] raw, see seq_info
    const T* k,        // [input rows, num_k_heads, head_k_dim]
    const T* v,        // [input rows, num_v_heads, head_v_dim]
    const float* a,    // launch 1's g_cumsum, [num_v_heads, total_virtual_seqlen]
    const GateSource<T> gate,  // beta at padded rows; `a` carries qk_rnorm
    StateT* ssm_state,  // [cache_batch_size, num_v_heads, head_v_dim, head_k_dim]
    const StateT* ssm_state_in,  // same layout; where the initial state is read
    const int ssm_state_stride_0,
    const int* query_start_loc,  // launch 1's seq_info, or nullptr
    const int* cache_indices,
    const bool* has_initial_state,
    const int total_virtual_seqlen,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    /* Multiplies every output row; 1 unless GDNArguments::scale applies here. */
    const float out_scale,
    /* 1 is the unsplit walk, and cp_state is then unused. */
    const int num_segments,
    float* cp_state,  // [batch_size, num_segments, num_v_heads, head_v_dim, head_k_dim]
    /* With VConv::kEnabled, V is convolved here from mixed_qkvz instead of read
     * from v, and this kernel also commits the conv state (unsplit walk only). */
    const VConv vconv = {}) {
  static_assert(!VConv::kEnabled || !StateOnly, "the conv V source runs in the full pass only");
#if defined(XPU_ENABLED_XE3P)
  static constexpr bool kStageNextGates = !StateOnly && PrefetchNext && DkTiles == 2;
  static constexpr bool kSplitPrefetch = !StateOnly && PrefetchNext && DkTiles == 2;
#else
  static constexpr bool kStageNextGates = false;
  static constexpr bool kSplitPrefetch = false;
#endif
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();
  const int seg = StateOnly ? 0 : item.get_group(0) % num_segments;
  int current_batch_id = StateOnly ? item.get_group(0)
                                   : item.get_group(0) / num_segments;
  int v_head_id = item.get_group(1);
  const int dv = item.get_group(2);
  int local_range = item.get_local_range(2);

  float* slm_f32 = static_cast<float*>(
      slm_f32_const.template get_multi_ptr<sycl::access::decorated::no>().get());
  T* slm_io = static_cast<T*>(
      slm_io_const.template get_multi_ptr<sycl::access::decorated::no>().get());

  /* SLM gate vectors fold r_k into the state/U factors and r_q into the output
   * factor; see kGateSetFloats. */
  /* Double-buffered by chunk parity: chunk n's state phase fills n+1's set,
   * and the next [1] barrier publishes it along with the S shadow. */
  auto gate_buf = [&](int cid) { return slm_f32 + (cid & 1) * kGateSetFloats; };

  /* Fills the gate set for the chunk starting at token tok0 into buffer `g`.
   * Rows at or past `rows` are padding, and their beta of 0 zeroes their U. */
  auto fill_gates = [&](int tok0, int rows, float* g, float g_last, float pivot,
                        bool exact) {
    const int gb = tok0 + v_head_id * total_virtual_seqlen;
    // kernel_launcher repurposes gate.a for launch 1's r_k/r_q workspace.
    const float* rk = gate.a +
        static_cast<int64_t>(v_head_id / (num_v_heads / num_k_heads)) * total_virtual_seqlen + tok0;
    const float* rq = rk + static_cast<int64_t>(num_k_heads) * total_virtual_seqlen;
    if constexpr (kSplitPrefetch) {
      if (local_id < chunk_size) {
        const int e = local_id;
        // Load gate inputs before storing factors to SLM.
        const float a_e = a[gb + e];
        const float r_k = rk[e];
        const float r_q = rq[e];
        const float beta = gate.beta(tok0 + e, v_head_id);
        fill_gate_row(g, e, a_e, g_last, pivot, exact, r_k, r_q, beta);
        if (e >= rows) g[kGateBeta * chunk_size + e] = 0.0f;
      }
    } else {
      CUTE_UNROLL
      for (int e = local_id; e < chunk_size; e += local_range) {
        fill_gate_row(g, e, a[gb + e], g_last, pivot, exact, rk[e], rq[e],
                      gate.beta(tok0 + e, v_head_id));
      }
      // Zero padding beta in a separate pass to keep the main loop free of selects.
      if (rows < chunk_size) {
        CUTE_UNROLL
        for (int e = local_id; e < chunk_size; e += local_range) {
          if (e >= rows) g[kGateBeta * chunk_size + e] = 0.0f;
        }
      }
    }
  };

  TiledMMA mma{};
  auto wg_tile = mma.tile_mnk();

  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);
  static_assert(
      decltype(tile_m)::value == chunk_size &&
          decltype(tile_n)::value == chunk_size,
      "the SLM handoff tiles are (chunk_size, tile_n); both must be 64 so the "
      "U tile spans a whole chunk of tokens and one dv tile");

  static constexpr auto ATOM_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto SG_M = tile_m / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;

  auto sg_local_m_coord = cutlass::get_sub_group_id() / ATOM_N;
  int m_sg_start = sg_local_m_coord * SG_M;

  const int kv_ratio = num_v_heads / num_k_heads;
  const int kv_head_id = v_head_id / kv_ratio;

  /* Every SLM handoff is a lane-blocked B tile (see gemm.hpp): delta and U
   * are consumed as the B operand of the U, O and state GEMMs, and the S
   * shadow -- the WG's (dv tile, head_k_dim) slice of the state in bf16, one
   * tile per dk k-tile -- is what the K.S^T / Q.S^T GEMM contracts against.
   * The shadow is rewritten from the fp32 register state at the end of every
   * chunk, so S never round-trips gmem inside the chunk loop. */
  SlmPtr slm_tiles = reinterpret_cast<SlmPtr>(
      slm_io_const.template get_multi_ptr<sycl::access::decorated::yes>()
          .get());
  /* Separate delta and U for Dk128 single-wave grids to avoid an overwrite
   * barrier. Other geometries share the tile to limit SLM usage. */
  SlmPtr delta_tile = slm_tiles;
  constexpr bool kSeparateU = kFwdOSeparateU<StateOnly, PrefetchNext, DkTiles>;
  SlmPtr u_tile = slm_tiles + (kSeparateU ? kSlmBTileBytes : 0);
  SlmPtr s_tiles = slm_tiles + (kSeparateU ? 2 : 1) * kSlmBTileBytes;

  auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sg_n = cutlass::get_sub_group_id() % ATOM_N;
  const int sg_m = sg_local_m_coord;

  auto thr_mma = mma.get_slice(local_id);
  Tensor cLocal = make_identity_tensor(make_shape(tile_m, tile_n));
  /* One packed B tile serves the SLM-side operand of every single-k-tile GEMM:
   * delta for the U GEMM, then U for the O GEMM and both state tiles. */
  PackedBFrag B_op;

  {
    const int batch_id = current_batch_id;
    /* query_start_loc is launch 1's seq_info table; grid dim 0 is batch *
     * segments. */
    const SeqCoord sc = seq_coord(
        query_start_loc, batch_id,
        static_cast<int>(item.get_group_range(0)) / (StateOnly ? 1 : num_segments),
        total_virtual_seqlen);
    const int seq_start_offset = sc.seq_start;
    const int seq_end_offset = sc.seq_end;
    const int seq_len = seq_end_offset - seq_start_offset;
    const int current_chunks = (seq_len + chunk_size - 1) / chunk_size;
    const int pre_chunks = sc.pre_chunks;
    /* Chunk cid's first q/k/v row, and its rows before the inputs end, which
     * bound the 2D loads: a packed final chunk reads zeros past the end, and
     * its other padding rows -- the next sequence's -- only meet beta 0. */
    auto in_row = [&](int cid) {
      return static_cast<int64_t>(sc.in_start + cid * chunk_size);
    };
    auto in_rows = [&](int cid) {
      return sycl::min(chunk_size, sc.in_rows - sc.in_start - cid * chunk_size);
    };

    /* This WG's chunks [chunk_begin, chunk_end). A sequence too short to fill
     * every segment leaves the trailing ones empty, so last_seg, not
     * num_segments - 1, is the one that owns the final state. */
    const int seg_chunks =
        sycl::max((current_chunks + num_segments - 1) / num_segments, 1);
    const int last_seg =
        current_chunks > 0 ? (current_chunks - 1) / seg_chunks : 0;
    if constexpr (StateOnly) {
      if (last_seg == 0) {
        return;
      }
    } else {
      if (seg > last_seg) {
        return;
      }
    }
    const int chunk_begin = seg * seg_chunks;
    /* Real rows of chunk cid: all of them but in the last, partial chunk. */
    auto real_rows = [&](int cid) {
      return sycl::min(chunk_size, seq_len - cid * chunk_size);
    };
    const int chunk_end = StateOnly
                              ? last_seg * seg_chunks
                              : sycl::min(chunk_begin + seg_chunks, current_chunks);
    /* Unsplit, the WG reads and writes ssm_state itself. */
    const bool split = last_seg > 0;
    /* Segment 0 of a split starts from slot 0, which the state-only pass fills
     * only when there is an initial state; every later slot always holds one. */
    const bool initial_state =
        seg > 0 || (has_initial_state == nullptr) || has_initial_state[batch_id];
    auto cp_slot = [&](int s) {
      return cp_state +
             ((static_cast<int64_t>(batch_id) * num_segments + s) * num_v_heads +
              v_head_id) *
                 head_v_dim * head_k_dim;
    };

    const int64_t state_off =
        static_cast<int64_t>(cache_indices[batch_id]) * ssm_state_stride_0 +
        v_head_id * head_v_dim * head_k_dim;
    StateT* ssm_state_ptr = ssm_state + state_off;
    /* Only the initial load uses it, so it is dead inside the chunk loop. */
    const StateT* ssm_state_in_ptr = ssm_state_in + state_off;

    /* S is loop-invariant per (v_head, dv) and touches gmem exactly twice. It
     * is carried transposed: S^T(dk, dv), one fp32 C fragment per dk tile, so
     * the state update S^T += K^T U consumes U as a B operand like the O GEMM
     * does, and its C fragment stores into the S shadow exactly like delta and
     * U do. Lane `lane` of sub-group (sg_m, sg_n) holds S^T rows
     * dk = 64 d + 16 sg_m + (v % 16) at column dv = 32 sg_n + lane + 16 (v / 16)
     * of this WG's dv tile, which is all the gmem load/store below needs. */
    static_assert(DkTiles >= 1 && DkTiles <= kMaxDkTiles);
    constexpr int dk_tiles = DkTiles;
    /* Two named fragments, selected at compile time: a runtime-selected
     * reference (or an aggregate of fragments) takes their addresses and pushes
     * them out to private memory. */
    auto tSrS0 = thr_mma.partition_sg_fragment_C(cLocal);
    auto tSrS1 = thr_mma.partition_sg_fragment_C(cLocal);
    auto tSrS2 = thr_mma.partition_sg_fragment_C(cLocal);
    auto with_S = [&](auto d_, auto&& fn) {
      if constexpr (decltype(d_)::value == 0) {
        fn(tSrS0);
      } else if constexpr (decltype(d_)::value == 1) {
        fn(tSrS1);
      } else {
        fn(tSrS2);
      }
    };
    auto s_gmem_index = [&](int d, int v) {
      const int dk_idx = chunk_size * d + SG_M * sg_m + (v % SG_M);
      const int dv_idx = tile_n * dv + SG_N * sg_n + lane + sub_group_size * (v / SG_M);
      return dv_idx * head_k_dim + dk_idx;
    };
    /* Writes the register state to `dst`, a ssm_state slot or a cp_state slot. */
    auto store_state = [&](auto* dst) {
      using DstT = cute::remove_cvref_t<decltype(*dst)>;
      cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        with_S(d_, [&](auto& tSrS) {
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            dst[s_gmem_index(d, v)] = static_cast<DstT>(tSrS(v));
          }
        });
      });
    };
    /* The full pass of a split never reads ssm_state: see the kernel note. */
    const bool load_from_slot = !StateOnly && split;

    cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
      constexpr int d = decltype(d_)::value;
      with_S(d_, [&](auto& tSrS) {
      if (initial_state) {
        if (load_from_slot) {
          const float* slot = cp_slot(seg);
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            tSrS(v) = slot[s_gmem_index(d, v)];
          }
        } else {
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            tSrS(v) = static_cast<float>(ssm_state_in_ptr[s_gmem_index(d, v)]);
          }
        }
        /* Published by chunk 0's barrier [1]. */
        store_C_frag_slm_B<T>(tSrS, s_tiles + d * kSlmBTileBytes, sg_m, sg_n,
                              lane);
      } else {
        clear(tSrS);
      }
      });
    });
    if constexpr (StateOnly) {
      if (initial_state) {
        store_state(cp_slot(0));
      }
    }

    /* Next-chunk operand prefetch into L1: each chunk's Q/K/V/Ainv/O2 tiles
     * are first touched several dependent steps into the chunk, so they are
     * prefetched one chunk ahead, under the state update. A WG's first chunk
     * is never prefetched: it is needed at once, so its prefetch only added
     * sends. */
    constexpr int kPfSGs = kSplitPrefetch ? 4 : decltype(size(mma))::value / sub_group_size;
    auto prefetch_chunk = [&](int cid) {
      const int64_t off = static_cast<int64_t>(pre_chunks + cid) * chunk_size;
      const int64_t in_off = in_row(cid);
      const int rows = in_rows(cid);
      using PfTile = Shape<Int<chunk_size>, Int<chunk_size>>;
      auto pf_tile = [&](auto const& G, int col) {
        auto pf = make_block_2d_prefetch<kPfSGs>(PfTile{}, G);
        Tensor gT = local_tile(make_identity_tensor(G.shape()), PfTile{},
                               make_coord(0, col));
        prefetch(pf, pf.get_slice(kSplitPrefetch ? local_id - chunk_size : local_id).partition_S(gT));
      };
      auto qk_layout = make_layout(make_shape(rows, head_k_dim),
                                   make_stride(head_k_dim * num_k_heads, _1{}));
      auto tri_left_layout = make_layout(make_shape(chunk_size, zero_quad_col),
                                         make_stride(chunk_size, _1{}));
      auto tri_quad_layout = make_layout(make_shape(zero_quad_col, zero_quad_col),
                                         make_stride(chunk_size, _1{}));
      auto Qn = make_tensor(
          make_gmem_ptr(q + in_off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
          qk_layout);
      auto Kn = make_tensor(
          make_gmem_ptr(k + in_off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
          qk_layout);
      for (int kt = 0; kt < dk_tiles; ++kt) {
        if constexpr (!StateOnly) {
          pf_tile(Qn, kt);
        }
        pf_tile(Kn, kt);
      }
      if constexpr (VConv::kEnabled) {
        pf_tile(make_tensor(make_gmem_ptr(vconv.x_row(seq_start_offset + cid * chunk_size, v_head_id)),
                            make_layout(make_shape(real_rows(cid), head_v_dim),
                                        make_stride(vconv.p.src_row_elems, _1{}))),
                dv);
      } else {
        pf_tile(make_tensor(make_gmem_ptr(v + in_off * num_v_heads * head_v_dim +
                                          v_head_id * head_v_dim),
                            make_layout(make_shape(rows, head_v_dim),
                                        make_stride(head_v_dim * num_v_heads, _1{}))),
                dv);
      }
      // Prefetch the left half and lower-right quadrant; omit the zero quadrant.
      auto pf_tri = [&](const T* base) {
        pf_tile(make_tensor(make_gmem_ptr(base), tri_left_layout), 0);
        pf_tile(make_tensor(make_gmem_ptr(base + zero_quad_col * chunk_size + zero_quad_col),
                            tri_quad_layout),
                0);
      };
      pf_tri(A_inv + static_cast<int64_t>(v_head_id) * total_virtual_seqlen * chunk_size +
             off * chunk_size);
      if constexpr (!StateOnly) {
        pf_tri(o2 + static_cast<int64_t>(kv_head_id) * total_virtual_seqlen * chunk_size +
               off * chunk_size);
      }
    };

    /* --- Chunk inputs, issued ahead of barrier [1] -----------------------------
     * K, Q (full pass only) and V of a chunk depend on nothing the chain
     * produces, yet loaded at their point of use each put a gmem round trip on
     * the serial chain right after [1]. They are issued instead at the top of
     * the chunk, before [1]'s arrive, so the barrier's latency covers them.
     * They are not carried across the back-edge: the compiler copies
     * loop-carried fragments at the phi. The gate scalars the loop top needs
     * are loaded a chunk early, before the previous chunk's state GEMMs
     * (stage_ahead), and handed over under its [4]. */
    auto qk_layout_s = make_layout(make_shape(Int<chunk_size>{}, head_k_dim),
                                   make_stride(head_k_dim * num_k_heads, _1{}));
    auto v_layout_s = make_layout(make_shape(Int<chunk_size>{}, head_v_dim),
                                  make_stride(head_v_dim * num_v_heads, _1{}));
    auto K_proto = make_tensor(make_gmem_ptr(k), qk_layout_s);
    auto V_proto = make_tensor(make_gmem_ptr(v), v_layout_s);
    Tensor gK_proto = local_tile(make_identity_tensor(K_proto.shape()),
                                 select<0, 2>(wg_tile), make_coord(0, _));
    using AStage = decltype(get_block_2d_copy_A<void>(mma, K_proto)
                                .get_slice(local_id)
                                .partition_sg_fragment_D(gK_proto(_, _, 0)));
    Tensor cV = make_identity_tensor(V_proto.shape());
    Tensor gV = local_tile(cV, wg_tile, make_coord(0, dv, 0), Step<_1, _1, X>{});
    using VStage = decltype(get_block_2d_copy_C<void>(mma, V_proto)
                                .get_slice(local_id)
                                .partition_sg_fragment_D(gV));
    /* Chunk n's g_last, pivot and path, staged a chunk ahead with its gate set. */
    float g_last_next = 0.0f;
    float pivot_next = 0.0f;
    bool exact_next = false;
    auto stage_chunk = [&](int cid) {
      const int gb = (pre_chunks + cid) * chunk_size + v_head_id * total_virtual_seqlen;
      g_last_next = a[gb + chunk_size - 1];
      exact_next = chunk_is_exact(a[gb], g_last_next);
      pivot_next = chunk_pivot(a[gb], g_last_next);
    };
    float g_last_ahead = 0.0f;
    float pivot_ahead = 0.0f;
    bool exact_ahead = false;
    auto stage_ahead = [&](int cid) {
      const int gb = (pre_chunks + cid) * chunk_size + v_head_id * total_virtual_seqlen;
      g_last_ahead = a[gb + chunk_size - 1];
      exact_ahead = chunk_is_exact(a[gb], g_last_ahead);
      pivot_ahead = chunk_pivot(a[gb], g_last_ahead);
    };
    if (chunk_begin < chunk_end) {
      stage_chunk(chunk_begin);
      fill_gates((pre_chunks + chunk_begin) * chunk_size, real_rows(chunk_begin),
                 gate_buf(chunk_begin), g_last_next, pivot_next, exact_next);
    }
    if constexpr (!(kStageNextGates)) {
      if (chunk_begin + 1 < chunk_end) stage_ahead(chunk_begin + 1);
    }
    float pivot_exp_next = 1.0f;
    float last_exp_next = 1.0f;
    if constexpr (kStageNextGates) {
      pivot_exp_next = sycl::native::exp(pivot_next);
      last_exp_next = (pivot_next != g_last_next)
          ? sycl::native::exp(g_last_next - pivot_next) : 1.0f;
    }

    /* The conv V source's per-lane weights: loop-invariant. */
    auto v_lane = [&] {
      if constexpr (VConv::kEnabled) {
        return vconv.setup(v_head_id, dv, sg_n, lane);
      } else {
        return 0;
      }
    }();

    for (int chunk_id = chunk_begin; chunk_id < chunk_end; ++chunk_id) {
      const bool has_prev_state = (chunk_id != chunk_begin) || initial_state;
      float* g_multi_slm_ptr = gate_buf(chunk_id);
      float* g_exp_slm_ptr = g_multi_slm_ptr + kGateKS * chunk_size;
      float* beta_slm_ptr = g_multi_slm_ptr + kGateBeta * chunk_size;
      const int out_chunk_offset = seq_start_offset + chunk_id * chunk_size;
      const int chunk_offset = (pre_chunks + chunk_id) * chunk_size;

      /* g_last, path and pivot, handed over under the previous chunk's [4] (or set
       * before the loop). */
      const float g_last_value = g_last_next;
      /* WG-uniform: the whole chunk takes one path. See kFactoredDecayMax. */
      const bool exact = exact_next;
      /* exp(P) loads the carried state, and in a factored chunk Q.S onto the
       * output's row factor; one exp(g_last-P) after the state GEMM puts S' back
       * on g_last. Native exp, as in launch 1: both exponents are <= 0. If exp(P)
       * flushes to 0 in a factored chunk, P < -87 with a[0] - P <= 64, so the first
       * token alone decays past 23 nats and the lost Q.S and carried-state weight is
       * below e^-23. An exact chunk has P = g_last, and exp(g_last) is then the
       * carried state's whole weight, which the decay has erased. */
      const float pivot_value = pivot_next;
      const float pivot_value_exp =
          (kStageNextGates) ? pivot_exp_next : sycl::native::exp(pivot_value);
      /* Exactly 1 unpivoted, so the state epilog skips the walk outright. */
      const bool pivot_shifted = (pivot_value != g_last_value);
      const float last_over_pivot_exp =
          (kStageNextGates) ? last_exp_next :
          (pivot_shifted ? sycl::native::exp(g_last_value - pivot_value) : 1.0f);

      /* This chunk's K, Q and V, issued ahead of [1] so its latency covers
       * theirs. Named fragments plus compile-time selectors, as for S and K^T. */
      AStage tArK0, tArK1, tArK2, tArQ0, tArQ1, tArQ2;
      auto with_K = [&](auto d_, auto&& fn) {
        if constexpr (decltype(d_)::value == 0) {
          fn(tArK0);
        } else if constexpr (decltype(d_)::value == 1) {
          fn(tArK1);
        } else {
          fn(tArK2);
        }
      };
      auto with_Q = [&](auto d_, auto&& fn) {
        if constexpr (decltype(d_)::value == 0) {
          fn(tArQ0);
        } else if constexpr (decltype(d_)::value == 1) {
          fn(tArQ1);
        } else {
          fn(tArQ2);
        }
      };
      VStage tCrV_st;
      const int64_t in_off = in_row(chunk_id);
      const int in_chunk_rows = in_rows(chunk_id);
      {
        const int64_t off = in_off;
        auto qk_layout_c = make_layout(make_shape(in_chunk_rows, head_k_dim),
                                       make_stride(head_k_dim * num_k_heads, _1{}));
        auto Kn = make_tensor(
            make_gmem_ptr(k + off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
            qk_layout_c);
        cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
          with_K(d_, [&](auto& tArK) {
            stage_A_tile_into(local_id, Kn, 0, decltype(d_)::value, mma, tArK);
          });
        });
        if constexpr (!StateOnly) {
          auto Qn = make_tensor(
              make_gmem_ptr(q + off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
              qk_layout_c);
          cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
            with_Q(d_, [&](auto& tArQ) {
              stage_A_tile_into(local_id, Qn, 0, decltype(d_)::value, mma, tArQ);
            });
          });
        }
        if constexpr (VConv::kEnabled) {
          /* The chunk's raw mixed_qkvz rows, through V's own copy, so they land
           * in V's layout; the halo rows above each sub-group come per lane. */
          auto Xn = make_tensor(
              make_gmem_ptr(vconv.x_row(seq_start_offset + chunk_id * chunk_size, v_head_id)),
              make_layout(make_shape(real_rows(chunk_id), head_v_dim),
                          make_stride(vconv.p.src_row_elems, _1{})));
          auto copy_X_c = get_block_2d_copy_C<void>(mma, Xn);
          auto thr_copy_X_c = copy_X_c.get_slice(local_id);
          copy(copy_X_c, thr_copy_X_c.partition_S(gV), tCrV_st);
        } else {
          auto Vn = make_tensor(
              make_gmem_ptr(v + off * num_v_heads * head_v_dim + v_head_id * head_v_dim),
              make_layout(make_shape(in_chunk_rows, head_v_dim),
                          make_stride(head_v_dim * num_v_heads, _1{})));
          auto copy_V_c = get_block_2d_copy_C<void>(mma, Vn);
          auto thr_copy_V_c = copy_V_c.get_slice(local_id);
          copy(copy_V_c, thr_copy_V_c.partition_S(gV), tCrV_st);
        }
      }
      /* The conv V source's halo rows, issued with the chunk's other inputs. */
      auto v_halo = [&] {
        if constexpr (VConv::kEnabled) {
          return vconv.halo(v_lane, current_batch_id, seq_start_offset, seq_len,
                            chunk_id * chunk_size + m_sg_start, v_head_id, dv, sg_n, lane);
        } else {
          return 0;
        }
      }();

      // Issue next-chunk gate inputs while current operands are in flight.
      float next_a = 0.0f, next_rk = 0.0f, next_rq = 0.0f, next_beta = 0.0f;
      float next_first = 0.0f, next_last = 0.0f;
      if constexpr (kStageNextGates) {
        if (chunk_id + 1 < chunk_end) {
          const int tok0 = chunk_offset + chunk_size;
          const int gb = tok0 + v_head_id * total_virtual_seqlen;
          next_first = a[gb];
          next_last = a[gb + chunk_size - 1];
          if (local_id < chunk_size) {
            const float* rk = gate.a +
                static_cast<int64_t>(kv_head_id) * total_virtual_seqlen + tok0;
            const float* rq = rk + static_cast<int64_t>(num_k_heads) * total_virtual_seqlen;
            next_a = a[gb + local_id];
            next_rk = rk[local_id];
            next_rq = rq[local_id];
            next_beta = gate.beta(tok0 + local_id, v_head_id);
          }
        }
      }

      /* [1] Publishes the previous chunk's S shadow store and this chunk's gate
       * set, and WAR-fences the previous chunk's readers of every SLM buffer
       * below. */
      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* --- tensors for this chunk (K, Q, V were staged, see above) --- */
      auto k_ptr = k + in_off * num_k_heads * head_k_dim +
                   kv_head_id * head_k_dim;
      auto K_tensor_T = make_tensor(
          make_gmem_ptr(k_ptr),
          make_layout(make_shape(head_k_dim, in_chunk_rows),
                      make_stride(_1{}, head_k_dim * num_k_heads)));

      auto A_ptr = A_inv +
                   static_cast<int64_t>(v_head_id) * total_virtual_seqlen *
                       chunk_size +
                   static_cast<int64_t>(chunk_offset) * chunk_size;
      // Clip loads from the zero upper-right quadrant.
      auto A_tensor = make_tensor(
          make_gmem_ptr(A_ptr),
          make_layout(make_shape(Int<chunk_size>{}, tri_cols(m_sg_start)),
                      make_stride(Int<chunk_size>{}, _1{})));

      /* o2 is published once per K_HEAD: the per-v_head part of its mask is
       * separable, and is reapplied below. All kv_ratio WGs read one tile. */
      auto O2_ptr = o2 +
                    static_cast<int64_t>(kv_head_id) * total_virtual_seqlen *
                        chunk_size +
                    static_cast<int64_t>(chunk_offset) * chunk_size;
      auto O2_tensor = make_tensor(
          make_gmem_ptr(O2_ptr),
          make_layout(make_shape(Int<chunk_size>{}, tri_cols(m_sg_start)),
                      make_stride(Int<chunk_size>{}, _1{})));

      auto O_ptr = core_attn_out +
                   static_cast<int64_t>(out_chunk_offset) * num_v_heads *
                       head_v_dim +
                   v_head_id * head_v_dim;
      /* O is packed, so a partial chunk's padding rows would land on the next
       * sequence's tokens. The surface ends at this sequence's last token, and
       * the block 2D store drops the rows past it. */
      auto O_tensor = make_tensor(
          make_gmem_ptr(O_ptr),
          make_layout(make_shape(seq_end_offset - out_chunk_offset, head_v_dim),
                      make_stride(num_v_heads * head_v_dim, _1{})));

      Tensor cO = make_identity_tensor(O_tensor.shape());
      Tensor gO = local_tile(cO, wg_tile, make_coord(0, dv, 0), Step<_1, _1, X>{});

      auto copy_O_d = get_line_copy_D(mma, O_tensor);
      auto thr_copy_O_d = copy_O_d.get_slice(local_id);

      auto tSrKS = thr_mma.partition_sg_fragment_C(cLocal);
      auto tSrO = thr_mma.partition_sg_fragment_C(gO);
      /* O = diag(exp(a)) Q.S + O2.U; Q.S exists only under a previous state, so
       * clearing serves both paths. tSrKS is cleared unconditionally too: under
       * the branch the compiler lowers the fill to loads of a zero constant
       * from global memory, on the chain right after [1]. */
      clear(tSrO);
      clear(tSrKS);

      if (has_prev_state) {
        /* K.S^T and Q.S^T share the S operand, the n tile and the k extent, so
         * one k-loop over a single S load serves both. It is the same shared-B
         * call launch 1 makes, with `W` replaced by `K`: the reassociation
         * contracts K against S directly instead of a materialized W. */
        /* Both A operands were issued ahead of [1]. */
        cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
          load_B_raw_slm<T>(B_op, s_tiles + decltype(d_)::value * kSlmBTileBytes,
                            sg_n, lane);
          with_K(d_, [&](auto const& tArK) {
            gemm_staged_raw(local_id, tArK, B_op, tSrKS, mma);
          });
          if constexpr (!StateOnly) {
            with_Q(d_, [&](auto const& tArQ) {
              gemm_staged_raw(local_id, tArQ, B_op, tSrO, mma);
            });
          }
        });
      }

      /* Ainv and O2 depend on nothing below: issue their loads now so they are
       * in flight across the delta work and the barrier the U GEMM trails. */
      auto tArA_Ainv = stage_A_tile(local_id, A_tensor, 0, mma);
      auto tArA_O2 = [&] {
        if constexpr (StateOnly) {
          return 0;
        } else {
          return stage_A_tile(local_id, O2_tensor, 0, mma);
        }
      }();

      /* --- delta = beta . (V - exp(a) . K.S^T), staged to SLM in bf16 --- */
      {
        auto tSrDelta = thr_mma.partition_sg_fragment_C(cLocal);
        reorder(tCrV_st, tSrDelta);
        if constexpr (VConv::kEnabled) {
          vconv.apply(v_lane, v_halo, tSrDelta, m_sg_start, real_rows(chunk_id));
        }
        if (has_prev_state) {
          /* The token index is this tile's M index, which is why the subtraction
           * happens on the MMA fragment: it is the only layout whose element
           * order this kernel can index by hand. */
          CUTE_UNROLL
          for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
            CUTE_UNROLL
            for (int sm = 0; sm < SG_M; ++sm) {
              const int m_idx = m_sg_start + sm;
              tSrDelta(sn * SG_M + sm) -=
                  g_exp_slm_ptr[m_idx] * tSrKS(sn * SG_M + sm);
            }
          }
        }
        /* beta rides the U GEMM's contracted index, which is this same token
         * index, so fold it here and that GEMM needs no k-slice scale at all. */
        /* Kept out of the branch above: an in-loop runtime guard costs more than
         * the second walk. This also drops a bf16 widen/narrow round trip -- the
         * scale now lands on f32 delta, ahead of the one narrow already below. */
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrDelta(sn * SG_M + sm) *= beta_slm_ptr[m_sg_start + sm];
          }
        }
        store_C_frag_slm_B<T>(tSrDelta, delta_tile, sg_m, sg_n, lane);
      }

      /* [3] publishes delta. Its arrive/wait window carries work that needs
       * nothing from it: the K^T tiles for the state update (in flight across
       * the U and O GEMMs) and the relayout of Ainv and O2 into dpas form. */
      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      /* Unused tiles are never issued: the selector clamps to tile 0. */
      auto tArA_KT0 = stage_A_tile(local_id, K_tensor_T, 0, mma);
      auto tArA_KT1 = stage_A_tile(local_id, K_tensor_T, DkTiles > 1 ? 1 : 0, mma);
      auto tArA_KT2 = stage_A_tile(local_id, K_tensor_T, DkTiles > 2 ? 2 : 0, mma);
      auto with_KT = [&](auto d_, auto&& fn) {
        if constexpr (decltype(d_)::value == 0) {
          fn(tArA_KT0);
        } else if constexpr (decltype(d_)::value == 1) {
          fn(tArA_KT1);
        } else {
          fn(tArA_KT2);
        }
      };
      auto tCrAinv = reorder_A_staged(local_id, tArA_Ainv, mma);
      auto tCrO2 = [&] {
        if constexpr (StateOnly) {
          return 0;
        } else {
          return reorder_A_staged(local_id, tArA_O2, mma);
        }
      }();
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* --- U = Ainv . delta, staged to SLM in bf16; diag(beta) is already
       * folded into delta above, which is why this is a plain gemm_TQS. --- */
      {
        auto tSrU = thr_mma.partition_sg_fragment_C(cLocal);
        clear(tSrU);
        load_B_raw_slm<T>(B_op, delta_tile, sg_n, lane);
        cute::gemm(mma, tCrAinv, B_op, tSrU);
        /* In a factored chunk both consumers of U -- the O GEMM and the state
         * GEMM's `dk` loop -- want it scaled by g_multi along this same token
         * index, so fold the diagonal in once here instead of into three in-GEMM
         * k-slice scales. An exact chunk's factor here is r_k alone; the state
         * GEMM's diagonal is applied to its B operand later (scale_B_rows_raw). */
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrU(sn * SG_M + sm) *= g_multi_slm_ptr[m_sg_start + sm];
          }
        }
        // Wait for delta readers only when U overwrites the same tile.
        if constexpr (!kSeparateU) {
          barrier_arrive(
              SPIRVScope::ScopeWorkgroup,
              SPIRVMemorySemantics::SemanticsRelease |
                  SPIRVMemorySemantics::SemanticsWGMemory);
          barrier_wait(
              SPIRVScope::ScopeWorkgroup,
              SPIRVMemorySemantics::SemanticsAcquire |
                  SPIRVMemorySemantics::SemanticsWGMemory);
        }
        store_C_frag_slm_B<T>(tSrU, u_tile, sg_m, sg_n, lane);
      }

      /* [4] publishes U. Nothing below it reads the other gate buffer or the
       * next chunk's tensors, so the next chunk's gate set and L2 prefetch
       * run inside its arrive/wait window, from the g_last, pivot and path
       * staged a chunk earlier.
       * The gate buffer's previous readers (chunk_id - 1) all finished before
       * this chunk's [1]. */
      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      if (chunk_id + 1 < chunk_end) {
        if constexpr (kStageNextGates) {
          g_last_next = next_last;
          exact_next = chunk_is_exact(next_first, next_last);
          pivot_next = chunk_pivot(next_first, next_last);
          if (local_id < chunk_size) {
            const int e = local_id;
            fill_gate_row(gate_buf(chunk_id + 1), e, next_a, g_last_next, pivot_next,
                          exact_next, next_rk, next_rq,
                          e < real_rows(chunk_id + 1) ? next_beta : 0.0f);
          }
          pivot_exp_next = sycl::native::exp(pivot_next);
          last_exp_next = (pivot_next != g_last_next)
              ? sycl::native::exp(g_last_next - pivot_next) : 1.0f;
        } else {
          fill_gates(chunk_offset + chunk_size, real_rows(chunk_id + 1),
                     gate_buf(chunk_id + 1), g_last_ahead, pivot_ahead, exact_ahead);
        }
        if constexpr (PrefetchNext) {
          if constexpr (kSplitPrefetch) {
            if (local_id >= chunk_size) prefetch_chunk(chunk_id + 1);
          } else {
            prefetch_chunk(chunk_id + 1);
          }
        }
        if constexpr (!(kStageNextGates)) {
          g_last_next = g_last_ahead;
          pivot_next = pivot_ahead;
          exact_next = exact_ahead;
        }
      }
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* Factored: O[m] = f[m] * ( exp(P) QS[m] + sum_n O2b[m,n] g_multi[n] U[n] ),
       * f[m] = exp(a[m]-P) taken as 1/g_multi[m] to save an exp. Exact:
       * O[m] = exp(a[m]) QS[m] + sum_n exp(a[m]-a[n]) O2b[m,n] U[n], with the mask
       * on the o2 operand and r_q (folded into f's slot) the only row factor. */
      load_B_raw_slm<T>(B_op, u_tile, sg_n, lane);
      if constexpr (!StateOnly) {
        const float* ga = g_multi_slm_ptr + kGateA * chunk_size;
        if (has_prev_state) {
          if (exact) {
            static_assert(int(SG_M) == 16, "scale_C_rows_exp: 16 rows per sub-group");
            scale_C_rows_exp(tSrO, ga + m_sg_start);
          } else {
            CUTE_UNROLL
            for (int i = 0; i < tSrO.size(); ++i) {
              tSrO(i) *= pivot_value_exp;
            }
          }
        }
        if (exact) mask_A_exact(local_id, tCrO2, ga, mma);
        cute::gemm(mma, tCrO2, B_op, tSrO);
        float f_reg[SG_M];
        CUTE_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          f_reg[sm] = g_multi_slm_ptr[kGateOut * chunk_size + m_sg_start + sm] * out_scale;
        }
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrO(sn * SG_M + sm) *= f_reg[sm];
          }
        }
        {
          auto tCrO = thr_copy_O_d.partition_sg_fragment_S(gO);
          auto tCgO = thr_copy_O_d.partition_D(gO);
          reorder(tSrO, tCrO);
          copy(copy_O_d, tCrO, tCgO);
        }
      }

      // Load chunk c+2's g_last, pivot and path ahead of its gate preparation.
      if constexpr (!(kStageNextGates)) {
        if (chunk_id + 2 < chunk_end) stage_ahead(chunk_id + 2);
      }

      /* --- S^T = exp(g_last) . S^T + K^T . diag(exp(g_last - a)) . U, the plain
       * GEMM with K^T streaming from gmem as A. A factored chunk's U carries the
       * pivot's diagonal g_multi = exp(P - a), so the carried state loads on exp(P)
       * too and one exp(g_last - P) puts the sum back. An exact chunk's U carries
       * r_k only, and P = g_last: its B operand takes the diagonal here, after the
       * O GEMM has used it. --- */
      if (exact) {
        scale_B_rows_raw<T>(B_op, g_multi_slm_ptr + kGateState * chunk_size);
      }
      cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        with_S(d_, [&](auto& tSrS) {

        /* Without a previous state the fragment is all zeros already. */
        if (has_prev_state) {
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrS(i) *= pivot_value_exp;
          }
        }

        with_KT(d_, [&](auto const& tArA_KT) {
          gemm_staged_raw(local_id, tArA_KT, B_op, tSrS, mma);
        });

        if (pivot_shifted) {
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrS(i) *= last_over_pivot_exp;
          }
        }

        /* Every reader of this chunk's shadow passed barriers [3] and [4], so
         * the rewrite is WAR-safe; the next chunk's [1] publishes it. The WG's
         * last chunk has no next one, so nothing would read its shadow. */
        if (chunk_id + 1 < chunk_end) {
          store_C_frag_slm_B<T>(tSrS, s_tiles + d * kSlmBTileBytes, sg_m, sg_n,
                                lane);
        }
        });
      });

      /* The state entering the next segment. */
      if constexpr (StateOnly) {
        if ((chunk_id + 1) % seg_chunks == 0) {
          store_state(cp_slot((chunk_id + 1) / seg_chunks));
        }
      }
    }

    /* The only state store: the carried state after the sequence's last
     * chunk, which only the last segment holds. An empty sequence stores the
     * state it loaded, or zeros. */
    if constexpr (!StateOnly) {
      if (seg == last_seg) {
        store_state(ssm_state_ptr);
      }
    }
    /* Every read of the old conv state (chunk 0's halo) was consumed before
     * that chunk's barrier [3], which every sub-group has passed. */
    if constexpr (VConv::kEnabled) {
      vconv.commit(local_id, local_range, current_batch_id, seq_start_offset, seq_len,
                   v_head_id, dv);
    }
    return;
  }
}

/* chunk_fwd_o_state_pass_kernel: the launch-2 walk without the barrier-window
 * schedule, used for the state-only pass. That schedule shortens the full pass
 * but lengthens the state-only one, so each pass runs the walk it is faster
 * under. Both share the chunk arithmetic and the fp32 slots, so the split stays
 * bit-identical to the unsplit run. */
template <typename T, typename StateT, class TiledMMA, int DkTiles,
          bool StateOnly, bool PrefetchNext>
CUTE_DEVICE void chunk_fwd_o_state_pass_kernel(
    const sycl::local_accessor<float, 1>& slm_f32_const,  // [2 * kGateSetFloats]
    const sycl::local_accessor<T, 1>& slm_io_const,       // [2 * chunk*tile_n]
    T* core_attn_out,  // [total_seqlen, num_v_heads, head_v_dim]
    const T* o2,       // [num_k_heads, total_virtual_seqlen, chunk_size]
    const T* A_inv,    // [num_v_heads, total_virtual_seqlen, chunk_size]
    const T* q,        // [input rows, num_k_heads, head_k_dim] raw, see seq_info
    const T* k,        // [input rows, num_k_heads, head_k_dim]
    const T* v,        // [input rows, num_v_heads, head_v_dim]
    const float* a,    // launch 1's g_cumsum, [num_v_heads, total_virtual_seqlen]
    const GateSource<T> gate,  // beta at padded rows; `a` carries qk_rnorm
    StateT* ssm_state,  // [cache_batch_size, num_v_heads, head_v_dim, head_k_dim]
    const StateT* ssm_state_in,  // same layout; where the initial state is read
    const int ssm_state_stride_0,
    const int* query_start_loc,  // launch 1's seq_info, or nullptr
    const int* cache_indices,
    const bool* has_initial_state,
    const int total_virtual_seqlen,
    const int num_k_heads,
    const int head_k_dim,
    const int num_v_heads,
    const int head_v_dim,
    /* Multiplies every output row; 1 unless GDNArguments::scale applies here. */
    const float out_scale,
    /* 1 is the unsplit walk, and cp_state is then unused. */
    const int num_segments,
    float* cp_state) {  // [batch_size, num_segments, num_v_heads, head_v_dim, head_k_dim]
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id();
  const int seg = StateOnly ? 0 : item.get_group(0) % num_segments;
  int current_batch_id = StateOnly ? item.get_group(0)
                                   : item.get_group(0) / num_segments;
  int v_head_id = item.get_group(1);
  const int dv = item.get_group(2);
  int local_range = item.get_local_range(2);

  float* slm_f32 = static_cast<float*>(
      slm_f32_const.template get_multi_ptr<sycl::access::decorated::no>().get());
  T* slm_io = static_cast<T*>(
      slm_io_const.template get_multi_ptr<sycl::access::decorated::no>().get());

  /* SLM gate vectors fold r_k into the state/U factors and r_q into the output
   * factor; see kGateSetFloats. */
  /* Double-buffered by chunk parity: chunk n's state phase fills n+1's set,
   * and the next [1] barrier publishes it along with the S shadow. */
  auto gate_buf = [&](int cid) { return slm_f32 + (cid & 1) * kGateSetFloats; };

  /* Fills the gate set for the chunk starting at token tok0 into buffer `g`.
   * Rows at or past `rows` are padding, and their beta of 0 zeroes their U. */
  auto fill_gates = [&](int tok0, int rows, float* g) {
    const int gb = tok0 + v_head_id * total_virtual_seqlen;
    const float g_last = a[gb + chunk_size - 1];
    const bool exact = chunk_is_exact(a[gb], g_last);
    const float pivot = chunk_pivot(a[gb], g_last);
    // kernel_launcher repurposes gate.a for launch 1's r_k/r_q workspace.
    const float* rk = gate.a +
        static_cast<int64_t>(v_head_id / (num_v_heads / num_k_heads)) * total_virtual_seqlen + tok0;
    const float* rq = rk + static_cast<int64_t>(num_k_heads) * total_virtual_seqlen;
    CUTE_UNROLL
    for (int e = local_id; e < chunk_size; e += local_range) {
      fill_gate_row(g, e, a[gb + e], g_last, pivot, exact, rk[e], rq[e],
                    gate.beta(tok0 + e, v_head_id));
    }
    // Zero padding beta in a separate pass to keep the main loop free of selects.
    if (rows < chunk_size) {
      CUTE_UNROLL
      for (int e = local_id; e < chunk_size; e += local_range) {
        if (e >= rows) g[kGateBeta * chunk_size + e] = 0.0f;
      }
    }
  };

  TiledMMA mma{};
  auto wg_tile = mma.tile_mnk();

  static constexpr auto tile_m = get<0>(wg_tile);
  static constexpr auto tile_n = get<1>(wg_tile);
  static_assert(
      decltype(tile_m)::value == chunk_size &&
          decltype(tile_n)::value == chunk_size,
      "the SLM handoff tiles are (chunk_size, tile_n); both must be 64 so the "
      "U tile spans a whole chunk of tokens and one dv tile");

  static constexpr auto ATOM_M =
      get<1>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto ATOM_N =
      get<2>(typename TiledMMA::ThrLayoutVMNK{}.shape());
  static constexpr auto SG_M = tile_m / ATOM_M;
  static constexpr auto SG_N = tile_n / ATOM_N;

  auto sg_local_m_coord = cutlass::get_sub_group_id() / ATOM_N;
  int m_sg_start = sg_local_m_coord * SG_M;

  const int kv_ratio = num_v_heads / num_k_heads;
  const int kv_head_id = v_head_id / kv_ratio;

  /* Every SLM handoff is a lane-blocked B tile (see gemm.hpp): delta and U
   * are consumed as the B operand of the U, O and state GEMMs, and the S
   * shadow -- the WG's (dv tile, head_k_dim) slice of the state in bf16, one
   * tile per dk k-tile -- is what the K.S^T / Q.S^T GEMM contracts against.
   * The shadow is rewritten from the fp32 register state at the end of every
   * chunk, so S never round-trips gmem inside the chunk loop. */
  SlmPtr slm_tiles = reinterpret_cast<SlmPtr>(
      slm_io_const.template get_multi_ptr<sycl::access::decorated::yes>()
          .get());
  /* Delta and U share a tile; synchronize readers before overwriting it. */
  SlmPtr delta_tile = slm_tiles;
  SlmPtr u_tile = slm_tiles;
  SlmPtr s_tiles = slm_tiles + kSlmBTileBytes;

  auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sg_n = cutlass::get_sub_group_id() % ATOM_N;
  const int sg_m = sg_local_m_coord;

  auto thr_mma = mma.get_slice(local_id);
  Tensor cLocal = make_identity_tensor(make_shape(tile_m, tile_n));
  /* One packed B tile serves the SLM-side operand of every single-k-tile GEMM:
   * delta for the U GEMM, then U for the O GEMM and both state tiles. */
  PackedBFrag B_op;

  {
    const int batch_id = current_batch_id;
    /* query_start_loc is launch 1's seq_info table; grid dim 0 is batch *
     * segments. */
    const SeqCoord sc = seq_coord(
        query_start_loc, batch_id,
        static_cast<int>(item.get_group_range(0)) / (StateOnly ? 1 : num_segments),
        total_virtual_seqlen);
    const int seq_start_offset = sc.seq_start;
    const int seq_end_offset = sc.seq_end;
    const int seq_len = seq_end_offset - seq_start_offset;
    const int current_chunks = (seq_len + chunk_size - 1) / chunk_size;
    const int pre_chunks = sc.pre_chunks;
    /* Chunk cid's first q/k/v row, and its rows before the inputs end, which
     * bound the 2D loads: a packed final chunk reads zeros past the end, and
     * its other padding rows -- the next sequence's -- only meet beta 0. */
    auto in_row = [&](int cid) {
      return static_cast<int64_t>(sc.in_start + cid * chunk_size);
    };
    auto in_rows = [&](int cid) {
      return sycl::min(chunk_size, sc.in_rows - sc.in_start - cid * chunk_size);
    };

    /* This WG's chunks [chunk_begin, chunk_end). A sequence too short to fill
     * every segment leaves the trailing ones empty, so last_seg, not
     * num_segments - 1, is the one that owns the final state. */
    const int seg_chunks =
        sycl::max((current_chunks + num_segments - 1) / num_segments, 1);
    const int last_seg =
        current_chunks > 0 ? (current_chunks - 1) / seg_chunks : 0;
    if constexpr (StateOnly) {
      if (last_seg == 0) {
        return;
      }
    } else {
      if (seg > last_seg) {
        return;
      }
    }
    const int chunk_begin = seg * seg_chunks;
    /* Real rows of chunk cid: all of them but in the last, partial chunk. */
    auto real_rows = [&](int cid) {
      return sycl::min(chunk_size, seq_len - cid * chunk_size);
    };
    const int chunk_end = StateOnly
                              ? last_seg * seg_chunks
                              : sycl::min(chunk_begin + seg_chunks, current_chunks);
    /* Unsplit, the WG reads and writes ssm_state itself. */
    const bool split = last_seg > 0;
    /* Segment 0 of a split starts from slot 0, which the state-only pass fills
     * only when there is an initial state; every later slot always holds one. */
    const bool initial_state =
        seg > 0 || (has_initial_state == nullptr) || has_initial_state[batch_id];
    auto cp_slot = [&](int s) {
      return cp_state +
             ((static_cast<int64_t>(batch_id) * num_segments + s) * num_v_heads +
              v_head_id) *
                 head_v_dim * head_k_dim;
    };

    const int64_t state_off =
        static_cast<int64_t>(cache_indices[batch_id]) * ssm_state_stride_0 +
        v_head_id * head_v_dim * head_k_dim;
    StateT* ssm_state_ptr = ssm_state + state_off;
    /* Only the initial load uses it, so it is dead inside the chunk loop. */
    const StateT* ssm_state_in_ptr = ssm_state_in + state_off;

    /* S is loop-invariant per (v_head, dv) and touches gmem exactly twice. It
     * is carried transposed: S^T(dk, dv), one fp32 C fragment per dk tile, so
     * the state update S^T += K^T U consumes U as a B operand like the O GEMM
     * does, and its C fragment stores into the S shadow exactly like delta and
     * U do. Lane `lane` of sub-group (sg_m, sg_n) holds S^T rows
     * dk = 64 d + 16 sg_m + (v % 16) at column dv = 32 sg_n + lane + 16 (v / 16)
     * of this WG's dv tile, which is all the gmem load/store below needs. */
    static_assert(DkTiles >= 1 && DkTiles <= kMaxDkTiles);
    constexpr int dk_tiles = DkTiles;
    /* Two named fragments, selected at compile time: a runtime-selected
     * reference (or an aggregate of fragments) takes their addresses and pushes
     * them out to private memory. */
    auto tSrS0 = thr_mma.partition_sg_fragment_C(cLocal);
    auto tSrS1 = thr_mma.partition_sg_fragment_C(cLocal);
    auto tSrS2 = thr_mma.partition_sg_fragment_C(cLocal);
    auto with_S = [&](auto d_, auto&& fn) {
      if constexpr (decltype(d_)::value == 0) {
        fn(tSrS0);
      } else if constexpr (decltype(d_)::value == 1) {
        fn(tSrS1);
      } else {
        fn(tSrS2);
      }
    };
    auto s_gmem_index = [&](int d, int v) {
      const int dk_idx = chunk_size * d + SG_M * sg_m + (v % SG_M);
      const int dv_idx = tile_n * dv + SG_N * sg_n + lane + sub_group_size * (v / SG_M);
      return dv_idx * head_k_dim + dk_idx;
    };
    /* Writes the register state to `dst`, a ssm_state slot or a cp_state slot. */
    auto store_state = [&](auto* dst) {
      using DstT = cute::remove_cvref_t<decltype(*dst)>;
      cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        with_S(d_, [&](auto& tSrS) {
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            dst[s_gmem_index(d, v)] = static_cast<DstT>(tSrS(v));
          }
        });
      });
    };
    /* The full pass of a split never reads ssm_state: see the kernel note. */
    const bool load_from_slot = !StateOnly && split;

    cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
      constexpr int d = decltype(d_)::value;
      with_S(d_, [&](auto& tSrS) {
      if (initial_state) {
        if (load_from_slot) {
          const float* slot = cp_slot(seg);
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            tSrS(v) = slot[s_gmem_index(d, v)];
          }
        } else {
          CUTE_UNROLL
          for (int v = 0; v < tSrS.size(); ++v) {
            tSrS(v) = static_cast<float>(ssm_state_in_ptr[s_gmem_index(d, v)]);
          }
        }
        /* Published by chunk 0's barrier [1]. */
        store_C_frag_slm_B<T>(tSrS, s_tiles + d * kSlmBTileBytes, sg_m, sg_n,
                              lane);
      } else {
        clear(tSrS);
      }
      });
    });
    if constexpr (StateOnly) {
      if (initial_state) {
        store_state(cp_slot(0));
      }
    }

    /* Next-chunk operand prefetch into L1: each chunk's Q/K/V/Ainv/O2 tiles
     * are first touched several dependent steps into the chunk, so they are
     * prefetched one chunk ahead, under the state update. A WG's first chunk
     * is never prefetched: it is needed at once, so its prefetch only added
     * sends. */
    constexpr int kPfSGs = decltype(size(mma))::value / sub_group_size;
    auto prefetch_chunk = [&](int cid) {
      const int64_t off = static_cast<int64_t>(pre_chunks + cid) * chunk_size;
      const int64_t in_off = in_row(cid);
      const int rows = in_rows(cid);
      using PfTile = Shape<Int<chunk_size>, Int<chunk_size>>;
      auto pf_tile = [&](auto const& G, int col) {
        auto pf = make_block_2d_prefetch<kPfSGs>(PfTile{}, G);
        Tensor gT = local_tile(make_identity_tensor(G.shape()), PfTile{},
                               make_coord(0, col));
        prefetch(pf, pf.get_slice(local_id).partition_S(gT));
      };
      auto qk_layout = make_layout(make_shape(rows, head_k_dim),
                                   make_stride(head_k_dim * num_k_heads, _1{}));
      auto tri_left_layout = make_layout(make_shape(chunk_size, zero_quad_col),
                                         make_stride(chunk_size, _1{}));
      auto tri_quad_layout = make_layout(make_shape(zero_quad_col, zero_quad_col),
                                         make_stride(chunk_size, _1{}));
      auto Qn = make_tensor(
          make_gmem_ptr(q + in_off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
          qk_layout);
      auto Kn = make_tensor(
          make_gmem_ptr(k + in_off * num_k_heads * head_k_dim + kv_head_id * head_k_dim),
          qk_layout);
      for (int kt = 0; kt < dk_tiles; ++kt) {
        if constexpr (!StateOnly) {
          pf_tile(Qn, kt);
        }
        pf_tile(Kn, kt);
      }
      pf_tile(make_tensor(make_gmem_ptr(v + in_off * num_v_heads * head_v_dim +
                                        v_head_id * head_v_dim),
                          make_layout(make_shape(rows, head_v_dim),
                                      make_stride(head_v_dim * num_v_heads, _1{}))),
              dv);
      // Prefetch the left half and lower-right quadrant; omit the zero quadrant.
      auto pf_tri = [&](const T* base) {
        pf_tile(make_tensor(make_gmem_ptr(base), tri_left_layout), 0);
        pf_tile(make_tensor(make_gmem_ptr(base + zero_quad_col * chunk_size + zero_quad_col),
                            tri_quad_layout),
                0);
      };
      pf_tri(A_inv + static_cast<int64_t>(v_head_id) * total_virtual_seqlen * chunk_size +
             off * chunk_size);
      if constexpr (!StateOnly) {
        pf_tri(o2 + static_cast<int64_t>(kv_head_id) * total_virtual_seqlen * chunk_size +
               off * chunk_size);
      }
    };

    /* The first chunk's gates; its [1] barrier publishes them. */
    if (chunk_begin < chunk_end) {
      fill_gates((pre_chunks + chunk_begin) * chunk_size, real_rows(chunk_begin),
                 gate_buf(chunk_begin));
    }

    for (int chunk_id = chunk_begin; chunk_id < chunk_end; ++chunk_id) {
      const bool has_prev_state = (chunk_id != chunk_begin) || initial_state;
      float* g_multi_slm_ptr = gate_buf(chunk_id);
      float* g_exp_slm_ptr = g_multi_slm_ptr + kGateKS * chunk_size;
      float* beta_slm_ptr = g_multi_slm_ptr + kGateBeta * chunk_size;
      const int out_chunk_offset = seq_start_offset + chunk_id * chunk_size;
      const int chunk_offset = (pre_chunks + chunk_id) * chunk_size;
      const int gate_base = chunk_offset + v_head_id * total_virtual_seqlen;

      const float g_last_value = a[gate_base + chunk_size - 1];
      /* WG-uniform: the whole chunk takes one path. See kFactoredDecayMax. */
      const bool exact = chunk_is_exact(a[gate_base], g_last_value);
      /* The pivot and its two scalars, as in chunk_fwd_o_kernel. */
      const float pivot_value = chunk_pivot(a[gate_base], g_last_value);
      const float pivot_value_exp = sycl::native::exp(pivot_value);
      const bool pivot_shifted = (pivot_value != g_last_value);
      const float last_over_pivot_exp =
          pivot_shifted ? sycl::native::exp(g_last_value - pivot_value) : 1.0f;

      /* [1] Publishes the previous chunk's S shadow store and this chunk's gate
       * set, and WAR-fences the previous chunk's readers of every SLM buffer
       * below. */
      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* --- tensors for this chunk --- */
      const int64_t in_off = in_row(chunk_id);
      const int in_chunk_rows = in_rows(chunk_id);
      auto q_ptr = q + in_off * num_k_heads * head_k_dim +
                   kv_head_id * head_k_dim;
      auto Q_tensor = make_tensor(
          make_gmem_ptr(q_ptr),
          make_layout(make_shape(in_chunk_rows, head_k_dim),
                      make_stride(head_k_dim * num_k_heads, _1{})));

      auto k_ptr = k + in_off * num_k_heads * head_k_dim +
                   kv_head_id * head_k_dim;
      auto K_tensor = make_tensor(
          make_gmem_ptr(k_ptr),
          make_layout(make_shape(in_chunk_rows, head_k_dim),
                      make_stride(head_k_dim * num_k_heads, _1{})));
      auto K_tensor_T = make_tensor(
          make_gmem_ptr(k_ptr),
          make_layout(make_shape(head_k_dim, in_chunk_rows),
                      make_stride(_1{}, head_k_dim * num_k_heads)));

      auto v_ptr = v + in_off * num_v_heads * head_v_dim +
                   v_head_id * head_v_dim;
      auto V_tensor = make_tensor(
          make_gmem_ptr(v_ptr),
          make_layout(make_shape(in_chunk_rows, head_v_dim),
                      make_stride(head_v_dim * num_v_heads, _1{})));

      auto A_ptr = A_inv +
                   static_cast<int64_t>(v_head_id) * total_virtual_seqlen *
                       chunk_size +
                   static_cast<int64_t>(chunk_offset) * chunk_size;
      // Clip loads from the zero upper-right quadrant.
      auto A_tensor = make_tensor(
          make_gmem_ptr(A_ptr),
          make_layout(make_shape(Int<chunk_size>{}, tri_cols(m_sg_start)),
                      make_stride(Int<chunk_size>{}, _1{})));

      /* o2 is published once per K_HEAD: the per-v_head part of its mask is
       * separable, and is reapplied below. All kv_ratio WGs read one tile. */
      auto O2_ptr = o2 +
                    static_cast<int64_t>(kv_head_id) * total_virtual_seqlen *
                        chunk_size +
                    static_cast<int64_t>(chunk_offset) * chunk_size;
      auto O2_tensor = make_tensor(
          make_gmem_ptr(O2_ptr),
          make_layout(make_shape(Int<chunk_size>{}, tri_cols(m_sg_start)),
                      make_stride(Int<chunk_size>{}, _1{})));

      auto O_ptr = core_attn_out +
                   static_cast<int64_t>(out_chunk_offset) * num_v_heads *
                       head_v_dim +
                   v_head_id * head_v_dim;
      /* O is packed, so a partial chunk's padding rows would land on the next
       * sequence's tokens. The surface ends at this sequence's last token, and
       * the block 2D store drops the rows past it. */
      auto O_tensor = make_tensor(
          make_gmem_ptr(O_ptr),
          make_layout(make_shape(seq_end_offset - out_chunk_offset, head_v_dim),
                      make_stride(num_v_heads * head_v_dim, _1{})));

      Tensor cV = make_identity_tensor(V_tensor.shape());
      Tensor gV = local_tile(cV, wg_tile, make_coord(0, dv, 0), Step<_1, _1, X>{});
      Tensor cO = make_identity_tensor(O_tensor.shape());
      Tensor gO = local_tile(cO, wg_tile, make_coord(0, dv, 0), Step<_1, _1, X>{});

      auto copy_V_c = get_block_2d_copy_C<void>(mma, V_tensor);
      auto thr_copy_V_c = copy_V_c.get_slice(local_id);
      auto copy_O_d = get_line_copy_D(mma, O_tensor);
      auto thr_copy_O_d = copy_O_d.get_slice(local_id);

      auto tSrKS = thr_mma.partition_sg_fragment_C(cLocal);
      auto tSrO = thr_mma.partition_sg_fragment_C(gO);
      /* O = diag(exp(a)) Q.S + O2.U; Q.S exists only under a previous state, so
       * clearing serves both paths. */
      clear(tSrO);

      if (has_prev_state) {
        clear(tSrKS);
        /* K.S^T and Q.S^T share the S operand, the n tile and the k extent, so
         * one k-loop over a single S load serves both. It is the same shared-B
         * call launch 1 makes, with `W` replaced by `K`: the reassociation
         * contracts K against S directly instead of a materialized W. */
        if constexpr (StateOnly) {
          gemm_TTS_raw<T>(local_id, sg_n, lane, K_tensor, s_tiles, dk_tiles,
                          tSrKS, 0, mma);
        } else {
          gemm_TTS_shareB_raw<T>(
              local_id, sg_n, lane, K_tensor, Q_tensor, s_tiles,
              dk_tiles, tSrKS, tSrO, 0, mma);
        }
      }

      /* Ainv and O2 depend on nothing below: issue their loads now so they are
       * in flight across the delta work and the barrier the U GEMM trails. */
      auto tArA_Ainv = stage_A_tile(local_id, A_tensor, 0, mma);
      auto tArA_O2 = [&] {
        if constexpr (StateOnly) {
          return 0;
        } else {
          return stage_A_tile(local_id, O2_tensor, 0, mma);
        }
      }();

      /* --- delta = beta . (V - exp(a) . K.S^T), staged to SLM in bf16 --- */
      {
        auto tSrDelta = thr_mma.partition_sg_fragment_C(cLocal);
        {
          auto tCrV = thr_copy_V_c.partition_sg_fragment_D(gV);
          auto tCgV = thr_copy_V_c.partition_S(gV);
          copy(copy_V_c, tCgV, tCrV);
          reorder(tCrV, tSrDelta);
        }
        if (has_prev_state) {
          /* The token index is this tile's M index, which is why the subtraction
           * happens on the MMA fragment: it is the only layout whose element
           * order this kernel can index by hand. */
          CUTE_UNROLL
          for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
            CUTE_UNROLL
            for (int sm = 0; sm < SG_M; ++sm) {
              const int m_idx = m_sg_start + sm;
              tSrDelta(sn * SG_M + sm) -=
                  g_exp_slm_ptr[m_idx] * tSrKS(sn * SG_M + sm);
            }
          }
        }
        /* beta rides the U GEMM's contracted index, which is this same token
         * index, so fold it here and that GEMM needs no k-slice scale at all. */
        /* Kept out of the branch above: an in-loop runtime guard costs more than
         * the second walk. This also drops a bf16 widen/narrow round trip -- the
         * scale now lands on f32 delta, ahead of the one narrow already below. */
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrDelta(sn * SG_M + sm) *= beta_slm_ptr[m_sg_start + sm];
          }
        }
        store_C_frag_slm_B<T>(tSrDelta, delta_tile, sg_m, sg_n, lane);
      }

      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* --- U = Ainv . delta, staged to SLM in bf16; diag(beta) is already
       * folded into delta above, which is why this is a plain gemm_TQS. --- */
      {
        auto tSrU = thr_mma.partition_sg_fragment_C(cLocal);
        clear(tSrU);
        load_B_raw_slm<T>(B_op, delta_tile, sg_n, lane);
        gemm_staged_raw(local_id, tArA_Ainv, B_op, tSrU, mma);
        /* In a factored chunk both consumers of U -- the O GEMM and the state
         * GEMM's `dk` loop -- want it scaled by g_multi along this same token
         * index, so fold the diagonal in once here instead of into three in-GEMM
         * k-slice scales. An exact chunk's factor here is r_k alone; the state
         * GEMM's diagonal is applied to its B operand later (scale_B_rows_raw). */
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrU(sn * SG_M + sm) *= g_multi_slm_ptr[m_sg_start + sm];
          }
        }
        /* U lands on delta: WAR-fences every lane's delta load above. */
        barrier_arrive(
            SPIRVScope::ScopeWorkgroup,
            SPIRVMemorySemantics::SemanticsRelease |
                SPIRVMemorySemantics::SemanticsWGMemory);
        barrier_wait(
            SPIRVScope::ScopeWorkgroup,
            SPIRVMemorySemantics::SemanticsAcquire |
                SPIRVMemorySemantics::SemanticsWGMemory);
        store_C_frag_slm_B<T>(tSrU, u_tile, sg_m, sg_n, lane);
      }

      /* K^T tiles for the state update, in flight across barrier [4] and the O
       * GEMM. Unused tiles are never issued: the selector clamps to tile 0. */
      auto tArA_KT0 = stage_A_tile(local_id, K_tensor_T, 0, mma);
      auto tArA_KT1 = stage_A_tile(local_id, K_tensor_T, DkTiles > 1 ? 1 : 0, mma);
      auto tArA_KT2 = stage_A_tile(local_id, K_tensor_T, DkTiles > 2 ? 2 : 0, mma);
      auto with_KT = [&](auto d_, auto&& fn) {
        if constexpr (decltype(d_)::value == 0) {
          fn(tArA_KT0);
        } else if constexpr (decltype(d_)::value == 1) {
          fn(tArA_KT1);
        } else {
          fn(tArA_KT2);
        }
      };

      barrier_arrive(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsRelease |
              SPIRVMemorySemantics::SemanticsWGMemory);
      barrier_wait(
          SPIRVScope::ScopeWorkgroup,
          SPIRVMemorySemantics::SemanticsAcquire |
              SPIRVMemorySemantics::SemanticsWGMemory);

      /* O as in chunk_fwd_o_kernel: factored or exact, see there. */
      load_B_raw_slm<T>(B_op, u_tile, sg_n, lane);
      if constexpr (!StateOnly) {
        const float* ga = g_multi_slm_ptr + kGateA * chunk_size;
        if (has_prev_state) {
          if (exact) {
            static_assert(int(SG_M) == 16, "scale_C_rows_exp: 16 rows per sub-group");
            scale_C_rows_exp(tSrO, ga + m_sg_start);
          } else {
            CUTE_UNROLL
            for (int i = 0; i < tSrO.size(); ++i) {
              tSrO(i) *= pivot_value_exp;
            }
          }
        }
        auto tCrO2 = reorder_A_staged(local_id, tArA_O2, mma);
        if (exact) mask_A_exact(local_id, tCrO2, ga, mma);
        cute::gemm(mma, tCrO2, B_op, tSrO);
        float f_reg[SG_M];
        CUTE_UNROLL
        for (int sm = 0; sm < SG_M; ++sm) {
          f_reg[sm] = g_multi_slm_ptr[kGateOut * chunk_size + m_sg_start + sm] * out_scale;
        }
        CUTE_UNROLL
        for (int sn = 0; sn < SG_N / sub_group_size; ++sn) {
          CUTE_UNROLL
          for (int sm = 0; sm < SG_M; ++sm) {
            tSrO(sn * SG_M + sm) *= f_reg[sm];
          }
        }
        {
          auto tCrO = thr_copy_O_d.partition_sg_fragment_S(gO);
          auto tCgO = thr_copy_O_d.partition_D(gO);
          reorder(tSrO, tCrO);
          copy(copy_O_d, tCrO, tCgO);
        }
      }

      /* Next chunk's gates into the other buffer: its readers are all past
       * barriers [3] and [4] of this chunk, and its writers are done. */
      if (chunk_id + 1 < chunk_end) {
        fill_gates(chunk_offset + chunk_size, real_rows(chunk_id + 1),
                   gate_buf(chunk_id + 1));
        if constexpr (PrefetchNext) {
          prefetch_chunk(chunk_id + 1);
        }
      }

      /* --- S^T = exp(g_last) . S^T + K^T . diag(exp(g_last - a)) . U, the plain
       * GEMM with K^T streaming from gmem as A. A factored chunk's U carries the
       * pivot's diagonal g_multi = exp(P - a), so the carried state loads on exp(P)
       * too and one exp(g_last - P) puts the sum back. An exact chunk's U carries
       * r_k only, and P = g_last: its B operand takes the diagonal here, after the
       * O GEMM has used it. --- */
      if (exact) {
        scale_B_rows_raw<T>(B_op, g_multi_slm_ptr + kGateState * chunk_size);
      }
      cute::for_each(cute::make_int_sequence<DkTiles>{}, [&](auto d_) {
        constexpr int d = decltype(d_)::value;
        with_S(d_, [&](auto& tSrS) {

        /* Without a previous state the fragment is all zeros already. */
        if (has_prev_state) {
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrS(i) *= pivot_value_exp;
          }
        }

        with_KT(d_, [&](auto const& tArA_KT) {
          gemm_staged_raw(local_id, tArA_KT, B_op, tSrS, mma);
        });

        if (pivot_shifted) {
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrS(i) *= last_over_pivot_exp;
          }
        }

        /* Every reader of this chunk's shadow passed barriers [3] and [4], so
         * the rewrite is WAR-safe; the next chunk's [1] publishes it. The WG's
         * last chunk has no next one, so nothing would read its shadow. */
        if (chunk_id + 1 < chunk_end) {
          store_C_frag_slm_B<T>(tSrS, s_tiles + d * kSlmBTileBytes, sg_m, sg_n,
                                lane);
        }
        });
      });

      /* The state entering the next segment. */
      if constexpr (StateOnly) {
        if ((chunk_id + 1) % seg_chunks == 0) {
          store_state(cp_slot((chunk_id + 1) / seg_chunks));
        }
      }
    }

    /* The only state store: the carried state after the sequence's last
     * chunk, which only the last segment holds. An empty sequence stores the
     * state it loaded, or zeros. */
    if constexpr (!StateOnly) {
      if (seg == last_seg) {
        store_state(ssm_state_ptr);
      }
    }
    return;
  }
}

template <typename T, typename StateTag, class ConvPrologue = NoConvPrologue>
class ChunkComputeAO2InvKernel;

template <typename T, typename StateT, int DkTiles, bool StateOnly,
          bool PrefetchNext, class VConv = NoConvVSource>
class ChunkFwdOKernel;

/* Launch 1's A / o2 MMA, and the cooperative groups one of its work-groups
 * hosts. */
template <typename T>
using ComputeAO2TiledMMA = typename TiledMMAHelper<
    MMA_Atom<XE_DPAS_TT<8, float, cutlass::platform::remove_cv_t<T>>>,
    Layout<chunk_gemm_policy_compute_A_O2::WGTile>,
    chunk_gemm_policy_compute_A_O2::SGLayout>::TiledMMA;

template <typename T>
constexpr int compute_A_o2_groups_per_wg() {
  return (MaxThreadsPerXeCore / kWgsPerXeCore) / int(size(ComputeAO2TiledMMA<T>{}));
}

/* Launch 1 v_head splits: the largest divisor of kv_ratio that keeps the
 * (chunk, k_head, split) items within one resident round of groups. A short
 * prefill has fewer (chunk, k_head) items than groups, and each walks its
 * kv_ratio v_heads in series; the splits spread them over idle groups.
 * Past one round, a kv_ratio of 8 or more still gets 2 for up to
 * kLaunch1HalfSplitRounds rounds of items: halving an item's v_head chain
 * saves more than the second copy of the shared K.K^T / Q.K^T costs (CRI,
 * Hv128 Hk16: +1.2% to +6.1% end to end at 1-8 rounds, -0.5% at 16, -2% at
 * 64). A full grid gets 1, the unsplit kernel. */
inline constexpr int kLaunch1HalfSplitRounds = 8;

inline int launch1_vhead_splits(const int chunk_items, const int kv_ratio, const int groups) {
  int splits = 1;
  for (int d = 2; d <= kv_ratio; ++d) {
    if (kv_ratio % d == 0 && chunk_items * d <= groups) splits = d;
  }
  if (splits == 1 && kv_ratio >= 8 && kv_ratio % 2 == 0 &&
      chunk_items <= kLaunch1HalfSplitRounds * groups) {
    splits = 2;
  }
  return splits;
}

/* Launch 1: the A / o2 build with the inverse fused in, kWgsPerXeCore WGs per
 * XeCore, each hosting groups_per_wg cooperative groups. */
template <typename T, typename StateT, typename Props, class ConvPrologue = NoConvPrologue>
void launch_stage_compute_A_o2(
    sycl::queue& queue, Props const& props, int xe_core_count,
    T* A, T* o2, const T* q, const T* k,
    const GateSource<T> gate, float* g_cumsum,
    const SeqStarts query_start_loc, int* seq_info, float* qk_rnorm, float* beta_out,
    const int total_virtual_seqlen,
    const int batch_size, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const bool qk_prenormalized, const float q_scale,
    const bool has_tail, const bool packed_inputs, const int vhead_splits,
    const ConvPrologue conv = {}) {
  using Element_non_CV = cutlass::platform::remove_cv_t<T>;
  auto op = XE_DPAS_TT<8, float, Element_non_CV>{};
  using MMAComputeA_o2 = ComputeAO2TiledMMA<T>;
  using MMAInv = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>, Layout<chunk_gemm_policy_inverse::WGTile>,
      chunk_gemm_policy_inverse::SGLayout>::TiledMMA;
  auto mmaComputeA_o2 = MMAComputeA_o2{};

  int lanes_per_wg = MaxThreadsPerXeCore / kWgsPerXeCore;
  int groups_per_wg = compute_A_o2_groups_per_wg<T>();
  sycl::range<3> local_range(1, 1, lanes_per_wg);
  sycl::range<3> global_range(1, xe_core_count * kWgsPerXeCore, 1);

  int kv_ratio = num_v_heads / num_k_heads;
  /* A conv prologue stores the k_head's q/k once per item, so every split
   * would redo the conv and rewrite the rows the GEMM reads: it runs unsplit. */
  const int vh_splits =
      ConvPrologue::kEnabled ? 1
      : vhead_splits > 0
          ? vhead_splits
          : launch1_vhead_splits(total_virtual_seqlen / chunk_size * num_k_heads, kv_ratio,
                                 xe_core_count * kWgsPerXeCore * groups_per_wg);
  /* A beta slot per (group, v_head), plus r_k and r_q. */
  int slm_size = groups_per_wg * (kv_ratio + 2) * chunk_size;
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> local_mem(sycl::range<1>(slm_size), cgh);
    cgh.parallel_for<ChunkComputeAO2InvKernel<T, StateT, ConvPrologue>>(
        sycl::nd_range<3>{global_range * local_range, local_range}, props,
        [=](auto) {
          chunk_compute_A_o2_kernel<T, MMAComputeA_o2, MMAInv, ConvPrologue>(
              local_mem, A, o2, q, k, gate, g_cumsum, query_start_loc,
              seq_info, qk_rnorm, beta_out, total_virtual_seqlen, batch_size, num_k_heads,
              head_k_dim, num_v_heads, qk_prenormalized, q_scale, has_tail,
              packed_inputs, vh_splits, conv);
        });
  });
}

/* Launch 2 work-groups resident per XeCore: 512-GRF threads, 4 per XVE, fill
 * 32 of them, which is four 8-sub-group FwdO WGs. */
static constexpr int kFwdOWgsPerXeCore = 4;

template <typename T, typename StateT, bool StateOnly, typename Props,
          class VConv = NoConvVSource>
void launch_stage_fwd_o(
    sycl::queue& queue, Props const& props, int xe_core_count,
    T* core_attn_out, const T* o2, const T* A_inv, const T* q, const T* k,
    const T* v, const float* g_cumsum, const GateSource<T> gate,
    StateT* ssm_state, const StateT* ssm_state_in, const int ssm_state_stride_0,
    const int* query_start_loc, const int* cache_indices,
    const bool* has_initial_state, const int batch_size,
    const int total_virtual_seqlen, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const int head_v_dim, const float out_scale,
    const int num_segments, float* cp_state, const VConv vconv = {}) {
  using Element_non_CV = cutlass::platform::remove_cv_t<T>;
  auto op = XE_DPAS_TT<8, float, Element_non_CV>{};
  using MMAFwdO = typename TiledMMAHelper<
      MMA_Atom<decltype(op)>, Layout<chunk_gemm_policy_fwd_o::WGTile>,
      chunk_gemm_policy_fwd_o::SGLayout>::TiledMMA;
  auto mmaFwdO = MMAFwdO{};

  sycl::range<3> local_range(1, 1, size(mmaFwdO));
  int dv_tiles = head_v_dim / chunk_size;
  /* The state-only pass has one WG per sequence slice, the full pass one per
   * segment of it; see chunk_fwd_o_kernel. */
  sycl::range<3> global_range(
      StateOnly ? batch_size : batch_size * num_segments, num_v_heads, dv_tiles);

  /* Range-checked by chunk_gated_delta_rule_launch, which returns
   * kErrorInvalidProblem outside [1, kMaxDkTiles]. */
  const int dk_tiles = head_k_dim / chunk_size;
  /* Two gate sets (kGateSetFloats each), the bf16 (chunk_size, tile_n)
   * handoff tile that delta and then U pass through in place of the `u` and `w`
   * gmem workspaces (a second one for U under kFwdOSeparateU), and the bf16
   * shadow of the WG's (tile_n, head_k_dim) state slice. */
  int slm_f32_size = 2 * kGateSetFloats;
  int slm_io_size = chunk_size * chunk_size + chunk_size * head_k_dim;
  /* Prefetch the next chunk when the grid fits in one resident wave.
   * Larger grids hide latency with other workgroups and avoid extra sends. */
  const int wgs = static_cast<int>(global_range[0] * global_range[1] * global_range[2]);
  const bool prefetch_next = wgs <= xe_core_count * kFwdOWgsPerXeCore;
  auto submit = [&](auto dk_tiles_c, auto prefetch_next_c) {
    /* Types, not constexpr locals: an external host compiler (g++ under
     * -fsycl-host-compiler, as in the source library) captures a constexpr local used in
     * the kernel lambda while the device compiler does not, and the lambda-size
     * static_assert in sycl::handler fires. */
    using Dk = decltype(dk_tiles_c);
    using Pf = decltype(prefetch_next_c);
    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<float, 1> slm_f32(sycl::range<1>(slm_f32_size), cgh);
      constexpr bool separate_u = kFwdOSeparateU<StateOnly, Pf::value, Dk::value>;
      sycl::local_accessor<Element_non_CV, 1> slm_io(
          sycl::range<1>(slm_io_size + (separate_u ? chunk_size * chunk_size : 0)), cgh);
      /* head_k_dim as the compile-time Dk::value * chunk_size: one kernel
       * argument fewer, which keeps the 3-dk-tile walk within 512 GRF. */
      cgh.parallel_for<ChunkFwdOKernel<T, StateT, Dk::value, StateOnly, Pf::value, VConv>>(
          sycl::nd_range<3>{global_range * local_range, local_range}, props,
          [=](auto) {
            if constexpr (StateOnly) {
              chunk_fwd_o_state_pass_kernel<Element_non_CV, StateT, MMAFwdO,
                                            Dk::value, true, Pf::value>(
                  slm_f32, slm_io, core_attn_out, o2, A_inv, q, k, v, g_cumsum,
                  gate, ssm_state, ssm_state_in, ssm_state_stride_0, query_start_loc,
                  cache_indices, has_initial_state,
                  total_virtual_seqlen, num_k_heads, Dk::value * chunk_size,
                  num_v_heads, head_v_dim, out_scale, num_segments, cp_state);
            } else {
              chunk_fwd_o_kernel<Element_non_CV, StateT, MMAFwdO, Dk::value,
                                 false, Pf::value, VConv>(
                  slm_f32, slm_io, core_attn_out, o2, A_inv, q, k, v, g_cumsum,
                  gate, ssm_state, ssm_state_in, ssm_state_stride_0, query_start_loc,
                  cache_indices, has_initial_state,
                  total_virtual_seqlen, num_k_heads, Dk::value * chunk_size,
                  num_v_heads, head_v_dim, out_scale, num_segments, cp_state, vconv);
            }
          });
    });
  };
  auto submit_dk = [&](auto prefetch_next_c) {
    /* The conv V source never runs at 3 dk tiles (the host falls back to the
     * separate conv there, where it would spill), so it is not instantiated. */
    if constexpr (VConv::kEnabled) {
      return (dk_tiles == 1) ? submit(cute::Int<1>{}, prefetch_next_c)
                             : submit(cute::Int<2>{}, prefetch_next_c);
    } else {
      return (dk_tiles == 1)   ? submit(cute::Int<1>{}, prefetch_next_c)
             : (dk_tiles == 2) ? submit(cute::Int<2>{}, prefetch_next_c)
                               : submit(cute::Int<3>{}, prefetch_next_c);
    }
  };
  if (prefetch_next) {
    submit_dk(std::true_type{});
  } else {
    submit_dk(std::false_type{});
  }
}

/* Shortest segment, in chunks, the auto rule will cut: the state-only pass
 * costs a prefix of serial steps, which only a long segment amortizes. */
static constexpr int kCpMinSegmentChunks = 128;

// Context-parallel splitting is restricted to Xe3.5 for correctness.
#if defined(XPU_ENABLED_XE3P)
static constexpr bool kCpSplitSupported = true;
#else
static constexpr bool kCpSplitSupported = false;
#endif

/* Segments per sequence: 1 disables splitting, N >= 2 forces N, and 0 selects
 * two segments for long sequences with a grid at most one-quarter of a wave.
 * Unsupported targets, missing workspace and empty problems use one segment.
 * The heuristic uses average length because query_start_loc is device-only. */
inline int fwd_o_segments(int cp_segments, bool have_workspace,
                          int xe_core_count, int batch_size,
                          int total_virtual_seqlen, int num_v_heads,
                          int head_v_dim) {
  if (!kCpSplitSupported || !have_workspace || cp_segments == 1 || batch_size <= 0) {
    return 1;
  }
  if (cp_segments >= 2) {
    return cp_segments;
  }
  const int wgs = batch_size * num_v_heads * (head_v_dim / chunk_size);
  const int resident = xe_core_count * kFwdOWgsPerXeCore;
  const int avg_chunks = total_virtual_seqlen / (batch_size * chunk_size);
  return (4 * wgs <= resident && avg_chunks >= 2 * kCpMinSegmentChunks) ? 2 : 1;
}

/* The XeCore count of `device`, by the formula of
 * KernelHardwareInfo::query_device_multiprocessor_count. That helper takes a
 * compat device index, which need not be the queue's device -- a framework's
 * device order can differ -- and would size launch 1's persistent grid for
 * another part. The two queries cost host time on every call, so the last
 * device's count is kept. */
inline int xe_core_count_of(const sycl::device& device) {
  /* optional: a default-constructed sycl::device runs the default selector. */
  static thread_local std::optional<sycl::device> cached_device;
  static thread_local int cached_count = 0;
  if (!cached_device || *cached_device != device) {
    cached_count = static_cast<int>(
        device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
    cached_device = device;
  }
  return cached_count;
}

/* Submit preparation/inverse, then recurrence. Launch 1 publishes A/o2,
 * cumsum, sequence coordinates, row factors and optional activated beta.
 * Both launches read raw q/k; W/U stay in SLM. Launch 2 reads ssm_state_in
 * and writes ssm_state; these pools may alias. */
template <typename T, typename StateT, class ConvPrologue = NoConvPrologue,
          class VConv = NoConvVSource>
void kernel_launcher(
    sycl::queue& queue, T* core_attn_out, const T* q, const T* k,
    const T* v, T* A, T* o2, const GateSource<T> gate, float* g_cumsum,
    StateT* ssm_state, const StateT* ssm_state_in, const int ssm_state_stride_0,
    const SeqStarts query_start_loc, int* seq_info, float* qk_rnorm, float* beta_ws,
    const int* cache_indices,
    const bool* has_initial_state, const int batch_size,
    const int total_virtual_seqlen, const int num_k_heads, const int head_k_dim,
    const int num_v_heads, const int head_v_dim,
    const bool qk_prenormalized, const float q_scale, const float out_scale,
    const int cp_segments, float* cp_state, const bool has_tail,
    const bool packed_inputs, const int vhead_splits, const ConvPrologue conv = {},
    const VConv vconv = {}) {
  const int xe_core_count = xe_core_count_of(queue.get_device());

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties kernel_props{
      syclex::sub_group_size<cute::detail::subgroup_size>,
#if defined(XPU_ENABLED_XE3P)
      intelex::maximum_registers<512>
#else
      intelex::grf_size<256>
#endif
  };

  launch_stage_compute_A_o2<T, StateT>(
      queue, kernel_props, xe_core_count, A, o2, q, k, gate, g_cumsum,
      query_start_loc, seq_info, qk_rnorm, beta_ws, total_virtual_seqlen, batch_size,
      num_k_heads, head_k_dim, num_v_heads, qk_prenormalized, q_scale, has_tail,
      packed_inputs, vhead_splits, conv);

  // Reuse head-major activated beta with zero padding when available.
  GateSource<T> gate_fwd_o = gate;
  // Cumsum has its own pointer; reuse the unused raw-a field for row factors.
  gate_fwd_o.a = qk_rnorm;
  if (beta_ws != nullptr) {
    gate_fwd_o.b = beta_ws;
    gate_fwd_o.tok_stride = 1;
    gate_fwd_o.head_stride = total_virtual_seqlen;
    gate_fwd_o.precomputed = true;
  }

  /* The conv V source runs in the unsplit walk only (see ConvVSource), so a
   * forced cp_segments is ignored, not rejected, while v is convolved here. */
  const int num_segments = VConv::kEnabled ? 1 : fwd_o_segments(
      cp_segments, cp_state != nullptr, xe_core_count, batch_size,
      total_virtual_seqlen, num_v_heads, head_v_dim);
  if (num_segments > 1) {
    launch_stage_fwd_o<T, StateT, true>(
        queue, kernel_props, xe_core_count, core_attn_out, o2, A, q, k, v, g_cumsum, gate_fwd_o,
        ssm_state, ssm_state_in, ssm_state_stride_0, seq_info, cache_indices,
        has_initial_state, batch_size, total_virtual_seqlen, num_k_heads,
        head_k_dim, num_v_heads, head_v_dim, out_scale, num_segments, cp_state);
  }
  launch_stage_fwd_o<T, StateT, false, decltype(kernel_props), VConv>(
      queue, kernel_props, xe_core_count, core_attn_out, o2, A, q, k, v, g_cumsum, gate_fwd_o,
      ssm_state, ssm_state_in, ssm_state_stride_0, seq_info, cache_indices,
      has_initial_state, batch_size, total_virtual_seqlen, num_k_heads,
      head_k_dim, num_v_heads, head_v_dim, out_scale, num_segments, cp_state, vconv);
}

}  // namespace gdn::detail

/*! \file
 *  \brief Validates GDNArguments, casts its void* pointers to T, and submits the
 *  two chunkwise kernels. Host-only consumers should include the public header. */

namespace gdn {

namespace detail {
/* chunk_gated_delta_rule_launch with a launch-1 prologue; see NoConvPrologue. */
template <typename T, typename StateT, class ConvPrologue, class VConv = NoConvVSource>
inline cutlass::Status chunk_gated_delta_rule_submit(
    sycl::queue& queue,
    GDNArguments const& args,
    ConvPrologue const& conv,
    VConv const& vconv = {}) {

  /* An empty problem is a valid no-op, not an error: a batch of variable-length
   * sequences may legitimately have no work. */
  if (args.batch_size <= 0 || args.total_virtual_seqlen <= 0) {
    return cutlass::Status::kSuccess;
  }
  /* Before the modulo below, so a zero num_k_heads cannot divide by zero and the
   * grid math in kernel_launcher never sees a degenerate problem. */
  if (args.num_k_heads <= 0 || args.num_v_heads <= 0 ||
      args.head_k_dim <= 0 || args.head_v_dim <= 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* has_initial_state == nullptr is accepted: it means "every batch carries
   * state". The kernels null-check the pointer at their two load sites. */
  if (args.num_v_heads % args.num_k_heads != 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Both head dims are tiled by kChunkSize: below it the grid dimension is zero
   * length, and a non-multiple silently drops the tail of the head. */
  if (args.head_k_dim % kChunkSize != 0 || args.head_v_dim % kChunkSize != 0) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Launch 2 holds the state slice in registers, one dk tile at a time, and is
   * instantiated for at most kMaxDkTiles of them. */
  if (args.head_k_dim > detail::kMaxDkTiles * kChunkSize) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* The cumsum is kept head-major, so only a head-major a can take it in place. */
  if (args.gate_layout == GDNArguments::GateLayout::kTokenMajor &&
      args.g_cumsum_workspace == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!args.gates_precomputed && !(args.softplus_beta > 0.0f)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Each sequence is padded to a chunk multiple, so the padded total is one too
   * and never below the real one. Only padding makes the two differ. The real
   * total is 0 for a batch of empty sequences, but never negative. */
  if (args.total_virtual_seqlen % kChunkSize != 0 || args.total_seqlen < 0 ||
      args.total_seqlen > args.total_virtual_seqlen) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* A null query_start_loc is one sequence of total_seqlen tokens. Launch 2
   * reads the sequence bounds from launch 1's table, which only one unpadded
   * sequence can do without. */
  const bool have_qsl =
      args.query_start_loc != nullptr || args.query_start_loc_i64 != nullptr;
  const bool has_tail = args.total_seqlen != args.total_virtual_seqlen;
  if (args.query_start_loc != nullptr && args.query_start_loc_i64 != nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if (!have_qsl && args.batch_size != 1) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  if ((have_qsl || has_tail) && args.seq_info_workspace == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Packed inputs are real-row sized, so the padded cumsum and beta cannot go
   * back into a and b. */
  if (args.packed_inputs &&
      (args.g_cumsum_workspace == nullptr || args.beta_workspace == nullptr)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Both launches require the q/k row factors.
  if (args.qk_norm_workspace == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  // Preserve paired-buffer validation for the legacy fields.
  if ((args.q_normalized == nullptr) != (args.k_normalized == nullptr)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* A forced split needs its slots; an automatic one just stays off without. */
  if (args.cp_segments < 0 ||
      (args.cp_segments >= 2 && args.cp_state_workspace == nullptr)) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  /* Where the split is not validated the auto rule never picks it; see
   * detail::kCpSplitSupported. */
  if (args.cp_segments >= 2 && !detail::kCpSplitSupported) {
    return cutlass::Status::kErrorNotSupported;
  }
  if (args.launch1_vhead_splits < 0 ||
      (args.launch1_vhead_splits > 0 && args.num_k_heads > 0 &&
       (args.num_v_heads / args.num_k_heads) % args.launch1_vhead_splits != 0)) {
    return cutlass::Status::kErrorInvalidProblem;
  }

  /* Device pointers are the caller's contract per GDNArguments, not checked here:
   * a null required pointer faults in the kernels by design. */
  const bool token_major =
      args.gate_layout == GDNArguments::GateLayout::kTokenMajor;
  detail::GateSource<T> gate;
  gate.a = args.a;
  gate.b = args.b;
  gate.tok_stride = token_major ? args.num_v_heads : 1;
  gate.head_stride =
      token_major ? 1
                  : (args.packed_inputs ? args.total_seqlen : args.total_virtual_seqlen);
  gate.precomputed = args.gates_precomputed;
  gate.A_log = args.A_log;
  gate.dt_bias = static_cast<const T*>(args.dt_bias);
  gate.dt_bias_f32 = args.dt_bias_f32;
  gate.softplus_beta = args.softplus_beta;
  gate.softplus_threshold = args.softplus_threshold;

  /* See GDNArguments::scale: it replaces the prologue's q scale, or, when the
   * prologue does not run, rides the output rows. 0 leaves both at default. */
  const float q_scale = args.qk_prenormalized ? 0.0f : args.scale;
  const float out_scale =
      (args.qk_prenormalized && args.scale != 0.0f) ? args.scale : 1.0f;

  // Read the initial state from the separate source or the output pool.
  const void* ssm_state_in =
      args.ssm_state_initial != nullptr ? args.ssm_state_initial : args.ssm_state;

  detail::kernel_launcher<T, StateT, ConvPrologue, VConv>(
      queue,
      static_cast<T*>(args.core_attn_out),
      static_cast<const T*>(args.q),
      static_cast<const T*>(args.k),
      static_cast<const T*>(args.v),
      static_cast<T*>(args.A_workspace),
      static_cast<T*>(args.o2_workspace),
      gate,
      args.g_cumsum_workspace != nullptr ? args.g_cumsum_workspace : args.a,
      static_cast<StateT*>(args.ssm_state),
      static_cast<const StateT*>(ssm_state_in),
      args.ssm_state_stride_0,
      detail::SeqStarts{args.query_start_loc, args.query_start_loc_i64,
                        args.total_seqlen},
      args.seq_info_workspace,
      args.qk_norm_workspace,
      args.beta_workspace,
      args.cache_indices,
      args.has_initial_state,
      args.batch_size,
      args.total_virtual_seqlen,
      args.num_k_heads,
      args.head_k_dim,
      args.num_v_heads,
      args.head_v_dim,
      args.qk_prenormalized,
      q_scale,
      out_scale,
      args.cp_segments,
      args.cp_state_workspace,
      has_tail,
      args.packed_inputs,
      args.launch1_vhead_splits,
      conv,
      vconv);

  return cutlass::Status::kSuccess;
}
}  // namespace detail

template <typename T, typename StateT>
inline cutlass::Status chunk_gated_delta_rule_launch(
    sycl::queue& queue,
    GDNArguments const& args) {
  return detail::chunk_gated_delta_rule_submit<T, StateT>(queue, args,
                                                         detail::NoConvPrologue{});
}

} // namespace gdn
