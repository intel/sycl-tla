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

#include <cute/arch/mma_xe.hpp>
#include <cute/atom/mma_traits.hpp>
#include "cute/arch/util.hpp"

#include <cute/layout.hpp>

namespace cute
{

namespace detail
{

template <typename ValType, typename LayoutIn>
CUTE_HOST_DEVICE
constexpr auto
wi_interleave(LayoutIn const&)
{
  using namespace intel;
  constexpr LayoutIn layout{};
  constexpr int per_byte = ceil_div(8, sizeof_bits_v<ValType>);
  constexpr int vals = ceil_div(size(layout), sg_size);
  auto tv_interleaved = Layout<Shape<_16,          Shape<C<per_byte>, C<vals/per_byte>>>,
                              Stride<C<per_byte>, Stride<_1,          C<sg_size*per_byte>>>>{};
  return coalesce(composition(layout, tv_interleaved), Step<_1,_1>{});
}

template <typename ValType, typename LayoutIn>
using wi_interleave_t = remove_cvref_t<decltype(wi_interleave<ValType>(LayoutIn{}))>;

// Recover the "without accumulation" (null-src0) marker from an MMA_Traits
// argument pack: the accumulating atom has an empty pack (WithoutAcc =
// false); the null-src0 variant carries a trailing bool_constant<true>. This lets
// a single MMA_Traits specialization match both `MMA_Traits<Op>` and
// `MMA_Traits<Op, bool_constant<b>>`.
template <class... Rest>
struct xe_pack_without_acc : cute::false_type {};

template <bool WithoutAcc>
struct xe_pack_without_acc<cute::bool_constant<WithoutAcc>> : cute::bool_constant<WithoutAcc> {};

} // end namespace detail

// MMA_Traits tag of the in-place BDPAS variant: D of type TOut over the accumulator it reads.
template <class TOut> struct XeDpasOutOverC {};


// Shared implementation for the XE_DPAS_TT MMA traits, parameterized by
// WithoutAcc. WithoutAcc selects the null-src0
// (accumulator-read-elided) code path. The public MMA_Traits specializations
// below derive from this and provide the exact-typed `mma_unpack` friend so ADL
// resolves to it (rather than the generic template).
template <int M, typename TD, typename TA, typename TB, typename TC, bool WithoutAcc>
struct Xe_DPAS_Traits_Impl
{
  using Op = XE_DPAS_TT<M, TD, TA, TB, TC>;

  // Return the accumulating / null-src0 counterpart atom of this MMA. Because
  // MMA_Atom inherits from these traits, callers can obtain either variant
  // directly via `mma.with_acc()` / `mma.without_acc()`.
  CUTE_HOST_DEVICE constexpr
  auto with_acc() const { return MMA_Atom<MMA_Traits<Op>>{}; }

  CUTE_HOST_DEVICE constexpr
  auto without_acc() const { return MMA_Atom<MMA_Traits<Op, bool_constant<true>>>{}; }

  static constexpr int BV = 32 / sizeof_bits_v<TB>;
  static constexpr int K = Op::K;

  using ValTypeD = TD;
  using ValTypeA = TA;
  using ValTypeB = TB;
  using ValTypeC = TC;
  using _M = Int<M>;
  using _K = Int<K>;

  using Shape_MNK = Shape<_M, _16, _K>;
  using ThrID = Layout<intel::_SGSize>;

  // A layout: (T,V) -> (M,K)
  //   M x K row major, work-items interleaved.
  using ALayout = detail::wi_interleave_t<TA, Layout<Shape<_K, _M>, Stride<_M, _1>>>;

  // B layout: (T,V) -> (N,K)
  //   K x 16 VNNI-transformed row major, work-items interleaved.
  using BLayout = detail::wi_interleave_t<TB, Layout<Shape<Int<BV>, _16, Int<K/BV>>,
                                                     Stride<_16,    _1,  Int<16*BV>>>>;

  // C layout: (T,V) -> (M,N)
  //   M x 16 row major, work-items interleaved.
  using CLayout = Layout<Shape<_16, _M>, Stride<_M, _1>>;

  template <class TD1, class DLayout,
            class TA1, class ALayout_,
            class TB1, class BLayout_,
            class TC1, class CLayout_>
  CUTE_DEVICE static void
  do_unpack(Tensor<TD1, DLayout>      & D,
            Tensor<TA1, ALayout_> const& A_in,
            Tensor<TB1, BLayout_> const& B_in,
            Tensor<TC1, CLayout_> const& C)
  {
    static_assert(is_rmem<TD>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TA>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TB>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TC>::value, "Expected registers in MMA_Atom::call");

    using RegTypeD = typename remove_extent<typename Op::DRegisters>::type;
    using RegTypeA = typename remove_extent<typename Op::ARegisters>::type;
    using RegTypeB = typename remove_extent<typename Op::BRegisters>::type;
    using RegTypeC = typename remove_extent<typename Op::CRegisters>::type;

    constexpr int RegNumD = extent<typename Op::DRegisters>::value;
    constexpr int RegNumA = extent<typename Op::ARegisters>::value;
    constexpr int RegNumB = extent<typename Op::BRegisters>::value;
    constexpr int RegNumC = extent<typename Op::CRegisters>::value;

    Tensor rD = recast<RegTypeD>(D);
    Tensor rC = recast<RegTypeC>(C);

    CUTE_STATIC_ASSERT_V(size(rD) == Int<RegNumD>{});
    CUTE_STATIC_ASSERT_V(size(rC) == Int<RegNumC>{});

    using AValType = typename remove_cvref_t<decltype(A_in)>::value_type;
    constexpr bool is_zip_input = is_tuple<AValType>::value;

    if constexpr (!is_zip_input) {
      // === Plain DPAS path (no scaling) ===
      // A sub-32-bit B fragment may also be held as packed dwords -- the dpas
      // B register image itself, one VNNI group per dword. It goes to the dpas
      // as a dword vector: recasting it to the narrow BVector is a per-lane
      // bitcast, which IGC lowers as a GRF re-layout in front of every dpas.
      using BValType = typename remove_cvref_t<decltype(B_in)>::value_type;
      constexpr bool is_packed_b = is_same_v<BValType, uint32_t> && sizeof_bits_v<TB> < 32;
      using RegTypeBIn = conditional_t<is_packed_b,
                                       intel::vector_t<uint32_t, sizeof(RegTypeB) / sizeof(uint32_t)>,
                                       RegTypeB>;

      Tensor rA = recast<RegTypeA>(A_in);
      Tensor rB = recast<RegTypeBIn>(B_in);

      CUTE_STATIC_ASSERT_V(size(rA) == Int<RegNumA>{});
      CUTE_STATIC_ASSERT_V(size(rB) == Int<RegNumB>{});

      if constexpr (WithoutAcc) {
        cute::detail::explode_mma<Op>(
                rD, make_int_sequence<RegNumD>{},
                rA, make_int_sequence<RegNumA>{},
                rB, make_int_sequence<RegNumB>{});
      } else {
        cute::detail::explode_mma<Op>(
                rD, make_int_sequence<RegNumD>{},
                rA, make_int_sequence<RegNumA>{},
                rB, make_int_sequence<RegNumB>{},
                rC, make_int_sequence<RegNumC>{});
      }
    } else {
      // === Software-scaled DPAS path (2-element zip: data + scale) ===
      auto unzipped_A = unzip_tensor(A_in);
      auto unzipped_B = unzip_tensor(B_in);

      auto& A = get<0>(unzipped_A);
      auto& B = get<0>(unzipped_B);

      Tensor rA = recast<RegTypeA>(A);
      Tensor rB = recast<RegTypeB>(B);

      constexpr auto zip_arity = tuple_size<decltype(unzipped_A)>::value;

      static_assert(zip_arity == 2, "Unexpected zip arity for DPAS MMA input.");

      CUTE_STATIC_ASSERT_V(size(rA) == Int<RegNumA>{});
      CUTE_STATIC_ASSERT_V(size(rB) == Int<RegNumB>{});

      auto& SFA = get<1>(unzipped_A);
      auto& SFB = get<1>(unzipped_B);

      RegTypeD product{};
      // Inner DPAS starts from a zero accumulator, so use null-src0 to elide it.
      Op::fma(product, rA[0], rB[0]);

      RegTypeD out{};
      for (int i = 0; i < M; ++i) {
        float const scale = static_cast<float>(SFA(i)) * static_cast<float>(SFB(i));
        float const scaled = static_cast<float>(product[i]) * scale;
        if constexpr (WithoutAcc) {
          out[i] = static_cast<TD>(scaled);
        } else {
          out[i] = static_cast<TD>(scaled + static_cast<float>(rC[0][i]));
        }
      }

      rD[0] = out;
    }
  }
};

// One specialization matches both the accumulating atom (empty arg pack) and the
// null-src0 variant (trailing bool_constant<true>); WithoutAcc is
// recovered from the pack. The exact-typed `mma_unpack` friend ensures ADL
// selects it over the generic template for either instantiation.
template <int M, typename TD, typename TA, typename TB, typename TC, class... Rest>
struct MMA_Traits<XE_DPAS_TT<M, TD, TA, TB, TC>, Rest...>
    : Xe_DPAS_Traits_Impl<M, TD, TA, TB, TC, detail::xe_pack_without_acc<Rest...>::value>
{
  using Base = Xe_DPAS_Traits_Impl<M, TD, TA, TB, TC, detail::xe_pack_without_acc<Rest...>::value>;

  template <class TD1, class DLayout,
            class TA1, class ALayout_,
            class TB1, class BLayout_,
            class TC1, class CLayout_>
  CUTE_DEVICE friend void
  mma_unpack(MMA_Traits          const& traits,
            Tensor<TD1, DLayout>      & D,
            Tensor<TA1, ALayout_> const& A_in,
            Tensor<TB1, BLayout_> const& B_in,
            Tensor<TC1, CLayout_> const& C)
  {
    Base::do_unpack(D, A_in, B_in, C);
  }
};

// Shared implementation for the XE_BDPAS_TT MMA traits, parameterized by WithoutAcc.
template <int M, typename TD, typename TA, typename TB, typename TC, bool WithoutAcc>
struct Xe_BDPAS_Traits_Impl : Xe_DPAS_Traits_Impl<M, TD, TA, TB, TC, WithoutAcc>
{
  using MMAOp = XE_BDPAS_TT<M, TD, TA, TB, TC>;
  using BaseOp = XE_DPAS_TT<M, TD, TA, TB, TC>;

  // Override the base helpers so they return the BDPAS atom variants (the base
  // versions would build DPAS atoms from BaseOp).
  CUTE_HOST_DEVICE constexpr
  auto with_acc() const { return MMA_Atom<MMA_Traits<MMAOp>>{}; }

  CUTE_HOST_DEVICE constexpr
  auto without_acc() const { return MMA_Atom<MMA_Traits<MMAOp, bool_constant<true>>>{}; }

  // The in-place variant: TOut results written over the accumulator it reads (see below).
  template <class TOut>
  CUTE_HOST_DEVICE constexpr
  auto in_place() const { return MMA_Atom<MMA_Traits<MMAOp, XeDpasOutOverC<TOut>>>{}; }

  template <class TD1, class DLayout,
            class TA1, class ALayout,
            class TB1, class BLayout,
            class TC1, class CLayout>
  CUTE_DEVICE static void
  do_unpack(Tensor<TD1, DLayout>      & D,
            Tensor<TA1, ALayout> const& A_zipped,
            Tensor<TB1, BLayout> const& B_zipped,
            Tensor<TC1, CLayout> const& C)
  {
    static_assert(is_rmem<TD>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TA>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TB>::value, "Expected registers in MMA_Atom::call");
    static_assert(is_rmem<TC>::value, "Expected registers in MMA_Atom::call");

    using RegTypeD = typename remove_extent<typename MMAOp::DRegisters>::type;
    using RegTypeA = typename remove_extent<typename MMAOp::ARegisters>::type;
    using RegTypeB = typename remove_extent<typename MMAOp::BRegisters>::type;
    using RegTypeC = typename remove_extent<typename MMAOp::CRegisters>::type;

    constexpr int RegNumD = extent<typename MMAOp::DRegisters>::value;
    constexpr int RegNumA = extent<typename MMAOp::ARegisters>::value;
    constexpr int RegNumB = extent<typename MMAOp::BRegisters>::value;
    constexpr int RegNumC = extent<typename MMAOp::CRegisters>::value;

    Tensor rD = recast<RegTypeD>(D);
    Tensor rC = recast<RegTypeC>(C);

    CUTE_STATIC_ASSERT_V(size(rD) == Int<RegNumD>{});
    CUTE_STATIC_ASSERT_V(size(rC) == Int<RegNumC>{});

    // Detect zip payload to choose between hardware BDPAS, software-scaled DPAS, and plain DPAS.
    // Hardware BDPAS (MX path):          4-element zip (data + scale + m_offset + k_offset)
    // Software DPAS  (FP8/BF16/FP16...): 2-element zip (data + scale)
    // Plain DPAS (no scaling):           non-zip tensor (data only)
    // The zip arity is set by the mainloop (xe_blockscaled_mma vs xe_fp8_blockscaled_mma)
    using AValType = typename remove_cvref_t<decltype(A_zipped)>::value_type;
    constexpr bool is_zip_input = is_tuple<AValType>::value;

    if constexpr (!is_zip_input) {
      // === Plain DPAS path (no scaling) ===
      Tensor rA = recast<RegTypeA>(A_zipped);
      Tensor rB = recast<RegTypeB>(B_zipped);

      CUTE_STATIC_ASSERT_V(size(rA) == Int<RegNumA>{});
      CUTE_STATIC_ASSERT_V(size(rB) == Int<RegNumB>{});

      if constexpr (WithoutAcc) {
        cute::detail::explode_mma<BaseOp>(
                rD, make_int_sequence<RegNumD>{},
                rA, make_int_sequence<RegNumA>{},
                rB, make_int_sequence<RegNumB>{});
      } else {
        cute::detail::explode_mma<BaseOp>(
                rD, make_int_sequence<RegNumD>{},
                rA, make_int_sequence<RegNumA>{},
                rB, make_int_sequence<RegNumB>{},
                rC, make_int_sequence<RegNumC>{});
      }
    } else {
      auto unzipped_A = unzip_tensor(A_zipped);
      auto unzipped_B = unzip_tensor(B_zipped);

      auto& A = get<0>(unzipped_A);
      auto& B = get<0>(unzipped_B);

      Tensor rA = recast<RegTypeA>(A);
      Tensor rB = recast<RegTypeB>(B);

      CUTE_STATIC_ASSERT_V(size(rA) == Int<RegNumA>{});
      CUTE_STATIC_ASSERT_V(size(rB) == Int<RegNumB>{});

      constexpr auto zip_arity = tuple_size<decltype(unzipped_A)>::value;

      if constexpr (zip_arity == 4) {
        // === Hardware BDPAS path ===
        auto& SFA = get<1>(unzipped_A);
        auto& SFB = get<1>(unzipped_B);
        auto& SFA_M_OFFSET = get<2>(unzipped_A);
        auto& SFA_K_OFFSET = get<3>(unzipped_A);
        auto& SFB_N_OFFSET = get<2>(unzipped_B);
        auto& SFB_K_OFFSET = get<3>(unzipped_B);

        auto sfa_offset = SFA_M_OFFSET[0] + SFA_K_OFFSET[0];
        auto sfb_offset = SFB_N_OFFSET[0] + SFB_K_OFFSET[0];

        if constexpr (WithoutAcc) {
          cute::detail::explode_mma<MMAOp>(
                  rD,   make_int_sequence<RegNumD>{},
                  rA,   make_int_sequence<RegNumA>{},
                  rB,   make_int_sequence<RegNumB>{},
                  SFA, make_int_sequence<1>{},
                  SFB, make_int_sequence<1>{},
                  sfa_offset,
                  sfb_offset);
        } else {
          cute::detail::explode_mma<MMAOp>(
                  rD,   make_int_sequence<RegNumD>{},
                  rA,   make_int_sequence<RegNumA>{},
                  rB,   make_int_sequence<RegNumB>{},
                  rC,   make_int_sequence<RegNumC>{},
                  SFA, make_int_sequence<1>{},
                  SFB, make_int_sequence<1>{},
                  sfa_offset,
                  sfb_offset);
        }
      } else {
        // === Software-scaled DPAS path ===
        static_assert(zip_arity == 2, "Unsupported zip arity");
        auto& SFA = get<1>(unzipped_A);
        auto& SFB = get<1>(unzipped_B);

        RegTypeD product{};
        // Inner DPAS already has zero accumulator, use null-src0 to elide it.
        BaseOp::fma(product, rA[0], rB[0]);

        RegTypeD out{};
        for (int i = 0; i < M; ++i) {
          float const scale = static_cast<float>(SFA(i)) * static_cast<float>(SFB(i));
          float const scaled = static_cast<float>(product[i]) * scale;
          if constexpr (WithoutAcc) {
            out[i] = static_cast<TD>(scaled);
          } else {
            out[i] = static_cast<TD>(scaled + static_cast<float>(rC[0][i]));
          }
        }

        rD[0] = out;
      }
    }
  }
};

// One specialization matches both the accumulating and null-src0 BDPAS atoms;
// see the DPAS specialization above for the pack-based WithoutAcc recovery rationale.
template <int M, typename TD, typename TA, typename TB, typename TC, class... Rest>
struct MMA_Traits<XE_BDPAS_TT<M, TD, TA, TB, TC>, Rest...>
    : Xe_BDPAS_Traits_Impl<M, TD, TA, TB, TC, detail::xe_pack_without_acc<Rest...>::value>
{
  using MMAOp = XE_BDPAS_TT<M, TD, TA, TB, TC>;
  using Base = Xe_BDPAS_Traits_Impl<M, TD, TA, TB, TC, detail::xe_pack_without_acc<Rest...>::value>;

  template <class TD1, class DLayout,
            class TA1, class ALayout,
            class TB1, class BLayout,
            class TC1, class CLayout>
  CUTE_DEVICE friend void
  mma_unpack(MMA_Traits           const& traits,
            Tensor<TD1, DLayout>      & D,
            Tensor<TA1, ALayout> const& A_zipped,
            Tensor<TB1, BLayout> const& B_zipped,
            Tensor<TC1, CLayout> const& C)
  {
    Base::do_unpack(D, A_zipped, B_zipped, C);
  }
};

// In-place BDPAS, selected with mma.template in_place<TOut>(): D is the accumulator itself.
// Call it as gemm(mma, acc, A, B, acc) on one MX-zipped K step: the TOut results land in the
// low half of each accumulator block's registers (a 2D store with SrcBits = 32 reads them from
// there), so the accumulator no longer holds TC values afterwards. A, B and C layouts are those
// of the accumulating BDPAS; D's value type is TC because D and C are the same registers.
template <int M, typename TD, typename TA, typename TB, typename TC, class TOut>
struct MMA_Traits<XE_BDPAS_TT<M, TD, TA, TB, TC>, XeDpasOutOverC<TOut>>
{
  using MMAOp = XE_BDPAS_TT<M, TD, TA, TB, TC>;

  static constexpr int BV = 32 / sizeof_bits_v<TB>;
  static constexpr int K = MMAOp::K;

  using ValTypeD = TC;
  using ValTypeA = TA;
  using ValTypeB = TB;
  using ValTypeC = TC;
  using _M = Int<M>;
  using _K = Int<K>;

  using Shape_MNK = Shape<_M, _16, _K>;
  using ThrID = Layout<intel::_SGSize>;
  using ALayout = detail::wi_interleave_t<TA, Layout<Shape<_K, _M>, Stride<_M, _1>>>;
  using BLayout = detail::wi_interleave_t<TB, Layout<Shape<Int<BV>, _16, Int<K/BV>>,
                                                     Stride<_16,    _1,  Int<16*BV>>>>;
  using CLayout = Layout<Shape<_16, _M>, Stride<_M, _1>>;

  template <class TD1, class DLayout,
            class TA1, class ALayout_,
            class TB1, class BLayout_,
            class TC1, class CLayout_>
  CUTE_DEVICE friend void
  mma_unpack(MMA_Traits           const&,
             Tensor<TD1, DLayout>      & D,
             Tensor<TA1, ALayout_> const& A_zipped,
             Tensor<TB1, BLayout_> const& B_zipped,
             Tensor<TC1, CLayout_> const& C)
  {
    using RegTypeA = typename remove_extent<typename MMAOp::ARegisters>::type;
    using RegTypeB = typename remove_extent<typename MMAOp::BRegisters>::type;
    using RegTypeC = typename remove_extent<typename MMAOp::CRegisters>::type;

    Tensor rD = recast<RegTypeC>(D);
    Tensor rC = recast<RegTypeC>(C);
    CUTE_STATIC_ASSERT_V(size(rD) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(rC) == Int<1>{});

    auto unzipped_A = unzip_tensor(A_zipped);
    auto unzipped_B = unzip_tensor(B_zipped);
    static_assert(tuple_size<decltype(unzipped_A)>::value == 4 &&
                  tuple_size<decltype(unzipped_B)>::value == 4,
                  "In-place BDPAS: MX block-scaled operands (data, scale, m/n offset, k offset)");
    Tensor rA = recast<RegTypeA>(get<0>(unzipped_A));
    Tensor rB = recast<RegTypeB>(get<0>(unzipped_B));
    CUTE_STATIC_ASSERT_V(size(rA) == Int<1>{});
    CUTE_STATIC_ASSERT_V(size(rB) == Int<1>{});

    auto& SFA = get<1>(unzipped_A);
    auto& SFB = get<1>(unzipped_B);
    auto sfa_offset = get<2>(unzipped_A)[0] + get<3>(unzipped_A)[0];
    auto sfb_offset = get<2>(unzipped_B)[0] + get<3>(unzipped_B)[0];

    // D and C are one register range: with gemm(mma, acc, A, B, acc) this copy is a no-op.
    rD[0] = rC[0];
    MMAOp::template fma<TOut>(rD[0], rA[0], rB[0], SFA[0], SFB[0], sfa_offset, sfb_offset);
  }
};

} /* namespace cute */
