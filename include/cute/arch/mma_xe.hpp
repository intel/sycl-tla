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

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
#define CUTE_ARCH_MMA_XE_ENABLED
#endif

#include <cute/config.hpp>
#include <cute/arch/mma.hpp>
#include <cute/util/sycl_vec.hpp>

namespace cute {

template <int M, typename TypeD, typename TypeA, typename TypeB = TypeA, typename TypeC = TypeD>
struct XE_DPAS_TT;

template <int M, typename TypeD, typename TypeA, typename TypeB, typename TypeC>
struct XE_DPAS_TT_Base
{
  static constexpr int K = 256 / cute::max(sizeof_bits_v<TypeA>, sizeof_bits_v<TypeB>);

  using DType = TypeD;
  using AType = TypeA;
  using BType = TypeB;
  using CType = TypeC;

  using DVector = intel::vector_t<TypeD, M>;
  using AVector = intel::vector_t<TypeA, (M * K + 15) / 16>;
  using BVector = intel::vector_t<TypeB, K>;
  using BWideVector = intel::vector_t<TypeB, 2 * K>;
  using CVector = intel::vector_t<TypeC, M>;

  using DRegisters = DVector[1];
  using ARegisters = AVector[1];
  using BRegisters = BVector[1];
  using CRegisters = CVector[1];
};

template <int M, typename TypeD, typename TypeA, typename TypeB = TypeA, typename TypeC = TypeD>
struct XE_BDPAS_TT;
struct XeBdpasNullScale {};

namespace dpas_type {

using f = float;
using tf32 = tfloat32_t;
using bf = bfloat16_t;
using hf = half_t;
using ud = uint32_t;
using d = int32_t;
using u8 = uint8_t;
using s8 = int8_t;
using u4 = uint4_t;
using s4 = int4_t;
using bf8 = float_e5m2_t;
using hf8 = float_e4m3_t;
using e2m1 = float_e2m1_t;

}; /* namespace dpas_type */

#ifdef CUTE_ARCH_MMA_XE_ENABLED

#define CUTE_DECLARE_XE_DPAS_TT(TD, TA, TB, TC) \
template <int M> struct XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> \
    : public XE_DPAS_TT_Base<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> { \
  using Base = XE_DPAS_TT_Base<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC>; \
  using AVector = typename Base::AVector; \
  using BVector = typename Base::BVector; \
  using BWideVector = typename Base::BWideVector; \
  using CVector = typename Base::CVector; \
  using DVector = typename Base::DVector; \
  /* Accumulating DPAS: D = A * B + C. AVector_ / BVector_ may be any register vector of the */ \
  /* operand's size, e.g. packed 32-bit words for bfloat16 data. */ \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, typename CVector_ = CVector, \
            typename AVector_ = AVector> \
  CUTE_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b, CVector_ const& c) { \
    static_assert(sizeof(AVector_) == sizeof(AVector), \
                  "DPAS A operand must be the size of the packed A vector"); \
    static_assert(BByteOffset % sizeof(BVector) == 0, \
                  "DPAS B operand offset must select a packed B vector"); \
    static_assert(BByteOffset + sizeof(BVector) <= sizeof(BVector_), \
                  "DPAS B operand offset exceeds the packed B vector"); \
    constexpr int VisaOffset = BByteOffset * intel::sg_size; \
    if constexpr (std::is_same_v<CVector_, DVector>) { \
      d = c; \
      asm ( \
        "{\n" \
        ".decl DST     v_type=G type=" #TD " num_elts=%5 alias=<%0,0>\n" \
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%6>\n" \
        ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n" \
        "dpas." #TB "." #TA ".8.%3 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n" \
        "}\n" \
        : "+rw"(d) : "rw"(a), "rw"(b), "P"(M), "P"(M*8), "P"(M*16), "P"(VisaOffset) \
      ); \
    } else { \
      asm ( \
        "{\n" \
        ".decl DST     v_type=G type=" #TD " num_elts=%6 alias=<%0,0>\n" \
        ".decl SRC0    v_type=G type=" #TC " num_elts=%6 alias=<%3,0>\n" \
        ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%7>\n" \
        ".decl SRC2_UD v_type=G type=UD num_elts=%5 alias=<%1,0>\n" \
        "dpas." #TB "." #TA ".8.%4 (M1, 16) DST.0 SRC0.0 SRC1_UD.0 SRC2_UD(0,0)\n" \
        "}\n" \
        : "=rw"(d) : "rw"(a), "rw"(b), "rw"(c), "P"(M), "P"(M*8), "P"(M*16), "P"(VisaOffset) \
      ); \
    } \
  } \
  /* Null-src0 DPAS: D = A * B (accumulator read elided) */ \
  template <int BByteOffset = 0, typename BVector_ = BVector, typename AVector_ = AVector> \
  CUTE_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b) { \
    static_assert(sizeof(AVector_) == sizeof(AVector), \
                  "DPAS A operand must be the size of the packed A vector"); \
    static_assert(BByteOffset % sizeof(BVector) == 0, \
                  "DPAS B operand offset must select a packed B vector"); \
    static_assert(BByteOffset + sizeof(BVector) <= sizeof(BVector_), \
                  "DPAS B operand offset exceeds the packed B vector"); \
    constexpr int VisaOffset = BByteOffset * intel::sg_size; \
    asm ( \
      "{\n" \
      ".decl DST     v_type=G type=" #TD " num_elts=%5 alias=<%0,0>\n" \
      ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%6>\n" \
      ".decl SRC2_UD v_type=G type=UD num_elts=%4 alias=<%1,0>\n" \
      "dpas." #TB "." #TA ".8.%3 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n" \
      "}\n" \
      : "=rw"(d) : "rw"(a), "rw"(b), "P"(M), "P"(M*8), "P"(M*16), "P"(VisaOffset) \
    ); \
  } \
};

// The operands of every bdpas below: %0 D, %1 A, %2 B, %3 SFB, %4 / %5 the SFB register byte offset
// and the bytes from it, %6 / %7 the A / B register byte offsets; with SFA, %8 SFA and %9 / %10 its
// offset and the bytes from it. A separate C follows them.
#define CUTE_XE_BDPAS_DECL(TD) \
  ".decl DST     v_type=G type=" #TD " num_elts=128 alias=<%0,0>\n" \
  ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,%7>\n" \
  ".decl SRC2_UD v_type=G type=UD num_elts=64 alias=<%1,%6>\n" \
  ".decl SRC3_UB v_type=G type=UB num_elts=%5 alias=<%3,%4>\n"
#define CUTE_XE_BDPAS_DECL_SFA \
  ".decl SRC4_UB v_type=G type=UB num_elts=%10 alias=<%8,%9>\n"
#define CUTE_XE_BDPAS_DECL_C(TC, IDX) \
  ".decl SRC0    v_type=G type=" #TC " num_elts=128 alias=<%" #IDX ",0>\n"

// TODO(Zhitao): Remove m_offset, n_offset, ka_offset and kb_offset, move the calculation to
// earlier stages.
//
// Block-scaled MMA: sfa / sfb hold the UE8M0 scales of A's 8 rows / B's 16 columns from register
// byte sfa_offset / sfb_offset (sfa may be XeBdpasNullScale: B scales only).
//   fma<AByteOffset, BByteOffset>(d, a, b, c, ...)  D = C + A * B, the A / B atoms inside larger
//                                                    register blocks; C may be D
//   fma<BByteOffset>(d, a, b, c, ...)               the same, A at the start of `a`
//   fma<BByteOffset>(d, a, b, ...)                  D = A * B (no C)
//   fma<TOut, BByteOffset>(acc, a, b, ...)          bf16 D written over the C it reads
// All of them issue bdpas<Src0>, the one instruction sequence.
#define CUTE_DECLARE_XE_BDPAS_TT(TD, TA, TB, TC) \
template <int M> struct XE_BDPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> \
    : public XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> { \
  static_assert(M == 8, "BDPAS instruction requires that repeat count must be 8"); \
  using Base = XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC>; \
  using AVector = typename Base::AVector; \
  using BVector = typename Base::BVector; \
  using BWideVector = typename Base::BWideVector; \
  using CVector = typename Base::CVector; \
  using DVector = typename Base::DVector; \
  /* D = C + A * B. AByteOffset / BByteOffset: the A atom (at a GRF) and the B atom in bytes of a */ \
  /* work-item's vector of `a` / `b`, for operands kept in larger register blocks. */ \
  template <int AByteOffset, \
            int BByteOffset, \
            typename AVector_, \
            typename BVector_, \
            typename CVector_, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b, CVector_ const& c, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    if constexpr (std::is_same_v<CVector_, DVector>) { \
      d = c; \
      bdpas<Src0::kD, AByteOffset, BByteOffset>(d, a, b, d, sfa, sfb, sfa_offset, sfb_offset); \
    } else { \
      bdpas<Src0::kC, AByteOffset, BByteOffset>(d, a, b, c, sfa, sfb, sfa_offset, sfb_offset); \
    } \
  } \
  /* D = C + A * B, the A atom at the start of `a`. */ \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename CVector_ = CVector, \
            typename SFAVector_ = BVector, \
            typename SFBVector_ = BVector> \
  CUTE_DEVICE static void \
  fma(DVector& d, AVector const& a, BVector_ const& b, CVector_ const& c, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    fma<0, BByteOffset>(d, a, b, c, sfa, sfb, sfa_offset, sfb_offset); \
  } \
  /* Null-src0 BDPAS: D = A * B (accumulator read elided) */ \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_DEVICE static void \
  fma(DVector& d, AVector const& a, BVector_ const& b, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    bdpas<Src0::kNull, 0, BByteOffset>(d, a, b, d, sfa, sfb, sfa_offset, sfb_offset); \
  } \
  /* fma<TOut>: D (TOut) written over the low half of the C registers it reads (row r / 2 of C */ \
  /* is read before row r of D is written). C then holds D in its low GRFs. */ \
  template <class TOut, \
            int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_DEVICE static void \
  fma(CVector& acc, AVector const& a, BVector_ const& b, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    static_assert(std::is_same_v<TOut, bfloat16_t> && sizeof_bits_v<dpas_type::TC> == 32, \
                  "D over C: bf16 D over 32-bit C"); \
    static_assert(!std::is_same_v<SFAVector_, XeBdpasNullScale>, \
                  "D over C: block-scaled operands (SFA and SFB) only"); \
    bdpas<Src0::kDOverC, 0, BByteOffset>(acc, a, b, acc, sfa, sfb, sfa_offset, sfb_offset); \
  } \
 private: \
  /* What the instruction reads as src0: D itself, a separate C, nothing, or C under a bf16 D. */ \
  enum class Src0 { kD, kC, kNull, kDOverC }; \
  template <Src0 S, \
            int AByteOffset, \
            int BByteOffset, \
            typename DRegisters_, \
            typename AVector_, \
            typename BVector_, \
            typename CRegisters_, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_DEVICE static void \
  bdpas(DRegisters_& d, AVector_ const& a, BVector_ const& b, CRegisters_ const& c, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    static_assert(AByteOffset % (64 / intel::sg_size) == 0, \
                  "BDPAS A operand offset must start at a GRF"); \
    static_assert(AByteOffset + sizeof(AVector) <= sizeof(AVector_), \
                  "BDPAS A operand offset exceeds the A register block"); \
    static_assert(BByteOffset % sizeof(BVector) == 0, \
                  "BDPAS B operand offset must select a packed B vector"); \
    static_assert(BByteOffset + sizeof(BVector) <= sizeof(BVector_), \
                  "BDPAS B operand offset exceeds the packed B vector"); \
    constexpr int AVisaOffset = AByteOffset * intel::sg_size; \
    constexpr int BVisaOffset = BByteOffset * intel::sg_size; \
    constexpr int SFBBytes = int(sizeof(sfb)) * 16; \
    if constexpr (std::is_same_v<SFAVector_, XeBdpasNullScale>) { \
      static_assert(S != Src0::kDOverC, "D over C: block-scaled operands (SFA and SFB) only"); \
      if constexpr (S == Src0::kD) { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) %%null(0,0)\n" \
          "}\n" \
          : "+rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset) \
        ); \
      } else if constexpr (S == Src0::kC) { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          CUTE_XE_BDPAS_DECL_C(TC, 8) \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 SRC0.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) %%null(0,0)\n" \
          "}\n" \
          : "+rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset), "rw"(c) \
        ); \
      } else { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) %%null(0,0)\n" \
          "}\n" \
          : "=rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset) \
        ); \
      } \
    } else { \
      constexpr int SFABytes = int(sizeof(sfa)) * 16; \
      if constexpr (S == Src0::kD) { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          CUTE_XE_BDPAS_DECL_SFA \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n" \
          "}\n" \
          : "+rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset), "rw"(sfa), "P"(sfa_offset), "P"(SFABytes - sfa_offset) \
        ); \
      } else if constexpr (S == Src0::kC) { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          CUTE_XE_BDPAS_DECL_SFA \
          CUTE_XE_BDPAS_DECL_C(TC, 11) \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 SRC0.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n" \
          "}\n" \
          : "+rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset), "rw"(sfa), "P"(sfa_offset), "P"(SFABytes - sfa_offset), \
            "rw"(c) \
        ); \
      } else if constexpr (S == Src0::kNull) { \
        asm ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(TD) \
          CUTE_XE_BDPAS_DECL_SFA \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n" \
          "}\n" \
          : "=rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset), "rw"(sfa), "P"(sfa_offset), "P"(SFABytes - sfa_offset) \
        ); \
      } else { \
        /* Volatile: keeps its place relative to the caller's software fences. */ \
        asm volatile ( \
          "{\n" \
          CUTE_XE_BDPAS_DECL(bf) \
          CUTE_XE_BDPAS_DECL_SFA \
          CUTE_XE_BDPAS_DECL_C(TC, 0) \
          "bdpas." #TB "." #TA ".8.8 (M1, 16) DST.0 SRC0.0 SRC1_UD.0 SRC2_UD.0 SRC3_UB(0,0) SRC4_UB(0,0)\n" \
          "}\n" \
          : "+rw"(d) : "rw"(a), "rw"(b), "rw"(sfb), "P"(sfb_offset), "P"(SFBBytes - sfb_offset), \
            "P"(AVisaOffset), "P"(BVisaOffset), "rw"(sfa), "P"(sfa_offset), "P"(SFABytes - sfa_offset) \
        ); \
      } \
    } \
  } \
};

#else /* !defined(CUTE_ARCH_MMA_XE_ENABLED) */

#define CUTE_DECLARE_XE_DPAS_TT(TD, TA, TB, TC) \
template <int M> struct XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> \
  : public XE_DPAS_TT_Base<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> { \
  using Base = XE_DPAS_TT_Base<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC>; \
  using AVector = typename Base::AVector; \
  using BVector = typename Base::BVector; \
  using BWideVector = typename Base::BWideVector; \
  using CVector = typename Base::CVector; \
  using DVector = typename Base::DVector; \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, typename CVector_ = CVector, \
            typename AVector_ = AVector> \
  CUTE_HOST_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b, CVector_ const& c) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe DPAS MMA atom on non-Xe hardware"); \
  } \
  template <int BByteOffset = 0, typename BVector_ = BVector, typename AVector_ = AVector> \
  CUTE_HOST_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe DPAS MMA atom on non-Xe hardware"); \
  } \
};

#define CUTE_DECLARE_XE_BDPAS_TT(TD, TA, TB, TC) \
template <int M> struct XE_BDPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> \
  : public XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC> { \
  using Base = XE_DPAS_TT<M, dpas_type::TD, dpas_type::TA, dpas_type::TB, dpas_type::TC>; \
  using AVector = typename Base::AVector; \
  using BVector = typename Base::BVector; \
  using BWideVector = typename Base::BWideVector; \
  using CVector = typename Base::CVector; \
  using DVector = typename Base::DVector; \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename CVector_ = CVector, \
            typename SFAVector_ = BVector, \
            typename SFBVector_ = BVector> \
  CUTE_HOST_DEVICE static void \
  fma(DVector& d, AVector const& a, BVector_ const& b, CVector_ const& c, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe BDPAS MMA atom on non-Xe hardware"); \
  } \
  template <int AByteOffset, \
            int BByteOffset, \
            typename AVector_, \
            typename BVector_, \
            typename CVector_, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_HOST_DEVICE static void \
  fma(DVector& d, AVector_ const& a, BVector_ const& b, CVector_ const& c, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe BDPAS MMA atom on non-Xe hardware"); \
  } \
  template <int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_HOST_DEVICE static void \
  fma(DVector& d, AVector const& a, BVector_ const& b, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe BDPAS MMA atom on non-Xe hardware"); \
  } \
  template <class TOut, \
            int BByteOffset = 0, \
            typename BVector_ = BVector, \
            typename SFAVector_, \
            typename SFBVector_> \
  CUTE_HOST_DEVICE static void \
  fma(CVector& acc, AVector const& a, BVector_ const& b, SFAVector_ const& sfa, SFBVector_ const& sfb, uint16_t sfa_offset, uint16_t sfb_offset) { \
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe BDPAS MMA atom on non-Xe hardware"); \
  } \
};
#endif

CUTE_DECLARE_XE_DPAS_TT(f,   tf32, tf32, f)

CUTE_DECLARE_XE_DPAS_TT(f,   bf,   bf,   f)
CUTE_DECLARE_XE_DPAS_TT(bf,  bf,   bf,   f)
CUTE_DECLARE_XE_DPAS_TT(f,   bf,   bf,   bf)
CUTE_DECLARE_XE_DPAS_TT(bf,  bf,   bf,   bf)

CUTE_DECLARE_XE_DPAS_TT(f,   hf,   hf,   f)
CUTE_DECLARE_XE_DPAS_TT(f,   hf,   hf,   hf)
CUTE_DECLARE_XE_DPAS_TT(hf,  hf,   hf,   f)
CUTE_DECLARE_XE_DPAS_TT(hf,  hf,   hf,   hf)

CUTE_DECLARE_XE_DPAS_TT(ud,  u8,   u8,   ud)
CUTE_DECLARE_XE_DPAS_TT(d,   u8,   u8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   u8,   s8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s8,   u8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s8,   s8,   d)

CUTE_DECLARE_XE_DPAS_TT(ud,  u4,   u4,   ud)
CUTE_DECLARE_XE_DPAS_TT(d,   u4,   u4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   u4,   s4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s4,   u4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s4,   s4,   d)

#if (SYCL_INTEL_TARGET == 35)

CUTE_DECLARE_XE_DPAS_TT(f,   bf8,   bf8,   f)
CUTE_DECLARE_XE_DPAS_TT(bf,  bf8,   bf8,   bf)
CUTE_DECLARE_XE_DPAS_TT(f,   hf8,   hf8,   f)
CUTE_DECLARE_XE_DPAS_TT(bf,  hf8,   hf8,   bf)
CUTE_DECLARE_XE_DPAS_TT(bf,  hf8,   bf8,   bf)
CUTE_DECLARE_XE_DPAS_TT(bf,  bf8,   hf8,   bf)
CUTE_DECLARE_XE_DPAS_TT(f,  hf8,   bf8,   f)
CUTE_DECLARE_XE_DPAS_TT(f,  bf8,   hf8,   f)

CUTE_DECLARE_XE_DPAS_TT(f,  e2m1,   e2m1,   f)
CUTE_DECLARE_XE_DPAS_TT(bf,  e2m1,   e2m1,   bf)

CUTE_DECLARE_XE_BDPAS_TT(f,   bf,   bf,   f)
CUTE_DECLARE_XE_BDPAS_TT(bf,  bf,   bf,   bf)
CUTE_DECLARE_XE_BDPAS_TT(f,   hf,   hf,   f)
CUTE_DECLARE_XE_BDPAS_TT(hf,  hf,   hf,   hf)

CUTE_DECLARE_XE_BDPAS_TT(f,   bf8,   bf8,   f)
CUTE_DECLARE_XE_BDPAS_TT(bf,  bf8,   bf8,   bf)
CUTE_DECLARE_XE_BDPAS_TT(f,   hf8,   hf8,   f)
CUTE_DECLARE_XE_BDPAS_TT(bf,  hf8,   hf8,   bf)
CUTE_DECLARE_XE_BDPAS_TT(bf,  hf8,   bf8,   bf)
CUTE_DECLARE_XE_BDPAS_TT(bf,  bf8,   hf8,   bf)
CUTE_DECLARE_XE_BDPAS_TT(f,  hf8,   bf8,   f)
CUTE_DECLARE_XE_BDPAS_TT(f,  bf8,   hf8,   f)

CUTE_DECLARE_XE_BDPAS_TT(f,  e2m1,   e2m1,   f)
CUTE_DECLARE_XE_BDPAS_TT(bf,  e2m1,   e2m1,   bf)


#else

// Skip int8 x int4 for CRI as the dpas is removed.
CUTE_DECLARE_XE_DPAS_TT(ud,  u8,   u4,   ud)
CUTE_DECLARE_XE_DPAS_TT(d,   u8,   u4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   u8,   s4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s8,   u4,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s8,   s4,   d)

CUTE_DECLARE_XE_DPAS_TT(ud,  u4,   u8,   ud)
CUTE_DECLARE_XE_DPAS_TT(d,   u4,   u8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   u4,   s8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s4,   u8,   d)
CUTE_DECLARE_XE_DPAS_TT(d,   s4,   s8,   d)

#endif

#undef CUTE_DECLARE_XE_DPAS_TT
#undef CUTE_DECLARE_XE_BDPAS_TT
#ifdef CUTE_XE_BDPAS_DECL
#undef CUTE_XE_BDPAS_DECL
#undef CUTE_XE_BDPAS_DECL_SFA
#undef CUTE_XE_BDPAS_DECL_C
#endif

} //namespace cute
