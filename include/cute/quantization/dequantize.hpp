/***************************************************************************************************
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
**************************************************************************************************/

#pragma once

#include <cute/config.hpp>            // CUTE_HOST_DEVICE
#include <cute/tensor_impl.hpp>

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
#define CUTE_ARCH_DEQUANTIZE_XE_ENABLED
#endif

namespace cute
{

template <typename IntermediateType>
struct Xe_Dequantize_Fallback {};

template <class IntermediateType,
          class ElemEngine, class ElemLayoutWI,
          class ScaleType>
CUTE_HOST_DEVICE
void
dequantize_impl(Xe_Dequantize_Fallback<IntermediateType> const&,
                Tensor<ElemEngine,ElemLayoutWI>               & tensor,
                ScaleType                                       scale)
{
  using ElemType = typename ElemEngine::element_type;
  constexpr auto NumElemsPerThread = size(ElemLayoutWI{});

  CUTE_UNROLL
  for (int i = 0; i < NumElemsPerThread; i++) {
    tensor(i) = static_cast<ElemType>(static_cast<IntermediateType>(scale) * static_cast<IntermediateType>(tensor(i)));
  }
}

template <typename ElemType, typename IntermediateType>
struct Xe_Dequantize {
  using Unimplemented = void;
};

template <>
struct Xe_Dequantize<cutlass::half_t, float>
{
  using Register = intel::ushort4;

  template <typename ScaleType>
  CUTE_HOST_DEVICE static void
  dequantize(Register* p, ScaleType scale)
  {
#if defined(CUTE_ARCH_DEQUANTIZE_XE_ENABLED)
#if (SYCL_INTEL_TARGET == 35)
    auto& data = *p;
    auto s = static_cast<float>(scale);
    asm (
      "{\n"
      ".decl IO_HF v_type=G type=HF num_elts=64 alias=<%0,0>\n"
      ".decl SCALE_F v_type=G type=F num_elts=1 alias=<%1,0>\n"
      ".decl TMP_F v_type=G type=F num_elts=64 align=32\n"
      "mov (M1_NM, 32) TMP_F(0,0)<1> IO_HF(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) TMP_F(0,32)<1> IO_HF(0,32)<1;1,0>\n"
      "mul (M1_NM, 32) TMP_F(0,0)<1> TMP_F(0,0)<1;1,0> SCALE_F(0,0)<0;1,0>\n"
      "mul (M1_NM, 32) TMP_F(0,32)<1> TMP_F(0,32)<1;1,0> SCALE_F(0,0)<0;1,0>\n"
      "mov (M1_NM, 32) IO_HF(0,0)<1> TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) IO_HF(0,32)<1> TMP_F(0,32)<1;1,0>\n"
      "}\n"
      : "+rw"(data)
      : "rw.u"(s)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Xe Version < 35 not implemented");
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Not Xe");
#endif
  }
};

template <>
struct Xe_Dequantize<cutlass::bfloat16_t, float>
{
  using Register = intel::ushort4;

  template <typename ScaleType>
  CUTE_HOST_DEVICE static void
  dequantize(Register* p, ScaleType scale)
  {
#if defined(CUTE_ARCH_DEQUANTIZE_XE_ENABLED)
#if (SYCL_INTEL_TARGET == 35)
    auto& data = *p;
    auto s = static_cast<float>(scale);
    asm (
      "{\n"
      ".decl IO_BF v_type=G type=BF num_elts=64 alias=<%0,0>\n"
      ".decl SCALE_F v_type=G type=F num_elts=1 alias=<%1,0>\n"
      ".decl TMP_F v_type=G type=F num_elts=64 align=32\n"
      "mov (M1_NM, 32) TMP_F(0,0)<1> IO_BF(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) TMP_F(0,32)<1> IO_BF(0,32)<1;1,0>\n"
      "mul (M1_NM, 32) TMP_F(0,0)<1> TMP_F(0,0)<1;1,0> SCALE_F(0,0)<0;1,0>\n"
      "mul (M1_NM, 32) TMP_F(0,32)<1> TMP_F(0,32)<1;1,0> SCALE_F(0,0)<0;1,0>\n"
      "mov (M1_NM, 32) IO_BF(0,0)<1> TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) IO_BF(0,32)<1> TMP_F(0,32)<1;1,0>\n"
      "}\n"
      : "+rw"(data)
      : "rw.u"(s)
    );
#else
    CUTE_INVALID_CONTROL_PATH("Xe Version < 35 not implemented");
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Not Xe");
#endif
  }
};

template <class Xe_Dequantize,
          class ElemEngine, class ElemLayoutWI,
          class ScaleType>
CUTE_HOST_DEVICE
void
dequantize_impl(Xe_Dequantize              const&,
                Tensor<ElemEngine,ElemLayoutWI> & tensor,
                ScaleType                         scale)
{
  constexpr auto NumElemsPerThread = size(ElemLayoutWI{});
  static_assert(NumElemsPerThread % 4 == 0, "This implementation requires the number of elements per thread to be a multiple of 4");

  CUTE_UNROLL
  for (int i = 0; i < NumElemsPerThread; i = i + 4) {
    Xe_Dequantize::dequantize(recast_ptr<typename Xe_Dequantize::Register>(&tensor(i)), scale);
  }
}

// Check for the existence of an optimized dequantize sequence.
template <typename ElemType, typename IntermediateType>
constexpr bool has_xe_optimized_dequantize_impl(char) { return true; }

template <typename ElemType, typename IntermediateType,
          typename V = typename Xe_Dequantize<ElemType, IntermediateType>::Unimplemented>
constexpr bool has_xe_optimized_dequantize_impl(int) { return false; }

template <typename ElemType, typename IntermediateType>
constexpr bool has_xe_optimized_dequantize() {
  return has_xe_optimized_dequantize_impl<ElemType, IntermediateType>(0);
}

template <typename IntermediateType = float,
          typename LayoutWI,
          typename ElemType>
auto choose_xe_dequantize_impl()
{
  constexpr auto NumElemsPerThread = size(LayoutWI{});
  // Use the optimized vectorized path when each thread handles a multiple of 4
  // elements (the current FP8 KV-cache scenario). Additional optimized paths can
  // be added for other layouts/workloads as needed.
  if constexpr (NumElemsPerThread % 4 != 0 || intel::sg_size != 16) {
    return Xe_Dequantize_Fallback<IntermediateType>{};
  }

#if (SYCL_INTEL_TARGET == 35)
  if constexpr (has_xe_optimized_dequantize<ElemType, IntermediateType>())
    return Xe_Dequantize<ElemType, IntermediateType>{};
  else
#endif
    return Xe_Dequantize_Fallback<IntermediateType>{};
}

template <class IntermediateType = float,
          class Engine, class Layout,
          class ScaleType>
CUTE_HOST_DEVICE
void
dequantize(Tensor<Engine, Layout>& tensor,
           ScaleType               scale)
{
    using ElemType = typename Engine::element_type;

    auto impl = choose_xe_dequantize_impl<IntermediateType, Layout, ElemType>();

    dequantize_impl(impl, tensor, scale);
}

// Splits one GRF of 4-bit values (each dword: 8 consecutive K of one lane, lowest K in
// the lowest nibble) into two GRFs with one value per byte, in the byte's low nibble:
// LO_UD gets K 0..3 of each dword, HI_UD K 4..7. Type-agnostic: the 4-bit -> 8-bit VNNI
// register split, for an unprepacked B. A vISA sequence for the caller's asm block
// (declares IN_UD -> %2, LO_UD -> %0, HI_UD -> %1, TMP_UD), like the reorder_xe.hpp
// sequences: a separate asm block per step costs a copy mov per GRF in between. On the
// raw GRF, because a per-lane uchar4 is not the lane's dword (IGC keeps byte e of lane
// L at byte 16e + L). The outputs may share src's GRF: none is written before the last
// read of src. 14 instructions.
#define CUTE_XE_NIBBLES_TO_BYTES_SEQ \
    ".decl IN_UD v_type=G type=UD num_elts=16 alias=<%2,0>\n" \
    ".decl LO_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n" \
    ".decl HI_UD v_type=G type=UD num_elts=16 alias=<%1,0>\n" \
    ".decl HIGH_UD v_type=G type=UD num_elts=16 align=wordx32\n" \
    ".decl TMP_UD v_type=G type=UD num_elts=16 align=wordx32\n" \
    "shr (M1_NM, 16) HIGH_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0x10:ud\n" \
    "and (M1_NM, 16) LO_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0xFFFF:ud\n" \
    "shl (M1_NM, 16) TMP_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x8:ud\n" \
    "or (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n" \
    "and (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x00FF00FF:ud\n" \
    "shl (M1_NM, 16) TMP_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x4:ud\n" \
    "or (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n" \
    "and (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x0F0F0F0F:ud\n" \
    "shl (M1_NM, 16) TMP_UD(0,0)<1> HIGH_UD(0,0)<1;1,0> 0x8:ud\n" \
    "or (M1_NM, 16) HI_UD(0,0)<1> HIGH_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n" \
    "and (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x00FF00FF:ud\n" \
    "shl (M1_NM, 16) TMP_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x4:ud\n" \
    "or (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n" \
    "and (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x0F0F0F0F:ud\n"

// Narrow -> wide B conversion for the W4A8 B operand (mxfp4 weights on the mxfp8
// DPAS), in the Xe_Dequantize style: Xe_Dequantize_B<NarrowType, WideType> holds the
// per-GRF conversion and the host bit placement for one type pair, and
// dequantize_b(narrow, wide) below drives it over the whole fragment. The register
// permutation in dequantize_b depends only on 4-bit -> 8-bit, so another pair
// (e.g. int4 -> int8) only needs its own Xe_Dequantize_B specialization: convert()
// for a prepacked B, and for an unprepacked one convert_unprepacked(), which is
// CUTE_XE_NIBBLES_TO_BYTES_SEQ followed by the pair's own byte map.
//
// Both fragments are the prepacked register image [K atom][N block][8 K-dwords]: raw
// GRF j holds K-dword j of the 16 N lanes. A 4-bit dword holds 8 consecutive K of one
// N, an 8-bit dword 4, so 4-bit GRF (atom a, block b, row r) becomes 8-bit GRFs (atom
// 2a + r/4, block b, rows 2(r%4) and 2(r%4)+1): a fixed register permutation, no
// cross-lane traffic.
//
// The 2D load and the DPAS both treat the fragment as raw GRFs (inline asm on the
// whole byte vector), and IGC keeps a byte vector element-major, so per-lane elements
// 4j..4j+3 ARE raw GRF j. The conversion therefore works on those uchar4 slices in
// vISA too: a per-lane uint32 view instead costs 4 byte movs per 8-bit GRF to bridge
// the two layouts.
template <typename NarrowType, typename WideType>
struct Xe_Dequantize_B {
  using Unimplemented = void;
};

// e2m1 -> e4m3. Bit placement (host, place() below, after the pack): each e2m1 value
// s|e1 e0|m is stored so that its e4m3 image is s|0 e1 e0|m 0 0, which reads as
// exactly v * 2^-6 for every e2m1 v (normals and the 0.5 subnormal alike). K 0..3 of a dword sit at
// bits {7,4,3,2} of byte i (lo = x & 0x9C9C9C9C), K 4..7 at bits {5,6,1,0} (hi =
// ((x << 2) & 0x8C8C8C8C) | ((x >> 2) & 0x10101010)): 6 instructions per 4-bit GRF.
// The caller multiplies the fp32 accumulator by AccumulatorScale = 2^6 once before
// the store (exact).
template <>
struct Xe_Dequantize_B<cutlass::float_e2m1_t, cutlass::float_e4m3_t>
{
  using Register = intel::uchar4;

  static constexpr float AccumulatorScale = 64.f;

  CUTE_DEVICE static void
  convert(Register const& src, Register& lo, Register& hi)
  {
#if defined(CUTE_ARCH_DEQUANTIZE_XE_ENABLED)
#if (SYCL_INTEL_TARGET == 35)
    asm(
      "{\n"
      ".decl IN_UD v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl LO_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl HI_UD v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl TMP_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      ".decl TMP2_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      // The outputs are not early-clobber, so either may share src's GRF: no output is
      // written before the last read of src.
      "shr (M1_NM, 16) TMP_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0x2:ud\n"
      "shl (M1_NM, 16) TMP2_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0x2:ud\n"
      "and (M1_NM, 16) LO_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0x9C9C9C9C:ud\n"
      "and (M1_NM, 16) TMP_UD(0,0)<1> TMP_UD(0,0)<1;1,0> 0x10101010:ud\n"
      "and (M1_NM, 16) HI_UD(0,0)<1> TMP2_UD(0,0)<1;1,0> 0x8C8C8C8C:ud\n"
      "or (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(src));
#else
    CUTE_INVALID_CONTROL_PATH("Xe Version < 35 not implemented");
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Not Xe");
#endif
  }

  // convert() for an unprepacked B (no host place(): K 0..7 in nibbles 0..7): the
  // generic nibble -> byte split, then each byte s e1 e0 m becomes the same e4m3 image
  // as place() + convert(), ((t << 4) & 0x80) | ((t << 2) & 0x1C). One asm block,
  // 24 instructions per 4-bit GRF.
  CUTE_DEVICE static void
  convert_unprepacked(Register const& src, Register& lo, Register& hi)
  {
#if defined(CUTE_ARCH_DEQUANTIZE_XE_ENABLED)
#if (SYCL_INTEL_TARGET == 35)
    asm(
      "{\n"
      CUTE_XE_NIBBLES_TO_BYTES_SEQ
      "shl (M1_NM, 16) TMP_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x4:ud\n"
      "and (M1_NM, 16) TMP_UD(0,0)<1> TMP_UD(0,0)<1;1,0> 0x80808080:ud\n"
      "shl (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x2:ud\n"
      "and (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> 0x1C1C1C1C:ud\n"
      "or (M1_NM, 16) LO_UD(0,0)<1> LO_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n"
      "shl (M1_NM, 16) TMP_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x4:ud\n"
      "and (M1_NM, 16) TMP_UD(0,0)<1> TMP_UD(0,0)<1;1,0> 0x80808080:ud\n"
      "shl (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x2:ud\n"
      "and (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> 0x1C1C1C1C:ud\n"
      "or (M1_NM, 16) HI_UD(0,0)<1> HI_UD(0,0)<1;1,0> TMP_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(src));
#else
    CUTE_INVALID_CONTROL_PATH("Xe Version < 35 not implemented");
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Not Xe");
#endif
  }

  // Host side: re-place each dword's 8 e2m1 values (s|e1 e0|m, K 0..7 in nibbles
  // 0..7) so convert() is a mask or two: K i < 4 goes to byte i bits {7: s, 4: e1,
  // 3: e0, 2: m}, K 4 + i to byte i bits {5: s, 6: e1, 1: e0, 0: m}. The 4-bit
  // prepack moves whole dwords (8 K of one N), so this runs on the packed buffer,
  // dword by dword.
  CUTE_HOST_DEVICE static constexpr uint32_t
  place(uint32_t x)
  {
    uint32_t out = 0;
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const uint32_t lo = (x >> (4 * i)) & 0xFu, hi = (x >> (4 * (4 + i))) & 0xFu;
      const uint32_t lo_byte = ((lo & 0x8u) << 4) | ((lo & 0x7u) << 2);
      const uint32_t hi_byte = ((hi & 0x8u) << 2) | ((hi & 0x4u) << 4) | (hi & 0x3u);
      out |= (lo_byte | hi_byte) << (8 * i);
    }
    return out;
  }
};

// int4 -> s8 (INT4 weights on the int8 DPAS): each byte becomes 16 v, the two's-complement
// nibble in the byte's high half, so the s8 DPAS reads the sign unchanged. Host place():
// K i < 4 of a dword in the low nibble of byte i, K 4 + i in its high nibble, so lo =
// (x << 4) & 0xF0F0F0F0 and hi = x & 0xF0F0F0F0: 3 instructions per 4-bit GRF. The caller
// multiplies the int32 result by AccumulatorScale = 1/16, exact (the products are 16 a v).
template <>
struct Xe_Dequantize_B<cutlass::int4b_t, int8_t>
{
  using Register = intel::uchar4;

  static constexpr float AccumulatorScale = 1.f / 16.f;

  CUTE_DEVICE static void
  convert(Register const& src, Register& lo, Register& hi)
  {
#if defined(CUTE_ARCH_DEQUANTIZE_XE_ENABLED)
#if (SYCL_INTEL_TARGET == 35)
    asm(
      "{\n"
      ".decl IN_UD v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl LO_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
      ".decl HI_UD v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl TMP_UD v_type=G type=UD num_elts=16 align=wordx32\n"
      // Every read of src comes before the first output write, so either output may
      // share src's GRF.
      "shl (M1_NM, 16) TMP_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0x4:ud\n"
      "and (M1_NM, 16) HI_UD(0,0)<1> IN_UD(0,0)<1;1,0> 0xF0F0F0F0:ud\n"
      "and (M1_NM, 16) LO_UD(0,0)<1> TMP_UD(0,0)<1;1,0> 0xF0F0F0F0:ud\n"
      "}\n"
      : "=rw"(lo), "=rw"(hi)
      : "rw"(src));
#else
    CUTE_INVALID_CONTROL_PATH("Xe Version < 35 not implemented");
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Not Xe");
#endif
  }

  // Host side: K i < 4 of each dword (nibble i) to the low nibble of byte i, K 4 + i
  // (nibble 4 + i) to its high nibble. Runs on the packed buffer, dword by dword.
  CUTE_HOST_DEVICE static constexpr uint32_t
  place(uint32_t x)
  {
    uint32_t out = 0;
    CUTE_UNROLL
    for (int i = 0; i < 4; ++i) {
      const uint32_t lo = (x >> (4 * i)) & 0xFu, hi = (x >> (4 * (4 + i))) & 0xFu;
      out |= (lo | (hi << 4)) << (8 * i);
    }
    return out;
  }
};

// kPrepacked = false: narrow holds plain 4-bit dwords (an unprepacked B, no host
// place()), converted with convert_unprepacked. Same e4m3 image, same
// AccumulatorScale.
template <int kNBlocks, int kAtoms4, bool kPrepacked = true, class NarrowFragment, class WideFragment>
CUTE_DEVICE void
dequantize_b(NarrowFragment const& narrow, WideFragment& wide)
{
  using NarrowType = cute::remove_cv_t<typename NarrowFragment::value_type>;
  using WideType = cute::remove_cv_t<typename WideFragment::value_type>;
  using Impl = Xe_Dequantize_B<NarrowType, WideType>;
  static_assert(sizeof_bits_v<NarrowType> == 4 && sizeof_bits_v<WideType> == 8,
                "dequantize_b: the register permutation is 4-bit -> 8-bit");
  static_assert(decltype(size(narrow.shape()))::value * 4 == kAtoms4 * kNBlocks * 8 * 32,
                "dequantize_b: 4-bit B fragment size must be SG_N x BLK_K");
  static_assert(decltype(size(wide.shape()))::value * 8 == kAtoms4 * kNBlocks * 16 * 32,
                "dequantize_b: 8-bit B fragment size must be SG_N x BLK_K");
  // The fragments' own storage (uint8 per lane), sliced into raw GRFs.
  using Register = typename Impl::Register;
  const auto *src = reinterpret_cast<const Register *>(raw_pointer_cast(narrow.data()));
  auto *dst = reinterpret_cast<Register *>(raw_pointer_cast(wide.data()));
  CUTE_UNROLL
  for (int a = 0; a < kAtoms4; ++a) {
    CUTE_UNROLL
    for (int b = 0; b < kNBlocks; ++b) {
      CUTE_UNROLL
      for (int r = 0; r < 8; ++r) {
        const int out = ((2 * a + r / 4) * kNBlocks + b) * 8 + 2 * (r % 4);
        const Register& in = src[(a * kNBlocks + b) * 8 + r];
        if constexpr (kPrepacked)
          Impl::convert(in, dst[out], dst[out + 1]);
        else
          Impl::convert_unprepacked(in, dst[out], dst[out + 1]);
      }
    }
  }
}

} // end namespace cute
