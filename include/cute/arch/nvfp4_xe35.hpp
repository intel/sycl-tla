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

/*! \file
    \brief Lane-local register primitives for NVFP4 (E2M1 + E4M3 block scales) block-scaled GEMMs on Xe3p
    (CRI, SYCL_INTEL_TARGET == 35; other targets fail to compile a call).

    Register layout facts these primitives are built on.

    A SIMT work-item value of a 32-bit type maps 1:1 onto a hardware lane:
    element w of a per-lane `uint` vector lives in GRF w, dword lane t. 8/16-bit
    SIMT vectors do NOT (they are stored structure-of-arrays, value v of lane t
    at byte 16*v + t), so converting a B operand byte by byte through them costs
    cross-lane moves.  Everything here therefore moves 32-bit lane arrays
    between inline-vISA statements and only reinterprets them as bytes / halves
    *inside* vISA, where the physical layout is explicit.

    * DPAS/BDPAS B operand (8-bit, K=32 per atom): 8 GRFs; GRF w, lane n holds
      the four bytes B[k = 4w .. 4w+3][n] (lowest k in the lowest byte).
    * B is the e2m1 image of a prepack that lays the nibbles out as described: per expert [K/64][N/16][8 dwords][16 columns] dwords,
      dword j of a column = nibbles k = 8j .. 8j+7 of its 64-k atom (low nibble
      = even k).  The 16 columns x 64 k of one slice are 512 contiguous bytes,
      i.e. 8 rows of a 64-byte-wide surface, and a plain d32 16x8 block-2D load
      puts column n in lane n with GRF j = packed dword j.
    * Hence each lane converts *its own* column; no data crosses lanes.

    Per input dword j (8 nibbles of one column, 128 values per subgroup):
      4 x shfl_idx4 (16 lanes)  E2M1 byte -> fp16 pair, LUT shuffle
      4 x mul (32 x hf)         times the per-16 multiplier c (exact in fp16)
      4 x fcvt (32 x hf->hf8)   RNE, written with a byte stride of 4 straight
                                into the B-operand dwords
    = 12 instructions / 128 values, plus 13 per atom (512 values) that turn the
    two raw E4M3 block scales into c and the UE8M0 exponent.  The bytes of
   output dword w = 2j' (k0..k3) and 2j'+1 (k4..k7) come from the decoded pairs
   of input bytes {0,1} and {2,3}; pairing byte 0 with byte 2 (and 1 with 3) in
   adjacent GRFs lets one 32-wide fcvt with dst stride 4 fill the same byte slot
   of both dwords.

    Exactness: c = s * 2^-k is an E4M3 value (4 significant bits) times a power
    of two, normal in binary16 (in [2^-12, 448/6]); E2M1 has 2 significant
    bits, so c*e2m1 is exact in binary16 and at most 448 by the choice of k.
    The fcvt is then the same RNE the host reference applies.  No
    saturation/inf/nan fixups are needed: values are finite and in range by
    construction.
*/

#pragma once

#include <cutlass/cutlass.h>   // SYCL_INTEL_TARGET

#include <cstdint>

#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>
#include <cute/util/type_traits.hpp>

namespace cute {
namespace intel {

using u32 = uint32_t;

/// fp16(e2m1(i)) replicated in both halves of the dword; lane i of the LUT GRF.
CUTE_HOST_DEVICE u32 nvfp4_e2m1_fp16x2_lut_entry(int i) {
  const u32 e = (static_cast<u32>(i) >> 1) & 3u;
  const u32 m = static_cast<u32>(i) & 1u;
  const u32 s = (static_cast<u32>(i) >> 3) & 1u;
  const u32 mag = e == 0 ? (m ? 0x3800u : 0u) : (((e + 14u) << 10) | (m << 9));
  const u32 h = (s << 15) | mag;
  return h | (h << 16);
}

// ---------------------------------------------------------------------------
// NVFP4 column -> E4M3 bdpas B operand (one K=32 atom of one 16-column slice)
// ---------------------------------------------------------------------------

// One packed input dword (operand %R = its GRF row in RAW) -> output dwords W, W+1.
#define CUTE_XE_NVFP4_J(J, R, CH, W)                                                             \
  "shfl_idx4 (M1_NM, 16) HA" #J ".0  LUT_UD(0,0)<1;1,0> RAW_UB(%" #R ",0)<4;1,0>\n"          \
  "shfl_idx4 (M1_NM, 16) HA" #J ".64 LUT_UD(0,0)<1;1,0> RAW_UB(%" #R ",2)<4;1,0>\n"          \
  "shfl_idx4 (M1_NM, 16) HB" #J ".0  LUT_UD(0,0)<1;1,0> RAW_UB(%" #R ",1)<4;1,0>\n"          \
  "shfl_idx4 (M1_NM, 16) HB" #J ".64 LUT_UD(0,0)<1;1,0> RAW_UB(%" #R ",3)<4;1,0>\n"          \
  "mul (M1_NM, 32) HA" #J "_HF(0,0)<1> HA" #J "_HF(0,0)<1;1,0> CH(" #CH ",0)<1;1,0>\n"       \
  "mul (M1_NM, 32) HA" #J "_HF(1,0)<1> HA" #J "_HF(1,0)<1;1,0> CH(" #CH ",0)<1;1,0>\n"       \
  "mul (M1_NM, 32) HB" #J "_HF(0,0)<1> HB" #J "_HF(0,0)<1;1,0> CH(" #CH ",0)<1;1,0>\n"       \
  "mul (M1_NM, 32) HB" #J "_HF(1,0)<1> HB" #J "_HF(1,0)<1;1,0> CH(" #CH ",0)<1;1,0>\n"       \
  "fcvt (M1_NM, 32) OUT_B(" #W ",0)<4> HA" #J "_HF(0,0)<2;1,0>\n"                            \
  "fcvt (M1_NM, 32) OUT_B(" #W ",1)<4> HA" #J "_HF(0,1)<2;1,0>\n"                            \
  "fcvt (M1_NM, 32) OUT_B(" #W ",2)<4> HB" #J "_HF(0,0)<2;1,0>\n"                            \
  "fcvt (M1_NM, 32) OUT_B(" #W ",3)<4> HB" #J "_HF(0,1)<2;1,0>\n"

#define CUTE_XE_NVFP4_DECL_J(J)                                                                  \
  ".decl HA" #J " v_type=G type=UD num_elts=32 align=GRF\n"                                  \
  ".decl HB" #J " v_type=G type=UD num_elts=32 align=GRF\n"                                  \
  ".decl HA" #J "_HF v_type=G type=HF num_elts=64 alias=<HA" #J ",0>\n"                      \
  ".decl HB" #J "_HF v_type=G type=HF num_elts=64 alias=<HB" #J ",0>\n"

/// E4M3 block scales -> fp16, in the two halves of every lane's dword: bytes SBYTE (low half) and
/// SBYTE + 1 (high half) of GRF SROW, lane n, of the scale dwords `sv`, or byte SBYTE in both
/// halves (Broadcast). Exact: every E4M3 value is an fp16 normal.
template <int SROW, int SBYTE, bool Broadcast, class SV>
CUTE_DEVICE u32 nvfp4_e4m3_scales_to_fp16(SV const& sv) {
  u32 h;
#if (SYCL_INTEL_TARGET == 35)
  static_assert(int(sizeof(SV)) >= 4 * (SROW + 1) && SBYTE + (Broadcast ? 0 : 1) <= 3,
                "scale byte out of range");
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl SV_B v_type=G type=B num_elts=%2 alias=<%1,0>\n"
      ".decl H v_type=G type=HF num_elts=32 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) H(0,0)<1> SV_B(%3,%4)<4;2,%5>\n"
      "}\n"
      : "=rw"(h)
      : "rw"(sv), "P"(int(sizeof(SV)) * 16), "P"(SROW), "P"(SBYTE), "P"(Broadcast ? 0 : 1));
#else
  (void)sv;
  h = 0;
#endif
#else
  static_assert(dependent_false<SV>, "the NVFP4 primitives need Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
  return h;
}

/// The two raw E4M3 block scales of one K=32 atom of a 16-column slice ->
/// its per-16 multipliers and UE8M0 exponent.
///
///   sv : scale dwords per lane (the prepacked E4M3 scale image); bytes
///        SBYTE, SBYTE + 1 of GRF SROW, lane n = the scales s0, s1 of column
///        n's two 16-blocks of this atom
///   ch : 2 GRFs; GRF b, lane n = fp16 c_b = s_b * 2^-k in both halves
///   kd : 1 GRF; lane n = the exponent byte k + 127 (bdpas B scale)
///
/// k is the smallest exponent with 448 * 2^k >= 6 * max(s0, s1), at least -15
/// (the host reference): with e16 / m16 the fp16
/// exponent / mantissa fields of the max, k = e16 - 21 + (m16 > 170).  The
/// decode is exact (nvfp4_e4m3_scales_to_fp16), and so is the multiply:
/// c is an E4M3 value times a power of two, in [2^-12, 448/6].
template <int SROW, int SBYTE, class SV>
CUTE_DEVICE void nvfp4_atom_scales(SV const& sv, uint2& ch, u32& kd) {
#if (SYCL_INTEL_TARGET == 35)
  // s0, s1 of every lane as fp16: halves 0 / 1 of lane n's dword = s0(n), s1(n).
  const u32 sh = nvfp4_e4m3_scales_to_fp16<SROW, SBYTE, false>(sv);
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl CH v_type=G type=HF num_elts=64 alias=<%0,0>\n"
      ".decl KD v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      ".decl SH v_type=G type=HF num_elts=32 alias=<%2,0>\n"
      ".decl SHW v_type=G type=UW num_elts=32 alias=<%2,0>\n"
      ".decl MX v_type=G type=UW num_elts=16 align=GRF\n"
      ".decl TT v_type=G type=UW num_elts=16 align=GRF\n"
      ".decl QQ v_type=G type=W num_elts=16 align=GRF\n"
      ".decl PW v_type=G type=W num_elts=16 align=GRF\n"
      ".decl PH v_type=G type=HF num_elts=16 alias=<PW,0>\n"
      // q = k + 21 from the fp16 bits of max(s0, s1) (positive: integer max).
      "max (M1_NM, 16) MX(0,0)<1> SHW(0,0)<2;1,0> SHW(0,1)<2;1,0>\n"
      "and (M1_NM, 16) TT(0,0)<1> MX(0,0)<1;1,0> 0x3ff:uw\n"
      "add (M1_NM, 16) TT(0,0)<1> TT(0,0)<1;1,0> 0x355:uw\n"
      "shr (M1_NM, 16) TT(0,0)<1> TT(0,0)<1;1,0> 0xa:uw\n"
      "shr (M1_NM, 16) MX(0,0)<1> MX(0,0)<1;1,0> 0xa:uw\n"
      "add (M1_NM, 16) QQ(0,0)<1> MX(0,0)<1;1,0> TT(0,0)<1;1,0>\n"
      "max (M1_NM, 16) QQ(0,0)<1> QQ(0,0)<1;1,0> 0x6:w\n"
      // exponent byte k + 127 = q + 106
      "add (M1_NM, 16) KD(0,0)<1> QQ(0,0)<1;1,0> 0x6a:w\n"
      // 2^-k as fp16: exponent field 15 - k = 36 - q (in [12, 30]).
      "add (M1_NM, 16) PW(0,0)<1> (-)QQ(0,0)<1;1,0> 0x24:w\n"
      "shl (M1_NM, 16) PW(0,0)<1> PW(0,0)<1;1,0> 0xa:w\n"
      // c0, c1 = s * 2^-k, each replicated into both halves of the lane's dword.
      "mul (M1_NM, 32) CH(0,0)<1> SH(0,0)<2;2,0> PH(0,0)<1;2,0>\n"
      "mul (M1_NM, 32) CH(1,0)<1> SH(0,1)<2;2,0> PH(0,0)<1;2,0>\n"
      "}\n"
      : "=rw"(ch), "=rw"(kd)
      : "rw"(sh));
#endif
#else
  static_assert(dependent_false<SV>, "the NVFP4 primitives need Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
}

/// Pack the 16 lanes' exponent bytes (kd from nvfp4_atom_scales) into bytes
/// OFF .. OFF + 15 of the bdpas B-scale register.
template <int OFF, class SFB>
CUTE_DEVICE void nvfp4_pack_exponents(SFB& sfb, u32 kd) {
#if (SYCL_INTEL_TARGET == 35)
  static_assert(OFF + 16 <= int(sizeof(SFB)) * 16, "B scale out of range");
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl SFB_UB v_type=G type=UB num_elts=16 alias=<%0,%2>\n"
      ".decl KD v_type=G type=UD num_elts=16 alias=<%1,0>\n"
      "mov (M1_NM, 16) SFB_UB(0,0)<1> KD(0,0)<1;1,0>\n"
      "}\n"
      : "+rw"(sfb)
      : "rw"(kd), "P"(OFF));
#endif
#else
  static_assert(dependent_false<SFB>, "the NVFP4 primitives need Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
}

/// Decode/scale/requantize dwords 4*KK .. 4*KK+3 of one packed 64-k B atom
/// (one K=32 MMA atom of one 16-column slice).
///
///   raw : vector_t<u32, 8> per lane, GRF j lane n = packed dword j of column n
///   ch  : the atom's multipliers from nvfp4_atom_scales
///   lut : uint per lane (1 GRF), lane i = nvfp4_e2m1_fp16x2_lut_entry(i)
///   ret : uint8 per lane (8 GRFs) = E4M3 bdpas B operand for the atom
template <int KK, class RawV>
CUTE_DEVICE uint8 nvfp4_to_e4m3_atom(RawV const& raw, uint2 const& ch, u32 lut) {
  uint8 out;
#if (SYCL_INTEL_TARGET == 35)
  static_assert(int(sizeof(RawV)) >= 16 * (KK + 1), "raw too small for this atom");
#ifdef __SYCL_DEVICE_ONLY__
  asm("{\n"
      ".decl RAW_UB v_type=G type=UB num_elts=%8 alias=<%1,0>\n"
      ".decl CH v_type=G type=HF num_elts=64 alias=<%2,0>\n"
      ".decl LUT_UD v_type=G type=UD num_elts=16 alias=<%3,0>\n"
      ".decl OUT_B v_type=G type=B num_elts=512 alias=<%0,0>\n"
      CUTE_XE_NVFP4_DECL_J(0) CUTE_XE_NVFP4_DECL_J(1) CUTE_XE_NVFP4_DECL_J(2) CUTE_XE_NVFP4_DECL_J(3)
      CUTE_XE_NVFP4_J(0, 4, 0, 0)
      CUTE_XE_NVFP4_J(1, 5, 0, 2)
      CUTE_XE_NVFP4_J(2, 6, 1, 4)
      CUTE_XE_NVFP4_J(3, 7, 1, 6)
      "}\n"
      : "=rw"(out)
      : "rw"(raw), "rw"(ch), "rw"(lut), "P"(4 * KK + 0), "P"(4 * KK + 1), "P"(4 * KK + 2),
        "P"(4 * KK + 3), "P"(int(sizeof(RawV)) * 16));
#endif
#else
  static_assert(dependent_false<RawV>, "the NVFP4 primitives need Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
  return out;
}

// ---------------------------------------------------------------------------
// NVFP4 column -> BF16 DPAS B operand
// ---------------------------------------------------------------------------

// Convert one BF16 DPAS B atom: packed dwords R0, R0+1 of `raw` (16 K of
// this lane's column) -> 8 B dwords.  GRF w, lane n = the pair k = 2w, 2w + 1:
// fp16(e2m1) * the fp16 scale `chf` (nvfp4_e4m3_scales_to_fp16<..., true>), its
// bits reinterpreted as a bf16 2^112 times smaller (exact: at most 6 significant
// bits, fp16 normal), which a bdpas scale of 2^112 undoes.
//
// Not Xe_Reorder<UU / UV / VV, float_e2m1_t, bfloat16_t>: those take a CuTe
// fragment and give the bf16 of e2m1 alone. This reads the prepacked image (lane =
// column, a dword = 8 k), writes the B operand's pairs directly, multiplies by the
// block scale before the conversion, and leaves out the reorder's final 2^126
// multiply (the bdpas scale takes it).
template <int R0, class RawVec>
CUTE_DEVICE void nvfp4_to_bf16_atom(uint8& out, RawVec const& raw, u32 lut, u32 chf) {
#if (SYCL_INTEL_TARGET == 35)
  static_assert(int(sizeof(RawVec)) >= 4 * (R0 + 2), "raw too small for this atom");
#ifdef __SYCL_DEVICE_ONLY__
  constexpr int RawBytes = sizeof(RawVec) * 16;
  asm("{\n"
      ".decl NVB_IDX v_type=G type=UB num_elts=%4 alias=<%1,0>\n"
      ".decl NVB_LUT v_type=G type=UD num_elts=16 alias=<%2,0>\n"
      ".decl NVB_CH v_type=G type=HF num_elts=32 alias=<%3,0>\n"
      ".decl NVB_OD v_type=G type=UD num_elts=128 alias=<%0,0>\n"
      ".decl NVB_OH v_type=G type=HF num_elts=256 alias=<%0,0>\n"
      ".decl NVB_OW v_type=G type=W num_elts=256 alias=<%0,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.0 NVB_LUT(0,0)<1;1,0> NVB_IDX(%5,0)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.64 NVB_LUT(0,0)<1;1,0> NVB_IDX(%5,1)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.128 NVB_LUT(0,0)<1;1,0> NVB_IDX(%5,2)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.192 NVB_LUT(0,0)<1;1,0> NVB_IDX(%5,3)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.256 NVB_LUT(0,0)<1;1,0> NVB_IDX(%6,0)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.320 NVB_LUT(0,0)<1;1,0> NVB_IDX(%6,1)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.384 NVB_LUT(0,0)<1;1,0> NVB_IDX(%6,2)<4;1,0>\n"
      "shfl_idx4 (M1_NM, 16) NVB_OD.448 NVB_LUT(0,0)<1;1,0> NVB_IDX(%6,3)<4;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(0,0)<1> NVB_OH(0,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(1,0)<1> NVB_OH(1,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(2,0)<1> NVB_OH(2,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(3,0)<1> NVB_OH(3,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(4,0)<1> NVB_OH(4,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(5,0)<1> NVB_OH(5,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(6,0)<1> NVB_OH(6,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "mul (M1_NM, 32) NVB_OH(7,0)<1> NVB_OH(7,0)<1;1,0> NVB_CH(0,0)<1;1,0>\n"
      "asr (M1_NM, 32) NVB_OW(0,0)<1> NVB_OW(0,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(1,0)<1> NVB_OW(1,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(2,0)<1> NVB_OW(2,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(3,0)<1> NVB_OW(3,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(4,0)<1> NVB_OW(4,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(5,0)<1> NVB_OW(5,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(6,0)<1> NVB_OW(6,0)<1;1,0> 0x3:w\n"
      "asr (M1_NM, 32) NVB_OW(7,0)<1> NVB_OW(7,0)<1;1,0> 0x3:w\n"
      "and (M1_NM, 32) NVB_OW(0,0)<1> NVB_OW(0,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(1,0)<1> NVB_OW(1,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(2,0)<1> NVB_OW(2,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(3,0)<1> NVB_OW(3,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(4,0)<1> NVB_OW(4,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(5,0)<1> NVB_OW(5,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(6,0)<1> NVB_OW(6,0)<1;1,0> 0x8fff:w\n"
      "and (M1_NM, 32) NVB_OW(7,0)<1> NVB_OW(7,0)<1;1,0> 0x8fff:w\n"
      "}\n"
      : "=rw"(out)
      : "rw"(raw), "rw"(lut), "rw"(chf),
        "P"(RawBytes), "P"(R0), "P"(R0 + 1));
#else
  (void)out; (void)raw; (void)lut; (void)chf;
#endif
#else
  static_assert(dependent_false<RawVec>, "the NVFP4 primitives need Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
}

#undef CUTE_XE_NVFP4_J
#undef CUTE_XE_NVFP4_DECL_J

} // namespace intel
} // namespace cute
