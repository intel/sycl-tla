/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
    \brief Inline vISA helpers for the Xe3p hdim128 native-exp2 FP8 (E4M3/E5M2)
    Q16xK64 prefill mainloop (contiguous and paged KV):
      - bmax_16x64_q16: 62-instruction SIMD32 horizontal max over 16x64 FP32 scores.
      - feb_ring32_exp_cvt_fp8: dual-ring 1-GRF FLOAT(mad)/EM(exp2)/INT(mov:hf+fcvt) pipeline for
        FP8 E4M3 (hf8) and E5M2 (bf8) with direct per-row NMX(0, r) subtraction.
      - dpas_fp8_rowsum_16x64: 2-acc 4-DPAS XMX row sum over 16x64 FP8 P.
*/
#pragma once

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cute/config.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::collective::detail {

// Software scheduling fence separating overlapping vISA / LSC phases on Xe3p.
CUTE_DEVICE
void xe35_sw_fence() {
#if defined(__SYCL_DEVICE_ONLY__) && INTEL_TARGET_XE35
  asm volatile("fence_sw\n");
#endif
}

// Stage-by-stage parallel horizontal max across 16 rows x 64 columns (eight 8x16 FP32 score
// fragments: s00..s03 = rows 0..7 across k=0..63, s10..s13 = rows 8..15 across k=0..63 ->
// row maxima 0..15 in y). 62 instructions total using SIMD32 max and 32 GRFs scratch.
template <class KDVec>
CUTE_DEVICE
void
bmax_16x64_q16(KDVec const& s00, KDVec const& s01, KDVec const& s02, KDVec const& s03,
               KDVec const& s10, KDVec const& s11, KDVec const& s12, KDVec const& s13,
               float& y)
{
#if defined(__SYCL_DEVICE_ONLY__) && INTEL_TARGET_XE35
  asm("{\n"
    ".decl Y   v_type=G type=F num_elts=16  alias=<%0,0>\n"
    ".decl X00 v_type=G type=F num_elts=128 alias=<%1,0>\n"
    ".decl X01 v_type=G type=F num_elts=128 alias=<%2,0>\n"
    ".decl X02 v_type=G type=F num_elts=128 alias=<%3,0>\n"
    ".decl X03 v_type=G type=F num_elts=128 alias=<%4,0>\n"
    ".decl X10 v_type=G type=F num_elts=128 alias=<%5,0>\n"
    ".decl X11 v_type=G type=F num_elts=128 alias=<%6,0>\n"
    ".decl X12 v_type=G type=F num_elts=128 alias=<%7,0>\n"
    ".decl X13 v_type=G type=F num_elts=128 alias=<%8,0>\n"
    ".decl P   v_type=G type=F num_elts=256 align=wordx32\n"
    ".decl A   v_type=G type=F num_elts=128 align=wordx32\n"
    ".decl B   v_type=G type=F num_elts=128 align=wordx32\n"
    // Stage 0: 4->2->1 col-chunk per row (rows 0..7 -> P(0..7), rows 8..15 -> P(8..15))
    "max (M1_NM,32) A(0,0)<1>  X00(0,0)<1;1,0> X01(0,0)<1;1,0>\n"
    "max (M1_NM,32) A(2,0)<1>  X00(2,0)<1;1,0> X01(2,0)<1;1,0>\n"
    "max (M1_NM,32) A(4,0)<1>  X00(4,0)<1;1,0> X01(4,0)<1;1,0>\n"
    "max (M1_NM,32) A(6,0)<1>  X00(6,0)<1;1,0> X01(6,0)<1;1,0>\n"
    "max (M1_NM,32) B(0,0)<1>  X02(0,0)<1;1,0> X03(0,0)<1;1,0>\n"
    "max (M1_NM,32) B(2,0)<1>  X02(2,0)<1;1,0> X03(2,0)<1;1,0>\n"
    "max (M1_NM,32) B(4,0)<1>  X02(4,0)<1;1,0> X03(4,0)<1;1,0>\n"
    "max (M1_NM,32) B(6,0)<1>  X02(6,0)<1;1,0> X03(6,0)<1;1,0>\n"
    "max (M1_NM,32) P(0,0)<1>  A(0,0)<1;1,0>   B(0,0)<1;1,0>\n"
    "max (M1_NM,32) P(2,0)<1>  A(2,0)<1;1,0>   B(2,0)<1;1,0>\n"
    "max (M1_NM,32) P(4,0)<1>  A(4,0)<1;1,0>   B(4,0)<1;1,0>\n"
    "max (M1_NM,32) P(6,0)<1>  A(6,0)<1;1,0>   B(6,0)<1;1,0>\n"
    "max (M1_NM,32) A(0,0)<1>  X10(0,0)<1;1,0> X11(0,0)<1;1,0>\n"
    "max (M1_NM,32) A(2,0)<1>  X10(2,0)<1;1,0> X11(2,0)<1;1,0>\n"
    "max (M1_NM,32) A(4,0)<1>  X10(4,0)<1;1,0> X11(4,0)<1;1,0>\n"
    "max (M1_NM,32) A(6,0)<1>  X10(6,0)<1;1,0> X11(6,0)<1;1,0>\n"
    "max (M1_NM,32) B(0,0)<1>  X12(0,0)<1;1,0> X13(0,0)<1;1,0>\n"
    "max (M1_NM,32) B(2,0)<1>  X12(2,0)<1;1,0> X13(2,0)<1;1,0>\n"
    "max (M1_NM,32) B(4,0)<1>  X12(4,0)<1;1,0> X13(4,0)<1;1,0>\n"
    "max (M1_NM,32) B(6,0)<1>  X12(6,0)<1;1,0> X13(6,0)<1;1,0>\n"
    "max (M1_NM,32) P(8,0)<1>  A(0,0)<1;1,0>   B(0,0)<1;1,0>\n"
    "max (M1_NM,32) P(10,0)<1> A(2,0)<1;1,0>   B(2,0)<1;1,0>\n"
    "max (M1_NM,32) P(12,0)<1> A(4,0)<1;1,0>   B(4,0)<1;1,0>\n"
    "max (M1_NM,32) P(14,0)<1> A(6,0)<1;1,0>   B(6,0)<1;1,0>\n"
    // Stage 1: 16->8 cols across all 16 rows
    "mov (M1_NM,16) A(0,0)<1>  P(0,0)<16;8,1>\n"
    "mov (M1_NM,16) B(0,0)<1>  P(0,8)<16;8,1>\n"
    "mov (M1_NM,16) A(1,0)<1>  P(2,0)<16;8,1>\n"
    "mov (M1_NM,16) B(1,0)<1>  P(2,8)<16;8,1>\n"
    "mov (M1_NM,16) A(2,0)<1>  P(4,0)<16;8,1>\n"
    "mov (M1_NM,16) B(2,0)<1>  P(4,8)<16;8,1>\n"
    "mov (M1_NM,16) A(3,0)<1>  P(6,0)<16;8,1>\n"
    "mov (M1_NM,16) B(3,0)<1>  P(6,8)<16;8,1>\n"
    "mov (M1_NM,16) A(4,0)<1>  P(8,0)<16;8,1>\n"
    "mov (M1_NM,16) B(4,0)<1>  P(8,8)<16;8,1>\n"
    "mov (M1_NM,16) A(5,0)<1>  P(10,0)<16;8,1>\n"
    "mov (M1_NM,16) B(5,0)<1>  P(10,8)<16;8,1>\n"
    "mov (M1_NM,16) A(6,0)<1>  P(12,0)<16;8,1>\n"
    "mov (M1_NM,16) B(6,0)<1>  P(12,8)<16;8,1>\n"
    "mov (M1_NM,16) A(7,0)<1>  P(14,0)<16;8,1>\n"
    "mov (M1_NM,16) B(7,0)<1>  P(14,8)<16;8,1>\n"
    "max (M1_NM,32) P(0,0)<1>  A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
    "max (M1_NM,32) P(2,0)<1>  A(2,0)<1;1,0> B(2,0)<1;1,0>\n"
    "max (M1_NM,32) P(4,0)<1>  A(4,0)<1;1,0> B(4,0)<1;1,0>\n"
    "max (M1_NM,32) P(6,0)<1>  A(6,0)<1;1,0> B(6,0)<1;1,0>\n"
    // Stage 2: 8->4 cols
    "mov (M1_NM,16) A(0,0)<1>  P(0,0)<8;4,1>\n"
    "mov (M1_NM,16) B(0,0)<1>  P(0,4)<8;4,1>\n"
    "mov (M1_NM,16) A(1,0)<1>  P(2,0)<8;4,1>\n"
    "mov (M1_NM,16) B(1,0)<1>  P(2,4)<8;4,1>\n"
    "mov (M1_NM,16) A(2,0)<1>  P(4,0)<8;4,1>\n"
    "mov (M1_NM,16) B(2,0)<1>  P(4,4)<8;4,1>\n"
    "mov (M1_NM,16) A(3,0)<1>  P(6,0)<8;4,1>\n"
    "mov (M1_NM,16) B(3,0)<1>  P(6,4)<8;4,1>\n"
    "max (M1_NM,32) P(0,0)<1>  A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
    "max (M1_NM,32) P(2,0)<1>  A(2,0)<1;1,0> B(2,0)<1;1,0>\n"
    // Stage 3: 4->2 cols
    "mov (M1_NM,16) A(0,0)<1>  P(0,0)<4;2,1>\n"
    "mov (M1_NM,16) B(0,0)<1>  P(0,2)<4;2,1>\n"
    "mov (M1_NM,16) A(1,0)<1>  P(2,0)<4;2,1>\n"
    "mov (M1_NM,16) B(1,0)<1>  P(2,2)<4;2,1>\n"
    "max (M1_NM,32) P(0,0)<1>  A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
    // Stage 4: 2->1 col
    "mov (M1_NM,16) A(0,0)<1>  P(0,0)<2;1,0>\n"
    "mov (M1_NM,16) B(0,0)<1>  P(0,1)<2;1,0>\n"
    "max (M1_NM,16) Y(0,0)<1>  A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
    "}\n"
    : "=rw"(y)
    : "rw"(s00), "rw"(s01), "rw"(s02), "rw"(s03),
      "rw"(s10), "rw"(s11), "rw"(s12), "rw"(s13));
#else
  (void)s00; (void)s01; (void)s02; (void)s03;
  (void)s10; (void)s11; (void)s12; (void)s13;
  y = 0.0f;
#endif
}

// Shared dual-ring 1-GRF F-E-B schedule for FP8 (16 rows x 32 cols -> two 8x32 FP8 P blocks).
// PB_TYPE is B for float_e4m3_t (hf8) and UB for float_e5m2_t (bf8).
// Interleaves FLOAT (mad with per-row NMX(0, r)), EM (exp2), and INT (mov:hf + exec-32 fcvt):
//   - A0..A7  (8 GRFs): FLOAT ring buffering scaled/shifted scores (mad -> exp2).
//   - E0..E11 (12 GRFs): EM ring buffering exp2 outputs to cover ~12-cycle EM latency.
//   - H0..H3  (4 GRFs): FP16 staging pairs feeding exec-32 fcvt -> PB0/PB1.
// Operands: %0/%1 = PB0/PB1 (out), %2..%5 = SF0..SF3 (scores), %6 = scale, %7 = -row_max[0..15].
#define CUTLASS_FMHA_FEB_FP8_ASM(PB_TYPE) \
  asm volatile("{\n" \
    ".decl PB0 v_type=G type=" PB_TYPE " num_elts=256 alias=<%0,0>\n" \
    ".decl PB1 v_type=G type=" PB_TYPE " num_elts=256 alias=<%1,0>\n" \
    ".decl SF0 v_type=G type=F  num_elts=128 alias=<%2,0>\n" \
    ".decl SF1 v_type=G type=F  num_elts=128 alias=<%3,0>\n" \
    ".decl SF2 v_type=G type=F  num_elts=128 alias=<%4,0>\n" \
    ".decl SF3 v_type=G type=F  num_elts=128 alias=<%5,0>\n" \
    ".decl SCF v_type=G type=F  num_elts=16  alias=<%6,0>\n" \
    ".decl NMX v_type=G type=F  num_elts=16  alias=<%7,0>\n" \
    ".decl A0  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A1  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A2  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A3  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A4  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A5  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A6  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl A7  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E0  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E1  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E2  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E3  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E4  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E5  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E6  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E7  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E8  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E9  v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E10 v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl E11 v_type=G type=F  num_elts=16  align=GRF\n" \
    ".decl H0  v_type=G type=HF num_elts=32  align=GRF\n" \
    ".decl H1  v_type=G type=HF num_elts=32  align=GRF\n" \
    ".decl H2  v_type=G type=HF num_elts=32  align=GRF\n" \
    ".decl H3  v_type=G type=HF num_elts=32  align=GRF\n" \
    "mad (M1_NM,16) A0(0,0)<1> SF0(0,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,0)<0;1,0>\n" \
    "mad (M1_NM,16) A1(0,0)<1> SF1(0,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,0)<0;1,0>\n" \
    "mad (M1_NM,16) A2(0,0)<1> SF0(1,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,1)<0;1,0>\n" \
    "mad (M1_NM,16) A3(0,0)<1> SF1(1,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,1)<0;1,0>\n" \
    "mad (M1_NM,16) A4(0,0)<1> SF0(2,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,2)<0;1,0>\n" \
    "exp (M1_NM,16) E0(0,0)<1> A0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A5(0,0)<1> SF1(2,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,2)<0;1,0>\n" \
    "exp (M1_NM,16) E1(0,0)<1> A1(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A6(0,0)<1> SF0(3,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,3)<0;1,0>\n" \
    "exp (M1_NM,16) E2(0,0)<1> A2(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A7(0,0)<1> SF1(3,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,3)<0;1,0>\n" \
    "exp (M1_NM,16) E3(0,0)<1> A3(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A0(0,0)<1> SF0(4,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,4)<0;1,0>\n" \
    "exp (M1_NM,16) E4(0,0)<1> A4(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A1(0,0)<1> SF1(4,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,4)<0;1,0>\n" \
    "exp (M1_NM,16) E5(0,0)<1> A5(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A2(0,0)<1> SF0(5,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,5)<0;1,0>\n" \
    "exp (M1_NM,16) E6(0,0)<1> A6(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A3(0,0)<1> SF1(5,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,5)<0;1,0>\n" \
    "exp (M1_NM,16) E7(0,0)<1> A7(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A4(0,0)<1> SF0(6,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,6)<0;1,0>\n" \
    "exp (M1_NM,16) E8(0,0)<1> A0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A5(0,0)<1> SF1(6,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,6)<0;1,0>\n" \
    "exp (M1_NM,16) E9(0,0)<1> A1(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,0)<1> E0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A6(0,0)<1> SF0(7,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,7)<0;1,0>\n" \
    "exp (M1_NM,16) E10(0,0)<1> A2(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,16)<1> E1(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A7(0,0)<1> SF1(7,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,7)<0;1,0>\n" \
    "exp (M1_NM,16) E11(0,0)<1> A3(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,0)<1> E2(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A0(0,0)<1> SF2(0,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,8)<0;1,0>\n" \
    "exp (M1_NM,16) E0(0,0)<1> A4(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,16)<1> E3(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(0,0)<1> H0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A1(0,0)<1> SF3(0,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,8)<0;1,0>\n" \
    "exp (M1_NM,16) E1(0,0)<1> A5(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,0)<1> E4(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A2(0,0)<1> SF2(1,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,9)<0;1,0>\n" \
    "exp (M1_NM,16) E2(0,0)<1> A6(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,16)<1> E5(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(0,32)<1> H1(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A3(0,0)<1> SF3(1,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,9)<0;1,0>\n" \
    "exp (M1_NM,16) E3(0,0)<1> A7(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,0)<1> E6(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A4(0,0)<1> SF2(2,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,10)<0;1,0>\n" \
    "exp (M1_NM,16) E4(0,0)<1> A0(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,16)<1> E7(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(1,0)<1> H2(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A5(0,0)<1> SF3(2,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,10)<0;1,0>\n" \
    "exp (M1_NM,16) E5(0,0)<1> A1(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,0)<1> E8(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A6(0,0)<1> SF2(3,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,11)<0;1,0>\n" \
    "exp (M1_NM,16) E6(0,0)<1> A2(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,16)<1> E9(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(1,32)<1> H3(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A7(0,0)<1> SF3(3,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,11)<0;1,0>\n" \
    "exp (M1_NM,16) E7(0,0)<1> A3(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,0)<1> E10(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A0(0,0)<1> SF2(4,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,12)<0;1,0>\n" \
    "exp (M1_NM,16) E8(0,0)<1> A4(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,16)<1> E11(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(2,0)<1> H0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A1(0,0)<1> SF3(4,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,12)<0;1,0>\n" \
    "exp (M1_NM,16) E9(0,0)<1> A5(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,0)<1> E0(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A2(0,0)<1> SF2(5,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,13)<0;1,0>\n" \
    "exp (M1_NM,16) E10(0,0)<1> A6(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,16)<1> E1(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(2,32)<1> H1(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A3(0,0)<1> SF3(5,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,13)<0;1,0>\n" \
    "exp (M1_NM,16) E11(0,0)<1> A7(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,0)<1> E2(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A4(0,0)<1> SF2(6,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,14)<0;1,0>\n" \
    "exp (M1_NM,16) E0(0,0)<1> A0(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,16)<1> E3(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(3,0)<1> H2(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A5(0,0)<1> SF3(6,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,14)<0;1,0>\n" \
    "exp (M1_NM,16) E1(0,0)<1> A1(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,0)<1> E4(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A6(0,0)<1> SF2(7,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,15)<0;1,0>\n" \
    "exp (M1_NM,16) E2(0,0)<1> A2(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,16)<1> E5(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB0(3,32)<1> H3(0,0)<1;1,0>\n" \
    "mad (M1_NM,16) A7(0,0)<1> SF3(7,0)<1;1,0> SCF(0,0)<0;1,0> NMX(0,15)<0;1,0>\n" \
    "exp (M1_NM,16) E3(0,0)<1> A3(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,0)<1> E6(0,0)<1;1,0>\n" \
    "exp (M1_NM,16) E4(0,0)<1> A4(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,16)<1> E7(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(0,0)<1> H0(0,0)<1;1,0>\n" \
    "exp (M1_NM,16) E5(0,0)<1> A5(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,0)<1> E8(0,0)<1;1,0>\n" \
    "exp (M1_NM,16) E6(0,0)<1> A6(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,16)<1> E9(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(0,32)<1> H1(0,0)<1;1,0>\n" \
    "exp (M1_NM,16) E7(0,0)<1> A7(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,0)<1> E10(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,16)<1> E11(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(1,0)<1> H2(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,0)<1> E0(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H0(0,16)<1> E1(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(1,32)<1> H3(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,0)<1> E2(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H1(0,16)<1> E3(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(2,0)<1> H0(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,0)<1> E4(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H2(0,16)<1> E5(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(2,32)<1> H1(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,0)<1> E6(0,0)<1;1,0>\n" \
    "mov (M1_NM,16) H3(0,16)<1> E7(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(3,0)<1> H2(0,0)<1;1,0>\n" \
    "fcvt (M1_NM,32) PB1(3,32)<1> H3(0,0)<1;1,0>\n" \
    "}\n" \
    : "=rw"(p0), "=rw"(p1) \
    : "rw"(s00), "rw"(s01), "rw"(s10), "rw"(s11), "rw"(sc), "rw"(neg_mx_vec))

template <bool IsE4M3, class KDVec, class VAVec>
CUTE_DEVICE
void
feb_ring32_exp_cvt_fp8(KDVec const& s00, KDVec const& s01, KDVec const& s10, KDVec const& s11,
                       VAVec& p0, VAVec& p1, float sc, float const& neg_mx_vec)
{
#if defined(__SYCL_DEVICE_ONLY__) && INTEL_TARGET_XE35
  if constexpr (IsE4M3) {
    CUTLASS_FMHA_FEB_FP8_ASM("B");
  } else {
    CUTLASS_FMHA_FEB_FP8_ASM("UB");
  }
#else
  (void)s00; (void)s01; (void)s10; (void)s11; (void)p0; (void)p1; (void)sc; (void)neg_mx_vec;
#endif
}

#undef CUTLASS_FMHA_FEB_FP8_ASM

// 2-accumulator, 4-DPAS XMX row sum of a 16x64 FP8 P tile (2 m-atoms x 2 k-slices of 8x32).
// DPAS_T is "hf8" with ONE_HEX "0x38383838:ud" (e4m3 1.0), or "bf8" with "0x3C3C3C3C:ud" (e5m2 1.0).
#define CUTLASS_FMHA_FP8_ROWSUM16X64_ASM(DPAS_T, ONE_HEX) \
  asm("{\n" \
    ".decl Y   v_type=G type=F  num_elts=16  alias=<%0,0>\n" \
    ".decl A00 v_type=G type=UD num_elts=64  alias=<%1,0>\n" \
    ".decl A10 v_type=G type=UD num_elts=64  alias=<%2,0>\n" \
    ".decl A01 v_type=G type=UD num_elts=64  alias=<%3,0>\n" \
    ".decl A11 v_type=G type=UD num_elts=64  alias=<%4,0>\n" \
    ".decl BO  v_type=G type=UD num_elts=128 align=wordx32\n" \
    ".decl D0  v_type=G type=F  num_elts=128 align=wordx32\n" \
    ".decl D1  v_type=G type=F  num_elts=128 align=wordx32\n" \
    "mov (M1_NM,32) BO(0,0)<1> " ONE_HEX "\n" \
    "mov (M1_NM,32) BO(2,0)<1> " ONE_HEX "\n" \
    "mov (M1_NM,32) BO(4,0)<1> " ONE_HEX "\n" \
    "mov (M1_NM,32) BO(6,0)<1> " ONE_HEX "\n" \
    "dpas." DPAS_T "." DPAS_T ".8.8 (M1,16) D0.0 %%null.0 BO.0 A00(0,0)\n" \
    "dpas." DPAS_T "." DPAS_T ".8.8 (M1,16) D1.0 %%null.0 BO.0 A10(0,0)\n" \
    "dpas." DPAS_T "." DPAS_T ".8.8 (M1,16) D0.0 D0.0    BO.0 A01(0,0)\n" \
    "dpas." DPAS_T "." DPAS_T ".8.8 (M1,16) D1.0 D1.0    BO.0 A11(0,0)\n" \
    "mov (M1_NM,2) Y(0,0)<1>  D0(0,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,2)<1>  D0(2,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,4)<1>  D0(4,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,6)<1>  D0(6,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,8)<1>  D1(0,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,10)<1> D1(2,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,12)<1> D1(4,0)<16;1,0>\n" \
    "mov (M1_NM,2) Y(0,14)<1> D1(6,0)<16;1,0>\n" \
    "}\n" \
    : "=rw"(y) \
    : "rw"(a00), "rw"(a10), "rw"(a01), "rw"(a11))

template <bool IsE4M3, class VAVec>
CUTE_DEVICE
void
dpas_fp8_rowsum_16x64(VAVec const& a00, VAVec const& a10, VAVec const& a01, VAVec const& a11,
                      float& y)
{
#if defined(__SYCL_DEVICE_ONLY__) && INTEL_TARGET_XE35
  if constexpr (IsE4M3) {
    CUTLASS_FMHA_FP8_ROWSUM16X64_ASM("hf8", "0x38383838:ud");
  } else {
    CUTLASS_FMHA_FP8_ROWSUM16X64_ASM("bf8", "0x3C3C3C3C:ud");
  }
#else
  (void)a00; (void)a10; (void)a01; (void)a11;
  y = 0.0f;
#endif
}

#undef CUTLASS_FMHA_FP8_ROWSUM16X64_ASM

} // namespace MHA_NAMESPACE::collective::detail
