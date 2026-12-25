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
    \brief Xe3p (CRI) monolithic 505-GRF 0-SLM 0-BC inline vISA BF16 32Q x 32K
    prefill kernel + Level Zero Xe3p zebin acc0..7 EMVEC32 pass (100% native math.exp).

    Algorithm overview (one subgroup owns 32 Q rows x 128 head-dim):
      - Prologue : Load resident Q (32x128) into Q_0..3_0..7, zero O/R_DEN, init V_M.
      - Tile 0   : Prime 4-stage KV prefetch, compute Tile 0 QK^T, estimate global max + 32.0f
                   headroom. If (max + 32 - min) > 96.0f, jump directly to Loop 2.
      - Loop 1   : Unmasked fast path using fixed scalar max V_M0(0,0), 4-slot EMVEC32 native
                   math.exp pipeline (patched to acc0..7), 3-acc XMX rowsum, unbroken 16-DPAS
                   PV stages, and an out-of-line overflow guard every 16 tiles (R_DEN > 1e20f
                   or NaN/Inf wipes O and restarts in Loop 2).
      - Loop 2   : Exact per-row online-softmax loop for causal/K-remainder masked tiles and
                   any overflow/spread fallback from Loop 1.
      - Epilogue : Normalize O by 1 / R_DEN (0 for empty rows), convert to BF16, block2D store.

    Register map (split blocks, 482 GRFs total + 11 GRFs softmax/tmp + 6-7 GRFs payloads = 0 B spill):
      - O_0..3_BUF  : 4 x 64 GRFs = 256 GRFs  (FP32 output accumulators, 32Q x 128D)
      - Q_BLK0..3   : 4 x 32 GRFs = 128 GRFs  (BF16/FP16 resident Q tile, 32Q x 128D)
      - BIG         : 1568 UD     =  98 GRFs  (shared scratch arena, mod-16 bank-conflict-free):
          * S_0..3_0..1 : BIG[   0 .. 4096)  64 GRFs  (FP32 QK^T scores, 32Q x 32K)
          * P_0..3_0..1 : BIG[  64 .. 2112)  32 GRFs  (16-bit softmax P, aliases S + 1 GRF)
          * VB1 / RS_*  : BIG[2176 .. 4224)  32 GRFs  (V ping-pong buf 1; reused by 3-acc XMX rowsum)
          * KB0..1 / VB0: BIG[4224 .. 6272)  32 GRFs  (K ping-pong buffers; reused by V buf 0)
          * STG_BF0..3  : BIG[   0 .. 2048)  32 GRFs  (epilogue BF16 store staging, aliases S)

    Inline asm operand bindings:
      %0 = pl_k.payload    %1 = pl_v.payload    %2 = pl_pfk.payload   %3 = pl_pfv.payload
      %4 = pl_q.payload    %5 = hot_in (see HOT ABI in mha_xe35_mono_common.hpp)
      %6 = pt_in (PagedKV only; see PT ABI in mha_xe35_mono_common.hpp)

    Hex literal reference used in vISA:
      0xF149F2CA:f = -1.0e30f    (uninitialized row-max sentinel)
      0xE0A8652B:f = -9.7073e19f (uninitialized sentinel comparison threshold)
      0x60AD78EC:f =  1.0e20f    (Loop 1 denominator overflow guard threshold)
      0x42000000:f =  32.0f      (Tile 0 global-max headroom bias)
      0x42C00000:f =  96.0f      (Tile 0 max-spread fallback threshold)
      0xFF800000:f = -inf        (causal / K-remainder mask fill)
      0x3F803F80:ud = {1.0bf16, 1.0bf16} (XMX rowsum B operand)
      0x0000070F:ud = Block2D store descriptor (width-1=15, height-1=7, count-1=0 -> 16x8 d32)
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cute/tensor.hpp>
#include <cute/util/xe_2d_payload.hpp>
#include "utils/mha_xe35_mono_common.hpp"
#include "utils/mha_xe35_zebin_patch.hpp"
#include "utils/mha_xe35_f16_mono_macros.hpp"

#include <cstdint>
#include <vector>

namespace MHA_NAMESPACE::device {

// =================================================================================================
// Modular Composable vISA Building Blocks for Xe35Bf16MonoKernel (32Q x 32K, hdim128)
// Shared QK/PV/EMVEC-step/Epilogue/PagedKV macros come from mha_xe35_f16_mono_macros.hpp.
// All internal macros are #undef'd immediately after Xe35Bf16MonoKernel.
// =================================================================================================

#define CUTLASS_BF16_DECL_Q_BLK(B, K0, K1) \
      ".decl Q_BLK" #B " v_type=G type=UD num_elts=512 align=wordx32\n" \
      ".decl Q_0_" #K0 "   v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",0>\n" \
      ".decl Q_0_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1024>\n" \
      ".decl Q_1_" #K0 "   v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",256>\n" \
      ".decl Q_1_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1280>\n" \
      ".decl Q_2_" #K0 "   v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",512>\n" \
      ".decl Q_2_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1536>\n" \
      ".decl Q_3_" #K0 "   v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",768>\n" \
      ".decl Q_3_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1792>\n"

#define CUTLASS_BF16_DECL_S_ROW(M, A0, A1) \
      ".decl S_" #M "_0 v_type=G type=F num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl S_" #M "_1 v_type=G type=F num_elts=128 alias=<BIG," #A1 ">\n"

#define CUTLASS_BF16_DECL_P_ROW(M, A0, A1, P_TYPE) \
      ".decl P_" #M "_0    v_type=G type=UD num_elts=64  alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_0_BF v_type=G type=" P_TYPE " num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_1    v_type=G type=UD num_elts=64  alias=<BIG," #A1 ">\n" \
      ".decl P_" #M "_1_BF v_type=G type=" P_TYPE " num_elts=128 alias=<BIG," #A1 ">\n"

#define CUTLASS_BF16_DECL_PAGED_0 ""
#define CUTLASS_BF16_DECL_PAGED_1 \
      ".decl PT_D   v_type=G type=D  num_elts=16   alias=<%6,0>\n" \
      ".decl PT_Q   v_type=G type=UQ num_elts=8    alias=<%6,0>\n"

#define CUTLASS_BF16_DECL_ALL(PT_DECLS, P_TYPE) \
      ".decl BIG    v_type=G type=UD num_elts=1568 align=wordx32\n" \
      ".decl HOT    v_type=G type=UD num_elts=16   alias=<%5,0>\n" \
      ".decl HOT_D  v_type=G type=D  num_elts=16   alias=<%5,0>\n" \
      ".decl HOT_F  v_type=G type=F  num_elts=16   alias=<%5,0>\n" \
      ".decl HOT_Q  v_type=G type=UQ num_elts=8    alias=<%5,0>\n" \
      PT_DECLS \
      ".decl V_M0   v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl V_M1   v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_DEN0 v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_DEN1 v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_BS0  v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_BS1  v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl AA_0 v_type=G type=F num_elts=32 align=wordx32\n" \
      ".decl AA_1 v_type=G type=F num_elts=32 align=wordx32\n" \
      ".decl AA_2 v_type=G type=F num_elts=32 align=wordx32\n" \
      ".decl AA_3 v_type=G type=F num_elts=32 align=wordx32\n" \
      ".decl VTA_Q  v_type=G type=UQ num_elts=16   alias=<AA_0,0>\n" \
      ".decl VTA_D  v_type=G type=D  num_elts=32   alias=<AA_0,0>\n" \
      ".decl VTA_F  v_type=G type=F  num_elts=16   alias=<AA_0,0>\n" \
      ".decl VTB_F  v_type=G type=F  num_elts=16   alias=<AA_1,0>\n" \
      ".decl VT0    v_type=G type=F  num_elts=16   alias=<AA_2,0>\n" \
      ".decl VT0_D  v_type=G type=D  num_elts=16   alias=<AA_2,0>\n" \
      ".decl VT0_UD v_type=G type=UD num_elts=16   alias=<AA_2,0>\n" \
      ".decl VT1    v_type=G type=F  num_elts=16   alias=<AA_3,0>\n" \
      ".decl VT1_D  v_type=G type=D  num_elts=16   alias=<AA_3,0>\n" \
      ".decl VT1_UD v_type=G type=UD num_elts=16   alias=<AA_3,0>\n" \
      ".decl P_NEXT v_type=P num_elts=1\n" \
      ".decl P_LP   v_type=P num_elts=1\n" \
      ".decl P_OV   v_type=P num_elts=16\n" \
      ".decl P_ZERO v_type=P num_elts=16\n" \
      ".decl TPM    v_type=P num_elts=16\n" \
      CUTLASS_F16_DECL_O_ROW(0, O_0_BUF) \
      CUTLASS_F16_DECL_O_ROW(1, O_1_BUF) \
      CUTLASS_F16_DECL_O_ROW(2, O_2_BUF) \
      CUTLASS_F16_DECL_O_ROW(3, O_3_BUF) \
      CUTLASS_BF16_DECL_Q_BLK(0, 0, 1) \
      CUTLASS_BF16_DECL_Q_BLK(1, 2, 3) \
      CUTLASS_BF16_DECL_Q_BLK(2, 4, 5) \
      CUTLASS_BF16_DECL_Q_BLK(3, 6, 7) \
      CUTLASS_BF16_DECL_S_ROW(0,    0,  512) \
      CUTLASS_BF16_DECL_S_ROW(1, 1024, 1536) \
      CUTLASS_BF16_DECL_S_ROW(2, 2048, 2560) \
      CUTLASS_BF16_DECL_S_ROW(3, 3072, 3584) \
      CUTLASS_BF16_DECL_P_ROW(0,   64,  320, P_TYPE) \
      CUTLASS_BF16_DECL_P_ROW(1,  576,  832, P_TYPE) \
      CUTLASS_BF16_DECL_P_ROW(2, 1088, 1344, P_TYPE) \
      CUTLASS_BF16_DECL_P_ROW(3, 1600, 1856, P_TYPE) \
      ".decl VB1 v_type=G type=UD num_elts=512 alias=<BIG,2176>\n" \
      ".decl VB1_0_0 v_type=G type=UD num_elts=128 alias=<BIG,2176>\n" \
      ".decl VB1_0_1 v_type=G type=UD num_elts=128 alias=<BIG,2688>\n" \
      ".decl VB1_1_0 v_type=G type=UD num_elts=128 alias=<BIG,3200>\n" \
      ".decl VB1_1_1 v_type=G type=UD num_elts=128 alias=<BIG,3712>\n" \
      ".decl RS_BO v_type=G type=UD num_elts=128 alias=<BIG,2176>\n" \
      ".decl RS_D0 v_type=G type=F  num_elts=128 alias=<BIG,2688>\n" \
      ".decl RS_D1 v_type=G type=F  num_elts=128 alias=<BIG,3200>\n" \
      ".decl RS_D2 v_type=G type=F  num_elts=128 alias=<BIG,3712>\n" \
      ".decl KB0 v_type=G type=UD num_elts=256 alias=<BIG,4224>\n" \
      ".decl KB1 v_type=G type=UD num_elts=256 alias=<BIG,5248>\n" \
      ".decl KB0_0 v_type=G type=UD num_elts=128 alias=<BIG,4224>\n" \
      ".decl KB0_1 v_type=G type=UD num_elts=128 alias=<BIG,4736>\n" \
      ".decl KB1_0 v_type=G type=UD num_elts=128 alias=<BIG,5248>\n" \
      ".decl KB1_1 v_type=G type=UD num_elts=128 alias=<BIG,5760>\n" \
      ".decl VB0 v_type=G type=UD num_elts=512 alias=<BIG,4224>\n" \
      ".decl VB0_0_0 v_type=G type=UD num_elts=128 alias=<BIG,4224>\n" \
      ".decl VB0_0_1 v_type=G type=UD num_elts=128 alias=<BIG,4736>\n" \
      ".decl VB0_1_0 v_type=G type=UD num_elts=128 alias=<BIG,5248>\n" \
      ".decl VB0_1_1 v_type=G type=UD num_elts=128 alias=<BIG,5760>\n" \
      CUTLASS_F16_DECL_STG(0,    0) \
      CUTLASS_F16_DECL_STG(1,  512) \
      CUTLASS_F16_DECL_STG(2, 1024) \
      CUTLASS_F16_DECL_STG(3, 1536) \
      ".decl PLK_Q  v_type=G type=UQ num_elts=8  alias=<%0,0>\n" \
      ".decl PLK_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n" \
      ".decl PLK_Y  v_type=G type=D  num_elts=1  alias=<%0,24>\n" \
      ".decl PLV_H  v_type=G type=D  num_elts=1  alias=<%1,12>\n" \
      ".decl PLV_Y  v_type=G type=D  num_elts=1  alias=<%1,24>\n" \
      ".decl PFK_Y  v_type=G type=D  num_elts=1  alias=<%2,24>\n" \
      ".decl PFV_Y  v_type=G type=D  num_elts=1  alias=<%3,24>\n"

// Zero-initialize all 256 GRFs of O_0..3_0..7 and reset online-softmax state (prologue & overflow restart).
#define CUTLASS_BF16_RESET_STATE() \
      CUTLASS_F16_ZERO_O_ROW(0) CUTLASS_F16_ZERO_O_ROW(1) \
      CUTLASS_F16_ZERO_O_ROW(2) CUTLASS_F16_ZERO_O_ROW(3) \
      "mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) R_DEN1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1>   0xF149F2CA:f\n" \
      "mov (M1_NM, 16) V_M1(0,0)<1>   0xF149F2CA:f\n" \
      "mov (M1_NM, 1)  HOT_D(0,10)<1> 0:d\n"

// Horizontal row-wise max across 32 columns for one Q row -> DST(0, IDX).
#define CUTLASS_BF16_ROWMAX_1(M, R, DST, IDX) \
      "max (M1_NM, 16) VT0(0,0)<1> S_" #M "_0(" #R ",0)<1;1,0> S_" #M "_1(" #R ",0)<1;1,0>\n" \
      "max (M1_NM, 8)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,8)<1;1,0>\n" \
      "max (M1_NM, 4)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,4)<1;1,0>\n" \
      "max (M1_NM, 2)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,2)<1;1,0>\n" \
      "max (M1_NM, 1)  " #DST "(0," #IDX ")<1> VT0(0,0)<0;1,0> VT0(0,1)<0;1,0>\n"

#define CUTLASS_BF16_ROWMAX_8(M, DST, I0, I1, I2, I3, I4, I5, I6, I7) \
      CUTLASS_BF16_ROWMAX_1(M, 0, DST, I0) CUTLASS_BF16_ROWMAX_1(M, 1, DST, I1) \
      CUTLASS_BF16_ROWMAX_1(M, 2, DST, I2) CUTLASS_BF16_ROWMAX_1(M, 3, DST, I3) \
      CUTLASS_BF16_ROWMAX_1(M, 4, DST, I4) CUTLASS_BF16_ROWMAX_1(M, 5, DST, I5) \
      CUTLASS_BF16_ROWMAX_1(M, 6, DST, I6) CUTLASS_BF16_ROWMAX_1(M, 7, DST, I7)

#define CUTLASS_BF16_ROWMAX_32_SCALED() \
      CUTLASS_BF16_ROWMAX_8(0, VTA_F, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_ROWMAX_8(1, VTA_F, 8, 9, 10, 11, 12, 13, 14, 15) \
      "mul (M1_NM, 16) VTA_F(0,0)<1> VTA_F(0,0)<1;1,0> HOT_F(0,1)<0;1,0>\n" \
      CUTLASS_BF16_ROWMAX_8(2, VTB_F, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_ROWMAX_8(3, VTB_F, 8, 9, 10, 11, 12, 13, 14, 15) \
      "mul (M1_NM, 16) VTB_F(0,0)<1> VTB_F(0,0)<1;1,0> HOT_F(0,1)<0;1,0>\n"

// Replace OOB query rowmaxes (q0 + r >= seq_len_qo) with row 0's valid rowmax so dead OOB rows
// never distort Tile 0 global max/min spread and trigger false Loop 2 fallbacks.
#define CUTLASS_BF16_MASK_OOB_ROWMAX() \
      "mov (M1_NM, 8)  VT0_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8)  VT0_D(0,8)<1> VT0_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> HOT_D(0,8)<0;1,0> (-)HOT_D(0,9)<0;1,0>\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VT0_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VTA_F(0,0)<1> VTA_F(0,0)<0;1,0>\n" \
      "add (M1_NM, 16) VT0_D(0,0)<1> VT0_D(0,0)<1;1,0> 16:d\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VT0_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VTB_F(0,0)<1> VTA_F(0,0)<0;1,0>\n"

// Reduce 32 row maxima (VTA_F, VTB_F) to a scalar in REG(0,0) via OP (max or min).
#define CUTLASS_BF16_REDUCE32(OP, REG) \
      #OP " (M1_NM, 16) " #REG "(0,0)<1> VTA_F(0,0)<1;1,0> VTB_F(0,0)<1;1,0>\n" \
      #OP " (M1_NM, 8)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,8)<1;1,0>\n" \
      #OP " (M1_NM, 4)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,4)<1;1,0>\n" \
      #OP " (M1_NM, 2)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,2)<1;1,0>\n" \
      #OP " (M1_NM, 1)  " #REG "(0,0)<1> " #REG "(0,0)<0;1,0> " #REG "(0,1)<0;1,0>\n"

// Full 32-step Loop 1 EMVEC32 pipeline (scalar max) with mid-stream VB0 load + KV prefetch hook.
#define CUTLASS_BF16_EMVEC32_LOOP1_SCALAR(MID_PF_HOOK) \
      "mad (M1_NM, 32) AA_0(0,0)<1> S_0_0(0,0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_0(0,0)<1> AA_0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) AA_0(1,0)<1> AA_0(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mad (M1_NM, 32) AA_1(0,0)<1> S_0_0(2,0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_1(0,0)<1> AA_1(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) AA_1(1,0)<1> AA_1(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mad (M1_NM, 32) AA_2(0,0)<1> S_0_0(4,0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_0_0_BF(0,0)<1>  AA_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_0_0_BF(0,16)<1> AA_0(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_2(0,0)<1> AA_2(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) AA_2(1,0)<1> AA_2(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mad (M1_NM, 32) AA_3(0,0)<1> S_0_0(6,0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_0_0_BF(1,0)<1>  AA_1(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_0_0_BF(1,16)<1> AA_1(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_0_1, 0, 2, P_0_0_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_0_1, 2, 3, P_0_0_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_0_1, 4, 0, P_0_1_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_0_1, 6, 1, P_0_1_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_1_0, 0, 2, P_0_1_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_1_0, 2, 3, P_0_1_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_1_0, 4, 0, P_1_0_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_1_0, 6, 1, P_1_0_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_1_1, 0, 2, P_1_0_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_1_1, 2, 3, P_1_0_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_1_1, 4, 0, P_1_1_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_1_1, 6, 1, P_1_1_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_2_0, 0, 2, P_1_1_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_2_0, 2, 3, P_1_1_BF, 3) \
      MID_PF_HOOK \
      "fence_sw\n" \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_2_0, 4, 0, P_2_0_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_2_0, 6, 1, P_2_0_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_2_1, 0, 2, P_2_0_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_2_1, 2, 3, P_2_0_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_2_1, 4, 0, P_2_1_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_2_1, 6, 1, P_2_1_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_3_0, 0, 2, P_2_1_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_3_0, 2, 3, P_2_1_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_3_0, 4, 0, P_3_0_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_3_0, 6, 1, P_3_0_BF, 1) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(3, 0, S_3_1, 0, 2, P_3_0_BF, 2) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(0, 1, S_3_1, 2, 3, P_3_0_BF, 3) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(1, 2, S_3_1, 4, 0, P_3_1_BF, 0) \
      CUTLASS_F16_EMVEC_STEP_SCALAR(2, 3, S_3_1, 6, 1, P_3_1_BF, 1) \
      "exp (M1_NM, 16) AA_3(0,0)<1> AA_3(0,0)<1;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_3(1,0)<1> AA_3(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_3_1_BF(2,0)<1>  AA_2(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_3_1_BF(2,16)<1> AA_2(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_3_1_BF(3,0)<1>  AA_3(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_3_1_BF(3,16)<1> AA_3(1,0)<1;1,0>\n"

// 3-accumulator, 8-DPAS XMX rowsum of 16-bit P (32x32) reusing idle VB1 GRFs.
#define CUTLASS_BF16_XMX_ROWSUM_32x32(DPAS_T, RS_ONE_HEX) \
      "mov (M1_NM, 32) RS_BO(0,0)<1> " RS_ONE_HEX "\n" \
      "mov (M1_NM, 32) RS_BO(2,0)<1> " RS_ONE_HEX "\n" \
      "mov (M1_NM, 32) RS_BO(4,0)<1> " RS_ONE_HEX "\n" \
      "mov (M1_NM, 32) RS_BO(6,0)<1> " RS_ONE_HEX "\n" \
      "fence_sw\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D0.0 %%null.0 RS_BO.0 P_0_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D0.0 RS_D0.0  RS_BO.0 P_0_1(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D1.0 %%null.0 RS_BO.0 P_1_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D1.0 RS_D1.0  RS_BO.0 P_1_1(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D2.0 %%null.0 RS_BO.0 P_2_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D2.0 RS_D2.0  RS_BO.0 P_2_1(0,0)\n" \
      "mov (M1_NM, 2) R_BS0(0,0)<1> RS_D0(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,2)<1> RS_D0(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,4)<1> RS_D0(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,6)<1> RS_D0(6,0)<16;1,0>\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D0.0 %%null.0 RS_BO.0 P_3_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) RS_D0.0 RS_D0.0  RS_BO.0 P_3_1(0,0)\n" \
      "mov (M1_NM, 2) R_BS0(0,8)<1> RS_D1(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,10)<1> RS_D1(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,12)<1> RS_D1(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,14)<1> RS_D1(6,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,0)<1>   RS_D2(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,2)<1>   RS_D2(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,4)<1>   RS_D2(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,6)<1>   RS_D2(6,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,8)<1> RS_D0(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,10)<1> RS_D0(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,12)<1> RS_D0(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS1(0,14)<1> RS_D0(6,0)<16;1,0>\n"

#define CUTLASS_BF16_ACCUM_DEN() \
      "add (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> R_BS0(0,0)<1;1,0>\n" \
      "add (M1_NM, 16) R_DEN1(0,0)<1> R_DEN1(0,0)<1;1,0> R_BS1(0,0)<1;1,0>\n" \
      "add (M1_NM, 1)  HOT_D(0,10)<1> HOT_D(0,10)<0;1,0> 1:d\n"

// Fast 5-instruction Loop 1 overflow check (identical hot-loop footprint to base);
// jumps to TARGET (L_OV_VERIFY_*) where OOB query rows are masked before triggering restart.
#define CUTLASS_BF16_CHECK_OVERFLOW_FAST(TARGET) \
      "add (M1_NM, 16) VT0(0,0)<1> R_DEN0(0,0)<1;1,0> R_DEN1(0,0)<1;1,0>\n" \
      "cmp.le (M1_NM, 16) P_OV VT0(0,0)<1;1,0> 0x60AD78EC:f\n" \
      "(P_OV.all) sel (M1_NM, 16) VT1_UD(0,0)<1> 0x0:ud 0x1:ud\n" \
      "cmp.ne (M1_NM, 1) P_LP VT1_UD(0,0)<0;1,0> 0x0:ud\n" \
      "(P_LP) jmp (M1_NM, 1) " TARGET "\n"

// Cold OOB-masked overflow verification: only reached if some lane exceeded 1e20f/Inf/NaN.
// If only dead OOB rows (q0 + r >= seq_len_qo) overflowed, returns to RET_LBL; else restarts.
#define CUTLASS_BF16_VERIFY_OVERFLOW_OOB(LBL, RET_LBL) \
      "mov (M1_NM, 8)  VTA_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8)  VTA_D(0,8)<1> VTA_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> HOT_D(0,8)<0;1,0> (-)HOT_D(0,9)<0;1,0>\n" \
      "mov (M1_NM, 16) VT0(0,0)<1>   R_DEN0(0,0)<1;1,0>\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VTA_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) VTB_F(0,0)<1> R_DEN1(0,0)<1;1,0>\n" \
      "add (M1_NM, 16) VTA_D(0,0)<1> VTA_D(0,0)<1;1,0> 16:d\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VTA_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VTB_F(0,0)<1> 0x00000000:f\n" \
      "add (M1_NM, 16) VT0(0,0)<1>   VT0(0,0)<1;1,0> VTB_F(0,0)<1;1,0>\n" \
      "cmp.le (M1_NM, 16) P_OV VT0(0,0)<1;1,0> 0x60AD78EC:f\n" \
      "(P_OV.all) sel (M1_NM, 16) VT1_UD(0,0)<1> 0x0:ud 0x1:ud\n" \
      "cmp.eq (M1_NM, 1) P_LP VT1_UD(0,0)<0;1,0> 0x0:ud\n" \
      "(P_LP) jmp (M1_NM, 1) " RET_LBL "\n" \
      "jmp (M1_NM, 1) L_OV_RESTART" LBL "\n"

// Loop 2 causal + K-remainder masking over all 32 Q rows.
#define CUTLASS_BF16_MASK_ROW(M, R, Q_OFF) \
      "add (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,4)<0;1,0> " #Q_OFF ":d\n" \
      "min (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> HOT_D(0,5)<0;1,0>\n" \
      "cmp.gt (M1_NM, 16) TPM VTA_D(0,0)<1;1,0> VT0_D(0,0)<0;1,0>\n" \
      "(TPM) mov (M1_NM, 16) S_" #M "_0(" #R ",0)<1> 0xFF800000:f\n" \
      "cmp.gt (M1_NM, 16) TPM VTA_D(1,0)<1;1,0> VT0_D(0,0)<0;1,0>\n" \
      "(TPM) mov (M1_NM, 16) S_" #M "_1(" #R ",0)<1> 0xFF800000:f\n"

#define CUTLASS_BF16_MASK_ROW8(M, Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7) \
      CUTLASS_BF16_MASK_ROW(M, 0, Q0) CUTLASS_BF16_MASK_ROW(M, 1, Q1) \
      CUTLASS_BF16_MASK_ROW(M, 2, Q2) CUTLASS_BF16_MASK_ROW(M, 3, Q3) \
      CUTLASS_BF16_MASK_ROW(M, 4, Q4) CUTLASS_BF16_MASK_ROW(M, 5, Q5) \
      CUTLASS_BF16_MASK_ROW(M, 6, Q6) CUTLASS_BF16_MASK_ROW(M, 7, Q7)

#define CUTLASS_BF16_LOOP2_MASK_32() \
      "shl (M1_NM, 1) HOT_D(0,3)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "mov (M1_NM, 8) VTA_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8) VTA_D(0,8)<1> VTA_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 16) VTA_D(0,0)<1> VTA_D(0,0)<1;1,0> HOT_D(0,3)<0;1,0>\n" \
      "add (M1_NM, 16) VTA_D(1,0)<1> VTA_D(0,0)<1;1,0> 16:d\n" \
      CUTLASS_BF16_MASK_ROW8(0,  0,  1,  2,  3,  4,  5,  6,  7) \
      CUTLASS_BF16_MASK_ROW8(1,  8,  9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_MASK_ROW8(2, 16, 17, 18, 19, 20, 21, 22, 23) \
      CUTLASS_BF16_MASK_ROW8(3, 24, 25, 26, 27, 28, 29, 30, 31)

// Loop 2 exact per-row online-softmax O rescale for one 16-row half (M0 = rows 0..7, M1 = rows 8..15).
#define CUTLASS_BF16_LOOP2_RESCALE_HALF(M0, M1, V_M, R_DEN, V_BMAX) \
      "max (M1_NM, 16) VT0(0,0)<1> " #V_M "(0,0)<1;1,0> " #V_BMAX "(0,0)<1;1,0>\n" \
      "cmp.lt (M1_NM, 16) P_ZERO " #V_M "(0,0)<1;1,0> 0xE0A8652B:f\n" \
      "add (M1_NM, 16) VT1(0,0)<1> " #V_M "(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) " #V_M "(0,0)<1> VT0(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) " #R_DEN "(0,0)<1> " #R_DEN "(0,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
      CUTLASS_F16_RESCALE_O_ROW(M0, 0, VT1, 0) CUTLASS_F16_RESCALE_O_ROW(M0, 1, VT1, 1) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 2, VT1, 2) CUTLASS_F16_RESCALE_O_ROW(M0, 3, VT1, 3) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 4, VT1, 4) CUTLASS_F16_RESCALE_O_ROW(M0, 5, VT1, 5) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 6, VT1, 6) CUTLASS_F16_RESCALE_O_ROW(M0, 7, VT1, 7) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 0, VT1, 8) CUTLASS_F16_RESCALE_O_ROW(M1, 1, VT1, 9) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 2, VT1, 10) CUTLASS_F16_RESCALE_O_ROW(M1, 3, VT1, 11) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 4, VT1, 12) CUTLASS_F16_RESCALE_O_ROW(M1, 5, VT1, 13) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 6, VT1, 14) CUTLASS_F16_RESCALE_O_ROW(M1, 7, VT1, 15)

#define CUTLASS_BF16_EPILOGUE_STORE_O() \
      CUTLASS_F16_EPILOG_INIT_O_PAYLOAD() \
      CUTLASS_F16_EPILOG_INV_DEN(R_DEN0) \
      CUTLASS_F16_EPILOG_BAND(0,  0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_EPILOG_BAND(1,  8, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_EPILOG_INV_DEN(R_DEN1) \
      CUTLASS_F16_EPILOG_BAND(2, 16, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_EPILOG_BAND(3, 24, 8, 9, 10, 11, 12, 13, 14, 15)

// 4-stage KV prefetch prime for hdim128 (shared advance hooks come from mha_xe35_f16_mono_macros.hpp).
#define CUTLASS_BF16_PROLOG_PF_0(PF_DESC, PF_N, LBL) \
      CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) \
      CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N)

#define CUTLASS_BF16_PROLOG_PF_1(PF_DESC, PF_N, LBL) \
      CUTLASS_F16_PAGED_PF_IMM(0, PF_DESC, PF_N, LBL, 0, ".ca.ca") \
      CUTLASS_F16_PAGED_PF_IMM(1, PF_DESC, PF_N, LBL, 1, ".ca.ca") \
      CUTLASS_F16_PAGED_PF_IMM(2, PF_DESC, PF_N, LBL, 2, ".ca.ca") \
      CUTLASS_F16_PAGED_PF_IMM(3, PF_DESC, PF_N, LBL, 3, ".ca.ca") \
      "mov (M1_NM, 1) VTA_D(0,2)<1> 4:d\n" \
      CUTLASS_F16_PAGED_RESOLVE_TILE_ROW(LBL, 4, ".ca.ca") \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

// =================================================================================================
// Unified Monolithic 16-bit (BF16/FP16) Kernel Skeleton (Contig/Paged x 2/4/8/16/32 SG)
// =================================================================================================
#define CUTLASS_FMHA_XE35_F16_MONO_VISA(PF_DESC, PF_N, LBL, PAGED, DPAS_T, P_TYPE, RS_ONE_HEX, BIAS_HEX, SPREAD_HEX) \
      "{\n" \
      CUTLASS_BF16_DECL_ALL(CUTLASS_BF16_DECL_PAGED_##PAGED, P_TYPE) \
      /* Prologue: load resident Q (32x128) and zero O / online-softmax state */ \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK0:d16.2x16x32nn flat[%4+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK1:d16.2x16x32nn flat[%4+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK2:d16.2x16x32nn flat[%4+(64,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK3:d16.2x16x32nn flat[%4+(96,0)]\n" \
      CUTLASS_BF16_RESET_STATE() \
      "add (M1_NM, 1)  HOT_D(0,11)<1> HOT_D(0,0)<0;1,0> -1:d\n" \
      "cmp.le (M1_NM, 1) P_LP HOT_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      /* Prime 4-stage KV prefetch pipeline and compute Tile 0 QK^T + uniform headroom bias */ \
      CUTLASS_BF16_PROLOG_PF_##PAGED(PF_DESC, PF_N, LBL) \
      CUTLASS_F16_LOAD_K_INIT() \
      CUTLASS_F16_QK_GEMM_BODY(DPAS_T) \
      "fence_sw\n" \
      CUTLASS_BF16_ROWMAX_32_SCALED() \
      CUTLASS_BF16_MASK_OOB_ROWMAX() \
      /* Compute Tile 0 global max (+bias headroom) and spread; fall back to Loop 2 if spread exceeds threshold */ \
      CUTLASS_BF16_REDUCE32(max, VT0) \
      CUTLASS_BF16_REDUCE32(min, VT1) \
      "add (M1_NM, 1) VT0(0,0)<1> VT0(0,0)<0;1,0> " BIAS_HEX "\n" \
      "add (M1_NM, 1) VT1(0,0)<1> VT0(0,0)<0;1,0> (-)VT1(0,0)<0;1,0>\n" \
      "cmp.gt (M1_NM, 1) P_LP VT1(0,0)<0;1,0> " SPREAD_HEX "\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_AFTER_QK" LBL "\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1> VT0(0,0)<0;1,0>\n" \
      "mov (M1_NM, 16) V_M1(0,0)<1> VT0(0,0)<0;1,0>\n" \
      CUTLASS_F16_T0_ADV_K_##PAGED(LBL, ".ca.ca") \
      "fence_sw\n" \
      "jmp (M1_NM, 1) L_SM_ENTRY" LBL "\n" \
      /* Loop 1: Unmasked fast path (fixed scalar max V_M0, EMVEC32, 3-acc rowsum, unbroken PV) */ \
      "L_LOOP1_TOP" LBL ":\n" \
      CUTLASS_F16_QK_GEMM_BODY(DPAS_T) \
      CUTLASS_F16_LOOP1_ADV_K_##PAGED(LBL) \
      "fence_sw\n" \
      "L_SM_ENTRY" LBL ":\n" \
      "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
      CUTLASS_BF16_EMVEC32_LOOP1_SCALAR(CUTLASS_F16_MID_PF_##PAGED(PF_DESC, PF_N, LBL)) \
      CUTLASS_F16_END_SM_PF_##PAGED(LBL, 5) \
      "fence_sw\n" \
      CUTLASS_BF16_XMX_ROWSUM_32x32(DPAS_T, RS_ONE_HEX) \
      "fence_sw\n" \
      CUTLASS_F16_PV_GEMM_32x32( \
          CUTLASS_F16_ADV_V_##PAGED(), \
          CUTLASS_F16_RELOAD_PNEXT_##PAGED() \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(0,0)]\n" \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(0,16)]\n" \
          "fence_sw\n", DPAS_T) \
      "fence_sw\n" \
      CUTLASS_BF16_ACCUM_DEN() \
      "and (M1_NM, 1)  VT0_D(0,0)<1>  HOT_D(0,10)<0;1,0> 15:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VT0_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_OV_CHK" LBL "\n" \
      "L_OV_RET" LBL ":\n" \
      "(P_NEXT) jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
      /* Final overflow check on Loop 1 exit (covers unmasked_tiles < 16 or % 16 != 0) */ \
      CUTLASS_BF16_CHECK_OVERFLOW_FAST("L_OV_VEX" LBL) \
      "jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      /* Out-of-line every-16-tile overflow guard: if > 1e20f/inf/NaN, verify OOB then restart */ \
      "L_OV_CHK" LBL ":\n" \
      CUTLASS_BF16_CHECK_OVERFLOW_FAST("L_OV_VLP" LBL) \
      "jmp (M1_NM, 1) L_OV_RET" LBL "\n" \
      "L_OV_VLP" LBL ":\n" \
      CUTLASS_BF16_VERIFY_OVERFLOW_OOB(LBL, "L_OV_RET" LBL) \
      "L_OV_VEX" LBL ":\n" \
      CUTLASS_BF16_VERIFY_OVERFLOW_OOB(LBL, "L_LOOP2_CHECK" LBL) \
      "L_OV_RESTART" LBL ":\n" \
      CUTLASS_BF16_RESET_STATE() \
      "jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      CUTLASS_F16_OOL_PAGED_##PAGED(LBL, ".ca.ca") \
      /* Loop 2: Exact per-row online softmax (masked tail + overflow/spread fallback) */ \
      "L_LOOP2_CHECK" LBL ":\n" \
      "cmp.ge (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
      "L_LOOP2_TOP" LBL ":\n" \
      CUTLASS_F16_LOOP2_SET_KV_##PAGED(LBL, ".ca.ca") \
      CUTLASS_F16_LOAD_K_INIT() \
      CUTLASS_F16_QK_GEMM_BODY(DPAS_T) \
      "fence_sw\n" \
      "L_LOOP2_AFTER_QK" LBL ":\n" \
      CUTLASS_F16_LOOP2_SET_V_##PAGED(LBL, ".ca.ca") \
      CUTLASS_BF16_LOOP2_MASK_32() \
      "fence_sw\n" \
      CUTLASS_BF16_ROWMAX_32_SCALED() \
      CUTLASS_BF16_LOOP2_RESCALE_HALF(0, 1, V_M0, R_DEN0, VTA_F) \
      CUTLASS_BF16_LOOP2_RESCALE_HALF(2, 3, V_M1, R_DEN1, VTB_F) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[%1+(0,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_LOOP2_SM_BLK(0, 0, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(0, 1, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 0, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 1, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_LOOP2_SM_BLK(2, 0, V_M1, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(2, 1, V_M1, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(3, 0, V_M1, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_LOOP2_SM_BLK(3, 1, V_M1, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_XMX_ROWSUM_32x32(DPAS_T, RS_ONE_HEX) \
      "fence_sw\n" \
      CUTLASS_F16_PV_GEMM_32x32("", "", DPAS_T) \
      "fence_sw\n" \
      CUTLASS_BF16_ACCUM_DEN() \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      /* Epilogue: normalize O by descale_v * inv(R_DEN), convert to BF16, block-2D store */ \
      "L_EPILOG" LBL ":\n" \
      CUTLASS_BF16_EPILOGUE_STORE_O() \
      "}\n"

namespace detail {

// Executes one 32Q x 128D subgroup tile of the Xe35 BF16 monolithic vISA prefill body.
template <int NumSGs, bool PagedKV>
inline __attribute__((always_inline)) void xe35_bf16_mono_run_tile(
    Xe35Bf16MonoParams const& p,
    Xe35MonoSubgroupWork const& w) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  static_assert(NumSGs == 4 || NumSGs == 8 || NumSGs == 16 || NumSGs == 32,
                "xe35_bf16_mono_run_tile supports NumSGs in {4, 8, 16, 32}");
  auto const ptrs = xe35_mono_resolve_ptrs<128, PagedKV>(p, w);

  float sc = p.softmax_scale_log2;
  if (p.descale_q != nullptr) sc *= *p.descale_q;
  if (p.descale_k != nullptr) sc *= *p.descale_k;
  float const sv = (p.descale_v != nullptr) ? *p.descale_v : 1.0f;

  constexpr bool kWidePagedPf = PagedKV && (NumSGs >= 16);
  constexpr int pfW = kWidePagedPf ? 128 : 32;
  constexpr int pfH = kWidePagedPf ? (32 / NumSGs) : (32 / (NumSGs / 4));
  int const pf_col = kWidePagedPf ? 0 : ((w.sg_id & 3) * 32);
  int const pf_row = kWidePagedPf ? (w.sg_id * pfH) : ((w.sg_id >> 2) * pfH);

  int init_kv_y = 0;
  uint32_t pt_in = 0u;
  if constexpr (PagedKV) {
    auto const pk = xe35_mono_pack_paged_kv<5>(p, w, pf_row);
    init_kv_y = pk.init_kv_y;
    pt_in = pk.pt_in;
  }

  cute::intel::Block2D pl_k, pl_v, pl_pfk, pl_pfv, pl_q;
  pl_k.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, 16, 16, 1);
  pl_k.set_xy(0, init_kv_y);
  pl_v.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, 16, 32, 2);
  pl_v.set_xy(0, init_kv_y);
  pl_pfk.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, pfW, pfH, 1);
  pl_pfk.set_xy(pf_col, init_kv_y + pf_row);
  pl_pfv.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, pfW, pfH, 1);
  pl_pfv.set_xy(pf_col, init_kv_y + pf_row);
  pl_q.init(ptrs.q, 256, w.seq_len_qo, p.pitch_q_bytes, 16, 32, 2);
  pl_q.set_xy(0, w.q0);

  uint32_t const hot_in = xe35_mono_pack_hot<false>(w, p, ptrs.o, sc, sv);

#define CUTLASS_F16_PT_ARG_0
#define CUTLASS_F16_PT_ARG_1 , "rw"(pt_in)
#define CUTLASS_F16_ASM_BF(PF_DESC, LBL, PAGED) \
    asm volatile( \
        CUTLASS_FMHA_XE35_F16_MONO_VISA(PF_DESC, 1, "_bfm" LBL, PAGED, \
            "bf", "BF", "0x3F803F80:ud", "0x42000000:f", "0x42C00000:f") \
        :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload), \
           "rw.u"(pl_q.payload), "rw"(hot_in) CUTLASS_F16_PT_ARG_##PAGED \
        : "memory")
#define CUTLASS_F16_DISPATCH(NSG, PF_C, PF_P, TAG) \
  if constexpr (NumSGs == NSG && !PagedKV) { CUTLASS_F16_ASM_BF(PF_C, TAG "_c", 0); } \
  else if constexpr (NumSGs == NSG && PagedKV) { CUTLASS_F16_ASM_BF(PF_P, TAG "_p", 1); }

  CUTLASS_F16_DISPATCH(4,  "d16.32x32nn", "d16.32x32nn", "4")
  else CUTLASS_F16_DISPATCH(8,  "d16.32x16nn", "d16.32x16nn", "8")
  else CUTLASS_F16_DISPATCH(16, "d16.32x8nn",  "d16.128x2nn", "16")
  else CUTLASS_F16_DISPATCH(32, "d16.32x4nn",  "d16.128x1nn", "32")

#undef CUTLASS_F16_DISPATCH
#undef CUTLASS_F16_ASM_BF
#undef CUTLASS_F16_PT_ARG_1
#undef CUTLASS_F16_PT_ARG_0
#else
  (void)p; (void)w;
#endif
}

} // namespace detail

template <int NumSGs, bool PagedKV>
struct Xe35Bf16MonoKernel {
  static_assert(NumSGs == 4 || NumSGs == 8 || NumSGs == 16 || NumSGs == 32,
                "Xe35Bf16MonoKernel supports NumSGs in {4, 8, 16, 32}");
  Xe35Bf16MonoParams params;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    auto const w = detail::xe35_mono_compute_work<NumSGs, 32>(item, params);
    if (!w.valid) {
      return;
    }
    detail::xe35_bf16_mono_run_tile<NumSGs, PagedKV>(params, w);
#else
    (void)item;
#endif
  }
};

#undef CUTLASS_FMHA_XE35_F16_MONO_VISA
#undef CUTLASS_BF16_EMVEC32_LOOP1_SCALAR
#undef CUTLASS_BF16_MASK_OOB_ROWMAX
#undef CUTLASS_BF16_PROLOG_PF_1
#undef CUTLASS_BF16_PROLOG_PF_0
#undef CUTLASS_BF16_EPILOGUE_STORE_O
#undef CUTLASS_BF16_LOOP2_RESCALE_HALF
#undef CUTLASS_BF16_LOOP2_MASK_32
#undef CUTLASS_BF16_MASK_ROW8
#undef CUTLASS_BF16_MASK_ROW
#undef CUTLASS_BF16_VERIFY_OVERFLOW_OOB
#undef CUTLASS_BF16_CHECK_OVERFLOW_FAST
#undef CUTLASS_BF16_ACCUM_DEN
#undef CUTLASS_BF16_XMX_ROWSUM_32x32
#undef CUTLASS_BF16_REDUCE32
#undef CUTLASS_BF16_ROWMAX_32_SCALED
#undef CUTLASS_BF16_ROWMAX_8
#undef CUTLASS_BF16_ROWMAX_1
#undef CUTLASS_BF16_RESET_STATE
#undef CUTLASS_BF16_DECL_ALL
#undef CUTLASS_BF16_DECL_PAGED_1
#undef CUTLASS_BF16_DECL_PAGED_0
#undef CUTLASS_BF16_DECL_P_ROW
#undef CUTLASS_BF16_DECL_S_ROW
#undef CUTLASS_BF16_DECL_Q_BLK

#define CUTLASS_F16_MONO_MACROS_UNDEF
#include "utils/mha_xe35_f16_mono_macros.hpp"

namespace detail {

// Xe3p zebin pass for 16-bit (BF16/FP16) EMVEC (bit-exact):
//   - Retargets each Loop 1 block's Steps x mad(32) dst -> acc0,2,4,6 with explicit WAR SWSB.
//   - Retargets each block's (2*Steps) x math.exp(16) src0 -> acc0..7 while keeping dst = GRF AA_s
//     so the subsequent 2x mov(16):bf/hf reads GRF directly.
//   - Steps == 32 for hdim128 (32 Q-rows/SG); Steps == 16 for
//     hdim256 2-SG D-Split (16 Q-rows/SG).
template <int Steps = 32>
inline int xe35_patch_zebin_bf16_emvec(std::vector<uint8_t>& bin, char const* kernel_name) {
      static_assert(Steps == 16 || Steps == 32);
  int total_mads = 0;
  xe35_for_each_kernel_text_section(bin, kernel_name, 64, [&](uint8_t* p, size_t nbytes) {
    auto const offs = xe35_collect_isa_offsets(p, nbytes);
            std::array<Xe35EmvecStep, Steps> steps{};
            if (!xe35_match_emvec(p, nbytes, offs, steps)) return;
            for (size_t index = 0; index < steps.size(); ++index) {
                  auto const& step = steps[index];
                  uint32_t const acc = 2 * (index & 3);
      uint64_t lo = 0, hi = 0;
                  xe35_read_inst16(p, nbytes, offs[step.mad], lo, hi);
                  xe35_retarget_dst_acc(lo, hi, acc);
                  if (index >= 4 && xe35_is_swsb_regdist_only(xe35_swsb(lo))) {
                        lo = xe35_with_swsb(lo, index < 6 ? xe35_swsb_all(2) : xe35_swsb_math(4));
                  }
                  xe35_write_inst16(p, offs[step.mad], lo, hi);
                  for (uint32_t half = 0; half < 2; ++half) {
                        size_t const offset = offs[step.exp[half]];
                        xe35_read_inst16(p, nbytes, offset, lo, hi);
                        xe35_retarget_src0_acc(hi, acc + half);
                        xe35_write_hi(p, offset, hi);
      }
    }
            total_mads += int(steps.size());
  });
  return total_mads;
}

inline int xe35_patch_zebin_bf16_emvec32(std::vector<uint8_t>& bin, char const* kernel_name) {
  return xe35_patch_zebin_bf16_emvec<32>(bin, kernel_name);
}

inline int xe35_patch_zebin_bf16_emvec16(std::vector<uint8_t>& bin, char const* kernel_name) {
  return xe35_patch_zebin_bf16_emvec<16>(bin, kernel_name);
}

} // namespace detail

} // namespace MHA_NAMESPACE::device

#endif // INTEL_TARGET_XE35
