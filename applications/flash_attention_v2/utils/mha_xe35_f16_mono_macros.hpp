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
    \brief Internal shared inline-vISA macro building blocks for Xe3p 16-bit (BF16/FP16)
    monolithic prefill kernels (32Q x 32K x 128D per SG: hdim128 and 2-SG D-Split hdim256).

    Intentionally does NOT use `#pragma once`: include normally to define the `CUTLASS_F16_*`
    vISA macros, and re-include with `CUTLASS_F16_MONO_MACROS_UNDEF` defined to undefine them
    immediately after the kernel template so no internal macros leak out of public headers.
*/

#if !defined(CUTLASS_F16_MONO_MACROS_UNDEF)

// O accumulator row block (64 GRFs = 8 x 8-GRF tiles of 8Q x 16D FP32).
#define CUTLASS_F16_DECL_O_ROW_ALIGN(M, BUF_NAME, ALIGN) \
      ".decl " #BUF_NAME " v_type=G type=F num_elts=1024 align=" #ALIGN "\n" \
      ".decl O_" #M "_0 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",0>\n" \
      ".decl O_" #M "_1 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",512>\n" \
      ".decl O_" #M "_2 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",1024>\n" \
      ".decl O_" #M "_3 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",1536>\n" \
      ".decl O_" #M "_4 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",2048>\n" \
      ".decl O_" #M "_5 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",2560>\n" \
      ".decl O_" #M "_6 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",3072>\n" \
      ".decl O_" #M "_7 v_type=G type=F num_elts=128 alias=<" #BUF_NAME ",3584>\n"

#define CUTLASS_F16_DECL_O_ROW(M, BUF_NAME) CUTLASS_F16_DECL_O_ROW_ALIGN(M, BUF_NAME, GRFx2)

// Epilogue staging buffer (8 GRFs = 8Q x 32D BF16, aliases dead S region in BIG).
#define CUTLASS_F16_DECL_STG(I, A) \
      ".decl STG_BF" #I " v_type=G type=BF num_elts=256 alias=<BIG," #A ">\n" \
      ".decl STG_UD" #I " v_type=G type=UD num_elts=128 alias=<BIG," #A ">\n"

// Zero-initialize all 256 GRFs of O_0..3_0..7.
#define CUTLASS_F16_ZERO_O_COL(M, C) \
      "mov (M1_NM, 32) O_" #M "_" #C "(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(2,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(4,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(6,0)<1> 0x00000000:f\n"

#define CUTLASS_F16_ZERO_O_ROW(M) \
      CUTLASS_F16_ZERO_O_COL(M, 0) CUTLASS_F16_ZERO_O_COL(M, 1) \
      CUTLASS_F16_ZERO_O_COL(M, 2) CUTLASS_F16_ZERO_O_COL(M, 3) \
      CUTLASS_F16_ZERO_O_COL(M, 4) CUTLASS_F16_ZERO_O_COL(M, 5) \
      CUTLASS_F16_ZERO_O_COL(M, 6) CUTLASS_F16_ZERO_O_COL(M, 7)

// Load initial D=0..31 chunk of K (32K x 32D transposed) into KB0/KB1.
#define CUTLASS_F16_LOAD_K_INIT() \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(0,16)]\n" \
      "fence_sw\n"

// Ping-pong 64-DPAS QK^T GEMM (32Q x 32K x 128D = 128 B/DPAS).
#define CUTLASS_F16_QK_DPAS8_INIT(SC, KB, QA, QB, DPAS_T) \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_0_" #SC ".0 %%null.0 " #KB "_0.0 Q_0_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_1.0 Q_0_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_1_" #SC ".0 %%null.0 " #KB "_0.0 Q_1_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_1.0 Q_1_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_2_" #SC ".0 %%null.0 " #KB "_0.0 Q_2_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_1.0 Q_2_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_3_" #SC ".0 %%null.0 " #KB "_0.0 Q_3_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_1.0 Q_3_" #QB "(0,0)\n"

#define CUTLASS_F16_QK_DPAS8_ACC(SC, KB, QA, QB, DPAS_T) \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_0.0 Q_0_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_1.0 Q_0_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_0.0 Q_1_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_1.0 Q_1_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_0.0 Q_2_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_1.0 Q_2_" #QB "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_0.0 Q_3_" #QA "(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_1.0 Q_3_" #QB "(0,0)\n"

#define CUTLASS_F16_QK_GEMM_BODY(DPAS_T) \
      CUTLASS_F16_QK_DPAS8_INIT(0, KB0, 0, 1, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(16,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_INIT(1, KB1, 0, 1, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(16,16)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_ACC(0, KB0, 2, 3, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(32,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_ACC(1, KB1, 2, 3, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(32,16)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_ACC(0, KB0, 4, 5, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(48,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_ACC(1, KB1, 4, 5, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(48,16)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_QK_DPAS8_ACC(0, KB0, 6, 7, DPAS_T) \
      CUTLASS_F16_QK_DPAS8_ACC(1, KB1, 6, 7, DPAS_T)

// Loop 1 EMVEC32 steady-state step (scalar max, patched to acc0..7 by xe35_patch_zebin_bf16_emvec).
#define CUTLASS_F16_EMVEC_STEP_SCALAR(AE, AM, S_REG, S_ROW, AP, P_REG, P_ROW) \
      "exp (M1_NM, 16) AA_" #AE "(0,0)<1> AA_" #AE "(0,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mad (M1_NM, 32) AA_" #AM "(0,0)<1> " #S_REG "(" #S_ROW ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_" #AE "(1,0)<1> AA_" #AE "(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) " #P_REG "(" #P_ROW ",0)<1>  AA_" #AP "(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) " #P_REG "(" #P_ROW ",16)<1> AA_" #AP "(1,0)<1;1,0>\n" \
      "fence_sw\n"

// 64-DPAS PV GEMM (32Q x 32K x 128D = 128 B/DPAS).
#define CUTLASS_F16_PV_COL_ROWS(VB, VS, C, M0, M1, DPAS_T) \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) O_" #M0 "_" #C ".0 O_" #M0 "_" #C ".0 " #VB "_" #VS "_0.0 P_" #M0 "_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) O_" #M0 "_" #C ".0 O_" #M0 "_" #C ".0 " #VB "_" #VS "_1.0 P_" #M0 "_1(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) O_" #M1 "_" #C ".0 O_" #M1 "_" #C ".0 " #VB "_" #VS "_0.0 P_" #M1 "_0(0,0)\n" \
      "dpas." DPAS_T "." DPAS_T ".8.8 (M1, 16) O_" #M1 "_" #C ".0 O_" #M1 "_" #C ".0 " #VB "_" #VS "_1.0 P_" #M1 "_1(0,0)\n"

#define CUTLASS_F16_PV_COL(VB, VS, C, DPAS_T) \
      CUTLASS_F16_PV_COL_ROWS(VB, VS, C, 0, 1, DPAS_T) \
      CUTLASS_F16_PV_COL_ROWS(VB, VS, C, 2, 3, DPAS_T)

#define CUTLASS_F16_PV_STAGE(VB, C0, C1, DPAS_T) \
      CUTLASS_F16_PV_COL(VB, 0, C0, DPAS_T) CUTLASS_F16_PV_COL(VB, 1, C1, DPAS_T)

#define CUTLASS_F16_PV_GEMM_32x32(AFTER_VB1_96_HOOK, BEFORE_STAGE3_HOOK, DPAS_T) \
      CUTLASS_F16_PV_GEMM_32x32_IMPL(CUTLASS_F16_PV_STAGE(VB0, 0, 1, DPAS_T), \
                                    AFTER_VB1_96_HOOK, BEFORE_STAGE3_HOOK, DPAS_T)

#define CUTLASS_F16_PV_GEMM_32x32_IMPL(STAGE0, AFTER_VB1_96_HOOK, BEFORE_STAGE3_HOOK, DPAS_T) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB1:d16.2x16x32nt flat[PLV_UD+(32,0)]\n" \
      "fence_sw\n" \
      STAGE0 \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(64,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_PV_STAGE(VB1, 2, 3, DPAS_T) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB1:d16.2x16x32nt flat[PLV_UD+(96,0)]\n" \
      AFTER_VB1_96_HOOK \
      "fence_sw\n" \
      CUTLASS_F16_PV_STAGE(VB0, 4, 5, DPAS_T) \
      "fence_sw\n" \
      BEFORE_STAGE3_HOOK \
      CUTLASS_F16_PV_STAGE(VB1, 6, 7, DPAS_T)

// Exact per-row online-softmax O rescale for one Q row across 8 column chunks (128D).
#define CUTLASS_F16_RESCALE_O_ROW(M, R, SREG, IDX) \
      "mul (M1_NM, 16) O_" #M "_0(" #R ",0)<1> O_" #M "_0(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_1(" #R ",0)<1> O_" #M "_1(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_2(" #R ",0)<1> O_" #M "_2(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_3(" #R ",0)<1> O_" #M "_3(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_4(" #R ",0)<1> O_" #M "_4(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_5(" #R ",0)<1> O_" #M "_5(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_6(" #R ",0)<1> O_" #M "_6(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_7(" #R ",0)<1> O_" #M "_7(" #R ",0)<1;1,0> " #SREG "(0," #IDX ")<0;1,0>\n"

// Loop 2 exact per-row exp2 + 16-bit pack for one 8x16 S block -> P_M_K_BF.
#define CUTLASS_F16_LOOP2_EXP_PAIR(AA, S_REG, R0, R1, V_M, I0, I1) \
      "mad (M1_NM, 16) AA_" #AA "(0,0)<1> " #S_REG "(" #R0 ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)" #V_M "(0," #I0 ")<0;1,0>\n" \
      "exp (M1_NM, 16) AA_" #AA "(0,0)<1> AA_" #AA "(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) AA_" #AA "(1,0)<1> " #S_REG "(" #R1 ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)" #V_M "(0," #I1 ")<0;1,0>\n" \
      "exp (M1_NM, 16) AA_" #AA "(1,0)<1> AA_" #AA "(1,0)<1;1,0>\n"

#define CUTLASS_F16_LOOP2_SM_BLK(M, K, V_M, I0, I1, I2, I3, I4, I5, I6, I7) \
      CUTLASS_F16_LOOP2_EXP_PAIR(0, S_##M##_##K, 0, 1, V_M, I0, I1) \
      CUTLASS_F16_LOOP2_EXP_PAIR(1, S_##M##_##K, 2, 3, V_M, I2, I3) \
      CUTLASS_F16_LOOP2_EXP_PAIR(2, S_##M##_##K, 4, 5, V_M, I4, I5) \
      CUTLASS_F16_LOOP2_EXP_PAIR(3, S_##M##_##K, 6, 7, V_M, I6, I7) \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(0,0)<1>  AA_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(0,16)<1> AA_0(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(1,0)<1>  AA_1(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(1,16)<1> AA_1(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(2,0)<1>  AA_2(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(2,16)<1> AA_2(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(3,0)<1>  AA_3(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(3,16)<1> AA_3(1,0)<1;1,0>\n" \
      "fence_sw\n"

// Epilogue: normalize one 8x32 O tile (C0, C1) by inv(R_DEN) in VT0, pack to BF16, store 2D.
#define CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, R, VIDX) \
      "mul (M1_NM, 16) AA_0(0,0)<1> O_" #M "_" #C0 "(" #R ",0)<1;1,0> VT0(0," #VIDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) AA_1(0,0)<1> O_" #M "_" #C1 "(" #R ",0)<1;1,0> VT0(0," #VIDX ")<0;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(" #R ",0)<1>  AA_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(" #R ",16)<1> AA_1(0,0)<1;1,0>\n"

#define CUTLASS_F16_EPILOG_TILE(M, C0, C1, STG, DX, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 0, V0) CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 1, V1) \
      CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 2, V2) CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 3, V3) \
      CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 4, V4) CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 5, V5) \
      CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 6, V6) CUTLASS_F16_EPILOG_ROW(M, C0, C1, STG, 7, V7) \
      "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[PLK_UD+(" #DX "," #DY ")] STG_UD" #STG ":d32.16x8nn\n"

#define CUTLASS_F16_EPILOG_BAND(M, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_F16_EPILOG_TILE(M, 0, 1, 0,  0, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_F16_EPILOG_TILE(M, 2, 3, 1, 16, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_F16_EPILOG_TILE(M, 4, 5, 2, 32, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_F16_EPILOG_TILE(M, 6, 7, 3, 48, DY, V0, V1, V2, V3, V4, V5, V6, V7)

#define CUTLASS_F16_EPILOG_INV_DEN(SRC_REG) \
      "inv (M1_NM, 16) VT0(0,0)<1> " #SRC_REG "(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) VT0(0,0)<1> VT0(0,0)<1;1,0> HOT_F(0,13)<0;1,0>\n" \
      "cmp.le (M1_NM, 16) P_ZERO " #SRC_REG "(0,0)<1;1,0> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n"

// Repurpose K's block2D payload for O (128D = 256 B wide, height = seq_len_qo - 1, pitch = pitch_o_bytes - 1).
#define CUTLASS_F16_EPILOG_INIT_O_PAYLOAD() \
      "mov (M1_NM, 1) PLK_Q(0,0)<1>  HOT_Q(0,3)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,2)<1> 255:ud\n" \
      "mov (M1_NM, 1) PLK_UD(0,3)<1> HOT(0,8)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,4)<1> HOT(0,15)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,5)<1> 0:ud\n" \
      "mov (M1_NM, 1) PLK_UD(0,6)<1> HOT(0,9)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,7)<1> 0x0000070F:ud\n"

// PagedKV physical page resolution (TileK = 32 -> shift 5).
#define CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, TAG, CACHE_HINT) \
      "shr (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,3)<0;1,0>\n" \
      "min (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> PT_D(0,5)<0;1,0>\n" \
      "mov (M1_NM, 1) VT0_D(0,0)<1> VTA_D(0,3)<0;1,0>\n" \
      "cmp.eq (M1_NM, 1) P_LP PT_D(0,9)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_PGT" LBL "_" #TAG "\n" \
      "shl (M1_NM, 1) VTA_D(0,0)<1> VTA_D(0,3)<0;1,0> 2:d\n" \
      "mov (M1_NM, 1) VTA_D(0,1)<1> 0:d\n" \
      "add (M1_NM, 1) VTA_Q(0,0)<1> PT_Q(0,0)<0;1,0> VTA_Q(0,0)<0;1,0>\n" \
      "lsc_load.ugm" CACHE_HINT " (M1_NM, 1) VT0_UD:d32 flat[VTA_Q]:a64\n" \
      "L_PGT" LBL "_" #TAG ":\n" \
      "shl (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,4)<0;1,0>\n"

#define CUTLASS_F16_PAGED_RESOLVE_TILE_ROW(LBL, TAG, CACHE_HINT) \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, TAG, CACHE_HINT) \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "shl (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> 5:d\n" \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> VTA_D(0,3)<0;1,0>\n"

// Cooperative KV prefetch issue helpers (1, 2, or 4 column slices per SG).
#define CUTLASS_F16_PF_ISSUE_1(PF_DESC) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(0,0)]\n"

#define CUTLASS_F16_PF_ISSUE_2(PF_DESC) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(32,0)]\n"

#define CUTLASS_F16_PF_ISSUE_4(PF_DESC) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(64,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFK_UD+(96,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(64,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[PFV_UD+(96,0)]\n"

#define CUTLASS_F16_PAGED_PF_IMM(TILE_IMM, PF_DESC, PF_N, LBL, TAG, CACHE_HINT) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> " #TILE_IMM ":d\n" \
      CUTLASS_F16_PAGED_RESOLVE_TILE_ROW(LBL, TAG, CACHE_HINT) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      CUTLASS_F16_PF_ISSUE_##PF_N(PF_DESC)

#define CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) \
      CUTLASS_F16_PF_ISSUE_##PF_N(PF_DESC) \
      "add (M1_NM, 1) PFK_Y(0,0)<1> PFK_Y(0,0)<0;1,0> 32:d\n" \
      "add (M1_NM, 1) PFV_Y(0,0)<1> PFV_Y(0,0)<0;1,0> 32:d\n"

// Contiguous vs PagedKV loop-advance hooks (TileK = 32).
#define CUTLASS_F16_T0_ADV_K_0(LBL, CACHE_HINT) \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n"

#define CUTLASS_F16_T0_ADV_K_1(LBL, CACHE_HINT) \
      "and (M1_NM, 1) VTA_D(0,3)<1> 1:d PT_D(0,2)<0;1,0>\n" \
      "cmp.ne (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_T0KS" LBL "\n" \
      "mov (M1_NM, 1) VTA_D(0,2)<1> 1:d\n" \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, 5, CACHE_HINT) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_T0KE" LBL "\n" \
      "L_T0KS" LBL ":\n" \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n" \
      "L_T0KE" LBL ":\n"

#define CUTLASS_F16_LOOP1_ADV_K_0(LBL) \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n"

#define CUTLASS_F16_LOOP1_ADV_K_1(LBL) \
      "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> 1:d\n" \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_KB" LBL "\n" \
      "L_KE" LBL ":\n"

#define CUTLASS_F16_MID_PF_0(PF_DESC, PF_N, LBL) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) \
      "fence_sw\n"

#define CUTLASS_F16_MID_PF_1(PF_DESC, PF_N, LBL) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      CUTLASS_F16_PF_ISSUE_##PF_N(PF_DESC) \
      "fence_sw\n"

#define CUTLASS_F16_END_SM_PF_0(LBL, LEAD_NEXT) ""
#define CUTLASS_F16_END_SM_PF_1(LBL, LEAD_NEXT) \
      "fence_sw\n" \
      "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> " #LEAD_NEXT ":d\n" \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "add (M1_NM, 1) PFK_Y(0,0)<1> PFK_Y(0,0)<0;1,0> 32:d\n" \
      "add (M1_NM, 1) PFV_Y(0,0)<1> PFV_Y(0,0)<0;1,0> 32:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_PFB" LBL "\n" \
      "L_PFE" LBL ":\n"

#define CUTLASS_F16_ADV_V_0() "add (M1_NM, 1) PLV_Y(0,0)<1> PLV_Y(0,0)<0;1,0> 32:d\n"
#define CUTLASS_F16_ADV_V_1() "mov (M1_NM, 1) PLV_Y(0,0)<1> PLK_Y(0,0)<0;1,0>\n"

#define CUTLASS_F16_RELOAD_PNEXT_0() ""
#define CUTLASS_F16_RELOAD_PNEXT_1() "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n"

#define CUTLASS_F16_OOL_PAGED_0(LBL, CACHE_HINT) ""
#define CUTLASS_F16_OOL_PAGED_1(LBL, CACHE_HINT) \
      "L_KB" LBL ":\n" \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, 6, CACHE_HINT) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_KE" LBL "\n" \
      "L_PFB" LBL ":\n" \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, 7, CACHE_HINT) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_PFE" LBL "\n"

#define CUTLASS_F16_LOOP2_SET_KV_0(LBL, CACHE_HINT) \
      "shl (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_F16_LOOP2_SET_KV_1(LBL, CACHE_HINT) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0>\n" \
      CUTLASS_F16_PAGED_RESOLVE_TILE_ROW(LBL, 8, CACHE_HINT) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_F16_LOOP2_SET_V_0(LBL, CACHE_HINT) \
      "shl (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

// Clamp V block2D surface height to the last valid row of the final physical page so uninitialized
// padding rows in a partially filled last page are hardware zero-filled (prevents 0 * NaN).
#define CUTLASS_F16_LOOP2_SET_V_1(LBL, CACHE_HINT) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0>\n" \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, 9, CACHE_HINT) \
      "cmp.eq (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> PT_D(0,5)<0;1,0>\n" \
      "add (M1_NM, 1) VTA_D(0,4)<1> VT0_D(0,0)<0;1,0> PT_D(0,7)<0;1,0>\n" \
      "(P_LP) sel (M1_NM, 1) PLV_H(0,0)<1> VTA_D(0,4)<0;1,0> PT_D(0,8)<0;1,0>\n" \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "shl (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> 5:d\n" \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> VTA_D(0,3)<0;1,0>\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#else  // defined(CUTLASS_F16_MONO_MACROS_UNDEF)

#undef CUTLASS_F16_MONO_MACROS_UNDEF
#undef CUTLASS_F16_LOOP2_SET_V_1
#undef CUTLASS_F16_LOOP2_SET_V_0
#undef CUTLASS_F16_LOOP2_SET_KV_1
#undef CUTLASS_F16_LOOP2_SET_KV_0
#undef CUTLASS_F16_OOL_PAGED_1
#undef CUTLASS_F16_OOL_PAGED_0
#undef CUTLASS_F16_RELOAD_PNEXT_1
#undef CUTLASS_F16_RELOAD_PNEXT_0
#undef CUTLASS_F16_ADV_V_1
#undef CUTLASS_F16_ADV_V_0
#undef CUTLASS_F16_END_SM_PF_1
#undef CUTLASS_F16_END_SM_PF_0
#undef CUTLASS_F16_MID_PF_1
#undef CUTLASS_F16_MID_PF_0
#undef CUTLASS_F16_LOOP1_ADV_K_1
#undef CUTLASS_F16_LOOP1_ADV_K_0
#undef CUTLASS_F16_T0_ADV_K_1
#undef CUTLASS_F16_T0_ADV_K_0
#undef CUTLASS_F16_CONTIG_PF_PAIR
#undef CUTLASS_F16_PAGED_PF_IMM
#undef CUTLASS_F16_PF_ISSUE_4
#undef CUTLASS_F16_PF_ISSUE_2
#undef CUTLASS_F16_PF_ISSUE_1
#undef CUTLASS_F16_PAGED_RESOLVE_TILE_ROW
#undef CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE
#undef CUTLASS_F16_EPILOG_INIT_O_PAYLOAD
#undef CUTLASS_F16_EPILOG_INV_DEN
#undef CUTLASS_F16_EPILOG_BAND
#undef CUTLASS_F16_EPILOG_TILE
#undef CUTLASS_F16_EPILOG_ROW
#undef CUTLASS_F16_LOOP2_SM_BLK
#undef CUTLASS_F16_LOOP2_EXP_PAIR
#undef CUTLASS_F16_RESCALE_O_ROW
#undef CUTLASS_F16_PV_GEMM_32x32
#undef CUTLASS_F16_PV_GEMM_32x32_IMPL
#undef CUTLASS_F16_PV_STAGE
#undef CUTLASS_F16_PV_COL
#undef CUTLASS_F16_PV_COL_ROWS
#undef CUTLASS_F16_EMVEC_STEP_SCALAR
#undef CUTLASS_F16_QK_GEMM_BODY
#undef CUTLASS_F16_QK_DPAS8_ACC
#undef CUTLASS_F16_QK_DPAS8_INIT
#undef CUTLASS_F16_LOAD_K_INIT
#undef CUTLASS_F16_ZERO_O_ROW
#undef CUTLASS_F16_ZERO_O_COL
#undef CUTLASS_F16_DECL_STG
#undef CUTLASS_F16_DECL_O_ROW
#undef CUTLASS_F16_DECL_O_ROW_ALIGN

#endif
