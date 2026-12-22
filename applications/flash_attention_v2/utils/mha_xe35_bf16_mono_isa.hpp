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

    Register map (BIG = 7744 UD = 484 GRFs, mod-16 bank-conflict-free across DPAS operands):
      - O_0..3_0..7 : BIG[    0 .. 16384)  256 GRFs  (FP32 output accumulators, 32Q x 128D)
      - Q_0..3_0..7 : BIG[16448 .. 24640)  128 GRFs  (BF16 resident Q tile, 32Q x 128D; +1 GRF pad)
      - S_0..3_0..1 : BIG[24704 .. 28800)   64 GRFs  (FP32 QK^T scores, 32Q x 32K; +1 GRF pad)
      - P_0..3_0..1 : BIG[24768 .. 26816)   32 GRFs  (BF16 softmax P, aliases S + 1 GRF)
      - VB1 / RS_*  : BIG[26880 .. 28928)   32 GRFs  (V ping-pong buf 1; reused by 3-acc XMX rowsum)
      - KB0..1 / VB0: BIG[28928 .. 30976)   32 GRFs  (K ping-pong buffers; reused by V buf 0)
      - STG_BF0..3  : BIG[24704 .. 26752)   32 GRFs  (epilogue BF16 store staging, aliases S)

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

#include <cute/util/xe_2d_payload.hpp>
#include "utils/mha_xe35_mono_common.hpp"
#include "utils/mha_xe35_zebin_patch.hpp"

#include <cstdint>
#include <vector>

namespace MHA_NAMESPACE::device {

struct Xe35Bf16MonoParams {
  uint16_t const* q;
  uint16_t const* k;
  uint16_t const* v;
  uint16_t* o;
  int const* page_table;
  int batch;
  int num_heads_q;
  int num_heads_kv;
  int seq_len_qo;
  int seq_len_kv_total;
  int seq_len_kv_cache;
  int kv_rows_surface;
  int pitch_q_bytes;
  int pitch_k_bytes;
  int pitch_v_bytes;
  int pitch_o_bytes;
  int64_t stride_q_head;
  int64_t stride_q_batch;
  int64_t stride_k_head;
  int64_t stride_k_batch;
  int64_t stride_v_head;
  int64_t stride_v_batch;
  int64_t stride_o_head;
  int64_t stride_o_batch;
  int page_size;
  int max_pages_per_seq;
  float softmax_scale_log2;
  int is_causal;
};

// =================================================================================================
// Modular Composable vISA Building Blocks for Xe35Bf16MonoKernel (32Q x 32K, hdim128)
// All internal macros are #undef'd immediately after Xe35Bf16MonoKernel.
// =================================================================================================

#define CUTLASS_BF16_DECL_O_ROW(M, B0, B1, B2, B3, B4, B5, B6, B7) \
      ".decl O_" #M "_0 v_type=G type=F num_elts=128 alias=<BIG," #B0 ">\n" \
      ".decl O_" #M "_1 v_type=G type=F num_elts=128 alias=<BIG," #B1 ">\n" \
      ".decl O_" #M "_2 v_type=G type=F num_elts=128 alias=<BIG," #B2 ">\n" \
      ".decl O_" #M "_3 v_type=G type=F num_elts=128 alias=<BIG," #B3 ">\n" \
      ".decl O_" #M "_4 v_type=G type=F num_elts=128 alias=<BIG," #B4 ">\n" \
      ".decl O_" #M "_5 v_type=G type=F num_elts=128 alias=<BIG," #B5 ">\n" \
      ".decl O_" #M "_6 v_type=G type=F num_elts=128 alias=<BIG," #B6 ">\n" \
      ".decl O_" #M "_7 v_type=G type=F num_elts=128 alias=<BIG," #B7 ">\n"

#define CUTLASS_BF16_DECL_Q_BLK(B, K0, K1, A0, A1, A2, A3, A4, A5, A6, A7) \
      ".decl Q_BLK" #B " v_type=G type=UD num_elts=512 alias=<BIG," #A0 ">\n" \
      ".decl Q_0_" #K0 "   v_type=G type=UD num_elts=64 alias=<BIG," #A0 ">\n" \
      ".decl Q_0_" #K1 " v_type=G type=UD num_elts=64 alias=<BIG," #A4 ">\n" \
      ".decl Q_1_" #K0 "   v_type=G type=UD num_elts=64 alias=<BIG," #A1 ">\n" \
      ".decl Q_1_" #K1 " v_type=G type=UD num_elts=64 alias=<BIG," #A5 ">\n" \
      ".decl Q_2_" #K0 "   v_type=G type=UD num_elts=64 alias=<BIG," #A2 ">\n" \
      ".decl Q_2_" #K1 " v_type=G type=UD num_elts=64 alias=<BIG," #A6 ">\n" \
      ".decl Q_3_" #K0 "   v_type=G type=UD num_elts=64 alias=<BIG," #A3 ">\n" \
      ".decl Q_3_" #K1 " v_type=G type=UD num_elts=64 alias=<BIG," #A7 ">\n"

#define CUTLASS_BF16_DECL_S_ROW(M, A0, A1) \
      ".decl S_" #M "_0 v_type=G type=F num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl S_" #M "_1 v_type=G type=F num_elts=128 alias=<BIG," #A1 ">\n"

#define CUTLASS_BF16_DECL_P_ROW(M, A0, A1) \
      ".decl P_" #M "_0    v_type=G type=UD num_elts=64  alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_0_BF v_type=G type=BF num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_1    v_type=G type=UD num_elts=64  alias=<BIG," #A1 ">\n" \
      ".decl P_" #M "_1_BF v_type=G type=BF num_elts=128 alias=<BIG," #A1 ">\n"

#define CUTLASS_BF16_DECL_STG(I, A) \
      ".decl STG_BF" #I " v_type=G type=BF num_elts=256 alias=<BIG," #A ">\n" \
      ".decl STG_UD" #I " v_type=G type=UD num_elts=128 alias=<BIG," #A ">\n"

#define CUTLASS_BF16_DECL_PAGED_0 ""
#define CUTLASS_BF16_DECL_PAGED_1 \
      ".decl PT_D   v_type=G type=D  num_elts=16   alias=<%6,0>\n" \
      ".decl PT_Q   v_type=G type=UQ num_elts=8    alias=<%6,0>\n"

#define CUTLASS_BF16_DECL_ALL(PT_DECLS) \
      ".decl BIG    v_type=G type=UD num_elts=7744 align=wordx32\n" \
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
      CUTLASS_BF16_DECL_O_ROW(0,     0,   512,  1024,  1536,  2048,  2560,  3072,  3584) \
      CUTLASS_BF16_DECL_O_ROW(1,  4096,  4608,  5120,  5632,  6144,  6656,  7168,  7680) \
      CUTLASS_BF16_DECL_O_ROW(2,  8192,  8704,  9216,  9728, 10240, 10752, 11264, 11776) \
      CUTLASS_BF16_DECL_O_ROW(3, 12288, 12800, 13312, 13824, 14336, 14848, 15360, 15872) \
      CUTLASS_BF16_DECL_Q_BLK(0, 0, 1, 16448, 16704, 16960, 17216, 17472, 17728, 17984, 18240) \
      CUTLASS_BF16_DECL_Q_BLK(1, 2, 3, 18496, 18752, 19008, 19264, 19520, 19776, 20032, 20288) \
      CUTLASS_BF16_DECL_Q_BLK(2, 4, 5, 20544, 20800, 21056, 21312, 21568, 21824, 22080, 22336) \
      CUTLASS_BF16_DECL_Q_BLK(3, 6, 7, 22592, 22848, 23104, 23360, 23616, 23872, 24128, 24384) \
      CUTLASS_BF16_DECL_S_ROW(0, 24704, 25216) \
      CUTLASS_BF16_DECL_S_ROW(1, 25728, 26240) \
      CUTLASS_BF16_DECL_S_ROW(2, 26752, 27264) \
      CUTLASS_BF16_DECL_S_ROW(3, 27776, 28288) \
      CUTLASS_BF16_DECL_P_ROW(0, 24768, 25024) \
      CUTLASS_BF16_DECL_P_ROW(1, 25280, 25536) \
      CUTLASS_BF16_DECL_P_ROW(2, 25792, 26048) \
      CUTLASS_BF16_DECL_P_ROW(3, 26304, 26560) \
      ".decl VB1 v_type=G type=UD num_elts=512 alias=<BIG,26880>\n" \
      ".decl VB1_0_0 v_type=G type=UD num_elts=128 alias=<BIG,26880>\n" \
      ".decl VB1_0_1 v_type=G type=UD num_elts=128 alias=<BIG,27392>\n" \
      ".decl VB1_1_0 v_type=G type=UD num_elts=128 alias=<BIG,27904>\n" \
      ".decl VB1_1_1 v_type=G type=UD num_elts=128 alias=<BIG,28416>\n" \
      ".decl RS_BO v_type=G type=UD num_elts=128 alias=<BIG,26880>\n" \
      ".decl RS_D0 v_type=G type=F  num_elts=128 alias=<BIG,27392>\n" \
      ".decl RS_D1 v_type=G type=F  num_elts=128 alias=<BIG,27904>\n" \
      ".decl RS_D2 v_type=G type=F  num_elts=128 alias=<BIG,28416>\n" \
      ".decl KB0 v_type=G type=UD num_elts=256 alias=<BIG,28928>\n" \
      ".decl KB1 v_type=G type=UD num_elts=256 alias=<BIG,29952>\n" \
      ".decl KB0_0 v_type=G type=UD num_elts=128 alias=<BIG,28928>\n" \
      ".decl KB0_1 v_type=G type=UD num_elts=128 alias=<BIG,29440>\n" \
      ".decl KB1_0 v_type=G type=UD num_elts=128 alias=<BIG,29952>\n" \
      ".decl KB1_1 v_type=G type=UD num_elts=128 alias=<BIG,30464>\n" \
      ".decl VB0 v_type=G type=UD num_elts=512 alias=<BIG,28928>\n" \
      ".decl VB0_0_0 v_type=G type=UD num_elts=128 alias=<BIG,28928>\n" \
      ".decl VB0_0_1 v_type=G type=UD num_elts=128 alias=<BIG,29440>\n" \
      ".decl VB0_1_0 v_type=G type=UD num_elts=128 alias=<BIG,29952>\n" \
      ".decl VB0_1_1 v_type=G type=UD num_elts=128 alias=<BIG,30464>\n" \
      CUTLASS_BF16_DECL_STG(0, 24704) \
      CUTLASS_BF16_DECL_STG(1, 25216) \
      CUTLASS_BF16_DECL_STG(2, 25728) \
      CUTLASS_BF16_DECL_STG(3, 26240) \
      ".decl PLK_Q  v_type=G type=UQ num_elts=8  alias=<%0,0>\n" \
      ".decl PLK_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n" \
      ".decl PLK_Y  v_type=G type=D  num_elts=1  alias=<%0,24>\n" \
      ".decl PLV_Y  v_type=G type=D  num_elts=1  alias=<%1,24>\n" \
      ".decl PFK_Y  v_type=G type=D  num_elts=1  alias=<%2,24>\n" \
      ".decl PFV_Y  v_type=G type=D  num_elts=1  alias=<%3,24>\n"

// Zero-initialize all 256 GRFs of O_0..3_0..7 and reset online-softmax state (prologue & overflow restart).
#define CUTLASS_BF16_ZERO_O_COL(M, C) \
      "mov (M1_NM, 32) O_" #M "_" #C "(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(2,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(4,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 32) O_" #M "_" #C "(6,0)<1> 0x00000000:f\n"

#define CUTLASS_BF16_ZERO_O_ROW(M) \
      CUTLASS_BF16_ZERO_O_COL(M, 0) CUTLASS_BF16_ZERO_O_COL(M, 1) \
      CUTLASS_BF16_ZERO_O_COL(M, 2) CUTLASS_BF16_ZERO_O_COL(M, 3) \
      CUTLASS_BF16_ZERO_O_COL(M, 4) CUTLASS_BF16_ZERO_O_COL(M, 5) \
      CUTLASS_BF16_ZERO_O_COL(M, 6) CUTLASS_BF16_ZERO_O_COL(M, 7)

#define CUTLASS_BF16_RESET_STATE() \
      CUTLASS_BF16_ZERO_O_ROW(0) CUTLASS_BF16_ZERO_O_ROW(1) \
      CUTLASS_BF16_ZERO_O_ROW(2) CUTLASS_BF16_ZERO_O_ROW(3) \
      "mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) R_DEN1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1>   0xF149F2CA:f\n" \
      "mov (M1_NM, 16) V_M1(0,0)<1>   0xF149F2CA:f\n" \
      "mov (M1_NM, 1)  HOT_D(0,10)<1> 0:d\n"

#define CUTLASS_BF16_LOAD_K_INIT() \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(0,16)]\n" \
      "fence_sw\n"

// QK GEMM: 8 DPAS for one (K-half SC, D-chunk QA..QB) across Q row-groups 0..3.
#define CUTLASS_BF16_QK_DPAS8_INIT(SC, KB, QA, QB) \
      "dpas.bf.bf.8.8 (M1, 16) S_0_" #SC ".0 %%null.0 " #KB "_0.0 Q_0_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_1.0 Q_0_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_1_" #SC ".0 %%null.0 " #KB "_0.0 Q_1_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_1.0 Q_1_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_2_" #SC ".0 %%null.0 " #KB "_0.0 Q_2_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_1.0 Q_2_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_3_" #SC ".0 %%null.0 " #KB "_0.0 Q_3_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_1.0 Q_3_" #QB "(0,0)\n"

#define CUTLASS_BF16_QK_DPAS8_ACC(SC, KB, QA, QB) \
      "dpas.bf.bf.8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_0.0 Q_0_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_0_" #SC ".0 S_0_" #SC ".0 " #KB "_1.0 Q_0_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_0.0 Q_1_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_1_" #SC ".0 S_1_" #SC ".0 " #KB "_1.0 Q_1_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_0.0 Q_2_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_2_" #SC ".0 S_2_" #SC ".0 " #KB "_1.0 Q_2_" #QB "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_0.0 Q_3_" #QA "(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) S_3_" #SC ".0 S_3_" #SC ".0 " #KB "_1.0 Q_3_" #QB "(0,0)\n"

// Ping-pong 64-DPAS QK^T GEMM (KB0/KB1 preloaded for D=0..31 by caller or CUTLASS_BF16_LOAD_K_INIT).
#define CUTLASS_BF16_QK_GEMM_BODY() \
      CUTLASS_BF16_QK_DPAS8_INIT(0, KB0, 0, 1) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(16,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_INIT(1, KB1, 0, 1) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(16,16)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_ACC(0, KB0, 2, 3) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(32,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_ACC(1, KB1, 2, 3) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(32,16)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_ACC(0, KB0, 4, 5) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(48,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_ACC(1, KB1, 4, 5) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(48,16)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_QK_DPAS8_ACC(0, KB0, 6, 7) \
      CUTLASS_BF16_QK_DPAS8_ACC(1, KB1, 6, 7)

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

// Reduce 32 row maxima (VTA_F, VTB_F) to a scalar in REG(0,0) via OP (max or min).
#define CUTLASS_BF16_REDUCE32(OP, REG) \
      #OP " (M1_NM, 16) " #REG "(0,0)<1> VTA_F(0,0)<1;1,0> VTB_F(0,0)<1;1,0>\n" \
      #OP " (M1_NM, 8)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,8)<1;1,0>\n" \
      #OP " (M1_NM, 4)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,4)<1;1,0>\n" \
      #OP " (M1_NM, 2)  " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,2)<1;1,0>\n" \
      #OP " (M1_NM, 1)  " #REG "(0,0)<1> " #REG "(0,0)<0;1,0> " #REG "(0,1)<0;1,0>\n"

// Loop 1 EMVEC32 steady-state step (patched by xe35_patch_zebin_bf16_emvec32:
// mad(32)->acc0,2,4,6, math.exp src0<-acc0..7, dst=GRF AA_s -> 2x mov(16):bf).
#define CUTLASS_BF16_EMVEC_STEP(AE, AM, S_REG, S_ROW, AP, P_REG, P_ROW) \
      "exp (M1_NM, 16) AA_" #AE "(0,0)<1> AA_" #AE "(0,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mad (M1_NM, 32) AA_" #AM "(0,0)<1> " #S_REG "(" #S_ROW ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)V_M0(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_" #AE "(1,0)<1> AA_" #AE "(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) " #P_REG "(" #P_ROW ",0)<1>  AA_" #AP "(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) " #P_REG "(" #P_ROW ",16)<1> AA_" #AP "(1,0)<1;1,0>\n" \
      "fence_sw\n"

// Full 32-step Loop 1 EMVEC32 pipeline with mid-stream VB0 load + KV prefetch hook.
#define CUTLASS_BF16_EMVEC32_LOOP1(MID_PF_HOOK) \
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
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_0_1, 0, 2, P_0_0_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_0_1, 2, 3, P_0_0_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_0_1, 4, 0, P_0_1_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_0_1, 6, 1, P_0_1_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_1_0, 0, 2, P_0_1_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_1_0, 2, 3, P_0_1_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_1_0, 4, 0, P_1_0_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_1_0, 6, 1, P_1_0_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_1_1, 0, 2, P_1_0_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_1_1, 2, 3, P_1_0_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_1_1, 4, 0, P_1_1_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_1_1, 6, 1, P_1_1_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_2_0, 0, 2, P_1_1_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_2_0, 2, 3, P_1_1_BF, 3) \
      MID_PF_HOOK \
      "fence_sw\n" \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_2_0, 4, 0, P_2_0_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_2_0, 6, 1, P_2_0_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_2_1, 0, 2, P_2_0_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_2_1, 2, 3, P_2_0_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_2_1, 4, 0, P_2_1_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_2_1, 6, 1, P_2_1_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_3_0, 0, 2, P_2_1_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_3_0, 2, 3, P_2_1_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_3_0, 4, 0, P_3_0_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_3_0, 6, 1, P_3_0_BF, 1) \
      CUTLASS_BF16_EMVEC_STEP(3, 0, S_3_1, 0, 2, P_3_0_BF, 2) \
      CUTLASS_BF16_EMVEC_STEP(0, 1, S_3_1, 2, 3, P_3_0_BF, 3) \
      CUTLASS_BF16_EMVEC_STEP(1, 2, S_3_1, 4, 0, P_3_1_BF, 0) \
      CUTLASS_BF16_EMVEC_STEP(2, 3, S_3_1, 6, 1, P_3_1_BF, 1) \
      "exp (M1_NM, 16) AA_3(0,0)<1> AA_3(0,0)<1;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_3(1,0)<1> AA_3(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_3_1_BF(2,0)<1>  AA_2(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_3_1_BF(2,16)<1> AA_2(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_3_1_BF(3,0)<1>  AA_3(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_3_1_BF(3,16)<1> AA_3(1,0)<1;1,0>\n"

// 3-accumulator, 8-DPAS XMX rowsum of BF16 P (32x32) reusing idle VB1 GRFs.
#define CUTLASS_BF16_XMX_ROWSUM_32x32() \
      "mov (M1_NM, 32) RS_BO(0,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(2,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(4,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(6,0)<1> 0x3F803F80:ud\n" \
      "fence_sw\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 %%null.0 RS_BO.0 P_0_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 RS_D0.0  RS_BO.0 P_0_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D1.0 %%null.0 RS_BO.0 P_1_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D1.0 RS_D1.0  RS_BO.0 P_1_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D2.0 %%null.0 RS_BO.0 P_2_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D2.0 RS_D2.0  RS_BO.0 P_2_1(0,0)\n" \
      "mov (M1_NM, 2) R_BS0(0,0)<1> RS_D0(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,2)<1> RS_D0(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,4)<1> RS_D0(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,6)<1> RS_D0(6,0)<16;1,0>\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 %%null.0 RS_BO.0 P_3_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 RS_D0.0  RS_BO.0 P_3_1(0,0)\n" \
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

// Unbroken 16-DPAS PV stage for two output column chunks (C0, C1) from V buffer VB.
#define CUTLASS_BF16_PV_COL(VB, VS, C) \
      "dpas.bf.bf.8.8 (M1, 16) O_0_" #C ".0 O_0_" #C ".0 " #VB "_" #VS "_0.0 P_0_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_0_" #C ".0 O_0_" #C ".0 " #VB "_" #VS "_1.0 P_0_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_1_" #C ".0 O_1_" #C ".0 " #VB "_" #VS "_0.0 P_1_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_1_" #C ".0 O_1_" #C ".0 " #VB "_" #VS "_1.0 P_1_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_2_" #C ".0 O_2_" #C ".0 " #VB "_" #VS "_0.0 P_2_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_2_" #C ".0 O_2_" #C ".0 " #VB "_" #VS "_1.0 P_2_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_3_" #C ".0 O_3_" #C ".0 " #VB "_" #VS "_0.0 P_3_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) O_3_" #C ".0 O_3_" #C ".0 " #VB "_" #VS "_1.0 P_3_1(0,0)\n"

#define CUTLASS_BF16_PV_STAGE(VB, C0, C1) \
      CUTLASS_BF16_PV_COL(VB, 0, C0) CUTLASS_BF16_PV_COL(VB, 1, C1)

#define CUTLASS_BF16_PV_GEMM_32x32(AFTER_VB1_96_HOOK, BEFORE_STAGE3_HOOK) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB1:d16.2x16x32nt flat[%1+(32,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_PV_STAGE(VB0, 0, 1) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[%1+(64,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_PV_STAGE(VB1, 2, 3) \
      "fence_sw\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB1:d16.2x16x32nt flat[%1+(96,0)]\n" \
      AFTER_VB1_96_HOOK \
      "fence_sw\n" \
      CUTLASS_BF16_PV_STAGE(VB0, 4, 5) \
      "fence_sw\n" \
      BEFORE_STAGE3_HOOK \
      CUTLASS_BF16_PV_STAGE(VB1, 6, 7)

#define CUTLASS_BF16_ACCUM_DEN() \
      "add (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> R_BS0(0,0)<1;1,0>\n" \
      "add (M1_NM, 16) R_DEN1(0,0)<1> R_DEN1(0,0)<1;1,0> R_BS1(0,0)<1;1,0>\n" \
      "add (M1_NM, 1)  HOT_D(0,10)<1> HOT_D(0,10)<0;1,0> 1:d\n"

// Guard against Loop 1 overflow (R_DEN0 + R_DEN1 > 1e20f, Inf, or NaN -> restart in Loop 2).
#define CUTLASS_BF16_CHECK_OVERFLOW(LBL) \
      "add (M1_NM, 16) VT0(0,0)<1> R_DEN0(0,0)<1;1,0> R_DEN1(0,0)<1;1,0>\n" \
      "cmp.le (M1_NM, 16) P_OV VT0(0,0)<1;1,0> 0x60AD78EC:f\n" \
      "(P_OV.all) sel (M1_NM, 16) VT1_UD(0,0)<1> 0x0:ud 0x1:ud\n" \
      "cmp.ne (M1_NM, 1) P_LP VT1_UD(0,0)<0;1,0> 0x0:ud\n" \
      "(P_LP) jmp (M1_NM, 1) L_OV_RESTART" LBL "\n"

// PagedKV physical page resolution: logical tile in VTA_D(0,2) -> physical page base row in VT0_D(0,0).
#define CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE(LBL, TAG) \
      "shr (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,3)<0;1,0>\n" \
      "min (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> PT_D(0,5)<0;1,0>\n" \
      "mov (M1_NM, 1) VT0_D(0,0)<1> VTA_D(0,3)<0;1,0>\n" \
      "cmp.eq (M1_NM, 1) P_LP PT_D(0,9)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_PGT" LBL "_" #TAG "\n" \
      "shl (M1_NM, 1) VTA_D(0,0)<1> VTA_D(0,3)<0;1,0> 2:d\n" \
      "mov (M1_NM, 1) VTA_D(0,1)<1> 0:d\n" \
      "add (M1_NM, 1) VTA_Q(0,0)<1> PT_Q(0,0)<0;1,0> VTA_Q(0,0)<0;1,0>\n" \
      "lsc_load.ugm.ca.ca (M1_NM, 1) VT0_UD:d32 flat[VTA_Q]:a64\n" \
      "L_PGT" LBL "_" #TAG ":\n" \
      "shl (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,4)<0;1,0>\n"

#define CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW(LBL, TAG) \
      CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE(LBL, TAG) \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "shl (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> 5:d\n" \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> VTA_D(0,3)<0;1,0>\n"

#define CUTLASS_BF16_PAGED_PF_IMM(TILE_IMM, PF_DESC, LBL, TAG) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> " #TILE_IMM ":d\n" \
      CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW(LBL, TAG) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%2+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%3+(0,0)]\n"

#define CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%2+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%3+(0,0)]\n" \
      "add (M1_NM, 1) PFK_Y(0,0)<1> PFK_Y(0,0)<0;1,0> 32:d\n" \
      "add (M1_NM, 1) PFV_Y(0,0)<1> PFV_Y(0,0)<0;1,0> 32:d\n"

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
#define CUTLASS_BF16_RESCALE_O_ROW(M, R, IDX) \
      "mul (M1_NM, 16) O_" #M "_0(" #R ",0)<1> O_" #M "_0(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_1(" #R ",0)<1> O_" #M "_1(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_2(" #R ",0)<1> O_" #M "_2(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_3(" #R ",0)<1> O_" #M "_3(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_4(" #R ",0)<1> O_" #M "_4(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_5(" #R ",0)<1> O_" #M "_5(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_6(" #R ",0)<1> O_" #M "_6(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) O_" #M "_7(" #R ",0)<1> O_" #M "_7(" #R ",0)<1;1,0> VT1(0," #IDX ")<0;1,0>\n"

#define CUTLASS_BF16_LOOP2_RESCALE_HALF(M0, M1, V_M, R_DEN, V_BMAX) \
      "max (M1_NM, 16) VT0(0,0)<1> " #V_M "(0,0)<1;1,0> " #V_BMAX "(0,0)<1;1,0>\n" \
      "cmp.lt (M1_NM, 16) P_ZERO " #V_M "(0,0)<1;1,0> 0xE0A8652B:f\n" \
      "add (M1_NM, 16) VT1(0,0)<1> " #V_M "(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) " #V_M "(0,0)<1> VT0(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) " #R_DEN "(0,0)<1> " #R_DEN "(0,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
      CUTLASS_BF16_RESCALE_O_ROW(M0, 0, 0) CUTLASS_BF16_RESCALE_O_ROW(M0, 1, 1) \
      CUTLASS_BF16_RESCALE_O_ROW(M0, 2, 2) CUTLASS_BF16_RESCALE_O_ROW(M0, 3, 3) \
      CUTLASS_BF16_RESCALE_O_ROW(M0, 4, 4) CUTLASS_BF16_RESCALE_O_ROW(M0, 5, 5) \
      CUTLASS_BF16_RESCALE_O_ROW(M0, 6, 6) CUTLASS_BF16_RESCALE_O_ROW(M0, 7, 7) \
      CUTLASS_BF16_RESCALE_O_ROW(M1, 0, 8) CUTLASS_BF16_RESCALE_O_ROW(M1, 1, 9) \
      CUTLASS_BF16_RESCALE_O_ROW(M1, 2, 10) CUTLASS_BF16_RESCALE_O_ROW(M1, 3, 11) \
      CUTLASS_BF16_RESCALE_O_ROW(M1, 4, 12) CUTLASS_BF16_RESCALE_O_ROW(M1, 5, 13) \
      CUTLASS_BF16_RESCALE_O_ROW(M1, 6, 14) CUTLASS_BF16_RESCALE_O_ROW(M1, 7, 15)

// Loop 2 exact per-row exp2 + BF16 pack for one 8x16 S block -> P_M_K_BF.
#define CUTLASS_BF16_LOOP2_EXP_PAIR(AA, S_REG, R0, R1, V_M, I0, I1) \
      "mad (M1_NM, 16) AA_" #AA "(0,0)<1> " #S_REG "(" #R0 ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)" #V_M "(0," #I0 ")<0;1,0>\n" \
      "exp (M1_NM, 16) AA_" #AA "(0,0)<1> AA_" #AA "(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) AA_" #AA "(1,0)<1> " #S_REG "(" #R1 ",0)<1;1,0> HOT_F(0,1)<0;1,0> (-)" #V_M "(0," #I1 ")<0;1,0>\n" \
      "exp (M1_NM, 16) AA_" #AA "(1,0)<1> AA_" #AA "(1,0)<1;1,0>\n"

#define CUTLASS_BF16_LOOP2_SM_BLK(M, K, V_M, I0, I1, I2, I3, I4, I5, I6, I7) \
      CUTLASS_BF16_LOOP2_EXP_PAIR(0, S_##M##_##K, 0, 1, V_M, I0, I1) \
      CUTLASS_BF16_LOOP2_EXP_PAIR(1, S_##M##_##K, 2, 3, V_M, I2, I3) \
      CUTLASS_BF16_LOOP2_EXP_PAIR(2, S_##M##_##K, 4, 5, V_M, I4, I5) \
      CUTLASS_BF16_LOOP2_EXP_PAIR(3, S_##M##_##K, 6, 7, V_M, I6, I7) \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(0,0)<1> AA_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(0,16)<1> AA_0(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(1,0)<1> AA_1(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(1,16)<1> AA_1(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(2,0)<1> AA_2(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(2,16)<1> AA_2(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(3,0)<1> AA_3(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_" #M "_" #K "_BF(3,16)<1> AA_3(1,0)<1;1,0>\n" \
      "fence_sw\n"

// Epilogue: normalize one 8x32 O tile (C0, C1) by inv(R_DEN) in VT0, pack to BF16, store 2D.
#define CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, R, VIDX) \
      "mul (M1_NM, 16) AA_0(0,0)<1> O_" #M "_" #C0 "(" #R ",0)<1;1,0> VT0(0," #VIDX ")<0;1,0>\n" \
      "mul (M1_NM, 16) AA_1(0,0)<1> O_" #M "_" #C1 "(" #R ",0)<1;1,0> VT0(0," #VIDX ")<0;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(" #R ",0)<1>  AA_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(" #R ",16)<1> AA_1(0,0)<1;1,0>\n"

#define CUTLASS_BF16_EPILOG_TILE(M, C0, C1, STG, DX, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 0, V0) CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 1, V1) \
      CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 2, V2) CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 3, V3) \
      CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 4, V4) CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 5, V5) \
      CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 6, V6) CUTLASS_BF16_EPILOG_ROW(M, C0, C1, STG, 7, V7) \
      "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[%0+(" #DX "," #DY ")] STG_UD" #STG ":d32.16x8nn\n"

#define CUTLASS_BF16_EPILOG_BAND(M, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_BF16_EPILOG_TILE(M, 0, 1, 0,  0, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_BF16_EPILOG_TILE(M, 2, 3, 1, 16, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_BF16_EPILOG_TILE(M, 4, 5, 2, 32, DY, V0, V1, V2, V3, V4, V5, V6, V7) \
      CUTLASS_BF16_EPILOG_TILE(M, 6, 7, 3, 48, DY, V0, V1, V2, V3, V4, V5, V6, V7)

#define CUTLASS_BF16_EPILOG_INV_DEN(R_DEN) \
      "inv (M1_NM, 16) VT0(0,0)<1> " #R_DEN "(0,0)<1;1,0>\n" \
      "cmp.le (M1_NM, 16) P_ZERO " #R_DEN "(0,0)<1;1,0> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n"

#define CUTLASS_BF16_EPILOGUE_STORE_O() \
      "mov (M1_NM, 1) PLK_Q(0,0)<1>  HOT_Q(0,3)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,2)<1> 255:ud\n" \
      "mov (M1_NM, 1) PLK_UD(0,3)<1> HOT(0,8)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,4)<1> HOT(0,15)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,5)<1> 0:ud\n" \
      "mov (M1_NM, 1) PLK_UD(0,6)<1> HOT(0,9)<0;1,0>\n" \
      "mov (M1_NM, 1) PLK_UD(0,7)<1> 0x0000070F:ud\n" \
      CUTLASS_BF16_EPILOG_INV_DEN(R_DEN0) \
      CUTLASS_BF16_EPILOG_BAND(0,  0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_EPILOG_BAND(1,  8, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_EPILOG_INV_DEN(R_DEN1) \
      CUTLASS_BF16_EPILOG_BAND(2, 16, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_EPILOG_BAND(3, 24, 8, 9, 10, 11, 12, 13, 14, 15)

// =================================================================================================
// Contiguous vs PagedKV hook tables for the unified BF16 kernel skeleton
// =================================================================================================

#define CUTLASS_BF16_PROLOG_PF_0(PF_DESC, LBL) \
      CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC) CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC) \
      CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC) CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC)

#define CUTLASS_BF16_PROLOG_PF_1(PF_DESC, LBL) \
      CUTLASS_BF16_PAGED_PF_IMM(0, PF_DESC, LBL, 0) CUTLASS_BF16_PAGED_PF_IMM(1, PF_DESC, LBL, 1) \
      CUTLASS_BF16_PAGED_PF_IMM(2, PF_DESC, LBL, 2) CUTLASS_BF16_PAGED_PF_IMM(3, PF_DESC, LBL, 3) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> 4:d\n" \
      CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW(LBL, 4) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_BF16_T0_ADV_K_0(LBL) \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n"

#define CUTLASS_BF16_T0_ADV_K_1(LBL) \
      "and (M1_NM, 1) VTA_D(0,3)<1> 1:d PT_D(0,2)<0;1,0>\n" \
      "cmp.ne (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_T0KS" LBL "\n" \
      "mov (M1_NM, 1) VTA_D(0,2)<1> 1:d\n" \
      CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE(LBL, 5) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_T0KE" LBL "\n" \
      "L_T0KS" LBL ":\n" \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n" \
      "L_T0KE" LBL ":\n"

#define CUTLASS_BF16_LOOP1_ADV_K_0(LBL) \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n"

#define CUTLASS_BF16_LOOP1_ADV_K_1(LBL) \
      "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> 1:d\n" \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> 32:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_KB" LBL "\n" \
      "L_KE" LBL ":\n"

#define CUTLASS_BF16_MID_PF_0(PF_DESC, LBL) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[%1+(0,0)]\n" \
      CUTLASS_BF16_CONTIG_PF_PAIR(PF_DESC) \
      "fence_sw\n"

#define CUTLASS_BF16_MID_PF_1(PF_DESC, LBL) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[%1+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%2+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" PF_DESC " flat[%3+(0,0)]\n" \
      "fence_sw\n"

#define CUTLASS_BF16_END_SM_PF_0(LBL) ""
#define CUTLASS_BF16_END_SM_PF_1(LBL) \
      "fence_sw\n" \
      "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
      "add (M1_NM, 1) PFK_Y(0,0)<1> PFK_Y(0,0)<0;1,0> 32:d\n" \
      "add (M1_NM, 1) PFV_Y(0,0)<1> PFV_Y(0,0)<0;1,0> 32:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_PFB" LBL "\n" \
      "L_PFE" LBL ":\n"

#define CUTLASS_BF16_ADV_V_0() "add (M1_NM, 1) PLV_Y(0,0)<1> PLV_Y(0,0)<0;1,0> 32:d\n"
#define CUTLASS_BF16_ADV_V_1() "mov (M1_NM, 1) PLV_Y(0,0)<1> PLK_Y(0,0)<0;1,0>\n"

#define CUTLASS_BF16_RELOAD_PNEXT_0() ""
#define CUTLASS_BF16_RELOAD_PNEXT_1() "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n"

#define CUTLASS_BF16_OOL_PAGED_0(LBL) ""
#define CUTLASS_BF16_OOL_PAGED_1(LBL) \
      "L_KB" LBL ":\n" \
      CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE(LBL, 6) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_KE" LBL "\n" \
      "L_PFB" LBL ":\n" \
      CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE(LBL, 7) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_PFE" LBL "\n"

#define CUTLASS_BF16_LOOP2_SET_KV_0(LBL) \
      "shl (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_BF16_LOOP2_SET_KV_1(LBL) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0>\n" \
      CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW(LBL, 8) \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_BF16_LOOP2_SET_V_0(LBL) \
      "shl (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

#define CUTLASS_BF16_LOOP2_SET_V_1(LBL) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0>\n" \
      CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW(LBL, 9) \
      "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

// =================================================================================================
// Unified Monolithic BF16 Kernel Skeleton (Contig/Paged x 16SG/32SG)
// =================================================================================================
#define CUTLASS_FMHA_XE35_BF16_MONO_VISA(PF_DESC, LBL, PAGED) \
      "{\n" \
      CUTLASS_BF16_DECL_ALL(CUTLASS_BF16_DECL_PAGED_##PAGED) \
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
      CUTLASS_BF16_PROLOG_PF_##PAGED(PF_DESC, LBL) \
      CUTLASS_BF16_LOAD_K_INIT() \
      CUTLASS_BF16_QK_GEMM_BODY() \
      "fence_sw\n" \
      CUTLASS_BF16_ROWMAX_32_SCALED() \
      /* Compute Tile 0 global max (+32.0f headroom) and spread; fall back to Loop 2 if spread > 96 */ \
      CUTLASS_BF16_REDUCE32(max, VT0) \
      CUTLASS_BF16_REDUCE32(min, VT1) \
      "add (M1_NM, 1) VT0(0,0)<1> VT0(0,0)<0;1,0> 0x42000000:f\n" \
      "add (M1_NM, 1) VT1(0,0)<1> VT0(0,0)<0;1,0> (-)VT1(0,0)<0;1,0>\n" \
      "cmp.gt (M1_NM, 1) P_LP VT1(0,0)<0;1,0> 0x42C00000:f\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_AFTER_QK" LBL "\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1> VT0(0,0)<0;1,0>\n" \
      "mov (M1_NM, 16) V_M1(0,0)<1> VT0(0,0)<0;1,0>\n" \
      CUTLASS_BF16_T0_ADV_K_##PAGED(LBL) \
      "fence_sw\n" \
      "jmp (M1_NM, 1) L_SM_ENTRY" LBL "\n" \
      /* Loop 1: Unmasked fast path (fixed scalar max V_M0, EMVEC32, 3-acc rowsum, unbroken PV) */ \
      "L_LOOP1_TOP" LBL ":\n" \
      CUTLASS_BF16_QK_GEMM_BODY() \
      CUTLASS_BF16_LOOP1_ADV_K_##PAGED(LBL) \
      "fence_sw\n" \
      "L_SM_ENTRY" LBL ":\n" \
      "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
      CUTLASS_BF16_EMVEC32_LOOP1(CUTLASS_BF16_MID_PF_##PAGED(PF_DESC, LBL)) \
      CUTLASS_BF16_END_SM_PF_##PAGED(LBL) \
      "fence_sw\n" \
      CUTLASS_BF16_XMX_ROWSUM_32x32() \
      "fence_sw\n" \
      CUTLASS_BF16_PV_GEMM_32x32( \
          CUTLASS_BF16_ADV_V_##PAGED(), \
          CUTLASS_BF16_RELOAD_PNEXT_##PAGED() \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[%0+(0,0)]\n" \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[%0+(0,16)]\n" \
          "fence_sw\n") \
      "fence_sw\n" \
      CUTLASS_BF16_ACCUM_DEN() \
      "and (M1_NM, 1)  VT0_D(0,0)<1>  HOT_D(0,10)<0;1,0> 15:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VT0_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_OV_CHK" LBL "\n" \
      "L_OV_RET" LBL ":\n" \
      "(P_NEXT) jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
      /* Final overflow check on Loop 1 exit (covers unmasked_tiles < 16 or % 16 != 0) */ \
      CUTLASS_BF16_CHECK_OVERFLOW(LBL) \
      "jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      /* Out-of-line every-16-tile overflow guard: if > 1e20f/inf/NaN, wipe and restart in Loop 2 */ \
      "L_OV_CHK" LBL ":\n" \
      CUTLASS_BF16_CHECK_OVERFLOW(LBL) \
      "jmp (M1_NM, 1) L_OV_RET" LBL "\n" \
      "L_OV_RESTART" LBL ":\n" \
      CUTLASS_BF16_RESET_STATE() \
      "jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      CUTLASS_BF16_OOL_PAGED_##PAGED(LBL) \
      /* Loop 2: Exact per-row online softmax (masked tail + overflow/spread fallback) */ \
      "L_LOOP2_CHECK" LBL ":\n" \
      "cmp.ge (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
      "L_LOOP2_TOP" LBL ":\n" \
      CUTLASS_BF16_LOOP2_SET_KV_##PAGED(LBL) \
      CUTLASS_BF16_LOAD_K_INIT() \
      CUTLASS_BF16_QK_GEMM_BODY() \
      "fence_sw\n" \
      "L_LOOP2_AFTER_QK" LBL ":\n" \
      CUTLASS_BF16_LOOP2_SET_V_##PAGED(LBL) \
      CUTLASS_BF16_LOOP2_MASK_32() \
      "fence_sw\n" \
      CUTLASS_BF16_ROWMAX_32_SCALED() \
      CUTLASS_BF16_LOOP2_RESCALE_HALF(0, 1, V_M0, R_DEN0, VTA_F) \
      CUTLASS_BF16_LOOP2_RESCALE_HALF(2, 3, V_M1, R_DEN1, VTB_F) \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[%1+(0,0)]\n" \
      "fence_sw\n" \
      CUTLASS_BF16_LOOP2_SM_BLK(0, 0, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_LOOP2_SM_BLK(0, 1, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_LOOP2_SM_BLK(1, 0, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_LOOP2_SM_BLK(1, 1, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_LOOP2_SM_BLK(2, 0, V_M1, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_LOOP2_SM_BLK(2, 1, V_M1, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_BF16_LOOP2_SM_BLK(3, 0, V_M1, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_LOOP2_SM_BLK(3, 1, V_M1, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_BF16_XMX_ROWSUM_32x32() \
      "fence_sw\n" \
      CUTLASS_BF16_PV_GEMM_32x32("", "") \
      "fence_sw\n" \
      CUTLASS_BF16_ACCUM_DEN() \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      /* Epilogue: normalize O by inv(R_DEN), convert to BF16, block-2D store */ \
      "L_EPILOG" LBL ":\n" \
      CUTLASS_BF16_EPILOGUE_STORE_O() \
      "}\n"

template <int NumSGs, bool PagedKV>
struct Xe35Bf16MonoKernel {
  static_assert(NumSGs == 16 || NumSGs == 32, "Xe35Bf16MonoKernel supports NumSGs == 16 or 32");
  Xe35Bf16MonoParams params;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    auto const& p = params;
    auto const w = detail::xe35_mono_compute_work<NumSGs, 32>(item, p);
    if (!w.valid) {
      return;
    }

    uint16_t const* Qh = p.q + int64_t(w.b) * p.stride_q_batch + int64_t(w.hq)  * p.stride_q_head;
    uint16_t const* Kh = p.k + int64_t(w.b) * p.stride_k_batch + int64_t(w.hkv) * p.stride_k_head;
    uint16_t const* Vh = p.v + int64_t(w.b) * p.stride_v_batch + int64_t(w.hkv) * p.stride_v_head;
    uint16_t*       Oh = p.o + int64_t(w.b) * p.stride_o_batch + int64_t(w.hq)  * p.stride_o_head;

    constexpr int pfW = PagedKV ? 128 : 32;
    constexpr int pfH = PagedKV ? (32 / NumSGs) : (32 / (NumSGs / 4));
    int const pf_col = PagedKV ? 0 : ((w.sg_id & 3) * 32);
    int const pf_row = PagedKV ? (w.sg_id * pfH) : ((w.sg_id >> 2) * pfH);

    int init_kv_y = 0;
    uint32_t pt_in = 0u;
    if constexpr (PagedKV) {
      auto const pk = detail::xe35_mono_pack_paged_kv<5>(p, w, pf_row);
      init_kv_y = pk.init_kv_y;
      pt_in = pk.pt_in;
    }

    cute::intel::Block2D pl_k, pl_v, pl_pfk, pl_pfv, pl_q;
    pl_k.init(Kh, 256, p.kv_rows_surface, p.pitch_k_bytes, 16, 16, 1);
    pl_k.set_xy(0, init_kv_y);
    pl_v.init(Vh, 256, p.kv_rows_surface, p.pitch_v_bytes, 16, 32, 2);
    pl_v.set_xy(0, init_kv_y);
    pl_pfk.init(Kh, 256, p.kv_rows_surface, p.pitch_k_bytes, pfW, pfH, 1);
    pl_pfk.set_xy(pf_col, init_kv_y + pf_row);
    pl_pfv.init(Vh, 256, p.kv_rows_surface, p.pitch_v_bytes, pfW, pfH, 1);
    pl_pfv.set_xy(pf_col, init_kv_y + pf_row);
    pl_q.init(Qh, 256, p.seq_len_qo, p.pitch_q_bytes, 16, 32, 2);
    pl_q.set_xy(0, w.q0);

    uint32_t const hot_in = detail::xe35_mono_pack_hot<false>(w, p, Oh, p.softmax_scale_log2);

    if constexpr (NumSGs == 16 && !PagedKV) {
      asm volatile(
          CUTLASS_FMHA_XE35_BF16_MONO_VISA("d16.32x8nn", "_bfm16_c", 0)
          :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload),
             "rw.u"(pl_q.payload), "rw"(hot_in));
    } else if constexpr (NumSGs == 32 && !PagedKV) {
      asm volatile(
          CUTLASS_FMHA_XE35_BF16_MONO_VISA("d16.32x4nn", "_bfm32_c", 0)
          :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload),
             "rw.u"(pl_q.payload), "rw"(hot_in));
    } else if constexpr (NumSGs == 16 && PagedKV) {
      asm volatile(
          CUTLASS_FMHA_XE35_BF16_MONO_VISA("d16.128x2nn", "_bfm16_p", 1)
          :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload),
             "rw.u"(pl_q.payload), "rw"(hot_in), "rw"(pt_in));
    } else if constexpr (NumSGs == 32 && PagedKV) {
      asm volatile(
          CUTLASS_FMHA_XE35_BF16_MONO_VISA("d16.128x1nn", "_bfm32_p", 1)
          :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload),
             "rw.u"(pl_q.payload), "rw"(hot_in), "rw"(pt_in));
    }
#else
    (void)item;
#endif
  }
};

#undef CUTLASS_FMHA_XE35_BF16_MONO_VISA
#undef CUTLASS_BF16_LOOP2_SET_V_1
#undef CUTLASS_BF16_LOOP2_SET_V_0
#undef CUTLASS_BF16_LOOP2_SET_KV_1
#undef CUTLASS_BF16_LOOP2_SET_KV_0
#undef CUTLASS_BF16_OOL_PAGED_1
#undef CUTLASS_BF16_OOL_PAGED_0
#undef CUTLASS_BF16_RELOAD_PNEXT_1
#undef CUTLASS_BF16_RELOAD_PNEXT_0
#undef CUTLASS_BF16_ADV_V_1
#undef CUTLASS_BF16_ADV_V_0
#undef CUTLASS_BF16_END_SM_PF_1
#undef CUTLASS_BF16_END_SM_PF_0
#undef CUTLASS_BF16_MID_PF_1
#undef CUTLASS_BF16_MID_PF_0
#undef CUTLASS_BF16_LOOP1_ADV_K_1
#undef CUTLASS_BF16_LOOP1_ADV_K_0
#undef CUTLASS_BF16_T0_ADV_K_1
#undef CUTLASS_BF16_T0_ADV_K_0
#undef CUTLASS_BF16_PROLOG_PF_1
#undef CUTLASS_BF16_PROLOG_PF_0
#undef CUTLASS_BF16_EPILOGUE_STORE_O
#undef CUTLASS_BF16_EPILOG_INV_DEN
#undef CUTLASS_BF16_EPILOG_BAND
#undef CUTLASS_BF16_EPILOG_TILE
#undef CUTLASS_BF16_EPILOG_ROW
#undef CUTLASS_BF16_LOOP2_SM_BLK
#undef CUTLASS_BF16_LOOP2_EXP_PAIR
#undef CUTLASS_BF16_LOOP2_RESCALE_HALF
#undef CUTLASS_BF16_RESCALE_O_ROW
#undef CUTLASS_BF16_LOOP2_MASK_32
#undef CUTLASS_BF16_MASK_ROW8
#undef CUTLASS_BF16_MASK_ROW
#undef CUTLASS_BF16_CONTIG_PF_PAIR
#undef CUTLASS_BF16_PAGED_PF_IMM
#undef CUTLASS_BF16_PAGED_RESOLVE_TILE_ROW
#undef CUTLASS_BF16_PAGED_RESOLVE_PAGE_BASE
#undef CUTLASS_BF16_CHECK_OVERFLOW
#undef CUTLASS_BF16_ACCUM_DEN
#undef CUTLASS_BF16_PV_GEMM_32x32
#undef CUTLASS_BF16_PV_STAGE
#undef CUTLASS_BF16_PV_COL
#undef CUTLASS_BF16_XMX_ROWSUM_32x32
#undef CUTLASS_BF16_EMVEC32_LOOP1
#undef CUTLASS_BF16_EMVEC_STEP
#undef CUTLASS_BF16_REDUCE32
#undef CUTLASS_BF16_ROWMAX_32_SCALED
#undef CUTLASS_BF16_ROWMAX_8
#undef CUTLASS_BF16_ROWMAX_1
#undef CUTLASS_BF16_QK_GEMM_BODY
#undef CUTLASS_BF16_QK_DPAS8_ACC
#undef CUTLASS_BF16_QK_DPAS8_INIT
#undef CUTLASS_BF16_LOAD_K_INIT
#undef CUTLASS_BF16_RESET_STATE
#undef CUTLASS_BF16_ZERO_O_ROW
#undef CUTLASS_BF16_ZERO_O_COL
#undef CUTLASS_BF16_DECL_ALL
#undef CUTLASS_BF16_DECL_PAGED_1
#undef CUTLASS_BF16_DECL_PAGED_0
#undef CUTLASS_BF16_DECL_STG
#undef CUTLASS_BF16_DECL_P_ROW
#undef CUTLASS_BF16_DECL_S_ROW
#undef CUTLASS_BF16_DECL_Q_BLK
#undef CUTLASS_BF16_DECL_O_ROW

namespace detail {

// Xe3p zebin pass for BF16 EMVEC32 (bit-exact):
//   - Retargets Loop 1's 32x mad(32) dst -> acc0,2,4,6 with explicit {A@2}/{M@4} WAR SWSB.
//   - Retargets Loop 1's 64x math.exp(16) src0 -> acc0..7 while keeping dst = GRF AA_s
//     so the subsequent 2x mov(16):bf reads GRF directly.
inline int xe35_patch_zebin_bf16_emvec32(std::vector<uint8_t>& bin, char const* kernel_name) {
  int total_mads = 0;
  xe35_for_each_kernel_text_section(bin, kernel_name, 64, [&](uint8_t* p, size_t nbytes) {
    auto const offs = xe35_collect_isa_offsets(p, nbytes);
            std::array<Xe35EmvecStep, 32> steps{};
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

} // namespace detail

} // namespace MHA_NAMESPACE::device

#endif // INTEL_TARGET_XE35
