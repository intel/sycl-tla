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
    \brief Xe3p (CRI) monolithic 512-GRF inline-vISA BF16 hdim256 prefill kernel using
    2-SG D-Split (32Q x 32K x 256D per SG-pair, 128 B/DPAS L1 intensity, 0 GRF spill).

    Why 2-SG D-Split breaks the 327 TF L1-bandwidth wall on CRI SKU1 (625 TF BF16, 256 B/cyc L1):
      - A single-SG 16Q x 256D tile reads 4096/16 = 256 B/DPAS from L1, capping throughput at 327 TF.
      - Splitting D=256 across an adjacent SG pair (Even SG owns D=0..127, Odd SG owns D=128..255)
        gives EACH subgroup a full 32Q x 32K x 128D tile (128 B/DPAS = 655 TF L1 ceiling!):
          * O_0..3_0..7 : 256 GRFs (4 x 64-GRF align=GRFx2 blocks, %4 == (B+2)%4)
          * Q_BLK0..3   : 128 GRFs (4 x 32-GRF align=GRFx2 blocks, even; resident 32Q x 128D BF16)
          * BIG         : 102 GRFs (align=GRFx2 at even base B; P[0..32) %4==B%4 | S[1..65) odd |
                                    VB1/RS[35..67) odd | KB/VB0/S_PEER[67..99) odd | R_DEN0/R_BS0/V_M0[99..102))
          * Tmp         :   8 GRFs (AA_0..3)
          * Payloads/CTL:   7-8 GRFs (%0..%6 [+ %7 PT for PagedKV])
          -> ~501 GRFs total, 0 B spill, 0-BC across all 328 Mono DPAS.
      - Per-pair synchronization uses hardware named barriers (nbarrier IDs 1..NumSGs/2, count=2),
        so causal Q-tile pairs with different K-tile counts never stall or deadlock each other.
      - Softmax work is split 16 Q-rows per SG (16 EMVEC32 steps per SG = half the softmax overhead
        of hdim128!), exchanging 2 KB S-half + 1 KB P-half through 6.25 KB/pair SLM (3200 B/SG).
      - Uses `xe35_patch_zebin_bf16_emvec16` for bit-exact acc0..7 16-step EMVEC patching.
      - Note on IGC named-barrier counting: when instantiating multiple `NumSGs` variants in a
        single non-split translation unit, link with `-fsycl-device-code-split=per_kernel` so each
        device image allocates only its own `NumSGs / 2` named barriers.
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <cute/config.hpp>
#include <cute/arch/xe_named_barrier.hpp>
#include <cute/arch/xe_util.hpp>
#include <cute/util/sycl_vec.hpp>

#include "utils/mha_xe35_bf16_mono_isa.hpp"
#include "utils/mha_xe35_mono_common.hpp"
#include "utils/mha_xe35_f16_mono_macros.hpp"

#include <cstdint>

namespace MHA_NAMESPACE::device {

// -------------------------------------------------------------------------------------------------
// 2-SG D-Split BF16 hdim256 vISA declarations & pair-exchange building blocks
// (Shared QK/PV/EMVEC-step/Epilogue/PagedKV macros come from mha_xe35_f16_mono_macros.hpp)
// -------------------------------------------------------------------------------------------------

#define CUTLASS_D256_DECL_Q_BLK_ALIGN(B, K0, K1, ALIGN) \
      ".decl Q_BLK" #B " v_type=G type=UD num_elts=512 align=" #ALIGN "\n" \
      ".decl Q_0_" #K0 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",0>\n" \
      ".decl Q_1_" #K0 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",256>\n" \
      ".decl Q_2_" #K0 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",512>\n" \
      ".decl Q_3_" #K0 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",768>\n" \
      ".decl Q_0_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1024>\n" \
      ".decl Q_1_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1280>\n" \
      ".decl Q_2_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1536>\n" \
      ".decl Q_3_" #K1 " v_type=G type=UD num_elts=64 alias=<Q_BLK" #B ",1792>\n"

#define CUTLASS_D256_DECL_Q_BLK(B, K0, K1) CUTLASS_D256_DECL_Q_BLK_ALIGN(B, K0, K1, GRFx2)

#define CUTLASS_D256_DECL_S_ROW(M, A0, A1) \
      ".decl S_" #M "_0    v_type=G type=F  num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl S_" #M "_0_UD v_type=G type=UD num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl S_" #M "_1    v_type=G type=F  num_elts=128 alias=<BIG," #A1 ">\n" \
      ".decl S_" #M "_1_UD v_type=G type=UD num_elts=128 alias=<BIG," #A1 ">\n"

#define CUTLASS_D256_DECL_P_ROW(M, A0, A1) \
      ".decl P_" #M "_0    v_type=G type=UD num_elts=64  alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_0_BF v_type=G type=BF num_elts=128 alias=<BIG," #A0 ">\n" \
      ".decl P_" #M "_1    v_type=G type=UD num_elts=64  alias=<BIG," #A1 ">\n" \
      ".decl P_" #M "_1_BF v_type=G type=BF num_elts=128 alias=<BIG," #A1 ">\n" \
      ".decl P_BLK" #M "   v_type=G type=UD num_elts=128 alias=<BIG," #A0 ">\n"

#define CUTLASS_D256_DECL_PAGED_0 ""
#define CUTLASS_D256_DECL_PAGED_1 \
      ".decl PT_D   v_type=G type=D  num_elts=16   alias=<%7,0>\n" \
      ".decl PT_Q   v_type=G type=UQ num_elts=8    alias=<%7,0>\n"

#define CUTLASS_D256_DECL_COMMON_HEAD(PT_DECLS) \
      MHA_XE35_DECLARE_INPUTS(%5) \
      ".decl SLM_D  v_type=G type=D  num_elts=16   alias=<%6,0>\n" \
      ".decl SLM_UD v_type=G type=UD num_elts=16   alias=<%6,0>\n" \
      ".decl NBAR_ID  v_type=G type=UB num_elts=1  alias=<%6,32>\n" \
      ".decl NBAR_CNT v_type=G type=UB num_elts=1  alias=<%6,33>\n" \
      PT_DECLS

#define CUTLASS_D256_DECL_COMMON_TMP() \
      ".decl AA_0   v_type=G type=F  num_elts=32   align=wordx32\n" \
      ".decl AA_1   v_type=G type=F  num_elts=32   align=wordx32\n" \
      ".decl AA_2   v_type=G type=F  num_elts=32   align=wordx32\n" \
      ".decl AA_3   v_type=G type=F  num_elts=32   align=wordx32\n" \
      ".decl VTA_Q  v_type=G type=UQ num_elts=16   alias=<AA_0,0>\n" \
      ".decl VTA_D  v_type=G type=D  num_elts=32   alias=<AA_0,0>\n" \
      ".decl VTA_F  v_type=G type=F  num_elts=16   alias=<AA_0,0>\n" \
      ".decl VTB_F  v_type=G type=F  num_elts=16   alias=<AA_1,0>\n" \
      ".decl VTB_UD v_type=G type=UD num_elts=16   alias=<AA_1,0>\n" \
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
      ".decl TPM    v_type=P num_elts=16\n"

// AlignBank=0: compact 98-GRF BIG + wordx32 alignment for always_inline PD-mixed callers
// (prevents outer-loop spill bleed into the innermost prefill loop).
#define CUTLASS_D256_DECL_ALL_0(PT_DECLS) \
      ".decl BIG    v_type=G type=UD num_elts=1568 align=wordx32\n" \
      CUTLASS_D256_DECL_COMMON_HEAD(PT_DECLS) \
      ".decl V_M0      v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_DEN0    v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_DEN0_UD v_type=G type=UD num_elts=16   alias=<R_DEN0,0>\n" \
      ".decl R_BS0     v_type=G type=F  num_elts=16   align=GRF\n" \
      ".decl R_BS0_UD  v_type=G type=UD num_elts=16   alias=<R_BS0,0>\n" \
      CUTLASS_D256_DECL_COMMON_TMP() \
      CUTLASS_F16_DECL_O_ROW_ALIGN(0, O0_BUF, wordx32) \
      CUTLASS_F16_DECL_O_ROW_ALIGN(1, O1_BUF, wordx32) \
      CUTLASS_F16_DECL_O_ROW_ALIGN(2, O2_BUF, wordx32) \
      CUTLASS_F16_DECL_O_ROW_ALIGN(3, O3_BUF, wordx32) \
      CUTLASS_D256_DECL_Q_BLK_ALIGN(0, 0, 1, wordx32) \
      CUTLASS_D256_DECL_Q_BLK_ALIGN(1, 2, 3, wordx32) \
      CUTLASS_D256_DECL_Q_BLK_ALIGN(2, 4, 5, wordx32) \
      CUTLASS_D256_DECL_Q_BLK_ALIGN(3, 6, 7, wordx32) \
      CUTLASS_D256_DECL_S_ROW(0,    0,  512) \
      CUTLASS_D256_DECL_S_ROW(1, 1024, 1536) \
      CUTLASS_D256_DECL_S_ROW(2, 2048, 2560) \
      CUTLASS_D256_DECL_S_ROW(3, 3072, 3584) \
      CUTLASS_D256_DECL_P_ROW(0,    0,  256) \
      CUTLASS_D256_DECL_P_ROW(1,  512,  768) \
      CUTLASS_D256_DECL_P_ROW(2, 1024, 1280) \
      CUTLASS_D256_DECL_P_ROW(3, 1536, 1792) \
      ".decl VB1     v_type=G type=UD num_elts=512 alias=<BIG,2048>\n" \
      ".decl VB1_0_0 v_type=G type=UD num_elts=128 alias=<BIG,2048>\n" \
      ".decl VB1_0_1 v_type=G type=UD num_elts=128 alias=<BIG,2560>\n" \
      ".decl VB1_1_0 v_type=G type=UD num_elts=128 alias=<BIG,3072>\n" \
      ".decl VB1_1_1 v_type=G type=UD num_elts=128 alias=<BIG,3584>\n" \
      ".decl RS_BO   v_type=G type=UD num_elts=128 alias=<BIG,2048>\n" \
      ".decl RS_D0   v_type=G type=F  num_elts=128 alias=<BIG,2560>\n" \
      ".decl RS_D1   v_type=G type=F  num_elts=128 alias=<BIG,3584>\n" \
      ".decl KB0     v_type=G type=UD num_elts=256 alias=<BIG,4096>\n" \
      ".decl KB1     v_type=G type=UD num_elts=256 alias=<BIG,5120>\n" \
      ".decl KB0_0   v_type=G type=UD num_elts=128 alias=<BIG,4096>\n" \
      ".decl KB0_1   v_type=G type=UD num_elts=128 alias=<BIG,4608>\n" \
      ".decl KB1_0   v_type=G type=UD num_elts=128 alias=<BIG,5120>\n" \
      ".decl KB1_1   v_type=G type=UD num_elts=128 alias=<BIG,5632>\n" \
      ".decl VB0     v_type=G type=UD num_elts=512 alias=<BIG,4096>\n" \
      ".decl VB0_0_0 v_type=G type=UD num_elts=128 alias=<BIG,4096>\n" \
      ".decl VB0_0_1 v_type=G type=UD num_elts=128 alias=<BIG,4608>\n" \
      ".decl VB0_1_0 v_type=G type=UD num_elts=128 alias=<BIG,5120>\n" \
      ".decl VB0_1_1 v_type=G type=UD num_elts=128 alias=<BIG,5632>\n" \
      ".decl S_PEER_0    v_type=G type=F  num_elts=128 alias=<BIG,4096>\n" \
      ".decl S_PEER_0_UD v_type=G type=UD num_elts=128 alias=<BIG,4096>\n" \
      ".decl S_PEER_1    v_type=G type=F  num_elts=128 alias=<BIG,4608>\n" \
      ".decl S_PEER_1_UD v_type=G type=UD num_elts=128 alias=<BIG,4608>\n" \
      ".decl S_PEER_2    v_type=G type=F  num_elts=128 alias=<BIG,5120>\n" \
      ".decl S_PEER_2_UD v_type=G type=UD num_elts=128 alias=<BIG,5120>\n" \
      ".decl S_PEER_3    v_type=G type=F  num_elts=128 alias=<BIG,5632>\n" \
      ".decl S_PEER_3_UD v_type=G type=UD num_elts=128 alias=<BIG,5632>\n" \
      CUTLASS_F16_DECL_STG(0,    0) \
      CUTLASS_F16_DECL_STG(1,  512) \
      CUTLASS_F16_DECL_STG(2, 1024) \
      CUTLASS_F16_DECL_STG(3, 1536)

// AlignBank=1: 0-BC 102-GRF BIG + GRFx2 alignment for standalone BF16 d256 Mono (0 B spill).
#define CUTLASS_D256_DECL_ALL_1(PT_DECLS) \
      ".decl BIG    v_type=G type=UD num_elts=1632 align=GRFx2\n" \
      CUTLASS_D256_DECL_COMMON_HEAD(PT_DECLS) \
      ".decl V_M0      v_type=G type=F  num_elts=16   alias=<BIG,6464>\n" \
      ".decl R_DEN0    v_type=G type=F  num_elts=16   alias=<BIG,6336>\n" \
      ".decl R_DEN0_UD v_type=G type=UD num_elts=16   alias=<BIG,6336>\n" \
      ".decl R_BS0     v_type=G type=F  num_elts=16   alias=<BIG,6400>\n" \
      ".decl R_BS0_UD  v_type=G type=UD num_elts=16   alias=<BIG,6400>\n" \
      CUTLASS_D256_DECL_COMMON_TMP() \
      CUTLASS_F16_DECL_O_ROW(0, O0_BUF) \
      CUTLASS_F16_DECL_O_ROW(1, O1_BUF) \
      CUTLASS_F16_DECL_O_ROW(2, O2_BUF) \
      CUTLASS_F16_DECL_O_ROW(3, O3_BUF) \
      CUTLASS_D256_DECL_Q_BLK(0, 0, 1) \
      CUTLASS_D256_DECL_Q_BLK(1, 2, 3) \
      CUTLASS_D256_DECL_Q_BLK(2, 4, 5) \
      CUTLASS_D256_DECL_Q_BLK(3, 6, 7) \
      CUTLASS_D256_DECL_S_ROW(0,   64,  576) \
      CUTLASS_D256_DECL_S_ROW(1, 1088, 1600) \
      CUTLASS_D256_DECL_S_ROW(2, 2112, 2624) \
      CUTLASS_D256_DECL_S_ROW(3, 3136, 3648) \
      CUTLASS_D256_DECL_P_ROW(0,    0,  256) \
      CUTLASS_D256_DECL_P_ROW(1,  512,  768) \
      CUTLASS_D256_DECL_P_ROW(2, 1024, 1280) \
      CUTLASS_D256_DECL_P_ROW(3, 1536, 1792) \
      ".decl VB1     v_type=G type=UD num_elts=512 alias=<BIG,2240>\n" \
      ".decl VB1_0_0 v_type=G type=UD num_elts=128 alias=<BIG,2240>\n" \
      ".decl VB1_0_1 v_type=G type=UD num_elts=128 alias=<BIG,2752>\n" \
      ".decl VB1_1_0 v_type=G type=UD num_elts=128 alias=<BIG,3264>\n" \
      ".decl VB1_1_1 v_type=G type=UD num_elts=128 alias=<BIG,3776>\n" \
      ".decl RS_BO   v_type=G type=UD num_elts=128 alias=<BIG,2240>\n" \
      ".decl RS_D0   v_type=G type=F  num_elts=128 alias=<BIG,2752>\n" \
      ".decl RS_D1   v_type=G type=F  num_elts=128 alias=<BIG,3776>\n" \
      ".decl KB0     v_type=G type=UD num_elts=256 alias=<BIG,4288>\n" \
      ".decl KB1     v_type=G type=UD num_elts=256 alias=<BIG,5312>\n" \
      ".decl KB0_0   v_type=G type=UD num_elts=128 alias=<BIG,4288>\n" \
      ".decl KB0_1   v_type=G type=UD num_elts=128 alias=<BIG,4800>\n" \
      ".decl KB1_0   v_type=G type=UD num_elts=128 alias=<BIG,5312>\n" \
      ".decl KB1_1   v_type=G type=UD num_elts=128 alias=<BIG,5824>\n" \
      ".decl VB0     v_type=G type=UD num_elts=512 alias=<BIG,4288>\n" \
      ".decl VB0_0_0 v_type=G type=UD num_elts=128 alias=<BIG,4288>\n" \
      ".decl VB0_0_1 v_type=G type=UD num_elts=128 alias=<BIG,4800>\n" \
      ".decl VB0_1_0 v_type=G type=UD num_elts=128 alias=<BIG,5312>\n" \
      ".decl VB0_1_1 v_type=G type=UD num_elts=128 alias=<BIG,5824>\n" \
      ".decl S_PEER_0    v_type=G type=F  num_elts=128 alias=<BIG,4288>\n" \
      ".decl S_PEER_0_UD v_type=G type=UD num_elts=128 alias=<BIG,4288>\n" \
      ".decl S_PEER_1    v_type=G type=F  num_elts=128 alias=<BIG,4800>\n" \
      ".decl S_PEER_1_UD v_type=G type=UD num_elts=128 alias=<BIG,4800>\n" \
      ".decl S_PEER_2    v_type=G type=F  num_elts=128 alias=<BIG,5312>\n" \
      ".decl S_PEER_2_UD v_type=G type=UD num_elts=128 alias=<BIG,5312>\n" \
      ".decl S_PEER_3    v_type=G type=F  num_elts=128 alias=<BIG,5824>\n" \
      ".decl S_PEER_3_UD v_type=G type=UD num_elts=128 alias=<BIG,5824>\n" \
      CUTLASS_F16_DECL_STG(0,    0) \
      CUTLASS_F16_DECL_STG(1,  512) \
      CUTLASS_F16_DECL_STG(2, 1024) \
      CUTLASS_F16_DECL_STG(3, 1536)

#define CUTLASS_D256_DECL_ALL(PT_DECLS) CUTLASS_D256_DECL_ALL_1(PT_DECLS)

// Named barrier helpers for the 2-SG pair (independent of all other pairs in the WG).
#define CUTLASS_D256_NBAR_SIGNAL() \
      "lsc_fence.slm.none.group\n" \
      "nbarrier.signal NBAR_ID(0,0)<0;1,0> NBAR_CNT(0,0)<0;1,0>\n"

#define CUTLASS_D256_NBAR_WAIT() \
      "nbarrier.wait NBAR_ID(0,0)<0;1,0>\n"

#define CUTLASS_D256_NBAR_SYNC() \
      CUTLASS_D256_NBAR_SIGNAL() \
      CUTLASS_D256_NBAR_WAIT()

#define CUTLASS_D256_RESET_STATE() \
      CUTLASS_F16_ZERO_O_ROW(0) CUTLASS_F16_ZERO_O_ROW(1) \
      CUTLASS_F16_ZERO_O_ROW(2) CUTLASS_F16_ZERO_O_ROW(3) \
      "mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1>   0xFF800000:f\n" \
      "mov (M1_NM, 1)  HOT_D(0,10)<1> 0:d\n"

// Add 8 GRFs (128 floats): DST = SRC0 + SRC1.
#define CUTLASS_D256_ADD_S8(DST, SRC0, SRC1) \
      "add (M1_NM, 32) " #DST "(0,0)<1> " #SRC0 "(0,0)<1;1,0> " #SRC1 "(0,0)<1;1,0>\n" \
      "add (M1_NM, 32) " #DST "(2,0)<1> " #SRC0 "(2,0)<1;1,0> " #SRC1 "(2,0)<1;1,0>\n" \
      "add (M1_NM, 32) " #DST "(4,0)<1> " #SRC0 "(4,0)<1;1,0> " #SRC1 "(4,0)<1;1,0>\n" \
      "add (M1_NM, 32) " #DST "(6,0)<1> " #SRC0 "(6,0)<1;1,0> " #SRC1 "(6,0)<1;1,0>\n"

// 2-SG S half-swap through SLM (2 KB/SG):
//   Even SG (d_half=0) sends S_2..3, receives S_hi[0..15] -> S_0..1 = S_lo[0..15] + S_hi[0..15]
//   Odd  SG (d_half=1) sends S_0..1, receives S_lo[16..31] -> S_0..1 = S_hi[16..31] + S_lo[16..31]
// After completion, BOTH SGs hold their 16 Q-rows of full QK^T in S_0_0..S_1_1 (BIG[0..2048)).
#define CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, TAG, PREFETCH) \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,0)<0;1,0>\n" \
      "cmp.ne (M1_NM, 1) P_LP SLM_D(0,6)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_SS_O" LBL "_" #TAG "\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32    S_2_0_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+512]:a32  S_2_1_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1024]:a32 S_3_0_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1536]:a32 S_3_1_UD:d64x64t\n" \
      "jmp (M1_NM, 1) L_SS_D" LBL "_" #TAG "\n" \
      "L_SS_O" LBL "_" #TAG ":\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32    S_0_0_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+512]:a32  S_0_1_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1024]:a32 S_1_0_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1536]:a32 S_1_1_UD:d64x64t\n" \
      "L_SS_D" LBL "_" #TAG ":\n" \
      CUTLASS_D256_NBAR_SIGNAL() \
      PREFETCH \
      CUTLASS_D256_NBAR_WAIT() \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,1)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_0_UD:d64x64t flat[VT0_UD+0]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_1_UD:d64x64t flat[VT0_UD+512]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_2_UD:d64x64t flat[VT0_UD+1024]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_3_UD:d64x64t flat[VT0_UD+1536]:a32\n" \
      "fence_sw\n" \
      "(P_LP) jmp (M1_NM, 1) L_SA_O" LBL "_" #TAG "\n" \
      CUTLASS_D256_ADD_S8(S_0_0, S_0_0, S_PEER_0) \
      CUTLASS_D256_ADD_S8(S_0_1, S_0_1, S_PEER_1) \
      CUTLASS_D256_ADD_S8(S_1_0, S_1_0, S_PEER_2) \
      CUTLASS_D256_ADD_S8(S_1_1, S_1_1, S_PEER_3) \
      "jmp (M1_NM, 1) L_SA_D" LBL "_" #TAG "\n" \
      "L_SA_O" LBL "_" #TAG ":\n" \
      CUTLASS_D256_ADD_S8(S_0_0, S_2_0, S_PEER_0) \
      CUTLASS_D256_ADD_S8(S_0_1, S_2_1, S_PEER_1) \
      CUTLASS_D256_ADD_S8(S_1_0, S_3_0, S_PEER_2) \
      CUTLASS_D256_ADD_S8(S_1_1, S_3_1, S_PEER_3) \
      "L_SA_D" LBL "_" #TAG ":\n" \
      "fence_sw\n"

// Horizontal row-wise max across 32 keys for this SG's 16 Q rows (S_0_0..S_1_1) -> VTA_F(0..15).
#define CUTLASS_D256_ROWMAX_1(M, R, IDX) \
      "max (M1_NM, 16) VT0(0,0)<1> S_" #M "_0(" #R ",0)<1;1,0> S_" #M "_1(" #R ",0)<1;1,0>\n" \
      "max (M1_NM, 8)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,8)<1;1,0>\n" \
      "max (M1_NM, 4)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,4)<1;1,0>\n" \
      "max (M1_NM, 2)  VT0(0,0)<1> VT0(0,0)<1;1,0> VT0(0,2)<1;1,0>\n" \
      "max (M1_NM, 1)  VTA_F(0," #IDX ")<1> VT0(0,0)<0;1,0> VT0(0,1)<0;1,0>\n"

#define CUTLASS_D256_ROWMAX_16_SCALED() \
      CUTLASS_D256_ROWMAX_1(0, 0,  0) CUTLASS_D256_ROWMAX_1(0, 1,  1) \
      CUTLASS_D256_ROWMAX_1(0, 2,  2) CUTLASS_D256_ROWMAX_1(0, 3,  3) \
      CUTLASS_D256_ROWMAX_1(0, 4,  4) CUTLASS_D256_ROWMAX_1(0, 5,  5) \
      CUTLASS_D256_ROWMAX_1(0, 6,  6) CUTLASS_D256_ROWMAX_1(0, 7,  7) \
      CUTLASS_D256_ROWMAX_1(1, 0,  8) CUTLASS_D256_ROWMAX_1(1, 1,  9) \
      CUTLASS_D256_ROWMAX_1(1, 2, 10) CUTLASS_D256_ROWMAX_1(1, 3, 11) \
      CUTLASS_D256_ROWMAX_1(1, 4, 12) CUTLASS_D256_ROWMAX_1(1, 5, 13) \
      CUTLASS_D256_ROWMAX_1(1, 6, 14) CUTLASS_D256_ROWMAX_1(1, 7, 15) \
      "mul (M1_NM, 16) VTA_F(0,0)<1> VTA_F(0,0)<1;1,0> HOT_F(0,1)<0;1,0>\n"

#define CUTLASS_D256_REDUCE16(OP, REG) \
      #OP " (M1_NM, 8) " #REG "(0,0)<1> VTA_F(0,0)<1;1,0> VTA_F(0,8)<1;1,0>\n" \
      #OP " (M1_NM, 4) " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,4)<1;1,0>\n" \
      #OP " (M1_NM, 2) " #REG "(0,0)<1> " #REG "(0,0)<1;1,0> " #REG "(0,2)<1;1,0>\n" \
      #OP " (M1_NM, 1) " #REG "(0,0)<1> " #REG "(0,0)<0;1,0> " #REG "(0,1)<0;1,0>\n"

// Tile 0 pair-synchronized (max, min) reduction across all 32 Q rows (handles OOB rows cleanly).
#define CUTLASS_D256_TILE0_PAIR_SPREAD(LBL) \
      "mov (M1_NM, 8)  VT0_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8)  VT0_D(0,8)<1> VT0_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> HOT_D(0,8)<0;1,0> (-)HOT_D(0,9)<0;1,0>\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> VT1_D(0,0)<0;1,0> (-)SLM_D(0,7)<0;1,0>\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VT0_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VTA_F(0,0)<1> VTA_F(0,0)<0;1,0>\n" \
      CUTLASS_D256_REDUCE16(max, VT0) \
      CUTLASS_D256_REDUCE16(min, VTB_F) \
      "cmp.lt (M1_NM, 1) P_LP VT1_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) mov (M1_NM, 1) VT0(0,0)<1>   0xFF800000:f\n" \
      "(P_LP) mov (M1_NM, 1) VTB_F(0,0)<1> 0x7F800000:f\n" \
      "mov (M1_NM, 1) VT0(0,1)<1> VTB_F(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT1_UD+0]:a32 VT0_UD:d32x16t\n" \
      CUTLASS_D256_NBAR_SYNC() \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,5)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) VT0_UD:d32x16t flat[VT1_UD+0]:a32\n" \
      "lsc_load.slm (M1_NM, 1) VTB_UD:d32x16t flat[VT1_UD+64]:a32\n" \
      "fence_sw\n" \
      "max (M1_NM, 1) VT0(0,0)<1> VT0(0,0)<0;1,0> VTB_F(0,0)<0;1,0>\n" \
      "min (M1_NM, 1) VT1(0,0)<1> VT0(0,1)<0;1,0> VTB_F(0,1)<0;1,0>\n"

// 16-step Loop 1 EMVEC32 pipeline (HALF the softmax work of hdim128!) patched by
// xe35_patch_zebin_bf16_emvec16: converts S_0_0..S_1_1 (16Q x 32K) -> P_0_0_BF..P_1_1_BF.
#define CUTLASS_D256_EMVEC32_LOOP1_16STEP() \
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
      "exp (M1_NM, 16) AA_3(0,0)<1> AA_3(0,0)<1;1,0>\n" \
      "fence_sw\n" \
      "exp (M1_NM, 16) AA_3(1,0)<1> AA_3(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_1_1_BF(2,0)<1>  AA_2(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_1_1_BF(2,16)<1> AA_2(1,0)<1;1,0>\n" \
      "fence_sw\n" \
      "mov (M1_NM, 16) P_1_1_BF(3,0)<1>  AA_3(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) P_1_1_BF(3,16)<1> AA_3(1,0)<1;1,0>\n"

// 4-DPAS XMX rowsum of this SG's 16x32 BF16 P (P_0_0..P_1_1) -> R_BS0 (16 floats).
// The first 8 local PV DPAS can run before the rowsum results and the peer's P are needed.
#define CUTLASS_D256_XMX_ROWSUM_16x32(LOCAL_PV) \
      "mov (M1_NM, 32) RS_BO(0,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(2,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(4,0)<1> 0x3F803F80:ud\n" \
      "mov (M1_NM, 32) RS_BO(6,0)<1> 0x3F803F80:ud\n" \
      "fence_sw\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 %%null.0 RS_BO.0 P_0_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D1.0 %%null.0 RS_BO.0 P_1_0(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D0.0 RS_D0.0  RS_BO.0 P_0_1(0,0)\n" \
      "dpas.bf.bf.8.8 (M1, 16) RS_D1.0 RS_D1.0  RS_BO.0 P_1_1(0,0)\n" \
      LOCAL_PV \
      "mov (M1_NM, 2) R_BS0(0,0)<1>  RS_D0(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,2)<1>  RS_D0(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,4)<1>  RS_D0(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,6)<1>  RS_D0(6,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,8)<1>  RS_D1(0,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,10)<1> RS_D1(2,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,12)<1> RS_D1(4,0)<16;1,0>\n" \
      "mov (M1_NM, 2) R_BS0(0,14)<1> RS_D1(6,0)<16;1,0>\n"

// Both SGs keep their own 16 rows in P/O blocks 0..1 and the peer's rows in blocks 2..3.
// Loop 2 must rescale both halves before PV, so only Loop 1 issues LOCAL_PV here.
#define CUTLASS_D256_PV_FIRST_HALF(M0, M1) \
      CUTLASS_F16_PV_COL_ROWS(VB0, 0, 0, M0, M1, "bf") \
      CUTLASS_F16_PV_COL_ROWS(VB0, 1, 1, M0, M1, "bf")

#define CUTLASS_D256_EXCHANGE_P_AND_ROWSUM(LOCAL_PV, EXTRA_LOAD_AFTER_WAIT) \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,2)<0;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32   P_BLK0:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+512]:a32 P_BLK1:d64x64t\n" \
      CUTLASS_D256_NBAR_SIGNAL() \
      CUTLASS_D256_XMX_ROWSUM_16x32(LOCAL_PV) \
      CUTLASS_D256_NBAR_WAIT() \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,3)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) P_BLK2:d64x64t flat[VT0_UD+0]:a32\n" \
      "lsc_load.slm (M1_NM, 1) P_BLK3:d64x64t flat[VT0_UD+512]:a32\n" \
      EXTRA_LOAD_AFTER_WAIT \
      "fence_sw\n"

#define CUTLASS_D256_ACCUM_DEN() \
      "add (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> R_BS0(0,0)<1;1,0>\n" \
      "add (M1_NM, 1)  HOT_D(0,10)<1> HOT_D(0,10)<0;1,0> 1:d\n"

// Pair-synchronized overflow check (OOB-masked per SG, OR'd across both SGs in SLM at META+OFF).
#define CUTLASS_D256_PAIR_OVERFLOW_CHECK(LBL, RET_LBL, OFF0, OFF1) \
      "mov (M1_NM, 8)  VTA_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8)  VTA_D(0,8)<1> VTA_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> HOT_D(0,8)<0;1,0> (-)HOT_D(0,9)<0;1,0>\n" \
      "add (M1_NM, 1)  VT1_D(0,0)<1> VT1_D(0,0)<0;1,0> (-)SLM_D(0,7)<0;1,0>\n" \
      "mov (M1_NM, 16) VT0(0,0)<1>   R_DEN0(0,0)<1;1,0>\n" \
      "cmp.gt (M1_NM, 16) P_ZERO VTA_D(0,0)<1;1,0> VT1_D(0,0)<0;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "cmp.le (M1_NM, 16) P_OV VT0(0,0)<1;1,0> 0x60AD78EC:f\n" \
      "(P_OV.all) sel (M1_NM, 16) VT0_UD(0,0)<1> 0x0:ud 0x1:ud\n" \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT1_UD+" #OFF0 "]:a32 VT0_UD:d32x16t\n" \
      CUTLASS_D256_NBAR_SYNC() \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,5)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) VT0_UD:d32x16t flat[VT1_UD+" #OFF0 "]:a32\n" \
      "lsc_load.slm (M1_NM, 1) VTB_UD:d32x16t flat[VT1_UD+" #OFF1 "]:a32\n" \
      "fence_sw\n" \
      "or (M1_NM, 1) VT0_UD(0,0)<1> VT0_UD(0,0)<0;1,0> VTB_UD(0,0)<0;1,0>\n" \
      "cmp.eq (M1_NM, 1) P_LP VT0_UD(0,0)<0;1,0> 0x0:ud\n" \
      "(P_LP) jmp (M1_NM, 1) " RET_LBL "\n" \
      "jmp (M1_NM, 1) L_OV_RESTART" LBL "\n"

// Loop 2 causal + K-remainder masking over this SG's 16 Q rows (S_0_0..S_1_1) x 32 K keys.
#define CUTLASS_D256_MASK_ROW(M, R, Q_OFF) \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT1_D(0,0)<0;1,0> " #Q_OFF ":d\n" \
      "min (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> HOT_D(0,5)<0;1,0>\n" \
      "cmp.gt (M1_NM, 16) TPM VTA_D(0,0)<1;1,0> VT0_D(0,0)<0;1,0>\n" \
      "(TPM) mov (M1_NM, 16) S_" #M "_0(" #R ",0)<1> 0xFF800000:f\n" \
      "cmp.gt (M1_NM, 16) TPM VTA_D(1,0)<1;1,0> VT0_D(0,0)<0;1,0>\n" \
      "(TPM) mov (M1_NM, 16) S_" #M "_1(" #R ",0)<1> 0xFF800000:f\n"

#define CUTLASS_D256_MASK_ROW8(M, Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7) \
      CUTLASS_D256_MASK_ROW(M, 0, Q0) CUTLASS_D256_MASK_ROW(M, 1, Q1) \
      CUTLASS_D256_MASK_ROW(M, 2, Q2) CUTLASS_D256_MASK_ROW(M, 3, Q3) \
      CUTLASS_D256_MASK_ROW(M, 4, Q4) CUTLASS_D256_MASK_ROW(M, 5, Q5) \
      CUTLASS_D256_MASK_ROW(M, 6, Q6) CUTLASS_D256_MASK_ROW(M, 7, Q7)

#define CUTLASS_D256_LOOP2_MASK_16x32() \
      "shl (M1_NM, 1) HOT_D(0,3)<1> HOT_D(0,10)<0;1,0> 5:d\n" \
      "add (M1_NM, 1) VT1_D(0,0)<1> HOT_D(0,4)<0;1,0> SLM_D(0,7)<0;1,0>\n" \
      "mov (M1_NM, 8) VTA_D(0,0)<1> 0x76543210:uv\n" \
      "add (M1_NM, 8) VTA_D(0,8)<1> VTA_D(0,0)<1;1,0> 8:d\n" \
      "add (M1_NM, 16) VTA_D(0,0)<1> VTA_D(0,0)<1;1,0> HOT_D(0,3)<0;1,0>\n" \
      "add (M1_NM, 16) VTA_D(1,0)<1> VTA_D(0,0)<1;1,0> 16:d\n" \
      CUTLASS_D256_MASK_ROW8(0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_D256_MASK_ROW8(1, 8, 9, 10, 11, 12, 13, 14, 15)

#define CUTLASS_D256_RESCALE_O_HALF(M0, M1, SREG) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 0, SREG,  0) CUTLASS_F16_RESCALE_O_ROW(M0, 1, SREG,  1) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 2, SREG,  2) CUTLASS_F16_RESCALE_O_ROW(M0, 3, SREG,  3) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 4, SREG,  4) CUTLASS_F16_RESCALE_O_ROW(M0, 5, SREG,  5) \
      CUTLASS_F16_RESCALE_O_ROW(M0, 6, SREG,  6) CUTLASS_F16_RESCALE_O_ROW(M0, 7, SREG,  7) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 0, SREG,  8) CUTLASS_F16_RESCALE_O_ROW(M1, 1, SREG,  9) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 2, SREG, 10) CUTLASS_F16_RESCALE_O_ROW(M1, 3, SREG, 11) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 4, SREG, 12) CUTLASS_F16_RESCALE_O_ROW(M1, 5, SREG, 13) \
      CUTLASS_F16_RESCALE_O_ROW(M1, 6, SREG, 14) CUTLASS_F16_RESCALE_O_ROW(M1, 7, SREG, 15)

// Exchange denominators via the idle S-slot. Restore logical row order at the block2D stores.
#define CUTLASS_D256_EPILOGUE_STORE_O() \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,0)<0;1,0>\n" \
      "mov (M1_NM, 16) VT0(0,0)<1> R_DEN0(0,0)<1;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT1_UD+0]:a32 VT0_UD:d32x16t\n" \
      CUTLASS_D256_NBAR_SYNC() \
      "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,1)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) R_BS0_UD:d32x16t flat[VT1_UD+0]:a32\n" \
      "fence_sw\n" \
      CUTLASS_F16_EPILOG_INIT_O_PAYLOAD() \
      "add (M1_NM, 1) PLK_Y(0,0)<1> HOT_D(0,9)<0;1,0> SLM_D(0,7)<0;1,0>\n" \
      CUTLASS_F16_EPILOG_INV_DEN(R_DEN0) \
      CUTLASS_F16_EPILOG_BAND(0,  0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_EPILOG_BAND(1,  8, 8, 9, 10, 11, 12, 13, 14, 15) \
      "add (M1_NM, 1) PLK_Y(0,0)<1> HOT_D(0,9)<0;1,0> 16:d\n" \
      "add (M1_NM, 1) PLK_Y(0,0)<1> PLK_Y(0,0)<0;1,0> (-)SLM_D(0,7)<0;1,0>\n" \
      CUTLASS_F16_EPILOG_INV_DEN(R_BS0) \
      CUTLASS_F16_EPILOG_BAND(2,  0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_EPILOG_BAND(3,  8, 8, 9, 10, 11, 12, 13, 14, 15)

// A 32-SG WG shares one KV stream across the core. Smaller WGs need the shorter L1 lookahead.
#define CUTLASS_D256_PREFETCH_0(PF_DESC, PF_N) CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N)
#define CUTLASS_D256_PREFETCH_1(PF_DESC, PF_N) CUTLASS_F16_PF_ISSUE_##PF_N(PF_DESC)
#define CUTLASS_D256_EXTRA_PF_1(PREFETCH) ""
#define CUTLASS_D256_EXTRA_PF_2(PREFETCH) PREFETCH
#define CUTLASS_D256_ADVANCE_PF_1(PAGED, LBL) CUTLASS_F16_END_SM_PF_##PAGED(LBL, 2)
#define CUTLASS_D256_ADVANCE_PF_2(PAGED, LBL) CUTLASS_F16_END_SM_PF_##PAGED(LBL, 3)

#define CUTLASS_D256_PROLOG_PF_0(PF_DESC, PF_N, LBL, LEAD) \
      CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N) \
      CUTLASS_D256_EXTRA_PF_##LEAD(CUTLASS_F16_CONTIG_PF_PAIR(PF_DESC, PF_N))

#define CUTLASS_D256_PROLOG_PF_1(PF_DESC, PF_N, LBL, LEAD) \
      CUTLASS_F16_PAGED_PF_IMM(0, PF_DESC, PF_N, LBL, 0, ".ca.ca.uc") \
      CUTLASS_D256_EXTRA_PF_##LEAD(CUTLASS_F16_PAGED_PF_IMM(1, PF_DESC, PF_N, LBL, 1, ".ca.ca.uc")) \
      "mov (M1_NM, 1) VTA_D(0,2)<1> " #LEAD ":d\n" \
      CUTLASS_F16_PAGED_RESOLVE_TILE_ROW(LBL, 4, ".ca.ca.uc") \
      "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"

// -------------------------------------------------------------------------------------------------
// Unified 2-SG D-Split BF16 hdim256 Monolithic Kernel Skeleton (Contig/Paged x 2/4/8/16/32 SG)
// -------------------------------------------------------------------------------------------------
#define CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA(PF_DESC, PF_N, LBL, PAGED, LEAD, ALIGN_BANK) \
      "{\n" \
      CUTLASS_D256_DECL_ALL_##ALIGN_BANK(CUTLASS_D256_DECL_PAGED_##PAGED) \
      MHA_XE35_COPY_INPUTS() \
      /* Prologue: load resident Q half (32Q x 128D) and zero O / online-softmax state */ \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK0:d16.2x16x32nn flat[%4+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK1:d16.2x16x32nn flat[%4+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK2:d16.2x16x32nn flat[%4+(64,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK3:d16.2x16x32nn flat[%4+(96,0)]\n" \
      CUTLASS_D256_RESET_STATE() \
      "add (M1_NM, 1) HOT_D(0,11)<1> HOT_D(0,0)<0;1,0> -1:d\n" \
      "cmp.le (M1_NM, 1) P_LP HOT_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      /* Prime KV prefetch pipeline and compute Tile 0 partial QK^T + 2-SG S reduction */ \
      CUTLASS_D256_PROLOG_PF_##PAGED(PF_DESC, PF_N, LBL, LEAD) \
      CUTLASS_F16_LOAD_K_INIT() \
      CUTLASS_F16_QK_GEMM_BODY("bf") \
      "fence_sw\n" \
      CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, T0, CUTLASS_D256_PREFETCH_##PAGED(PF_DESC, PF_N)) \
      CUTLASS_D256_ROWMAX_16_SCALED() \
      CUTLASS_D256_TILE0_PAIR_SPREAD(LBL) \
      /* Use the smallest valid row maximum: each row has a unit-or-larger weight for PV. */ \
      "add (M1_NM, 1) VT0(0,0)<1> VT0(0,0)<0;1,0> (-)VT1(0,0)<0;1,0>\n" \
      "cmp.gt (M1_NM, 1) P_LP VT0(0,0)<0;1,0> 0x42000000:f\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_AFTER_S" LBL "\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1> VT1(0,0)<0;1,0>\n" \
      CUTLASS_F16_T0_ADV_K_##PAGED(LBL, ".ca.ca.uc") \
      "fence_sw\n" \
      "jmp (M1_NM, 1) L_SM_ENTRY" LBL "\n" \
      /* Loop 1: Unmasked fast path (128 B/DPAS, 16-step EMVEC32, overlapped rowsum + nbarrier) */ \
      "L_LOOP1_TOP" LBL ":\n" \
      CUTLASS_F16_QK_GEMM_BODY("bf") \
      CUTLASS_F16_LOOP1_ADV_K_##PAGED(LBL) \
      "fence_sw\n" \
                  CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, L1, CUTLASS_D256_PREFETCH_##PAGED(PF_DESC, PF_N)) \
      "L_SM_ENTRY" LBL ":\n" \
                  "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
                  CUTLASS_D256_EMVEC32_LOOP1_16STEP() \
      CUTLASS_D256_ADVANCE_PF_##LEAD(PAGED, LBL) \
      "fence_sw\n" \
                  CUTLASS_D256_EXCHANGE_P_AND_ROWSUM(CUTLASS_D256_PV_FIRST_HALF(0, 1), "") \
                  CUTLASS_F16_PV_GEMM_32x32_IMPL( \
                              CUTLASS_D256_PV_FIRST_HALF(2, 3), \
          CUTLASS_F16_ADV_V_##PAGED(), \
          CUTLASS_F16_RELOAD_PNEXT_##PAGED() \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(0,0)]\n" \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(0,16)]\n" \
          "fence_sw\n", "bf") \
      "fence_sw\n" \
      CUTLASS_D256_ACCUM_DEN() \
      "and (M1_NM, 1) VT0_D(0,0)<1> HOT_D(0,10)<0;1,0> 15:d\n" \
      "cmp.eq (M1_NM, 1) P_LP VT0_D(0,0)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_OV_CHK" LBL "\n" \
      "(P_NEXT) jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
      /* Final pair-synchronized overflow check on Loop 1 exit (uses META1, disjoint from META0) */ \
      CUTLASS_D256_PAIR_OVERFLOW_CHECK(LBL, "L_LOOP2_CHECK" LBL, 128, 192) \
      "L_OV_CHK" LBL ":\n" \
      CUTLASS_D256_PAIR_OVERFLOW_CHECK(LBL, "L_OV_RET" LBL, 0, 64) \
      "L_OV_RET" LBL ":\n" \
      "(P_NEXT) jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
      "jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      "L_OV_RESTART" LBL ":\n" \
      CUTLASS_D256_RESET_STATE() \
      "jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      CUTLASS_F16_OOL_PAGED_##PAGED(LBL, ".ca.ca.uc") \
      /* Loop 2: Exact per-row online softmax (masked tail + overflow/spread fallback) */ \
      "L_LOOP2_CHECK" LBL ":\n" \
      "cmp.ge (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
      "L_LOOP2_TOP" LBL ":\n" \
      CUTLASS_F16_LOOP2_SET_KV_##PAGED(LBL, ".ca.ca.uc") \
      CUTLASS_F16_LOAD_K_INIT() \
      CUTLASS_F16_QK_GEMM_BODY("bf") \
      "fence_sw\n" \
      CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, L2, "") \
      "L_LOOP2_AFTER_S" LBL ":\n" \
      CUTLASS_F16_LOOP2_SET_V_##PAGED(LBL, ".ca.ca.uc") \
      CUTLASS_D256_LOOP2_MASK_16x32() \
      "fence_sw\n" \
      CUTLASS_D256_ROWMAX_16_SCALED() \
      /* Compute my 16 rows' rescale factor VT1, update V_M0 & R_DEN0, save VT1 to META slot */ \
      "cmp.le (M1_NM, 16) P_ZERO R_DEN0(0,0)<1;1,0> 0x00000000:f\n" \
      "max (M1_NM, 16) VT0(0,0)<1> V_M0(0,0)<1;1,0> VTA_F(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> VTA_F(0,0)<1;1,0>\n" \
      "cmp.eq (M1_NM, 16) TPM VT0(0,0)<1;1,0> 0xFF800000:f\n" \
      "(TPM) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "add (M1_NM, 16) VT1(0,0)<1> V_M0(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1> VT0(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+128]:a32 VT1_UD:d32x16t\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_LOOP2_SM_BLK(0, 0, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(0, 1, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 0, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 1, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_D256_EXCHANGE_P_AND_ROWSUM( \
          "", \
              "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
          "lsc_load.slm (M1_NM, 1) VT0_UD:d32x16t flat[VT1_UD+128]:a32\n" \
              "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,9)<0;1,0>\n" \
              "lsc_load.slm (M1_NM, 1) VTB_UD:d32x16t flat[VT1_UD+128]:a32\n") \
      CUTLASS_D256_RESCALE_O_HALF(0, 1, VT0) \
      CUTLASS_D256_RESCALE_O_HALF(2, 3, VTB_F) \
      CUTLASS_F16_PV_GEMM_32x32("", "", "bf") \
      "fence_sw\n" \
      CUTLASS_D256_ACCUM_DEN() \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      /* Epilogue: exchange R_DEN, normalize O (32Q x 128D), convert to BF16, block2D store */ \
      "L_EPILOG" LBL ":\n" \
      CUTLASS_D256_EPILOGUE_STORE_O() \
      "}\n"

namespace detail {

// Per-SG SLM budget: 6400 B per 2-SG pair = 3200 B per SG.
inline constexpr size_t kXe35Bf16D256SlmBytesPerSg = 3200;

template <int NumSGs, bool PagedKV, bool AlignBank = true>
inline __attribute__((always_inline)) void xe35_bf16_d256_mono_run_tile(
    Xe35Bf16MonoParams const& p, Xe35MonoSubgroupWork const& w, uint32_t slm_base_offset) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  static_assert(NumSGs == 2 || NumSGs == 4 || NumSGs == 8 || NumSGs == 16 || NumSGs == 32,
                "Xe35Bf16D256MonoKernel supports NumSGs in {2, 4, 8, 16, 32}");
  constexpr int kNumPairs = NumSGs / 2;
  int const pair_id = w.sg_id >> 1;
  int const d_half  = w.sg_id & 1;
  int const d_off   = d_half * 128;

  auto const ptrs = xe35_mono_resolve_ptrs<256, PagedKV>(p, w, d_off);

  // Cooperative 128D x 32K prefetch slicing across the kNumPairs SGs sharing each D-half:
  //   2 SG ( 1 pair ): pf_col = 0,                 pf_row = 0,                  4 sends of d16.32x32nn
  //   4 SG ( 2 pairs): pf_col = pair_id * 64,      pf_row = 0,                  2 sends of d16.32x32nn
  //   8 SG ( 4 pairs): pf_col = pair_id * 32,      pf_row = 0,                  1 send  of d16.32x32nn
  //  16 SG ( 8 pairs): pf_col = (pair_id & 3) * 32,pf_row = (pair_id >> 2) * 16,1 send  of d16.32x16nn
  //  32 SG (16 pairs): pf_col = (pair_id & 3) * 32,pf_row = (pair_id >> 2) * 8, 1 send  of d16.32x8nn
  constexpr int pfH = (kNumPairs == 16) ? 8 : ((kNumPairs == 8) ? 16 : 32);
  int const pf_col = (kNumPairs == 1) ? 0
                   : ((kNumPairs == 2) ? (pair_id * 64) : ((pair_id & 3) * 32));
  int const pf_row = (kNumPairs >= 8) ? ((pair_id >> 2) * pfH) : 0;

  int init_kv_y = 0;
  uint32_t pt_in = 0u;
  if constexpr (PagedKV) {
    auto const pk = xe35_mono_pack_paged_kv<5>(p, w, pf_row);
    init_kv_y = pk.init_kv_y;
    pt_in = pk.pt_in;
  }

  float sc = p.softmax_scale_log2;
  if (p.descale_q != nullptr) sc *= *p.descale_q;
  if (p.descale_k != nullptr) sc *= *p.descale_k;
  float const sv = (p.descale_v != nullptr) ? *p.descale_v : 1.0f;

  uint32_t hot_in = xe35_mono_pack_hot<false>(w, p, ptrs.o, sc, sv);

  uint32_t const pair_slm = slm_base_offset + uint32_t(pair_id) * 6400u;
  uint32_t const slm_s_send = pair_slm + (d_half ? 2048u : 0u);
  uint32_t const slm_s_recv = pair_slm + (d_half ? 0u : 2048u);
  uint32_t const slm_p_base = pair_slm + 4096u;
  uint32_t const slm_p_send = slm_p_base + (d_half ? 1024u : 0u);
  uint32_t const slm_p_recv = slm_p_base + (d_half ? 0u : 1024u);
  uint32_t const slm_m_base = pair_slm + 6144u;
  uint32_t const slm_m_send = slm_m_base + (d_half ? 64u : 0u);
  uint32_t const slm_m_recv = slm_m_base + (d_half ? 0u : 64u);
  uint32_t const nbar_word  = uint32_t(pair_id + 1) | (2u << 8);

  uint32_t slm_info = 0u;
  if (w.lane == 0) slm_info = slm_s_send;
  if (w.lane == 1) slm_info = slm_s_recv;
  if (w.lane == 2) slm_info = slm_p_send;
  if (w.lane == 3) slm_info = slm_p_recv;
  if (w.lane == 4) slm_info = slm_m_send;
  if (w.lane == 5) slm_info = slm_m_base;
  if (w.lane == 6) slm_info = uint32_t(d_half);
  if (w.lane == 7) slm_info = uint32_t(d_half * 16);
  if (w.lane == 8) slm_info = nbar_word;
  if (w.lane == 9) slm_info = slm_m_recv;

  cute::intel::Block2D pl_k, pl_v, pl_pfk, pl_pfv, pl_q;
  pl_k.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, 16, 16, 1);
  pl_k.set_xy(0, init_kv_y);
  pl_v.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, 16, 32, 2);
  pl_v.set_xy(0, init_kv_y);
  pl_pfk.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, 32, pfH, 1);
  pl_pfk.set_xy(pf_col, init_kv_y + pf_row);
  pl_pfv.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, 32, pfH, 1);
  pl_pfv.set_xy(pf_col, init_kv_y + pf_row);
  pl_q.init(ptrs.q, 256, w.seq_len_qo, p.pitch_q_bytes, 16, 32, 2);
  pl_q.set_xy(0, w.q0);

#define CUTLASS_D256_ASM_CONTIG(PF_DESC, PF_N, LBL, LEAD) \
      do { \
        if constexpr (AlignBank) { \
          asm volatile(CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA(PF_DESC, PF_N, LBL, 0, LEAD, 1) \
                   :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), \
                      "rw.u"(pl_pfv.payload), "rw.u"(pl_q.payload), "rw"(hot_in), \
                      "rw"(slm_info) : "memory"); \
        } else { \
          asm volatile(CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA(PF_DESC, PF_N, LBL, 0, LEAD, 0) \
                   :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), \
                      "rw.u"(pl_pfv.payload), "rw.u"(pl_q.payload), "rw"(hot_in), \
                      "rw"(slm_info) : "memory"); \
        } \
      } while (0)

#define CUTLASS_D256_ASM_PAGED(PF_DESC, PF_N, LBL, LEAD) \
      do { \
        if constexpr (AlignBank) { \
          asm volatile(CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA(PF_DESC, PF_N, LBL, 1, LEAD, 1) \
                   :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), \
                      "rw.u"(pl_pfv.payload), "rw.u"(pl_q.payload), "rw"(hot_in), \
                      "rw"(slm_info), "rw"(pt_in) : "memory"); \
        } else { \
          asm volatile(CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA(PF_DESC, PF_N, LBL, 1, LEAD, 0) \
                   :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), \
                      "rw.u"(pl_pfv.payload), "rw.u"(pl_q.payload), "rw"(hot_in), \
                      "rw"(slm_info), "rw"(pt_in) : "memory"); \
        } \
      } while (0)

  if constexpr (NumSGs == 2 && !PagedKV) {
            CUTLASS_D256_ASM_CONTIG("d16.32x32nn", 4, "_d256_c2", 1);
  } else if constexpr (NumSGs == 2 && PagedKV) {
            CUTLASS_D256_ASM_PAGED("d16.32x32nn", 4, "_d256_p2", 1);
  } else if constexpr (NumSGs == 4 && !PagedKV) {
            CUTLASS_D256_ASM_CONTIG("d16.32x32nn", 2, "_d256_c4", 1);
  } else if constexpr (NumSGs == 4 && PagedKV) {
            CUTLASS_D256_ASM_PAGED("d16.32x32nn", 2, "_d256_p4", 1);
  } else if constexpr (NumSGs == 8 && !PagedKV) {
            CUTLASS_D256_ASM_CONTIG("d16.32x32nn", 1, "_d256_c8", 1);
  } else if constexpr (NumSGs == 8 && PagedKV) {
            CUTLASS_D256_ASM_PAGED("d16.32x32nn", 1, "_d256_p8", 1);
  } else if constexpr (NumSGs == 16 && !PagedKV) {
            CUTLASS_D256_ASM_CONTIG("d16.32x16nn", 1, "_d256_c16", 1);
  } else if constexpr (NumSGs == 16 && PagedKV) {
            CUTLASS_D256_ASM_PAGED("d16.32x16nn", 1, "_d256_p16", 1);
  } else if constexpr (NumSGs == 32 && !PagedKV) {
            CUTLASS_D256_ASM_CONTIG("d16.32x8nn", 1, "_d256_c32", 2);
  } else if constexpr (NumSGs == 32 && PagedKV) {
            CUTLASS_D256_ASM_PAGED("d16.32x8nn", 1, "_d256_p32", 2);
  }

#undef CUTLASS_D256_ASM_PAGED
#undef CUTLASS_D256_ASM_CONTIG
#else
  (void)p;
  (void)w;
  (void)slm_base_offset;
#endif
}

// -------------------------------------------------------------------------------------------------
// Intra-WG Split-K (k_split = 1 or 2) 8-SG BF16 hdim256 PagedKV Monolithic Tile Runner
//   - k_split == 1: each of the 4 pairs owns its own 32 Q-rows (128 Q-rows/WG), normal epilogue.
//   - k_split == 2: two 4-SG groups (Pairs {0,1} and Pairs {2,3}) each share one 32-row Q-block
//     (64 Q-rows/WG) and split K 2 ways, merging (O, R_DEN, V_M) in the existing 25.6 KB SLM.
// -------------------------------------------------------------------------------------------------
#define CUTLASS_D256_DECL_O_ROW_UD(M, BUF_NAME) \
      ".decl O_" #M "_0_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",0>\n" \
      ".decl O_" #M "_1_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",512>\n" \
      ".decl O_" #M "_2_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",1024>\n" \
      ".decl O_" #M "_3_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",1536>\n" \
      ".decl O_" #M "_4_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",2048>\n" \
      ".decl O_" #M "_5_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",2560>\n" \
      ".decl O_" #M "_6_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",3072>\n" \
      ".decl O_" #M "_7_UD v_type=G type=UD num_elts=128 alias=<" #BUF_NAME ",3584>\n"

#define CUTLASS_D256_SPLITK_RESET_STATE() \
      CUTLASS_F16_ZERO_O_ROW(0) CUTLASS_F16_ZERO_O_ROW(1) \
      CUTLASS_F16_ZERO_O_ROW(2) CUTLASS_F16_ZERO_O_ROW(3) \
      "mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1>   0xFF800000:f\n" \
      "mov (M1_NM, 1)  HOT_D(0,10)<1> HOT_D(0,12)<0;1,0>\n"

// 2-way merge scale: alpha_sp = exp2(m_sp - max(m0, m1)) * sv / (d0*e0 + d1*e1).
// Layout at HALF_ADDR_UD: [0]=m0, [64]=m1, [128]=d0, [192]=d1 (256 B).
#define CUTLASS_D256_SPLIT2_COMPUTE_ALPHA(HALF_ADDR_UD, DST_REG, LBL, TAG) \
      "lsc_load.slm (M1_NM, 1) S_PEER_0_UD:d64x32t flat[" #HALF_ADDR_UD "+0]:a32\n" \
      "fence_sw\n" \
      "max (M1_NM, 16) VT0(0,0)<1> S_PEER_0(0,0)<1;1,0> S_PEER_0(1,0)<1;1,0>\n" \
      "cmp.eq (M1_NM, 16) P_ZERO VT0(0,0)<1;1,0> 0xFF800000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "add (M1_NM, 16) S_PEER_0(0,0)<1> S_PEER_0(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) S_PEER_0(0,0)<1> S_PEER_0(0,0)<1;1,0>\n" \
      "add (M1_NM, 16) S_PEER_0(1,0)<1> S_PEER_0(1,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) S_PEER_0(1,0)<1> S_PEER_0(1,0)<1;1,0>\n" \
      "mul (M1_NM, 16) VT1(0,0)<1> S_PEER_0(2,0)<1;1,0> S_PEER_0(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) VT1(0,0)<1> S_PEER_0(3,0)<1;1,0> S_PEER_0(1,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
      "inv (M1_NM, 16) VT0(0,0)<1> VT1(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) VT0(0,0)<1> VT0(0,0)<1;1,0> HOT_F(0,13)<0;1,0>\n" \
      "cmp.le (M1_NM, 16) P_ZERO VT1(0,0)<1;1,0> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "cmp.eq (M1_NM, 1) P_LP SLM_D(0,12)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_S2P0" LBL "_" #TAG "\n" \
      "mov (M1_NM, 16) " #DST_REG "(0,0)<1> S_PEER_0(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) VT1(0,0)<1>          S_PEER_0(3,0)<1;1,0>\n" \
      "jmp (M1_NM, 1) L_S2PD" LBL "_" #TAG "\n" \
      "L_S2P0" LBL "_" #TAG ":\n" \
      "mov (M1_NM, 16) " #DST_REG "(0,0)<1> S_PEER_0(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) VT1(0,0)<1>          S_PEER_0(2,0)<1;1,0>\n" \
      "L_S2PD" LBL "_" #TAG ":\n" \
      "mul (M1_NM, 16) " #DST_REG "(0,0)<1> " #DST_REG "(0,0)<1;1,0> VT0(0,0)<1;1,0>\n" \
      "cmp.le (M1_NM, 16) P_ZERO VT1(0,0)<1;1,0> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) " #DST_REG "(0,0)<1> 0x00000000:f\n"

#define CUTLASS_D256_SPLIT2_PACK_BAND(STG, O0, O1) \
      "mov (M1_NM, 16) STG_BF" #STG "(0,0)<1>  " #O0 "(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(0,16)<1> " #O1 "(0,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(1,0)<1>  " #O0 "(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(1,16)<1> " #O1 "(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(2,0)<1>  " #O0 "(2,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(2,16)<1> " #O1 "(2,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(3,0)<1>  " #O0 "(3,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(3,16)<1> " #O1 "(3,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(4,0)<1>  " #O0 "(4,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(4,16)<1> " #O1 "(4,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(5,0)<1>  " #O0 "(5,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(5,16)<1> " #O1 "(5,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(6,0)<1>  " #O0 "(6,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(6,16)<1> " #O1 "(6,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(7,0)<1>  " #O0 "(7,0)<1;1,0>\n" \
      "mov (M1_NM, 16) STG_BF" #STG "(7,16)<1> " #O1 "(7,0)<1;1,0>\n"

#define CUTLASS_D256_SPLIT2_BAR_NEXT_0 ""
#define CUTLASS_D256_SPLIT2_BAR_NEXT_1 "barrier\n"

// Reduce 32D (C0, C1) across the 2 splits of each group (sp=0 owns O_0/O_1, sp=1 owns O_2/O_3).
#define CUTLASS_D256_SPLIT2_REDUCE_32D(C0, C1, DX, NEXT_BAR, LBL) \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,14)<0;1,0>\n" \
      "cmp.eq (M1_NM, 1) P_LP SLM_D(0,12)<0;1,0> 0:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_S2S0_" #C0 LBL "\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32    O_0_" #C0 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+512]:a32  O_0_" #C1 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1024]:a32 O_1_" #C0 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1536]:a32 O_1_" #C1 "_UD:d64x64t\n" \
      "jmp (M1_NM, 1) L_S2SD_" #C0 LBL "\n" \
      "L_S2S0_" #C0 LBL ":\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32    O_2_" #C0 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+512]:a32  O_2_" #C1 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1024]:a32 O_3_" #C0 "_UD:d64x64t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+1536]:a32 O_3_" #C1 "_UD:d64x64t\n" \
      "L_S2SD_" #C0 LBL ":\n" \
      "lsc_fence.slm.none.group\n" \
      "barrier\n" \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,15)<0;1,0>\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_0_UD:d64x64t flat[VT0_UD+0]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_1_UD:d64x64t flat[VT0_UD+512]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_2_UD:d64x64t flat[VT0_UD+1024]:a32\n" \
      "lsc_load.slm (M1_NM, 1) S_PEER_3_UD:d64x64t flat[VT0_UD+1536]:a32\n" \
      "fence_sw\n" \
      "(P_LP) jmp (M1_NM, 1) L_S2A0_" #C0 LBL "\n" \
      CUTLASS_D256_ADD_S8(S_PEER_0, S_PEER_0, O_2_##C0) \
      CUTLASS_D256_ADD_S8(S_PEER_1, S_PEER_1, O_2_##C1) \
      CUTLASS_D256_ADD_S8(S_PEER_2, S_PEER_2, O_3_##C0) \
      CUTLASS_D256_ADD_S8(S_PEER_3, S_PEER_3, O_3_##C1) \
      "jmp (M1_NM, 1) L_S2AD_" #C0 LBL "\n" \
      "L_S2A0_" #C0 LBL ":\n" \
      CUTLASS_D256_ADD_S8(S_PEER_0, S_PEER_0, O_0_##C0) \
      CUTLASS_D256_ADD_S8(S_PEER_1, S_PEER_1, O_0_##C1) \
      CUTLASS_D256_ADD_S8(S_PEER_2, S_PEER_2, O_1_##C0) \
      CUTLASS_D256_ADD_S8(S_PEER_3, S_PEER_3, O_1_##C1) \
      "L_S2AD_" #C0 LBL ":\n" \
      CUTLASS_D256_SPLIT2_PACK_BAND(0, S_PEER_0, S_PEER_1) \
      CUTLASS_D256_SPLIT2_PACK_BAND(1, S_PEER_2, S_PEER_3) \
      "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[PLK_UD+(" #DX ",0)] STG_UD0:d32.16x8nn\n" \
      "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[PLK_UD+(" #DX ",8)] STG_UD1:d32.16x8nn\n" \
      CUTLASS_D256_SPLIT2_BAR_NEXT_##NEXT_BAR

#define CUTLASS_D256_EPILOGUE_SPLIT2(LBL) \
      "lsc_fence.slm.none.group\n" \
      "barrier\n" \
      "cmp.le (M1_NM, 16) P_ZERO R_DEN0(0,0)<1;1,0> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) V_M0(0,0)<1>   0xFF800000:f\n" \
      /* SLM_UD(0,11) = group_meta_base (slm_base + grp * 512) */ \
      "shl (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,6)<0;1,0> 8:ud\n" \
      "shl (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,12)<0;1,0> 6:ud\n" \
      "add (M1_NM, 1) VT0_UD(0,0)<1> VT0_UD(0,0)<0;1,0> VT1_UD(0,0)<0;1,0>\n" \
      "add (M1_NM, 1) VT0_UD(0,0)<1> VT0_UD(0,0)<0;1,0> SLM_UD(0,11)<0;1,0>\n" \
      "mov (M1_NM, 16) VT1(0,0)<1> V_M0(0,0)<1;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+0]:a32   VT1_UD:d32x16t\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+128]:a32 R_DEN0_UD:d32x16t\n" \
      "lsc_fence.slm.none.group\n" \
      "barrier\n" \
      "shl (M1_NM, 1) VTB_UD(0,0)<1> SLM_UD(0,6)<0;1,0> 8:ud\n" \
      "add (M1_NM, 1) VTB_UD(0,0)<1> VTB_UD(0,0)<0;1,0> SLM_UD(0,11)<0;1,0>\n" \
      CUTLASS_D256_SPLIT2_COMPUTE_ALPHA(VTB_UD, R_DEN0, LBL, LOC) \
      "xor (M1_NM, 1) VTB_UD(0,0)<1> SLM_UD(0,6)<0;1,0> 1:ud\n" \
      "shl (M1_NM, 1) VTB_UD(0,0)<1> VTB_UD(0,0)<0;1,0> 8:ud\n" \
      "add (M1_NM, 1) VTB_UD(0,0)<1> VTB_UD(0,0)<0;1,0> SLM_UD(0,11)<0;1,0>\n" \
      CUTLASS_D256_SPLIT2_COMPUTE_ALPHA(VTB_UD, R_BS0, LBL, PEER) \
      CUTLASS_D256_RESCALE_O_HALF(0, 1, R_DEN0) \
      CUTLASS_D256_RESCALE_O_HALF(2, 3, R_BS0) \
      CUTLASS_F16_EPILOG_INIT_O_PAYLOAD() \
      "add (M1_NM, 1) PLK_Y(0,0)<1> HOT_D(0,9)<0;1,0> SLM_D(0,13)<0;1,0>\n" \
      CUTLASS_D256_SPLIT2_REDUCE_32D(0, 1,  0, 1, LBL) \
      CUTLASS_D256_SPLIT2_REDUCE_32D(2, 3, 16, 1, LBL) \
      CUTLASS_D256_SPLIT2_REDUCE_32D(4, 5, 32, 1, LBL) \
      CUTLASS_D256_SPLIT2_REDUCE_32D(6, 7, 48, 0, LBL)

#define CUTLASS_FMHA_XE35_BF16_D256_MONO_SPLITK_VISA(PF_DESC, PF_N, LBL) \
      "{\n" \
      CUTLASS_D256_DECL_ALL(CUTLASS_D256_DECL_PAGED_1) \
      CUTLASS_D256_DECL_O_ROW_UD(0, O0_BUF) \
      CUTLASS_D256_DECL_O_ROW_UD(1, O1_BUF) \
      CUTLASS_D256_DECL_O_ROW_UD(2, O2_BUF) \
      CUTLASS_D256_DECL_O_ROW_UD(3, O3_BUF) \
      MHA_XE35_COPY_INPUTS() \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK0:d16.2x16x32nn flat[%4+(0,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK1:d16.2x16x32nn flat[%4+(32,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK2:d16.2x16x32nn flat[%4+(64,0)]\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q_BLK3:d16.2x16x32nn flat[%4+(96,0)]\n" \
      CUTLASS_D256_SPLITK_RESET_STATE() \
      /* HOT_D(0,11) = last full 32-row physical KV tile (causal diagonal masked inline). */ \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,11)<0;1,0> HOT_D(0,12)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_CHECK" LBL "\n" \
      /* Reference -16 keeps near-zero logits above the PV underflow guard without a Tile-0 probe. */ \
      "mov (M1_NM, 16) V_M0(0,0)<1> 0xC1800000:f\n" \
      CUTLASS_F16_PF_ISSUE_##PF_N(PF_DESC) \
      CUTLASS_F16_LOAD_K_INIT() \
      "L_LOOP1_TOP" LBL ":\n" \
      CUTLASS_F16_QK_GEMM_BODY("bf") \
      CUTLASS_F16_LOOP1_ADV_K_1(LBL) \
      /* Reuse next K tile's resolved physical row for 1-tile K/V prefetch without duplicate page lookup. */ \
      "mov (M1_NM, 1) PFK_Y(0,0)<1> PLK_Y(0,0)<0;1,0>\n" \
      "mov (M1_NM, 1) PFV_Y(0,0)<1> PLK_Y(0,0)<0;1,0>\n" \
      "fence_sw\n" \
      CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, L1, CUTLASS_D256_PREFETCH_1(PF_DESC, PF_N)) \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,0)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_SM_ENTRY" LBL "\n" \
      CUTLASS_D256_LOOP2_MASK_16x32() \
      "L_SM_ENTRY" LBL ":\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
      CUTLASS_D256_EMVEC32_LOOP1_16STEP() \
      "fence_sw\n" \
      CUTLASS_D256_EXCHANGE_P_AND_ROWSUM(CUTLASS_D256_PV_FIRST_HALF(0, 1), "") \
      CUTLASS_F16_PV_GEMM_32x32_IMPL( \
          CUTLASS_D256_PV_FIRST_HALF(2, 3), \
          CUTLASS_F16_ADV_V_1(), \
          CUTLASS_F16_RELOAD_PNEXT_1() \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB0:d32.16x16tn flat[PLK_UD+(0,0)]\n" \
      "(P_NEXT) lsc_load_block2d.ugm.ca.ca.uc (M1, 1) KB1:d32.16x16tn flat[PLK_UD+(0,16)]\n" \
          "fence_sw\n", "bf") \
      "fence_sw\n" \
      CUTLASS_D256_ACCUM_DEN() \
      "(P_NEXT) jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
      /* At most 2048 keys: DEN >= 2048 implies max(P) >= 1. Otherwise redo PV with row maxima in Loop 2. */ \
      "cmp.lt (M1_NM, 16) P_ZERO R_DEN0(0,0)<1;1,0> 0x45000000:f\n" \
      "(P_ZERO) mov (M1_NM, 16) R_DEN0(0,0)<1> 0x7F800000:f\n" \
      CUTLASS_D256_PAIR_OVERFLOW_CHECK(LBL, "L_LOOP2_CHECK" LBL, 128, 192) \
      "L_OV_RESTART" LBL ":\n" \
      CUTLASS_D256_SPLITK_RESET_STATE() \
      "jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      "L_KB" LBL ":\n" \
      CUTLASS_F16_PAGED_RESOLVE_PAGE_BASE(LBL, 6, ".ca.ca.uc") \
      "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
      "jmp (M1_NM, 1) L_KE" LBL "\n" \
      "L_LOOP2_CHECK" LBL ":\n" \
      "cmp.ge (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
      "L_LOOP2_TOP" LBL ":\n" \
      CUTLASS_F16_LOOP2_SET_KV_1(LBL, ".ca.ca.uc") \
      CUTLASS_F16_LOAD_K_INIT() \
      CUTLASS_F16_QK_GEMM_BODY("bf") \
      "fence_sw\n" \
      CUTLASS_D256_EXCHANGE_AND_REDUCE_S(LBL, L2, "") \
      CUTLASS_F16_LOOP2_SET_V_1(LBL, ".ca.ca.uc") \
      CUTLASS_D256_LOOP2_MASK_16x32() \
      "fence_sw\n" \
      CUTLASS_D256_ROWMAX_16_SCALED() \
      "cmp.le (M1_NM, 16) P_ZERO R_DEN0(0,0)<1;1,0> 0x00000000:f\n" \
      "max (M1_NM, 16) VT0(0,0)<1> V_M0(0,0)<1;1,0> VTA_F(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> VTA_F(0,0)<1;1,0>\n" \
      "cmp.eq (M1_NM, 16) TPM VT0(0,0)<1;1,0> 0xFF800000:f\n" \
      "(TPM) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
      "add (M1_NM, 16) VT1(0,0)<1> V_M0(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
      "exp (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0>\n" \
      "(P_ZERO) mov (M1_NM, 16) VT1(0,0)<1> 0x00000000:f\n" \
      "mov (M1_NM, 16) V_M0(0,0)<1> VT0(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
      "mov (M1_NM, 1) VT0_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
      "lsc_store.slm (M1_NM, 1) flat[VT0_UD+128]:a32 VT1_UD:d32x16t\n" \
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VB0:d16.2x16x32nt flat[PLV_UD+(0,0)]\n" \
      "fence_sw\n" \
      CUTLASS_F16_LOOP2_SM_BLK(0, 0, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(0, 1, V_M0, 0, 1, 2, 3, 4, 5, 6, 7) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 0, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_F16_LOOP2_SM_BLK(1, 1, V_M0, 8, 9, 10, 11, 12, 13, 14, 15) \
      CUTLASS_D256_EXCHANGE_P_AND_ROWSUM( \
          "", \
          "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,4)<0;1,0>\n" \
          "lsc_load.slm (M1_NM, 1) VT0_UD:d32x16t flat[VT1_UD+128]:a32\n" \
          "mov (M1_NM, 1) VT1_UD(0,0)<1> SLM_UD(0,9)<0;1,0>\n" \
          "lsc_load.slm (M1_NM, 1) VTB_UD:d32x16t flat[VT1_UD+128]:a32\n") \
      CUTLASS_D256_RESCALE_O_HALF(0, 1, VT0) \
      CUTLASS_D256_RESCALE_O_HALF(2, 3, VTB_F) \
      CUTLASS_F16_PV_GEMM_32x32("", "", "bf") \
      "fence_sw\n" \
      CUTLASS_D256_ACCUM_DEN() \
      "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
      "(P_LP) jmp (M1_NM, 1) L_LOOP2_TOP" LBL "\n" \
      "L_EPILOG" LBL ":\n" \
      "cmp.gt (M1_NM, 1) P_LP SLM_D(0,10)<0;1,0> 1:d\n" \
      "(P_LP) jmp (M1_NM, 1) L_EPILOG_S2" LBL "\n" \
      CUTLASS_D256_EPILOGUE_STORE_O() \
      "jmp (M1_NM, 1) L_EPILOG_DONE" LBL "\n" \
      "L_EPILOG_S2" LBL ":\n" \
      CUTLASS_D256_EPILOGUE_SPLIT2(LBL) \
      "L_EPILOG_DONE" LBL ":\n" \
      "}\n"

inline __attribute__((always_inline)) void xe35_bf16_d256_mono_run_tile_splitk(
    Xe35Bf16MonoParams const& p, Xe35MonoSubgroupWork const& w,
    uint32_t slm_base_offset, int k_tile_start, int k_split) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  int const pair_id = w.sg_id >> 1;
  int const d_half  = w.sg_id & 1;
  int const d_off   = d_half * 128;

  auto const ptrs = xe35_mono_resolve_ptrs<256, true>(p, w, d_off);

  int const pf_col = (k_split > 1) ? 0 : (pair_id * 32);
  int const pf_row = 0;

  auto const pk = xe35_mono_pack_paged_kv<5>(p, w, pf_row);
  uint32_t pt_in = pk.pt_in;
  int init_kv_y = pk.init_kv_y;
  if (k_tile_start > 0) {
    int const tiles_per_page = p.page_size >> 5;
    int const page_shift = sycl::ctz(uint32_t(tiles_per_page));
    int const page_row_shift = page_shift + 5;
    int const last_page = std::max(0, ((w.kv_total + 31) / 32 - 1) >> page_shift);
    int const start_page = std::min(last_page, k_tile_start >> page_shift);
    int const* seq_pages = (p.page_table != nullptr)
        ? (p.page_table + int64_t(w.b) * p.max_pages_per_seq)
        : nullptr;
    int const pid = (seq_pages != nullptr) ? seq_pages[start_page] : start_page;
    init_kv_y = (pid << page_row_shift) + ((k_tile_start & (tiles_per_page - 1)) << 5);
  }

  float sc = p.softmax_scale_log2;
  if (p.descale_q != nullptr) sc *= *p.descale_q;
  if (p.descale_k != nullptr) sc *= *p.descale_k;
  float const sv = (p.descale_v != nullptr) ? *p.descale_v : 1.0f;

  uint32_t hot_in = xe35_mono_pack_hot<false>(w, p, ptrs.o, sc, sv);
  // Loop 1 covers all complete 32-row physical KV tiles (including masked causal diagonals).
  if (w.lane == 11) hot_in = uint32_t(std::min(w.n_tiles, w.kv_total / 32) - 1);
  if (w.lane == 12) hot_in = uint32_t(k_tile_start);

  uint32_t const pair_slm = slm_base_offset + uint32_t(pair_id) * 6400u;
  uint32_t const slm_s_send = pair_slm + (d_half ? 2048u : 0u);
  uint32_t const slm_s_recv = pair_slm + (d_half ? 0u : 2048u);
  uint32_t const slm_p_base = pair_slm + 4096u;
  uint32_t const slm_p_send = slm_p_base + (d_half ? 1024u : 0u);
  uint32_t const slm_p_recv = slm_p_base + (d_half ? 0u : 1024u);
  uint32_t const slm_m_base = pair_slm + 6144u;
  uint32_t const slm_m_send = slm_m_base + (d_half ? 64u : 0u);
  uint32_t const slm_m_recv = slm_m_base + (d_half ? 0u : 64u);
  uint32_t const nbar_word  = uint32_t(pair_id + 1) | (2u << 8);
  int const grp = pair_id >> 1;
  int const sp  = pair_id & 1;
  uint32_t const grp_meta_base = slm_base_offset + uint32_t(grp) * 512u;
  // sp==0 owns O_0/O_1 (logical rows d_half*16..+15); sp==1 owns O_2/O_3 (logical rows (1-d_half)*16..+15).
  uint32_t const split2_dy  = uint32_t((sp ^ d_half) * 16);
  // Each SG sends 2048 B to its partner (sp^1) in the same (grp, d_half).
  uint32_t const grp_o_base = slm_base_offset + 1024u + uint32_t(grp) * 8192u + uint32_t(d_half) * 4096u;
  uint32_t const store_base = grp_o_base + uint32_t(sp) * 2048u;
  uint32_t const load_base  = grp_o_base + uint32_t(sp ^ 1) * 2048u;

  uint32_t slm_info = 0u;
  if (w.lane == 0)  slm_info = slm_s_send;
  if (w.lane == 1)  slm_info = slm_s_recv;
  if (w.lane == 2)  slm_info = slm_p_send;
  if (w.lane == 3)  slm_info = slm_p_recv;
  if (w.lane == 4)  slm_info = slm_m_send;
  if (w.lane == 5)  slm_info = slm_m_base;
  if (w.lane == 6)  slm_info = uint32_t(d_half);
  if (w.lane == 7)  slm_info = uint32_t(d_half * 16);
  if (w.lane == 8)  slm_info = nbar_word;
  if (w.lane == 9)  slm_info = slm_m_recv;
  if (w.lane == 10) slm_info = uint32_t(k_split);
  if (w.lane == 11) slm_info = grp_meta_base;
  if (w.lane == 12) slm_info = uint32_t(sp);
  if (w.lane == 13) slm_info = split2_dy;
  if (w.lane == 14) slm_info = store_base;
  if (w.lane == 15) slm_info = load_base;

  cute::intel::Block2D pl_k, pl_v, pl_pfk, pl_pfv, pl_q;
  pl_k.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, 16, 16, 1);
  pl_k.set_xy(0, init_kv_y);
  pl_v.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, 16, 32, 2);
  pl_v.set_xy(0, init_kv_y);
  pl_pfk.init(ptrs.k, 256, ptrs.kv_rows_surf, p.pitch_k_bytes, 32, 32, 1);
  pl_pfk.set_xy(pf_col, init_kv_y);
  pl_pfv.init(ptrs.v, 256, ptrs.kv_rows_surf, p.pitch_v_bytes, 32, 32, 1);
  pl_pfv.set_xy(pf_col, init_kv_y);
  pl_q.init(ptrs.q, 256, w.seq_len_qo, p.pitch_q_bytes, 16, 32, 2);
  pl_q.set_xy(0, w.q0);

  asm volatile(CUTLASS_FMHA_XE35_BF16_D256_MONO_SPLITK_VISA("d16.32x32nn", 1, "_d256_sp8")
               :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload),
                  "rw.u"(pl_pfv.payload), "rw.u"(pl_q.payload), "rw"(hot_in),
                  "rw"(slm_info), "rw"(pt_in) : "memory");
#else
  (void)p; (void)w; (void)slm_base_offset; (void)k_tile_start; (void)k_split;
#endif
}

}  // namespace detail

// Single shared noinline barrier initializer per NumPairs so PagedKV=false and PagedKV=true
// kernels in the same device image share ONE set of ::named_barrier_init call sites (keeping
// barrier_count at 4/8/16 instead of 8/16/24 -> full 32 SG/XeCore = 100% occupancy!).
template <int NumPairs>
[[gnu::noinline]] inline void xe35_bf16_d256_init_nbar() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  cute::named_barrier_init<NumPairs>();
#endif
}

template <int NumSGs = 8, bool PagedKV = false>
struct Xe35Bf16D256MonoKernel {
  Xe35Bf16MonoParams params;
  sycl::local_accessor<uint8_t, 1> slm;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    xe35_bf16_d256_init_nbar<NumSGs / 2>();
    auto sg = item.get_sub_group();
    int const lane = int(sg.get_local_id()[0]);
    int const sg_id = int(sg.get_group_id()[0]);
    int const pair_id = sg_id >> 1;
    int const bh = int(item.get_group(1));
    int const q_tile = (params.is_causal != 0)
        ? (int(item.get_group_range(0)) - 1 - int(item.get_group(0)))
        : int(item.get_group(0));
    int const b = bh / params.num_heads_q;
    int const hq = bh - b * params.num_heads_q;
    // Pass pair_id as the Q-group index with NumPairs = NumSGs/2 and QPerSg = 32,
    // then restore actual sg_id so Even/Odd SGs know their D-half.
    auto w = detail::xe35_mono_make_work<NumSGs / 2, 32, 32>(params, lane, pair_id, b, hq, q_tile);
    if (!w.valid) {
      return;
    }
    w.sg_id = sg_id;
    uint32_t const slm_base = uint32_t(reinterpret_cast<uintptr_t>(
        slm.template get_multi_ptr<sycl::access::decorated::yes>().get()));
    detail::xe35_bf16_d256_mono_run_tile<NumSGs, PagedKV>(params, w, slm_base);
#else
    (void)item;
#endif
  }
};

#undef CUTLASS_FMHA_XE35_BF16_D256_MONO_SPLITK_VISA
#undef CUTLASS_D256_EPILOGUE_SPLIT2
#undef CUTLASS_D256_SPLIT2_REDUCE_32D
#undef CUTLASS_D256_SPLIT2_BAR_NEXT_1
#undef CUTLASS_D256_SPLIT2_BAR_NEXT_0
#undef CUTLASS_D256_SPLIT2_PACK_BAND
#undef CUTLASS_D256_SPLIT2_COMPUTE_ALPHA
#undef CUTLASS_D256_SPLITK_RESET_STATE
#undef CUTLASS_D256_DECL_O_ROW_UD
#undef CUTLASS_FMHA_XE35_BF16_D256_MONO_VISA
#undef CUTLASS_D256_PROLOG_PF_1
#undef CUTLASS_D256_PROLOG_PF_0
#undef CUTLASS_D256_ADVANCE_PF_2
#undef CUTLASS_D256_ADVANCE_PF_1
#undef CUTLASS_D256_EXTRA_PF_2
#undef CUTLASS_D256_EXTRA_PF_1
#undef CUTLASS_D256_PREFETCH_1
#undef CUTLASS_D256_PREFETCH_0
#undef CUTLASS_D256_EPILOGUE_STORE_O
#undef CUTLASS_D256_RESCALE_O_HALF
#undef CUTLASS_D256_LOOP2_MASK_16x32
#undef CUTLASS_D256_MASK_ROW8
#undef CUTLASS_D256_MASK_ROW
#undef CUTLASS_D256_PAIR_OVERFLOW_CHECK
#undef CUTLASS_D256_ACCUM_DEN
#undef CUTLASS_D256_EXCHANGE_P_AND_ROWSUM
#undef CUTLASS_D256_PV_FIRST_HALF
#undef CUTLASS_D256_XMX_ROWSUM_16x32
#undef CUTLASS_D256_EMVEC32_LOOP1_16STEP
#undef CUTLASS_D256_TILE0_PAIR_SPREAD
#undef CUTLASS_D256_REDUCE16
#undef CUTLASS_D256_ROWMAX_16_SCALED
#undef CUTLASS_D256_ROWMAX_1
#undef CUTLASS_D256_EXCHANGE_AND_REDUCE_S
#undef CUTLASS_D256_ADD_S8
#undef CUTLASS_D256_RESET_STATE
#undef CUTLASS_D256_NBAR_SYNC
#undef CUTLASS_D256_NBAR_WAIT
#undef CUTLASS_D256_NBAR_SIGNAL
#undef CUTLASS_D256_DECL_ALL
#undef CUTLASS_D256_DECL_ALL_1
#undef CUTLASS_D256_DECL_ALL_0
#undef CUTLASS_D256_DECL_COMMON_TMP
#undef CUTLASS_D256_DECL_COMMON_HEAD
#undef CUTLASS_D256_DECL_PAGED_1
#undef CUTLASS_D256_DECL_PAGED_0
#undef CUTLASS_D256_DECL_P_ROW
#undef CUTLASS_D256_DECL_S_ROW
#undef CUTLASS_D256_DECL_Q_BLK
#undef CUTLASS_D256_DECL_Q_BLK_ALIGN

#define CUTLASS_F16_MONO_MACROS_UNDEF
#include "utils/mha_xe35_f16_mono_macros.hpp"

}  // namespace MHA_NAMESPACE::device

#endif  // INTEL_TARGET_XE35
