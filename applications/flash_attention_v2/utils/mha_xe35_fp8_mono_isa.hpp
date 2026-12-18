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
    \brief Xe3p (CRI) monolithic 487-GRF inline vISA FP8 E4M3 32Q x 64K Swap-AB
    prefill kernel + Level Zero Xe3p zebin acc0..7 / {Atomic} write-combine passes.

    Algorithm overview (one subgroup owns 32 Q rows x 128 head-dim, 2 KB/SG SLM transpose buffer):
      - Prologue  : Load resident Q (32x128) transposed into Q0/Q1, zero O0/O1 and R_DEN0/1,
                    init V_M0/1 = -1e30f, precompute the FastExp slope in HOT_F[12].
      - Hot loop  : Unmasked 64-key tiles with 4-stage KV prefetch, 64-DPAS Swap-AB QK^T, lazy
                    per-row rescale with a growing denominator threshold in HOT_F[14], either
                    FastExp (Schraudolph FP32->E4M3 bit-cast via mov.sat:ub<4> + {Atomic}) or
                    Native EMVEC64 (math.exp(16) -> HF -> HF8<4> via acc0..7 + {Atomic}),
                    SLM transpose of P (32x64), XMX rowsum via dpas.hf8.hf8.8.1, and 64-DPAS PV.
      - Tail loop : Causal and K-remainder masked tiles using the same per-row rescale.
      - Epilogue  : Scale each O row by descale_v / R_DEN (0 for empty rows), convert to BF16,
                    and emit 16x8 d32 block2D stores.

    Inline asm operand bindings:
      %0 = pl_k.payload    %1 = pl_v.payload    %2 = pl_pfk.payload   %3 = pl_pfv.payload
      %4 = pl_q.payload    %5 = sa_pair (SLM store addrs)             %6 = la (SLM load addr)
      %7 = hot_in (see HOT ABI in mha_xe35_mono_common.hpp)
      %8 = pt_in (PagedKV only; see PT ABI in mha_xe35_mono_common.hpp)

    Hex literal reference used in vISA:
      0xF149F2CA:f  = -1.0e30f   (uninitialized row-max sentinel)
      0xE0A8652B:f  = -9.7073e19f (uninitialized sentinel comparison threshold)
      0x40000000:f  =  2.0f      (first tile only: leave room for a rising peak)
      0x40600000:f  =  3.5f      (native log2 window radius)
      0x40100000:f  =  2.25f     (FastExp log2 window; masked first tile: 6.25 - 2.25 gives peak 16)
      0x40A00000:f  =  5.0f      (native E4M3 log2 bias)
      0xC2000000:f  = -32.0f     (limit any increase in O and DEN to a factor of 2^32)
      0x41800000:f  =  16.0f     (native DEN threshold increment per tile)
      0x42000000:f  =  32.0f     (FastExp loses small weights earlier, so rescue more often)
      0x41000000:f  =  8.0f      (FastExp Schraudolph slope: 2^3 mantissa bits per exponent step)
      0xC1000000:f  = -8.0f      (FastExp negated slope for -8 * V_M)
      0x42D44F5C:f  =  106.155f  (FastExp E4M3 bias: (7 + 6.25) * 8 + 0.155 Schraudolph correction)
      0x38383838:ud =  {1.0e4m3 x 4} (XMX rowsum B operand)
      0xFF800000:f  = -inf       (causal / K-remainder mask fill)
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

struct Xe35Fp8MonoParams {
  uint8_t const* q;
  uint8_t const* k;
  uint8_t const* v;
  uint16_t* o;
  float const* descale_q;
  float const* descale_k;
  float const* descale_v;
  int const* page_table;
  int batch;
  int num_heads_q;
  int num_heads_kv;
  int seq_len_qo;
  int seq_len_kv_total;
  int seq_len_kv_cache;
  int kv_rows_surface;
  int pitch_q;
  int pitch_k;
  int pitch_v;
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

// Xe35 FP8 vISA composition (32 queries x 64 keys, head dimension 128).
// DESC and LBL distinguish the two subgroup counts. KV selects page addressing;
// EXP selects the probability producer. Neither policy changes the C++ kernel ABI.

// BIG is a 487-GRF arena (64 bytes/GRF). Alias offsets count bytes, not GRFs.
// The two O halves stay live across tiles. QH/QS are load/DPAS views of the same resident Q.
// String fields carry the original vISA column padding.
#define CUTLASS_FP8_LAYOUT_REG(N,T,E,ATTR) ".decl " N " v_type=G type=" T " num_elts=" E " " ATTR "\n"
#define CUTLASS_FP8_LAYOUT_ALIAS(N,T,E,BASE,B) CUTLASS_FP8_LAYOUT_REG(N,T,E,"alias=<" #BASE "," #B ">")
#define CUTLASS_FP8_LAYOUT_BIG(N,T,E,B) CUTLASS_FP8_LAYOUT_ALIAS(N,T,E,BIG,B)
#define CUTLASS_FP8_LAYOUT_PRED(N,E) ".decl " N " v_type=P  num_elts=" #E "\n"
#define CUTLASS_FP8_LAYOUT_FOUR(N,PAD,T,E,I,J,K,L,A,B,C,D) \
    CUTLASS_FP8_LAYOUT_BIG(N #I PAD,T,E,A) CUTLASS_FP8_LAYOUT_BIG(N #J PAD,T,E,B) \
    CUTLASS_FP8_LAYOUT_BIG(N #K PAD,T,E,C) CUTLASS_FP8_LAYOUT_BIG(N #L PAD,T,E,D)
#define CUTLASS_FP8_LAYOUT_F128(N,...) CUTLASS_FP8_LAYOUT_FOUR(N,"","F","128",__VA_ARGS__)
// The four A temporaries borrow RBUF (A00) or spent score slots (A01/A10/A11A/B)
// while converting scores. Later K/V loads and the P pack reclaim those slots.
#define CUTLASS_FP8_LAYOUT_A(N,PAD,...) CUTLASS_FP8_LAYOUT_FOUR(N,PAD,"F","32",0,1,2,3,__VA_ARGS__)
#define CUTLASS_FP8_LAYOUT_Q(N,A,B,C,D) \
    CUTLASS_FP8_LAYOUT_BIG(N "H0","UD","256",A) CUTLASS_FP8_LAYOUT_BIG(N "H1","UD","256",C) \
    CUTLASS_FP8_LAYOUT_FOUR(N "S","","UD","128",0,1,2,3,A,B,C,D)
// Once their QK scores are consumed, S registers become probability pack/SLM/PV views.
// ST is the SLM store view; C is the reload view and S slices are DPAS sources.
#define CUTLASS_FP8_LAYOUT_P(N,A,B,C,D,E,F,G,H) \
    CUTLASS_FP8_LAYOUT_BIG(N "_B ","UB","1024",A) \
    CUTLASS_FP8_LAYOUT_BIG(N "_C0","UD","128 ",A) CUTLASS_FP8_LAYOUT_BIG(N "_C1","UD","128 ",E) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_ST","","UD","32",0,2,4,6,A,B,C,D) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_ST","","UD","32",8,10,12,14,E,F,G,H) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_S","","UD","64",0,1,2,3,A,C,E,G)
// VS*/RBUF receive either K or V; the K and V slices are alternate views, not extra buffers.
#define CUTLASS_FP8_LAYOUT_KVBUF(N,A,B,C,D,E,F,G,H) \
    CUTLASS_FP8_LAYOUT_BIG(N,"UD","512",A) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_K","","UD","64",0,1,2,3,A,B,C,D) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_K","","UD","64",4,5,6,7,E,F,G,H) \
    CUTLASS_FP8_LAYOUT_FOUR(N "_V","","UD","128",0,1,2,3,A,C,E,G)
// At epilogue entry the score tiles are dead. Convert into their BF view; store through UD.
#define CUTLASS_FP8_LAYOUT_STAGE(I,B) \
    CUTLASS_FP8_LAYOUT_BIG("STG_BF" #I,"BF","256",B) CUTLASS_FP8_LAYOUT_BIG("STG_UD" #I,"UD","128",B)
#define CUTLASS_FP8_LAYOUT_PT_CONTIG()
#define CUTLASS_FP8_LAYOUT_PT_PAGED() \
    CUTLASS_FP8_LAYOUT_ALIAS("PT_D  ","D ","16 ",%8,0) CUTLASS_FP8_LAYOUT_ALIAS("PT_Q  ","UQ","8  ",%8,0)
// Only native exp converts through HF in the consumed S slots, then into packed HF8 P.
#define CUTLASS_FP8_LAYOUT_H4(H,...) CUTLASS_FP8_LAYOUT_FOUR("H" #H "_","","HF","64",__VA_ARGS__)
#define CUTLASS_FP8_LAYOUT_H_FAST()
#define CUTLASS_FP8_LAYOUT_H_NATIVE() \
    CUTLASS_FP8_LAYOUT_H4(0, 0, 1, 2, 3, 20608,20736,20864,20992) \
    CUTLASS_FP8_LAYOUT_H4(0, 4, 5, 6, 7, 21120,21248,21376,21504) \
    CUTLASS_FP8_LAYOUT_H4(0, 8, 9,10,11, 21632,21760,21888,22016) \
    CUTLASS_FP8_LAYOUT_H4(0,12,13,14,15, 22144,22272,22400,22528) \
    CUTLASS_FP8_LAYOUT_H4(0,16,17,18,19, 22656,22784,22912,23040) \
    CUTLASS_FP8_LAYOUT_H4(0,20,21,22,23, 23168,23296,23424,23552) \
    CUTLASS_FP8_LAYOUT_H4(0,24,25,26,27, 23680,23808,23936,24064) \
    CUTLASS_FP8_LAYOUT_H4(0,28,29,30,31, 24192,24320,24448,24576) \
    CUTLASS_FP8_LAYOUT_H4(1, 0, 1, 2, 3, 24832,24960,25088,25216) \
    CUTLASS_FP8_LAYOUT_H4(1, 4, 5, 6, 7, 25344,25472,25600,25728) \
    CUTLASS_FP8_LAYOUT_H4(1, 8, 9,10,11, 25856,25984,26112,26240) \
    CUTLASS_FP8_LAYOUT_H4(1,12,13,14,15, 26368,26496,26624,26752) \
    CUTLASS_FP8_LAYOUT_H4(1,16,17,18,19, 26880,27008,27136,27264) \
    CUTLASS_FP8_LAYOUT_H4(1,20,21,22,23, 27392,27520,27648,27776) \
    CUTLASS_FP8_LAYOUT_H4(1,24,25,26,27, 27904,28032,28160,28288) \
    CUTLASS_FP8_LAYOUT_H4(1,28,29,30,31, 28416,28544,28672,28800) \
    CUTLASS_FP8_LAYOUT_BIG("P0_H ","HF8","1024",20608) CUTLASS_FP8_LAYOUT_BIG("P1_H ","HF8","1024",21632)
// FAST borrows the end of P1 before packing it; NATIVE reuses half 0's max scratch in RBUF.
#define CUTLASS_FP8_LAYOUT_MAX(H,A,B) CUTLASS_FP8_LAYOUT_BIG("RM_SC" #H,"F","16",A) CUTLASS_FP8_LAYOUT_BIG("V_MN" #H " ","F","16",B)
#define CUTLASS_FP8_LAYOUT_MAX1_FAST()   CUTLASS_FP8_LAYOUT_MAX(1,22528,22592)
#define CUTLASS_FP8_LAYOUT_MAX1_NATIVE() CUTLASS_FP8_LAYOUT_MAX(1,30144,30208)

// R_DP0/1 hold denominator partials in consumed score slots; R_DP0B/1B fit in the
// one-GRF gaps before and after the resident Q tile without touching Q or O.
#define CUTLASS_FP8_LAYOUT_STATE(KV) \
    CUTLASS_FP8_LAYOUT_REG("BIG   ","UD","7792","align=wordx32") \
    CUTLASS_FP8_LAYOUT_ALIAS("V_SA  ","UD","32 ",%5,0) CUTLASS_FP8_LAYOUT_ALIAS("V_LA  ","UD","16 ",%6,0) \
    CUTLASS_FP8_LAYOUT_ALIAS("HOT   ","UD","16 ",%7,0) CUTLASS_FP8_LAYOUT_ALIAS("HOT_D ","D ","16 ",%7,0) \
    CUTLASS_FP8_LAYOUT_ALIAS("HOT_F ","F ","16 ",%7,0) CUTLASS_FP8_LAYOUT_ALIAS("HOT_Q ","UQ","8  ",%7,0) \
    CUTLASS_FP8_LAYOUT_PT_##KV() \
    CUTLASS_FP8_LAYOUT_REG("V_M0  ","F ","16 ","align=GRF") CUTLASS_FP8_LAYOUT_REG("V_M1  ","F ","16 ","align=GRF") \
    CUTLASS_FP8_LAYOUT_REG("R_DEN0","F ","16 ","align=GRF") CUTLASS_FP8_LAYOUT_REG("R_DEN1","F ","16 ","align=GRF") \
    CUTLASS_FP8_LAYOUT_BIG("R_DP0 ","F ","16 ",22656) CUTLASS_FP8_LAYOUT_BIG("R_DP1 ","F ","16 ",26816) \
    CUTLASS_FP8_LAYOUT_REG("R_ONES","UD","16 ","align=GRF") \
    CUTLASS_FP8_LAYOUT_BIG("R_DP0B","F ","16 ",16384) CUTLASS_FP8_LAYOUT_BIG("R_DP1B","F ","16 ",20544) \
    CUTLASS_FP8_LAYOUT_BIG("V_BV  ","F ","32 ",28992) CUTLASS_FP8_LAYOUT_REG("VTA   ","F ","32 ","align=wordx32") \
    CUTLASS_FP8_LAYOUT_ALIAS("VTA_Q ","UQ","16 ",VTA,0) CUTLASS_FP8_LAYOUT_ALIAS("VTA_D ","D ","32 ",VTA,0) \
    CUTLASS_FP8_LAYOUT_REG("VTB   ","F ","32 ","align=wordx32") CUTLASS_FP8_LAYOUT_REG("VT0   ","F ","16 ","align=GRF") \
    CUTLASS_FP8_LAYOUT_ALIAS("VT0_D ","D ","16 ",VT0,0) CUTLASS_FP8_LAYOUT_ALIAS("VT0_UD","UD","16 ",VT0,0) \
    CUTLASS_FP8_LAYOUT_ALIAS("VT1   ","F ","16 ",VTB,0) \
    CUTLASS_FP8_LAYOUT_PRED("P_NEXT",1) CUTLASS_FP8_LAYOUT_PRED("P_EXIT",1) CUTLASS_FP8_LAYOUT_PRED("P_RS  ",16) \
    CUTLASS_FP8_LAYOUT_PRED("P_ZERO",16) CUTLASS_FP8_LAYOUT_PRED("P_LP  ",1) CUTLASS_FP8_LAYOUT_PRED("TPM   ",16)
#define CUTLASS_FP8_LAYOUT_OQS() \
    CUTLASS_FP8_LAYOUT_BIG("O0_F","F","2048",0) CUTLASS_FP8_LAYOUT_BIG("O1_F","F","2048",8192) \
    CUTLASS_FP8_LAYOUT_F128("O0_", 0, 1, 2, 3,     0,  512, 1024, 1536) \
    CUTLASS_FP8_LAYOUT_F128("O0_", 4, 5, 6, 7,  2048, 2560, 3072, 3584) \
    CUTLASS_FP8_LAYOUT_F128("O0_", 8, 9,10,11,  4096, 4608, 5120, 5632) \
    CUTLASS_FP8_LAYOUT_F128("O0_",12,13,14,15,  6144, 6656, 7168, 7680) \
    CUTLASS_FP8_LAYOUT_F128("O1_", 0, 1, 2, 3,  8192, 8704, 9216, 9728) \
    CUTLASS_FP8_LAYOUT_F128("O1_", 4, 5, 6, 7, 10240,10752,11264,11776) \
    CUTLASS_FP8_LAYOUT_F128("O1_", 8, 9,10,11, 12288,12800,13312,13824) \
    CUTLASS_FP8_LAYOUT_F128("O1_",12,13,14,15, 14336,14848,15360,15872) \
    CUTLASS_FP8_LAYOUT_Q("Q0",16448,16960,17472,17984) CUTLASS_FP8_LAYOUT_Q("Q1",18496,19008,19520,20032) \
    CUTLASS_FP8_LAYOUT_BIG("S0_F","F","1024",20608) CUTLASS_FP8_LAYOUT_BIG("S1_F","F","1024",24832) \
    CUTLASS_FP8_LAYOUT_F128("S0_0_",0,1,2,3, 20608,21120,21632,22144) \
    CUTLASS_FP8_LAYOUT_F128("S0_1_",0,1,2,3, 22656,23168,23680,24192) \
    CUTLASS_FP8_LAYOUT_F128("S1_0_",0,1,2,3, 24832,25344,25856,26368) \
    CUTLASS_FP8_LAYOUT_F128("S1_1_",0,1,2,3, 26880,27392,27904,28416)
#define CUTLASS_FP8_DECLARE(KV,EXP) \
    CUTLASS_FP8_LAYOUT_STATE(KV) CUTLASS_FP8_LAYOUT_OQS() CUTLASS_FP8_LAYOUT_H_##EXP() \
    CUTLASS_FP8_LAYOUT_P("P0",20608,20736,20864,20992,21120,21248,21376,21504) \
    CUTLASS_FP8_LAYOUT_P("P1",21632,21760,21888,22016,22144,22272,22400,22528) \
    CUTLASS_FP8_LAYOUT_KVBUF("VS0", 22720,22976,23232,23488,23744,24000,24256,24512) \
    CUTLASS_FP8_LAYOUT_KVBUF("VS1", 24768,25024,25280,25536,25792,26048,26304,26560) \
    CUTLASS_FP8_LAYOUT_KVBUF("VS2", 27072,27328,27584,27840,28096,28352,28608,28864) \
    CUTLASS_FP8_LAYOUT_KVBUF("RBUF",29120,29376,29632,29888,30144,30400,30656,30912) \
    CUTLASS_FP8_LAYOUT_A("A00_"," ",29120,29248,29376,29504) \
    CUTLASS_FP8_LAYOUT_A("A01_"," ",21632,21760,21888,22016) \
    CUTLASS_FP8_LAYOUT_A("A10_"," ",22144,22272,22400,22528) \
    CUTLASS_FP8_LAYOUT_A("A11A_","",24832,24960,25088,25216) \
    CUTLASS_FP8_LAYOUT_A("A11B_","",26880,27008,27136,27264) \
    CUTLASS_FP8_LAYOUT_MAX(0,30144,30208) CUTLASS_FP8_LAYOUT_MAX1_##EXP() \
    CUTLASS_FP8_LAYOUT_STAGE(0,20608) CUTLASS_FP8_LAYOUT_STAGE(1,21120) CUTLASS_FP8_LAYOUT_STAGE(2,21632) CUTLASS_FP8_LAYOUT_STAGE(3,22144) \
    CUTLASS_FP8_LAYOUT_STAGE(4,22656) CUTLASS_FP8_LAYOUT_STAGE(5,23168) CUTLASS_FP8_LAYOUT_STAGE(6,23680) CUTLASS_FP8_LAYOUT_STAGE(7,24192) \
    CUTLASS_FP8_LAYOUT_ALIAS("PLK_Q ","UQ","8 ",%0,0) CUTLASS_FP8_LAYOUT_ALIAS("PLK_UD","UD","16",%0,0) \
    CUTLASS_FP8_LAYOUT_ALIAS("PLK_Y ","D ","1 ",%0,24) CUTLASS_FP8_LAYOUT_ALIAS("PLV_Y ","D ","1 ",%1,24) \
    CUTLASS_FP8_LAYOUT_ALIAS("PFK_Y ","D ","1 ",%2,24) CUTLASS_FP8_LAYOUT_ALIAS("PFV_Y ","D ","1 ",%3,24)

// Rowmax uses two SIMD32 chains. The hot loop already has the low half in VT0;
// the masked tail must reduce all 64 score registers after masking.
#define CUTLASS_FP8_SM_FENCE "fence_sw\n"
#define CUTLASS_FP8_SM_SCORE(q,i) "S" #q "_F(" #i ",0)<1;1,0>"
#define CUTLASS_FP8_SM_MAX32(d,x,y) "max (M1_NM, 32) " #d "(0,0)<1> " x " " y "\n"
#define CUTLASS_FP8_SM_SEED(q,i,j,k,l) \
  CUTLASS_FP8_SM_MAX32(VTA, CUTLASS_FP8_SM_SCORE(q,i), CUTLASS_FP8_SM_SCORE(q,j)) \
  CUTLASS_FP8_SM_MAX32(VTB, CUTLASS_FP8_SM_SCORE(q,k), CUTLASS_FP8_SM_SCORE(q,l))
#define CUTLASS_FP8_SM_FOLD(q,i,j) \
  CUTLASS_FP8_SM_MAX32(VTA, "VTA(0,0)<1;1,0>", CUTLASS_FP8_SM_SCORE(q,i)) \
  CUTLASS_FP8_SM_MAX32(VTB, "VTB(0,0)<1;1,0>", CUTLASS_FP8_SM_SCORE(q,j))
#define CUTLASS_FP8_SM_LOW(q) \
  CUTLASS_FP8_SM_SEED(q,0,2,4,6) CUTLASS_FP8_SM_FOLD(q,8,10) CUTLASS_FP8_SM_FOLD(q,12,14) \
  CUTLASS_FP8_SM_FOLD(q,16,18) CUTLASS_FP8_SM_FOLD(q,20,22) CUTLASS_FP8_SM_FOLD(q,24,26) CUTLASS_FP8_SM_FOLD(q,28,30)
#define CUTLASS_FP8_SM_HIGH_REST(q) \
  CUTLASS_FP8_SM_FOLD(q,40,42) CUTLASS_FP8_SM_FOLD(q,44,46) CUTLASS_FP8_SM_FOLD(q,48,50) \
  CUTLASS_FP8_SM_FOLD(q,52,54) CUTLASS_FP8_SM_FOLD(q,56,58) CUTLASS_FP8_SM_FOLD(q,60,62)
#define CUTLASS_FP8_SM_REDUCE(d) \
  CUTLASS_FP8_SM_MAX32(VTA, "VTA(0,0)<1;1,0>", "VTB(0,0)<1;1,0>") \
  "max (M1_NM, 16) " #d "(0,0)<1> VTA(0,0)<1;1,0> VTA(1,0)<1;1,0>\n"
#define CUTLASS_FP8_ROWMAX_FIRST() CUTLASS_FP8_SM_LOW(0) CUTLASS_FP8_SM_REDUCE(VT0)
#define CUTLASS_FP8_SM_ROWMAX_HOT() \
  CUTLASS_FP8_SM_SEED(0,32,34,36,38) CUTLASS_FP8_SM_HIGH_REST(0) CUTLASS_FP8_SM_REDUCE(VT1) \
  "max (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0> VT0(0,0)<1;1,0>\n"
#define CUTLASS_FP8_SM_ROWMAX_FULL(q) \
  CUTLASS_FP8_SM_LOW(q) CUTLASS_FP8_SM_FOLD(q,32,34) CUTLASS_FP8_SM_FOLD(q,36,38) CUTLASS_FP8_SM_HIGH_REST(q) CUTLASS_FP8_SM_REDUCE(VT1)

// Always guard rising peaks. Only chase a falling peak while DEN is small relative
// to the key prefix, so a sparse early peak cannot suppress all later small weights.
#define CUTLASS_FP8_WINDOW_NATIVE "0x40600000:f"
#define CUTLASS_FP8_WINDOW_FAST   "0x40100000:f"
#define CUTLASS_FP8_STEP_NATIVE   "0x41800000:f"
#define CUTLASS_FP8_STEP_FAST     "0x42000000:f"
#define CUTLASS_FP8_INIT_FULL        "0x40000000:f"
#define CUTLASS_FP8_INIT_TAIL_NATIVE CUTLASS_FP8_INIT_FULL
#define CUTLASS_FP8_INIT_TAIL_FAST   "0x40100000:f"
#define CUTLASS_FP8_PREFIX(exp) \
  "add (M1_NM, 1) HOT_F(0,14)<1> HOT_F(0,14)<0;1,0> " CUTLASS_FP8_STEP_##exp "\n"
#define CUTLASS_FP8_SM_LAZY(q,lbl,exp) \
  "mul (M1_NM, 16) RM_SC" #q "(0,0)<1> VT1(0,0)<1;1,0> HOT_F(0,1)<0;1,0>\n" \
  "add (M1_NM, 16) V_MN" #q "(0,0)<1> RM_SC" #q "(0,0)<1;1,0> (-)V_M" #q "(0,0)<1;1,0>\n" \
  "cmp.ge (M1_NM, 16) P_ZERO R_DEN" #q "(0,0)<1;1,0> HOT_F(0,14)<0;1,0>\n" \
  "(P_ZERO) sel (M1_NM, 16) VT0(0,0)<1> V_MN" #q "(0,0)<1;1,0> (abs)V_MN" #q "(0,0)<1;1,0>\n" \
  "cmp.gt (M1_NM, 16) P_RS VT0(0,0)<1;1,0> " CUTLASS_FP8_WINDOW_##exp "\n" \
  "(P_RS.any) jmp (M1_NM, 16) L_RS" #q "_E" lbl "\n" \
  "L_RS" #q "_R" lbl ":\n"

// Each quartet has four slots (row, accumulator, score, half temporary, P register,
// low byte, high byte). Both exp schedules consume this same register map.
#define CUTLASS_FP8_SM_BANK_0(a,b) a
#define CUTLASS_FP8_SM_BANK_1(a,b) b
#define CUTLASS_FP8_SM_QUAD(q,a0,a1,...) CUTLASS_FP8_SM_SLOTS(q, CUTLASS_FP8_SM_BANK_##q(#a0,#a1), __VA_ARGS__)
#define CUTLASS_FP8_SM_SLOTS(q,a,s0,s1,s2,s3,h0,h1,h2,h3,p0,p1) \
  (q,a "_0",s0,h0,p0,0,1), (q,a "_1",s1,h1,p0,2,3), \
  (q,a "_2",s2,h2,p1,0,1), (q,a "_3",s3,h3,p1,2,3)
//                         Q  accumulator banks   score registers      H registers     P registers
#define CUTLASS_FP8_SM_G0(q) CUTLASS_FP8_SM_QUAD(q, A00, A10,   0,  2,  4,  6,      0,  1,  2,  3,    0,  1)
#define CUTLASS_FP8_SM_G1(q) CUTLASS_FP8_SM_QUAD(q, A00, A10,   8, 10, 12, 14,      4,  5,  6,  7,    2,  3)
#define CUTLASS_FP8_SM_G2(q) CUTLASS_FP8_SM_QUAD(q, A00, A10,  16, 18, 20, 22,      8,  9, 10, 11,    4,  5)
#define CUTLASS_FP8_SM_G3(q) CUTLASS_FP8_SM_QUAD(q, A00, A10,  24, 26, 28, 30,     12, 13, 14, 15,    6,  7)
#define CUTLASS_FP8_SM_G4(q) CUTLASS_FP8_SM_QUAD(q, A01, A11A, 32, 34, 36, 38,     16, 17, 18, 19,    8,  9)
#define CUTLASS_FP8_SM_G5(q) CUTLASS_FP8_SM_QUAD(q, A01, A11A, 40, 42, 44, 46,     20, 21, 22, 23,   10, 11)
#define CUTLASS_FP8_SM_G6(q) CUTLASS_FP8_SM_QUAD(q, A01, A11B, 48, 50, 52, 54,     24, 25, 26, 27,   12, 13)
#define CUTLASS_FP8_SM_G7(q) CUTLASS_FP8_SM_QUAD(q, A01, A11B, 56, 58, 60, 62,     28, 29, 30, 31,   14, 15)
#define CUTLASS_FP8_SM_MAD(q,a,s,scale) \
  "mad (M1_NM, 32) " a "(0,0)<1> " CUTLASS_FP8_SM_SCORE(q,s) " HOT_F(0," #scale ")<0;1,0> V_BV(0,0)<1;1,0>\n"

// SLM stores, row sums and transposed V loads have different issue points in each schedule.
#define CUTLASS_FP8_SM_STORE(q,p,offset) "lsc_store.slm (M1_NM, 32) flat[V_SA+" #offset "]:a32 P" #q "_ST" #p ":d32\n"
#define CUTLASS_FP8_SM_STORE_0L CUTLASS_FP8_SM_STORE(0,0,0)    CUTLASS_FP8_SM_STORE(0,2,128)   CUTLASS_FP8_SM_STORE(0,4,256)   CUTLASS_FP8_SM_STORE(0,6,384)
#define CUTLASS_FP8_SM_STORE_0H CUTLASS_FP8_SM_STORE(0,8,512)  CUTLASS_FP8_SM_STORE(0,10,640)  CUTLASS_FP8_SM_STORE(0,12,768)  CUTLASS_FP8_SM_STORE(0,14,896)
#define CUTLASS_FP8_SM_STORE_1L CUTLASS_FP8_SM_STORE(1,0,1024) CUTLASS_FP8_SM_STORE(1,2,1152)  CUTLASS_FP8_SM_STORE(1,4,1280)  CUTLASS_FP8_SM_STORE(1,6,1408)
#define CUTLASS_FP8_SM_STORE_1H CUTLASS_FP8_SM_STORE(1,8,1536) CUTLASS_FP8_SM_STORE(1,10,1664) CUTLASS_FP8_SM_STORE(1,12,1792) CUTLASS_FP8_SM_STORE(1,14,1920)
#define CUTLASS_FP8_SM_ROWSUM(q) \
  "dpas.hf8.hf8.8.1 (M1, 16) R_DP" #q ".0  %%null.0 P" #q "_C0.0 R_ONES(0,0)\n" \
  "dpas.hf8.hf8.8.1 (M1, 16) R_DP" #q "B.0 %%null.0 P" #q "_C1.0 R_ONES(0,0)\n"
#define CUTLASS_FP8_SM_LOAD_P0 \
  "lsc_load.slm (M1_NM, 16) P0_C0:d32x8 flat[V_LA+0]:a32\n" \
  "lsc_load.slm (M1_NM, 16) P0_C1:d32x8 flat[V_LA+512]:a32\n"
#define CUTLASS_FP8_SM_VLOAD(d,x,y) \
  "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) " #d ":d8.4x16x32nt flat[%1+(" #x "," #y ")]\n"

// FastExp issues four MADs together, then saturates and packs two pairs of results.
#define CUTLASS_FP8_SM_FAST_BIAS(q) \
  "mul (M1_NM, 16) VT0(0,0)<1> V_M" #q "(0,0)<1;1,0> 0xC1000000:f\n" \
  "add (M1_NM, 16) V_BV(0,0)<1> VT0(0,0)<1;1,0> 0x42D44F5C:f\n" \
  "add (M1_NM, 16) V_BV(1,0)<1> VT0(0,0)<1;1,0> 0x42D44F5C:f\n"
#define CUTLASS_FP8_SM_FAST_MAD(q,a,s,h,p,lo,hi) CUTLASS_FP8_SM_MAD(q,a,s,12)
#define CUTLASS_FP8_SM_FAST_PACK(q,a,s,h,p,lo,hi) \
  "mov.sat (M1_NM, 16) P" #q "_B(" #p "," #lo ")<4> " a "(0,0)<1;1,0>\n" \
  "mov.sat (M1_NM, 16) P" #q "_B(" #p "," #hi ")<4> " a "(1,0)<1;1,0>\n"
#define CUTLASS_FP8_SM_FAST4(g) CUTLASS_FP8_SM_FAST4_SLOTS(g)
#define CUTLASS_FP8_SM_FAST4_SLOTS(a,b,c,d) \
  CUTLASS_FP8_SM_FAST_MAD a CUTLASS_FP8_SM_FAST_MAD b CUTLASS_FP8_SM_FAST_MAD c CUTLASS_FP8_SM_FAST_MAD d CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_FAST_PACK a CUTLASS_FP8_SM_FAST_PACK b CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_FAST_PACK c CUTLASS_FP8_SM_FAST_PACK d CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_FAST8(q,g,h) CUTLASS_FP8_SM_FAST4(CUTLASS_FP8_SM_G##g(q)) CUTLASS_FP8_SM_FAST4(CUTLASS_FP8_SM_G##h(q))
#define CUTLASS_FP8_SM_SCHEDULE_FAST(lbl) \
  CUTLASS_FP8_SM_FAST_BIAS(0) \
  CUTLASS_FP8_SM_FAST8(0,0,1) CUTLASS_FP8_SM_FAST8(0,2,3) \
  CUTLASS_FP8_SM_STORE_0L CUTLASS_FP8_SM_FENCE CUTLASS_FP8_SM_VLOAD(RBUF,0,32) CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_FAST8(0,4,5) CUTLASS_FP8_SM_FAST8(0,6,7) \
  CUTLASS_FP8_SM_STORE_0H CUTLASS_FP8_SM_ROWSUM(0) CUTLASS_FP8_SM_FENCE CUTLASS_FP8_SM_VLOAD(VS0,0,0) CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_ROWMAX_FULL(1) CUTLASS_FP8_SM_LAZY(1,lbl,FAST) \
  CUTLASS_FP8_SM_FENCE CUTLASS_FP8_SM_LOAD_P0 CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_FAST_BIAS(1) \
  CUTLASS_FP8_SM_FAST8(1,0,1) CUTLASS_FP8_SM_FAST8(1,2,3) CUTLASS_FP8_SM_STORE_1L \
  CUTLASS_FP8_SM_FAST8(1,4,5) CUTLASS_FP8_SM_FENCE CUTLASS_FP8_SM_VLOAD(VS1,64,0) CUTLASS_FP8_SM_FENCE \
  CUTLASS_FP8_SM_FAST8(1,6,7) \
  CUTLASS_FP8_SM_STORE_1H CUTLASS_FP8_SM_ROWSUM(1) CUTLASS_FP8_SM_FENCE CUTLASS_FP8_SM_VLOAD(VS2,64,32)

// Native EMVEC64. Low/high exp operate on opposite SIMD16 halves of one SIMD32 MAD.
#define CUTLASS_FP8_SM_NATIVE_BIAS(q) \
  "add (M1_NM, 16) V_BV(0,0)<1> (-)V_M" #q "(0,0)<1;1,0> 0x40A00000:f\n" \
  "add (M1_NM, 16) V_BV(1,0)<1> (-)V_M" #q "(0,0)<1;1,0> 0x40A00000:f\n" CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_NMAD(q,a,s,h,p,lo,hi) CUTLASS_FP8_SM_MAD(q,a,s,1) CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_EXP(a,i) "exp (M1_NM, 16) " a "(" #i ",0)<1> " a "(" #i ",0)<1;1,0>\n"
#define CUTLASS_FP8_SM_EXP_LO(q,a,s,h,p,lo,hi) CUTLASS_FP8_SM_EXP(a,0) CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_EXP_HI(q,a,s,h,p,lo,hi) CUTLASS_FP8_SM_EXP(a,1) CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_EXP_BOTH(q,a,s,h,p,lo,hi) CUTLASS_FP8_SM_EXP(a,0) CUTLASS_FP8_SM_EXP(a,1) CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_HALF(q,a,s,h,p,lo,hi) \
  "mov (M1_NM, 32) H" #q "_" #h "(0,0)<2> " a "(0,0)<1;1,0>\n" CUTLASS_FP8_SM_FENCE
#define CUTLASS_FP8_SM_NPACK(q,a,s,h,p,lo,hi) \
  "mov (M1_NM, 16) P" #q "_H(" #p "," #lo ")<4>   H" #q "_" #h "(0,0)<2;1,0>\n" \
  "mov (M1_NM, 16) P" #q "_H(" #p "," #hi ")<4> H" #q "_" #h "(1,0)<2;1,0>\n" CUTLASS_FP8_SM_FENCE

#define CUTLASS_FP8_SM_PRIME(g) CUTLASS_FP8_SM_PRIME4(g)
#define CUTLASS_FP8_SM_PRIME4(a,b,c,d) \
  CUTLASS_FP8_SM_NMAD a CUTLASS_FP8_SM_EXP_BOTH a \
  CUTLASS_FP8_SM_NMAD b CUTLASS_FP8_SM_EXP_BOTH b \
  CUTLASS_FP8_SM_NMAD c CUTLASS_FP8_SM_HALF a CUTLASS_FP8_SM_EXP_BOTH c \
  CUTLASS_FP8_SM_NMAD d CUTLASS_FP8_SM_HALF b CUTLASS_FP8_SM_EXP_LO d

// Steady state at slot t: issue MAD(t), pack(t-4), optional I/O, exp.high(t-1),
// convert(t-2), exp.low(t). Keep the previous quartet live across row and bank changes.
#define CUTLASS_FP8_SM_TICK(now,prev1,prev2,prev4,io) \
  CUTLASS_FP8_SM_NMAD now CUTLASS_FP8_SM_NPACK prev4 io \
  CUTLASS_FP8_SM_EXP_HI prev1 CUTLASS_FP8_SM_HALF prev2 CUTLASS_FP8_SM_EXP_LO now
#define CUTLASS_FP8_SM_PIPE(prev,cur,io2,io3) CUTLASS_FP8_SM_PIPE4(prev,cur,io2,io3)
#define CUTLASS_FP8_SM_PIPE4(p0,p1,p2,p3,n0,n1,n2,n3,io2,io3) \
  CUTLASS_FP8_SM_TICK(n0,p3,p2,p0,"") \
  CUTLASS_FP8_SM_TICK(n1,n0,p3,p1,"") \
  CUTLASS_FP8_SM_TICK(n2,n1,n0,p2,io2) \
  CUTLASS_FP8_SM_TICK(n3,n2,n1,p3,io3)
#define CUTLASS_FP8_SM_DRAIN(g) CUTLASS_FP8_SM_DRAIN4(g)
#define CUTLASS_FP8_SM_DRAIN4(a,b,c,d) \
  CUTLASS_FP8_SM_NPACK a CUTLASS_FP8_SM_EXP_HI d CUTLASS_FP8_SM_HALF c \
  CUTLASS_FP8_SM_NPACK b CUTLASS_FP8_SM_HALF d \
  CUTLASS_FP8_SM_NPACK c CUTLASS_FP8_SM_NPACK d

#define CUTLASS_FP8_SM_EMVEC_ROW(q,read_p,store_lo,load_v) \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G0(q), CUTLASS_FP8_SM_G1(q), read_p, "") \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G1(q), CUTLASS_FP8_SM_G2(q), "", "") \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G2(q), CUTLASS_FP8_SM_G3(q), "", "") \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G3(q), CUTLASS_FP8_SM_G4(q), "", store_lo) \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G4(q), CUTLASS_FP8_SM_G5(q), "", "") \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G5(q), CUTLASS_FP8_SM_G6(q), "", load_v) \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G6(q), CUTLASS_FP8_SM_G7(q), "", "")
#define CUTLASS_FP8_SM_SCHEDULE_NATIVE(lbl) \
  CUTLASS_FP8_SM_ROWMAX_FULL(1) CUTLASS_FP8_SM_LAZY(1,lbl,NATIVE) \
  CUTLASS_FP8_SM_NATIVE_BIAS(0) CUTLASS_FP8_SM_PRIME(CUTLASS_FP8_SM_G0(0)) \
  CUTLASS_FP8_SM_EMVEC_ROW(0, "", CUTLASS_FP8_SM_STORE_0L CUTLASS_FP8_SM_VLOAD(RBUF,0,32) CUTLASS_FP8_SM_FENCE, "") \
  CUTLASS_FP8_SM_NATIVE_BIAS(1) \
  CUTLASS_FP8_SM_PIPE(CUTLASS_FP8_SM_G7(0), CUTLASS_FP8_SM_G0(1), "", \
              CUTLASS_FP8_SM_STORE_0H CUTLASS_FP8_SM_ROWSUM(0) CUTLASS_FP8_SM_VLOAD(VS0,0,0) CUTLASS_FP8_SM_FENCE) \
  CUTLASS_FP8_SM_EMVEC_ROW(1, CUTLASS_FP8_SM_LOAD_P0 CUTLASS_FP8_SM_FENCE, CUTLASS_FP8_SM_STORE_1L CUTLASS_FP8_SM_FENCE, \
                   CUTLASS_FP8_SM_VLOAD(VS1,64,0) CUTLASS_FP8_SM_FENCE) \
  CUTLASS_FP8_SM_DRAIN(CUTLASS_FP8_SM_G7(1)) \
  CUTLASS_FP8_SM_STORE_1H CUTLASS_FP8_SM_ROWSUM(1) CUTLASS_FP8_SM_VLOAD(VS2,64,32)

// EXP is FAST or NATIVE; LBL is the kernel's string-literal label suffix.
// Both packets end at the VS2 load, leaving subsequent prefetches/fences to the caller.
#define CUTLASS_FP8_SOFTMAX_HOT(EXP,LBL) \
  CUTLASS_FP8_SM_ROWMAX_HOT() CUTLASS_FP8_SM_LAZY(0,LBL,EXP) CUTLASS_FP8_SM_SCHEDULE_##EXP(LBL)
#define CUTLASS_FP8_SOFTMAX_TAIL(EXP,LBL) \
  CUTLASS_FP8_SM_ROWMAX_FULL(0) CUTLASS_FP8_SM_LAZY(0,"T" LBL,EXP) CUTLASS_FP8_SM_SCHEDULE_##EXP("T" LBL)

// One O half holds 16 query rows x eight 16-float GRFs per row. The same map serves both
// traversals: rescale a whole row, or pack one column-pair across eight rows for a 2D store.
// Each entry: (half, staging buffer, staging row, scale lane, eight O_F GRF indices).
#define CUTLASS_FP8_OUT_ROWS_0(F,H,S) \
    F(H,S,0,0, 0, 8,16,24,32,40,48,56) \
    F(H,S,1,1, 1, 9,17,25,33,41,49,57) \
    F(H,S,2,2, 2,10,18,26,34,42,50,58) \
    F(H,S,3,3, 3,11,19,27,35,43,51,59) \
    F(H,S,4,4, 4,12,20,28,36,44,52,60) \
    F(H,S,5,5, 5,13,21,29,37,45,53,61) \
    F(H,S,6,6, 6,14,22,30,38,46,54,62) \
    F(H,S,7,7, 7,15,23,31,39,47,55,63)
#define CUTLASS_FP8_OUT_ROWS_8(F,H,S) \
    F(H,S,0, 8, 64,72,80,88, 96,104,112,120) \
    F(H,S,1, 9, 65,73,81,89, 97,105,113,121) \
    F(H,S,2,10, 66,74,82,90, 98,106,114,122) \
    F(H,S,3,11, 67,75,83,91, 99,107,115,123) \
    F(H,S,4,12, 68,76,84,92,100,108,116,124) \
    F(H,S,5,13, 69,77,85,93,101,109,117,125) \
    F(H,S,6,14, 70,78,86,94,102,110,118,126) \
    F(H,S,7,15, 71,79,87,95,103,111,119,127)

#define CUTLASS_FP8_OUT_REG(H,R) "O" #H "_F(" #R ",0)"
#define CUTLASS_FP8_OUT_RS_MUL(H,L,R) \
    "mul (M1_NM, 16) " CUTLASS_FP8_OUT_REG(H,R) "<1> " CUTLASS_FP8_OUT_REG(H,R) "<1;1,0> VT1(0," #L ")<0;1,0>\n"
#define CUTLASS_FP8_OUT_RS_ROW(H,S,R,L,A,B,C,D,E,F,G,J) \
    CUTLASS_FP8_OUT_RS_MUL(H,L,A) CUTLASS_FP8_OUT_RS_MUL(H,L,B) CUTLASS_FP8_OUT_RS_MUL(H,L,C) CUTLASS_FP8_OUT_RS_MUL(H,L,D) \
    CUTLASS_FP8_OUT_RS_MUL(H,L,E) CUTLASS_FP8_OUT_RS_MUL(H,L,F) CUTLASS_FP8_OUT_RS_MUL(H,L,G) CUTLASS_FP8_OUT_RS_MUL(H,L,J)
// The first reference needs headroom but no scaling of the zero accumulators.
// Later drops require DEN below the prefix threshold and amplify DEN and O by at most 2^32.
#define CUTLASS_FP8_OUT_RS_HALF(H,SUFFIX,LBL,EXP,HEADROOM) \
    "L_RS" #H "_E" SUFFIX LBL ":\n" \
  "cmp.eq (M1_NM, 1) P_LP HOT_F(0,14)<0;1,0> " CUTLASS_FP8_STEP_##EXP "\n" \
  "(P_LP) jmp (M1_NM, 1) L_RS" #H "_I" SUFFIX LBL "\n" \
    "add (M1_NM, 16) V_MN" #H "(0,0)<1> V_M" #H "(0,0)<1;1,0> 0xC2000000:f\n" \
    "max (M1_NM, 16) V_MN" #H "(0,0)<1> V_MN" #H "(0,0)<1;1,0> RM_SC" #H "(0,0)<1;1,0>\n" \
    "(P_RS) sel (M1_NM, 16) VT0(0,0)<1> V_MN" #H "(0,0)<1;1,0> V_M" #H "(0,0)<1;1,0>\n" \
  "cmp.lt (M1_NM, 16) P_ZERO V_M" #H "(0,0)<1;1,0> 0xE0A8652B:f\n" \
    "add (M1_NM, 16) VT1(0,0)<1> V_M" #H "(0,0)<1;1,0> (-)VT0(0,0)<1;1,0>\n" \
    "exp (M1_NM, 16) VT1(0,0)<1> VT1(0,0)<1;1,0>\n" \
    "(P_ZERO) mov (M1_NM, 16) VT1(0,0)<1> 0x00000000:f\n" \
  "mov (M1_NM, 16) V_M" #H "(0,0)<1> VT0(0,0)<1;1,0>\n" \
    "mul (M1_NM, 16) R_DEN" #H "(0,0)<1> R_DEN" #H "(0,0)<1;1,0> VT1(0,0)<1;1,0>\n" \
    CUTLASS_FP8_OUT_ROWS_0(CUTLASS_FP8_OUT_RS_ROW,H,0) CUTLASS_FP8_OUT_ROWS_8(CUTLASS_FP8_OUT_RS_ROW,H,0) \
  "jmp (M1_NM, 1) L_RS" #H "_R" SUFFIX LBL "\n" \
  "L_RS" #H "_I" SUFFIX LBL ":\n" \
  "add (M1_NM, 16) RM_SC" #H "(0,0)<1> RM_SC" #H "(0,0)<1;1,0> " HEADROOM "\n" \
  "max (M1_NM, 16) V_M" #H "(0,0)<1> RM_SC" #H "(0,0)<1;1,0> 0xF149F2CA:f\n" \
    "jmp (M1_NM, 1) L_RS" #H "_R" SUFFIX LBL "\n"
#define CUTLASS_FP8_OUT_RS_BOTH(S,LBL,EXP,HEADROOM) \
    CUTLASS_FP8_OUT_RS_HALF(0,S,LBL,EXP,HEADROOM) CUTLASS_FP8_OUT_RS_HALF(1,S,LBL,EXP,HEADROOM)

// Two FP32 GRFs become one BF16 GRF. Both halves reuse half 0's max temporaries here.
#define CUTLASS_FP8_OUT_PACK(H,S,R,L,LO,HI) \
    "mul (M1_NM, 16) RM_SC0(0,0)<1> " CUTLASS_FP8_OUT_REG(H,LO) "<1;1,0> VT0(0," #L ")<0;1,0>\n" \
    "mul (M1_NM, 16) V_MN0(0,0)<1>  " CUTLASS_FP8_OUT_REG(H,HI) "<1;1,0> VT0(0," #L ")<0;1,0>\n" \
    "mov (M1_NM, 16) STG_BF" #S "(" #R ",0)<1>  RM_SC0(0,0)<1;1,0>\n" \
    "mov (M1_NM, 16) STG_BF" #S "(" #R ",16)<1> V_MN0(0,0)<1;1,0>\n"
#define CUTLASS_FP8_OUT_PAIR_0(H,S,R,L,A,B,C,D,E,F,G,J)  CUTLASS_FP8_OUT_PACK(H,S,R,L,A,B)
#define CUTLASS_FP8_OUT_PAIR_16(H,S,R,L,A,B,C,D,E,F,G,J) CUTLASS_FP8_OUT_PACK(H,S,R,L,C,D)
#define CUTLASS_FP8_OUT_PAIR_32(H,S,R,L,A,B,C,D,E,F,G,J) CUTLASS_FP8_OUT_PACK(H,S,R,L,E,F)
#define CUTLASS_FP8_OUT_PAIR_48(H,S,R,L,A,B,C,D,E,F,G,J) CUTLASS_FP8_OUT_PACK(H,S,R,L,G,J)
#define CUTLASS_FP8_OUT_TILE(H,S,X,Y) \
    CUTLASS_FP8_OUT_ROWS_##Y(CUTLASS_FP8_OUT_PAIR_##X,H,S) \
    "lsc_store_block2d.ugm.uc.wb.uc (M1, 1) flat[%0+(" #X "," #Y ")] STG_UD" #S ":d32.16x8nn\n"
// Multiply each row by descale_v / DEN; use a zero factor for an empty row.
#define CUTLASS_FP8_OUT_NORM_HALF(H) \
    "inv (M1_NM, 16) VT0(0,0)<1> R_DEN" #H "(0,0)<1;1,0>\n" \
    "mul (M1_NM, 16) VT0(0,0)<1> VT0(0,0)<1;1,0> HOT_F(0,13)<0;1,0>\n" \
    "cmp.le (M1_NM, 16) P_ZERO R_DEN" #H "(0,0)<1;1,0> 0x00000000:f\n" \
    "(P_ZERO) mov (M1_NM, 16) VT0(0,0)<1> 0x00000000:f\n" \
    CUTLASS_FP8_OUT_TILE(H,0,0,0) CUTLASS_FP8_OUT_TILE(H,2,16,0) CUTLASS_FP8_OUT_TILE(H,4,32,0) CUTLASS_FP8_OUT_TILE(H,6,48,0) \
    CUTLASS_FP8_OUT_TILE(H,1,0,8) CUTLASS_FP8_OUT_TILE(H,3,16,8) CUTLASS_FP8_OUT_TILE(H,5,32,8) CUTLASS_FP8_OUT_TILE(H,7,48,8)
// K is no longer needed: repurpose its block2D payload for O, then advance Y by 16 rows.
#define CUTLASS_FP8_EPILOGUE() \
    "mov (M1_NM, 1) PLK_Q(0,0)<1>  HOT_Q(0,3)<0;1,0>\n" \
    "mov (M1_NM, 1) PLK_UD(0,2)<1> 255:ud\n" \
    "mov (M1_NM, 1) PLK_UD(0,3)<1> HOT(0,8)<0;1,0>\n" \
    "mov (M1_NM, 1) PLK_UD(0,4)<1> HOT(0,15)<0;1,0>\n" \
    "mov (M1_NM, 1) PLK_UD(0,5)<1> 0:ud\n" \
    "mov (M1_NM, 1) PLK_UD(0,6)<1> HOT(0,9)<0;1,0>\n" \
    "mov (M1_NM, 1) PLK_UD(0,7)<1> 0x0000070F:ud\n" \
    CUTLASS_FP8_OUT_NORM_HALF(0) \
    "add (M1_NM, 1) PLK_UD(0,6)<1> PLK_UD(0,6)<0;1,0> 16:ud\n" \
    CUTLASS_FP8_OUT_NORM_HALF(1)

// One SIMD32 move clears two GRFs; the tail mask below visits individual key columns.
#define CUTLASS_FP8_APPLY8(OP, M, A, B, C, D, E, F, G, H) \
    OP(M,A) OP(M,B) OP(M,C) OP(M,D) OP(M,E) OP(M,F) OP(M,G) OP(M,H)
#define CUTLASS_FP8_CLEAR_PAIR(M, R) "mov (M1_NM, 32) O" #M "_F(" #R ",0)<1> 0x00000000:f\n"
#define CUTLASS_FP8_CLEAR_OUTPUT(M) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,   0,   2,   4,   6,   8,  10,  12,  14) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  16,  18,  20,  22,  24,  26,  28,  30) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  32,  34,  36,  38,  40,  42,  44,  46) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  48,  50,  52,  54,  56,  58,  60,  62) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  64,  66,  68,  70,  72,  74,  76,  78) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  80,  82,  84,  86,  88,  90,  92,  94) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M,  96,  98, 100, 102, 104, 106, 108, 110) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_CLEAR_PAIR, M, 112, 114, 116, 118, 120, 122, 124, 126)
#define CUTLASS_FP8_PROLOGUE() \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q0H0:d32.16x16tn flat[%4+(0,0)]\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q0H1:d32.16x16tn flat[%4+(16,0)]\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q1H0:d32.16x16tn flat[%4+(0,16)]\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) Q1H1:d32.16x16tn flat[%4+(16,16)]\n" \
    "mov (M1_NM, 16) R_ONES(0,0)<1> 0x38383838:ud\n" \
    "mov (M1_NM, 16) R_DEN0(0,0)<1> 0x00000000:f\n" \
    "mov (M1_NM, 16) R_DEN1(0,0)<1> 0x00000000:f\n" \
    "mov (M1_NM, 16) V_M0(0,0)<1> 0xF149F2CA:f\n" \
    "mov (M1_NM, 16) V_M1(0,0)<1> 0xF149F2CA:f\n" \
    CUTLASS_FP8_CLEAR_OUTPUT(0) CUTLASS_FP8_CLEAR_OUTPUT(1) \
    "mul (M1_NM, 1) HOT_F(0,12)<1> HOT_F(0,1)<0;1,0> 0x41000000:f\n"

// VTA_D[2] is a logical tile. Return the first physical row of its page in VT0_D[0].
// With a null table, the clamped logical page ID itself is the physical ID.
#define CUTLASS_FP8_PAGE_BASE(LBL, SITE) \
    "shr (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,3)<0;1,0>\n" \
    "min (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> PT_D(0,5)<0;1,0>\n" \
    "mov (M1_NM, 1) VT0_D(0,0)<1> VTA_D(0,3)<0;1,0>\n" \
    "cmp.eq (M1_NM, 1) P_LP PT_D(0,9)<0;1,0> 0:d\n" \
    "(P_LP) jmp (M1_NM, 1) L_PTN" LBL "_" #SITE "\n" \
    "shl (M1_NM, 1) VTA_D(0,0)<1> VTA_D(0,3)<0;1,0> 2:d\n" \
    "mov (M1_NM, 1) VTA_D(0,1)<1> 0:d\n" \
    "add (M1_NM, 1) VTA_Q(0,0)<1> PT_Q(0,0)<0;1,0> VTA_Q(0,0)<0;1,0>\n" \
    "lsc_load.ugm.ca.ca (M1_NM, 1) VT0_UD:d32 flat[VTA_Q]:a64\n" \
    "L_PTN" LBL "_" #SITE ":\n" \
    "shl (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,4)<0;1,0>\n"
#define CUTLASS_FP8_PAGE_OFFSET() \
    "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
    "shl (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,3)<0;1,0> 6:d\n" \
    "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> VTA_D(0,3)<0;1,0>\n"
#define CUTLASS_FP8_WITHIN_PAGE(LBL, TARGET) \
    "and (M1_NM, 1) VTA_D(0,3)<1> VTA_D(0,2)<0;1,0> PT_D(0,2)<0;1,0>\n" \
    "cmp.ne (M1_NM, 1) P_LP VTA_D(0,3)<0;1,0> 0:d\n" \
    "(P_LP) jmp (M1_NM, 1) " #TARGET LBL "\n"
#define CUTLASS_FP8_SET_KV_ROW() \
    "mov (M1_NM, 1) PLK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
    "mov (M1_NM, 1) PLV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"
#define CUTLASS_FP8_SET_PREFETCH_ROW() \
    "add (M1_NM, 1) VT0_D(0,0)<1> VT0_D(0,0)<0;1,0> PT_D(0,6)<0;1,0>\n" \
    "mov (M1_NM, 1) PFK_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n" \
    "mov (M1_NM, 1) PFV_Y(0,0)<1> VT0_D(0,0)<0;1,0>\n"
#define CUTLASS_FP8_ADVANCE_Y(Y) "add (M1_NM, 1) " #Y "(0,0)<1> " #Y "(0,0)<0;1,0> 64:d\n"
#define CUTLASS_FP8_PREFETCH_KV(DESC) \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" DESC " flat[%2+(0,0)]\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) %%null:" DESC " flat[%3+(0,0)]\n"
#define CUTLASS_FP8_PREFETCH_CONTIG(DESC) CUTLASS_FP8_PREFETCH_KV(DESC) CUTLASS_FP8_ADVANCE_Y(PFK_Y) CUTLASS_FP8_ADVANCE_Y(PFV_Y)
#define CUTLASS_FP8_PREFETCH_PRIME_CONTIG(DESC, LBL, TILE) CUTLASS_FP8_PREFETCH_CONTIG(DESC)
#define CUTLASS_FP8_PREFETCH_PRIME_PAGED(DESC, LBL, TILE) \
    "mov (M1_NM, 1) VTA_D(0,2)<1> " #TILE ":d\n" \
    CUTLASS_FP8_PAGE_BASE(LBL, TILE) CUTLASS_FP8_PAGE_OFFSET() CUTLASS_FP8_SET_PREFETCH_ROW() CUTLASS_FP8_PREFETCH_KV(DESC)
#define CUTLASS_FP8_PREFETCH_NEXT_CONTIG(DESC, LBL) CUTLASS_FP8_PREFETCH_CONTIG(DESC)
#define CUTLASS_FP8_PREFETCH_NEXT_PAGED(DESC, LBL) \
    "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> 4:d\n" \
    CUTLASS_FP8_WITHIN_PAGE(LBL, L_PFS) CUTLASS_FP8_PAGE_BASE(LBL, 4) CUTLASS_FP8_SET_PREFETCH_ROW() \
    "jmp (M1_NM, 1) L_PFE" LBL "\n" \
    "L_PFS" LBL ":\n" CUTLASS_FP8_ADVANCE_Y(PFK_Y) CUTLASS_FP8_ADVANCE_Y(PFV_Y) \
    "L_PFE" LBL ":\n" CUTLASS_FP8_PREFETCH_KV(DESC)
#define CUTLASS_FP8_NEXT_K_CONTIG(LBL) ""
#define CUTLASS_FP8_NEXT_K_PAGED(LBL) \
    "(!P_NEXT) jmp (M1_NM, 1) L_PKN" LBL "\n" \
    "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,10)<0;1,0> 1:d\n" \
    CUTLASS_FP8_WITHIN_PAGE(LBL, L_PKN) CUTLASS_FP8_PAGE_BASE(LBL, 5) CUTLASS_FP8_SET_KV_ROW() \
    "L_PKN" LBL ":\n"
#define CUTLASS_FP8_TAIL_K_CONTIG(LBL) ""
#define CUTLASS_FP8_TAIL_K_PAGED(LBL) \
    "add (M1_NM, 1) VTA_D(0,2)<1> HOT_D(0,0)<0;1,0> HOT_D(0,10)<0;1,0>\n" \
    CUTLASS_FP8_PAGE_BASE(LBL, 6) CUTLASS_FP8_PAGE_OFFSET() CUTLASS_FP8_SET_KV_ROW()

// QK: two 16-query halves by four score stripes. The first K slice starts at null;
// all later slices accumulate into that stripe. RBUF and VS0 trade K/V lifetimes.
#define CUTLASS_FP8_QK_NULL(DST) "%%null"
#define CUTLASS_FP8_QK_ACC(DST) #DST
#define CUTLASS_FP8_QK_PAIR(DST, FIRST, Q0, Q1, BUF, K0, K1) \
    "dpas.hf8.hf8.8.8 (M1, 16) " #DST ".0 " FIRST ".0 " #Q0 ".0 " #BUF "_K" #K0 "(0,0)\n" \
    "dpas.hf8.hf8.8.8 (M1, 16) " #DST ".0 " #DST ".0 " #Q1 ".0 " #BUF "_K" #K1 "(0,0)\n"
#define CUTLASS_FP8_QK_HALF(S, Q0, Q1, BUF, FIRST) \
    CUTLASS_FP8_QK_PAIR(S##_0, FIRST(S##_0), Q0, Q1, BUF, 0, 4) \
    CUTLASS_FP8_QK_PAIR(S##_1, FIRST(S##_1), Q0, Q1, BUF, 1, 5) \
    CUTLASS_FP8_QK_PAIR(S##_2, FIRST(S##_2), Q0, Q1, BUF, 2, 6) \
    CUTLASS_FP8_QK_PAIR(S##_3, FIRST(S##_3), Q0, Q1, BUF, 3, 7)
#define CUTLASS_FP8_QK_STRIPES(N, Q0, Q1, BUF, FIRST) \
    CUTLASS_FP8_QK_HALF(S0_##N, Q0S##Q0, Q0S##Q1, BUF, FIRST) \
    CUTLASS_FP8_QK_HALF(S1_##N, Q1S##Q0, Q1S##Q1, BUF, FIRST)
#define CUTLASS_FP8_LOAD_K(PRED) \
    PRED "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) RBUF:d8.2x32x32nn flat[%0+(0,0)]\n" \
    PRED "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) VS0:d8.2x32x32nn  flat[%0+(64,0)]\n" \
    "fence_sw\n"
#define CUTLASS_FP8_QK_GEMM(EARLY_ROWMAX) \
    CUTLASS_FP8_QK_STRIPES(0, 0, 1, RBUF, CUTLASS_FP8_QK_NULL) \
    "fence_sw\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) RBUF:d8.2x32x32nn flat[%0+(0,32)]\n" \
    "fence_sw\n" \
    CUTLASS_FP8_QK_STRIPES(0, 2, 3, VS0, CUTLASS_FP8_QK_ACC) \
    "fence_sw\n" CUTLASS_FP8_ADVANCE_Y(PLK_Y) "fence_sw\n" \
    CUTLASS_FP8_QK_STRIPES(1, 0, 1, RBUF, CUTLASS_FP8_QK_NULL) \
    "fence_sw\n" \
    "lsc_load_block2d.ugm.ca.ca.uc (M1, 1) RBUF:d8.2x32x32nn flat[%0+(64,-32)]\n" \
    "fence_sw\n" \
    EARLY_ROWMAX \
    CUTLASS_FP8_QK_STRIPES(1, 2, 3, RBUF, CUTLASS_FP8_QK_ACC)

// Clamp each query's causal limit to the last real key, then mask both 16-query banks.
#define CUTLASS_FP8_MASK_KEY(M, K) \
    "cmp.lt (M1_NM, 16) TPM VT0_D(0,0)<1;1,0> " #K ":d\n" \
    "(TPM) mov (M1_NM, 16) S" #M "_F(" #K ",0)<1> 0xFF800000:f\n"
#define CUTLASS_FP8_MASK_HALF(M) \
    "min (M1_NM, 16) VT0_D(0,0)<1> VT0_D(0,0)<1;1,0> HOT_D(0,5)<0;1,0>\n" \
    "add (M1_NM, 16) VT0_D(0,0)<1> VT0_D(0,0)<1;1,0> (-)HOT_D(0,3)<0;1,0>\n" \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M,  0,  1,  2,  3,  4,  5,  6,  7) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M,  8,  9, 10, 11, 12, 13, 14, 15) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 16, 17, 18, 19, 20, 21, 22, 23) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 24, 25, 26, 27, 28, 29, 30, 31) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 32, 33, 34, 35, 36, 37, 38, 39) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 40, 41, 42, 43, 44, 45, 46, 47) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 48, 49, 50, 51, 52, 53, 54, 55) \
    CUTLASS_FP8_APPLY8(CUTLASS_FP8_MASK_KEY, M, 56, 57, 58, 59, 60, 61, 62, 63)
#define CUTLASS_FP8_MASK_TAIL() \
    "fence_sw\n" \
    "mov (M1_NM, 8) VTA_D(0,0)<1> 0x76543210:uv\n" \
    "add (M1_NM, 8) VTA_D(0,8)<1> VTA_D(0,0)<1;1,0> 8:d\n" \
    "add (M1_NM, 16) VT0_D(0,0)<1> VTA_D(0,0)<1;1,0> HOT_D(0,4)<0;1,0>\n" \
    CUTLASS_FP8_MASK_HALF(0) \
    "add (M1_NM, 16) VT0_D(0,0)<1> VTA_D(0,0)<1;1,0> 16:d\n" \
    "add (M1_NM, 16) VT0_D(0,0)<1> VT0_D(0,0)<1;1,0> HOT_D(0,4)<0;1,0>\n" \
    CUTLASS_FP8_MASK_HALF(1) "fence_sw\n"

// PV: each column consumes two banks of V and the transposed probabilities in P.
// The unmasked loop overlaps its next K load with PV; the last tile has no lookahead.
#define CUTLASS_FP8_PV_COLUMN(M, LO, HI, V0, V1) \
    "dpas.hf8.hf8.8.8 (M1, 16) O" #M "_" #LO ".0 O" #M "_" #LO ".0 " #V0 ".0 P" #M "_S0(0,0)\n" \
    "dpas.hf8.hf8.8.8 (M1, 16) O" #M "_" #LO ".0 O" #M "_" #LO ".0 " #V1 ".0 P" #M "_S2(0,0)\n" \
    "dpas.hf8.hf8.8.8 (M1, 16) O" #M "_" #HI ".0 O" #M "_" #HI ".0 " #V0 ".0 P" #M "_S1(0,0)\n" \
    "dpas.hf8.hf8.8.8 (M1, 16) O" #M "_" #HI ".0 O" #M "_" #HI ".0 " #V1 ".0 P" #M "_S3(0,0)\n"
#define CUTLASS_FP8_PV_LOW(M, BETWEEN) \
    CUTLASS_FP8_PV_COLUMN(M, 0, 8, VS0_V0, RBUF_V0) CUTLASS_FP8_PV_COLUMN(M, 1,  9, VS0_V1, RBUF_V1) \
    BETWEEN \
    CUTLASS_FP8_PV_COLUMN(M, 2, 10, VS0_V2, RBUF_V2) CUTLASS_FP8_PV_COLUMN(M, 3, 11, VS0_V3, RBUF_V3)
#define CUTLASS_FP8_PV_HIGH(M) \
    CUTLASS_FP8_PV_COLUMN(M, 4, 12, VS1_V0, VS2_V0) CUTLASS_FP8_PV_COLUMN(M, 5, 13, VS1_V1, VS2_V1) \
    CUTLASS_FP8_PV_COLUMN(M, 6, 14, VS1_V2, VS2_V2) CUTLASS_FP8_PV_COLUMN(M, 7, 15, VS1_V3, VS2_V3)
#define CUTLASS_FP8_PV_GEMM(LOAD_P, ADVANCE_V, LOAD_K) \
    CUTLASS_FP8_PV_LOW(0, LOAD_P) ADVANCE_V CUTLASS_FP8_PV_LOW(1, "") LOAD_K \
    CUTLASS_FP8_PV_HIGH(0) CUTLASS_FP8_PV_HIGH(1) "fence_sw\n" \
    "add (M1_NM, 16) R_DP0(0,0)<1> R_DP0(0,0)<1;1,0> R_DP0B(0,0)<1;1,0>\n" \
    "add (M1_NM, 16) R_DP1(0,0)<1> R_DP1(0,0)<1;1,0> R_DP1B(0,0)<1;1,0>\n" \
    "add (M1_NM, 16) R_DEN0(0,0)<1> R_DEN0(0,0)<1;1,0> R_DP0(0,0)<1;1,0>\n" \
    "add (M1_NM, 16) R_DEN1(0,0)<1> R_DEN1(0,0)<1;1,0> R_DP1(0,0)<1;1,0>\n"
#define CUTLASS_FP8_PV_LOAD_P0 "lsc_load.slm (M1_NM, 16) P1_C0:d32x8 flat[V_LA+1024]:a32\n"
#define CUTLASS_FP8_PV_LOAD_P1 "lsc_load.slm (M1_NM, 16) P1_C1:d32x8 flat[V_LA+1536]:a32\n"
#define CUTLASS_FP8_BEFORE_PREFETCH_FAST ""
#define CUTLASS_FP8_BEFORE_PREFETCH_NATIVE "fence_sw\n"

// HOT_D[0,2] count full and masked tiles, [3] is the logical tail key, [10,11]
// are the iteration and last full tile. Early rowmax fills the last QK load latency.
#define CUTLASS_FP8_HOT_LOOP(KV, EXP, DESC, LBL) \
    "cmp.le (M1_NM, 1) P_LP HOT_D(0,0)<0;1,0> 0:d\n" \
    "(P_LP) jmp (M1_NM, 1) L_AFTER_LOOP1" LBL "\n" \
    "mov (M1_NM, 1) HOT_D(0,10)<1> 0:d\n" \
    "add (M1_NM, 1) HOT_D(0,11)<1> HOT_D(0,0)<0;1,0> -1:d\n" \
    CUTLASS_FP8_LOAD_K("") CUTLASS_FP8_QK_GEMM(CUTLASS_FP8_ROWMAX_FIRST() "fence_sw\n") \
    "L_LOOP1_TOP" LBL ":\n" \
    CUTLASS_FP8_PREFIX(EXP) \
    "cmp.lt (M1_NM, 1) P_NEXT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
    "cmp.ge (M1_NM, 1) P_EXIT HOT_D(0,10)<0;1,0> HOT_D(0,11)<0;1,0>\n" \
    CUTLASS_FP8_SOFTMAX_HOT(EXP, LBL) CUTLASS_FP8_BEFORE_PREFETCH_##EXP \
    CUTLASS_FP8_PREFETCH_NEXT_##KV(DESC, LBL) \
    "fence_sw\n" CUTLASS_FP8_PV_LOAD_P0 "fence_sw\n" \
    CUTLASS_FP8_PV_GEMM("fence_sw\n" CUTLASS_FP8_PV_LOAD_P1 "fence_sw\n", \
                "fence_sw\n" CUTLASS_FP8_ADVANCE_Y(PLV_Y) "fence_sw\n", \
                "fence_sw\n" CUTLASS_FP8_NEXT_K_##KV(LBL) CUTLASS_FP8_LOAD_K("(P_NEXT) ")) \
    "(P_EXIT) jmp (M1_NM, 1) L_AFTER_LOOP1" LBL "\n" \
    CUTLASS_FP8_QK_GEMM(CUTLASS_FP8_ROWMAX_FIRST() "fence_sw\n") \
    "add (M1_NM, 1) HOT_D(0,10)<1> HOT_D(0,10)<0;1,0> 1:d\n" \
    "jmp (M1_NM, 1) L_LOOP1_TOP" LBL "\n" \
    CUTLASS_FP8_OUT_RS_BOTH("", LBL, EXP, CUTLASS_FP8_INIT_FULL)
#define CUTLASS_FP8_TAIL_LOOP(KV, EXP, LBL) \
    "L_AFTER_LOOP1" LBL ":\n" \
    "cmp.le (M1_NM, 1) P_LP HOT_D(0,2)<0;1,0> 0:d\n" \
    "(P_LP) jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
    "mov (M1_NM, 1) HOT_D(0,10)<1> 0:d\n" \
    "L_TAIL_TOP" LBL ":\n" \
    CUTLASS_FP8_PREFIX(EXP) \
    CUTLASS_FP8_TAIL_K_##KV(LBL) CUTLASS_FP8_LOAD_K("") CUTLASS_FP8_QK_GEMM("") \
    CUTLASS_FP8_MASK_TAIL() CUTLASS_FP8_SOFTMAX_TAIL(EXP, LBL) \
    "fence_sw\n" CUTLASS_FP8_PV_LOAD_P0 CUTLASS_FP8_PV_LOAD_P1 "fence_sw\n" \
    CUTLASS_FP8_PV_GEMM("", "", "") CUTLASS_FP8_ADVANCE_Y(PLV_Y) \
    "add (M1_NM, 1) HOT_D(0,3)<1> HOT_D(0,3)<0;1,0> 64:d\n" \
    "add (M1_NM, 1) HOT_D(0,10)<1> HOT_D(0,10)<0;1,0> 1:d\n" \
    "cmp.lt (M1_NM, 1) P_LP HOT_D(0,10)<0;1,0> HOT_D(0,2)<0;1,0>\n" \
    "(P_LP) jmp (M1_NM, 1) L_TAIL_TOP" LBL "\n" \
    "jmp (M1_NM, 1) L_EPILOG" LBL "\n" \
    CUTLASS_FP8_OUT_RS_BOTH("T", LBL, EXP, CUTLASS_FP8_INIT_TAIL_##EXP)

#define CUTLASS_FMHA_XE35_FP8_MONO_VISA(KV, EXP, DESC, LBL) \
    "{\n" CUTLASS_FP8_DECLARE(KV, EXP) CUTLASS_FP8_PROLOGUE() \
    CUTLASS_FP8_PREFETCH_PRIME_##KV(DESC, LBL, 0) CUTLASS_FP8_PREFETCH_PRIME_##KV(DESC, LBL, 1) \
    CUTLASS_FP8_PREFETCH_PRIME_##KV(DESC, LBL, 2) CUTLASS_FP8_PREFETCH_PRIME_##KV(DESC, LBL, 3) \
    CUTLASS_FP8_HOT_LOOP(KV, EXP, DESC, LBL) \
    CUTLASS_FP8_TAIL_LOOP(KV, EXP, LBL) \
    "L_EPILOG" LBL ":\n" CUTLASS_FP8_EPILOGUE() "}\n"

template <int NumSGs, bool PagedKV, bool FastExp>
struct Xe35Fp8MonoKernel {
  static_assert(NumSGs == 16 || NumSGs == 32, "Xe35Fp8MonoKernel supports NumSGs == 16 or 32");
  Xe35Fp8MonoParams p;
  sycl::local_accessor<uint8_t, 1> slm;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        MHA_MAX_REGISTERS(512)};
  }

  void operator()(sycl::nd_item<3> item) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    auto const w = detail::xe35_mono_compute_work<NumSGs, 64>(item, p);
    if (!w.valid) {
      return;
    }

    uint8_t const* Qh = p.q + int64_t(w.b) * p.stride_q_batch + int64_t(w.hq)  * p.stride_q_head;
    uint8_t const* Kh = p.k + int64_t(w.b) * p.stride_k_batch + int64_t(w.hkv) * p.stride_k_head;
    uint8_t const* Vh = p.v + int64_t(w.b) * p.stride_v_batch + int64_t(w.hkv) * p.stride_v_head;
    uint16_t*      Oh = p.o + int64_t(w.b) * p.stride_o_batch + int64_t(w.hq)  * p.stride_o_head;

    float sc = p.softmax_scale_log2;
    if (p.descale_q != nullptr) sc *= *p.descale_q;
    if (p.descale_k != nullptr) sc *= *p.descale_k;
    float const sv = (p.descale_v != nullptr) ? *p.descale_v : 1.0f;

    uint32_t const slm_base =
        uint32_t(reinterpret_cast<uintptr_t>(slm.get_multi_ptr<sycl::access::decorated::no>().get()))
        + uint32_t(w.sg_id * 2048);
    uint32_t const sa0 = slm_base + ((w.lane >> 1) << 2) + ((w.lane & 1) << 5);
    u32x2 const sa_pair = {sa0, sa0 + 64u};
    uint32_t const la = slm_base + ((w.lane >> 3) << 5) + ((w.lane & 7) << 6);

    constexpr int pfH = 64 / (NumSGs / 2);
    int const pf_col = (w.sg_id & 1) * 64;
    int const pf_row = (w.sg_id >> 1) * pfH;

    int init_kv_y = 0;
    uint32_t pt_in = 0u;
    if constexpr (PagedKV) {
      auto const pk = detail::xe35_mono_pack_paged_kv<6>(p, w, pf_row);
      init_kv_y = pk.init_kv_y;
      pt_in = pk.pt_in;
    }

    cute::intel::Block2D pl_k, pl_v, pl_pfk, pl_pfv, pl_q;
    pl_k.init(Kh, 128, p.kv_rows_surface, p.pitch_k, 32, 32, 2);
    pl_k.set_xy(0, init_kv_y);
    pl_v.init(Vh, 128, p.kv_rows_surface, p.pitch_v, 16, 32, 4);
    pl_v.set_xy(0, init_kv_y);
    pl_pfk.init(Kh, 128, p.kv_rows_surface, p.pitch_k, 64, pfH, 1);
    pl_pfk.set_xy(pf_col, init_kv_y + pf_row);
    pl_pfv.init(Vh, 128, p.kv_rows_surface, p.pitch_v, 64, pfH, 1);
    pl_pfv.set_xy(pf_col, init_kv_y + pf_row);
    pl_q.init(Qh, 128, p.seq_len_qo, p.pitch_q, 16, 16, 1);
    pl_q.set_xy(0, w.q0);

    uint32_t const hot_in = detail::xe35_mono_pack_hot<true>(w, p, Oh, sc, sv);

    // Both SG counts use the same operand ABI; only paged KV binds %8 (the page table).
#define CUTLASS_FP8_PT_ARG_CONTIG
#define CUTLASS_FP8_PT_ARG_PAGED , "rw"(pt_in)
#define CUTLASS_FP8_ASM(KV, EXP, DESC, LBL) \
    asm volatile(CUTLASS_FMHA_XE35_FP8_MONO_VISA(KV, EXP, DESC, LBL) \
        :: "rw.u"(pl_k.payload), "rw.u"(pl_v.payload), "rw.u"(pl_pfk.payload), "rw.u"(pl_pfv.payload), \
           "rw.u"(pl_q.payload), "rw"(sa_pair), "rw"(la), "rw"(hot_in) CUTLASS_FP8_PT_ARG_##KV)
#define CUTLASS_FP8_SG_PAIR(COND, KV, EXP, TAG) \
    if constexpr (NumSGs == 16 && COND) { CUTLASS_FP8_ASM(KV, EXP, "d8.64x8nn", "_m16_" TAG); } \
    else if constexpr (NumSGs == 32 && COND) { CUTLASS_FP8_ASM(KV, EXP, "d8.64x4nn", "_m32_" TAG); }
    CUTLASS_FP8_SG_PAIR(!PagedKV &&  FastExp, CONTIG, FAST,   "c_f")
    else CUTLASS_FP8_SG_PAIR(PagedKV &&  FastExp, PAGED, FAST,   "p_f")
    else CUTLASS_FP8_SG_PAIR(!PagedKV && !FastExp, CONTIG, NATIVE, "c_e")
    else CUTLASS_FP8_SG_PAIR(PagedKV && !FastExp, PAGED, NATIVE, "p_e")
#undef CUTLASS_FP8_SG_PAIR
#undef CUTLASS_FP8_ASM
#undef CUTLASS_FP8_PT_ARG_PAGED
#undef CUTLASS_FP8_PT_ARG_CONTIG
#else
    (void)item;
#endif
  }
};

#undef CUTLASS_FMHA_XE35_FP8_MONO_VISA
#undef CUTLASS_FP8_TAIL_LOOP
#undef CUTLASS_FP8_HOT_LOOP
#undef CUTLASS_FP8_BEFORE_PREFETCH_NATIVE
#undef CUTLASS_FP8_BEFORE_PREFETCH_FAST
#undef CUTLASS_FP8_PV_LOAD_P1
#undef CUTLASS_FP8_PV_LOAD_P0
#undef CUTLASS_FP8_PV_GEMM
#undef CUTLASS_FP8_PV_HIGH
#undef CUTLASS_FP8_PV_LOW
#undef CUTLASS_FP8_PV_COLUMN
#undef CUTLASS_FP8_MASK_TAIL
#undef CUTLASS_FP8_MASK_HALF
#undef CUTLASS_FP8_MASK_KEY
#undef CUTLASS_FP8_QK_GEMM
#undef CUTLASS_FP8_LOAD_K
#undef CUTLASS_FP8_QK_STRIPES
#undef CUTLASS_FP8_QK_HALF
#undef CUTLASS_FP8_QK_PAIR
#undef CUTLASS_FP8_QK_ACC
#undef CUTLASS_FP8_QK_NULL
#undef CUTLASS_FP8_TAIL_K_PAGED
#undef CUTLASS_FP8_TAIL_K_CONTIG
#undef CUTLASS_FP8_NEXT_K_PAGED
#undef CUTLASS_FP8_NEXT_K_CONTIG
#undef CUTLASS_FP8_PREFETCH_NEXT_PAGED
#undef CUTLASS_FP8_PREFETCH_NEXT_CONTIG
#undef CUTLASS_FP8_PREFETCH_PRIME_PAGED
#undef CUTLASS_FP8_PREFETCH_PRIME_CONTIG
#undef CUTLASS_FP8_PREFETCH_CONTIG
#undef CUTLASS_FP8_PREFETCH_KV
#undef CUTLASS_FP8_ADVANCE_Y
#undef CUTLASS_FP8_SET_PREFETCH_ROW
#undef CUTLASS_FP8_SET_KV_ROW
#undef CUTLASS_FP8_WITHIN_PAGE
#undef CUTLASS_FP8_PAGE_OFFSET
#undef CUTLASS_FP8_PAGE_BASE
#undef CUTLASS_FP8_PROLOGUE
#undef CUTLASS_FP8_CLEAR_OUTPUT
#undef CUTLASS_FP8_CLEAR_PAIR
#undef CUTLASS_FP8_APPLY8
#undef CUTLASS_FP8_EPILOGUE
#undef CUTLASS_FP8_OUT_NORM_HALF
#undef CUTLASS_FP8_OUT_TILE
#undef CUTLASS_FP8_OUT_PAIR_48
#undef CUTLASS_FP8_OUT_PAIR_32
#undef CUTLASS_FP8_OUT_PAIR_16
#undef CUTLASS_FP8_OUT_PAIR_0
#undef CUTLASS_FP8_OUT_PACK
#undef CUTLASS_FP8_OUT_RS_BOTH
#undef CUTLASS_FP8_OUT_RS_HALF
#undef CUTLASS_FP8_OUT_RS_ROW
#undef CUTLASS_FP8_OUT_RS_MUL
#undef CUTLASS_FP8_OUT_REG
#undef CUTLASS_FP8_OUT_ROWS_8
#undef CUTLASS_FP8_OUT_ROWS_0
#undef CUTLASS_FP8_SOFTMAX_TAIL
#undef CUTLASS_FP8_SOFTMAX_HOT
#undef CUTLASS_FP8_SM_SCHEDULE_NATIVE
#undef CUTLASS_FP8_SM_EMVEC_ROW
#undef CUTLASS_FP8_SM_DRAIN4
#undef CUTLASS_FP8_SM_DRAIN
#undef CUTLASS_FP8_SM_PIPE4
#undef CUTLASS_FP8_SM_PIPE
#undef CUTLASS_FP8_SM_TICK
#undef CUTLASS_FP8_SM_PRIME4
#undef CUTLASS_FP8_SM_PRIME
#undef CUTLASS_FP8_SM_NPACK
#undef CUTLASS_FP8_SM_HALF
#undef CUTLASS_FP8_SM_EXP_BOTH
#undef CUTLASS_FP8_SM_EXP_HI
#undef CUTLASS_FP8_SM_EXP_LO
#undef CUTLASS_FP8_SM_EXP
#undef CUTLASS_FP8_SM_NMAD
#undef CUTLASS_FP8_SM_NATIVE_BIAS
#undef CUTLASS_FP8_SM_SCHEDULE_FAST
#undef CUTLASS_FP8_SM_FAST8
#undef CUTLASS_FP8_SM_FAST4_SLOTS
#undef CUTLASS_FP8_SM_FAST4
#undef CUTLASS_FP8_SM_FAST_PACK
#undef CUTLASS_FP8_SM_FAST_MAD
#undef CUTLASS_FP8_SM_FAST_BIAS
#undef CUTLASS_FP8_SM_VLOAD
#undef CUTLASS_FP8_SM_LOAD_P0
#undef CUTLASS_FP8_SM_ROWSUM
#undef CUTLASS_FP8_SM_STORE_1H
#undef CUTLASS_FP8_SM_STORE_1L
#undef CUTLASS_FP8_SM_STORE_0H
#undef CUTLASS_FP8_SM_STORE_0L
#undef CUTLASS_FP8_SM_STORE
#undef CUTLASS_FP8_SM_MAD
#undef CUTLASS_FP8_SM_G7
#undef CUTLASS_FP8_SM_G6
#undef CUTLASS_FP8_SM_G5
#undef CUTLASS_FP8_SM_G4
#undef CUTLASS_FP8_SM_G3
#undef CUTLASS_FP8_SM_G2
#undef CUTLASS_FP8_SM_G1
#undef CUTLASS_FP8_SM_G0
#undef CUTLASS_FP8_SM_SLOTS
#undef CUTLASS_FP8_SM_QUAD
#undef CUTLASS_FP8_SM_BANK_1
#undef CUTLASS_FP8_SM_BANK_0
#undef CUTLASS_FP8_SM_LAZY
#undef CUTLASS_FP8_PREFIX
#undef CUTLASS_FP8_INIT_TAIL_FAST
#undef CUTLASS_FP8_INIT_TAIL_NATIVE
#undef CUTLASS_FP8_INIT_FULL
#undef CUTLASS_FP8_STEP_FAST
#undef CUTLASS_FP8_STEP_NATIVE
#undef CUTLASS_FP8_WINDOW_FAST
#undef CUTLASS_FP8_WINDOW_NATIVE
#undef CUTLASS_FP8_SM_ROWMAX_FULL
#undef CUTLASS_FP8_SM_ROWMAX_HOT
#undef CUTLASS_FP8_ROWMAX_FIRST
#undef CUTLASS_FP8_SM_REDUCE
#undef CUTLASS_FP8_SM_HIGH_REST
#undef CUTLASS_FP8_SM_LOW
#undef CUTLASS_FP8_SM_FOLD
#undef CUTLASS_FP8_SM_SEED
#undef CUTLASS_FP8_SM_MAX32
#undef CUTLASS_FP8_SM_SCORE
#undef CUTLASS_FP8_SM_FENCE
#undef CUTLASS_FP8_DECLARE
#undef CUTLASS_FP8_LAYOUT_OQS
#undef CUTLASS_FP8_LAYOUT_STATE
#undef CUTLASS_FP8_LAYOUT_MAX1_NATIVE
#undef CUTLASS_FP8_LAYOUT_MAX1_FAST
#undef CUTLASS_FP8_LAYOUT_MAX
#undef CUTLASS_FP8_LAYOUT_H_NATIVE
#undef CUTLASS_FP8_LAYOUT_H_FAST
#undef CUTLASS_FP8_LAYOUT_H4
#undef CUTLASS_FP8_LAYOUT_PT_PAGED
#undef CUTLASS_FP8_LAYOUT_PT_CONTIG
#undef CUTLASS_FP8_LAYOUT_STAGE
#undef CUTLASS_FP8_LAYOUT_KVBUF
#undef CUTLASS_FP8_LAYOUT_P
#undef CUTLASS_FP8_LAYOUT_Q
#undef CUTLASS_FP8_LAYOUT_A
#undef CUTLASS_FP8_LAYOUT_F128
#undef CUTLASS_FP8_LAYOUT_FOUR
#undef CUTLASS_FP8_LAYOUT_PRED
#undef CUTLASS_FP8_LAYOUT_BIG
#undef CUTLASS_FP8_LAYOUT_ALIAS
#undef CUTLASS_FP8_LAYOUT_REG

namespace detail {

struct Xe35MovSatInfo {
  bool ok = false;
  uint32_t dst_reg = 0, dst_sub = 0, src0_reg = 0;
};

inline Xe35MovSatInfo decode_xe35_mov_sat_ub4(uint64_t lo, uint64_t hi) {
  Xe35MovSatInfo m;
  if (xe35_opcode(lo) != kXe35OpMov || xe35_is_compacted(lo) ||
      xe35_exec_size(lo) != kXe35ExecSize16 || !xe35_has_grf_operands(lo, hi) || !xe35_is_saturating(lo) ||
      xe35_dst_type(lo) != kXe35TypeUb ||
      xe35_dst_hstride(lo) != kXe35HStride4) {
    return m;
  }
  m.ok = true;
  m.dst_reg  = xe35_dst_reg(lo, hi);
  m.dst_sub  = xe35_dst_subreg(lo);
  m.src0_reg = xe35_src0_reg(hi);
  return m;
}

inline void xe35_retarget_mad_dst_acc_at(uint8_t* p, size_t off, uint32_t acc_num) {
  uint64_t lo = 0, hi = 0;
  std::memcpy(&lo, p + off, 8);
  std::memcpy(&hi, p + off + 8, 8);
  xe35_retarget_dst_acc(lo, hi, acc_num);
  xe35_write_inst16(p, off, lo, hi);
}

inline void xe35_retarget_mov_src0_acc_at(uint8_t* p, size_t off, uint32_t acc_num) {
  uint64_t hi = 0;
  std::memcpy(&hi, p + off + 8, 8);
  xe35_retarget_src0_acc(hi, acc_num);
  xe35_write_hi(p, off, hi);
}

// FastExp=true pass: retargets 4x mad(32) -> acc0,2,4,6 + 8x mov.sat:ub<4> -> 4-way {Atomic}.
inline int xe35_patch_zebin_acc_atomic(std::vector<uint8_t>& bin, char const* kernel_name) {
  int patched_pairs = 0;
  xe35_for_each_kernel_text_section(bin, kernel_name, 192, [&](uint8_t* p, size_t nbytes) {
    auto const offs = xe35_collect_isa_offsets(p, nbytes);
    std::array<size_t, 32> groups{};
    size_t count = 0;
    for (size_t pos = 4; pos + 7 < offs.size(); ++pos) {
      uint64_t lo = 0, hi = 0;
      if (!xe35_read_inst16(p, nbytes, offs[pos - 4], lo, hi) ||
          xe35_opcode(lo) != kXe35OpMad || xe35_exec_size(lo) != kXe35ExecSize32) continue;
      if (count == groups.size()) return;
      uint32_t mad_dst[4] = {};
      for (size_t slot = 0; slot < 4; ++slot) {
        if (!xe35_read_inst16(p, nbytes, offs[pos - 4 + slot], lo, hi) || !xe35_is_emvec_mad(lo, hi)) return;
        mad_dst[slot] = xe35_dst_reg(lo, hi);
        for (size_t prev = 0; prev < slot; ++prev) {
          if (mad_dst[slot] <= mad_dst[prev] + 1 && mad_dst[prev] <= mad_dst[slot] + 1) return;
        }
      }
      uint32_t first_dst = 0;
      for (uint32_t part = 0; part < 8; ++part) {
        if (!xe35_read_inst16(p, nbytes, offs[pos + part], lo, hi)) return;
        auto const mov = decode_xe35_mov_sat_ub4(lo, hi);
        if (part == 0) first_dst = mov.dst_reg;
        if (!mov.ok || mov.dst_reg != first_dst + part / 4 || mov.dst_sub != (part & 3) ||
            mov.src0_reg != mad_dst[part / 2] + (part & 1)) return;
      }
      groups[count++] = pos;
      pos += 11;
    }
    if (count != groups.size()) return;
    for (size_t group = 0; group < groups.size(); ++group) {
      size_t const pos = groups[group];
      for (uint32_t slot = 0; slot < 4; ++slot) {
        xe35_retarget_mad_dst_acc_at(p, offs[pos - 4 + slot], 2 * slot);
      }
      for (uint32_t part = 0; part < 8; ++part) {
        xe35_retarget_mov_src0_acc_at(p, offs[pos + part], part);
        uint32_t const sw = part == 0 ? xe35_swsb_float(4) : xe35_swsb_none();
        xe35_set_swsb_at(p + offs[pos + part], sw, (part & 3) < 3);
      }
      if (group + 1 < groups.size() && groups[group + 1] == pos + 12) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
          auto* next = p + offs[pos + 8 + slot];
          if (xe35_is_swsb_regdist_only(xe35_get_swsb(next))) {
            xe35_set_swsb_at(next, xe35_swsb_int(7 - 2 * slot), false);
          }
        }
      }
      ++patched_pairs;
    }
  });
  return patched_pairs;
}

// FastExp=false pass: retargets 64-step EMVEC mad(32)->2x math.exp(16)->mov(32):hf to acc0..acc7
// and enables 2-way {Atomic} write-combine on mov(16):hf8 pairs (skipping dst==src per BSpec 73578).
inline int xe35_patch_zebin_math_emvec(std::vector<uint8_t>& bin, char const* kernel_name) {
  int total_pairs = 0;
  xe35_for_each_kernel_text_section(bin, kernel_name, 64, [&](uint8_t* p, size_t nbytes) {
    auto const offs = xe35_collect_isa_offsets(p, nbytes);
    std::array<Xe35EmvecStep, 64> steps{};
    if (!xe35_match_emvec(p, nbytes, offs, steps)) return;
    for (size_t index = 0; index < steps.size(); ++index) {
      auto const& step = steps[index];
      uint32_t const acc = 2 * (index & 3);
      uint64_t lo = 0, hi = 0;
      xe35_read_inst16(p, nbytes, offs[step.mad], lo, hi);
      xe35_retarget_dst_acc(lo, hi, acc);
      if (index >= 4 && xe35_is_swsb_regdist_only(xe35_swsb(lo))) {
        uint32_t const sw = index == 4 ? xe35_swsb_all(2) : index == 5 ? xe35_swsb_none()
            : index == 32 ? xe35_swsb_all(1) : (index & 1) ? xe35_swsb_all(4) : xe35_swsb_int(4);
        lo = xe35_with_swsb(lo, sw);
      }
      xe35_write_inst16(p, offs[step.mad], lo, hi);
      for (uint32_t half = 0; half < 2; ++half) {
        size_t const offset = offs[step.exp[half]];
        xe35_read_inst16(p, nbytes, offset, lo, hi);
        xe35_retarget_dst_acc(lo, hi, acc + half);
        xe35_retarget_src0_acc(hi, acc + half);
        xe35_write_inst16(p, offset, lo, hi);
      }
      xe35_read_inst16(p, nbytes, offs[step.convert], lo, hi);
      xe35_retarget_src0_acc(hi, acc);
      if (index >= 2 && index <= 62 && xe35_swsb(lo) == xe35_swsb_math(3)) {
        lo = xe35_with_swsb(lo, xe35_swsb_none());
      }
      xe35_write_inst16(p, offs[step.convert], lo, hi);

      // BSpec 73578: skip {Atomic} when dst and src share a GRF.
      uint64_t lo1 = 0, hi1 = 0;
      xe35_read_inst16(p, nbytes, offs[step.pack], lo, hi);
      xe35_read_inst16(p, nbytes, offs[step.pack + 1], lo1, hi1);
      uint32_t const dst = xe35_dst_reg(lo, hi);
      if (dst == xe35_src0_reg(hi) || dst == xe35_src0_reg(hi1)) continue;
      bool const prev_is_mad = xe35_opcode(p[offs[step.pack - 1]]) == kXe35OpMad;
      if (prev_is_mad && index >= 2 && index < 60 && xe35_is_swsb_int_dist(xe35_swsb(lo))) {
        lo = xe35_with_swsb(lo, xe35_swsb_none());
      } else if (!prev_is_mad && xe35_swsb(lo) == xe35_swsb_none()) {
        lo = xe35_with_swsb(lo, xe35_swsb_int(3));
      }
      if (xe35_is_swsb_int_dist(xe35_swsb(lo1))) lo1 = xe35_with_swsb(lo1, xe35_swsb_none());
      xe35_write_lo(p, offs[step.pack], xe35_with_atomic(lo, true));
      xe35_write_lo(p, offs[step.pack + 1], lo1);
      ++total_pairs;
    }
  });
  return total_pairs;
}

} // namespace detail

} // namespace MHA_NAMESPACE::device

#endif // INTEL_TARGET_XE35
