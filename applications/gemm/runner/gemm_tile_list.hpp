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
    \brief Which tiles the solver-driven entry point can choose from, per gemm type, and the
    list of gemm types itself.

    One X-macro per gemm type, each expanding to X(WG_M, WG_N, WG_K, SG_M, SG_N, GroupSize,
    IsDefault) once per tile. SG_K always equals WG_K for these configurations, so it is not a
    separate column; GroupSize is the MX scale group size and 0 for the types that have no
    scale factors, which then carry no "_GS<n>" name suffix. IsDefault is 1 for exactly one
    tile per type -- the one gemm_solver.hpp's "type default" resolution step falls back to --
    and 0 for the rest; it replaces a `per-type default` comment that used to convey
    this and drove nothing, so a type could go without a marked default, or with a stale one,
    with no build or run-time signal either way.

    Per type, these are the tiles the built-in tile pick (the learned model of gemm_tile_nn.hpp
    and the cost model of gemm_tile_solver.hpp) chooses among -- and with it the full set a shape can ever resolve to -- plus that type's
    default tile. The twelve searched types (bf16, fp16, fp32, tf32, fp8 e4m3, fp8 e5m2, mx fp8 e4m3, mx fp8 e5m2, mx fp4
    e2m1 and the scalar-scale-A mx fp8 e4m3, mx fp8 e5m2 and mx fp4 e2m1) carry 4 to 22 searched tiles each,
    chosen for coverage of the problem shapes (152 tiles in all).

    The other 26 types are not searched and keep one stock tile each, which is also their default:
    the fp32 and bf16 output variants of the searched types (e.g. GemmBF16FP32, GemmE4M3BF16,
    GemmMxE2M1FP32, GemmMxE5M2ScalarScaleAFP32), the epilogue types (ReLU, SiLU, GELU, Bias and
    their combinations, StreamK) and the w8a8 types. They add no tile to a searched type; with
    the 152 they make up the 178 kernels the library builds. A script-free way to see what a binary carries is `--list_gemm_types` on
    the benchmark, which prints the same information for the benchmark's own registrations.

    What may be listed (checked when a list is built, not by the solver, which searches the
    compiled list as it is): the K step of a tile moves WG_K * element-bytes bytes per operand
    row and must be 64, 128, 256 or 512 bytes (WG_K 32..256 for bf16/fp16, 64..512 for fp8 and
    mx fp8, 16..128 for fp32/tf32, 128..1024 for mx fp4); the plain types bf16, fp16, fp32 and
    tf32 also allow 32 bytes (register-limited tiles such as 288x512x16), the mx types keep 64
    bytes as the minimum, with one exception: MX e5m2's 256x512x32 (32 bytes). The register rules apply to every type: accumulators SG_M * SG_N / 16
    <= 288 floats per lane, accumulators + A/B fragment registers <= 420, fragment registers
    < 224, and SG_M >= 2 for fp32/tf32. `--tile=` is the user's own choice and is not checked
    against these rules.

    One consequence: the benchmark registers
    GemmMxE4M3FP32_RRR at both GS32 and GS128 on the same geometry, and
    only the GS32 one is here, because the default tile pins GS32 and no listed tile names the
    other — the solver could never resolve to it. Instantiating the GS128 kernel through
    gemm_launch<GemmMxE4M3FP32_RRR<..., 128>> still works; the group size is a template
    parameter, not a property of this list.

    The four GemmBias* types are the exception to "the benchmark's registrations": the
    benchmark has no configuration for them, so their single tile is the one the
    corresponding activation-fused type uses and the solver always resolves to it.

    GEMM_TAG_LIST at the bottom of this file is the type list itself, and the single place
    the rest of the API enumerates types from. Each row is Y(tag, canonical_name, alias): the
    tag register_launchers_<tag>() and GEMM_LAUNCHERS_<TAG> are named after, the gemm type name
    the registry/solver/kernel/xe_gemm.cpp know it by, and the short config-file-friendly name
    gemm_type_aliases.hpp resolves to that name. Putting all three in one row is what keeps a
    type's tag and its alias from drifting apart the way they used to when they lived in two
    separately hand-maintained tables.

    Every tile here is one AOT kernel instantiation, so these lists are what the build cost
    of the API scales with: 178 kernels across the 38 types.
*/

#pragma once

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM — bf16
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmBF16_RRR" — 21 tiles.
#define GEMM_TILES_BF16(X)                                            \
  X(  8, 256,   32,  8,  32,   0, 0)       \
  X(256, 256,   32, 64,  64,   0, 0)       \
  X( 32, 128,  128,  8,  32,   0, 0)       \
  X(128, 384,   64, 32,  48,   0, 0)       \
  X(192, 128,   32, 24,  32,   0, 0)       \
  X(256, 256,   32, 64,  32,   0, 0)       \
  X(288, 512,   16, 72,  64,   0, 0)       \
  X(352, 256,   32, 88,  32,   0, 0)       \
  X(320, 256,   64, 40,  64,   0, 0)       \
  X(256, 512,   32, 64,  64,   0, 1)       \
  X( 16,  64,  256,  8,  16,   0, 0)       \
  X( 16,  32,  256,  8,  16,   0, 0)       \
  X(192, 256,   32, 24,  64,   0, 0)       \
  X(160, 128,   64, 40,  32,   0, 0)       \
  X( 96, 128,   64, 24,  32,   0, 0)       \
  X(128, 128,   64, 32,  32,   0, 0)       \
  X( 32,  64,  128,  8,  32,   0, 0)       \
  X(128, 256,   64, 32,  64,   0, 0)       \
  X(256, 128,   64, 32,  32,   0, 0)       \
  X(224, 128,   64, 56,  32,   0, 0)       \
  X(128, 192,   64, 32,  48,   0, 0)

// gemm type "GemmBF16FP32_RRR" — 1 tile.
#define GEMM_TILES_BF16_FP32(X)                                            \
  X(512, 256,   32, 64,  64,   0, 1)

// gemm type "GemmStreamKBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_STREAMK(X)                                         \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmReLUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_RELU(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmSiLUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_SILU(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmGELUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_GELU(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmBiasBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_BIAS(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmBiasReLUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_BIAS_RELU(X)                                       \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmBiasSiLUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_BIAS_SILU(X)                                       \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmBiasGELUBF16_RRR" — 1 tile.
#define GEMM_TILES_BF16_BIAS_GELU(X)                                       \
  X(256, 256,   32, 32,  64,   0, 1)

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM — fp16
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmFP16_RRR" — 16 tiles.
#define GEMM_TILES_FP16(X)                                            \
  X(256, 256,   32, 64,  64,   0, 0)       \
  X(  1,  64,  256,  1,  16,   0, 0)       \
  X( 32, 128,  128,  8,  32,   0, 0)       \
  X(320, 256,   32, 40,  64,   0, 0)       \
  X(  8, 256,   32,  8,  32,   0, 0)       \
  X(256, 512,   32, 64,  64,   0, 1)       \
  X( 16, 256,   32,  4,  32,   0, 0)       \
  X(  1, 128,  128,  1,  16,   0, 0)       \
  X(192, 256,   32, 24,  64,   0, 0)       \
  X(160, 128,   64, 40,  32,   0, 0)       \
  X( 96, 128,   64, 24,  32,   0, 0)       \
  X(224, 128,   64, 56,  32,   0, 0)       \
  X(128, 128,  128, 16,  32,   0, 0)       \
  X( 32,  64,  128,  8,  32,   0, 0)       \
  X(128, 256,   64, 32,  64,   0, 0)       \
  X(256, 128,   64, 32,  32,   0, 0)

// gemm type "GemmFP16FP32_RRR" — 1 tile.
#define GEMM_TILES_FP16_FP32(X)                                            \
  X(512, 256,   32, 64,  64,   0, 1)

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM — fp32 / tf32
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmFP32_RRR" — 13 tiles.
#define GEMM_TILES_FP32(X)                                            \
  X(256, 256,   16, 64,  64,   0, 0)       \
  X(320, 256,   16, 40,  64,   0, 0)       \
  X(  8, 128,   64,  8,  32,   0, 0)       \
  X(  4, 128,   64,  4,  16,   0, 0)       \
  X(192, 128,   16, 24,  32,   0, 0)       \
  X(256, 256,   32, 32,  64,   0, 0)       \
  X( 32, 128,   64,  8,  32,   0, 0)       \
  X(  8, 256,   16,  8,  32,   0, 0)       \
  X( 16, 128,   64,  8,  16,   0, 0)       \
  X(512, 256,   16, 64,  64,   0, 1)       \
  X(128, 128,   64, 16,  32,   0, 0)       \
  X(160, 128,   32, 40,  32,   0, 0)       \
  X(  8,  64,  128,  8,  16,   0, 0)

// gemm type "GemmTF32_RRR" — 13 tiles.
#define GEMM_TILES_TF32(X)                                            \
  X(256, 256,   16, 64,  64,   0, 1)       \
  X(256, 256,   32, 32,  64,   0, 0)       \
  X(  8, 128,   64,  8,  32,   0, 0)       \
  X( 16, 128,   64,  8,  16,   0, 0)       \
  X(  4, 128,   64,  4,  16,   0, 0)       \
  X(192, 128,   16, 24,  32,   0, 0)       \
  X( 32, 128,   64,  8,  32,   0, 0)       \
  X(  8, 256,   16,  8,  16,   0, 0)       \
  X(  8,  64,   64,  8,  16,   0, 0)       \
  X( 64, 256,   64, 32,  16,   0, 0)       \
  X(  2,  64,  128,  2,  16,   0, 0)       \
  X( 96, 128,   64, 24,  16,   0, 0)       \
  X(320, 256,   16, 40,  64,   0, 0)

// gemm type "GemmTF32FP32_RRR" — 1 tile.
#define GEMM_TILES_TF32_FP32(X)                                            \
  X(512, 256,   16, 64,  64,   0, 1)

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM — FP8 / FP4 (CRI-only)
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmE4M3_RRR" — 18 tiles.
#define GEMM_TILES_E4M3(X)                                            \
  X(448, 320,   64, 56,  80,   0, 0)       \
  X( 64, 512,   64, 16,  64,   0, 0)       \
  X( 64, 256,  128,  8,  64,   0, 0)       \
  X( 96, 512,   64, 24,  64,   0, 0)       \
  X( 32, 128,  128, 16,  32,   0, 0)       \
  X(128, 512,   64, 32,  64,   0, 0)       \
  X(256, 256,   64, 64,  64,   0, 1)       \
  X(256, 512,   64, 64,  64,   0, 0)       \
  X(448, 256,   64, 56,  64,   0, 0)       \
  X(128, 384,   64, 32,  96,   0, 0)       \
  X( 16,  64,  256, 16,  16,   0, 0)       \
  X(  2,  64,  256,  2,  16,   0, 0)       \
  X( 16, 128,  256, 16,  32,   0, 0)       \
  X( 16, 128,  256, 16,  16,   0, 0)       \
  X(352, 384,   64, 88,  48,   0, 0)       \
  X(160, 512,   64, 40,  64,   0, 0)       \
  X(256, 128,  128, 16,  64,   0, 0)       \
  X(320, 128,  128, 40,  32,   0, 0)

// gemm type "GemmE4M3FP32_RRR" — 1 tile.
#define GEMM_TILES_E4M3_FP32(X)                                            \
  X(512, 256,   64, 64,  64,   0, 1)

// gemm type "GemmE4M3BF16_RRR" — 1 tile.
#define GEMM_TILES_E4M3_BF16(X)                                            \
  X(512, 256,  128, 64,  64,   0, 1)

// gemm type "GemmE5M2_RRR" — 8 tiles.
#define GEMM_TILES_E5M2(X)                                         \
  X(448, 320,   64, 56,  80,   0, 0)       \
  X(128, 192,   64, 16,  96,   0, 0)       \
  X( 96, 128,   64, 24,  32,   0, 0)      \
  X(256, 256,   64, 64,  64,   0, 1)      \
  X( 32, 128,  128, 16,  32,   0, 0)      \
  X(  4,  32,  256,  1,  16,   0, 0)      \
  X(128, 256,  128, 32,  32,   0, 0)      \
  X(  4, 128,   64,  4,  32,   0, 0)

// gemm type "GemmE5M2FP32_RRR" — 1 tile.
#define GEMM_TILES_E5M2_FP32(X)                                            \
  X(512, 256,   64, 64,  64,   0, 1)

// gemm type "GemmE5M2BF16_RRR" — 1 tile.
#define GEMM_TILES_E5M2_BF16(X)                                            \
  X(512, 256,  128, 64,  64,   0, 1)

// gemm type "GemmE2M1FP32_RCR" — 1 tile.
#define GEMM_TILES_E2M1_FP32(X)                                            \
  X(512, 256,  128, 64,  64,   0, 1)

// gemm type "GemmE2M1BF16_RCR" — 1 tile.
#define GEMM_TILES_E2M1_BF16(X)                                            \
  X(512, 256,  256, 64,  64,   0, 1)

/////////////////////////////////////////////////////////////////////////////////////////////////
// W8A8 (CRI-only)
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmW8A8E4M3_RRR" — 1 tile.
#define GEMM_TILES_W8A8_E4M3(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

// gemm type "GemmW8A8E5M2_RRR" — 1 tile.
#define GEMM_TILES_W8A8_E5M2(X)                                            \
  X(256, 256,   32, 32,  64,   0, 1)

/////////////////////////////////////////////////////////////////////////////////////////////////
// MX block-scaled GEMM (CRI-only)
/////////////////////////////////////////////////////////////////////////////////////////////////

// gemm type "GemmMxE4M3_RRR" — 22 tiles.
#define GEMM_TILES_MX_E4M3(X)                                         \
  X(448, 320,   64, 56,  80,  32, 0)       \
  X(256, 256,   64, 64,  64,   32, 0)       \
  X( 64, 512,   64, 32,  64,   32, 0)       \
  X( 16, 128,  128,  8,  64,   32, 0)       \
  X(128, 512,   64, 32,  64,   32, 0)       \
  X( 16, 512,   64,  8,  64,   32, 0)       \
  X( 32, 128,  128, 16,  32,   32, 0)       \
  X( 64, 512,   64, 16,  64,   32, 0)       \
  X(256, 128,  128, 16,  64,   32, 0)       \
  X(512, 256,   64, 64,  64,   32, 1)       \
  X(384, 128,   64, 24,  64,   32, 0)       \
  X(128, 384,   64, 32,  96,   32, 0)       \
  X( 64, 256,  128,  8,  64,   32, 0)       \
  X(224, 384,   64, 56,  48,   32, 0)       \
  X(256, 512,   64, 64,  64,   32, 0)       \
  X(  8, 128,  128,  8,  16,   32, 0)       \
  X(256, 192,   64, 64,  48,   32, 0)       \
  X(  4,  64,  256,  4,  16,   32, 0)       \
  X(352, 384,   64, 88,  48,   32, 0)       \
  X(  8,  64,  256,  8,  16,   32, 0)       \
  X(160, 512,   64, 40,  64,   32, 0)       \
  X(320, 128,  128, 40,  32,  32, 0)

// gemm type "GemmMxE4M3FP32_RRR" — 1 tile.
#define GEMM_TILES_MX_E4M3_FP32(X)                                         \
  X(512, 256,   64, 64,  64,  32, 1)

// gemm type "GemmMxE4M3BF16_RRR" — 1 tile.
#define GEMM_TILES_MX_E4M3_BF16(X)                                         \
  X(512, 256,  128, 64,  64,  32, 1)

// gemm type "GemmMxE4M3ScalarScaleA_RRR" — 4 tiles.
#define GEMM_TILES_MX_E4M3_SSA(X)                                          \
  X(  8, 256,   64,  8,  32,  32, 1)      \
  X(  8, 256,   64,  4,  16,  32, 0)      \
  X(  8, 256,  256,  8,  32,  32, 0)      \
  X(  4,  32,  256,  1,  16,  32, 0)

// gemm type "GemmMxE5M2_RRR" — 8 tiles.
#define GEMM_TILES_MX_E5M2(X)                                      \
  X(160, 512,   64, 40,  64,  32, 0)       \
  X(448, 320,   64, 56,  80,  32, 0)       \
  X( 96, 128,   64, 24,  32,  32, 0)      \
  X(256, 256,   64, 64,  64,  32, 1)      \
  X( 32, 128,  128, 16,  32,  32, 0)      \
  X(128, 256,  128, 32,  32,  32, 0)      \
  X(128, 384,   64, 32,  96,  32, 0)      \
  X(256, 512,   32, 64,  64,  32, 0)

// gemm type "GemmMxE5M2FP32_RRR" — 1 tile.
#define GEMM_TILES_MX_E5M2_FP32(X)                                         \
  X(512, 256,   64, 64,  64,  32, 1)

// gemm type "GemmMxE5M2BF16_RRR" — 1 tile.
#define GEMM_TILES_MX_E5M2_BF16(X)                                         \
  X(512, 256,  128, 64,  64,  32, 1)

// gemm type "GemmMxE5M2ScalarScaleA_RRR" — 4 tiles.
#define GEMM_TILES_MX_E5M2_SSA(X)                                          \
  X(  8, 256,   64,  8,  32,  32, 1)      \
  X(  8, 256,   64,  4,  16,  32, 0)      \
  X(  8, 256,  256,  8,  32,  32, 0)      \
  X(  4,  32,  256,  1,  16,  32, 0)

// gemm type "GemmMxE5M2ScalarScaleAFP32_RRR" — 1 tile.
#define GEMM_TILES_MX_E5M2_SSA_FP32(X)                                     \
  X(512, 256,   64, 64,  64,  32, 1)

// gemm type "GemmMxE2M1_RCR" — 21 tiles.
#define GEMM_TILES_MX_E2M1(X)                                         \
  X(256, 256,  128, 64,  64,   32, 0)       \
  X(128, 192,  128, 32,  48,   32, 0)       \
  X( 96, 192,  256, 24,  48,   32, 0)       \
  X(448, 320,  128, 56,  80,   32, 0)       \
  X( 64, 256,  256, 16,  32,   32, 0)       \
  X(224, 192,  128, 56,  48,   32, 0)       \
  X(256, 384,  128, 32,  96,   32, 0)       \
  X(512, 256,  128, 64,  64,   32, 1)       \
  X( 16,  32, 1024,  8,  16,   32, 0)       \
  X( 64,  64,  512, 32,  16,   32, 0)       \
  X(  4,  32, 1024,  4,  16,   32, 0)       \
  X(160, 256,  128, 40,  64,   32, 0)       \
  X(  4, 128, 1024,  4,  16,   32, 0)       \
  X(  8, 256, 1024,  8,  16,   32, 0)       \
  X(128, 256,  256, 32,  32,   32, 0)       \
  X(128, 128,  256, 16,  64,   32, 0)       \
  X(192, 160,  128, 24,  80,   32, 0)       \
  X( 32, 128,  256,  8,  32,   32, 0)       \
  X( 16, 128, 1024,  8,  16,   32, 0)       \
  X(160, 192,  128, 40,  48,  32, 0)       \
  X(256, 256,  128, 32,  64,  32, 0)

// gemm type "GemmMxE2M1FP32_RCR" — 1 tile.
#define GEMM_TILES_MX_E2M1_FP32(X)                                         \
  X(512, 256,  128, 64,  64,  32, 1)

// gemm type "GemmMxE2M1BF16_RCR" — 1 tile.
#define GEMM_TILES_MX_E2M1_BF16(X)                                         \
  X(512, 256,  256, 64,  64,  32, 1)

// gemm type "GemmMxE2M1ScalarScaleA_RCR" — 4 tiles.
#define GEMM_TILES_MX_E2M1_SSA(X)                                  \
  X(  8, 256,  128,  8,  32,  32, 1)      \
  X(  4, 256,  256,  4,  16,  32, 0)      \
  X(  2,  64,  256,  1,  32,  32, 0)      \
  X(  4,  64,  512,  1,  16,  32, 0)

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Every gemm type the launch API knows, as Y(<tag>) in registration order — which is the
/// order gemm_types() reports and the order the per-type pieces of the API are generated in:
/// the register_launchers_<tag>() declarations in gemm_registry.hpp, the calls to them in
/// gemm_registry.hpp's ensure_registered(), and one CMake object library per tag. A tag maps
/// to its gemm type name, its
/// configuration alias and its tile list in exactly one place, kernel/xe_gemm.cpp.
///
/// Unconditional on purpose, unlike the tile lists' contents: the CRI-only types'
/// register_launchers_<tag>() exists in every build and registers nothing off CRI, so
/// gemm_types() reports what the binary actually has without the caller-facing API needing
/// its own arch guards.
#define GEMM_TAG_LIST(Y)                                                                  \
  Y(bf16,             "GemmBF16_RRR",                   "bf16_gemm")                      \
  Y(bf16_fp32,        "GemmBF16FP32_RRR",               "bf16fp32_gemm")                  \
  Y(bf16_streamk,     "GemmStreamKBF16_RRR",            "bf16fp32_gemm_streamk")          \
  Y(bf16_relu,        "GemmReLUBF16_RRR",               "bf16fp32_gemm_relu")             \
  Y(bf16_silu,        "GemmSiLUBF16_RRR",               "bf16fp32_gemm_silu")             \
  Y(bf16_gelu,        "GemmGELUBF16_RRR",               "bf16fp32_gemm_gelu")             \
  Y(bf16_bias,        "GemmBiasBF16_RRR",               "bf16fp32_gemm_bias")             \
  Y(bf16_bias_relu,   "GemmBiasReLUBF16_RRR",           "bf16fp32_gemm_bias_relu")        \
  Y(bf16_bias_silu,   "GemmBiasSiLUBF16_RRR",           "bf16fp32_gemm_bias_silu")        \
  Y(bf16_bias_gelu,   "GemmBiasGELUBF16_RRR",           "bf16fp32_gemm_bias_gelu")        \
  Y(fp16,             "GemmFP16_RRR",                   "fp16_gemm")                      \
  Y(fp16_fp32,        "GemmFP16FP32_RRR",               "fp16fp32_gemm")                  \
  Y(fp32,             "GemmFP32_RRR",                   "fp32_gemm")                      \
  Y(tf32,             "GemmTF32_RRR",                   "tf32_gemm")                      \
  Y(tf32_fp32,        "GemmTF32FP32_RRR",               "tf32fp32_gemm")                  \
  Y(e4m3,             "GemmE4M3_RRR",                   "fp8_e4m3_gemm")                  \
  Y(e4m3_fp32,        "GemmE4M3FP32_RRR",               "fp8_e4m3fp32_gemm")              \
  Y(e4m3_bf16,        "GemmE4M3BF16_RRR",               "fp8_e4m3bf16_gemm")              \
  Y(e5m2,             "GemmE5M2_RRR",                   "fp8_e5m2_gemm")                  \
  Y(e5m2_fp32,        "GemmE5M2FP32_RRR",               "fp8_e5m2fp32_gemm")              \
  Y(e5m2_bf16,        "GemmE5M2BF16_RRR",               "fp8_e5m2bf16_gemm")              \
  Y(e2m1_fp32,        "GemmE2M1FP32_RCR",               "fp4_e2m1fp32_gemm")              \
  Y(e2m1_bf16,        "GemmE2M1BF16_RCR",               "fp4_e2m1bf16_gemm")              \
  Y(w8a8_e4m3,        "GemmW8A8E4M3_RRR",               "w8a8_e4m3_gemm")                 \
  Y(w8a8_e5m2,        "GemmW8A8E5M2_RRR",               "w8a8_e5m2_gemm")                 \
  Y(mx_e4m3,          "GemmMxE4M3_RRR",                 "mxfp8_e4m3_gemm")                \
  Y(mx_e4m3_fp32,     "GemmMxE4M3FP32_RRR",             "mxfp8_e4m3fp32_gemm")            \
  Y(mx_e4m3_bf16,     "GemmMxE4M3BF16_RRR",             "mxfp8_e4m3bf16_gemm")            \
  Y(mx_e4m3_ssa,      "GemmMxE4M3ScalarScaleA_RRR",     "mxfp8_e4m3_scalar_a_gemm")       \
  Y(mx_e5m2,          "GemmMxE5M2_RRR",                 "mxfp8_e5m2_gemm")                \
  Y(mx_e5m2_fp32,     "GemmMxE5M2FP32_RRR",             "mxfp8_e5m2fp32_gemm")            \
  Y(mx_e5m2_bf16,     "GemmMxE5M2BF16_RRR",             "mxfp8_e5m2bf16_gemm")            \
  Y(mx_e5m2_ssa,      "GemmMxE5M2ScalarScaleA_RRR",     "mxfp8_e5m2_scalar_a_gemm")       \
  Y(mx_e5m2_ssa_fp32, "GemmMxE5M2ScalarScaleAFP32_RRR", "mxfp8_e5m2_scalar_a_fp32_gemm")  \
  Y(mx_e2m1,          "GemmMxE2M1_RCR",                 "mxfp4_gemm")                     \
  Y(mx_e2m1_fp32,     "GemmMxE2M1FP32_RCR",             "mxfp4fp32_gemm")                 \
  Y(mx_e2m1_bf16,     "GemmMxE2M1BF16_RCR",             "mxfp4bf16_gemm")                 \
  Y(mx_e2m1_ssa,      "GemmMxE2M1ScalarScaleA_RCR",     "mxfp4_scalar_a_gemm")
