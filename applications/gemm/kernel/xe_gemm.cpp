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
    \brief Every kernel the launch API can pick, for every gemm type it exposes.

    One entry per gemm type, each naming four things: the tag the API knows the type by
    internally, the type name the registry and the solver know it by, the configuration to
    instantiate its tiles with, and its tile list. Which tiles a type has is decided by that
    list in gemm_tile_list.hpp, so a tile is named in exactly one place; expanding the list
    through GEMM_SHARD_TILE instantiates one kernel per tile and registers it. Each
    entry gets its own namespace only because the registration macro looks the type name and
    the configuration alias up by a fixed name, so every type needs its own copy.

    How much of this file one compile swallows is a build choice, not a property of the file:
    each entry is behind GEMM_LAUNCHERS_<TAG>, and CMakeLists.txt compiles the file once
    per type by default because instantiating all 187 kernels in one translation unit takes
    ~38 GB in the compiler frontend. Defining all 34 macros in one compile is equally valid —
    CUTLASS_GEMM_SINGLE_OBJECT=ON does exactly that — on a machine with the memory for it.
    The other way: GEMM_TILE_SHARDS > 1 compiles one type's tiles across that many objects,
    object GEMM_TILE_SHARD instantiating the GEMM_TILE_SHARD-th contiguous slice of the list;
    object 0 also defines the type's register_launchers_<tag>(), which runs every shard's
    registrar in order, so tiles are registered in list order whatever the shard count.
*/

#include "gemm/kernel/xe_gemm_impl.hpp"

#ifndef GEMM_TILE_SHARDS
#define GEMM_TILE_SHARDS 1
#define GEMM_TILE_SHARD 0
#endif
static_assert(GEMM_TILE_SHARDS >= 1 && GEMM_TILE_SHARD >= 0 && GEMM_TILE_SHARD < GEMM_TILE_SHARDS);

namespace cutlass::apps::gemm::detail {

// Register tile Index (of Count) only in its shard; the discarded branch leaves its kernel
// uninstantiated.
template <int Index, int Count, template <int, int, int, int, int> class Config,
          int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GS, int IsDefault>
void register_tile_in_shard(char const *type) {
  if constexpr (Index * GEMM_TILE_SHARDS / Count == GEMM_TILE_SHARD) {
    using C = Config<WG_M, WG_N, WG_K, SG_M, SG_N>;
    register_launcher(type, config_name(type, WG_M, WG_N, WG_K, SG_M, SG_N, GS),
                      &launch_config<C>, &workspace_of_config<C>, static_cast<bool>(IsDefault));
  }
}

template <int Index, int Count, template <int, int, int, int, int, int> class Config,
          int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GS, int IsDefault>
void register_scaled_tile_in_shard(char const *type) {
  if constexpr (Index * GEMM_TILE_SHARDS / Count == GEMM_TILE_SHARD) {
    using C = Config<WG_M, WG_N, WG_K, SG_M, SG_N, GS>;
    register_launcher(type, config_name(type, WG_M, WG_N, WG_K, SG_M, SG_N, GS),
                      &launch_config<C>, &workspace_of_config<C>, static_cast<bool>(IsDefault));
  }
}

} // namespace cutlass::apps::gemm::detail

// A tile's index is its position in the type's list, counted from kTileBase.
#define GEMM_SHARD_TILE(WG_M, WG_N, WG_K, SG_M, SG_N, GS, IS_DEFAULT)                          \
  register_tile_in_shard<__COUNTER__ - kTileBase - 1, kTileCount, Alias, WG_M, WG_N, WG_K,      \
                         SG_M, SG_N, GS, IS_DEFAULT>(kType);
#define GEMM_SHARD_SCALED_TILE(WG_M, WG_N, WG_K, SG_M, SG_N, GS, IS_DEFAULT)                   \
  register_scaled_tile_in_shard<__COUNTER__ - kTileBase - 1, kTileCount, Alias, WG_M, WG_N,     \
                                WG_K, SG_M, SG_N, GS, IS_DEFAULT>(kType);
#define GEMM_COUNT_TILE(...) +1

#define GEMM_PASTE_(a, b) a##b
#define GEMM_PASTE(a, b) GEMM_PASTE_(a, b)
/// This object's registrar of type `tag`.
#define GEMM_SHARD_REGISTRAR(tag) GEMM_PASTE(register_launchers_##tag##_shard, GEMM_TILE_SHARD)

/// register_launchers_<tag>(), defined by shard 0 only, runs every shard's registrar.
#if GEMM_TILE_SHARD != 0
#define GEMM_DEFINE_ENTRY(tag)
#elif GEMM_TILE_SHARDS == 1
#define GEMM_DEFINE_ENTRY(tag)                                                                 \
  void register_launchers_##tag() { register_launchers_##tag##_shard0(); }
#elif GEMM_TILE_SHARDS == 2
#define GEMM_DEFINE_ENTRY(tag)                                                                 \
  void register_launchers_##tag##_shard1();                                                    \
  void register_launchers_##tag() {                                                            \
    register_launchers_##tag##_shard0();                                                       \
    register_launchers_##tag##_shard1();                                                       \
  }
#elif GEMM_TILE_SHARDS == 3
#define GEMM_DEFINE_ENTRY(tag)                                                                 \
  void register_launchers_##tag##_shard1();                                                    \
  void register_launchers_##tag##_shard2();                                                    \
  void register_launchers_##tag() {                                                            \
    register_launchers_##tag##_shard0();                                                       \
    register_launchers_##tag##_shard1();                                                       \
    register_launchers_##tag##_shard2();                                                       \
  }
#elif GEMM_TILE_SHARDS == 4
#define GEMM_DEFINE_ENTRY(tag)                                                                 \
  void register_launchers_##tag##_shard1();                                                    \
  void register_launchers_##tag##_shard2();                                                    \
  void register_launchers_##tag##_shard3();                                                    \
  void register_launchers_##tag() {                                                            \
    register_launchers_##tag##_shard0();                                                       \
    register_launchers_##tag##_shard1();                                                       \
    register_launchers_##tag##_shard2();                                                       \
    register_launchers_##tag##_shard3();                                                       \
  }
#else
#error "GEMM_TILE_SHARDS supports 1 to 4 shards"
#endif
#if GEMM_TILE_SHARD == 0
#define GEMM_DEFINE_EMPTY_ENTRY(tag) void register_launchers_##tag() {}
#else
#define GEMM_DEFINE_EMPTY_ENTRY(tag)
#endif

/// The FP8, FP4 and MX types are CRI-only. Their register_launchers_*() are defined either
/// way, because gemm_registry.hpp's ensure_registered() calls all 34 unconditionally; off CRI
/// they register nothing and the type simply does not appear in gemm_types().
#if (SYCL_INTEL_TARGET == 35)
#define GEMM_HAS_CRI_TYPES 1
#else
#define GEMM_HAS_CRI_TYPES 0
#endif

/// Defines one gemm type's registrar: instantiates CONFIG at every tile in TILES and adds
/// each to the registry under TYPE_NAME.
#define GEMM_DEFINE_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                            \
  namespace {                                                                              \
  namespace tag {                                                                          \
  constexpr char const *kType = TYPE_NAME;                                                 \
  template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>                              \
  using Alias = CONFIG<WG_M, WG_N, WG_K, SG_M, SG_N>;                                      \
  } /* namespace tag */                                                                    \
  } /* namespace */                                                                        \
  void GEMM_SHARD_REGISTRAR(tag)() {                                                       \
    using namespace tag;                                                                   \
    constexpr int kTileCount = 0 TILES(GEMM_COUNT_TILE);                                   \
    constexpr int kTileBase = __COUNTER__;                                                 \
    TILES(GEMM_SHARD_TILE)                                                                 \
  }                                                                                        \
  GEMM_DEFINE_ENTRY(tag)

/// Same, for a block-scaled type, whose configuration also takes the scale group size.
#define GEMM_DEFINE_SCALED_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                     \
  namespace {                                                                              \
  namespace tag {                                                                          \
  constexpr char const *kType = TYPE_NAME;                                                 \
  template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GS>                      \
  using Alias = CONFIG<WG_M, WG_N, WG_K, SG_M, SG_N, GS>;                                  \
  } /* namespace tag */                                                                    \
  } /* namespace */                                                                        \
  void GEMM_SHARD_REGISTRAR(tag)() {                                                       \
    using namespace tag;                                                                   \
    constexpr int kTileCount = 0 TILES(GEMM_COUNT_TILE);                                   \
    constexpr int kTileBase = __COUNTER__;                                                 \
    TILES(GEMM_SHARD_SCALED_TILE)                                                          \
  }                                                                                        \
  GEMM_DEFINE_ENTRY(tag)

// The CRI-only forms, in two spellings because a #if cannot be part of a macro expansion:
// off CRI the configurations do not compile, so the registrar is defined empty instead.
#if GEMM_HAS_CRI_TYPES
#define GEMM_DEFINE_CRI_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                        \
  GEMM_DEFINE_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)
#define GEMM_DEFINE_CRI_SCALED_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                 \
  GEMM_DEFINE_SCALED_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)
#else
#define GEMM_DEFINE_CRI_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                        \
  GEMM_DEFINE_EMPTY_ENTRY(tag)
#define GEMM_DEFINE_CRI_SCALED_LAUNCHERS(tag, TYPE_NAME, CONFIG, TILES)                 \
  GEMM_DEFINE_EMPTY_ENTRY(tag)
#endif

namespace cutlass::apps::gemm::detail {

// ---------------------------------------------------------------------------
// bf16 — plain, and the epilogue-fusion and StreamK variants of it
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_BF16)
GEMM_DEFINE_LAUNCHERS(bf16, "GemmBF16_RRR", GemmBF16_RRR, GEMM_TILES_BF16)
#endif

#if defined(GEMM_LAUNCHERS_BF16_FP32)
GEMM_DEFINE_LAUNCHERS(bf16_fp32, "GemmBF16FP32_RRR", GemmBF16FP32_RRR,
                         GEMM_TILES_BF16_FP32)
#endif

#if defined(GEMM_LAUNCHERS_BF16_STREAMK)
GEMM_DEFINE_LAUNCHERS(bf16_streamk, "GemmStreamKBF16_RRR", GemmStreamKBF16_RRR,
                         GEMM_TILES_BF16_STREAMK)
#endif

#if defined(GEMM_LAUNCHERS_BF16_RELU)
GEMM_DEFINE_LAUNCHERS(bf16_relu, "GemmReLUBF16_RRR", GemmReLUBF16_RRR,
                         GEMM_TILES_BF16_RELU)
#endif

#if defined(GEMM_LAUNCHERS_BF16_SILU)
GEMM_DEFINE_LAUNCHERS(bf16_silu, "GemmSiLUBF16_RRR", GemmSiLUBF16_RRR,
                         GEMM_TILES_BF16_SILU)
#endif

#if defined(GEMM_LAUNCHERS_BF16_GELU)
GEMM_DEFINE_LAUNCHERS(bf16_gelu, "GemmGELUBF16_RRR", GemmGELUBF16_RRR,
                         GEMM_TILES_BF16_GELU)
#endif

#if defined(GEMM_LAUNCHERS_BF16_BIAS)
GEMM_DEFINE_LAUNCHERS(bf16_bias, "GemmBiasBF16_RRR", GemmBiasBF16_RRR,
                         GEMM_TILES_BF16_BIAS)
#endif

#if defined(GEMM_LAUNCHERS_BF16_BIAS_RELU)
GEMM_DEFINE_LAUNCHERS(bf16_bias_relu, "GemmBiasReLUBF16_RRR",
                         GemmBiasReLUBF16_RRR, GEMM_TILES_BF16_BIAS_RELU)
#endif

#if defined(GEMM_LAUNCHERS_BF16_BIAS_SILU)
GEMM_DEFINE_LAUNCHERS(bf16_bias_silu, "GemmBiasSiLUBF16_RRR",
                         GemmBiasSiLUBF16_RRR, GEMM_TILES_BF16_BIAS_SILU)
#endif

#if defined(GEMM_LAUNCHERS_BF16_BIAS_GELU)
GEMM_DEFINE_LAUNCHERS(bf16_bias_gelu, "GemmBiasGELUBF16_RRR",
                         GemmBiasGELUBF16_RRR, GEMM_TILES_BF16_BIAS_GELU)
#endif

// ---------------------------------------------------------------------------
// fp16
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_FP16)
GEMM_DEFINE_LAUNCHERS(fp16, "GemmFP16_RRR", GemmFP16_RRR, GEMM_TILES_FP16)
#endif

#if defined(GEMM_LAUNCHERS_FP16_FP32)
GEMM_DEFINE_LAUNCHERS(fp16_fp32, "GemmFP16FP32_RRR", GemmFP16FP32_RRR,
                         GEMM_TILES_FP16_FP32)
#endif

// ---------------------------------------------------------------------------
// fp32 / tf32
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_FP32)
GEMM_DEFINE_LAUNCHERS(fp32, "GemmFP32_RRR", GemmFP32_RRR, GEMM_TILES_FP32)
#endif

#if defined(GEMM_LAUNCHERS_TF32)
GEMM_DEFINE_LAUNCHERS(tf32, "GemmTF32_RRR", GemmTF32_RRR, GEMM_TILES_TF32)
#endif

#if defined(GEMM_LAUNCHERS_TF32_FP32)
GEMM_DEFINE_LAUNCHERS(tf32_fp32, "GemmTF32FP32_RRR", GemmTF32FP32_RRR,
                         GEMM_TILES_TF32_FP32)
#endif

// ---------------------------------------------------------------------------
// FP8 / FP4, no scale factors (CRI-only)
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_E4M3)
GEMM_DEFINE_CRI_LAUNCHERS(e4m3, "GemmE4M3_RRR", GemmE4M3_RRR,
                             GEMM_TILES_E4M3)
#endif

#if defined(GEMM_LAUNCHERS_E4M3_FP32)
GEMM_DEFINE_CRI_LAUNCHERS(e4m3_fp32, "GemmE4M3FP32_RRR", GemmE4M3FP32_RRR,
                             GEMM_TILES_E4M3_FP32)
#endif

#if defined(GEMM_LAUNCHERS_E4M3_BF16)
GEMM_DEFINE_CRI_LAUNCHERS(e4m3_bf16, "GemmE4M3BF16_RRR", GemmE4M3BF16_RRR,
                             GEMM_TILES_E4M3_BF16)
#endif

#if defined(GEMM_LAUNCHERS_E5M2)
GEMM_DEFINE_CRI_LAUNCHERS(e5m2, "GemmE5M2_RRR", GemmE5M2_RRR,
                             GEMM_TILES_E5M2)
#endif

#if defined(GEMM_LAUNCHERS_E5M2_FP32)
GEMM_DEFINE_CRI_LAUNCHERS(e5m2_fp32, "GemmE5M2FP32_RRR", GemmE5M2FP32_RRR,
                             GEMM_TILES_E5M2_FP32)
#endif

#if defined(GEMM_LAUNCHERS_E5M2_BF16)
GEMM_DEFINE_CRI_LAUNCHERS(e5m2_bf16, "GemmE5M2BF16_RRR", GemmE5M2BF16_RRR,
                             GEMM_TILES_E5M2_BF16)
#endif

#if defined(GEMM_LAUNCHERS_E2M1_FP32)
GEMM_DEFINE_CRI_LAUNCHERS(e2m1_fp32, "GemmE2M1FP32_RCR", GemmE2M1FP32_RCR,
                             GEMM_TILES_E2M1_FP32)
#endif

#if defined(GEMM_LAUNCHERS_E2M1_BF16)
GEMM_DEFINE_CRI_LAUNCHERS(e2m1_bf16, "GemmE2M1BF16_RCR", GemmE2M1BF16_RCR,
                             GEMM_TILES_E2M1_BF16)
#endif

// ---------------------------------------------------------------------------
// W8A8: FP8 operands upcast to fp16 in the mainloop (CRI-only)
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_W8A8_E4M3)
GEMM_DEFINE_CRI_LAUNCHERS(w8a8_e4m3, "GemmW8A8E4M3_RRR", GemmW8A8E4M3_RRR,
                             GEMM_TILES_W8A8_E4M3)
#endif

#if defined(GEMM_LAUNCHERS_W8A8_E5M2)
GEMM_DEFINE_CRI_LAUNCHERS(w8a8_e5m2, "GemmW8A8E5M2_RRR", GemmW8A8E5M2_RRR,
                             GEMM_TILES_W8A8_E5M2)
#endif

// ---------------------------------------------------------------------------
// MX block-scaled: per-operand scale tensors (CRI-only)
// ---------------------------------------------------------------------------

#if defined(GEMM_LAUNCHERS_MX_E4M3)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e4m3, "GemmMxE4M3_RRR",
                                    GemmMxE4M3_RRR, GEMM_TILES_MX_E4M3)
#endif

#if defined(GEMM_LAUNCHERS_MX_E4M3_FP32)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e4m3_fp32, "GemmMxE4M3FP32_RRR",
                                    GemmMxE4M3FP32_RRR, GEMM_TILES_MX_E4M3_FP32)
#endif

#if defined(GEMM_LAUNCHERS_MX_E4M3_BF16)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e4m3_bf16, "GemmMxE4M3BF16_RRR",
                                    GemmMxE4M3BF16_RRR, GEMM_TILES_MX_E4M3_BF16)
#endif

#if defined(GEMM_LAUNCHERS_MX_E4M3_SSA)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e4m3_ssa,
                                    "GemmMxE4M3ScalarScaleA_RRR",
                                    GemmMxE4M3ScalarScaleA_RRR, GEMM_TILES_MX_E4M3_SSA)
#endif

#if defined(GEMM_LAUNCHERS_MX_E5M2)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e5m2, "GemmMxE5M2_RRR",
                                    GemmMxE5M2_RRR, GEMM_TILES_MX_E5M2)
#endif

#if defined(GEMM_LAUNCHERS_MX_E5M2_FP32)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e5m2_fp32, "GemmMxE5M2FP32_RRR",
                                    GemmMxE5M2FP32_RRR, GEMM_TILES_MX_E5M2_FP32)
#endif

#if defined(GEMM_LAUNCHERS_MX_E5M2_BF16)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e5m2_bf16, "GemmMxE5M2BF16_RRR",
                                    GemmMxE5M2BF16_RRR, GEMM_TILES_MX_E5M2_BF16)
#endif

#if defined(GEMM_LAUNCHERS_MX_E5M2_SSA)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e5m2_ssa,
                                    "GemmMxE5M2ScalarScaleA_RRR",
                                    GemmMxE5M2ScalarScaleA_RRR, GEMM_TILES_MX_E5M2_SSA)
#endif

#if defined(GEMM_LAUNCHERS_MX_E5M2_SSA_FP32)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e5m2_ssa_fp32,
                                    "GemmMxE5M2ScalarScaleAFP32_RRR",
                                    GemmMxE5M2ScalarScaleAFP32_RRR, GEMM_TILES_MX_E5M2_SSA_FP32)
#endif

#if defined(GEMM_LAUNCHERS_MX_E2M1)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e2m1, "GemmMxE2M1_RCR",
                                    GemmMxE2M1_RCR, GEMM_TILES_MX_E2M1)
#endif

#if defined(GEMM_LAUNCHERS_MX_E2M1_FP32)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e2m1_fp32, "GemmMxE2M1FP32_RCR",
                                    GemmMxE2M1FP32_RCR, GEMM_TILES_MX_E2M1_FP32)
#endif

#if defined(GEMM_LAUNCHERS_MX_E2M1_BF16)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e2m1_bf16, "GemmMxE2M1BF16_RCR",
                                    GemmMxE2M1BF16_RCR, GEMM_TILES_MX_E2M1_BF16)
#endif

#if defined(GEMM_LAUNCHERS_MX_E2M1_SSA)
GEMM_DEFINE_CRI_SCALED_LAUNCHERS(mx_e2m1_ssa,
                                    "GemmMxE2M1ScalarScaleA_RCR",
                                    GemmMxE2M1ScalarScaleA_RCR, GEMM_TILES_MX_E2M1_SSA)
#endif

} // namespace cutlass::apps::gemm::detail
