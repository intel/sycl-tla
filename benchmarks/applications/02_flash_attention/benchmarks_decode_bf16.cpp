/***************************************************************************************************
 * Copyright (c) 2026 Intel Corporation. All rights reserved.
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


#include "benchmark_runner.hpp"
#include "fmha_configuration.hpp"

using namespace cutlass::flash_attention;

/* ---------------------------------------- HeadDim = 64 ------------------------------------------ */
using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_VarLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ true, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 8, /*WgTileK*/ 64, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 64, /*HeadDim*/ 64, /*GqaFusion*/ true
>::type;

// FixedLen variants to align with examples/06_bmg_flash_attention/06_xe_fmha_fwd.cpp (example never enables --varlen).
using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 8, /*WgTileK*/ 64, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 64, /*HeadDim*/ 64, /*GqaFusion*/ true
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_VarLen);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_FixedLen);

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_NonCausal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ false, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 8, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 128, /*HeadDim*/ 128, /*GqaFusion*/ true
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 8, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 128, /*HeadDim*/ 128, /*GqaFusion*/ true
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_NonCausal_FixedLen);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen);

// Tiles XeFmhaFwdDecodeBase<128>::select picks for bf16 BHLD inputs when it does not split KV:
// the Q tile covers the packed q rows (q heads per kv head x seq_len_qo), so K/V are read once per kv head.
using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 16, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 64, /*HeadDim*/ 128, /*GqaFusion*/ true
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ40K64V64_SgQ8K16_HDimQK128V128_Causal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 40, /*WgTileK*/ 64, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 128, /*HeadDim*/ 128, /*GqaFusion*/ true
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ40K64V64_SgQ8K16_HDimQK128V128_Causal_FixedLen);

// Small grids (batch x kv heads < 32) run the Q8 / Q16 tiles with GQA KV prefetch enabled.
using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_KVPrefetch = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 8, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 128, /*HeadDim*/ 128, /*GqaFusion*/ true, /*DisableGqaKVPrefetch*/ 0
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_KVPrefetch = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false,
  /*WgTileQ*/ 16, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 64, /*HeadDim*/ 128, /*GqaFusion*/ true, /*DisableGqaKVPrefetch*/ 0
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_KVPrefetch);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_KVPrefetch);

// Split-KV tiles select() picks when the kv heads alone do not fill the GPU (persistent scheduler).
using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_Persistent = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ true, /*UseScale*/ false,
  /*WgTileQ*/ 16, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 64, /*HeadDim*/ 128
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ24K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_Persistent = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ true, /*UseScale*/ false,
  /*WgTileQ*/ 24, /*WgTileK*/ 128, /*WgTileV*/ 64, /*SgTileQ*/ 8, /*SgTileK*/ 16,
  /*QKTileK*/ 128, /*HeadDim*/ 128
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_Persistent);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ24K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_Persistent);

/* ---------------------------------------- Custom Tiles ------------------------------------------ */
// Tile shape aligned with the decode example (non-persistent, KV_TILE_SIZE=_512, NUM_SG=_8):
//   ShapeQK  = Shape<_1, _512, _64>
//   ShapePV  = Shape<_1, _32, _512>
//   ShapeOut = Shape<_1, _128>
//   SubgroupLayoutQK = Layout<Shape<_1, _8, _1>>
// => WgTileQ=1, WgTileK=512, WgTileV=32, SgTileQ=1, SgTileK=64 (512/8), HeadDimQK=64, HeadDimV=128

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_NonCausal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ false, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false, /*WgTileQ*/ 1, /*WgTileK*/ 512, /*WgTileV*/ 32,
  /*SgTileQ*/ 1, /*SgTileK*/ 64, /*HeadDimQK*/ 64, /*HeadDimV*/ 128
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_VarLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ true, /*Persistent*/ false, /*UseScale*/ false, /*WgTileQ*/ 1, /*WgTileK*/ 512, /*WgTileV*/ 32,
  /*SgTileQ*/ 1, /*SgTileK*/ 64, /*HeadDimQK*/ 64, /*HeadDimV*/ 128
>::type;

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ true, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false, /*WgTileQ*/ 1, /*WgTileK*/ 512, /*WgTileV*/ 32,
  /*SgTileQ*/ 1, /*SgTileK*/ 64, /*HeadDimQK*/ 64, /*HeadDimV*/ 128
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_NonCausal_FixedLen);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_VarLen);
CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_FixedLen);

using BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ128K64V32_SgQ8K64_HDimQK32V64_NonCausal_FixedLen = FMHAConfigGenWithTileShape</*Mode*/FMHAMode::Decode,
  /*ElementQ*/ cutlass::bfloat16_t, /*ElementK*/ cutlass::bfloat16_t, /*ElementV*/ cutlass::bfloat16_t, /*ElementO*/ cutlass::bfloat16_t,
  /*LayoutQ*/ cutlass::layout::RowMajor, /*LayoutK*/ cutlass::layout::ColumnMajor, /*LayoutV*/ cutlass::layout::RowMajor, /*LayoutO*/ cutlass::layout::RowMajor,
  /*ElementScale*/ float, /*Causal*/ false, /*VarLen*/ false, /*Persistent*/ false, /*UseScale*/ false, /*WgTileQ*/ 128, /*WgTileK*/ 64, /*WgTileV*/ 32,
  /*SgTileQ*/ 8, /*SgTileK*/ 64, /*HeadDimQK*/ 32, /*HeadDimV*/ 64
>::type;

CUTLASS_CREATE_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ128K64V32_SgQ8K64_HDimQK32V64_NonCausal_FixedLen);

void register_flash_attention_decode_benchmarks_bf16() {
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_VarLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_h64_Causal_FixedLen);

  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_NonCausal_FixedLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ40K64V64_SgQ8K16_HDimQK128V128_Causal_FixedLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ8K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_KVPrefetch);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_KVPrefetch);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ16K128V64_SgQ8K16_HDimQK64V128_Causal_FixedLen_Persistent);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ24K128V64_SgQ8K16_HDimQK128V128_Causal_FixedLen_Persistent);

  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_NonCausal_FixedLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_VarLen);
  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ1K512V32_SgQ1K64_HDimQK64V128_Causal_FixedLen);

  CUTLASS_FMHA_BENCHMARK(BmgFMHADecode_BF16_BF16_BF16_BF16_RCR_WgQ128K64V32_SgQ8K64_HDimQK32V64_NonCausal_FixedLen);
}
