/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief The seven MoE grouped-GEMM data types of this example: element types, operand
           layouts and scale style. Pure type bags shared by the host side (inputs, scale
           packing, B prepack, verify) and the device side (54_xe35_moe_grouped_gemm_kernels.hpp).
*/
#pragma once

#include <cstdint>

#include "cutlass/numeric_types.h"
#include "cutlass/layout/matrix.h"

namespace cutlass::moe::example {

// How a data type's scales are applied.
//   kPlain    : no scales (bf16).
//   kBlock    : MX E8M0 block scales through the block-scaled DPAS (mxfp8, mxfp4, mxfp4 x mxfp8).
//   kTensor   : one E8M0 per A row and one per expert's B, through the block-scaled DPAS (fp8 tensor).
//   kBlockFp8 : float scales folded in software after a plain DPAS (fp8 block, int4 x int8).
enum class ScaleKind { kPlain, kBlock, kTensor, kBlockFp8 };

template <class ElementA_, class ElementB_, class ElementScale_, int GroupK, int GroupN, ScaleKind Kind>
struct MoeDtype {
  using ElementA = ElementA_;
  using ElementB = ElementB_;
  using ElementScale = ElementScale_;          // void for ScaleKind::kPlain
  using ElementD = cutlass::bfloat16_t;        // every data type writes bf16
  using LayoutA = cutlass::layout::RowMajor;   // [M, K]
  using LayoutB = cutlass::layout::RowMajor;   // operand convention of the collective
  using LayoutD = cutlass::layout::RowMajor;   // [M, N]
  static constexpr int group_k = GroupK;       // K extent of one scale (0: none / per tensor)
  static constexpr int group_n = GroupN;       // N extent of one B scale
  static constexpr ScaleKind scale_kind = Kind;
};

// One K group of scales covering every K (int4 x int8 scales are per token and per channel).
inline constexpr int kInt4Int8ScaleGroupK = 1 << 20;

using Bf16Dtype        = MoeDtype<cutlass::bfloat16_t, cutlass::bfloat16_t, void, 0, 0, ScaleKind::kPlain>;
using Fp8TensorDtype   = MoeDtype<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 0, 0, ScaleKind::kTensor>;
using Fp8BlockDtype    = MoeDtype<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, 128, 128, ScaleKind::kBlockFp8>;
using Mxfp8Dtype       = MoeDtype<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::kBlock>;
using Mxfp4Dtype       = MoeDtype<cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::kBlock>;
using Mxfp4Mxfp8Dtype  = MoeDtype<cutlass::float_e4m3_t, cutlass::float_e2m1_t, cutlass::float_ue8m0_t, 32, 1, ScaleKind::kBlock>;
using Int4Int8Dtype    = MoeDtype<int8_t, cutlass::int4b_t, float, kInt4Int8ScaleGroupK, 1, ScaleKind::kBlockFp8>;

} // namespace cutlass::moe::example
