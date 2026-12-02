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
    \brief Single source of truth for the Xe MoE scale-surface geometry: the padding and
           grid constants shared by the device scale readers (xe_moe_mma.hpp) and the host
           scale packer. Dependency-free on purpose, so the two sides cannot drift apart; a
           mismatch is silent (the kernel reads into the next expert's stripe instead of
           faulting).
*/
#pragma once

#include "cutlass/cutlass.h"

namespace cutlass::gemm::collective {

// Per-expert scale buffers are padded to this alignment for the 2D block-scale load
// surface. Power of two: the kernels use a bitwise round-up.
inline constexpr int kXeMoeScaleAlign = 64;

// Element offset of (mn, k) in one MN-major scale slice whose MN extent is padded to
// padded_mn: MN is contiguous, one padded_mn-wide row per K block. Scale A is one
// [scale_k][padded M_e] slice per expert, back to back; scale B is one
// [scale_k][padded scale_n] slice per expert.
CUTLASS_HOST_DEVICE constexpr long long
xe_moe_scale_surface_offset(int mn, int k, int padded_mn) {
  return static_cast<long long>(mn) + static_cast<long long>(k) * padded_mn;
}

// TENSOR scale-path surface geometry (ScaleKind::kTensor), fixed and not derived from the
// workgroup tile:
//   * height 2 -- the BDPAS register-offset scheme requires Height=2; both K slots hold
//     the same duplicated scale value.
//   * one kXeMoeTensorPaddedScaleN-wide N stripe per expert, every column holding the
//     expert's scale -- the 2D scale load reads one subgroup's SG_N columns from column 0,
//     so the stripe must be at least SG_N wide: 128 covers a 512-wide tile over 4 N
//     subgroups. A tile with a wider SG_N trips a static_assert in xe_moe_mma.hpp.
inline constexpr int kXeMoeTensorScaleK = 2;
inline constexpr int kXeMoeTensorPaddedScaleN = 2 * kXeMoeScaleAlign;

// FP8 BLOCK-scale (ScaleKind::kBlockFp8) group extents: the DeepSeek-style fp8
// `weight_block_size: [128, 128]`. Fixed, not a build-time knob: the fp8_block kernel
// config and its host scale packer are both built on them.
inline constexpr int kXeMoeFp8BlockScaleN = 128;
inline constexpr int kXeMoeFp8BlockScaleK = 128;

} // namespace cutlass::gemm::collective
