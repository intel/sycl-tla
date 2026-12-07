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
    \brief XeTiledMmaShape: a TiledMMA's workgroup tile, subgroup grid and subgroup tile, the
           one place the Xe collectives derive them.
*/
#pragma once

#include <cute/tensor.hpp>

namespace cutlass::gemm::collective {

// Workgroup tile (BLK_*), subgroup grid (SG_NUMS_*: subgroups along M, N, K) and subgroup
// tile (SG_*, SubgroupTileShape) of TiledMma over WorkgroupTileShape, which defaults to the
// TiledMma's own tile.
template <class TiledMma, class WorkgroupTileShape = decltype(TiledMma{}.tile_mnk())>
struct XeTiledMmaShape {
  static constexpr int BLK_M = cute::get<0>(WorkgroupTileShape{});
  static constexpr int BLK_N = cute::get<1>(WorkgroupTileShape{});
  static constexpr int BLK_K = cute::get<2>(WorkgroupTileShape{});
  static constexpr int SG_NUMS_M = cute::get<1>(typename TiledMma::ThrLayoutVMNK{}.shape());
  static constexpr int SG_NUMS_N = cute::get<2>(typename TiledMma::ThrLayoutVMNK{}.shape());
  static constexpr int SG_NUMS_K = cute::get<3>(typename TiledMma::ThrLayoutVMNK{}.shape());
  static constexpr int SG_M = cute::ceil_div(BLK_M, SG_NUMS_M);
  static constexpr int SG_N = cute::ceil_div(BLK_N, SG_NUMS_N);
  static constexpr int SG_K = cute::ceil_div(BLK_K, SG_NUMS_K);
  using SubgroupTileShape = cute::Shape<cute::C<SG_M>, cute::C<SG_N>, cute::C<SG_K>>;
};

} // namespace cutlass::gemm::collective
