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
    \brief Reference GEMM for the device-side verification of benchmarks: D = alpha * A*B + beta * C
           with fp32 accumulation, A and B read through float.

    reference::device::GemmComplex runs one work-item per output element straight out of global
    memory (about 0.6 TFLOP/s on CRI). gemm_packed keeps the same contract (fp32 accumulation, the
    same alpha/beta epilogue) but stages 64x64 tiles through shared local memory with a 4x4
    register block per work-item, so a reference stops dominating a verified row at large shapes.

    Operands must be at least 8 bits wide (a sub-byte operand is dequantized first), both
    layouts plain (RowMajor or ColumnMajor), and packed: LayoutX::packed({rows, cols}).
*/

#pragma once

#include <cstddef>
#include <type_traits>

#include <sycl/sycl.hpp>

#include "cutlass/layout/matrix.h"
#include "cutlass/util/device_memory.h"

namespace cutlass {
namespace reference {
namespace device {

/// True for the two layouts gemm_packed handles.
template <class Layout>
inline constexpr bool is_row_or_column_major_v =
    std::is_same_v<Layout, cutlass::layout::RowMajor> ||
    std::is_same_v<Layout, cutlass::layout::ColumnMajor>;

// A kernel name per instantiation (a lambda kernel nested in a class template would otherwise
// need a name the integration header cannot spell).
template <class...> class gemm_packed_name;

/// D[l] = alpha * A[l] * B[l] + beta * C[l] for l in [0, L), each matrix packed back to back.
/// A is M x K, B is K x N, C and D are M x N. C is not read when beta == 0 (it may be null).
template <class LayoutA, class LayoutB, class LayoutC, class LayoutD,
          class ElementA, class ElementB, class ElementC, class ElementD>
void gemm_packed(int M, int N, int K, int L, float alpha, float beta,
                ElementA const* A, ElementB const* B, ElementC const* C, ElementD* D) {
  static_assert(is_row_or_column_major_v<LayoutA> && is_row_or_column_major_v<LayoutB> &&
                is_row_or_column_major_v<LayoutC> && is_row_or_column_major_v<LayoutD>,
                "gemm_packed handles RowMajor and ColumnMajor operands");

  // static: never captured, so a g++ host pass and the device pass agree on the kernel lambda layout.
  static constexpr int TILE = 64;   // output tile per work-group
  static constexpr int BK   = 16;   // K slice staged through SLM per step
  static constexpr int WG   = 16;   // work-group is WG x WG, each work-item owns a (TILE/WG)^2 block
  static constexpr int RT   = TILE / WG;

  static constexpr bool a_row = std::is_same_v<LayoutA, cutlass::layout::RowMajor>;
  static constexpr bool b_row = std::is_same_v<LayoutB, cutlass::layout::RowMajor>;
  static constexpr bool c_row = std::is_same_v<LayoutC, cutlass::layout::RowMajor>;
  static constexpr bool d_row = std::is_same_v<LayoutD, cutlass::layout::RowMajor>;

  // LayoutX::packed({rows, cols}) leading dimensions, spelled out for the two layouts handled.
  std::size_t const lda = a_row ? K : M;
  std::size_t const ldb = b_row ? N : K;
  std::size_t const ldc = c_row ? N : M;
  std::size_t const ldd = d_row ? N : M;
  std::size_t const sA = std::size_t(M) * K, sB = std::size_t(N) * K, sMN = std::size_t(M) * N;

  int const gm = (M + TILE - 1) / TILE;
  int const gn = (N + TILE - 1) / TILE;

  compat::get_default_queue().submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 2> As(sycl::range<2>(TILE, BK + 1), cgh);
    sycl::local_accessor<float, 2> Bs(sycl::range<2>(BK, TILE + 1), cgh);

    cgh.parallel_for<gemm_packed_name<LayoutA, LayoutB, LayoutC, LayoutD,
                                     ElementA, ElementB, ElementC, ElementD>>(
        sycl::nd_range<3>(sycl::range<3>(L, std::size_t(gm) * WG, std::size_t(gn) * WG),
                          sycl::range<3>(1, WG, WG)),
        [=](sycl::nd_item<3> it) {
      int const l  = it.get_group(0);
      int const m0 = it.get_group(1) * TILE;
      int const n0 = it.get_group(2) * TILE;
      int const ty = it.get_local_id(1);
      int const tx = it.get_local_id(2);
      int const tid = ty * WG + tx;

      ElementA const* Al = A + l * sA;
      ElementB const* Bl = B + l * sB;

      float acc[RT][RT] = {};

      for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile: TILE x BK. Walk the contiguous dimension of A fastest.
        for (int t = 0; t < (TILE * BK) / (WG * WG); ++t) {
          int const idx = tid + t * WG * WG;
          int const r = a_row ? idx / BK : idx % TILE;
          int const c = a_row ? idx % BK : idx / TILE;
          int const gm_ = m0 + r, gk = k0 + c;
          As[r][c] = (gm_ < M && gk < K)
              ? static_cast<float>(Al[a_row ? std::size_t(gm_) * lda + gk : std::size_t(gk) * lda + gm_])
              : 0.f;
        }
        // B tile: BK x TILE.
        for (int t = 0; t < (TILE * BK) / (WG * WG); ++t) {
          int const idx = tid + t * WG * WG;
          int const r = b_row ? idx / TILE : idx % BK;
          int const c = b_row ? idx % TILE : idx / BK;
          int const gk = k0 + r, gn_ = n0 + c;
          Bs[r][c] = (gk < K && gn_ < N)
              ? static_cast<float>(Bl[b_row ? std::size_t(gk) * ldb + gn_ : std::size_t(gn_) * ldb + gk])
              : 0.f;
        }
        sycl::group_barrier(it.get_group());

        for (int kk = 0; kk < BK; ++kk) {
          float a[RT], b[RT];
          for (int i = 0; i < RT; ++i) {
            a[i] = As[ty + WG * i][kk];
          }
          for (int j = 0; j < RT; ++j) {
            b[j] = Bs[kk][tx + WG * j];
          }
          for (int i = 0; i < RT; ++i) {
            for (int j = 0; j < RT; ++j) {
              acc[i][j] += a[i] * b[j];
            }
          }
        }
        sycl::group_barrier(it.get_group());
      }

      for (int i = 0; i < RT; ++i) {
        for (int j = 0; j < RT; ++j) {
          int const m = m0 + ty + WG * i, n = n0 + tx + WG * j;
          if (m >= M || n >= N) {
            continue;
          }
          float v = alpha * acc[i][j];
          if (beta != 0.f) {
            v += beta * static_cast<float>(
                C[l * sMN + (c_row ? std::size_t(m) * ldc + n : std::size_t(n) * ldc + m)]);
          }
          D[l * sMN + (d_row ? std::size_t(m) * ldd + n : std::size_t(n) * ldd + m)] =
              static_cast<ElementD>(v);
        }
      }
    });
  });
}

} // namespace device
} // namespace reference
} // namespace cutlass
