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
    \brief Compile-time probes used by the Xe GEMM launch API.

    gemm_launch() takes one uniform argument list for every GEMM family (plain,
    W8A8 and MX block-scaled), so it has to ask each configuration what it
    actually supports. These probes answer that: whether the mainloop consumes
    block scale factors, what element/stride types those scales use, the scale
    group size, and whether the epilogue fusion has a bias operand.

    They mirror the probes in benchmarks/applications/00_gemm/api_benchmark_runner.hpp
    (which detects the same properties for the benchmark path) but are trimmed to
    what the launcher needs.
*/

#pragma once

#include "cute/util/type_traits.hpp"
#include "cute/numeric/integral_constant.hpp"
#include "cute/layout.hpp"
#include "cutlass/gemm/collective/xe_padded_layout.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace cutlass::apps::gemm {

/////////////////////////////////////////////////////////////////////////////////////////////////
// Mainloop probes
/////////////////////////////////////////////////////////////////////////////////////////////////

// True for MX block-scaled mainloops (MainloopIntelXeXMX16BlockScaled), which take a
// scale tensor per operand in addition to A and B.
template <class T, class = void>
static constexpr bool is_blocked_scaled = false;
template <class T>
static constexpr bool
    is_blocked_scaled<T, cute::void_t<typename T::ElementScaleA, typename T::ElementScaleB>> = true;

// Elements the M (scale A) and N (scale B) extent of a block-scale tensor is padded to. The 2D
// block loads of the scales need a 4-byte aligned pitch, so a caller stores each scale tensor
// MN-contiguous with a leading dimension of round_up(M, scale_a_pad) (round_up(N, scale_b_pad)
// for B); the logical M and N need no alignment. 1 where the scales are not 2D block loaded (the
// ScalarScaleA types read A's scales per element) or the mainloop has no such knob.
template <class T, class = void>
static constexpr int scale_a_pad = 1;
template <class T>
static constexpr int scale_a_pad<
    T, cute::void_t<decltype(T::DispatchPolicy::Use2DBlockLoadScaleA), decltype(T::ScaleAlignElems)>> =
    T::DispatchPolicy::Use2DBlockLoadScaleA ? int(T::ScaleAlignElems) : 1;
template <class T, class = void>
static constexpr int scale_b_pad = 1;
template <class T>
static constexpr int scale_b_pad<T, cute::void_t<decltype(T::ScaleAlignElems)>> = int(T::ScaleAlignElems);

// The padded M and N extents of the A and B scale tensors: the one place the pitch rule lives, so
// the launcher, the packer, the benchmark and the cache flush cannot disagree about it.
struct ScaleExtents {
  int m;
  int n;
};
template <class T>
constexpr ScaleExtents scale_extents(int m, int n) {
  return ScaleExtents{cute::round_up(m, scale_a_pad<T>), cute::round_up(n, scale_b_pad<T>)};
}

// Number of K elements sharing one scale factor. Block-scaled mainloops expose it as
// CollectiveMainloop::GroupK; 32 is the MX default for everything else.
template <class T, class = void>
struct GroupKType {
  static constexpr int value = 32;
};
template <class T>
struct GroupKType<T, cute::void_t<decltype(T::GroupK)>> {
  static constexpr int value = static_cast<int>(T::GroupK);
};

template <class T, class = void>
struct ElementScaleAType {
  using type = int;
};
template <class T>
struct ElementScaleAType<T, cute::void_t<typename T::ElementScaleA>> {
  using type = typename T::ElementScaleA;
};

template <class T, class = void>
struct ElementScaleBType {
  using type = int;
};
template <class T>
struct ElementScaleBType<T, cute::void_t<typename T::ElementScaleB>> {
  using type = typename T::ElementScaleB;
};

template <class T, class = void>
struct StrideScaleAType {
  using type = int;
};
template <class T>
struct StrideScaleAType<T, cute::void_t<typename T::StrideScaleA>> {
  using type = typename T::StrideScaleA;
};

template <class T, class = void>
struct StrideScaleBType {
  using type = int;
};
template <class T>
struct StrideScaleBType<T, cute::void_t<typename T::StrideScaleB>> {
  using type = typename T::StrideScaleB;
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// Epilogue probes
/////////////////////////////////////////////////////////////////////////////////////////////////

// True when the epilogue fusion's Arguments carry a bias pointer, i.e. the config was
// built with a LinCombPerRowBias / LinCombPerColBias-family fusion — the GemmBias* types
// in gemm_types.hpp. The plain LinearCombination and LinCombEltAct fusions every other
// registered type uses have no bias operand, so gemm_launch() rejects a non-null bias for
// those rather than silently dropping it.
//
// The Xe FusionCallbacks specializations flatten the EVT's nested arguments into one
// struct holding bias_ptr directly (xe_callbacks.hpp), which is what makes this probe and
// gemm_launch()'s `fusion.bias_ptr = ...` work without a per-fusion special case.
template <class T, class = void>
static constexpr bool has_bias = false;
template <class T>
static constexpr bool has_bias<T, cute::void_t<decltype(T::bias_ptr)>> = true;

/// Packed (X,Y,L) stride with the unit-stride mode's extent rounded up to 16 bytes, so its row
/// pitch is a whole 2D-block-copy alignment. gemm_launch() strides its operands with this, and the
/// benchmark runner allocates them with it, so what it allocates is what the launch walks over.
template <class Element, class Stride>
inline auto padded_packed_stride(Stride, int x, int y, int l) {
  static_assert(cute::sizeof_bits_v<Element> > 0, "padded_packed_stride needs a non-void element");
  auto const xy = cutlass::gemm::collective::round_up_unit_stride_extents<128 / cute::sizeof_bits_v<Element>>(Stride{}, x, y);
  x = cute::get<0>(xy);
  y = cute::get<1>(xy);
  return cutlass::make_cute_packed_stride(Stride{}, cute::make_shape(x, y, l));
}

} // namespace cutlass::apps::gemm
