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
    \brief Expands a per-channel (W8A8-style) scale into the K-blocked MX surface a `GemmMx*`
    mainloop already reads -- no new kernel, no new gemm type.

    Host-side reference implementation: `pack_channel_scales<Config>()` takes its per-channel
    scales as host arrays and stages the expanded surface on the host before uploading, the same
    way `pack_moe_scales` in
    examples/54_xe35_moe_grouped_gemm/54_xe35_moe_grouped_gemm_inputs.hpp does for the MoE
    grouped GEMM's per-row/per-tensor scales. `gemm_launch<Config>()`'s scale_a/scale_b are
    device pointers, so a caller whose per-channel scales already live on the device needs an
    on-device packer instead -- not implemented here, since it depends on the same
    config-specific scale-surface stride pattern this file sidesteps by never assuming one (see
    below), and that needs a real SYCL build to verify rather than a host-only reference.

    Not assuming a stride pattern: which dimension of the packed (M-or-N, K-group, L) scale
    surface is contiguous is a property of `Config::Gemm::GemmKernel::CollectiveMainloop`'s
    actual `StrideScaleA`/`StrideScaleB` types, not something fixed across every registered MX
    type (see `kScaleALeftmostUnitStride` in
    include/cutlass/gemm/collective/xe_mma_blockscaled_native.hpp, which is checked rather than
    assumed for exactly this reason). This file resolves the real stride type the same way
    gemm_launch.hpp's GemmArgumentBuilder does --
    `cutlass::make_cute_packed_stride(StrideScaleA{}, shape)` -- and addresses the surface
    through the resulting cute::Layout rather than hand-computing a flat offset, so packing is
    correct regardless of which convention a given Config resolves to.
*/

#pragma once

#include <cstddef>
#include <vector>

#include <cute/tensor.hpp>

#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"

#include "gemm_launch.hpp"
#include "gemm_traits.hpp"

namespace cutlass::apps::gemm {

/// Byte sizes of the packed A/B scale surfaces `pack_channel_scales<Config>()` fills for this
/// shape -- `(scale_extents.m + scale_extents.n) * ceil_div(k, GroupSize)` elements (round_up(m, 4) for A except the ScalarScaleA types, which use m) of the configuration's scale type,
/// times `l`. Size `sa`/`sb` to these before calling `pack_channel_scales<Config>()`.
struct ChannelScaleGeom {
  size_t bytes_a;
  size_t bytes_b;
};

namespace detail {

template <class Config>
using ScaleCollectiveMainloop = typename Config::Gemm::GemmKernel::CollectiveMainloop;

} // namespace detail

template <class Config>
ChannelScaleGeom channel_scale_geom(int m, int n, int k, int l = 1) {
  using CollectiveMainloop = detail::ScaleCollectiveMainloop<Config>;
  static_assert(is_blocked_scaled<CollectiveMainloop>,
               "channel_scale_geom<Config> is only meaningful for a block-scaled (GemmMx*) "
               "configuration.");
  using ElementScaleA = typename ElementScaleAType<CollectiveMainloop>::type;
  using ElementScaleB = typename ElementScaleBType<CollectiveMainloop>::type;
  using StrideScaleA = typename StrideScaleAType<CollectiveMainloop>::type;
  using StrideScaleB = typename StrideScaleBType<CollectiveMainloop>::type;
  constexpr int GroupSize = GroupKType<CollectiveMainloop>::value;

  int const scale_k = cute::ceil_div(k, GroupSize);
  // gemm_launch() strides the scale tensors with M (N) padded up to the 2D block load's alignment.
  auto const scale_ext = scale_extents<CollectiveMainloop>(m, n);
  int const scale_m = scale_ext.m;
  int const scale_n = scale_ext.n;
  auto layout_a = cute::make_layout(
      cute::make_shape(scale_m, scale_k, l),
      cutlass::make_cute_packed_stride(StrideScaleA{}, cute::make_shape(scale_m, scale_k, l)));
  auto layout_b = cute::make_layout(
      cute::make_shape(scale_n, scale_k, l),
      cutlass::make_cute_packed_stride(StrideScaleB{}, cute::make_shape(scale_n, scale_k, l)));
  return ChannelScaleGeom{cute::cosize(layout_a) * sizeof(ElementScaleA),
                          cute::cosize(layout_b) * sizeof(ElementScaleB)};
}

/// Expands a per-A-row scale (`scale_a`, `m` elements) and a per-B-row scale (`scale_b`, `n`
/// elements) into the K-blocked MX surface `Config`'s mainloop reads, replicating each
/// channel's scale across its K groups -- exact, not an approximation, since a scale that does
/// not vary along K factors out of the K sum. `scale_a`/`scale_b` are host arrays;
/// `out_scale_a`/`out_scale_b` are device buffers of at least
/// `channel_scale_geom<Config>(m, n, k, l).bytes_a`/`.bytes_b` bytes each. Quantizes into the
/// configuration's stored scale type on write, so a value the type cannot represent exactly
/// (e.g. anything but a power of two, for the `float_ue8m0_t` every registered MX type uses)
/// rounds up to the nearest representable one.
template <class Config>
void pack_channel_scales(float const *scale_a, float const *scale_b, void *out_scale_a,
                         void *out_scale_b, int m, int n, int k, int l = 1) {
  using CollectiveMainloop = detail::ScaleCollectiveMainloop<Config>;
  static_assert(is_blocked_scaled<CollectiveMainloop>,
               "pack_channel_scales<Config> is only meaningful for a block-scaled (GemmMx*) "
               "configuration.");
  using ElementScaleA = typename ElementScaleAType<CollectiveMainloop>::type;
  using ElementScaleB = typename ElementScaleBType<CollectiveMainloop>::type;
  using StrideScaleA = typename StrideScaleAType<CollectiveMainloop>::type;
  using StrideScaleB = typename StrideScaleBType<CollectiveMainloop>::type;
  constexpr int GroupSize = GroupKType<CollectiveMainloop>::value;

  int const scale_k = cute::ceil_div(k, GroupSize);

  auto const scale_ext = scale_extents<CollectiveMainloop>(m, n);
  int const scale_m = scale_ext.m;
  int const scale_n = scale_ext.n;
  auto layout_a = cute::make_layout(
      cute::make_shape(scale_m, scale_k, l),
      cutlass::make_cute_packed_stride(StrideScaleA{}, cute::make_shape(scale_m, scale_k, l)));
  std::vector<ElementScaleA> host_a(cute::cosize(layout_a));
  for (int mi = 0; mi < m; ++mi) {
    ElementScaleA const value(scale_a[mi]);
    for (int ks = 0; ks < scale_k; ++ks)
      for (int li = 0; li < l; ++li)
        host_a[layout_a(mi, ks, li)] = value;
  }
  cutlass::device_memory::copy_to_device(static_cast<ElementScaleA *>(out_scale_a),
                                         host_a.data(), host_a.size());

  auto layout_b = cute::make_layout(
      cute::make_shape(scale_n, scale_k, l),
      cutlass::make_cute_packed_stride(StrideScaleB{}, cute::make_shape(scale_n, scale_k, l)));
  std::vector<ElementScaleB> host_b(cute::cosize(layout_b));
  for (int ni = 0; ni < n; ++ni) {
    ElementScaleB const value(scale_b[ni]);
    for (int ks = 0; ks < scale_k; ++ks)
      for (int li = 0; li < l; ++li)
        host_b[layout_b(ni, ks, li)] = value;
  }
  cutlass::device_memory::copy_to_device(static_cast<ElementScaleB *>(out_scale_b),
                                         host_b.data(), host_b.size());
}

} // namespace cutlass::apps::gemm
