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
#pragma once

/*! \file
  \brief Per-lane global loads and stores with explicit cache controls.

  One work-item moves sizeof(S) contiguous bytes from its own address: a sub-group issues
  one `lsc_load.ugm` / `lsc_store.ugm` message of 16 addresses, d32xN per lane. This is the
  SIMT counterpart of XE_LOAD_2D / XE_STORE_2D: no surface descriptor, any lane->address map,
  and the same XeLoadCachePolicy / XeStoreCachePolicy suffixes. Use it where the 2D block
  message path is the bottleneck, e.g. the GDN decode fp32 state.

  Requirements: the per-lane address is sizeof(S) aligned; sizeof(S) is 4, 8, 16 or 32 bytes.
*/

#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits.hpp>
#include <cute/arch/copy_xe_2d.hpp>

namespace cute {

#include <cute/arch/copy_xe_message_macros.hpp>

template <class S, class D = S, XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kDefault>
struct XE_LOAD {
  using SRegisters = S[1];
  using DRegisters = D[1];
  static_assert(sizeof(S) == sizeof(D), "S and D are the same bytes");
  static constexpr int N = sizeof(S) / sizeof(uint32_t);
  static_assert(N == 1 || N == 2 || N == 4 || N == 8, "d32x1/2/4/8 per lane");

  CUTE_HOST_DEVICE static void
  copy(S const& src, D& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    const uint64_t addr = reinterpret_cast<uint64_t>(&src);
    intel::vector_t<uint32_t, N> dv;
    CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, "", CUTE_XE_LANE_LOAD_MESSAGE, dv, addr, N)
    dst = *reinterpret_cast<D const*>(&dv);
#else
    CUTE_INVALID_CONTROL_PATH("XE_LOAD needs an Xe device");
#endif
  }
};

template <class S, class D = S, XeStoreCachePolicy CachePolicy = XeStoreCachePolicy::kDefault>
struct XE_STORE {
  using SRegisters = S[1];
  using DRegisters = D[1];
  static_assert(sizeof(S) == sizeof(D), "S and D are the same bytes");
  static constexpr int N = sizeof(S) / sizeof(uint32_t);
  static_assert(N == 1 || N == 2 || N == 4 || N == 8, "d32x1/2/4/8 per lane");

  CUTE_HOST_DEVICE static void
  copy(S const& src, D& dst) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    const uint64_t addr = reinterpret_cast<uint64_t>(&dst);
    const auto sv = *reinterpret_cast<intel::vector_t<uint32_t, N> const*>(&src);
    CUTE_XE_STORE_CACHE_DISPATCH(CachePolicy, CUTE_XE_LANE_STORE_MESSAGE, sv, addr, N)
#else
    CUTE_INVALID_CONTROL_PATH("XE_STORE needs an Xe device");
#endif
  }

  // Predicated store: the active lanes of the current control flow with `active` != 0 store, the
  // others do nothing, with no branch around the message. Per-lane d32x4 or d32x8 only. Reached
  // from copy_if through Copy_Traits<XE_STORE>::with(bool).
  CUTE_DEVICE static void
  copy(S const& src, D& dst, int active) {
    static_assert(N == 4 || N == 8, "predicated store: d32x4 or d32x8 per lane");
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
    const uint64_t addr = reinterpret_cast<uint64_t>(&dst);
    const auto sv = *reinterpret_cast<intel::vector_t<uint32_t, N> const*>(&src);
    CUTE_XE_STORE_CACHE_DISPATCH(CachePolicy, CUTE_XE_LANE_STORE_IF_MESSAGE, sv, addr, active, N)
#else
    CUTE_INVALID_CONTROL_PATH("XE_STORE needs an Xe device");
#endif
  }
};

#include <cute/arch/copy_xe_message_macros_undef.hpp>

/* One-thread atoms, like UniversalCopy: each work-item copies one S. */
template <class S, class D, XeLoadCachePolicy P>
struct Copy_Traits<XE_LOAD<S, D, P>> {
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, Int<sizeof_bits<S>::value>>>;
  using DstLayout = Layout<Shape<_1, Int<sizeof_bits<D>::value>>>;
  using RefLayout = SrcLayout;
};

template <class S, class D, XeStoreCachePolicy P>
struct Copy_Traits<XE_STORE<S, D, P>, bool>;

template <class S, class D, XeStoreCachePolicy P>
struct Copy_Traits<XE_STORE<S, D, P>> {
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, Int<sizeof_bits<S>::value>>>;
  using DstLayout = Layout<Shape<_1, Int<sizeof_bits<D>::value>>>;
  using RefLayout = SrcLayout;

  // The store predicated by `pred`, with no branch around it (XE_STORE::copy(src, dst, active)).
  // copy_if takes this form; d32x4 and d32x8 per lane only, other sizes branch around the store.
  template <int N_ = XE_STORE<S, D, P>::N, class = enable_if_t<N_ == 4 || N_ == 8>>
  CUTE_HOST_DEVICE constexpr Copy_Traits<XE_STORE<S, D, P>, bool>
  with(bool pred) const {
    return {pred};
  }
};

// XE_STORE with a predicate: the store of the work-items whose `pred` is false does nothing.
template <class S, class D, XeStoreCachePolicy P>
struct Copy_Traits<XE_STORE<S, D, P>, bool> : Copy_Traits<XE_STORE<S, D, P>> {
  bool pred = true;

  CUTE_HOST_DEVICE constexpr Copy_Traits(bool pred_) : pred(pred_) {}

  template <class TS, class SLayout, class TD, class DLayout>
  CUTE_HOST_DEVICE friend constexpr void
  copy_unpack(Copy_Traits const& traits, Tensor<TS, SLayout> const& src, Tensor<TD, DLayout>& dst) {
    Tensor rS = recast<S>(src);
    Tensor rD = recast<D>(dst);
    CUTE_STATIC_ASSERT_V(size(rS) == Int<1>{}, "XE_STORE: src does not vectorize into one S");
    CUTE_STATIC_ASSERT_V(size(rD) == Int<1>{}, "XE_STORE: dst does not vectorize into one D");
    XE_STORE<S, D, P>::copy(rS[0], rD[0], traits.pred ? 1 : 0);
  }
};

}  // namespace cute
