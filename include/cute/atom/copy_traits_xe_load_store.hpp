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

#define CUTE_XE_LOAD_ASM(SUFFIX)                                            \
  asm volatile ("lsc_load.ugm" SUFFIX " (M1, 16) %0:d32x%2 flat[%1]:a64"        \
                : "=rw"(dv) : "rw"(addr), "P"(N))
#define CUTE_XE_STORE_ASM(SUFFIX)                                           \
  asm volatile ("lsc_store.ugm" SUFFIX " (M1, 16) flat[%1]:a64 %0:d32x%2"       \
                :: "rw"(sv), "rw"(addr), "P"(N))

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
    if constexpr (CachePolicy == XeLoadCachePolicy::kDefault) {
      CUTE_XE_LOAD_ASM("");
    } else if constexpr (CachePolicy == XeLoadCachePolicy::kCA_CA_UC) {
      CUTE_XE_LOAD_ASM(".ca.ca.uc");
    } else if constexpr (CachePolicy == XeLoadCachePolicy::kCA_UC_UC) {
      CUTE_XE_LOAD_ASM(".ca.uc.uc");
    } else if constexpr (CachePolicy == XeLoadCachePolicy::kUC_CA_UC) {
      CUTE_XE_LOAD_ASM(".uc.ca.uc");
    } else if constexpr (CachePolicy == XeLoadCachePolicy::kUC_UC_UC) {
      CUTE_XE_LOAD_ASM(".uc.uc.uc");
    } else if constexpr (CachePolicy == XeLoadCachePolicy::kST_CA_UC) {
      CUTE_XE_LOAD_ASM(".st.ca.uc");
    } else {
      CUTE_XE_LOAD_ASM(".st.uc.uc");
    }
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
    if constexpr (CachePolicy == XeStoreCachePolicy::kDefault) {
      CUTE_XE_STORE_ASM("");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kUC_UC_UC) {
      CUTE_XE_STORE_ASM(".uc.uc.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kUC_UC_WB) {
      CUTE_XE_STORE_ASM(".uc.uc.wb");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kUC_WB_UC) {
      CUTE_XE_STORE_ASM(".uc.wb.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kUC_WB_WB) {
      CUTE_XE_STORE_ASM(".uc.wb.wb");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWT_UC_UC) {
      CUTE_XE_STORE_ASM(".wt.uc.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWT_UC_WB) {
      CUTE_XE_STORE_ASM(".wt.uc.wb");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWT_WB_UC) {
      CUTE_XE_STORE_ASM(".wt.wb.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWT_WB_WB) {
      CUTE_XE_STORE_ASM(".wt.wb.wb");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWB_UC_UC) {
      CUTE_XE_STORE_ASM(".wb.uc.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWB_UC_WB) {
      CUTE_XE_STORE_ASM(".wb.uc.wb");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kWB_WB_UC) {
      CUTE_XE_STORE_ASM(".wb.wb.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kST_UC_UC) {
      CUTE_XE_STORE_ASM(".st.uc.uc");
    } else if constexpr (CachePolicy == XeStoreCachePolicy::kST_UC_WB) {
      CUTE_XE_STORE_ASM(".st.uc.wb");
    } else {
      CUTE_XE_STORE_ASM(".st.wb.uc");
    }
#else
    CUTE_INVALID_CONTROL_PATH("XE_STORE needs an Xe device");
#endif
  }
};

#undef CUTE_XE_LOAD_ASM
#undef CUTE_XE_STORE_ASM

/* One-thread atoms, like UniversalCopy: each work-item copies one S. */
template <class S, class D, XeLoadCachePolicy P>
struct Copy_Traits<XE_LOAD<S, D, P>> {
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, Int<sizeof_bits<S>::value>>>;
  using DstLayout = Layout<Shape<_1, Int<sizeof_bits<D>::value>>>;
  using RefLayout = SrcLayout;
};

template <class S, class D, XeStoreCachePolicy P>
struct Copy_Traits<XE_STORE<S, D, P>> {
  using ThrID = Layout<_1>;
  using SrcLayout = Layout<Shape<_1, Int<sizeof_bits<S>::value>>>;
  using DstLayout = Layout<Shape<_1, Int<sizeof_bits<D>::value>>>;
  using RefLayout = SrcLayout;
};

}  // namespace cute
