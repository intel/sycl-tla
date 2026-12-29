/***************************************************************************************************
 * Copyright (c) 2024 - 2024 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

#include <cute/arch/copy_xe_2d.hpp>   // XeLoadCachePolicy, XeStoreCachePolicy
#include <cute/arch/util.hpp>      // cast_smem_ptr_to_uint
#include <cute/arch/copy_xe_message_macros.hpp>

namespace cute
{

template<class S, class D = S>
struct XE_ATOMIC {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(is_same_v<S, float> || is_same_v<S, double> || is_same_v<S, int>);

  template<class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_ & dst) {
    #if defined(SYCL_INTEL_TARGET)
      auto v = sycl::atomic_ref<D_, sycl::memory_order::relaxed,
                                  sycl::memory_scope::device,
                                  sycl::access::address_space::global_space>(*&dst);
      v += static_cast<D_>(*&src);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

template <class S, class D = S>
struct XE_1D_LDSM {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(D) >= sizeof(S), "Dst must be same size or larger than src for slm->reg copy");

  template<class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(const S_ &src, D_ &dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&src);
      if constexpr (sizeof(D) >= sizeof(uint32_t)) {
        // 32-bit path: use d32 / d32xN
        static constexpr size_t N_d32 = sizeof(D) / sizeof(uint32_t);
        using StorageT = intel::vector_t<uint32_t, N_d32>;
        auto& data_vec = *reinterpret_cast<StorageT *>(&dst);
        if constexpr (N_d32 > 1) {
          asm volatile(
              "{\n"
              "lsc_load.slm (M1, 16) %0:d32x%2 flat[%1]:a32 \n"
              "}\n" : "=rw"(data_vec)
              : "rw"(smem_int_ptr), "P"(N_d32)
            );
        } else {
          asm volatile(
              "{\n"
              "lsc_load.slm (M1, 16) %0:d32 flat[%1]:a32 \n"
              "}\n" : "=rw"(data_vec)
              : "rw"(smem_int_ptr)
            );
        }
      } else if constexpr (sizeof(D) == sizeof(uint16_t)) {
        // 16-bit path: use d16u32 (load 16-bit, zero-extend to 32-bit in GRF)
        intel::vector_t<uint32_t, 1> data_vec32;
        asm volatile(
            "{\n"
            "lsc_load.slm (M1, 16) %0:d16u32 flat[%1]:a32 \n"
            "}\n" : "=rw"(data_vec32)
            : "rw"(smem_int_ptr)
          );
        *reinterpret_cast<uint16_t*>(&dst) = static_cast<uint16_t>(data_vec32[0]);
      } else {
        // 8-bit path: use d8u32 (load 8-bit, zero-extend to 32-bit in GRF)
        intel::vector_t<uint32_t, 1> data_vec32;
        asm volatile(
            "{\n"
            "lsc_load.slm (M1, 16) %0:d8u32 flat[%1]:a32 \n"
            "}\n" : "=rw"(data_vec32)
            : "rw"(smem_int_ptr)
          );
        *reinterpret_cast<uint8_t*>(&dst) = static_cast<uint8_t>(data_vec32[0]);
      }
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

template <class S, class D = S>
struct XE_1D_LOAD_GLOBAL {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(D) % sizeof(S) == 0,
    "dst failed to vectorize into registers");
  static constexpr size_t N = sizeof(D) / sizeof(S);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8,
    "register vector only supports 1, 2, 4, 8");

  template<class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(const S_ &src, D_ &dst) {
    #if defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(S_) == sizeof(S));
      CUTE_STATIC_ASSERT(sizeof(D_) == sizeof(D));
      auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
      auto props = sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::contiguous_memory,
          sycl::ext::oneapi::experimental::alignment<sizeof(D)>};
      sycl::ext::oneapi::experimental::group_load(
          sg, &src, *reinterpret_cast<sycl::vec<S_, N> *>(&dst), props);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

template<class S, class D = S>
struct XE_1D_STSM {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(S) >= sizeof(D), "Src must be same size or larger than dst for reg->slm copy");

  template<class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_ & dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
          uint32_t smem_int_ptr = cast_smem_ptr_to_uint(&dst);
          if constexpr (sizeof(S) >= sizeof(uint32_t)) {
            // 32-bit path: use d32 / d32xN
            static constexpr size_t N_d32 = sizeof(S) / sizeof(uint32_t);
            using StorageT = intel::vector_t<uint32_t, N_d32>;
            auto& data_vec = *reinterpret_cast<StorageT const*>(&src);
            if constexpr (N_d32 > 1) {
              asm volatile(
                  "{\n"
                  "lsc_store.slm (M1, 16) flat[%1]:a32 %0:d32x%2 \n"
                  "}\n" ::
                      "rw"(data_vec),
                  "rw"(smem_int_ptr), "P"(N_d32)
                );
            } else {
              asm volatile(
                  "{\n"
                  "lsc_store.slm (M1, 16) flat[%1]:a32 %0:d32 \n"
                  "}\n" ::"rw"(data_vec),
                  "rw"(smem_int_ptr)
                );
            }
          } else if constexpr (sizeof(S) == sizeof(uint16_t)) {
            // 16-bit path: use d16u32 (store lower 16 bits of 32-bit GRF)
            intel::vector_t<uint32_t, 1> data_vec32;
            data_vec32[0] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&src));
            asm volatile(
                "{\n"
                "lsc_store.slm (M1, 16) flat[%1]:a32 %0:d16u32 \n"
                "}\n" ::"rw"(data_vec32),
                "rw"(smem_int_ptr)
              );
          } else {
            // 8-bit path: use d8u32 (store lower 8 bits of 32-bit GRF)
            intel::vector_t<uint32_t, 1> data_vec32;
            data_vec32[0] = static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&src));
            asm volatile(
                "{\n"
                "lsc_store.slm (M1, 16) flat[%1]:a32 %0:d8u32 \n"
                "}\n" ::"rw"(data_vec32),
                "rw"(smem_int_ptr)
              );
          }
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

template<class S, class D = S>
struct XE_1D_STORE_GLOBAL {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(S) % sizeof(D) == 0,
      "src failed to vectorize into registers");
  static constexpr size_t N = sizeof(S) / sizeof(D);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8,
      "register vector only supports 1, 2, 4, 8");

  template<class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_ &dst) {
    #if defined(SYCL_INTEL_TARGET)
      auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
      auto props = sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::contiguous_memory,
          sycl::ext::oneapi::experimental::alignment<sizeof(S)>};
      sycl::ext::oneapi::experimental::group_store(
          sg, *reinterpret_cast<sycl::vec<D_, N> const *>(&src), &dst, props);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

namespace intel {

// The address of `ptr` in a sub-group-uniform scalar register, for the immediate-offset copies of the
// 1D block atoms below. `ptr` must be the same in every work-item. Taken once and reused by several
// copies, it saves the per-work-item address arithmetic of each message. Converged control flow
// only: take it, offset it and pass it to the copies with every work-item of the sub-group active,
// as for the sub-group block messages the copies issue.
CUTE_DEVICE uint64_t uniform_global_address(void const* ptr) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
  uint64_t base;
  asm("mov (M1_NM, 1) %0(0,0)<1> %1(0,0)<0;1,0>\n" : "=rw"(base) : "rw.u"(addr));
  return base;
#else
  CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
  return 0;
#endif
}

// As uniform_global_address, for a pointer to SLM (32-bit address).
CUTE_DEVICE uint32_t uniform_slm_address(void const* ptr) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  const uint32_t addr = cast_smem_ptr_to_uint(ptr);
  uint32_t base;
  asm("mov (M1_NM, 1) %0(0,0)<1> %1(0,0)<0;1,0>\n" : "=rw"(base) : "rw.u"(addr));
  return base;
#else
  CUTE_INVALID_CONTROL_PATH("Trying to use SLM block loads on non-Xe hardware");
  return 0;
#endif
}

} // end namespace intel

namespace detail {
// Block message data type for N elements of type T (scalar for N == 1).
template <class T, int N>
using xe_slm_block_t = conditional_t<N == 1, uint_bit_t<sizeof_bits_v<T>>,
                                     intel::vector_t<uint_bit_t<sizeof_bits_v<T>>, N>>;

// A 1D block moves Bytes contiguous bytes to or from consecutive registers; with 16 work-items,
// this register image is the striped layout of the *_BLOCK atoms. Its address (base + Offset) is
// Align aligned whatever Bytes (16 for SLM, 8 for global memory): the base is aligned so by its
// caller, so the immediate Offset must be a multiple of Align.
template <int Bytes>
constexpr bool xe_1d_block_size_valid =
    Bytes == 32 || Bytes == 64 || Bytes == 128 || Bytes == 256 || Bytes == 512;

template <int Bytes, int Offset, int Align>
constexpr bool xe_1d_block_offset_valid =
    xe_1d_block_size_valid<Bytes> && Offset % Align == 0;

template <int Bytes, int Offset, int Align>
constexpr void xe_1d_block_check() {
  static_assert(xe_1d_block_size_valid<Bytes>,
                "1D block copy: 32, 64, 128, 256 or 512 bytes per sub-group");
  static_assert(Offset % Align == 0,
                "1D block copy: Offset must keep the block address aligned "
                "(16 B on SLM, 8 B on global memory)");
}

constexpr int xe_slm_block_alignment = 16;
constexpr int xe_global_block_alignment = 8;
} // end namespace detail

// Subgroup block load from SLM: S is the SLM element (16 or 32 bits), D the per-work-item register
// block of N = sizeof(D) / sizeof(S) elements. Element v of work-item t is (&src)[v * sg_size + t].
// `src` is the block base, the same for every work-item of the subgroup; it must be in SLM and
// 16 B aligned, and all work-items of the subgroup must be active: copy(src, dst) takes the address
// from the first work-item, so it needs converged control flow. Call as Op::copy(base, regs) or
// cute::copy(Copy_Atom, src, dst) with a 1-element SLM tensor at the base; not for make_tiled_copy.
// Use instead of XE_1D_LDSM (per-work-item address, contiguous elements per work-item) when the
// subgroup reads one contiguous striped block: one scalar address, transposed block messages.
template <class S, class D = S>
struct XE_1D_LDSM_BLOCK {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(S) == 2 || sizeof(S) == 4, "SLM element must be 16 or 32 bits");
  CUTE_STATIC_ASSERT(sizeof(D) % sizeof(S) == 0, "dst failed to vectorize into registers");
  static constexpr int N = sizeof(D) / sizeof(S);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8 || (N == 16 && sizeof(S) == 2),
                     "register vector supports 1, 2, 4, 8 (16 for 16-bit elements)");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_& dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(S_) == sizeof(S));
      copy<0>(intel::uniform_slm_address(&src), dst);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use SLM block loads on non-Xe hardware");
    #endif
  }

  // The same block at SLM address `base` + Offset bytes; `base` is intel::uniform_slm_address of
  // a 16 B aligned block base, and Offset keeps it so. The message is issued for every
  // work-item, whatever the execution mask.
  template <int Offset, class D_>
  CUTE_DEVICE static void
  copy(uint32_t base, D_& dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(D_) == sizeof(D));
      constexpr int Bytes = intel::sg_size * sizeof(D);
      detail::xe_1d_block_check<Bytes, Offset, detail::xe_slm_block_alignment>();
      auto& dv = *reinterpret_cast<detail::xe_slm_block_t<S, N>*>(&dst);
      CUTE_XE_1D_BLOCK_LOAD_MESSAGE("", "slm", "a32", dv, base, Offset, Bytes);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use SLM block loads on non-Xe hardware");
    #endif
  }
};

// Subgroup block store to SLM: S is the per-work-item register block of N = sizeof(S) / sizeof(D)
// elements, D the SLM element (16 or 32 bits). Element v of work-item t goes to (&dst)[v * sg_size + t].
// Same requirements and call forms as XE_1D_LDSM_BLOCK. Use instead of XE_1D_STSM when the
// subgroup writes one contiguous striped block.
template <class S, class D = S>
struct XE_1D_STSM_BLOCK {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(D) == 2 || sizeof(D) == 4, "SLM element must be 16 or 32 bits");
  CUTE_STATIC_ASSERT(sizeof(S) % sizeof(D) == 0, "src failed to vectorize into registers");
  static constexpr int N = sizeof(S) / sizeof(D);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8 || (N == 16 && sizeof(D) == 2),
                     "register vector supports 1, 2, 4, 8 (16 for 16-bit elements)");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_& dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(D_) == sizeof(D));
      copy<0>(src, intel::uniform_slm_address(&dst));
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use SLM block stores on non-Xe hardware");
    #endif
  }

  // The same block at SLM address `base` + Offset bytes. See XE_1D_LDSM_BLOCK.
  template <int Offset, class S_>
  CUTE_DEVICE static void
  copy(S_ const& src, uint32_t base) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(S_) == sizeof(S));
      constexpr int Bytes = intel::sg_size * sizeof(S);
      detail::xe_1d_block_check<Bytes, Offset, detail::xe_slm_block_alignment>();
      auto const& sv = *reinterpret_cast<detail::xe_slm_block_t<D, N> const*>(&src);
      CUTE_XE_1D_BLOCK_STORE_MESSAGE("", "slm", "a32", sv, base, Offset, Bytes);
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use SLM block stores on non-Xe hardware");
    #endif
  }
};

// Subgroup block load from global memory, the striped layout of XE_1D_LDSM_BLOCK: S is the element
// (16 or 32 bits), D the per-work-item register block of N = sizeof(D) / sizeof(S) elements, element
// v of work-item t is (&src)[v * 16 + t]. Sub-groups of 16 work-items, 32 to 512 bytes per
// sub-group. `src` is the block base, the same for every work-item and 8 B aligned. CachePolicy as
// XE_LOAD_2D, so kDefault is .ca.ca.uc on Xe35 (XE_LOAD's kDefault is the hardware default). The
// message is issued for every work-item, whatever the execution mask; copy(src, dst) takes the
// address from the first work-item, so it needs converged control flow.
// XE_1D_LOAD_GLOBAL is the blocked layout instead (N contiguous elements per work-item).
template <class S, class D = S, XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kDefault>
struct XE_1D_LOAD_GLOBAL_BLOCK {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(S) == 2 || sizeof(S) == 4, "element must be 16 or 32 bits");
  CUTE_STATIC_ASSERT(sizeof(D) % sizeof(S) == 0, "dst failed to vectorize into registers");
  static constexpr int N = sizeof(D) / sizeof(S);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8 || (N == 16 && sizeof(S) == 2),
                     "register vector supports 1, 2, 4, 8 (16 for 16-bit elements)");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_& dst) {
    CUTE_STATIC_ASSERT(sizeof(S_) == sizeof(S));
    copy<0>(intel::uniform_global_address(&src), dst);
  }

  // The block at `base` + Offset bytes; `base` is intel::uniform_global_address of the block base,
  // and Offset keeps it 8 B aligned.
  template <int Offset, class D_>
  CUTE_DEVICE static void
  copy(uint64_t base, D_& dst) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(D_) == sizeof(D));
      constexpr int Bytes = intel::sg_size * sizeof(D);
      detail::xe_1d_block_check<Bytes, Offset, detail::xe_global_block_alignment>();
      auto& dv = *reinterpret_cast<detail::xe_slm_block_t<S, N>*>(&dst);
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE,
                                  CUTE_XE_1D_BLOCK_LOAD_MESSAGE, "ugm", "a64", dv, base,
                                  Offset, Bytes)
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }

  // Prefetch of the block at `src` into the cache, with this atom's cache policy; no registers.
  template <class S_>
  CUTE_DEVICE static void
  prefetch(S_ const& src) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      constexpr int Bytes = intel::sg_size * sizeof(D);
      detail::xe_1d_block_check<Bytes, 0, detail::xe_global_block_alignment>();
      const uint64_t base = intel::uniform_global_address(&src);
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE,
                                  CUTE_XE_1D_BLOCK_PREFETCH_MESSAGE, base, Bytes)
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block loads on non-Xe hardware");
    #endif
  }
};

// Subgroup block store to global memory, the striped layout of XE_1D_STSM_BLOCK: S is the
// per-work-item register block of N = sizeof(S) / sizeof(D) elements, D the element (16 or 32 bits).
// Same requirements and call forms as XE_1D_LOAD_GLOBAL_BLOCK; CachePolicy as XE_STORE_2D.
template <class S, class D = S, XeStoreCachePolicy CachePolicy = XeStoreCachePolicy::kDefault>
struct XE_1D_STORE_GLOBAL_BLOCK {
  using SRegisters = S[1];
  using DRegisters = D[1];

  CUTE_STATIC_ASSERT(sizeof(D) == 2 || sizeof(D) == 4, "element must be 16 or 32 bits");
  CUTE_STATIC_ASSERT(sizeof(S) % sizeof(D) == 0, "src failed to vectorize into registers");
  static constexpr int N = sizeof(S) / sizeof(D);
  CUTE_STATIC_ASSERT(N == 1 || N == 2 || N == 4 || N == 8 || (N == 16 && sizeof(D) == 2),
                     "register vector supports 1, 2, 4, 8 (16 for 16-bit elements)");

  template <class S_, class D_>
  CUTE_HOST_DEVICE static void
  copy(S_ const& src, D_& dst) {
    CUTE_STATIC_ASSERT(sizeof(D_) == sizeof(D));
    copy<0>(src, intel::uniform_global_address(&dst));
  }

  // The block at `base` + Offset bytes; `base` is intel::uniform_global_address of the block base.
  template <int Offset, class S_>
  CUTE_DEVICE static void
  copy(S_ const& src, uint64_t base) {
    #if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
      CUTE_STATIC_ASSERT(sizeof(S_) == sizeof(S));
      constexpr int Bytes = intel::sg_size * sizeof(S);
      detail::xe_1d_block_check<Bytes, Offset, detail::xe_global_block_alignment>();
      auto const& sv = *reinterpret_cast<detail::xe_slm_block_t<D, N> const*>(&src);
      CUTE_XE_STORE_CACHE_DISPATCH(CachePolicy, CUTE_XE_1D_BLOCK_STORE_MESSAGE, "ugm", "a64", sv, base,
                                   Offset, Bytes)
    #else
      CUTE_INVALID_CONTROL_PATH("Trying to use block stores on non-Xe hardware");
    #endif
  }
};

#include <cute/arch/copy_xe_message_macros_undef.hpp>

} // end namespace cute
