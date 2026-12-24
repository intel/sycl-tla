/***************************************************************************************************
* Copyright (C) 2025 Intel Corporation, All rights reserved.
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

#include <type_traits>

#include "cute/numeric/int.hpp"

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
#define CUTE_ARCH_COPY_XE_ENABLED
#endif

#include "cute/arch/copy_xe_message_macros.hpp"

namespace cute {

// Xe 2D copy atoms.
//       Bits: bits per element in underlying memory operation.
//     Height: number of elements in the gmem-strided matrix dimension
//      Width: number of elements in the gmem-contiguous matrix dimension
// BlockWidth: blocking factor (in registers) for the width dimension.
//
// For a row-major-in-memory matrix:
//    height = #rows, width = #columns.
//
// For a column-major-in-memory matrix:
//    height = #columns, width = #rows.

/* Base class for 2D copy ops, to support common queries */
template <int Bits, int Height, int Width, int Count = 1, bool Transpose = false>
struct XE_Copy_Op_2D_Base
{
  static_assert(Height <= 32, "Height exceeds hardware limits");
  static_assert(Bits * Width <= 8 * 64, "Total width exceeds hardware limits");
  static_assert(Bits * Count <= 64 && Count <= 4 && Count != 3, "Unsupported block count");
  static_assert(Bits == 8 || Bits == 16 || Bits == 32 || Bits == 64, "Unsupported data size");

  static constexpr int CopyBits = Bits;
  static constexpr int AtomWidth = Width;
  static constexpr int AtomHeight = Height;
  static constexpr int BlockCount = Count;
  static constexpr bool Transposing = Transpose;
};

template <int Bits, int Height, int Width, int BlockWidth = 0 /* unused */>
struct XE_PREFETCH_2D;


/* Cache controls of a block 2D load, as L1.L2.L3 (the message's three LSC cache fields).
 * kDefault is the historical behaviour: .ca.ca.uc on Xe35, the hardware default
 * elsewhere. A non-default policy emits its suffix on every target. */
enum class XeLoadCachePolicy {
  kDefault,
  kCA_CA_UC,
  kCA_UC_UC,   // cached in L1 only: no L2 allocation
  kUC_CA_UC,
  kUC_UC_UC,
  kST_CA_UC,
  kST_UC_UC,
  kCA_CA_CA,   // cached at every level, L3 included
  kST_CA_CA
};

// The load ops take one of two call forms, both ending in the same message:
//   copy(payload, dst)          the block at the payload's block origin, as Copy_Traits issues it;
//   copy<X, Y>(payload, dst)    the block at the static element offset (X, Y) from that origin.
// X and Y are message immediates, so a payload set up once (e.g. outside a loop) addresses many
// blocks with no payload update. The offset form is issued whatever the execution mask: the
// payload is the same in every work-item and the load must not depend on lane 0 being active.
// The offset form needs Xe20 or later: on PVC a non-zero immediate offset reads no data.
template <int Bits, int Height, int Width, int BlockWidth = Width,
          XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kDefault>
struct XE_LOAD_2D : XE_Copy_Op_2D_Base<Bits, Height, Width, Width/BlockWidth>
{
  static constexpr XeLoadCachePolicy LoadCachePolicy = CachePolicy;

  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<0, 0, false>(payload, dst);
  }

  template <int X, int Y, typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<X, Y, true>(payload, dst);
  }

  using PREFETCH = XE_PREFETCH_2D<Bits, Height, Width>;

private:
  template <int X, int Y, bool Unmasked, typename V>
  CUTE_HOST_DEVICE static void message_(const int *payload, V &dv) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    if constexpr (Unmasked) {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1_NM", "%4.%5x%6x%7nn", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width/BlockWidth), "P"(BlockWidth), "P"(Height))
    } else {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1", "%4.%5x%6x%7nn", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width/BlockWidth), "P"(BlockWidth), "P"(Height))
    }
#endif
  }

  template <int X, int Y, bool Unmasked, typename T>
  CUTE_HOST_DEVICE static void copy_block_(const int *payload, T *dst) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    constexpr auto bits_per_grf = 64 * 8;
    constexpr auto block_bits = Bits * BlockWidth * Height;
    constexpr auto aligned_block_bits = cute::ceil_div(block_bits, bits_per_grf) * bits_per_grf;
    constexpr auto grf_aligned_bits = aligned_block_bits * (Width / BlockWidth);
    using StorageType = int_byte_t<bits_to_bytes(sizeof_bits_v<T>)>;
    static_assert(block_bits % (sg_size * sizeof_bits_v<StorageType>) == 0,
                  "Each block must contain a whole number of elements per lane");
    if constexpr (block_bits == aligned_block_bits) {
      auto &dv = *reinterpret_cast<storage_vector_t<T, grf_aligned_bits / sg_size>*>(dst);
      message_<X, Y, Unmasked>(payload, dv);
    } else {
      storage_vector_t<T, grf_aligned_bits / sg_size> dv;
      message_<X, Y, Unmasked>(payload, dv);
      constexpr auto block_elements = block_bits / (sg_size * sizeof_bits_v<StorageType>);
      constexpr auto aligned_block_elements = aligned_block_bits / (sg_size * sizeof_bits_v<StorageType>);
      auto *packed_dst = reinterpret_cast<StorageType *>(dst);
      CUTE_UNROLL
      for (int block = 0; block < Width / BlockWidth; ++block) {
        CUTE_UNROLL
        for (int element = 0; element < block_elements; ++element) {
          packed_dst[block * block_elements + element] = dv[block * aligned_block_elements + element];
        }
      }
    }
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
};

// Call forms as XE_LOAD_2D.
template <int Bits, int Height, int Width, int BlockWidth = Width,
          XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kDefault>
struct XE_LOAD_2D_VNNI : XE_Copy_Op_2D_Base<Bits, Height, Width, Width/BlockWidth>
{
  static_assert(Bits == 8 || Bits == 16, "Unsupported data size");
  static constexpr XeLoadCachePolicy LoadCachePolicy = CachePolicy;

  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<0, 0, false>(payload, dst);
  }

  template <int X, int Y, typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<X, Y, true>(payload, dst);
  }

  using PREFETCH = XE_PREFETCH_2D<Bits, Height, Width>;

private:
  template <int X, int Y, bool Unmasked, typename T>
  CUTE_HOST_DEVICE static void copy_block_(const int *payload, T *dst) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    auto &dv = *reinterpret_cast<storage_vector_t<T, Width * Height * Bits / sg_size>*>(dst);
    if constexpr (Unmasked) {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1_NM", "%4.%5x%6x%7nt", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width/BlockWidth), "P"(BlockWidth), "P"(Height))
    } else {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1", "%4.%5x%6x%7nt", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width/BlockWidth), "P"(BlockWidth), "P"(Height))
    }
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
};

// Call forms as XE_LOAD_2D.
template <int Bits, int Height, int Width,
          XeLoadCachePolicy CachePolicy = XeLoadCachePolicy::kDefault>
struct XE_LOAD_2D_TRANSPOSE : XE_Copy_Op_2D_Base<Bits, Height, Width, 1, true>
{
  static_assert(Bits == 32 || Bits == 64, "Unsupported data size");
  static constexpr XeLoadCachePolicy LoadCachePolicy = CachePolicy;
#if (SYCL_INTEL_TARGET == 35)
  static_assert((Bits == 32 && Width <= 16) || (Bits == 64 && Width <= 8),
                "Width exceeds hardware limits");
  static_assert(Bits != 64 || (Height == 8 && Width <= 8), "Unsupported D64 transpose block size");
#else
  static_assert(Width <= 8, "Width exceeds hardware limits");
  static_assert(Bits != 64 || (Height == 8 && Width <= 4), "Unsupported D64 transpose block size");
#endif

  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<0, 0, false>(payload, dst);
  }

  template <int X, int Y, typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, T *dst) {
    copy_block_<X, Y, true>(payload, dst);
  }

  using PREFETCH = XE_PREFETCH_2D<Bits, Height, Width>;

private:
  template <int X, int Y, bool Unmasked, typename T>
  CUTE_HOST_DEVICE static void copy_block_(const int *payload, T *dst) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    auto &dv = *reinterpret_cast<storage_vector_t<T, Width * Height * Bits / sg_size>*>(dst);
    if constexpr (Unmasked) {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1_NM", "%4.%5x%6tn", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width), "P"(Height))
    } else {
      CUTE_XE_LOAD_CACHE_DISPATCH(CachePolicy, CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE, CUTE_XE_LOAD_2D_MESSAGE,
                                  "M1", "%4.%5x%6tn", dv, payload, X, Y,
                                  "P"(Bits), "P"(Width), "P"(Height))
    }
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
};

template <int Bits, int Height, int Width, int>
struct XE_PREFETCH_2D : XE_Copy_Op_2D_Base<Bits, Height, Width>
{
  CUTE_HOST_DEVICE static void copy(const int *payload) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
#if (SYCL_INTEL_TARGET == 35)
    asm (
      "lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(0,0)]"
        :: "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height)
    );
#else
    asm (
      "lsc_load_block2d.ugm.ca.ca (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(0,0)]"
        :: "rw.u"(payload), "P"(Bits), "P"(Width), "P"(Height)
    );
#endif
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }

  using PREFETCH = XE_PREFETCH_2D;
};

enum class XeStoreCachePolicy {
  kDefault,
  kUC_UC_UC,
  kUC_UC_WB,
  kUC_WB_UC,
  kUC_WB_WB,
  kWT_UC_UC,
  kWT_UC_WB,
  kWT_WB_UC,
  kWT_WB_WB,
  kWB_UC_UC,
  kWB_UC_WB,
  kWB_WB_UC,
  kST_UC_UC,
  kST_UC_WB,
  kST_WB_UC
};

CUTE_HOST_DEVICE
constexpr char const*
to_string(XeStoreCachePolicy policy) {
  switch (policy) {
    case XeStoreCachePolicy::kDefault:  return "Default";
    case XeStoreCachePolicy::kUC_UC_UC: return "UC_UC_UC";
    case XeStoreCachePolicy::kUC_UC_WB: return "UC_UC_WB";
    case XeStoreCachePolicy::kUC_WB_UC: return "UC_WB_UC";
    case XeStoreCachePolicy::kUC_WB_WB: return "UC_WB_WB";
    case XeStoreCachePolicy::kWT_UC_UC: return "WT_UC_UC";
    case XeStoreCachePolicy::kWT_UC_WB: return "WT_UC_WB";
    case XeStoreCachePolicy::kWT_WB_UC: return "WT_WB_UC";
    case XeStoreCachePolicy::kWT_WB_WB: return "WT_WB_WB";
    case XeStoreCachePolicy::kWB_UC_UC: return "WB_UC_UC";
    case XeStoreCachePolicy::kWB_UC_WB: return "WB_UC_WB";
    case XeStoreCachePolicy::kWB_WB_UC: return "WB_WB_UC";
    case XeStoreCachePolicy::kST_UC_UC: return "ST_UC_UC";
    case XeStoreCachePolicy::kST_UC_WB: return "ST_UC_WB";
    case XeStoreCachePolicy::kST_WB_UC: return "ST_WB_UC";
  }
  return "Unknown";
}

template <typename T>
struct is_xe_store_cache : std::false_type {};

template <XeStoreCachePolicy P>
struct is_xe_store_cache<C<P>> : std::true_type {};

template <typename T>
constexpr bool is_xe_store_cache_v = is_xe_store_cache<T>::value;

template <auto>
constexpr bool dependent_false_v = false;

// SrcBits: the bits per value of the source register block. SrcBits == Bits stores a register
// fragment of the stored values; SrcBits > Bits stores the Bits-wide block held in the leading
// registers of a SrcBits-wide block of the same shape (e.g. a 16-bit block written over the
// registers of a 32-bit one), without copying it into a fragment first.
template <int Bits, int Height, int Width, XeStoreCachePolicy CachePolicy = XeStoreCachePolicy::kDefault,
          int SrcBits = Bits>
struct XE_STORE_2D : XE_Copy_Op_2D_Base<Bits, Height, Width>
{
  static_assert(Height <= 8, "Height exceeds hardware limits");
  static_assert(SrcBits == Bits || (SrcBits > Bits && SrcBits % Bits == 0 &&
                                    Width * Height * Bits % 32 == 0),
                "SrcBits must be Bits or a multiple of it, over whole dwords");
  static constexpr XeStoreCachePolicy StoreCachePolicy = CachePolicy;
  static constexpr int StoreSrcBits = SrcBits;

  template <typename T>
  CUTE_HOST_DEVICE static void copy(const int *payload, const T *src) {
#ifdef CUTE_ARCH_COPY_XE_ENABLED
    using namespace intel;
    if constexpr (SrcBits == Bits) {
      auto &sv = *reinterpret_cast<const storage_vector_t<T, Width * Height * Bits / sg_size>*>(src);
      CUTE_XE_STORE_CACHE_DISPATCH(CachePolicy, CUTE_XE_STORE_2D_MESSAGE, sv, payload, Bits, Width, Height)
    } else {
      static_assert(sizeof_bits_v<T> == SrcBits, "source registers hold SrcBits-wide values");
      auto &av = *reinterpret_cast<const vector_t<T, Width * Height / sg_size>*>(src);
      CUTE_XE_STORE_CACHE_DISPATCH(CachePolicy, CUTE_XE_STORE_2D_LEADING_MESSAGE, av, payload, Bits, Width,
                                   Height, Width * Height * Bits / 32)
    }
#else
    CUTE_INVALID_CONTROL_PATH("Cannot use Xe block 2D copy atom on non-Xe hardware");
#endif
  }
};

// The same store op reading a SrcBits-wide source block (see XE_STORE_2D).
template <class StoreOp, int SrcBits>
struct xe_store_with_src_bits;

template <int Bits, int Height, int Width, XeStoreCachePolicy P, int S0, int SrcBits>
struct xe_store_with_src_bits<XE_STORE_2D<Bits, Height, Width, P, S0>, SrcBits> {
  using type = XE_STORE_2D<Bits, Height, Width, P, SrcBits>;
};

template <class StoreOp, int SrcBits>
using xe_store_with_src_bits_t = typename xe_store_with_src_bits<StoreOp, SrcBits>::type;

#include "cute/arch/copy_xe_message_macros_undef.hpp"

} // end namespace cute
