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

#include <cute/tensor.hpp>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <thread>
#include <vector>

// Xe utility helpers: host- and device-side helpers specific to Intel Xe GPUs that
// belong to no single copy or MMA atom. Add further Xe helpers here.
//
// Contents:
//   * is_cri_sku1: host query for the CRI SKU1 card (device id 0x674c).
//   * xe_grf_request<N>: the kernel property that requests N GRF per thread.
//   * XeVnniPack / xe_vnni_pack: the Xe3 (CRI) VNNI pack (host and device), below.
//
// ---------------------------------------------------------------------------------------
// Xe3 (CRI) VNNI pack: stores a DPAS B operand as the DPAS B register image, so a
// kernel can load it with plain (non-VNNI, non-transpose) d32 block 2D messages
// that land directly in the MMA B fragment, with no register reorder.
//
// A DPAS B atom is 8 registers x 16 N lanes of dwords. Each dword holds
// kPack = 32/Bits consecutive K of one N (VNNI order: lowest K in the lowest bits),
// so an atom spans kAtomK = 8*kPack K (64 fp4, 32 fp8, 16 bf16). The packed image
// is
//   [K/(G*kAtomK)][N/16][G atoms][8 K-dwords][16 N lanes]   (dwords)
// i.e. every 64 B row is one DPAS B register, and the G (AtomGroup) K atoms of one
// 16-wide N block are stored back to back. G = 1 is [K atom][N block][8][16]; a
// larger G makes one subgroup's (N slice, K group) a single contiguous run, which
// helps when an atom alone is a short message (bf16, 16 K per atom).
//
// The packed format is a CuTe layout, (N, K) -> element offset (XeVnniPack::layout),
// so packing is a copy into that layout from a source of any layout (N- or
// K-contiguous, RRR or RCR, batched or not), and a loader can address the same
// image through the same layout's row units (XeVnniPack::row_layout / row).
//
// A K that is not whole atom groups (a K tail) is packed as if zero-padded to
// XeVnniPack::padded_k(K): the pack writes zeros past K, so a loader's last K group
// reads those zeros. The extents of the image (layout, row_layout, rows) take a K of
// whole atom groups: padded_k(K) for a K tail, K itself otherwise.

namespace cute {

namespace detail {

#if (SYCL_INTEL_TARGET == 35)
inline constexpr bool xe3_target = true;
#else
inline constexpr bool xe3_target = false;
#endif

// Dependent on Bits, so the target check fires on use rather than on include.
template <int Bits>
inline constexpr bool xe_vnni_pack_target = xe3_target && Bits > 0;

} // end namespace detail

// Whether the device of `queue` is the CRI SKU1 card (device id 0x674c).
inline bool is_cri_sku1(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return dev.has(sycl::aspect::ext_intel_device_id) &&
         dev.get_info<sycl::ext::intel::info::device::device_id>() == 0x674c;
}

// The kernel property that requests GrfSize GRF per thread. DPC++ lowers grf_size<N> only
// for 128 and 256 and drops grf_size<512> without a diagnostic; maximum_registers<512>
// reaches IGC. 512 GRF exists on Xe3p (CRI) only: guard the request on other targets.
template <int GrfSize>
constexpr auto xe_grf_request() {
  namespace intelex = sycl::ext::intel::experimental;
  if constexpr (GrfSize == 512)
    return intelex::maximum_registers<512>;
  else
    return intelex::grf_size<GrfSize>;
}

template <int Bits, int AtomGroup = 1>
struct XeVnniPack
{
  static_assert(detail::xe_vnni_pack_target<Bits>,
                "XeVnniPack: the DPAS B register image is Xe3 (SYCL_INTEL_TARGET == 35) only; other targets have no prepacked B path");
  static_assert(Bits == 4 || Bits == 8 || Bits == 16, "XeVnniPack: 4-, 8- or 16-bit elements");
  static_assert(AtomGroup >= 1, "XeVnniPack: AtomGroup must be positive");

  static constexpr int kBits        = Bits;
  static constexpr int kPack        = 32 / Bits;                 // K per dword
  static constexpr int kLanes       = 16;                        // N per register (one per work-item)
  static constexpr int kRowsPerAtom = 8;                         // K-dwords per atom (systolic depth)
  static constexpr int kAtomK       = kRowsPerAtom * kPack;      // K per DPAS atom
  static constexpr int kAtomGroup   = AtomGroup;
  static constexpr int kGroupK      = kAtomK * AtomGroup;        // K per stored atom group
  static constexpr int kRowBytes    = 64;                        // one DPAS B register
  static constexpr int kRowElements = kLanes * kPack;            // elements per row
  // Elements of one 16-wide N block of one K group: G atoms x 8 rows.
  static constexpr int kBlockElements = AtomGroup * kRowsPerAtom * kRowElements;

  // An N x K matrix packs when N is whole 16-lane blocks; any K > 0 packs (a K tail
  // as zeros up to padded_k).
  CUTE_HOST_DEVICE static constexpr bool
  can_pack(int n, int k) {
    return n > 0 && k > 0 && n % kLanes == 0;
  }

  // K rounded up to whole atom groups: the K extent of the packed image of an N x K
  // matrix, zeros past k. padded_k(k) == k when k % kGroupK == 0.
  CUTE_HOST_DEVICE static constexpr int
  padded_k(int k) {
    return (k + kGroupK - 1) / kGroupK * kGroupK;
  }

  // Packed image of one N x K matrix, in 64 B rows (the block 2D surface height).
  // Here and in layout / row_layout, k is whole atom groups (padded_k for a K tail).
  CUTE_HOST_DEVICE static constexpr int64_t
  rows(int n, int k) {
    return int64_t(n) * k / kRowElements;
  }

  // Bytes of the packed image of l N x K matrices, any K (a K tail counts its zero
  // padding up to padded_k): the size a pack's dst must have.
  CUTE_HOST_DEVICE static constexpr int64_t
  bytes(int n, int k, int l = 1) {
    return int64_t(l) * rows(n, padded_k(k)) * kRowBytes;
  }

  // (N, K) -> element offset:
  //   N: (16, N/16)               : (kPack, kBlockElements)
  //   K: (kPack, 8, G, K/(G*kAtomK)) : (1, kRowElements, 8*kRowElements, kBlockElements*N/16)
  CUTE_HOST_DEVICE static constexpr auto
  layout(int n, int k) {
    return make_layout(n_mode(n), k_mode(n, k));
  }

  // (N, K, L) -> element offset: L packed N x K matrices back to back.
  CUTE_HOST_DEVICE static constexpr auto
  layout(int n, int k, int l) {
    return make_layout(n_mode(n), k_mode(n, k), make_layout(l, int64_t(n) * k));
  }

  // (N block, (atom in group, K group)) -> first of the 8 rows (64 B, one DPAS B
  // register each) holding that atom: the N-block and atom modes of layout(), in row
  // units (every stride there is a whole number of rows).
  //   N block: (N/16)                 : (G*8)
  //   atom:    (G, K/(G*kAtomK))      : (8, G*8*N/16)
  // The rows of one K group are [N block][G atoms][8], so N block b's whole K group g
  // is rows [row(b, g), row(b, g) + G*8).
  CUTE_HOST_DEVICE static constexpr auto
  row_layout(int n, int k) {
    constexpr int kBlockRows = kBlockElements / kRowElements;
    const int n_blocks = n / kLanes;
    return make_layout(make_layout(n_blocks, Int<kBlockRows>{}),
                       make_layout(make_shape (Int<AtomGroup>{},     k / kGroupK),
                                   make_stride(Int<kRowsPerAtom>{}, kBlockRows * n_blocks)));
  }

  // First row of atom atom_in_group of K group k_group, N block n_block. Takes the
  // group coordinates directly, so a kernel's hot loop does one multiply-add and no
  // division.
  template <class RowLayout>
  CUTE_HOST_DEVICE static constexpr int
  row(RowLayout const& rows, int n_block, int k_group, int atom_in_group = 0) {
    return int(rows(make_coord(n_block, make_coord(atom_in_group, k_group))));
  }

private:
  CUTE_HOST_DEVICE static constexpr auto
  n_mode(int n) {
    return make_layout(make_shape (Int<kLanes>{}, n / kLanes),
                       make_stride(Int<kPack>{},  Int<kBlockElements>{}));
  }

  CUTE_HOST_DEVICE static constexpr auto
  k_mode(int n, int k) {
    return make_layout(make_shape (Int<kPack>{}, Int<kRowsPerAtom>{}, Int<AtomGroup>{}, k / kGroupK),
                       make_stride(_1{}, Int<kRowElements>{}, Int<kRowsPerAtom * kRowElements>{},
                                   kBlockElements * (n / kLanes)));
  }
};

namespace detail {

// Raw bits of one element, in the low Bits of a dword.
template <class T>
CUTE_HOST_DEVICE uint32_t
xe_element_bits(T const& value) {
  constexpr int Bits = sizeof_bits_v<T>;
  if constexpr (Bits == 4) {
    uint8_t byte;
    std::memcpy(&byte, &value, 1);
    return byte & 0xFu;
  } else {
    uint_bit_t<Bits> bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  }
}

// One dword of the packed image: kPack consecutive K of one N, lowest K in the
// lowest bits, stored where the XeVnniPack layout puts (lane, nb; r, g, kg; li).
// K at or past k (the source's K, a K tail's padding) packs as zero bits. The host
// and the device packs both go through this, so they agree bit for bit.
template <class Pack, class SrcTensor, class PackedLayout>
CUTE_HOST_DEVICE void
xe_vnni_pack_word(SrcTensor const& src, PackedLayout const& packed, uint32_t* words,
                  int k, int lane, int nb, int r, int g, int kg, int li) {
  using Element = remove_cv_t<typename SrcTensor::value_type>;
  const int ni = nb * Pack::kLanes + lane;
  const int k0 = ((kg * Pack::kAtomGroup + g) * Pack::kRowsPerAtom + r) * Pack::kPack;
  uint32_t word = 0;
  for (int p = 0; p < Pack::kPack && k0 + p < k; ++p) {
    if constexpr (decltype(rank(src.layout()))::value == 3)
      word |= xe_element_bits(Element(src(ni, k0 + p, li))) << (p * Pack::kBits);
    else
      word |= xe_element_bits(Element(src(ni, k0 + p))) << (p * Pack::kBits);
  }
  auto coord = make_coord(make_coord(lane, nb), make_coord(_0{}, r, g, kg), li);
  words[packed(coord) / Pack::kPack] = word;
}

template <int AtomGroup, class Engine, class SrcLayout>
class XeVnniPackKernel;

} // end namespace detail

// Packs src, an (N, K) or (N, K, L) tensor with any layout, into dst in the
// XeVnniPack<bits, AtomGroup> layout (XeVnniPack::bytes(N, K, L) bytes, 4-byte
// aligned; dst_bytes is dst's size). Sub-byte sources are read through CuTe's subbyte
// iterator, so src may be any view CuTe can index. Host memory; the (L, K group) slabs
// are spread over the hardware threads. Returns false, writing nothing, when N x K
// cannot be packed (XeVnniPack::can_pack) or dst_bytes is smaller than the image.
template <int AtomGroup = 1, class Engine, class SrcLayout>
[[nodiscard]] inline bool
xe_vnni_pack(Tensor<Engine, SrcLayout> const& src, void* dst, std::size_t dst_bytes)
{
  using Element = remove_cv_t<typename Engine::value_type>;
  using Pack    = XeVnniPack<sizeof_bits_v<Element>, AtomGroup>;
  constexpr int R = SrcLayout::rank;
  static_assert(R == 2 || R == 3, "xe_vnni_pack: src must be (N, K) or (N, K, L)");

  const int n = int(size<0>(src));
  const int k = int(size<1>(src));
  int l = 1;
  if constexpr (R == 3) l = int(size<2>(src));
  if (!Pack::can_pack(n, k) || dst_bytes < std::size_t(Pack::bytes(n, k, l))) return false;

  // The image's K: whole atom groups, zeros past k.
  const int padded_k    = Pack::padded_k(k);
  auto const packed     = Pack::layout(n, padded_k, l);
  const int n_blocks    = n / Pack::kLanes;
  const int k_groups    = padded_k / Pack::kGroupK;
  const int64_t slabs   = int64_t(l) * k_groups;
  uint32_t* const words = static_cast<uint32_t*>(dst);

  // One slab: K group kg of matrix li, all N blocks.
  auto pack_slab = [&](int64_t slab) {
    const int li = int(slab / k_groups);
    const int kg = int(slab % k_groups);
    for (int nb = 0; nb < n_blocks; ++nb)
      for (int g = 0; g < AtomGroup; ++g)
        for (int r = 0; r < Pack::kRowsPerAtom; ++r)
          for (int lane = 0; lane < Pack::kLanes; ++lane)
            detail::xe_vnni_pack_word<Pack>(src, packed, words, k, lane, nb, r, g, kg, li);
  };

  const int64_t threads = std::max<int64_t>(1, std::min<int64_t>(
      slabs, int64_t(std::thread::hardware_concurrency())));
  const int64_t per_thread = (slabs + threads - 1) / threads;
  std::vector<std::thread> pool;
  for (int64_t t = 0; t < threads; ++t) {
    const int64_t begin = t * per_thread;
    const int64_t end   = std::min(slabs, begin + per_thread);
    if (begin < end)
      pool.emplace_back([&pack_slab, begin, end] {
        for (int64_t slab = begin; slab < end; ++slab) pack_slab(slab);
      });
  }
  for (auto& thread : pool) thread.join();
  return true;
}

// The same pack on the device: src (a view of device memory, any layout) packs into
// the device buffer dst of dst_bytes bytes, one work-item per packed dword. The
// kernel is submitted to queue and not waited for; order later work on queue (an
// in-order queue does) or wait on the returned event. Returns an empty optional,
// submitting nothing, when N x K cannot be packed or dst_bytes is smaller than the
// image (XeVnniPack::bytes). The image is bit-identical to the host pack's.
template <int AtomGroup = 1, class Engine, class SrcLayout>
[[nodiscard]] inline std::optional<sycl::event>
xe_vnni_pack(sycl::queue& queue, Tensor<Engine, SrcLayout> const& src, void* dst,
             std::size_t dst_bytes)
{
  using Element = remove_cv_t<typename Engine::value_type>;
  using Pack    = XeVnniPack<sizeof_bits_v<Element>, AtomGroup>;
  constexpr int R = SrcLayout::rank;
  static_assert(R == 2 || R == 3, "xe_vnni_pack: src must be (N, K) or (N, K, L)");

  const int n = int(size<0>(src));
  const int k = int(size<1>(src));
  int l = 1;
  if constexpr (R == 3) l = int(size<2>(src));
  if (!Pack::can_pack(n, k) || dst_bytes < std::size_t(Pack::bytes(n, k, l))) return std::nullopt;

  // The image's K: whole atom groups, zeros past k.
  const int padded_k    = Pack::padded_k(k);
  auto const packed     = Pack::layout(n, padded_k, l);
  const int n_blocks    = n / Pack::kLanes;
  const int k_groups    = padded_k / Pack::kGroupK;
  const int64_t dwords  = int64_t(l) * k_groups * n_blocks * AtomGroup * Pack::kRowsPerAtom * Pack::kLanes;
  uint32_t* const words = static_cast<uint32_t*>(dst);
  // A launch range must fit in an int (DPC++'s default -fsycl-id-queries-range=int), so
  // past 2^30 dwords each work-item packs every launch-th dword (e.g. 512 8-bit
  // 2048 x 8192 matrices are 2^31 dwords).
  const int64_t launch  = std::min<int64_t>(dwords, int64_t(1) << 30);

  return queue.parallel_for<detail::XeVnniPackKernel<AtomGroup, Engine, SrcLayout>>(
      sycl::range<1>(size_t(launch)), [=](sycl::id<1> id) {
        for (int64_t dword = int64_t(id[0]); dword < dwords; dword += launch) {
          int64_t i = dword;
          const int lane = int(i % Pack::kLanes);     i /= Pack::kLanes;
          const int r    = int(i % Pack::kRowsPerAtom); i /= Pack::kRowsPerAtom;
          const int g    = int(i % AtomGroup);        i /= AtomGroup;
          const int nb   = int(i % n_blocks);         i /= n_blocks;
          const int kg   = int(i % k_groups);         i /= k_groups;
          detail::xe_vnni_pack_word<Pack>(src, packed, words, k, lane, nb, r, g, kg, int(i));
        }
      });
}

} // end namespace cute
