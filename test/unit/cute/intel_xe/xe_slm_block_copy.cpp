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

// Subgroup block load/store on SLM (XE_1D_LDSM_BLOCK / XE_1D_STSM_BLOCK): element v of
// work-item t is SLM element base + v * sg_size + t, through Op::copy, through cute::copy and through
// the immediate-offset form from one uniform base.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "cutlass_unit_test.h"
#include "utils.hpp"

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class SlmBlockName;
template <class...> class SlmBlockOffsetName;

namespace {

constexpr int kSgSize = intel::sg_size;
constexpr int kMaxN = 16;
// SLM buffer and default block base offset, in bytes: the base is 16 B aligned and nonzero, with
// canary elements before the block and after it. Not 64 B aligned: the 512-byte blocks too need
// only 16 B.
constexpr int kSlmBytes = 768;
constexpr int kBaseBytes = 48;

template <class S>
constexpr int kSlmElems = kSlmBytes / sizeof(S);
static_assert(kBaseBytes % 16 == 0 && kBaseBytes % 64 != 0);
static_assert(kBaseBytes + 512 < kSlmBytes);

// The block base must be 16 B aligned, so the buffer is too.
struct alignas(16) SlmLine { uint8_t bytes[16]; };
static_assert(kSlmBytes % sizeof(SlmLine) == 0);

// The block address alignment rule: 16 B, whatever the block size.
constexpr int kAlign = cute::detail::xe_slm_block_alignment;
static_assert(!cute::detail::xe_1d_block_offset_valid<64, 4, kAlign>);
static_assert(!cute::detail::xe_1d_block_offset_valid<64, 8, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<64, 16, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<32, 16, kAlign>);
static_assert(!cute::detail::xe_1d_block_offset_valid<512, 8, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<512, 16, kAlign>);
static_assert(!cute::detail::xe_1d_block_offset_valid<48, 0, kAlign>);

template <class S>
S slm_value(int i) { return S(0x1000 + i); }
template <class S>
S register_value(int t, int v) { return S(0x8000 + t * kMaxN + v); }

template <class S, int N>
using LoadOp = XE_1D_LDSM_BLOCK<S, cute::array<S, N>>;
template <class S, int N>
using StoreOp = XE_1D_STSM_BLOCK<cute::array<S, N>, S>;

template <class S, int N>
constexpr int kBlockBytes = kSgSize * N * int(sizeof(S));
// The default block base of N elements of S per work-item, in elements.
template <class S, int N>
constexpr int kBase = kBaseBytes / int(sizeof(S));

// kStore: store register_value to the block, else load the block to out. kAtom: through
// cute::copy with a 1-element SLM tensor at the base, else Op::copy.
template <class S, int N, bool kStore, bool kAtom>
void slm_block_kernel(S const* in, S* out) {
  int lane = int(sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_local_id(0));
  auto group = sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_group();
  S* slm = reinterpret_cast<S*>(compat::local_mem<SlmLine[kSlmBytes / sizeof(SlmLine)]>());
  for (int i = lane; i < kSlmElems<S>; i += kSgSize) {
    slm[i] = in[i];
  }
  sycl::group_barrier(group);

  constexpr int base = kBase<S, N>;
  cute::array<S, N> regs;
  Tensor smem = make_tensor(make_smem_ptr(&slm[base]), make_layout(_1{}));
  Tensor rmem = make_tensor(make_rmem_ptr(regs.data()), make_layout(Int<N>{}));
  if constexpr (kStore) {
    CUTE_UNROLL
    for (int v = 0; v < N; ++v) {
      regs[v] = register_value<S>(lane, v);
    }
    if constexpr (kAtom) {
      copy(Copy_Atom<Copy_Traits<StoreOp<S, N>>, S>{}, rmem, smem);
    } else {
      StoreOp<S, N>::copy(regs, slm[base]);
    }
    sycl::group_barrier(group);
    for (int i = lane; i < kSlmElems<S>; i += kSgSize) {
      out[i] = slm[i];
    }
  } else {
    if constexpr (kAtom) {
      copy(Copy_Atom<Copy_Traits<LoadOp<S, N>>, S>{}, smem, rmem);
    } else {
      LoadOp<S, N>::copy(slm[base], regs);
    }
    CUTE_UNROLL
    for (int v = 0; v < N; ++v) {
      out[lane * N + v] = regs[v];
    }
  }
}

template <class S, int N, bool kStore, bool kAtom>
std::vector<S> run_slm_block(std::vector<S> const& host_in, int out_elems) {
  auto in = to_device(host_in);
  cutlass::device_vector<S> out(out_elems);
  launch<slm_block_kernel<S, N, kStore, kAtom>, SlmBlockName<S, Int<N>, Int<kStore>, Int<kAtom>>>(
      single_subgroup_launch(), in.data(), out.data());
  return to_host(out);
}

template <class S>
std::vector<S> slm_contents(int elems = kSlmElems<S>) {
  std::vector<S> in(elems);
  for (int i = 0; i < elems; ++i) {
    in[i] = slm_value<S>(i);
  }
  return in;
}

template <class S, int N, bool kAtom>
void check_load() {
  using Atom = Copy_Atom<Copy_Traits<LoadOp<S, N>>, S>;
  static_assert(Atom::NumValSrc == 1 && Atom::NumValDst == N);
  auto layout = typename Atom::ValLayoutDst{};
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(int(layout(t, v)), v * kSgSize + t) << "ValLayoutDst work-item " << t << " value " << v;
    }
  }

  auto got = run_slm_block<S, N, false, kAtom>(slm_contents<S>(), kSgSize * N);
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(got[t * N + v], slm_value<S>(kBase<S, N> + v * kSgSize + t))
          << "N " << N << " work-item " << t << " value " << v;
    }
  }
}

template <class S, int N, bool kAtom>
void check_store() {
  using Atom = Copy_Atom<Copy_Traits<StoreOp<S, N>>, S>;
  static_assert(Atom::NumValSrc == N && Atom::NumValDst == 1);
  auto layout = typename Atom::ValLayoutSrc{};
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(int(layout(t, v)), v * kSgSize + t) << "ValLayoutSrc work-item " << t << " value " << v;
    }
  }

  auto got = run_slm_block<S, N, true, kAtom>(slm_contents<S>(), kSlmElems<S>);
  for (int i = 0; i < kSlmElems<S>; ++i) {
    int offset = i - kBase<S, N>;
    S expected = (offset >= 0 && offset < N * kSgSize)
                     ? register_value<S>(offset % kSgSize, offset / kSgSize)
                     : slm_value<S>(i);
    EXPECT_EQ(got[i], expected) << "N " << N << " element " << i;
  }
}

template <class S, bool kAtom>
void check_load_all_widths() {
  check_load<S, 1, kAtom>();
  check_load<S, 2, kAtom>();
  check_load<S, 4, kAtom>();
  check_load<S, 8, kAtom>();
  if constexpr (sizeof(S) == 2) {
    check_load<S, 16, kAtom>();
  }
}

template <class S, bool kAtom>
void check_store_all_widths() {
  check_store<S, 1, kAtom>();
  check_store<S, 2, kAtom>();
  check_store<S, 4, kAtom>();
  check_store<S, 8, kAtom>();
  if constexpr (sizeof(S) == 2) {
    check_store<S, 16, kAtom>();
  }
}

// ---------------------------------------------------------------------------------------
// Immediate offsets from one uniform base

constexpr int kOffsetSlmBytes = 3072;

// SLM filled from `in`; four loads of the blocks at LoadOff + k * Bytes from one uniform base
// (dumped to `regs_out`), then a store of register_value at StoreOff; the SLM is dumped to `out`.
template <class S, int N, int LoadOff, int StoreOff>
void slm_block_offset_kernel(S const* in, S* regs_out, S* out) {
  using Regs = cute::array<S, N>;
  using Load = LoadOp<S, N>;
  using Store = StoreOp<S, N>;
  constexpr int Bytes = kBlockBytes<S, N>;
  auto group = sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_group();
  S* slm = reinterpret_cast<S*>(compat::local_mem<SlmLine[kOffsetSlmBytes / sizeof(SlmLine)]>());
  const int lane = subgroup_lane();
  for (int i = lane; i < kOffsetSlmBytes / int(sizeof(S)); i += kSgSize) slm[i] = in[i];
  sycl::group_barrier(group);

  const uint32_t base = intel::uniform_slm_address(slm);
  Regs r0, r1, r2, r3;
  Load::template copy<LoadOff>(base, r0);
  Load::template copy<LoadOff + Bytes>(base, r1);
  Load::template copy<LoadOff + 2 * Bytes>(base, r2);
  Load::template copy<LoadOff + 3 * Bytes>(base, r3);
  CUTE_UNROLL
  for (int v = 0; v < N; ++v) {
    regs_out[(0 * kSgSize + lane) * N + v] = r0[v];
    regs_out[(1 * kSgSize + lane) * N + v] = r1[v];
    regs_out[(2 * kSgSize + lane) * N + v] = r2[v];
    regs_out[(3 * kSgSize + lane) * N + v] = r3[v];
  }
  sycl::group_barrier(group);

  CUTE_UNROLL
  for (int v = 0; v < N; ++v) r0[v] = register_value<S>(lane, v);
  Store::template copy<StoreOff>(r0, base);
  sycl::group_barrier(group);
  for (int i = lane; i < kOffsetSlmBytes / int(sizeof(S)); i += kSgSize) out[i] = slm[i];
}

template <class S, int N, int LoadOff, int StoreOff>
void check_slm_block_offsets() {
  constexpr int Bytes = kBlockBytes<S, N>;
  constexpr int kElems = kOffsetSlmBytes / int(sizeof(S));
  static_assert(LoadOff + 4 * Bytes <= kOffsetSlmBytes && StoreOff + Bytes <= kOffsetSlmBytes);
  auto mem = slm_contents<S>(kElems);
  auto in = to_device(mem);
  auto regs = to_device(std::vector<S>(4 * kSgSize * N, S(0)));
  auto out = to_device(std::vector<S>(kElems, S(0)));
  launch<slm_block_offset_kernel<S, N, LoadOff, StoreOff>,
         SlmBlockOffsetName<S, Int<N>, Int<LoadOff>, Int<StoreOff>>>(
      single_subgroup_launch(), in.data(), regs.data(), out.data());
  auto got_regs = to_host(regs);
  auto got_out = to_host(out);
  for (int k = 0; k < 4; ++k) {
    const int block = (LoadOff + k * Bytes) / int(sizeof(S));
    for (int t = 0; t < kSgSize; ++t) {
      for (int v = 0; v < N; ++v) {
        EXPECT_EQ(got_regs[(k * kSgSize + t) * N + v], mem[block + v * kSgSize + t])
            << "N " << N << " load " << k << " work-item " << t << " value " << v;
      }
    }
  }
  const int store_elem = StoreOff / int(sizeof(S));
  for (int i = 0; i < kElems; ++i) {
    const int rel = i - store_elem;
    const bool in_block = rel >= 0 && rel < N * kSgSize;
    EXPECT_EQ(got_out[i], in_block ? register_value<S>(rel % kSgSize, rel / kSgSize) : mem[i])
        << "N " << N << " element " << i;
  }
}

} // namespace

TEST(CuTe_Xe_SlmBlockCopy, load_reads_words_striped_across_lanes) {
  check_load_all_widths<uint32_t, false>();
  check_load_all_widths<uint16_t, false>();
}

TEST(CuTe_Xe_SlmBlockCopy, copy_atom_load_reads_words_striped_across_lanes) {
  check_load_all_widths<uint32_t, true>();
  check_load_all_widths<uint16_t, true>();
}

TEST(CuTe_Xe_SlmBlockCopy, store_writes_words_striped_across_lanes) {
  check_store_all_widths<uint32_t, false>();
  check_store_all_widths<uint16_t, false>();
}

TEST(CuTe_Xe_SlmBlockCopy, copy_atom_store_writes_words_striped_across_lanes) {
  check_store_all_widths<uint32_t, true>();
  check_store_all_widths<uint16_t, true>();
}

// Blocks at whole-block offsets from one base.
TEST(CuTe_Xe_SlmBlockCopy, load_store_at_block_offsets_from_one_base) {
  check_slm_block_offsets<uint32_t, 1, 64, 128>();
  check_slm_block_offsets<uint32_t, 2, 128, 256>();
  check_slm_block_offsets<uint32_t, 4, 256, 512>();
  check_slm_block_offsets<uint32_t, 8, 512, 1024>();
  check_slm_block_offsets<uint16_t, 1, 32, 64>();
  check_slm_block_offsets<uint16_t, 8, 256, 512>();
  check_slm_block_offsets<uint16_t, 16, 512, 2560>();
}

// Offsets that keep the 16 B alignment but are not whole blocks (nor 64 B aligned for 512 bytes).
TEST(CuTe_Xe_SlmBlockCopy, load_store_at_aligned_offsets_inside_a_block) {
  check_slm_block_offsets<uint32_t, 1, 80, 144>();
  check_slm_block_offsets<uint32_t, 4, 16, 1040>();
  check_slm_block_offsets<uint16_t, 1, 48, 16>();
  check_slm_block_offsets<uint16_t, 2, 96, 2064>();
  check_slm_block_offsets<uint32_t, 8, 80, 2480>();
  check_slm_block_offsets<uint16_t, 16, 208, 2448>();
}
