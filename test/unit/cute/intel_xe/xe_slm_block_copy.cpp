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
// work-item t is SLM element base + v * sg_size + t, through Op::copy and through cute::copy.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "cutlass_unit_test.h"

using namespace cute;
using namespace compat::experimental;

namespace {

constexpr int kSgSize = intel::sg_size;
constexpr int kMaxN = 8;
// SLM buffer and block base offset, in bytes: the base is 16 B aligned and nonzero, with
// canary elements before the block and after the largest one.
constexpr int kSlmBytes = 768;
constexpr int kBaseBytes = 48;

template <class S>
constexpr int kSlmElems = kSlmBytes / sizeof(S);
template <class S>
constexpr int kBase = kBaseBytes / sizeof(S);
static_assert(kBaseBytes % 16 == 0);
static_assert(kBaseBytes + kMaxN * kSgSize * 4 < kSlmBytes);

// The block base must be 16 B aligned, so the buffer is too.
struct alignas(16) SlmLine { uint8_t bytes[16]; };
static_assert(kSlmBytes % sizeof(SlmLine) == 0);

template <class S>
S slm_value(int i) { return S(0x1000 + i); }
template <class S>
S register_value(int t, int v) { return S(0x8000 + t * kMaxN + v); }

template <class S, int N>
using LoadOp = XE_1D_LDSM_BLOCK<S, cute::array<S, N>>;
template <class S, int N>
using StoreOp = XE_1D_STSM_BLOCK<cute::array<S, N>, S>;

template <class...> class SlmBlockName;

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

  cute::array<S, N> regs;
  Tensor smem = make_tensor(make_smem_ptr(&slm[kBase<S>]), make_layout(_1{}));
  Tensor rmem = make_tensor(make_rmem_ptr(regs.data()), make_layout(Int<N>{}));
  if constexpr (kStore) {
    CUTE_UNROLL
    for (int v = 0; v < N; ++v) {
      regs[v] = register_value<S>(lane, v);
    }
    if constexpr (kAtom) {
      copy(Copy_Atom<Copy_Traits<StoreOp<S, N>>, S>{}, rmem, smem);
    } else {
      StoreOp<S, N>::copy(regs, slm[kBase<S>]);
    }
    sycl::group_barrier(group);
    for (int i = lane; i < kSlmElems<S>; i += kSgSize) {
      out[i] = slm[i];
    }
  } else {
    if constexpr (kAtom) {
      copy(Copy_Atom<Copy_Traits<LoadOp<S, N>>, S>{}, smem, rmem);
    } else {
      LoadOp<S, N>::copy(slm[kBase<S>], regs);
    }
    CUTE_UNROLL
    for (int v = 0; v < N; ++v) {
      out[lane * N + v] = regs[v];
    }
  }
}

template <class S, int N, bool kStore, bool kAtom>
std::vector<S> run_slm_block(std::vector<S> const& host_in, int out_elems) {
  cutlass::device_vector<S> in(host_in.size());
  cutlass::device_vector<S> out(out_elems);
  compat::memcpy(in.data(), host_in.data(), host_in.size() * sizeof(S));
  compat::wait();
  launch<slm_block_kernel<S, N, kStore, kAtom>, SlmBlockName<S, Int<N>, Int<kStore>, Int<kAtom>>>(
      launch_policy{compat::dim3(1), compat::dim3(kSgSize), kernel_properties{sycl_exp::sub_group_size<kSgSize>}},
      in.data(), out.data());
  compat::wait_and_throw();
  std::vector<S> host_out(out_elems);
  compat::memcpy(host_out.data(), out.data(), out_elems * sizeof(S));
  compat::wait();
  return host_out;
}

template <class S>
std::vector<S> slm_contents() {
  std::vector<S> in(kSlmElems<S>);
  for (int i = 0; i < kSlmElems<S>; ++i) {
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
      EXPECT_EQ(got[t * N + v], slm_value<S>(kBase<S> + v * kSgSize + t))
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
    int offset = i - kBase<S>;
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
}

template <class S, bool kAtom>
void check_store_all_widths() {
  check_store<S, 1, kAtom>();
  check_store<S, 2, kAtom>();
  check_store<S, 4, kAtom>();
  check_store<S, 8, kAtom>();
}

} // namespace

TEST(XE35_CuTe_Xe_SlmBlockCopy, load_reads_words_striped_across_lanes) {
  check_load_all_widths<uint32_t, false>();
  check_load_all_widths<uint16_t, false>();
}

TEST(XE35_CuTe_Xe_SlmBlockCopy, copy_atom_load_reads_words_striped_across_lanes) {
  check_load_all_widths<uint32_t, true>();
  check_load_all_widths<uint16_t, true>();
}

TEST(XE35_CuTe_Xe_SlmBlockCopy, store_writes_words_striped_across_lanes) {
  check_store_all_widths<uint32_t, false>();
  check_store_all_widths<uint16_t, false>();
}

TEST(XE35_CuTe_Xe_SlmBlockCopy, copy_atom_store_writes_words_striped_across_lanes) {
  check_store_all_widths<uint32_t, true>();
  check_store_all_widths<uint16_t, true>();
}
