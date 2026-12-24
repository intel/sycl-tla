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

// The register layout of the sub-group 1D global copies XE_1D_LOAD_GLOBAL / XE_1D_STORE_GLOBAL
// (group_load / group_store): the blocked layout, N contiguous elements per work-item, in the atom's
// Copy_Traits and in what cute::copy with the atom moves.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "cutlass_unit_test.h"
#include "utils.hpp"

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class GlobalCopyLayoutName;

namespace {

constexpr int kSgSize = intel::sg_size;

template <class S>
S memory_value(int i) { return S(0x1000 + i); }
template <class S>
S register_value(int t, int v) { return S(0x8000 + t * 16 + v); }
template <class S>
constexpr S kSentinel = S(0xBEEF);

// The block element of value v of work-item t of a sub-group copy of N elements per work-item.
int block_element(int t, int v, int N) { return t * N + v; }

// Loads the block at `in` into N elements per work-item (dumped to `regs_out`), then stores
// register_value to `out`, both through cute::copy with a 1-element tensor at the block base.
template <class S, class D>
void global_copy_kernel(S const* in, S* regs_out, S* out) {
  constexpr int N = sizeof(D) / sizeof(S);
  const int lane = subgroup_lane();
  alignas(D) S r[N];
  Tensor rm = make_tensor(make_rmem_ptr(r), make_layout(Int<N>{}));
  copy(Copy_Atom<Copy_Traits<XE_1D_LOAD_GLOBAL<S, D>>, S>{},
       make_tensor(make_gmem_ptr(in), make_layout(_1{})), rm);
  CUTE_UNROLL
  for (int v = 0; v < N; ++v) regs_out[lane * N + v] = r[v];
  CUTE_UNROLL
  for (int v = 0; v < N; ++v) r[v] = register_value<S>(lane, v);
  Tensor g = make_tensor(make_gmem_ptr(out), make_layout(_1{}));
  copy(Copy_Atom<Copy_Traits<XE_1D_STORE_GLOBAL<D, S>>, S>{}, rm, g);
}

template <class S, class D>
void check_global_copy_layout() {
  constexpr int N = sizeof(D) / sizeof(S);
  using LoadAtom = Copy_Atom<Copy_Traits<XE_1D_LOAD_GLOBAL<S, D>>, S>;
  using StoreAtom = Copy_Atom<Copy_Traits<XE_1D_STORE_GLOBAL<D, S>>, S>;
  static_assert(LoadAtom::NumValSrc == 1 && LoadAtom::NumValDst == N);
  static_assert(StoreAtom::NumValSrc == N && StoreAtom::NumValDst == 1);
  auto load_layout = typename LoadAtom::ValLayoutDst{};
  auto store_layout = typename StoreAtom::ValLayoutSrc{};
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(int(load_layout(t, v)), block_element(t, v, N)) << "load ValLayoutDst " << t << " " << v;
      EXPECT_EQ(int(store_layout(t, v)), block_element(t, v, N)) << "store ValLayoutSrc " << t << " " << v;
    }
  }

  constexpr int elems = N * kSgSize;
  std::vector<S> mem(elems);
  for (int i = 0; i < elems; ++i) mem[i] = memory_value<S>(i);
  auto in = to_device(mem);
  auto regs = to_device(std::vector<S>(elems, S(0)));
  auto out = to_device(std::vector<S>(elems, kSentinel<S>));
  launch<global_copy_kernel<S, D>, GlobalCopyLayoutName<S, D>>(single_subgroup_launch(), in.data(),
                                                                regs.data(), out.data());
  auto got_regs = to_host(regs);
  auto got_out = to_host(out);
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(got_regs[t * N + v], mem[block_element(t, v, N)])
          << "load N " << N << " work-item " << t << " value " << v;
      EXPECT_EQ(got_out[block_element(t, v, N)], register_value<S>(t, v))
          << "store N " << N << " work-item " << t << " value " << v;
    }
  }
}

} // namespace

TEST(CuTe_Xe_GlobalCopyLayout, load_and_store_hold_contiguous_elements_per_work_item) {
  check_global_copy_layout<uint32_t, uint64_t>();
  check_global_copy_layout<uint32_t, cutlass::uint128_t>();
  check_global_copy_layout<uint16_t, cutlass::uint128_t>();
  check_global_copy_layout<uint8_t, uint64_t>();
}
