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

// Global-memory 1D block copies (XE_1D_LOAD_GLOBAL_BLOCK / XE_1D_STORE_GLOBAL_BLOCK): element v of
// work-item t is element v * 16 + t of the block, through Op::copy on the block base element, through
// cute::copy and through the immediate-offset form; the cache policies; the load's prefetch.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "cutlass_unit_test.h"
#include "utils.hpp"

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class GlobalBlockName;

namespace {

constexpr int kSgSize = intel::sg_size;
constexpr int kBufferBytes = 4096;

template <class S>
constexpr int kElems = kBufferBytes / sizeof(S);

template <class S>
S memory_value(int i) { return S(0x1000 + i); }
template <class S>
S register_value(int t, int v) { return S(0x8000 + t * 16 + v); }
template <class S>
constexpr S kSentinel = S(0xBEEF);

// The block address alignment rule: 8 B, whatever the block size.
constexpr int kAlign = cute::detail::xe_global_block_alignment;
static_assert(!cute::detail::xe_1d_block_offset_valid<256, 4, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<256, 8, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<32, 8, kAlign>);
static_assert(!cute::detail::xe_1d_block_offset_valid<512, 4, kAlign>);
static_assert(cute::detail::xe_1d_block_offset_valid<512, 8, kAlign>);
static_assert(!cute::detail::xe_1d_block_offset_valid<1024, 0, kAlign>);

// The call form of a test kernel. kOffset: Op::copy<Offset> from intel::uniform_global_address of
// the buffer, after a prefetch of the block; kElement: Op::copy on the block base element;
// kAtom: cute::copy with a 1-element global tensor at the block base.
enum class Form { kOffset, kElement, kAtom };

// Load the block at in + LoadOff bytes (registers dumped to `regs_out`), then store register_value
// to out + StoreOff bytes.
template <class S, int N, int LoadOff, int StoreOff, XeLoadCachePolicy LoadPolicy,
          XeStoreCachePolicy StorePolicy, Form F>
void global_block_kernel(S const* in, S* regs_out, S* out) {
  using Regs = cute::array<S, N>;
  using Load = XE_1D_LOAD_GLOBAL_BLOCK<S, Regs, LoadPolicy>;
  using Store = XE_1D_STORE_GLOBAL_BLOCK<Regs, S, StorePolicy>;
  const int lane = subgroup_lane();
  Regs r;
  S const* load_base = in + LoadOff / int(sizeof(S));
  if constexpr (F == Form::kOffset) {
    Load::prefetch(*load_base);
    Load::template copy<LoadOff>(intel::uniform_global_address(in), r);
  } else if constexpr (F == Form::kElement) {
    Load::copy(*load_base, r);
  } else {
    Tensor g = make_tensor(make_gmem_ptr(load_base), make_layout(_1{}));
    Tensor rm = make_tensor(make_rmem_ptr(r.data()), make_layout(Int<N>{}));
    copy(Copy_Atom<Copy_Traits<Load>, S>{}, g, rm);
  }
  CUTE_UNROLL
  for (int v = 0; v < N; ++v) regs_out[lane * N + v] = r[v];

  CUTE_UNROLL
  for (int v = 0; v < N; ++v) r[v] = register_value<S>(lane, v);
  S* store_base = out + StoreOff / int(sizeof(S));
  if constexpr (F == Form::kOffset) {
    Store::template copy<StoreOff>(r, intel::uniform_global_address(out));
  } else if constexpr (F == Form::kElement) {
    Store::copy(r, *store_base);
  } else {
    Tensor g = make_tensor(make_gmem_ptr(store_base), make_layout(_1{}));
    Tensor rm = make_tensor(make_rmem_ptr(r.data()), make_layout(Int<N>{}));
    copy(Copy_Atom<Copy_Traits<Store>, S>{}, rm, g);
  }
}

// Loads the block at LoadOff and stores one at StoreOff (bytes); checks the registers and the
// stored block against the striped layout and that the rest of `out` keeps the sentinel.
template <class S, int N, int LoadOff, int StoreOff,
          XeLoadCachePolicy LoadPolicy = XeLoadCachePolicy::kDefault,
          XeStoreCachePolicy StorePolicy = XeStoreCachePolicy::kDefault, Form F = Form::kOffset>
void check_global_block() {
  static_assert(LoadOff + N * kSgSize * int(sizeof(S)) <= kBufferBytes);
  static_assert(StoreOff + N * kSgSize * int(sizeof(S)) <= kBufferBytes);
  std::vector<S> mem(kElems<S>);
  for (int i = 0; i < kElems<S>; ++i) mem[i] = memory_value<S>(i);
  auto in = to_device(mem);
  auto regs = to_device(std::vector<S>(kSgSize * N, S(0)));
  auto out = to_device(std::vector<S>(kElems<S>, kSentinel<S>));
  launch<global_block_kernel<S, N, LoadOff, StoreOff, LoadPolicy, StorePolicy, F>,
         GlobalBlockName<S, Int<N>, Int<LoadOff>, Int<StoreOff>, Int<int(LoadPolicy)>,
                         Int<int(StorePolicy)>, Int<int(F)>>>(
      single_subgroup_launch(), in.data(), regs.data(), out.data());
  auto got_regs = to_host(regs);
  auto got_out = to_host(out);
  const int load_elem = LoadOff / int(sizeof(S));
  const int store_elem = StoreOff / int(sizeof(S));
  for (int t = 0; t < kSgSize; ++t) {
    for (int v = 0; v < N; ++v) {
      EXPECT_EQ(got_regs[t * N + v], mem[load_elem + v * kSgSize + t])
          << "N " << N << " work-item " << t << " value " << v;
    }
  }
  for (int i = 0; i < kElems<S>; ++i) {
    const int rel = i - store_elem;
    const bool in_block = rel >= 0 && rel < N * kSgSize;
    EXPECT_EQ(got_out[i], in_block ? register_value<S>(rel % kSgSize, rel / kSgSize) : kSentinel<S>)
        << "N " << N << " element " << i;
  }
}

// The block at offset 0 and at offsets that are whole blocks, in call form F.
template <class S, int N, Form F>
void check_global_block_forms() {
  constexpr int Bytes = kSgSize * N * int(sizeof(S));
  check_global_block<S, N, 0, 0, XeLoadCachePolicy::kDefault, XeStoreCachePolicy::kDefault, F>();
  check_global_block<S, N, Bytes, 2 * Bytes, XeLoadCachePolicy::kDefault, XeStoreCachePolicy::kDefault, F>();
}

} // namespace

TEST(CuTe_Xe_GlobalBlockCopy, load_store_32_bit_words_striped_at_block_offsets) {
  check_global_block_forms<uint32_t, 1, Form::kOffset>();
  check_global_block_forms<uint32_t, 2, Form::kOffset>();
  check_global_block_forms<uint32_t, 4, Form::kOffset>();
  check_global_block_forms<uint32_t, 8, Form::kOffset>();
}

TEST(CuTe_Xe_GlobalBlockCopy, load_store_16_bit_words_striped_at_block_offsets) {
  check_global_block_forms<uint16_t, 1, Form::kOffset>();
  check_global_block_forms<uint16_t, 2, Form::kOffset>();
  check_global_block_forms<uint16_t, 4, Form::kOffset>();
  check_global_block_forms<uint16_t, 8, Form::kOffset>();
  check_global_block_forms<uint16_t, 16, Form::kOffset>();
}

// Offsets that keep the 8 B alignment but are not whole blocks (nor 64 B aligned for 512 bytes).
TEST(CuTe_Xe_GlobalBlockCopy, load_store_at_aligned_offsets_inside_a_block) {
  check_global_block<uint32_t, 4, 8, 264>();
  check_global_block<uint16_t, 1, 40, 8>();
  check_global_block<uint32_t, 8, 72, 584>();
  check_global_block<uint16_t, 16, 200, 1096>();
}

TEST(CuTe_Xe_GlobalBlockCopy, load_store_from_block_element_and_copy_atom) {
  check_global_block_forms<uint32_t, 8, Form::kElement>();
  check_global_block_forms<uint16_t, 4, Form::kElement>();
  check_global_block_forms<uint16_t, 16, Form::kElement>();
  check_global_block_forms<uint32_t, 4, Form::kAtom>();
  check_global_block_forms<uint16_t, 8, Form::kAtom>();
  check_global_block_forms<uint16_t, 16, Form::kAtom>();
}

#if (SYCL_INTEL_TARGET == 35)
// Non-default cache policies are L1.L2.L3 controls, Xe35 only.
TEST(XE35_CuTe_Xe_GlobalBlockCopy, load_store_with_cache_policies) {
  check_global_block<uint32_t, 8, 512, 0, XeLoadCachePolicy::kCA_CA_CA, XeStoreCachePolicy::kUC_WB_WB>();
  check_global_block<uint32_t, 8, 512, 0, XeLoadCachePolicy::kST_CA_CA, XeStoreCachePolicy::kUC_UC_UC>();
  check_global_block<uint32_t, 4, 256, 0, XeLoadCachePolicy::kST_UC_UC, XeStoreCachePolicy::kWB_WB_UC>();
  check_global_block<uint16_t, 2, 72, 8, XeLoadCachePolicy::kCA_UC_UC, XeStoreCachePolicy::kWT_UC_UC>();
}
#endif
