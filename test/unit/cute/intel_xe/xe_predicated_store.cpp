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

// Predicated per-lane stores (XE_STORE): through copy_if with a Copy_Atom, which reaches the
// branch-free store through Copy_Traits<XE_STORE>::with(bool), and through XE_STORE::copy(src, dst,
// active). Work-items whose predicate is false, or that are off in the execution mask, store nothing.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe_load_store.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "cutlass_unit_test.h"
#include "utils.hpp"

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class PredicatedStoreName;

namespace {

constexpr int kSgSize = intel::sg_size;
constexpr uint32_t kSentinel = 0xBEEFu;

template <int N>
using Words = cute::array<uint32_t, N>;

template <class Traits, class = void>
struct has_with_bool : std::false_type {};
template <class Traits>
struct has_with_bool<Traits, std::void_t<decltype(std::declval<Traits const&>().with(true))>>
    : std::true_type {};

// The branch-free predicated store is d32x4 and d32x8 per lane; other sizes have no with(bool), so
// copy_if branches around their store.
static_assert(!has_with_bool<Copy_Traits<XE_STORE<Words<1>>>>::value);
static_assert(!has_with_bool<Copy_Traits<XE_STORE<Words<2>>>>::value);
static_assert(has_with_bool<Copy_Traits<XE_STORE<Words<4>>>>::value);
static_assert(has_with_bool<Copy_Traits<XE_STORE<Words<8>>>>::value);
static_assert(std::is_same_v<decltype(Copy_Traits<XE_STORE<Words<4>>>{}.with(true)),
                             Copy_Traits<XE_STORE<Words<4>>, bool>>);

uint32_t stored_value(int lane, int column, int w) { return uint32_t(lane + 100 * w + 10000 * column); }

// Whether `lane` stores column `column` in the tests below.
bool lane_predicate(int lane, int column) { return column == 0 ? lane % 3 == 0 : lane % 2 == 1; }

constexpr int kOffLanes = 4;

// How the kernel stores: kCopyIf: copy_if over two columns of N words per lane, predicates
// lane_predicate; kDirect: XE_STORE::copy(src, dst, active) of column 0, active lane_predicate;
// kCopyIfInBranch / kDirectInBranch: inside a branch that turns off lanes 0 .. kOffLanes - 1, with
// every predicate true.
enum class Form { kCopyIf, kDirect, kCopyIfInBranch, kDirectInBranch };

template <XeStoreCachePolicy Policy, int N, Form F>
void predicated_store_kernel(uint32_t* out) {
  using Store = XE_STORE<Words<N>, Words<N>, Policy>;
  const int lane = subgroup_lane();
  uint32_t v[N * 2];
  CUTE_UNROLL
  for (int c = 0; c < 2; ++c) {
    CUTE_UNROLL
    for (int w = 0; w < N; ++w) v[c * N + w] = uint32_t(lane + 100 * w + 10000 * c);
  }
  Tensor src = make_tensor(make_rmem_ptr(v), make_layout(make_shape(Int<N>{}, _2{})));
  Tensor dst = make_tensor(make_gmem_ptr(out + N * lane),
                           make_layout(make_shape(Int<N>{}, _2{}), make_stride(_1{}, Int<N * kSgSize>{})));
  bool p[2];
  if constexpr (F == Form::kCopyIf || F == Form::kDirect) {
    p[0] = lane % 3 == 0;
    p[1] = lane % 2 == 1;
  } else {
    p[0] = p[1] = true;
  }
  Tensor prd = make_tensor(make_rmem_ptr(p), make_layout(make_shape(_1{}, _2{}), make_stride(_0{}, _1{})));
  using Atom = Copy_Atom<Copy_Traits<Store>, uint32_t>;
  if constexpr (F == Form::kCopyIf) {
    copy_if(Atom{}, prd, src, dst);
  } else if constexpr (F == Form::kDirect) {
    Store::copy(*reinterpret_cast<Words<N> const*>(v), *reinterpret_cast<Words<N>*>(out + N * lane), p[0]);
  } else if (lane >= kOffLanes) {
    if constexpr (F == Form::kCopyIfInBranch) {
      copy_if(Atom{}, prd, src, dst);
    } else {
      Store::copy(*reinterpret_cast<Words<N> const*>(v), *reinterpret_cast<Words<N>*>(out + N * lane), 1);
    }
  }
}

template <XeStoreCachePolicy Policy, int N, Form F>
void check_predicated_store() {
  auto out = to_device(std::vector<uint32_t>(2 * N * kSgSize, kSentinel));
  launch<predicated_store_kernel<Policy, N, F>, PredicatedStoreName<Int<int(Policy)>, Int<N>, Int<int(F)>>>(
      single_subgroup_launch(), out.data());
  auto got = to_host(out);
  const bool two_columns = F == Form::kCopyIf || F == Form::kCopyIfInBranch;
  for (int c = 0; c < 2; ++c) {
    for (int lane = 0; lane < kSgSize; ++lane) {
      bool stores = false;
      if (c == 0 || two_columns) {
        stores = (F == Form::kCopyIf || F == Form::kDirect) ? lane_predicate(lane, c) : lane >= kOffLanes;
      }
      for (int w = 0; w < N; ++w) {
        EXPECT_EQ(got[c * N * kSgSize + N * lane + w], stores ? stored_value(lane, c, w) : kSentinel)
            << "N " << N << " column " << c << " lane " << lane << " word " << w;
      }
    }
  }
}

} // namespace

TEST(CuTe_Xe_PredicatedStore, copy_if_skips_lanes_with_false_predicate) {
  check_predicated_store<XeStoreCachePolicy::kDefault, 4, Form::kCopyIf>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 8, Form::kCopyIf>();
  // No with(bool): copy_if branches around the store.
  check_predicated_store<XeStoreCachePolicy::kDefault, 1, Form::kCopyIf>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 2, Form::kCopyIf>();
}

TEST(CuTe_Xe_PredicatedStore, store_with_active_flag_skips_inactive_lanes) {
  check_predicated_store<XeStoreCachePolicy::kDefault, 4, Form::kDirect>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 8, Form::kDirect>();
}

TEST(CuTe_Xe_PredicatedStore, store_in_branch_skips_turned_off_lanes) {
  check_predicated_store<XeStoreCachePolicy::kDefault, 4, Form::kCopyIfInBranch>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 8, Form::kCopyIfInBranch>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 4, Form::kDirectInBranch>();
  check_predicated_store<XeStoreCachePolicy::kDefault, 8, Form::kDirectInBranch>();
}

#if (SYCL_INTEL_TARGET == 35)
// Non-default cache policies are L1.L2.L3 controls, Xe35 only.
TEST(XE35_CuTe_Xe_PredicatedStore, copy_if_with_cache_policy_skips_lanes_with_false_predicate) {
  check_predicated_store<XeStoreCachePolicy::kWB_WB_UC, 4, Form::kCopyIf>();
  check_predicated_store<XeStoreCachePolicy::kUC_UC_UC, 8, Form::kDirect>();
}
#endif
