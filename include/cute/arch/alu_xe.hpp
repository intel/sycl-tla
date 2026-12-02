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

#include <cstdint>
#include <cstring>

#include <cute/config.hpp>
#include <cute/util/print.hpp>  // device printf for CUTE_INVALID_CONTROL_PATH
#include <cute/int_tuple.hpp>    // Int, ceil_div, used by sycl_vec.hpp
#include <cute/util/sycl_vec.hpp>  // intel::ushort2
#include <cute/util/type_traits.hpp>
#include <sycl/sycl.hpp>

#include <cutlass/array.h>
#include <cutlass/numeric_types.h>

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
#define CUTE_ARCH_ALU_XE_BF16_ENABLED
#endif

namespace cute {

//////////////////////////////////////////////////////////////////////////////
// XE_MAD / XE_MUL / XE_ADD -- element-wise bf16 arithmetic on a sub-group.
//
//   XE_MAD<bfloat16_t>::fma(d, a, b, c)    d[i] = a[i] * b[i] + c[i]
//   XE_MUL<bfloat16_t>::mul(d, a, b)       d[i] = a[i] * b[i]
//   XE_ADD<bfloat16_t>::add(d, a, b)       d[i] = a[i] + b[i]
//
// The operands are each work-item's own N bf16 elements
// (`cutlass::Array<bfloat16_t, N>`); there is no cross-lane data movement.
// The template parameters are the operand types, in the XE_DPAS_TT order
// (D first, C last); bf16 is the only supported type. For an fp32 result or
// accumulator, plain C++ (`sycl::fma(float(a), float(b), c)`) gives the same
// instructions and, since a bf16 * bf16 product is exact in fp32, the same bits.
//
// Numerics: every form is the exact result rounded once to bf16, round to
// nearest even, IEEE subnormals, signed zeros and infinities. For the fma
// that is not bf16(fp32(a * b + c)): the hardware does not round to fp32 on
// the way, so the two differ where the fp32 result is a bf16 midpoint.
// Host references with the same results: fma_rounded_once, mul_rounded_once,
// add_rounded_once in cutlass/util/reference/host/rounded_once.hpp.
//
// Control flow: the default, XeAluControlFlow::kDivergent, is correct under
// any control flow: one masked SIMD16 (16-lane sub-group) or SIMD32 (32-lane
// sub-group) instruction per element, N instructions for N elements.
// XeAluControlFlow::kConverged, e.g.
// `XE_MAD<bfloat16_t>::fma<XeAluControlFlow::kConverged>(d, a, b, c)`, halves
// that in a 16-lane sub-group: one SIMD32 NoMask instruction per element pair
// (two bf16 of every lane are one GRF), N / 2 instructions plus one masked
// SIMD16 instruction for an odd last element. NoMask writes every lane of the
// destination, active or not, so kConverged requires every lane of the
// sub-group to be active; under a lane-divergent branch (a bounds check such
// as `if (row < M)`) it would overwrite the inactive lanes' values. A 32-lane
// sub-group issues the masked form for both.
//
// Codegen: Xe3p (CRI) device code only. The sub-group size is a compile-time
// constant, so the dispatch costs nothing. Other device targets and host code
// are not implemented.
//////////////////////////////////////////////////////////////////////////////

enum class XeAluControlFlow {
  kDivergent,  // some lanes may be inactive; their values are kept
  kConverged,  // every lane of the sub-group is active
};

template <class TypeD, class TypeA = TypeD, class TypeB = TypeA, class TypeC = TypeD>
struct XE_MAD {
  static_assert(dependent_false<TypeD>, "XE_MAD supports <bfloat16_t> only");
};

template <class TypeD, class TypeA = TypeD, class TypeB = TypeA>
struct XE_MUL {
  static_assert(dependent_false<TypeD>, "XE_MUL supports <bfloat16_t> only");
};

template <class TypeD, class TypeA = TypeD, class TypeB = TypeA>
struct XE_ADD {
  static_assert(dependent_false<TypeD>, "XE_ADD supports <bfloat16_t> only");
};

namespace detail {

// Which instruction form covers the next operands.
enum class XeAluIssue {
  kElementPair,    // one element pair per lane, SIMD32 NoMask, 16-lane sub-group
  kElementSimd16,  // one element per lane, masked, 16-lane sub-group
  kElementSimd32,  // one element per lane, masked, 32-lane sub-group
};

#if defined(CUTE_ARCH_ALU_XE_BF16_ENABLED)
// Register operands: one bf16 element (`XeAluOne`) or one element pair
// (`XeAluPair`) of a work-item, as 16-bit patterns.
using XeAluOne = uint16_t;
using XeAluPair = intel::ushort2;

template <class R, int N>
CUTE_DEVICE R xe_alu_load(cutlass::Array<cutlass::bfloat16_t, N> const& x, int first) {
  R r;
  std::memcpy(&r, x.data() + first, sizeof(r));
  return r;
}

template <class R, int N>
CUTE_DEVICE void xe_alu_store(cutlass::Array<cutlass::bfloat16_t, N>& x, int first, R const& r) {
  std::memcpy(x.data() + first, &r, sizeof(r));
}

// One `op (mask, exec)` bf16 instruction; num_elts counts the whole sub-group.
#define CUTE_XE_ALU_DECL(n, exec) \
  ".decl %" #n "_v v_type=G type=BF num_elts=" exec " alias=<%" #n ",0>\n"
#define CUTE_XE_ALU_SRC(n) " %" #n "_v(0,0)<1;1,0>"
#define CUTE_XE_ALU_ASM_3SRC(op, mask, exec)                                                     \
  asm("{\n" CUTE_XE_ALU_DECL(0, exec) CUTE_XE_ALU_DECL(1, exec) CUTE_XE_ALU_DECL(2, exec)        \
      CUTE_XE_ALU_DECL(3, exec)                                                                  \
      op " (" mask ", " exec ") %0_v(0,0)<1>" CUTE_XE_ALU_SRC(1) CUTE_XE_ALU_SRC(2)               \
      CUTE_XE_ALU_SRC(3) "\n}\n" : "=rw"(d) : "rw"(a), "rw"(b), "rw"(c))
#define CUTE_XE_ALU_ASM_2SRC(op, mask, exec)                                                     \
  asm("{\n" CUTE_XE_ALU_DECL(0, exec) CUTE_XE_ALU_DECL(1, exec) CUTE_XE_ALU_DECL(2, exec)        \
      op " (" mask ", " exec ") %0_v(0,0)<1>" CUTE_XE_ALU_SRC(1) CUTE_XE_ALU_SRC(2) "\n}\n"       \
      : "=rw"(d) : "rw"(a), "rw"(b))

// name(d, a, b, c, issue) for every XeAluIssue form; 2-source ops ignore c.
#define CUTE_XE_ALU_FN(name, ASM, op)                                                            \
  template <class R>                                                                             \
  CUTE_DEVICE void name(R& d, R const& a, R const& b, R const& c, XeAluIssue issue) {            \
    (void)c;                                                                                     \
    if (issue == XeAluIssue::kElementPair) {                                                     \
      ASM(op, "M1_NM", "32");                                                                    \
    } else if (issue == XeAluIssue::kElementSimd16) {                                            \
      ASM(op, "M1", "16");                                                                       \
    } else {                                                                                     \
      ASM(op, "M1", "32");                                                                       \
    }                                                                                            \
  }

CUTE_XE_ALU_FN(xe_mad_bf16, CUTE_XE_ALU_ASM_3SRC, "mad")
CUTE_XE_ALU_FN(xe_mul_bf16, CUTE_XE_ALU_ASM_2SRC, "mul")
CUTE_XE_ALU_FN(xe_add_bf16, CUTE_XE_ALU_ASM_2SRC, "add")

#undef CUTE_XE_ALU_FN
#undef CUTE_XE_ALU_ASM_2SRC
#undef CUTE_XE_ALU_ASM_3SRC
#undef CUTE_XE_ALU_SRC
#undef CUTE_XE_ALU_DECL
#endif // CUTE_ARCH_ALU_XE_BF16_ENABLED

// Runs `issue(d, a, b, c, form)` over all N elements: element pairs, then an
// odd last element, for kConverged in a 16-lane sub-group; one element at a
// time otherwise. 2-source ops pass any array as c.
template <XeAluControlFlow Flow, int N, class Issue>
CUTE_HOST_DEVICE void
xe_alu_apply(cutlass::Array<cutlass::bfloat16_t, N>& d, cutlass::Array<cutlass::bfloat16_t, N> const& a,
             cutlass::Array<cutlass::bfloat16_t, N> const& b,
             cutlass::Array<cutlass::bfloat16_t, N> const& c, Issue&& issue) {
#if defined(CUTE_ARCH_ALU_XE_BF16_ENABLED)
  int const sg_size = sycl::ext::oneapi::this_work_item::get_sub_group().get_max_local_range()[0];
  bool const pairs = sg_size == 16 && Flow == XeAluControlFlow::kConverged;
  if (pairs) {
    CUTE_UNROLL
    for (int i = 0; i + 1 < N; i += 2) {
      XeAluPair rd;
      issue(rd, xe_alu_load<XeAluPair>(a, i), xe_alu_load<XeAluPair>(b, i),
            xe_alu_load<XeAluPair>(c, i), XeAluIssue::kElementPair);
      xe_alu_store(d, i, rd);
    }
  }
  if (sg_size == 16 || sg_size == 32) {
    XeAluIssue const one = sg_size == 16 ? XeAluIssue::kElementSimd16 : XeAluIssue::kElementSimd32;
    CUTE_UNROLL
    for (int i = pairs ? N / 2 * 2 : 0; i < N; ++i) {
      XeAluOne rd;
      issue(rd, xe_alu_load<XeAluOne>(a, i), xe_alu_load<XeAluOne>(b, i),
            xe_alu_load<XeAluOne>(c, i), one);
      xe_alu_store(d, i, rd);
    }
  } else {
    CUTE_INVALID_CONTROL_PATH("XE_MAD/MUL/ADD: 16- or 32-lane sub-groups only");
  }
#else
  (void)d; (void)a; (void)b; (void)c; (void)issue;
  CUTE_INVALID_CONTROL_PATH("XE_MAD/MUL/ADD: Xe3p device code only");
#endif
}

} // namespace detail

#if defined(CUTE_ARCH_ALU_XE_BF16_ENABLED)
#define CUTE_XE_ALU_ISSUE(fn) \
  [](auto& rd, auto const& ra, auto const& rb, auto const& rc, detail::XeAluIssue form) { \
    detail::fn(rd, ra, rb, rc, form); }
#else
#define CUTE_XE_ALU_ISSUE(fn) [](auto&, auto const&, auto const&, auto const&, detail::XeAluIssue) {}
#endif

template <>
struct XE_MAD<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t> {
  using T = cutlass::bfloat16_t;
  template <XeAluControlFlow Flow = XeAluControlFlow::kDivergent, int N>
  CUTE_HOST_DEVICE static void
  fma(cutlass::Array<T, N>& d, cutlass::Array<T, N> const& a, cutlass::Array<T, N> const& b,
      cutlass::Array<T, N> const& c) {
    detail::xe_alu_apply<Flow>(d, a, b, c, CUTE_XE_ALU_ISSUE(xe_mad_bf16));
  }
};

template <>
struct XE_MUL<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t> {
  using T = cutlass::bfloat16_t;
  template <XeAluControlFlow Flow = XeAluControlFlow::kDivergent, int N>
  CUTE_HOST_DEVICE static void
  mul(cutlass::Array<T, N>& d, cutlass::Array<T, N> const& a, cutlass::Array<T, N> const& b) {
    detail::xe_alu_apply<Flow>(d, a, b, b, CUTE_XE_ALU_ISSUE(xe_mul_bf16));
  }
};

template <>
struct XE_ADD<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t> {
  using T = cutlass::bfloat16_t;
  template <XeAluControlFlow Flow = XeAluControlFlow::kDivergent, int N>
  CUTE_HOST_DEVICE static void
  add(cutlass::Array<T, N>& d, cutlass::Array<T, N> const& a, cutlass::Array<T, N> const& b) {
    detail::xe_alu_apply<Flow>(d, a, b, b, CUTE_XE_ALU_ISSUE(xe_add_bf16));
  }
};

#undef CUTE_XE_ALU_ISSUE

} // end namespace cute
