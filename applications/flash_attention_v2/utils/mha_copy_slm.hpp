/***************************************************************************************************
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

namespace cute {

namespace detail {

template <class ComposedLayout, int Total>
struct SlmBlockPattern {
  static constexpr int SG = intel::sg_size;
  static constexpr int find_mode() {
    ComposedLayout l{};
    // Contiguous register order (Step == 1, e.g. ReduceFragA in copy_block_s2r).
    for (int vec : {8, 4, 2}) {
      if (Total >= vec && Total % vec == 0) {
        bool ok = true;
        for (int b = 0; b < Total && ok; b += vec) {
          int base = int(l(b));
          if (base % 4 != 0) ok = false;
          for (int k = 1; k < vec && ok; k++) {
            if (int(l(b + k)) != base + k * SG) ok = false;
          }
        }
        if (ok) return vec * 100 + 1;
      }
    }
    // Strided register order (Step in {8, 4, 16, 2}, e.g. DPAS FragA in copy_block_r2s).
    for (int vec : {4, 2}) {
      for (int step : {8, 4, 16, 2}) {
        if (Total >= vec * step && Total % (vec * step) == 0) {
          bool ok = true;
          for (int outer = 0; outer < Total && ok; outer += vec * step) {
            for (int q = 0; q < step && ok; q++) {
              int base = int(l(outer + q));
              if (base % 4 != 0) ok = false;
              for (int k = 1; k < vec && ok; k++) {
                if (int(l(outer + q + k * step)) != base + k * SG) ok = false;
              }
            }
          }
          if (ok) return vec * 100 + step;
        }
      }
    }
    return 0;
  }
  static constexpr int code = find_mode();
  static constexpr int Vec  = code / 100;
  static constexpr int Step = code % 100;
};

} // namespace detail

/* Flat copies */
template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy_block_r2s(Tensor<SrcEngine, SrcLayout> const& src,
               Tensor<DstEngine, DstLayout>      & dst)
{
  static_assert(is_rmem_v<SrcEngine> && is_smem_v<DstEngine>, "Expected rmem->smem copy");

  auto atom_r2s = Copy_Atom<XE_1D_STSM<float>, float>{};    // TODO: larger block messages
  using _SG = intel::_SGSize;
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(src));
  auto src_v = src.compose(make_layout(atom_shape));
  auto dst_composed = dst.compose(make_layout(atom_shape, Stride<_1, _SG>{}));
  auto dst_v = make_tensor(dst_composed.data() + lane_id, dst_composed.layout());

  copy(atom_r2s, src_v, dst_v);
}

template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy_block_s2r(Tensor<SrcEngine, SrcLayout> const& src,
               Tensor<DstEngine, DstLayout>      & dst)
{
  static_assert(is_smem_v<SrcEngine> && is_rmem_v<DstEngine>, "Expected smem->rmem copy");

  auto atom_s2r = Copy_Atom<XE_1D_LDSM<float>, float>{};
  using _SG = intel::_SGSize;
  int lane_id = int(ThreadIdxX()) % _SG{};

  auto atom_shape = make_shape(_1{}, size(dst));
  auto src_composed = src.compose(make_layout(atom_shape, Stride<_1, _SG>{}));
  auto src_v = make_tensor(src_composed.data() + lane_id, src_composed.layout());
  auto dst_v = dst.compose(make_layout(atom_shape));

  copy(atom_s2r, src_v, dst_v);
}

/* Coordinate-aware copies */
template <class SrcEngine, class SrcLayout, class SrcCoordLayout,
          class DstEngine, class DstLayout, class DstCoordLayout>
CUTE_HOST_DEVICE
void
copy_block_r2s(SubgroupTensor<SrcEngine, SrcLayout, SrcCoordLayout> const& src,
               Tensor<DstEngine, DstLayout>                              & dst,
               DstCoordLayout                                       const& dst_c)
{
  using _SG = intel::_SGSize;

  static_assert(is_rmem_v<SrcEngine> && is_smem_v<DstEngine>, "Expected rmem->smem copy");
  static_assert(sizeof_bits_v<typename SrcEngine::value_type> == 32, "Only 32-bit data supported");

  constexpr int Total = decltype(size(SrcLayout{}))::value;
  auto atom_shape = make_shape(_1{}, Int<Total>{});

  auto src_c_wi0 = composition(project_strides(SrcCoordLayout{}), make_layout(atom_shape, Stride<_1, _SG>{}));
  auto rlayout = composition(right_inverse(project_strides(dst_c)), src_c_wi0);
  auto dst_composed = dst.compose(rlayout);

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  using Composed1D = decltype(composition(dst_composed.layout(), make_layout(Shape<Int<Total>>{}, Stride<_1>{})));
  if constexpr (is_static_v<Composed1D> && is_same_v<typename SrcEngine::value_type, float>
                && is_same_v<typename DstEngine::value_type, float>) {
    using Pat = detail::SlmBlockPattern<Composed1D, Total>;
    if constexpr (Pat::Vec >= 2) {
      constexpr int Vec  = Pat::Vec;
      constexpr int Step = Pat::Step;
      using BlockOp = XE_1D_STSM_BLOCK<cute::array<float, Vec>, float>;
      auto src_flat = src.compose(make_layout(Shape<Int<Total>>{}, Stride<_1>{}));
      for_each(make_seq<Total / (Vec * Step)>{}, [&](auto o_tag) {
        constexpr int outer = decltype(o_tag)::value * Vec * Step;
        for_each(make_seq<Step>{}, [&](auto q_tag) {
          constexpr int q = decltype(q_tag)::value;
          cute::array<float, Vec> buf;
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < Vec; k++) {
            buf[k] = src_flat(outer + q + k * Step);
          }
          constexpr int slm_off = decltype(Composed1D{}(Int<outer + q>{}))::value;
          BlockOp::copy(buf, *(dst_composed.data() + slm_off));
        });
      });
      return;
    }
  }
#endif

  auto atom_r2s = Copy_Atom<XE_1D_STSM<float>, float>{};
  int lane_id = int(ThreadIdxX()) % _SG{};
  auto src_v = src.compose(make_layout(atom_shape));
  auto dst_v = make_tensor(dst_composed.data() + lane_id, dst_composed.layout());

  copy(atom_r2s, src_v, dst_v);
}

template <class SrcEngine, class SrcLayout, class SrcCoordLayout,
          class DstEngine, class DstLayout, class DstCoordLayout>
CUTE_HOST_DEVICE
void
copy_block_s2r(Tensor<SrcEngine, SrcLayout>                         const& src,
               SrcCoordLayout                                       const& src_c,
               SubgroupTensor<DstEngine, DstLayout, DstCoordLayout>      & dst)
{
  using _SG = intel::_SGSize;

  static_assert(is_smem_v<SrcEngine> && is_rmem_v<DstEngine>, "Expected smem->rmem copy");
  static_assert(sizeof_bits_v<typename SrcEngine::value_type> == 32, "Only 32-bit data supported");

  constexpr int Total = decltype(size(DstLayout{}))::value;
  auto atom_shape = make_shape(_1{}, Int<Total>{});

  auto dst_c_wi0 = composition(project_strides(DstCoordLayout{}), make_layout(atom_shape, Stride<_1, _SG>{}));
  auto rlayout = composition(right_inverse(project_strides(src_c)), dst_c_wi0);
  auto src_composed = src.compose(rlayout);

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  using Composed1D = decltype(composition(src_composed.layout(), make_layout(Shape<Int<Total>>{}, Stride<_1>{})));
  if constexpr (is_static_v<Composed1D> && is_same_v<typename SrcEngine::value_type, float>
                && is_same_v<typename DstEngine::value_type, float>) {
    using Pat = detail::SlmBlockPattern<Composed1D, Total>;
    if constexpr (Pat::Vec >= 2) {
      constexpr int Vec  = Pat::Vec;
      constexpr int Step = Pat::Step;
      using BlockOp = XE_1D_LDSM_BLOCK<float, cute::array<float, Vec>>;
      auto dst_flat = dst.compose(make_layout(Shape<Int<Total>>{}, Stride<_1>{}));
      for_each(make_seq<Total / (Vec * Step)>{}, [&](auto o_tag) {
        constexpr int outer = decltype(o_tag)::value * Vec * Step;
        for_each(make_seq<Step>{}, [&](auto q_tag) {
          constexpr int q = decltype(q_tag)::value;
          cute::array<float, Vec> buf;
          constexpr int slm_off = decltype(Composed1D{}(Int<outer + q>{}))::value;
          BlockOp::copy(*(src_composed.data() + slm_off), buf);
          CUTLASS_PRAGMA_UNROLL
          for (int k = 0; k < Vec; k++) {
            dst_flat(outer + q + k * Step) = buf[k];
          }
        });
      });
      return;
    }
  }
#endif

  auto atom_s2r = Copy_Atom<XE_1D_LDSM<float>, float>{};
  int lane_id = int(ThreadIdxX()) % _SG{};
  auto src_v = make_tensor(src_composed.data() + lane_id, src_composed.layout());
  auto dst_v = dst.compose(make_layout(atom_shape));

  copy(atom_s2r, src_v, dst_v);
}

/* Variants accepting rvalue dst */
template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy_block_r2s(Tensor<SrcEngine, SrcLayout> const& src,
               Tensor<DstEngine, DstLayout>     && dst)
{
  return copy_block_r2s(src, dst);
}

template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE
void
copy_block_s2r(Tensor<SrcEngine, SrcLayout> const& src,
               Tensor<DstEngine, DstLayout>     && dst)
{
  return copy_block_s2r(src, dst);
}

template <class SrcEngine, class SrcLayout, class SrcCoordLayout,
          class DstEngine, class DstLayout, class DstCoordLayout>
CUTE_HOST_DEVICE
void
copy_block_r2s(SubgroupTensor<SrcEngine, SrcLayout, SrcCoordLayout> const& src,
               Tensor<DstEngine, DstLayout>                             && dst,
               DstCoordLayout                                       const& dst_c)
{
  return copy_block_r2s(src, dst, dst_c);
}

template <class SrcEngine, class SrcLayout, class SrcCoordLayout,
          class DstEngine, class DstLayout, class DstCoordLayout>
CUTE_HOST_DEVICE
void
copy_block_s2r(Tensor<SrcEngine, SrcLayout>                         const& src,
               SrcCoordLayout                                       const& src_c,
               SubgroupTensor<DstEngine, DstLayout, DstCoordLayout>     && dst)
{
  return copy_block_s2r(src, src_c, dst);
}

} /* namespace cute */