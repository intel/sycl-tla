/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
    \brief BLHD-only flattened-SLM decode kernel for hdim=256 bf16 Q + fp8_e4m3 KV on Xe35.

    In BLHD (NHD) layout, K/V have shape [B, L, Hkv, 256] (or paged [num_pages, page_size, Hkv, 256]).
    A single-head work-group strides by Hkv * 256 B between tokens, losing DRAM efficiency.
    This kernel assigns all Hkv heads of one batch (or split) to one 16-subgroup work-group,
    cooperatively loads K/V as flattened (token, head) rows with pitch = 256 B into SLM,
    and runs per-head FP8 DPAS Q*K^T and P*V from SLM. BHLD paths are untouched.
*/
#pragma once

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/float8.h"
#include "cutlass/util/sycl_event_manager.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "mha_fwd_arguments.hpp"
#include "device/mha_fwd_dispatch.hpp"

namespace MHA_NAMESPACE::device::detail {

namespace blhd_flat {

constexpr int kD = 256;
constexpr int kTileK = 64;
constexpr int kSlmKStride = 68; // 17 x uint4 (gcd(17,8)=1 -> 0 bank conflicts on uint4 read)

using Vec2u = uint32_t __attribute__((ext_vector_type(2)));
using Vec4f = float __attribute__((ext_vector_type(4)));
using Vec8u = uint32_t __attribute__((ext_vector_type(8)));

inline __attribute__((always_inline)) void dpas_hf8_4x16x32(Vec4f& d, Vec2u const& a, Vec8u const& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
    "{\n"
    ".decl DST     v_type=G type=f num_elts=64 alias=<%0,0>\n"
    ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
    ".decl SRC2_UD v_type=G type=UD num_elts=32 alias=<%1,0>\n"
    "dpas.hf8.hf8.8.4 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
    "}\n"
    : "+rw"(d) : "rw"(a), "rw"(b)
  );
#else
  (void)d; (void)a; (void)b;
#endif
}

inline __attribute__((always_inline)) void dpas_hf8_4x16x32_init(Vec4f& d, Vec2u const& a, Vec8u const& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
    "{\n"
    ".decl DST     v_type=G type=f num_elts=64 alias=<%0,0>\n"
    ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
    ".decl SRC2_UD v_type=G type=UD num_elts=32 alias=<%1,0>\n"
    "dpas.hf8.hf8.8.4 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n"
    "}\n"
    : "=rw"(d) : "rw"(a), "rw"(b)
  );
#else
  (void)d; (void)a; (void)b;
#endif
}

inline __attribute__((always_inline)) cute::intel::uchar2 cvt_f32x2_to_e4m3x2(float f0, float f1) {
#ifdef __SYCL_DEVICE_ONLY__
  cute::intel::uchar2 out;
  asm(
    "{\n"
    ".decl IN_F0  v_type=G type=F  num_elts=16 alias=<%1,0>\n"
    ".decl IN_F1  v_type=G type=F  num_elts=16 alias=<%2,0>\n"
    ".decl OUT_B  v_type=G type=B  num_elts=32 alias=<%0,0>\n"
    ".decl TMP_HF v_type=G type=HF num_elts=32 align=32\n"
    "mov  (M1, 16) TMP_HF(0,0)<1>  IN_F0(0,0)<1;1,0>\n"
    "mov  (M1, 16) TMP_HF(0,16)<1> IN_F1(0,0)<1;1,0>\n"
    "fcvt (M1_NM, 32) OUT_B(0,0)<1> TMP_HF(0,0)<1;1,0>\n"
    "}\n"
    : "=rw"(out) : "rw"(f0), "rw"(f1)
  );
  return out;
#else
  cute::intel::uchar2 out;
  out[0] = cutlass::float_e4m3_t(f0).raw();
  out[1] = cutlass::float_e4m3_t(f1).raw();
  return out;
#endif
}

inline __attribute__((always_inline)) sycl::vec<uint32_t, 4>
vnni_pack_4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  uint32_t v0 = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
  uint32_t v1 = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
  uint32_t v2 = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
  uint32_t v3 = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
  return sycl::vec<uint32_t, 4>(v0, v1, v2, v3);
}

inline __attribute__((always_inline)) void load_flat_2d_32x16(
    uint8_t const* base, int rows, int xdw, int y, uint32_t* dst) {
#ifdef __SYCL_DEVICE_ONLY__
  int* p = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<uint64_t>(base), kD - 1, rows - 1, kD - 1, xdw, y, 16, 32, 1);
  cute::XE_LOAD_2D<32, 32, 16, 16>::copy(p, dst);
#else
  (void)base; (void)rows; (void)xdw; (void)y; (void)dst;
#endif
}

struct Params {
  cutlass::bfloat16_t const* Q = nullptr;
  uint8_t const* K = nullptr;
  uint8_t const* V = nullptr;
  cutlass::bfloat16_t* O = nullptr;
  float const* descale_q = nullptr;
  float const* descale_k = nullptr;
  float const* descale_v = nullptr;
  int const* page_table = nullptr;
  float* partial_o = nullptr;
  float* partial_max = nullptr;
  float* partial_sum = nullptr;
  int64_t q_batch_stride = 0;
  int64_t o_batch_stride = 0;
  int64_t k_batch_stride = 0;
  int64_t v_batch_stride = 0;
  int B = 0;
  int kv_len = 0;
  int page_size = 0;
  int kv_pool_rows = 0;
  int max_pages_per_seq = 0;
  int pages_per_seq = 0;
  int splits = 1;
  float softmax_scale = 1.0f;
};

template <int Hkv, int G>
class BlhdFlatDecodeOperation final : public FmhaFwdOperation {
  static_assert((Hkv == 4 && (G == 16 || G == 4)) || (Hkv == 2 && G == 8));
  static constexpr int kHq = Hkv * G;
  static constexpr int kQPerHead = G / 4;
  static constexpr int kKvSgs = 16 / (Hkv * kQPerHead);
  static constexpr bool kReduceK = (kKvSgs > 1);
  static constexpr int kSgsPerHead = 16 / Hkv;
  static constexpr int kToksPerMsg = 32 / Hkv;
  static constexpr int kTgPerMsg = kToksPerMsg / 4;
  static constexpr size_t kSlmKDwords = Hkv * kTileK * kSlmKStride;
  static constexpr size_t kSlmVDwords = Hkv * (kTileK / 4) * kD;

  sycl::queue* queue_ = nullptr;
  Params p_{};

public:
  ~BlhdFlatDecodeOperation() override {
    if (queue_ != nullptr && p_.partial_o != nullptr) {
      sycl::free(p_.partial_o, *queue_);
      sycl::free(p_.partial_max, *queue_);
      sycl::free(p_.partial_sum, *queue_);
    }
  }

  cutlass::Status initialize(FmhaFwdArguments const& args) {
    if (args.queue == nullptr) {
      return fmha_reject(args, "BLHD flat decode requires a valid SYCL queue");
    }
    int const kv_len = args.seq_len_kv + args.seq_len_kv_cache;
    if (kv_len <= 0 || args.batch <= 0) {
      return fmha_reject(args, "BLHD flat decode requires positive batch and KV length");
    }
    if (args.page_size > 0 && (args.page_size < kTileK || args.page_size % kTileK != 0)) {
      return fmha_reject(args, "BLHD flat decode requires page_size to be a multiple of 64");
    }
    // Verify packed BLHD head/seq strides on K/V (head dim contiguous = 256).
    if (args.stride_k.head != kD || args.stride_k.seq != Hkv * kD ||
        args.stride_v.head != kD || args.stride_v.seq != Hkv * kD ||
        args.stride_q.head != kD || args.stride_o.head != kD) {
      return fmha_reject(args, "BLHD flat decode requires packed BLHD strides");
    }

    queue_ = args.queue;
    p_.B = args.batch;
    p_.kv_len = kv_len;
    p_.page_size = args.page_size;
    p_.kv_pool_rows = args.kv_pool_rows;
    p_.softmax_scale = args.softmax_scale;
    p_.page_table = args.page_table;
    p_.pages_per_seq = args.page_size > 0 ? (kv_len + args.page_size - 1) / args.page_size : 1;
    p_.max_pages_per_seq = args.page_table != nullptr ? args.max_pages_per_seq : p_.pages_per_seq;
    p_.q_batch_stride = args.stride_q.batch > 0 ? int64_t(args.stride_q.batch) : int64_t(kHq) * kD;
    p_.o_batch_stride = args.stride_o.batch > 0 ? int64_t(args.stride_o.batch) : int64_t(kHq) * kD;
    int64_t const default_kv_batch_stride = args.page_size > 0
        ? int64_t(p_.pages_per_seq) * args.page_size * Hkv * kD
        : int64_t(kv_len) * Hkv * kD;
    p_.k_batch_stride = args.stride_k.batch > 0 ? int64_t(args.stride_k.batch) : default_kv_batch_stride;
    p_.v_batch_stride = args.stride_v.batch > 0 ? int64_t(args.stride_v.batch) : default_kv_batch_stride;

    int const ntiles_total = (kv_len + kTileK - 1) / kTileK;
    int splits = 1;
    if (args.batch < 64 && ntiles_total >= 2) {
      splits = (64 + args.batch - 1) / args.batch;
      splits = std::min(splits, ntiles_total);
    }
    p_.splits = splits;
    if (splits > 1) {
      size_t const nrows = size_t(args.batch) * kHq;
      p_.partial_o = sycl::malloc_device<float>(nrows * splits * kD, *queue_);
      p_.partial_max = sycl::malloc_device<float>(nrows * splits, *queue_);
      p_.partial_sum = sycl::malloc_device<float>(nrows * splits, *queue_);
    }
    update(args);
    return cutlass::Status::kSuccess;
  }

  void update(FmhaFwdArguments const& args) override {
    p_.Q = static_cast<cutlass::bfloat16_t const*>(args.q);
    p_.K = static_cast<uint8_t const*>(args.k);
    p_.V = static_cast<uint8_t const*>(args.v);
    p_.O = static_cast<cutlass::bfloat16_t*>(args.o);
    p_.descale_q = args.descale_q;
    p_.descale_k = args.descale_k;
    p_.descale_v = args.descale_v;
  }

  void run() override {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    Params const p = p_;
    int const ntiles_total = (p.kv_len + kTileK - 1) / kTileK;
    int const tiles_per_split = (ntiles_total + p.splits - 1) / p.splits;
    int const nwg = p.B * p.splits;
    int const tiles_per_page = p.page_size > 0 ? p.page_size / kTileK : 0;

    auto ev = queue_->submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(kSlmKDwords + kSlmVDwords), h);
      auto props = syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<512>};
      h.parallel_for(sycl::nd_range<1>(size_t(nwg) * 256, 256), props, [=](sycl::nd_item<1> it) {
        auto sg = it.get_sub_group();
        int const sgi = int(sg.get_group_linear_id());
        int const lane = int(sg.get_local_linear_id());
        int const wg = int(it.get_group_linear_id());
        int const b = wg / p.splits;
        int const sp = wg % p.splits;
        int const t_start = sp * tiles_per_split;
        int const t_end = std::min(ntiles_total, t_start + tiles_per_split);
        if (t_start >= t_end) return;

        float const scale_q = p.descale_q != nullptr ? *p.descale_q : 1.0f;
        float const scale_k = p.descale_k != nullptr ? *p.descale_k : 1.0f;
        float const scale_v = p.descale_v != nullptr ? *p.descale_v : 1.0f;
        float const inv_scale_q = 1.0f / scale_q;
        float const scale_log2e = p.softmax_scale * scale_q * scale_k * 1.4426950408889634074f;

        int const my_h = sgi / kSgsPerHead;
        int const my_sub = sgi % kSgsPerHead;
        int const my_q = kReduceK ? (my_sub / kKvSgs) : my_sub;
        int const my_kv = kReduceK ? (my_sub % kKvSgs) : 0;
        int const q_row0 = my_h * G + my_q * 4;

        // Load and quantize bf16 Q -> fp8_e4m3 in DPAS A layout.
        Vec2u q_reg[8];
        int const half = lane >> 3;
        int const g = lane & 7;
        cutlass::bfloat16_t const* q_batch = p.Q + int64_t(b) * p.q_batch_stride;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          int const d0 = ks * 32 + g * 4;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            int const row = q_row0 + r * 2 + half;
            cutlass::bfloat16_t const* qp = q_batch + int64_t(row) * kD + d0;
            auto p01 = cvt_f32x2_to_e4m3x2(float(qp[0]) * inv_scale_q, float(qp[1]) * inv_scale_q);
            auto p23 = cvt_f32x2_to_e4m3x2(float(qp[2]) * inv_scale_q, float(qp[3]) * inv_scale_q);
            q_reg[ks][r] = uint32_t(p01[0]) | (uint32_t(p01[1]) << 8)
                         | (uint32_t(p23[0]) << 16) | (uint32_t(p23[1]) << 24);
          }
        }

        Vec4f acc_o[16];
        #pragma unroll
        for (int n = 0; n < 16; ++n) acc_o[n] = Vec4f{0.f, 0.f, 0.f, 0.f};
        float row_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float row_sum[4] = {0.f, 0.f, 0.f, 0.f};

        int const m0 = (Hkv == 4) ? (sgi * 2) : sgi;
        int const m1 = sgi * 2 + 1;
        int const rb0 = m0 >> 2, c0 = m0 & 3;
        int const rb1 = m1 >> 2, c1 = m1 & 3;

        uint32_t* slm_k = slm.get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* slm_v = slm_k + kSlmKDwords;
        auto* slm_v4 = reinterpret_cast<sycl::vec<uint32_t, 4>*>(slm_v);

        auto get_tile_ptrs = [&](int t, uint8_t const*& kb, uint8_t const*& vb, int& srows, int& yoff) {
          if (p.page_size > 0) {
            int const page_local = t / tiles_per_page;
            int const tile_in_page = t % tiles_per_page;
            int const blk = p.page_table != nullptr
                ? p.page_table[b * p.max_pages_per_seq + page_local]
                : page_local;
            int64_t const b_off_k = p.kv_pool_rows > 0 ? 0 : int64_t(b) * p.k_batch_stride;
            int64_t const b_off_v = p.kv_pool_rows > 0 ? 0 : int64_t(b) * p.v_batch_stride;
            int64_t const row0 = int64_t(blk) * p.page_size + int64_t(tile_in_page) * kTileK;
            int64_t const off = row0 * Hkv * kD;
            kb = p.K + b_off_k + off;
            vb = p.V + b_off_v + off;
            srows = kTileK * Hkv;
            yoff = 0;
          } else {
            kb = p.K + int64_t(b) * p.k_batch_stride;
            vb = p.V + int64_t(b) * p.v_batch_stride;
            srows = p.kv_len * Hkv;
            yoff = t * kTileK * Hkv;
          }
        };

        uint8_t const *k_base, *v_base;
        int surf_rows, y_off;
        get_tile_ptrs(t_start, k_base, v_base, surf_rows, y_off);
        uint32_t kbuf0[32];
        uint32_t kbuf1[Hkv == 4 ? 32 : 1];
        load_flat_2d_32x16(k_base, surf_rows, c0 * 16, y_off + rb0 * 32, kbuf0);
        if constexpr (Hkv == 4) {
          load_flat_2d_32x16(k_base, surf_rows, c1 * 16, y_off + rb1 * 32, kbuf1);
        }

        bool const has_rem = (p.kv_len % kTileK) != 0;

        for (int tile = t_start; tile < t_end; ++tile) {
          #pragma unroll
          for (int r = 0; r < 32; ++r) {
            int const h_id = r & (Hkv - 1);
            int const tok = rb0 * kToksPerMsg + (r / Hkv);
            slm_k[(h_id * kTileK + tok) * kSlmKStride + c0 * 16 + lane] = kbuf0[r];
          }
          if constexpr (Hkv == 4) {
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
              int const h_id = r & 3;
              int const tok = rb1 * 8 + (r >> 2);
              slm_k[(h_id * kTileK + tok) * kSlmKStride + c1 * 16 + lane] = kbuf1[r];
            }
          }

          uint32_t vbuf0[32];
          uint32_t vbuf1[Hkv == 4 ? 32 : 1];
          load_flat_2d_32x16(v_base, surf_rows, c0 * 16, y_off + rb0 * 32, vbuf0);
          if constexpr (Hkv == 4) {
            load_flat_2d_32x16(v_base, surf_rows, c1 * 16, y_off + rb1 * 32, vbuf1);
          }

          sycl::group_barrier(it.get_group());

          constexpr int kNs = kReduceK ? 1 : 4;
          Vec4f s_reg[kNs];
          auto const* my_k4 = reinterpret_cast<sycl::vec<uint32_t, 4> const*>(slm_k + my_h * kTileK * kSlmKStride);
          #pragma unroll
          for (int ns = 0; ns < kNs; ++ns) {
            int const tok_idx = (kReduceK ? my_kv : ns) * 16 + lane;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
              auto lo = my_k4[tok_idx * (kSlmKStride / 4) + ks * 2 + 0];
              auto hi = my_k4[tok_idx * (kSlmKStride / 4) + ks * 2 + 1];
              Vec8u b_reg{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
              if (ks == 0) dpas_hf8_4x16x32_init(s_reg[ns], q_reg[ks], b_reg);
              else         dpas_hf8_4x16x32(s_reg[ns], q_reg[ks], b_reg);
            }
          }

          // Mask out-of-range tokens on the last tile when kv_len is not a multiple of 64.
          if (has_rem && tile == ntiles_total - 1) {
            #pragma unroll
            for (int ns = 0; ns < kNs; ++ns) {
              int const gtok = tile * kTileK + (kReduceK ? my_kv : ns) * 16 + lane;
              if (gtok >= p.kv_len) {
                s_reg[ns] = Vec4f{-INFINITY, -INFINITY, -INFINITY, -INFINITY};
              }
            }
          }

          float rescale[4];
          bool any_rescale = false;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            float bmax = s_reg[0][m];
            if constexpr (!kReduceK) {
              bmax = sycl::fmax(sycl::fmax(s_reg[0][m], s_reg[1][m]),
                                sycl::fmax(s_reg[2][m], s_reg[3][m]));
            }
            bmax = sycl::reduce_over_group(sg, bmax, sycl::maximum<float>());
            float cand = bmax * scale_log2e;
            float new_max = sycl::fmax(row_max[m], cand);
            bool changed = (new_max > row_max[m]);
            any_rescale = any_rescale || changed;
            rescale[m] = (tile == t_start || row_max[m] == -INFINITY)
                ? 0.f : (changed ? sycl::native::exp2(row_max[m] - new_max) : 1.f);
            row_max[m] = new_max;
          }

          uint32_t p_col[kNs];
          #pragma unroll
          for (int ns = 0; ns < kNs; ++ns) p_col[ns] = 0;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            float const rmax = row_max[m];
            if constexpr (kReduceK) {
              float p0 = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[0][m] * scale_log2e - rmax + 8.f);
              auto c0p = cvt_f32x2_to_e4m3x2(p0, 0.f);
              p_col[0] |= uint32_t(c0p[0]) << (m * 8);
              float psum = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
              row_sum[m] = row_sum[m] * rescale[m] + psum;
            } else {
              float p0 = sycl::native::exp2(s_reg[0][m] * scale_log2e - rmax + 8.f);
              float p1 = sycl::native::exp2(s_reg[1][m] * scale_log2e - rmax + 8.f);
              float p2 = sycl::native::exp2(s_reg[2][m] * scale_log2e - rmax + 8.f);
              float p3 = sycl::native::exp2(s_reg[3][m] * scale_log2e - rmax + 8.f);
              auto c01 = cvt_f32x2_to_e4m3x2(p0, p1);
              auto c23 = cvt_f32x2_to_e4m3x2(p2, p3);
              p_col[0] |= uint32_t(c01[0]) << (m * 8);
              p_col[1] |= uint32_t(c01[1]) << (m * 8);
              p_col[2] |= uint32_t(c23[0]) << (m * 8);
              p_col[3] |= uint32_t(c23[1]) << (m * 8);
              float psum = sycl::reduce_over_group(sg, (p0 + p1) + (p2 + p3), sycl::plus<float>());
              row_sum[m] = row_sum[m] * rescale[m] + psum;
            }
          }

          if (tile > t_start && any_rescale) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
              #pragma unroll
              for (int m = 0; m < 4; ++m) acc_o[n][m] *= rescale[m];
            }
          }

          constexpr int kPvKs = kReduceK ? 1 : 2;
          Vec2u p_reg[kPvKs];
          #pragma unroll
          for (int ks = 0; ks < kPvKs; ++ks) {
            uint32_t w_r0 = 0, w_r1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int const src = ((g & 3) << 2) + j;
              uint32_t w;
              if constexpr (kReduceK) {
                uint32_t w0 = sycl::select_from_group(sg, p_col[0], src);
                w = (g < 4) ? w0 : 0u;
              } else {
                uint32_t w0 = sycl::select_from_group(sg, p_col[ks * 2 + 0], src);
                uint32_t w1 = sycl::select_from_group(sg, p_col[ks * 2 + 1], src);
                w = (g < 4) ? w0 : w1;
              }
              uint32_t b0 = (half == 0) ? (w & 0xFFu) : ((w >> 8) & 0xFFu);
              uint32_t b1 = (half == 0) ? ((w >> 16) & 0xFFu) : ((w >> 24) & 0xFFu);
              w_r0 |= (b0 << (j * 8));
              w_r1 |= (b1 << (j * 8));
            }
            p_reg[ks][0] = w_r0;
            p_reg[ks][1] = w_r1;
          }

          #pragma unroll
          for (int h_id = 0; h_id < Hkv; ++h_id) {
            #pragma unroll
            for (int tg = 0; tg < kTgPerMsg; ++tg) {
              int const base_r = tg * 4 * Hkv + h_id;
              auto v4_0 = vnni_pack_4x4(vbuf0[base_r], vbuf0[base_r + Hkv], vbuf0[base_r + 2 * Hkv], vbuf0[base_r + 3 * Hkv]);
              slm_v4[(h_id * 16 + rb0 * kTgPerMsg + tg) * 64 + c0 * 16 + lane] = v4_0;
              if constexpr (Hkv == 4) {
                auto v4_1 = vnni_pack_4x4(vbuf1[base_r], vbuf1[base_r + 4], vbuf1[base_r + 8], vbuf1[base_r + 12]);
                slm_v4[(h_id * 16 + rb1 * 2 + tg) * 64 + c1 * 16 + lane] = v4_1;
              }
            }
          }

          if (tile + 1 < t_end) {
            get_tile_ptrs(tile + 1, k_base, v_base, surf_rows, y_off);
            load_flat_2d_32x16(k_base, surf_rows, c0 * 16, y_off + rb0 * 32, kbuf0);
            if constexpr (Hkv == 4) {
              load_flat_2d_32x16(k_base, surf_rows, c1 * 16, y_off + rb1 * 32, kbuf1);
            }
          }

          sycl::group_barrier(it.get_group());

          uint32_t const* my_v = slm_v + my_h * 16 * kD;
          #pragma unroll
          for (int ns = 0; ns < 16; ++ns) {
            int const col = ns * 16 + lane;
            if constexpr (kReduceK) {
              Vec8u b_reg{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
              #pragma unroll
              for (int k = 0; k < 4; ++k) {
                b_reg[k] = my_v[(my_kv * 4 + k) * kD + col];
              }
              dpas_hf8_4x16x32(acc_o[ns], p_reg[0], b_reg);
            } else {
              #pragma unroll
              for (int ks = 0; ks < 2; ++ks) {
                Vec8u b_reg;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                  b_reg[k] = my_v[(ks * 8 + k) * kD + col];
                }
                dpas_hf8_4x16x32(acc_o[ns], p_reg[ks], b_reg);
              }
            }
          }
        }

        if constexpr (kReduceK) {
          sycl::group_barrier(it.get_group());
          constexpr int kQSlots = Hkv * kQPerHead;
          int const q_slot = my_h * kQPerHead + my_q;
          float* r_o = reinterpret_cast<float*>(slm_k);
          float* r_max = r_o + kQSlots * 4 * 4 * kD;
          float* r_sum = r_max + kQSlots * 4 * 4;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            int const base = ((q_slot * 4 + my_kv) * 4 + m) * kD;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) r_o[base + ns * 16 + lane] = acc_o[ns][m];
            if (lane == 0) {
              r_max[(q_slot * 4 + my_kv) * 4 + m] = row_max[m];
              r_sum[(q_slot * 4 + my_kv) * 4 + m] = row_sum[m];
            }
          }
          sycl::group_barrier(it.get_group());
          if (my_kv != 0) return;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            float gmax = -INFINITY;
            #pragma unroll
            for (int kv = 0; kv < 4; ++kv) gmax = sycl::fmax(gmax, r_max[(q_slot * 4 + kv) * 4 + m]);
            float gsum = 0.f;
            float w[4];
            #pragma unroll
            for (int kv = 0; kv < 4; ++kv) {
              float const km = r_max[(q_slot * 4 + kv) * 4 + m];
              w[kv] = (km == -INFINITY) ? 0.f : sycl::native::exp2(km - gmax);
              gsum += r_sum[(q_slot * 4 + kv) * 4 + m] * w[kv];
            }
            row_max[m] = gmax;
            row_sum[m] = gsum;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
              float acc = 0.f;
              #pragma unroll
              for (int kv = 0; kv < 4; ++kv) {
                acc += r_o[((q_slot * 4 + kv) * 4 + m) * kD + ns * 16 + lane] * w[kv];
              }
              acc_o[ns][m] = acc;
            }
          }
        }

        if (p.splits == 1) {
          float inv_sum[4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) inv_sum[m] = scale_v / row_sum[m];
          cutlass::bfloat16_t* o_batch = p.O + int64_t(b) * p.o_batch_stride;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            cutlass::bfloat16_t* op = o_batch + int64_t(q_row0 + m) * kD;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
              op[ns * 16 + lane] = cutlass::bfloat16_t(acc_o[ns][m] * inv_sum[m]);
            }
          }
        } else {
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            size_t const ridx = (size_t(b) * kHq + (q_row0 + m)) * p.splits + sp;
            if (lane == 0) {
              p.partial_max[ridx] = row_max[m];
              p.partial_sum[ridx] = row_sum[m];
            }
            float* pop = p.partial_o + ridx * kD;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
              pop[ns * 16 + lane] = acc_o[ns][m];
            }
          }
        }
      });
    });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
    EventManager::getInstance().addEvent(ev);
#endif

    if (p.splits > 1) {
      int const nrows = p.B * kHq;
      int const nwg_red = (nrows + 3) / 4;
      auto ev2 = queue_->submit([&](sycl::handler& h) {
        h.depends_on(ev);
        auto props = syclex::properties{syclex::sub_group_size<16>};
        h.parallel_for(sycl::nd_range<1>(size_t(nwg_red) * 64, 64), props, [=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          int const row = int(it.get_group_linear_id()) * 4 + int(sg.get_group_linear_id());
          if (row >= nrows) return;
          int const lane = int(sg.get_local_linear_id());
          int const b = row / kHq;
          int const hq = row % kHq;
          float const scale_v = p.descale_v != nullptr ? *p.descale_v : 1.0f;
          float gmax = -INFINITY;
          for (int s = 0; s < p.splits; ++s) gmax = sycl::fmax(gmax, p.partial_max[size_t(row) * p.splits + s]);
          float gsum = 0.f;
          float acc[16] = {0.f};
          for (int s = 0; s < p.splits; ++s) {
            size_t const ridx = size_t(row) * p.splits + s;
            float const sm = p.partial_max[ridx];
            float w = (sm == -INFINITY) ? 0.f : sycl::native::exp2(sm - gmax);
            gsum += p.partial_sum[ridx] * w;
            float const* src = p.partial_o + ridx * kD;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) acc[ns] += src[ns * 16 + lane] * w;
          }
          float const inv = scale_v / gsum;
          cutlass::bfloat16_t* dst = p.O + int64_t(b) * p.o_batch_stride + int64_t(hq) * kD;
          #pragma unroll
          for (int ns = 0; ns < 16; ++ns) dst[ns * 16 + lane] = cutlass::bfloat16_t(acc[ns] * inv);
        });
      });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
      EventManager::getInstance().addEvent(ev2);
#endif
    }
  }
};

} // namespace blhd_flat

inline bool fmha_blhd_flat_decode_eligible(FmhaFwdArguments const& args) {
  if (!fmha_blhd_layout(args)) return false;
  if (args.batch < 16) return false;
  if (args.seq_len_qo != 1) return false;
  if (args.is_causal && args.seq_len_kv > 1) return false;
  if (args.head_size_qk != 256 || args.head_size_vo != 256) return false;
  if (args.page_size > 0 && (args.page_size < 64 || args.page_size % 64 != 0)) return false;
  int const kv_len = args.seq_len_kv + args.seq_len_kv_cache;
  if (kv_len < 512) return false;
  if (args.num_heads_kv <= 0 || args.num_heads_q % args.num_heads_kv != 0) return false;
  int const g = args.num_heads_q / args.num_heads_kv;
  return (args.num_heads_kv == 4 && (g == 16 || g == 4)) ||
         (args.num_heads_kv == 2 && g == 8);
}

template <int Hkv, int G>
struct XeFmhaFwdBlhdFlatDecodeConfig {
  using TileConfiguration = XeFmhaFwdBlhdFlatDecodeConfig;
  static constexpr int kKvTileSize = blhd_flat::kTileK;
  static constexpr bool kDisableGqaKVPrefetch = true;
  static constexpr bool kKvDequantEnabled = false;
  static constexpr bool kKvDequantOnly = false;
  static constexpr bool kFullFp8Qkv = false;
  struct Traits {
    static constexpr bool kGqaFusion = true;
  };

  template <bool isVarLen, class Scheduler, bool DisableGqaKVPrefetch = true,
            bool BlhdLayout = true, bool PagedKVOnly = false,
            bool DisableSplitKVPrefetch = false, bool DecodeVarLen = false,
            bool FastExp = false>
  static cutlass::Status make_operation(FmhaFwdArguments const& args,
                                        std::unique_ptr<FmhaFwdOperation>& operation) {
    // fast_exp is not implemented for the flat decode kernel.
    if constexpr (FastExp) return cutlass::Status::kErrorNotSupported;
    auto op = std::make_unique<blhd_flat::BlhdFlatDecodeOperation<Hkv, G>>();
    cutlass::Status status = op->initialize(args);
    if (status != cutlass::Status::kSuccess) return status;
    operation = std::move(op);
    return cutlass::Status::kSuccess;
  }
};

} // namespace MHA_NAMESPACE::device::detail

#endif // INTEL_TARGET_XE35
