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
    \brief BLHD-only flattened-SLM decode kernel for FP8 E4M3 KV (hdim=256 bf16 Q fixed-length
    and hdim=128 fp8_e4m3 Q paged varlen) on Xe35.

    In BLHD (NHD) layout, K/V have shape [B, L, Hkv, D] (or paged [num_pages, page_size, Hkv, D]).
    A single-head work-group strides by Hkv * D bytes between tokens, losing DRAM efficiency.
    This kernel assigns all Hkv heads of one batch (or split) to one 16-subgroup work-group,
    cooperatively loads K/V as flattened (token, head) rows with pitch = D bytes into SLM,
    and runs per-head FP8 DPAS Q*K^T and P*V from SLM. BHLD paths are untouched.
*/
#pragma once

#include "cutlass/cutlass.h"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#include "cutlass/bfloat16.h"
#include "cutlass/float8.h"
#include "cutlass/util/sycl_event_manager.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "mha_fwd_arguments.hpp"
#include "device/mha_fwd_dispatch.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device::detail {

namespace blhd_flat {

constexpr int kTileK = 64;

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

inline __attribute__((always_inline)) void dpas_bf16_4x16x16(Vec4f& d, Vec2u const& a, Vec8u const& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
    "{\n"
    ".decl DST     v_type=G type=f num_elts=64 alias=<%0,0>\n"
    ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
    ".decl SRC2_UD v_type=G type=UD num_elts=32 alias=<%1,0>\n"
    "dpas.bf.bf.8.4 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
    "}\n"
    : "+rw"(d) : "rw"(a), "rw"(b)
  );
#else
  (void)d; (void)a; (void)b;
#endif
}

inline __attribute__((always_inline)) void dpas_bf16_4x16x16_init(Vec4f& d, Vec2u const& a, Vec8u const& b) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
    "{\n"
    ".decl DST     v_type=G type=f num_elts=64 alias=<%0,0>\n"
    ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
    ".decl SRC2_UD v_type=G type=UD num_elts=32 alias=<%1,0>\n"
    "dpas.bf.bf.8.4 (M1, 16) DST.0 %%null.0 SRC1_UD.0 SRC2_UD(0,0)\n"
    "}\n"
    : "=rw"(d) : "rw"(a), "rw"(b)
  );
#else
  (void)d; (void)a; (void)b;
#endif
}

// Four e4m3 bytes of a lane -> two dwords of bf16 pairs (k, k+1), (k+2, k+3): the bf16 DPAS B order.
inline __attribute__((always_inline)) Vec2u cvt_e4m3x4_to_bf16x4(uint32_t w) {
#ifdef __SYCL_DEVICE_ONLY__
  Vec2u out;
  asm(
    "{\n"
    ".decl IN_B v_type=G type=B num_elts=64 alias=<%1,0>\n"
    ".decl OUT_HF v_type=G type=HF num_elts=64 alias=<%0,0>\n"
    ".decl OUT_UW v_type=G type=UW num_elts=64 alias=<%0,0>\n"
    ".decl TMP_F v_type=G type=F num_elts=64 align=32\n"
    ".decl TMP_UW v_type=G type=UW num_elts=128 alias=<TMP_F,0>\n"
    "fcvt (M1_NM, 32) OUT_HF(0,0)<1> IN_B(0,0)<4;2,1>\n"
    "fcvt (M1_NM, 32) OUT_HF(1,0)<1> IN_B(0,2)<4;2,1>\n"
    "mov (M1_NM, 32) TMP_F(0,0)<1> OUT_HF(0,0)<1;1,0>\n"
    "mov (M1_NM, 32) TMP_F(2,0)<1> OUT_HF(1,0)<1;1,0>\n"
    "mov (M1_NM, 32) OUT_UW(0,0)<1> TMP_UW(0,1)<2;1,0>\n"
    "mov (M1_NM, 32) OUT_UW(1,0)<1> TMP_UW(2,1)<2;1,0>\n"
    "}\n"
    : "=rw"(out) : "rw"(w)
  );
  return out;
#else
  (void)w;
  return Vec2u{0u, 0u};
#endif
}

inline __attribute__((always_inline)) uint32_t f32_to_bf16_bits(float f) {
  return uint32_t(cutlass::bfloat16_t(f).raw());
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
#ifdef __SYCL_DEVICE_ONLY__
  uint32_t v0, v1, v2, v3;
  asm(
    "{\n"
    ".decl WP0 v_type=G type=UB num_elts=64 alias=<%4,0>\n"
    ".decl WP1 v_type=G type=UB num_elts=64 alias=<%5,0>\n"
    ".decl WP2 v_type=G type=UB num_elts=64 alias=<%6,0>\n"
    ".decl WP3 v_type=G type=UB num_elts=64 alias=<%7,0>\n"
    ".decl VP0 v_type=G type=UB num_elts=64 alias=<%0,0>\n"
    ".decl VP1 v_type=G type=UB num_elts=64 alias=<%1,0>\n"
    ".decl VP2 v_type=G type=UB num_elts=64 alias=<%2,0>\n"
    ".decl VP3 v_type=G type=UB num_elts=64 alias=<%3,0>\n"
    "mov (M1_NM, 16) VP0(0,0)<4> WP0(0,0)<4;1,0>\n"
    "mov (M1_NM, 16) VP0(0,1)<4> WP1(0,0)<4;1,0>\n"
    "mov (M1_NM, 16) VP0(0,2)<4> WP2(0,0)<4;1,0>\n"
    "mov (M1_NM, 16) VP0(0,3)<4> WP3(0,0)<4;1,0>\n"
    "mov (M1_NM, 16) VP1(0,0)<4> WP0(0,1)<4;1,0>\n"
    "mov (M1_NM, 16) VP1(0,1)<4> WP1(0,1)<4;1,0>\n"
    "mov (M1_NM, 16) VP1(0,2)<4> WP2(0,1)<4;1,0>\n"
    "mov (M1_NM, 16) VP1(0,3)<4> WP3(0,1)<4;1,0>\n"
    "mov (M1_NM, 16) VP2(0,0)<4> WP0(0,2)<4;1,0>\n"
    "mov (M1_NM, 16) VP2(0,1)<4> WP1(0,2)<4;1,0>\n"
    "mov (M1_NM, 16) VP2(0,2)<4> WP2(0,2)<4;1,0>\n"
    "mov (M1_NM, 16) VP2(0,3)<4> WP3(0,2)<4;1,0>\n"
    "mov (M1_NM, 16) VP3(0,0)<4> WP0(0,3)<4;1,0>\n"
    "mov (M1_NM, 16) VP3(0,1)<4> WP1(0,3)<4;1,0>\n"
    "mov (M1_NM, 16) VP3(0,2)<4> WP2(0,3)<4;1,0>\n"
    "mov (M1_NM, 16) VP3(0,3)<4> WP3(0,3)<4;1,0>\n"
    "}\n"
    : "=rw"(v0), "=rw"(v1), "=rw"(v2), "=rw"(v3)
    : "rw"(w0), "rw"(w1), "rw"(w2), "rw"(w3)
  );
  return sycl::vec<uint32_t, 4>(v0, v1, v2, v3);
#else
  uint32_t v0 = (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
  uint32_t v1 = ((w0 >> 8) & 0xFFu) | (((w1 >> 8) & 0xFFu) << 8) | (((w2 >> 8) & 0xFFu) << 16) | (((w3 >> 8) & 0xFFu) << 24);
  uint32_t v2 = ((w0 >> 16) & 0xFFu) | (((w1 >> 16) & 0xFFu) << 8) | (((w2 >> 16) & 0xFFu) << 16) | (((w3 >> 16) & 0xFFu) << 24);
  uint32_t v3 = (w0 >> 24) | ((w1 >> 24) << 8) | ((w2 >> 24) << 16) | ((w3 >> 24) << 24);
  return sycl::vec<uint32_t, 4>(v0, v1, v2, v3);
#endif
}

template <int D>
inline __attribute__((always_inline)) void load_flat_2d_32x16(
    uint8_t const* base, int rows, int xdw, int y, uint32_t* dst) {
#ifdef __SYCL_DEVICE_ONLY__
  int* p = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<uint64_t>(base), D - 1, rows - 1, D - 1, xdw, y, 16, 32, 1);
  cute::XE_LOAD_2D<32, 32, 16, 16>::copy(p, dst);
#else
  (void)base; (void)rows; (void)xdw; (void)y; (void)dst;
#endif
}

template <class ElementQ>
struct Params {
  ElementQ const* Q = nullptr;
  uint8_t const* K = nullptr;
  uint8_t const* V = nullptr;
  cutlass::bfloat16_t* O = nullptr;
  float const* descale_q = nullptr;
  float const* descale_k = nullptr;
  float const* descale_v = nullptr;
  int const* page_table = nullptr;
  int const* cu_seqlens_q = nullptr;
  int const* cu_seqlens_kv = nullptr;
  int const* cu_seqlens_kv_cache = nullptr;
  // Varlen KV lengths read directly; replaces cu_seqlens_kv when set.
  int const* seqused_kv = nullptr;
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

  int varlen_kv_len(int b) const {
    return (seqused_kv != nullptr ? seqused_kv[b] : cu_seqlens_kv[b + 1] - cu_seqlens_kv[b])
        + (cu_seqlens_kv_cache != nullptr ? cu_seqlens_kv_cache[b + 1] - cu_seqlens_kv_cache[b] : 0);
  }
};

template <int Hkv, int G, int D = 256, class ElementQ = cutlass::bfloat16_t, bool IsVarLen = false,
          bool Bf16Mma = false, bool KvBf16 = false>
class BlhdFlatDecodeOperation final : public FmhaFwdOperation {
  static_assert(D == 256 || D == 128);
  static constexpr bool kKvBf16 = KvBf16;
  static constexpr bool kBf16Mma = Bf16Mma || KvBf16;
  static_assert(!kBf16Mma || std::is_same_v<ElementQ, cutlass::bfloat16_t>);
  static_assert((D == 256 && ((Hkv == 4 && (G == 16 || G == 4)) || (Hkv == 2 && G == 8))) ||
                (D == 128 && Hkv == 4 && (G == 16 || G == 8 || G == 4)));
  static constexpr int kD = D;
  static constexpr int kSlmKStride = (kD == 256) ? 68 : 36; // coprime to 8 uint4 banks
  static constexpr int kNCols = kD / 16;
  static constexpr int kQkKs = kD / 32;
  static constexpr int kColBlocks = kD / 64;
  static constexpr int kColShift = (kColBlocks == 4) ? 2 : 1;
  static constexpr int kColMask = kColBlocks - 1;
  static constexpr bool kTwoMsgsPerSg = (kD == 256 && Hkv == 4);
  static constexpr int kSlmVRowU4 = kD / 4;
  static constexpr int kHq = Hkv * G;
  static constexpr int kQPerHead = G / 4;
  static constexpr int kKvSgs = 16 / (Hkv * kQPerHead);
  static constexpr bool kReduceK = (kKvSgs > 1);
  static constexpr int kNs = 4 / kKvSgs;
  static constexpr int kPvKs = (kKvSgs == 1) ? 2 : 1;
  static constexpr int kSgsPerHead = 16 / Hkv;
  static constexpr int kToksPerMsg = 32 / Hkv;
  static constexpr int kTgPerMsg = kToksPerMsg / 4;
  static constexpr size_t kSlmKDwords = Hkv * kTileK * kSlmKStride;
  static constexpr size_t kSlmVDwords = Hkv * (kTileK / 4) * kD;
  // bf16 KV: 2-byte rows, K and V time-share one SLM region (K rows, then V in VNNI-2 pairs of tokens).
  static constexpr int kKvBytes = KvBf16 ? 2 : 1;
  static constexpr int kSlmKStrideBf = kD / 2 + 4;
  static constexpr int kColBlocksBf = kD / 32;
  static constexpr int kColShiftBf = (kColBlocksBf == 8) ? 3 : 2;
  static constexpr int kColMaskBf = kColBlocksBf - 1;
  static constexpr int kMsgsBf = (Hkv * kTileK / 32) * kColBlocksBf / 16;
  static constexpr size_t kSlmUnionDwords =
      std::max<size_t>(size_t(Hkv) * kTileK * kSlmKStrideBf, size_t(Hkv) * (kTileK / 2) * kD);
  static constexpr size_t kSlmTotalDwords = KvBf16 ? kSlmUnionDwords : kSlmKDwords + kSlmVDwords;
  static constexpr bool kFp8Q = std::is_same_v<ElementQ, cutlass::float_e4m3_t>;

  sycl::queue* queue_ = nullptr;
  Params<ElementQ> p_{};

public:
  ~BlhdFlatDecodeOperation() override {
    if (queue_ != nullptr && p_.partial_o != nullptr) {
      sycl::free(p_.partial_o, *queue_);
      sycl::free(p_.partial_max, *queue_);
      sycl::free(p_.partial_sum, *queue_);
    }
  }

  cutlass::Status initialize(FmhaFwdArguments const& args) {
    if (args.queue == nullptr || !args.queue->is_in_order()) {
      return fmha_reject(args, "BLHD flat decode requires a valid in-order SYCL queue");
    }
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.o == nullptr) {
      return fmha_reject(args, "BLHD flat decode requires non-null Q/K/V/O buffers");
    }
    int const kv_len = args.seq_len_kv + args.seq_len_kv_cache;
    if (kv_len <= 0 || args.batch <= 0) {
      return fmha_reject(args, "BLHD flat decode requires positive batch and KV length");
    }
    if (args.page_size > 0 && (args.page_size < kTileK || args.page_size % kTileK != 0)) {
      return fmha_reject(args, "BLHD flat decode requires page_size to be a multiple of 64");
    }
    if (args.page_table != nullptr && (args.page_size <= 0 || args.max_pages_per_seq <= 0
        || int64_t(kv_len) > int64_t(args.max_pages_per_seq) * args.page_size)) {
      return fmha_reject(args, "BLHD flat decode requires valid page_table and page capacity");
    }
    if (args.kv_pool_rows < 0
        || (args.kv_pool_rows > 0 && (args.page_table == nullptr || args.page_size <= 0
            || args.kv_pool_rows % args.page_size != 0))) {
      return fmha_reject(args, "BLHD flat decode requires valid KV pool rows");
    }
    if constexpr (IsVarLen) {
      if (args.page_size <= 0 || args.cu_seqlens_q == nullptr
          || (args.cu_seqlens_kv == nullptr && args.seqused_kv == nullptr)) {
        return fmha_reject(args, "BLHD flat varlen decode requires paged KV and KV lengths");
      }
      if (args.stride_q.batch != kHq * kD || args.stride_o.batch != kHq * kD) {
        return fmha_reject(args, "BLHD flat varlen decode requires packed Q/O batch strides");
      }
    }
    // Verify packed BLHD head/seq strides on K/V (head dim contiguous = kD).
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
    p_.cu_seqlens_q = args.cu_seqlens_q;
    p_.cu_seqlens_kv = args.cu_seqlens_kv;
    p_.cu_seqlens_kv_cache = args.cu_seqlens_kv_cache;
    p_.seqused_kv = args.seqused_kv;
    p_.pages_per_seq = args.page_size > 0 ? (kv_len + args.page_size - 1) / args.page_size : 1;
    p_.max_pages_per_seq = args.page_table != nullptr ? args.max_pages_per_seq : p_.pages_per_seq;
    p_.q_batch_stride = args.stride_q.batch > 0 ? int64_t(args.stride_q.batch) : int64_t(kHq) * kD;
    p_.o_batch_stride = args.stride_o.batch > 0 ? int64_t(args.stride_o.batch) : int64_t(kHq) * kD;
    int64_t const default_kv_batch_stride = args.page_size > 0
        ? int64_t(p_.pages_per_seq) * args.page_size * Hkv * kD
        : int64_t(kv_len) * Hkv * kD;
    p_.k_batch_stride = (args.stride_k.batch > 0 ? int64_t(args.stride_k.batch) : default_kv_batch_stride) * kKvBytes;
    p_.v_batch_stride = (args.stride_v.batch > 0 ? int64_t(args.stride_v.batch) : default_kv_batch_stride) * kKvBytes;

    int const ntiles_total = (kv_len + kTileK - 1) / kTileK;
    int const target_wgs = (kD == 128) ? std::max(64, query_sm_count(*args.queue)) : 64;
    int splits = 1;
    if (args.batch < target_wgs && ntiles_total >= 2) {
      splits = (target_wgs + args.batch - 1) / args.batch;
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
    p_.Q = static_cast<ElementQ const*>(args.q);
    p_.K = static_cast<uint8_t const*>(args.k);
    p_.V = static_cast<uint8_t const*>(args.v);
    p_.O = static_cast<cutlass::bfloat16_t*>(args.o);
    p_.descale_q = args.descale_q;
    p_.descale_k = args.descale_k;
    p_.descale_v = args.descale_v;
    p_.page_table = args.page_table;
    p_.cu_seqlens_q = args.cu_seqlens_q;
    p_.cu_seqlens_kv = args.cu_seqlens_kv;
    p_.cu_seqlens_kv_cache = args.cu_seqlens_kv_cache;
    p_.seqused_kv = args.seqused_kv;
  }

  void run() override {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    Params<ElementQ> const p = p_;
    int const nwg = p.B * p.splits;
    int const tiles_per_page = p.page_size > 0 ? p.page_size / kTileK : 0;

    auto ev = queue_->submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(kSlmTotalDwords), h);
      auto props = syclex::properties{syclex::sub_group_size<16>, intelex::grf_size<512>};
      // Deprecated parallel_for(range, props, kernel). A functor with get(properties_tag) replaces it but changes
      // how kernel arguments are passed, so switch only after a strict performance comparison.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      h.parallel_for(sycl::nd_range<1>(size_t(nwg) * 256, 256), props, [=](sycl::nd_item<1> it) {
#pragma GCC diagnostic pop
        auto sg = it.get_sub_group();
        int const sgi = int(sg.get_group_linear_id());
        int const lane = int(sg.get_local_linear_id());
        int const wg = int(it.get_group_linear_id());
        int const b = wg / p.splits;
        int const sp = wg % p.splits;

        int const my_h = sgi / kSgsPerHead;
        int const my_sub = sgi % kSgsPerHead;
        int const my_q = kReduceK ? (my_sub / kKvSgs) : my_sub;
        int const my_kv = kReduceK ? (my_sub % kKvSgs) : 0;
        int const q_row0 = my_h * G + my_q * 4;

        int const kv_len_b = IsVarLen ? p.varlen_kv_len(b) : p.kv_len;
        int const ntiles_total = (kv_len_b + kTileK - 1) / kTileK;
        int const tiles_per_split = (ntiles_total + p.splits - 1) / p.splits;
        int const t_start = sp * tiles_per_split;
        int const t_end = std::min(ntiles_total, t_start + tiles_per_split);
        if (t_start >= t_end) {
          if (p.splits > 1 && (!kReduceK || my_kv == 0) && lane == 0) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              size_t const ridx = (size_t(b) * kHq + (q_row0 + m)) * p.splits + sp;
              p.partial_max[ridx] = -INFINITY;
              p.partial_sum[ridx] = 0.f;
            }
          }
          return;
        }

        int page_offset_b = 0;
        if constexpr (IsVarLen) {
          if (p.kv_pool_rows == 0) {
            int local_pages = 0;
            for (int i = lane; i < b; i += 16) {
              int const len_i = p.varlen_kv_len(i);
              local_pages += (len_i + p.page_size - 1) / p.page_size;
            }
            page_offset_b = sycl::reduce_over_group(sg, local_pages, sycl::plus<int>());
          }
        }

        float const scale_q = p.descale_q != nullptr ? *p.descale_q : 1.0f;
        float const scale_k = p.descale_k != nullptr ? *p.descale_k : 1.0f;
        float const scale_v = p.descale_v != nullptr ? *p.descale_v : 1.0f;
        float const inv_scale_q = 1.0f / scale_q;
        // bf16 Q is not quantized for the bf16 MMA, so descale_q does not enter the score scale.
        float const scale_log2e = p.softmax_scale * (kBf16Mma ? 1.0f : scale_q) * scale_k * 1.4426950408889634074f;

        // Load Q into DPAS A layout (quantizing bf16 -> fp8_e4m3 when needed).
        Vec2u q_reg[kBf16Mma ? kD / 16 : kQkKs];
        int const half = lane >> 3;
        int const g = lane & 7;
        int64_t const q_batch_off = IsVarLen
            ? int64_t(p.cu_seqlens_q[b]) * kHq * kD
            : int64_t(b) * p.q_batch_stride;
        ElementQ const* q_batch = p.Q + q_batch_off;
        if constexpr (kBf16Mma) {
          #pragma unroll
          for (int kb = 0; kb < kD / 16; ++kb) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
              int const row = q_row0 + r * 2 + half;
              q_reg[kb][r] = *reinterpret_cast<uint32_t const*>(q_batch + int64_t(row) * kD + kb * 16 + g * 2);
            }
          }
        }
        #pragma unroll
        for (int ks = 0; ks < (kBf16Mma ? 0 : kQkKs); ++ks) {
          int const d0 = ks * 32 + g * 4;
          #pragma unroll
          for (int r = 0; r < 2; ++r) {
            int const row = q_row0 + r * 2 + half;
            if constexpr (kFp8Q) {
              uint8_t const* qp = reinterpret_cast<uint8_t const*>(q_batch + int64_t(row) * kD + d0);
              q_reg[ks][r] = *reinterpret_cast<uint32_t const*>(qp);
            } else {
              cutlass::bfloat16_t const* qp = q_batch + int64_t(row) * kD + d0;
              auto p01 = cvt_f32x2_to_e4m3x2(float(qp[0]) * inv_scale_q, float(qp[1]) * inv_scale_q);
              auto p23 = cvt_f32x2_to_e4m3x2(float(qp[2]) * inv_scale_q, float(qp[3]) * inv_scale_q);
              q_reg[ks][r] = uint32_t(p01[0]) | (uint32_t(p01[1]) << 8)
                           | (uint32_t(p23[0]) << 16) | (uint32_t(p23[1]) << 24);
            }
          }
        }

        Vec4f acc_o[kNCols];
        #pragma unroll
        for (int n = 0; n < kNCols; ++n) acc_o[n] = Vec4f{0.f, 0.f, 0.f, 0.f};
        float row_max[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float row_sum[4] = {0.f, 0.f, 0.f, 0.f};

        int const m0 = kTwoMsgsPerSg ? (sgi * 2) : sgi;
        int const m1 = sgi * 2 + 1;
        int const rb0 = m0 >> kColShift, c0 = m0 & kColMask;
        int const rb1 = m1 >> kColShift, c1 = m1 & kColMask;

        uint32_t* slm_k = slm.get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* slm_v = slm_k + kSlmKDwords;
        auto* slm_v4 = reinterpret_cast<sycl::vec<uint32_t, 4>*>(slm_v);

        int64_t const kv_b_off_k = (p.kv_pool_rows > 0) ? 0
            : (IsVarLen ? int64_t(page_offset_b) * p.page_size * Hkv * kD * kKvBytes
                        : int64_t(b) * p.k_batch_stride);
        int64_t const kv_b_off_v = (p.kv_pool_rows > 0) ? 0
            : (IsVarLen ? int64_t(page_offset_b) * p.page_size * Hkv * kD * kKvBytes
                        : int64_t(b) * p.v_batch_stride);

        bool const has_rem = (kv_len_b % kTileK) != 0;

        auto get_tile_ptrs = [&](int t, uint8_t const*& kb, uint8_t const*& vb, int& srows, int& yoff) {
          if (p.page_size > 0) {
            int const page_local = t / tiles_per_page;
            int const tile_in_page = t % tiles_per_page;
            int const blk = p.page_table != nullptr
                ? p.page_table[int64_t(b) * p.max_pages_per_seq + page_local]
                : page_local;
            int64_t const row0 = int64_t(blk) * p.page_size + int64_t(tile_in_page) * kTileK;
            int64_t const off = row0 * Hkv * kD * kKvBytes;
            kb = p.K + kv_b_off_k + off;
            vb = p.V + kv_b_off_v + off;
            int const valid_toks = (has_rem && t == ntiles_total - 1) ? (kv_len_b - t * kTileK) : kTileK;
            srows = valid_toks * Hkv;
            yoff = 0;
          } else {
            kb = p.K + kv_b_off_k;
            vb = p.V + kv_b_off_v;
            srows = kv_len_b * Hkv;
            yoff = t * kTileK * Hkv;
          }
        };

        if constexpr (kKvBf16) {
          constexpr int kHalfToks = kToksPerMsg / 2;
          auto* slm_v2 = reinterpret_cast<sycl::vec<uint32_t, 2>*>(slm_k);

          uint8_t const *k_base, *v_base;
          int surf_rows, y_off;
          get_tile_ptrs(t_start, k_base, v_base, surf_rows, y_off);
          uint32_t kbuf[kMsgsBf][32];
          #pragma unroll
          for (int i = 0; i < kMsgsBf; ++i) {
            int const m = sgi * kMsgsBf + i;
            load_flat_2d_32x16<kD * 2>(k_base, surf_rows, (m & kColMaskBf) * 16,
                                       y_off + (m >> kColShiftBf) * 32, kbuf[i]);
          }

          for (int tile = t_start; tile < t_end; ++tile) {
            // The previous tile's PV still reads the V pairs held in this region.
            if (tile > t_start) sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int i = 0; i < kMsgsBf; ++i) {
              int const m = sgi * kMsgsBf + i;
              int const rb = m >> kColShiftBf, c = m & kColMaskBf;
              #pragma unroll
              for (int r = 0; r < 32; ++r) {
                int const h_id = r & (Hkv - 1);
                int const tok = rb * kToksPerMsg + (r / Hkv);
                slm_k[(h_id * kTileK + tok) * kSlmKStrideBf + c * 16 + lane] = kbuf[i][r];
              }
            }

            uint32_t vbuf[kMsgsBf][32];
            #pragma unroll
            for (int i = 0; i < kMsgsBf; ++i) {
              int const m = sgi * kMsgsBf + i;
              load_flat_2d_32x16<kD * 2>(v_base, surf_rows, (m & kColMaskBf) * 16,
                                         y_off + (m >> kColShiftBf) * 32, vbuf[i]);
            }

            sycl::group_barrier(it.get_group());

            Vec4f s_reg[kNs];
            auto const* my_k4 = reinterpret_cast<sycl::vec<uint32_t, 4> const*>(slm_k + my_h * kTileK * kSlmKStrideBf);
            #pragma unroll
            for (int ns = 0; ns < kNs; ++ns) {
              int const tok_idx = (kReduceK ? (my_kv * kNs + ns) : ns) * 16 + lane;
              #pragma unroll
              for (int kb = 0; kb < kD / 16; ++kb) {
                auto lo = my_k4[tok_idx * (kSlmKStrideBf / 4) + kb * 2 + 0];
                auto hi = my_k4[tok_idx * (kSlmKStrideBf / 4) + kb * 2 + 1];
                Vec8u b_reg{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
                if (kb == 0) dpas_bf16_4x16x16_init(s_reg[ns], q_reg[kb], b_reg);
                else         dpas_bf16_4x16x16(s_reg[ns], q_reg[kb], b_reg);
              }
            }

            if (has_rem && tile == ntiles_total - 1) {
              #pragma unroll
              for (int ns = 0; ns < kNs; ++ns) {
                int const gtok = tile * kTileK + (kReduceK ? (my_kv * kNs + ns) : ns) * 16 + lane;
                if (gtok >= kv_len_b) {
                  s_reg[ns] = Vec4f{-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                }
              }
            }

            float rescale[4];
            bool any_rescale = false;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              float bmax = s_reg[0][m];
              if constexpr (kNs == 2) {
                bmax = sycl::fmax(s_reg[0][m], s_reg[1][m]);
              } else if constexpr (kNs == 4) {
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

            Vec2u p_bf[kNs];
            {
              uint32_t pa[kNs], pb[kNs];
              #pragma unroll
              for (int ns = 0; ns < kNs; ++ns) { pa[ns] = 0u; pb[ns] = 0u; }
              #pragma unroll
              for (int m = 0; m < 4; ++m) {
                float const rmax = row_max[m];
                float psum_l = 0.f;
                #pragma unroll
                for (int ns = 0; ns < kNs; ++ns) {
                  float const pv = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[ns][m] * scale_log2e - rmax);
                  psum_l += pv;
                  uint32_t const bits = f32_to_bf16_bits(pv);
                  if (m < 2) pa[ns] |= bits << (m * 16);
                  else       pb[ns] |= bits << ((m - 2) * 16);
                }
                float const psum = sycl::reduce_over_group(sg, psum_l, sycl::plus<float>());
                row_sum[m] = row_sum[m] * rescale[m] + psum;
              }
              #pragma unroll
              for (int ns = 0; ns < kNs; ++ns) {
                uint32_t const a0 = sycl::select_from_group(sg, pa[ns], 2 * g);
                uint32_t const b0 = sycl::select_from_group(sg, pa[ns], 2 * g + 1);
                uint32_t const a1 = sycl::select_from_group(sg, pb[ns], 2 * g);
                uint32_t const b1 = sycl::select_from_group(sg, pb[ns], 2 * g + 1);
                p_bf[ns][0] = (half ? (a0 >> 16) : (a0 & 0xFFFFu)) | ((half ? (b0 >> 16) : (b0 & 0xFFFFu)) << 16);
                p_bf[ns][1] = (half ? (a1 >> 16) : (a1 & 0xFFFFu)) | ((half ? (b1 >> 16) : (b1 & 0xFFFFu)) << 16);
              }
            }

            if (tile > t_start && any_rescale) {
              #pragma unroll
              for (int n = 0; n < kNCols; ++n) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) acc_o[n][m] *= rescale[m];
              }
            }

            // Every subgroup is done reading K; V pairs (two tokens per dword pair) overwrite the region.
            sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int i = 0; i < kMsgsBf; ++i) {
              int const m = sgi * kMsgsBf + i;
              int const rb = m >> kColShiftBf, c = m & kColMaskBf;
              #pragma unroll
              for (int h_id = 0; h_id < Hkv; ++h_id) {
                #pragma unroll
                for (int tp = 0; tp < kHalfToks; ++tp) {
                  int const r0 = 2 * tp * Hkv + h_id;
                  uint32_t const w0 = vbuf[i][r0], w1 = vbuf[i][r0 + Hkv];
                  sycl::vec<uint32_t, 2> o{(w0 & 0xFFFFu) | (w1 << 16), (w0 >> 16) | (w1 & 0xFFFF0000u)};
                  int const row = h_id * (kTileK / 2) + rb * kHalfToks + tp;
                  slm_v2[(row * kD) / 2 + c * 16 + lane] = o;
                }
              }
            }

            if (tile + 1 < t_end) {
              get_tile_ptrs(tile + 1, k_base, v_base, surf_rows, y_off);
              #pragma unroll
              for (int i = 0; i < kMsgsBf; ++i) {
                int const m = sgi * kMsgsBf + i;
                load_flat_2d_32x16<kD * 2>(k_base, surf_rows, (m & kColMaskBf) * 16,
                                           y_off + (m >> kColShiftBf) * 32, kbuf[i]);
              }
            }

            sycl::group_barrier(it.get_group());

            uint32_t const* my_v = slm_k + my_h * (kTileK / 2) * kD;
            #pragma unroll
            for (int ns = 0; ns < kNCols; ++ns) {
              int const col = ns * 16 + lane;
              #pragma unroll
              for (int c = 0; c < kNs; ++c) {
                int const base8 = ((kReduceK ? my_kv * kNs : 0) + c) * 8;
                Vec8u b_reg;
                #pragma unroll
                for (int k = 0; k < 8; ++k) b_reg[k] = my_v[(base8 + k) * kD + col];
                dpas_bf16_4x16x16(acc_o[ns], p_bf[c], b_reg);
              }
            }
          }
        } else {
        uint8_t const *k_base, *v_base;
        int surf_rows, y_off;
        get_tile_ptrs(t_start, k_base, v_base, surf_rows, y_off);
        uint32_t kbuf0[32];
        uint32_t kbuf1[kTwoMsgsPerSg ? 32 : 1];
        load_flat_2d_32x16<kD>(k_base, surf_rows, c0 * 16, y_off + rb0 * 32, kbuf0);
        if constexpr (kTwoMsgsPerSg) {
          load_flat_2d_32x16<kD>(k_base, surf_rows, c1 * 16, y_off + rb1 * 32, kbuf1);
        }

        for (int tile = t_start; tile < t_end; ++tile) {
          #pragma unroll
          for (int r = 0; r < 32; ++r) {
            int const h_id = r & (Hkv - 1);
            int const tok = rb0 * kToksPerMsg + (r / Hkv);
            slm_k[(h_id * kTileK + tok) * kSlmKStride + c0 * 16 + lane] = kbuf0[r];
          }
          if constexpr (kTwoMsgsPerSg) {
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
              int const h_id = r & 3;
              int const tok = rb1 * 8 + (r >> 2);
              slm_k[(h_id * kTileK + tok) * kSlmKStride + c1 * 16 + lane] = kbuf1[r];
            }
          }

          uint32_t vbuf0[32];
          uint32_t vbuf1[kTwoMsgsPerSg ? 32 : 1];
          load_flat_2d_32x16<kD>(v_base, surf_rows, c0 * 16, y_off + rb0 * 32, vbuf0);
          if constexpr (kTwoMsgsPerSg) {
            load_flat_2d_32x16<kD>(v_base, surf_rows, c1 * 16, y_off + rb1 * 32, vbuf1);
          }

          sycl::group_barrier(it.get_group());

          Vec4f s_reg[kNs];
          auto const* my_k4 = reinterpret_cast<sycl::vec<uint32_t, 4> const*>(slm_k + my_h * kTileK * kSlmKStride);
          #pragma unroll
          for (int ns = 0; ns < kNs; ++ns) {
            int const tok_idx = (kReduceK ? (my_kv * kNs + ns) : ns) * 16 + lane;
            #pragma unroll
            for (int ks = 0; ks < kQkKs; ++ks) {
              auto lo = my_k4[tok_idx * (kSlmKStride / 4) + ks * 2 + 0];
              auto hi = my_k4[tok_idx * (kSlmKStride / 4) + ks * 2 + 1];
              if constexpr (kBf16Mma) {
                Vec8u b_lo, b_hi;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                  Vec2u const cl = cvt_e4m3x4_to_bf16x4(lo[j]);
                  Vec2u const ch = cvt_e4m3x4_to_bf16x4(hi[j]);
                  b_lo[2 * j] = cl[0]; b_lo[2 * j + 1] = cl[1];
                  b_hi[2 * j] = ch[0]; b_hi[2 * j + 1] = ch[1];
                }
                if (ks == 0) dpas_bf16_4x16x16_init(s_reg[ns], q_reg[0], b_lo);
                else         dpas_bf16_4x16x16(s_reg[ns], q_reg[ks * 2], b_lo);
                dpas_bf16_4x16x16(s_reg[ns], q_reg[ks * 2 + 1], b_hi);
              } else {
              Vec8u b_reg{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
              if (ks == 0) dpas_hf8_4x16x32_init(s_reg[ns], q_reg[ks], b_reg);
              else         dpas_hf8_4x16x32(s_reg[ns], q_reg[ks], b_reg);
              }
            }
          }

          // Mask out-of-range tokens on the last tile when kv_len is not a multiple of 64.
          if (has_rem && tile == ntiles_total - 1) {
            #pragma unroll
            for (int ns = 0; ns < kNs; ++ns) {
              int const gtok = tile * kTileK + (kReduceK ? (my_kv * kNs + ns) : ns) * 16 + lane;
              if (gtok >= kv_len_b) {
                s_reg[ns] = Vec4f{-INFINITY, -INFINITY, -INFINITY, -INFINITY};
              }
            }
          }

          float rescale[4];
          bool any_rescale = false;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            float bmax = s_reg[0][m];
            if constexpr (kNs == 2) {
              bmax = sycl::fmax(s_reg[0][m], s_reg[1][m]);
            } else if constexpr (kNs == 4) {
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

          // bf16 MMA: P stays bf16 (A operand, 16 tokens per DPAS); row_sum accumulates the fp32 P.
          Vec2u p_bf[kBf16Mma ? kNs : 1];
          if constexpr (kBf16Mma) {
            uint32_t pa[kNs], pb[kNs];
            #pragma unroll
            for (int ns = 0; ns < kNs; ++ns) { pa[ns] = 0u; pb[ns] = 0u; }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              float const rmax = row_max[m];
              float psum_l = 0.f;
              #pragma unroll
              for (int ns = 0; ns < kNs; ++ns) {
                float const pv = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[ns][m] * scale_log2e - rmax);
                psum_l += pv;
                uint32_t const bits = f32_to_bf16_bits(pv);
                if (m < 2) pa[ns] |= bits << (m * 16);
                else       pb[ns] |= bits << ((m - 2) * 16);
              }
              float const psum = sycl::reduce_over_group(sg, psum_l, sycl::plus<float>());
              row_sum[m] = row_sum[m] * rescale[m] + psum;
            }
            // A layout: dword r of lane (g, half) = tokens 2g, 2g+1 of row r * 2 + half.
            #pragma unroll
            for (int ns = 0; ns < kNs; ++ns) {
              uint32_t const a0 = sycl::select_from_group(sg, pa[ns], 2 * g);
              uint32_t const b0 = sycl::select_from_group(sg, pa[ns], 2 * g + 1);
              uint32_t const a1 = sycl::select_from_group(sg, pb[ns], 2 * g);
              uint32_t const b1 = sycl::select_from_group(sg, pb[ns], 2 * g + 1);
              p_bf[ns][0] = (half ? (a0 >> 16) : (a0 & 0xFFFFu)) | ((half ? (b0 >> 16) : (b0 & 0xFFFFu)) << 16);
              p_bf[ns][1] = (half ? (a1 >> 16) : (a1 & 0xFFFFu)) | ((half ? (b1 >> 16) : (b1 & 0xFFFFu)) << 16);
            }
          }

          uint32_t p_col[kNs];
          #pragma unroll
          for (int ns = 0; ns < kNs; ++ns) p_col[ns] = 0;
          #pragma unroll
          for (int m = 0; m < (kBf16Mma ? 0 : 4); ++m) {
            float const rmax = row_max[m];
            if constexpr (kNs == 1) {
              float p0 = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[0][m] * scale_log2e - rmax + 8.f);
              auto c0p = cvt_f32x2_to_e4m3x2(p0, 0.f);
              p_col[0] |= uint32_t(c0p[0]) << (m * 8);
              float psum = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
              row_sum[m] = row_sum[m] * rescale[m] + psum;
            } else if constexpr (kNs == 2) {
              float p0 = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[0][m] * scale_log2e - rmax + 8.f);
              float p1 = (rmax == -INFINITY) ? 0.f : sycl::native::exp2(s_reg[1][m] * scale_log2e - rmax + 8.f);
              auto c01 = cvt_f32x2_to_e4m3x2(p0, p1);
              p_col[0] |= uint32_t(c01[0]) << (m * 8);
              p_col[1] |= uint32_t(c01[1]) << (m * 8);
              float psum = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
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
            for (int n = 0; n < kNCols; ++n) {
              #pragma unroll
              for (int m = 0; m < 4; ++m) acc_o[n][m] *= rescale[m];
            }
          }

          Vec2u p_reg[kPvKs];
          #pragma unroll
          for (int ks = 0; ks < (kBf16Mma ? 0 : kPvKs); ++ks) {
            uint32_t w_r0 = 0, w_r1 = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              int const src = ((g & 3) << 2) + j;
              uint32_t w;
              if constexpr (kNs == 1) {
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
              slm_v4[(h_id * 16 + rb0 * kTgPerMsg + tg) * kSlmVRowU4 + c0 * 16 + lane] = v4_0;
              if constexpr (kTwoMsgsPerSg) {
                auto v4_1 = vnni_pack_4x4(vbuf1[base_r], vbuf1[base_r + 4], vbuf1[base_r + 8], vbuf1[base_r + 12]);
                slm_v4[(h_id * 16 + rb1 * 2 + tg) * kSlmVRowU4 + c1 * 16 + lane] = v4_1;
              }
            }
          }

          if (tile + 1 < t_end) {
            get_tile_ptrs(tile + 1, k_base, v_base, surf_rows, y_off);
            load_flat_2d_32x16<kD>(k_base, surf_rows, c0 * 16, y_off + rb0 * 32, kbuf0);
            if constexpr (kTwoMsgsPerSg) {
              load_flat_2d_32x16<kD>(k_base, surf_rows, c1 * 16, y_off + rb1 * 32, kbuf1);
            }
          }

          sycl::group_barrier(it.get_group());

          uint32_t const* my_v = slm_v + my_h * 16 * kD;
          #pragma unroll
          for (int ns = 0; ns < kNCols; ++ns) {
            int const col = ns * 16 + lane;
            if constexpr (kBf16Mma) {
              #pragma unroll
              for (int c = 0; c < kNs; ++c) {
                int const base4 = ((kReduceK ? my_kv * kNs : 0) + c) * 4;
                Vec8u b_reg;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                  Vec2u const cv = cvt_e4m3x4_to_bf16x4(my_v[(base4 + k) * kD + col]);
                  b_reg[2 * k] = cv[0]; b_reg[2 * k + 1] = cv[1];
                }
                dpas_bf16_4x16x16(acc_o[ns], p_bf[c], b_reg);
              }
            } else if constexpr (kNs == 1) {
              Vec8u b_reg{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
              #pragma unroll
              for (int k = 0; k < 4; ++k) {
                b_reg[k] = my_v[(my_kv * 4 + k) * kD + col];
              }
              dpas_hf8_4x16x32(acc_o[ns], p_reg[0], b_reg);
            } else if constexpr (kNs == 2) {
              Vec8u b_reg;
              #pragma unroll
              for (int k = 0; k < 8; ++k) {
                b_reg[k] = my_v[(my_kv * 8 + k) * kD + col];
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
        }

        if constexpr (kReduceK) {
          sycl::group_barrier(it.get_group());
          constexpr int kQSlots = Hkv * kQPerHead;
          int const q_slot = my_h * kQPerHead + my_q;
          float* r_o = reinterpret_cast<float*>(slm_k);
          float* r_max = r_o + kQSlots * kKvSgs * 4 * kD;
          float* r_sum = r_max + kQSlots * kKvSgs * 4;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            int const base = ((q_slot * kKvSgs + my_kv) * 4 + m) * kD;
            #pragma unroll
            for (int ns = 0; ns < kNCols; ++ns) r_o[base + ns * 16 + lane] = acc_o[ns][m];
            if (lane == 0) {
              r_max[(q_slot * kKvSgs + my_kv) * 4 + m] = row_max[m];
              r_sum[(q_slot * kKvSgs + my_kv) * 4 + m] = row_sum[m];
            }
          }
          sycl::group_barrier(it.get_group());
          if (my_kv != 0) return;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            float gmax = -INFINITY;
            #pragma unroll
            for (int kv = 0; kv < kKvSgs; ++kv) gmax = sycl::fmax(gmax, r_max[(q_slot * kKvSgs + kv) * 4 + m]);
            float gsum = 0.f;
            float w[kKvSgs];
            #pragma unroll
            for (int kv = 0; kv < kKvSgs; ++kv) {
              float const km = r_max[(q_slot * kKvSgs + kv) * 4 + m];
              w[kv] = (km == -INFINITY) ? 0.f : sycl::native::exp2(km - gmax);
              gsum += r_sum[(q_slot * kKvSgs + kv) * 4 + m] * w[kv];
            }
            row_max[m] = gmax;
            row_sum[m] = gsum;
            #pragma unroll
            for (int ns = 0; ns < kNCols; ++ns) {
              float acc = 0.f;
              #pragma unroll
              for (int kv = 0; kv < kKvSgs; ++kv) {
                acc += r_o[((q_slot * kKvSgs + kv) * 4 + m) * kD + ns * 16 + lane] * w[kv];
              }
              acc_o[ns][m] = acc;
            }
          }
        }

        if (p.splits == 1) {
          float inv_sum[4];
          #pragma unroll
          for (int m = 0; m < 4; ++m) inv_sum[m] = scale_v / row_sum[m];
          int64_t const o_batch_off = IsVarLen
              ? int64_t(p.cu_seqlens_q[b]) * kHq * kD
              : int64_t(b) * p.o_batch_stride;
          cutlass::bfloat16_t* o_batch = p.O + o_batch_off;
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            cutlass::bfloat16_t* op = o_batch + int64_t(q_row0 + m) * kD;
            #pragma unroll
            for (int ns = 0; ns < kNCols; ++ns) {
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
            for (int ns = 0; ns < kNCols; ++ns) {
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
        // Deprecated parallel_for(range, props, kernel). A functor with get(properties_tag) replaces it but changes
        // how kernel arguments are passed, so switch only after a strict performance comparison.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        h.parallel_for(sycl::nd_range<1>(size_t(nwg_red) * 64, 64), props, [=](sycl::nd_item<1> it) {
#pragma GCC diagnostic pop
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
          float acc[kNCols] = {0.f};
          for (int s = 0; s < p.splits; ++s) {
            size_t const ridx = size_t(row) * p.splits + s;
            float const sm = p.partial_max[ridx];
            if (sm == -INFINITY) continue;
            float w = sycl::native::exp2(sm - gmax);
            gsum += p.partial_sum[ridx] * w;
            float const* src = p.partial_o + ridx * kD;
            #pragma unroll
            for (int ns = 0; ns < kNCols; ++ns) acc[ns] += src[ns * 16 + lane] * w;
          }
          float const inv = scale_v / gsum;
          int64_t const o_batch_off = IsVarLen
              ? int64_t(p.cu_seqlens_q[b]) * kHq * kD
              : int64_t(b) * p.o_batch_stride;
          cutlass::bfloat16_t* dst = p.O + o_batch_off + int64_t(hq) * kD;
          #pragma unroll
          for (int ns = 0; ns < kNCols; ++ns) dst[ns * 16 + lane] = cutlass::bfloat16_t(acc[ns] * inv);
        });
      });
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
      EventManager::getInstance().addEvent(ev2);
#endif
    }
  }
};

} // namespace blhd_flat

} // namespace MHA_NAMESPACE::device::detail

#endif // INTEL_TARGET_XE35
