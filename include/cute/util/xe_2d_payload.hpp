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

// Block 2D address payloads and the vISA block-2D messages that use them directly, for kernels
// that issue raw (non-CuTe-atom) 2D loads, stores and prefetches (Xe3 / CRI). The payload
// builtins are declared here; the CuTe 2D copy traits (cute/atom/copy_traits_xe_2d.hpp) use them
// too.
//
//   block_2d_payload      create a payload over a row-major surface (real width, height, pitch)
//   Block2D               a payload with its set / add / rebase operations
//   block_2d_load_d32 / _d16 / _d8, block_2d_prefetch, block_2d_store_*   the messages

#include <cstdint>

#include <cute/config.hpp>
#include <cute/util/sycl_vec.hpp>

// 2D block payload intrinsics
SYCL_EXTERNAL extern "C" int* __builtin_IB_subgroup_createBlock2DAddressPayload(uint64_t base, int width_minus_one, int height_minus_one, int pitch_minus_one,
                                                                                int blockX, int blockY, int blockWidth, int blockHeight, int numBlocks);
SYCL_EXTERNAL extern "C" int* __builtin_IB_subgroup_copyBlock2DAddressPayload(int* AP);

SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_addBlock2DAddressPayloadBlockX(int* addrPayload, int blockX);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_addBlock2DAddressPayloadBlockY(int* addrPayload, int blockY);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(int* addrPayload, int blockX);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(int* addrPayload, int blockY);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadBase(int* addrPayload, uint64_t base);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadWidth(int* addrPayload, int width_minus_one);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadHeight(int* addrPayload, int height_minus_one);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_setBlock2DAddressPayloadPitch(int* addrPayload, int pitch_minus_one);

namespace cute {
namespace intel {

// A payload over a row-major surface of `height` rows of `width_bytes` bytes, rows `pitch_bytes`
// apart, for messages of block_width x block_height elements (num_blocks of them side by side)
// at (x, y) elements / rows. Takes the real width, height and pitch: the builtin's minus-one
// encoding stays here. The base must be 64-byte aligned (see block_2d_payload_unaligned).
CUTE_DEVICE int *
block_2d_payload(void const *base, int width_bytes, int height, int pitch_bytes,
                 int block_width, int block_height, int num_blocks = 1, int x = 0, int y = 0) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<uint64_t>(base), width_bytes - 1, height - 1, pitch_bytes - 1, x, y,
      block_width, block_height, num_blocks);
#else
  return nullptr;
#endif
}

// As block_2d_payload for a base that is only element aligned: the misalignment below 64 bytes
// moves into the surface (base rounded down, width grown) and into X (elem_bytes per element).
CUTE_DEVICE int *
block_2d_payload_unaligned(void const *base, int width_bytes, int height, int pitch_bytes,
                           int elem_bytes, int block_width, int block_height, int num_blocks = 1,
                           int x = 0, int y = 0) {
#ifdef __SYCL_DEVICE_ONLY__
  const uint64_t addr = reinterpret_cast<uint64_t>(base);
  const int mis = static_cast<int>(addr & 63u);
  return block_2d_payload(reinterpret_cast<void const *>(addr - mis), width_bytes + mis, height,
                          pitch_bytes, block_width, block_height, num_blocks,
                          x + mis / elem_bytes, y);
#else
  return nullptr;
#endif
}

CUTE_DEVICE void block_2d_payload_add_x(int *p, int dx) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_addBlock2DAddressPayloadBlockX(p, dx);
#endif
}

CUTE_DEVICE void block_2d_payload_add_y(int *p, int dy) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_addBlock2DAddressPayloadBlockY(p, dy);
#endif
}

CUTE_DEVICE void block_2d_payload_set_x(int *p, int x) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(p, x);
#endif
}

CUTE_DEVICE void block_2d_payload_set_y(int *p, int y) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(p, y);
#endif
}

CUTE_DEVICE void block_2d_payload_set_xy(int *p, int x, int y) {
  block_2d_payload_set_x(p, x);
  block_2d_payload_set_y(p, y);
}

// Move the surface to another (64-byte aligned) base of the same geometry.
CUTE_DEVICE void block_2d_payload_set_base(int *p, void const *base) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBase(p, reinterpret_cast<uint64_t>(base));
#endif
}

// A block 2D payload. `x` is in elements of the message's data size (bytes for d8, dwords for
// d32); width and pitch are always bytes. The base must be 64-byte aligned.
struct Block2D {
  int *payload = nullptr;

  Block2D() = default;
  CUTE_DEVICE Block2D(int *p) : payload(p) {}   // a bare payload from block_2d_payload

  CUTE_DEVICE void init(void const *base, uint32_t width_bytes, uint32_t height,
                        uint32_t pitch_bytes, int block_w, int block_h, int blocks) {
    payload = block_2d_payload(base, static_cast<int>(width_bytes), static_cast<int>(height),
                               static_cast<int>(pitch_bytes), block_w, block_h, blocks);
  }
  CUTE_DEVICE void set_xy(int x, int y) const { block_2d_payload_set_xy(payload, x, y); }
  CUTE_DEVICE void set_x(int x) const { block_2d_payload_set_x(payload, x); }
  CUTE_DEVICE void set_y(int y) const { block_2d_payload_set_y(payload, y); }
  CUTE_DEVICE void add_x(int dx) const { block_2d_payload_add_x(payload, dx); }
  CUTE_DEVICE void add_y(int dy) const { block_2d_payload_add_y(payload, dy); }
  CUTE_DEVICE void set_base(void const *base) const { block_2d_payload_set_base(payload, base); }

  template <int Field>
  CUTE_DEVICE void set_field(int32_t value) const {
    static_assert(Field == 2 || Field == 3 || Field == 4 || Field == 5 || Field == 6,
                  "Only surface width/height/pitch or block X/Y payload fields can be set.");
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile(
        "{\n"
        ".decl PAYLOAD_D v_type=G type=D num_elts=8 alias=<%0,0>\n"
        ".decl VAL_D v_type=G type=D num_elts=1 alias=<%1,0>\n"
        "mov (M1_NM, 1) PAYLOAD_D(0,%2)<1> VAL_D(0,0)<0;1,0>\n"
        "}\n"
        :
        : "rw.u"(payload), "rw.u"(value), "P"(Field));
#else
    (void) value;
    CUTE_INVALID_CONTROL_PATH("Xe 2D payload updates are only available on SYCL device.");
#endif
  }
};

// ---------------------------------------------------------------------------------------
// Block 2D messages through a payload. DX / DY are static offsets from the payload's (x, y),
// in message elements / rows, in the order of set_xy and of the message address. Out-of-surface
// rows and columns of a store are dropped; loads read them as zero.
//
// Message limits (the ones XE_Copy_Op_2D_Base and XE_STORE_2D check for the CuTe atoms): a load
// or prefetch is at most 32 rows, a store at most 8; a message is at most 64 bytes wide across
// all its blocks (bits x width <= 512); a load takes 1, 2 or 4 blocks side by side. The two
// stores below have the fixed 16 x 8 shape of a DPAS C atom, inside these limits.

// d32 load, W dwords x H rows, not transposed: GRF r <- row (y + DY + r), lane n <- dword
// (x + DX + n) (W = 16).
template <int W, int H, int DX = 0, int DY = 0, class T>
CUTE_DEVICE void block_2d_load_d32(Block2D const &p, T &dst) {
  static_assert(H >= 1 && H <= 32, "block 2D load: at most 32 rows");
  static_assert(W >= 1 && 32 * W <= 512, "block 2D load: at most 64 bytes wide (bits x width <= 512)");
  static_assert(int(sizeof(T)) * 16 == W * H * 4, "destination size must match the block");
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %0:d32.%2x%3nn flat[%1+(%4,%5)]"
               : "=rw"(dst)
               : "rw.u"(p.payload), "P"(W), "P"(H), "P"(DX), "P"(DY));
#endif
}

// d16, NB blocks of 16 elements x H rows side by side, not transposed: block b holds columns
// x + DX + 16 b .. + 15, row-major (32 bytes a row), in its own H / 2 GRFs.
template <int NB, int H, int DX = 0, int DY = 0, class T>
CUTE_DEVICE void block_2d_load_d16(Block2D const &p, T &dst) {
  static_assert(H >= 1 && H <= 32, "block 2D load: at most 32 rows");
  static_assert(NB >= 1 && 16 * 16 * NB <= 512,
                "block 2D load: at most 64 bytes wide (bits x width <= 512), so 1 or 2 blocks of 16");
  static_assert(int(sizeof(T)) * 16 == NB * H * 32, "destination size must match the blocks");
#ifdef __SYCL_DEVICE_ONLY__
  // Volatile as every message here: the payload register is the same operand before and after
  // a set / add, so two non-volatile loads through it would be merged into one.
  asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %0:d16.%2x16x%3nn flat[%1+(%4,%5)]"
               : "=rw"(dst)
               : "rw.u"(p.payload), "P"(NB), "P"(H), "P"(DX), "P"(DY));
#endif
}

// d8, `Count` blocks of BW bytes x H rows side by side, row-major per block (BW bytes a row).
template <int Count, int BW, int H, int DX = 0, int DY = 0, class T>
CUTE_DEVICE void block_2d_load_d8(Block2D const &p, T &dst) {
  static_assert(H >= 1 && H <= 32, "block 2D load: at most 32 rows");
  static_assert(Count == 1 || Count == 2 || Count == 4, "block 2D load: 1, 2 or 4 blocks");
  static_assert(BW >= 1 && 8 * BW * Count <= 512,
                "block 2D load: at most 64 bytes wide (bits x width <= 512)");
  static_assert(int(sizeof(T)) * 16 == Count * BW * H, "destination size must match the blocks");
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %0:d8.%2x%3x%4nn flat[%1+(%5,%6)]"
               : "=rw"(dst)
               : "rw.u"(p.payload), "P"(Count), "P"(BW), "P"(H), "P"(DX), "P"(DY));
#endif
}

// Prefetch (no destination) of a Bits-wide W x H block.
template <int Bits, int W, int H, int DX = 0, int DY = 0>
CUTE_DEVICE void block_2d_prefetch(Block2D const &p) {
  static_assert(Bits == 8 || Bits == 16 || Bits == 32 || Bits == 64,
                "block 2D prefetch: 8, 16, 32 or 64-bit elements");
  static_assert(H >= 1 && H <= 32, "block 2D prefetch: at most 32 rows");
  static_assert(W >= 1 && Bits * W <= 512,
                "block 2D prefetch: at most 64 bytes wide (bits x width <= 512)");
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_load_block2d.ugm.ca.ca.uc (M1, 1)  %%null:d%1.%2x%3nn flat[%0+(%4,%5)]"
               :: "rw.u"(p.payload), "P"(Bits), "P"(W), "P"(H), "P"(DX), "P"(DY));
#endif
}

// d32 store of one 8 x 16 fp32 DPAS C atom (GRF r = row r, lane n = column n).
template <int DX = 0, int DY = 0, class T>
CUTE_DEVICE void block_2d_store_d32_16x8(Block2D const &p, T const &src) {
  static_assert(sizeof(T) * 16 == 8 * 16 * 4, "an 8 x 16 fp32 atom");
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_store_block2d.ugm (M1, 1)  flat[%1+(%2,%3)]  %0:d32.16x8nn"
               :: "rw"(src), "rw.u"(p.payload), "P"(DX), "P"(DY));
#endif
}

// bf16 store of one 8 x 16 fp32 DPAS C atom: round-to-nearest-even convert (`mov :bf <- :f`)
// into the row-major 8 x 16 bf16 image (row r at bytes 32 r), then one d16 16 x 8 store.
// Matches Xe_Reorder<ReorderKind::UU, float, bfloat16_t>::Converter (round to nearest even);
// differs on ties from Xe_Reorder<ReorderKind::UU, float, bfloat16_t,
// cutlass::FloatRoundStyle::round_half_ulp_truncate_unguarded>::Converter (half-ulp add, then
// truncation).
template <int DX = 0, int DY = 0, class T>
CUTE_DEVICE void block_2d_store_bf16_16x8(Block2D const &p, T const &src) {
  static_assert(sizeof(T) * 16 == 8 * 16 * 4, "an 8 x 16 fp32 atom");
#ifdef __SYCL_DEVICE_ONLY__
  uint4 packed;
  asm("{\n"
      ".decl B2D_IN_F v_type=G type=F num_elts=128 alias=<%1,0>\n"
      ".decl B2D_OUT_BF v_type=G type=BF num_elts=128 alias=<%0,0>\n"
      "mov (M1_NM, 32) B2D_OUT_BF(0,0)<1> B2D_IN_F(0,0)<1;1,0>\n"
      "mov (M1_NM, 32) B2D_OUT_BF(1,0)<1> B2D_IN_F(2,0)<1;1,0>\n"
      "mov (M1_NM, 32) B2D_OUT_BF(2,0)<1> B2D_IN_F(4,0)<1;1,0>\n"
      "mov (M1_NM, 32) B2D_OUT_BF(3,0)<1> B2D_IN_F(6,0)<1;1,0>\n"
      "}\n"
      : "=rw"(packed)
      : "rw"(src));
  asm volatile("lsc_store_block2d.ugm (M1, 1)  flat[%1+(%2,%3)]  %0:d16.16x8nn"
               :: "rw"(packed), "rw.u"(p.payload), "P"(DX), "P"(DY));
#endif
}

} // namespace intel
} // namespace cute
