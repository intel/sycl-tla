/***************************************************************************************************
* Copyright (C) 2025 Intel Corporation, All rights reserved.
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

// The inline-vISA message macros shared by the Xe copy atoms (copy_xe.hpp, copy_xe_2d.hpp,
// copy_traits_xe_load_store.hpp). A header that uses them includes this file before its atoms and
// copy_xe_message_macros_undef.hpp after them, so none of them reaches an includer.
// Deliberately no include guard: a header re-includes it after an earlier undef.
//
// Every macro takes its operands as arguments; none reads a local of the calling atom.

// The vISA cache-control suffix (L1.L2.L3) of each cache policy. A cache policy is a compile-time
// constant, so the dispatch is an if-constexpr chain that keeps one message per instantiation.
// EMIT(SUFFIX, ...) is called with the suffix of POLICY and the remaining arguments.
//
// DEFAULT_SUFFIX is the suffix of kDefault, which differs between atoms (see XeLoadCachePolicy).
#define CUTE_XE_LOAD_CACHE_DISPATCH(POLICY, DEFAULT_SUFFIX, EMIT, ...)          \
  if constexpr (POLICY == XeLoadCachePolicy::kDefault) {                        \
    EMIT(DEFAULT_SUFFIX, __VA_ARGS__);                                          \
  } else if constexpr (POLICY == XeLoadCachePolicy::kCA_CA_UC) {                \
    EMIT(".ca.ca.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kCA_UC_UC) {                \
    EMIT(".ca.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kUC_CA_UC) {                \
    EMIT(".uc.ca.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kUC_UC_UC) {                \
    EMIT(".uc.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kST_CA_UC) {                \
    EMIT(".st.ca.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kCA_CA_CA) {                \
    EMIT(".ca.ca.ca", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeLoadCachePolicy::kST_CA_CA) {                \
    EMIT(".st.ca.ca", __VA_ARGS__);                                             \
  } else {                                                                      \
    EMIT(".st.uc.uc", __VA_ARGS__);                                             \
  }

// The block 2D and 1D block loads' kDefault: .ca.ca.uc on Xe35, the hardware default elsewhere.
#if (SYCL_INTEL_TARGET == 35)
#define CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE ".ca.ca.uc"
#else
#define CUTE_XE_BLOCK_LOAD_DEFAULT_CACHE ""
#endif

#define CUTE_XE_STORE_CACHE_DISPATCH(POLICY, EMIT, ...)                         \
  if constexpr (POLICY == XeStoreCachePolicy::kDefault) {                       \
    EMIT("", __VA_ARGS__);                                                      \
  } else if constexpr (POLICY == XeStoreCachePolicy::kUC_UC_UC) {               \
    EMIT(".uc.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kUC_UC_WB) {               \
    EMIT(".uc.uc.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kUC_WB_UC) {               \
    EMIT(".uc.wb.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kUC_WB_WB) {               \
    EMIT(".uc.wb.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWT_UC_UC) {               \
    EMIT(".wt.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWT_UC_WB) {               \
    EMIT(".wt.uc.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWT_WB_UC) {               \
    EMIT(".wt.wb.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWT_WB_WB) {               \
    EMIT(".wt.wb.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWB_UC_UC) {               \
    EMIT(".wb.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWB_UC_WB) {               \
    EMIT(".wb.uc.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kWB_WB_UC) {               \
    EMIT(".wb.wb.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kST_UC_UC) {               \
    EMIT(".st.uc.uc", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kST_UC_WB) {               \
    EMIT(".st.uc.wb", __VA_ARGS__);                                             \
  } else if constexpr (POLICY == XeStoreCachePolicy::kST_WB_UC) {               \
    EMIT(".st.wb.uc", __VA_ARGS__);                                             \
  } else {                                                                      \
    static_assert(dependent_false_v<POLICY>, "Unsupported Xe store cache policy"); \
  }

// One block 2D load: DV <- the block at element (X, Y) from the block origin of PAYLOAD, under
// execution mask MASK ("M1", or "M1_NM" to issue it whatever the mask). SHAPE spells the data
// shape from operand %4 on, the operands after Y; e.g. "%4.%5x%6x%7nn" with Bits, count,
// block width, height.
#define CUTE_XE_LOAD_2D_MESSAGE(SUFFIX, MASK, SHAPE, DV, PAYLOAD, X, Y, ...)                    \
  asm volatile ("lsc_load_block2d.ugm" SUFFIX " (" MASK ", 1)  %0:d" SHAPE " flat[%1+(%2,%3)]" \
                : "=rw"(DV) : "rw.u"(PAYLOAD), "P"(X), "P"(Y), __VA_ARGS__)

// One block 2D store of the register operand SRC to the block origin of PAYLOAD.
#define CUTE_XE_STORE_2D_MESSAGE(SUFFIX, SRC, PAYLOAD, BITS, WIDTH, HEIGHT)                     \
  asm ("lsc_store_block2d.ugm" SUFFIX " (M1, 1) flat[%1+(0,0)] %0:d%2.%3x%4nn"              \
       :: "rw"(SRC), "rw.u"(PAYLOAD), "P"(BITS), "P"(WIDTH), "P"(HEIGHT))

// As CUTE_XE_STORE_2D_MESSAGE, storing only the leading DWORDS dwords of SRC (see XE_STORE_2D).
#define CUTE_XE_STORE_2D_LEADING_MESSAGE(SUFFIX, SRC, PAYLOAD, BITS, WIDTH, HEIGHT, DWORDS)     \
  asm ("{\n"                                                                                \
       ".decl D_LO v_type=G type=ud num_elts=%5 alias=<%0,0>\n"                             \
       "lsc_store_block2d.ugm" SUFFIX " (M1, 1) flat[%1+(0,0)] D_LO:d%2.%3x%4nn\n"          \
       "}\n"                                                                                \
       :: "rw"(SRC), "rw.u"(PAYLOAD), "P"(BITS), "P"(WIDTH), "P"(HEIGHT), "P"(DWORDS))

// One 1D block of BYTES (32 to 512) contiguous bytes at the sub-group-uniform address BASE +
// OFFSET bytes of SPACE ("slm" with ADDR "a32", "ugm" with "a64"), to or from consecutive registers
// of DV / SRC: one transposed d32 message, two d32x64t messages at OFFSET and OFFSET + 256 into the
// two register halves for 512 bytes (same register image; each message needs only the block's
// 16 B SLM / 8 B global alignment, a single 512-byte d64x64t message 64 B). Issued whatever the
// execution mask. BASE is "rw", not "rw.u": IGC cannot validate "rw.u" for the result of
// intel::uniform_*_address and fails the kernel build.
#define CUTE_XE_1D_BLOCK_LOAD_MESSAGE(SUFFIX, SPACE, ADDR, DV, BASE, OFFSET, BYTES)             \
  if constexpr (BYTES == 512) {                                                                \
    asm volatile ("{\n"                                                                       \
                  ".decl D_LO v_type=G type=ud num_elts=64 alias=<%0,0>\n"                    \
                  ".decl D_HI v_type=G type=ud num_elts=64 alias=<%0,256>\n"                  \
                  "lsc_load." SPACE SUFFIX " (M1_NM, 1) D_LO:d32x64t flat[%1+%2]:" ADDR "\n"  \
                  "lsc_load." SPACE SUFFIX " (M1_NM, 1) D_HI:d32x64t flat[%1+%3]:" ADDR "\n"  \
                  "}\n"                                                                       \
                  : "=rw"(DV) : "rw"(BASE), "P"(OFFSET), "P"(OFFSET + 256) : "memory");       \
  } else {                                                                                     \
    asm volatile ("lsc_load." SPACE SUFFIX " (M1_NM, 1) %0:d32x%3t flat[%1+%2]:" ADDR "\n"    \
                  : "=rw"(DV) : "rw"(BASE), "P"(OFFSET), "P"(BYTES / 4) : "memory");          \
  }

#define CUTE_XE_1D_BLOCK_PREFETCH_MESSAGE(SUFFIX, BASE, BYTES)                                  \
  if constexpr (BYTES == 512) {                                                                \
    asm volatile ("lsc_load.ugm" SUFFIX " (M1_NM, 1) %%null:d32x64t flat[%0]:a64\n"           \
                  "lsc_load.ugm" SUFFIX " (M1_NM, 1) %%null:d32x64t flat[%0+256]:a64\n"       \
                  :: "rw"(BASE) : "memory");                                                  \
  } else {                                                                                     \
    asm volatile ("lsc_load.ugm" SUFFIX " (M1_NM, 1) %%null:d32x%1t flat[%0]:a64\n"           \
                  :: "rw"(BASE), "P"(BYTES / 4) : "memory");                                  \
  }

#define CUTE_XE_1D_BLOCK_STORE_MESSAGE(SUFFIX, SPACE, ADDR, SRC, BASE, OFFSET, BYTES)           \
  if constexpr (BYTES == 512) {                                                                \
    asm volatile ("{\n"                                                                       \
                  ".decl S_LO v_type=G type=ud num_elts=64 alias=<%1,0>\n"                    \
                  ".decl S_HI v_type=G type=ud num_elts=64 alias=<%1,256>\n"                  \
                  "lsc_store." SPACE SUFFIX " (M1_NM, 1) flat[%0+%2]:" ADDR " S_LO:d32x64t\n" \
                  "lsc_store." SPACE SUFFIX " (M1_NM, 1) flat[%0+%3]:" ADDR " S_HI:d32x64t\n" \
                  "}\n"                                                                       \
                  :: "rw"(BASE), "rw"(SRC), "P"(OFFSET), "P"(OFFSET + 256) : "memory");       \
  } else {                                                                                     \
    asm volatile ("lsc_store." SPACE SUFFIX " (M1_NM, 1) flat[%0+%2]:" ADDR " %1:d32x%3t\n"   \
                  :: "rw"(BASE), "rw"(SRC), "P"(OFFSET), "P"(BYTES / 4) : "memory");          \
  }

// Per-lane loads and stores of COUNT dwords at the per-lane address ADDR (XE_LOAD, XE_STORE).
#define CUTE_XE_LANE_LOAD_MESSAGE(SUFFIX, DV, ADDR, COUNT)                                      \
  asm volatile ("lsc_load.ugm" SUFFIX " (M1, 16) %0:d32x%2 flat[%1]:a64"                     \
                : "=rw"(DV) : "rw"(ADDR), "P"(COUNT))

#define CUTE_XE_LANE_STORE_MESSAGE(SUFFIX, SRC, ADDR, COUNT)                                    \
  asm volatile ("lsc_store.ugm" SUFFIX " (M1, 16) flat[%1]:a64 %0:d32x%2"                    \
                :: "rw"(SRC), "rw"(ADDR), "P"(COUNT))

// As CUTE_XE_LANE_STORE_MESSAGE, by the active lanes whose ACTIVE is not 0: no branch around
// the message, the lanes off in the execution mask store nothing.
#define CUTE_XE_LANE_STORE_IF_MESSAGE(SUFFIX, SRC, ADDR, ACTIVE, COUNT)                         \
  asm volatile ("{\n"                                                                        \
                ".decl ACT v_type=G type=d num_elts=16 align=dword alias=<%2, 0>\n"          \
                ".decl P1 v_type=P num_elts=16\n"                                            \
                "cmp.ne (M1, 16) P1 ACT(0,0)<1;1,0> 0x0:d\n"                                 \
                "(P1) lsc_store.ugm" SUFFIX " (M1, 16) flat[%0]:a64 %1:d32x%3\n"             \
                "}\n" :: "rw"(ADDR), "rw"(SRC), "rw"(ACTIVE), "P"(COUNT) : "memory")
