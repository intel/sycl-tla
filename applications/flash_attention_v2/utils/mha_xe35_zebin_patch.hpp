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
    \brief Shared Level Zero Xe3p zebin extraction, ELF .text section traversal,
    Xe3p 128-bit EU ISA bitfield helpers, EMVEC pattern helpers, and per-(context, device)
    patched sycl::kernel cache.

    Why binary patching is used: inline vISA does not expose Xe3p ARF acc0..acc7 retargeting
    or {Atomic} write-combine flags on sub-byte packing moves. The unpatched kernels use normal
    GRF temporaries and are numerically bit-exact, so falling back to the unpatched kernel is
    always safe if Level Zero patching is unavailable or no pattern matches.
*/
#pragma once

#include "cutlass/cutlass.h"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <elf.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace MHA_NAMESPACE::device::detail {

// -------------------------------------------------------------------------------------------------
// Xe3p 128-bit EU instruction encoding (lo = bits [63:0], hi = bits [127:64])
// -------------------------------------------------------------------------------------------------
inline constexpr uint32_t kXe35OpMath       = 0x38u; // math.* (exp = fc 3 in hi[31:28])
inline constexpr uint32_t kXe35OpMad        = 0x5Bu; // mad
inline constexpr uint32_t kXe35OpMov        = 0x61u; // mov
inline constexpr uint32_t kXe35ExecSize16   = 4u;    // lo[20:18] == 4 -> ExecSize 16
inline constexpr uint32_t kXe35ExecSize32   = 5u;    // lo[20:18] == 5 -> ExecSize 32
inline constexpr uint32_t kXe35MathFcExp    = 3u;    // hi[31:28] == 3 -> math.exp
inline constexpr uint32_t kXe35TypeUb       = 0x00u; // lo[39:35] == 0x00 -> :ub
inline constexpr uint32_t kXe35TypeHf       = 0x12u; // lo[39:35] == 0x12 -> :hf
inline constexpr uint32_t kXe35TypeF        = 0x14u;
inline constexpr uint32_t kXe35TypeHf8      = 0x18u; // lo[39:35] == 0x18 -> :hf8
inline constexpr uint32_t kXe35HStride2     = 2u;    // lo[49:48] == 2 -> <2>
inline constexpr uint32_t kXe35HStride4     = 3u;    // lo[49:48] == 3 -> <4>
inline constexpr uint32_t kXe35ArfAccBase   = 0x20u; // ARF register base for acc0..acc7
inline constexpr uint32_t kXe35SwsbMask     = 0x3FFu;
inline constexpr uint32_t kXe35MaxGrfs      = 512u;

// Xe3p SWSB in-order pipeline distance encodings (lo[17:8], d in 1..7).
inline constexpr uint32_t xe35_swsb_none()        { return 0x00u; }
inline constexpr uint32_t xe35_swsb_all(uint32_t d)   { return 0x08u + d; } // {A@d}
inline constexpr uint32_t xe35_swsb_float(uint32_t d) { return 0x10u + d; } // {F@d}
inline constexpr uint32_t xe35_swsb_int(uint32_t d)   { return 0x18u + d; } // {I@d}
inline constexpr uint32_t xe35_swsb_math(uint32_t d)  { return 0x28u + d; } // {M@d}
inline constexpr bool xe35_is_swsb_regdist_only(uint32_t sw) { return sw <= 0x1Fu; }
inline constexpr bool xe35_is_swsb_int_dist(uint32_t sw)     { return sw >= 0x18u && sw <= 0x1Fu; }

inline uint32_t xe35_opcode(uint64_t lo)        { return uint32_t(lo & 0x7Fu); }
inline bool     xe35_is_compacted(uint64_t lo)  { return ((lo >> 29) & 1u) != 0u; }
inline uint32_t xe35_exec_size(uint64_t lo)     { return uint32_t((lo >> 18) & 7u); }
inline bool     xe35_is_saturating(uint64_t lo) { return ((lo >> 34) & 1u) != 0u; }
inline uint32_t xe35_dst_type(uint64_t lo)      { return uint32_t((lo >> 35) & 0x1Fu); }
inline uint32_t xe35_dst_hstride(uint64_t lo)   { return uint32_t((lo >> 48) & 3u); }
inline uint32_t xe35_dst_subreg(uint64_t lo)    { return uint32_t(((lo >> 33) & 1u) | (((lo >> 51) & 0x1Fu) << 1)); }
inline uint32_t xe35_swsb(uint64_t lo)          { return uint32_t((lo >> 8) & kXe35SwsbMask); }
inline uint32_t xe35_math_fc(uint64_t hi)       { return uint32_t((hi >> 28) & 0xFu); }

inline uint32_t xe35_dst_reg(uint64_t lo, uint64_t hi) {
  return uint32_t(((lo >> 56) & 0xFFu) | (((hi >> 32) & 1u) << 8));
}

inline uint32_t xe35_src0_reg(uint64_t hi) {
  return uint32_t(((hi >> 8) & 0xFFu) | (((hi >> 33) & 1u) << 8));
}

inline uint64_t xe35_with_swsb(uint64_t lo, uint32_t swsb) {
  return (lo & ~(uint64_t(kXe35SwsbMask) << 8)) | (uint64_t(swsb & kXe35SwsbMask) << 8);
}

inline uint64_t xe35_with_atomic(uint64_t lo, bool atomic) {
  return atomic ? (lo | (uint64_t(1u) << 32)) : (lo & ~(uint64_t(1u) << 32));
}

// Reads a 16-byte uncompacted EU instruction at `off`; returns false if out of bounds or compacted.
inline bool xe35_read_inst16(uint8_t const* p, size_t nbytes, size_t off,
                             uint64_t& lo, uint64_t& hi) {
  if (off + 16 > nbytes) {
    return false;
  }
  std::memcpy(&lo, p + off, 8);
  if (xe35_is_compacted(lo)) {
    return false;
  }
  std::memcpy(&hi, p + off + 8, 8);
  return true;
}

inline void xe35_write_inst16(uint8_t* p, size_t off, uint64_t lo, uint64_t hi) {
  std::memcpy(p + off, &lo, 8);
  std::memcpy(p + off + 8, &hi, 8);
}

inline void xe35_write_lo(uint8_t* p, size_t off, uint64_t lo) {
  std::memcpy(p + off, &lo, 8);
}

inline void xe35_write_hi(uint8_t* p, size_t off, uint64_t hi) {
  std::memcpy(p + off + 8, &hi, 8);
}

inline uint32_t xe35_get_swsb(uint8_t const* ptr) {
  uint64_t lo = 0;
  std::memcpy(&lo, ptr, 8);
  return xe35_swsb(lo);
}

inline void xe35_set_swsb_at(uint8_t* ptr, uint32_t swsb, bool atomic) {
  uint64_t lo = 0;
  std::memcpy(&lo, ptr, 8);
  lo = xe35_with_atomic(xe35_with_swsb(lo, swsb), atomic);
  std::memcpy(ptr, &lo, 8);
}

inline void xe35_retarget_dst_acc(uint64_t& lo, uint64_t& hi, uint32_t acc_num) {
  // Clear DstRegFile (GRF->ARF at lo[50]), DstRegNum[8] (hi[32]), and write ARF acc_num.
  lo = (lo & ~(1ULL << 50) & ~(0xFFULL << 56)) | (uint64_t(kXe35ArfAccBase + acc_num) << 56);
  hi &= ~(1ULL << 32);
}

inline void xe35_retarget_src0_acc(uint64_t& hi, uint32_t acc_num) {
  // Clear Src0RegFile (GRF->ARF at hi[2]), Src0RegNum[8] (hi[33]), and write ARF acc_num.
  hi = (hi & ~(1ULL << 2) & ~(1ULL << 33) & ~(0xFFULL << 8))
     | (uint64_t(kXe35ArfAccBase + acc_num) << 8);
}

// -------------------------------------------------------------------------------------------------
// Shared EMVEC pattern helpers (used by both BF16 EMVEC32 and FP8 EMVEC64 passes)
// -------------------------------------------------------------------------------------------------
inline bool xe35_is_math_exp16(uint64_t lo, uint64_t hi) {
  return xe35_opcode(lo) == kXe35OpMath &&
         xe35_exec_size(lo) == kXe35ExecSize16 &&
         xe35_math_fc(hi) == kXe35MathFcExp;
}

inline bool xe35_is_emvec_mad(uint64_t lo, uint64_t hi) {
  return xe35_opcode(lo) == kXe35OpMad && xe35_exec_size(lo) == kXe35ExecSize32 &&
         (lo & (1ULL << 50)) && (xe35_dst_type(lo) & ~1u) == kXe35TypeF &&
         xe35_dst_subreg(lo) == 0 && xe35_dst_reg(lo, hi) + 1 < kXe35MaxGrfs;
}

inline bool xe35_has_grf_operands(uint64_t lo, uint64_t hi) {
  return (lo & (1ULL << 50)) && (hi & 0xFFu) == 4u;
}

inline bool xe35_grf_range_hits_live(
    uint32_t reg, uint32_t span,
    uint32_t const* live_lo, uint32_t const* live_hi, size_t live_count) {
  if (span == 0u || live_count == 0u) return false;
  uint32_t const r1 = reg + span - 1u;
  for (size_t i = 0; i < live_count; ++i) {
    if (reg <= live_hi[i] && live_lo[i] <= r1) return true;
  }
  return false;
}

inline uint32_t xe35_alu_dst_elem_bytes(uint64_t lo) {
  uint32_t const dt = xe35_dst_type(lo);
  return (dt == 0x15u) ? 8u : (1u << ((dt >> 1) & 3u));
}

inline uint32_t xe35_alu_dst_lane_bytes(uint64_t lo) {
  uint32_t const hs = xe35_dst_hstride(lo);
  uint32_t const stride = (hs <= 1u) ? 1u : (hs == 2u ? 2u : 4u);
  return stride * xe35_alu_dst_elem_bytes(lo);
}

inline uint32_t xe35_alu_dst_span(uint64_t lo) {
  uint32_t const lanes = 1u << xe35_exec_size(lo);
  uint32_t const nbytes = xe35_dst_subreg(lo) + (lanes - 1u) * xe35_alu_dst_lane_bytes(lo) +
                          xe35_alu_dst_elem_bytes(lo);
  return (nbytes + 63u) / 64u;
}

inline uint32_t xe35_alu_src_span(uint64_t lo, uint64_t hi, bool src1) {
  uint32_t const lanes = 1u << xe35_exec_size(lo);
  uint32_t const bytes = 1u << (src1 ? (hi >> 24) & 3u : (lo >> 40) & 3u);
  uint32_t const offset = ((hi >> (src1 ? 35 : 3)) & 31u) * 2u + (bytes == 1u);
  if (src1) {
    // Xe3p 2-src ALU Src1 uses flat regioning: hi[52] selects scalar (<0;1,0>), otherwise
    // each lane advances by the destination's lane byte stride (Dst.HStride * Dst.TypeSize).
    uint32_t const dst_lane_bytes = xe35_alu_dst_lane_bytes(lo);
    uint32_t const lane_bytes = ((hi >> 52) & 1u) ? 0u : (dst_lane_bytes < bytes ? bytes : dst_lane_bytes);
    return (offset + (lanes - 1u) * lane_bytes + bytes + 63u) / 64u;
  }
  auto stride = [](uint32_t code) { return code == 0 ? 0u : 1u << (code - 1u); };
  uint32_t const width = 1u << ((hi >> 17) & 7u);
  uint32_t const vertical = stride((hi >> 20) & 15u);
  uint32_t const horizontal = stride(hi & 3u);
  uint32_t const last = ((lanes - 1u) / width) * vertical + ((lanes - 1u) % width) * horizontal;
  return (offset + (last + 1u) * bytes + 63u) / 64u;
}

inline uint32_t xe35_sendg_dst_span(uint64_t lo, uint64_t hi) {
  uint32_t const desc = uint32_t((hi >> 48) & 0xFFFFu);
  uint32_t const lsc_op = desc & 0x3Fu;
  if (lsc_op == 0x04u || lsc_op == 0x05u || lsc_op == 0x06u || lsc_op == 0x07u || lsc_op == 0x1Fu) {
    return 0u; // LSC store / fence messages write 0 destination GRFs
  }
  if (lsc_op == 0x00u) { // LSC vector load
    static constexpr uint32_t kVecElems[8] = {1u, 2u, 3u, 4u, 8u, 16u, 32u, 64u};
    uint32_t const vec = kVecElems[(desc >> 7) & 7u];
    bool const transposed = ((desc >> 10) & 1u) != 0u;
    uint32_t const dsize = (desc >> 11) & 7u;
    uint32_t const eb = (dsize == 3u) ? 8u : 4u;
    uint32_t const lanes = transposed ? 1u : (1u << xe35_exec_size(lo));
    uint32_t const nbytes = lanes * vec * eb;
    return (nbytes + 63u) / 64u > 0u ? (nbytes + 63u) / 64u : 1u;
  }
  return 32u; // Conservative upper bound for block2D / other LSC response messages
}

// Returns true if the instruction at `off` reads, writes, or may indirectly touch any GRF in
// `[live_lo[i], live_hi[i]]`, or if its opcode/format is unrecognized while MAD registers are live.
inline bool xe35_inst_touches_live_grf(
    uint8_t const* text, size_t size, size_t off,
    uint32_t const* live_lo, uint32_t const* live_hi, size_t live_count) {
  if (live_count == 0u) return false;
  if (off + 8u > size) return true;
  uint64_t lo = 0;
  std::memcpy(&lo, text + off, 8);
  uint32_t const op = xe35_opcode(lo);
  auto hits = [&](uint32_t reg, uint32_t span) {
    return xe35_grf_range_hits_live(reg, span, live_lo, live_hi, live_count);
  };

  if (xe35_is_compacted(lo)) {
    if (op == 0x01u) return false; // sync.*
    if (op == 0x40u) { // compacted add (only r0..r255)
      uint32_t const dst = uint32_t((lo >> 32) & 0xFFu);
      uint32_t const s0  = uint32_t((lo >> 40) & 0xFFu);
      if (hits(dst, 2u) || hits(s0, 2u)) return true;
      if (((lo >> 28) & 1u) == 0u && hits(uint32_t((lo >> 56) & 0xFFu), 2u)) return true;
      return false;
    }
    return true;
  }

  if (off + 16u > size) return true;
  uint64_t hi = 0;
  std::memcpy(&hi, text + off + 8u, 8);

  if (op == 0x01u) return false; // sync.*

  // 1-src / 2-src ALU instructions (mov, add, mul, sel, bitwise, shifts, cmp, math).
  if (op == kXe35OpMov || op == 0x40u || op == 0x41u || op == 0x62u ||
      op == 0x65u || op == 0x66u || op == 0x67u || op == 0x68u || op == 0x69u ||
      op == 0x70u || op == kXe35OpMath) {
    bool const src1_imm = ((lo >> 47) & 1u) != 0u;
    bool const src0_imm = !src1_imm && (((lo >> 46) & 1u) != 0u);
    bool const dst_grf  = ((lo >> 50) & 1u) != 0u;
    // Reject indirect register addressing while producer registers are live.
    if (!dst_grf && (((lo >> 35) & 1u) != 0u)) return true;
    uint32_t const dst_span = xe35_alu_dst_span(lo);
    uint32_t const src_span = xe35_alu_src_span(lo, hi, false);
    if (src1_imm) {
      uint32_t const dst_reg = uint32_t(((lo >> 56) & 0xFFu) | (((lo >> 46) & 1u) << 8));
      uint32_t const s0_reg  = uint32_t(((hi >> 8) & 0xFFu) | (((lo >> 43) & 1u) << 8));
      bool const s0_grf = ((hi >> 2) & 1u) != 0u;
      if (((hi >> 16) & 1u) != 0u) return true;
      if (dst_grf && hits(dst_reg, dst_span)) return true;
      if (s0_grf && hits(s0_reg, src_span)) return true;
      return false;
    }
    if (src0_imm) {
      uint32_t const dst_reg = uint32_t(((lo >> 56) & 0xFFu) | (((lo >> 44) & 1u) << 8));
      return dst_grf && hits(dst_reg, dst_span);
    }
    if (dst_grf && hits(xe35_dst_reg(lo, hi), dst_span)) return true;
    bool const s0_grf = ((hi >> 2) & 1u) != 0u;
    if (((hi >> 16) & 1u) != 0u) return true;
    if (s0_grf && hits(xe35_src0_reg(hi), src_span)) return true;
    if (op != kXe35OpMov && op != kXe35OpMath) {
      bool const s1_grf = ((hi >> 34) & 1u) != 0u;
      if (((hi >> 48) & 1u) != 0u) return true;
      uint32_t const s1_reg = uint32_t(((hi >> 40) & 0xFFu) | (((hi >> 58) & 1u) << 8));
      if (s1_grf && hits(s1_reg, xe35_alu_src_span(lo, hi, true))) return true;
    }
    return false;
  }

  // dpas (0x59)
  if (op == 0x59u) {
    uint32_t const rc = uint32_t(((lo >> 45) & 7u) + 1u);
    if (((lo >> 50) & 1u) && hits(xe35_dst_reg(lo, hi), rc)) return true;
    if (((hi >> 2) & 1u) && hits(xe35_src0_reg(hi), rc)) return true;
    if (((hi >> 34) & 1u) && hits(uint32_t(((hi >> 40) & 0xFFu) | (((hi >> 19) & 1u) << 8)), 8u)) return true;
    if (((hi >> 50) & 1u) && hits(uint32_t(((hi >> 56) & 0xFFu) | (((hi >> 27) & 1u) << 8)), rc)) return true;
    return false;
  }

  // Bits 33, 66 and 98 select GRF vs null in sendg, but extend the register numbers in sendgx.
  if (op == 0x33u || op == 0x35u) {
    constexpr uint32_t kNull = 0x1FFu;
    auto reg = [op](uint64_t number, uint64_t selector) {
      uint32_t const low = uint32_t(number & 0xFFu);
      uint32_t const flag = uint32_t(selector & 1u);
      return op == 0x35u ? low | (flag << 8) : (flag ? low : kNull);
    };
    uint32_t const dst_reg  = reg(lo >> 56, lo >> 33);
    uint32_t const src0_reg = reg(hi >> 8, hi >> 2);
    uint32_t const src0_len = uint32_t((hi >> 3) & 0x1Fu);
    uint32_t const src1_reg = reg(hi >> 40, hi >> 34);
    uint32_t const src1_len = uint32_t((hi >> 35) & 0x1Fu);
    if (src0_len > 0u && src0_reg != kNull && hits(src0_reg, src0_len)) return true;
    if (src1_len > 0u && src1_reg != kNull && hits(src1_reg, src1_len)) return true;
    if (dst_reg != kNull && hits(dst_reg, xe35_sendg_dst_span(lo, hi))) return true;
    return false;
  }

  // Reject any unrecognized instruction (including branches or non-matching 3-src ops) while live.
  return true;
}

struct Xe35EmvecStep {
  uint32_t grf;
  size_t mad;
  size_t exp[2];
  size_t convert;
  size_t pack;
};

template <size_t Steps>
inline bool xe35_match_emvec(uint8_t const* text, size_t size, std::vector<size_t> const& offsets,
                             std::array<Xe35EmvecStep, Steps>& steps) {
  static_assert(Steps == 16 || Steps == 32 || Steps == 64);
  constexpr bool fp8 = Steps == 64;
  size_t produced = 0, halves = 0, converted = 0, packed = 0;
  for (size_t pos = 0; pos < offsets.size(); ++pos) {
    size_t const retired = fp8 ? converted : halves / 2;
    uint32_t live_lo[4]{}, live_hi[4]{};
    size_t live_count = 0;
    for (size_t live = retired; live < produced; ++live) {
      uint32_t const g = steps[live].grf;
      if (!fp8 && live == halves / 2 && (halves & 1u) != 0u) {
        live_lo[live_count] = g + 1u;
        live_hi[live_count] = g + 1u;
      } else {
        live_lo[live_count] = g;
        live_hi[live_count] = g + 1u;
      }
      ++live_count;
    }

    uint64_t lo = 0, hi = 0;
    if (!xe35_read_inst16(text, size, offsets[pos], lo, hi)) {
      if (xe35_inst_touches_live_grf(text, size, offsets[pos], live_lo, live_hi, live_count)) {
        return false;
      }
      continue;
    }
    if (xe35_opcode(lo) == kXe35OpMad && xe35_exec_size(lo) == kXe35ExecSize32) {
      if (!xe35_is_emvec_mad(lo, hi) || produced == Steps || produced - retired >= 4) return false;
      uint32_t const grf = xe35_dst_reg(lo, hi);
      if (xe35_grf_range_hits_live(grf, 2u, live_lo, live_hi, live_count)) return false;
      // Reject if this MAD reads any still-live producer GRF as src0/src1/src2.
      if (((hi >> 2) & 1u) &&
          xe35_grf_range_hits_live(xe35_src0_reg(hi), 2u, live_lo, live_hi, live_count)) return false;
      if (((hi >> 34) & 1u) &&
          xe35_grf_range_hits_live(uint32_t(((hi >> 40) & 0xFFu) | (((hi >> 19) & 1u) << 8)), 2u,
                                   live_lo, live_hi, live_count)) return false;
      if (((hi >> 50) & 1u) &&
          xe35_grf_range_hits_live(uint32_t(((hi >> 56) & 0xFFu) | (((hi >> 27) & 1u) << 8)), 2u,
                                   live_lo, live_hi, live_count)) return false;
      steps[produced++] = {grf, pos, {}, 0, 0};
    } else if (produced && xe35_is_math_exp16(lo, hi)) {
      if (halves == 2 * produced) return false;
      auto& step = steps[halves / 2];
      uint32_t const reg = step.grf + (halves & 1);
      if (pos - step.mad > 24 || !xe35_has_grf_operands(lo, hi) ||
          xe35_dst_type(lo) != kXe35TypeF || xe35_dst_subreg(lo) != 0 ||
          xe35_dst_reg(lo, hi) != reg || xe35_src0_reg(hi) != reg) return false;
      step.exp[halves & 1] = pos;
      if (++halves == 2 * Steps && !fp8) return true;
    } else if (fp8 && produced && xe35_opcode(lo) == kXe35OpMov &&
               ((xe35_exec_size(lo) == kXe35ExecSize32 && xe35_dst_hstride(lo) == kXe35HStride2) ||
                xe35_dst_type(lo) == kXe35TypeHf8)) {
      if (xe35_exec_size(lo) == kXe35ExecSize32 && xe35_dst_hstride(lo) == kXe35HStride2) {
        if (converted >= halves / 2 || !xe35_has_grf_operands(lo, hi) || xe35_is_saturating(lo) ||
            xe35_dst_type(lo) != kXe35TypeHf || xe35_dst_subreg(lo) != 0 ||
            xe35_src0_reg(hi) != steps[converted].grf || pos - steps[converted].mad > 32) return false;
        if (xe35_grf_range_hits_live(xe35_dst_reg(lo, hi), 2u, live_lo, live_hi, live_count)) return false;
        steps[converted++].convert = pos;
      } else {
        if (packed >= converted || pos + 1 >= offsets.size()) return false;
        auto& step = steps[packed];
        uint64_t cvt_lo = 0, cvt_hi = 0;
        xe35_read_inst16(text, size, offsets[step.convert], cvt_lo, cvt_hi);
        uint32_t const dst = xe35_dst_reg(lo, hi);
        for (uint32_t half = 0; half < 2; ++half) {
          if (!xe35_read_inst16(text, size, offsets[pos + half], lo, hi) ||
              xe35_opcode(lo) != kXe35OpMov || xe35_exec_size(lo) != kXe35ExecSize16 ||
              !xe35_has_grf_operands(lo, hi) || xe35_is_saturating(lo) ||
              xe35_dst_type(lo) != kXe35TypeHf8 || xe35_dst_hstride(lo) != kXe35HStride4 ||
              xe35_dst_reg(lo, hi) != dst || xe35_dst_subreg(lo) != 2 * (packed & 1) + half ||
              xe35_src0_reg(hi) != xe35_dst_reg(cvt_lo, cvt_hi) + half) return false;
          if (xe35_grf_range_hits_live(dst, 1u, live_lo, live_hi, live_count) ||
              xe35_grf_range_hits_live(xe35_src0_reg(hi), 1u, live_lo, live_hi, live_count)) return false;
        }
        step.pack = pos++;
        if (++packed == Steps) return true;
      }
    } else if (xe35_inst_touches_live_grf(text, size, offsets[pos], live_lo, live_hi, live_count)) {
      return false;
    }
  }
  return false;
}

// -------------------------------------------------------------------------------------------------
// Dynamic Level Zero C-ABI loader (avoids hard link dependency on libze_loader)
// -------------------------------------------------------------------------------------------------
struct Xe35L0Api {
  using ze_result_t = int32_t;
#if defined(ZE_API_VERSION_CURRENT)
  static constexpr uint32_t kZeStructureTypeModuleDesc = ZE_STRUCTURE_TYPE_MODULE_DESC;
  static constexpr uint32_t kZeStructureTypeKernelDesc = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  static constexpr uint32_t kZeModuleFormatNative      = ZE_MODULE_FORMAT_NATIVE;
#else
  static constexpr uint32_t kZeStructureTypeModuleDesc = 0x1Bu;
  static constexpr uint32_t kZeStructureTypeKernelDesc = 0x1Du;
  static constexpr uint32_t kZeModuleFormatNative      = 1u;
#endif

  struct module_desc_t {
    uint32_t stype;
    void const* pNext;
    uint32_t format;
    size_t inputSize;
    uint8_t const* pInputModule;
    char const* pBuildFlags;
    void const* pConstants;
  };
  struct kernel_desc_t {
    uint32_t stype;
    void const* pNext;
    uint32_t flags;
    char const* pKernelName;
  };
  using fn_get_bin_t = ze_result_t (*)(void*, size_t*, uint8_t*);
  using fn_mod_create_t = ze_result_t (*)(void*, void*, module_desc_t const*, void**, void**);
  using fn_mod_destroy_t = ze_result_t (*)(void*);
  using fn_kern_create_t = ze_result_t (*)(void*, kernel_desc_t const*, void**);

  fn_get_bin_t get_bin = nullptr;
  fn_mod_create_t mod_create = nullptr;
  fn_mod_destroy_t mod_destroy = nullptr;
  fn_kern_create_t kern_create = nullptr;

  static Xe35L0Api const& instance() {
    static Xe35L0Api const api = []() {
      Xe35L0Api a;
      void* h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_NOLOAD);
      if (!h) h = dlopen("libze_loader.so.1", RTLD_LAZY);
      if (!h) h = RTLD_DEFAULT;
      a.get_bin     = reinterpret_cast<fn_get_bin_t>(dlsym(h, "zeModuleGetNativeBinary"));
      a.mod_create  = reinterpret_cast<fn_mod_create_t>(dlsym(h, "zeModuleCreate"));
      a.mod_destroy = reinterpret_cast<fn_mod_destroy_t>(dlsym(h, "zeModuleDestroy"));
      a.kern_create = reinterpret_cast<fn_kern_create_t>(dlsym(h, "zeKernelCreate"));
      return a;
    }();
    return api;
  }

  bool ok() const {
    return get_bin != nullptr && mod_create != nullptr && kern_create != nullptr;
  }
};

// Walks an Xe3p ISA byte stream, stepping 8 bytes for compacted instructions and 16 for full ones.
inline std::vector<size_t> xe35_collect_isa_offsets(uint8_t const* p, size_t nbytes) {
  std::vector<size_t> offs;
  offs.reserve(nbytes / 12);
  for (size_t o = 0; o + 8 <= nbytes; ) {
    uint32_t w0 = 0;
    std::memcpy(&w0, p + o, 4);
    if ((w0 >> 29) & 1u) {
      offs.push_back(o);
      o += 8;
    } else if (o + 16 <= nbytes) {
      offs.push_back(o);
      o += 16;
    } else {
      break;
    }
  }
  return offs;
}

template <typename Fn>
inline void xe35_for_each_kernel_text_section(
    std::vector<uint8_t>& bin,
    char const* kernel_name,
    size_t min_size,
    Fn&& fn) {
  if (bin.size() < sizeof(Elf64_Ehdr)) {
    return;
  }
  auto* eh = reinterpret_cast<Elf64_Ehdr*>(bin.data());
  if (std::memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0) {
    return;
  }
  if (eh->e_shoff == 0 || eh->e_shnum == 0 || eh->e_shstrndx >= eh->e_shnum) {
    return;
  }
  if (eh->e_shoff > bin.size() ||
      size_t(eh->e_shnum) > (bin.size() - eh->e_shoff) / sizeof(Elf64_Shdr)) {
    return;
  }
  auto* sh = reinterpret_cast<Elf64_Shdr*>(bin.data() + eh->e_shoff);
  auto const& shstr_hdr = sh[eh->e_shstrndx];
  if (shstr_hdr.sh_offset > bin.size() || shstr_hdr.sh_size > bin.size() - shstr_hdr.sh_offset) {
    return;
  }
  char const* shstr = reinterpret_cast<char const*>(bin.data() + shstr_hdr.sh_offset);
  size_t const shstr_size = shstr_hdr.sh_size;

  std::string const target_sec = (kernel_name != nullptr && kernel_name[0] != '\0')
      ? (std::string(".text.") + kernel_name)
      : std::string();

  bool matched_exact = false;
  if (!target_sec.empty()) {
    for (uint16_t s = 0; s < eh->e_shnum; ++s) {
      if (sh[s].sh_name >= shstr_size || sh[s].sh_size < min_size) continue;
      if (sh[s].sh_offset > bin.size() || sh[s].sh_size > bin.size() - sh[s].sh_offset) continue;
      char const* name = shstr + sh[s].sh_name;
      size_t const max_len = shstr_size - sh[s].sh_name;
      if (strnlen(name, max_len) == target_sec.size() &&
          std::memcmp(name, target_sec.data(), target_sec.size()) == 0) {
        fn(bin.data() + sh[s].sh_offset, size_t(sh[s].sh_size));
        matched_exact = true;
      }
    }
  }
  if (matched_exact) {
    return;
  }

  for (uint16_t s = 0; s < eh->e_shnum; ++s) {
    if (sh[s].sh_name >= shstr_size || sh[s].sh_size < min_size) continue;
    if (sh[s].sh_offset > bin.size() || sh[s].sh_size > bin.size() - sh[s].sh_offset) continue;
    char const* name = shstr + sh[s].sh_name;
    size_t const max_len = shstr_size - sh[s].sh_name;
    if (max_len >= 5 && std::strncmp(name, ".text", 5) == 0 &&
        (max_len == 5 || name[5] == '\0' || target_sec.empty())) {
      fn(bin.data() + sh[s].sh_offset, size_t(sh[s].sh_size));
    }
  }
}

template <typename Kernel, typename PatchFn>
inline sycl::kernel const* get_cached_patched_kernel(sycl::queue& q, PatchFn&& patch_fn) {
  if (q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
    return nullptr;
  }
  auto const& l0 = Xe35L0Api::instance();
  if (!l0.ok()) {
    return nullptr;
  }
  auto ctx = q.get_context();
  auto dev = q.get_device();
  void* ze_ctx = static_cast<void*>(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx));
  void* ze_dev = static_cast<void*>(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev));

  static std::mutex mtx;
  // Intentionally heap-allocated so cached SYCL/L0 handles are not torn down after runtime exit.
  static auto& cache = *new std::map<std::pair<void*, void*>, std::unique_ptr<sycl::kernel>>();
  auto const key = std::make_pair(ze_ctx, ze_dev);

  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second.get();
  }

  auto cache_fail = [&]() -> sycl::kernel const* {
    cache.emplace(key, nullptr);
    return nullptr;
  };

  auto const kid = sycl::get_kernel_id<Kernel>();
  auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {dev}, {kid});
  auto mods = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kb);
  if (mods.empty()) {
    return cache_fail();
  }
  void* ze_mod = static_cast<void*>(mods[0]);
  size_t sz = 0;
  if (l0.get_bin(ze_mod, &sz, nullptr) != 0 || sz < sizeof(Elf64_Ehdr)) {
    return cache_fail();
  }
  std::vector<uint8_t> bin(sz);
  if (l0.get_bin(ze_mod, &sz, bin.data()) != 0) {
    return cache_fail();
  }
  char const* kernel_name = kid.get_name();
  if (patch_fn(bin, kernel_name) <= 0) {
    return cache_fail();
  }

  Xe35L0Api::module_desc_t mdesc{
      Xe35L0Api::kZeStructureTypeModuleDesc, nullptr, Xe35L0Api::kZeModuleFormatNative,
      bin.size(), bin.data(), nullptr, nullptr};
  void* new_mod_raw = nullptr;
  if (l0.mod_create(ze_ctx, ze_dev, &mdesc, &new_mod_raw, nullptr) != 0 || !new_mod_raw) {
    return cache_fail();
  }
  Xe35L0Api::kernel_desc_t kdesc{
      Xe35L0Api::kZeStructureTypeKernelDesc, nullptr, 0u, kernel_name};
  void* new_zk_raw = nullptr;
  if (l0.kern_create(new_mod_raw, &kdesc, &new_zk_raw) != 0 || !new_zk_raw) {
    if (l0.mod_destroy != nullptr) {
      l0.mod_destroy(new_mod_raw);
    }
    return cache_fail();
  }

  using ze_mod_t = sycl::backend_traits<sycl::backend::ext_oneapi_level_zero>::return_type<
      sycl::kernel_bundle<sycl::bundle_state::executable>>::value_type;
  using ze_kern_t = sycl::backend_traits<sycl::backend::ext_oneapi_level_zero>::return_type<
      sycl::kernel>;
  auto new_kb = sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                         sycl::bundle_state::executable>(
      {static_cast<ze_mod_t>(new_mod_raw)}, ctx);
  auto patched = std::make_unique<sycl::kernel>(
      sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
          {new_kb, static_cast<ze_kern_t>(new_zk_raw)}, ctx));
  auto* ptr = patched.get();
  cache.emplace(key, std::move(patched));
  return ptr;
}

} // namespace MHA_NAMESPACE::device::detail

#endif // INTEL_TARGET_XE35
