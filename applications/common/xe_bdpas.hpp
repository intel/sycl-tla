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

/*! \file
    \brief One block-scaled Xe3p (CRI) bdpas on operands kept in larger register blocks, for
    kernels that hold several A atoms and scale bytes in one register block each.
*/

#pragma once

#include <cutlass/cutlass.h>   // SYCL_INTEL_TARGET

#include <cute/config.hpp>
#include <cute/arch/mma_xe.hpp>
#include <cute/util/sycl_vec.hpp>
#include <cute/util/type_traits.hpp>

namespace cutlass::apps {

/// acc (8 x 16 fp32) += A (8 x K) * B (K x 16) * 2^(sfa[row] - 127) * 2^(sfb[col] - 127), with
/// Element A and B (cute::float_e4m3_t: K = 32; cute::bfloat16_t: K = 16), as
/// XE_BDPAS_TT<8, float, Element, Element, float>:
///   a   : register block holding the A atom (row-major, 256 bytes) at register byte OffA (a GRF)
///   b   : the B operand (8 GRFs)
///   sfa : register block holding the 8 row scales (UE8M0 bytes) at register byte OffSA
///   sfb : register block holding the 16 column scales at register byte OffSB
template <class Element, int OffA, int OffSA, int OffSB, class AV, class BV, class SFAV, class SFBV>
CUTE_DEVICE void bdpas(cute::intel::float8& acc, AV const& a, BV const& b, SFAV const& sfa,
                       SFBV const& sfb) {
#if (SYCL_INTEL_TARGET == 35)
  static_assert(OffA % 64 == 0 && OffA + 256 <= int(sizeof(AV)) * 16, "A atom out of range");
  static_assert(OffSA + 8 <= int(sizeof(SFAV)) * 16, "A scale out of range");
  static_assert(OffSB + 16 <= int(sizeof(SFBV)) * 16, "B scale out of range");
  using Bdpas = cute::XE_BDPAS_TT<8, float, Element, Element, float>;
  Bdpas::template fma<OffA / cute::intel::sg_size, 0>(acc, a, b, acc, sfa, sfb, OffSA, OffSB);
#else
  static_assert(cute::dependent_false<Element>, "bdpas needs Xe3p (SYCL_INTEL_TARGET == 35)");
#endif
}

} // namespace cutlass::apps
