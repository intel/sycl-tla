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

/*! \file
    \brief Host helpers of the GDN decode driver: the launch entry points its
           decode_tu_*.cpp files define, the state tolerances, and the element checks.

    The driver itself includes only the kernels' public header. Each decode_tu_*.cpp
    includes the device code and defines the specializations below for one state
    dtype and gate policy, so the kernel instances compile in parallel.
*/

#include "xe35_gdn_example_common.hpp"

#include "gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule.hpp"

#include <cstring>

namespace gdn_decode_example {

using T = cutlass::bfloat16_t;
using ActGates = gdn::GatesTokenMajorAct<T>;
using Fp32Gates = gdn::GatesTokenMajorFp32<T>;
using PrecomputedGates = gdn::GatesTokenMajorPrecomputedFp32<T>;

/// The decode launcher for one state dtype and gate policy; see the specializations.
template <class StateT, class GatePolicy>
cutlass::Status launch_decode(sycl::queue& queue, gdn::GDNDecodeArguments const& args);

/// The MTP launcher for one state dtype and gate policy; see the specializations.
template <class StateT, class GatePolicy>
cutlass::Status launch_mtp(sycl::queue& queue, gdn::GDNDecodeMtpArguments const& args);

// The forms the production ops call: decode with token-major bf16 gates, MTP with all three
// gate forms.
template <>
cutlass::Status launch_decode<float, ActGates>(sycl::queue&, gdn::GDNDecodeArguments const&);
template <>
cutlass::Status launch_decode<T, ActGates>(sycl::queue&, gdn::GDNDecodeArguments const&);
template <>
cutlass::Status launch_mtp<float, ActGates>(sycl::queue&, gdn::GDNDecodeMtpArguments const&);
template <>
cutlass::Status launch_mtp<T, ActGates>(sycl::queue&, gdn::GDNDecodeMtpArguments const&);
template <>
cutlass::Status launch_mtp<float, Fp32Gates>(sycl::queue&, gdn::GDNDecodeMtpArguments const&);
template <>
cutlass::Status launch_mtp<float, PrecomputedGates>(sycl::queue&,
                                                    gdn::GDNDecodeMtpArguments const&);

/* Per-element tolerance (atol == rtol) of a stored state against the fp32 reference.
 * The kernel keeps the state in fp32 registers and rounds once per store, so an fp32
 * state only carries the reordered sums; a bf16 state also carries one rounding, half
 * an ulp of its 8-bit mantissa (2^-9 relative), well inside the bound. */
inline constexpr float kFp32StateTolerance = 1e-3f;
inline constexpr float kBf16StateTolerance = 2e-2f;

template <class StateT>
inline constexpr float state_tolerance() {
  return std::is_same_v<StateT, float> ? kFp32StateTolerance : kBf16StateTolerance;
}

/// The precomputed gates' decay floor, the chunk kernels' (GatesTokenMajorPrecomputedFp32).
inline constexpr float kDecayFloor = 1e-30f;

/* Elements of one checked region: either within atol + rtol * |ref| of the reference,
 * or bit-equal to their value before the launch. The compared elements together must
 * also be within gdn_example::kRelL2Tolerance relative L2 error, so a result too small
 * for the per-element atol to notice (an all-zero one) still fails. Keeps the worst
 * element for the report. */
struct ElementCheck {
  char const* what;
  size_t bad = 0, worst = 0, compared = 0;
  float worst_err = -1.0f, worst_got = 0.0f, worst_ref = 0.0f;
  double err_sq = 0.0, ref_sq = 0.0;

  explicit ElementCheck(char const* name) : what(name) {}

  void near(size_t i, float got, float ref, float tol) {
    const double diff = double(got) - ref;
    err_sq += diff * diff;
    ref_sq += double(ref) * ref;
    ++compared;
    const float err = std::fabs(got - ref);
    if (!(err <= tol + tol * std::fabs(ref))) {
      ++bad;
      if (!(err <= worst_err)) set_worst(i, err, got, ref);
    }
  }

  template <class X>
  void unchanged(size_t i, X const& got, X const& before) {
    if (std::memcmp(&got, &before, sizeof(X)) != 0) {
      ++bad;
      if (worst_err < 0.0f) set_worst(i, 0.0f, float(got), float(before));
    }
  }

  /// Prints the region's mismatches, if any; true when there are none.
  bool passed() const {
    if (bad != 0) {
      std::cout << "    " << what << ": " << bad << " elements wrong; worst at " << worst
                << ": got " << worst_got << ", expected " << worst_ref << "\n";
    }
    // An all-zero reference only matches an all-zero result.
    const double rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    const bool l2_ok = compared == 0 ||
                       (ref_sq > 0.0 ? rel_l2 <= gdn_example::kRelL2Tolerance : err_sq == 0.0);
    if (!l2_ok) {
      std::cout << "    " << what << ": relative L2 error " << rel_l2 << " (bound "
                << gdn_example::kRelL2Tolerance << ")\n";
    }
    return bad == 0 && l2_ok;
  }

 private:
  void set_worst(size_t i, float err, float got, float ref) {
    worst = i;
    worst_err = err;
    worst_got = got;
    worst_ref = ref;
  }
};

}  // namespace gdn_decode_example
