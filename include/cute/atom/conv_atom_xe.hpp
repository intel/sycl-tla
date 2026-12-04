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

#include <cute/util/sycl_vec.hpp>
#include <cute/util/type_traits.hpp>

// Not standalone: the dispatch tags live in cute/atom/conv_atom.hpp, which is
// what includes this header (and the arch header, in that order). Same
// arrangement as cute/atom/quantize_atom_xe.hpp.

namespace cute
{

//////////////////////////////////////////////////////////////////////////////
// Capability detection.
//
// The char/int overload-rank idiom used throughout the Xe atoms: the `int`
// overload is the exact match for the `0` the caller passes, but its default
// template argument only names a type when the *primary* template is selected,
// i.e. when no specialization exists. When a specialization does exist there is
// no `Unimplemented` member, SFINAE drops the `int` overload, and the `char`
// overload wins by conversion.
//////////////////////////////////////////////////////////////////////////////

template <class ElementIn, class ElementAcc, int Width, int PosPerTile, int ChanPerLane>
constexpr bool has_xe_conv1d_dw_impl(char) { return true; }

template <class ElementIn, class ElementAcc, int Width, int PosPerTile, int ChanPerLane,
          class V = typename Xe_Conv1D_Dw<ElementIn, ElementAcc, Width, PosPerTile, ChanPerLane>::Unimplemented>
constexpr bool has_xe_conv1d_dw_impl(int) { return false; }

template <class ElementIn, class ElementAcc, int Width, int PosPerTile, int ChanPerLane>
constexpr bool has_xe_conv1d_dw() {
  return has_xe_conv1d_dw_impl<ElementIn, ElementAcc, Width, PosPerTile, ChanPerLane>(0);
}

//////////////////////////////////////////////////////////////////////////////
// Implementation chooser.
//
// Returns a tag, not an atom, so the decision is a compile-time type that the
// caller can also name explicitly to force a path.
//
// Conv1DDispatchXeMad under SYCL_INTEL_TARGET == 35, and Conv1DDispatchGeneric
// everywhere else.
//////////////////////////////////////////////////////////////////////////////

template <class ElementIn, class ElementAcc, int Width, int PosPerTile, int ChanPerLane>
auto choose_xe_conv1d_impl()
{
#if (SYCL_INTEL_TARGET == 35)
  if constexpr (has_xe_conv1d_dw<ElementIn, ElementAcc, Width, PosPerTile, ChanPerLane>())
    return Conv1DDispatchXeMad{};
  else
#endif
  return Conv1DDispatchGeneric{};
}

} // end namespace cute
