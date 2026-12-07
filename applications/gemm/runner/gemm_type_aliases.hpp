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
    \brief Short, MoE-grouped-GEMM-style names for the gemm types gemm_launch() exposes.

    A gemm type's canonical name is its alias-template name, e.g.
    "GemmMxE4M3ScalarScaleA_RRR" -- accurate, but still more than most people want to
    type into a config file by hand. GEMM_TAG_LIST in gemm_tile_list.hpp gives each one a short
    lowercase alias, in the same row as its tag and canonical name, in the same spirit as
    the MoE grouped GEMM's dtype names (examples/54_xe35_moe_grouped_gemm/54_xe35_moe_grouped_gemm_dtypes.hpp:
    "fp8_tensor_e4m3", "mxfp8_e4m3", "mxfp4_e2m1"):
    <dtype-tag>[_<quant-scheme>][_<fusion>]_gemm, e.g. "mxfp8_e4m3_scalar_a_gemm" for
    "GemmMxE4M3ScalarScaleA_RRR". This file only builds the alias -> canonical-name lookup map
    from that one row per type, so the alias can never drift out of sync with the tag list the
    rest of the API enumerates types from.

    Purely additive: resolve_gemm_type_alias() only ever shortens a name for lookup purposes.
    The canonical names keep working everywhere they always have -- they are what
    gemm_tile_list.hpp and gemm_launchers.cpp actually register the compiled kernels under,
    and what gemm_types() reports.
*/

#pragma once

#include <string>
#include <unordered_map>

#include "gemm_tile_list.hpp" // GEMM_TAG_LIST

namespace cutlass::apps::gemm {

namespace detail {

inline std::unordered_map<std::string, std::string> const &gemm_type_alias_table() {
  static const std::unordered_map<std::string, std::string> table = [] {
    std::unordered_map<std::string, std::string> t;
#define GEMM_ALIAS_ENTRY(tag, name, alias) t.emplace(alias, name);
    GEMM_TAG_LIST(GEMM_ALIAS_ENTRY)
#undef GEMM_ALIAS_ENTRY
    return t;
  }();
  return table;
}

} // namespace detail

/// Resolves a short alias (e.g. "bf16_gemm") to the gemm type it stands for (e.g.
/// "GemmBF16_RRR"). Returns `name` unchanged when it is not a known alias --
/// in particular, a canonical name passed in comes back out as-is.
inline char const *resolve_gemm_type_alias(char const *name) {
  auto const &table = detail::gemm_type_alias_table();
  auto it = table.find(name);
  return it == table.end() ? name : it->second.c_str();
}

} // namespace cutlass::apps::gemm
