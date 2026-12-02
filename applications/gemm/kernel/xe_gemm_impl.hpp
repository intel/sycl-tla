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
    \brief What gemm_launchers.cpp needs to register its kernels.

    For each gemm type it declares the configuration alias and the gemm type name, then
    expands that type's tile list from gemm_tile_list.hpp through GEMM_REGISTER_TILE (or
    GEMM_REGISTER_SCALED_TILE for block-scaled types, whose alias also takes the group
    size). Each expansion instantiates one kernel and adds one entry to the registry, so the
    tile list is the single place a tile is named.

    Internal to the API; callers use gemm_api.hpp.
*/

#pragma once

#include <cstddef>

#include "gemm/runner/gemm_launch.hpp"
#include "gemm/runner/gemm_registry.hpp"
#include "gemm/runner/gemm_tile_list.hpp"
#include "gemm/runner/gemm_types.hpp"

namespace cutlass::apps::gemm::detail {

/// Non-template-argument-dependent address for gemm_launch<Config>: a function template's
/// address cannot be taken through a defaulted-argument declaration, so the registry stores
/// pointers to these thunks instead.
template <class Config>
Status launch_config(void const *a, void const *b, void *d, int m, int n, int k,
                     void const *scale_a, void const *scale_b, void const *bias, void *workspace,
                     GemmLaunchOptions const &options) {
  return gemm_launch<Config>(a, b, d, m, n, k, scale_a, scale_b, bias, workspace, options);
}

template <class Config>
size_t workspace_of_config(int m, int n, int k, GemmLaunchOptions const &options) {
  return gemm_workspace_size<Config>(m, n, k, options);
}

} // namespace cutlass::apps::gemm::detail

/// Instantiates one configuration and registers it. Expects `Alias` and `kType` to be in
/// scope, as each gemm type's block in gemm_launchers.cpp defines them. GS is the tile list's
/// group-size column: 0 for a type that is not block-scaled, where it only tells
/// config_name() to leave the `_GS<n>` suffix off the name. IS_DEFAULT is the tile list's
/// per-row default flag -- 1 for the one tile a type's solver resolution falls back to, 0 for
/// the rest.
#define GEMM_REGISTER_TILE(WG_M, WG_N, WG_K, SG_M, SG_N, GS, IS_DEFAULT)                \
  ::cutlass::apps::gemm::detail::register_launcher(                                           \
      kType, ::cutlass::apps::gemm::detail::config_name(kType, WG_M, WG_N, WG_K, SG_M, SG_N, GS), \
      &::cutlass::apps::gemm::detail::launch_config<Alias<WG_M, WG_N, WG_K, SG_M, SG_N>>,     \
      &::cutlass::apps::gemm::detail::workspace_of_config<Alias<WG_M, WG_N, WG_K, SG_M, SG_N>>, \
      static_cast<bool>(IS_DEFAULT));

/// Same, for a block-scaled type: GS is a real scale-factor group size, so it is both part of
/// the configuration name and the alias's last template argument.
#define GEMM_REGISTER_SCALED_TILE(WG_M, WG_N, WG_K, SG_M, SG_N, GS, IS_DEFAULT)         \
  ::cutlass::apps::gemm::detail::register_launcher(                                           \
      kType, ::cutlass::apps::gemm::detail::config_name(kType, WG_M, WG_N, WG_K, SG_M, SG_N, GS), \
      &::cutlass::apps::gemm::detail::launch_config<Alias<WG_M, WG_N, WG_K, SG_M, SG_N, GS>>, \
      &::cutlass::apps::gemm::detail::workspace_of_config<Alias<WG_M, WG_N, WG_K, SG_M, SG_N, GS>>, \
      static_cast<bool>(IS_DEFAULT));
