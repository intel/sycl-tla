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
    \brief Xe GEMM entry points: the caller-chosen tile and the solver-chosen tile.

    The header to include -- the one place the API's public surface is declared. Declares
    gemm_launch<Config>() / gemm_workspace_size<Config>() (the caller-chosen-tile form) and
    the by-type-name overloads that pick the tile for you, naming a *gemm type* instead of a
    configuration:

      gemm_launch("GemmBF16_RRR",
                  hidden_states.data_ptr(), weight.data_ptr(), out.data_ptr(), M, N, K,
                  scale_a, scale_b, bias, workspace, opts);

    The tile is resolved per shape by the solver in gemm_solver.hpp — the built-in tile solver
    (built_in_tile_solver(): by default the learned model, deferring to the cost model's
    lowest-cost tile, GemmLaunchOptions::tile_solver names one of them), else the type's default
    tile — over the configurations listed in
    gemm_tile_list.hpp. Use gemm_launch<Config>() instead when the caller already knows
    which tile it wants; the by-type-name overload exists for the case where it does not.
    A tile selector makes that choice first, over the same configurations: the built-in solver with
    the facts the device reports (it declines a device that reports none), the one
    CUTLASS_GEMM_TILE_SELECTOR names ("off" leaves only the solver) -- gemm_tile_selector.hpp.

    Every declaration below is defined `inline` in gemm_launch.hpp, which this header includes
    -- no gemm_api.cpp or any other .cpp backs either form, so including this header is enough
    to see the actual bodies too. The by-type-name form still needs the kernels
    gemm_launchers.cpp instantiates, so linking against the prebuilt cutlass_gemm library (for
    those AOT kernels) is required for it, same as before.

    Every gemm type the 00_gemm benchmark measures is callable here, under the same name; that
    includes the StreamK-scheduled and the ReLU / SiLU / GELU epilogue variants. The four
    GemmBias* types, whose epilogue also takes a per-column bias, are the API's own. Type
    coverage, and which optional operands each type accepts, is documented in gemm_types.hpp
    and gemm_launch.hpp. gemm_types() reports what the binary was actually built with, which
    is the bf16 / fp16 / fp32 / tf32 types only unless it was built for CRI.
*/

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "cutlass/cutlass.h"

#include "gemm_launch.hpp"
#include "gemm_launch_options.hpp"

namespace cutlass::apps::gemm {

/// Runs one GEMM with an explicitly chosen configuration. Defined in gemm_launch.hpp; declared
/// again here so a caller who only reaches for gemm_api.hpp still sees the caller-chosen-tile
/// entry point documented alongside the by-type-name overload below.
///
/// \param a         device pointer to A, row-major (M x K x L)
/// \param b         device pointer to B, laid out as Config's LayoutB (N x K x L)
/// \param d         device pointer to D, row-major (M x N x L)
///
/// M and N need no alignment, and K must be a whole number of 4 bytes (a multiple of 4 for 8-bit
/// elements, 2 for 16-bit, 8 for fp4) wherever K is an operand's unit-stride mode (A, and a
/// column-major B); a K that is not is refused by can_implement. Where one of M, N, K is an operand's
/// unit-stride mode (K of A, N of a row-major B, C or D, K of a column-major B, M of a column-major
/// A), the operand's row pitch is that extent rounded up to 16 bytes: round_up(extent, 128 /
/// sizeof_bits(Element)) elements (16 for 8-bit, 8 for 16-bit, 32 for fp4). Allocate the operand
/// with that pitch; the batch stride is pitch * rows, so an operand holds pitch * rows * L elements
/// (padded_packed_stride in gemm_traits.hpp returns exactly these strides; there is no separate
/// allocation-size helper, size a buffer as cute::cosize of make_layout(shape, padded_packed_stride)).
/// A tight buffer of M*K, N*K, M*N elements is therefore valid only where every unit-stride extent
/// is already a whole 16 bytes (pitch == extent); for any other shape it is too small and the launch
/// reads and writes past it. C has its own element type, so its pitch is rounded for it (for
/// ElementC, or for ElementD when the configuration has no source), not for D:
/// an f32 C next to a bf16 D has a pitch that is a multiple of 4 elements for C and of 8 for D. The
/// padding may hold anything, NaN included, and is never part of the result: under 4 bytes (one 2D
/// block surface unit) past an M or N extent are read from A, B and C and written to D, but only
/// into output rows and columns that are not valid; past K nothing is read as data, because the 2D
/// block surface ends exactly at K and the hardware zero-fills the last k tile beyond it.
/// \param scale_a   MX scale factors for A, or null for non-block-scaled configurations. Stored
///                  M-contiguous, one row of round_up(M, scale_a_pad) entries per K group: M
///                  for the ScalarScaleA types (their scales are read per element), round_up(M, 4)
///                  for the rest (the 2D block loads need a 4-byte aligned pitch); the padding
///                  entries are never used for a valid output
/// \param scale_b   MX scale factors for B, or null for non-block-scaled configurations. Same
///                  layout with N: one row of round_up(N, scale_b_pad) entries per K group (round_up(N, 4))
/// \param bias      epilogue bias, or null unless Config's fusion has a bias operand
/// \param workspace caller-owned scratch of at least gemm_workspace_size<Config>() bytes,
///                  or null to allocate internally
template <class Config>
Status gemm_launch(void const *a, void const *b, void *d, int m, int n, int k,
                   void const *scale_a, void const *scale_b, void const *bias, void *workspace,
                   GemmLaunchOptions const &options);

/// Bytes of device workspace `Config` needs for this problem shape. 0 means the caller can
/// pass a null workspace with no allocation happening behind their back.
template <class Config>
size_t gemm_workspace_size(int m, int n, int k, GemmLaunchOptions const &options);

/// Runs one GEMM, letting the solver choose the tile for this shape.
///
/// Arguments match gemm_launch<Config>() exactly, with two additions: `gemm_type` names the
/// family of kernels to choose from, and `chosen_config`, when non-null, receives the
/// fully-qualified name of the configuration that ran.
///
/// Returns Status::kErrorNotSupported when `gemm_type` is not one of gemm_types().
Status gemm_launch(char const *gemm_type, void const *a, void const *b, void *d, int m, int n,
       int k, void const *scale_a, void const *scale_b, void const *bias,
       void *workspace, GemmLaunchOptions const &options,
       std::string *chosen_config);

/// Bytes of device workspace the configuration the solver would pick for this shape needs.
/// 0 for an unknown type, which is also the answer for every configuration that needs none.
size_t gemm_workspace_size(char const *gemm_type, int m, int n, int k,
         GemmLaunchOptions const &options);

/// The gemm types this binary can run, in registration order.
std::vector<std::string> gemm_types();

/// The fully-qualified configuration names compiled for `gemm_type`, i.e. the tiles the
/// solver may pick from. Empty for an unknown type.
std::vector<std::string> gemm_configs(char const *gemm_type);

} // namespace cutlass::apps::gemm
