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
    \brief Registry the solver-driven entry point dispatches through.

    Every kernel is instantiated in gemm_launchers.cpp and reports itself here as a pair of
    type-erased function pointers, so gemm_launch.hpp's by-type-name entry points can pick a
    configuration and call it without instantiating any kernel themselves. That is what keeps
    the API's host side out of the AOT device compile.

    Header-only, like the rest of this API: register_launcher()/candidates()/registered_types()
    below are `inline` functions at namespace scope (not inside an anonymous namespace), so the
    function-local `static Registry` they share is the one-instance-per-program the registry
    depends on -- the 38 separately-compiled kernel object files and whatever translation unit
    calls gemm_types()/gemm_launch() all need to see the exact same Registry. An anonymous
    namespace here would give each including translation unit its own private, disconnected
    Registry instead, and kernel registrations would silently stop reaching the caller.

    Internal to the API; callers use gemm_api.hpp.
*/

#pragma once

#include <cstddef>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "cutlass/cutlass.h"

#include "gemm_launch_options.hpp"
#include "gemm_solver.hpp"
#include "gemm_tile_list.hpp" // GEMM_TAG_LIST
#include "gemm_type_aliases.hpp"

namespace cutlass::apps::gemm::detail {

/// Type-erased gemm_launch<Config>, with the same argument order.
using LaunchFn = Status (*)(void const *a, void const *b, void *d, int m, int n, int k,
                            void const *scale_a, void const *scale_b, void const *bias,
                            void *workspace, GemmLaunchOptions const &options);

/// Type-erased gemm_workspace_size<Config>.
using WorkspaceFn = size_t (*)(int m, int n, int k, GemmLaunchOptions const &options);

struct LaunchEntry {
  /// Fully-qualified configuration name, e.g.
  /// "GemmBF16_RRR_WG256x512x32_SG64x64x32". Matches the name the 00_gemm
  /// benchmark registers for the same kernel, which is what makes the solver in
  /// gemm_solver.hpp apply here unchanged.
  std::string name;
  benchmark::TileGeom geom;
  LaunchFn launch;
  WorkspaceFn workspace;
  /// The tile list's per-row default flag for this configuration -- true for the one tile
  /// its type's solver resolution falls back to. Exactly one entry per type should have this
  /// set; ensure_registered() warns if a type has none or more than one.
  bool is_default;
};

/// Composes the configuration name for a tile the way the benchmark spells it. SG_K always
/// equals WG_K for these configurations, so it is not a separate parameter. `group_size`
/// adds the "_GS<n>" suffix for block-scaled types; pass 0 for the types without scales.
inline std::string config_name(char const *type, int wg_m, int wg_n, int wg_k, int sg_m,
                               int sg_n, int group_size) {
  char buffer[256];
  int written = std::snprintf(buffer, sizeof(buffer), "%s_WG%dx%dx%d_SG%dx%dx%d", type, wg_m,
                              wg_n, wg_k, sg_m, sg_n, wg_k);
  if (group_size > 0) {
    std::snprintf(buffer + written, sizeof(buffer) - written, "_GS%d", group_size);
  }
  return std::string(buffer);
}

/// One entry point per gemm type, all defined by gemm_launchers.cpp and called once before
/// the first lookup. Every one of these exists in every build — the CRI-only ones register
/// nothing off CRI — so the code below can call them directly rather than through weak stubs.
/// Declared from the tag list so the declarations cannot drift from the definitions. The
/// trailing `...` swallows GEMM_TAG_LIST's canonical-name and alias columns, which this macro
/// does not need.
#define GEMM_DECLARE_REGISTRAR(tag, ...) void register_launchers_##tag();
GEMM_TAG_LIST(GEMM_DECLARE_REGISTRAR)
#undef GEMM_DECLARE_REGISTRAR

struct Registry {
  std::vector<std::string> type_order;
  std::map<std::string, std::vector<LaunchEntry>> by_type;
};

/// The one Registry for the whole program. `inline` (not inside an anonymous namespace) so
/// every translation unit that includes this header -- the 38 kernel object files and
/// whichever one calls gemm_types()/gemm_launch() -- shares the same function-local static
/// instance, per the ODR guarantee for inline functions.
inline Registry &registry() {
  static Registry instance;
  return instance;
}

/// Warns if `type`'s candidates don't have exactly one gemm_tile_list.hpp default (IS_DEFAULT
/// on exactly one X(...) row). gemm_solver.hpp's "type default" resolution step finds the same
/// entry this scan does (the first one flagged default, or -- if none are -- the first
/// registered), so this is a sanity check only; it has no return value for a caller to use.
inline void check_single_default(std::string const &type,
                                 std::vector<LaunchEntry> const &entries) {
  LaunchEntry const *first_default = nullptr;
  int default_count = 0;
  for (auto const &e : entries) {
    if (e.is_default) {
      ++default_count;
      if (first_default == nullptr) first_default = &e;
    }
  }
  if (default_count == 0) {
    std::fprintf(stderr,
                 "[xe-gemm] WARNING: type '%s' has no tile marked default in "
                 "gemm_tile_list.hpp; using the first compiled config '%s'.\n",
                 type.c_str(), entries.front().name.c_str());
    return;
  }
  if (default_count > 1) {
    std::fprintf(stderr,
                 "[xe-gemm] WARNING: type '%s' has %d tiles marked default in "
                 "gemm_tile_list.hpp; using the first, '%s'.\n",
                 type.c_str(), default_count, first_default->name.c_str());
  }
}

/// Registration happens on first use rather than during static initialization, so the
/// registry cannot be read before gemm_launchers.cpp has filled it in regardless of link
/// order. std::once_flag also makes a first call from several threads safe.
///
/// Every type's registrar is called: the tag list is the same one that declares them, so
/// adding a gemm type there is all it takes for the API to see it.
inline void ensure_registered() {
  static std::once_flag once;
  std::call_once(once, [] {
#define GEMM_CALL_REGISTRAR(tag, ...) register_launchers_##tag();
    GEMM_TAG_LIST(GEMM_CALL_REGISTRAR)
#undef GEMM_CALL_REGISTRAR

    for (auto const &type : registry().type_order) {
      auto const &entries = registry().by_type.at(type);
      check_single_default(type, entries);  // warns when a type has no default row, or several
    }
  });
}

/// Adds one configuration to `type`'s candidate list. Called from gemm_launchers.cpp.
inline void register_launcher(char const *type, std::string name, LaunchFn launch,
                              WorkspaceFn workspace, bool is_default) {
  // Deriving the geometry by parsing the name we just composed keeps this registry and the
  // solver reading the name the same way; a malformed name is a programming error here.
  auto parsed = benchmark::parse_config_name(name);
  if (!parsed.valid) {
    std::fprintf(stderr, "[xe-gemm] ERROR: malformed configuration name '%s'; not registered.\n",
                 name.c_str());
    return;
  }

  auto &reg = registry();
  auto it = reg.by_type.find(type);
  if (it == reg.by_type.end()) {
    reg.type_order.emplace_back(type);
    it = reg.by_type.emplace(type, std::vector<LaunchEntry>{}).first;
  }
  it->second.push_back(LaunchEntry{std::move(name), parsed.geom, launch, workspace, is_default});
}

/// Candidates for `type`, or null if the type has none compiled in.
inline std::vector<LaunchEntry> const *candidates(char const *type) {
  ensure_registered();
  type = resolve_gemm_type_alias(type);
  auto const &reg = registry();
  auto it = reg.by_type.find(type);
  return it == reg.by_type.end() ? nullptr : &it->second;
}

/// Registered types, in registration order.
inline std::vector<std::string> const &registered_types() {
  ensure_registered();
  return registry().type_order;
}

} // namespace cutlass::apps::gemm::detail
