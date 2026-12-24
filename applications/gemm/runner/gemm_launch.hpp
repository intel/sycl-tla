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
    \brief Single templated entry point for launching an Xe GEMM configuration.

      gemm_launch<Config>(a, b, d, M, N, K, scale_a, scale_b, bias, workspace, opts);

    One call shape covers every GEMM family in gemm_configuration.hpp. Which of the
    optional operands a given Config accepts is a property of the Config, detected at
    compile time by the probes in gemm_traits.hpp:

      family                          scale_a / scale_b            bias
      ------------------------------  ---------------------------  --------------------
      GemmConfiguration (bf16/fp16/   must be null                 only if the Config's
      fp32/tf32/fp8 plain)                                         fusion has a bias
      W8A8GemmConfiguration (fp8      must be null                 operand, which of the
      upcast to fp16)                                              registered types is the
      BlockScalingGemmConfiguration   required, MX scale tensors:   GemmBias* four; the
      (mx fp8 / fp4)                  A: (M, ceil_div(K,GS), L)    rest use a plain
                                      B: (N, ceil_div(K,GS), L)    LinearCombination or
                                                                   LinCombEltAct and
                                                                   reject a non-null bias

    A bias, where the fusion has one, is N elements — one per column of D — with a batch
    stride of 0, so the same vector applies to every L batch. A null bias is always legal
    and contributes 0.

    Passing an operand a Config cannot consume returns Status::kErrorNotSupported rather
    than silently ignoring it, so a caller never gets a numerically wrong result from a
    dropped scale or bias.

    Strides are derived from M/N/K/L as the 00_gemm benchmark derives them: the packed stride
    (cutlass::make_cute_packed_stride over the layouts baked into the Config) of the shape with the
    unit-stride mode's extent rounded up to 16 bytes (padded_packed_stride, gemm_traits.hpp). For a
    shape whose unit-stride extents are already a whole 16 bytes this is the tight packed stride;
    for any other shape the caller's buffers must have the padded pitch (see gemm_api.hpp), so a
    shape launched here runs the same kernel arguments the benchmark runs.

    Memory is the caller's: A/B/C/D and the scale tensors are device pointers, and
    `workspace` is used as-is when non-null. Pass workspace == nullptr to have the call
    allocate (and free) a workspace itself; gemm_workspace_size<Config>() reports how many
    bytes a caller-provided buffer needs.

    Also defines the by-type-name overloads -- gemm_launch(char const *gemm_type, ...),
    gemm_workspace_size(char const *gemm_type, ...), gemm_types(), gemm_configs() -- that pick
    the tile for you via the solver in gemm_solver.hpp, given a gemm type name instead of a
    Config. Header-only like the rest of this API: no separate .cpp backs the registry these
    query (see gemm_registry.hpp for why that needs `inline` rather than an anonymous
    namespace). gemm_api.hpp is the header callers include for both forms; this file is where
    they are actually defined.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"

#include "cute/util/compat/device.hpp"

#include "gemm_launch_options.hpp"
#include "gemm_registry.hpp"
#include "gemm_tile_selector.hpp"
#include "gemm_traits.hpp"
#include "gemm_type_aliases.hpp"

namespace cutlass::apps::gemm {

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

/// Whether `T` (a kernel's Arguments) has a `tile_swizzle_size` field, i.e. supports a swizzled
/// (strip) work-group raster order.
template <class T, class = void>
struct HasTileSwizzleSize : std::false_type {};
template <class T>
struct HasTileSwizzleSize<T, cute::void_t<decltype(std::declval<T &>().tile_swizzle_size)>> : std::true_type {};

/// Builds the kernel arguments for one problem shape. Shared by gemm_workspace_size() and
/// gemm_launch() so the two can never disagree about how much workspace a launch needs.
template <class Config>
struct GemmArgumentBuilder {
  using Gemm = typename Config::Gemm;
  using GemmKernel = typename Gemm::GemmKernel;

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using StrideD = typename GemmKernel::StrideD;

  using ElementA = typename Gemm::ElementA;
  using ElementB = typename Gemm::ElementB;
  using ElementC = typename Gemm::ElementC;
  using ElementD = typename Gemm::ElementD;
  using ElementAccumulator = typename Gemm::ElementAccumulator;

  using CollectiveMainloop = typename GemmKernel::CollectiveMainloop;
  using ProblemShapeType = typename GemmKernel::ProblemShape;

  using ElementScaleA = typename ElementScaleAType<CollectiveMainloop>::type;
  using ElementScaleB = typename ElementScaleBType<CollectiveMainloop>::type;
  using StrideScaleA = typename StrideScaleAType<CollectiveMainloop>::type;
  using StrideScaleB = typename StrideScaleBType<CollectiveMainloop>::type;

  /// K elements per scale factor for block-scaled configurations.
  static constexpr int GroupSize = GroupKType<CollectiveMainloop>::value;

  static constexpr bool IsBlockScaled = is_blocked_scaled<CollectiveMainloop>;

  /// The epilogue fusion's host-side arguments, e.g. {alpha, beta} for a plain
  /// LinearCombination. Determines whether a bias operand exists.
  using FusionArguments =
      cute::remove_cvref_t<decltype(std::declval<typename GemmKernel::EpilogueArguments>().thread)>;

  static constexpr bool SupportsBias = has_bias<FusionArguments>;

  /// Fills in `arguments`, or returns a failure status when an operand this configuration
  /// cannot consume was supplied.
  static Status build(typename GemmKernel::Arguments &arguments, void const *a, void const *b,
                     void *d, int m, int n, int k, void const *scale_a, void const *scale_b,
                     void const *bias, GemmLaunchOptions const &options) {
    if (a == nullptr || b == nullptr || d == nullptr) {
      return Status::kErrorInvalidProblem;
    }
    if (m <= 0 || n <= 0 || k <= 0 || options.l <= 0) {
      return Status::kErrorInvalidProblem;
    }

    if constexpr (IsBlockScaled) {
      // The mainloop unconditionally reads both scale tensors.
      if (scale_a == nullptr || scale_b == nullptr) {
        return Status::kErrorInvalidProblem;
      }
    } else {
      // Nothing in the mainloop or epilogue would apply these.
      if (scale_a != nullptr || scale_b != nullptr) {
        return Status::kErrorNotSupported;
      }
    }

    if (bias != nullptr && !SupportsBias) {
      return Status::kErrorNotSupported;
    }

    int const l = options.l;

    // Whichever mode of an operand is the unit-stride one (M, N or K), its row pitch is rounded up
    // to 16 bytes and the caller allocates that pitch (see gemm_api.hpp); the logical M, N and K
    // stay unconstrained.
    auto stride_A = padded_packed_stride<ElementA>(StrideA{}, m, k, l);
    auto stride_B = padded_packed_stride<ElementB>(StrideB{}, n, k, l);
    // A configuration without a source has a void ElementC; C then shares D's pitch.
    auto stride_C = padded_packed_stride<cute::replace_void_t<ElementC, ElementD>>(StrideC{}, m, n, l);
    auto stride_D = padded_packed_stride<ElementD>(StrideD{}, m, n, l);

    arguments = Config::defaultArguments();
    arguments.mode = ::cutlass::gemm::GemmUniversalMode::kGemm;
    arguments.problem_shape = ProblemShapeType{m, n, k, l};
    if constexpr (HasTileSwizzleSize<decltype(arguments)>::value) {
      // The order this launch runs. The by-name launch paths resolve kLog2SwizzleAuto before they
      // get here; a launch through a compiled configuration type that still carries it (the caller
      // picked the tile itself and asked for no order) runs the plain order. 0 is the plain launch
      // order, so only a nonzero value sets the kernel's remap. Any nonzero
      // value is validated, so a caller never gets UB from a garbage override. A batched problem
      // takes the same order as a single GEMM of its M x N x K (the kernel remaps every batch slice).
      if (options.log2_swizzle != 0 && options.log2_swizzle != kLog2SwizzleAuto) {
        if (options.log2_swizzle < -cutlass::benchmark::tile_solver::rules::kMaxLog2Swizzle ||
            options.log2_swizzle > cutlass::benchmark::tile_solver::rules::kMaxLog2Swizzle) {
          return Status::kErrorInvalidProblem;
        }
        int const abs_log2 = options.log2_swizzle > 0 ? options.log2_swizzle : -options.log2_swizzle;
        arguments.tile_swizzle_size = 1 << abs_log2;
        // This header is parsed before the kernel header, so the enum is named through the field's
        // type; the values are TileSwizzleMode::kStripM (1) and kStripN (2) of xe_gemm.hpp.
        using SwizzleMode = decltype(arguments.tile_swizzle_mode);
        arguments.tile_swizzle_mode = static_cast<SwizzleMode>(options.log2_swizzle > 0 ? 1 : 2);
      }
    } else if (options.log2_swizzle != 0 && options.log2_swizzle != kLog2SwizzleAuto) {
      // This configuration's kernel has no strip order (StreamK / SplitK); an explicit order is
      // refused rather than ignored. The by-name launchers resolve 0 for such a type, so only a
      // caller's own nonzero value gets here.
      return Status::kErrorNotSupported;
    }

    if constexpr (!IsBlockScaled) {
      arguments.mainloop = {static_cast<ElementA const *>(a), stride_A,
                            static_cast<ElementB const *>(b), stride_B};
    } else {
      int const scale_k = cute::ceil_div(k, GroupSize);
      // The scale tensors' leading dimension is M (N) rounded up to the 2D block load's
      // alignment, whatever the logical M and N are (see gemm_traits.hpp).
      auto const scale_ext = scale_extents<CollectiveMainloop>(m, n);
      int const scale_m = scale_ext.m;
      int const scale_n = scale_ext.n;
      auto stride_SA =
          cutlass::make_cute_packed_stride(StrideScaleA{}, cute::make_shape(scale_m, scale_k, l));
      auto stride_SB =
          cutlass::make_cute_packed_stride(StrideScaleB{}, cute::make_shape(scale_n, scale_k, l));

      arguments.mainloop = {static_cast<ElementA const *>(a),           stride_A,
                            static_cast<ElementB const *>(b),           stride_B,
                            static_cast<ElementScaleA const *>(scale_a), stride_SA,
                            static_cast<ElementScaleB const *>(scale_b), stride_SB};
    }

    FusionArguments fusion{};
    fusion.alpha = static_cast<decltype(fusion.alpha)>(options.alpha);
    fusion.beta = static_cast<decltype(fusion.beta)>(options.beta);
    if constexpr (SupportsBias) {
      fusion.bias_ptr = static_cast<decltype(fusion.bias_ptr)>(bias);
    }

    // The runner pads the pitch of C and D (padded_stride), so the epilogue may widen their
    // unit-stride extent to a whole surface width (pitch_padded_by_caller).
    arguments.epilogue = {fusion, static_cast<ElementC const *>(options.c), stride_C,
                          static_cast<ElementD *>(d), stride_D, /*pitch_padded_by_caller=*/true};
    arguments.hw_info.device_id = options.device_id;
    arguments.hw_info.sm_count =
        options.sm_count > 0
            ? options.sm_count
            : KernelHardwareInfo::query_device_multiprocessor_count(options.device_id);

    return Status::kSuccess;
  }
};

} // namespace detail

/////////////////////////////////////////////////////////////////////////////////////////////////

/// See gemm_api.hpp for the documented declaration; defined here, inline, alongside
/// gemm_launch<Config>() below.
template <class Config>
size_t gemm_workspace_size(int m, int n, int k, GemmLaunchOptions const &options = {}) {
  using Builder = detail::GemmArgumentBuilder<Config>;
  using Gemm = typename Builder::Gemm;

  typename Gemm::GemmKernel::Arguments arguments{};
  // Only the shape matters for the workspace size, but the builder needs plausible
  // operands to pass its validation; the pointers are never dereferenced here.
  void const *dummy = reinterpret_cast<void const *>(std::size_t{1});
  void const *dummy_scale = Builder::IsBlockScaled ? dummy : nullptr;
  if (Builder::build(arguments, dummy, dummy, const_cast<void *>(dummy), m, n, k, dummy_scale,
                     dummy_scale, nullptr, options) != Status::kSuccess) {
    return 0;
  }
  return Gemm::get_workspace_size(arguments);
}

/// See gemm_api.hpp for the documented declaration; defined here, inline.
template <class Config>
Status gemm_launch(void const *a, void const *b, void *d, int m, int n, int k,
                   void const *scale_a = nullptr, void const *scale_b = nullptr,
                   void const *bias = nullptr, void *workspace = nullptr,
                   GemmLaunchOptions const &options = {}) {
  using Builder = detail::GemmArgumentBuilder<Config>;
  using Gemm = typename Builder::Gemm;

  typename Gemm::GemmKernel::Arguments arguments{};
  Status status =
      Builder::build(arguments, a, b, d, m, n, k, scale_a, scale_b, bias, options);
  if (status != Status::kSuccess) {
    return status;
  }

  Gemm gemm_op;
  status = gemm_op.can_implement(arguments);
  if (status != Status::kSuccess) {
    return status;
  }

  size_t const workspace_size = Gemm::get_workspace_size(arguments);

  // Only allocate when the caller did not hand us a buffer. An undersized buffer is an
  // error rather than a silent reallocation: the caller sized it for a reason.
  device_memory::allocation<uint8_t> owned_workspace;
  bool owns_workspace = false;
  if (workspace == nullptr) {
    if (workspace_size > 0) {
      owned_workspace.reset(workspace_size);
      workspace = owned_workspace.get();
      owns_workspace = true;
    }
  } else if (options.workspace_bytes < workspace_size) {
    return Status::kErrorWorkspaceNull;
  }

  status = gemm_op.initialize(arguments, workspace);
  if (status != Status::kSuccess) {
    return status;
  }

  status = gemm_op.run();
  if (status != Status::kSuccess) {
    return status;
  }

  if (options.synchronize || owns_workspace) {
    // A workspace we own dies with this call, so the kernel has to be done with it.
    compat::wait();
  }

  return Status::kSuccess;
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// By-type-name entry points: gemm_launch(char const *gemm_type, ...) and friends, letting the
// solver in gemm_solver.hpp pick the tile for a shape instead of the caller naming a Config.
/////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

/// The device facts the tile solver reads (gemm_tile_rules.hpp), queried from SYCL device
/// `device_id`: XeCores, EUs per XeCore, cache, clock, memory and DPAS rate. Queries only; nothing
/// runs on the device.
/// A compute-unit count that the XeCore count does not divide leaves the facts invalid.
inline benchmark::tile_solver::DeviceFacts query_device_facts(int device_id) {
  auto &dev = compat::get_device(device_id);
  benchmark::tile_solver::DeviceFacts facts;
  facts.xe_cores = KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  int const compute_units = int(dev.get_info<sycl::info::device::max_compute_units>());
  bool const divides = facts.xe_cores > 0 && compute_units % facts.xe_cores == 0;
  facts.eus_per_xe_core = divides ? compute_units / facts.xe_cores : 0;
  facts.llc_bytes = double(dev.get_info<sycl::info::device::global_mem_cache_size>());
  facts.clock_mhz = double(dev.get_info<sycl::info::device::max_clock_frequency>());
  facts.memory_bytes = double(dev.get_info<sycl::info::device::global_mem_size>());
#if defined(SYCL_INTEL_TARGET)
  if (dev.has(sycl::aspect::ext_intel_memory_bus_width)) {
    facts.memory_bus_bits = double(dev.get_info<sycl::ext::intel::info::device::memory_bus_width>());
  }
  if (dev.has(sycl::aspect::ext_intel_memory_clock_rate)) {
    facts.memory_clock_mhz = double(dev.get_info<sycl::ext::intel::info::device::memory_clock_rate>());
  }
#endif
  // The class comes from the PCI device id (device_class_from_pci_device_id). An experiment on
  // another class uses the offline tool's --device-class option.
  if (dev.has(sycl::aspect::ext_intel_device_id)) {
    facts.device_class = benchmark::tile_solver::device_class_from_pci_device_id(
        dev.get_info<sycl::ext::intel::info::device::device_id>());
  }
  facts.dpas_rate = benchmark::tile_solver::dpas_rate_of(facts.device_class);
  return facts;
}

/// query_device_facts(), kept once valid per device per process, with a per-thread copy of the
/// last device's facts so the common call takes no lock. Invalid facts are not kept: the next
/// call queries again.
inline benchmark::tile_solver::DeviceFacts const &device_facts(int device_id) {
  using benchmark::tile_solver::DeviceFacts;
  thread_local int cached_id = -1;
  thread_local DeviceFacts cached;
  if (device_id != cached_id) {
    static std::mutex mutex;
    static std::map<int, DeviceFacts> facts_by_device;
    std::lock_guard<std::mutex> lock(mutex);
    auto found = facts_by_device.find(device_id);
    if (found != facts_by_device.end()) {
      cached = found->second;
      cached_id = device_id;
      return cached;
    }
    DeviceFacts const facts = query_device_facts(device_id);
    if (!facts.valid()) {
      cached = facts;
      return cached;
    }
    cached = facts_by_device.emplace(device_id, facts).first->second;
    cached_id = device_id;
  }
  return cached;
}

/// Resolves `gemm_type` at this shape to one of the compiled configurations via the solver,
/// or null. The same solver, same preference order the 00_gemm benchmark uses when a
/// config-file line names a bare gemm type: built-in tile solver (hybrid by default) -> type
/// default -> first compiled. The solver predicts on device `device_id`, on `xe_cores` of its
/// XeCores when that is > 0. `group_size` >= 0 narrows the solver to the tiles of that
/// block-scaling group size. Ignores any tile dimension override in `options`; a caller with one
/// active wants solve_for_tile() below instead.
inline LaunchEntry const *solve(char const *gemm_type, int m, int n, int k, int group_size,
                                int device_id, GemmTileSolver solver = GemmTileSolver::kDefault,
                                int xe_cores = 0) {
  // Resolved once, up front, so every lookup below -- including the default-tile lookup in
  // pick_best_solution() -- keys off the canonical type name, whether the caller passed that name
  // or a short alias for it.
  char const *type = resolve_gemm_type_alias(gemm_type);
  auto const *candidates = detail::candidates(type);
  if (candidates == nullptr || candidates->empty()) {
    return nullptr;
  }

  auto name_of = [](LaunchEntry const &e) -> std::string const & { return e.name; };
  auto geom_of = [](LaunchEntry const &e) { return e.geom; };
  auto is_default_of = [](LaunchEntry const &e) { return e.is_default; };

  benchmark::TileFilter filter;
  filter.group_size = group_size;
  benchmark::tile_solver::DeviceFacts device;
  auto device_of = [&]() -> benchmark::tile_solver::DeviceFacts const & {
    device = device_facts(device_id);
    if (xe_cores > 0) {
      device.xe_cores = xe_cores;
    }
    return device;
  };
  int const chosen = benchmark::pick_best_solution(*candidates, name_of, geom_of, is_default_of,
                                                   std::string(type), m, n, k, device_of, filter,
                                                   nullptr, solver);
  return chosen < 0 ? nullptr : &(*candidates)[chosen];
}

/// The swizzled order (log2 of the M tiles per wave block) the cost model gives the configuration `entry`
/// of `gemm_type` at m x n x k on the device: what the solver chooses with a tile it picks itself, so
/// a tile that is pinned (a benchmark replaying the solver's pick, a --tile line) runs the same order.
/// 0 for a type the solver does not cover, invalid device facts, a class that runs row by row, or
/// `entry`'s own `Selection` (when the caller already has one) saying so.
inline int swizzle_order_for(char const *gemm_type, LaunchEntry const &entry, int m, int n, int k, int device_id,
                             int xe_cores = 0) {
  namespace ts = benchmark::tile_solver;
  ts::Dtype const dtype = ts::dtype_of_type(resolve_gemm_type_alias(gemm_type));
  if (dtype == ts::Dtype::kCount) return 0;
  ts::DeviceFacts device = device_facts(device_id);
  if (!device.valid()) return 0;
  if (xe_cores > 0) {
    device.xe_cores = xe_cores;
  }
  ts::Tile const tile{uint16_t(entry.geom.wg_m), uint16_t(entry.geom.wg_n), uint16_t(entry.geom.wg_k),
                      uint16_t(entry.geom.sg_m), uint16_t(entry.geom.sg_n), uint16_t(entry.geom.group_size)};

  int log2_swizzle = 0;
  bool along_n = false;
  ts::predict_tile_cost_swizzled(dtype, m, n, k, tile, device, &log2_swizzle, &along_n);
  return along_n ? -log2_swizzle : log2_swizzle;
}

/// The raster order gemm_launch()/gemm_workspace_size() use for `entry`: `options.log2_swizzle`
/// when the caller already set one (any value other than `kLog2SwizzleAuto`, including an explicit
/// 0 for the plain order), else swizzle_order_for()'s pick, unless `options.tile_solver` resolves to
/// kOff -- a disabled solver never queries the device for anything, including the raster order,
/// same contract as solve() above. A batched call resolves the same order as a single GEMM of
/// its M x N x K (the kernel remaps every batch slice the same way).
inline int resolved_log2_swizzle(char const *gemm_type, LaunchEntry const *entry, int m, int n, int k,
                               GemmLaunchOptions const &options) {
  if (entry == nullptr || options.log2_swizzle != kLog2SwizzleAuto ||
      benchmark::resolve_tile_solver(options.tile_solver) == GemmTileSolver::kOff) {
    return options.log2_swizzle == kLog2SwizzleAuto ? 0 : options.log2_swizzle;
  }
  return swizzle_order_for(gemm_type, *entry, m, n, k, options.device_id, options.sm_count);
}

/// Resolves `gemm_type` to the compiled configuration matching `options.tile` exactly, or the
/// fixed 256x256 workgroup / 4x8 subgroup fallback tile if nothing compiled matches it
/// exactly, or null if even that fallback isn't compiled either. Never falls through to
/// solve()'s solver above -- a caller that asked for a specific tile does not want a
/// different one picked for it. Only meaningful to call when `options.tile.names_geometry()`.
inline LaunchEntry const *solve_for_tile(char const *gemm_type,
                                         GemmLaunchOptions const &options) {
  char const *type = resolve_gemm_type_alias(gemm_type);
  auto const *candidates = detail::candidates(type);
  if (candidates == nullptr || candidates->empty()) {
    return nullptr;
  }

  auto geom_of = [](LaunchEntry const &e) { return e.geom; };

  GemmTileOverride const &tile = options.tile;
  benchmark::TileFilter const filter{tile.wg_m, tile.wg_n, tile.wg_k,
                                     tile.sg_m, tile.sg_n, tile.group_size};

  int chosen = benchmark::find_kernel(
      *candidates, [&](LaunchEntry const &e) { return filter.matches(geom_of(e)); });
  if (chosen >= 0) {
    return &(*candidates)[chosen];
  }

  benchmark::TileFilter const kFallback{256, 256, -1, 64, 32, tile.group_size};
  std::fprintf(stderr,
               "[xe-gemm] WARNING: no config compiled for '%s' matches %s; falling back "
               "to the 256x256 (4x8 subgroup) tile.\n",
               type, filter.describe().c_str());
  chosen = benchmark::find_kernel(
      *candidates, [&](LaunchEntry const &e) { return kFallback.matches(geom_of(e)); });
  if (chosen < 0) {
    std::fprintf(stderr,
                 "[xe-gemm] ERROR: the 256x256 (4x8 subgroup) fallback tile isn't "
                 "compiled for '%s' either; not falling back to the solver for an "
                 "explicit tile request.\n",
                 type);
    return nullptr;
  }
  return &(*candidates)[chosen];
}

/// Fills the device fields of a tile selector query (gemm_tile_solve.hpp TileQuery) for the device
/// `options` launches on (device_facts()); `options.sm_count` > 0 replaces the XeCore count.
inline void describe_device(TileQuery &query, GemmLaunchOptions const &options) {
  apps::gemm::describe_tile_device(device_facts(options.device_id), query);
  if (options.sm_count > 0) {
    query.xe_cores = options.sm_count;
  }
}

/// The configuration gemm_launch(gemm_type, ...) runs when the caller names no tile geometry
/// (no tile at all, or only the MX group size): the tile selector's pick (gemm_tile_selector.hpp:
/// the built-in tile solver by default, the one CUTLASS_GEMM_TILE_SELECTOR names, or off), else
/// solve() above. The group size is part of the problem (the layout of the caller's scale
/// operands), not a choice of tile, so the selector chooses among the compiled tiles with that
/// group size. With the selector off and no verbose output this is solve(), called the same way
/// as without the hook.
///
/// Untested here: `detail::candidates(type)` is the real, AOT-registered kernel list, so this
/// function's own wiring (the group-size filter's position remapping between it and
/// TileSelection::choose(), and the `built_in` fallback lambda) has no host-only unit test; the
/// pieces it wires together do (TileSelection::choose() in test_tile_solver.cpp,
/// pick_best_solution()'s full chain in test_tile_solver_non_cri.cpp).
inline LaunchEntry const *select_tile(char const *gemm_type, int m, int n, int k,
                                      GemmLaunchOptions const &options) {
  int const group_size = options.tile.group_size;
  TileSelection &selection = TileSelection::process();
  GemmTileSolver const solver = options.tile_solver;
  // Also a per-call choice that resolves to kOff (kOff itself, or any choice on a non-CRI build):
  // with the hook off there is nothing for it to ask, so the launch runs exactly as without it.
  if (!selection.enabled() && (solver == GemmTileSolver::kDefault ||
                               benchmark::resolve_tile_solver(solver) == GemmTileSolver::kOff)) {
    return solve(gemm_type, m, n, k, group_size, options.device_id, solver, options.sm_count);
  }

  char const *type = resolve_gemm_type_alias(gemm_type);
  auto const *candidates = detail::candidates(type);
  if (candidates == nullptr || candidates->empty()) {
    return nullptr;
  }

  // The selector and its cache see only the tiles with this group size; `matching` maps their
  // positions back to `candidates`.
  benchmark::TileFilter filter;
  filter.group_size = group_size;
  auto matches = [&](LaunchEntry const &e) { return filter.matches(e.geom); };
  auto matching = [&](int position) -> LaunchEntry const * {
    for (auto const &e : *candidates) {
      if (matches(e) && position-- == 0) {
        return &e;
      }
    }
    return nullptr;
  };
  auto make_tiles = [&] {
    std::vector<TileCandidate> tiles;
    for (auto const &e : *candidates) {
      if (matches(e)) {
        tiles.push_back(TileCandidate{e.geom.wg_m, e.geom.wg_n, e.geom.wg_k, e.geom.sg_m,
                                      e.geom.sg_n, e.geom.group_size, e.name.c_str()});
      }
    }
    return tiles;
  };
  auto describe = [&](TileQuery &query) { describe_device(query, options); };
  auto built_in = [&] {
    // A built-in solver (process default or per-call choice) that declines falls back to a solve on this
    // launch's device; the built-in solver's own gate (TileSolver::fitted_for()) decides whether
    // it can use that device.
    LaunchEntry const *entry = solve(type, m, n, k, group_size, options.device_id, solver,
                                     options.sm_count);
    int position = 0;
    for (auto const &e : *candidates) {
      if (&e == entry) {
        return position;
      }
      position += matches(e) ? 1 : 0;
    }
    return -1;
  };

  // -1 (cached like any answer) means solve() above found no tile of this group size: there is
  // nothing to launch, and it is not solved again.
  int const chosen = selection.choose(type, m, n, k, options.l, options.device_id,
                                      options.sm_count, group_size, make_tiles, describe,
                                      built_in, solver);
  return chosen < 0 ? nullptr : matching(chosen);
}

} // namespace detail

/// See gemm_api.hpp for the documented declaration; defined here, inline.
inline Status gemm_launch(char const *gemm_type, void const *a, void const *b, void *d, int m,
                          int n, int k, void const *scale_a = nullptr,
                          void const *scale_b = nullptr, void const *bias = nullptr,
                          void *workspace = nullptr, GemmLaunchOptions const &options = {},
                          std::string *chosen_config = nullptr) {
  if (gemm_type == nullptr) {
    return Status::kErrorNotSupported;
  }

  detail::LaunchEntry const *entry;
  GemmLaunchOptions launch_options = options;
  if (options.tile.names_geometry()) {
    entry = detail::solve_for_tile(gemm_type, options);
  } else {
    entry = detail::select_tile(gemm_type, m, n, k, options);
  }
  launch_options.log2_swizzle = detail::resolved_log2_swizzle(gemm_type, entry, m, n, k, options);
  if (entry == nullptr) {
    return Status::kErrorNotSupported;
  }

  if (chosen_config != nullptr) {
    *chosen_config = entry->name;
  }

  return entry->launch(a, b, d, m, n, k, scale_a, scale_b, bias, workspace, launch_options);
}

/// See gemm_api.hpp for the documented declaration; defined here, inline.
inline size_t gemm_workspace_size(char const *gemm_type, int m, int n, int k,
                                  GemmLaunchOptions const &options = {}) {
  if (gemm_type == nullptr) {
    return 0;
  }

  detail::LaunchEntry const *entry;
  GemmLaunchOptions launch_options = options;
  if (options.tile.names_geometry()) {
    entry = detail::solve_for_tile(gemm_type, options);
  } else {
    entry = detail::select_tile(gemm_type, m, n, k, options);
  }
  launch_options.log2_swizzle = detail::resolved_log2_swizzle(gemm_type, entry, m, n, k, options);
  return entry == nullptr ? 0 : entry->workspace(m, n, k, launch_options);
}

/// See gemm_api.hpp for the documented declaration; defined here, inline.
inline std::vector<std::string> gemm_types() { return detail::registered_types(); }

/// See gemm_api.hpp for the documented declaration; defined here, inline.
inline std::vector<std::string> gemm_configs(char const *gemm_type) {
  std::vector<std::string> names;
  if (gemm_type == nullptr) {
    return names;
  }

  if (auto const *candidates = detail::candidates(gemm_type)) {
    names.reserve(candidates->size());
    for (auto const &entry : *candidates) {
      names.push_back(entry.name);
    }
  }
  return names;
}

} // namespace cutlass::apps::gemm
