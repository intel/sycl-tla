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
    \brief The rules of the dense GEMM tile solver (gemm_tile_solver.hpp), in one place.

    The solver predicts a relative cost of every compiled tile of a gemm type at a problem shape
    and picks the lowest. This header holds everything that prediction depends on:

      DeviceFacts       what the device reports at run time (XeCores, EUs, last-level cache), and
                        its balance where it differs from the one the coefficients were chosen at;
      architecture      structural facts of the Xe dense-GEMM kernel, each with its derivation;
      coefficients      the balance ratios of the cost model, in DPAS issues: round values chosen
                        against tile-level timings of the stock kernel; each says what it scales;
      DRAM law          the fixed-overhead segment law of DRAM transfers and its constants;
      dtype rules       one row per gemm type: element sizes and the few per-type coefficients.

    Every fact, rule and coefficient the prediction reads is here; the tile lists
    (gemm_tile_list.hpp) say which tiles are scored, and which tiles may be
    listed. A rule that changes is changed here, not in the solver.
*/

#pragma once

#include <cstdint>
#include <string_view>

namespace cutlass::benchmark::tile_solver {

/////////////////////////////////////////////////////////////////////////////////////////////////
// What the device reports at run time
/////////////////////////////////////////////////////////////////////////////////////////////////

/// The device classes the model carries a balance for. kDefault is the balance the coefficients
/// below were chosen at; which class a device is is decided where the facts are read
/// (gemm_launch.hpp), the model only follows it.
enum class DeviceClass { kDefault = 0, kA = 1 };

/// The PCI device id of the devices in class kA; every other id is kDefault. No device query
/// reports the class, so the id is the only fact that tells it.
inline constexpr unsigned kDeviceClassAPciId = 0x674c;

inline constexpr DeviceClass device_class_from_pci_device_id(unsigned pci_device_id) {
  return pci_device_id == kDeviceClassAPciId ? DeviceClass::kA : DeviceClass::kDefault;
}

/// Parses a class name, "a" / "A" or "default", the one parser of the environment override
/// (gemm_launch.hpp) and the host tool's --device-class. Returns false and leaves *out alone for
/// any other text.
inline bool parse_device_class(char const* text, DeviceClass* out) {
  if (text == nullptr) return false;
  if ((text[0] == 'a' || text[0] == 'A') && text[1] == '\0') { *out = DeviceClass::kA; return true; }
  if (std::string_view(text) == "default") { *out = DeviceClass::kDefault; return true; }
  return false;
}

/// The DPAS issue rate per EU and clock a device of class `c` reports (DeviceFacts::dpas_rate): the one place
/// a class sets it (gemm_launch.hpp) and the one place the host tools read a class back from it.
inline constexpr double dpas_rate_of(DeviceClass c) { return c == DeviceClass::kA ? 2.0 : 1.0; }

/// The class whose dpas_rate_of() is `rate`: kA for its rate, kDefault for any other value (0 = not
/// reported included). For the host tools, which are given the facts a run reported and not the PCI id.
inline constexpr DeviceClass device_class_of_dpas_rate(double rate) {
  return rate == dpas_rate_of(DeviceClass::kA) ? DeviceClass::kA : DeviceClass::kDefault;
}

/// Rates of a class relative to the coefficients below: the L1 touches and the L2 lines an XeCore
/// serves per DPAS issue (scaling kL1TouchesPerDpas and kL2LinesPerDpas) and the DRAM lines per
/// XeCore (scaling kDramLinesPerDpasPerXeCore).
struct Balance {
  double l1_rate;
  double l2_rate;
  double dram_rate;
  // Whether the class's work-groups may run in a swizzled order (log2_swizzle > 0 of a Selection is
  // allowed): a class whose DRAM rate is far below its compute rate re-reads operands in the row-by-row
  // order.
  bool swizzle_raster;
};

/// Per class, the scale applied to kL1TouchesPerDpas, kL2LinesPerDpas and kDramLinesPerDpasPerXeCore.
/// Class A's rates are round fractions (3/8, 3/8, 1/2): the cache and DRAM service per DPAS issue of a
/// device that serves fewer touches and lines per issue than the default balance, chosen against
/// tile-level timings like the default coefficients.
/// The load-to-DPAS chain latency and the epilogue store rate are not scaled: only these three
/// rates were fitted per class, so the other terms keep the default coefficients.
inline constexpr Balance kBalances[] = {
    {1.0, 1.0, 1.0, false},          // kDefault
    {3.0 / 8.0, 3.0 / 8.0, 1.0 / 2.0, true},  // kA
};
static_assert(sizeof(kBalances) / sizeof(kBalances[0]) == 2, "kBalances needs one row per DeviceClass");

/// Device facts the solvers read, by API query (gemm_launch.hpp) or the host tools' flags. No part
/// defaults: 0 = not reported. A missing XeCore or EU count skips the solvers (the type's default
/// tile runs); a missing cache size reads as "the operands never fit". The cost model reads the
/// first three and device_class; the learned model (gemm_tile_nn.hpp) reads all but device_class.
struct DeviceFacts {
  int xe_cores = 0;               // XeCores (gpu_slices * gpu_subslices_per_slice)
  int eus_per_xe_core = 0;        // EUs per XeCore (max_compute_units / xe_cores)
  double llc_bytes = 0.0;         // last-level cache bytes (global_mem_cache_size)
  double clock_mhz = 0.0;         // maximum GPU clock (max_clock_frequency)
  double memory_bytes = 0.0;      // device memory bytes (global_mem_size)
  double memory_bus_bits = 0.0;   // memory bus width (ext_intel_memory_bus_width)
  double memory_clock_mhz = 0.0;  // memory clock (ext_intel_memory_clock_rate)
  double dpas_rate = 0.0;         // DPAS issue rate per EU and clock, 2 on CRI SKU1, else 1;
                                  // 0 = not reported, read as 1
  // Class of the device, which no device query reports as such: selects its Balance.
  DeviceClass device_class = DeviceClass::kDefault;

  bool valid() const { return xe_cores > 0 && eus_per_xe_core > 0; }
  Balance const& balance() const { return kBalances[int(device_class)]; }
  bool operator==(DeviceFacts const& o) const {
    return xe_cores == o.xe_cores && eus_per_xe_core == o.eus_per_xe_core && llc_bytes == o.llc_bytes &&
           clock_mhz == o.clock_mhz && memory_bytes == o.memory_bytes && memory_bus_bits == o.memory_bus_bits &&
           memory_clock_mhz == o.memory_clock_mhz && dpas_rate == o.dpas_rate &&
           device_class == o.device_class;
  }
};

namespace rules {

/////////////////////////////////////////////////////////////////////////////////////////////////
// Architecture: structural facts of the kernel on Xe, not fitted
/////////////////////////////////////////////////////////////////////////////////////////////////

// The kernel runs in the large register-file mode, which leaves this many hardware threads per
// EU. Sub-groups per XeCore = eus_per_xe_core * kThreadsPerEu.
inline constexpr int kThreadsPerEu = 4;
// The registers of one hardware thread in that mode, and the most a sub-group's accumulators and
// operands can take before the kernel spills (the rest stay reserved).
inline constexpr double kRegistersPerThread = 512.0;
inline constexpr double kRegistersBeforeSpill = 496.0;
// Work-groups the kernel lets share one XeCore (it requests no more SLM or barriers than this).
inline constexpr int kMaxWorkGroupsPerXeCore = 8;
// One DPAS computes 8 rows (the systolic depth) x 16 columns (the sub-group width) and reads
// 8 dwords = 32 bytes of K per lane, so K per DPAS = 32 / element bytes.
inline constexpr double kDpasRows = 8.0;
inline constexpr double kDpasColumns = 16.0;
inline constexpr double kDpasKBytes = 32.0;
// A 2D block load moves 64-byte lines; a B fragment is 16 columns wide, so 64 / (16 * element
// bytes) fragments share one line.
inline constexpr double kLineBytes = 64.0;
// Block-scaled types: the A and B scale tiles add this many L1 line touches per K step.
inline constexpr double kScaleTouchesPerKStep = 4.0;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Coefficients of the cost model
/////////////////////////////////////////////////////////////////////////////////////////////////
//
// Round values (a line, a power of two, a simple fraction), each chosen near the least-regret fit
// of the pick against tile-level timings of the stock kernel. They are balance ratios of the
// model, not hardware specifications; a device whose balance differs moves the relative costs, and
// the picks only as far as the balance between the terms moves.

// Unit of the model: the time one EU takes to issue one DPAS (8x16 output, 32 bytes of K) = 1. The
// model compares tiles, so only the balance between its terms matters; the result is a relative
// cost, not a time.
// One K step's load -> DPAS dependency chain of a sub-group, in DPAS issues.
inline constexpr double kLoadToDpasChainDpas = 25.0;
// L1 line touches one XeCore serves per DPAS issue.
inline constexpr double kL1TouchesPerDpas = 64.0;
// Extra touches per 64 bytes by which a fragment overruns the row-pitch alignment.
inline constexpr double kMisalignedTouchCost = 4.0;
// L2 -> L1 lines one XeCore moves per DPAS issue.
inline constexpr double kL2LinesPerDpas = 8.0;
// Lines of D one work-group's epilogue (the per-tile prologue and epilogue) stores per DPAS issue.
inline constexpr double kEpilogueLinesPerDpas = 8.0;
// DRAM lines one XeCore's share of the device's DRAM rate moves per DPAS issue, for segments of
// kDramReferenceSegmentBytes. A coefficient like kL2LinesPerDpas: SYCL reports no DRAM rate, and
// the solver runs nothing on the device to time one.
inline constexpr double kDramLinesPerDpasPerXeCore = 2.0;
// DRAM write rate relative to the read rate.
inline constexpr double kDramWriteToReadRate = 1.0;

/////////////////////////////////////////////////////////////////////////////////////////////////
// DRAM law: fixed overhead per contiguous segment
/////////////////////////////////////////////////////////////////////////////////////////////////
//
// Hockney's (r_inf, n_1/2) transfer model (R. W. Hockney, "The communication challenge for MPP:
// Intel Paragon and Meiko CS-2", Parallel Computing 20(3), 1994; R. W. Hockney and C. R. Jesshope,
// "Parallel Computers 2", 1988): a contiguous segment of s bytes costs as much as
// s + kDramSegmentOverheadBytes bytes at the peak rate, so its rate is peak / (1 + overhead / s)
// (overhead = n_1/2, the segment length that reaches half the peak rate).
// The rate coefficient above is the rate at kDramReferenceSegmentBytes; shorter segments (a narrow
// K-contiguous fragment, a short B row) cost more per byte. The DRAM term counts A, B and D bytes;
// the scale tensors of the block-scaled types are left out (a small fraction of A and B).

// Fixed cost of one contiguous segment, in bytes at the peak rate.
inline constexpr double kDramSegmentOverheadBytes = 16.0;
// Segment length at which the rate coefficient holds.
inline constexpr double kDramReferenceSegmentBytes = 1024.0;
// Fixed cost of one contiguous run of D rows a wave stores, in bytes at the write rate: the wave's
// stores to one row of D are one run, so a wave that is narrow in N stores shorter runs (the same
// law as above, with a longer overhead for the write path).
inline constexpr double kDramWriteRunOverheadBytes = 512.0;
// A strip order is only tried for a tile whose launched order moves at least this many times
// the DRAM time per compute time (the order saves traffic, it cannot beat the compute floor).
inline constexpr double kSwizzleMinDramShare = 1.0;
// ... and for a grid whose A and B, read once, are at least this share of the bytes D writes.
inline constexpr double kSwizzleMinReadShareOfD = 0.05;
// Largest log2 of the M tiles a wave block spans (the swizzled order of a class with swizzle_raster).
inline constexpr int kMaxLog2Swizzle = 5;
// Relative cost reduction a swizzled order must predict before it is chosen over the row-by-row order:
// the swizzled order moves work-groups between XeCores and shortens the runs of D a wave stores, which
// the model does not follow, so the margin has to cover that blind spot, not just a tie-break between
// two orders the model scores accurately.
inline constexpr double kSwizzleMinGain = 0.10;
// Shortest segment the law is applied to (shorter ones are charged as this long).
inline constexpr double kMinDramSegmentBytes = 16.0;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Per-type rules
/////////////////////////////////////////////////////////////////////////////////////////////////

struct DtypeRules {
  double element_bytes;        // bytes per A / B element
  double output_bytes;         // bytes per D element
  bool block_scaled;           // the MX types: scale tiles ride along with A and B
  double scale_touch_factor;   // L1 touch scale of the block-scaled types (coefficient), 1 elsewhere
  bool b_is_k_contiguous;      // B stored K-contiguous (the RCR mx fp4 types)
  // Scalar-scale-A types only (coefficient, 0 elsewhere): the A scales are scalar loads, one per A row
  // and K group, so a K step slows by this fraction per K group beyond kScalarScaleAFreeKGroups.
  double scalar_scale_a_slowdown_per_k_group;
  // Whether a swizzle_raster class may pick a strip order for this type: only a type whose swizzled
  // order has measured A/B evidence (--verify=device plus a perf sweep) on real hardware. A type
  // without that evidence always gets the row-by-row order, regardless of swizzle_raster.
  bool swizzle_validated;

  constexpr double k_per_dpas() const { return kDpasKBytes / element_bytes; }
  constexpr int fragments_per_line() const { return int(kLineBytes / (kDpasColumns * element_bytes)); }
};

// Scale-touch factors (coefficients): an MX fp8 / fp4 scale tile costs a fraction of a data
// tile's L1 touches.
inline constexpr double kMxFp8ScaleTouchFactor = 2.0 / 3.0;
inline constexpr double kMxFp4ScaleTouchFactor = 1.0 / 4.0;
inline constexpr double kMxFp4ScalarScaleATouchFactor = 1.0 / 8.0;
// Scalar-scale-A slowdown per K group beyond kScalarScaleAFreeKGroups (coefficient).
inline constexpr double kScalarScaleASlowdownPerKGroup = 1.0 / 16.0;
// The scalar-scale-A slowdown: K groups of a K step that are free (a 64-element step's two groups
// of 32), and the busy fraction of the XeCores at which it starts (ramping in to all busy).
inline constexpr double kScalarScaleAFreeKGroups = 2.0;
inline constexpr double kScalarScaleABusyStart = 0.5;

// Indexed by tile_solver::Dtype (gemm_tile_solver.hpp). swizzle_validated: true only for the types the
// PR that introduced the swizzled order measured with --verify=device plus a perf sweep (bf16, fp8
// e4m3, fp32, tf32, mx fp4, mx fp8 e4m3); the other six types default to the row-by-row order until
// they get the same evidence.
inline constexpr DtypeRules kDtypeRules[] = {
    // element output block  scale touch                     B K-contig  scalar-scale-A slowdown           swizzle validated
    {2.0,    2.0,   false, 1.0,                            false,      0.0,                              true},   // bf16
    {2.0,    2.0,   false, 1.0,                            false,      0.0,                              false},  // fp16
    {4.0,    4.0,   false, 1.0,                            false,      0.0,                              true},   // fp32
    {4.0,    4.0,   false, 1.0,                            false,      0.0,                              true},   // tf32
    {1.0,    2.0,   false, 1.0,                            false,      0.0,                              true},   // fp8 e4m3
    {1.0,    2.0,   true,  kMxFp8ScaleTouchFactor,         false,      0.0,                              true},   // mx fp8 e4m3
    {0.5,    2.0,   true,  kMxFp4ScaleTouchFactor,         true,       0.0,                              true},   // mx fp4
    {1.0,    2.0,   false, 1.0,                            false,      0.0,                              false},  // fp8 e5m2
    {1.0,    2.0,   true,  kMxFp8ScaleTouchFactor,         false,      0.0,                              false},  // mx fp8 e5m2
    {1.0,    2.0,   true,  kMxFp8ScaleTouchFactor,         false,      kScalarScaleASlowdownPerKGroup,  false},  // mx fp8 e4m3, scalar scale A
    {0.5,    2.0,   true,  kMxFp4ScalarScaleATouchFactor,  true,       0.0,                              false},  // mx fp4, scalar scale A
    {1.0,    2.0,   true,  kMxFp8ScaleTouchFactor,         false,      kScalarScaleASlowdownPerKGroup,  false},  // mx fp8 e5m2, scalar scale A
};

}  // namespace rules
}  // namespace cutlass::benchmark::tile_solver
