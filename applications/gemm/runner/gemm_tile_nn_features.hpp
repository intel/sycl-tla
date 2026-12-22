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
    \brief The inputs of the learned tile selector (gemm_tile_nn.hpp): physics of one (shape, tile,
    device), computed from the shape, the tile and the device facts the device reports at run time
    (tile_solver::DeviceFacts, gemm_tile_rules.hpp). The training pipeline
    (tools/gemm_tile_selector/) reads these same numbers through the gemm_tile_nn_features host
    tool, so this file is the only definition of the features.

    Feature set 10. A change of any feature is a new feature-set version and needs new weights.

    Time unit: the model's base time is a roofline in us, with the compute and DRAM rates in the
    unit of gemm_tile_rules.hpp (one EU issuing one DPAS per clock, kDramLinesPerDpasPerXeCore lines
    of DRAM per XeCore in that time). SYCL reports no DPAS issue rate and no DRAM rate, so compute is
    these rules times the reported clock and DeviceFacts::dpas_rate (2 on CRI SKU1), DRAM the
    rules times the clock; the network learns the rest of the time from the measurements.
*/
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "gemm_tile_rules.hpp"

namespace cutlass::benchmark::tile_nn {

inline constexpr int kFeatureSet = 10;
inline constexpr int kNumFeatures = 101;

/// Dtype order of the model's one-hot inputs: the order of tile_solver::Dtype and
/// tile_solver::rules::kDtypeRules.
enum class Dtype : int { bf16 = 0, f16, f32, tf32, f8, mxf8, mxf4, f8e5m2, mxf8e5m2, mxf8ssa, mxf4ssa, mxf8e5m2ssa };
inline constexpr int kNumDtypes = 12;
static_assert(sizeof(tile_solver::rules::kDtypeRules) / sizeof(tile_solver::rules::kDtypeRules[0]) == kNumDtypes,
              "the learned model's dtypes are the rules' dtypes");

struct Tile {
  int wm, wn, wk, sm, sn;  // WG M, N, K and SG M, N (--tile=wm x wn x wk x sm x sn)
};

using DeviceFacts = tile_solver::DeviceFacts;

inline constexpr char const* kFeatureNames[kNumFeatures] = {
    "dt_bfloat16", "dt_float16", "dt_float32", "dt_tfloat32", "dt_float8", "dt_mxfloat8", "dt_mxfloat4",
    "dt_float8e5m2", "dt_mxfloat8e5m2", "dt_mxfloat8ssa", "dt_mxfloat4ssa", "dt_mxfloat8e5m2ssa",
    "lm", "ln", "lk", "lwm", "lwn", "lwk", "lsm", "lsn", "lwk_bytes", "lnsg", "lrpx", "ltm", "ltn", "lkit",
    "lwaves_frac", "wave_quant", "fill_n", "rem_m_frac", "mis_a", "mis_b", "pow2", "regs", "spill",
    "lab_bytes", "lt_flop", "lt_byte", "pad_eff",
    "hw_xe_cores", "hw_eus_per_xe_core", "hw_llc_bytes", "hw_clock_mhz", "hw_memory_bytes",
    "hw_memory_bus_bits", "hw_memory_clock_mhz", "hw_dpas_rate",
    "ph_t_comp", "ph_t_mem_min", "ph_t_mem_nore", "ph_roof", "ph_comp_vs_mem", "ph_wave_eff", "ph_pipe_eff",
    "ph_lkit", "ph_ai_tile", "ph_ai_shape", "ph_ridge", "ph_ab_vs_l2", "ph_wave_ws_vs_l2",
    "ph_ref", "ph_ref_comp", "ph_ref_mem", "ph_ref_eff", "ph_roof_vs_ref",
    "st_touch_a", "st_touch_b", "st_mis_touch_a", "st_mis_touch_b", "st_l1_core", "st_nmsg", "st_dpas_sg",
    "st_dpas_core", "st_msg_vs_dpas", "st_touch_vs_dpas", "st_l2_core", "st_l2_a", "st_l2_b", "st_load_lines",
    "st_b_lines", "st_prefetch", "st_epi", "st_rpx_gt1", "st_lrr", "st_reads", "st_foot_vs_l2", "st_rd_vs_ab",
    "st_along_m", "st_lnf", "st_lns", "st_min_tmtn", "st_gcd_a", "st_gcd_b", "st_sn16", "st_sn_odd80",
    "st_sn48", "st_wk512", "st_ar_wg", "st_ar_sg", "st_edge", "st_part_n"};

namespace detail {

inline double lg(double x) { return std::log2(x > 1e-9 ? x : 1e-9); }
inline double clip(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
/// log2 of a reported device fact, 0 when the device does not report it.
inline double lg_fact(double x) { return x > 0.0 ? std::log2(x) : 0.0; }
/// Lowest set bit of the byte count, capped at a line (a line when <= 0).
inline double pitch_alignment(double x) {
  auto v = static_cast<int64_t>(x);
  double const line = tile_solver::rules::kLineBytes;
  if (v <= 0) {
    return line;
  }
  int64_t low = v & -v;
  return static_cast<double>(low) < line ? static_cast<double>(low) : line;
}

}  // namespace detail

/// Fills f[kNumFeatures] (unstandardised) and returns the roofline time in us, the base the
/// network's output scales.
inline double features(Dtype dt, double m, double n, double k, Tile const& t, DeviceFacts const& device, double* f) {
  using namespace detail;
  namespace rules = tile_solver::rules;
  rules::DtypeRules const& D = rules::kDtypeRules[static_cast<int>(dt)];
  double const eb = D.element_bytes, eo = D.output_bytes;
  double const kd = D.k_per_dpas();
  int const pair = D.fragments_per_line();
  bool const kcb = D.b_is_k_contiguous;
  double const line = rules::kLineBytes;
  double const wm = t.wm, wn = t.wn, wk = t.wk, sm = t.sm, sn = t.sn;
  double const xe = device.xe_cores;
  double const threads_per_core = double(device.eus_per_xe_core) * rules::kThreadsPerEu;
  // Rates (time unit: file comment): FLOPs per us of every EU issuing DPAS, DRAM bytes per us.
  double const flops_per_dpas = 2.0 * rules::kDpasRows * rules::kDpasColumns * kd;
  double const dpas_rate = device.dpas_rate > 0.0 ? device.dpas_rate : 1.0;
  double const flops_per_us = xe * device.eus_per_xe_core * dpas_rate * flops_per_dpas * device.clock_mhz;
  double const bytes_per_us = xe * rules::kDramLinesPerDpasPerXeCore * line * device.clock_mhz;
  // ---- tile geometry
  double const nsg = static_cast<double>((t.wm / t.sm) * (t.wn / t.sn));
  double const rpx =
      clip(static_cast<double>(static_cast<int64_t>(threads_per_core / nsg)), 1.0, rules::kMaxWorkGroupsPerXeCore);
  double const w = xe * rpx;
  double const tm = std::ceil(m / wm), tn = std::ceil(n / wn), kit = std::ceil(k / wk);
  double const nt = tm * tn;
  double const waves_ceil = std::ceil(nt / w), waves_frac = nt / w;
  double const rr = std::fmax(std::fmin(std::ceil(nt / xe), rpx), 1.0);
  bool const paired = (t.sn % (int(rules::kDpasColumns) * pair)) == 0;
  double const width_b = paired ? pair * rules::kDpasColumns * eb : rules::kDpasColumns * eb;
  double const width_a = std::fmin(line, wk * eb);
  double const gcd_a = pitch_alignment(k * eb), gcd_b = pitch_alignment(kcb ? k * eb : n * eb);
  double const mis_a = std::fmax(0.0, (width_a - gcd_a) / line), mis_b = std::fmax(0.0, (width_b - gcd_b) / line);
  auto const pk = static_cast<int64_t>(k * eb);
  double const pow2 = ((pk & (pk - 1)) == 0) ? 1.0 : 0.0;
  // Accumulator and operand registers of one sub-group.
  double const regs = sm * sn / 16.0 + (sm + sn) * wk * eb / 64.0;
  double const spill = regs > rules::kRegistersBeforeSpill ? 1.0 : 0.0;
  double const a_b = m * k * eb, b_b = n * k * eb, c_b = m * n * eo;
  double const rem_n = n - (tn - 1.0) * wn, fill_n = rem_n / wn;
  double const rem_m = m - (tm - 1.0) * wm;
  int i = 0;
  // ---- raw
  for (int j = 0; j < kNumDtypes; ++j) f[i++] = (j == static_cast<int>(dt)) ? 1.0 : 0.0;
  f[i++] = std::log2(m); f[i++] = std::log2(n); f[i++] = std::log2(k);
  f[i++] = std::log2(wm); f[i++] = std::log2(wn); f[i++] = std::log2(wk); f[i++] = std::log2(sm); f[i++] = std::log2(sn);
  f[i++] = std::log2(wk * eb);
  f[i++] = std::log2(nsg); f[i++] = std::log2(rpx);
  f[i++] = std::log2(tm); f[i++] = std::log2(tn); f[i++] = std::log2(kit);
  f[i++] = std::log2(waves_frac);
  f[i++] = waves_ceil - waves_frac;
  f[i++] = fill_n; f[i++] = rem_m / wm;
  f[i++] = mis_a; f[i++] = mis_b; f[i++] = pow2;
  f[i++] = regs / rules::kRegistersPerThread; f[i++] = spill;
  f[i++] = std::log2(a_b + b_b);
  f[i++] = std::log(2 * m * n * k / flops_per_us);
  f[i++] = std::log((a_b + b_b + c_b) / bytes_per_us);
  f[i++] = (m * n) / (tm * wm * tn * wn);
  // ---- the device facts as reported (0 = not reported)
  f[i++] = lg_fact(device.xe_cores); f[i++] = lg_fact(device.eus_per_xe_core); f[i++] = lg_fact(device.llc_bytes);
  f[i++] = lg_fact(device.clock_mhz); f[i++] = lg_fact(device.memory_bytes); f[i++] = lg_fact(device.memory_bus_bits);
  f[i++] = lg_fact(device.memory_clock_mhz); f[i++] = lg_fact(dpas_rate);
  // ---- phys
  double const wave_eff = nt / (std::ceil(nt / w) * w);
  double const L = std::ceil(nt / w) * kit, pipe_eff = L / (L + 2.0);
  double const t_comp = 2 * (tm * wm) * (tn * wn) * k / flops_per_us / wave_eff / pipe_eff;
  double const t_mem_min = (a_b + b_b + c_b) / bytes_per_us;
  double const t_mem_nore = (a_b * tn + b_b * tm + c_b) / bytes_per_us;
  double const l2 = device.llc_bytes;
  double const wave_ws = std::fmin(nt, w) * (wm + wn) * wk * eb;
  double const roof = std::fmax(t_comp, t_mem_min);
  // Tile-independent reference: the shape's roofline at the best of three common work-group
  // tiles, one work-group per XeCore per wave, with fixed floors on the wave and pipeline
  // efficiency (0.85, 0.95) and on the DRAM efficiency (0.875).
  double best = 0, waves = 1;
  int const ref_tiles[3][2] = {{256, 256}, {256, 128}, {128, 256}};
  for (auto const& tt : ref_tiles) {
    double const g = std::ceil(m / tt[0]) * std::ceil(n / tt[1]);
    double const wv = std::ceil(g / xe);
    double const eff = std::fmax(g / (wv * xe), 0.85) * (m * n) / (double(tt[0]) * tt[1] * g);
    if (eff > best) { best = eff; waves = wv; }
  }
  double const dd = rules::kDtypeRules[0].element_bytes / eb;  // DPAS rate relative to bf16
  double const ref_steps = waves * k / 32.0 / dd;
  double const ref_c = 2 * m * n * k / flops_per_us / best / (ref_steps / (ref_steps + 2.0)) / 0.95;
  double const ref_m = (a_b + b_b + c_b) / bytes_per_us / 0.875;
  double const ref = std::fmax(ref_c, ref_m);
  f[i++] = std::log(t_comp); f[i++] = std::log(t_mem_min); f[i++] = std::log(t_mem_nore); f[i++] = std::log(roof);
  f[i++] = std::log(t_comp / t_mem_min);
  f[i++] = wave_eff; f[i++] = pipe_eff; f[i++] = std::log2(kit);
  f[i++] = std::log2(2 * wm * wn / ((wm + wn) * eb));
  f[i++] = std::log2(2 * m * n * k / (a_b + b_b + c_b));
  f[i++] = std::log2(flops_per_us / bytes_per_us);
  f[i++] = lg((a_b + b_b) / l2); f[i++] = lg(wave_ws / l2);
  f[i++] = std::log(ref); f[i++] = std::log(ref_c); f[i++] = std::log(ref_m); f[i++] = best;
  f[i++] = std::log(roof / ref);
  // ---- structure: the cost model's terms (gemm_tile_solver.hpp) as unweighted counts
  double const k_lines = std::fmax(1.0, std::ceil(wk * eb / line));
  double const frag = paired ? sn / rules::kDpasColumns / pair : sn / rules::kDpasColumns;
  double const ta = sm * k_lines, tb = wk * frag;
  double const nmsg = std::ceil(sm / 32.0) * k_lines + frag;
  double const dpas = (sm / rules::kDpasRows) * (sn / rules::kDpasColumns) * (wk / kd);
  bool const along_m = tn > tm;
  double const nf = along_m ? tm : tn, ns = along_m ? tn : tm;
  double const fo = along_m ? a_b : b_b, sec = along_m ? b_b : a_b;
  double const share = clip(w / std::fmax(nf, 1.0) - 1.0, 0.0, 1.0);
  double const raw_reads = (w >= nf) ? share * waves_ceil + (1 - share) * ns : ns;
  double const foot = fo + 2.0 * sec / std::fmax(ns, 1.0);
  f[i++] = lg(ta); f[i++] = lg(tb); f[i++] = std::log1p(mis_a * ta); f[i++] = std::log1p(mis_b * tb);
  f[i++] = lg(nsg * rr * (ta + tb));
  f[i++] = lg(nmsg); f[i++] = lg(dpas); f[i++] = lg(nsg * rr * dpas);
  f[i++] = lg(nmsg / dpas); f[i++] = lg(nsg * (ta + tb) / (nsg * dpas));
  f[i++] = lg(rr * (wm + wn) * wk * eb);
  f[i++] = lg(wm * wk * eb); f[i++] = lg(wn * wk * eb);
  f[i++] = lg((sm + sn) * wk * eb / line); f[i++] = lg(sn * wk * eb / line);
  f[i++] = lg((wm + wn) * wk * eb / line / nsg);
  f[i++] = lg(wm * wn * eo); f[i++] = rpx > 1 ? 1.0 : 0.0; f[i++] = lg(rr);
  f[i++] = lg(raw_reads); f[i++] = lg(foot / l2); f[i++] = lg((fo * raw_reads + sec) / (a_b + b_b));
  f[i++] = along_m ? 1.0 : 0.0; f[i++] = lg(nf); f[i++] = lg(ns);
  f[i++] = lg(std::fmin(tm, tn));
  f[i++] = lg(gcd_a); f[i++] = lg(gcd_b);
  f[i++] = t.sn == 16 ? 1.0 : 0.0;
  f[i++] = (t.sn >= 80 && (t.sn / 16) % 2 == 1) ? 1.0 : 0.0;
  f[i++] = (t.sn == 48 && t.sm >= 88) ? 1.0 : 0.0;
  f[i++] = t.wk >= 512 ? 1.0 : 0.0;
  f[i++] = std::log2(wm / wn); f[i++] = std::log2(sm / sn);
  f[i++] = (tm >= 2 && t.sm > t.sn && rem_m < 0.5 * wm) ? 1.0 : 0.0;
  f[i++] = fill_n < 1 ? 1.0 : 0.0;
  static_assert(kNumFeatures == kNumDtypes + 3 + 5 + 1 + 2 + 3 + 1 + 1 + 2 + 3 + 2 + 1 + 2 + 1 + 8 + 18 + 36,
                "kNumFeatures and the features written above disagree");
  return roof;
}

}  // namespace cutlass::benchmark::tile_nn
