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
    \brief CUTLASS-profile-style `--A=<dtype>:<layout>` front end for 00_gemm config-file
    lines, local to this benchmark.

    A config-file line used to name one of the 38 gemm types by a dense alias
    (`bf16fp32_gemm_bias_silu`) that encodes its element types, layouts and fusion in one
    string a reader has to already know how to decode. This file lets a line instead name a
    *family* (the fusion pattern only, e.g. `gemm_bias_silu`) plus `--A=/--B=/--C=/--D=/--ACC=`
    operand flags, CUTLASS-profiler style, and resolves that combination to the same
    canonical gemm type name (`GemmBiasSiLUBF16_RRR`) `register_api_type()` registers.

    kGemmTypeDescriptors is a hand-transcribed, one-row-per-type mirror of the element types,
    layouts and accumulator every `using GemmXxx_RRR = detail::PlainGemm<...>` /
    `detail::MxGemm<...>` / `W8A8GemmConfiguration<...>` alias in
    `gemm/runner/gemm_types.hpp` actually uses, in the exact order `GEMM_TAG_LIST`
    (`gemm/runner/gemm_tile_list.hpp`) registers them. Deliberately separate from that public
    API's own alias table (`gemm_type_aliases.hpp`'s `resolve_gemm_type_alias()`): this
    resolver only feeds this benchmark's config-file front end, and never changes what name
    `gemm_launch()` itself accepts.
*/

#pragma once

#include <array>
#include <iostream>
#include <set>
#include <sstream>
#include <string>

namespace cutlass::benchmark {

struct GemmTypeDescriptor {
  char const* family;        // "gemm", "gemm_streamk", "gemm_bias_silu", "gemm_mx", ...
  char const* element_ab;    // shared A/B element: "bf16", "fp16", "fp32", "tf32", "e4m3", "e5m2", "e2m1"
  char const* layout_b;      // "row" or "column" -- A, C, D are always "row"
  char const* element_c;
  char const* element_d;
  char const* element_acc;
  char const* canonical_name; // the name register_api_type() registers, e.g. "GemmBF16_RRR"
};

/// One row per type register_api_benchmarks() (api_main.cpp) registers, in the same order.
inline constexpr std::array<GemmTypeDescriptor, 38> kGemmTypeDescriptors{{
    // Plain GEMM -- bf16
    {"gemm",             "bf16", "row",    "fp32", "bf16", "fp32", "GemmBF16_RRR"},
    {"gemm",             "bf16", "row",    "fp32", "fp32", "fp32", "GemmBF16FP32_RRR"},
    {"gemm_streamk",     "bf16", "row",    "fp32", "fp32", "fp32", "GemmStreamKBF16_RRR"},
    {"gemm_relu",        "bf16", "row",    "fp32", "fp32", "fp32", "GemmReLUBF16_RRR"},
    {"gemm_silu",        "bf16", "row",    "fp32", "fp32", "fp32", "GemmSiLUBF16_RRR"},
    {"gemm_gelu",        "bf16", "row",    "fp32", "fp32", "fp32", "GemmGELUBF16_RRR"},
    {"gemm_bias",        "bf16", "row",    "fp32", "fp32", "fp32", "GemmBiasBF16_RRR"},
    {"gemm_bias_relu",   "bf16", "row",    "fp32", "fp32", "fp32", "GemmBiasReLUBF16_RRR"},
    {"gemm_bias_silu",   "bf16", "row",    "fp32", "fp32", "fp32", "GemmBiasSiLUBF16_RRR"},
    {"gemm_bias_gelu",   "bf16", "row",    "fp32", "fp32", "fp32", "GemmBiasGELUBF16_RRR"},
    // Plain GEMM -- fp16
    {"gemm",             "fp16", "row",    "fp32", "fp16", "fp32", "GemmFP16_RRR"},
    {"gemm",             "fp16", "row",    "fp32", "fp32", "fp32", "GemmFP16FP32_RRR"},
    // Plain GEMM -- fp32 / tf32
    {"gemm",             "fp32", "row",    "fp32", "fp32", "fp32", "GemmFP32_RRR"},
    {"gemm",             "tf32", "row",    "fp32", "tf32", "fp32", "GemmTF32_RRR"},
    {"gemm",             "tf32", "row",    "fp32", "fp32", "fp32", "GemmTF32FP32_RRR"},
    // Plain GEMM -- FP8 / FP4 (CRI-only)
    {"gemm",             "e4m3", "row",    "fp32", "bf16", "fp32", "GemmE4M3_RRR"},
    {"gemm",             "e4m3", "row",    "fp32", "fp32", "fp32", "GemmE4M3FP32_RRR"},
    {"gemm",             "e4m3", "row",    "bf16", "bf16", "bf16", "GemmE4M3BF16_RRR"},
    {"gemm",             "e5m2", "row",    "fp32", "bf16", "fp32", "GemmE5M2_RRR"},
    {"gemm",             "e5m2", "row",    "fp32", "fp32", "fp32", "GemmE5M2FP32_RRR"},
    {"gemm",             "e5m2", "row",    "bf16", "bf16", "bf16", "GemmE5M2BF16_RRR"},
    {"gemm",             "e2m1", "column", "fp32", "fp32", "fp32", "GemmE2M1FP32_RCR"},
    {"gemm",             "e2m1", "column", "bf16", "bf16", "bf16", "GemmE2M1BF16_RCR"},
    // W8A8 (CRI-only)
    {"gemm_w8a8",        "e4m3", "row",    "fp32", "fp32", "fp32", "GemmW8A8E4M3_RRR"},
    {"gemm_w8a8",        "e5m2", "row",    "fp32", "fp32", "fp32", "GemmW8A8E5M2_RRR"},
    // MX block-scaled GEMM (CRI-only)
    {"gemm_mx",          "e4m3", "row",    "fp32", "bf16", "fp32", "GemmMxE4M3_RRR"},
    {"gemm_mx",          "e4m3", "row",    "fp32", "fp32", "fp32", "GemmMxE4M3FP32_RRR"},
    {"gemm_mx",          "e4m3", "row",    "bf16", "bf16", "bf16", "GemmMxE4M3BF16_RRR"},
    {"gemm_mx_scalar_a", "e4m3", "row",    "fp32", "bf16", "fp32", "GemmMxE4M3ScalarScaleA_RRR"},
    {"gemm_mx",          "e5m2", "row",    "fp32", "bf16", "fp32", "GemmMxE5M2_RRR"},
    {"gemm_mx",          "e5m2", "row",    "fp32", "fp32", "fp32", "GemmMxE5M2FP32_RRR"},
    {"gemm_mx",          "e5m2", "row",    "bf16", "bf16", "bf16", "GemmMxE5M2BF16_RRR"},
    {"gemm_mx_scalar_a", "e5m2", "row",    "fp32", "bf16", "fp32", "GemmMxE5M2ScalarScaleA_RRR"},
    {"gemm_mx_scalar_a", "e5m2", "row",    "fp32", "fp32", "fp32", "GemmMxE5M2ScalarScaleAFP32_RRR"},
    {"gemm_mx",          "e2m1", "column", "fp32", "bf16", "fp32", "GemmMxE2M1_RCR"},
    {"gemm_mx",          "e2m1", "column", "fp32", "fp32", "fp32", "GemmMxE2M1FP32_RCR"},
    {"gemm_mx",          "e2m1", "column", "bf16", "bf16", "bf16", "GemmMxE2M1BF16_RCR"},
    {"gemm_mx_scalar_a", "e2m1", "column", "fp32", "bf16", "fp32", "GemmMxE2M1ScalarScaleA_RCR"},
}};

namespace detail {

/// Splits "elem[:layout]" into its element and layout, defaulting layout when absent -- every
/// operand here is "row" far more often than not, so an omitted `--B=` behaves like `:row`.
inline std::string split_layout(std::string const& token, std::string* layout) {
  auto const pos = token.find(':');
  if (pos == std::string::npos) {
    *layout = "row";
    return token;
  }
  *layout = token.substr(pos + 1);
  return token.substr(0, pos);
}

} // namespace detail

inline std::set<std::string> const& known_gemm_families() {
  static const std::set<std::string> families = [] {
    std::set<std::string> s;
    for (auto const& d : kGemmTypeDescriptors) {
      s.insert(d.family);
    }
    return s;
  }();
  return families;
}

inline GemmTypeDescriptor const* find_gemm_type_descriptor(std::string const& canonical_name) {
  for (auto const& d : kGemmTypeDescriptors) {
    if (canonical_name == d.canonical_name) {
      return &d;
    }
  }
  return nullptr;
}

/// Resolves `family` + raw `--A=/--B=/--C=/--D=/--ACC=` values to the canonical gemm type
/// name they identify, e.g. ("gemm_bias_silu", "bf16:row", "bf16:row", "fp32:row", "fp32:row",
/// "fp32") -> "GemmBiasSiLUBF16_RRR". Returns nullptr and fills `*error` with a message
/// listing the valid combinations for `family` when nothing matches.
inline char const* resolve_gemm_type_id(std::string const& family, std::string const& a_flag,
                                         std::string const& b_flag, std::string const& c_flag,
                                         std::string const& d_flag, std::string const& acc_flag,
                                         std::string* error) {
  std::string a_layout, b_layout, c_layout, d_layout;
  std::string const a_elem = detail::split_layout(a_flag, &a_layout);
  std::string const b_elem = detail::split_layout(b_flag, &b_layout);
  std::string const c_elem = detail::split_layout(c_flag, &c_layout);
  std::string const d_elem = detail::split_layout(d_flag, &d_layout);

  if (a_layout != "row") {
    *error = "--A= layout must be row (A is row-major in every registered type); got '" +
             a_layout + "'";
    return nullptr;
  }
  if (c_layout != "row") {
    *error = "--C= layout must be row (C is row-major in every registered type); got '" +
             c_layout + "'";
    return nullptr;
  }
  if (d_layout != "row") {
    *error = "--D= layout must be row (D is row-major in every registered type); got '" +
             d_layout + "'";
    return nullptr;
  }
  if (a_elem != b_elem) {
    *error = "--A= and --B= must name the same element type; got A=" + a_elem + " B=" + b_elem;
    return nullptr;
  }

  bool family_known = false;
  std::ostringstream valid;
  for (auto const& d : kGemmTypeDescriptors) {
    if (family != d.family) {
      continue;
    }
    family_known = true;
    if (a_elem == d.element_ab && b_layout == d.layout_b && c_elem == d.element_c &&
        d_elem == d.element_d && acc_flag == d.element_acc) {
      return d.canonical_name;
    }
    valid << "\n  --A=" << d.element_ab << ":row --B=" << d.element_ab << ":" << d.layout_b
          << " --C=" << d.element_c << ":row --D=" << d.element_d << ":row --ACC="
          << d.element_acc << "  (" << d.canonical_name << ")";
  }

  if (!family_known) {
    *error = "unknown gemm family '" + family + "'";
  } else {
    *error = "no '" + family + "' type registered for A=" + a_elem + " B-layout=" + b_layout +
             " C=" + c_elem + " D=" + d_elem + " ACC=" + acc_flag +
             ". Valid combinations for '" + family + "':" + valid.str();
  }
  return nullptr;
}

namespace detail {

/// The value of `--<name>=<value>` on `line`, or "" if absent. Deliberately not
/// `cutlass::CommandLine`: its destructor throws on any flag a caller didn't ask for, and
/// this needs to read just five flags (A/B/C/D/ACC) off a line that also carries --m/--n/
/// --k/--tile/... which are none of this function's business -- GEMMOptions::parse() (its
/// own, separate CommandLine) reads those once the line reaches it.
inline std::string flag_value(std::string const& line, char const* name) {
  std::string const prefix = std::string("--") + name + "=";
  std::istringstream iss(line);
  std::string tok;
  iss >> tok; // the family/type token
  while (iss >> tok) {
    if (tok.compare(0, prefix.size(), prefix) == 0) {
      return tok.substr(prefix.size());
    }
  }
  return "";
}

} // namespace detail

/// Rewrites a config-file line whose first token is a known family name (e.g.
/// "gemm_bias_silu") into the same line with that token replaced by the canonical gemm type
/// name its `--A=/--B=/--C=/--D=/--ACC=` flags resolve to. A line whose first token is not a
/// known family -- in particular, an exact canonical name like "GemmBF16_RRR" -- is returned
/// unchanged, so typing the exact type still works.
inline std::string resolve_gemm_type_line(std::string const& line) {
  std::istringstream iss(line);
  std::string family;
  iss >> family;
  if (family.empty() || known_gemm_families().count(family) == 0) {
    return line;
  }

  std::string const a = detail::flag_value(line, "A");
  std::string const b = detail::flag_value(line, "B");
  std::string const c = detail::flag_value(line, "C");
  std::string const d = detail::flag_value(line, "D");
  std::string const acc = detail::flag_value(line, "ACC");

  std::string error;
  char const* canonical = resolve_gemm_type_id(family, a, b, c, d, acc, &error);
  if (canonical == nullptr) {
    std::cerr << "[gemm-api-bench] " << error << "\n  in config line: " << line << std::endl;
    return line;
  }

  auto const first_non_space = line.find_first_not_of(" \t");
  return std::string(canonical) + line.substr(first_non_space + family.size());
}

} // namespace cutlass::benchmark
