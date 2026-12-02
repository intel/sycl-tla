/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
  \brief Target selection shared by the FMHA dispatcher and in-process callers.
*/
#pragma once

#include <iostream>
#include <string>

namespace fmha_fwd_dispatch {

struct DtypeInfo {
  char const* name;
  char const* target_suffix;
  char const* description;
  bool q_only_target;
  bool mixed_kv_target;
  bool is_e2m1;
};

inline constexpr DtypeInfo DtypeList[] = {
  {"bf16", "bf16", "bfloat16 data", true, false, false},
  {"fp8_e5m2", "fp8_e5m2", "FP8 E5M2 data", true, true, false},
  {"fp8_e4m3", "fp8_e4m3", "FP8 E4M3 data", true, true, false},
#if (SYCL_INTEL_TARGET == 35)
  {"fp16", "fp16", "float16 query data for mixed KV targets", false, false, false},
  {"fp4_e2m1", "fp4_e2m1", "FP4 E2M1 data", true, false, true},
  {"mxfp8_e5m2", "mxfp8_e5m2", "MX FP8 E5M2 data", true, false, false},
  {"mxfp8_e4m3", "mxfp8_e4m3", "MX FP8 E4M3 data", true, true, false},
  {"mxfp4_e2m1", "mxfp4_e2m1", "MX FP4 E2M1 data", true, false, true},
#endif
};

struct DispatchOptions {
  std::string mode = "prefill";
  std::string q_dtype = "bf16";
  std::string kv_dtype;
  std::string mma_dtype;
  int head_size_qk = 0;
  int head_size_vo = 0;
  int page_size = 0;
  bool head_size_vo_specified = false;
  bool page_size_specified = false;
  bool help = false;
  bool is_causal = false;
  bool varlen = false;
};

inline DtypeInfo const* find_dtype(std::string const& dtype) {
  for (auto const& info : DtypeList) {
    if (dtype == info.name) {
      return &info;
    }
  }
  return nullptr;
}

inline bool has_q_only_target(std::string const& dtype) {
  auto const* info = find_dtype(dtype);
  return info != nullptr && info->q_only_target;
}

inline bool has_mixed_kv_target(std::string const& dtype) {
  auto const* info = find_dtype(dtype);
  return info != nullptr && info->mixed_kv_target;
}

inline bool is_e2m1_dtype(std::string const& dtype) {
  auto const* info = find_dtype(dtype);
  return info != nullptr && info->is_e2m1;
}

inline std::string supported_dtype_names() {
  std::string names;
  for (auto const& info : DtypeList) {
    if (!names.empty()) {
      names += ", ";
    }
    names += info.name;
  }
  return names;
}

inline std::string target_dtype_suffix(std::string const& dtype) {
  auto const* info = find_dtype(dtype);
  return info == nullptr ? dtype : info->target_suffix;
}

inline bool has_kv_dtype(DispatchOptions const& options) {
  return !options.kv_dtype.empty();
}

inline std::string effective_kv_dtype(DispatchOptions const& options) {
  return has_kv_dtype(options) ? options.kv_dtype : options.q_dtype;
}

inline bool is_mixed_kv_pair(std::string const& q_dtype, std::string const& kv_dtype) {
#if (SYCL_INTEL_TARGET == 35)
  if (!has_mixed_kv_target(kv_dtype)) {
    return false;
  }
  if (target_dtype_suffix(kv_dtype) == "fp8_e5m2") {
    return q_dtype == "bf16";
  }
  return q_dtype == "fp16" || (q_dtype == "bf16" && target_dtype_suffix(kv_dtype) == "fp8_e4m3");
#else
  return false;
#endif
}

inline bool is_supported_bf16_q_fp8_kv_mma_dtype(std::string const& mma_dtype) {
  return mma_dtype.empty() || mma_dtype == "bf16" || mma_dtype == "fp8" || mma_dtype == "fp8_e4m3";
}

inline bool is_supported_head_size(int head_size) {
  return head_size == 64 || head_size == 72 || head_size == 96 || head_size == 128 ||
      head_size == 192 || head_size == 256
#if (SYCL_INTEL_TARGET == 35)
      || head_size == 512
#endif
      ;
}

inline bool validate_options(DispatchOptions const& options) {
  if (options.mode != "prefill" && options.mode != "decode") {
    std::cerr << "Error: --mode must be prefill or decode." << std::endl;
    return false;
  }
  if (find_dtype(options.q_dtype) == nullptr) {
    std::cerr << "Error: unsupported --q_dtype: " << options.q_dtype << "\n"
              << "Supported data formats: " << supported_dtype_names() << std::endl;
    return false;
  }
  if (has_kv_dtype(options) && find_dtype(options.kv_dtype) == nullptr) {
    std::cerr << "Error: unsupported --kv_dtype: " << options.kv_dtype << "\n"
              << "Supported data formats: " << supported_dtype_names() << std::endl;
    return false;
  }
  if (has_kv_dtype(options) && !is_mixed_kv_pair(options.q_dtype, options.kv_dtype)) {
    std::cerr << "Error: --q_dtype=" << options.q_dtype << " with --kv_dtype=" << options.kv_dtype
              << " is not a mixed KV target; supported pairs are --q_dtype=fp16 with"
                 " --kv_dtype=fp8_e4m3 or mxfp8_e4m3, and --q_dtype=bf16 with --kv_dtype=fp8_e4m3 or fp8_e5m2."
              << std::endl;
    return false;
  }
  if (!options.mma_dtype.empty()) {
    if (!is_supported_bf16_q_fp8_kv_mma_dtype(options.mma_dtype)) {
      std::cerr << "Error: unsupported --mma_dtype: " << options.mma_dtype
                << " (expected bf16, fp8_e4m3, or fp8)." << std::endl;
      return false;
    }
    if (!(options.q_dtype == "bf16" && has_kv_dtype(options) &&
          (target_dtype_suffix(options.kv_dtype) == "fp8_e4m3" ||
           target_dtype_suffix(options.kv_dtype) == "fp8_e5m2"))) {
      std::cerr << "Error: --mma_dtype is only supported with --q_dtype=bf16 and FP8 E4M3/E5M2 KV."
                << std::endl;
      return false;
    }
  }
  if (!has_kv_dtype(options) && !has_q_only_target(options.q_dtype)) {
    std::cerr << "Error: --q_dtype=" << options.q_dtype
              << " requires --kv_dtype=fp8_e4m3 or --kv_dtype=mxfp8_e4m3." << std::endl;
    return false;
  }
  if (!is_supported_head_size(options.head_size_qk)) {
    std::cerr << "Error: --head_size_qk must be one of 64, 72, 96, 128, 192, 256, or 512." << std::endl;
    return false;
  }
  if (options.head_size_vo_specified && options.head_size_qk != options.head_size_vo) {
    std::cerr << "Error: --head_size_qk must match --head_size_vo." << std::endl;
    return false;
  }
  if (options.page_size_specified && options.page_size < 0) {
    std::cerr << "Error: --page_size must be non-negative." << std::endl;
    return false;
  }
  if (options.head_size_qk == 96 &&
      (is_e2m1_dtype(options.q_dtype) || is_e2m1_dtype(effective_kv_dtype(options)))) {
    std::cerr << "Error: head_size_qk=96 does not support e2m1 input types." << std::endl;
    return false;
  }
  if (options.head_size_qk == 72 &&
      (options.mode != "prefill" || options.q_dtype != "bf16" || has_kv_dtype(options))) {
    std::cerr << "Error: head_size_qk=72 is built for bf16 prefill only." << std::endl;
    return false;
  }
  if (options.head_size_qk == 512 &&
      (is_e2m1_dtype(options.q_dtype) || is_e2m1_dtype(effective_kv_dtype(options)))) {
    std::cerr << "Error: head_size_qk=512 does not support e2m1 input types." << std::endl;
    return false;
  }
  if (options.head_size_qk == 512 && options.varlen) {
    std::cerr << "Error: head_size_qk=512 varlen targets are not instantiated." << std::endl;
    return false;
  }
  bool const mixed_decode_varlen = options.mode == "decode" && options.varlen &&
      options.head_size_qk == 256 && options.mma_dtype == "bf16";
  if (has_kv_dtype(options) && target_dtype_suffix(options.kv_dtype) == "fp8_e5m2"
      && !mixed_decode_varlen) {
    std::cerr << "Error: E5M2 mixed KV requires D256 decode --varlen with --mma_dtype=bf16."
              << std::endl;
    return false;
  }
  if (options.varlen && has_kv_dtype(options) && options.q_dtype == "bf16" && !mixed_decode_varlen) {
    std::cerr << "Error: bf16-Q mixed varlen requires D256 decode with --mma_dtype=bf16."
              << std::endl;
    return false;
  }
  return true;
}

// Data format suffix of a (q_dtype, kv_dtype, mma_dtype) tuple; an empty kv_dtype means K/V use q_dtype.
inline std::string dtype_suffix(std::string const& q_dtype, std::string const& kv_dtype,
                                std::string const& mma_dtype = {}) {
  if (kv_dtype.empty()) {
    return target_dtype_suffix(q_dtype);
  }
  if (target_dtype_suffix(kv_dtype) == "fp8_e5m2") {
    return "q" + q_dtype + "_kvfp8_e5m2_mma" + (mma_dtype.empty() ? "fp8" : mma_dtype);
  }
  if (target_dtype_suffix(kv_dtype) == std::string("fp8_e4m3")) {
    if (q_dtype == "bf16") {
      if (mma_dtype == "fp8" || mma_dtype == "fp8_e4m3") {
        return "qbf16_kvfp8_e4m3_mmafp8";
      }
      return "qbf16_kvfp8_e4m3_mmabf16";
    }
    return "qfp16_kvfp8_e4m3_mmafp16";
  }
  return "qfp16_kvmxfp8_e4m3_mmafp16";
}

inline std::string dtype_suffix(DispatchOptions const& options) {
  return dtype_suffix(options.q_dtype, options.kv_dtype, options.mma_dtype);
}

// Each concrete target is one source file; it selects the data format at runtime.
inline std::string source_suffix(DispatchOptions const& options) {
  if (options.varlen) {
    return "_varlen";
  }
  if (has_kv_dtype(options)) {
    return "_mixed_precision";
  }
  if (options.q_dtype.rfind("mx", 0) == 0) {
    return "_mxfp";
  }
  return "";
}

inline std::string target_name(DispatchOptions const& options) {
  return "06_xe_fmha_fwd_" + options.mode + "_hdim" +
      std::to_string(options.head_size_qk) + source_suffix(options);
}

} // namespace fmha_fwd_dispatch
