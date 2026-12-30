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
    \brief Data formats of the Xe FMHA forward entry points, the runtime selection of the kernel
    from FmhaFwdArguments (the data format by name, the Q/O and K/V layout from the strides) and
    the prepared-launch interface FmhaFwdOperation.
*/
#pragma once

#include <iostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/float8.h"
#include "cutlass/float_subbyte.h"

#include "mha_fwd_arguments.hpp"
#include "utils/mha_port.hpp"

namespace MHA_NAMESPACE::device::detail {

// Number of elements sharing one block scale factor.
inline constexpr int kFmhaBlockScaleGroupSize = 32;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Data formats
/////////////////////////////////////////////////////////////////////////////////////////////////

namespace dtype {

enum class Kind {
  Bf16,
  Fp16,
  Fp8,
  Fp4,
  MxFp8,
  MxFp4,
  Qfp16KvFp8MmaFp16,
  Qbf16KvFp8MmaBf16,
  Qbf16KvFp8MmaFp8
};

template <Kind K, class Q, class KV, class V, class Scale, bool Block, class Mma = Q>
struct Format {
  static constexpr Kind kind = K;
  using ElementQ = Q;
  using ElementK = KV;
  using ElementV = V;
  using ElementScale = Scale;
  using ElementMma = Mma;
  static constexpr bool BlockScale = Block;
  static constexpr bool KvPreconverted = false;
  static constexpr bool KvScaleFolded = false;
  static constexpr bool kv_storage_16bit =
      cute::sizeof_bits_v<KV> == 16 && cute::sizeof_bits_v<V> == 16;
};

// `name` is the data format selected by (dtype_q, dtype_kv, mma_dtype), see fmha_dtype_name().
struct Bf16 : Format<Kind::Bf16, cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, float, false> {
  static constexpr char const* name = "bf16";
};
// Listed for BMG-only builds, head dimension 128 (see XeFmhaFwdPrefillBase<128>).
struct Fp16 : Format<Kind::Fp16, cutlass::half_t, cutlass::half_t, cutlass::half_t, float, false> {
  static constexpr char const* name = "fp16";
};
struct Fp8E5M2 : Format<Kind::Fp8, cutlass::float_e5m2_t, cutlass::float_e5m2_t, cutlass::float_e5m2_t, float, false> {
  static constexpr char const* name = "fp8_e5m2";
};
struct Fp8E4M3 : Format<Kind::Fp8, cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, false> {
  static constexpr char const* name = "fp8_e4m3";
};
struct Fp4E2M1 : Format<Kind::Fp4, cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::bfloat16_t, float, false> {
  static constexpr char const* name = "fp4_e2m1";
};
struct MxFp8E5M2 : Format<Kind::MxFp8,
    cutlass::mx_float8_t<cutlass::float_e5m2_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e5m2_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e5m2_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e5m2_t>::ScaleFactorType, true> {
  static constexpr char const* name = "mxfp8_e5m2";
};
struct MxFp8E4M3 : Format<Kind::MxFp8,
    cutlass::mx_float8_t<cutlass::float_e4m3_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e4m3_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e4m3_t>::DataType,
    cutlass::mx_float8_t<cutlass::float_e4m3_t>::ScaleFactorType, true> {
  static constexpr char const* name = "mxfp8_e4m3";
};
struct MxFp4E2M1 : Format<Kind::MxFp4,
    cutlass::mx_float4_t<cutlass::float_e2m1_t>::DataType,
    cutlass::mx_float4_t<cutlass::float_e2m1_t>::DataType,
    cutlass::bfloat16_t,
    cutlass::mx_float4_t<cutlass::float_e2m1_t>::ScaleFactorType, true> {
  static constexpr char const* name = "mxfp4_e2m1";
};
// FP16 Q with FP8 E4M3 K/V on the FP16 MMA, one scalar scale per tensor.
struct Qfp16KvFp8E4M3MmaFp16 : Format<Kind::Qfp16KvFp8MmaFp16, cutlass::half_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, false> {
  static constexpr char const* name = "qfp16_kvfp8_e4m3_mmafp16";
};
// FP16 Q with MX FP8 E4M3 K/V (E8M0 block scales) on the FP16 MMA.
struct Qfp16KvMxFp8E4M3MmaFp16 : Format<Kind::Qfp16KvFp8MmaFp16, cutlass::half_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::float_ue8m0_t, true> {
  static constexpr char const* name = "qfp16_kvmxfp8_e4m3_mmafp16";
};
// Internal storage formats produced by the KV dequantization pre-pass:
// - FP8 K/V converts to 16-bit and retains per-tensor descale_k / descale_v semantics.
// - MXFP8 K/V folds E8M0 block scales into FP16 during the pre-pass, so attention runs plain
//   FP16 DPAS without block scales or per-tensor descales.
struct Qfp16KvFp8E4M3Preconverted : Format<Kind::Qfp16KvFp8MmaFp16,
    cutlass::half_t, cutlass::half_t, cutlass::half_t, float, false> {
  static constexpr bool KvPreconverted = true;
};
struct Qfp16KvMxFp8E4M3Preconverted : Format<Kind::Qfp16KvFp8MmaFp16,
    cutlass::half_t, cutlass::half_t, cutlass::half_t, float, false> {
  static constexpr bool KvPreconverted = true;
  static constexpr bool KvScaleFolded = true;
};
struct Qbf16KvFp8E4M3Preconverted : Format<Kind::Qbf16KvFp8MmaBf16,
    cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t, float, false, cutlass::bfloat16_t> {
  static constexpr bool KvPreconverted = true;
};
// BF16 Q with FP8 E4M3 K/V on the BF16 MMA, one scalar scale per tensor.
struct Qbf16KvFp8E4M3MmaBf16 : Format<Kind::Qbf16KvFp8MmaBf16, cutlass::bfloat16_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, false, cutlass::bfloat16_t> {
  static constexpr char const* name = "qbf16_kvfp8_e4m3_mmabf16";
};
struct Qbf16KvFp8E5M2MmaBf16 : Format<Kind::Qbf16KvFp8MmaBf16, cutlass::bfloat16_t, cutlass::float_e5m2_t, cutlass::float_e5m2_t, float, false, cutlass::bfloat16_t> {
  static constexpr char const* name = "qbf16_kvfp8_e5m2_mmabf16";
};
// BF16 Q with FP8 E4M3 K/V on the FP8 MMA, one scalar scale per tensor: Q is quantized to FP8 in
// the kernel (Q / scale_q).
struct Qbf16KvFp8E4M3MmaFp8 : Format<Kind::Qbf16KvFp8MmaFp8, cutlass::bfloat16_t, cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, false, cutlass::float_e4m3_t> {
  static constexpr char const* name = "qbf16_kvfp8_e4m3_mmafp8";
};

template <class... Formats>
struct List {
  template <class... Additional>
  using Append = List<Formats..., Additional...>;
};

template <class F> inline constexpr bool is_bf16 = F::kind == Kind::Bf16;
template <class F> inline constexpr bool is_fp16 = F::kind == Kind::Fp16;
template <class F> inline constexpr bool is_fp8 = F::kind == Kind::Fp8;
template <class F> inline constexpr bool is_mxfp8 = F::kind == Kind::MxFp8;
template <class F> inline constexpr bool is_mx = F::kind == Kind::MxFp8 || F::kind == Kind::MxFp4;
template <class F> inline constexpr bool is_qfp16_kvfp8_mmafp16 = F::kind == Kind::Qfp16KvFp8MmaFp16;
template <class F> inline constexpr bool is_qbf16_kvfp8_mmabf16 = F::kind == Kind::Qbf16KvFp8MmaBf16;
template <class F> inline constexpr bool is_qbf16_kvfp8_mmafp8 = F::kind == Kind::Qbf16KvFp8MmaFp8;
template <class F> inline constexpr bool supports_kv_dequant =
    (is_qfp16_kvfp8_mmafp16<F> || is_qbf16_kvfp8_mmabf16<F>) && !F::KvPreconverted;

template <class D>
using PreconvertedFormat = cute::conditional_t<
    is_qbf16_kvfp8_mmabf16<D>,
    Qbf16KvFp8E4M3Preconverted,
    cute::conditional_t<D::BlockScale, Qfp16KvMxFp8E4M3Preconverted, Qfp16KvFp8E4M3Preconverted>>;

// FP4 (e2m1) DPAS atom has K=64, so the "NoE2M1" lists serve hdim96.
using Bf16Dtypes = List<Bf16>;   // hdim72
using MxDtypes = List<MxFp8E5M2, MxFp8E4M3, MxFp4E2M1>;
using MxDtypesNoE2M1 = List<MxFp8E5M2, MxFp8E4M3>;
using MixedPrecisionDtypes = List<Qfp16KvFp8E4M3MmaFp16, Qfp16KvMxFp8E4M3MmaFp16,
                                  Qbf16KvFp8E4M3MmaBf16, Qbf16KvFp8E4M3MmaFp8>;
using Qfp16KvFp8MmaFp16Dtypes = List<Qfp16KvFp8E4M3MmaFp16, Qfp16KvMxFp8E4M3MmaFp16>;
using Qbf16KvFp8MmaBf16Dtypes = List<Qbf16KvFp8E4M3MmaBf16>;
using Qbf16KvFp8MmaFp8Dtypes = List<Qbf16KvFp8E4M3MmaFp8>;
#if INTEL_TARGET_XE35
using BaseDtypes = List<Bf16, Fp8E5M2, Fp8E4M3, Fp4E2M1>;
using BaseDtypesNoE2M1 = List<Bf16, Fp8E5M2, Fp8E4M3>;
using VarlenDtypes = List<Bf16, Fp8E5M2, Fp8E4M3, Fp4E2M1,
                          MxFp8E5M2, MxFp8E4M3, MxFp4E2M1,
                          Qfp16KvFp8E4M3MmaFp16, Qfp16KvMxFp8E4M3MmaFp16>;
using VarlenDtypesNoE2M1 = List<Bf16, Fp8E5M2, Fp8E4M3,
                                MxFp8E5M2, MxFp8E4M3,
                                Qfp16KvFp8E4M3MmaFp16, Qfp16KvMxFp8E4M3MmaFp16>;
#else
using BaseDtypes = List<Bf16, Fp8E5M2, Fp8E4M3>;
using BaseDtypesNoE2M1 = BaseDtypes;
using VarlenDtypes = BaseDtypes;
using VarlenDtypesNoE2M1 = BaseDtypes;
#endif

#if INTEL_TARGET_XE35
using DecodeVarlenD256Dtypes = VarlenDtypes::Append<Qbf16KvFp8E4M3MmaBf16, Qbf16KvFp8E5M2MmaBf16>;
#else
using DecodeVarlenD256Dtypes = VarlenDtypes;
#endif

} // namespace dtype

/////////////////////////////////////////////////////////////////////////////////////////////////
// Runtime data format selection
/////////////////////////////////////////////////////////////////////////////////////////////////

// Data format name of a (dtype_q, dtype_kv, mma_dtype) tuple;
inline std::string fmha_dtype_name(std::string const& dtype_q, std::string const& dtype_kv,
                                   std::string const& mma_dtype = {}) {
  if (dtype_kv.empty()) {
    return dtype_q;
  }
  if (dtype_kv == "fp8_e5m2") {
    return "q" + dtype_q + "_kvfp8_e5m2_mma" + (mma_dtype.empty() ? "fp8" : mma_dtype);
  }
  if (dtype_kv == "fp8_e4m3") {
    if (dtype_q == "bf16") {
      if (mma_dtype.empty() || mma_dtype == "bf16") {
        return "qbf16_kvfp8_e4m3_mmabf16";
      }
      if (mma_dtype == "fp8" || mma_dtype == "fp8_e4m3") {
        return "qbf16_kvfp8_e4m3_mmafp8";
      }
      return "qbf16_kvfp8_e4m3_mma" + mma_dtype;
    }
    return "qfp16_kvfp8_e4m3_mmafp16";
  }
  return "qfp16_kvmxfp8_e4m3_mmafp16";
}

// Calls `run(Format{})` for the format selected by (dtype_q, dtype_kv, mma_dtype).
// Without dtype_q the first format of the list is used. A format that is not in the list is
// rejected with -1 and, when `error_message` is set, the reason stored there.
template <class... Formats, class Run>
int fmha_dispatch_dtype(dtype::List<Formats...>, std::string const& dtype_q,
                        std::string const& dtype_kv, std::string const& mma_dtype, Run&& run,
                        std::string* error_message = nullptr) {
  std::string const name = dtype_q.empty() ? std::string()
                                           : fmha_dtype_name(dtype_q, dtype_kv, mma_dtype);
  int result = 0;
  bool found = false;
  auto try_one = [&](auto format) {
    if (!found && (name.empty() || name == decltype(format)::name)) {
      found = true;
      result = run(format);
    }
  };
  (try_one(Formats{}), ...);
  if (!found) {
    std::string reason = "Error: data format " + name + " is not built into this binary. Supported:";
    ((reason += std::string(" ") + Formats::name), ...);
    if (error_message != nullptr) {
      *error_message = reason;
    }
    std::cerr << reason << std::endl;
    return -1;
  }
  return result;
}

template <class... Formats, class Run>
int fmha_dispatch_dtype(dtype::List<Formats...> formats, std::string const& dtype_q,
                        std::string const& dtype_kv, Run&& run,
                        std::string* error_message = nullptr) {
  return fmha_dispatch_dtype(formats, dtype_q, dtype_kv, std::string(), std::forward<Run>(run),
                             error_message);
}

// Size of a dtype::List, its I-th format and the index of a format in it.
template <class L>
struct FormatList;

template <class... Formats>
struct FormatList<dtype::List<Formats...>> {
  static constexpr int size = sizeof...(Formats);

  template <int I>
  using at = std::tuple_element_t<I, std::tuple<Formats...>>;

  template <class F>
  static constexpr int index_of() {
    int index = 0;
    int found = -1;
    ((found = (found < 0 && std::is_same_v<F, Formats>) ? index : found, ++index), ...);
    return found;
  }
};

// An entry point compiles the kernels of all its data formats. To bound the compile memory of
// one translation unit, the build compiles each format in its own translation unit through
// fmha_fwd_run_part<..., Part>() and dispatches between them with fmha_fwd_dispatch_parts().

using FmhaFwdPartEntry = int (*)(FmhaFwdArguments const&);

// Selects the format of `args` among Select::Formats like fmha_fwd_run() and calls the part
// that compiles it; parts[i] runs fmha_fwd_run_part<..., Select, i>().
template <class Select, int NumParts>
int fmha_fwd_dispatch_parts(FmhaFwdArguments const& args,
                            FmhaFwdPartEntry const (&parts)[NumParts],
                            FmhaFwdPartEntry const* fast_parts = nullptr) {
  using Formats = FormatList<typename Select::Formats>;
  static_assert(Formats::size <= NumParts,
                "More data formats than parts: pass one fmha_fwd_run_part() entry per format "
                "of Select::Formats (e.g. raise the part count of this family in the build's "
                "source generator)");
  return fmha_dispatch_dtype(typename Select::Formats{}, args.dtype_q, args.dtype_kv,
                             args.mma_dtype,
                             [&](auto format) {
                               constexpr int kPart = Formats::template index_of<decltype(format)>();
                               if (args.fast_exp && fast_parts != nullptr && fast_parts[kPart] != nullptr) {
                                 return fast_parts[kPart](args);
                               }
                               return parts[kPart](args);
                             },
                             args.error_message);
}

// NHD ([tokens, heads, dim]) when the sequence stride spans all heads; zero (unset) strides
// and every other layout count as HND ([heads, tokens, dim]).
inline bool fmha_is_nhd(FmhaFwdStride const& stride, int num_heads) {
  return stride.seq > 0 && stride.head > 0
      && int64_t(stride.seq) >= int64_t(num_heads) * stride.head;
}

// Decode packs single-token Q/O head-major, so recover its logical layout from K. A one-head,
// one-row Q is also layout-ambiguous regardless of how its unused sequence stride is written.
inline bool fmha_blhd_layout(FmhaFwdArguments const& args) {
  if ((args.num_heads_q == 1 && args.seq_len_qo == 1)
      || (args.stride_q.seq == args.stride_q.head
          && int64_t(args.stride_q.batch) == int64_t(args.num_heads_q) * args.stride_q.head)) {
    return fmha_is_nhd(args.stride_k, args.num_heads_kv);
  }
  return fmha_is_nhd(args.stride_q, args.num_heads_q);
}

// CRI decode: long-cache Q8/Q16 work-groups stream KV fastest one per XeCore (needs >= 32 KB per KV step).
inline bool fmha_decode_one_wg_per_xecore(int batch, int num_heads_kv, int kv_len) {
  return batch * num_heads_kv >= 96 && kv_len > 1024;
}

// A launch prepared once for one FmhaFwdArguments; the selected kernel is hidden behind it.
// The operation owns the device memory its kernels read (paging metadata, workspace) and run()
// does not wait, so keep the operation alive until the enqueued work has completed, e.g. by
// waiting on the queue before destroying it.
class FmhaFwdOperation {
public:
  virtual ~FmhaFwdOperation() = default;

  // Rebinds q, k, v, o, the per-tensor descales the kernel reads and (block-scaled kernels
  // only) block_scale_k / block_scale_v to the buffers of `args`. All other fields must equal
  // those the operation was prepared with.
  virtual void update(FmhaFwdArguments const& args) = 0;

  // Enqueues the kernel (and its reduction, when required) on the prepared args.queue.
  virtual void run() = 0;
};

// Rejects a call: stores `reason` in args.error_message (when set), reports it on stderr and
// returns `status`.
inline cutlass::Status fmha_reject(FmhaFwdArguments const& args, std::string const& reason,
                                   cutlass::Status status = cutlass::Status::kErrorInvalidProblem) {
  if (args.error_message != nullptr) {
    *args.error_message = reason;
  }
  std::cerr << reason << std::endl;
  return status;
}

} // namespace MHA_NAMESPACE::device::detail
