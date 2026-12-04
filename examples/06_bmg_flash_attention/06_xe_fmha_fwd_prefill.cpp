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
    \brief Flash Attention V2 Prefill for Intel BMG

    This example constructs and executes a Flash Attention Prefill kernel on Intel BMG. The
    kernel is run through an application API in applications/flash_attention_v2/device/prefill;
    the data initialization, verification and timing are defined in the associated
    06_xe_fmha_fwd_runner.hpp header file.

    Every prefill target 06_xe_fmha_fwd_prefill_hdim<N>[_varlen]_<format> is built from this
    source. main() selects the variable-length mode from --varlen, then the data format from
    --q_dtype / --kv_dtype with an if/else chain, and run_prefill() the head dimension from
    --head_size_qk with a second one. Each branch runs one data format and head dimension through
    the configuration selection of its application API.

    This file is not compiled directly. tools/decode_build_helper.py generates the sources of
    every target from it: the generated entry keeps only the branch of the target's format, mode
    and head dimension (it always runs that format; varlen targets always run variable-length;
    it defaults to that head dimension and rejects any other), and with
    CUTLASS_FMHA_PREFILL_SPLIT_TUS=ON every kernel launch of the select() of that head dimension
    is compiled in its own translation unit. The 06_xe_fmha_fwd dispatcher selects the target of
    --mode / --q_dtype / --kv_dtype / --head_size_qk / --varlen and exec()s it.

    See https://arxiv.org/pdf/2307.08691 for details of Flash Attention V2 algorithm

    To run this example:
      $ ./examples/06_bmg_flash_attention/06_xe_fmha_fwd --mode=prefill --q_dtype=bf16 --head_size_qk=64 --seq_len_qo=512 --seq_len_kv=512
      $ ./examples/06_bmg_flash_attention/targets/06_xe_fmha_fwd_prefill_hdim64_bf16 --seq_len_qo=512 --seq_len_kv=512

    To build & run this example (from your build dir):

      $ ninja 06_xe_fmha_fwd_prefill_hdim64_bf16
      $ ./examples/06_bmg_flash_attention/targets/06_xe_fmha_fwd_prefill_hdim64_bf16

    Call with `--help` for information about available options
*/

#include "flash_attention_v2/device/prefill/mha_fwd_prefill_base.hpp"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_mxfp.hpp"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_mixed_precision.hpp"
#include "flash_attention_v2/device/prefill/mha_fwd_prefill_varlen.hpp"
#include "06_xe_fmha_fwd_runner.hpp"

namespace fmha = cutlass::mha::device::detail;

// Head dimension used when neither --head_size_qk nor --head_size_vo is given; the generated entry
// of every target sets it to the target's head dimension.
constexpr int kDefaultHeadDim = 128;

// Runs data format `Format` with the configuration selected by `Select<HeadDim>::select<Format>()`.
// `prepare` optionally replaces building the launch (split builds call the separately compiled
// kernels through it); it is called as prepare(std::integral_constant<int, HeadDim>{}, args, operation).
template <class Format, template <int> class Select, bool VarLen, int HeadDim, class... Prepare>
int run_prefill_hdim(Options const& options, Prepare&&... prepare) {
  // Head dimensions whose selection does not list Format (e.g. e2m1 at hdim96) are not instantiated.
  if constexpr (!fmha::dtype::contains<Format, typename Select<HeadDim>::Formats>) {
    std::cerr << "Error: head dimension " << HeadDim << " is not supported for data format "
              << Format::name << "." << std::endl;
    return -1;
  } else {
    auto select = [](auto const& args, auto&& visit) {
      return Select<HeadDim>::template select<Format>(args, visit);
    };
    FmhaFwdExampleRunner<Format, VarLen, /*DecodeVarLen=*/false, /*EnableFastExp=*/true> runner;
    CUTLASS_CHECK(runner.run(options, select, [&](auto const& args, auto& operation) {
      return prepare(std::integral_constant<int, HeadDim>{}, args, operation);
    }...));
    return 0;
  }
}

// Runs data format `Format` with the head dimension --head_size_qk. Every target keeps only the
// branch of its head dimension.
template <class Format, template <int> class Select, bool VarLen = false, class... Prepare>
int run_prefill(Options const& options, Prepare&&... prepare) {
  if (options.head_size_vo != options.head_size_qk) {
    std::cerr << "Error: --head_size_vo must match --head_size_qk." << std::endl;
    return -1;
  }
  int const head_dim = options.head_size_qk;
  if (head_dim == 64) {
    return run_prefill_hdim<Format, Select, VarLen, 64>(options, prepare...);
  } else if (head_dim == 72) {
    return run_prefill_hdim<Format, Select, VarLen, 72>(options, prepare...);
  } else if (head_dim == 96) {
    return run_prefill_hdim<Format, Select, VarLen, 96>(options, prepare...);
  } else if (head_dim == 128) {
    return run_prefill_hdim<Format, Select, VarLen, 128>(options, prepare...);
  } else if (head_dim == 192) {
    return run_prefill_hdim<Format, Select, VarLen, 192>(options, prepare...);
  } else if (head_dim == 256) {
    return run_prefill_hdim<Format, Select, VarLen, 256>(options, prepare...);
  } else if (head_dim == 512) {
    return run_prefill_hdim<Format, Select, VarLen, 512>(options, prepare...);
  }
  std::cerr << "Error: --head_size_qk=" << head_dim << " is not run by this binary; the 06_xe_fmha_fwd "
            << "dispatcher selects the binary of the head dimension." << std::endl;
  return -1;
}

int main(int argc, const char **argv) {
  //
  // Parse options
  //

  Options options;

  options.parse(argc, argv, 512, kDefaultHeadDim);

  if (options.help) {
    options.print_usage(std::cout) << std::endl;
    return 0;
  }

  if (options.error) {
    std::cerr << "Aborting execution." << std::endl;
    return -1;
  }

  std::string const format = fmha::fmha_dtype_name(options.q_dtype, options.kv_dtype, options.mma_dtype);
  if (options.varlen) {
    if (format == fmha::dtype::Bf16::name) {
      return run_prefill<fmha::dtype::Bf16, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::Fp8E5M2::name) {
      return run_prefill<fmha::dtype::Fp8E5M2, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::Fp8E4M3::name) {
      return run_prefill<fmha::dtype::Fp8E4M3, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::Fp4E2M1::name) {
      return run_prefill<fmha::dtype::Fp4E2M1, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::MxFp8E5M2::name) {
      return run_prefill<fmha::dtype::MxFp8E5M2, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::MxFp8E4M3::name) {
      return run_prefill<fmha::dtype::MxFp8E4M3, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::MxFp4E2M1::name) {
      return run_prefill<fmha::dtype::MxFp4E2M1, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::Qfp16KvFp8E4M3MmaFp16::name) {
      return run_prefill<fmha::dtype::Qfp16KvFp8E4M3MmaFp16, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    } else if (format == fmha::dtype::Qfp16KvMxFp8E4M3MmaFp16::name) {
      return run_prefill<fmha::dtype::Qfp16KvMxFp8E4M3MmaFp16, fmha::XeFmhaFwdPrefillVarlen, true>(options);
    }
  } else {
    if (format == fmha::dtype::Bf16::name) {
      return run_prefill<fmha::dtype::Bf16, fmha::XeFmhaFwdPrefillBase>(options);
    } else if (format == fmha::dtype::Fp8E5M2::name) {
      return run_prefill<fmha::dtype::Fp8E5M2, fmha::XeFmhaFwdPrefillBase>(options);
    } else if (format == fmha::dtype::Fp8E4M3::name) {
      return run_prefill<fmha::dtype::Fp8E4M3, fmha::XeFmhaFwdPrefillBase>(options);
    } else if (format == fmha::dtype::Fp4E2M1::name) {
      return run_prefill<fmha::dtype::Fp4E2M1, fmha::XeFmhaFwdPrefillBase>(options);
    } else if (format == fmha::dtype::MxFp8E5M2::name) {
      return run_prefill<fmha::dtype::MxFp8E5M2, fmha::XeFmhaFwdPrefillMxfp>(options);
    } else if (format == fmha::dtype::MxFp8E4M3::name) {
      return run_prefill<fmha::dtype::MxFp8E4M3, fmha::XeFmhaFwdPrefillMxfp>(options);
    } else if (format == fmha::dtype::MxFp4E2M1::name) {
      return run_prefill<fmha::dtype::MxFp4E2M1, fmha::XeFmhaFwdPrefillMxfp>(options);
    } else if (format == fmha::dtype::Qfp16KvFp8E4M3MmaFp16::name) {
      return run_prefill<fmha::dtype::Qfp16KvFp8E4M3MmaFp16, fmha::XeFmhaFwdPrefillMixedPrecision>(options);
    } else if (format == fmha::dtype::Qfp16KvMxFp8E4M3MmaFp16::name) {
      return run_prefill<fmha::dtype::Qfp16KvMxFp8E4M3MmaFp16, fmha::XeFmhaFwdPrefillMixedPrecision>(options);
    } else if (format == fmha::dtype::Qbf16KvFp8E4M3MmaBf16::name) {
      return run_prefill<fmha::dtype::Qbf16KvFp8E4M3MmaBf16, fmha::XeFmhaFwdPrefillMixedPrecision>(options);
    } else if (format == fmha::dtype::Qbf16KvFp8E4M3MmaFp8::name) {
      return run_prefill<fmha::dtype::Qbf16KvFp8E4M3MmaFp8, fmha::XeFmhaFwdPrefillMixedPrecision>(options);
    }
  }

  std::cerr << "Error: unsupported data format: " << format << (options.varlen ? " (varlen)" : "") << std::endl;
  return -1;
}
