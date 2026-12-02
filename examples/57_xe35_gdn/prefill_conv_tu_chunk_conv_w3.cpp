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
    \brief The chunk kernels with the conv inside them (ConvPlacement::kChunkKernels)
           at conv width 3, V rounded to bf16 and kept fp32, for
           57_xe35_gdn_prefill_conv. The driver declares these instantiations
           extern, so they compile here only.
*/

#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"

namespace detail = gdn::detail;
using T = cutlass::bfloat16_t;
using StateT = float;

constexpr int kWidth = 3;
using QkPrologue = detail::ConvQkPrologue<T, kWidth>;

#define GDN_EXAMPLE_CONV_KERNEL_LAUNCHER(VSource)                                              \
  template void detail::kernel_launcher<T, StateT, QkPrologue, VSource>(                     \
      sycl::queue&, T*, const T*, const T*, const T*, T*, T*, detail::GateSource<T>, float*, \
      StateT*, const StateT*, int, detail::SeqStarts, int*, float*, float*, const int*,      \
      const bool*, int, int, int, int, int, int, bool, float, float, int, float*, bool, bool, \
      int, QkPrologue, VSource);

using RoundedV = detail::ConvVSource<T, kWidth, true>;
using FloatV = detail::ConvVSource<T, kWidth, false>;
GDN_EXAMPLE_CONV_KERNEL_LAUNCHER(RoundedV)
GDN_EXAMPLE_CONV_KERNEL_LAUNCHER(FloatV)
