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
    \brief Stage 0 of the separate conv placement for 57_xe35_gdn_prefill_conv: the
           token-major and chunk-blocked conv without the fused norm at every width,
           the conv-state commit, the weight transpose and the z reorder. The driver
           declares these instantiations extern, so they compile here only.
*/

#include "gdn/kernels/gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp"

namespace detail = gdn::detail;
using T = cutlass::bfloat16_t;
using ConvProps = decltype(detail::make_conv_kernel_props());

#define GDN_EXAMPLE_STAGE0_WIDTH(W)                                                            \
  template void detail::launch_stage_conv_tiled<T, W, false, false>(sycl::queue&,            \
                                                                    gdn::GDNConvArguments const&); \
  template void detail::launch_stage_conv_tiled<T, W, false, true>(sycl::queue&,             \
                                                                   gdn::GDNConvArguments const&); \
  template void detail::launch_stage_commit_state_direct<T, W, ConvProps>(                   \
      sycl::queue&, ConvProps const&, gdn::GDNConvArguments const&);

GDN_EXAMPLE_STAGE0_WIDTH(2)
GDN_EXAMPLE_STAGE0_WIDTH(3)
GDN_EXAMPLE_STAGE0_WIDTH(4)
GDN_EXAMPLE_STAGE0_WIDTH(5)
GDN_EXAMPLE_STAGE0_WIDTH(6)
GDN_EXAMPLE_STAGE0_WIDTH(7)
GDN_EXAMPLE_STAGE0_WIDTH(8)

template void detail::launch_stage_weight_transpose<T, ConvProps>(sycl::queue&, ConvProps const&,
                                                                  gdn::GDNConvArguments const&);
template void detail::launch_stage_reorder_z<T, ConvProps>(sycl::queue&, ConvProps const&,
                                                           gdn::GDNConvArguments const&);
