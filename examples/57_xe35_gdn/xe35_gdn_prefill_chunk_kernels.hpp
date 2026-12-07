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
    \brief The chunk kernels without the conv (launch 1 and launch 2, every dk tile
           count, prefetch and state-only pass), declared extern. 57_xe35_gdn_prefill
           runs them on their own; 57_xe35_gdn_prefill_conv runs them after stage 0
           of the separate conv placement. Both link the one instantiation in
           xe35_gdn_prefill_chunk_kernels.cpp, so it compiles once.
*/

#pragma once

#include "gdn/kernels/gdn_attention/xe35_chunk_gated_delta_rule_kernels.hpp"

namespace gdn::detail {
extern template void kernel_launcher<cutlass::bfloat16_t, float, NoConvPrologue, NoConvVSource>(
    sycl::queue&, cutlass::bfloat16_t*, const cutlass::bfloat16_t*, const cutlass::bfloat16_t*,
    const cutlass::bfloat16_t*, cutlass::bfloat16_t*, cutlass::bfloat16_t*,
    GateSource<cutlass::bfloat16_t>, float*, float*, const float*, int, SeqStarts, int*, float*,
    float*, const int*, const bool*, int, int, int, int, int, int, bool, float, float, int, float*,
    bool, bool, int, NoConvPrologue, NoConvVSource);
}  // namespace gdn::detail
