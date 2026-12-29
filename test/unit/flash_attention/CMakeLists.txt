# Copyright (c) 2024 - 2025 Codeplay Software Ltd. All rights reserved.
# Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

add_custom_target(cutlass_test_unit_flash_attention)
add_custom_target(test_unit_flash_attention)

add_subdirectory(decode_dynamic_split)
add_subdirectory(api_dispatch)

add_dependencies(
  cutlass_test_unit_flash_attention
  cutlass_test_unit_flash_attention_decode_dynamic_split_xe
  cutlass_test_unit_flash_attention_api_dispatch_xe
)
add_dependencies(
  test_unit_flash_attention
  test_unit_flash_attention_decode_dynamic_split_xe
  test_unit_flash_attention_api_dispatch_xe
)

# The decode varlen entry point and its data formats are Xe3p (CRI) only.
if(SYCL_TARGET_INTEL_GPU_CRI)
  add_subdirectory(decode_varlen)
  add_dependencies(
    cutlass_test_unit_flash_attention
    cutlass_test_unit_flash_attention_decode_varlen_xe
    cutlass_test_unit_flash_attention_decode_varlen_d256_xe
    cutlass_test_unit_flash_attention_decode_varlen_mixed_xe
  )
  add_dependencies(
    test_unit_flash_attention
    test_unit_flash_attention_decode_varlen_xe
    test_unit_flash_attention_decode_varlen_d256_xe
    test_unit_flash_attention_decode_varlen_mixed_xe
  )

  # Full-FP8 prefill fast_exp check (fp8 e4m3 and e5m2).
  add_subdirectory(fast_exp)
  add_dependencies(
    cutlass_test_unit_flash_attention
    cutlass_test_unit_flash_attention_fast_exp_xe
  )
  add_dependencies(
    test_unit_flash_attention
    test_unit_flash_attention_fast_exp_xe
  )

  # Single-kernel Prefill + Decode (PD-mixed) attention unit tests.
  add_subdirectory(pd_mixed)
  add_dependencies(
    cutlass_test_unit_flash_attention
    cutlass_test_unit_flash_attention_pd_mixed_xe
  )
  add_dependencies(
    test_unit_flash_attention
    test_unit_flash_attention_pd_mixed_xe
  )
endif()
