# Copyright (c) 2024 - 2024 Codeplay Software Ltd. All rights reserved.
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

if(NOT DEFINED IGC_VERSION_MAJOR)
  set(IGC_VERSION_MAJOR 2)
endif()
if(NOT DEFINED IGC_VERSION_MINOR)
  set(IGC_VERSION_MINOR 18)
endif()

add_compile_definitions(
    IGC_VERSION_MAJOR=${IGC_VERSION_MAJOR}
    IGC_VERSION_MINOR=${IGC_VERSION_MINOR}
)

if(SYCL_INTEL_TARGET)
# Some IGC releases crash on named barriers; see cmake/DetectXeNamedBarrier.cmake.
set(XE_NAMED_BARRIER_TESTS)
if(CUTLASS_SYCL_NAMED_BARRIER_ENABLED)
  set(XE_NAMED_BARRIER_TESTS xe_named_barrier.cpp)
endif()
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe
  copy_1d.cpp
  copy_subgroup_block.cpp
  copy_block.cpp
  copy_scatter.cpp
  mma.cpp
  tiled_mma.cpp
  xe_copy_2d.cpp
  reorder.cpp
  xe_copy_prefetch_2d.cpp
  # xe_vnni_2d.cpp # Disabled it due to driver unavailablility
  xe_transpose_2d.cpp
  xe_block2d_subbyte.cpp
  quantize_block_wise.cpp
  dequantize.cpp
  conv1d_dw.cpp
  ${XE_NAMED_BARRIER_TESTS}
)
# bfloat16_t <-> float on every encoding. Its own executable so the CRI hardware CI can run it
# without the rest of the CuTe unit tests.
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_bfloat16_conversion
  xe_bfloat16_conversion.cpp
)
# hreduce16_float_add / _max, both input forms; its own executable so the CRI hardware CI can run it.
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_subgroup_hreduce
  xe_subgroup_hreduce.cpp
)
# Named barrier SLM ordering race guard; its own executable so the CRI hardware CI can run it.
if(CUTLASS_SYCL_NAMED_BARRIER_ENABLED)
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_named_barrier_slm_ordering
  xe_named_barrier_slm_ordering.cpp
)
endif()
# The atoms below have one executable each, so each device image holds only its own kernels.
# Their Xe35-only cases (L1.L2.L3 cache policies) are compiled for Xe35 only.
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_slm_block_copy
  xe_slm_block_copy.cpp
)
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_1d_global_block_copy
  xe_1d_global_block_copy.cpp
)
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_1d_global_copy_layout
  xe_1d_global_copy_layout.cpp
)
# Immediate (X, Y) block offsets read no data on PVC.
if(NOT SYCL_TARGET_INTEL_GPU_PVC)
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_load_2d_offset
    xe_load_2d_offset.cpp
  )
endif()
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_predicated_store
  xe_predicated_store.cpp
)
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe_dpas_packed_a
  xe_dpas_packed_a.cpp
)
if(SYCL_TARGET_INTEL_GPU_CRI)
  # Keep the cache-policy variants in a separate device image and preserve the
  # existing Xe copy kernels. Changing the large shared image's kernel shape
  # triggers an IGC SIGSEGV for BMG and PVC with the 2026.2 toolchain.
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_store_cache_policy
    xe_store_cache_policy.cpp
  )
  # The element-wise arithmetic atoms' SIMD32 path is Xe3p only.
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_alu
    alu_xe.cpp
  )
  # XeVnniPack is Xe3 only.
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_vnni_pack
    xe_vnni_pack.cpp
  )
  # Raw block 2D payload messages and the NVFP4 inline-vISA primitives are Xe3 only. The bdpas
  # helper is applications/common/xe_bdpas.hpp.
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_2d_payload
    xe_2d_payload.cpp
    EXTRA_INCLUDE_DIRS
    ${CUTLASS_DIR}/applications
  )
  # The same tests plus the K-tail cases (K not whole atom groups); not part of CI.
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_vnni_pack_k_tail
    xe_vnni_pack.cpp
  )
  target_compile_definitions(cutlass_test_unit_cute_intel_xe_vnni_pack_k_tail
                             PRIVATE CUTE_TEST_XE_VNNI_PACK_K_TAIL)
  cutlass_test_unit_add_executable(
    cutlass_test_unit_cute_intel_xe_copy_at_coordinate
    xe_copy_at_coordinate.cpp
  )
endif()
else()
cutlass_test_unit_add_executable(
  cutlass_test_unit_cute_intel_xe
)
endif()
