# Copyright (c) 2025 - 2026 INTEL CORPORATION. All rights reserved.
# Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

if(CUTLASS_ENABLE_SYCL)
  # One executable per source so ctest can run them in parallel; NAME and test_<NAME> remain as aggregate targets.
  function(cutlass_test_unit_add_executable_per_source NAME)
    string(REGEX REPLACE "^cutlass_" "" TEST_NAME ${NAME})
    set(EXE_TARGETS)
    set(TEST_TARGETS)
    foreach(SOURCE IN LISTS ARGN)
      get_filename_component(STEM ${SOURCE} NAME_WE)
      string(REGEX REPLACE "^xe_gemm_" "" STEM ${STEM})
      cutlass_test_unit_add_executable(${NAME}_${STEM} ${SOURCE})
      list(APPEND EXE_TARGETS ${NAME}_${STEM})
      list(APPEND TEST_TARGETS ${TEST_NAME}_${STEM})
    endforeach()
    add_custom_target(${NAME} DEPENDS ${EXE_TARGETS})
    add_custom_target(${TEST_NAME} DEPENDS ${TEST_TARGETS})
  endfunction()

  cutlass_test_unit_add_executable_per_source(
    cutlass_test_unit_gemm_device_tensorop_xe
    xe_gemm_bf16_bf16_bf16_tensor_op_bf16.cpp
    xe_gemm_fp16_fp16_fp16_tensor_op_fp16.cpp
    xe_gemm_bf16_bf16_bf16_tensor_op_fp32.cpp
    xe_gemm_bf16_bf16_fp32_tensor_op_bf16.cpp
    xe_gemm_bf16_bf16_fp32_tensor_op_fp32.cpp
    xe_gemm_fp16_fp16_fp16_tensor_op_fp32.cpp
    xe_gemm_fp16_fp16_fp32_tensor_op_fp32.cpp
    xe_gemm_s8_s8_s32_tensor_op_s32.cpp
    xe_gemm_tf32_tf32_fp32_tensor_op_fp32.cpp
    xe_gemm_f8_f8_fp32_tensor_op_fp32.cpp
    xe_gemm_fp16_s8_fp32_tensor_op_fp32.cpp
    xe_gemm_universal_bf16n_bf16t_f32n_tensor_op_f32.cpp
    xe_gemm_universal_fp8_fp8_fp32_tensor_op_f32.cpp
    xe_gemm_universal_fp8_fp8_fp32_tensor_op_f32_llama.cpp
    xe_gemm_universal_fp8_fp8_fp32_tensor_op_f32_mistral.cpp
  )

  cutlass_test_unit_add_executable_per_source(
    cutlass_test_unit_gemm_device_tensorop_cooperative_xe
    xe_gemm_bf16_bf16_fp32_tensor_op_fp32_cooperative.cpp
    xe_gemm_fp16_fp16_fp32_tensor_op_fp32_cooperative.cpp
    # xe_gemm_fp16_fp16_f32_ptr_array_cooperative.cpp
    # TODO (Codeplay): fix gemm cooperative tests for s8 and tf32
    # xe_gemm_s8_s8_s32_tensor_op_s32_cooperative.cpp
    # xe_gemm_tf32_tf32_fp32_tensor_op_fp32_cooperative.cpp
  )

  cutlass_test_unit_add_executable(
    cutlass_test_unit_gemm_device_tensorop_epilogue_fusion_xe
    xe_gemm_bf16_bf16_fp32_tensor_op_fp32_evt.cpp
    xe_gemm_bf16_bf16_fp32_tensor_op_fp32_evt_reduction.cpp
  )

  cutlass_test_unit_add_executable(
    cutlass_test_unit_gemm_device_mixed_input_tensorop_xe
    xe_gemm_universal_s8t_bf16n_f32t_mixed_input_tensor_op_f32.cpp
    xe_gemm_universal_f16t_s4t_f32t_mixed_input_tensor_op_f32.cpp
    xe_gemm_universal_f16t_s4n_f32t_mixed_input_tensor_op_f32.cpp
  )

  # Group Gemm test
  cutlass_test_unit_add_executable(
    cutlass_test_unit_gemm_device_tensorop_group_gemm_xe
    xe_gemm_bf16_bf16_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_bf16_bf16_bf16_tensor_op_fp32_group_gemm.cpp
    xe_gemm_fp16_fp16_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_fp16_fp16_fp16_tensor_op_fp32_group_gemm.cpp
  )

  cutlass_test_unit_add_executable(
    cutlass_test_unit_gemm_device_mixed_dtype_tensorop_group_gemm_xe
    xe_gemm_bf16_s8_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_fp16_s8_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_bf16_u4_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_fp16_u4_fp32_tensor_op_fp32_group_gemm.cpp
    xe_gemm_fp16_fp8_fp32_tensor_op_fp32_group_gemm.cpp
  )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_lincomb_per_rowbias_eltact_configs_xe
      xe_gemm_universal_lincomb_per_rowbias_eltact_configs.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_lincomb_per_rowbias_eltact_basic_xe
      xe_gemm_universal_lincomb_per_rowbias_eltact_basic.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_llm_xe
      xe_gemm_universal_mainloop_group_llm.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_nonparam_1_xe
      xe_gemm_universal_mainloop_group_nonparam_1.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_nonparam_2_xe
      xe_gemm_universal_mainloop_group_nonparam_2.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_fp8_xe
      xe_gemm_universal_mainloop_group_fp8.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_precision_large_xe
      xe_gemm_universal_mainloop_group_precision_large.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_precision_tensor_parallel_xe
      xe_gemm_universal_mainloop_group_precision_tensor_parallel.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_precision_model_parallel_xe
      xe_gemm_universal_mainloop_group_precision_model_parallel.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_mainloop_group_precision_batch_variants_xe
      xe_gemm_universal_mainloop_group_precision_batch_variants.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_fp_scaling_xe
      xe_gemm_universal_fp_scaling.cpp
    )

    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_fp8_mixed_xe
      xe_gemm_universal_fp8_mixed.cpp
    )

    # The 00_gemm benchmark's verification itself (benchmark_verify.hpp), against a bf16
    # accumulator: the reference must not sum in that narrow type.
    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_benchmark_verify_xe
      xe_gemm_benchmark_verify.cpp
      EXTRA_INCLUDE_DIRS
      ${CUTLASS_DIR}/benchmarks/applications/00_gemm
    )

    # CRI-only: packed 4-bit (e2m1, MX fp4) GEMMs at L > 1. Runs through the Xe GEMM launch
    # API, so it links the prebuilt cutlass_gemm kernels (applications/gemm) rather than
    # compiling its own.
    if(SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)
      cutlass_test_unit_add_executable(
        cutlass_test_unit_gemm_device_subbyte_batched_xe
        xe_gemm_subbyte_batched.cpp
      )
      target_link_libraries(cutlass_test_unit_gemm_device_subbyte_batched_xe PRIVATE cutlass_gemm)

      # CRI-only: MX tiles whose subgroup M is below the 8-row block-scaled atom (one compiled
      # in the test, the shipped ScalarScaleA ones), against a host reference.
      cutlass_test_unit_add_executable(
        cutlass_test_unit_gemm_device_mx_sg_rows_xe
        xe_gemm_mx_sg_rows.cpp
      )
      target_link_libraries(cutlass_test_unit_gemm_device_mx_sg_rows_xe PRIVATE cutlass_gemm)
    endif()

    # The 00_gemm configurations (applications/gemm/runner) with a 4x16 subgroup tile and a
    # 16-bit D, through the epilogue's non-identity (alpha / beta) path.
    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_lincomb_sg4x16_xe
      xe_gemm_lincomb_sg4x16.cpp
      EXTRA_INCLUDE_DIRS
      ${CUTLASS_DIR}/applications
    )

    # The 00_gemm runner with an unaligned M, N or K (pitch padded to 16 B, NaN in the padding),
    # compiled here like the test above.
    cutlass_test_unit_add_executable(
      cutlass_test_unit_gemm_device_unaligned_pitch_xe
      xe_gemm_unaligned_pitch.cpp
      EXTRA_INCLUDE_DIRS
      ${CUTLASS_DIR}/applications
    )

    add_custom_target(
      cutlass_test_unit_gemm_device
      DEPENDS
      cutlass_test_unit_gemm_device_tensorop_xe
      cutlass_test_unit_gemm_device_tensorop_cooperative_xe
      cutlass_test_unit_gemm_device_tensorop_epilogue_fusion_xe
      cutlass_test_unit_gemm_device_mixed_input_tensorop_xe
      cutlass_test_unit_gemm_device_tensorop_group_gemm_xe
      cutlass_test_unit_gemm_device_mixed_dtype_tensorop_group_gemm_xe
      cutlass_test_unit_gemm_device_lincomb_per_rowbias_eltact_configs_xe
      cutlass_test_unit_gemm_device_lincomb_per_rowbias_eltact_basic_xe
      cutlass_test_unit_gemm_device_mainloop_group_llm_xe
      cutlass_test_unit_gemm_device_mainloop_group_nonparam_1_xe
      cutlass_test_unit_gemm_device_mainloop_group_nonparam_2_xe
      cutlass_test_unit_gemm_device_mainloop_group_fp8_xe
      cutlass_test_unit_gemm_device_mainloop_group_precision_large_xe
      cutlass_test_unit_gemm_device_mainloop_group_precision_tensor_parallel_xe
      cutlass_test_unit_gemm_device_mainloop_group_precision_model_parallel_xe
      cutlass_test_unit_gemm_device_mainloop_group_precision_batch_variants_xe
      cutlass_test_unit_gemm_device_fp_scaling_xe
      cutlass_test_unit_gemm_device_fp8_mixed_xe
      cutlass_test_unit_gemm_device_benchmark_verify_xe
      cutlass_test_unit_gemm_device_lincomb_sg4x16_xe
      cutlass_test_unit_gemm_device_unaligned_pitch_xe
    )

    # Conditional on CRI (the executable above only exists there); add_dependencies rather
    # than DEPENDS above so this target's existence can stay guarded by the same if().
    if(SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)
      add_dependencies(cutlass_test_unit_gemm_device cutlass_test_unit_gemm_device_subbyte_batched_xe)
      add_dependencies(cutlass_test_unit_gemm_device cutlass_test_unit_gemm_device_mx_sg_rows_xe)
    endif()

    cutlass_set_test_cost(ctest_unit_gemm_device_tensorop_xe_universal_fp8_fp8_fp32_tensor_op_f32_mistral 100)
    cutlass_set_test_cost(ctest_unit_gemm_device_tensorop_xe_universal_fp8_fp8_fp32_tensor_op_f32_llama 80)
    cutlass_set_test_cost(ctest_unit_gemm_device_tensorop_cooperative_xe_bf16_bf16_fp32_tensor_op_fp32_cooperative 60)
    cutlass_set_test_cost(ctest_unit_gemm_device_tensorop_cooperative_xe_fp16_fp16_fp32_tensor_op_fp32_cooperative 60)
    cutlass_set_test_cost(ctest_unit_gemm_device_mixed_dtype_tensorop_group_gemm_xe 84)
    cutlass_set_test_cost(ctest_unit_gemm_device_tensorop_group_gemm_xe 67)

  add_custom_target(
    test_unit_gemm_device
    DEPENDS
    test_unit_gemm_device_tensorop_xe
    test_unit_gemm_device_tensorop_cooperative_xe
    test_unit_gemm_device_tensorop_epilogue_fusion_xe
    test_unit_gemm_device_mixed_input_tensorop_xe
    test_unit_gemm_device_tensorop_group_gemm_xe
    test_unit_gemm_device_mixed_dtype_tensorop_group_gemm_xe
    test_unit_gemm_device_fp8_mixed_xe
    test_unit_gemm_device_benchmark_verify_xe
    test_unit_gemm_device_lincomb_sg4x16_xe
    test_unit_gemm_device_unaligned_pitch_xe
  )

  # Conditional on CRI (the executables above only exist there); add_dependencies rather than
  # DEPENDS above so this target's existence can stay guarded by the same if().
  if(SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)
    add_dependencies(test_unit_gemm_device test_unit_gemm_device_subbyte_batched_xe)
    add_dependencies(test_unit_gemm_device test_unit_gemm_device_mx_sg_rows_xe)
  endif()
endif()
