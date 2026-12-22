# Copyright (C) 2026 Intel Corporation, All rights reserved.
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

# ---------------------------------------------------------------------------
# cutlass_gemm — the Xe GEMM launch API (see runner/gemm_api.hpp / runner/gemm_launch.hpp).
#
# EXCLUDE_FROM_ALL on purpose: the API instantiates 191 kernels, so it is a slow
# AOT device compile that `ninja all` should not pull in. Build it with
#   ninja cutlass_gemm
# or link it from a target that needs it, which brings it in on demand.
#
# One source, in effect: kernel/xe_gemm.cpp holds every type's device code. The registry and
# solver dispatch (runner/gemm_registry.hpp, runner/gemm_launch.hpp) instantiate no kernels and
# are header-only -- no .cpp backs them -- so this library exists only to hold the AOT kernel
# objects below.
#
# kernel/xe_gemm.cpp is compiled once per gemm type, each compile defining that
# type's GEMM_LAUNCHERS_<TYPE> so only that type's entry is instantiated.
# Instantiating all 260 kernels in one translation unit needs ~38 GB in the
# compiler frontend, more than a typical dev box has; splitting it per type also
# keeps the compiles parallel and independent, so a tile-list change for one type
# does not recompile the others. Set CUTLASS_GEMM_SINGLE_OBJECT=ON to compile
# the file once with all 38 entries instead, on a machine with the memory.
#
# The type list below is not configurable: runner/gemm_registry.hpp calls every type's
# registrar unconditionally, so dropping one of these objects is a link error
# rather than a smaller build. Trim runner/gemm_tile_list.hpp to build fewer kernels.
# ---------------------------------------------------------------------------

set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)

option(CUTLASS_GEMM_SINGLE_OBJECT
    "Instantiate every Xe GEMM launch API kernel in one compile (needs ~38 GB)" OFF)

# One tag per gemm type, matching GEMM_TAG_LIST in runner/gemm_tile_list.hpp.
set(_GEMM_TYPES
    bf16
    bf16_fp32
    bf16_streamk
    bf16_relu
    bf16_silu
    bf16_gelu
    bf16_bias
    bf16_bias_relu
    bf16_bias_silu
    bf16_bias_gelu
    fp16
    fp16_fp32
    fp32
    tf32
    tf32_fp32
    e4m3
    e4m3_fp32
    e4m3_bf16
    e5m2
    e5m2_fp32
    e5m2_bf16
    e2m1_fp32
    e2m1_bf16
    w8a8_e4m3
    w8a8_e5m2
    mx_e4m3
    mx_e4m3_fp32
    mx_e4m3_bf16
    mx_e4m3_ssa
    mx_e5m2
    mx_e5m2_fp32
    mx_e5m2_bf16
    mx_e5m2_ssa
    mx_e5m2_ssa_fp32
    mx_e2m1
    mx_e2m1_fp32
    mx_e2m1_bf16
    mx_e2m1_ssa
)

# One object library compiling kernel/xe_gemm.cpp for the gemm types in ARGN.
# Named _gemm_kernel_obj_* rather than _gemm_obj_* to avoid colliding with the
# unrelated _gemm_obj_<stem> per-file benchmark object libraries that
# benchmarks/applications/00_gemm/CMakeLists.txt defines for the same type stems
# (bf16, fp16, fp32, ...) — CMake target names are global regardless of directory scope.
function(_gemm_add_kernel_object _name)
  add_library(${_name} OBJECT EXCLUDE_FROM_ALL kernel/xe_gemm.cpp)
  target_link_libraries(${_name} PRIVATE CUTLASS cutlass_tools_util_includes)
  # Sources include their own headers as "gemm/...", so applications/ is the
  # include root — the same spelling an external consumer of the API uses.
  target_include_directories(${_name} PRIVATE ${CUTLASS_APPLICATIONS_DIR})
  foreach(_type IN LISTS ARGN)
    string(TOUPPER ${_type} _type_upper)
    target_compile_definitions(${_name} PRIVATE GEMM_LAUNCHERS_${_type_upper})
  endforeach()
  if(TARGET onemkl_project)
    add_dependencies(${_name} onemkl_project)
  endif()
  add_sycl_to_target(TARGET ${_name})
endfunction()

set(_GEMM_KERNEL_OBJ_LIBS)
if(CUTLASS_GEMM_SINGLE_OBJECT)
  _gemm_add_kernel_object(_gemm_kernel_obj_all ${_GEMM_TYPES})
  list(APPEND _GEMM_KERNEL_OBJ_LIBS _gemm_kernel_obj_all)
else()
  # Types whose one object exceeds the LOCAL_HEAVY_GB_PER_JOB compile budget are split by tile
  # (GEMM_TILE_SHARDS in kernel/xe_gemm.cpp).
  set(_GEMM_TILE_SHARDS_mx_e2m1 4)
  set(_GEMM_TILE_SHARDS_e4m3 3)
  set(_GEMM_TILE_SHARDS_mx_e4m3 3)
  set(_GEMM_TILE_SHARDS_bf16 3)
  set(_GEMM_TILE_SHARDS_e5m2 2)
  set(_GEMM_TILE_SHARDS_fp32 2)
  set(_GEMM_TILE_SHARDS_mx_e5m2 2)
  set(_GEMM_TILE_SHARDS_fp16 2)
  set(_GEMM_TILE_SHARDS_tf32 2)
  foreach(_type IN LISTS _GEMM_TYPES)
    if(DEFINED _GEMM_TILE_SHARDS_${_type})
      set(_shards ${_GEMM_TILE_SHARDS_${_type}})
      math(EXPR _last "${_shards} - 1")
      foreach(_shard RANGE ${_last})
        set(_name _gemm_kernel_obj_${_type}_shard${_shard})
        _gemm_add_kernel_object(${_name} ${_type})
        target_compile_definitions(${_name} PRIVATE
          GEMM_TILE_SHARDS=${_shards} GEMM_TILE_SHARD=${_shard})
        list(APPEND _GEMM_KERNEL_OBJ_LIBS ${_name})
      endforeach()
    else()
      _gemm_add_kernel_object(_gemm_kernel_obj_${_type} ${_type})
      list(APPEND _GEMM_KERNEL_OBJ_LIBS _gemm_kernel_obj_${_type})
    endif()
  endforeach()
endif()

add_library(cutlass_gemm STATIC EXCLUDE_FROM_ALL)
target_link_libraries(cutlass_gemm
    PUBLIC CUTLASS cutlass_tools_util_includes)
target_include_directories(cutlass_gemm
    PUBLIC ${CUTLASS_APPLICATIONS_DIR})
if(TARGET onemkl_project)
  add_dependencies(cutlass_gemm onemkl_project)
endif()
add_sycl_to_target(TARGET cutlass_gemm)

foreach(_lib IN LISTS _GEMM_KERNEL_OBJ_LIBS)
  target_sources(cutlass_gemm PRIVATE $<TARGET_OBJECTS:${_lib}>)
  add_dependencies(cutlass_gemm ${_lib})
endforeach()

# Host-only checks of the tile solver (runner/gemm_tile_solver.hpp): its picks, its relative
# costs and its host time per call. No device code, so it builds in seconds.
add_executable(cutlass_gemm_tile_solver_tool EXCLUDE_FROM_ALL tools/gemm_tile_solver_tool.cpp)

# The tile solver's self-test (select_tile == brute-force pick, fallbacks): build and run with
# `cmake --build . --target cutlass_gemm_tile_solver_check`. The device facts below are arbitrary
# valid ones: the test checks the selection logic, not the model.
add_custom_target(cutlass_gemm_tile_solver_check
                  COMMAND cutlass_gemm_tile_solver_tool --xe-cores 32 --eus-per-xe-core 8 check
                  COMMAND cutlass_gemm_tile_solver_tool --xe-cores 32 --eus-per-xe-core 8 --device-class a check
                  DEPENDS cutlass_gemm_tile_solver_tool COMMENT "tile solver self-test")
