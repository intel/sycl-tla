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

cutlass_benchmark_add_suite(cutlass_benchmarks_conv1d)

# ---- Conv1d atom benchmark: the CuTe atom on its own ----
#
# conv1d_atom_kernel.hpp (block2D copies plus cute::conv1d_dw), its own options and
# runner, no GDN code.

set(CONFIG_FILE_CRI_CONV1D_ATOM_BF16
    --config_file=${CUTLASS_DIR}/benchmarks/config_files/atoms/conv1d/cri/atom_bf16.in)

add_library(conv1d_atom_lib STATIC conv1d_atom_benchmarks_bf16.cpp)

target_include_directories(conv1d_atom_lib PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(conv1d_atom_lib
  PRIVATE
    CUTLASS
    cutlass_tools_util_includes
    benchmark::benchmark
)

target_compile_definitions(conv1d_atom_lib PRIVATE CUTE_ENABLE_XE_BLOCK_2D_ASSERT=1)

add_onemkl_to_target(TARGET conv1d_atom_lib)
add_sycl_to_target(TARGET conv1d_atom_lib)

cutlass_benchmark_add_executable(
    cutlass_benchmarks_conv1d_atom_xe
    conv1d_atom_main.cpp
    TEST_COMMAND_OPTIONS CONFIG_FILE_CRI_CONV1D_ATOM_BF16
    LIBRARIES conv1d_atom_lib
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    SUITE cutlass_benchmarks_conv1d
)
