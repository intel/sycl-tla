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

# Host-only tests of the built-in tile solvers and the tile selector hook (applications/gemm/runner/
# gemm_tile_selector.hpp): no device launch, so WITHOUT_CUDA, like moe_grouped_gemm.
set(CUTLASS_APPLICATIONS_DIR ${CUTLASS_DIR}/applications)

cutlass_test_unit_add_executable(
  cutlass_test_unit_gemm_tile_selector
  WITHOUT_CUDA
  test_gemm_tile_nn.cpp
  test_tile_solver.cpp
  EXTRA_INCLUDE_DIRS
  ${CUTLASS_APPLICATIONS_DIR}
)

# The non-CRI gate (gemm_solver.hpp kTileSolverTarget) is fixed per build, so its test is its own
# executable: the source sets SYCL_INTEL_TARGET to a BMG build's value before the headers.
cutlass_test_unit_add_executable(
  cutlass_test_unit_gemm_tile_selector_non_cri
  WITHOUT_CUDA
  test_tile_solver_non_cri.cpp
  EXTRA_INCLUDE_DIRS
  ${CUTLASS_APPLICATIONS_DIR}
)

# test/unit/CMakeLists.txt's SUBDIRS loop only connects the subdir-named targets
# (cutlass_test_unit_gemm_tile_selector / test_unit_gemm_tile_selector) to the cutlass_test_unit /
# test_unit aggregates, so the second executable needs an explicit dependency on both to be built
# and run by `cmake --build . --target test_unit` (intel_test.yml).
add_dependencies(cutlass_test_unit_gemm_tile_selector cutlass_test_unit_gemm_tile_selector_non_cri)
add_dependencies(test_unit_gemm_tile_selector test_unit_gemm_tile_selector_non_cri)
