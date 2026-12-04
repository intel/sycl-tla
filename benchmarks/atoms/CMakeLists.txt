# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Atom-level benchmarks. Added from benchmarks/applications/CMakeLists.txt, which
# defines cutlass_benchmark_add_suite / cutlass_benchmark_add_executable.

set(SUBDIRS)

# conv1d benchmarks the standalone CuTe conv1d atom (cutlass_benchmarks_conv1d_atom_xe),
# a block2D + cute::conv1d_dw kernel. CRI only: cute::choose_xe_conv1d_impl selects the Xe
# MAD path only under SYCL_INTEL_TARGET == 35.
if(SYCL_INTEL_TARGET AND SYCL_TARGET_INTEL_GPU_CRI)
  list(APPEND SUBDIRS conv1d)
endif()

foreach(SUBDIR ${SUBDIRS})
  add_subdirectory(${SUBDIR})
endforeach()
