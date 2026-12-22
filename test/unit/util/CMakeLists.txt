# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

cutlass_test_unit_add_executable(
  cutlass_test_unit_util
  test_compiler_options.cpp
  test_initialize_block.cpp
  test_seeded_rand.cpp
  test_device_memory_copy.cpp
)
