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

# Sizes of the ninja job pools, chosen so that a plain `ninja` fits in the memory of the machine.
#
# A ninja pool counts jobs, not memory. Each pool therefore has a budget per job: the highest peak
# measured for its targets (full builds for BMG and CRI, icpx 2026.3, Release), rounded up.
# The sum of <pool size> * <budget per job> over all pools stays below 90% of the memory.
# This covers one build at a time, not other programs.

set(CUTLASS_HUGE_JOB_MIB 16800)     # CRI only
set(CUTLASS_LARGEST_JOB_MIB 32000)  # the largest CRI unit tests, in the huge pool too: at most one is planned for
set(CUTLASS_HEAVY_JOB_MIB 6800)
set(CUTLASS_DEFAULT_JOB_MIB 4800)
set(CUTLASS_LIGHT_JOB_MIB 1500)     # also the links of all targets

# Physical memory in MiB, or the memory limit of the container (cgroup v2 or v1) if that is lower.
function(cutlass_get_build_memory OUTPUT_MIB)
  cmake_host_system_information(RESULT MEMORY_MIB QUERY TOTAL_PHYSICAL_MEMORY)

  set(LIMIT_FILES /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes)
  if(EXISTS /proc/self/cgroup)
    file(STRINGS /proc/self/cgroup CGROUP_LINE REGEX "^0::/" LIMIT_COUNT 1)
    string(REGEX REPLACE "^0::" "" CGROUP "${CGROUP_LINE}")
    # The limit can be set on any parent group.
    while(CGROUP MATCHES "^/[^/]" AND NOT CGROUP MATCHES "\\.\\.")
      list(APPEND LIMIT_FILES "/sys/fs/cgroup${CGROUP}/memory.max")
      string(REGEX REPLACE "/[^/]*$" "" CGROUP "${CGROUP}")
    endwhile()
  endif()

  foreach(LIMIT_FILE IN LISTS LIMIT_FILES)
    if(EXISTS "${LIMIT_FILE}")
      file(STRINGS "${LIMIT_FILE}" LIMIT LIMIT_COUNT 1)
      if(LIMIT MATCHES "^[0-9]+$")  # "max" = no limit
        math(EXPR LIMIT_MIB "${LIMIT} / 1048576")
        if(LIMIT_MIB LESS MEMORY_MIB)
          set(MEMORY_MIB ${LIMIT_MIB})
        endif()
      endif()
    endif()
  endforeach()
  set(${OUTPUT_MIB} ${MEMORY_MIB} PARENT_SCOPE)
endfunction()

# Sets <PREFIX>_HUGE, _HEAVY, _DEFAULT and _LIGHT. Every pool gets at least one job, or a build could not finish.
function(cutlass_compute_job_pool_sizes PREFIX MEMORY_MIB HAS_HUGE_TARGETS)
  math(EXPR BUDGET "${MEMORY_MIB} * 9 / 10")

  set(HUGE 1)
  if(HAS_HUGE_TARGETS)
    # Up to 60% for the huge pool, because it is the slowest part of a CRI build.
    math(EXPR HUGE_EXTRA "(${BUDGET} * 6 / 10 - ${CUTLASS_LARGEST_JOB_MIB}) / ${CUTLASS_HUGE_JOB_MIB}")
    if(HUGE_EXTRA GREATER 0)
      math(EXPR HUGE "1 + ${HUGE_EXTRA}")
    endif()
    math(EXPR BUDGET "${BUDGET} - ${CUTLASS_LARGEST_JOB_MIB} - (${HUGE} - 1) * ${CUTLASS_HUGE_JOB_MIB}")
  endif()

  # Shares: one heavy, one default and two light jobs. In a simulation with the measured times this was
  # close to the fastest split for 16 to 128 GiB.
  math(EXPR SHARE "${CUTLASS_HEAVY_JOB_MIB} + ${CUTLASS_DEFAULT_JOB_MIB} + 2 * ${CUTLASS_LIGHT_JOB_MIB}")
  math(EXPR HEAVY "${BUDGET} / ${SHARE}")
  if(HEAVY LESS 1)
    set(HEAVY 1)
  endif()
  set(DEFAULT ${HEAVY})
  math(EXPR REST "${BUDGET} - ${HEAVY} * ${SHARE}")
  if(NOT REST LESS CUTLASS_HEAVY_JOB_MIB)
    math(EXPR HEAVY "${HEAVY} + 1")
  elseif(NOT REST LESS CUTLASS_DEFAULT_JOB_MIB)
    math(EXPR DEFAULT "${DEFAULT} + 1")
  endif()
  math(EXPR LIGHT "(${BUDGET} - ${HEAVY} * ${CUTLASS_HEAVY_JOB_MIB} - ${DEFAULT} * ${CUTLASS_DEFAULT_JOB_MIB}) / ${CUTLASS_LIGHT_JOB_MIB}")
  if(LIGHT LESS 1)
    set(LIGHT 1)
  endif()

  foreach(POOL HUGE HEAVY DEFAULT LIGHT)
    set(${PREFIX}_${POOL} ${${POOL}} PARENT_SCOPE)
  endforeach()
endfunction()
