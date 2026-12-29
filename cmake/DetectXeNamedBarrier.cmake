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

# Sets CUTLASS_SYCL_NAMED_BARRIER_ENABLED from the option CUTLASS_SYCL_NAMED_BARRIER (AUTO, ON, OFF).
#
# Named barriers need the graphics compiler (IGC) 2.36.0 or newer. Older ones abort on
# named_barrier_init, for example IGC 2.28.4 of Ubuntu 26.04. AUTO compiles a small kernel for the AOT
# targets and disables named barriers if that fails.
# The probe runs at every configure, so that a driver update or a new target is noticed.
#
# With spir64 the driver of the machine that runs the program compiles the kernels. It is not known
# here, so AUTO disables named barriers.

include_guard()

# Compiles and links the probe for each AOT target. ${RESULT} is the first target that fails, or empty.
# The compiler output of that target is written to ${LOG_FILE}.
# One target at a time: the message can name it, and -Xspirv-translator is ambiguous for several.
function(cutlass_xe_named_barrier_probe RESULT LOG_FILE)
  set(_failed "")
  file(REMOVE "${LOG_FILE}")
  foreach(_target IN LISTS SYCL_TARGETS)
    # try_compile keeps an earlier cached result, so remove it.
    unset(_xe_probe_ok CACHE)
    try_compile(_xe_probe_ok
      "${CMAKE_CURRENT_BINARY_DIR}/xe_named_barrier_probe"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/xe_named_barrier_probe.cpp"
      CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_CURRENT_SOURCE_DIR}/include"
      COMPILE_DEFINITIONS -fsycl -fsycl-targets=${_target}
        -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET ${ARGN}
      LINK_OPTIONS -fsycl -fsycl-targets=${_target} ${DPCPP_LINK_ONLY_FLAGS}
      OUTPUT_VARIABLE _output)
    if(NOT _xe_probe_ok)
      set(_failed "${_target}")
      file(WRITE "${LOG_FILE}" "${_output}")
      break()
    endif()
  endforeach()
  unset(_xe_probe_ok CACHE)
  set(${RESULT} "${_failed}" PARENT_SCOPE)
endfunction()

string(TOUPPER "${CUTLASS_SYCL_NAMED_BARRIER}" _named_barrier_mode)

if(_named_barrier_mode STREQUAL "AUTO")
  if("spir64" IN_LIST SYCL_TARGETS)
    set(CUTLASS_SYCL_NAMED_BARRIER_ENABLED OFF)
    set(_named_barrier_reason "spir64: the driver that compiles the kernels is not known yet")
  else()
    set(_named_barrier_log "${CMAKE_CURRENT_BINARY_DIR}/xe_named_barrier_probe.log")
    set(_baseline_log "${CMAKE_CURRENT_BINARY_DIR}/xe_named_barrier_probe_baseline.log")
    file(REMOVE "${_baseline_log}")
    cutlass_xe_named_barrier_probe(_named_barrier_failed "${_named_barrier_log}")
    if(NOT _named_barrier_failed)
      set(CUTLASS_SYCL_NAMED_BARRIER_ENABLED ON)
      set(_named_barrier_reason "accepted by the graphics compiler for ${SYCL_TARGETS_STR}")
    else()
      set(CUTLASS_SYCL_NAMED_BARRIER_ENABLED OFF)
      cutlass_xe_named_barrier_probe(_baseline_failed "${_baseline_log}" -DXE_PROBE_BASELINE)
      if(NOT _baseline_failed)
        set(_named_barrier_reason "the graphics compiler fails on them for ${_named_barrier_failed}; they need IGC 2.36.0 or newer; compiler output: ${_named_barrier_log}")
      else()
        set(_named_barrier_reason "unknown")
        message(WARNING
          "A minimal SYCL kernel does not compile for ${_baseline_failed}. Check that ocloc and the "
          "Intel graphics compiler are installed and support this target. Compiler output: ${_baseline_log}")
      endif()
    endif()
  endif()
elseif(_named_barrier_mode MATCHES "^(ON|OFF)$")
  set(CUTLASS_SYCL_NAMED_BARRIER_ENABLED ${_named_barrier_mode})
  set(_named_barrier_reason "set by CUTLASS_SYCL_NAMED_BARRIER")
else()
  message(FATAL_ERROR "CUTLASS_SYCL_NAMED_BARRIER must be AUTO, ON or OFF, not '${CUTLASS_SYCL_NAMED_BARRIER}'.")
endif()

message(STATUS "Xe named barriers: ${CUTLASS_SYCL_NAMED_BARRIER_ENABLED} (${_named_barrier_reason})")
