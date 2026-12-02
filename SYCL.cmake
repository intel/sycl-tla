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

add_custom_target(gemm)
add_custom_target(fa)
add_custom_target(others)

function(cutlass_add_build_partition TARGET_NAME)
  get_target_property(TARGET_SOURCE_DIRECTORY ${TARGET_NAME} SOURCE_DIR)
  get_target_property(TARGET_EXCLUDE_FROM_ALL ${TARGET_NAME} EXCLUDE_FROM_ALL)
  get_property(DIRECTORY_EXCLUDE_FROM_ALL DIRECTORY "${TARGET_SOURCE_DIRECTORY}" PROPERTY EXCLUDE_FROM_ALL)

  if(TARGET_EXCLUDE_FROM_ALL OR DIRECTORY_EXCLUDE_FROM_ALL)
    return()
  endif()

  if(ARGC GREATER 1)
    set(BUILD_PARTITION ${ARGV1})
  else()
    string(TOLOWER "${TARGET_SOURCE_DIRECTORY}/${TARGET_NAME}" PARTITION_KEY)
    if(PARTITION_KEY MATCHES "flash_attention|fmha")
      set(BUILD_PARTITION fa)
    elseif(PARTITION_KEY MATCHES "gemm")
      set(BUILD_PARTITION gemm)
    else()
      set(BUILD_PARTITION others)
    endif()
  endif()

  set_property(TARGET ${TARGET_NAME} PROPERTY CUTLASS_BUILD_PARTITION ${BUILD_PARTITION})
  add_dependencies(${BUILD_PARTITION} ${TARGET_NAME})
endfunction()

function(cutlass_collect_build_targets OUTPUT_VARIABLE SOURCE_DIRECTORY)
  get_property(DIRECTORY_EXCLUDE_FROM_ALL DIRECTORY "${SOURCE_DIRECTORY}" PROPERTY EXCLUDE_FROM_ALL)
  if(DIRECTORY_EXCLUDE_FROM_ALL)
    set(${OUTPUT_VARIABLE} PARENT_SCOPE)
    return()
  endif()

  get_property(DIRECTORY_TARGETS DIRECTORY "${SOURCE_DIRECTORY}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(SUBDIRECTORIES DIRECTORY "${SOURCE_DIRECTORY}" PROPERTY SUBDIRECTORIES)

  foreach(SUBDIRECTORY IN LISTS SUBDIRECTORIES)
    cutlass_collect_build_targets(SUBDIRECTORY_TARGETS "${SUBDIRECTORY}")
    list(APPEND DIRECTORY_TARGETS ${SUBDIRECTORY_TARGETS})
  endforeach()

  set(${OUTPUT_VARIABLE} ${DIRECTORY_TARGETS} PARENT_SCOPE)
endfunction()

function(cutlass_finalize_build_partitions SOURCE_DIRECTORY)
  set(BUILD_TARGET_TYPES EXECUTABLE STATIC_LIBRARY SHARED_LIBRARY MODULE_LIBRARY OBJECT_LIBRARY)
  cutlass_collect_build_targets(BUILD_TARGETS "${SOURCE_DIRECTORY}")

  foreach(TARGET_NAME IN LISTS BUILD_TARGETS)
    get_target_property(BUILD_PARTITION ${TARGET_NAME} CUTLASS_BUILD_PARTITION)
    get_target_property(TARGET_TYPE ${TARGET_NAME} TYPE)
    get_target_property(TARGET_EXCLUDE_FROM_ALL ${TARGET_NAME} EXCLUDE_FROM_ALL)

    if(NOT BUILD_PARTITION AND TARGET_TYPE IN_LIST BUILD_TARGET_TYPES AND NOT TARGET_EXCLUDE_FROM_ALL)
      cutlass_add_build_partition(${TARGET_NAME})
    endif()
  endforeach()
endfunction()

# Walks every directory, including EXCLUDE_FROM_ALL ones whose targets are still
# built as dependencies (e.g. the applications/gemm kernel objects).
function(cutlass_assign_job_pools SOURCE_DIRECTORY POOL_NAME TARGET_REGEX EXCLUDE_REGEX)
  get_property(DIRECTORY_TARGETS DIRECTORY "${SOURCE_DIRECTORY}" PROPERTY BUILDSYSTEM_TARGETS)
  foreach(TARGET_NAME IN LISTS DIRECTORY_TARGETS)
    get_target_property(TARGET_TYPE ${TARGET_NAME} TYPE)
    if(NOT TARGET_TYPE MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$")
      continue()
    endif()
    get_target_property(EXISTING_POOL ${TARGET_NAME} JOB_POOL_COMPILE)
    if(EXISTING_POOL)
      continue()
    endif()
    file(RELATIVE_PATH POOL_KEY "${CMAKE_SOURCE_DIR}" "${SOURCE_DIRECTORY}/${TARGET_NAME}")
    string(TOLOWER "${POOL_KEY}" POOL_KEY)
    if(NOT EXCLUDE_REGEX STREQUAL "" AND POOL_KEY MATCHES "${EXCLUDE_REGEX}")
      continue()
    endif()
    if(POOL_KEY MATCHES "${TARGET_REGEX}")
      set_target_properties(${TARGET_NAME} PROPERTIES
        JOB_POOL_COMPILE ${POOL_NAME}
        JOB_POOL_LINK ${POOL_NAME})
    endif()
  endforeach()

  get_property(SUBDIRECTORIES DIRECTORY "${SOURCE_DIRECTORY}" PROPERTY SUBDIRECTORIES)
  foreach(SUBDIRECTORY IN LISTS SUBDIRECTORIES)
    cutlass_assign_job_pools("${SUBDIRECTORY}" ${POOL_NAME} "${TARGET_REGEX}" "${EXCLUDE_REGEX}")
  endforeach()
endfunction()

function(cutlass_add_library NAME)
  set(options SKIP_GENCODE_FLAGS)
  set(oneValueArgs EXPORT_NAME)
  set(multiValueArgs)
  cmake_parse_arguments(_ "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  set(TARGET_SOURCE_ARGS ${__UNPARSED_ARGUMENTS})
  set(${TARGET_ARGS_VAR} ${TARGET_SOURCE_ARGS} PARENT_SCOPE)

  add_library(${NAME} ${TARGET_SOURCE_ARGS} "")

  cutlass_apply_standard_compile_options(${NAME})

  target_compile_features(
    ${NAME}
    INTERFACE
    cxx_std_17
  )

  get_target_property(TARGET_TYPE ${NAME} TYPE)

  if(__EXPORT_NAME)
    add_library(nvidia::cutlass::${__EXPORT_NAME} ALIAS ${NAME})
    set_target_properties(${NAME} PROPERTIES EXPORT_NAME ${__EXPORT_NAME})
  endif()
endfunction()

function(cutlass_add_executable NAME)
  set(options)
  set(oneValueArgs BATCH_SOURCES BATCH_SIZE) #Important to define these so they aren't passed to add_executable
  set(multiValueArgs)
  cmake_parse_arguments(_ "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  foreach(File ${ARGN})
    if(File MATCHES ".*\.cu$")
      set_source_files_properties(${File} PROPERTIES LANGUAGE CXX)
    endif()
  endforeach()

  set(TARGET_SOURCE_ARGS ${__UNPARSED_ARGUMENTS})
  set(${TARGET_ARGS_VAR} ${TARGET_SOURCE_ARGS} PARENT_SCOPE)

  add_executable(${NAME} ${TARGET_SOURCE_ARGS})
  cutlass_add_build_partition(${NAME})

  cutlass_apply_standard_compile_options(${NAME})
  target_compile_features(
    ${NAME}
    INTERFACE
    cxx_std_17
  )
endfunction()
