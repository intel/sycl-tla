/****************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ***************************************************************************************************/

#pragma once

// Porting adapter for the XE3 MHA kernels: collects the framework-specific
// definitions they depend on. When porting to another framework, adapt or add
// definitions here rather than in the kernel sources.

// Nonzero when compiling for Xe3P (CRI); gates the CRI-only tile shapes and code paths.
#define INTEL_TARGET_XE35  (SYCL_INTEL_TARGET == 35)


// Namespace the MHA kernels are compiled into; keeps symbols distinct from other copies.
#define MHA_NAMESPACE cutlass::mha

// Kernel launch property requesting N GRF registers per work-item (256 or 512).
#define MHA_GRF_SIZE(N)  sycl::ext::intel::experimental::grf_size<N>
#define MHA_MAX_REGISTERS(N)  sycl::ext::intel::experimental::maximum_registers<N>

// Optimizer hint that `cond` holds; a no-op on host compilers without __builtin_assume (e.g. g++).
#if defined(__has_builtin)
#  if __has_builtin(__builtin_assume)
#    define MHA_ASSUME(cond) __builtin_assume(cond)
#  endif
#endif
#ifndef MHA_ASSUME
#  define MHA_ASSUME(cond) ((void)0)
#endif

#include <cstddef>
#include <new>
#include <optional>
#include <utility>

#include <sycl/sycl.hpp>

namespace MHA_NAMESPACE {

// Owning device buffer of `count` elements of T. reset(queue, count) allocates on the device and
// in the context of `queue`, and copy_from_host() copies through that queue, so the buffer is
// valid for kernels the caller enqueues on it (or on any queue of the same context).
template <class T>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  DeviceBuffer(DeviceBuffer const&) = delete;
  DeviceBuffer& operator=(DeviceBuffer const&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      queue_ = std::move(other.queue_);
      ptr_ = std::exchange(other.ptr_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }
  ~DeviceBuffer() { release(); }

  // Frees the current allocation and allocates `count` elements on `queue`; 0 leaves it empty.
  void reset(sycl::queue const& queue, std::size_t count) {
    release();
    if (count > 0) {
      ptr_ = sycl::malloc_device<T>(count, queue);
      if (ptr_ == nullptr) {
        throw std::bad_alloc();
      }
      queue_ = queue;
      count_ = count;
    }
  }

  // Copies `count` host elements to the start of the buffer and waits for the copy.
  void copy_from_host(T const* src, std::size_t count) const {
    if (count > 0) {
      sycl::queue queue = *queue_;
      queue.memcpy(ptr_, src, count * sizeof(T)).wait();
    }
  }

  T* get() const { return ptr_; }
  std::size_t size() const { return count_; }

  // Zero-fills the buffer and waits, like copy_from_host().
  void zero() const {
    if (count_ > 0) {
      sycl::queue queue = *queue_;
      queue.memset(ptr_, 0, count_ * sizeof(T)).wait();
    }
  }

private:
  void release() {
    if (ptr_ != nullptr) {
      sycl::free(ptr_, *queue_);
      ptr_ = nullptr;
      count_ = 0;
    }
  }

  std::optional<sycl::queue> queue_;
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

// Number of XeCores of the device of `queue`.
inline int query_sm_count(const sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return static_cast<int>(
      dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());
}

// Returns true when `queue` matches the framework's current execution stream for DeviceBuffer
// allocations (always true when DeviceBuffer allocates directly on its explicit `queue`).
inline bool is_current_stream_queue(sycl::queue const&) {
  return true;
}

// Called after an entry point enqueued its kernels on `queue`, before their DeviceBuffers are
// released: waits, since DeviceBuffer frees its memory without waiting for those kernels.
inline void sync_after_launch(sycl::queue& queue) {
  queue.wait();
}

} // namespace MHA_NAMESPACE
