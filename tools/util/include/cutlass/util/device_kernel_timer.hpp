/***************************************************************************************************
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
 **************************************************************************************************/
/*! \file tools/util/include/cutlass/util/device_kernel_timer.hpp
  \brief DeviceKernelTimer: the device time of the kernels a launch runs, from PTI when the target links it.

  Same use as GPU_Clock: start(), the launch, wait for it, milliseconds().

  With CUTLASS_PTI_DEVICE_TIME_AVAILABLE (cutlass_benchmark_link_pti in
  benchmarks/applications/CMakeLists.txt found PTI, the Intel Profiling Tools Interface), milliseconds()
  is the sum of the device start-to-end spans of every kernel that started after start(), read from
  PTI's device-kernel view: the records unitrace and torch.profiler read on this stack. Host launch,
  completion and the gaps between kernels are not in it, and neither is anything that started before
  start() (an L2 clean or input restore the caller drained first). kernels() counts the kernels summed.

  Without it, or when PTI cannot be enabled, it is GPU_Clock: the launcher's SYCL events in a profiling
  build, else a host span. The choice is made once, at the first start(), and kept: once PTI is enabled
  it stays on for the process, and SYCL event timestamps are not trusted after that.
*/

#pragma once

#include "cutlass/util/GPU_Clock.hpp"

#if defined(CUTLASS_PTI_DEVICE_TIME_AVAILABLE)
#include <pti/pti_view.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <new>
#endif

namespace cutlass {

#if defined(CUTLASS_PTI_DEVICE_TIME_AVAILABLE)
namespace detail {

/* PTI's device-kernel view for the process: enabled at the first DeviceKernelTimer::start(), then
 * left on. PTI hands completed records to buffer_completed() on ptiFlushAllViews() (or when a
 * buffer fills, possibly from its own thread, hence the lock); only kernels that started inside
 * the current window are summed. Never destroyed: PTI may hand over a last buffer while the
 * process exits, after function-local statics are gone. */
class PtiKernelView {
 public:
  static PtiKernelView& instance() {
    static PtiKernelView* view = new PtiKernelView;
    return *view;
  }

  // True when PTI collects kernel records; tried once per process.
  bool enable() {
    if (!tried_) {
      tried_ = true;
      if (check(ptiViewSetCallbacks(&buffer_requested, &buffer_completed), "ptiViewSetCallbacks") &&
          check(ptiViewEnable(PTI_VIEW_DEVICE_GPU_KERNEL), "ptiViewEnable(PTI_VIEW_DEVICE_GPU_KERNEL)")) {
        enabled_ = true;
      }
    }
    return enabled_;
  }

  // Hands over the records of earlier work, then opens a window at the current device time.
  void begin_window() {
    check(ptiFlushAllViews(), "ptiFlushAllViews");
    const uint64_t now = ptiViewGetTimestamp();
    std::lock_guard<std::mutex> lock(mutex_);
    window_begin_ns_ = now;
    window_ns_ = 0;
    window_kernels_ = 0;
  }

  /* Collects the window's records; the caller has waited for its launch. Returns ms, or 0 ms
   * and 0 kernels when the flush fails: the records seen so far may be only part of the launch,
   * and a 0 is what the caller's dead-timer check rejects. */
  double end_window(int& kernels) {
    const bool flushed = check(ptiFlushAllViews(), "ptiFlushAllViews");
    double ms;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      kernels = flushed ? window_kernels_ : 0;
      ms = flushed ? double(window_ns_) * 1.0e-6 : 0.0;
    }
    if (!flushed) return 0.0;
    static bool reported = false;
    if (kernels == 0 && !reported) {
      reported = true;
      std::cerr << "[DeviceKernelTimer] PTI recorded no kernel in a timed window; it reads 0 ms "
                   "(another Level Zero tracing tool in the process?)\n";
    }
    return ms;
  }

 private:
  // A pti_view_record_kernel is a few hundred bytes; a window holds a handful.
  static constexpr size_t kBufferBytes = 1 << 20;

  static void buffer_requested(unsigned char** buffer, size_t* bytes) {
    *buffer = static_cast<unsigned char*>(::operator new(kBufferBytes));
    *bytes = kBufferBytes;
  }

  static void buffer_completed(unsigned char* buffer, size_t /*bytes*/, size_t valid_bytes) {
    if (buffer == nullptr) return;
    PtiKernelView& view = instance();
    {
      std::lock_guard<std::mutex> lock(view.mutex_);
      pti_view_record_base* record = nullptr;
      while (valid_bytes > 0 && ptiViewGetNextRecord(buffer, valid_bytes, &record) == PTI_SUCCESS) {
        if (record->_view_kind != PTI_VIEW_DEVICE_GPU_KERNEL) continue;
        auto const* kernel = reinterpret_cast<pti_view_record_kernel const*>(record);
        if (kernel->_start_timestamp < view.window_begin_ns_) continue;
        view.window_ns_ += kernel->_end_timestamp - kernel->_start_timestamp;
        ++view.window_kernels_;
      }
    }
    ::operator delete(buffer);
  }

  static bool check(pti_result result, char const* what) {
    if (result == PTI_SUCCESS) return true;
    static bool reported = false;
    if (!reported) {
      reported = true;
      std::cerr << "[DeviceKernelTimer] " << what << " failed (pti_result=" << int(result) << ")\n";
    }
    return false;
  }

  std::mutex mutex_;
  bool tried_ = false;
  bool enabled_ = false;
  uint64_t window_begin_ns_ = 0;
  uint64_t window_ns_ = 0;
  int window_kernels_ = 0;
};

}  // namespace detail
#endif

class DeviceKernelTimer {
 public:
  // True when milliseconds() comes from PTI; decided at the first start() of the process.
  static bool uses_pti() {
#if defined(CUTLASS_PTI_DEVICE_TIME_AVAILABLE)
    return detail::PtiKernelView::instance().enable();
#else
    return false;
#endif
  }

  void start() {
    pti_ = uses_pti();
#if defined(CUTLASS_PTI_DEVICE_TIME_AVAILABLE)
    if (pti_) detail::PtiKernelView::instance().begin_window();
#endif
    // Kept in both builds: a profiling build's launchers record their events while a GPU_Clock
    // runs, and it is what clears them.
    clock_.start();
  }

  double milliseconds() {
    const double clock_ms = clock_.milliseconds();
#if defined(CUTLASS_PTI_DEVICE_TIME_AVAILABLE)
    if (pti_) return detail::PtiKernelView::instance().end_window(kernels_);
#endif
    return clock_ms;
  }

  // Kernels summed by the last milliseconds(); 0 without PTI.
  int kernels() const { return kernels_; }

 private:
  GPU_Clock clock_;
  bool pti_ = false;
  int kernels_ = 0;
};

}  // namespace cutlass
