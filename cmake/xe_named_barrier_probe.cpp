/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

// Smallest kernel that uses an Intel GPU named barrier. DetectXeNamedBarrier.cmake compiles it ahead
// of time to find out whether the graphics compiler (IGC) accepts named barriers. It is never run.
// With XE_PROBE_BASELINE it has no named barrier, which tells whether AOT compilation works at all.
#include <sycl/sycl.hpp>

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__) && !defined(XE_PROBE_BASELINE)
extern SYCL_EXTERNAL void named_barrier_init(int id);
#endif

int main() {
  sycl::queue q;
  q.parallel_for<class XeNamedBarrierProbe>(
      sycl::nd_range<1>{32, 32}, [=](sycl::nd_item<1>) [[sycl::reqd_sub_group_size(16)]] {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__) && !defined(XE_PROBE_BASELINE)
        named_barrier_init(1);
        unsigned char id = 1;
        unsigned char num_subgroups = 2;
        asm volatile(
            "nbarrier.signal %0(0,0)<0;1,0> %1(0,0)<0;1,0>\n"
            "nbarrier.wait %0(0,0)<0;1,0>\n"
            :: "rw"(id), "rw"(num_subgroups) : "memory");
#endif
      }).wait();
}
