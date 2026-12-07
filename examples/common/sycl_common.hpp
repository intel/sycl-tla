/***************************************************************************************************
 * Copyright (c) 2024 - 2024 Codeplay Software Ltd. All rights reserved.
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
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

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/sycl_tensor_fill.h"
#include "cutlass/util/initialize_block.hpp"

template<typename T>
inline
bool is_close(T a, T b, float atol, float rtol) {
  return std::abs((float)a - (float)b) <= atol + rtol * std::abs((float)b);
}

template <class, class, class> class convert_dtype_name;
template <class, class, class> class convert_dtype_slice_name;

template <typename SrcT, typename DstT, typename Runner>
void convert_dtype(const SrcT* d_src, DstT* d_dst, size_t size) {
  compat::get_default_queue().parallel_for<convert_dtype_name<SrcT, DstT, Runner>>(size, [=](auto indx) {
    if constexpr (cute::sizeof_bits_v<SrcT> < 8) {
      d_dst[indx] = static_cast<DstT>(cute::subbyte_iterator<const SrcT>(d_src)[indx].get());
    } else {
      d_dst[indx] = static_cast<DstT>(d_src[indx]);
    }
  }).wait();
}

// Bounded slice + scalar overload: source_offset selects the first converted element (in
// logical, sub-byte-safe SrcT units), count bounds the kernel to that slice, and scalar applies
// a per-call dequantization multiplier so callers do not need a separate scaling pass. Slices
// stay well within int range, so this runs directly on device.
template <typename SrcT, typename DstT, typename Runner>
void convert_dtype(const SrcT* d_src, size_t source_offset, size_t count, DstT* d_dst, float scalar = 1.0f) {
  if (count == 0) {
    return;
  }
  if constexpr (cute::sizeof_bits_v<SrcT> < 8) {
    size_t const bit_offset = source_offset * size_t(cute::sizeof_bits_v<SrcT>);
    auto const* src_bytes = reinterpret_cast<uint8_t const*>(d_src) + bit_offset / 8;
    auto const bit_start = static_cast<uint8_t>(bit_offset % 8);
    auto source_iter = cute::subbyte_iterator<const SrcT>(src_bytes, bit_start);
    compat::get_default_queue().parallel_for<convert_dtype_slice_name<SrcT, DstT, Runner>>(count, [=](auto indx) {
      d_dst[indx] = static_cast<DstT>(static_cast<float>(source_iter[indx].get()) * scalar);
    }).wait();
  } else {
    compat::get_default_queue().parallel_for<convert_dtype_slice_name<SrcT, DstT, Runner>>(count, [=](auto indx) {
      d_dst[indx] = static_cast<DstT>(static_cast<float>(d_src[source_offset + indx]) * scalar);
    }).wait();
  }
}

template <typename SrcT, typename DstT, typename Runner>
void convert_dtype(const cutlass::DeviceAllocation<SrcT>& src, cutlass::DeviceAllocation<DstT>& dst) {
  convert_dtype<SrcT, DstT, Runner>(src.get(), dst.get(), src.size());
}
