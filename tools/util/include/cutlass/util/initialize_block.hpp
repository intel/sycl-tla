/***************************************************************************************************
 * Copyright (c) 2023 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
/*! \file
    \brief Initialize a block of device data
*/

#pragma once
#ifdef CUTLASS_ENABLE_SYCL
#include <cute/util/compat.hpp> 
#else
#include <cuda.h>
#endif
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/util/device_memory.h"
#ifdef CUTLASS_ENABLE_SYCL
#include "cutlass/util/reference/device/sycl_tensor_fill.h"
#else
#include "cutlass/util/reference/device/tensor_fill.h"
#endif
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cute/util/type_traits.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace cutlass {
template <class T, class = void>
static constexpr auto is_signed_v = cute::is_signed<T>::value;

template<class T>
static constexpr auto digits = std::numeric_limits<T>::digits > 0 ? std::numeric_limits<T>::digits : cute::numeric_limits<T>::digits;

template<class T, class = void>
auto max_for_test = T(1 << cute::ceil_div(digits<T> , 4));

template<class T>
auto max_for_test<T, std::enable_if_t<cute::sizeof_bits_v<T> < 8>> = T(cutlass::platform::numeric_limits<T>::max() / T(2));

namespace detail {

/// Random fill of a sub-byte device block, built on the host and copied over.
/// Draws the integers in [scope_min, scope_max] uniformly, like the device fill does for
/// wider types. One draw per element on one thread (ranlux24) ran at ~130M elements/s,
/// which made the fill most of a sub-byte benchmark run; this uses splitmix64, two
/// elements per 64-bit draw, over the hardware threads; 4-bit types draw a whole byte
/// (an element pair, from a table) per 32 bits instead. The block is cut into fixed
/// chunks of whole bytes, each seeded from its index, so the data depends on the seed
/// only (never on the thread count) and no two threads write the same byte.
template <class Element>
void block_fill_random_uniform_subbyte(Element* block, std::size_t size, uint64_t seed,
                                       Element scope_min, Element scope_max) {
  constexpr int kBits = cute::sizeof_bits_v<Element>;
  static_assert(kBits < 8, "block_fill_random_uniform_subbyte: sub-byte elements only");
  const int lowest = scope_min;
  const int highest = scope_max;
  const uint64_t value_count = uint64_t(highest - lowest + 1);

  // Bytes of the device allocation (DeviceAllocation::bytes rounds down the same way).
  const std::size_t num_bytes = size * kBits / 8;
  // Not zeroed: every copied byte is written below, and leaving the pages untouched
  // lets the fill threads fault them in in parallel instead of one memset thread.
  std::unique_ptr<uint8_t[]> host_buf(new uint8_t[cute::ceil_div(size * kBits, std::size_t(8))]);

  // 4-bit: every (low, high) element pair as one byte, so a draw picks a byte.
  std::vector<uint8_t> pair_bytes;
  if constexpr (kBits == 4) {
    pair_bytes.resize(value_count * value_count);
    for (uint64_t low = 0; low < value_count; ++low)
      for (uint64_t high = 0; high < value_count; ++high) {
        uint8_t byte = 0;
        cute::subbyte_iterator<Element> pair(&byte);
        pair[0] = static_cast<Element>(lowest + int(low));
        pair[1] = static_cast<Element>(lowest + int(high));
        pair_bytes[low * value_count + high] = byte;
      }
  }
  [[maybe_unused]] const uint64_t pair_count = pair_bytes.size();

  // A multiple of 8 elements is a whole number of bytes for every width below 8 bits.
  constexpr std::size_t kChunkElements = std::size_t(1) << 21;
  const std::size_t chunks = cute::ceil_div(size, kChunkElements);
  auto fill_chunk = [&](std::size_t chunk) {
    uint64_t state = seed * 0x9E3779B97F4A7C15ull + chunk;
    auto next = [&state] {
      uint64_t z = (state += 0x9E3779B97F4A7C15ull);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      return z ^ (z >> 31);
    };
    auto pick = [&](uint64_t bits32) {
      return static_cast<Element>(lowest + int((bits32 * value_count) >> 32));
    };
    cute::subbyte_iterator<Element> host_iter(host_buf.get());
    const std::size_t begin = chunk * kChunkElements;
    const std::size_t end = std::min(size, begin + kChunkElements);
    if constexpr (kBits == 4) {
      // begin is even, so the chunk starts on a byte; an odd end (the last chunk only)
      // leaves one element in a half byte, written on its own below.
      const std::size_t byte_end = end / 2;
      for (std::size_t byte = begin / 2; byte < byte_end; byte += 2) {
        const uint64_t draw = next();
        host_buf[byte] = pair_bytes[((draw & 0xFFFFFFFFull) * pair_count) >> 32];
        if (byte + 1 < byte_end)
          host_buf[byte + 1] = pair_bytes[((draw >> 32) * pair_count) >> 32];
      }
      if (end % 2)
        host_iter[end - 1] = pick(next() & 0xFFFFFFFFull);
    } else {
      for (std::size_t i = begin; i < end; i += 2) {
        const uint64_t draw = next();
        host_iter[i] = pick(draw & 0xFFFFFFFFull);
        if (i + 1 < end)
          host_iter[i + 1] = pick(draw >> 32);
      }
    }
  };
  const std::size_t threads = std::max<std::size_t>(1, std::min<std::size_t>(
      chunks, std::size_t(std::thread::hardware_concurrency())));
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < threads; ++t)
    pool.emplace_back([&fill_chunk, t, threads, chunks] {
      for (std::size_t chunk = t; chunk < chunks; chunk += threads) fill_chunk(chunk);
    });
  for (auto& thread : pool) thread.join();

  cutlass::device_memory::copy_to_device(reinterpret_cast<uint8_t*>(block), host_buf.get(), num_bytes);
}

/// Shared body of initialize_block() / initialize_block_on_host(): same value range, and the
/// values are generated on the device (on_host = false) or on the host and copied once.
template <class Element, class... Args_t>
bool initialize_block_impl(bool on_host, Element* block, std::size_t size, uint64_t seed, Args_t&&... args) {
  static_assert(sizeof...(Args_t) == 0 || sizeof...(Args_t) == 2 || sizeof...(Args_t) == 3);

  Element scope_max;
  Element scope_min;
  int fractional_bits = 0;

  if constexpr (sizeof...(Args_t) >= 2) {
    auto tuple_args = std::forward_as_tuple(std::forward<Args_t>(args)...);
    scope_min = Element(std::get<0>(tuple_args));
    scope_max = Element(std::get<1>(tuple_args));
    if constexpr (sizeof...(Args_t) == 3) {
      fractional_bits = int(std::get<2>(tuple_args));
    }
  } else {
    scope_max = max_for_test<Element>;
    scope_min = is_signed_v<Element> ? Element(-scope_max) : Element(1);
  }

  if constexpr (cute::sizeof_bits_v<Element> >= 8) {
    if (on_host) {
      // Host fill + one copy; uses only APIs that exist for both the SYCL and the CUDA build.
      std::vector<Element> host_values(size);
      cutlass::reference::host::BlockFillRandomUniform(
          host_values.data(), size, seed, scope_max, scope_min, fractional_bits);
      cutlass::device_memory::copy_to_device(block, host_values.data(), size);
    } else {
      cutlass::reference::device::BlockFillRandomUniform(block, size, seed, scope_max, scope_min, fractional_bits);
    }
  } else {
    // Sub-byte values are always generated on the host.
    block_fill_random_uniform_subbyte(block, size, seed, scope_min, scope_max);
  }

  compat::wait();
  return true;
}

} // namespace detail

/// Helper to initialize a block of device data
template <class Element, class... Args_t>
bool initialize_block(Element* block, std::size_t size, uint64_t seed, Args_t&&... args) {
  return detail::initialize_block_impl(false, block, size, seed, std::forward<Args_t>(args)...);
}

template <class Element, class... Args_t>
bool initialize_block(cutlass::DeviceAllocation<Element>& block, uint64_t seed, Args_t&&... args) {
  return initialize_block<Element>(block.get(), block.size(), seed, args...);
}

/// Same value range as initialize_block(), generated on the host and copied to the device once,
/// so no device kernel is launched.
template <class Element, class... Args_t>
bool initialize_block_on_host(Element* block, std::size_t size, uint64_t seed, Args_t&&... args) {
  return detail::initialize_block_impl(true, block, size, seed, std::forward<Args_t>(args)...);
}

template <class Element, class... Args_t>
bool initialize_block_on_host(cutlass::DeviceAllocation<Element>& block, uint64_t seed, Args_t&&... args) {
  return initialize_block_on_host<Element>(block.get(), block.size(), seed, args...);
}

template <typename T1, typename T2, class... Args_t>
void initialize_mixed_dtype_block(cutlass::DeviceAllocation<T1>& block_device,
                                  cutlass::DeviceAllocation<T2>& block_device_dq,
                                  uint64_t seed,
                                  Args_t&&... args) {
  static_assert(cute::sizeof_bits_v<T2> >= 8);
  static_assert(sizeof...(Args_t) == 0 || sizeof...(Args_t) == 2);

  T1 scope_max;
  T1 scope_min;

  if constexpr ( sizeof...(Args_t) == 2) {
    auto tuple_args = std::forward_as_tuple(std::forward<Args_t>(args)...);
    scope_min = std::get<0>(tuple_args);
    scope_max = std::get<1>(tuple_args);
  } else {
    scope_max = max_for_test<T1>;
    scope_min = is_signed_v<T1> ? T1(-scope_max) : T1(1);
  }

  std::uniform_int_distribution<> dist(scope_min, scope_max);

  std::ranlux24_base rng(std::random_device{}());
  rng.seed(seed);

  if constexpr (cute::sizeof_bits_v<T1> >= 8) {
    auto block_host = std::vector<T1>(block_device.size());
    auto block_host_dq = std::vector<T2>(block_device.size());
    for (int i = 0; i < block_host.size(); ++i) {
      block_host[i] = static_cast<T1>(dist(rng));
      block_host_dq[i] = static_cast<T2>(block_host[i]);
    }

    block_device.copy_from_host(block_host.data());
    block_device_dq.copy_from_host(block_host_dq.data());
  } else {
    auto const size = block_device.size();
    static constexpr auto elements_per_byte = cute::sizeof_bits_v<int8_t> / cute::sizeof_bits_v<T1>;
    auto const num_bytes = cute::ceil_div(size, static_cast<std::size_t>(elements_per_byte));

    std::vector<uint8_t> block_host(num_bytes);
    cute::subbyte_iterator<T1> block_host_iter(block_host.data());
    auto block_host_dq = std::vector<T2>(size);

    for (std::size_t i = 0; i < size; ++i) {
      T1 val = static_cast<T1>(dist(rng));
      block_host_iter[i] = val;
      block_host_dq[i] = static_cast<T2>(val);
    }

    cutlass::device_memory::copy_to_device((uint8_t*)block_device.get(), block_host.data(), num_bytes);
    cutlass::device_memory::copy_to_device(block_device_dq.get(), block_host_dq.data(), size);
  }

  compat::wait();
}

#undef CUDA_CHECK

}  // namespace cutlass
