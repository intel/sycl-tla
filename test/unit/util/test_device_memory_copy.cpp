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

// device_memory::copy and copy_bytes split a host <-> device copy into pieces. The data must
// arrive intact whatever the size is relative to the piece size, and a partial last byte of a
// sub-byte type must be copied.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "cutlass/integer_subbyte.h"
#include "cutlass/util/device_memory.h"

namespace {

std::vector<uint8_t> pattern(size_t n) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t((i * 131 + 7) ^ (i >> 8));
  return v;
}

// Round trip of `bytes` bytes with pieces of `chunk` bytes; the byte after the buffer must stay.
void round_trip(size_t bytes, size_t chunk) {
  size_t const alloc = bytes + 1;
  auto const src = pattern(alloc);
  cutlass::DeviceAllocation<uint8_t> block(alloc);
  uint8_t* dev = block.get();
  cutlass::device_memory::copy_bytes(dev, src.data(), bytes, chunk);
  std::vector<uint8_t> back(alloc, 0xEE);
  cutlass::device_memory::copy_bytes(back.data(), dev, bytes, chunk);
  for (size_t i = 0; i < bytes; ++i) ASSERT_EQ(back[i], src[i]) << "bytes " << bytes << " chunk " << chunk << " at " << i;
  ASSERT_EQ(back[bytes], 0xEE) << "wrote past the end";
}

}  // namespace

TEST(DeviceMemoryCopy, ChunkBoundaries) {
  constexpr size_t chunk = 64;
  for (size_t bytes : {size_t(0), size_t(1), chunk - 1, chunk, chunk + 1, 2 * chunk, 2 * chunk + 7, 5 * chunk + 1}) {
    round_trip(bytes, chunk);
  }
}

TEST(DeviceMemoryCopy, DefaultChunkSize) {
  size_t const chunk = cutlass::device_memory::detail::kCopyChunkBytes;
  round_trip(chunk + 3, chunk);  // a little over one piece at the real piece size
}

TEST(DeviceMemoryCopy, SubByteRoundsUp) {
  // 3 int4 values = 12 bits = 2 bytes; both must arrive.
  uint8_t host[2] = {0xAB, 0xCD};
  cutlass::DeviceAllocation<uint8_t> block(2);
  uint8_t* dev = block.get();
  cutlass::device_memory::copy_to_device(reinterpret_cast<cutlass::int4b_t*>(dev), reinterpret_cast<cutlass::int4b_t const*>(host), 3);
  uint8_t back[2] = {0, 0};
  cutlass::device_memory::copy_to_host(reinterpret_cast<cutlass::int4b_t*>(back), reinterpret_cast<cutlass::int4b_t const*>(dev), 3);
  EXPECT_EQ(back[0], 0xAB);
  EXPECT_EQ(back[1], 0xCD);
}

TEST(DeviceMemoryCopy, DeviceToDeviceUnchunked) {
  size_t const n = 1000;
  auto const src = pattern(n);
  cutlass::DeviceAllocation<uint8_t> block_a(n), block_b(n);
  uint8_t* a = block_a.get();
  uint8_t* b = block_b.get();
  cutlass::device_memory::copy_to_device(a, src.data(), n);
  cutlass::device_memory::copy_device_to_device(b, a, n);
  std::vector<uint8_t> back(n);
  cutlass::device_memory::copy_to_host(back.data(), b, n);
  EXPECT_EQ(back, src);
}
