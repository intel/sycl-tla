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

// initialize_block fills a device buffer through BlockForEach. Every element must be written,
// including in a buffer smaller than one work-group (128 elements). initialize_block_on_host
// generates the same value range on the host and copies it to the device once.

#include <cmath>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "cutlass/bfloat16.h"
#include "cutlass/float8.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/initialize_block.hpp"

namespace {

constexpr size_t kSizes[] = {1, 31, 32, 48, 127, 128, 129, 255, 1000};

// The buffer starts as a sentinel outside [1, 2]; after the fill every element must be in [1, 2].
// OnHost selects initialize_block_on_host(), which must keep the same value range.
template <class Element, bool OnHost = false>
void expect_every_element_filled(size_t n) {
  constexpr float kSentinel = -7.0f;
  std::vector<Element> host(n, Element(kSentinel));
  cutlass::DeviceAllocation<Element> block(n);
  block.copy_from_host(host.data(), n);
  if constexpr (OnHost) {
    cutlass::initialize_block_on_host(block, /*seed=*/2026, Element(1.0f), Element(2.0f));
  } else {
    cutlass::initialize_block(block, /*seed=*/2026, Element(1.0f), Element(2.0f));
  }
  block.copy_to_host(host.data(), n);
  for (size_t i = 0; i < n; ++i) {
    float const value = float(host[i]);
    ASSERT_GE(value, 1.0f) << "n " << n << " element " << i;
    ASSERT_LE(value, 2.0f) << "n " << n << " element " << i;
  }
}

}  // namespace

TEST(InitializeBlock, fills_every_element_float) {
  for (size_t n : kSizes) expect_every_element_filled<float>(n);
}

TEST(InitializeBlock, fills_every_element_bfloat16) {
  for (size_t n : kSizes) expect_every_element_filled<cutlass::bfloat16_t>(n);
}

template <bool OnHost>
void expect_fractional_values() {
  constexpr size_t kSize = 1000;
  std::vector<float> host(kSize);
  cutlass::DeviceAllocation<float> block(kSize);
  if constexpr (OnHost) {
    cutlass::initialize_block_on_host(block, /*seed=*/2026, -1.0f, 1.0f, /*fractional_bits=*/-1);
  } else {
    cutlass::initialize_block(block, /*seed=*/2026, -1.0f, 1.0f, /*fractional_bits=*/-1);
  }
  block.copy_to_host(host.data(), host.size());

  bool found_fractional = false;
  for (float value : host) {
    EXPECT_GE(value, -1.0f);
    EXPECT_LE(value, 1.0f);
    found_fractional |= value != std::trunc(value);
  }
  EXPECT_TRUE(found_fractional);
}

TEST(InitializeBlock, generates_fractional_values) {
  expect_fractional_values<false>();
}

TEST(InitializeBlockOnHost, fills_every_element_float) {
  for (size_t n : kSizes) expect_every_element_filled<float, true>(n);
}

TEST(InitializeBlockOnHost, fills_every_element_bfloat16) {
  for (size_t n : kSizes) expect_every_element_filled<cutlass::bfloat16_t, true>(n);
}

TEST(InitializeBlockOnHost, fills_every_element_float_e4m3) {
  for (size_t n : kSizes) expect_every_element_filled<cutlass::float_e4m3_t, true>(n);
}

TEST(InitializeBlockOnHost, generates_fractional_values) {
  expect_fractional_values<true>();
}

// A non-negative fractional_bits keeps that many fractional bits, on the device as on the host:
// every value is a multiple of 2^-fractional_bits in range, and every multiple occurs.
template <bool OnHost>
void expect_limited_fractional_bits(int fractional_bits) {
  constexpr size_t kSize = 1 << 16;
  std::vector<float> host(kSize);
  cutlass::DeviceAllocation<float> block(kSize);
  if constexpr (OnHost) {
    cutlass::initialize_block_on_host(block, /*seed=*/2026, -1.0f, 1.0f, fractional_bits);
  } else {
    cutlass::initialize_block(block, /*seed=*/2026, -1.0f, 1.0f, fractional_bits);
  }
  block.copy_to_host(host.data(), host.size());

  float const step = std::ldexp(1.0f, -fractional_bits);
  std::set<float> distinct;
  for (float value : host) {
    EXPECT_GE(value, -1.0f);
    EXPECT_LE(value, 1.0f);
    EXPECT_EQ(value, std::round(value / step) * step);
    distinct.insert(value);
  }
  EXPECT_EQ(distinct.size(), (size_t(2) << fractional_bits) + 1);
}

TEST(InitializeBlock, limited_fractional_bits) {
  expect_limited_fractional_bits<false>(4);
}

TEST(InitializeBlockOnHost, limited_fractional_bits) {
  expect_limited_fractional_bits<true>(4);
}
