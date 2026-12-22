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

// Check the seeded reference fills against std::srand(seed) + std::rand().

#include <cstdlib>
#include <vector>

#include <gtest/gtest.h>

#include "cutlass/numeric_types.h"
#include "cutlass/util/reference/host/tensor_fill.h"
#include "cutlass/util/seeded_rand.h"

namespace {

constexpr unsigned long long kSeeds[] = {
    0, 1, 2, 7, 2019, 2023, 2147483647ull, 2147483648ull, 2147483649ull, 3000000000ull,
    4294967295ull, 4294967296ull, 4294967297ull, 0x123456789abcdefull, ~0ull};

// The values RandomUniformFunc produced when it called std::srand / std::rand itself.
double reference_unit(int draw) { return double(draw) / double(RAND_MAX); }

}  // namespace

TEST(SeededRand, MatchesStdRandForEverySeed) {
  for (unsigned long long seed : kSeeds) {
    std::srand(static_cast<unsigned>(seed));
    std::vector<int> expected(2000000);
    for (int &value : expected) value = std::rand();
    cutlass::reference::host::detail::SeededRand stream(static_cast<unsigned>(seed));
    for (size_t draw = 0; draw < expected.size(); ++draw) {
      ASSERT_EQ(stream(), expected[draw]) << "seed " << seed << " draw " << draw;
    }
  }
}

TEST(SeededRand, BlockFillRandomUniformMatchesStdRandFloat) {
  for (unsigned long long seed : kSeeds) {
    std::vector<float> filled(5003);
    cutlass::reference::host::BlockFillRandomUniform(
        filled.data(), filled.size(), seed, 0.25, 0.25 / 1024.0);
    std::srand(static_cast<unsigned>(seed));
    for (size_t i = 0; i < filled.size(); ++i) {
      double const expected = 0.25 / 1024.0 + (0.25 - 0.25 / 1024.0) * reference_unit(std::rand());
      ASSERT_EQ(filled[i], float(expected)) << "seed " << seed << " element " << i;
    }
  }
}

TEST(SeededRand, BlockFillRandomUniformMatchesStdRandComplex) {
  using Element = cutlass::complex<float>;
  std::vector<Element> filled(1031);
  cutlass::reference::host::BlockFillRandomUniform(filled.data(), filled.size(), 2023, 1.0, -1.0);
  std::srand(2023);
  for (size_t i = 0; i < filled.size(); ++i) {
    float const real = float(-1.0 + 2.0 * reference_unit(std::rand()));
    float const imag = float(-1.0 + 2.0 * reference_unit(std::rand()));
    ASSERT_EQ(filled[i].real(), real) << "element " << i;
    ASSERT_EQ(filled[i].imag(), imag) << "element " << i;
  }
}

#if defined(__GLIBC__)  // glibc has independent streams and fast skipping
TEST(SeededRand, DiscardLandsWhereDrawingWould) {
  for (unsigned long long seed : kSeeds) {
    for (unsigned long long skip : {0ull, 1ull, 31ull, 34ull, 2047ull, 2048ull, 100003ull, 50000017ull}) {
      cutlass::reference::host::detail::SeededRand drawn(static_cast<unsigned>(seed));
      cutlass::reference::host::detail::SeededRand skipped(static_cast<unsigned>(seed));
      for (unsigned long long i = 0; i < skip; ++i) drawn();
      skipped.discard(skip);
      for (int draw = 0; draw < 100; ++draw) {
        ASSERT_EQ(skipped(), drawn()) << "seed " << seed << " skip " << skip << " draw " << draw;
      }
    }
  }
}
#else
TEST(SeededRand, DiscardLandsWhereDrawingWould) {
  for (unsigned seed : {0u, 1u, 2019u, ~0u}) {
    for (uint64_t skip : {0ull, 1ull, 31ull, 2048ull, 65536ull}) {
      std::srand(seed);
      for (uint64_t i = 0; i < skip; ++i) std::rand();
      int expected = std::rand();
      cutlass::reference::host::detail::SeededRand stream(seed);
      stream.discard(skip);
      ASSERT_EQ(stream(), expected) << "seed " << seed << " skip " << skip;
    }
  }
}
#endif

TEST(SeededRand, LargeFillHoldsTheValuesOfOneStream) {
  // Above one chunk, each element still holds the value the sequential stream gives it.
  for (unsigned long long seed : {2019ull, 2020ull, 4294967297ull}) {
    std::vector<float> filled(3 * 65536 + 7);
    cutlass::reference::host::BlockFillRandomUniform(
        filled.data(), filled.size(), seed, 0.25, 0.25 / 1024.0);
    std::srand(static_cast<unsigned>(seed));
    for (size_t i = 0; i < filled.size(); ++i) {
      double const expected = 0.25 / 1024.0 + (0.25 - 0.25 / 1024.0) * reference_unit(std::rand());
      ASSERT_EQ(filled[i], float(expected)) << "seed " << seed << " element " << i;
    }
  }
  using Element = cutlass::complex<float>;
  std::vector<Element> pairs(2 * 65536 + 3);
  cutlass::reference::host::BlockFillRandomUniform(pairs.data(), pairs.size(), 7, 1.0, -1.0);
  std::srand(7);
  for (size_t i = 0; i < pairs.size(); ++i) {
    float const real = float(-1.0 + 2.0 * reference_unit(std::rand()));
    float const imag = float(-1.0 + 2.0 * reference_unit(std::rand()));
    ASSERT_EQ(pairs[i].real(), real) << "element " << i;
    ASSERT_EQ(pairs[i].imag(), imag) << "element " << i;
  }
}

TEST(SeededRand, FillMatchesRuntimeStreamPolicy) {
#if defined(__GLIBC__)
  std::srand(5);
  int const first = std::rand();
#else
  std::srand(99);
  for (int i = 0; i < 100; ++i) std::rand();
  int const first = std::rand();
#endif
  std::srand(5);
  std::vector<float> filled(100);
  cutlass::reference::host::BlockFillRandomUniform(filled.data(), filled.size(), 99, 1.0, 0.0);
  EXPECT_EQ(std::rand(), first);
}

#if defined(__GLIBC__)  // other C libraries share the global stream
TEST(SeededRand, InterleavedFillsAreIndependent) {
  // Two functors alive at once draw their own streams, in any order.
  cutlass::reference::host::detail::RandomUniformFunc<float> first(11, 1.0, 0.0);
  cutlass::reference::host::detail::RandomUniformFunc<float> second(22, 1.0, 0.0);
  float const first_a = first();
  float const second_a = second();
  float const first_b = first();

  cutlass::reference::host::detail::RandomUniformFunc<float> first_again(11, 1.0, 0.0);
  cutlass::reference::host::detail::RandomUniformFunc<float> second_again(22, 1.0, 0.0);
  EXPECT_EQ(first_again(), first_a);
  EXPECT_EQ(first_again(), first_b);
  EXPECT_EQ(second_again(), second_a);
}
#endif
