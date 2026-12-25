/***************************************************************************************************
 * Copyright (c) 2025 Intel Corporation. All rights reserved.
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
    \brief A seeded std::rand() stream for the host reference fills.

    On glibc std::srand / std::rand share a locked global state, which makes large host fills
    slow and makes concurrent fills interleave. SeededRand replays std::srand(seed) followed by
    std::rand() calls without touching the C runtime state. On other C libraries it forwards
    to std::srand / std::rand, so behaviour there is unchanged.
*/

#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>

namespace cutlass {
namespace reference {
namespace host {
namespace detail {

#if defined(__GLIBC__)

// glibc's rand() (TYPE_3: degree 31, separation 3), seeded like std::srand(seed).
class SeededRand {
  uint32_t ring_[34];
  uint64_t index_ = 34;

  uint32_t next() {
    uint32_t const value = ring_[(index_ - 31) % 34] + ring_[(index_ - 3) % 34];
    ring_[index_++ % 34] = value;
    return value;
  }

public:
  explicit SeededRand(unsigned seed) {
    int32_t state[34];
    state[0] = seed == 0 ? 1 : int32_t(seed);
    for (int k = 1; k < 31; ++k) {   // state[k] = 16807 * state[k-1] mod (2^31 - 1), as glibc computes it
      int32_t const high = state[k - 1] / 127773, low = state[k - 1] % 127773;
      int32_t const word = 16807 * low - 2836 * high;
      state[k] = word < 0 ? word + 2147483647 : word;
    }
    for (int k = 31; k < 34; ++k) state[k] = state[k - 31];
    for (int k = 0; k < 34; ++k) ring_[k] = uint32_t(state[k]);
    for (int k = 34; k < 344; ++k) next();   // glibc discards the first 310 outputs
  }

  // Same range as std::rand(): [0, RAND_MAX].
  int operator()() { return int(next() >> 1); }

  // The stream can skip ahead (discard) without drawing: see below.
  static constexpr bool kCanDiscard = true;

  // Skips n draws, as n calls of operator() would, in O(31^2 log n). The stream is the
  // linear recurrence r[k] = r[k-31] + r[k-3] mod 2^32, so r[b + m] = sum_i c_i r[b + i]
  // with c = x^m mod P, P = x^31 - x^28 - 1. Lets a large fill start each chunk at its
  // own position and fill the chunks in parallel, with the same values as one stream.
  void discard(uint64_t n) {
    if (n < 2048) {   // stepping is cheaper than the polynomial power
      while (n--) next();
      return;
    }
    using Poly = std::array<uint32_t, 31>;
    auto times_x = [](Poly &p) {   // p *= x mod P
      uint32_t const top = p[30];
      for (int i = 30; i > 0; --i) p[i] = p[i - 1];
      p[0] = top;                  // x^31 = x^28 + 1
      p[28] += top;
    };
    auto multiply = [](Poly const &a, Poly const &b) {   // a * b mod P
      uint32_t product[61] = {};
      for (int i = 0; i < 31; ++i)
        for (int j = 0; j < 31; ++j) product[i + j] += a[i] * b[j];
      for (int d = 60; d >= 31; --d) {   // x^d = x^(d-3) + x^(d-31)
        product[d - 3] += product[d];
        product[d - 31] += product[d];
      }
      Poly out;
      for (int i = 0; i < 31; ++i) out[i] = product[i];
      return out;
    };
    Poly power{}, base{};
    power[0] = 1;   // x^0
    base[1] = 1;    // x^1
    for (uint64_t m = n; m; m >>= 1) {
      if (m & 1) power = multiply(power, base);
      base = multiply(base, base);
    }
    // The current window r[b .. b+30], b = index_ - 31, and from it r[b+n .. b+n+30].
    uint32_t window[31], jumped[31];
    for (int i = 0; i < 31; ++i) window[i] = ring_[(index_ - 31 + i) % 34];
    for (int j = 0; j < 31; ++j) {
      uint32_t value = 0;
      for (int i = 0; i < 31; ++i) value += power[i] * window[i];
      jumped[j] = value;
      times_x(power);
    }
    index_ += n;
    for (int j = 0; j < 31; ++j) ring_[(index_ - 31 + j) % 34] = jumped[j];
  }
};

#else

// Other C libraries: use the C runtime's stream, exactly as before.
class SeededRand {
public:
  explicit SeededRand(unsigned seed) { std::srand(seed); }
  int operator()() { return std::rand(); }
  static constexpr bool kCanDiscard = false;   // no private position for independent chunks
  // Callers name discard() outside any kCanDiscard check, so it has to exist here too.
  void discard(uint64_t n) { while (n--) std::rand(); }
};

#endif

} // namespace detail
} // namespace host
} // namespace reference
} // namespace cutlass
