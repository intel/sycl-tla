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

#include "utils.hpp"
#include <cute/algorithm/subgroup_algorithms.hpp>

#include <cmath>
#include <random>

using namespace cute;
using namespace compat::experimental;

// hreduce16_float_add / _max on 8 float pairs against the float16v versions and a host model of
// their xor 8 / 4 / 2 / 1 tree. Inputs span many magnitudes so another summation order changes
// the result.

inline constexpr int hreduce_groups = 512;
inline constexpr int hreduce_values = 16;

template <class...> class HReduceTestName;

// in[g][n][lane]: value n of a lane; out[k][g][lane]: add pairs, add float16v, max pairs,
// max float16v, then divergent add / max pairs.
void hreduce_kernel(float const* in, float* out) {
  const int lane = static_cast<int>(ThreadIdxX());
  const int g = static_cast<int>(BlockIdxX());
  float2v x[8];
  float16v w;
  CUTE_UNROLL
  for (int n = 0; n < hreduce_values; ++n) {
    const float v = in[(g * hreduce_values + n) * SUBGROUP_SIZE + lane];
    x[n / 2][n % 2] = v;
    w[n] = v;
  }
  const int stride = hreduce_groups * SUBGROUP_SIZE;
  const int o = g * SUBGROUP_SIZE + lane;
  out[0 * stride + o] = hreduce16_float_add(x);
  out[1 * stride + o] = hreduce16_float_add(w);
  out[2 * stride + o] = hreduce16_float_max(x);
  out[3 * stride + o] = hreduce16_float_max(w);
  if ((lane & 1) == 0) {
    out[4 * stride + o] = hreduce16_float_add(x);
    out[5 * stride + o] = hreduce16_float_max(x);
  }
}

// Combine lanes i and i + d for d = 8, 4, 2, 1.
template <class Op>
float host_tree(float const* lanes, Op op) {
  float s[SUBGROUP_SIZE];
  for (int i = 0; i < SUBGROUP_SIZE; ++i) {
    s[i] = lanes[i];
  }
  for (int d = SUBGROUP_SIZE / 2; d >= 1; d /= 2) {
    for (int i = 0; i < d; ++i) {
      s[i] = op(s[i], s[i + d]);
    }
  }
  return s[0];
}

TEST(Xe_Subgroup_HReduce, sum_and_max_follow_xor_tree) {
  constexpr int in_size = hreduce_groups * hreduce_values * SUBGROUP_SIZE;
  constexpr int stride = hreduce_groups * SUBGROUP_SIZE;
  cutlass::host_vector<float> host_in(in_size);
  std::mt19937 gen(2026);
  std::normal_distribution<float> normal;
  std::uniform_int_distribution<int> exponent(-20, 20);
  for (int i = 0; i < in_size; ++i) {
    host_in[i] = std::ldexp(normal(gen), exponent(gen));
  }
  cutlass::device_vector<float> device_in = host_in;
  cutlass::device_vector<float> device_out(6 * stride, NAN);

  launch<hreduce_kernel, HReduceTestName<>>(
      launch_policy{
          compat::dim3(hreduce_groups), compat::dim3(SUBGROUP_SIZE),
          kernel_properties{sycl_exp::sub_group_size<SUBGROUP_SIZE>}},
      device_in.data(), device_out.data());
  compat::wait_and_throw();
  cutlass::host_vector<float> out = device_out;

  int bad_add = 0, bad_max = 0, bad_add_16v = 0, bad_max_16v = 0;
  int bad_divergent_add = 0, bad_divergent_max = 0, bad_inactive = 0;
  for (int g = 0; g < hreduce_groups; ++g) {
    for (int lane = 0; lane < SUBGROUP_SIZE; ++lane) {
      float const* lanes = &host_in[(g * hreduce_values + lane) * SUBGROUP_SIZE];
      const float sum = host_tree(lanes, [](float a, float b) { return a + b; });
      const float max = host_tree(lanes, [](float a, float b) { return std::fmax(a, b); });
      const int o = g * SUBGROUP_SIZE + lane;
      bad_add += out[0 * stride + o] != sum;
      bad_add_16v += out[1 * stride + o] != sum;
      bad_max += out[2 * stride + o] != max;
      bad_max_16v += out[3 * stride + o] != max;
      if ((lane & 1) == 0) {
        bad_divergent_add += out[4 * stride + o] != sum;
        bad_divergent_max += out[5 * stride + o] != max;
      } else {
        bad_inactive += !std::isnan(out[4 * stride + o]);
        bad_inactive += !std::isnan(out[5 * stride + o]);
      }
    }
  }
  EXPECT_EQ(bad_add, 0);
  EXPECT_EQ(bad_max, 0);
  EXPECT_EQ(bad_add_16v, 0);
  EXPECT_EQ(bad_max_16v, 0);
  EXPECT_EQ(bad_divergent_add, 0);
  EXPECT_EQ(bad_divergent_max, 0);
  EXPECT_EQ(bad_inactive, 0);
}
