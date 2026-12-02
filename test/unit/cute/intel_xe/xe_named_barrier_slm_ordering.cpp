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
#include <cute/arch/xe_named_barrier.hpp>

using namespace cute;
using namespace compat::experimental;

// Repeated SLM exchange through one named barrier. Each round overwrites the slots other subgroups
// read in the round before, so the barrier must order SLM stores before the arrive and SLM loads
// before the next round's stores. Missing ordering shows up in a few work-groups of some launches
// only, hence the large grid and repeated launches. Kept out of the shared CuTe test image: IGC
// limits the named_barrier_init calls per device image.

inline constexpr int exchange_threads = 128; // 8 subgroups
inline constexpr int exchange_rounds = 256;
inline constexpr int exchange_groups = 4096;
inline constexpr int exchange_launches = 16;

template <class...> class SlmExchangeTestName;

void slm_exchange_kernel(int* output) {
  auto* slots = compat::local_mem<int[exchange_threads]>();

  int tid = static_cast<int>(ThreadIdxX());
  int peer = (tid + SUBGROUP_SIZE) % exchange_threads;

  cute::named_barrier_init<1>();

  int mismatches = 0;
  for (int round = 0; round < exchange_rounds; ++round) {
    slots[tid] = round * exchange_threads + tid;
    cute::named_barrier_arrive_and_wait(1, exchange_threads);
    mismatches += slots[peer] != round * exchange_threads + peer;
    cute::named_barrier_arrive_and_wait(1, exchange_threads);
  }
  output[BlockIdxX() * exchange_threads + tid] = mismatches;
}

TEST(Xe_Named_Barrier, arrive_and_wait_orders_slm_across_rounds) {
  constexpr int total_threads = exchange_groups * exchange_threads;
  cutlass::host_vector<int> host_output(total_threads, -1);
  cutlass::device_vector<int> device_output(total_threads, -1);

  for (int launch_idx = 0; launch_idx < exchange_launches; ++launch_idx) {
    launch<slm_exchange_kernel, SlmExchangeTestName<>>(
        launch_policy{
            compat::dim3(exchange_groups), compat::dim3(exchange_threads),
            kernel_properties{sycl_exp::sub_group_size<SUBGROUP_SIZE>}},
        device_output.data());

    compat::wait_and_throw();
    host_output = device_output;

    int failed_threads = 0;
    for (int i = 0; i < total_threads; ++i) {
      failed_threads += host_output[i] != 0;
    }
    EXPECT_EQ(failed_threads, 0) << "launch " << launch_idx;
  }
}
