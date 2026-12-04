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

#include "xe_gemm_common.hpp"

void run_upconversion_cases(sycl::queue &Q, int m, int n, int k, int iterations, int verify)
{
  test_case<uint4_t, uint4_t, uint32_t, 'R', 'C'>(Q, m, n, k, iterations, verify);
  test_case<uint4_t, uint4_t, uint32_t, 'R', 'R'>(Q, m, n, k, iterations, verify);

  // Upconversion cases
  test_case<half_t, float_e5m2_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, float_e5m2_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, float_e4m3_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, float_e4m3_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, float_e2m1_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, float_e2m1_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, uint8_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, uint8_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, int8_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, int8_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, uint4_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, uint4_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<half_t, int4_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<half_t, int4_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, float_e5m2_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, float_e5m2_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, float_e4m3_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, float_e4m3_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, float_e2m1_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, float_e2m1_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, uint8_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, uint8_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, int8_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, int8_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, uint4_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, uint4_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);

  test_case<bfloat16_t, int4_t, float, 'R', 'R'>(Q, m, n, k, iterations, verify);
  test_case<bfloat16_t, int4_t, float, 'R', 'C'>(Q, m, n, k, iterations, verify);
}