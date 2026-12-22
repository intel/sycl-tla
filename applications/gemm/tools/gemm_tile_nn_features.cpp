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

// Host-only access to the learned tile selector's inputs (runner/gemm_tile_nn_features.hpp), for
// the training pipeline in tools/gemm_tile_selector/, so the features have one definition:
//
//   gemm_tile_nn_features names            the column names of the rows `features` writes
//   gemm_tile_nn_features features         stdin rows -> "roof_us,<kNumFeatures features>" rows
//   gemm_tile_nn_features predict          stdin rows -> the built-in weights' predicted us per row
//
// A stdin row is "dtype,M,N,K,WGMxWGNxWGKxSGMxSGN,<device facts>" with the device facts in the
// order of tile_solver::DeviceFacts: xe_cores, eus_per_xe_core, llc_bytes, clock_mhz,
// memory_bytes, memory_bus_bits, memory_clock_mhz, dpas_rate (0 = not reported). dtype is a name of
// tile_solver::kDtypeNames. A line whose dtype is not one is skipped (a header); a malformed
// line is an error (exit 1), so the output has one row per input row.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "../runner/gemm_tile_nn.hpp"
#include "../runner/gemm_tile_solver.hpp"

namespace nn = cutlass::benchmark::tile_nn;
namespace ts = cutlass::benchmark::tile_solver;

namespace {

bool parse_row(std::string const& line, nn::Dtype* dt, double* mnk, nn::Tile* tile, nn::DeviceFacts* device,
               bool* is_header) {
  std::stringstream ss(line);
  std::string f[13];
  int count = 0;
  while (count < 13 && std::getline(ss, f[count], ',')) {
    ++count;
  }
  ts::Dtype const d = ts::dtype_of_name(f[0].c_str());
  *is_header = d == ts::Dtype::kCount;
  if (*is_header) {
    return true;
  }
  if (count != 13) {
    return false;
  }
  *dt = nn::Dtype(int(d));
  for (int i = 0; i < 3; ++i) mnk[i] = std::atof(f[1 + i].c_str());
  if (std::sscanf(f[4].c_str(), "%dx%dx%dx%dx%d", &tile->wm, &tile->wn, &tile->wk, &tile->sm, &tile->sn) != 5) {
    return false;
  }
  device->xe_cores = std::atoi(f[5].c_str());
  device->eus_per_xe_core = std::atoi(f[6].c_str());
  device->llc_bytes = std::atof(f[7].c_str());
  device->clock_mhz = std::atof(f[8].c_str());
  device->memory_bytes = std::atof(f[9].c_str());
  device->memory_bus_bits = std::atof(f[10].c_str());
  device->memory_clock_mhz = std::atof(f[11].c_str());
  device->dpas_rate = std::atof(f[12].c_str());
  bool const tile_ok = tile->wm > 0 && tile->wn > 0 && tile->wk > 0 && tile->sm > 0 && tile->sn > 0 &&
                       tile->wm % tile->sm == 0 && tile->wn % tile->sn == 0;
  return mnk[0] > 0 && mnk[1] > 0 && mnk[2] > 0 && tile_ok && nn::usable(*device);
}

}  // namespace

int main(int argc, char** argv) {
  std::string const mode = argc > 1 ? argv[1] : "";
  if (mode == "names") {
    std::printf("roof_us");
    for (char const* name : nn::kFeatureNames) std::printf(",%s", name);
    std::printf("\n");
    return 0;
  }
  if (mode != "features" && mode != "predict") {
    std::fprintf(stderr, "usage: %s names | features | predict  (rows on stdin; see the file comment)\n", argv[0]);
    return 2;
  }
  std::ios::sync_with_stdio(false);
  std::string line;
  long row = 0;
  double f[nn::kNumFeatures];
  while (std::getline(std::cin, line)) {
    ++row;
    nn::Dtype dt = nn::Dtype::bf16;
    double mnk[3];
    nn::Tile tile;
    nn::DeviceFacts device;
    bool header = false;
    if (!parse_row(line, &dt, mnk, &tile, &device, &header)) {
      std::fprintf(stderr, "line %ld: malformed row: %s\n", row, line.c_str());
      return 1;
    }
    if (header) {
      continue;
    }
    if (mode == "predict") {
      std::printf("%.9g\n", nn::predict_us(dt, mnk[0], mnk[1], mnk[2], tile, device));
      continue;
    }
    double const roof = nn::features(dt, mnk[0], mnk[1], mnk[2], tile, device, f);
    std::printf("%.17g", roof);
    for (double v : f) std::printf(",%.17g", v);
    std::printf("\n");
  }
  return 0;
}
