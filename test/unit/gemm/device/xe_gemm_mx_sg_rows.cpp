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


/*! \file
    \brief MX block-scaled GEMM on tiles whose subgroup M is below the 8-row BDPAS atom, with
           more than one subgroup row.

    The MX TiledMma always runs the 8-row block-scaled atom, so subgroup row r of such a tile
    multiplies rows 8r..8r+7 of its work-group's origin, past the tile itself (the next
    work-groups' rows; redundant, but also stored). Its A scales must come from the same rows.
    They once came from rows r * SG_M on, so for M > 8 those redundant rows came out with
    another row's scales and raced with the work-group that owns them. M <= 8 stayed right.

    No shipped 2D-scale-A tile has this shape, so the first tests compile one here
    (GemmMxE2M1_RCR 8x128x256 SG4x16) and launch it through gemm_launch<Config>, outside the
    solver's tile list. The shipped ScalarScaleA tiles of this shape (A's scales loaded as
    scalars from the same m_coord) only take M < 4, where the redundant rows are never stored;
    the last tests check that the new m_coord leaves them right. D is checked against a host
    reference that dequantizes A, B and both scales in fp32.
*/

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "cute/container/array_subbyte.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/float8.h"
#include "cutlass/float_subbyte.h"
#include "cutlass/util/device_memory.h"

#include "gemm/runner/gemm_api.hpp"
#include "gemm/runner/gemm_types.hpp"

namespace {

using cutlass::apps::gemm::GemmLaunchOptions;
using cutlass::apps::gemm::GemmTileOverride;

constexpr int kScaleGroupK = 32;
// gemm_launch() pads a 2D block loaded scale tensor's M (N) extent to ScaleAlignElems
// (gemm_traits.hpp scale_a_pad / scale_b_pad); the ScalarScaleA types do not pad scale A's M.
constexpr int kScaleAlignElems = 4;

enum class Element { E4M3, E5M2, E2M1 };

struct MxType {
  char const *name;
  Element element;
  bool b_column_major;  // B is (N, K) K-contiguous; otherwise (K, N) N-contiguous.
  int scale_a_pad;
};

constexpr MxType kMxE2M1 = {"GemmMxE2M1_RCR", Element::E2M1, true, kScaleAlignElems};
constexpr MxType kMxE4M3Ssa = {"GemmMxE4M3ScalarScaleA_RRR", Element::E4M3, false, 1};
constexpr MxType kMxE5M2Ssa = {"GemmMxE5M2ScalarScaleA_RRR", Element::E5M2, false, 1};
constexpr MxType kMxE2M1Ssa = {"GemmMxE2M1ScalarScaleA_RCR", Element::E2M1, true, 1};

struct Tile {
  int wg_m, wg_n, wg_k, sg_m, sg_n;
};

std::vector<uint8_t> random_bytes(size_t count, uint32_t seed, int lo = 0, int hi = 255) {
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> dist(lo, hi);
  std::vector<uint8_t> v(count);
  for (auto &x : v) {
    x = static_cast<uint8_t>(dist(gen));
  }
  return v;
}

// Random A / B data. fp4: every 4-bit code is a finite e2m1 value. fp8: clearing the top
// exponent bit keeps |x| < 2 and never makes an e4m3 NaN or an e5m2 Inf / NaN.
std::vector<uint8_t> random_data(Element e, size_t elements, uint32_t seed) {
  if (e == Element::E2M1) {
    return random_bytes(elements / 2, seed);
  }
  auto v = random_bytes(elements, seed);
  for (auto &x : v) {
    x &= 0xBF;
  }
  return v;
}

float decode(Element e, std::vector<uint8_t> const &packed, size_t idx) {
  switch (e) {
    case Element::E4M3: return float(cutlass::float_e4m3_t::bitcast(packed[idx]));
    case Element::E5M2: return float(cutlass::float_e5m2_t::bitcast(packed[idx]));
    default: {
      // The same nibble order the mainloop's typed make_gmem_ptr<Element> reads.
      cute::subbyte_iterator<cutlass::float_e2m1_t const> it(packed.data());
      return float((it + idx).operator*().get());
    }
  }
}

// `logical[row * scale_k + kb]` is a flat (row, k-group) layout; gemm_launch() reads the scales
// row-contiguous with the K-groups outermost and the row count padded to `pad`.
std::vector<uint8_t> to_scale_surface(std::vector<uint8_t> const &logical, int rows, int scale_k,
                                      int pad) {
  int const rows_pad = (rows + pad - 1) / pad * pad;
  std::vector<uint8_t> physical(size_t(rows_pad) * scale_k, 0);
  for (int r = 0; r < rows; ++r) {
    for (int kb = 0; kb < scale_k; ++kb) {
      physical[size_t(kb) * rows_pad + r] = logical[size_t(r) * scale_k + kb];
    }
  }
  return physical;
}

// One random scale row per seed, ue8m0 2^-4..2^4 (bias 127): neighboring rows' scales differ,
// so a row that picks up another row's scales comes out visibly wrong.
std::vector<uint8_t> random_scales(int rows, int scale_k, uint32_t seed) {
  std::vector<uint8_t> s(size_t(rows) * scale_k);
  for (int r = 0; r < rows; ++r) {
    auto const row = random_bytes(size_t(scale_k), seed + r, 123, 131);
    std::copy(row.begin(), row.end(), s.begin() + size_t(r) * scale_k);
  }
  return s;
}

float bf16_to_float(uint16_t bits) {
  uint32_t const u = uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

// Launch(a, b, d, scale_a, scale_b, m, n, k, &config) runs the GEMM and returns its status.
template <class Launch>
void expect_matches_host_reference(MxType const &type, int m, int n, int k, Launch const &launch) {
  int const scale_k = (k + kScaleGroupK - 1) / kScaleGroupK;
  auto const a = random_data(type.element, size_t(m) * k, 21);
  auto const b = random_data(type.element, size_t(n) * k, 22);
  auto const sa = random_scales(m, scale_k, 23);
  auto const sb = random_scales(n, scale_k, 1000);
  auto const sa_phys = to_scale_surface(sa, m, scale_k, type.scale_a_pad);
  auto const sb_phys = to_scale_surface(sb, n, scale_k, kScaleAlignElems);

  cutlass::DeviceAllocation<uint8_t> d_a(a.size()), d_b(b.size()), d_sa(sa_phys.size()),
      d_sb(sb_phys.size());
  cutlass::DeviceAllocation<uint16_t> d_d(size_t(m) * n);
  d_a.copy_from_host(a.data());
  d_b.copy_from_host(b.data());
  d_sa.copy_from_host(sa_phys.data());
  d_sb.copy_from_host(sb_phys.data());

  std::string config;
  launch(d_a.get(), d_b.get(), d_d.get(), d_sa.get(), d_sb.get(), m, n, k, &config);
  if (::testing::Test::HasFatalFailure()) {
    return;
  }

  std::vector<uint16_t> out(size_t(m) * n);
  d_d.copy_to_host(out.data());

  // Host reference: dequantize in fp32, A as (M, K), B as (N, K).
  std::vector<float> af(size_t(m) * k), bf(size_t(n) * k);
  for (int mi = 0; mi < m; ++mi) {
    for (int ki = 0; ki < k; ++ki) {
      af[size_t(mi) * k + ki] = decode(type.element, a, size_t(mi) * k + ki) *
                                float(cutlass::float_ue8m0_t::bitcast(sa[size_t(mi) * scale_k + ki / kScaleGroupK]));
    }
  }
  for (int ni = 0; ni < n; ++ni) {
    for (int ki = 0; ki < k; ++ki) {
      size_t const idx = type.b_column_major ? size_t(ni) * k + ki : size_t(ki) * n + ni;
      bf[size_t(ni) * k + ki] = decode(type.element, b, idx) *
                                float(cutlass::float_ue8m0_t::bitcast(sb[size_t(ni) * scale_k + ki / kScaleGroupK]));
    }
  }

  int mismatches = 0, first = -1;
  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      float acc = 0.0f, mag = 0.0f;
      for (int ki = 0; ki < k; ++ki) {
        float const p = af[size_t(mi) * k + ki] * bf[size_t(ni) * k + ki];
        acc += p;
        mag += std::fabs(p);
      }
      float const x = bf16_to_float(out[size_t(mi) * n + ni]);
      // bf16 rounding of D (2^-9) plus fp32 summation-order error, relative to the terms' size.
      if (!(std::fabs(x - acc) <= 0.01f * std::fabs(acc) + 1e-5f * mag + 1e-3f)) {
        if (first < 0) {
          first = mi;
        }
        ++mismatches;
      }
    }
  }
  EXPECT_EQ(mismatches, 0) << config << " MNK=" << m << "x" << n << "x" << k << ": " << mismatches
                           << " of " << out.size() << " elements differ, first at row " << first;
}

// The test-compiled tile: not in gemm_tile_list.hpp, so launched through gemm_launch<Config>.
using MxE2M1Sg4x16 = cutlass::apps::gemm::GemmMxE2M1_RCR<8, 128, 256, 4, 16>;

void expect_sg4x16_matches_host_reference(int m, int n, int k) {
  expect_matches_host_reference(
      kMxE2M1, m, n, k,
      [](void const *a, void const *b, void *d, void const *sa, void const *sb, int lm, int ln,
         int lk, std::string *config) {
        GemmLaunchOptions options;
        options.synchronize = true;
        *config = "GemmMxE2M1_RCR_WG8x128x256_SG4x16x256 (test-compiled)";
        ASSERT_EQ(cutlass::apps::gemm::gemm_launch<MxE2M1Sg4x16>(a, b, d, lm, ln, lk, sa, sb,
                                                                  nullptr, nullptr, options),
                  cutlass::Status::kSuccess)
            << *config << " MNK=" << lm << "x" << ln << "x" << lk;
      });
}

// A shipped ScalarScaleA tile, pinned by name through the launch API.
void expect_shipped_tile_matches_host_reference(MxType const &type, Tile const &t, int m, int n,
                                                int k) {
  bool registered = false;
  for (auto const &name : cutlass::apps::gemm::gemm_types()) {
    registered |= (name == type.name);
  }
  if (!registered) {
    GTEST_SKIP() << type.name << " is not compiled into this build";
  }
  expect_matches_host_reference(
      type, m, n, k,
      [&](void const *a, void const *b, void *d, void const *sa, void const *sb, int lm, int ln,
          int lk, std::string *config) {
        GemmLaunchOptions options;
        options.synchronize = true;
        options.tile.wg_m = t.wg_m; options.tile.wg_n = t.wg_n; options.tile.wg_k = t.wg_k;
        options.tile.sg_m = t.sg_m; options.tile.sg_n = t.sg_n;
        options.tile.group_size = kScaleGroupK;
        ASSERT_EQ(cutlass::apps::gemm::gemm_launch(type.name, a, b, d, lm, ln, lk, sa, sb, nullptr,
                                                    nullptr, options, config),
                  cutlass::Status::kSuccess)
            << type.name << " MNK=" << lm << "x" << ln << "x" << lk;
        // The tile must be the one requested, not gemm_launch()'s silent fallback to the type's
        // default tile for a tile nothing compiled matches.
        std::string const want = "_WG" + std::to_string(t.wg_m) + "x" + std::to_string(t.wg_n) +
                                 "x" + std::to_string(t.wg_k) + "_SG" + std::to_string(t.sg_m) +
                                 "x" + std::to_string(t.sg_n) + "x" + std::to_string(t.wg_k);
        ASSERT_NE(config->find(want), std::string::npos) << *config << " is not tile " << want;
      });
}

// The ScalarScaleA types take only M < 4 (can_implement).
void expect_shipped_tile_matches_host_reference_over_m(MxType const &type, Tile const &t) {
  for (int m : {1, 2, 3}) {
    expect_shipped_tile_matches_host_reference(type, t, m, 256, 1024);
  }
}

}  // namespace

// M <= 8 is one work-group along M (right even on the old code); M > 8 has more, M = 12 a
// ragged one.
TEST(XE_Device_Gemm_MxE2M1_SG4x16, scales_follow_mma_rows_one_work_group) {
  expect_sg4x16_matches_host_reference(4, 128, 1024);
  expect_sg4x16_matches_host_reference(8, 128, 1024);
}

TEST(XE_Device_Gemm_MxE2M1_SG4x16, scales_follow_mma_rows_several_work_groups) {
  expect_sg4x16_matches_host_reference(12, 144, 1056);
  expect_sg4x16_matches_host_reference(16, 128, 1024);
  expect_sg4x16_matches_host_reference(32, 256, 2048);
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e4m3_wg8x256x64_sg4x16) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE4M3Ssa, {8, 256, 64, 4, 16});
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e4m3_wg4x32x256_sg1x16) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE4M3Ssa, {4, 32, 256, 1, 16});
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e5m2_wg8x256x64_sg4x16) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE5M2Ssa, {8, 256, 64, 4, 16});
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e5m2_wg4x32x256_sg1x16) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE5M2Ssa, {4, 32, 256, 1, 16});
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e2m1_wg2x64x256_sg1x32) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE2M1Ssa, {2, 64, 256, 1, 32});
}

TEST(XE_Device_Gemm_MxScalarScaleA_SubAtomSG, e2m1_wg4x64x512_sg1x16) {
  expect_shipped_tile_matches_host_reference_over_m(kMxE2M1Ssa, {4, 64, 512, 1, 16});
}
