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

// Xe3 (CRI): block 2D payloads and the raw block 2D messages, the NVFP4 primitives and the bdpas
// on them, the bf16 rounding of the 2D bf16 store, and the subgroup lane-pair transpose.

#include <cute/tensor.hpp>
#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/arch/nvfp4_xe35.hpp>
#include <cute/arch/reorder_xe.hpp>
#include <cute/util/xe_2d_payload.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/xe_bdpas.hpp"
#include "cutlass_unit_test.h"
#include "utils.hpp"

using namespace cute;
using namespace cutlass;
using namespace compat::experimental;
using namespace cute::intel;

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class... Ts>
class Block2DKernelName;

namespace {

constexpr int kSg = 16;

// A 64-byte aligned device buffer of `n` values of T, so a payload's base is legal.
template <class T>
struct AlignedBuffer {
  AlignedBuffer(size_t n, T fill) : host(n, fill), dev(host) {}
  T *data() { return dev.data(); }
  void to_device() { dev = host; }
  void to_host() { host = dev; }
  explicit AlignedBuffer(std::vector<T> const &v) : AlignedBuffer(v.size(), T(0)) {
    std::copy(v.begin(), v.end(), host.data());
    to_device();
  }
  std::vector<T> download() {
    to_host();
    return std::vector<T>(host.data(), host.data() + host.size());
  }
  cutlass::host_vector<T> host;
  cutlass::device_vector<T> dev;
};

auto one_subgroup() {
  return launch_policy{compat::dim3(1), compat::dim3(kSg),
                       kernel_properties{sycl_exp::sub_group_size<kSg>}};
}

CUTE_DEVICE int lane_id() {
  return static_cast<int>(sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id());
}

// A register block of N dwords per lane <-> its image in memory: dword w of lane n at
// [w * 16 + n], so byte o of the image is byte o of the register block (GRF o / 64).
template <class V>
CUTE_DEVICE void store_grfs(V const &v, uint32_t *out) {
  constexpr int N = sizeof(V) / 4;
  const int lane = lane_id();
  CUTE_UNROLL
  for (int w = 0; w < N; ++w) out[w * kSg + lane] = v[w];
}

template <class V>
CUTE_DEVICE void load_grfs(V &v, uint32_t const *in) {
  constexpr int N = sizeof(V) / 4;
  const int lane = lane_id();
  CUTE_UNROLL
  for (int w = 0; w < N; ++w) v[w] = in[w * kSg + lane];
}

CUTE_DEVICE void store_acc(intel::float8 const &acc, float *out) {
  const int lane = lane_id();
  CUTE_UNROLL
  for (int r = 0; r < 8; ++r) out[r * kSg + lane] = acc[r];
}

CUTE_DEVICE void load_acc(intel::float8 &acc, float const *in) {
  const int lane = lane_id();
  CUTE_UNROLL
  for (int r = 0; r < 8; ++r) acc[r] = in[r * kSg + lane];
}

uint8_t image_byte(std::vector<uint32_t> const &img, int o) {
  return static_cast<uint8_t>(img[o / 4] >> (8 * (o % 4)));
}

void set_image_byte(std::vector<uint32_t> &img, int o, uint8_t v) {
  uint32_t &w = img[o / 4];
  w = (w & ~(0xffu << (8 * (o % 4)))) | (uint32_t(v) << (8 * (o % 4)));
}

float bits_to_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t float_to_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

float bf16_bits_to_float(uint16_t bits) { return bits_to_float(uint32_t(bits) << 16); }

// Round-to-nearest-even fp32 -> bf16 bits on the host.
uint16_t host_bf16_rne(float f) {
  uint32_t u = float_to_bits(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

// ---------------------------------------------------------------------------------------
// d32 load / store

template <int DX, int DY>
void copy_tile_kernel(float const *src, float *dst, int rows, int pitch_floats) {
  Block2D in, out;
  in.init(src, pitch_floats * 4, rows, pitch_floats * 4, 16, 8, 1);
  out.init(dst, pitch_floats * 4, rows, pitch_floats * 4, 16, 8, 1);
  in.set_xy(DX, DY);
  out.set_xy(DX, DY);
  intel::float8 tile;
  block_2d_load_d32<16, 8>(in, tile);
  block_2d_store_d32_16x8(out, tile);
}

// The same tile through the static offsets: the payloads at (X0, Y0), the messages at + (DX, DY),
// with a prefetch of the tile first.
template <int X0, int Y0, int DX, int DY>
void copy_tile_static_offsets_kernel(float const *src, float *dst, int rows, int pitch_floats) {
  Block2D in, out;
  in.init(src, pitch_floats * 4, rows, pitch_floats * 4, 16, 8, 1);
  out.init(dst, pitch_floats * 4, rows, pitch_floats * 4, 16, 8, 1);
  in.set_xy(X0, Y0);
  out.set_xy(X0, Y0);
  block_2d_prefetch<32, 16, 8, DX, DY>(in);
  intel::float8 tile;
  block_2d_load_d32<16, 8, DX, DY>(in, tile);
  block_2d_store_d32_16x8<DX, DY>(out, tile);
}

template <class Launch>
void check_copy_tile(int tx, int ty, Launch &&launch_kernel) {
  constexpr int rows = 32, pitch = 64;
  AlignedBuffer<float> src(rows * pitch, 0.f), dst(rows * pitch, -1.f);
  for (int i = 0; i < rows * pitch; ++i) src.host[i] = float(i);
  src.to_device();
  launch_kernel(src.data(), dst.data(), rows, pitch);
  compat::wait_and_throw();
  dst.to_host();
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < pitch; ++c) {
      const bool in_tile = r >= ty && r < ty + 8 && c >= tx && c < tx + 16;
      EXPECT_EQ(dst.host[r * pitch + c], in_tile ? src.host[r * pitch + c] : -1.f) << r << "," << c;
    }
  }
}

template <int DX, int DY>
void test_copy_tile() {
  check_copy_tile(DX, DY, [](auto... args) {
    launch<copy_tile_kernel<DX, DY>, Block2DKernelName<C<DX>, C<DY>>>(one_subgroup(), args...);
  });
}

template <int X0, int Y0, int DX, int DY>
void test_copy_tile_static_offsets() {
  check_copy_tile(X0 + DX, Y0 + DY, [](auto... args) {
    launch<copy_tile_static_offsets_kernel<X0, Y0, DX, DY>,
           Block2DKernelName<C<X0>, C<Y0>, C<DX>, C<DY>>>(one_subgroup(), args...);
  });
}

// ---------------------------------------------------------------------------------------
// bf16 store (round to nearest even)

template <int X0, int Y0, int DX, int DY>
void bf16_store_kernel(float const *src, uint16_t *dst, int rows, int pitch_elems) {
  Block2D in, out;
  in.init(src, pitch_elems * 4, rows, pitch_elems * 4, 16, 8, 1);
  out.init(dst, pitch_elems * 2, rows, pitch_elems * 2, 16, 8, 1);
  in.set_xy(X0 + DX, Y0 + DY);
  out.set_xy(X0, Y0);
  intel::float8 tile;
  block_2d_load_d32<16, 8>(in, tile);
  block_2d_store_bf16_16x8<DX, DY>(out, tile);
}

// fp32 values whose bf16 rounding is a tie (the low 16 bits are 0x8000): round to nearest even
// keeps an even bf16 and rounds an odd one up, the half-ulp add rounds both up.
constexpr uint32_t kBf16Ties[] = {0x3f808000u, 0x3f818000u, 0xbf808000u, 0xc0418000u,
                                  0x40008000u, 0x00018000u};

template <int X0, int Y0, int DX, int DY>
void test_bf16_store() {
  constexpr int rows = 24, pitch = 64;
  AlignedBuffer<float> src(rows * pitch, 0.f);
  AlignedBuffer<uint16_t> dst(rows * pitch, 0xdead);
  for (int i = 0; i < rows * pitch; ++i) {
    src.host[i] = 1.0f + float(i % 977) * 0.001234f - 0.37f * float(i % 5);
    if (i % 7 == 0) src.host[i] = bits_to_float(kBf16Ties[(i / 7) % 6]);
  }
  src.to_device();
  launch<bf16_store_kernel<X0, Y0, DX, DY>, Block2DKernelName<C<X0>, C<Y0>, C<DX>, C<DY>, int>>(
      one_subgroup(), src.data(), dst.data(), rows, pitch);
  compat::wait_and_throw();
  dst.to_host();
  const int tx = X0 + DX, ty = Y0 + DY;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < pitch; ++c) {
      const bool in_tile = r >= ty && r < ty + 8 && c >= tx && c < tx + 16;
      const uint16_t want = in_tile ? host_bf16_rne(src.host[r * pitch + c]) : uint16_t(0xdead);
      EXPECT_EQ(dst.host[r * pitch + c], want) << r << "," << c;
    }
  }
}

// ---------------------------------------------------------------------------------------
// d16 / d8 loads and prefetches: two loads of each, the payload moved by add_y in between.

constexpr int kD16Rows = 64, kD16Pitch = 64;   // elements
constexpr int kD16X = 4, kD16Y = 2, kD16DX = 16, kD16DY = 4, kD16AddY = 16;

void d16_load_kernel(uint16_t const *src, uint32_t *out) {
  Block2D p, pf;
  p.init(src, kD16Pitch * 2, kD16Rows, kD16Pitch * 2, 16, 8, 2);
  pf.init(src, kD16Pitch * 2, kD16Rows, kD16Pitch * 2, 32, 8, 1);
  p.set_xy(kD16X, kD16Y);
  pf.set_xy(kD16X, kD16Y);
  block_2d_prefetch<16, 32, 8, kD16DX, kD16DY>(pf);
  vector_t<uint32_t, 8> first, second;
  block_2d_load_d16<2, 8, kD16DX, kD16DY>(p, first);
  p.add_y(kD16AddY);
  block_2d_load_d16<2, 8, kD16DX, kD16DY>(p, second);
  store_grfs(first, out);
  store_grfs(second, out + 8 * kSg);
}

constexpr int kD8Rows = 48, kD8Pitch = 128;   // bytes
constexpr int kD8X = 0, kD8Y = 2, kD8DX = 64, kD8DY = 8, kD8AddY = 16;
constexpr int kD8WideY = 5, kD8WideDY = 4;

uint8_t d8_value(int r, int c) { return static_cast<uint8_t>((r * 131 + c * 7 + 3) ^ (r >> 2)); }

void d8_load_kernel(uint8_t const *src, uint32_t *out) {
  Block2D p, wide;
  p.init(src, kD8Pitch, kD8Rows, kD8Pitch, 32, 8, 2);
  wide.init(src, kD8Pitch, kD8Rows, kD8Pitch, 64, 4, 1);
  p.set_xy(kD8X, kD8Y);
  wide.set_xy(0, kD8WideY);
  block_2d_prefetch<8, 64, 4, 0, kD8WideDY>(wide);
  vector_t<uint32_t, 8> first, second;
  vector_t<uint32_t, 4> one;
  block_2d_load_d8<2, 32, 8, kD8DX, kD8DY>(p, first);
  p.add_y(kD8AddY);
  block_2d_load_d8<2, 32, 8, kD8DX, kD8DY>(p, second);
  block_2d_load_d8<1, 64, 4, 0, kD8WideDY>(wide, one);
  store_grfs(first, out);
  store_grfs(second, out + 8 * kSg);
  store_grfs(one, out + 16 * kSg);
}

// ---------------------------------------------------------------------------------------
// Unaligned base, lane-pair transpose

void unaligned_load_kernel(float const *src, float *dst, int rows, int pitch_floats) {
  // src is only 4-byte aligned: element 1 of a 64-byte aligned buffer.
  int *p = block_2d_payload_unaligned(src, pitch_floats * 4 - 4, rows, pitch_floats * 4, 4, 16, 2);
  Block2D b;
  b.payload = p;
  vector_t<float, 2> rows2;
  block_2d_load_d32<16, 2>(b, rows2);
  const int lane = lane_id();
  dst[lane] = rows2[0];
  dst[16 + lane] = rows2[1];
}

template <class T>
void pair_transpose_kernel(T *out) {
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = lane_id();
  T x[2] = {T(100 + 2 * lane), T(101 + 2 * lane)};
  cute::subgroup_lane_pair_transpose(sg, x);
  out[2 * lane] = x[0];
  out[2 * lane + 1] = x[1];
}

template <class T>
void test_pair_transpose() {
  AlignedBuffer<T> out(2 * kSg, T(0));
  launch<pair_transpose_kernel<T>, Block2DKernelName<char, T>>(one_subgroup(), out.data());
  compat::wait_and_throw();
  out.to_host();
  for (int lane = 0; lane < kSg; ++lane) {
    // value s of lane 2a + b is value b of lane 2a + s, and lane l's values are 100 + 2l + {0, 1}.
    const int a = lane / 2, b = lane % 2;
    for (int s = 0; s < 2; ++s) {
      EXPECT_EQ(out.host[2 * lane + s], T(100 + 2 * (2 * a + s) + b)) << lane << "," << s;
    }
  }
}

// ---------------------------------------------------------------------------------------
// NVFP4 host reference

double e2m1_value(int code) {
  static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return (code & 8 ? -1.0 : 1.0) * mag[code & 7];
}

double e4m3_value(uint8_t code) {
  const int e = (code >> 3) & 0xf, m = code & 7;
  const double mag = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
  return code & 0x80 ? -mag : mag;
}

// Round to nearest even E4M3 (finite, |v| <= 448 here): the nearest of the 127 magnitudes, the
// even code on a tie.
uint8_t e4m3_rne(double v) {
  const double a = std::fabs(v);
  int best = 0;
  for (int code = 1; code <= 0x7e; ++code) {
    const double d = std::fabs(e4m3_value(uint8_t(code)) - a);
    const double db = std::fabs(e4m3_value(uint8_t(best)) - a);
    if (d < db || (d == db && (code & 1) == 0 && (best & 1) == 1)) best = code;
  }
  return static_cast<uint8_t>(best | (std::signbit(v) ? 0x80 : 0));
}

uint16_t half_bits(double v) {
  return sycl::bit_cast<uint16_t>(sycl::half(static_cast<float>(v)));
}

// The UE8M0 exponent of an atom's two block scales: the smallest k >= -15 with
// 448 * 2^k >= 6 * max(s0, s1).
int atom_exponent(double s0, double s1) {
  const double mx = std::max(s0, s1);
  int k = -15;
  while (448.0 * std::ldexp(1.0, k) < 6.0 * mx) ++k;
  return k;
}

// Nibble k (0..63) of a column's 64-k packed atom: dword k / 8, low nibble = even k.
int packed_nibble(std::vector<uint32_t> const &raw, int n, int k) {
  return static_cast<int>((raw[(k / 8) * kSg + n] >> (4 * (k % 8))) & 0xfu);
}

// The test atom: column n's k-th code is (k + 3 n) mod 16, so every 16-block holds all 16 codes.
std::vector<uint32_t> make_packed_atom() {
  std::vector<uint32_t> raw(8 * kSg, 0);
  for (int n = 0; n < kSg; ++n) {
    for (int k = 0; k < 64; ++k) {
      raw[(k / 8) * kSg + n] |= uint32_t((k + 3 * n) % 16) << (4 * (k % 8));
    }
  }
  return raw;
}

// Scale dwords: GRF 0 is filler the primitives must not read, GRF 1 lane n holds the four E4M3
// scales of column n's 16-blocks. Launch `round` of 4 walks all 127 finite scale codes.
std::vector<uint32_t> make_scales(int round) {
  std::vector<uint32_t> sc(2 * kSg, 0xffffffffu);
  for (int n = 0; n < kSg; ++n) {
    uint32_t dw = 0;
    for (int b = 0; b < 4; ++b) {
      const int idx = round * 64 + b * kSg + n;
      dw |= uint32_t((idx * 37) % 127) << (8 * b);
    }
    sc[kSg + n] = dw;
  }
  if (round == 0) sc[kSg + kSg - 1] &= 0x0000ffffu;   // lane 15: atom 1 has two zero scales
  return sc;
}

uint8_t scale_code(std::vector<uint32_t> const &sc, int n, int b) {
  return static_cast<uint8_t>(sc[kSg + n] >> (8 * b));
}

// acc_in + sum_k A[r][k] * B[k][n] * 2^(sfa[r] - 127) * 2^(sfb[n] - 127), and the sum of the
// terms' magnitudes for the tolerance.
template <class AValue, class BValue>
void check_bdpas(std::vector<float> const &got, std::vector<float> const &acc_in, int depth,
                 AValue &&a_value, BValue &&b_value, std::vector<int> const &sfa,
                 std::vector<int> const &sfb, char const *what) {
  for (int r = 0; r < 8; ++r) {
    for (int n = 0; n < kSg; ++n) {
      const double scale = std::ldexp(1.0, sfa[r] - 127) * std::ldexp(1.0, sfb[n] - 127);
      double ref = acc_in[r * kSg + n], mag = std::fabs(ref);
      for (int k = 0; k < depth; ++k) {
        const double t = a_value(r, k) * b_value(k, n) * scale;
        ref += t;
        mag += std::fabs(t);
      }
      EXPECT_NEAR(got[r * kSg + n], ref, 1e-5 * mag + 1e-30) << what << " row " << r << " col " << n;
    }
  }
}

std::vector<float> make_acc_in() {
  std::vector<float> acc(8 * kSg);
  for (int r = 0; r < 8; ++r)
    for (int n = 0; n < kSg; ++n) acc[r * kSg + n] = 0.25f * float(r - n);
  return acc;
}

// ---------------------------------------------------------------------------------------
// NVFP4 -> E4M3 bdpas B operand, and the E4M3 bdpas on it

// Atom KK of the test: its A atom sits at register byte kE4m3OffA[KK] of a 2-atom A block, its
// row scales at byte kE4m3OffSA[KK] of the A-scale register, its column exponents at byte
// kE4m3OffSB[KK] of the B-scale register.
constexpr int kE4m3OffA[2] = {256, 0};
constexpr int kE4m3OffSA[2] = {8, 40};
constexpr int kE4m3OffSB[2] = {16, 48};

void nvfp4_e4m3_kernel(uint32_t const *raw_in, uint32_t const *sc_in, uint32_t const *a_in,
                       uint32_t const *sa_in, float const *acc_in, uint32_t *bop_out,
                       uint32_t *kd_out, uint32_t *sfb_out, float *acc_out) {
  const int lane = lane_id();
  const uint32_t lut = nvfp4_e2m1_fp16x2_lut_entry(lane);
  vector_t<uint32_t, 8> raw, a;
  vector_t<uint32_t, 2> sv;
  vector_t<uint32_t, 1> sa;
  load_grfs(raw, raw_in);
  load_grfs(sv, sc_in);
  load_grfs(a, a_in);
  load_grfs(sa, sa_in);
  vector_t<uint32_t, 1> sfb;
  sfb[0] = 0;
  cute::for_each(cute::make_seq<2>{}, [&](auto kk) {
    constexpr int KK = decltype(kk)::value;
    intel::uint2 ch;
    uint32_t kd;
    nvfp4_atom_scales<1, 2 * KK>(sv, ch, kd);
    kd_out[KK * kSg + lane] = kd;
    nvfp4_pack_exponents<kE4m3OffSB[KK]>(sfb, kd);
    intel::uint8 bop = nvfp4_to_e4m3_atom<KK>(raw, ch, lut);
    store_grfs(bop, bop_out + KK * 8 * kSg);
    intel::float8 acc;
    load_acc(acc, acc_in);
    cutlass::apps::bdpas<float_e4m3_t, kE4m3OffA[KK], kE4m3OffSA[KK], kE4m3OffSB[KK]>(acc, a, bop, sa, sfb);
    store_acc(acc, acc_out + KK * 8 * kSg);
  });
  store_grfs(sfb, sfb_out);
}

void test_nvfp4_e4m3(int round) {
  const std::vector<uint32_t> raw = make_packed_atom(), sc = make_scales(round);
  // A: E4M3 codes with exponent fields 4..11 and either sign; row scales 2^-3 .. 2^4.
  std::vector<uint32_t> a(8 * kSg, 0), sa(kSg, 0x7f7f7f7fu);
  for (int o = 0; o < 512; ++o) {
    const int code = 0x20 + (o * 29 + round * 7) % 0x40;
    set_image_byte(a, o, static_cast<uint8_t>(code | (o % 3 == 0 ? 0x80 : 0)));
  }
  for (int o = 0; o < 64; ++o) set_image_byte(sa, o, static_cast<uint8_t>(124 + (o * 5 + round) % 8));
  const std::vector<float> acc_in = make_acc_in();

  AlignedBuffer<uint32_t> d_raw(raw), d_sc(sc), d_a(a), d_sa(sa);
  AlignedBuffer<float> d_acc_in(acc_in), d_acc(2 * 8 * kSg, 0.f);
  AlignedBuffer<uint32_t> d_bop(2 * 8 * kSg, 0), d_kd(2 * kSg, 0), d_sfb(kSg, 0);

  launch<nvfp4_e4m3_kernel, Block2DKernelName<float_e4m3_t>>(
      one_subgroup(), d_raw.data(), d_sc.data(), d_a.data(), d_sa.data(), d_acc_in.data(),
      d_bop.data(), d_kd.data(), d_sfb.data(), d_acc.data());
  compat::wait_and_throw();
  const std::vector<uint32_t> bop = d_bop.download(), kd_got = d_kd.download(), sfb = d_sfb.download();
  const std::vector<float> acc = d_acc.download();

  for (int kk = 0; kk < 2; ++kk) {
    std::vector<int> kd(kSg);
    std::vector<uint32_t> want_b(8 * kSg, 0);
    for (int n = 0; n < kSg; ++n) {
      const double s0 = e4m3_value(scale_code(sc, n, 2 * kk));
      const double s1 = e4m3_value(scale_code(sc, n, 2 * kk + 1));
      const int k = atom_exponent(s0, s1);
      kd[n] = k + 127;
      EXPECT_EQ(int(kd_got[kk * kSg + n]), kd[n]) << "exponent, atom " << kk << " col " << n;
      EXPECT_EQ(int(image_byte(sfb, kE4m3OffSB[kk] + n)), kd[n]) << "packed exponent, atom " << kk;
      for (int kl = 0; kl < 32; ++kl) {
        const double c = std::ldexp(kl < 16 ? s0 : s1, -k);
        const double v = c * e2m1_value(packed_nibble(raw, n, 32 * kk + kl));
        // GRF kl / 4, lane n, byte kl % 4.
        set_image_byte(want_b, (kl / 4) * 64 + 4 * n + kl % 4, e4m3_rne(v));
      }
    }
    const std::vector<uint32_t> got_b(bop.begin() + kk * 8 * kSg, bop.begin() + (kk + 1) * 8 * kSg);
    for (int o = 0; o < 512; ++o) {
      ASSERT_EQ(int(image_byte(got_b, o)), int(image_byte(want_b, o)))
          << "E4M3 B operand, atom " << kk << " GRF " << o / 64 << " lane " << (o % 64) / 4
          << " byte " << o % 4;
    }
    std::vector<int> sfa_rows(8);
    for (int r = 0; r < 8; ++r) sfa_rows[r] = image_byte(sa, kE4m3OffSA[kk] + r);
    const std::vector<float> got(acc.begin() + kk * 8 * kSg, acc.begin() + (kk + 1) * 8 * kSg);
    check_bdpas(got, acc_in, 32,
        [&](int r, int k) { return e4m3_value(image_byte(a, kE4m3OffA[kk] + 32 * r + k)); },
        [&](int k, int n) { return e4m3_value(image_byte(want_b, (k / 4) * 64 + 4 * n + k % 4)); },
        sfa_rows, kd, "E4M3 bdpas");
  }
}

// ---------------------------------------------------------------------------------------
// NVFP4 -> BF16 DPAS B operand, and the BF16 bdpas on it

// 16-block J of the test atom: its A atom starts at GRF J of an 8-GRF A block, its column
// scales at byte 16 J of the B-scale register.
void nvfp4_bf16_kernel(uint32_t const *raw_in, uint32_t const *sc_in, uint32_t const *a_in,
                       uint32_t const *sfa_in, uint32_t const *sf_in, float const *acc_in,
                       uint32_t *chf_out, uint32_t *b_out, float *acc_out) {
  const int lane = lane_id();
  const uint32_t lut = nvfp4_e2m1_fp16x2_lut_entry(lane);
  vector_t<uint32_t, 8> raw, a;
  vector_t<uint32_t, 2> sv;
  vector_t<uint32_t, 1> sf;
  load_grfs(raw, raw_in);
  load_grfs(sv, sc_in);
  load_grfs(a, a_in);
  load_grfs(sf, sf_in);
  const uint32_t sfa = sfa_in[lane];
  cute::for_each(cute::make_seq<4>{}, [&](auto j) {
    constexpr int J = decltype(j)::value;
    const uint32_t chf = nvfp4_e4m3_scales_to_fp16<1, J, true>(sv);
    chf_out[J * kSg + lane] = chf;
    intel::uint8 b;
    nvfp4_to_bf16_atom<2 * J>(b, raw, lut, chf);
    store_grfs(b, b_out + J * 8 * kSg);
    intel::float8 acc;
    load_acc(acc, acc_in);
    cutlass::apps::bdpas<bfloat16_t, 64 * J, 0, 16 * J>(acc, a, b, sfa, sf);
    store_acc(acc, acc_out + J * 8 * kSg);
  });
}

void test_nvfp4_bf16(int round) {
  const std::vector<uint32_t> raw = make_packed_atom(), sc = make_scales(round);
  // A: bf16 with 8 significant bits in [1, 2^8), either sign (so no product with the smallest B,
  // 2^-122, leaves the fp32 normals). Row scales 2^110 .. 2^113 undo the conversion's 2^-112 (and
  // scale); column scales 2^-2 .. 2^1.
  std::vector<uint32_t> a(8 * kSg, 0), sfa(kSg, 0), sf(kSg, 0);
  for (int e = 0; e < 256; ++e) {
    const uint16_t bits = static_cast<uint16_t>(((127 + (e * 3 + round) % 8) << 7) |
                                                ((e * 53) & 0x7f) | (e % 5 == 0 ? 0x8000 : 0));
    set_image_byte(a, 2 * e, static_cast<uint8_t>(bits));
    set_image_byte(a, 2 * e + 1, static_cast<uint8_t>(bits >> 8));
  }
  for (int o = 0; o < 64; ++o) {
    set_image_byte(sfa, o, static_cast<uint8_t>(237 + (o * 3 + round) % 4));
    set_image_byte(sf, o, static_cast<uint8_t>(125 + (o * 7 + round) % 4));
  }
  const std::vector<float> acc_in = make_acc_in();

  AlignedBuffer<uint32_t> d_raw(raw), d_sc(sc), d_a(a), d_sfa(sfa), d_sf(sf);
  AlignedBuffer<float> d_acc_in(acc_in), d_acc(4 * 8 * kSg, 0.f);
  AlignedBuffer<uint32_t> d_chf(4 * kSg, 0), d_b(4 * 8 * kSg, 0);

  launch<nvfp4_bf16_kernel, Block2DKernelName<bfloat16_t>>(
      one_subgroup(), d_raw.data(), d_sc.data(), d_a.data(), d_sfa.data(), d_sf.data(),
      d_acc_in.data(), d_chf.data(), d_b.data(), d_acc.data());
  compat::wait_and_throw();
  const std::vector<uint32_t> chf = d_chf.download(), b_img = d_b.download();
  const std::vector<float> acc = d_acc.download();

  std::vector<int> sfa_rows(8);
  for (int r = 0; r < 8; ++r) sfa_rows[r] = image_byte(sfa, r);
  for (int j = 0; j < 4; ++j) {
    std::vector<uint32_t> want_b(8 * kSg, 0);
    std::vector<int> sfb(kSg);
    for (int n = 0; n < kSg; ++n) {
      const double s = e4m3_value(scale_code(sc, n, j));
      const uint32_t h = half_bits(s);
      EXPECT_EQ(chf[j * kSg + n], h | (h << 16)) << "fp16 scale, block " << j << " col " << n;
      sfb[n] = image_byte(sf, 16 * j + n);
      for (int kl = 0; kl < 16; ++kl) {
        // The bf16 2^112 times smaller than s * e2m1: exact, a normal fp32.
        const double v = s * e2m1_value(packed_nibble(raw, n, 16 * j + kl));
        const uint16_t bits = static_cast<uint16_t>(float_to_bits(float(std::ldexp(v, -112))) >> 16);
        // GRF kl / 2, lane n, half kl % 2.
        const int o = (kl / 2) * 64 + 4 * n + 2 * (kl % 2);
        set_image_byte(want_b, o, static_cast<uint8_t>(bits));
        set_image_byte(want_b, o + 1, static_cast<uint8_t>(bits >> 8));
      }
    }
    const std::vector<uint32_t> got_b(b_img.begin() + j * 8 * kSg, b_img.begin() + (j + 1) * 8 * kSg);
    for (int o = 0; o < 512; ++o) {
      ASSERT_EQ(int(image_byte(got_b, o)), int(image_byte(want_b, o)))
          << "BF16 B operand, block " << j << " GRF " << o / 64 << " lane " << (o % 64) / 4
          << " byte " << o % 4;
    }
    auto bf16_at = [](std::vector<uint32_t> const &img, int o) {
      return double(bf16_bits_to_float(uint16_t(image_byte(img, o) | (image_byte(img, o + 1) << 8))));
    };
    const std::vector<float> got(acc.begin() + j * 8 * kSg, acc.begin() + (j + 1) * 8 * kSg);
    check_bdpas(got, acc_in, 16,
        [&](int r, int k) { return bf16_at(a, 64 * j + 32 * r + 2 * k); },
        [&](int k, int n) { return bf16_at(want_b, (k / 2) * 64 + 4 * n + 2 * (k % 2)); },
        sfa_rows, sfb, "BF16 bdpas");
  }
}

} // namespace

TEST(XE35_CuTe_Xe, Block2D_load_store_d32) {
  test_copy_tile<0, 0>();
  test_copy_tile<16, 8>();
  test_copy_tile<32, 16>();
}

TEST(XE35_CuTe_Xe, Block2D_d32_static_offsets_and_prefetch) {
  test_copy_tile_static_offsets<0, 0, 16, 8>();
  test_copy_tile_static_offsets<16, 4, 32, 16>();
}

TEST(XE35_CuTe_Xe, Block2D_store_bf16_rounds_to_nearest_even) {
  test_bf16_store<0, 0, 0, 0>();
  test_bf16_store<16, 8, 0, 0>();
  test_bf16_store<0, 4, 32, 8>();
}

TEST(XE35_CuTe_Xe, Block2D_load_d16_static_offsets_and_add_y) {
  AlignedBuffer<uint16_t> src(kD16Rows * kD16Pitch, 0);
  for (int i = 0; i < kD16Rows * kD16Pitch; ++i) src.host[i] = uint16_t(i);
  src.to_device();
  AlignedBuffer<uint32_t> out(16 * kSg, 0);
  launch<d16_load_kernel, Block2DKernelName<uint16_t>>(one_subgroup(), src.data(), out.data());
  compat::wait_and_throw();
  const std::vector<uint32_t> img = out.download();
  for (int load = 0; load < 2; ++load) {
    for (int b = 0; b < 2; ++b) {
      for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 16; ++c) {
          // Block b in its own 4 GRFs, row r at bytes 32 r.
          const int o = load * 512 + b * 256 + r * 32 + 2 * c;
          const int got = image_byte(img, o) | (image_byte(img, o + 1) << 8);
          const int row = kD16Y + kD16DY + load * kD16AddY + r;
          const int col = kD16X + kD16DX + 16 * b + c;
          EXPECT_EQ(got, row * kD16Pitch + col) << "load " << load << " block " << b << " " << r << "," << c;
        }
      }
    }
  }
}

TEST(XE35_CuTe_Xe, Block2D_load_d8_static_offsets_and_add_y) {
  AlignedBuffer<uint8_t> src(kD8Rows * kD8Pitch, 0);
  for (int r = 0; r < kD8Rows; ++r)
    for (int c = 0; c < kD8Pitch; ++c) src.host[r * kD8Pitch + c] = d8_value(r, c);
  src.to_device();
  AlignedBuffer<uint32_t> out(20 * kSg, 0);
  launch<d8_load_kernel, Block2DKernelName<uint8_t>>(one_subgroup(), src.data(), out.data());
  compat::wait_and_throw();
  const std::vector<uint32_t> img = out.download();
  for (int load = 0; load < 2; ++load) {
    for (int b = 0; b < 2; ++b) {
      for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 32; ++c) {
          const int o = load * 512 + b * 256 + r * 32 + c;
          const int row = kD8Y + kD8DY + load * kD8AddY + r;
          const int col = kD8X + kD8DX + 32 * b + c;
          EXPECT_EQ(int(image_byte(img, o)), int(d8_value(row, col)))
              << "load " << load << " block " << b << " " << r << "," << c;
        }
      }
    }
  }
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 64; ++c) {
      EXPECT_EQ(int(image_byte(img, 1024 + r * 64 + c)), int(d8_value(kD8WideY + kD8WideDY + r, c)))
          << "64-byte load " << r << "," << c;
    }
  }
}

TEST(XE35_CuTe_Xe, Block2D_payload_unaligned) {
  constexpr int rows = 4, pitch = 32;
  AlignedBuffer<float> src(rows * pitch, 0.f), dst(2 * kSg, -1.f);
  for (int i = 0; i < rows * pitch; ++i) src.host[i] = float(i);
  src.to_device();
  launch<unaligned_load_kernel, Block2DKernelName<void>>(
      one_subgroup(), src.data() + 1, dst.data(), rows, pitch);
  compat::wait_and_throw();
  dst.to_host();
  for (int lane = 0; lane < kSg; ++lane) {
    EXPECT_EQ(dst.host[lane], float(1 + lane));
    EXPECT_EQ(dst.host[kSg + lane], float(pitch + 1 + lane));
  }
}

TEST(XE35_CuTe_Xe, Subgroup_lane_pair_transpose) {
  test_pair_transpose<uint16_t>();
  test_pair_transpose<float>();
}

TEST(XE35_CuTe_Xe, Reorder_float_to_bf16_converter_matches_rounding) {
  using RneConverter = Xe_Reorder<ReorderKind::UU, float, bfloat16_t>::Converter;
  using HalfUlpConverter =
      Xe_Reorder<ReorderKind::UU, float, bfloat16_t,
                 cutlass::FloatRoundStyle::round_half_ulp_truncate_unguarded>::Converter;
  auto rne_bits = [](float f) { return RneConverter::convert(f).raw(); };
  auto half_ulp_bits = [](float f) { return HalfUlpConverter::convert(f).raw(); };
  // Exactly representable values and the round-up of a value just above the half-way point.
  EXPECT_EQ(rne_bits(1.0f), 0x3f80);
  EXPECT_EQ(rne_bits(-2.0f), 0xc000);
  EXPECT_EQ(rne_bits(bf16_bits_to_float(0x3f81)), 0x3f81);
  EXPECT_EQ(rne_bits(bf16_bits_to_float(0x3f80) * (1.0f + 0.75f / 128)), 0x3f81);
  EXPECT_EQ(half_ulp_bits(1.0f), 0x3f80);
  EXPECT_EQ(half_ulp_bits(-2.0f), 0xc000);
  EXPECT_EQ(half_ulp_bits(bf16_bits_to_float(0x3f81)), 0x3f81);
  EXPECT_EQ(half_ulp_bits(bf16_bits_to_float(0x3f80) * (1.0f + 0.75f / 128)), 0x3f81);
  // Default Xe_Reorder<UU, float, bfloat16_t>::Converter rounds ties to nearest even (matching
  // block_2d_store_bf16_16x8); round_half_ulp_truncate_unguarded rounds ties away from zero.
  EXPECT_EQ(rne_bits(bits_to_float(0x3f808000u)), 0x3f80);
  EXPECT_EQ(host_bf16_rne(bits_to_float(0x3f808000u)), 0x3f80);
  EXPECT_EQ(rne_bits(bits_to_float(0xbf808000u)), 0xbf80);
  EXPECT_EQ(rne_bits(bits_to_float(0x3f818000u)), 0x3f82);
  EXPECT_EQ(half_ulp_bits(bits_to_float(0x3f808000u)), 0x3f81);
  EXPECT_EQ(half_ulp_bits(bits_to_float(0xbf808000u)), 0xbf81);
  EXPECT_EQ(half_ulp_bits(bits_to_float(0x3f818000u)), 0x3f82);
}

TEST(XE35_CuTe_Xe, NVFP4_e2m1_fp16x2_lut) {
  // fp16 bits of the 16 E2M1 codes (sign, 2 exponent bits, 1 mantissa bit), duplicated in both halves.
  for (int code = 0; code < 16; ++code) {
    const uint32_t entry = intel::nvfp4_e2m1_fp16x2_lut_entry(code);
    EXPECT_EQ(entry & 0xffffu, entry >> 16);
    EXPECT_EQ(entry & 0xffffu, half_bits(e2m1_value(code))) << code;
  }
}

// Every E2M1 code in every 16-block, the 127 finite E4M3 scales over the 4 rounds (so the
// exponent k + 127 from 112 to 130), the B operand compared byte for byte with the host's
// round-to-nearest-even requantization and the bdpas with the host's 8 x 16 product.
TEST(XE35_CuTe_Xe, NVFP4_to_e4m3_atom_and_bdpas_match_host) {
  for (int round = 0; round < 4; ++round) {
    SCOPED_TRACE(round);
    test_nvfp4_e4m3(round);
  }
}

TEST(XE35_CuTe_Xe, NVFP4_to_bf16_atom_and_bdpas_match_host) {
  for (int round = 0; round < 4; ++round) {
    SCOPED_TRACE(round);
    test_nvfp4_bf16(round);
  }
}
