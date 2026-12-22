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
    \brief GEMMs whose M, N or K is not a multiple of the 16-byte row alignment, launched through
           the 00_gemm runner, which pads the unit-stride row pitch of A, B, C and D to 16 bytes
           (gemm_launch.hpp).

    Contract: M and N may have any size. K must be a whole 4-byte surface width of every K-contiguous
    operand (a multiple of 2 for 16-bit, 4 for 8-bit, 8 for 4-bit elements; any K for 32-bit), and
    can_implement refuses every other K. K may still be a multiple of 4 bytes that is not a multiple
    of 16 bytes: the 2D block surface then ends exactly at K, the hardware zero-fills the last K tile
    past it, and the row padding between K and the pitch is never read as data.

    The 2D block copies need a 4-byte-multiple surface width, so the epilogue writes (and the
    mainloop reads) up to 4 bytes past the logical extent of an M/N unit-stride mode. The caller's
    padding may hold anything: every test here fills the K padding of A and the N padding of B and C
    with NaN and checks that D is finite and equals a host reference, that no D element past the
    4-byte surface was written and that a guard behind D is untouched. MX block-scaled types get
    unit scales, with the padded scale rows and a guard behind each scale tensor set to the ue8m0
    NaN, so a scale group read past the last K group shows up as well.

    Host-only checks cover the can_implement K rule, the pitch contract in check_pitch_alignment and
    the epilogue's opt-in to the widened D surface.
*/

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include "cute/util/compat.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/xe_padded_layout.hpp"
#include "cutlass/util/device_memory.h"

#include "gemm/runner/gemm_launch.hpp"
#include "gemm/runner/gemm_types.hpp"

namespace {

using namespace cutlass::apps::gemm;

constexpr float kVals[8] = {-2.f, -1.f, -.5f, 0.f, .5f, 1.f, 1.5f, 2.f};
constexpr size_t kGuard = 256;
constexpr uint8_t kSentinel = 0xAB;
constexpr uint8_t kScaleOne = 0x7F;  // ue8m0 1.0
constexpr uint8_t kScaleNaN = 0xFF;  // ue8m0 NaN

int round_up(int x, int a) { return (x + a - 1) / a * a; }

template <class T>
uint32_t encode(float v) {
  if constexpr (sizeof(T) == 4) {  // float and tfloat32_t: the bits of the float
    uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
  } else {
    return uint32_t(T(v).raw());
  }
}

void put(std::vector<uint8_t> &buf, size_t idx, uint32_t bits, int nbits) {
  std::memcpy(&buf[idx * (nbits / 8)], &bits, nbits / 8);
}

template <class Config>
struct Traits {
  using Kernel = typename Config::Gemm::GemmKernel;
  using Mainloop = typename Kernel::CollectiveMainloop;
  using EA = typename Mainloop::ElementA;
  using EB = typename Mainloop::ElementB;
  using EC = typename Config::Gemm::ElementC;
  using ED = typename Config::Gemm::ElementD;
  static constexpr int a_bits = cutlass::sizeof_bits<EA>::value;
  static constexpr int b_bits = cutlass::sizeof_bits<EB>::value;
  static constexpr int c_bits = cutlass::sizeof_bits<EC>::value;
  static constexpr int d_bits = cutlass::sizeof_bits<ED>::value;
  // The tests below use the RRR types: B is (K, N), N-contiguous.
  static_assert(cute::is_constant<1, cute::remove_cvref_t<decltype(cute::get<0>(typename Mainloop::StrideB{}))>>::value,
                "B must be row-major");
};

// Runs one shape. `accepted` false: the launch must be refused (and then nothing else is checked).
template <class Config>
void check(char const *name, int M, int N, int K, int L = 1, float beta = 0.0f,
           bool accepted = true) {
  using T = Traits<Config>;
  using Mainloop = typename T::Mainloop;
  SCOPED_TRACE(::testing::Message() << name << " MNKL=" << M << "x" << N << "x" << K << "x" << L
                                    << " beta=" << beta);

  // Row pitches: each operand's own 16-byte rounding (C has its own element type).
  int const lda = round_up(K, 128 / T::a_bits);
  int const ldb = round_up(N, 128 / T::b_bits);
  int const ldc = round_up(N, 128 / T::c_bits);
  int const ldd = round_up(N, 128 / T::d_bits);
  size_t const nA = size_t(L) * M * lda, nB = size_t(L) * K * ldb, nC = size_t(L) * M * ldc,
               nD = size_t(L) * M * ldd;
  auto bytes = [](size_t n, int bits) { return (n * bits + 7) / 8; };

  uint32_t const junkA = encode<typename T::EA>(2.f), junkB = encode<typename T::EB>(2.f);
  uint32_t const nanA = encode<typename T::EA>(NAN), nanB = encode<typename T::EB>(NAN);
  uint32_t const nanC = encode<typename T::EC>(NAN);
  std::vector<uint8_t> hA(bytes(nA + kGuard, T::a_bits)), hB(bytes(nB + kGuard, T::b_bits)),
      hC(bytes(nC + kGuard, T::c_bits)), hD(bytes(nD, T::d_bits) + kGuard * 2, kSentinel);
  for (size_t i = 0; i < nA + kGuard; ++i) put(hA, i, junkA, T::a_bits);
  for (size_t i = 0; i < nB + kGuard; ++i) put(hB, i, junkB, T::b_bits);
  for (size_t i = 0; i < nC + kGuard; ++i) put(hC, i, nanC, T::c_bits);

  std::mt19937 gen(M * 131 + N * 7 + K + L);
  std::uniform_int_distribution<int> pick(0, 7);
  std::vector<float> fA(size_t(L) * M * K), fB(size_t(L) * N * K), fC(size_t(L) * M * N);
  for (int l = 0; l < L; ++l) {
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        float const v = kVals[pick(gen)];
        put(hA, (size_t(l) * M + m) * lda + k, encode<typename T::EA>(v), T::a_bits);
        fA[(size_t(l) * M + m) * K + k] = v;
      }
      for (int k = K; k < lda; ++k) {  // K padding of A: never read as data
        put(hA, (size_t(l) * M + m) * lda + k, nanA, T::a_bits);
      }
      for (int n = 0; n < N; ++n) {
        float const v = kVals[pick(gen)];
        put(hC, (size_t(l) * M + m) * ldc + n, encode<typename T::EC>(v), T::c_bits);
        fC[(size_t(l) * M + m) * N + n] = v;
      }
    }
    for (int k = 0; k < K; ++k) {
      for (int n = 0; n < N; ++n) {
        float const v = kVals[pick(gen)];
        put(hB, (size_t(l) * K + k) * ldb + n, encode<typename T::EB>(v), T::b_bits);
        fB[(size_t(l) * N + n) * K + k] = v;
      }
      for (int n = N; n < ldb; ++n) {  // N padding of B
        put(hB, (size_t(l) * K + k) * ldb + n, nanB, T::b_bits);
      }
    }
  }

  cutlass::DeviceAllocation<uint8_t> dA(hA.size()), dB(hB.size()), dC(hC.size()), dD(hD.size());
  compat::memcpy(dA.get(), hA.data(), hA.size());
  compat::memcpy(dB.get(), hB.data(), hB.size());
  compat::memcpy(dC.get(), hC.data(), hC.size());
  compat::memcpy(dD.get(), hD.data(), hD.size());

  // MX scales: row-contiguous, K groups outermost, M (N) rows padded; padding poisoned.
  cutlass::DeviceAllocation<uint8_t> dSA, dSB;
  void const *sa = nullptr, *sb = nullptr;
  if constexpr (is_blocked_scaled<Mainloop>) {
    int const scale_k = cute::ceil_div(K, GroupKType<Mainloop>::value);
    int const scale_m = round_up(M, scale_a_pad<Mainloop>), scale_n = round_up(N, scale_b_pad<Mainloop>);
    std::vector<uint8_t> hSA(size_t(L) * scale_m * scale_k + kGuard, kScaleNaN),
        hSB(size_t(L) * scale_n * scale_k + kGuard, kScaleNaN);
    for (int l = 0; l < L; ++l) {
      for (int kb = 0; kb < scale_k; ++kb) {
        for (int m = 0; m < M; ++m) hSA[(size_t(l) * scale_k + kb) * scale_m + m] = kScaleOne;
        for (int n = 0; n < N; ++n) hSB[(size_t(l) * scale_k + kb) * scale_n + n] = kScaleOne;
      }
    }
    dSA.reset(hSA.size());
    dSB.reset(hSB.size());
    compat::memcpy(dSA.get(), hSA.data(), hSA.size());
    compat::memcpy(dSB.get(), hSB.data(), hSB.size());
    sa = dSA.get();
    sb = dSB.get();
  }
  compat::wait();

  GemmLaunchOptions options;
  options.l = L;
  options.beta = beta;
  options.c = beta != 0.0f ? dC.get() : nullptr;
  options.synchronize = true;
  cutlass::Status const status =
      gemm_launch<Config>(dA.get(), dB.get(), dD.get(), M, N, K, sa, sb, nullptr, nullptr, options);
  if (!accepted) {
    EXPECT_NE(status, cutlass::Status::kSuccess) << "an unsupported shape was launched";
    return;
  }
  ASSERT_EQ(status, cutlass::Status::kSuccess);
  compat::wait();
  compat::memcpy(hD.data(), dD.get(), hD.size());
  compat::wait();

  auto load = [&](size_t idx) {
    typename T::ED x;
    std::memcpy(&x, &hD[idx * (T::d_bits / 8)], T::d_bits / 8);
    return float(x);
  };
  int bad = 0, nonfinite = 0, pad_written = 0, guard_written = 0;
  // 4-byte surface width: that many columns past N may be written, no more.
  int const pad_allowed = round_up(N, 32 / T::d_bits);
  for (int l = 0; l < L; ++l) {
    for (int m = 0; m < M; ++m) {
      size_t const row = (size_t(l) * M + m) * ldd;
      for (int n = 0; n < N; ++n) {
        float ref = 0;
        for (int k = 0; k < K; ++k) {
          ref += fA[(size_t(l) * M + m) * K + k] * fB[(size_t(l) * N + n) * K + k];
        }
        ref += beta * fC[(size_t(l) * M + m) * N + n];
        float const got = load(row + n);
        nonfinite += !std::isfinite(got);
        if (!(std::fabs(got - ref) <= 0.02 * std::fabs(ref) + 0.02)) ++bad;
      }
      for (int n = pad_allowed; n < ldd; ++n) {
        for (int b = 0; b < T::d_bits / 8; ++b) {
          pad_written += hD[(row + n) * (T::d_bits / 8) + b] != kSentinel;
        }
      }
    }
  }
  for (size_t i = bytes(nD, T::d_bits); i < hD.size(); ++i) guard_written += hD[i] != kSentinel;
  EXPECT_EQ(nonfinite, 0) << "NaN or Inf in D (padding entered the result)";
  EXPECT_EQ(bad, 0) << "elements of D differ from the host reference";
  EXPECT_EQ(pad_written, 0) << "bytes written past the 4-byte surface of D's row";
  EXPECT_EQ(guard_written, 0) << "bytes written behind D";
}

template <class Config>
void sweep(char const *name, std::vector<int> const &Ms, std::vector<int> const &Ns,
           std::vector<int> const &Ks, int L = 1, float beta = 0.0f) {
  for (int K : Ks)
    for (int M : Ms)
      for (int N : Ns) {
        check<Config>(name, M, N, K, L, beta);
        if (::testing::Test::HasFatalFailure()) return;
      }
}

// Tiles taken from gemm_tile_list.hpp; compiled here, so the test needs no prebuilt library.
using Bf16 = GemmBF16_RRR<16, 64, 256, 8, 16>;
using Bf16Decode = GemmBF16_RRR<8, 256, 32, 8, 32>;
using Fp16 = GemmFP16_RRR<8, 256, 32, 8, 32>;
using Fp32 = GemmFP32_RRR<8, 128, 64, 8, 32>;
using Tf32 = GemmTF32_RRR<8, 128, 64, 8, 32>;
using StreamK = GemmStreamKBF16_RRR<256, 256, 32, 32, 64>;

// The 8-bit float gemm types are defined for this target only (gemm_types.hpp), so their tiles
// and every test of them below are compiled for it only.
#if (SYCL_INTEL_TARGET == 35)
using E4M3 = GemmE4M3_RRR<16, 64, 256, 16, 16>;
using MxE4M3 = GemmMxE4M3_RRR<16, 128, 128, 8, 64, 32>;
using MxE4M3Sg16 = GemmMxE4M3_RRR<32, 128, 128, 16, 32, 32>;
using MxE4M3Ssa = GemmMxE4M3ScalarScaleA_RRR<8, 256, 64, 8, 32, 32>;
using W8A8 = GemmW8A8E4M3_RRR<256, 256, 32, 32, 64>;
#endif // SYCL_INTEL_TARGET == 35

}  // namespace

// Refused: K that is not a whole 4 bytes of the K-contiguous operand A (RRR types).
template <class Config>
void refused(char const *name, std::initializer_list<int> Ks) {
  for (int K : Ks) check<Config>(name, 3, 5, K, 1, 0.0f, /*accepted=*/false);
}

// 16-bit operands: K is a multiple of 2 elements, not of the 8-element pitch; the K padding of A
// (between K and the pitch) is NaN.
TEST(XE_Device_Gemm_UnalignedPitch, bf16) {
  sweep<Bf16>("bf16", {1, 3, 17}, {5, 100}, {2, 6, 10, 12, 34, 100, 1002});
  sweep<Bf16Decode>("bf16 decode", {1, 3, 17}, {5, 100}, {6, 1002});
  sweep<Bf16>("bf16 aligned K", {1, 3, 17}, {5, 100}, {64, 256});
  refused<Bf16>("bf16 refused K", {1, 3, 33, 101, 1001});
}

TEST(XE_Device_Gemm_UnalignedPitch, fp16) {
  sweep<Fp16>("fp16", {1, 3, 17}, {5, 100}, {2, 6, 10, 12, 34, 100, 1002});
  refused<Fp16>("fp16 refused K", {1, 33});
}

#if (SYCL_INTEL_TARGET == 35)
// 8-bit operands: K is a multiple of 4 elements, not of the 16-element pitch.
TEST(XE_Device_Gemm_UnalignedPitch, e4m3) {
  sweep<E4M3>("e4m3", {1, 3, 17}, {5, 100}, {4, 12, 20, 36, 100, 1000});
  sweep<E4M3>("e4m3 aligned K", {1, 3, 17}, {5, 100}, {64, 256});
  refused<E4M3>("e4m3 refused K", {1, 2, 3, 33, 1001});
}
#endif // SYCL_INTEL_TARGET == 35

// 32-bit operands: the 4-byte surface is one element, so every K is accepted.
TEST(XE_Device_Gemm_UnalignedPitch, fp32_tf32) {
  sweep<Fp32>("fp32", {1, 3, 17}, {5, 100}, {1, 3, 7, 33, 100});
  sweep<Tf32>("tf32", {1, 3, 17}, {5, 100}, {1, 3, 7, 33, 100});
}

// L > 1: the batch stride is pitch * rows, and every kernel still requires it to be a multiple of
// 64 bytes (can_implement, unchanged by the padded pitch). So the K values below make K * the
// B pitch a whole 64 bytes while K stays off the 16-byte pitch.
TEST(XE_Device_Gemm_UnalignedPitch, batched) {
  sweep<Bf16>("bf16 L=3", {16}, {5, 9}, {4, 36}, 3);
#if (SYCL_INTEL_TARGET == 35)
  sweep<E4M3>("e4m3 L=2", {16}, {5, 9}, {4, 36}, 2);
#endif
  // A batch stride that is not a multiple of 64 bytes is refused, as before the padded pitch.
  check<Bf16>("bf16 L=3 batch stride 32 B", 16, 5, 2, 3, 0.0f, /*accepted=*/false);
}

// f32 C next to a bf16 / fp16 D (GemmBF16_RRR, GemmFP16_RRR): C's pitch is its own rounding to
// 16 bytes (4 elements), D's is 8, so N = 3, 5, 9 and 13 give C and D different pitches.
TEST(XE_Device_Gemm_UnalignedPitch, f32_c_with_16bit_d) {
  sweep<Bf16>("bf16 f32 C", {1, 17}, {3, 5, 9, 13}, {6, 34}, 1, 0.5f);
  sweep<Fp16>("fp16 f32 C", {1, 17}, {3, 5, 9, 13}, {6, 34}, 1, 0.5f);
  sweep<Bf16>("bf16 f32 C L=2", {16}, {3, 9}, {4}, 2, 0.5f);
}

#if (SYCL_INTEL_TARGET == 35)
// MX block scaled (2D block loaded scales; the blockscaled mainloops): a K that is not a multiple
// of the group size (32) leaves a partial last scale group, and K = 4 is far below one group.
TEST(XE_Device_Gemm_UnalignedPitch, mx_e4m3) {
  sweep<MxE4M3>("mx e4m3", {1, 3, 17}, {5, 100}, {4, 12, 20, 36, 100, 1000});
  sweep<MxE4M3Sg16>("mx e4m3 sg16", {1, 17}, {5, 100}, {4, 36, 100});
  sweep<MxE4M3>("mx e4m3 L=2", {16}, {5, 9}, {4, 36}, 2);
  sweep<MxE4M3>("mx e4m3 aligned K", {1, 17}, {5, 100}, {64, 256});
  refused<MxE4M3>("mx e4m3 refused K", {1, 3, 33});
}

// ScalarScaleA types read A's scales per element (M < 4).
TEST(XE_Device_Gemm_UnalignedPitch, mx_e4m3_scalar_scale_a) {
  sweep<MxE4M3Ssa>("mx e4m3 ssa", {1, 3}, {5, 100}, {4, 12, 36, 100, 1000});
  refused<MxE4M3Ssa>("mx e4m3 ssa refused K", {1, 33});
}
#endif // SYCL_INTEL_TARGET == 35

// Stream-K splits K across work-groups: the last split's last K tile reads past the surface (zero
// filled by the hardware), and a split that starts at k_start_idx must not see the padding either.
TEST(XE_Device_Gemm_UnalignedPitch, stream_k) {
  sweep<StreamK>("streamk", {17, 100}, {5, 100}, {1002, 4094});
  sweep<StreamK>("streamk aligned K", {17}, {5}, {4096});
  refused<StreamK>("streamk refused K", {1001});
}

#if (SYCL_INTEL_TARGET == 35)
// W8A8 takes the same K rule as every other mainloop (a whole 4 bytes); the rest is refused.
TEST(XE_Device_Gemm_UnalignedPitch, w8a8_accepts_k_multiple_of_4_bytes) {
  sweep<W8A8>("w8a8", {1, 3, 17}, {5, 100}, {4, 12, 100, 1000});
  refused<W8A8>("w8a8 refused K", {1, 3, 33, 1001});
}
#endif // SYCL_INTEL_TARGET == 35

// can_implement: K of a K-contiguous operand must be a whole 4-byte surface width. A 4-byte
// multiple is accepted even when it is not a 16-byte multiple (the pitch is padded to 16 bytes).
template <class Config>
cutlass::Status can_implement_for(int M, int N, int K) {
  using Builder = cutlass::apps::gemm::detail::GemmArgumentBuilder<Config>;
  using Gemm = typename Builder::Gemm;
  GemmLaunchOptions options;
  options.sm_count = 1;
  auto const *p = reinterpret_cast<void const *>(std::size_t{16});
  typename Builder::GemmKernel::Arguments args{};
  // Block-scaled mainloops need both scale pointers; the others must get none. Nothing is read.
  void const *scale = is_blocked_scaled<typename Traits<Config>::Mainloop> ? p : nullptr;
  EXPECT_EQ(Builder::build(args, p, p, const_cast<void *>(p), M, N, K, scale, scale, nullptr, options),
            cutlass::Status::kSuccess);
  Gemm gemm;
  return gemm.can_implement(args);
}

TEST(XE_Device_Gemm_UnalignedPitch, can_implement_k_must_be_4_bytes) {
  for (int K : {2, 6, 10, 12, 64}) EXPECT_EQ(can_implement_for<Bf16>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {1, 3, 7, 33, 1001}) EXPECT_NE(can_implement_for<Bf16>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {1, 3, 7, 33}) EXPECT_EQ(can_implement_for<Fp32>(16, 7, K), cutlass::Status::kSuccess) << K;
#if (SYCL_INTEL_TARGET == 35)
  for (int K : {4, 12, 20, 64}) EXPECT_EQ(can_implement_for<E4M3>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {1, 2, 3, 6, 33}) EXPECT_NE(can_implement_for<E4M3>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {4, 12, 36}) EXPECT_EQ(can_implement_for<MxE4M3>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {1, 2, 3, 33}) EXPECT_NE(can_implement_for<MxE4M3>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {4, 12}) EXPECT_EQ(can_implement_for<W8A8>(16, 7, K), cutlass::Status::kSuccess) << K;
  for (int K : {1, 3}) EXPECT_NE(can_implement_for<W8A8>(16, 7, K), cutlass::Status::kSuccess) << K;
#endif
}

// check_contiguous_k_alignment itself: the unit-stride mode of K is checked, M/N-contiguous
// operands and 32-bit elements are not constrained.
TEST(XE_Device_Gemm_UnalignedPitch, check_contiguous_k_alignment_rule) {
  using cutlass::gemm::collective::check_contiguous_k_alignment;
  using KMajor = cute::Stride<int64_t, cute::Int<1>, int64_t>;      // (M, K, L): K unit stride
  using MMajor = cute::Stride<cute::Int<1>, int64_t, int64_t>;      // M unit stride
  EXPECT_TRUE((check_contiguous_k_alignment<16, KMajor>(2)));
  EXPECT_TRUE((check_contiguous_k_alignment<16, KMajor>(6)));
  EXPECT_FALSE((check_contiguous_k_alignment<16, KMajor>(3)));
  EXPECT_TRUE((check_contiguous_k_alignment<8, KMajor>(4)));
  EXPECT_FALSE((check_contiguous_k_alignment<8, KMajor>(6)));
  EXPECT_TRUE((check_contiguous_k_alignment<4, KMajor>(8)));
  EXPECT_FALSE((check_contiguous_k_alignment<4, KMajor>(4)));
  EXPECT_TRUE((check_contiguous_k_alignment<32, KMajor>(1)));
  EXPECT_TRUE((check_contiguous_k_alignment<16, MMajor>(3)));
}

// The runner pads C and D, so the epilogue may widen their unit-stride extent. Every other caller
// keeps the old contract: unaligned N is refused, instead of a column slice of D (N = 7, ldD =
// 4096) getting the neighbouring column overwritten by the widened store.
TEST(XE_Device_Gemm_UnalignedPitch, epilogue_widening_is_opt_in) {
  using Builder = cutlass::apps::gemm::detail::GemmArgumentBuilder<Bf16>;
  using Gemm = typename Builder::Gemm;
  GemmLaunchOptions options;
  options.sm_count = 1;
  auto const *p = reinterpret_cast<void const *>(std::size_t{16});
  typename Builder::GemmKernel::Arguments args{};
  ASSERT_EQ(Builder::build(args, p, p, const_cast<void *>(p), 16, 7, 64, nullptr, nullptr, nullptr, options),
            cutlass::Status::kSuccess);
  Gemm gemm;
  EXPECT_EQ(gemm.can_implement(args), cutlass::Status::kSuccess);  // pitch_padded_by_caller = true

  // A wide D (ldD = 4096) with N = 7: not something the runner would build.
  args.epilogue.dD = cute::make_stride(int64_t(4096), cute::Int<1>{}, int64_t(16) * 4096);
  EXPECT_EQ(gemm.can_implement(args), cutlass::Status::kSuccess);
  args.epilogue.pitch_padded_by_caller = false;
  EXPECT_NE(gemm.can_implement(args), cutlass::Status::kSuccess);
}

// check_pitch_alignment: a pitch that is a multiple of the alignment and covers the extent is
// fine for any extent; a zero pitch (broadcast) has no padding to use.
TEST(XE_Device_Gemm_UnalignedPitch, check_pitch_alignment_zero_pitch) {
  using cutlass::gemm::collective::check_pitch_alignment;
  auto row_major = [](int pitch, int batch) {
    return cute::make_stride(pitch, cute::Int<1>{}, batch);
  };
  EXPECT_TRUE(check_pitch_alignment<8>(cute::make_shape(4, 5, 1), row_major(8, 32)));
  EXPECT_FALSE(check_pitch_alignment<8>(cute::make_shape(4, 5, 1), row_major(4, 16)));
  EXPECT_FALSE(check_pitch_alignment<8>(cute::make_shape(4, 5, 1), row_major(9, 36)));
  // Row-broadcast C: the surface of N = 5 bf16 would be 10 bytes wide.
  EXPECT_FALSE(check_pitch_alignment<8>(cute::make_shape(4, 5, 1), row_major(0, 0)));
  EXPECT_TRUE(check_pitch_alignment<8>(cute::make_shape(4, 8, 1), row_major(0, 0)));
  // A broadcast batch (stride 0) over a padded pitch stays valid.
  EXPECT_TRUE(check_pitch_alignment<8>(cute::make_shape(4, 5, 2), row_major(8, 0)));
}
