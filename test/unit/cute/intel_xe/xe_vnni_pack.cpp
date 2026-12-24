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

// Xe3 VNNI pack (XeVnniPack / xe_vnni_pack in cute/arch/xe_util.hpp) unit test.
//
// Host: the packed layout against the reference index formula, a bijection onto
// [0, N*padded_k(K)), the row() helper, shape rejection, and that every source layout
// (N- or K-contiguous, batched) packs to the same bytes, for 4-, 8- and 16-bit
// elements and several atom groups.
//
// K tails (K not whole atom groups, zeros up to padded_k(K)) are tested by the same
// checks in a second executable, cutlass_test_unit_cute_intel_xe_vnni_pack_k_tail
// (CUTE_TEST_XE_VNNI_PACK_K_TAIL), which is not part of CI.
//
// Device: the contract the pack exists for. A GEMM loads B from the packed image with
// plain d32 block 2D messages (8 rows x 16 dwords, addressed through
// XeVnniPack::row) straight into the MMA B fragment, with no VNNI load and no
// reorder, and must match a host reference.

#include <sycl/sycl.hpp>
#include <cute/util/compat.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/xe_util.hpp>

#include "cutlass/platform/platform.h"
#include "cutlass/util/sycl_event_manager.hpp"

#include "cutlass_unit_test.h"

#include <cstdint>
#include <iostream>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <random>
#include <vector>

#if defined(__clang__)
  #pragma clang diagnostic ignored "-Wpass-failed"
  #pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif

using namespace cute;
using namespace cutlass;

#if (SYCL_INTEL_TARGET == 35)

namespace {

// One result line on stdout, collected into the PR's Accuracy section. (printf is a
// SYCL macro in this TU, so format with vsnprintf and print with std::cout.)
void report(const char* format, ...) {
  char line[512];
  va_list args;
  va_start(args, format);
  std::vsnprintf(line, sizeof(line), format, args);
  va_end(args);
  std::cout << line << std::flush;
}

// Reference placement of element (n, k), from the original MoE host prepack:
//   row = (((a/G) * (N/16) + n/16) * G + a%G) * 8 + (k % kAtomK)/kPack,  a = k/kAtomK
//   offset = (row * 16 + n % 16) * kPack + k % kPack
template <int Bits, int G>
int64_t reference_offset(int N, int64_t n, int64_t k) {
  constexpr int kPack  = 32 / Bits;
  constexpr int kAtomK = 256 / Bits;
  const int64_t atom   = k / kAtomK;
  const int64_t row    = (((atom / G) * (N / 16) + n / 16) * G + atom % G) * 8 + (k % kAtomK) / kPack;
  return (row * 16 + n % 16) * kPack + k % kPack;
}

// Bits-wide element i of a packed byte buffer (4-bit: lowest index in the low nibble).
template <int Bits>
uint32_t element_at(std::vector<uint8_t> const& bytes, int64_t i) {
  if constexpr (Bits == 4)
    return (bytes[i / 2] >> (4 * (i % 2))) & 0xFu;
  else {
    uint_bit_t<Bits> value;
    std::memcpy(&value, bytes.data() + i * (Bits / 8), sizeof(value));
    return value;
  }
}

template <int Bits>
void set_element(std::vector<uint8_t>& bytes, int64_t i, uint32_t value) {
  if constexpr (Bits == 4) {
    const int shift = 4 * int(i % 2);
    bytes[i / 2] = uint8_t((bytes[i / 2] & ~(0xFu << shift)) | ((value & 0xFu) << shift));
  } else {
    uint_bit_t<Bits> narrow = uint_bit_t<Bits>(value);
    std::memcpy(bytes.data() + i * (Bits / 8), &narrow, sizeof(narrow));
  }
}

template <int Bits> using RawElement = conditional_t<Bits == 4, uint4_t, uint_bit_t<Bits>>;

template <int Bits, int G>
void check_layout(int N, int K) {
  using Pack = XeVnniPack<Bits, G>;
  ASSERT_TRUE(Pack::can_pack(N, K));
  // The image covers K up to padded_k(K): a K tail's padding has its own offsets.
  const int padded_k = Pack::padded_k(K);
  auto layout = Pack::layout(N, padded_k);
  EXPECT_EQ(int64_t(size(layout)), int64_t(N) * padded_k);
  EXPECT_EQ(Pack::rows(N, padded_k) * Pack::kRowElements, int64_t(N) * padded_k);

  std::vector<uint8_t> hit(size_t(N) * padded_k, 0);
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < padded_k; ++k) {
      const int64_t offset = layout(n, k);
      ASSERT_EQ(offset, (reference_offset<Bits, G>(N, n, k))) << "n=" << n << " k=" << k;
      ASSERT_TRUE(offset >= 0 && offset < int64_t(N) * padded_k);
      ASSERT_EQ(hit[offset]++, 0) << "offset " << offset << " hit twice";
    }

  // row(): first 64 B row of (N block, K atom), against the reference and layout().
  auto rows = Pack::row_layout(N, padded_k);
  for (int nb = 0; nb < N / 16; ++nb)
    for (int atom = 0; atom < padded_k / Pack::kAtomK; ++atom) {
      const int row = Pack::row(rows, nb, atom / G, atom % G);
      ASSERT_EQ(row, (reference_offset<Bits, G>(N, nb * 16, int64_t(atom) * Pack::kAtomK) / Pack::kRowElements));
      ASSERT_EQ(int64_t(row) * Pack::kRowElements, int64_t(layout(nb * 16, atom * Pack::kAtomK)));
    }
}

// Packs L random N x K matrices from an N-contiguous source, a K-contiguous source
// and one matrix at a time; all must equal the reference placement, with zeros at
// a K tail's padding (k in [K, padded_k(K))).
template <int Bits, int G>
void check_pack(int N, int K, int L) {
  using Pack    = XeVnniPack<Bits, G>;
  using Element = RawElement<Bits>;
  const int64_t matrix = int64_t(N) * K;
  const int64_t packed_matrix = Pack::rows(N, Pack::padded_k(K)) * Pack::kRowElements;
  const size_t source_bytes   = size_t(matrix * L * Bits / 8);
  const size_t bytes          = size_t(packed_matrix * L * Bits / 8);

  std::mt19937 rng(1234 + Bits * 10 + G);
  std::vector<uint8_t> n_major(source_bytes), k_major(source_bytes);
  for (int l = 0; l < L; ++l)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) {
        const uint32_t value = rng() & ((1u << Bits) - 1u);
        set_element<Bits>(n_major, l * matrix + int64_t(k) * N + n, value);
        set_element<Bits>(k_major, l * matrix + int64_t(n) * K + k, value);
      }

  auto shape  = make_shape(N, K, L);
  auto n_view = make_tensor(make_gmem_ptr<Element>(static_cast<void const*>(n_major.data())),
                            make_layout(shape, make_stride(_1{}, int64_t(N), matrix)));
  auto k_view = make_tensor(make_gmem_ptr<Element>(static_cast<void const*>(k_major.data())),
                            make_layout(shape, make_stride(int64_t(K), _1{}, matrix)));

  std::vector<uint8_t> from_n(bytes, 0xAB), from_k(bytes, 0xCD), one_by_one(bytes, 0xEF);
  ASSERT_TRUE(xe_vnni_pack<G>(n_view, from_n.data(), bytes));
  ASSERT_TRUE(xe_vnni_pack<G>(k_view, from_k.data(), bytes));
  const size_t matrix_bytes = size_t(packed_matrix * Bits / 8);
  for (int l = 0; l < L; ++l)
    ASSERT_TRUE(xe_vnni_pack<G>(k_view(_, _, l), one_by_one.data() + l * matrix_bytes, matrix_bytes));

  EXPECT_TRUE(from_n == from_k) << "N- and K-contiguous sources packed differently";
  EXPECT_TRUE(from_n == one_by_one) << "batched and per-matrix packs differ";
  for (int l = 0; l < L; ++l)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < Pack::padded_k(K); ++k)
        ASSERT_EQ((element_at<Bits>(from_n, l * packed_matrix + reference_offset<Bits, G>(N, n, k))),
                  (k < K ? element_at<Bits>(k_major, l * matrix + int64_t(n) * K + k) : 0u))
            << "l=" << l << " n=" << n << " k=" << k;
}

} // namespace

TEST(CuTe_Xe, VNNI_PACK_layout) {
  check_layout<4, 1>(16, 64);
  check_layout<4, 1>(48, 320);
  check_layout<4, 2>(32, 256);
  check_layout<8, 1>(16, 32);
  check_layout<8, 1>(80, 224);
  check_layout<8, 2>(48, 128);
  check_layout<16, 1>(16, 16);
  check_layout<16, 1>(64, 80);
  check_layout<16, 2>(16, 32);
  check_layout<16, 2>(112, 160);
  check_layout<16, 4>(32, 128);
}

TEST(CuTe_Xe, VNNI_PACK_rejects_bad_shapes) {
  EXPECT_FALSE((XeVnniPack<8, 1>::can_pack(24, 64)));    // N not whole 16-lane blocks
  EXPECT_FALSE((XeVnniPack<8, 1>::can_pack(32, 0)));     // no K
  EXPECT_TRUE ((XeVnniPack<16, 1>::can_pack(32, 48)));

  std::vector<uint8_t> source(24 * 64), packed(24 * 64, 0x5A);
  auto view = make_tensor(make_gmem_ptr<uint8_t>(static_cast<void const*>(source.data())),
                          make_layout(make_shape(24, 64)));
  EXPECT_FALSE((xe_vnni_pack<1>(view, packed.data(), packed.size())));  // N = 24 is not whole 16-lane blocks
  EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](uint8_t b) { return b == 0x5A; }));
}

TEST(CuTe_Xe, VNNI_PACK_any_source_layout) {
  check_pack<4, 1>(48, 192, 3);
  check_pack<8, 1>(64, 96, 3);
  check_pack<16, 1>(32, 48, 3);
  check_pack<16, 2>(80, 96, 3);
}

///////////////////////////////////////////////////////////////////////////////////////////////////
// Device: GEMM with B loaded from the packed image by plain block 2D messages.

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class PackedBGemmName;
class LargeFillName;

namespace {

template <typename T>
T random_value(std::mt19937& rng) {
  // Small exactly-representable values keep the float reference exact for every dtype.
  std::uniform_int_distribution<int> pick(-4, 4);
  return T(float(pick(rng)) * 0.5f);
}

template <class ATensor, class CTensor, class RowLayout, class TiledMMA, int AtomGroup>
void
packed_b_gemm_device(ATensor const& A,               // (M,K)
                     void const* packed_b,           // XeVnniPack image of B (N,K)
                     RowLayout const& rows,          // XeVnniPack::row_layout(N, padded_k(K))
                     CTensor& C,                     // (M,N)
                     TiledMMA const& mma,
                     Int<AtomGroup>)
{
  using TB   = typename TiledMMA::ValTypeB;
  using Pack = XeVnniPack<sizeof_bits_v<TB>, AtomGroup>;
  using Storage = uint_bit_t<cute::max(8, sizeof_bits_v<TB>)>;
  using Load    = XE_LOAD_2D<32, Pack::kRowsPerAtom, Pack::kLanes>;

  auto item     = sycl::ext::oneapi::this_work_item::get_nd_item<2>();
  auto wg_m     = int(item.get_group(1));
  auto wg_n     = int(item.get_group(0));
  auto local_id = int(item.get_local_id(0));

  const int N = size<1>(C);
  const int K = size<1>(A);

  Tensor cA = make_identity_tensor(A.shape());          // (M,K)
  Tensor cB = make_identity_tensor(make_shape(N, K));   // (N,K)
  Tensor cC = make_identity_tensor(C.shape());          // (M,N)

  auto wg_tile  = mma.tile_mnk();
  auto wg_coord = make_coord(wg_m, wg_n, 0);

  Tensor gA = local_tile(cA, select<0,2>(wg_tile), make_coord(wg_m,_));
  Tensor gB = local_tile(cB, select<1,2>(wg_tile), make_coord(wg_n,_));
  Tensor gC = local_tile(cC, wg_tile, wg_coord, Step<_1,_1, X>{});

  auto copy_a = make_block_2d_copy_A(mma, A);
  auto copy_c = make_block_2d_copy_D(mma, C);

  auto thr_mma    =    mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);

  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_,_,0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_,_,0));   // (atom values, N blocks, K atoms)
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_,_,0));
  Tensor tAgA = thr_copy_a.partition_S(gA);

  Tensor tCrC = partition_fragment_C(mma, select<0,1>(wg_tile));
  Tensor tCgC = thr_mma.partition_C(gC);

  constexpr int kNBlocks = decltype(size<1>(tCrB.layout()))::value;
  constexpr int kAtoms   = decltype(size<2>(tCrB.layout()))::value;
  constexpr int BLK_N    = decltype(get<1>(wg_tile))::value;
  static_assert(kNBlocks * Pack::kLanes == BLK_N, "one subgroup covers the whole N tile");

  int* payload = nullptr;
#ifdef __SYCL_DEVICE_ONLY__
  payload = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<uint64_t>(packed_b), Pack::kRowBytes - 1, int(Pack::rows(N, Pack::padded_k(K))) - 1,
      Pack::kRowBytes - 1, 0, 0, Pack::kLanes, Pack::kRowsPerAtom, 1);
#endif
  Storage* b_registers = reinterpret_cast<Storage*>(raw_pointer_cast(tCrB.data()));

  clear(tCrC);

  int k_tile_count = ceil_div(K, get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; k_tile++) {
    copy(copy_a, tAgA(_,_,_,k_tile), tArA);
    reorder(tArA, tCrA);

    // One 8-row message per (N block, K atom), landing at that atom's fragment slot.
    CUTE_UNROLL
    for (int atom = 0; atom < kAtoms; ++atom)
      CUTE_UNROLL
      for (int nb = 0; nb < kNBlocks; ++nb) {
        const int slot = int(tCrB.layout()(0, nb, atom)) * sizeof_bits_v<TB> / sizeof_bits_v<Storage>;
#ifdef __SYCL_DEVICE_ONLY__
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
            payload, Pack::row(rows, wg_n * kNBlocks + nb, (k_tile * kAtoms + atom) / AtomGroup,
                               (k_tile * kAtoms + atom) % AtomGroup));
        Load::copy(payload, b_registers + slot);
#endif
      }

    gemm(mma, tCrA, tCrB, tCrC);
  }

  copy(copy_c, tCrC, tCgC);
}

template <typename TA, typename TB, int AtomGroup>
bool
run_packed_b_gemm(int M, int N, int K, bool device_pack = false)
{
  sycl::queue Q = compat::get_default_queue();
  using Op   = XE_DPAS_TT<8, float, TA, TB>;
  using Pack = XeVnniPack<sizeof_bits_v<TB>, AtomGroup>;

  // One subgroup per workgroup: 32 x 64 tile, two atom groups of K per K tile.
  using WGTile = Shape<_32, _64, C<Op::K * 2 * AtomGroup>>;
  using MMA = typename TiledMMAHelper<MMA_Atom<Op>, Layout<WGTile>,
                                      Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>>::TiledMMA;
  MMA mma{};

  std::mt19937 rng(42 + sizeof_bits_v<TB> + AtomGroup);

  // A (M,K) row-major, C (M,N) row-major, in shared USM.
  const size_t a_bytes = size_t(M) * K * sizeof_bits_v<TA> / 8;
  void* a_memory = sycl::malloc_shared(a_bytes, Q);
  float* c_memory = sycl::malloc_shared<float>(size_t(M) * N, Q);
  auto A = make_tensor(make_gmem_ptr<TA>(a_memory), make_layout(make_shape(M, K), make_stride(K, _1{})));
  auto C = make_tensor(make_gmem_ptr(c_memory), make_layout(make_shape(M, N), make_stride(N, _1{})));

  std::vector<float> a_reference(size_t(M) * K), b_reference(size_t(N) * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) {
      TA value = random_value<TA>(rng);
      A(m, k) = value;
      a_reference[size_t(m) * K + k] = float(value);
    }

  // B (N,K) source, N-contiguous (RowMajor K x N), packed on the host or the device.
  const size_t b_bytes = size_t(N) * K * sizeof_bits_v<TB> / 8;
  std::vector<uint8_t> b_source(b_bytes);
  auto B = make_tensor(make_gmem_ptr<TB>(static_cast<void*>(b_source.data())),
                       make_layout(make_shape(N, K), make_stride(_1{}, N)));
  for (int n = 0; n < N; ++n)
    for (int k = 0; k < K; ++k) {
      TB value = random_value<TB>(rng);
      B(n, k) = value;
      b_reference[size_t(n) * K + k] = float(value);
    }
  // A K tail packs to padded_k(K): the image is larger than the source.
  const size_t b_packed_bytes = size_t(Pack::bytes(N, K));
  void* b_packed = sycl::malloc_shared(b_packed_bytes, Q);
  if (device_pack) {
    void* b_device = sycl::malloc_device(b_bytes, Q);
    Q.memcpy(b_device, b_source.data(), b_bytes).wait();
    auto B_device = make_tensor(make_gmem_ptr<TB>(static_cast<void const*>(b_device)),
                                make_layout(make_shape(N, K), make_stride(_1{}, N)));
    auto packed = xe_vnni_pack<AtomGroup>(Q, B_device, b_packed, b_packed_bytes);
    if (!packed) return false;
    packed->wait();
    sycl::free(b_device, Q);
  } else if (!xe_vnni_pack<AtomGroup>(B, b_packed, b_packed_bytes)) {
    return false;
  }
  auto rows = Pack::row_layout(N, Pack::padded_k(K));

  for (size_t i = 0; i < size_t(M) * N; ++i) c_memory[i] = -1.f;

  sycl::range<2> local  = {size(mma), 1};
  sycl::range<2> global = {local[0] * (N / get<1>(mma.tile_mnk())),
                           local[1] * (M / get<0>(mma.tile_mnk()))};

  namespace syclex  = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  syclex::properties kernel_props{syclex::sub_group_size<16>, intelex::grf_size<512>};

  auto event = Q.parallel_for<PackedBGemmName<TA, TB, Int<AtomGroup>>>(
      sycl::nd_range<2>(global, local), kernel_props, [=](auto) {
        auto C_ = C;
        packed_b_gemm_device(A, b_packed, rows, C_, mma, Int<AtomGroup>{});
      });
  EventManager::getInstance().addEvent(event);
  Q.wait_and_throw();

  bool ok = true;
  int reported = 0;
  int64_t mismatches = 0;
  float max_error = 0.f;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float expected = 0.f;
      for (int k = 0; k < K; ++k)
        expected += a_reference[size_t(m) * K + k] * b_reference[size_t(n) * K + k];
      const float actual = c_memory[size_t(m) * N + n];
      max_error = std::max(max_error, std::abs(actual - expected));
      if (std::abs(actual - expected) > 1e-3f * (1.f + std::abs(expected))) {
        ok = false;
        ++mismatches;
        if (reported++ < 8)
          ADD_FAILURE() << "C(" << m << "," << n << ") = " << actual << ", expected " << expected;
      }
    }
  report("[XE_VNNI_PACK gemm] B bits=%d G=%d M=%d N=%d K=%d pack=%s outputs=%lld "
              "mismatches=%lld max_abs_error=%g %s\n",
              int(sizeof_bits_v<TB>), AtomGroup, M, N, K, device_pack ? "device" : "host",
              (long long)(int64_t(M) * N), (long long)mismatches, double(max_error),
              ok ? "PASS" : "FAIL");

  sycl::free(a_memory, Q);
  sycl::free(c_memory, Q);
  sycl::free(b_packed, Q);
  return ok;
}

// ---------------------------------------------------------------------------------------
// Device pack. Every case packs the same logical values on the device and on the
// host and checks the device image three ways: byte-equal to the host pack, every
// element where the independent reference_offset formula puts it, and the guard
// bytes after dst untouched (no out-of-bounds write). Each case prints one
// [XE_VNNI_PACK device] line.

enum class Source { NContiguous, KContiguous, NPadded, Rank2 };

const char* source_name(Source source) {
  switch (source) {
    case Source::NContiguous: return "N-contiguous";
    case Source::KContiguous: return "K-contiguous";
    case Source::NPadded:     return "N-contiguous+pad16";
    case Source::Rank2:       return "K-contiguous-rank2";
  }
  return "?";
}

constexpr size_t kGuardBytes = 4096;
constexpr uint8_t kGuardValue = 0xA5;

template <int Bits, int G>
bool check_device_pack(int N, int K, int L, Source source, sycl::queue& Q) {
  using Pack    = XeVnniPack<Bits, G>;
  using Element = RawElement<Bits>;
  if (source == Source::Rank2) L = 1;
  const int64_t matrix = int64_t(N) * K;
  const int64_t packed_matrix = Pack::rows(N, Pack::padded_k(K)) * Pack::kRowElements;
  const size_t bytes   = size_t(packed_matrix * L * Bits / 8);
  const int64_t ld     = source == Source::NPadded ? N + 16 : N;   // padded leading dimension
  const int64_t source_elements = source == Source::NPadded ? int64_t(L) * K * ld : matrix * L;
  const size_t source_bytes = size_t(source_elements * Bits / 8);

  std::mt19937 rng(97 + Bits * 31 + G * 7 + N + K * 3 + L * 5 + int(source));
  std::vector<uint32_t> values(size_t(matrix * L));
  std::vector<uint8_t> source_host(source_bytes, 0);
  auto source_offset = [&](int64_t l, int64_t n, int64_t k) -> int64_t {
    switch (source) {
      case Source::NContiguous: return l * matrix + k * N + n;
      case Source::NPadded:     return l * K * ld + k * ld + n;
      default:                  return l * matrix + n * K + k;   // K-contiguous, rank 2
    }
  };
  for (int l = 0; l < L; ++l)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) {
        const uint32_t value = rng() & ((1u << Bits) - 1u);
        values[size_t(l * matrix + int64_t(n) * K + k)] = value;
        set_element<Bits>(source_host, source_offset(l, n, k), value);
      }

  auto make_view = [&](void const* base) {
    auto pointer = make_gmem_ptr<Element>(base);
    switch (source) {
      case Source::NContiguous:
        return make_tensor(pointer, make_layout(make_shape(N, K, L), make_stride(int64_t(1), int64_t(N), matrix)));
      case Source::NPadded:
        return make_tensor(pointer, make_layout(make_shape(N, K, L), make_stride(int64_t(1), ld, int64_t(K) * ld)));
      default:
        return make_tensor(pointer, make_layout(make_shape(N, K, L), make_stride(int64_t(K), int64_t(1), matrix)));
    }
  };

  std::vector<uint8_t> host(bytes, 0x11);
  bool host_ok;
  if (source == Source::Rank2)
    host_ok = xe_vnni_pack<G>(make_view(source_host.data())(_, _, 0), host.data(), bytes);
  else
    host_ok = xe_vnni_pack<G>(make_view(source_host.data()), host.data(), bytes);
  EXPECT_TRUE(host_ok);

  auto* source_device = sycl::malloc_device<uint8_t>(source_bytes, Q);
  auto* packed_device = sycl::malloc_device<uint8_t>(bytes + kGuardBytes, Q);
  Q.memcpy(source_device, source_host.data(), source_bytes);
  Q.memset(packed_device, kGuardValue, bytes + kGuardBytes).wait();
  std::optional<sycl::event> packed;
  if (source == Source::Rank2)
    packed = xe_vnni_pack<G>(Q, make_view(source_device)(_, _, 0), packed_device, bytes);
  else
    packed = xe_vnni_pack<G>(Q, make_view(source_device), packed_device, bytes);
  EXPECT_TRUE(packed.has_value());
  if (packed) packed->wait();
  std::vector<uint8_t> device(bytes + kGuardBytes);
  Q.memcpy(device.data(), packed_device, bytes + kGuardBytes).wait();
  sycl::free(source_device, Q);
  sycl::free(packed_device, Q);

  int64_t host_mismatches = 0;
  for (size_t i = 0; i < bytes; ++i) host_mismatches += device[i] != host[i];
  int64_t reference_mismatches = 0;
  for (int l = 0; l < L; ++l)
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < Pack::padded_k(K); ++k)   // zeros at a K tail's padding
        reference_mismatches +=
            element_at<Bits>(device, l * packed_matrix + reference_offset<Bits, G>(N, n, k)) !=
            (k < K ? values[size_t(l * matrix + int64_t(n) * K + k)] : 0u);
  bool guard_ok = true;
  for (size_t i = bytes; i < bytes + kGuardBytes; ++i) guard_ok &= device[i] == kGuardValue;

  const bool ok = host_ok && packed && host_mismatches == 0 && reference_mismatches == 0 && guard_ok;
  report("[XE_VNNI_PACK device] bits=%-2d G=%d N=%-4d K=%-4d L=%d src=%-18s bytes=%-8zu "
              "host_mismatch=%lld reference_mismatch=%lld guard=%s %s\n",
              Bits, G, N, K, L, source_name(source), bytes, (long long)host_mismatches,
              (long long)reference_mismatches, guard_ok ? "intact" : "OVERWRITTEN", ok ? "PASS" : "FAIL");
  EXPECT_EQ(host_mismatches, 0) << "device and host packs differ";
  EXPECT_EQ(reference_mismatches, 0) << "device pack misplaces elements";
  EXPECT_TRUE(guard_ok) << "device pack wrote past dst";
  return ok;
}

// Runtime (bits, G) -> check_device_pack<Bits, G>.
bool check_device_pack_any(int bits, int G, int N, int K, int L, Source source, sycl::queue& Q) {
  switch (bits * 10 + G) {
    case 41:  return check_device_pack<4, 1>(N, K, L, source, Q);
    case 42:  return check_device_pack<4, 2>(N, K, L, source, Q);
    case 81:  return check_device_pack<8, 1>(N, K, L, source, Q);
    case 82:  return check_device_pack<8, 2>(N, K, L, source, Q);
    case 161: return check_device_pack<16, 1>(N, K, L, source, Q);
    case 162: return check_device_pack<16, 2>(N, K, L, source, Q);
    case 164: return check_device_pack<16, 4>(N, K, L, source, Q);
  }
  ADD_FAILURE() << "no instantiation for bits=" << bits << " G=" << G;
  return false;
}

int group_k(int bits, int G) { return G * 256 / bits; }

// Every (bits, G) check_device_pack_any instantiates, and every source layout.
struct PackWidth { int bits, G; };
constexpr PackWidth kPackWidths[] = {{4, 1}, {4, 2}, {8, 1}, {8, 2}, {16, 1}, {16, 2}, {16, 4}};
constexpr Source kSources[] = {Source::NContiguous, Source::KContiguous, Source::NPadded, Source::Rank2};

// check_device_pack_any of one shape from every source layout; the number that passed.
int check_device_pack_every_source(int bits, int G, int N, int K, int L, sycl::queue& Q) {
  int passed = 0;
  for (Source source : kSources) passed += check_device_pack_any(bits, G, N, K, L, source, Q);
  return passed;
}

// check_device_pack_any of `cases` random (width, N, K, L, source), K from
// random_k(rng, width); the number that passed.
template <class RandomK>
int check_random_device_packs(uint32_t seed, int cases, RandomK random_k, sycl::queue& Q) {
  std::mt19937 rng(seed);
  int passed = 0;
  for (int c = 0; c < cases; ++c) {
    const PackWidth w = kPackWidths[rng() % 7];
    const int N = 16 * int(1 + rng() % 12);
    const int K = random_k(rng, w);
    const int L = int(1 + rng() % 4);
    const Source source = Source(rng() % 4);
    passed += check_device_pack_any(w.bits, w.G, N, K, L, source, Q);
  }
  return passed;
}

// Hash of (l, n, k) to a Bits-wide value, identical on host and device, for the
// large case that is too big to keep a host copy of its values.
CUTE_HOST_DEVICE uint32_t large_value(int64_t l, int64_t n, int64_t k) {
  uint32_t h = uint32_t(l) * 0x9E3779B1u ^ uint32_t(n) * 0x85EBCA77u ^ uint32_t(k) * 0xC2B2AE3Du;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return h & 0xFu;
}

} // namespace

TEST(CuTe_Xe, VNNI_PACK_device_matches_host) {
  sycl::queue Q = compat::get_default_queue();
  for (auto [bits, G] : kPackWidths) {
    const int gk = group_k(bits, G);
    struct Shape3 { int N, K, L; };
    const Shape3 shapes[] = {{16, gk, 1},            // the smallest packable matrix
                             {48, 5 * gk, 3},        // odd block counts
                             {112, 3 * gk, 8},       // many experts
                             {256, 1024 / gk * gk, 2}};  // MoE-sized N, K
    for (auto [N, K, L] : shapes) check_device_pack_every_source(bits, G, N, K, L, Q);
  }
}

TEST(CuTe_Xe, VNNI_PACK_device_random_shapes) {
  sycl::queue Q = compat::get_default_queue();
  const int cases = 64;
  const int passed = check_random_device_packs(2026, cases, [](std::mt19937& rng, PackWidth w) {
    return group_k(w.bits, w.G) * int(1 + rng() % 6);
  }, Q);
  report("[XE_VNNI_PACK device] random shapes: %d/%d PASS\n", passed, cases);
}

TEST(CuTe_Xe, VNNI_PACK_device_out_of_order_queue) {
  sycl::queue in_order = compat::get_default_queue();
  sycl::queue out_of_order(in_order.get_context(), in_order.get_device());
  check_device_pack<8, 1>(80, 224, 3, Source::KContiguous, out_of_order);
  check_device_pack<16, 2>(64, 160, 2, Source::NContiguous, out_of_order);
  check_device_pack<4, 1>(48, 320, 2, Source::NPadded, out_of_order);
}

// An fp4 batch of more than 2^31 elements (int64 expert offsets and work-item
// index): filled on the device from a hash of (l, n, k), packed on the device and
// checked against reference_offset: the first and the last expert in full, plus
// random samples across the whole batch.
TEST(CuTe_Xe, VNNI_PACK_device_large_batched) {
  sycl::queue Q = compat::get_default_queue();
  using Element = RawElement<4>;
  const int N = 2048, K = 7168, L = 160;
  const int64_t matrix = int64_t(N) * K;
  const int64_t elements = matrix * L;
  ASSERT_GT(elements, int64_t(1) << 31);
  const size_t bytes = size_t(elements / 2);

  auto* source = sycl::malloc_device<uint8_t>(bytes, Q);
  auto* packed = sycl::malloc_device<uint8_t>(bytes, Q);
  ASSERT_NE(source, nullptr);
  ASSERT_NE(packed, nullptr);
  // K-contiguous source: byte b holds elements 2b (low nibble) and 2b + 1.
  Q.parallel_for<LargeFillName>(sycl::range<1>(bytes), [=](sycl::id<1> id) {
    uint8_t byte = 0;
    for (int half = 0; half < 2; ++half) {
      const int64_t e = int64_t(id[0]) * 2 + half;
      const int64_t l = e / matrix, n = (e % matrix) / K, k = e % K;
      byte |= uint8_t(large_value(l, n, k) << (4 * half));
    }
    source[id[0]] = byte;
  }).wait();

  auto view = make_tensor(make_gmem_ptr<Element>(static_cast<void const*>(source)),
                          make_layout(make_shape(N, K, L), make_stride(int64_t(K), int64_t(1), matrix)));
  auto done = xe_vnni_pack<1>(Q, view, packed, bytes);
  ASSERT_TRUE(done.has_value());
  done->wait();
  std::vector<uint8_t> image(bytes);
  Q.memcpy(image.data(), packed, bytes).wait();
  sycl::free(source, Q);
  sycl::free(packed, Q);

  int64_t checked = 0, mismatches = 0;
  auto check = [&](int64_t l, int64_t n, int64_t k) {
    ++checked;
    mismatches += element_at<4>(image, l * matrix + reference_offset<4, 1>(N, n, k)) != large_value(l, n, k);
  };
  for (int64_t l : {int64_t(0), int64_t(L - 1)})
    for (int64_t n = 0; n < N; ++n)
      for (int64_t k = 0; k < K; ++k) check(l, n, k);
  std::mt19937_64 rng(31);
  for (int i = 0; i < (1 << 22); ++i) check(int64_t(rng() % L), int64_t(rng() % N), int64_t(rng() % K));
  report("[XE_VNNI_PACK device] large batch bits=4 G=1 N=%d K=%d L=%d elements=%lld (> 2^31) "
              "bytes=%zu checked=%lld (experts 0 and %d in full + 4194304 random) mismatches=%lld %s\n",
              N, K, L, (long long)elements, bytes, (long long)checked, L - 1, (long long)mismatches,
              mismatches == 0 ? "PASS" : "FAIL");
  EXPECT_EQ(mismatches, 0);
}

TEST(CuTe_Xe, VNNI_PACK_device_rejects_bad_shapes) {
  sycl::queue Q = compat::get_default_queue();
  // Room for any image, so only the shape can be what is rejected.
  auto none = [&](auto view) { return !xe_vnni_pack<1>(Q, view, nullptr, SIZE_MAX).has_value(); };
  auto n_bad = make_tensor(make_gmem_ptr<uint8_t>(static_cast<void const*>(nullptr)),
                           make_layout(make_shape(24, 64), make_stride(_1{}, 24)));
  auto fp4_n_bad = make_tensor(make_gmem_ptr<uint4_t>(static_cast<void const*>(nullptr)),
                               make_layout(make_shape(40, 128), make_stride(_1{}, 40)));
  const bool rejected_n = none(n_bad), rejected_fp4 = none(fp4_n_bad);
  report("[XE_VNNI_PACK device] rejects N=24 (8-bit): %s, N=40 (4-bit): %s\n",
              rejected_n ? "yes" : "NO", rejected_fp4 ? "yes" : "NO");
  EXPECT_TRUE(rejected_n);    // N not whole 16-lane blocks
  EXPECT_TRUE(rejected_fp4);
}

TEST(CuTe_Xe, VNNI_PACK_gemm_bf16) {
  EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 1>(64, 128, 256)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_bf16_atom_pairs) {
  EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 2>(64, 128, 256)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_fp8_e4m3) {
  EXPECT_TRUE((run_packed_b_gemm<float_e4m3_t, float_e4m3_t, 1>(64, 128, 512)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_fp4_e2m1) {
  EXPECT_TRUE((run_packed_b_gemm<float_e2m1_t, float_e2m1_t, 1>(64, 128, 1024)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_bf16_device_pack) {
  EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 1>(64, 128, 256, true)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_bf16_atom_pairs_device_pack) {
  EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 2>(64, 128, 256, true)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_fp8_e4m3_device_pack) {
  EXPECT_TRUE((run_packed_b_gemm<float_e4m3_t, float_e4m3_t, 1>(64, 128, 512, true)));
}

TEST(CuTe_Xe, VNNI_PACK_gemm_fp4_e2m1_device_pack) {
  EXPECT_TRUE((run_packed_b_gemm<float_e2m1_t, float_e2m1_t, 1>(64, 128, 1024, true)));
}

#if defined(CUTE_TEST_XE_VNNI_PACK_K_TAIL)

// ---------------------------------------------------------------------------------------
// K tails: K not whole atom groups packs with zeros up to padded_k(K). The checks above
// cover the padding (layout and rows over padded_k, zeros there in every image), so
// these cases run them at K tails, including MoE down projections
// (K = 80, 160, 176, 288, 352), on the host and on the device.

TEST(CuTe_Xe, VNNI_PACK_k_tail_padded_k) {
  static_assert(XeVnniPack<4, 1>::padded_k(288) == 320);   // 4.5 fp4 atoms -> 5
  static_assert(XeVnniPack<4, 1>::padded_k(576) == 576);   // whole atoms: unchanged
  static_assert(XeVnniPack<4, 1>::padded_k(80) == 128);
  static_assert(XeVnniPack<8, 1>::padded_k(288) == 288);
  static_assert(XeVnniPack<8, 1>::padded_k(80) == 96);
  static_assert(XeVnniPack<16, 2>::padded_k(48) == 64);    // bf16 atom pairs (32 K)
  static_assert(XeVnniPack<16, 1>::padded_k(1) == 16);
  static_assert(XeVnniPack<4, 1>::can_pack(32, 96));
}

TEST(CuTe_Xe, VNNI_PACK_k_tail_layout) {
  check_layout<4, 1>(16, 8);
  check_layout<4, 1>(48, 288);
  check_layout<4, 1>(32, 80);
  check_layout<4, 2>(32, 176);
  check_layout<8, 1>(16, 4);
  check_layout<8, 1>(80, 176);
  check_layout<8, 2>(48, 80);
  check_layout<16, 1>(16, 2);
  check_layout<16, 1>(64, 88);
  check_layout<16, 2>(16, 48);
  check_layout<16, 2>(112, 176);
  check_layout<16, 4>(32, 80);
}

TEST(CuTe_Xe, VNNI_PACK_k_tail_any_source_layout) {
  for (int K : {8, 80, 160, 176, 288, 352, 1000}) {
    check_pack<4, 1>(48, K, 3);
    check_pack<4, 2>(32, K, 2);
    check_pack<8, 1>(64, K, 3);
    check_pack<8, 2>(32, K, 2);
    check_pack<16, 1>(32, K, 2);
    check_pack<16, 2>(48, K, 3);
    check_pack<16, 4>(16, K, 2);
  }
  // Odd K: whole elements, not whole dwords (an fp4 K-contiguous source row starts
  // mid-byte).
  for (int K : {1, 3, 77, 289}) {
    check_pack<4, 1>(16, K, 3);
    check_pack<8, 1>(32, K, 2);
    check_pack<16, 2>(16, K, 2);
  }
}

TEST(CuTe_Xe, VNNI_PACK_k_tail_device_matches_host) {
  sycl::queue Q = compat::get_default_queue();
  struct Shape3 { int N, K, L; };
  const Shape3 shapes[] = {{2560, 160, 3}, {2560, 80, 4}, {5120, 288, 2},   // MoE down projections
                           {4096, 352, 2}, {4096, 176, 3},
                           {16, 8, 1}, {48, 1000, 5}, {112, 77, 8}};
  int passed = 0, cases = 0;
  for (auto [bits, G] : kPackWidths)
    for (auto [N, K, L] : shapes) {
      cases += int(std::size(kSources));
      passed += check_device_pack_every_source(bits, G, N, K, L, Q);
    }
  report("[XE_VNNI_PACK device] K tails: %d/%d PASS\n", passed, cases);
}

TEST(CuTe_Xe, VNNI_PACK_k_tail_device_random_shapes) {
  sycl::queue Q = compat::get_default_queue();
  const int cases = 128;
  // Any K, tails of every length.
  const int passed = check_random_device_packs(1574, cases, [](std::mt19937& rng, PackWidth) {
    return int(1 + rng() % 700);
  }, Q);
  report("[XE_VNNI_PACK device] K tail random shapes: %d/%d PASS\n", passed, cases);
}

TEST(CuTe_Xe, VNNI_PACK_k_tail_device_out_of_order_queue) {
  sycl::queue in_order = compat::get_default_queue();
  sycl::queue out_of_order(in_order.get_context(), in_order.get_device());
  check_device_pack<8, 1>(80, 176, 3, Source::KContiguous, out_of_order);
  check_device_pack<16, 2>(64, 80, 2, Source::NContiguous, out_of_order);
  check_device_pack<4, 1>(48, 288, 2, Source::NPadded, out_of_order);
}

// The GEMM contract at K tails: the loader reads the padded image's last K group
// (zeros past K) against A's out-of-bounds zeros. Host and device packs.
TEST(CuTe_Xe, VNNI_PACK_k_tail_gemm) {
  for (bool device_pack : {false, true}) {
    for (int K : {80, 176, 48, 16 + 256})
      EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 1>(64, 128, K, device_pack))) << "K=" << K;
    for (int K : {80, 176, 48, 16 + 256})
      EXPECT_TRUE((run_packed_b_gemm<bfloat16_t, bfloat16_t, 2>(64, 128, K, device_pack))) << "K=" << K;
    for (int K : {80, 176, 288, 16 + 512})
      EXPECT_TRUE((run_packed_b_gemm<float_e4m3_t, float_e4m3_t, 1>(64, 128, K, device_pack))) << "K=" << K;
    for (int K : {80, 160, 176, 288, 352, 1000})
      EXPECT_TRUE((run_packed_b_gemm<float_e2m1_t, float_e2m1_t, 1>(64, 128, K, device_pack))) << "K=" << K;
  }
}

// A dst smaller than the image (XeVnniPack::bytes, the K tail's padding included) is
// refused, on the host and on the device, and nothing is written.
TEST(CuTe_Xe, VNNI_PACK_rejects_small_dst) {
  using Pack = XeVnniPack<4, 1>;
  const int N = 32, K = 96;                           // K tail: padded_k = 128
  const size_t image = size_t(Pack::bytes(N, K));
  ASSERT_EQ(image, size_t(N) * 128 / 2);
  std::vector<uint8_t> source(size_t(N) * K / 2), packed(image, 0x5A);
  auto view = make_tensor(make_gmem_ptr<uint4_t>(static_cast<void const*>(source.data())),
                          make_layout(make_shape(N, K), make_stride(int64_t(K), _1{})));
  EXPECT_FALSE((xe_vnni_pack<1>(view, packed.data(), source.size())));  // fits the source, not the padding
  EXPECT_FALSE((xe_vnni_pack<1>(view, packed.data(), image - 1)));
  EXPECT_TRUE(std::all_of(packed.begin(), packed.end(), [](uint8_t b) { return b == 0x5A; }));
  EXPECT_TRUE((xe_vnni_pack<1>(view, packed.data(), image)));

  sycl::queue Q = compat::get_default_queue();
  auto* source_device = sycl::malloc_device<uint8_t>(source.size(), Q);
  auto* packed_device = sycl::malloc_device<uint8_t>(image, Q);
  auto device_view = make_tensor(make_gmem_ptr<uint4_t>(static_cast<void const*>(source_device)),
                                 make_layout(make_shape(N, K), make_stride(int64_t(K), _1{})));
  EXPECT_FALSE((xe_vnni_pack<1>(Q, device_view, packed_device, image - 1).has_value()));
  auto done = xe_vnni_pack<1>(Q, device_view, packed_device, image);
  EXPECT_TRUE(done.has_value());
  if (done) done->wait();
  sycl::free(source_device, Q);
  sycl::free(packed_device, Q);
}

#endif // CUTE_TEST_XE_VNNI_PACK_K_TAIL

#else

TEST(CuTe_Xe, VNNI_PACK_SKIPPED) {
  GTEST_SKIP() << "XeVnniPack is Xe3 only; requires a SYCL_TARGET_INTEL_GPU_CRI build. skipped";
}

#endif
