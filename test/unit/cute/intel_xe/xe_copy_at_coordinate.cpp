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

// Block 2D load/store/prefetch through cute::copy / cute::prefetch at an element coordinate, into
// and from per-work-item register tensors of the ValType or of a wider register type, on rank-2 and
// batched rank-3 gmem tensors. Expected registers come from the atom's (thr, val) layouts.
// prefetch has no visible result: its test only checks that a load after it is correct.

#include <cute/tensor.hpp>
#include <cute/atom/copy_atom.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/arch/copy_xe_2d.hpp>
#include <cute/util/compat.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "cutlass_unit_test.h"

using namespace cute;
using namespace compat::experimental;

// Kernel names need external linkage: g++ as host compiler rejects them in an anonymous namespace.
template <class...> class LoadAtCoordinateName;
template <class...> class StoreAtCoordinateName;

namespace {

constexpr int kSgSize = intel::sg_size;

// 16-bit source matrices: kBatches of kRows x kCols in a kPitch-element pitch, kPadRows readable
// rows past the end of each. Padding is filled nonzero so zero fill is the hardware's, not the
// memory's.
constexpr int kRows = 40;
constexpr int kCols = 56;
constexpr int kPitch = 64;
constexpr int kPadRows = 16;
constexpr int kBatches = 2;
constexpr int kBatchStride = (kRows + kPadRows) * kPitch;
constexpr uint16_t kPadValue = 0xffff;

// Store matrices: kBatches of kStoreRows rows of kStoreWidthBytes in a kStorePitchBytes pitch,
// with canary rows past the end of each.
constexpr int kStoreRows = 20;
constexpr int kStoreWidthBytes = 96;
constexpr int kStorePitchBytes = 128;
constexpr int kStorePadRows = 8;

template <class T> constexpr T kCanary = T(-1);
// Stored value of tile i, work-item t, value v: (i + 1) * kTileValueScale<T> + t * values + v.
template <class T> constexpr int kTileValueScale = 100000;
template <> constexpr int kTileValueScale<uint16_t> = 4096;

template <class Op, class T>
using HandTraits = Copy_Traits<Op, _1, _0, T, Stride<_0, _0>>;

template <class Op, class T>
using AtomOf = Copy_Atom<HandTraits<Op, T>, T>;

// Bytes of one work-item's registers for one atom.
template <class Op>
constexpr int kRegBytes = Op::AtomWidth * Op::AtomHeight * Op::CopyBits / (8 * kSgSize);

struct Coord3 { int row, col, batch; };

// The atom's source coordinate tensor at `coord`: NumValSrc ValType elements along the columns.
template <class Atom, class Coord>
auto coord_tensor(Coord const& coord) {
  return make_tensor(make_inttuple_iter(coord), make_layout(Int<Atom::NumValSrc>{}, E<1>{}));
}

template <int N, class R>
auto reg_tensor(R* regs) {
  return make_tensor(make_rmem_ptr(regs), make_layout(Int<N>{}));
}

uint16_t source_value(int row, int col, int batch) {
  return uint16_t(1 + (batch * kRows + row) * kCols + col);
}

// gmem tensor: (rows, cols) for kRank 2, (rows, cols, batches) for kRank 3.
template <int kRank, class T>
auto make_gmem(T* base, int rows, int cols, int pitch, int batch_stride) {
  if constexpr (kRank == 2) {
    return make_tensor(make_gmem_ptr(base), make_layout(make_shape(rows, cols), make_stride(pitch, _1{})));
  } else {
    return make_tensor(make_gmem_ptr(base), make_layout(make_shape(rows, cols, kBatches),
                                                        make_stride(pitch, _1{}, batch_stride)));
  }
}

template <int kRank>
auto coord_at(int const* c) {
  if constexpr (kRank == 2) {
    return make_coord(c[0], c[1]);
  } else {
    return make_coord(c[0], c[1], c[2]);
  }
}

// kRank 3 needs kTiled: hand-built traits are rank 2.
template <class Op, class T, class R, bool kTiled, int kRank, class PrefetchOp>
void load_at_coordinate_kernel(T* base, int rows, int cols, int pitch, int batch_stride,
                               int const* coords, int num, R* out) {
  int lane = int(sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_local_id(0));
  auto gmem = make_gmem<kRank>(base, rows, cols, pitch, batch_stride);
  constexpr int kRegs = kRegBytes<Op> / sizeof(R);

  auto run = [&](auto const& atom) {
    for (int i = 0; i < num; ++i) {
      auto coord = coord_at<kRank>(coords + 3 * i);
      if constexpr (!std::is_void_v<PrefetchOp>) {
        using PrefetchAtom = AtomOf<PrefetchOp, T>;
        prefetch(PrefetchAtom{HandTraits<PrefetchOp, T>(gmem)}, coord_tensor<PrefetchAtom>(coord));
      }
      R regs[kRegs];
      auto dst = reg_tensor<kRegs>(regs);
      copy(atom, coord_tensor<AtomOf<Op, T>>(coord), dst);
      CUTE_UNROLL
      for (int k = 0; k < kRegs; ++k) {
        out[(i * kSgSize + lane) * kRegs + k] = regs[k];
      }
    }
  };
  if constexpr (kTiled) {
    run(make_block_2d_copy(Op{}, gmem));
  } else {
    run(AtomOf<Op, T>{HandTraits<Op, T>(gmem)});
  }
}

// Loads atom tiles at `coords` and checks every work-item's registers against the atom's
// ValLayoutDst, with zero outside the matrix. ValLayoutDst(t, v) describes the registers as a
// SIMD vector of T: value v of lane t is T slot v * sg_size + t of the register block. Register k
// of work-item w in the R view holds T slots (k * sg_size + w) * q + h, h < q = sizeof(R) / sizeof(T).
template <class Op, class R, bool kTiled = false, int kRank = 2, class PrefetchOp = void>
void check_load(std::vector<Coord3> const& coords) {
  static_assert(kRank == 2 || kTiled);
  using T = uint16_t;
  using Atom = AtomOf<Op, T>;
  constexpr int kNumVal = Atom::NumValDst;
  static_assert(kNumVal * sizeof(T) == kRegBytes<Op>);
  constexpr int kRegs = kRegBytes<Op> / sizeof(R);
  constexpr int kTileCols = Op::AtomWidth * Op::CopyBits / sizeof_bits_v<T>;

  std::vector<T> host_src(kBatches * kBatchStride, kPadValue);
  for (int b = 0; b < kBatches; ++b) {
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        host_src[b * kBatchStride + r * kPitch + c] = source_value(r, c, b);
      }
    }
  }
  std::vector<int> host_coords;
  for (auto [row, col, batch] : coords) {
    host_coords.insert(host_coords.end(), {row, col, batch});
  }
  int num = int(coords.size());

  cutlass::device_vector<T> src(host_src.size());
  cutlass::device_vector<int> dev_coords(host_coords.size());
  cutlass::device_vector<R> out(num * kSgSize * kRegs);
  compat::memcpy(src.data(), host_src.data(), host_src.size() * sizeof(T));
  compat::memcpy(dev_coords.data(), host_coords.data(), host_coords.size() * sizeof(int));
  compat::wait();

  launch<load_at_coordinate_kernel<Op, T, R, kTiled, kRank, PrefetchOp>,
         LoadAtCoordinateName<Op, R, Int<kTiled>, Int<kRank>, PrefetchOp>>(
      launch_policy{compat::dim3(1), compat::dim3(kSgSize), kernel_properties{sycl_exp::sub_group_size<kSgSize>}},
      src.data(), kRows, kCols, kPitch, kBatchStride, dev_coords.data(), num, out.data());
  compat::wait_and_throw();

  std::vector<R> host_out(out.size());
  compat::memcpy(host_out.data(), out.data(), host_out.size() * sizeof(R));
  compat::wait();
  std::vector<T> got(num * kSgSize * kNumVal);
  std::memcpy(got.data(), host_out.data(), got.size() * sizeof(T));

  auto layout = typename Atom::ValLayoutDst{};
  constexpr int q = sizeof(R) / sizeof(T);
  for (int i = 0; i < num; ++i) {
    for (int w = 0; w < kSgSize; ++w) {
      for (int k = 0; k < kRegs; ++k) {
        for (int h = 0; h < q; ++h) {
          int slot = (k * kSgSize + w) * q + h;
          int e = layout(slot % kSgSize, slot / kSgSize);
          int r = coords[i].row + e / kTileCols;
          int c = coords[i].col + e % kTileCols;
          T expected = (r < kRows && c < kCols) ? source_value(r, c, coords[i].batch) : T(0);
          EXPECT_EQ(got[(i * kSgSize + w) * kNumVal + k * q + h], expected)
              << "coord (" << coords[i].row << ", " << coords[i].col << ", " << coords[i].batch << ") work-item " << w
              << " register " << k << " part " << h;
        }
      }
    }
  }
}

// The single-chunk GDN prefill's tile shapes: two 16x16 blocks of 16-bit values.
using LoadRows = XE_LOAD_2D<16, 16, 32, 16>;
using LoadVnni = XE_LOAD_2D_VNNI<16, 16, 32, 16>;
using LoadTransposed = XE_LOAD_2D_TRANSPOSE<32, 16, 16>;
using PrefetchRows = XE_PREFETCH_2D<16, 16, 32>;
using StoreState = XE_STORE_2D<32, 8, 16>;

// Inside the matrix, nonzero and unequal row and column. Columns are multiples of 8 so the
// 32-bit transposed load gets a dword x offset that is a multiple of 4.
std::vector<Coord3> const kInside = {{3, 8, 0}, {7, 16, 0}};
// Across the bottom and right edges.
std::vector<Coord3> const kAcrossEdges = {{30, 40, 0}, {32, 24, 0}};
// Second batch: inside and across the bottom and right edges.
std::vector<Coord3> const kBatched = {{3, 8, 1}, {30, 40, 1}};

// Value j of a work-item is T part j % q of register j / q, q = sizeof(R) / sizeof(T).
template <class Op, class T, class R, bool kTiled, int kRank>
void store_at_coordinate_kernel(T* base, int rows, int cols, int pitch, int batch_stride,
                                int const* coords, int num) {
  int lane = int(sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_local_id(0));
  auto gmem = make_gmem<kRank>(base, rows, cols, pitch, batch_stride);
  constexpr int q = sizeof(R) / sizeof(T);
  constexpr int kNumVal = kRegBytes<Op> / sizeof(T);
  constexpr int kRegs = kNumVal / q;

  auto run = [&](auto const& atom) {
    for (int i = 0; i < num; ++i) {
      R regs[kRegs];
      CUTE_UNROLL
      for (int k = 0; k < kRegs; ++k) {
        if constexpr (q == 1) {
          regs[k] = T((i + 1) * kTileValueScale<T> + lane * kNumVal + k);
        } else {
          static_assert(std::is_same_v<T, uint16_t> && std::is_same_v<R, uint32_t>);
          R lo = T((i + 1) * kTileValueScale<T> + lane * kNumVal + 2 * k);
          R hi = T((i + 1) * kTileValueScale<T> + lane * kNumVal + 2 * k + 1);
          regs[k] = lo | (hi << 16);
        }
      }
      auto src = reg_tensor<kRegs>(regs);
      auto dst = coord_tensor<AtomOf<Op, T>>(coord_at<kRank>(coords + 3 * i));
      copy(atom, src, dst);
    }
  };
  if constexpr (kTiled) {
    run(make_block_2d_copy(Op{}, gmem));
  } else {
    run(AtomOf<Op, T>{HandTraits<Op, T>(gmem)});
  }
}

// Stores non-overlapping atom tiles at `coords` from R registers (value j of work-item t is T slot
// (j / q * sg_size + t) * q + j % q, as in check_load) and checks the whole buffer: tile elements
// inside the matrix hold the value the atom's ValLayoutSrc maps there, the rest (including the
// pitch padding and the rows past the end) keep the canary.
template <class Op, class T, class R = T, bool kTiled = false, int kRank = 2>
void check_store(std::vector<Coord3> const& coords) {
  static_assert(kRank == 2 || kTiled);
  using Atom = AtomOf<Op, T>;
  constexpr int kNumVal = Atom::NumValSrc;
  static_assert(kNumVal * sizeof(T) == kRegBytes<Op>);
  constexpr int kTileCols = Op::AtomWidth * Op::CopyBits / sizeof_bits_v<T>;
  constexpr int kStoreCols = kStoreWidthBytes / sizeof(T);
  constexpr int kStorePitch = kStorePitchBytes / sizeof(T);
  constexpr int kStoreBatchStride = (kStoreRows + kStorePadRows) * kStorePitch;

  std::vector<T> expected(kBatches * kStoreBatchStride, kCanary<T>);
  auto layout = typename Atom::ValLayoutSrc{};
  constexpr int q = sizeof(R) / sizeof(T);
  for (int i = 0; i < int(coords.size()); ++i) {
    for (int t = 0; t < kSgSize; ++t) {
      for (int v = 0; v < kNumVal; ++v) {
        int slot = (v / q * kSgSize + t) * q + v % q;
        int e = layout(slot % kSgSize, slot / kSgSize);
        int r = coords[i].row + e / kTileCols;
        int c = coords[i].col + e % kTileCols;
        if (r < kStoreRows && c < kStoreCols) {
          expected[coords[i].batch * kStoreBatchStride + r * kStorePitch + c] =
              T((i + 1) * kTileValueScale<T> + t * kNumVal + v);
        }
      }
    }
  }
  std::vector<int> host_coords;
  for (auto [row, col, batch] : coords) {
    host_coords.insert(host_coords.end(), {row, col, batch});
  }

  std::vector<T> host_dst(expected.size(), kCanary<T>);
  cutlass::device_vector<T> dst(host_dst.size());
  cutlass::device_vector<int> dev_coords(host_coords.size());
  compat::memcpy(dst.data(), host_dst.data(), host_dst.size() * sizeof(T));
  compat::memcpy(dev_coords.data(), host_coords.data(), host_coords.size() * sizeof(int));
  compat::wait();

  launch<store_at_coordinate_kernel<Op, T, R, kTiled, kRank>, StoreAtCoordinateName<Op, T, R, Int<kTiled>, Int<kRank>>>(
      launch_policy{compat::dim3(1), compat::dim3(kSgSize), kernel_properties{sycl_exp::sub_group_size<kSgSize>}},
      dst.data(), kStoreRows, kStoreCols, kStorePitch, kStoreBatchStride, dev_coords.data(), int(coords.size()));
  compat::wait_and_throw();
  compat::memcpy(host_dst.data(), dst.data(), host_dst.size() * sizeof(T));
  compat::wait();

  for (int b = 0; b < kBatches; ++b) {
    for (int r = 0; r < kStoreRows + kStorePadRows; ++r) {
      for (int c = 0; c < kStorePitch; ++c) {
        int idx = b * kStoreBatchStride + r * kStorePitch + c;
        EXPECT_EQ(host_dst[idx], expected[idx]) << "batch " << b << " row " << r << " col " << c;
      }
    }
  }
}

} // namespace

TEST(XE35_CuTe_Xe_CopyAtCoordinate, load_reads_the_tile_at_a_coordinate) {
  check_load<LoadRows, uint16_t>(kInside);
  check_load<LoadRows, uint16_t, true>(kInside);
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, vnni_load_reads_the_tile_at_a_coordinate) {
  check_load<LoadVnni, uint32_t>(kInside);
  check_load<LoadVnni, uint32_t, true>(kInside);
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, transposed_load_reads_the_tile_at_a_coordinate) {
  check_load<LoadTransposed, uint32_t>(kInside);
  check_load<LoadTransposed, uint32_t, true>(kInside);
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, load_zero_fills_outside_the_matrix) {
  check_load<LoadRows, uint16_t>(kAcrossEdges);
  check_load<LoadVnni, uint32_t>(kAcrossEdges);
  check_load<LoadTransposed, uint32_t>(kAcrossEdges);
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, prefetch_then_load_reads_the_tile) {
  check_load<LoadRows, uint16_t, false, 2, PrefetchRows>(kInside);
}

// Rank-3 gmem: the batch coordinate moves the payload base pointer.
TEST(XE35_CuTe_Xe_CopyAtCoordinate, batched_load_reads_the_tile_of_the_batch) {
  check_load<LoadRows, uint16_t, true, 3>(kBatched);
  check_load<LoadVnni, uint32_t, true, 3>(kBatched);
  check_load<LoadTransposed, uint32_t, true, 3>(kBatched);
}

// 16-bit values through the 32-bit store: coordinates are in 16-bit units, so the dword x offset
// (col / 2) must be a multiple of 4.
TEST(XE35_CuTe_Xe_CopyAtCoordinate, store_writes_the_tile_at_a_coordinate) {
  check_store<StoreState, float>({{2, 4, 0}});
  check_store<StoreState, float, float, true>({{2, 4, 0}});
  check_store<StoreState, uint16_t>({{2, 8, 0}});
  check_store<StoreState, uint16_t, uint16_t, true>({{2, 8, 0}});
}

// 16-bit values from 32-bit registers: each register is one work-item lane of the 32-bit store.
TEST(XE35_CuTe_Xe_CopyAtCoordinate, store_from_wide_registers_writes_the_tile) {
  check_store<StoreState, uint16_t, uint32_t>({{2, 8, 0}, {18, 8, 0}});
  check_store<StoreState, uint16_t, uint32_t, true>({{2, 8, 0}});
  check_store<StoreState, uint16_t, uint32_t, true, 3>({{2, 8, 1}, {18, 8, 1}});
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, store_skips_elements_outside_the_matrix) {
  check_store<StoreState, float>({{2, 4, 0}, {10, 16, 0}, {18, 4, 0}});
  check_store<StoreState, uint16_t>({{2, 8, 0}, {10, 24, 0}, {18, 8, 0}});
}

TEST(XE35_CuTe_Xe_CopyAtCoordinate, batched_store_writes_only_the_batch) {
  check_store<StoreState, float, float, true, 3>({{2, 4, 1}, {18, 4, 1}});
  check_store<StoreState, uint16_t, uint16_t, true, 3>({{2, 8, 1}, {18, 8, 1}});
}
