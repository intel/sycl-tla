/****************************************************************************************************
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
 ***************************************************************************************************/
/*! \file
    \brief Kernel launch of the Xe FMHA forward entry points: XeFmhaFwdLauncher turns
    FmhaFwdArguments into the kernel parameters (problem shape, paged KV metadata, scales,
    workspace) once and enqueues the kernel.
*/
#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cute/tensor.hpp>

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/sycl_event_manager.hpp"

#include "utils/mha_varlen.hpp"
#include "mha_fwd_arguments.hpp"
#include "kernel/mha_fwd_kernel.hpp"
#include "kernel/mha_fwd_tile_scheduler.hpp"
#include "utils/mha_port.hpp"

#if INTEL_TARGET_XE35
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
#endif

#include "device/mha_fwd_dispatch.hpp"

namespace MHA_NAMESPACE::device::detail {

using namespace cute;

/////////////////////////////////////////////////////////////////////////////////////////////////
// Launch
/////////////////////////////////////////////////////////////////////////////////////////////////

#if INTEL_TARGET_XE35
// On Xe3P (CRI), grf_size<512> falls back to IGC auto-GRF selection with register pressure
template <class Kernel, class = void>
struct fmha_use_max_regs_512 : std::false_type {};

template <class Kernel>
struct fmha_use_max_regs_512<Kernel, std::void_t<typename Kernel::CollectiveMainloop>>
    : std::bool_constant<Kernel::CollectiveMainloop::kIsDecodeTile> {};
#endif

// The GemmUniversalAdapter does not support flash attention, hence this launch function.
// `min_smem_size` raises the SLM reserved for the work-group above Kernel::SharedStorageSize.
template <class Kernel>
inline void fmha_launch_kernel(typename Kernel::Params params, sycl::queue queue, int min_smem_size = 0) {
  namespace syclex = sycl::ext::oneapi::experimental;

  dim3 const block = Kernel::get_block_shape();
  dim3 const grid = Kernel::get_grid_shape(params);
  int smem_size = std::max<int>(Kernel::SharedStorageSize, min_smem_size);

  const auto sycl_block = compat::dim3(block.x, block.y, block.z);
  const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

  compat::experimental::launch_properties launch_props {
    syclex::work_group_scratch_size(smem_size),
  };
  auto launch_with_props = [&](auto kernel_props) {
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    // Internal debug/profiling switch only; frameworks need not define it, and when unset it costs nothing.
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, params);
    EventManager::getInstance().addEvent(event);
#else
    compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel, false>(policy, queue, params);
#endif
  };
#if INTEL_TARGET_XE35
  if constexpr (fmha_use_max_regs_512<Kernel>::value) {
    launch_with_props(compat::experimental::kernel_properties{
      syclex::sub_group_size<cute::intel::sg_size>,
      MHA_MAX_REGISTERS(512)
    });
  } else {
    launch_with_props(compat::experimental::kernel_properties{
      syclex::sub_group_size<cute::intel::sg_size>,
      MHA_GRF_SIZE(512)
    });
  }
#else
  launch_with_props(compat::experimental::kernel_properties{
    syclex::sub_group_size<cute::intel::sg_size>,
    MHA_GRF_SIZE(256)
  });
#endif
}

// FmhaFwdOperation of one kernel: kernel parameters plus the device metadata they point to.
template <class FMHAKernel, bool isVarLen = false, class ReductionKernel = void,
          bool DecodeVarLen_ = false>
class XeFmhaFwdLauncher : public FmhaFwdOperation {
public:
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;
  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  static constexpr bool F8kvF16mma = CollectiveMainloop::F8kvF16mma;
  static constexpr bool PerTensorScale = CollectiveMainloop::PerTensorScale;
  static constexpr bool BlockScale = FMHAKernel::BlockScale;
  static constexpr bool PacksGqa = FMHAKernel::kPacksGqa;
  static constexpr bool IsPersistent = is_same_v<typename FMHAKernel::TileScheduler, MHA_NAMESPACE::kernel::XeFHMAIndividualPersistentTileScheduler>;
  // Decode semantics are independent of whether the kernel splits KV.
  static constexpr bool DecodeVarLen = isVarLen && (IsPersistent || DecodeVarLen_);
  // Formats whose kernels read the per-tensor descales; the others get null (1).
  static constexpr bool ReadsDescaleQ = PerTensorScale;
  static constexpr bool ReadsDescaleKV = PerTensorScale || (F8kvF16mma && !BlockScale);

  using ProblemShapeType = MHA_NAMESPACE::kernel::FMHAProblemShape<isVarLen>;

  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ = decltype(cute::stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(cute::stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(cute::stride(typename CollectiveMainloop::TensorScaleV{}));

  cutlass::Status initialize(FmhaFwdArguments const& args, cutlass::KernelHardwareInfo const& hw_info) {
    constexpr int kv_tile_size = CollectiveMainloop::BLK_K;
    if (!fmha_kv_length_fits(args, kv_tile_size)) {
      return fmha_reject(args, "KV length exceeds the kernel tile index range");
    }
    if constexpr (CollectiveMainloop::PagedKV) {
      constexpr int min_page_rows = CollectiveMainloop::kMinPageRows;
      if (!MHA_NAMESPACE::collective::fmha_page_size_fits(args.page_size, min_page_rows)) {
        return fmha_reject(args, "Invalid page_size " + std::to_string(args.page_size) +
                                 ": must be " + std::to_string(min_page_rows) +
                                 " times a power of two (KV tile size " +
                                 std::to_string(kv_tile_size) + ")");
      }
    }
    if constexpr (DecodeVarLen) {
      cutlass::Status status = validate_decode_varlen(args);
      if (status != cutlass::Status::kSuccess) {
        return status;
      }
    }
    bool const heads_first = DecodeVarLen || (CollectiveMainloop::BlhdGqa && args.num_heads_kv > 0 &&
        MHA_NAMESPACE::kernel::fmha_blhd_gqa_heads_first(args.num_heads_q / args.num_heads_kv, args.seq_len_qo));
    constexpr bool varlen_prefill = isVarLen && !DecodeVarLen;
    bool const qo_nhd = varlen_prefill && fmha_is_nhd(args.stride_q, args.num_heads_q);
    bool const kv_nhd = varlen_prefill && fmha_is_nhd(args.stride_k, args.num_heads_kv);
    bool const packed_kv = varlen_prefill && !kv_nhd;
    auto qo_pitch = [&](FmhaFwdStride const& stride, int dim) {
      return heads_first ? stride.head : (varlen_prefill && !qo_nhd ? int64_t(dim) : stride.seq);
    };
    auto valid_pitch = [&](FmhaFwdStride const& stride, int bits, int64_t pitch) {
      constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
      return pitch > 0 && pitch <= int64_t(kFmhaMaxBlock2DRows) * 8 / bits &&
             stride.seq >= 0 && stride.head >= 0 && stride.batch >= 0 &&
             stride.seq <= kMaxInt && stride.head <= kMaxInt &&
             (args.batch <= 1 || stride.batch <= kMaxInt);
    };
    if (!valid_pitch(args.stride_q, sizeof_bits_v<ElementQ>, qo_pitch(args.stride_q, args.head_size_qk)) ||
        !valid_pitch(args.stride_o, sizeof_bits_v<ElementO>, qo_pitch(args.stride_o, args.head_size_vo)) ||
        !valid_pitch(args.stride_k, sizeof_bits_v<ElementK>, packed_kv ? int64_t(args.head_size_qk) : args.stride_k.seq) ||
        !valid_pitch(args.stride_v, sizeof_bits_v<ElementV>, packed_kv ? int64_t(args.head_size_vo) : args.stride_v.seq)) {
      return fmha_reject(args, "Invalid tensor stride or block-2D pitch");
    }
    queue_ = args.queue;

    if ((args.window_left >= 0) != CollectiveMainloop::LocalMask) {
      return fmha_reject(args, "This kernel configuration has no sliding-window variant (a window "
                               "needs a causal prefill or a decode of one query token)");
    }
    ProblemShapeType shape;
    shape.batch        = args.batch;
    shape.num_heads_q  = args.num_heads_q;
    shape.num_heads_kv = args.num_heads_kv;
    shape.head_size_qk = args.head_size_qk;
    shape.head_size_vo = args.head_size_vo;

    // KV length (cache + new) of the longest sequence. Variable-length problems give the maximum
    // lengths (the caller's max_seqlen), so the launch is sized without reading lengths back.
    int const max_seq_len_kv_total = args.seq_len_kv_cache + args.seq_len_kv;
    // The block-scale tensors of a variable-length problem pack all sequences into one batch.
    int scale_batch = args.batch;
    int scale_seq_len_qo = args.seq_len_qo;

    if constexpr (isVarLen) {
      // Ordinary varlen kernels rebuild Q/O and K/V strides from each request's layout.
      if constexpr (!IsPersistent) {
        if constexpr (DecodeVarLen) {
          // validate_decode_varlen() already checked that Q/O are contiguous single-token
          // [batch, heads, 1, dim] tensors and that K/V rows match fmha_blhd_layout(args).
          shape.qo_nhd = false;
          shape.kv_nhd = fmha_blhd_layout(args);
        } else {
          char const* unsupported = nullptr;
          if (fmha_is_nhd(args.stride_o, args.num_heads_q) != qo_nhd ||
              fmha_is_nhd(args.stride_v, args.num_heads_kv) != kv_nhd) {
            unsupported = "Varlen Q/O and K/V must each use one layout (NHD or HND)";
          }
          if (unsupported != nullptr) {
            if (args.error_message != nullptr) {
              *args.error_message = unsupported;
            }
            std::cerr << unsupported << std::endl;
            return cutlass::Status::kErrorInvalidProblem;
          }
          shape.qo_nhd = qo_nhd;
          shape.kv_nhd = kv_nhd;
        }
      }

      // The kernels read the per-sequence lengths from the device; the maxima size the grid.
      // Without cu_seqlens_kv_cache the sequences have no KV cache.
      shape.seq_len_qo = MHA_NAMESPACE::VariableLength{args.seq_len_qo};
      shape.seq_len_kv = MHA_NAMESPACE::VariableLength{args.seq_len_kv};
      shape.seq_len_kv_cache = MHA_NAMESPACE::VariableLength{args.seq_len_kv_cache};
      shape.seq_len_qo.cumulative_length = const_cast<int*>(args.cu_seqlens_q);
      shape.seq_len_kv.cumulative_length = const_cast<int*>(args.cu_seqlens_kv);
      shape.seq_len_kv_cache.cumulative_length = const_cast<int*>(args.cu_seqlens_kv_cache);
      shape.seq_len_kv.lengths = const_cast<int*>(args.seqused_kv);
      // Varlen kernels rebuild the block-scale strides from each sequence's shape, so the packed
      // batch below only sizes the placeholder scaleQ; batch * max length bounds the Q rows.
      scale_batch = 1;
      if constexpr (BlockScale && !DecodeVarLen) {
        if (int64_t(args.batch) * args.seq_len_qo > std::numeric_limits<int>::max()) {
          return fmha_reject(args, "Packed Q scale rows exceed the kernel index range");
        }
        scale_seq_len_qo = args.batch * args.seq_len_qo;
      }
    } else {
      shape.seq_len_qo       = args.seq_len_qo;
      shape.seq_len_kv       = args.seq_len_kv;
      shape.seq_len_kv_cache = args.seq_len_kv_cache;
    }

    // Paged KV: the mainloop reads the row-major [batch, max_pages_per_seq] page table directly.
    int const page_size = args.page_size > 0
        ? args.page_size
        : cutlass::round_up(max_seq_len_kv_total, kv_tile_size);
    assert(!CollectiveMainloop::PagedKV || page_size % CollectiveMainloop::kMinPageRows == 0);

    // Pages of the longest sequence (of every sequence for fixed-length problems).
    int const pages_per_seq = int(ceil_div(int64_t(max_seq_len_kv_total), page_size));
    int max_pages_per_seq = std::max(pages_per_seq, 1);
    // Varlen problems bound it by the caller's maximum KV length, so the lengths stay on the device.
    int64_t const max_seq_kv_rows = int64_t(pages_per_seq) * page_size;
    if (args.kv_pool_rows == 0 && max_seq_kv_rows > CollectiveMainloop::kMaxBlock2DRows) {
      return fmha_reject(args, "KV surface exceeds the block-2D row limit");
    }

    // Varlen kernels derive each sequence's first page from the device lengths. Without a caller
    // page table, paged kernels read each sequence's pages in logical order.
    int const* page_table = args.page_table;
    if (page_table != nullptr) {
      max_pages_per_seq = args.max_pages_per_seq;
    }

    // Block-scale strides.
    StrideScaleQ stride_SQ{};
    StrideScaleK stride_SK{};
    StrideScaleV stride_SV{};
    if constexpr (BlockScale) {
      // A caller page table holds global page ids into a pool shared by every sequence, and the
      // mainloop reads K/V scales at the same physical rows as K/V. The scales then follow the
      // pool rows too: one [heads_kv, groups, pool rows] tensor with no batch mode.
      bool const pooled_scales = !isVarLen && CollectiveMainloop::PagedKV &&
                                 args.page_table != nullptr && args.kv_pool_rows > 0;
      // Varlen kernels rebuild these strides per sequence, so only fixed-length ones use kv_rows.
      int const kv_rows = pooled_scales ? args.kv_pool_rows : pages_per_seq * page_size;
      constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
      int const scale_groups_qk = cute::ceil_div(args.head_size_qk, kFmhaBlockScaleGroupSize);
      int const scale_rows_kv = cutlass::round_up(kv_rows, MHA_NAMESPACE::kernel::kBlockScaleRowAlign);
      int const scale_groups_v = cute::ceil_div(scale_rows_kv, kFmhaBlockScaleGroupSize);
      if (int64_t(scale_rows_kv) * scale_groups_qk > kMaxInt ||
          int64_t(args.head_size_vo) * scale_groups_v > kMaxInt ||
          (int64_t(scale_batch) * args.num_heads_kv > 1 &&
           (int64_t(scale_rows_kv) * scale_groups_qk * args.num_heads_kv > kMaxInt ||
            int64_t(args.head_size_vo) * scale_groups_v * args.num_heads_kv > kMaxInt))) {
        return fmha_reject(args, "Block-scale KV tensor stride exceeds the kernel index range");
      }
      stride_SK = cutlass::make_cute_packed_stride(StrideScaleK{},
          cute::make_shape(scale_rows_kv, scale_groups_qk, args.num_heads_kv, scale_batch));
      stride_SV = cutlass::make_cute_packed_stride(StrideScaleV{},
          cute::make_shape(args.head_size_vo, scale_groups_v, args.num_heads_kv, scale_batch));
      if (pooled_scales) {
        // A zero batch stride also tells the kernel to size the scale surfaces by the pool.
        cute::get<3>(stride_SK) = 0;
        cute::get<3>(stride_SV) = 0;
      }

      // Decode varlen keeps one GQA-packed scaleQ block of single-token rows per request.
      int const rows_q = MHA_NAMESPACE::kernel::fmha_scaleq_rows(
          PacksGqa, DecodeVarLen ? 1 : scale_seq_len_qo, args.num_heads_q / args.num_heads_kv);
      int const heads_q = PacksGqa ? args.num_heads_kv : args.num_heads_q;
      int const sq_batch_dim = DecodeVarLen ? args.batch : scale_batch;
      if (int64_t(rows_q) * scale_groups_qk > kMaxInt ||
          (int64_t(sq_batch_dim) * heads_q > 1 &&
           int64_t(rows_q) * scale_groups_qk * heads_q > kMaxInt)) {
        return fmha_reject(args, "Block-scale Q tensor stride exceeds the kernel index range");
      }
      auto const shape_scale_Q = cute::make_shape(rows_q, scale_groups_qk, heads_q, sq_batch_dim);
      stride_SQ = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_Q);
    }

    // Shape-driven default saturation core count, threaded into the kernel
    // via Arguments::saturation_cores_hint.
    int saturation_cores_hint = 0;
    if constexpr (IsPersistent) {
      constexpr int qk_kv_tile_size = int(get<1>(typename CollectiveMainloop::TileShapeQK{}));
      if constexpr (DecodeVarLen) {
        int kv_blocks = cute::ceil_div(max_seq_len_kv_total, qk_kv_tile_size);
        if constexpr (CollectiveMainloop::LocalMask) {
          kv_blocks = MHA_NAMESPACE::kernel::fmha_window_max_blocks(
              args.window_left, args.seq_len_qo, kv_blocks, qk_kv_tile_size);
        }
        saturation_cores_hint = MHA_NAMESPACE::kernel::estimate_saturation_cores(
            shape.batch * shape.num_heads_kv, kv_blocks);
      } else {
        saturation_cores_hint = MHA_NAMESPACE::kernel::estimate_saturation_cores_for_shape(
            shape.batch, shape.num_heads_kv, shape.seq_len_qo,
            shape.seq_len_kv, shape.seq_len_kv_cache, qk_kv_tile_size,
            shape.num_heads_q,
            /*allow_small_grid_1k_split=*/BlockScale || F8kvF16mma,
            CollectiveMainloop::LocalMask ? args.window_left : -1);
      }
    }

    ElementScale* ptr_scaleK = BlockScale ? external_ptr<ElementScale>(args.block_scale_k) : nullptr;
    ElementScale* ptr_scaleV = BlockScale ? external_ptr<ElementScale>(args.block_scale_v) : nullptr;
    // FP8 K/V on the FP16 MMA never loads scaleQ; scaleK only gives its copy descriptor a base.
    ElementScale* ptr_scaleQ = !BlockScale ? nullptr
        : (F8kvF16mma ? ptr_scaleK : external_ptr<ElementScale>(args.block_scale_q));

    auto stride_to_i32 = [&](int64_t value, bool is_batch = false) {
      constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
      return (is_batch && args.batch <= 1 && value > kMaxInt) ? 0 : int(value);
    };

    typename FMHAKernel::Arguments arguments{
      {
        shape,
        external_ptr<ElementQ>(args.q), StrideQ(cute::make_stride(stride_to_i32(args.stride_q.seq), _1{}, stride_to_i32(args.stride_q.head), stride_to_i32(args.stride_q.batch, true))),
        external_ptr<ElementK>(args.k), StrideK(cute::make_stride(stride_to_i32(args.stride_k.seq), _1{}, stride_to_i32(args.stride_k.head), stride_to_i32(args.stride_k.batch, true))),
        external_ptr<ElementV>(args.v), StrideV(cute::make_stride(_1{}, stride_to_i32(args.stride_v.seq), stride_to_i32(args.stride_v.head), stride_to_i32(args.stride_v.batch, true))),
        external_ptr<ElementO>(args.o), StrideO(cute::make_stride(stride_to_i32(args.stride_o.seq), _1{}, stride_to_i32(args.stride_o.head), stride_to_i32(args.stride_o.batch, true))),
        ReadsDescaleKV ? args.descale_k : nullptr,
        ReadsDescaleKV ? args.descale_v : nullptr,
        ReadsDescaleQ ? args.descale_q : nullptr,
        ptr_scaleQ, stride_SQ,
        ptr_scaleK, stride_SK,
        ptr_scaleV, stride_SV,
        kFmhaBlockScaleGroupSize
      },
      {
        args.softmax_scale,
        // Non-paged kernels read the page table only for single-page KV from a caller page pool
        // (see FMHAFwdMainloop::Arguments::ptr_page_table), i.e. when make_operation() picked
        // them for a caller table with page_size > 0; otherwise they are batch-strided.
        (CollectiveMainloop::PagedKV || (args.page_table != nullptr && args.page_size > 0))
            ? page_table : nullptr,
        max_pages_per_seq,
        page_size,
        args.kv_pool_rows,
        max_seq_kv_rows,
        // No sequence is 2^30 keys long; the cap keeps the mask arithmetic from overflowing.
        cute::min(args.window_left, 1 << 30)
      },
      {},
      hw_info
    };
    if constexpr (IsPersistent) {
      arguments.saturation_cores_hint = saturation_cores_hint;
    }
#if INTEL_TARGET_XE35
    if constexpr ((!isVarLen || DecodeVarLen) && FMHAKernel::kPacksGqa && CollectiveMainloop::BLK_Q <= 16) {
      bool const step_32kb = CollectiveMainloop::BLK_K * shape.head_size_qk * sizeof_bits_v<ElementK> / 8 >= 32 * 1024;
      int const kv_len_total = max_seq_len_kv_total;
      bool const long_enough_for_cap = (sizeof_bits_v<ElementK> == 8 && !BlockScale)
          ? (kv_len_total > 4096)
          : true;
      bool const full_v_tile = int(get<1>(typename FMHAKernel::TileShapeO{})) == shape.head_size_vo;
      bool const one_wg_grid =
          fmha_decode_one_wg_per_xecore(shape.batch, shape.num_heads_kv, kv_len_total) ||
          (kv_len_total > 4096 && shape.batch * shape.num_heads_kv >= 64) ||
          (CollectiveMainloop::BlhdGqa && shape.num_heads_kv >= 2 &&
           kv_len_total > 16384 && shape.batch * shape.num_heads_kv > 32);
      if (full_v_tile && shape.head_size_qk == 128 && step_32kb && long_enough_for_cap && one_wg_grid) {
        // Temporary workaround: Using >50% of the 384 KB SLM restricts execution to one work-group per XeCore for rapid feature enablement.
        // Note that expanding smem consumes L1 cache resources as a trade-off.
        //
        // TODO: Use a native HW solution and improved scheduling to avoid the L1 cache trade-off.
        arguments.kernel.smem_size = 256 * 1024;
      }
    }
#endif

    // Define device-global scratch memory
    workspace_.reset(*args.queue, FMHAKernel::get_workspace_size(arguments));

    if (!FMHAKernel::can_implement(arguments)) {
      std::string const reason = "Invalid Problem Size: " + std::to_string(args.batch) + 'x' +
          std::to_string(args.num_heads_q) + 'x' + std::to_string(args.seq_len_qo) + 'x' +
          std::to_string(args.seq_len_kv) + 'x' + std::to_string(args.head_size_qk) + 'x' +
          std::to_string(args.head_size_vo) + (args.is_causal ? "xCausal" : "xNonCausal");
      if (args.error_message != nullptr) {
        *args.error_message = reason;
      }
      // Stays on stdout: benchmark output parsers match this line there.
      std::cout << reason << std::endl;
      args.queue->wait();
      return cutlass::Status::kErrorInvalidProblem;
    }

    // Initialize the workspace
    cutlass::Status status = FMHAKernel::initialize_workspace(arguments, workspace_.get());
    if (status != cutlass::Status::kSuccess) {
      return status;
    }

    // Convert host-side arguments to device-side arguments to be passed to the kernel
    params_.emplace(FMHAKernel::to_underlying_arguments(arguments, workspace_.get()));
    return cutlass::Status::kSuccess;
  }

  void update(FmhaFwdArguments const& args) override {
    params_->kernel.Q = external_ptr<ElementQ>(args.q);
    params_->kernel.K = external_ptr<ElementK>(args.k);
    params_->kernel.V = external_ptr<ElementV>(args.v);
    params_->kernel.O = external_ptr<ElementO>(args.o);
    if constexpr (ReadsDescaleKV) {
      params_->kernel.descale_k = args.descale_k;
      params_->kernel.descale_v = args.descale_v;
    }
    if constexpr (ReadsDescaleQ) {
      params_->kernel.descale_q = args.descale_q;
    }
    if constexpr (BlockScale) {
      params_->kernel.scaleK = external_ptr<ElementScale>(args.block_scale_k);
      params_->kernel.scaleV = external_ptr<ElementScale>(args.block_scale_v);
    }
    if constexpr (isVarLen) {
      params_->kernel.shape.seq_len_kv.lengths = const_cast<int*>(args.seqused_kv);
    }
  }

  // Launches attention followed by the reduction when multiple partitions are active;
  // standard attention remains a single-kernel launch.
  void run() override {
    // The main kernel's params carry the SLM reservation chosen in initialize(); the
    // reduction kernel keeps its own SharedStorageSize.
    fmha_launch_kernel<FMHAKernel>(*params_, *queue_, params_->kernel.smem_size);
    if constexpr (!is_same_v<ReductionKernel, void>) {
      if (ReductionKernel::requires_reduction(*params_)) {
        // An in-order queue already orders the reduction after the attention kernel.
        auto reduce_params = ReductionKernel::to_underlying_arguments(*params_);
        fmha_launch_kernel<typename ReductionKernel::Kernel>(reduce_params, *queue_);
      }
    }
  }

private:
  // Checks the caller-owned buffers of a variable-length decode call: the dynamic split-KV kernel
  // reads one query token per request, packs Q/O per request and orders the reduction after the
  // attention kernel only on an in-order queue. Only host-visible arguments are checked; the
  // cumulative lengths and page ids stay on the device, and the caller owns that the lengths
  // describe one query token per request, a positive KV length within args.seq_len_kv and page
  // ids inside the KV pool.
  static cutlass::Status validate_decode_varlen(FmhaFwdArguments const& args) {
    auto reject = [&](char const* reason) { return fmha_reject(args, reason); };
    int const dim = args.head_size_qk;
    if (args.queue == nullptr || !args.queue->is_in_order()
        || args.q == nullptr || args.k == nullptr || args.v == nullptr || args.o == nullptr
        || args.cu_seqlens_q == nullptr || (args.cu_seqlens_kv == nullptr && args.seqused_kv == nullptr)
        || (BlockScale && (args.block_scale_k == nullptr || args.block_scale_v == nullptr
            || (!F8kvF16mma && args.block_scale_q == nullptr)))
        || (args.page_table != nullptr && (args.page_size <= 0 || args.max_pages_per_seq <= 0))
        || (args.kv_pool_rows > 0 && args.page_table == nullptr)) {
      return reject("Invalid decode varlen buffers, lengths, paging or queue (in-order required).");
    }
    if (args.batch <= 0 || args.num_heads_q <= 0 || args.num_heads_kv <= 0
        || args.num_heads_q % args.num_heads_kv != 0
        || args.num_heads_q / args.num_heads_kv > 64
        || dim != args.head_size_vo || args.seq_len_qo != 1
        || args.seq_len_kv <= 0 || args.seq_len_kv_cache < 0) {
      return reject("Invalid decode varlen shape: requires positive batch/heads, GQA group <= 64, "
                    "matching head dimensions, one query token and a positive maximum KV length.");
    }
    int64_t const max_kv = int64_t(args.seq_len_kv) + args.seq_len_kv_cache;
    if ((args.page_table != nullptr && max_kv > int64_t(args.max_pages_per_seq) * args.page_size)
        || args.kv_pool_rows < 0
        || args.kv_pool_rows > CollectiveMainloop::kMaxBlock2DRows
        || (args.kv_pool_rows > 0 && (args.kv_pool_rows % args.page_size != 0
            || int64_t(args.kv_pool_rows) * dim > std::numeric_limits<int>::max()))) {
      return reject("Invalid decode varlen page capacity or KV pool rows.");
    }

    // Q/O are contiguous [batch, heads, 1, dim]. K/V rows are contiguous in the selected layout.
    int const kv_rows = args.kv_pool_rows;
    bool const is_blhd = fmha_blhd_layout(args);
    int const kv_seq_stride = is_blhd ? args.num_heads_kv * dim : dim;
    int const kv_head_stride = is_blhd ? dim : kv_rows * dim;
    if (args.stride_q.head != dim || args.stride_q.batch != args.num_heads_q * dim
        || args.stride_o.head != dim || args.stride_o.batch != args.num_heads_q * dim
        || args.stride_k.seq != kv_seq_stride || args.stride_v.seq != kv_seq_stride
        || (kv_rows > 0 && (args.stride_k.head != kv_head_stride
            || args.stride_v.head != kv_head_stride))) {
      return reject("Decode varlen requires contiguous Q/O and packed KV pool rows.");
    }
    return cutlass::Status::kSuccess;
  }

  template <class Element>
  static Element* external_ptr(void const* ptr) {
    return static_cast<Element*>(const_cast<void*>(ptr));
  }

  sycl::queue* queue_ = nullptr;
  std::optional<typename FMHAKernel::Params> params_;
  MHA_NAMESPACE::DeviceBuffer<uint8_t> workspace_;
};

template <class Launcher>
inline cutlass::Status fmha_make_launcher(FmhaFwdArguments const& args,
                                          cutlass::KernelHardwareInfo const& hw_info,
                                          std::unique_ptr<FmhaFwdOperation>& operation) {
  auto launcher = std::make_unique<Launcher>();
  cutlass::Status status = launcher->initialize(args, hw_info);
  if (status == cutlass::Status::kSuccess) {
    operation = std::move(launcher);
  }
  return status;
}

} // namespace MHA_NAMESPACE::device::detail
