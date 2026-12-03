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
#pragma once

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"
#include "flash_attention_v2/utils/mha_varlen.hpp"
#include "flash_attention_v2/kernel/mha_fwd_kernel.hpp"
#include "flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp"
#include "flash_attention_v2/device/mha_fwd_dispatch.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/sycl_event_manager.hpp"
#include <cute/tensor.hpp>
#include <cassert>
#include <random>

#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "cutlass/util/reference/host/gemm_complex.h"
#include "../examples/common/sycl_common.hpp"
#include "../benchmarks/applications/common.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

using namespace cute;

namespace cutlass::benchmark {

// Verification mode enum
enum class VerifyMode {
  None = 0,           // No verification (skip both device and host)
  Device = 1,         // Device verification - uses reference::device::GemmComplex
  Host = 2            // Host verification - uses reference::host::GemmComplex
};

// Command line options parsing
struct FMHAOptions {

  bool error;

  int batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, head_size_qk,
      head_size_vo, iterations, warmup, page_size;
  VerifyMode verify_mode;
  float softmax_scale;
  std::string bm_name;

  FMHAOptions()
      : error(false), batch(32), num_heads_q(16), num_heads_kv(16), seq_len_qo(1), head_size_qk(128),
        seq_len_kv(512), seq_len_kv_cache(0), page_size(0), head_size_vo(128), iterations(ITERATIONS), warmup(5), softmax_scale(1.f), bm_name("Flash Attention v2"), verify_mode(VerifyMode::None){}

  // Parses the command line
  void parse(int argc, char const **args) {
    cutlass::CommandLine cmd(argc, args);

    cmd.get_cmd_line_argument("batch", batch, 32);
    cmd.get_cmd_line_argument("num_heads_q", num_heads_q, 16);
    cmd.get_cmd_line_argument("num_heads_kv", num_heads_kv, num_heads_q);
    cmd.get_cmd_line_argument("seq_len_qo", seq_len_qo, 1);
    cmd.get_cmd_line_argument("seq_len_kv", seq_len_kv, seq_len_qo);
    cmd.get_cmd_line_argument("seq_len_kv_cache", seq_len_kv_cache, 0);
    cmd.get_cmd_line_argument("page_size", page_size, 0);
    cmd.get_cmd_line_argument("head_size_vo", head_size_vo, 128);
    cmd.get_cmd_line_argument("head_size_qk", head_size_qk, head_size_vo);
    cmd.get_cmd_line_argument("iterations", iterations, ITERATIONS);
    cmd.get_cmd_line_argument("warmup", warmup, 5);
    cmd.get_cmd_line_argument("bm_name", bm_name, std::string("Flash Attention v2"));

    softmax_scale = 1 / std::sqrt(static_cast<float>(head_size_qk));

    // page_size == 0 selects one power-of-two, tile-aligned page for the complete KV sequence.
    // Negative values are invalid. Reject them at
    // runtime (not via assert, which is compiled out under NDEBUG) so Release
    // builds abort registration too.
    if (page_size < 0) {
      std::cerr << "[ERROR] page_size must be non-negative." << std::endl;
      error = true;
      return;
    }

    // Parse verification mode. Default to device verification.
    std::string default_verify = "device";
    std::string verify_str = default_verify;
    cmd.get_cmd_line_argument("verify", verify_str, default_verify);
    if (verify_str == "none") {
      verify_mode = VerifyMode::None;
    } else if (verify_str == "device") {
      verify_mode = VerifyMode::Device;
    } else if (verify_str == "host") {
      verify_mode = VerifyMode::Host;
    } else {
      std::cerr << "[WARNING] Unsupported verify mode, switch to default mode. " << std::endl;
      verify_mode = VerifyMode::None;
    }
  }

  std::string benchmark_name() const {
    std::stringstream full_name;
    full_name << bm_name << "/";
    std::string const test_name_suffix = std::to_string(batch) + "x" +
                                   std::to_string(num_heads_q) + "x" +
                                   std::to_string(num_heads_kv) + "x" +
                                   std::to_string(seq_len_qo) + "x" +
                                   std::to_string(head_size_qk) + "x" +
                                   std::to_string(seq_len_kv) + "x" +
                                   std::to_string(seq_len_kv_cache) + "x" +
                                   std::to_string(head_size_vo);
    full_name << test_name_suffix;

    return full_name.str();
  }
};

///////////////////////////////////////////////////////////////////////////////////////////////////
// Helpers
template <typename SrcT, typename DstT> class ConvertTensorKernelTag{};

template <typename SrcT, typename DstT>
void convert_tensor(const SrcT* d_src, DstT* d_dst, size_t size) {
  using Tag = ConvertTensorKernelTag<SrcT, DstT>;
  compat::get_default_queue().parallel_for<Tag>(size, [=](auto indx) {
    d_dst[indx] = static_cast<DstT>(d_src[indx]);
  }).wait();
}

template <bool UseConverted, typename ConvertedT, typename InputT>
inline auto& in_memory(cutlass::DeviceAllocation<ConvertedT>& converted,
                       cutlass::DeviceAllocation<InputT>& input) {
  if constexpr (UseConverted) return converted;
  else return input;
}

///////////////////////////////////////////////////////////////////////////////////////////////////

template <class FMHAConfiguration> struct BenchmarkRunnerFMHA {

  using FMHAKernel = typename FMHAConfiguration::FMHAKernel;
  using ReductionKernel = typename FMHAConfiguration::ReductionKernel;
  static constexpr int GROUP_SIZE = 32;

  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;

  using LayoutQ = typename FMHAConfiguration::LayoutQ;
  using LayoutK = typename FMHAConfiguration::LayoutK;
  using LayoutV = typename FMHAConfiguration::LayoutV;
  using LayoutO = typename FMHAConfiguration::LayoutO;

  using ElementQKMMAVerify = cute::conditional_t<(sizeof_bits_v<ElementQ> <= 8), half_t, ElementQ>;
  using ElementPVMMAVerify = cute::conditional_t<(sizeof_bits_v<ElementV> >= 16), ElementV, ElementQKMMAVerify>;
  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  using ElementS = typename CollectiveMainloop::ElementS;
  static constexpr bool FP4Input = sizeof_bits_v<ElementQ> < 8;
  static constexpr bool F8kvF16mma = CollectiveMainloop::F8kvF16mma;

  using ProblemShapeType = typename FMHAConfiguration::ProblemShapeType;
  static constexpr bool Causal = FMHAConfiguration::Causal;
  static constexpr bool isVarLen = FMHAConfiguration::VarLen;
  static constexpr bool Persistent = FMHAConfiguration::Persistent;
  static constexpr bool BlockScale = FMHAKernel::BlockScale;
  // Whether the kernel packs GQA query heads into the Q rows (GQA fusion). This
  // changes the block-scale ScaleQ layout: rows are padded/packed per KV head
  // instead of one row per query head. Must match the example runner so the
  // stride/shape handed to the kernel is the GQA-fusion layout it expects.
  static constexpr bool PacksGqa = FMHAKernel::kPacksGqa;

  using ElementScale = typename CollectiveMainloop::TensorScaleQ::element_type;
  using StrideScaleQ = decltype(cute::stride(typename CollectiveMainloop::TensorScaleQ{}));
  using StrideScaleK = decltype(cute::stride(typename CollectiveMainloop::TensorScaleK{}));
  using StrideScaleV = decltype(cute::stride(typename CollectiveMainloop::TensorScaleV{}));

  int32_t count;

  //
  // Data members
  //

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;

  StrideScaleQ stride_SQ;
  StrideScaleK stride_SK;
  StrideScaleV stride_SV;

  uint64_t seed = 0;

  cutlass::DeviceAllocation<ElementQ> block_Q;
  cutlass::DeviceAllocation<ElementK> block_K;
  cutlass::DeviceAllocation<ElementV> block_V;
  cutlass::DeviceAllocation<ElementO> block_O;
  cutlass::DeviceAllocation<ElementO> block_ref_O;

  cutlass::DeviceAllocation<ElementQKMMAVerify> block_Q_dq; // Dequantized copy of Q for validation
  cutlass::DeviceAllocation<ElementQKMMAVerify> block_K_dq; // Dequantized copy of K for validation
  cutlass::DeviceAllocation<ElementPVMMAVerify> block_V_dq; // Dequantized copy of V for validation
  cutlass::DeviceAllocation<ElementScale> block_scaleQ;
  cutlass::DeviceAllocation<ElementScale> block_scaleK;
  cutlass::DeviceAllocation<ElementScale> block_scaleV;
  std::vector<int> cumulative_scale_q;
  cutlass::DeviceAllocation<int> device_cumulative_scale_q;
  ElementScale scale_k = ElementScale(1);
  ElementScale scale_v = ElementScale(1);
  ElementScale scale_q = ElementScale(1);
  // Device copies of scale_q, scale_k and scale_v, the per-tensor descales the kernel reads.
  cutlass::DeviceAllocation<float> block_descale;

  std::vector<int> cumulative_seqlen_q;
  std::vector<int> cumulative_seqlen_kv;
  std::vector<int> cumulative_seqlen_kv_cache;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_q;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_kv;
  cutlass::DeviceAllocation<int> device_cumulative_seqlen_kv_cache;

  struct PagedKVParams {
    // Row-major [batch, max_pages_per_seq] physical page ids.
    cutlass::DeviceAllocation<int> page_table;
    int max_pages_per_seq = 0;
    int page_size = 0;
  };
  PagedKVParams paged_kv;


  // Shared implementation for device and host. verify_on_device selects, at runtime,
  // whether the QK^T/PV reference GEMMs run on the host (CPU, via cutlass::reference::host::GemmComplex) 
  // or on the device (via cutlass::reference::device::GemmComplex).
  bool verify(ProblemShapeType shape, bool is_causal, bool verify_on_device = true) {
    if constexpr (isVarLen) {
      int max_seq_len_q = shape.seq_len_qo;
      int max_seq_len_kv = shape.seq_len_kv;
      int max_seq_len_kv_cache = shape.seq_len_kv_cache;
      shape.seq_len_qo = cutlass::mha::VariableLength{max_seq_len_q, cumulative_seqlen_q.data()};
      shape.seq_len_kv = cutlass::mha::VariableLength{max_seq_len_kv, cumulative_seqlen_kv.data()};
      shape.seq_len_kv_cache = cutlass::mha::VariableLength{max_seq_len_kv_cache, cumulative_seqlen_kv_cache.data()};
      if constexpr (BlockScale) {
        shape.seq_len_qo.cumulative_scale_length = cumulative_scale_q.data();
      }
    }

    auto batch = shape.batch;
    auto num_heads_q = shape.num_heads_q;
    auto num_heads_kv = shape.num_heads_kv;
    auto head_size_qk = shape.head_size_qk;
    auto head_size_vo = shape.head_size_vo;
    int seq_len_qo, seq_len_kv, seq_len_kv_cache;

    auto& block_Q_ = in_memory<BlockScale || (sizeof_bits_v<ElementQ> <= 8)>(block_Q_dq, block_Q);
    auto& block_K_ = in_memory<BlockScale || F8kvF16mma || (sizeof_bits_v<ElementK> <= 8)>(block_K_dq, block_K);
    auto& block_V_ = in_memory<(BlockScale && !FP4Input) || F8kvF16mma || (sizeof_bits_v<ElementV> <= 8)>(block_V_dq, block_V);
    using ElementV_ = std::conditional_t<BlockScale && !FP4Input, 
                                    ElementPVMMAVerify,
                                    std::remove_pointer_t<decltype(block_V_.get())>>;
    using ElementK_ = std::remove_pointer_t<decltype(block_K_.get())>;
    // For host usage only, host needs a staging buffer and host__Q head
    using ElementQ_ = std::remove_pointer_t<decltype(block_Q_.get())>;
    std::vector<ElementO> host_ref_O;
    if (!verify_on_device) {
      host_ref_O.resize(block_ref_O.size());
    }

    int offset_q = 0;
    int offset_k = 0;
    int offset_v = 0;
    int offset_o = 0;

    std::vector<int> paged_kv_host;
    paged_kv_host.resize(paged_kv.page_table.size());
    compat::memcpy(paged_kv_host.data(), paged_kv.page_table.get(), paged_kv_host.size() * sizeof(int));
    compat::wait();

    // loop over the batch dimension to compute the output
    // to avoid the risk of running out of device memory
    int q_group_size = num_heads_q/num_heads_kv;
    for (int b = 0; b < batch; b++) {
      if constexpr (isVarLen) {
        auto logical_seq_shape = cutlass::mha::apply_variable_length(make_shape(shape.seq_len_qo, shape.seq_len_kv, shape.seq_len_kv_cache), b);
        seq_len_qo = get<0>(logical_seq_shape);
        seq_len_kv = get<1>(logical_seq_shape);
        seq_len_kv_cache = get<2>(logical_seq_shape);
      } else {
        seq_len_qo = shape.seq_len_qo;
        seq_len_kv = shape.seq_len_kv;
        seq_len_kv_cache = shape.seq_len_kv_cache;
      }
      int seq_len_kv_total = seq_len_kv + seq_len_kv_cache;
      int kv_rows = ceil_div(seq_len_kv_total, paged_kv.page_size) * paged_kv.page_size;

      int kv_group_update=1;
      for (int h = 0; h < num_heads_q; h++) {
        ElementK_* k_ptr;
        ElementV_* v_ptr;
        cutlass::DeviceAllocation<ElementK_> block_K_concat;
        cutlass::DeviceAllocation<ElementV_> block_V_concat;

        auto assemble_kv = [&](ElementK_* k_dst, ElementV_* v_dst) {
          int page_size = paged_kv.page_size;
          std::size_t start_page_idx = std::size_t(b) * paged_kv.max_pages_per_seq;
          int num_pages = ceil_div(seq_len_kv_total, page_size);

          for (int i = 0; i < num_pages; ++i) {
            int physical_page_id = paged_kv_host[start_page_idx + i];
            int current_copy_len = std::min(page_size, seq_len_kv_total - i * page_size);

            compat::memcpy<ElementK_>(
                k_dst + head_size_qk * i * page_size,
                block_K_.get() + offset_k + head_size_qk * physical_page_id * page_size,
                head_size_qk * current_copy_len);

            compat::memcpy<ElementV_>(
                v_dst + i * page_size * head_size_vo,
                block_V_.get() + offset_v + physical_page_id * page_size * head_size_vo,
                current_copy_len * head_size_vo);
          }
        };

        std::vector<ElementQ_> host_Q_head;
        std::vector<ElementK_> host_K_head;
        std::vector<ElementV_> host_V_head;
        if (!verify_on_device) {
          host_Q_head.resize(seq_len_qo * head_size_qk);
          compat::memcpy<ElementQ_>(host_Q_head.data(), block_Q_.get() + offset_q, host_Q_head.size());

          host_K_head.resize(head_size_qk * seq_len_kv_total);
          host_V_head.resize(seq_len_kv_total * head_size_vo);
          assemble_kv(host_K_head.data(), host_V_head.data());
          compat::wait();
        } else {
          block_K_concat.reset(head_size_qk * seq_len_kv_total);
          block_V_concat.reset(seq_len_kv_total * head_size_vo);
          assemble_kv(block_K_concat.get(), block_V_concat.get());

          k_ptr = block_K_concat.get();
          v_ptr = block_V_concat.get();
        }

        int q_chunk_size = 128; // Process 128 rows at a time
        for (int q_start = 0; q_start < seq_len_qo; q_start += q_chunk_size) {
            int q_end = std::min(seq_len_qo, q_start + q_chunk_size);
            int current_q_len = q_end - q_start;

            // S always ends up on the host: the device path D2H-copies its result here before the
            // (host-only) softmax below; the host path writes it here directly.
            std::vector<ElementS> host_S(current_q_len * seq_len_kv_total);

            if (!verify_on_device) {
              // Q/K for the whole head were already mirrored to host_Q_head/host_K_head above.
              cutlass::TensorRef ref_Q(host_Q_head.data() + q_start * head_size_qk, LayoutQ::packed({current_q_len, head_size_qk}));
              cutlass::TensorRef ref_K(host_K_head.data(), LayoutK::packed({head_size_qk, seq_len_kv_total}));
              cutlass::TensorRef ref_S(host_S.data(), LayoutQ::packed({current_q_len, seq_len_kv_total}));

              // GEMM 1: S = Q_chunk * K^T (computed on host)
              cutlass::reference::host::GemmComplex({current_q_len, seq_len_kv_total, head_size_qk}, 1.f, ref_Q,
                                                      cutlass::ComplexTransform::kNone, ref_K, cutlass::ComplexTransform::kNone,
                                                      0.f, ref_S, ref_S, ElementS(0),
                                                      1,                               // batch_count
                                                      current_q_len * head_size_qk,    // batch_stride_Q
                                                      seq_len_kv_total * head_size_qk, // batch_stride_K
                                                      current_q_len * seq_len_kv_total,// batch_stride_S
                                                      current_q_len * seq_len_kv_total // batch_stride_S
              );
            } else {
              cutlass::DeviceAllocation<ElementS> block_S;
              block_S.reset(current_q_len * seq_len_kv_total);

              cutlass::TensorRef ref_Q(block_Q_.get() + offset_q + q_start * head_size_qk, LayoutQ::packed({current_q_len, head_size_qk}));
              cutlass::TensorRef ref_K(k_ptr, LayoutK::packed({head_size_qk, seq_len_kv_total}));
              cutlass::TensorRef ref_S(block_S.get(), LayoutQ::packed({current_q_len, seq_len_kv_total}));

              // GEMM 1: S = Q_chunk * K^T
              cutlass::reference::device::GemmComplex({current_q_len, seq_len_kv_total, head_size_qk}, 1.f, ref_Q,
                                                      cutlass::ComplexTransform::kNone, ref_K, cutlass::ComplexTransform::kNone,
                                                      0.f, ref_S, ref_S, ElementS{0},
                                                      1,                               // batch_count
                                                      current_q_len * head_size_qk,    // batch_stride_Q
                                                      seq_len_kv_total * head_size_qk, // batch_stride_K
                                                      current_q_len * seq_len_kv_total,// batch_stride_S
                                                      current_q_len * seq_len_kv_total // batch_stride_S
              );

              compat::wait();
              compat::memcpy<ElementS>(host_S.data(), block_S.get(), host_S.size());

              // delete this memory as it is no longer needed
              block_S.reset();
            }

            auto offset = seq_len_kv == 0 ? 0 : cute::min(seq_len_qo, seq_len_kv);
            auto discard_seq_coord = seq_len_kv == 0 ? 0 : seq_len_qo - offset;
            auto full_tile_offset = seq_len_kv - offset;
            if (is_causal) {
              // apply mask to S
              for (int row = 0; row < current_q_len; row++) {
                int global_row = row + q_start; // Use global row index for masking check
                for (int col = seq_len_kv_cache; col < seq_len_kv_total; col++) {
                    if ((col - seq_len_kv_cache - full_tile_offset) > (global_row - discard_seq_coord))
                      host_S[col + row * seq_len_kv_total] = ElementS{-INFINITY};
                }
              }
            }

            // compute max element per row of S
            std::vector<ElementS> max_vec(current_q_len, ElementS{-INFINITY});
            for (int row = 0; row < current_q_len; row++) {
              int idx = row * seq_len_kv_total;
              int max_idx = row;
              max_vec[max_idx] = host_S[idx++];
              for (int col = 1; col < seq_len_kv_total; col++, idx++) {
                if (max_vec[max_idx] < host_S[idx])
                  max_vec[max_idx] = host_S[idx];
              }
            }

            // compute exp of S
            for (int row = 0; row < current_q_len; row++) {
              int idx = row * seq_len_kv_total;
              int max_idx = row;
              for (int col = 0; col < seq_len_kv_total; col++, idx++) {
                /* FIXME: use softmax_scale instead of assuming its value here */
                host_S[idx] = expf((host_S[idx] - max_vec[max_idx]) / std::sqrt(static_cast<ElementS>((head_size_qk))));
              }
            }

            // compute sum per row of S
            std::vector<ElementS> sum_vec(current_q_len, ElementS{0});
            for (int row = 0; row < current_q_len; row++) {
              int idx = row * seq_len_kv_total;
              int sum_idx = row;
              for (int col = 0; col < seq_len_kv_total; col++, idx++) {
                sum_vec[sum_idx] += host_S[idx];
              }

              // scale each row with the sum to compute softmax
              idx = row * seq_len_kv_total;
              sum_idx = row;
              for (int col = 0; col < seq_len_kv_total; col++, idx++) {
                int global_row = row + q_start;
                if(is_causal && global_row < discard_seq_coord) {
                  host_S[idx] = 0;
                } else {
                  host_S[idx] /= sum_vec[sum_idx];
                }
              }
            }

            std::vector<ElementV_> host_P(host_S.size());
            for (int p = 0; p < host_P.size(); p++)
              host_P[p] = static_cast<ElementV_>(host_S[p]);

            if (!verify_on_device) {
              cutlass::TensorRef ref_P(host_P.data(), LayoutQ::packed({current_q_len, seq_len_kv_total}));
              cutlass::TensorRef ref_V(host_V_head.data(), LayoutV::packed({seq_len_kv_total, head_size_vo}));
              // Write GEMM 2's result (ElementS-accumulated, ElementD-converted) directly into
              // host_ref_O -- GemmComplex's ElementD/ElementC template params are independent
              // of its ComputeType, so no separate host_acc + cast loop is needed.
              cutlass::TensorRef ref_out(host_ref_O.data() + offset_o + q_start * head_size_vo, LayoutO::packed({current_q_len, head_size_vo}));

              // GEMM 2: O = P_chunk * V (computed on host)
              cutlass::reference::host::GemmComplex({current_q_len, head_size_vo, seq_len_kv_total}, ElementS{1}, ref_P,
                                                      cutlass::ComplexTransform::kNone, ref_V, cutlass::ComplexTransform::kNone,
                                                      ElementS{0}, ref_out, ref_out, ElementS{0},
                                                      1,                               // batch_count
                                                      current_q_len * seq_len_kv_total,// batch_stride_P
                                                      seq_len_kv_total * head_size_vo, // batch_stride_V
                                                      current_q_len * head_size_vo,    // batch_stride_O
                                                      current_q_len * head_size_vo     // batch_stride_O
              );
            } else {
              cutlass::DeviceAllocation<ElementV_> block_P;
              block_P.reset(host_P.size());
              compat::memcpy<ElementV_>(block_P.get(), host_P.data(), host_P.size());

              cutlass::TensorRef ref_P(block_P.get(), LayoutQ::packed({current_q_len, seq_len_kv_total}));
              cutlass::TensorRef ref_V(v_ptr, LayoutV::packed({seq_len_kv_total, head_size_vo}));
              // Write GEMM 2's result directly into block_ref_O -- GemmComplex's ElementD/ElementC
              // template params are independent of its ComputeType, so it can convert
              // ElementS-accumulated results straight to ElementO on the device with no
              // intermediate D2H/H2D bounce or host-side cast loop.
              cutlass::TensorRef ref_out(block_ref_O.get() + offset_o + q_start * head_size_vo, LayoutO::packed({current_q_len, head_size_vo}));

              // GEMM 2: O = P_chunk * V
              cutlass::reference::device::GemmComplex({current_q_len, head_size_vo, seq_len_kv_total}, ElementS{1}, ref_P,
                                                      cutlass::ComplexTransform::kNone, ref_V, cutlass::ComplexTransform::kNone,
                                                      ElementS{0}, ref_out, ref_out, ElementS{0},
                                                      1,                               // batch_count
                                                      current_q_len * seq_len_kv_total,// batch_stride_P
                                                      seq_len_kv_total * head_size_vo, // batch_stride_V
                                                      current_q_len * head_size_vo,    // batch_stride_O
                                                      current_q_len * head_size_vo     // batch_stride_O
              );

              compat::wait();
              block_P.reset();
            }
        }

        offset_q += seq_len_qo * head_size_qk;
        if(kv_group_update % q_group_size==0) {
          offset_k += kv_rows * head_size_qk;
          offset_v += kv_rows * head_size_vo;
        }
        kv_group_update++;
        offset_o += seq_len_qo * head_size_vo;
      }
    }

    if (!verify_on_device) {
      // Copy the fully-computed host reference output to device memory once, then compare on the device below.
      compat::memcpy<ElementO>(block_ref_O.get(), host_ref_O.data(), host_ref_O.size());
    }
    compat::wait();

    // Check if output from CUTLASS kernel and reference kernel are equal or not
    // Tolerance selection based on input data type precision:
    // - FP4 (E2M1): 1 mantissa bit gives ~50% worst-case relative precision (2^-1).
    //   Flash attention compounds errors through QK GEMM -> softmax -> PV GEMM.
    //   Empirically observed errors are ~10-12%, so 0.15 provides reasonable margin.
    // - FP8/FP16/BF16: Higher precision formats use tighter 0.05 tolerance.
    ElementO tolerance = FP4Input ? ElementO{0.15} : ElementO{0.05};
    bool passed = cutlass::reference::device::BlockCompareRelativelyEqual(block_ref_O.get(), block_O.get(),
                                                                          block_O.size(), tolerance, tolerance);

    return passed;
  }

  template <class Element>
  bool initialize_scale(
    cutlass::DeviceAllocation<Element>& block,
    FMHAOptions const& options, bool const_scale = false) {
    const float elt_max_f = float(cutlass::platform::numeric_limits<Element>::max());
    // Need to fix max_dequant_val and min_dequant_val?
    const float max_dequant_val = elt_max_f * 0.25f;
    const float min_dequant_val = 0.5f;
    const float scale_max = max_dequant_val / elt_max_f;
    const float scale_min = min_dequant_val / elt_max_f;
    if (const_scale) {
      std::vector<Element> host(block.size(), Element(1));
      cutlass::device_memory::copy_to_device(block.get(), host.data(), host.size());
      compat::wait();
    } else {
      cutlass::reference::device::BlockFillRandomUniform(
        block.get(), block.size(), seed, Element(scale_max), Element(scale_min));
    }
    return true;
  }


  template<class ProblemShape>
  auto initialize_varlen(const ProblemShape& problem_size) {
    int num_batches = get<0>(problem_size);

    // generate Q as --b times
    //    gaussian (--Q, --Q / 2) sampled positive
    //    track cumulative 
    std::mt19937 rng(0x202305151552ull);
    std::normal_distribution<double> dist_q(get<3>(problem_size), get<3>(problem_size) / 2);
    std::normal_distribution<double> dist_kv(get<4>(problem_size), get<4>(problem_size) / 2);
    std::normal_distribution<double> dist_kv_cache(get<5>(problem_size), get<5>(problem_size) / 2);

    // Use Cacheline Size to calculate alignment
    constexpr int cacheline_bytes = 64;
    constexpr int AlignmentQ = cacheline_bytes / sizeof(ElementQ);    // Alignment of Q matrix in units of elements
    constexpr int AlignmentKV = cacheline_bytes / sizeof(ElementK);   // Alignment of Kand V matrix in units of elements
    constexpr int AlignmentKVCache = 128; // Page size must be a multiple of 128
    auto generate_positive_int = [](auto& dist, auto& gen) {
      int result = 0;
      do {
        result = static_cast<int>(dist(gen));
      } while (result <= 0);
      return result;
    };

    cumulative_seqlen_q = {0};
    cumulative_seqlen_kv = {0};
    cumulative_seqlen_kv_cache = {0};

    int total_seqlen_q = 0;
    int total_seqlen_kv = 0;
    int total_seqlen_kv_cache = 0;
    int max_seqlen_q = 0;
    int max_seqlen_kv = 0;
    int max_seqlen_kv_cache = 0;

    if constexpr (BlockScale) {
      cumulative_scale_q = {0};
    }


    for (int i = 0; i < num_batches; i++) {
      int seqlen_q = cutlass::round_up(generate_positive_int(dist_q, rng), AlignmentQ);
      int seqlen_kv = get<4>(problem_size) == 0
        ? 0
        : cutlass::round_up(generate_positive_int(dist_kv, rng), AlignmentKV);
      int seqlen_kv_cache = get<5>(problem_size) == 0 ? 0 : cutlass::round_up(generate_positive_int(dist_kv_cache, rng), AlignmentKVCache);

      total_seqlen_q += seqlen_q;
      total_seqlen_kv += seqlen_kv;
      total_seqlen_kv_cache += seqlen_kv_cache;

      max_seqlen_q = std::max(max_seqlen_q, seqlen_q);
      max_seqlen_kv = std::max(max_seqlen_kv, seqlen_kv);
      max_seqlen_kv_cache = std::max(max_seqlen_kv_cache, seqlen_kv_cache);

      cumulative_seqlen_q.push_back(cumulative_seqlen_q.back() + seqlen_q);
      cumulative_seqlen_kv.push_back(cumulative_seqlen_kv.back() + seqlen_kv);
      cumulative_seqlen_kv_cache.push_back(cumulative_seqlen_kv_cache.back() + seqlen_kv_cache);
      if constexpr (BlockScale) {
        int scale_len_q = cute::ceil_div(seqlen_q, GROUP_SIZE);
        cumulative_scale_q.push_back(cumulative_scale_q.back() + scale_len_q);
      }
    }

    ProblemShape problem_size_for_init = problem_size;
    get<0>(problem_size_for_init) = 1;
    get<3>(problem_size_for_init) = total_seqlen_q;
    get<4>(problem_size_for_init) = total_seqlen_kv;
    get<5>(problem_size_for_init) = total_seqlen_kv_cache;

    ProblemShapeType problem_size_for_launch;
    problem_size_for_launch.batch = get<0>(problem_size);
    problem_size_for_launch.num_heads_q = get<1>(problem_size);
    problem_size_for_launch.num_heads_kv = get<2>(problem_size);
    problem_size_for_launch.seq_len_qo = cutlass::mha::VariableLength{max_seqlen_q};
    problem_size_for_launch.seq_len_kv = cutlass::mha::VariableLength{max_seqlen_kv};
    problem_size_for_launch.seq_len_kv_cache = cutlass::mha::VariableLength{max_seqlen_kv_cache};
    problem_size_for_launch.head_size_qk = get<6>(problem_size);
    problem_size_for_launch.head_size_vo = get<7>(problem_size);

    return cute::make_tuple(problem_size_for_init, problem_size_for_launch);
  }

  template <
  class DstElement,
  class SrcElement,
  class Layout,
  class ElementScale,
  class ScaleLayout>
  static void apply_scale(DstElement* dq_buffer,
                       SrcElement const* q_buffer,
                       Layout const operand_layout,
                       ElementScale const* scale_buffer,
                       ScaleLayout const scale_layout) {
    std::vector<uint8_t> dst(size(operand_layout) * sizeof_bits_v<DstElement> / 8, 0);
    cutlass::device_memory::copy_to_host(dst.data(), (uint8_t*)dq_buffer, dst.size());

    std::vector<uint8_t> src(size(operand_layout) * sizeof_bits_v<SrcElement> / 8, 0);
    cutlass::device_memory::copy_to_host(src.data(), (uint8_t*)q_buffer, src.size());

    std::vector<uint8_t> scale(size(scale_layout) * sizeof_bits_v<ElementScale> / 8, 0);
    cutlass::device_memory::copy_to_host(scale.data(), (uint8_t*)scale_buffer, scale.size());

    compat::wait();

    static_assert(sizeof_bits_v<DstElement> >= 8);

    auto dst_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<DstElement*>(dst.data())), operand_layout);

    auto src_tensor = [&]() {
      if constexpr (sizeof_bits_v<SrcElement> < 8) {
        return make_tensor(cute::subbyte_iterator<const SrcElement>(src.data()), operand_layout);
      } else {
        return make_tensor(make_gmem_ptr(reinterpret_cast<SrcElement const *>(src.data())), operand_layout);
      }
    }();

    auto scale_tensor = make_tensor(make_gmem_ptr(reinterpret_cast<ElementScale const *>(scale.data())), scale_layout);

    auto dim0 = size<0>(src_tensor);
    auto dim1 = size<1>(src_tensor);
    auto dim2 = size<2>(src_tensor);
    auto dim3 = size<3>(src_tensor);

    using ret_type = float;

    for (int b = 0; b < dim3; b++) {
      for (int h = 0; h < dim2; h++) {
        for (int k = 0; k < dim1; k++) {
          for (int mn = 0; mn < dim0; mn++) {
            auto src_data = [&]() {
              if constexpr (sizeof_bits_v<SrcElement> >= 8) {
                return  (ret_type)(src_tensor(mn, k, h, b));
              } else {
                return (ret_type)(src_tensor(mn, k, h, b).get());
              }
            }();

            auto scale_data = (ret_type)(scale_tensor(mn, k / 32, h, b));

            dst_tensor(mn, k, h, b) = static_cast<DstElement>((src_data) * scale_data);
          }
        }
      }
    }

    cutlass::device_memory::copy_to_device(dq_buffer, (DstElement*)(raw_pointer_cast(dst_tensor.data())), dst_tensor.size());
    compat::wait();
  }

  template <typename DeqT>
  void scale_dequantized(cutlass::DeviceAllocation<DeqT>& deq, float scale) {
    auto deq_buff = std::vector<DeqT>(deq.size());
    compat::memcpy<DeqT>(deq_buff.data(), deq.get(), deq.size());
    compat::wait();

    for (auto i = 0; i < deq.size(); ++i) {
      deq_buff[i] = static_cast<DeqT>(scale * static_cast<float>(deq_buff[i]));
    }

    compat::memcpy<DeqT>(deq.get(), deq_buff.data(), deq.size());
    compat::wait();
  }

  template <typename LowpT, typename DeqT>
  void apply_dequantization(const cutlass::DeviceAllocation<LowpT>& lowp, cutlass::DeviceAllocation<DeqT>& deq, float& scale) {
    const float lowp_max = float(cutlass::platform::numeric_limits<LowpT>::max());
    const float highp_max = float(cutlass::platform::numeric_limits<DeqT>::max());
    auto s = highp_max / lowp_max;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(1.0f, s/2.0f);
    scale = dis(gen);
    scale_dequantized(deq, scale);
  }


  ProblemShapeType initialize(const FMHAOptions &options) {
    auto problem_shape_in = cute::make_tuple(options.batch, options.num_heads_q, options.num_heads_kv, options.seq_len_qo, options.seq_len_kv, options.seq_len_kv_cache,options.head_size_qk, options.head_size_vo);
    ProblemShapeType shape;

    decltype(problem_shape_in) problem_size;

    if constexpr (isVarLen) {
      auto [problem_shape_init, problem_shape_launch] = initialize_varlen(problem_shape_in);
      problem_size = problem_shape_init;
      shape = problem_shape_launch;
    } else {
      problem_size = problem_shape_in;
      shape.batch        = options.batch;
      shape.num_heads_q  = options.num_heads_q;
      shape.num_heads_kv = options.num_heads_kv;
      shape.seq_len_qo   = options.seq_len_qo;
      shape.seq_len_kv   = options.seq_len_kv;
      shape.seq_len_kv_cache = options.seq_len_kv_cache;
      shape.head_size_qk = options.head_size_qk;
      shape.head_size_vo = options.head_size_vo;
    }

    auto [batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, head_size_qk, head_size_vo] = problem_size;

    constexpr int kv_tile_size = CollectiveMainloop::BLK_K;
    int max_seq_len_kv = isVarLen ? int(shape.seq_len_kv) : seq_len_kv;
    int max_seq_len_kv_cache = isVarLen ? int(shape.seq_len_kv_cache) : seq_len_kv_cache;
    int max_seq_len_kv_total = max_seq_len_kv_cache + max_seq_len_kv;
    paged_kv.page_size = options.page_size > 0
      ? options.page_size
      : static_cast<int>(cute::bit_ceil(
            static_cast<unsigned>(cute::ceil_div(max_seq_len_kv_total, kv_tile_size)))) * kv_tile_size;

    std::vector<int> sequence_page_offsets{0};
    int num_pages = 0;
    for (int b = 0; b < shape.batch; b++) {
      int seq_len_cache = isVarLen
        ? cumulative_seqlen_kv_cache[b + 1] - cumulative_seqlen_kv_cache[b]
        : seq_len_kv_cache;
      int seq_len_new = isVarLen
        ? cumulative_seqlen_kv[b + 1] - cumulative_seqlen_kv[b]
        : seq_len_kv;
      int pages_per_seq = ceil_div(seq_len_cache + seq_len_new, paged_kv.page_size);
      sequence_page_offsets.push_back(sequence_page_offsets.back() + pages_per_seq);
      num_pages += pages_per_seq;
    }
    int kv_rows = isVarLen
      ? num_pages * paged_kv.page_size
      : sequence_page_offsets[1] * paged_kv.page_size;

    auto shape_Q = cute::make_shape(seq_len_qo, head_size_qk, num_heads_q,  batch);
    auto shape_K = cute::make_shape(kv_rows, head_size_qk, num_heads_kv, batch);
    auto shape_V = cute::make_shape(head_size_vo, kv_rows, num_heads_kv, batch);
    auto shape_O = cute::make_shape(seq_len_qo, head_size_vo, num_heads_q,  batch);

    stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
    stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
    stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
    stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
    stride_SQ = StrideScaleQ{};
    stride_SK = StrideScaleK{};
    stride_SV = StrideScaleV{};

    block_Q.reset(static_cast<std::size_t>(batch) * num_heads_q * seq_len_qo * head_size_qk);
    block_K.reset(static_cast<std::size_t>(batch) * num_heads_kv * kv_rows * head_size_qk);
    block_V.reset(static_cast<std::size_t>(batch) * num_heads_kv * kv_rows * head_size_vo);
    block_O.reset(static_cast<std::size_t>(batch) * num_heads_q * seq_len_qo * head_size_vo);
    block_ref_O.reset(static_cast<std::size_t>(batch) * num_heads_q * seq_len_qo * head_size_vo);

    // Zero-initialize output buffer for the kernel result
    // block_ref_O is fully written in verify() before being read, so no initialization needed
    compat::memset(block_O.get(), 0, block_O.size() * sizeof(ElementO));
    assert(paged_kv.page_size >= CollectiveMainloop::kMinPageRows &&
           paged_kv.page_size % CollectiveMainloop::kMinPageRows == 0);

    int max_pages_per_seq = 1;
    for (int b = 0; b < shape.batch; ++b) {
      max_pages_per_seq = std::max(max_pages_per_seq, sequence_page_offsets[b + 1] - sequence_page_offsets[b]);
    }
    std::vector<int> page_table(std::size_t(shape.batch) * max_pages_per_seq, 0);
    for (int b = 0; b < shape.batch; ++b) {
      int* physical_pages = page_table.data() + std::size_t(b) * max_pages_per_seq;
      int const pages_per_seq = sequence_page_offsets[b + 1] - sequence_page_offsets[b];
      std::iota(physical_pages, physical_pages + pages_per_seq, 0);
      std::shuffle(physical_pages, physical_pages + pages_per_seq, std::mt19937{std::random_device{}()});
    }
    paged_kv.max_pages_per_seq = max_pages_per_seq;
    paged_kv.page_table.reset(page_table.size());
    paged_kv.page_table.copy_from_host(page_table.data(), page_table.size());

    initialize_block(block_Q, seed + 2023);
    initialize_block(block_K, seed + 2022);
    initialize_block(block_V, seed + 2021);
    
    if (!cumulative_seqlen_q.empty()) {
      device_cumulative_seqlen_q.reset(cumulative_seqlen_q.size());
      device_cumulative_seqlen_q.copy_from_host(cumulative_seqlen_q.data(), cumulative_seqlen_q.size());
    }

    if (!cumulative_seqlen_kv.empty()) {
      device_cumulative_seqlen_kv.reset(cumulative_seqlen_kv.size());
      device_cumulative_seqlen_kv.copy_from_host(cumulative_seqlen_kv.data(), cumulative_seqlen_kv.size());
    }

    if (!cumulative_seqlen_kv_cache.empty()) {
      device_cumulative_seqlen_kv_cache.reset(cumulative_seqlen_kv_cache.size());
      device_cumulative_seqlen_kv_cache.copy_from_host(cumulative_seqlen_kv_cache.data(), cumulative_seqlen_kv_cache.size());
    }

    if constexpr (isVarLen) {
      shape.seq_len_qo.cumulative_length = device_cumulative_seqlen_q.get();
      shape.seq_len_kv.cumulative_length = device_cumulative_seqlen_kv.get();
      shape.seq_len_kv_cache.cumulative_length = device_cumulative_seqlen_kv_cache.get();
      if constexpr (BlockScale) {
        if (!cumulative_scale_q.empty()) {
          device_cumulative_scale_q.reset(cumulative_scale_q.size());
          device_cumulative_scale_q.copy_from_host(cumulative_scale_q.data(), cumulative_scale_q.size());
        }
        shape.seq_len_qo.cumulative_scale_length = device_cumulative_scale_q.get();
      }
    }

    block_Q_dq.reset(block_Q.size());
    block_K_dq.reset(block_K.size());
    block_V_dq.reset(block_V.size());

    convert_dtype<ElementQ, ElementQKMMAVerify, BenchmarkRunnerFMHA>(block_Q, block_Q_dq);
    convert_dtype<ElementK, ElementQKMMAVerify, BenchmarkRunnerFMHA>(block_K, block_K_dq);
    convert_dtype<ElementV, ElementPVMMAVerify, BenchmarkRunnerFMHA>(block_V, block_V_dq);

    if constexpr (F8kvF16mma) {
      apply_dequantization(block_K, block_K_dq, scale_k);
      apply_dequantization(block_V, block_V_dq, scale_v);
    } else if constexpr (BlockScale) {
      auto scale_q = cute::ceil_div(head_size_qk, GROUP_SIZE);
      auto scale_k = cute::ceil_div(head_size_qk, GROUP_SIZE);
      int scale_rows = cutlass::round_up(kv_rows, cutlass::mha::kernel::kBlockScaleRowAlign);
      int scale_v = cute::ceil_div(scale_rows, GROUP_SIZE);

      auto shape_scale_K = cute::make_shape(scale_rows, scale_k, num_heads_kv, batch);
      auto shape_scale_V = cute::make_shape(head_size_vo, scale_v, num_heads_kv, batch);

      stride_SK = cutlass::make_cute_packed_stride(StrideScaleK{}, shape_scale_K);
      stride_SV = cutlass::make_cute_packed_stride(StrideScaleV{}, shape_scale_V);

      block_scaleK.reset(cute::size(shape_scale_K));
      block_scaleV.reset(cute::size(shape_scale_V));

      initialize_scale(block_scaleK, options);
      initialize_scale(block_scaleV, options);

      auto layout_Q = cute::make_layout(shape_Q, stride_Q);
      auto layout_K = cute::make_layout(shape_K, stride_K);
      auto layout_V = cute::make_layout(shape_V, stride_V);

      auto layout_scale_K = cute::make_layout(shape_scale_K, stride_SK);
      auto layout_scale_V = cute::make_layout(shape_scale_V, stride_SV);

      apply_scale<ElementQKMMAVerify, ElementK>(block_K_dq.get(), block_K.get(), layout_K, block_scaleK.get(), layout_scale_K);
      apply_scale<ElementPVMMAVerify, ElementV>(block_V_dq.get(), block_V.get(), layout_V, block_scaleV.get(), layout_scale_V);

      // ScaleQ must use the GQA-fusion layout when the kernel packs query heads
      // into the Q rows (PacksGqa). fmha_scaleq_rows() rounds head_group_q*seq_len_qo
      // up to the block alignment and the head extent collapses to num_heads_kv.
      // The stride handed to the kernel must be this packed layout; the old
      // (seq_len_qo, scale_q, num_heads_q, batch) shape produces a wrong stride_SQ
      // and the device reads ScaleQ out of bounds.
      const int gqa_group = num_heads_q / num_heads_kv;
      const int q_len     = seq_len_qo;
      const int rows_q    = cutlass::mha::kernel::fmha_scaleq_rows(PacksGqa, q_len, gqa_group);
      const int heads_q   = PacksGqa ? num_heads_kv : num_heads_q;
      const int row_heads = PacksGqa ? gqa_group : 1;

      auto shape_scale_Q = cute::make_shape(rows_q, scale_q, heads_q, batch);
      stride_SQ = cutlass::make_cute_packed_stride(StrideScaleQ{}, shape_scale_Q);

      block_scaleQ.reset(cute::size(shape_scale_Q));
      initialize_scale(block_scaleQ, options);

      auto layout_scale_Q = cute::make_layout(
          cute::make_shape(q_len, scale_q, cute::make_shape(row_heads, heads_q), batch),
          cute::make_stride(cute::_1{}, cute::get<1>(stride_SQ),
                            cute::make_stride(q_len, cute::get<2>(stride_SQ)),
                            cute::get<3>(stride_SQ)));
      apply_scale<ElementQKMMAVerify, ElementQ>(block_Q_dq.get(), block_Q.get(), layout_Q, block_scaleQ.get(), layout_scale_Q);
    }

    return shape;
  }

  template <class Kernel>
  static void launch_kernel(typename Kernel::Params params, int min_smem_size = 0) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    dim3 const block = Kernel::get_block_shape();
    dim3 const grid = Kernel::get_grid_shape(params);

    // configure smem size and carveout
    int smem_size = std::max<int>(Kernel::SharedStorageSize, min_smem_size);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    // Launch parameters depend on whether SYCL compiler supports work-group scratch memory extension
    compat::experimental::launch_properties launch_props {
      syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
      syclex::sub_group_size<cute::intel::sg_size>,
#if (SYCL_INTEL_TARGET == 35)
      intelex::grf_size<512>
#else
      intelex::grf_size<256>
#endif
    };
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
#if defined(CUTLASS_SYCL_PROFILING_ENABLED)
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(policy, params);
    EventManager::getInstance().addEvent(event);
#else
    compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel, false>(policy, params);
#endif
  }

  static void run(typename FMHAKernel::Params params) {
    launch_kernel<FMHAKernel>(params, params.kernel.smem_size);
    if constexpr (!is_same_v<ReductionKernel, void>) {
      if (ReductionKernel::requires_reduction(params)) {
        // The in-order queue orders the reduction after the attention kernel.
        auto reduce_params = ReductionKernel::to_underlying_arguments(params);
        launch_kernel<typename ReductionKernel::Kernel>(reduce_params);
      }
    }
  }

  void run(::benchmark::State& state, const FMHAOptions &options, const cutlass::KernelHardwareInfo &hw_info) {

    if (options.seq_len_qo <= 0 || options.seq_len_kv < 0 || options.seq_len_kv_cache < 0) {
      state.SkipWithError("Invalid config: Q length must be positive and KV lengths must be non-negative");
      return;
    }

    if (options.seq_len_kv == 0 && options.seq_len_kv_cache == 0) {
      state.SkipWithError("Invalid config: complete KV sequence must not be empty");
      return;
    }

    if (options.page_size < 0 ||
        (options.page_size > 0 &&
         !MHA_NAMESPACE::collective::fmha_page_size_fits(options.page_size,
                                                         CollectiveMainloop::kMinPageRows))) {
      state.SkipWithError("Invalid config: page_size must be zero or the kernel's minimum page rows times a power of two");
      return;
    }

    if (options.head_size_qk != FMHAConfiguration::HeadDim ||
        options.head_size_vo != FMHAConfiguration::HeadDim) {
      state.SkipWithError("Invalid config: head_size_qk and head_size_vo must match ShapeOutput head dimension");
      return;
    }

    ProblemShapeType problem_size = initialize(options);

    float const descales[3] = {float(scale_q), float(scale_k), float(scale_v)};
    block_descale.reset(3);
    block_descale.copy_from_host(descales, 3);

    auto make_arguments = [&]() {
      typename FMHAKernel::Arguments args{
        {
          problem_size,
          block_Q.get(), stride_Q,
          block_K.get(), stride_K,
          block_V.get(), stride_V,
          block_O.get(), stride_O,
          block_descale.get() + 1, block_descale.get() + 2, block_descale.get(),
          block_scaleQ.get(), stride_SQ,
          block_scaleK.get(), stride_SK,
          block_scaleV.get(), stride_SV,
          GROUP_SIZE
        },
        {
          options.softmax_scale,
          paged_kv.page_table.get(),
          paged_kv.max_pages_per_seq,
          paged_kv.page_size
        },
        {},
        hw_info
      };
      // Match the library launcher: shape-based split count, and one work-group per XeCore for long-cache GQA decode.
      if constexpr (Persistent && !isVarLen) {
        args.saturation_cores_hint = MHA_NAMESPACE::kernel::estimate_saturation_cores_for_shape(
            options.batch, options.num_heads_kv, options.seq_len_qo, options.seq_len_kv,
            options.seq_len_kv_cache, int(get<1>(typename CollectiveMainloop::TileShapeQK{})),
            options.num_heads_q);
      }
#if (SYCL_INTEL_TARGET == 35)
      if constexpr (!isVarLen && PacksGqa && CollectiveMainloop::BLK_Q <= 16) {
        bool const step_32kb = CollectiveMainloop::BLK_K * options.head_size_qk * sizeof_bits_v<ElementK> / 8 >= 32 * 1024;
        int const kv_len_total = options.seq_len_kv + options.seq_len_kv_cache;
        bool const long_enough_for_cap = (sizeof_bits_v<ElementK> == 8 && !BlockScale)
            ? (kv_len_total > 4096)
            : true;
        bool const one_wg_grid =
            MHA_NAMESPACE::device::detail::fmha_decode_one_wg_per_xecore(
                options.batch, options.num_heads_kv, kv_len_total) ||
            (kv_len_total > 4096 && options.batch * options.num_heads_kv >= 64);
        if (options.head_size_qk == 128 && step_32kb && long_enough_for_cap && one_wg_grid) {
          args.kernel.smem_size = 256 * 1024;
        }
      }
#endif
      return args;
    };

    typename FMHAKernel::Arguments arguments = make_arguments();

    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

    if (!FMHAKernel::can_implement(arguments)) {
      state.SkipWithError("FMHA kernel cannot implement this configuration");
      return;
    }

    // Initialize the workspace
    auto status = FMHAKernel::initialize_workspace(arguments, workspace.get());
    if (status != cutlass::Status::kSuccess) {
      state.SkipWithError("Failed to initialize FMHA workspace");
      return;
    }

    typename FMHAKernel::Params params = FMHAKernel::to_underlying_arguments(arguments, workspace.get());

    for (int i = 0; i < options.warmup; ++i) {
      run(params);
    }
    compat::wait();

    if (options.verify_mode != VerifyMode::None) {
      if (options.warmup == 0){
        run(params);
        compat::wait();
      }
      bool passed = verify(problem_size, Causal, options.verify_mode == VerifyMode::Device);
      if (not passed) {
        state.SkipWithError("Disposition Failed.");
        return;
      }
    }

    state.counters["batch"] = options.batch;
    state.counters["num_heads_q"] = options.num_heads_q;
    state.counters["num_heads_kv"] = options.num_heads_kv;
    state.counters["seq_len_qo"] = options.seq_len_qo;
    state.counters["seq_len_kv"] = options.seq_len_kv;
    state.counters["seq_len_kv_cache"] = options.seq_len_kv_cache;
    state.counters["head_size_kv"] = options.head_size_qk;
    state.counters["head_size_vo"] = options.head_size_vo;
    state.counters["page_size"] = paged_kv.page_size;
    state.counters["scale"] = options.softmax_scale;
    state.counters["causal"] = Causal;
    state.counters["varlen"] = isVarLen;

    std::stringstream extra_label;
    extra_label << "layoutQ=RowMajor ";
    extra_label << "layoutK=ColumnMajor ";
    extra_label << "layoutV=RowMajor ";

    state.SetLabel(extra_label.str());
    double batched_qo_x_kv = 0.0;
    double batched_effective_seq_len_qo = 0.0;
    double batched_effective_seq_len_kv = 0.0;
    auto accumulate_work = [&](int seq_len_qo, int seq_len_kv, int seq_len_kv_cache) {
      bool causal_with_new_kv = Causal && seq_len_kv > 0;
      int active_seq_len_qo = causal_with_new_kv
          ? cute::min(seq_len_qo, seq_len_kv)
          : seq_len_qo;
      double effective_seq_len_kv_new = causal_with_new_kv
          ? seq_len_kv - active_seq_len_qo + ((active_seq_len_qo + 1) / 2.0)
          : static_cast<double>(seq_len_kv);
      double effective_seq_len_kv = seq_len_kv_cache + effective_seq_len_kv_new;
      batched_qo_x_kv += active_seq_len_qo * effective_seq_len_kv;
      batched_effective_seq_len_qo += active_seq_len_qo;
      batched_effective_seq_len_kv += effective_seq_len_kv;
    };

    if constexpr (isVarLen) {
      for (int batch_idx = 0; batch_idx < options.batch; ++batch_idx) {
        accumulate_work(
            cumulative_seqlen_q[batch_idx + 1] - cumulative_seqlen_q[batch_idx],
            cumulative_seqlen_kv[batch_idx + 1] - cumulative_seqlen_kv[batch_idx],
            cumulative_seqlen_kv_cache[batch_idx + 1] - cumulative_seqlen_kv_cache[batch_idx]);
      }
    } else {
      accumulate_work(options.seq_len_qo, options.seq_len_kv, options.seq_len_kv_cache);
      batched_qo_x_kv *= options.batch;
      batched_effective_seq_len_qo *= options.batch;
      batched_effective_seq_len_kv *= options.batch;
    }

    double flops_qk = 2.0 * options.num_heads_q * batched_qo_x_kv * options.head_size_qk;
    double flops_pv = 2.0 * options.num_heads_q * batched_qo_x_kv * options.head_size_vo;
    double gflops = (flops_qk + flops_pv) * 1e-9;

    double bytes_qk = options.num_heads_q * batched_effective_seq_len_qo * options.head_size_qk * sizeof_bits_v<ElementQ> / 8.0 +
                      options.num_heads_kv * batched_effective_seq_len_kv * options.head_size_qk * sizeof_bits_v<ElementK> / 8.0;
    double bytes_pv = options.num_heads_kv * batched_effective_seq_len_kv * options.head_size_vo * sizeof_bits_v<ElementV> / 8.0 +
                      options.num_heads_q * batched_effective_seq_len_qo * options.head_size_vo * sizeof_bits_v<ElementO> / 8.0;
    if constexpr (BlockScale) {
      double constexpr scale_bytes = sizeof_bits_v<ElementScale> / 8.0;
      if constexpr (!F8kvF16mma) {
        bytes_qk += options.num_heads_q * batched_effective_seq_len_qo *
                    cute::ceil_div(options.head_size_qk, GROUP_SIZE) * scale_bytes;
      }
      bytes_qk += options.num_heads_kv * batched_effective_seq_len_kv *
                  cute::ceil_div(options.head_size_qk, GROUP_SIZE) * scale_bytes;
      if constexpr (!FP4Input) {
        bytes_pv += options.num_heads_kv * (batched_effective_seq_len_kv / GROUP_SIZE) *
                    options.head_size_vo * scale_bytes;
      }
    }
    double mega_bytes_transferred = (bytes_qk + bytes_pv) * 1e-6;

    initialize_counters(state);
    int32_t counter = 1;
    for(auto _ : state) {
      state.PauseTiming();

      typename FMHAKernel::Arguments arguments = make_arguments();

      size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
      cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

      if (!FMHAKernel::can_implement(arguments)) {
        state.SkipWithError("FMHA kernel cannot implement this configuration");
        return;
      }

      // Initialize the workspace
      auto status = FMHAKernel::initialize_workspace(arguments, workspace.get());
      if (status != cutlass::Status::kSuccess) {
        state.SkipWithError("Failed to initialize FMHA workspace");
        return;
      }

      typename FMHAKernel::Params params = FMHAKernel::to_underlying_arguments(arguments, workspace.get());

      state.ResumeTiming();

      GPU_Clock timer;
      timer.start();
      run(params);
      auto ms_elapsed = timer.milliseconds();
      update_counters(state, ms_elapsed);
      state.SetIterationTime(ms_elapsed / 1000);
      counter++;
    }
    finalize_counters(state, gflops, mega_bytes_transferred);
  }

private:
  static void initialize_counters(::benchmark::State& state) {
    state.counters["avg_runtime_ms"] = 0;
    state.counters["best_runtime_ms"] = std::numeric_limits<double>::max();
  }

  static void update_counters(::benchmark::State& state, double ms_elapsed) {
    state.PauseTiming();
    state.counters["total_runtime_ms"] += ms_elapsed;
    state.counters["best_runtime_ms"] = std::min<double>(state.counters["best_runtime_ms"], ms_elapsed);
    state.ResumeTiming();
  }

  static void finalize_counters(::benchmark::State& state,  double gflop, double mega_bytes_transferred) {
    state.counters["avg_runtime_ms"] =
      state.counters["total_runtime_ms"] / static_cast<double>(state.iterations());
    state.counters["avg_tflops"] = gflop / state.counters["avg_runtime_ms"];
    state.counters["avg_throughput"] = mega_bytes_transferred / state.counters["avg_runtime_ms"];
    state.counters["best_tflop"] = gflop / state.counters["best_runtime_ms"];
    state.counters["best_bandwidth"] = mega_bytes_transferred / state.counters["best_runtime_ms"];
  }
};

}

#define CUTLASS_FMHA_BENCHMARK(F) cutlass::benchmark::BenchmarkRegistry<cutlass::benchmark::FMHAOptions>::Register(#F, &F##_func)

#define CUTLASS_CREATE_FMHA_BENCHMARK(F)                          \
  static void F##_func(                                           \
      ::benchmark::State& state,                                  \
      cutlass::benchmark::FMHAOptions const& options,                 \
      cutlass::KernelHardwareInfo const& hw_info) {               \
    auto bench = cutlass::benchmark::BenchmarkRunnerFMHA<F>();    \
    bench.run(state, options, hw_info);                           \
  }
