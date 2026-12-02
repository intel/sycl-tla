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
    \brief The GEMM configurations the launch API exposes, one alias per gemm type.

    Each alias below is parameterised only by its WG/SG tile (and, for the block-scaled
    families, its scale group size), so a type plus a tile is enough to name a kernel —
    which is exactly what the solver in gemm_solver.hpp resolves a shape to. The element
    types, layouts, copy atoms and epilogue of each alias are the same ones the 00_gemm
    benchmark registers under the matching gemm type name, so a tile the solver picks runs
    the kernel the benchmark runs for that tile. The gemm type each alias corresponds
    to is spelled out above it.

    All 34 gemm types the benchmark registers are here: the plain A * B families
    (bf16/fp16/fp32/tf32/fp8/fp4, in every output-element variant the benchmark registers),
    the StreamK and activation-fused bf16 variants, W8A8 FP8, and the MX block-scaled
    FP8/FP4 families including their scalar-scale-A variants. Plus four the API has and the
    benchmark does not: the GemmBias* bf16 types, whose epilogue takes a per-column bias, so
    38 in all. Every family reduces to one of
    three shared spellings — detail::PlainGemm, W8A8GemmConfiguration and detail::MxGemm —
    so a type is three lines here, and what differs between two types is visible in those
    three lines rather than buried in repeated boilerplate.

    The FP8/FP4 families are CRI-only (SYCL_INTEL_TARGET == 35) and are simply absent
    elsewhere, matching how the benchmark guards them.
*/

#pragma once

#include "cutlass/bfloat16.h"
#include "cutlass/epilogue/thread/activation.h" // Identity / ReLu / SiLu / GELU
#include "cutlass/float8.h"                     // float_e4m3_t / float_e5m2_t, mx_float8_t
#include "cutlass/float_subbyte.h"              // float_e2m1_t, mx_float4_t
#include "cutlass/half.h"
#include "cutlass/tfloat32.h"

#include "gemm_configuration.hpp"

namespace cutlass::apps::gemm {

namespace detail {

/// D = alpha * (A * B) + beta * C.
template <class ElementOutput, class ElementCompute>
using LinComb = cutlass::epilogue::fusion::LinearCombination<ElementOutput, ElementCompute>;

/// D = ActivationFn(alpha * (A * B) + beta * C).
template <template <class> class ActivationFn, class ElementOutput, class ElementCompute>
using LinCombAct =
    cutlass::epilogue::fusion::LinCombEltAct<ActivationFn, ElementOutput, ElementCompute>;

/// D = ActivationFn(alpha * (A * B) + beta * C + bias), with one bias per column of D. `bias`
/// is N elements; its batch stride is 0, so the same vector applies to every L batch. The
/// activation is applied after the bias, which is what a fused linear layer wants.
template <template <class> class ActivationFn, class ElementOutput, class ElementCompute>
using LinCombBiasAct = cutlass::epilogue::fusion::XeLinCombPerColBiasEltAct<ActivationFn,
                                                                           ElementOutput,
                                                                           ElementCompute>;

/// D = alpha * (A * B) + beta * C + bias, bias per column as above.
///
/// Spelled as the activation-fused operation with an identity activation rather than as
/// fusion::LinCombPerColBias, which would be the obvious choice: on Xe that operation's
/// FusionCallbacks resolve to XeLinCombPerColBiasLegacy, whose bias operand is the
/// XeRowBroadcastLegacy in epilogue/fusion/legacy/ — kept, per its own comment, "for
/// backward compatibility with examples", and bypassed by the EVT tests. Going through
/// XeLinCombPerColBiasEltAct puts this type on the same current XeRowBroadcast as the three
/// activation-fused ones below, so all four share one broadcast implementation.
template <class ElementOutput, class ElementCompute>
using LinCombBias =
    LinCombBiasAct<cutlass::epilogue::thread::Identity, ElementOutput, ElementCompute>;

/// Shared spelling of every non-block-scaled, non-W8A8 configuration below: A row-major,
/// B as `LayoutB`, C and D row-major, one DPAS atom per SG tile. `MmaElement` is the element
/// the MMA atom is selected for, which is the operand element for every family except fp32,
/// where float operands are fed to a tfloat32_t atom.
template <class ElementIn, class MmaElement, class LayoutB, class ElementC, class ElementD,
          class ElementAccumulator, cutlass::gemm::device::Scheduler Sched, class EpilogueOp,
          int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
struct PlainGemm
    : cutlass::gemm::device::GemmConfiguration<
          cutlass::arch::IntelXe,
          ElementIn, cutlass::layout::RowMajor,
          ElementIn, LayoutB,
          ElementC, cutlass::layout::RowMajor,
          ElementD,
          cute::Shape<cute::Int<WG_M>, cute::Int<WG_N>, cute::Int<WG_K>>,
          Sched,
          XeTiledMMA<WG_M, WG_N, WG_K, SG_M, SG_N, ElementAccumulator, MmaElement>,
          void, void,
          EpilogueOp> {
  static_assert(WG_M % SG_M == 0, "WG_M must be divisible by SG_M");
  static_assert(WG_N % SG_N == 0, "WG_N must be divisible by SG_N");
};

} // namespace detail

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM: D = alpha * (A * B) + beta * C, no scale factors
/////////////////////////////////////////////////////////////////////////////////////////////////

/// gemm type "GemmBF16_RRR": bf16 x bf16, fp32 accumulate, bf16 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, cutlass::bfloat16_t, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmBF16FP32_RRR": as above with an fp32 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBF16FP32_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmStreamKBF16_RRR": the fp32-output bf16 GEMM decomposed
/// StreamK instead of one output tile per work-group. Selecting Scheduler::GemmStreamK swaps
/// the mainloop to KernelXeCooperative and the tile scheduler to PersistentTileSchedulerXeStreamK,
/// which needs a workspace — gemm_launch() sizes and allocates it like any other.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmStreamKBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::GemmStreamK,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm types "GemmReLU_/GemmSiLU_/GemmGELUBF16_RRR": the fp32-output bf16
/// GEMM with the activation fused into the epilogue, D = Act(alpha * A*B + beta * C). The
/// fusion's arguments are alpha/beta plus the activation's own state, so these accept the
/// same operands as the unfused type — and, like it, have no bias operand.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmReLUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombAct<cutlass::epilogue::thread::ReLu, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmSiLUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombAct<cutlass::epilogue::thread::SiLu, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmGELUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombAct<cutlass::epilogue::thread::GELU, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm types "GemmBias_/GemmBiasReLU_/GemmBiasSiLU_/GemmBiasGELUBF16_RRR":
/// the fp32-output bf16 GEMM with a per-column bias fused into the epilogue,
/// D = [Act](alpha * A*B + beta * C + bias) — a linear layer, with the activation after the
/// bias. These are the only types here whose fusion has a bias operand, so they are the only
/// ones for which gemm_launch()'s `bias` argument is honoured rather than rejected.
///
/// `bias` is N elements of fp32, one per column of D, and its batch stride is 0: the same
/// vector applies to all L batches. A null `bias` is legal and contributes 0, which makes
/// these numerically identical to the corresponding unfused type.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBiasBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombBias<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBiasReLUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombBiasAct<cutlass::epilogue::thread::ReLu, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBiasSiLUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombBiasAct<cutlass::epilogue::thread::SiLu, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmBiasGELUBF16_RRR =
    detail::PlainGemm<cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinCombBiasAct<cutlass::epilogue::thread::GELU, float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmFP16_RRR": fp16 x fp16, fp32 accumulate, fp16 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmFP16_RRR =
    detail::PlainGemm<cutlass::half_t, cutlass::half_t, cutlass::layout::RowMajor,
                      float, cutlass::half_t, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::half_t, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmFP16FP32_RRR": as above with an fp32 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmFP16FP32_RRR =
    detail::PlainGemm<cutlass::half_t, cutlass::half_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmFP32_RRR": fp32 operands rounded into the tf32 DPAS atom,
/// fp32 accumulate and output. Operand *storage* is float, which is what distinguishes this
/// from the tf32 type below.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmFP32_RRR =
    detail::PlainGemm<float, cutlass::tfloat32_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmTF32_RRR": tf32 x tf32, fp32 accumulate, tf32 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmTF32_RRR =
    detail::PlainGemm<cutlass::tfloat32_t, cutlass::tfloat32_t, cutlass::layout::RowMajor,
                      float, cutlass::tfloat32_t, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::tfloat32_t, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmTF32FP32_RRR": as above with an fp32 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmTF32FP32_RRR =
    detail::PlainGemm<cutlass::tfloat32_t, cutlass::tfloat32_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

#if (SYCL_INTEL_TARGET == 35)

/////////////////////////////////////////////////////////////////////////////////////////////////
// Plain GEMM, FP8 and FP4 operands (native DPAS, no scale factors)
/////////////////////////////////////////////////////////////////////////////////////////////////

/// gemm type "GemmE4M3_RRR": e4m3 x e4m3, fp32 accumulate, bf16 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE4M3_RRR =
    detail::PlainGemm<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::layout::RowMajor,
                      float, cutlass::bfloat16_t, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE4M3FP32_RRR": as above with an fp32 output.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE4M3FP32_RRR =
    detail::PlainGemm<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE4M3BF16_RRR": bf16 all the way through the epilogue —
/// bf16 C, bf16 D and a bf16 accumulator, so the DPAS atom accumulates in bf16 too.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE4M3BF16_RRR =
    detail::PlainGemm<cutlass::float_e4m3_t, cutlass::float_e4m3_t, cutlass::layout::RowMajor,
                      cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t,
                      cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, cutlass::bfloat16_t>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE5M2_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE5M2_RRR =
    detail::PlainGemm<cutlass::float_e5m2_t, cutlass::float_e5m2_t, cutlass::layout::RowMajor,
                      float, cutlass::bfloat16_t, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE5M2FP32_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE5M2FP32_RRR =
    detail::PlainGemm<cutlass::float_e5m2_t, cutlass::float_e5m2_t, cutlass::layout::RowMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE5M2BF16_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE5M2BF16_RRR =
    detail::PlainGemm<cutlass::float_e5m2_t, cutlass::float_e5m2_t, cutlass::layout::RowMajor,
                      cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t,
                      cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, cutlass::bfloat16_t>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE2M1FP32_RCR". B is column-major for the fp4 types, matching
/// the layout their tiles were tuned with.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE2M1FP32_RCR =
    detail::PlainGemm<cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::layout::ColumnMajor,
                      float, float, float, cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<float, float>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmE2M1BF16_RCR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
using GemmE2M1BF16_RCR =
    detail::PlainGemm<cutlass::float_e2m1_t, cutlass::float_e2m1_t, cutlass::layout::ColumnMajor,
                      cutlass::bfloat16_t, cutlass::bfloat16_t, cutlass::bfloat16_t,
                      cutlass::gemm::device::Scheduler::Gemm,
                      detail::LinComb<cutlass::bfloat16_t, cutlass::bfloat16_t>,
                      WG_M, WG_N, WG_K, SG_M, SG_N>;

/////////////////////////////////////////////////////////////////////////////////////////////////
// W8A8: FP8 operands upcast to FP16 inside the mainloop, fp32 accumulate and output
/////////////////////////////////////////////////////////////////////////////////////////////////

/// gemm type "GemmW8A8E4M3_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
struct GemmW8A8E4M3_RRR
    : cutlass::gemm::device::W8A8GemmConfiguration<
          cutlass::float_e4m3_t, cutlass::layout::RowMajor,
          cutlass::float_e4m3_t, cutlass::layout::RowMajor,
          float, cutlass::layout::RowMajor,
          float,
          cute::Shape<cute::Int<WG_M>, cute::Int<WG_N>, cute::Int<WG_K>>,
          XeW8A8TiledMMA<WG_M, WG_N, WG_K, SG_M, SG_N>,
          XE_2D_U8x32x32_LD_N, XE_2D_U8x32x32_LD_V> {
  static_assert(WG_M % SG_M == 0, "WG_M must be divisible by SG_M");
  static_assert(WG_N % SG_N == 0, "WG_N must be divisible by SG_N");
};

/// gemm type "GemmW8A8E5M2_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
struct GemmW8A8E5M2_RRR
    : cutlass::gemm::device::W8A8GemmConfiguration<
          cutlass::float_e5m2_t, cutlass::layout::RowMajor,
          cutlass::float_e5m2_t, cutlass::layout::RowMajor,
          float, cutlass::layout::RowMajor,
          float,
          cute::Shape<cute::Int<WG_M>, cute::Int<WG_N>, cute::Int<WG_K>>,
          XeW8A8TiledMMA<WG_M, WG_N, WG_K, SG_M, SG_N>,
          XE_2D_U8x32x32_LD_N, XE_2D_U8x32x32_LD_V> {
  static_assert(WG_M % SG_M == 0, "WG_M must be divisible by SG_M");
  static_assert(WG_N % SG_N == 0, "WG_N must be divisible by SG_N");
};

/////////////////////////////////////////////////////////////////////////////////////////////////
// MX block-scaled GEMM: one scale factor per GroupSize K elements, per operand
/////////////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

/// Shared spelling of the block-scaled configurations below: MX data/scale element pair, the
/// block-scaling DPAS atom, and scale tensors strided (1, scale_k, ...) per operand.
/// `Use2DBlockLoadScaleA` is false for the "ScalarScaleA" types, which load A's scales as
/// scalars instead of through a 2D block load — the only difference between those and their
/// unqualified siblings.
template <class MxType, class LayoutB, class ElementC, class ElementD,
          class ElementAccumulator, bool Use2DBlockLoadScaleA,
          int GroupSize, int WG_M, int WG_N, int WG_K, int SG_M, int SG_N>
struct MxGemm
    : cutlass::gemm::device::BlockScalingGemmConfiguration<
          cutlass::arch::IntelXe,
          typename MxType::DataType, cutlass::layout::RowMajor,
          typename MxType::DataType, LayoutB,
          ElementC, cutlass::layout::RowMajor,
          typename MxType::ScaleFactorType, cute::Stride<cute::_1, int64_t, int64_t>,
          ElementD,
          cute::Shape<cute::Int<WG_M>, cute::Int<WG_N>, cute::Int<WG_K>>,
          cutlass::gemm::device::Scheduler::Gemm,
          XeBlockScalingTiledMMA<WG_M, WG_N, WG_K, SG_M, SG_N, ElementAccumulator,
                                 typename MxType::DataType>,
          void, void, void, void,
          cute::Int<GroupSize>,
          LinComb<ElementD, ElementAccumulator>,
          Use2DBlockLoadScaleA> {
  static_assert(WG_M % SG_M == 0, "WG_M must be divisible by SG_M");
  static_assert(WG_N % SG_N == 0, "WG_N must be divisible by SG_N");
};

using MxE4M3 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using MxE5M2 = cutlass::mx_float8_t<cutlass::float_e5m2_t>;
using MxE2M1 = cutlass::mx_float4_t<cutlass::float_e2m1_t>;

} // namespace detail

/// gemm type "GemmMxE4M3_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE4M3_RRR =
    detail::MxGemm<detail::MxE4M3, cutlass::layout::RowMajor, float, cutlass::bfloat16_t, float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE4M3FP32_RRR". This is the one type registered at
/// two group sizes (32 and 128) on the same tile, so its group size is what tells its two
/// configurations apart.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE4M3FP32_RRR =
    detail::MxGemm<detail::MxE4M3, cutlass::layout::RowMajor, float, float, float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE4M3BF16_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE4M3BF16_RRR =
    detail::MxGemm<detail::MxE4M3, cutlass::layout::RowMajor, cutlass::bfloat16_t,
                   cutlass::bfloat16_t, cutlass::bfloat16_t,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE4M3ScalarScaleA_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE4M3ScalarScaleA_RRR =
    detail::MxGemm<detail::MxE4M3, cutlass::layout::RowMajor, float, cutlass::bfloat16_t, float,
                   /*Use2DBlockLoadScaleA =*/false, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE5M2_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE5M2_RRR =
    detail::MxGemm<detail::MxE5M2, cutlass::layout::RowMajor, float, cutlass::bfloat16_t, float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE5M2FP32_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE5M2FP32_RRR =
    detail::MxGemm<detail::MxE5M2, cutlass::layout::RowMajor, float, float, float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE5M2BF16_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE5M2BF16_RRR =
    detail::MxGemm<detail::MxE5M2, cutlass::layout::RowMajor, cutlass::bfloat16_t,
                   cutlass::bfloat16_t, cutlass::bfloat16_t,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE5M2ScalarScaleA_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE5M2ScalarScaleA_RRR =
    detail::MxGemm<detail::MxE5M2, cutlass::layout::RowMajor, float, cutlass::bfloat16_t, float,
                   /*Use2DBlockLoadScaleA =*/false, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE5M2ScalarScaleAFP32_RRR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE5M2ScalarScaleAFP32_RRR =
    detail::MxGemm<detail::MxE5M2, cutlass::layout::RowMajor, float, float, float,
                   /*Use2DBlockLoadScaleA =*/false, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE2M1_RCR". B is column-major here, matching
/// the layout the fp4 tiles were tuned with.
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE2M1_RCR =
    detail::MxGemm<detail::MxE2M1, cutlass::layout::ColumnMajor, float, cutlass::bfloat16_t,
                   float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE2M1FP32_RCR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE2M1FP32_RCR =
    detail::MxGemm<detail::MxE2M1, cutlass::layout::ColumnMajor, float, float, float,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE2M1BF16_RCR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE2M1BF16_RCR =
    detail::MxGemm<detail::MxE2M1, cutlass::layout::ColumnMajor, cutlass::bfloat16_t,
                   cutlass::bfloat16_t, cutlass::bfloat16_t,
                   /*Use2DBlockLoadScaleA =*/true, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

/// gemm type "GemmMxE2M1ScalarScaleA_RCR".
template <int WG_M, int WG_N, int WG_K, int SG_M, int SG_N, int GroupSize = 32>
using GemmMxE2M1ScalarScaleA_RCR =
    detail::MxGemm<detail::MxE2M1, cutlass::layout::ColumnMajor, float, cutlass::bfloat16_t,
                   float,
                   /*Use2DBlockLoadScaleA =*/false, GroupSize, WG_M, WG_N, WG_K, SG_M, SG_N>;

#endif

} // namespace cutlass::apps::gemm
