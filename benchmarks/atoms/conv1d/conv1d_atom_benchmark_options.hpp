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
/*!
  \file benchmarks/atoms/conv1d/conv1d_atom_benchmark_options.hpp
  \brief Config-line options for the conv1d atom benchmark (cutlass_benchmarks_conv1d_atom_xe).

  The shape is spelled in GDN model terms (batch / head counts / head dims / seq_len),
  the shape of a GDN layer's conv1d front-end (example 57 runs the full one). It is
  only integer math here: conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads *
  head_v_dim, and num_tokens is each sequence padded up to kTokenPad, summed over the
  batch. Nothing GDN is included; the kernel is conv1d_atom_kernel.hpp, block2D copies
  plus cute::conv1d_dw.
*/

#pragma once

#include <iostream>
#include <sstream>
#include <string>

#include <benchmark/benchmark.h>

#include "cutlass/cutlass.h"
#include "cutlass/util/command_line.h"

#include "../../applications/common.hpp"

#include "conv1d_atom_kernel.hpp"

namespace cutlass::benchmark::conv1d {

/* Each sequence is padded to the 64-token GDN chunk size, as a chunkwise GDN prefill
 * front-end pads it, so a row moves the tokens such a front-end moves at that shape. */
inline constexpr int kTokenPad = 64;

struct Conv1dAtomBenchmarkOptions {
  bool error = false;

  // ---- shape, in GDN terms ----
  int batch       = 1;
  int num_v_heads = 64;
  int num_k_heads = 16;
  int head_k_dim  = 128;
  int head_v_dim  = 128;
  int seq_len     = 4096;
  int conv_width  = 4;

  // ---- tile shape ----
  /// Output positions one work-group's tile covers. 1 isolates what block2D plus static
  /// strides buy on their own, so pos1 -> pos8 is the tiling gain.
  int pos_per_tile = 8;
  /// 32-channel block2D messages per subgroup; 32 bf16 is the per-message ceiling.
  int blocks_per_sg = 1;

  /// silu on the conv output.
  int activation = 1;

  std::string bm_name = "Conv1D";
  int  iterations = ITERATIONS;
  bool verify = false;

  /* Static instruction count of the kernel, read off the IGC dump's //.instCount and
   * passed back in, to publish instructions per token. 0 == not supplied. An input
   * because nothing at runtime can observe it. */
  int inst_count = 0;

  int conv_dim() const { return num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim; }

  int num_tokens() const { return batch * ((seq_len + kTokenPad - 1) / kTokenPad) * kTokenPad; }

  void parse(int argc, const char** args) {
    cutlass::CommandLine cmd(argc, args);
    char const* prefix = "[conv1d atom benchmark] ";

    cmd.get_cmd_line_argument("batch", batch, batch);
    cmd.get_cmd_line_argument("num_v_heads", num_v_heads, num_v_heads);
    cmd.get_cmd_line_argument("num_k_heads", num_k_heads, num_k_heads);
    cmd.get_cmd_line_argument("head_k_dim", head_k_dim, head_k_dim);
    cmd.get_cmd_line_argument("head_v_dim", head_v_dim, head_v_dim);
    cmd.get_cmd_line_argument("seq_len", seq_len, seq_len);
    cmd.get_cmd_line_argument("conv_width", conv_width, conv_width);
    cmd.get_cmd_line_argument("pos_per_tile", pos_per_tile, pos_per_tile);
    cmd.get_cmd_line_argument("blocks_per_sg", blocks_per_sg, blocks_per_sg);
    cmd.get_cmd_line_argument("activation", activation, activation);
    cmd.get_cmd_line_argument("bm_name", bm_name, bm_name);
    cmd.get_cmd_line_argument("iterations", iterations, iterations);
    cmd.get_cmd_line_argument("verify", verify, verify);
    cmd.get_cmd_line_argument("inst_count", inst_count, inst_count);

    if (batch <= 0 || num_v_heads <= 0 || num_k_heads <= 0 || head_k_dim <= 0 ||
        head_v_dim <= 0 || seq_len <= 0) {
      std::cerr << prefix << "Error: shape parameters must be positive\n";
      error = true;
    }
    if (!error && !conv1d_atom_shape_ok(num_tokens(), conv_dim(), conv_width, pos_per_tile,
                                        blocks_per_sg, prefix)) {
      error = true;
    }
    if (iterations < 1) {
      std::cerr << prefix << "Error: --iterations (" << iterations << ") must be at least 1\n";
      error = true;
    }
  }

  /// <bm_name>/<shape>/w<W>/atom_pos<T>_blk<N>[_noact].
  std::string benchmark_name() const {
    std::ostringstream ss;
    ss << bm_name << "/" << batch << "x" << num_v_heads << "x" << num_k_heads << "x" << seq_len
       << "x" << head_k_dim << "x" << head_v_dim << "/w" << conv_width << "/atom_pos"
       << pos_per_tile << "_blk" << blocks_per_sg;
    if (activation == 0) ss << "_noact";
    return ss.str();
  }
};

}  // namespace cutlass::benchmark::conv1d
