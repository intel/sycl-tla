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
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "cutlass/util/command_line.h"
#include "cutlass/util/verify_mode.hpp"

enum class FmhaCacheFlushMode {
  Disabled = 0,
  RotateBuffers = 1
};

// Command line options parsing
struct Options {

  bool help;
  bool error;
  bool is_causal;
  int window_left = -1;  // Sliding window of a causal run: keys behind each query; -1 is unbounded
  bool fast_exp = false;
  bool varlen = false;
  bool use_paged_kv = true;
  FmhaCacheFlushMode cache_flush_mode;
  std::string scheduler;
  // Data format; empty selects the first format built into the binary.
  std::string q_dtype;
  std::string kv_dtype;
  std::string mma_dtype;
  std::string kv_dequant = "auto";
  bool check_kv_dequant = false;
  std::string layout;

  int batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, page_size, head_size_qk, head_size_vo, iterations, warmup;
  cutlass::VerifyMode verify;
  int seq_chunk_len = 0;  // KV chunk length for the sequence-parallel (LSE) example; <= 0 = one chunk
  int page_pool_pages = 0;
  int kv_compression_ratio = 1;
  int seq_len_kv_cache_context = 0;
  float softmax_scale;
  // --cu_seqlens_q / --cu_seqlens_kv (varlen): cumulative sequence lengths, batch + 1 entries from 0.
  std::vector<int> cu_seqlens_q;
  std::vector<int> cu_seqlens_kv;
  bool uniform_decode_lengths = false;

  Options()
      : help(false), error(false), is_causal(false), varlen(false), use_paged_kv(true), cache_flush_mode(FmhaCacheFlushMode::RotateBuffers), batch(32), num_heads_q(16), num_heads_kv(16), seq_len_qo(512), head_size_qk(128),
        seq_len_kv(0), seq_len_kv_cache(0), page_size(0), head_size_vo(128), iterations(100), warmup(100), verify(cutlass::VerifyMode::Device), softmax_scale(1.f), scheduler("Individual"), layout("bhld") {}

  // Parses the command line
  void parse(int argc, char const **args, int default_seq_len_qo, int default_head_dim) {
    cutlass::CommandLine cmd(argc, args);

    if (cmd.check_cmd_line_flag("help")) {
      help = true;
      return;
    }

    if (cmd.check_cmd_line_flag("is_causal")) {
      is_causal = true;
    }
    if (cmd.check_cmd_line_flag("fast_exp")) {
      fast_exp = true;
    }

    if (cmd.check_cmd_line_flag("varlen")) {
      varlen = true;
    }
    uniform_decode_lengths = cmd.check_cmd_line_flag("uniform_decode_lengths");
    if (uniform_decode_lengths && !varlen) {
      std::cerr << "Invalid: --uniform_decode_lengths requires --varlen" << std::endl;
      error = true;
      return;
    }

    cmd.get_cmd_line_argument("window_left", window_left, -1);
    if (window_left >= 0 && !is_causal) {
      std::cerr << "Invalid: --window_left requires --is_causal" << std::endl;
      error = true;
      return;
    }

    cmd.get_cmd_line_argument("scheduler", scheduler, std::string("Individual"));
    cmd.get_cmd_line_argument("q_dtype", q_dtype, std::string());
    cmd.get_cmd_line_argument("kv_dtype", kv_dtype, std::string());
    cmd.get_cmd_line_argument("mma_dtype", mma_dtype, std::string());
    cmd.get_cmd_line_argument("layout", layout, std::string("bhld"));
    cmd.get_cmd_line_argument("kv_dequant", kv_dequant, std::string("auto"));
    check_kv_dequant = cmd.check_cmd_line_flag("check_kv_dequant");
    if (kv_dequant != "auto" && kv_dequant != "inkernel" && kv_dequant != "prepass") {
      std::cerr << "Invalid: --kv_dequant must be auto, inkernel or prepass\n";
      error = true;
      return;
    }

    if (layout == "HND" || layout == "hnd") {
      layout = "bhld";
    } else if (layout == "NHD" || layout == "nhd") {
      layout = "blhd";
    }
    if (layout != "bhld" && layout != "blhd") {
      std::cerr << "Invalid: layout must be HND/BHLD or NHD/BLHD" << std::endl;
      error = true;
      return;
    }

    cmd.get_cmd_line_argument("batch", batch, 32);
    cmd.get_cmd_line_argument("num_heads_q", num_heads_q, 16);
    cmd.get_cmd_line_argument("num_heads_kv", num_heads_kv, num_heads_q);
    cmd.get_cmd_line_argument("seq_len_qo", seq_len_qo, default_seq_len_qo);
    cmd.get_cmd_line_argument("seq_len_kv", seq_len_kv, seq_len_qo);
    cmd.get_cmd_line_argument("seq_len_kv_cache", seq_len_kv_cache, 0);
    // A head size given for only one of QK / VO also sets the other.
    cmd.get_cmd_line_argument("head_size_qk", head_size_qk, -1);
    cmd.get_cmd_line_argument("head_size_vo", head_size_vo, -1);
    if (head_size_qk < 0 && head_size_vo < 0) {
      head_size_qk = head_size_vo = default_head_dim;
    } else if (head_size_qk < 0) {
      head_size_qk = head_size_vo;
    } else if (head_size_vo < 0) {
      head_size_vo = head_size_qk;
    }
    cmd.get_cmd_line_argument("iterations", iterations, 100);
    cmd.get_cmd_line_argument("warmup", warmup, 1);
    if (!cutlass::parse_verify_mode(cmd, verify)) {
      error = true;
      return;
    }
    int cache_flush = static_cast<int>(FmhaCacheFlushMode::RotateBuffers);
    cmd.get_cmd_line_argument("cache_flush", cache_flush, cache_flush);
    if (cache_flush == static_cast<int>(FmhaCacheFlushMode::Disabled)) {
      cache_flush_mode = FmhaCacheFlushMode::Disabled;
    } else if (cache_flush == static_cast<int>(FmhaCacheFlushMode::RotateBuffers)) {
      cache_flush_mode = FmhaCacheFlushMode::RotateBuffers;
    } else {
      std::cerr << "Invalid: cache_flush must be 0 (disabled) or 1 (rotate buffers)" << std::endl;
      error = true;
      return;
    }
    cmd.get_cmd_line_argument("page_size", page_size, 0);
    cmd.get_cmd_line_argument("page_pool_pages", page_pool_pages, 0);
    cmd.get_cmd_line_argument("kv_compression_ratio", kv_compression_ratio, 1);
    cmd.get_cmd_line_argument("seq_chunk_len", seq_chunk_len, 0);
    // Retained as a no-op for compatibility; all KV sequences use the unified page table.
    cmd.get_cmd_line_argument("use_paged_kv", use_paged_kv, true);

    if (page_size < 0) {
      std::cerr << "Invalid: page_size must be non-negative" << std::endl;
      error = true;
      return;
    }
    if (!parse_cu_seqlens(cmd)) {
      error = true;
      return;
    }
    if (page_pool_pages < 0 || (page_pool_pages > 0 && (page_size == 0 || varlen))) {
      std::cerr << "Invalid: page_pool_pages must be non-negative and requires --page_size without --varlen"
                << std::endl;
      error = true;
      return;
    }
    if (page_pool_pages > 0) {
      constexpr int64_t kMaxBlock2DRows = (1LL << 24) - 1;
      int64_t const pool_rows = int64_t(page_pool_pages) * page_size;
      if (pool_rows > kMaxBlock2DRows
          || (head_size_qk > 0 && pool_rows > std::numeric_limits<int>::max() / head_size_qk)) {
        std::cerr << "Invalid: page_pool_pages exceeds the 2^24 - 1 block-2D KV row limit or head-stride range" << std::endl;
        error = true;
        return;
      }
    }
    if (kv_compression_ratio < 1) {
      std::cerr << "Invalid: kv_compression_ratio must be positive" << std::endl;
      error = true;
      return;
    }
    if (seq_len_qo <= 0 || seq_len_kv < 0 || seq_len_kv_cache < 0
        || int64_t(seq_len_kv) + seq_len_kv_cache == 0) {
      std::cerr << "Invalid: Q length must be positive and KV lengths must be non-negative with a positive sum" << std::endl;
      error = true;
      return;
    }
    seq_len_kv_cache_context = seq_len_kv_cache;
    seq_len_kv_cache = int((int64_t(seq_len_kv_cache) + kv_compression_ratio - 1)
                          / kv_compression_ratio);
    if (int64_t(seq_len_kv) + seq_len_kv_cache > std::numeric_limits<int>::max()) {
      std::cerr << "Invalid: total stored KV length exceeds the supported integer range" << std::endl;
      error = true;
      return;
    }
    float default_softmax_scale = 1.f / sqrt(static_cast<float>(head_size_qk));
    cmd.get_cmd_line_argument("softmax_scale", softmax_scale, default_softmax_scale);
  }

  // --cu_seqlens_q (and --cu_seqlens_kv, default: the same as Q) give the sequence lengths the way a
  // varlen caller passes them; batch and the maximum Q / KV lengths follow from them.
  bool parse_cu_seqlens(cutlass::CommandLine const& cmd) {
    cmd.get_cmd_line_arguments("cu_seqlens_q", cu_seqlens_q);
    cmd.get_cmd_line_arguments("cu_seqlens_kv", cu_seqlens_kv);
    if (cu_seqlens_q.empty() && cu_seqlens_kv.empty()) {
      return true;
    }
    if (!varlen) {
      std::cerr << "Invalid: --cu_seqlens_q / --cu_seqlens_kv need --varlen" << std::endl;
      return false;
    }
    if (cu_seqlens_q.empty()) {
      std::cerr << "Invalid: --cu_seqlens_kv needs --cu_seqlens_q" << std::endl;
      return false;
    }
    if (cu_seqlens_kv.empty()) {
      cu_seqlens_kv = cu_seqlens_q;
    }
    auto max_len = [](std::vector<int> const& cu, char const* name, int& max_seqlen) {
      if (cu.size() < 2 || cu[0] != 0) {
        std::cerr << "Invalid --" << name << ": needs at least two entries and must start at 0" << std::endl;
        return false;
      }
      max_seqlen = 0;
      for (size_t i = 1; i < cu.size(); ++i) {
        if (cu[i] <= cu[i - 1]) {
          std::cerr << "Invalid --" << name << ": entries must be strictly increasing" << std::endl;
          return false;
        }
        max_seqlen = std::max(max_seqlen, cu[i] - cu[i - 1]);
      }
      return true;
    };
    if (!max_len(cu_seqlens_q, "cu_seqlens_q", seq_len_qo) || !max_len(cu_seqlens_kv, "cu_seqlens_kv", seq_len_kv)) {
      return false;
    }
    if (cu_seqlens_kv.size() != cu_seqlens_q.size()) {
      std::cerr << "Invalid: --cu_seqlens_q and --cu_seqlens_kv must have the same number of entries" << std::endl;
      return false;
    }
    int const num_seqs = static_cast<int>(cu_seqlens_q.size()) - 1;
    if (cmd.check_cmd_line_flag("batch") && batch != num_seqs) {
      std::cerr << "Invalid: --batch=" << batch << " does not match the " << num_seqs
                << " sequences of --cu_seqlens_q" << std::endl;
      return false;
    }
    batch = num_seqs;
    if (seq_len_kv_cache != 0) {
      std::cerr << "Invalid: --cu_seqlens_q / --cu_seqlens_kv do not support --seq_len_kv_cache" << std::endl;
      return false;
    }
    return true;
  }

  /// Prints the usage statement.
  std::ostream &print_usage(std::ostream &out) const {

    out << "Xe FMHA Example\n\n"
        << "Options:\n\n"
        << "  --help                      If specified, displays this usage statement\n\n"
        << "  --is_causal                 Apply Causal Mask to the output of first Matmul\n"
        << "  --window_left=<int>         With --is_causal: sliding window, each query sees itself and this many keys before it\n"
        << "  --varlen                    Enable variable sequence length\n"
        << "  --uniform_decode_lengths   With decode --varlen: use the specified cache length for every request\n"
        << "  --cu_seqlens_q=<int,...>    With --varlen: cumulative Q lengths (batch + 1 entries from 0) instead of\n"
        << "                              random lengths; sets --batch and --seq_len_qo\n"
        << "  --cu_seqlens_kv=<int,...>   With --cu_seqlens_q: cumulative K/V lengths (default: --cu_seqlens_q)\n"
        << "  --scheduler=\"Value\"       Choose between Individual or Persistent Scheduler\n"
        << "  --q_dtype=<type>            Query data format; defaults to the first format of the binary\n"
        << "  --layout=<HND|NHD>          Tensor memory layout; BHLD/BLHD aliases are accepted\n"
        << "  --kv_dtype=<type>           Key/value data format for mixed KV formats\n"
        << "  --mma_dtype=<type>          MMA operand format for --q_dtype=bf16 --kv_dtype=fp8_e4m3 (bf16 or fp8_e4m3; default bf16)\n"
        << "                              E5M2 KV is supported with bf16 MMA for CRI D256 decode --varlen only\n"
        << "  --batch=<int>               Sets the Batch Size of the Multi-Head Self Attention module\n"
        << "  --num_heads_q=<int>         Sets the Number of Attention Heads for Key-Value pair the Multi-Head Self Attention module\n"
        << "  --num_heads_kv=<int>        Sets the Number of Attention Heads for Query input in the Multi-Head Self Attention module\n"
        << "  --seq_len_qo=<int>          Sets the Sequence length of the Query input in Multi-Head Self Attention module\n"
        << "  --seq_len_kv=<int>          Sets the Sequence length of the Key-Value pair in Multi-Head Self Attention module\n"
        << "  --seq_len_kv_cache=<int>    Sets the Sequence length of the cached Key-Value pair in Multi-Head Self Attention module\n"
        << "  --use_paged_kv=<bool>       Accepted for compatibility; KV paging is always enabled\n"
        << "  --page_size=<int>           KV page size. Defaults to one page covering the complete KV sequence\n"
        << "  --page_pool_pages=<int>     > 0: back the paged KV of all sequences with one pool of this many pages per KV\n"
        << "                              head; every logical page maps to a random pool page (pages may be shared between\n"
        << "                              sequences). Bounds K/V memory for long-context decode benchmarks; requires\n"
        << "                              --page_size and no --varlen\n"
        << "  --kv_compression_ratio=<int> > 1: --seq_len_kv_cache is a context length whose KV cache is stored compressed\n"
        << "                              by this ratio; the kernel attends to ceil(seq_len_kv_cache / ratio) cached tokens\n"
        << "  --seq_chunk_len=<int>       KV chunk length for the sequence-parallel (LSE) example; <= 0 runs one chunk\n"
        << "  --head_size_qk=<int>        Sets the Attention Head dimension of the 1st Matrix Multiplication in Multi-Head Self Attention module;\n"
        << "                              selects the kernel head dimension (64, 96, 128, 192, 256 or 512; default 128)\n"
        << "  --head_size_vo=<int>        Sets the Attention Head dimension of the 2nd Matrix Multiplication; must match --head_size_qk\n"
        << "  --iterations=<int>          Iterations\n"
        << "  --warmup=<int>              Warmup iterations before timing. --warmup=0 is supported: verification\n"
        << "                              (if enabled) then reuses the timed iterations' result instead, at the\n"
        << "                              cost of the reported perf numbers possibly being skewed by cold-start overhead\n"
        << "  --cache_flush=<int>          Cache flush mode: 0=disabled, 1=rotate buffers (default)\n"
        << "  --softmax_scale=<float>     Softmax scale factor. Defaults to 1/sqrt(head_size_qk) if not provided\n"
        << "  --kv_dequant=auto|inkernel|prepass  K/V conversion for fixed-length mixed-precision prefill\n"
        << "                              (FP16-Q with FP8/MXFP8 K/V, or BF16-Q with FP8 K/V on BF16 MMA).\n"
        << "                              Auto uses the pre-pass where conversion amortization pays off;\n"
        << "                              explicit inkernel/prepass modes override auto.\n"
        << "  --check_kv_dequant          Compare conversion modes (tolerance when tiles differ or scales are folded)\n"
        << "  --fast_exp                  Schraudolph 2^x softmax for full fp8 QKV prefill (fp8 only)\n"
        << "  --verify=<0|1|2>            0|none, 1|device (default), 2|host\n";
    return out;
  }
};
