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
  \brief Dispatches Flash Attention V2 prefill/decode examples to concrete binaries.
*/

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

#include "cutlass/cutlass.h"
#include "06_xe_fmha_fwd_dispatch.hpp"

using namespace fmha_fwd_dispatch;

namespace {

constexpr char const* ConcreteTargetDirectory = "targets";

bool starts_with(std::string const& value, std::string const& prefix) {
  return value.rfind(prefix, 0) == 0;
}

bool parse_int(std::string const& value, int& result) {
  char* end = nullptr;
  errno = 0;
  long parsed = std::strtol(value.c_str(), &end, 10);
  if (errno != 0 || end == value.c_str() || *end != '\0' || parsed < INT_MIN || parsed > INT_MAX) {
    return false;
  }
  result = static_cast<int>(parsed);
  return true;
}

bool parse_bool(std::string const& value, bool& result) {
  if (value == "true" || value == "1") {
    result = true;
    return true;
  }
  if (value == "false" || value == "0") {
    result = false;
    return true;
  }
  return false;
}

bool read_arg_value(char const** argv, int index, std::string const& name, std::string& value) {
  std::string arg(argv[index]);
  std::string prefix = "--" + name + "=";
  if (starts_with(arg, prefix)) {
    value = arg.substr(prefix.size());
    return true;
  }
  return false;
}

bool is_bool_option_assignment(std::string const& arg, std::string const& name) {
  return starts_with(arg, "--" + name + "=");
}

bool is_dispatch_bool_option(std::string const& arg) {
  return arg == "--varlen" || arg == "--is_causal" ||
      is_bool_option_assignment(arg, "varlen") ||
      is_bool_option_assignment(arg, "is_causal");
}

bool is_flag_option(std::string const& arg) {
  return arg == "--help" || arg == "--varlen" || arg == "--is_causal"
      || arg == "--uniform_decode_lengths" || arg == "--check_kv_dequant";
}

bool is_option_without_assignment(std::string const& arg) {
  return starts_with(arg, "--") && arg.find('=') == std::string::npos;
}

bool parse_bool_option(std::string const& name, std::string const& value, bool& result) {
  if (!parse_bool(value, result)) {
    std::cerr << "Error: invalid --" << name << " value: " << value
              << ". Expected true, false, 1, or 0." << std::endl;
    return false;
  }
  return true;
}

bool is_unsupported_dispatch_option(std::string const& arg) {
  return arg == "--use_paged_kv" || starts_with(arg, "--use_paged_kv=");
}

bool parse_options(int argc, char const** argv, DispatchOptions& options) {
  for (int index = 1; index < argc; ++index) {
    std::string arg(argv[index]);
    std::string value;

    if (is_unsupported_dispatch_option(arg)) {
      std::cerr << "Error: unsupported dispatcher option: " << arg << std::endl;
      return false;
    }
    if (is_option_without_assignment(arg) && !is_flag_option(arg)) {
      std::cerr << "Error: options with values must use --name=value form: " << arg << std::endl;
      return false;
    }
    if (arg == "--help") {
      options.help = true;
      continue;
    }
    if (arg == "--is_causal") {
      options.is_causal = true;
      continue;
    }
    if (read_arg_value(argv, index, "is_causal", value)) {
      if (!parse_bool_option("is_causal", value, options.is_causal)) {
        return false;
      }
      continue;
    }
    if (arg == "--varlen") {
      options.varlen = true;
      continue;
    }
    if (read_arg_value(argv, index, "varlen", value)) {
      if (!parse_bool_option("varlen", value, options.varlen)) {
        return false;
      }
      continue;
    }
    if (read_arg_value(argv, index, "mode", value)) {
      if (value.empty()) {
        std::cerr << "Error: missing value for --mode" << std::endl;
        return false;
      }
      options.mode = value;
      continue;
    }
    if (read_arg_value(argv, index, "q_dtype", value)) {
      if (value.empty()) {
        std::cerr << "Error: missing value for --q_dtype" << std::endl;
        return false;
      }
      options.q_dtype = value;
      continue;
    }
    if (read_arg_value(argv, index, "kv_dtype", value)) {
      if (value.empty()) {
        std::cerr << "Error: missing value for --kv_dtype" << std::endl;
        return false;
      }
      options.kv_dtype = value;
      continue;
    }
    if (read_arg_value(argv, index, "mma_dtype", value)) {
      if (value.empty()) {
        std::cerr << "Error: missing value for --mma_dtype" << std::endl;
        return false;
      }
      options.mma_dtype = value;
      continue;
    }
    if (read_arg_value(argv, index, "head_size_qk", value)) {
      if (!parse_int(value, options.head_size_qk)) {
        std::cerr << "Error: invalid --head_size_qk value: " << value << std::endl;
        return false;
      }
      continue;
    }
    if (read_arg_value(argv, index, "head_size_vo", value)) {
      if (!parse_int(value, options.head_size_vo)) {
        std::cerr << "Error: invalid --head_size_vo value: " << value << std::endl;
        return false;
      }
      options.head_size_vo_specified = true;
      continue;
    }
    if (read_arg_value(argv, index, "page_size", value)) {
      if (!parse_int(value, options.page_size)) {
        std::cerr << "Error: invalid --page_size value: " << value << std::endl;
        return false;
      }
      options.page_size_specified = true;
      continue;
    }
  }
  return true;
}

// Standalone example binaries are built once per mode, head dimension and data format (see
// CMakeLists.txt), so the concrete target name carries all three.
std::string concrete_target_name(DispatchOptions const& options) {
  std::string name = "06_xe_fmha_fwd_" + options.mode + "_hdim" +
      std::to_string(options.head_size_qk) + "_";
  if (options.varlen) {
    name += "varlen_";
  }
  name += dtype_suffix(options);
  return name;
}

bool is_dispatch_option_assignment(std::string const& arg) {
  return starts_with(arg, "--mode=") || starts_with(arg, "--q_dtype=") ||
      starts_with(arg, "--kv_dtype=") || starts_with(arg, "--mma_dtype=");
}

void print_usage(char const* argv0) {
  std::cout
      << "SYCL*TLA FMHA\n\n"
      << "Usage:\n"
      << "  " << argv0 << " --head_size_qk=<int> [options]\n\n"
      << "Required options:\n"
      << "  --head_size_qk=<int>       Head dimension for Q/K; selects hdim 64, 72 (bf16 prefill), 96, 128, 192, 256, or 512\n\n"
      << "Data formats:\n"
      << "  bf16          bfloat16 data\n"
      << "  fp8_e5m2      FP8 E5M2 data\n"
      << "  fp8_e4m3      FP8 E4M3 data\n"
    #if (SYCL_INTEL_TARGET == 35)
      << "  fp16          float16 query data for mixed KV targets\n"
      << "  fp4_e2m1      FP4 E2M1 data\n"
      << "  mxfp8_e5m2    MX FP8 E5M2 data\n"
      << "  mxfp8_e4m3    MX FP8 E4M3 data\n"
      << "  mxfp4_e2m1    MX FP4 E2M1 data\n\n"
      << "  Mixed KV targets (--q_dtype with --kv_dtype):\n"
      << "  fp16 + fp8_e4m3 / mxfp8_e4m3   fp16 Q, fp8 K/V on the fp16 MMA\n"
      << "  bf16 + fp8_e4m3                bf16 Q, fp8 K/V on bf16 (default) or fp8 MMA (--mma_dtype)\n"
      << "  bf16 + fp8_e5m2                CRI D256 decode --varlen with --mma_dtype=bf16 only\n\n"
    #else
      << "\n"
    #endif
      << "Options:\n"
      << "  --help                     Display this usage statement\n"
      << "  --mode=<prefill|decode>    Run prefill or decode attention; defaults to prefill\n"
      << "  --q_dtype=<type>           Query data format; defaults to bf16\n"
      << "  --kv_dtype=<type>          Key/value format for mixed KV targets\n"
      << "  --mma_dtype=<type>         MMA operand format for bf16 Q + fp8_e4m3 K/V (bf16, fp8_e4m3)\n"
      << "  --is_causal[=<bool>]       Apply causal masking\n"
      << "  --window_left=<int>        With --is_causal: sliding window of that many keys before each query\n"
      << "  --varlen[=<bool>]          Use variable-length prefill or single-token decode\n"
      << "  --scheduler=<value>        Scheduler: Individual or Persistent\n"
      << "  --batch=<int>              Batch size\n"
      << "  --num_heads_q=<int>        Number of query heads\n"
      << "  --num_heads_kv=<int>       Number of key/value heads\n"
      << "  --seq_len_qo=<int>         Query/output sequence length\n"
      << "  --seq_len_kv=<int>         Key/value sequence length\n"
      << "  --seq_len_kv_cache=<int>   Cached key/value sequence length\n"
      << "  --page_size=<int>          KV page size\n"
      << "  --kv_compression_ratio=<int> Run --seq_len_kv_cache / ratio cached KV tokens\n"
      << "  --head_size_vo=<int>       Head dimension for V/O; must match --head_size_qk when specified\n"
      << "  --iterations=<int>         Timed iterations\n"
      << "  --warmup=<int>             Warmup iterations before timing\n"
      << "  --cache_flush=<int>        Cache flush mode: 0=disabled, 1=rotate buffers\n"
      << "  --kv_dequant=auto|inkernel|prepass  K/V conversion for fixed-length mixed-precision prefill\n"
      << "  --check_kv_dequant         Compare conversion modes (tolerance when tiles differ or scales are folded)\n"
      << "  --verify=<0|1|2>           0|none, 1|device (default), 2|host\n"
      << "  Other runtime options are forwarded to the selected concrete binary.\n";
}

bool is_executable(std::string const& path) {
#ifdef _WIN32
  return _access(path.c_str(), 0) == 0;  // exists; Windows has no execute permission bit
#else
  return access(path.c_str(), X_OK) == 0;
#endif
}

std::string executable_directory(char const* argv0) {
#ifdef _WIN32
  char* program = nullptr;  // full path, also when found through PATH
  std::string argv0_string(_get_pgmptr(&program) == 0 && program ? program : argv0);
  auto slash = argv0_string.find_last_of("/\\");
#else
  std::string argv0_string(argv0);
  auto slash = argv0_string.find_last_of('/');
#endif
  if (slash != std::string::npos) {
    return argv0_string.substr(0, slash + 1);
  }

#ifdef _WIN32
  return "";
#else
  char path[PATH_MAX] = {};
  ssize_t size = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (size <= 0) {
    return "";
  }
  path[size] = '\0';
  std::string resolved_path(path);
  slash = resolved_path.find_last_of('/');
  if (slash == std::string::npos) {
    return "";
  }
  return resolved_path.substr(0, slash + 1);
#endif
}

std::string executable_path(char const* argv0, std::string const& selected_target) {
  std::string directory = executable_directory(argv0);
  if (!directory.empty()) {
    std::string target_path = directory + ConcreteTargetDirectory + "/" + selected_target;
    if (is_executable(target_path)) {
      return target_path;
    }

    std::string legacy_path = directory + selected_target;
    if (is_executable(legacy_path)) {
      return legacy_path;
    }

    return target_path;
  }
  return selected_target;
}

std::vector<std::string> make_forwarded_args(int argc, char const** argv, DispatchOptions const& options, std::string const& selected_path) {
  std::vector<std::string> forwarded_args;
  forwarded_args.reserve(argc + 3);
  forwarded_args.push_back(selected_path);

  for (int index = 1; index < argc; ++index) {
    std::string arg(argv[index]);
    if (is_dispatch_option_assignment(arg) || is_dispatch_bool_option(arg)) {
      continue;
    }
    forwarded_args.push_back(arg);
  }

  if (options.is_causal) {
    forwarded_args.push_back("--is_causal");
  }
  if (options.varlen) {
    forwarded_args.push_back("--varlen");
  }

  return forwarded_args;
}

bool is_shell_safe_char(char ch) {
  return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
      (ch >= '0' && ch <= '9') || ch == '/' || ch == '.' || ch == '_' ||
      ch == '-' || ch == '=' || ch == ':' || ch == ',';
}

std::string shell_display_arg(std::string const& arg) {
  bool needs_quote = arg.empty();
  for (char ch : arg) {
    if (!is_shell_safe_char(ch)) {
      needs_quote = true;
      break;
    }
  }
  if (!needs_quote) {
    return arg;
  }

  std::string quoted = "'";
  for (char ch : arg) {
    if (ch == '\'') {
      quoted += "'\\''";
    } else {
      quoted += ch;
    }
  }
  quoted += "'";
  return quoted;
}

void print_execution_command(std::vector<std::string> const& args) {
  std::cout << "Executing command:\n  ";
  for (std::size_t index = 0; index < args.size(); ++index) {
    if (index != 0) {
      std::cout << ' ';
    }
    std::cout << shell_display_arg(args[index]);
  }
  std::cout << std::endl;
}

void print_missing_executable_error(
    DispatchOptions const& options,
    std::string const& selected_target,
    std::string const& selected_path) {
  std::cerr
      << "Error: selected FMHA executable was not found.\n\n"
      << "Requested configuration:\n"
      << "  mode: " << options.mode << "\n"
      << "  q_dtype: " << options.q_dtype << "\n"
      << "  kv_dtype: " << effective_kv_dtype(options) << "\n"
      << "  head_size_qk: " << options.head_size_qk << "\n"
      << "  head_size_vo: " << (options.head_size_vo_specified ? options.head_size_vo : options.head_size_qk) << "\n"
      << "  varlen: " << (options.varlen ? "true" : "false") << "\n\n"
      << "Selected target:\n"
      << "  " << selected_target << "\n\n"
      << "Tried executable:\n"
      << "  " << selected_path << "\n\n"
      << "If this concrete FMHA target was not built, run from the CMake build directory:\n"
      << "  ninja " << selected_target << "\n";
}

} // namespace

int main(int argc, char const** argv) {
  DispatchOptions options;
  if (!parse_options(argc, argv, options)) {
    return EXIT_FAILURE;
  }
  if (options.help) {
    print_usage(argv[0]);
    return EXIT_SUCCESS;
  }
  if (!validate_options(options)) {
    return EXIT_FAILURE;
  }

  std::string selected_target = concrete_target_name(options);
#ifdef _WIN32
  std::string selected_path = executable_path(argv[0], selected_target + ".exe");
#else
  std::string selected_path = executable_path(argv[0], selected_target);
#endif
  std::vector<std::string> forwarded_args = make_forwarded_args(argc, argv, options, selected_path);
  print_execution_command(forwarded_args);

#ifdef _WIN32
  // Windows cannot replace a process: _execv returns to the caller at once, so spawn, wait and pass
  // the exit code on. _spawnv joins the arguments with spaces, so those with spaces need quotes.
  std::vector<std::string> quoted_args;
  for (auto const& arg : forwarded_args) {
    quoted_args.push_back(arg.find(' ') == std::string::npos ? arg : '"' + arg + '"');
  }
  std::vector<char const*> spawn_args;
  for (auto const& arg : quoted_args) {
    spawn_args.push_back(arg.c_str());
  }
  spawn_args.push_back(nullptr);

  std::cout.flush();
  intptr_t exit_code = _spawnv(_P_WAIT, selected_path.c_str(), spawn_args.data());
  if (exit_code != -1) {
    return static_cast<int>(exit_code);
  }
#else
  std::vector<char*> exec_args;
  exec_args.reserve(forwarded_args.size() + 1);
  for (auto& arg : forwarded_args) {
    exec_args.push_back(const_cast<char*>(arg.c_str()));
  }
  exec_args.push_back(nullptr);

  if (selected_path.find('/') == std::string::npos) {
    execvp(selected_path.c_str(), exec_args.data());
  } else {
    execv(selected_path.c_str(), exec_args.data());
  }
#endif
  if (errno == ENOENT) {
    print_missing_executable_error(options, selected_target, selected_path);
    return EXIT_FAILURE;
  }
  std::cerr << "Error: failed to execute " << selected_path << ": " << std::strerror(errno) << std::endl;
  return EXIT_FAILURE;
}
