#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Convert FMHA concrete binary commands to dispatcher commands.

Purpose:

    Convert command files that invoke individual FMHA concrete binaries into
    commands that invoke the single 06_xe_fmha_fwd dispatcher binary.

The input file contains one command line per line. The first token must be a
concrete FMHA executable name, for example:

    ./examples/06_bmg_flash_attention/06_xe_fmha_fwd_prefill_hdim128_bfloat16_t --batch=1 --num_heads_q=64 --num_heads_kv=8 --seq_len_qo=128 --seq_len_kv=128 --head_size_qk=128 --head_size_vo=128 --iterations=100 --verify=0 --warmup=2 --is_causal

The script infers dispatcher options from the executable name, replaces the
executable with 06_xe_fmha_fwd, and preserves runtime arguments. The example
above becomes:

    ./examples/06_bmg_flash_attention/06_xe_fmha_fwd --mode=prefill --q_dtype=bf16 --batch=1 --num_heads_q=64 --num_heads_kv=8 --seq_len_qo=128 --seq_len_kv=128 --head_size_qk=128 --head_size_vo=128 --iterations=100 --verify=0 --warmup=2 --is_causal

If --head_size_qk is present, it must match the hdim encoded in the concrete
target name. If it is absent, the script adds the hdim value inferred from the
target.

Usage:

    python3 examples/06_bmg_flash_attention/tools/command_converter.py original_cmd.txt -o new_cmd.txt

The input file is required. If -o/--output is not specified, converted commands
are written to new_cmd.txt in this tools directory.

By default, any unsupported input line stops conversion with an error. To keep
converting valid lines and save unsupported lines separately, use:

    python3 examples/06_bmg_flash_attention/tools/command_converter.py original_cmd.txt -o new_cmd.txt --skip-invalid

With --skip-invalid, unsupported lines are written to failed_cmd.txt next to the
output file by default, without printing each failed line to stderr. Each failed
line is saved with a preceding comment that explains why conversion failed. To
choose the failed-lines file explicitly, use:

    python3 examples/06_bmg_flash_attention/tools/command_converter.py original_cmd.txt -o new_cmd.txt --skip-invalid --failed-output failed_cmd.txt

The final summary prints the input and converted output paths, the expected,
successful, and failed command-line counts, and, when failed lines were saved,
the failed-output path.

Note:

    This tool performs a best-effort conversion based on the target naming and
    command-line conventions known at the time it is updated. FMHA option
    relationships may continue to evolve, so please review the converted
    commands before using them for benchmark or validation runs. If a converted
    command does not match the intended behavior, adjust it manually or ask the
    maintainer to update this tool for the new convention.

Compatibility notes:

    Target names with varlen add --varlen, including decode varlen. Head size
    512 and BF16-Q mixed-precision targets do not support varlen. Mixed KV targets infer
    both --q_dtype and --kv_dtype, including the older FP16-Q target suffixes.

    Old executable names that contain cached_kv are accepted for compatibility
    and mapped to the current dispatcher command shape. cached_kv is not emitted
    in the converted command; --seq_len_kv_cache and --page_size remain runtime
    arguments. --use_paged_kv and --use_paged_kv=<bool> are removed because this
    option no longer affects target execution.
"""

import argparse
import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


TARGET_RE = re.compile(r"^06_xe_fmha_fwd_(prefill|decode)_hdim(64|72|96|128|192|256|512)_(.+)$")

DTYPE_SUFFIX_TO_ARGS = {
    "bf16": ["--q_dtype=bf16"],
    "bfloat16_t": ["--q_dtype=bf16"],
    "fp8_e5m2": ["--q_dtype=fp8_e5m2"],
    "float_e5m2_t": ["--q_dtype=fp8_e5m2"],
    "fp8_e4m3": ["--q_dtype=fp8_e4m3"],
    "float_e4m3_t": ["--q_dtype=fp8_e4m3"],
    "fp4_e2m1": ["--q_dtype=fp4_e2m1"],
    "float_e2m1_t": ["--q_dtype=fp4_e2m1"],
    "mxfp8_e5m2": ["--q_dtype=mxfp8_e5m2"],
    "mx_float_e5m2_t": ["--q_dtype=mxfp8_e5m2"],
    "mxfp8_e4m3": ["--q_dtype=mxfp8_e4m3"],
    "mx_float_e4m3_t": ["--q_dtype=mxfp8_e4m3"],
    "mxfp4_e2m1": ["--q_dtype=mxfp4_e2m1"],
    "mx_float_e2m1_t": ["--q_dtype=mxfp4_e2m1"],
    "fp8kvfp16mma": ["--q_dtype=fp16", "--kv_dtype=fp8_e4m3"],
    "mxfp8kvfp16mma": ["--q_dtype=fp16", "--kv_dtype=mxfp8_e4m3"],
    "mmafp16_kvfp8_e4m3": ["--q_dtype=fp16", "--kv_dtype=fp8_e4m3"],
    "mmafp16_kvmxfp8_e4m3": ["--q_dtype=fp16", "--kv_dtype=mxfp8_e4m3"],
    "qfp16_kvfp8_e4m3_mmafp16": ["--q_dtype=fp16", "--kv_dtype=fp8_e4m3"],
    "qfp16_kvmxfp8_e4m3_mmafp16": ["--q_dtype=fp16", "--kv_dtype=mxfp8_e4m3"],
    "qbf16_kvfp8_e4m3_mmabf16": ["--q_dtype=bf16", "--kv_dtype=fp8_e4m3"],
    "qbf16_kvfp8_e4m3_mmafp8": ["--q_dtype=bf16", "--kv_dtype=fp8_e4m3", "--mma_dtype=fp8_e4m3"],
}

TARGET_SELECTION_OPTIONS = ("--mode=", "--q_dtype=", "--kv_dtype=", "--mma_dtype=")
REMOVED_COMPAT_OPTIONS = ("--use_paged_kv", "--use_paged_kv=")


@dataclass(frozen=True)
class TargetInfo:
    mode: str
    head_dim: str
    dtype_args: List[str]
    varlen: bool


@dataclass(frozen=True)
class ConversionResult:
    expected_count: int
    converted_count: int
    failed_count: int
    failed_output: Optional[Path]


def parse_target_name(target_name: str) -> TargetInfo:
    match = TARGET_RE.match(target_name)
    if not match:
        raise ValueError(f"unsupported FMHA target name: {target_name}")

    mode, head_dim, suffix = match.groups()
    varlen = False

    if suffix.startswith("varlen_cached_kv_"):
        varlen = True
        suffix = suffix[len("varlen_cached_kv_") :]
    elif suffix.startswith("varlen_"):
        varlen = True
        suffix = suffix[len("varlen_") :]
    elif suffix.startswith("cached_kv_"):
        suffix = suffix[len("cached_kv_") :]

    dtype_args = DTYPE_SUFFIX_TO_ARGS.get(suffix)
    if dtype_args is None:
        raise ValueError(f"unsupported FMHA dtype suffix in target {target_name}: {suffix}")
    if head_dim == "72" and (mode == "decode" or dtype_args != ["--q_dtype=bf16"]):
        raise ValueError(f"head size 72 supports only bf16 prefill: {target_name}")
    if head_dim == "512" and (varlen or any("e2m1" in arg for arg in dtype_args)):
        raise ValueError(f"head size 512 does not support varlen or FP4: {target_name}")
    if varlen and len(dtype_args) > 1 and dtype_args[0] == "--q_dtype=bf16":
        raise ValueError(f"in-kernel Q quantization does not support varlen: {target_name}")

    return TargetInfo(mode=mode, head_dim=head_dim, dtype_args=dtype_args, varlen=varlen)


def is_removed_compat_arg(arg: str) -> bool:
    return arg == REMOVED_COMPAT_OPTIONS[0] or arg.startswith(REMOVED_COMPAT_OPTIONS[1])


def is_target_selection_arg(arg: str) -> bool:
    if arg == "--varlen" or arg.startswith("--varlen="):
        return True
    return any(arg.startswith(option) for option in TARGET_SELECTION_OPTIONS)


def converted_executable(old_executable: str) -> str:
    directory = os.path.dirname(old_executable)
    if directory:
        if os.path.basename(directory) == "targets":
            directory = os.path.dirname(directory)
        return os.path.join(directory, "06_xe_fmha_fwd")
    return "06_xe_fmha_fwd"


def convert_tokens(tokens: List[str]) -> List[str]:
    if not tokens:
        return []

    old_executable = tokens[0]
    target_info = parse_target_name(os.path.basename(old_executable))
    forwarded_args = [
        arg
        for arg in tokens[1:]
        if not is_target_selection_arg(arg) and not is_removed_compat_arg(arg)
    ]

    new_tokens = [
        converted_executable(old_executable),
        f"--mode={target_info.mode}",
        *target_info.dtype_args,
    ]
    if target_info.varlen:
        new_tokens.append("--varlen")
    new_tokens.extend(forwarded_args)

    old_head_size_qk = next((arg for arg in forwarded_args if arg.startswith("--head_size_qk=")), None)
    if old_head_size_qk is None:
        new_tokens.append(f"--head_size_qk={target_info.head_dim}")
    elif old_head_size_qk != f"--head_size_qk={target_info.head_dim}":
        raise ValueError(f"target hdim{target_info.head_dim} does not match {old_head_size_qk}")

    return new_tokens


def default_failed_output_path(output_path: Path) -> Path:
    return output_path.parent / "failed_cmd.txt"


def convert_file(
    input_path: Path,
    output_path: Path,
    skip_invalid: bool,
    failed_output_path: Optional[Path],
) -> ConversionResult:
    output_lines = []
    failed_lines = []
    expected_count = 0

    with input_path.open("r", encoding="utf-8") as input_file:
        for line_number, raw_line in enumerate(input_file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            expected_count += 1
            try:
                tokens = shlex.split(line)
                new_tokens = convert_tokens(tokens)
            except ValueError as error:
                message = f"line {line_number}: {error}"
                if not skip_invalid:
                    raise ValueError(message) from error
                failed_lines.append(f"# failed: {message}\n{raw_line.rstrip()}\n")
                continue

            output_lines.append(shlex.join(new_tokens))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write("\n".join(output_lines))
        if output_lines:
            output_file.write("\n")

    resolved_failed_output = None
    if failed_lines:
        resolved_failed_output = failed_output_path or default_failed_output_path(output_path)
        resolved_failed_output.parent.mkdir(parents=True, exist_ok=True)
        with resolved_failed_output.open("w", encoding="utf-8") as failed_output_file:
            failed_output_file.write("\n".join(failed_lines))
    elif skip_invalid:
        stale_failed_output = failed_output_path or default_failed_output_path(output_path)
        if stale_failed_output.exists():
            stale_failed_output.unlink()

    return ConversionResult(
        expected_count=expected_count,
        converted_count=sum(1 for line in output_lines if line),
        failed_count=len(failed_lines),
        failed_output=resolved_failed_output,
    )


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Convert concrete FMHA target command lines to 06_xe_fmha_fwd dispatcher command lines.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input text file with one concrete FMHA command line per line.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=script_dir / "new_cmd.txt",
        help="Output text file for converted command lines. Defaults to new_cmd.txt in this tools directory.",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip unsupported input lines instead of failing.",
    )
    parser.add_argument(
        "--failed-output",
        type=Path,
        help="Output text file for unsupported input lines. Defaults to failed_cmd.txt next to the output file.",
    )
    args = parser.parse_args()

    if args.failed_output is not None and not args.skip_invalid:
        parser.error("--failed-output requires --skip-invalid")

    try:
        result = convert_file(args.input, args.output, args.skip_invalid, args.failed_output)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print("\n\n******Summary******")
    print(f"converted input: {args.input} -> output: {args.output}")
    print(
        "command lines: "
        f"expected={result.expected_count}, converted={result.converted_count}, failed={result.failed_count}"
    )
    if result.failed_count:
        print(f"failed lines: {result.failed_count} -> failed output: {result.failed_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())