#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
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

"""Generate the translation units of one FMHA prefill or decode target.

Every target 06_xe_fmha_fwd_<mode>_hdim<N>[_varlen]_<format> runs one mode, head dimension and
data format; the 06_xe_fmha_fwd dispatcher exec()s the target of a command line. All prefill
(decode) targets are generated from one source, 06_xe_fmha_fwd_{prefill,decode}.cpp, which
selects the data format at runtime with an if/else chain in main():

    if (format == fmha::dtype::<Format>::name) {
      return run_<mode><fmha::dtype::<Format>, fmha::<Select>[, true]>(options);
    } else if (...) {
      ...
    }

A source with variable-length targets (prefill) selects the mode first and has one
chain per mode:

    if (options.varlen) {
      <chain whose branches pass `true` (the runner's isVarLen) as third template argument>
    } else {
      <chain>
    }

`<Select>` is the configuration selection template `template <int HeadDim> struct <Select>`,
specialized for every head dimension in an included flash_attention_v2/device/{prefill,decode}
application header. run_<mode>() selects the head dimension with a second if/else chain:

    if (head_dim == <N>) {
      return run_<mode>_hdim<Format, Select, [VarLen,] <N>>(options, prepare...);
    } else if (...)

and main() parses the options with `kDefaultHeadDim` (`constexpr int kDefaultHeadDim = <N>;`)
as the head dimension when neither --head_size_qk nor --head_size_vo is given.

The generated entry.cpp keeps only the branch of the target's format and mode (--format,
--varlen) and the branch of its head dimension (--head-dim), and sets kDefaultHeadDim to it.
It always runs that format, ignoring --q_dtype / --kv_dtype; a varlen target always runs
variable-length and a non-varlen target of a source with varlen branches rejects --varlen;
another --head_size_qk is rejected. A target therefore compiles the kernels of a single format
and head dimension, which <Select><N> must list in its `Formats`.

Generated translation units do not include the application header: they include
include/<header>.hpp, the header without its <Select><N> specializations, and
include/<header>_hdim<N>.hpp, the target's specialization on top of it. Every generated file is
rewritten only when its content changes, so editing one specialization only recompiles (and
relinks) the targets of that head dimension.

Unless --no-split-launches is given, the kernel-launching returns in the select() function of
<Select><N> are additionally compiled in their own translation units, runs/<label>.cpp.
The generator is intentionally conservative: it assigns stable labels to the
launches and fails if labels cannot be derived uniquely. A launch is labeled by a
nearby `// fmha-split-label: <label>` marker, its `total_rows <= N` guard, its
ShapeQK<N> name or, for `return visit(<Config>{});`, the config name (FMHACausal8
-> causal8). Launches of the same config name (e.g. in `#if` / `#else` blocks)
share one translation unit. Add a marker for launches none of these labels.

Splitting lets Ninja compile the heavy device-code branches in parallel instead
of sending every select() branch through one serial translation unit.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path


REQUIRED_MODULES: list[tuple[str, str]] = []

SELECT_DEF = re.compile(
    r"template\s*<\s*class\s+D\s*,\s*class\s+Visitor\s*>\s*static\s+decltype\s*\(\s*auto\s*\)\s*select\s*"
    r"\(\s*FmhaFwdArguments\s+const\s*&\s*args\s*,\s*Visitor\s*&&\s*visit\s*\)\s*\{"
)
SPECIALIZATION = r"template\s*<\s*>\s*struct\s+{name}\s*<\s*(\d+)\s*>\s*\{{"
# One branch of the head-dimension if/else chain in run_<mode>().
HEAD_DIM_BRANCH = re.compile(r"\bif\s*\(\s*head_dim\s*==\s*(\d+)\s*\)\s*\{")
RUN_FUNCTION = re.compile(r"^int\s+run_(prefill|decode)\s*\(", re.MULTILINE)
DEFAULT_HEAD_DIM = re.compile(r"^([ \t]*constexpr\s+int\s+kDefaultHeadDim\s*=\s*)(\d+)(\s*;)", re.MULTILINE)
NAMESPACE_OPEN = re.compile(r"\bnamespace\s+([\w:]+)\s*\{")
# The shared KV pre-pass selector launches through its visitor. Recognize its
# return so generated prepare() calls a split unit instead of retaining `visit`.
KERNEL_RETURN = re.compile(
    r"\bFMHA_RUN\w*\s*\(|\bvisit\s*\(|\bfmha_fwd_prefill_select_kv_dequant\s*<")
MAIN_DEF = re.compile(r"^int main\(", re.MULTILINE)
# One branch of the data-format if/else chain in main().
FORMAT_BRANCH = re.compile(r"\bif\s*\(\s*(\w+)\s*==\s*fmha::dtype::(\w+)::name\s*\)\s*\{")
VARLEN_SPLIT = re.compile(r"\bif\s*\(\s*options\.varlen\s*\)\s*\{")
RUN_CALL = re.compile(
    r"\brun_(prefill|decode)\s*<\s*fmha::dtype::(\w+)\s*,\s*fmha::(\w+)"
    r"\s*(?:,\s*(true|false)\s*)?>\s*\(\s*options\s*\)")
API_INCLUDE = re.compile(
    r'^[ \t]*#[ \t]*include[ \t]*"(flash_attention_v2/device/(?:prefill|decode)/\w+\.hpp)"', re.MULTILINE)
ROWS_GUARD = re.compile(r"\btotal_rows\s*<=\s*(\d+)")
SHAPE_QK = re.compile(r"\bShapeQK(\d+(?:KV\d+)?)\b")
SPLIT_LABEL = re.compile(r"fmha-split-label:\s*([A-Za-z0-9_]+)")
CONFIG_VISIT = re.compile(r"^\s*return\s+visit\s*\(\s*(?:FMHA)?(\w+)\s*\{\s*\}\s*\)\s*;$")
QUOTED_INCLUDE = re.compile(r'^(\s*#\s*include\s*)"([^"]+)"', re.MULTILINE)
FILE_DOC_COMMENT = re.compile(r"/\*!\s*\\file\b.*?\*/\n*", re.DOTALL)
# Target format suffix -> cutlass::mha::device::detail::dtype struct.
FORMAT_TYPES = {
    "bf16": "Bf16",
    "fp8_e5m2": "Fp8E5M2",
    "fp8_e4m3": "Fp8E4M3",
    "fp4_e2m1": "Fp4E2M1",
    "mxfp8_e5m2": "MxFp8E5M2",
    "mxfp8_e4m3": "MxFp8E4M3",
    "mxfp4_e2m1": "MxFp4E2M1",
    "qfp16_kvfp8_e4m3_mmafp16": "Qfp16KvFp8E4M3MmaFp16",
    "qfp16_kvmxfp8_e4m3_mmafp16": "Qfp16KvMxFp8E4M3MmaFp16",
    "qbf16_kvfp8_e4m3_mmabf16": "Qbf16KvFp8E4M3MmaBf16",
    "qbf16_kvfp8_e5m2_mmabf16": "Qbf16KvFp8E5M2MmaBf16",
    "qbf16_kvfp8_e4m3_mmafp8": "Qbf16KvFp8E4M3MmaFp8",
}
FORMAT_DISPATCH_LISTS = {
    "bf16": {"Bf16Dtypes", "BaseDtypes", "BaseDtypesNoE2M1", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "fp8_e5m2": {"BaseDtypes", "BaseDtypesNoE2M1", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "fp8_e4m3": {"BaseDtypes", "BaseDtypesNoE2M1", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "fp4_e2m1": {"BaseDtypes", "VarlenDtypes"},
    "mxfp8_e5m2": {"MxDtypes", "MxDtypesNoE2M1", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "mxfp8_e4m3": {"MxDtypes", "MxDtypesNoE2M1", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "mxfp4_e2m1": {"MxDtypes", "VarlenDtypes"},
    "qfp16_kvfp8_e4m3_mmafp16": {"MixedPrecisionDtypes", "Qfp16KvFp8MmaFp16Dtypes", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "qfp16_kvmxfp8_e4m3_mmafp16": {"MixedPrecisionDtypes", "Qfp16KvFp8MmaFp16Dtypes", "VarlenDtypes", "VarlenDtypesNoE2M1"},
    "qbf16_kvfp8_e4m3_mmabf16": {"MixedPrecisionDtypes", "Qbf16KvFp8MmaBf16Dtypes"},
    "qbf16_kvfp8_e5m2_mmabf16": {"DecodeVarlenD256Dtypes"},
    "qbf16_kvfp8_e4m3_mmafp8": {"MixedPrecisionDtypes", "Qbf16KvFp8MmaFp8Dtypes"},
}
for format_name, dispatch_lists in FORMAT_DISPATCH_LISTS.items():
    if "VarlenDtypes" in dispatch_lists or format_name == "qbf16_kvfp8_e4m3_mmabf16":
        dispatch_lists.add("DecodeVarlenD256Dtypes")
DISPATCH_LIST = re.compile(r"\busing\s+Formats\s*=\s*dtype::(\w+)\s*;")


@dataclass(frozen=True)
class Branch:
    """One `if (<variable> == fmha::dtype::<dtype>::name) { <body> }` of a format chain."""
    variable: str
    dtype: str
    # True / False in the `if (options.varlen)` / `else` block, None without the mode selection.
    varlen: bool | None
    # prefill or decode, from the run_<mode> call.
    mode: str
    select: str
    begin: int
    body_begin: int
    body_end: int
    end: int
    call_end: int


@dataclass(frozen=True)
class Launch:
    begin: int
    end: int
    label: str
    label_source: str
    call: str


@dataclass(frozen=True)
class Specialization:
    """`template <> struct <Select><head_dim> { ... };` of an application header."""
    head_dim: int
    begin: int
    body_begin: int
    body_end: int
    end: int


@dataclass(frozen=True)
class HeadDimSplit:
    """The split select() launches of the head-dimension specialization <Select><head_dim>."""
    head_dim: int
    # select() body text and the spans of its launches relative to it.
    body: str
    spans: list[tuple[int, int]]
    launches: list[Launch]


def check_deps() -> int:
    missing = [pip_name for module_name, pip_name in REQUIRED_MODULES if importlib.util.find_spec(module_name) is None]
    if not missing:
        return 0

    print("Missing Python dependencies for FMHA source generator:", file=sys.stderr)
    for name in missing:
        print(f"  - {name}", file=sys.stderr)
    print("", file=sys.stderr)
    print("Install with:", file=sys.stderr)
    print(f"  {sys.executable} -m pip install {' '.join(missing)}", file=sys.stderr)
    return 1


def mask_non_code(text: str) -> str:
    out = list(text)
    size = len(text)

    def blank(begin: int, end: int) -> None:
        for index in range(begin, end):
            if out[index] != "\n":
                out[index] = " "

    index = 0
    line_start = True
    while index < size:
        char = text[index]
        if line_start and char in " \t":
            index += 1
            continue
        if line_start and char == "#":
            end = index
            while end < size and not (text[end] == "\n" and text[end - 1] != "\\"):
                end += 1
            blank(index, end)
            index = end
            continue
        line_start = char == "\n"
        if text.startswith("//", index):
            end = text.find("\n", index)
            end = size if end < 0 else end
            blank(index, end)
            index = end
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            end = size if end < 0 else end + 2
            blank(index, end)
            index = end
        elif char in "\"'":
            end = index + 1
            while end < size and text[end] != char:
                end += 2 if text[end] == "\\" else 1
            blank(index + 1, min(end, size))
            index = end + 1
        else:
            index += 1
    return "".join(out)


def find_specializations(masked: str, name: str) -> list[Specialization]:
    """Returns every `template <> struct <name><N> { ... };` specialization."""
    specializations = []
    for match in re.finditer(SPECIALIZATION.format(name=re.escape(name)), masked):
        body_begin = match.end()
        body_end = matching_brace(masked, body_begin - 1)
        end = skip_space(masked, body_end + 1)
        if masked[end:end + 1] != ";":
            raise ValueError(f"expected `;` after the {name}<{match[1]}> specialization")
        specializations.append(Specialization(int(match[1]), match.start(), body_begin, body_end, end + 1))
    head_dims = [spec.head_dim for spec in specializations]
    duplicates = sorted({head_dim for head_dim in head_dims if head_dims.count(head_dim) > 1})
    if duplicates:
        raise ValueError(f"expected at most one {name}<N> specialization per head dimension, "
                         f"found duplicates for {', '.join(map(str, duplicates))}")
    return sorted(specializations, key=lambda spec: spec.head_dim)


def find_select_header(source_text: str, app_root: Path, select: str
                       ) -> tuple[str, Path, str, str, list[Specialization]]:
    """Finds the application header included by the source that specializes `select<N>`."""
    found = []
    for include in API_INCLUDE.findall(source_text):
        header = app_root / include
        if not header.is_file():
            raise ValueError(f"included application header not found: {header}")
        text = header.read_text()
        masked = mask_non_code(text)
        specializations = find_specializations(masked, select)
        if specializations:
            found.append((include, header, text, masked, specializations))
    if len(found) != 1:
        raise ValueError(
            f"expected exactly one included flash_attention_v2/device/{{prefill,decode}} header to specialize "
            f"{select}<N>, found {len(found)}")
    return found[0]


def skip_space(masked: str, index: int) -> int:
    while index < len(masked) and masked[index].isspace():
        index += 1
    return index


def starts_with_keyword(masked: str, index: int, keyword: str) -> bool:
    after = masked[index + len(keyword):index + len(keyword) + 1]
    return masked.startswith(keyword, index) and not (after.isalnum() or after == "_")


def parse_format_chain(masked: str, begin: int, end: int, varlen: bool | None) -> list[Branch]:
    """Parses the data-format if/else chain that must be the only statement of masked[begin:end]."""
    first = FORMAT_BRANCH.match(masked, skip_space(masked, begin))
    if first is None:
        raise ValueError("expected the data-format chain "
                         "`if (<format> == fmha::dtype::<Format>::name) { ... } else if ...`"
                         + ("" if varlen is None else f" as the only statement of the "
                            f"`{'if (options.varlen)' if varlen else 'else'}` block"))

    branches: list[Branch] = []
    match = first
    while True:
        body_end = matching_brace(masked, match.end() - 1)
        body = masked[match.end():body_end]
        name = f"dtype::{match[2]}{' varlen' if varlen else ''}"
        calls = list(RUN_CALL.finditer(body))
        if len(calls) != 1:
            raise ValueError(
                f"expected the {name} branch to call "
                f"run_<mode><fmha::dtype::{match[2]}, fmha::<Select>>(options) once, "
                f"found {len(calls)} calls")
        if calls[0][2] != match[2]:
            raise ValueError(f"the {name} branch runs data format dtype::{calls[0][2]}")
        if (calls[0][4] == "true") != bool(varlen):
            raise ValueError(f"the {name} branch must pass `true` as the run_<mode> VarLen argument "
                             "exactly when it is in the `if (options.varlen)` block")
        branches.append(Branch(match[1], match[2], varlen, calls[0][1], calls[0][3], match.start(), match.end(),
                               body_end, body_end + 1, match.end() + calls[0].end()))

        index = skip_space(masked, body_end + 1)
        if not starts_with_keyword(masked, index, "else"):
            break
        match = FORMAT_BRANCH.match(masked, skip_space(masked, index + 4))
        if match is None:
            raise ValueError("every `else` of the data-format chain must be "
                             "`else if (<format> == fmha::dtype::<Format>::name)`")
    if end >= 0 and skip_space(masked, branches[-1].end) != end:
        raise ValueError(f"unexpected code after the data-format chain of the "
                         f"`{'if (options.varlen)' if varlen else 'else'}` block")
    return branches


def find_format_chain(masked: str) -> tuple[list[Branch], int, int]:
    """Parses the data-format selection of main().

    Returns its branches and the span of the selection: either one data-format chain or
    `if (options.varlen) { <chain> } else { <chain> }`.
    """
    main_def = list(MAIN_DEF.finditer(masked))
    if len(main_def) != 1:
        raise ValueError(f"expected exactly one main() definition, found {len(main_def)}")
    main_begin = masked.index("{", main_def[0].end())
    main_end = matching_brace(masked, main_begin)

    # `if (options.varlen) { ... } else { ... }`; an `if (options.varlen)` without `else` is a plain guard.
    splits = []
    for match in VARLEN_SPLIT.finditer(masked, main_begin, main_end):
        varlen_end = matching_brace(masked, match.end() - 1)
        index = skip_space(masked, varlen_end + 1)
        if starts_with_keyword(masked, index, "else"):
            else_open = skip_space(masked, index + 4)
            if masked[else_open:else_open + 1] != "{":
                raise ValueError("the `else` of `if (options.varlen)` must be a `{ ... }` block")
            splits.append((match, varlen_end, else_open, matching_brace(masked, else_open)))
    if len(splits) > 1:
        raise ValueError(f"expected at most one `if (options.varlen) {{ ... }} else {{ ... }}`, found {len(splits)}")

    if splits:
        match, varlen_end, else_open, else_end = splits[0]
        branches = (parse_format_chain(masked, match.end(), varlen_end, True)
                    + parse_format_chain(masked, else_open + 1, else_end, False))
        begin, end = match.start(), else_end + 1
    else:
        first = FORMAT_BRANCH.search(masked, main_begin, main_end)
        if first is None:
            raise ValueError("expected main() to select the data format with "
                             "`if (<format> == fmha::dtype::<Format>::name) { ... } else if ...`")
        if masked[:first.start()].split()[-1:] == ["else"]:
            raise ValueError("the data-format chain must start with a plain `if`")
        branches = parse_format_chain(masked, first.start(), -1, None)
        begin, end = branches[0].begin, branches[-1].end

    variables = {branch.variable for branch in branches}
    if len(variables) != 1:
        raise ValueError(f"the data-format chain compares different variables: {', '.join(sorted(variables))}")
    keys = [(branch.dtype, bool(branch.varlen)) for branch in branches]
    duplicates = sorted({f"{dtype}{' varlen' if varlen else ''}" for dtype, varlen in keys if keys.count((dtype, varlen)) > 1})
    if duplicates:
        raise ValueError(f"duplicate data-format branches: {', '.join(duplicates)}")
    unknown = sorted({branch.dtype for branch in branches} - set(FORMAT_TYPES.values()))
    if unknown:
        raise ValueError(f"data-format branches without a target format: {', '.join(unknown)}")
    return branches, begin, end


def find_head_dim_chain(masked: str, mode: str, head_dim: int) -> tuple[int, int, int, int]:
    """Parses the head-dimension chain of run_<mode>().

    Returns the span of the chain and the body span of the branch of `head_dim`.
    """
    functions = [match for match in RUN_FUNCTION.finditer(masked) if match[1] == mode]
    if len(functions) != 1:
        raise ValueError(f"expected exactly one `int run_{mode}(...)` definition, found {len(functions)}")
    open_brace = masked.index("{", functions[0].end())
    function_end = matching_brace(masked, open_brace)
    first = HEAD_DIM_BRANCH.search(masked, open_brace, function_end)
    if first is None:
        raise ValueError(f"expected run_{mode}() to select the head dimension with "
                         "`if (head_dim == <N>) { ... } else if ...`")
    runner_call = re.compile(rf"\brun_{mode}_hdim\s*<[^;{{}}]*,\s*(\d+)\s*>\s*\(")
    kept = None
    match = first
    while True:
        body_end = matching_brace(masked, match.end() - 1)
        calls = runner_call.findall(masked, match.end(), body_end)
        if calls != [match[1]]:
            raise ValueError(f"expected the head_dim == {match[1]} branch of run_{mode}() to call "
                             f"run_{mode}_hdim<..., {match[1]}>(...) once")
        if int(match[1]) == head_dim:
            kept = (match.end(), body_end)
        index = skip_space(masked, body_end + 1)
        if not starts_with_keyword(masked, index, "else"):
            break
        match = HEAD_DIM_BRANCH.match(masked, skip_space(masked, index + 4))
        if match is None:
            raise ValueError(f"every `else` of the head-dimension chain of run_{mode}() must be "
                             "`else if (head_dim == <N>)`")
    if kept is None:
        raise ValueError(f"run_{mode}() has no head_dim == {head_dim} branch")
    return first.start(), body_end + 1, kept[0], kept[1]


def namespace_path(masked: str, position: int) -> str:
    """The namespace enclosing `position`, e.g. MHA_NAMESPACE::device::detail."""
    names = [match[1] for match in NAMESPACE_OPEN.finditer(masked, 0, position)
             if matching_brace(masked, match.end() - 1) > position]
    if not names:
        raise ValueError("configuration selections must be specialized inside a namespace")
    return "::".join(names)


def header_skeleton(header_text: str, specializations: list[Specialization]) -> str:
    """The application header without its configuration selection specializations."""
    spans = [(spec.begin, spec.end) for spec in specializations]
    return replace_spans(header_text, spans, [""] * len(spans))


def header_view(skeleton: Path, header_text: str, header_masked: str, spec: Specialization) -> str:
    """One configuration selection specialization on top of the header skeleton."""
    namespace = namespace_path(header_masked, spec.begin)
    return (
        "#pragma once\n\n"
        + f'#include "{skeleton.as_posix()}"\n\n'
        + f"namespace {namespace} {{\n\n"
        + header_text[spec.begin:spec.end]
        + f"\n\n}} // namespace {namespace}\n"
    )


def matching_brace(masked: str, open_index: int) -> int:
    depth = 0
    for index in range(open_index, len(masked)):
        if masked[index] == "{":
            depth += 1
        elif masked[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("unbalanced braces in select()")


def statement_end(masked: str, begin: int) -> int:
    depth = 0
    for index in range(begin, len(masked)):
        char = masked[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ";" and depth == 0:
            return index + 1
    raise ValueError("unterminated return statement in select()")


def find_select_launches(masked: str, begin: int, end: int) -> tuple[int, int, list[tuple[int, int]]]:
    matches = list(SELECT_DEF.finditer(masked, begin, end))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one select() definition in the specialization, found {len(matches)}")

    match = matches[0]
    body_begin = match.end()
    body_end = matching_brace(masked, body_begin - 1)
    launches: list[tuple[int, int]] = []
    for ret in re.finditer(r"\breturn\b", masked[body_begin:body_end]):
        begin = body_begin + ret.start()
        end = statement_end(masked, begin)
        if KERNEL_RETURN.search(masked[begin:end]):
            launches.append((begin, end))
    if len(launches) < 2:
        raise ValueError(f"expected at least two kernel-launching returns, found {len(launches)}")
    return body_begin, body_end, launches


def is_trailing_else(masked: str, boundary: int, begin: int) -> bool:
    guard = masked[boundary + 1:begin]
    if guard.split() == ["else"]:
        return True
    if boundary >= 0 and masked[boundary] == "{":
        control_boundary = max(masked.rfind(char, 0, boundary) for char in ";{}")
        control = masked[control_boundary + 1:boundary]
        return control.split() == ["else"]
    return False


def label_launch(
    text: str,
    masked: str,
    begin: int,
    end: int,
    used: dict[str, str],
    previous: tuple[str, str] | None,
) -> tuple[str, str]:
    boundary = max(masked.rfind(char, 0, begin) for char in ";{}")
    prefix = text[boundary + 1:begin]
    marker = SPLIT_LABEL.search(prefix)
    if marker:
        label = marker[1]
        label_source = "marker"
    else:
        guard = masked[boundary + 1:begin]
        rows = ROWS_GUARD.search(guard)
        if rows:
            label = f"rows{rows[1]}"
            label_source = "guard"
        else:
            shape = SHAPE_QK.search(masked[begin:end])
            if shape:
                label = f"rows{shape[1].lower()}"
                label_source = "shape"
            elif previous is not None and previous[1] == "guard" and is_trailing_else(masked, boundary, begin):
                label = f"rows_gt{previous[0][len('rows'):]}"
                label_source = "trailing_else"
            elif config := CONFIG_VISIT.match(masked[begin:end]):
                label = config[1].lower()
                label_source = "config"
            else:
                raise ValueError(
                    "could not derive a stable label for a kernel-launching return. "
                    "Add a nearby marker comment like `// fmha-split-label: rowsXX`."
                )

    # Launches of one config name run the same kernel, so they may share a translation unit.
    if label in used and not (label_source == "config" and used[label] == "config"):
        raise ValueError(f"duplicate launch label: {label}")
    used[label] = label_source
    return label, label_source


def label_launches(text: str, masked: str, spans: list[tuple[int, int]]) -> list[tuple[str, str]]:
    used: dict[str, str] = {}
    labels: list[tuple[str, str]] = []
    for begin, end in spans:
        labels.append(label_launch(text, masked, begin, end, used, labels[-1] if labels else None))
    return labels


def replace_spans(text: str, spans: list[tuple[int, int]], replacements: list[str]) -> str:
    pieces: list[str] = []
    position = 0
    for (begin, end), replacement in zip(spans, replacements):
        pieces.append(text[position:begin])
        pieces.append(replacement)
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


def rebase_includes(text: str, source_dir: Path, source_root: Path) -> str:
    def rebase(match: re.Match[str]) -> str:
        include_path = (source_dir / match.group(2)).resolve()
        if not include_path.exists():
            return match.group(0)
        try:
            include_path.relative_to(source_root)
        except ValueError:
            return match.group(0)
        return f'{match.group(1)}"{include_path.as_posix()}"'

    return QUOTED_INCLUDE.sub(rebase, text)


def strip_generated_file_doc_comment(text: str) -> str:
    matches = list(FILE_DOC_COMMENT.finditer(text))
    if len(matches) > 1:
        raise ValueError(f"expected at most one generated file documentation block, found {len(matches)}")
    if not matches:
        return text
    match = matches[0]
    return text[:match.start()] + text[match.end():]


def dispatch_list_allows(specialization_masked: str, format_name: str) -> bool:
    """Whether the `using Formats = dtype::<List>;` of a specialization contains the format."""
    dispatch_matches = DISPATCH_LIST.findall(specialization_masked)
    if len(dispatch_matches) != 1:
        raise ValueError(f"expected exactly one dtype dispatch list in the specialization, found {len(dispatch_matches)}")
    return dispatch_matches[0] in FORMAT_DISPATCH_LISTS[format_name]


def operation_signature(name: str, tag: str | None = None) -> str:
    tag_param = f"{tag}, " if tag else ""
    return (f"cutlass::Status {name}({tag_param}FmhaFwdArguments const& args, "
            "std::unique_ptr<FmhaFwdOperation>& operation)")


def head_dim_tag(head_dim: int) -> str:
    return f"std::integral_constant<int, {head_dim}>"


def entry_source(source_text: str, chain_begin: int, chain_end: int, branch: Branch, entry: str) -> str:
    """Replaces the data-format chain with the branch of the target's format.

    The head-dimension chain and kDefaultHeadDim, which come before main(), are replaced by the
    caller.

    main() keeps the real selection for the cheap visitors (KV tile size, scaleQ layout) and
    builds the launch through <entry>_prepare_op(), defined in prepare.cpp (which dispatches to
    the split units when split_launches is enabled, or calls fmha_fwd_prepare directly otherwise).
    """
    branch_body = source_text[branch.body_begin:branch.body_end]
    branch_line = source_text[source_text.rfind("\n", 0, branch.begin) + 1:branch.begin]
    branch_indent = branch_line[:len(branch_line) - len(branch_line.lstrip())]
    call_end = branch.call_end - branch.body_begin
    branch_body = (
        branch_body[:call_end - 1]
        + f",\n{branch_indent}      [](auto, auto const& args, auto& operation) {{\n"
        + f"{branch_indent}        return fmha::{entry}_prepare_op(args, operation);\n"
        + f"{branch_indent}      }})"
        + branch_body[call_end:]
    )
    prepare_decl = (
        "namespace MHA_NAMESPACE::device::detail {\n\n"
        f"{operation_signature(f'{entry}_prepare_op')};\n\n"
        "} // namespace MHA_NAMESPACE::device::detail\n\n"
    )

    line_begin = source_text.rfind("\n", 0, chain_begin) + 1
    indent = source_text[line_begin:chain_begin]
    # Branches nested in `if (options.varlen) { ... } else { ... }` are indented deeper than the chain.
    if len(branch_indent) > len(indent) and branch_indent.startswith(indent):
        extra = branch_indent[len(indent):]
        branch_body = "\n".join(line[len(extra):] if line.startswith(extra) else line
                                for line in branch_body.split("\n"))
    if branch.varlen is True:
        varlen_guard = f"options.varlen = true;\n{indent}"
    elif branch.varlen is False:
        varlen_guard = (
            "if (options.varlen) {\n"
            f'{indent}  std::cerr << "Error: Variable-length FMHA requested. Use the varlen binary." << std::endl;\n'
            f"{indent}  return -1;\n"
            f"{indent}}}\n"
            f"{indent}"
        )
    else:
        varlen_guard = ""
    # A target runs its own data format; like the per-format binaries it replaces, it does not
    # check --q_dtype / --kv_dtype (the 06_xe_fmha_fwd dispatcher selects the target from them).
    chain = varlen_guard + f"{{{branch_body}}}"
    text = source_text[:chain_begin] + chain + source_text[chain_end:]
    main_begin = MAIN_DEF.search(text).start()
    return text[:main_begin] + prepare_decl + text[main_begin:]


def prepare_source(
    header_view_path: Path,
    branch: Branch,
    head_dim: int,
    entry: str,
    splits: list[HeadDimSplit],
) -> str:
    """Defines <entry>_prepare_op() in its own TU so other targets (e.g. PD-mixed) can share it."""
    if splits:
        calls = dict.fromkeys(launch.call for split in splits for launch in split.launches)
        return (
            f'#include "{header_view_path.as_posix()}"\n'
            "#include <type_traits>\n\n"
            "namespace MHA_NAMESPACE::device::detail {\n\n"
            + "".join(f"{operation_signature(call)};\n" for call in calls)
            + "\n"
            + "".join(
                "template <class D>\n"
                + operation_signature(f"{entry}_prepare", head_dim_tag(split.head_dim)) + " {"
                + replace_spans(split.body, split.spans,
                                [f"return {launch.call}(args, operation);" for launch in split.launches])
                + "}\n\n"
                for split in splits)
            + operation_signature(f"{entry}_prepare_op") + " {\n"
            + f"  return {entry}_prepare<dtype::{branch.dtype}>("
              f"std::integral_constant<int, {head_dim}>{{}}, args, operation);\n"
            + "}\n\n"
            + "} // namespace MHA_NAMESPACE::device::detail\n"
        )
    varlen_lit = "true" if branch.varlen else "false"
    fast_exp_lit = "true" if branch.mode == "prefill" else "false"
    return (
        f'#include "{header_view_path.as_posix()}"\n\n'
        "namespace MHA_NAMESPACE::device::detail {\n\n"
        + operation_signature(f"{entry}_prepare_op") + " {\n"
        + f"  return fmha_fwd_prepare<{varlen_lit}, false, {fast_exp_lit}>(args, [&](auto&& visit) {{\n"
        + f"    return {branch.select}<{head_dim}>::template select<dtype::{branch.dtype}>(args, visit);\n"
        + "  }, operation);\n"
        + "}\n\n"
        + "} // namespace MHA_NAMESPACE::device::detail\n"
    )


def run_source(header_view_path: Path, format_name: str, varlen: bool, fast_exp: bool, split: HeadDimSplit, label: str) -> str:
    """Compiles the launches of <Select><split.head_dim> labeled `label`; the other launches fail."""
    body, spans, launches = split.body, split.spans, split.launches
    call = next(launch.call for launch in launches if launch.label == label)
    replacements = [
        body[begin:end] if other.label == label
        else f"return cutlass::Status::kErrorInternal;  // launched by {other.call}"
        for (begin, end), other in zip(spans, launches)
    ]
    return (
        f'#include "{header_view_path.as_posix()}"\n\n'
        "namespace MHA_NAMESPACE::device::detail {\n\n"
        "template <class D, class Visitor>\n"
        f"decltype(auto) {call}_select(FmhaFwdArguments const& args, Visitor&& visit) {{"
        + replace_spans(body, spans, replacements)
        + "}\n\n"
        + operation_signature(call) + " {\n"
        + f"  return fmha_fwd_prepare<{'true' if varlen else 'false'}, false, "
          f"{'true' if fast_exp else 'false'}>(args, [&](auto&& visit) {{\n"
        + f"    return {call}_select<dtype::{FORMAT_TYPES[format_name]}>(args, visit);\n"
        + "  }, operation);\n"
        + "}\n\n"
        + "} // namespace MHA_NAMESPACE::device::detail\n"
    )


def cmake_quote(path: Path) -> str:
    return path.as_posix().replace('\\', '\\\\').replace('"', '\\"')


def write_split_sources_cmake(
    path: Path, entry_source_path: Path, prepare_sources: list[Path], header: Path
) -> None:
    lines = [
        f'set(FMHA_GENERATED_ENTRY "{cmake_quote(entry_source_path)}")',
        "set(FMHA_GENERATED_PREPARE_SOURCES",
    ]
    lines += [f'  "{cmake_quote(source)}"' for source in prepare_sources]
    lines += [
        ")",
        "set(FMHA_GENERATED_SOURCES",
        "  ${FMHA_GENERATED_ENTRY}",
        "  ${FMHA_GENERATED_PREPARE_SOURCES}",
        ")",
    ]
    # The generated files copy the header (skeleton, view of the target's specialization, split
    # units) and the format must stay in its dispatch list, so regenerate them when it changes.
    lines += [f'set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "{cmake_quote(header)}")', ""]
    write_if_changed(path, "\n".join(lines))


def write_if_changed(path: Path, text: str) -> None:
    if path.exists() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def line_range(text: str, begin: int, end: int) -> tuple[int, int]:
    start_line = text.count("\n", 0, begin) + 1
    end_line = text.count("\n", 0, max(begin, end - 1)) + 1
    return start_line, end_line


def write_manifest(
    path: Path,
    source: Path,
    source_text: str,
    branch: Branch,
    header: Path,
    header_text: str,
    source_root: Path,
    build_dir: Path,
    format_name: str,
    target: str,
    head_dim: int,
    splits: list[HeadDimSplit],
    sources: list[Path],
    run_sources: dict[tuple[int, str], Path],
) -> None:
    deps = ", ".join(pip_name for _, pip_name in REQUIRED_MODULES) or "none"
    source_file = relative_path(source, source_root)
    header_file = relative_path(header, source_root)
    branch_start, branch_end = line_range(source_text, branch.begin, branch.end)
    lines = [
        "FMHA split manifest",
        f"target: {target}",
        f"source: {source_file}",
        f"python: {sys.executable}",
        f"python_version: {sys.version.split()[0]}",
        f"required_python_libs: {deps}",
        f"format: {format_name}",
        f"varlen: {'on' if branch.varlen else 'off'}",
        f"format_branch: dtype::{branch.dtype}{' varlen' if branch.varlen else ''} ({source_file}:{branch_start}-{branch_end})",
        f"select: {branch.select} ({header_file})",
        f"head_dim: {head_dim}",
        f"split_launches: {'on' if splits else 'off'}",
        "validation: passed",
        "split_units:",
    ]
    launches_of = {split.head_dim: split.launches for split in splits}
    for (head_dim, label), part_path in run_sources.items():
        unit = [launch for launch in launches_of[head_dim] if launch.label == label]
        source_lines = ", ".join(
            "{}-{}".format(*line_range(header_text, launch.begin, launch.end)) for launch in unit)
        lines += [
            f"  - head_dim: {head_dim}",
            f"    label: {label}",
            f"    label_source: {unit[0].label_source}",
            f"    source_file: {header_file}",
            f"    source_lines: {source_lines}",
            f"    generated_file: {relative_path(part_path, build_dir)}",
            f"    entry_call: {unit[0].call}",
        ]
    lines += [
        "labels:",
    ]
    for split in splits:
        lines += [f"  - hdim{split.head_dim} {label}: {launch.call}" for label, launch in
                  {launch.label: launch for launch in split.launches}.items()]
    lines.append("generated_sources:")
    lines += [f"  - {relative_path(source_path, build_dir)}" for source_path in sources]
    lines.append("")
    write_if_changed(path, "\n".join(lines))


def path_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def read_manifest_generated_sources(manifest: Path, build_dir: Path, output_dir: Path) -> set[Path]:
    if not manifest.exists():
        return set()

    generated_sources: set[Path] = set()
    in_generated_sources = False
    for line in manifest.read_text().splitlines():
        if line == "generated_sources:":
            in_generated_sources = True
            continue
        if not in_generated_sources:
            continue
        if not line:
            break
        if not line.startswith("  - "):
            raise ValueError(f"could not parse generated source from manifest line: {line}")
        source_path = Path(line[4:])
        path = source_path if source_path.is_absolute() else build_dir / source_path
        if not path_relative_to(path, output_dir):
            raise ValueError(f"manifest generated source is outside output directory: {path}")
        generated_sources.add(path.resolve())
    return generated_sources


def remove_stale_files(output_dir: Path, previous_files: set[Path], expected_files: set[Path]) -> None:
    stale_files = previous_files - {path.resolve() for path in expected_files}
    for path in stale_files:
        if path.exists():
            path.unlink()
    for path in sorted(output_dir.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def split_source(args: argparse.Namespace) -> int:
    if check_deps() != 0:
        return 1

    source = args.source.resolve()
    output_dir = args.output_dir.resolve()
    source_root = args.source_root.resolve()
    build_dir = args.build_dir.resolve()
    app_root = args.app_root.resolve()
    format_name = args.format

    source_text = source.read_text()
    source_masked = mask_non_code(source_text)
    branches, chain_begin, chain_end = find_format_chain(source_masked)
    selected = [branch for branch in branches
                if branch.dtype == FORMAT_TYPES[format_name] and bool(branch.varlen) == args.varlen]
    if len(selected) != 1:
        raise ValueError(f"expected one data-format branch for dtype::{FORMAT_TYPES[format_name]}"
                         f"{' varlen' if args.varlen else ''} in {source.name}, found {len(selected)}")
    branch = selected[0]

    header_include, header, header_text, header_masked, specializations = find_select_header(
        source_text, app_root, branch.select)
    specs = [spec for spec in specializations if spec.head_dim == args.head_dim]
    if not specs:
        raise ValueError(f"no {branch.select}<{args.head_dim}> specialization in {header.name}")
    spec = specs[0]
    # run_<mode>_hdim does not instantiate head dimensions whose selection does not list the format
    # (e.g. e2m1 formats at hdim96), so no target is built for them.
    if not dispatch_list_allows(header_masked[spec.body_begin:spec.body_end], format_name):
        raise ValueError(f"{branch.select}<{args.head_dim}> in {header.name} does not list format {format_name}")

    chain_hd_begin, chain_hd_end, kept_begin, kept_end = find_head_dim_chain(
        source_masked, branch.mode, args.head_dim)
    defaults = list(DEFAULT_HEAD_DIM.finditer(source_masked))
    if len(defaults) != 1:
        raise ValueError(f"expected exactly one `constexpr int kDefaultHeadDim = <N>;` in {source.name}, "
                         f"found {len(defaults)}")
    main_begin = MAIN_DEF.search(source_masked).start()
    if not (chain_hd_end <= main_begin and defaults[0].end() <= main_begin):
        raise ValueError(f"expected run_{branch.mode}() and kDefaultHeadDim before main() in {source.name}")

    splits: list[HeadDimSplit] = []
    entry = re.sub(r"\W", "_", f"fmha_{branch.mode}_{args.target}")
    if args.split_launches:
        try:
            body_begin, body_end, header_spans = find_select_launches(header_masked, spec.body_begin, spec.body_end)
            labels = label_launches(header_text, header_masked, header_spans)
        except ValueError as error:
            raise ValueError(f"{branch.select}<{args.head_dim}>: {error}") from error
        launches = [Launch(begin, end, label, label_source, f"{entry}_run_{label}")
                    for (begin, end), (label, label_source) in zip(header_spans, labels)]
        splits.append(HeadDimSplit(
            args.head_dim, header_text[body_begin:body_end],
            [(begin - body_begin, end - body_begin) for begin, end in header_spans], launches))

    output_dir.mkdir(parents=True, exist_ok=True)

    prelude = f"// Generated by decode_build_helper.py from {source.name} and {header.name}. Do not edit.\n"
    skeleton_path = output_dir / "include" / header.name
    view_path = output_dir / "include" / f"{header.stem}_hdim{args.head_dim}.hpp"
    generated_texts = {
        skeleton_path: prelude + header_skeleton(header_text, specializations),
        view_path: prelude + header_view(skeleton_path, header_text, header_masked, spec),
    }

    entry_text = entry_source(source_text, chain_begin, chain_end, branch, entry)
    # The head-dimension chain and kDefaultHeadDim come before main(), so entry_source() did not
    # move them; replace them back to front.
    kept_body = source_text[kept_begin:kept_end]
    head_dim_edits = sorted([
        (chain_hd_begin, chain_hd_end, f"if (head_dim == {args.head_dim}) {{{kept_body}}}"),
        (defaults[0].start(), defaults[0].end(), f"{defaults[0][1]}{args.head_dim}{defaults[0][3]}"),
    ])
    entry_text = replace_spans(entry_text, [(begin, end) for begin, end, _ in head_dim_edits],
                               [text for _, _, text in head_dim_edits])
    # The target includes the view of its specialization instead of the application headers.
    entry_text = API_INCLUDE.sub(
        lambda match: f'#include "{view_path.as_posix()}"' if match[1] == header_include else "", entry_text)
    entry_text = re.sub(r"\n{3,}", "\n\n", entry_text)
    entry_path = output_dir / "entry.cpp"
    prepare_path = output_dir / "prepare.cpp"
    generated_texts[entry_path] = prelude + rebase_includes(
        strip_generated_file_doc_comment(entry_text), source.parent, source_root)
    generated_texts[prepare_path] = prelude + prepare_source(
        view_path, branch, args.head_dim, entry, splits)
    prepare_sources = [prepare_path]
    run_sources: dict[tuple[int, str], Path] = {}

    for split in splits:
        for label in dict.fromkeys(launch.label for launch in split.launches):
            part_path = output_dir / "runs" / f"{label}.cpp"
            generated_texts[part_path] = prelude + run_source(
                view_path, format_name, bool(branch.varlen), branch.mode == "prefill", split, label)
            prepare_sources.append(part_path)
            run_sources[(split.head_dim, label)] = part_path

    manifest = output_dir / "split_manifest.txt"
    previous_files = read_manifest_generated_sources(manifest, build_dir, output_dir)
    expected_files = set(generated_texts) | {output_dir / "split_sources.cmake", manifest}
    for path, generated_text in generated_texts.items():
        write_if_changed(path, generated_text)
    write_split_sources_cmake(output_dir / "split_sources.cmake", entry_path, prepare_sources, header)
    write_manifest(manifest, source, source_text, branch, header, header_text, source_root, build_dir, format_name,
                   args.target, args.head_dim, splits, list(generated_texts), run_sources)
    remove_stale_files(output_dir, previous_files, expected_files)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-deps", action="store_true", help="check required Python dependencies and exit")
    parser.add_argument("--source", type=Path, help="prefill or decode source file to generate the target from")
    parser.add_argument("--output-dir", type=Path, help="directory for generated files")
    parser.add_argument("--target", help="CMake target name")
    parser.add_argument("--source-root", type=Path, help="example source root used to validate include rebasing")
    parser.add_argument("--build-dir", type=Path, help="build directory used for manifest paths")
    parser.add_argument("--app-root", type=Path, help="applications directory containing the prefill/decode headers")
    parser.add_argument("--format", choices=sorted(FORMAT_TYPES), help="data format of the target; its if/else branch is kept")
    parser.add_argument("--varlen", action="store_true", help="the target runs the variable-length branch of its format")
    parser.add_argument("--head-dim", type=int, help="head dimension of the target; its run_<mode>() branch is kept")
    parser.add_argument("--no-split-launches", dest="split_launches", action="store_false",
                        help="keep the select() kernel launches in entry.cpp instead of one translation unit each")
    args = parser.parse_args()
    if args.check_deps:
        return args
    missing = [name for name in ("source", "output_dir", "target", "source_root", "build_dir", "app_root", "format",
                                 "head_dim") if getattr(args, name) is None]
    if missing:
        parser.error("missing required arguments: " + ", ".join(f"--{name.replace('_', '-')}" for name in missing))
    return args


def main() -> int:
    args = parse_args()
    if args.check_deps:
        return check_deps()
    try:
        return split_source(args)
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
