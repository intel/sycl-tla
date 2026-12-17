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

"""Measurements for train.py: every compiled tile of a type's list timed per shape on hardware.

  python3 collect.py configs --shapes <a 00_gemm config file> [...] --out sweep.in
  python3 collect.py configs --random 500 --seed 1 --out random.in
      00_gemm config lines: one unpinned line first (the run reports the device facts from it),
      then one line per (shape, compiled tile) with --tile=, --iterations=5 --verify=false.
  CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1 <00_gemm benchmark> --config_file=sweep.in > sweep.log 2>&1
  python3 collect.py parse --log sweep.log --config sweep.in --out sweep.csv [--run-group NAME]
      log rows + their config lines (in order) -> the measured CSV
      (dtype,M,N,K,tile,us,<device facts>,run_group). A log with an ERROR OCCURRED line is dropped
      whole: after a device fault every later row errors and the process still exits 0.

Run every sweep that will be ranked together on one device and one build; a different device,
build or date is a different --run-group (rows of two run groups are never ranked together).
"""

import argparse
import math
import os
import random
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

# The 00_gemm line prefix of each trained type.
PREFIX = {
    "bfloat16": "gemm --A=bf16:row --B=bf16:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "float16": "gemm --A=fp16:row --B=fp16:row --C=fp32:row --D=fp16:row --ACC=fp32",
    "float32": "gemm --A=fp32:row --B=fp32:row --C=fp32:row --D=fp32:row --ACC=fp32",
    "tfloat32": "gemm --A=tf32:row --B=tf32:row --C=fp32:row --D=tf32:row --ACC=fp32",
    "float8": "gemm --A=e4m3:row --B=e4m3:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "float8e5m2": "gemm --A=e5m2:row --B=e5m2:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat8": "gemm_mx --A=e4m3:row --B=e4m3:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat8e5m2": "gemm_mx --A=e5m2:row --B=e5m2:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat4": "gemm_mx --A=e2m1:row --B=e2m1:column --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat8ssa": "gemm_mx_scalar_a --A=e4m3:row --B=e4m3:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat8e5m2ssa": "gemm_mx_scalar_a --A=e5m2:row --B=e5m2:row --C=fp32:row --D=bf16:row --ACC=fp32",
    "mxfloat4ssa": "gemm_mx_scalar_a --A=e2m1:row --B=e2m1:column --C=fp32:row --D=bf16:row --ACC=fp32",
}
PREFIX_TO_DTYPE = {v: k for k, v in PREFIX.items()}
TAIL = "--bm_name=DenseGEMM --iterations=5 --verify=false"
INT_MAX = 2**31 - 1
SG_SIZE = 16

# Random legal shapes: M drawn log-uniform per band, N a multiple of 16, K of 256; the
# scalar-scale-A types take M 1..3 and N, K multiples of 256 from 1024. FLOP cap per row keeps
# a sweep short.
M_BANDS = [(1, 16), (17, 256), (257, 4096), (4097, 65536)]
FLOP_CAP = {"float32": 1.5e12, "tfloat32": 1.5e12}
FLOP_CAP_DEFAULT = 6e12


def parse_line(line):
    """A config line -> dict(dtype, M, N, K, tile ('' if unpinned)), None for other lines/types."""
    line = line.strip()
    if not line or line.startswith("#") or " --m=" not in line:
        return None
    dtype = PREFIX_TO_DTYPE.get(line.split(" --m=")[0])
    if dtype is None:
        return None
    get = lambda c: int(re.search(rf"--{c}=(\d+)", line).group(1))
    t = re.search(r"--tile=(\S+)", line)
    return {
        "dtype": dtype,
        "M": get("m"),
        "N": get("n"),
        "K": get("k"),
        "tile": t.group(1) if t else "",
    }


def config_line(dtype, m, n, k, tile=None):
    s = f"{PREFIX[dtype]} --m={m} --n={n} --k={k}"
    if tile:
        s += f" --tile={tile}"
    if dtype.startswith("mx"):
        s += " --group_size=32"
    return f"{s} {TAIL}"


def launchable(m, n, tile):
    """Grids over INT_MAX work-items abort the process (the kernels index with int)."""
    wm, wn, _, sm, sn = map(int, tile.split("x"))
    return (
        math.ceil(m / wm) * math.ceil(n / wn) * (wm // sm) * (wn // sn) * SG_SIZE
        <= INT_MAX
    )


def random_shapes(count, seed):
    rng = random.Random(seed)
    logu = lambda lo, hi: math.exp(rng.uniform(math.log(lo), math.log(hi)))
    out, seen = [], set()
    while len(out) < count:
        dt = C.DTYPES[len(out) % len(C.DTYPES)]
        if dt.endswith("ssa"):
            m = rng.randint(1, 3)
            n = 256 * max(4, round(logu(1024, 65536) / 256))
            k = 256 * max(4, round(logu(1024, 32768) / 256))
        else:
            lo, hi = M_BANDS[(len(out) // len(C.DTYPES)) % len(M_BANDS)]
            m = (
                rng.randint(lo, hi)
                if hi <= 16
                else min(max(round(logu(lo, hi)), lo), hi)
            )
            n = (
                16 * rng.randint(1, 8)
                if rng.random() < 0.15
                else 16 * max(1, round(logu(128, 65536) / 16))
            )
            k = 256 * max(1, round(logu(256, 32768) / 256))
        if (dt, m, n, k) in seen or 2.0 * m * n * k > FLOP_CAP.get(
            dt, FLOP_CAP_DEFAULT
        ):
            continue
        seen.add((dt, m, n, k))
        out.append({"dtype": dt, "M": m, "N": n, "K": k})
    return out


def cmd_configs(a):
    if a.random:
        shapes = random_shapes(a.random, a.seed)
    else:
        shapes = []
        for p in a.shapes:
            with open(p) as f:
                shapes += [r for r in map(parse_line, f) if r]
    shapes = list({(s["dtype"], s["M"], s["N"], s["K"]): s for s in shapes}.values())
    if not shapes:
        sys.exit("no shape of a trained type in the input")
    tools = C.Tools(solver_tool=a.solver_tool)
    lists = C.tile_lists(tools)
    lines, skipped = (
        [
            config_line(
                shapes[0]["dtype"], shapes[0]["M"], shapes[0]["N"], shapes[0]["K"]
            )
        ],
        0,
    )
    for s in shapes:
        for t in lists[s["dtype"]]:
            if launchable(s["M"], s["N"], t):
                lines.append(config_line(s["dtype"], s["M"], s["N"], s["K"], t))
            else:
                skipped += 1
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(
        f"wrote {a.out}: {len(shapes)} shapes, {len(lines) - 1} pinned lines ({skipped} unlaunchable left out)"
    )
    tools.close()


SI = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9, "m": 1e-3, "u": 1e-6, "n": 1e-9}
NUM = re.compile(r"^([0-9.]+(?:[eE][+-]?[0-9]+)?)([kMGmun]?)$")
CONFIG_TILE = re.compile(r"_WG(\d+)x(\d+)x(\d+)_SG(\d+)x(\d+)x\d+")
DEVICE = re.compile(r"\[xe-gemm\] tile-select device \d+: (.*)$")


def number(text):
    """Google Benchmark prints counters with SI suffixes: 8.76m = 0.00876."""
    m = NUM.match(text)
    if not m:
        raise ValueError(text)
    return float(m.group(1)) * SI[m.group(2)]


MNKL = re.compile(r"/MNKL_(\d+)x(\d+)x(\d+)x\d+/")


def parse_log(path):
    """-> (benchmark rows, ERROR OCCURRED count, device facts reported)."""
    rows, cols, errors, devices = [], None, 0, set()
    with open(path, errors="replace") as f:
        text = f.read().splitlines()
    for line in text:
        if "ERROR OCCURRED" in line:
            errors += 1
            continue
        m = DEVICE.search(line)
        if m:
            facts = dict(kv.split("=") for kv in m.group(1).split())
            devices.add(
                tuple(float(facts.get(c, 0)) for c in C.FACTS)
            )  # a fact a log lacks = 0, not reported
            continue
        if line.startswith("Benchmark "):
            cols = line.split()
            continue
        if cols is None or "/MNKL_" not in line:
            continue
        tok = line.split()
        r = dict(zip(cols, tok))
        gemm_type = tok[0].split("/")[0]
        if gemm_type not in C.TYPE_TO_DTYPE:
            continue
        t = CONFIG_TILE.search(r.get("config", ""))
        # The exact sizes come from the name: the m/n/k counters keep six significant digits.
        mnk = MNKL.search(tok[0])
        if mnk is None:
            continue
        rows.append(
            {
                "dtype": C.TYPE_TO_DTYPE[gemm_type],
                "M": int(mnk.group(1)),
                "N": int(mnk.group(2)),
                "K": int(mnk.group(3)),
                "tile": "x".join(t.groups()) if t else "",
                "us": number(r["avg_runtime_ms"]) * 1e3,
            }
        )
    return rows, errors, devices


def cmd_parse(a):
    out = []
    for log, cfg in zip(a.log, a.config):
        rows, errors, devices = parse_log(log)
        if errors:
            print(f"DROPPED {log}: {errors} ERROR OCCURRED lines", file=sys.stderr)
            continue
        if len(devices) != 1:
            sys.exit(
                f"{log}: {len(devices)} device reports (need exactly one; set "
                "CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1 and keep the unpinned first line)"
            )
        facts = dict(zip(C.FACTS, devices.pop()))
        with open(cfg) as f:
            lines = [r for r in map(parse_line, f) if r]
        # Rows follow the config lines in order; a line whose row is missing (a killed row) is skipped.
        j, kept, missing = 0, 0, 0
        for r in rows:
            while j < len(lines) and not (
                lines[j]["dtype"] == r["dtype"]
                and (lines[j]["M"], lines[j]["N"], lines[j]["K"])
                == (r["M"], r["N"], r["K"])
                and (
                    not lines[j]["tile"]
                    or not r["tile"]
                    or lines[j]["tile"] == r["tile"]
                )
            ):
                j += 1
                missing += 1
            if j == len(lines):
                sys.exit(f"{log}: a row has no matching config line in {cfg}")
            pin = lines[j]["tile"]
            j += 1
            if not pin:
                continue  # an unpinned line: the selector's pick, not a ranking row
            out.append(
                dict(
                    r,
                    tile=pin,
                    **facts,
                    run_group=a.run_group or os.path.splitext(os.path.basename(log))[0],
                )
            )
            kept += 1
        missing += len(lines) - j
        print(f"{log}: {kept} rows, {missing} config lines without a row")
    if not out:
        sys.exit("no rows")
    pd.DataFrame(out)[C.MEASURED].to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("configs")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--shapes", nargs="+", help="00_gemm config files whose shapes to sweep"
    )
    g.add_argument("--random", type=int, help="this many random legal shapes")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--solver-tool",
        help="a built gemm_tile_solver_tool (default: build it from this tree)",
    )
    p = sp.add_parser("parse")
    p.add_argument("--log", nargs="+", required=True)
    p.add_argument(
        "--config", nargs="+", required=True, help="the config of each log, same order"
    )
    p.add_argument("--run-group", help="default: the log's file name")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "parse" and len(a.log) != len(a.config):
        sys.exit("one --config per --log")
    {"configs": cmd_configs, "parse": cmd_parse}[a.cmd](a)


if __name__ == "__main__":
    main()
