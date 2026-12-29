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

"""Host-only tests of the selector tools' scoring and collection logic, on synthetic data only
(tests/synthetic_measurements.csv and rows made up here):

  python3 tests/test_tools.py      (or pytest)

The C++ host tools are built once per run into a temp dir. Every device number below is invented.
"""

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(HERE)
sys.path.insert(0, TOOL_DIR)
import collect
import common as C
import evaluate
import train

DATA = os.path.join(HERE, "synthetic_measurements.csv")

_tmp = None
_tools = None
_model = None


def setUpModule():
    global _tmp, _tools
    _tmp = tempfile.mkdtemp(prefix="gemm_tile_selector_test_")
    _tools = C.Tools(
        features_tool=C.build_tool("gemm_tile_nn_features", _tmp),
        solver_tool=C.build_tool("gemm_tile_solver_tool", _tmp),
    )


def tearDownModule():
    shutil.rmtree(_tmp, ignore_errors=True)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def tool_flags():
    return [
        "--features-tool", _tools.path("gemm_tile_nn_features"),
        "--solver-tool", _tools.path("gemm_tile_solver_tool"),
    ]  # fmt: skip


def tiny_model():
    """A model of the synthetic data, trained once per run (a few seconds; its quality is no matter)."""
    global _model
    if _model is None:
        _model = os.path.join(_tmp, "model.npz")
        subprocess.run(
            [sys.executable, os.path.join(TOOL_DIR, "train.py"), "--data", DATA,
             "--out", _model, "--features-tool", _tools.path("gemm_tile_nn_features"),
             "--seeds", "1", "--epochs", "3", "--aug", "20", "--threads", "1"],
            check=True, capture_output=True,
        )  # fmt: skip
    return _model


def two_devices(tmp):
    """The synthetic rows of one device, and the same rows on a second invented device (another
    clock and XeCore count), as one CSV with a heldout column set on the second device only for
    three layers. -> (csv path, frame, the three layers (dtype, N, K))."""
    d = C.read_measured([DATA])
    a = d[d.run_group == "toy_a"].copy()
    b = a.assign(xe_cores=8.0, clock_mhz=1500.0, run_group="toy_c", us=a.us * 1.1)
    both = pd.concat([a, b], ignore_index=True)
    layers = sorted(set(zip(a.dtype, a.N, a.K)))[:3]
    on_b = both.xe_cores == 8.0
    in_layers = pd.Series(list(zip(both.dtype, both.N, both.K))).isin(layers)
    both["heldout"] = (on_b & in_layers).astype(int)
    path = os.path.join(tmp, "two_devices.csv")
    both.to_csv(path, index=False)
    return path, both, layers


def solver_picks(flags, shapes):
    """The solver tool's `select` on shapes, called with the given device flags."""
    exe = _tools.path("gemm_tile_solver_tool")
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
        shapes[C.SHAPE].to_csv(f, index=False)
        f.flush()
        r = subprocess.run(
            [exe, *flags, "select", f.name], capture_output=True, text=True, check=True
        )
    return pd.read_csv(pd.io.common.StringIO(r.stdout))


def full_sweeps(tmp, drop=None):
    """The synthetic groups with every compiled tile of the type measured (the times of the tiles
    the data lacks are made up from the group's first row). drop: a (dtype, N, K) layer whose
    group lacks its last tile. -> the CSV path."""
    lists = C.tile_lists(_tools)
    d = C.read_measured([DATA])
    rows = []
    for _, g in d.groupby(C.GROUP, sort=True):
        have = set(g.tile)
        rows += [g]
        dt = g.dtype.iloc[0]
        extra = [t for t in lists[dt] if t not in have]
        rows.append(
            pd.DataFrame(
                [
                    g.iloc[0].to_dict()
                    | {"tile": t, "us": g.us.iloc[0] * (1.0 + 0.01 * i)}
                    for i, t in enumerate(extra, 1)
                ]
            )
        )
        if drop and (dt, g.N.iloc[0], g.K.iloc[0]) == drop:
            rows[-1] = rows[-1].iloc[:-1]
    path = os.path.join(tmp, "full_sweeps.csv")
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return path


class CostModelBaseline(unittest.TestCase):
    """The baseline is what the runtime picks on each device, device class included."""

    def test_cost_model_picks_follow_the_device_class(self):
        shapes = pd.DataFrame(
            [
                (dt, m, n, k)
                for dt, m, n, k in itertools.product(
                    ["bfloat16", "float8"], [16, 512, 4096], [1024, 14336], [1024, 8192]
                )
            ],
            columns=C.SHAPE,
        )
        # Two invented devices that agree on the cost model's own inputs and differ in the DPAS
        # rate a run reports (the class a device is).
        base = dict(
            xe_cores=16, eus_per_xe_core=8, llc_bytes=16777216, clock_mhz=2000,
            memory_bytes=68719476736, memory_bus_bits=0, memory_clock_mhz=0,
        )  # fmt: skip
        frames = [
            shapes.assign(**base, dpas_rate=rate, dev=name)
            for name, rate in (("default", 1.0), ("fast", 2.0), ("unreported", 0.0))
        ]
        picks = C.cost_model_picks(pd.concat(frames, ignore_index=True), _tools)
        flags = [
            "--xe-cores",
            "16",
            "--eus-per-xe-core",
            "8",
            "--llc-bytes",
            "16777216",
        ]
        want = {
            "default": solver_picks(flags, shapes),
            "fast": solver_picks(flags + ["--device-class", "a"], shapes),
            "unreported": solver_picks(flags, shapes),
        }
        # the test means something only if the two classes pick differently somewhere
        self.assertTrue((want["default"].tile != want["fast"].tile).any())
        for name, w in want.items():
            got = picks[picks.dev == name].merge(w, on=C.SHAPE, suffixes=("", "_want"))
            self.assertEqual(len(got), len(shapes), name)
            self.assertTrue((got.tile == got.tile_want).all(), name)


class HoldOutByDevice(unittest.TestCase):
    """The hold-out key is (device, dtype, N, K), in train.py and in evaluate.py --heldout."""

    def test_train_takes_a_layer_held_out_on_one_device_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, both, layers = two_devices(tmp)
            d, keys = train.training_rows(argparse.Namespace(data=[path], holdout=20.0))
        self.assertEqual(len(keys), len(layers))
        self.assertTrue(
            all(k.split(",")[3] == "8" for k in keys)
        )  # the second device's xe_cores
        # the held-out layers train on the first device and not on the second
        for dtype, n, k in layers:
            mine = d[(d.dtype == dtype) & (d.N == n) & (d.K == k)]
            self.assertGreater(len(mine), 0)
            self.assertTrue((mine.xe_cores == 16).all())
        self.assertEqual(len(d), int((both.heldout == 0).sum()))

    def test_train_still_refuses_disagreeing_flags_of_one_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, both, _ = two_devices(tmp)
            both.loc[both.index[both.heldout == 1][0], "heldout"] = 0
            both.to_csv(path, index=False)
            with self.assertRaises(SystemExit):
                train.training_rows(argparse.Namespace(data=[path], holdout=20.0))

    def test_evaluate_heldout_is_per_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, both, layers = two_devices(tmp)
            _, keys = train.training_rows(argparse.Namespace(data=[path], holdout=20.0))
            z = dict(np.load(tiny_model()))
            z["heldout_layers"] = np.array(keys)
            model = os.path.join(tmp, "m.npz")
            np.savez(model, **z)
            r = subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "evaluate.py"), model,
                 "--data", path, "--heldout", *tool_flags()],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
        held = both[both.heldout == 1]
        want = len(held.drop_duplicates(C.GROUP))
        got = int(re.search(r": (\d+) groups, (\d+) rows", r.stdout).group(1))
        self.assertEqual(got, want)

    def test_a_dpas_rate_of_0_and_1_is_one_device(self):
        # 0 = the run did not report it, which the C++ reads as 1: one card recorded both ways
        d = C.read_measured([DATA])
        one = d[d.run_group == "toy_a"].copy()
        zero = one.assign(dpas_rate=0.0, run_group="toy_z")
        both = pd.concat([one, zero], ignore_index=True)
        keys = C.holdout_keys(both)
        self.assertEqual(list(C.holdout_keys(one)), list(C.holdout_keys(zero)))
        self.assertEqual(keys.nunique(), len(set(zip(one.dtype, one.N, one.K))))
        # a flag set on the rows of one spelling holds the layer out on the other
        both["heldout"] = (both.dtype == one.dtype.iloc[0]).astype(int)
        both.loc[both.run_group == "toy_z", "heldout"] = 0
        with self.assertRaises(SystemExit):
            train.explicit_held_out(both)
        # a model's entry written with a rate of 0 names the device with a rate of 1
        entry = keys.iloc[0].rsplit(",", 1)[0] + ",0"
        self.assertTrue(C.heldout_mask(one, [entry])[0])
        self.assertTrue(C.heldout_mask(zero, [entry])[0])

    def test_a_layer_without_a_device_names_it_on_every_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, both, layers = two_devices(tmp)
        dtype, n, k = layers[0]
        mask = C.heldout_mask(both, [f"{dtype},{n},{k}"])
        want = (both.dtype == dtype) & (both.N == n) & (both.K == k)
        self.assertTrue((mask == want.values).all())


def header_gate():
    """The hybrid's constants as gemm_solver.hpp writes them."""
    with open(os.path.join(C.GEMM, "runner", "gemm_solver.hpp")) as f:
        text = f.read()
    find = lambda name: float(re.search(rf"{name}\s*=\s*([0-9.]+);", text).group(1))
    return {
        "margin": find("kCostModelMargin"),
        "narrow_max_n": find("kNarrowNMaxN"),
        "narrow_width_factor": find("kNarrowNWidthFactor"),
    }


class SolverToolFlags(unittest.TestCase):
    """A device flag given with a value that is no positive number is an error (usage, exit 2),
    never a fact silently left out; a flag left out is a fact not reported."""

    def run_tool(self, *flags):
        return subprocess.run(
            [_tools.path("gemm_tile_solver_tool"), "--xe-cores", "16", "--eus-per-xe-core", "8",
             *flags, "check"],
            capture_output=True, text=True,
        )  # fmt: skip

    def test_a_given_flag_with_no_positive_number_is_refused(self):
        for flag in ("--dpas-rate", "--llc-bytes"):
            for value in (
                ["2x"],
                ["-2"],
                ["0"],
                ["nan"],
                ["inf"],
                ["1e999"],
                [""],
            ):
                r = self.run_tool(flag, *value)
                self.assertEqual(r.returncode, 2, (flag, value, r.stderr))
                self.assertIn("usage", r.stderr, (flag, value))
            # the flag is the last argument, after the mode
            r = subprocess.run(
                [_tools.path("gemm_tile_solver_tool"), "--xe-cores", "16",
                 "--eus-per-xe-core", "8", "check", flag],
                capture_output=True, text=True,
            )  # fmt: skip
            self.assertEqual(r.returncode, 2, (flag, "last", r.stderr))
            self.assertIn("usage", r.stderr, (flag, "last"))
        # an integer fact: not a number, beyond the range of an int, not finite; the other fact is valid
        for flag, other in (("--xe-cores", "--eus-per-xe-core"), ("--eus-per-xe-core", "--xe-cores")):
            for value in ("2x", "1e12", "inf", "nan"):
                r = subprocess.run(
                    [_tools.path("gemm_tile_solver_tool"), flag, value, other, "8", "check"],
                    capture_output=True, text=True,
                )  # fmt: skip
                self.assertEqual(r.returncode, 2, (flag, value, r.stderr))

    def test_a_valid_or_absent_flag_runs_the_check(self):
        for flags in (
            [],
            ["--dpas-rate", "1"],
            ["--dpas-rate", "2"],
            ["--llc-bytes", "16777216"],
        ):
            r = self.run_tool(*flags)
            self.assertEqual(r.returncode, 0, (flags, r.stderr))
            self.assertNotIn("FAIL", r.stderr)

    def test_a_class_alone_runs_and_a_class_and_rate_must_agree(self):
        # a class given without a rate takes the launcher's rate for it (not visible in the tool's
        # output, so only that it runs is checked); both given must name the same class
        for flags in (
            ["--device-class", "a"],
            ["--device-class", "default"],
            ["--device-class", "a", "--dpas-rate", "2"],
            ["--dpas-rate", "2", "--device-class", "A"],
            ["--device-class", "default", "--dpas-rate", "1"],
            ["--device-class", "default", "--dpas-rate", "3"],
        ):
            r = self.run_tool(*flags)
            self.assertEqual(r.returncode, 0, (flags, r.stderr))
        for flags in (
            ["--device-class", "a", "--dpas-rate", "1"],
            ["--dpas-rate", "1", "--device-class", "a"],
            ["--device-class", "a", "--dpas-rate", "3"],
            ["--device-class", "default", "--dpas-rate", "2"],
        ):
            r = self.run_tool(*flags)
            self.assertEqual(r.returncode, 2, (flags, r.stderr))
            self.assertIn("usage", r.stderr, flags)
            self.assertIn("--dpas-rate", r.stderr.split("usage")[0], flags)


class HybridScoring(unittest.TestCase):
    """evaluate.py scores the runtime's hybrid: the constants come from the headers through the
    solver tool, and the rule is gemm_solver.hpp's."""

    def test_gate_constants_come_from_the_header(self):
        self.assertEqual(C.hybrid_gate(_tools), header_gate())

    def test_the_rule(self):
        gate = C.hybrid_gate(_tools)
        inside = 1.0 + gate["margin"] / 2
        outside = 1.0 + gate["margin"] * 5
        wide = int(gate["narrow_width_factor"])
        n_max = int(gate["narrow_max_n"])
        # per group: (dtype, N, the model's tile and prediction, the cost model's tile and prediction)
        cases = {
            "defers inside the margin": ("bfloat16", 4096, "64x256x32x8x32", 100.0, "128x128x32x8x32", 100.0 * inside),
            "keeps the model outside it": ("bfloat16", 4096, "64x256x32x8x32", 100.0, "128x128x32x8x32", 100.0 * outside),
            "same pick": ("bfloat16", 4096, "64x256x32x8x32", 100.0, "64x256x32x8x32", 100.0),
            "narrow N, tile far wider": ("bfloat16", n_max, f"64x{wide * n_max}x32x8x32", 100.0, "128x16x32x8x16", 100.0 * outside),
            "narrow N, tile not wide enough": ("bfloat16", n_max, f"64x{wide * n_max - 16}x32x8x32", 100.0, "128x16x32x8x16", 100.0 * outside),
            "N above the gate": ("bfloat16", n_max + 16, f"64x{wide * (n_max + 16)}x32x8x32", 100.0, "128x16x32x8x16", 100.0 * outside),
            "type the model does not support": ("float8", 4096, "64x256x32x8x32", 100.0, "128x128x32x8x32", 100.0 * outside),
        }  # fmt: skip
        rows = []
        for gid, (name, (dt, n, mt, mp, ct, cp)) in enumerate(cases.items()):
            rows.append(dict(gid=gid, dtype=dt, N=n, tile=mt, pred=mp))
            if ct != mt:
                rows.append(dict(gid=gid, dtype=dt, N=n, tile=ct, pred=cp))
        d = pd.DataFrame(rows)
        cost = pd.DataFrame(
            {"gid": range(len(cases)), "tile": [c[4] for c in cases.values()]}
        )
        got = evaluate.hybrid_picks(d, cost, gate, {"bfloat16"}).set_index("gid").tile
        want = {
            "defers inside the margin": "cost", "keeps the model outside it": "model",
            "same pick": "model", "narrow N, tile far wider": "cost",
            "narrow N, tile not wide enough": "model", "N above the gate": "model",
            "type the model does not support": "cost",
        }  # fmt: skip
        for gid, (name, c) in enumerate(cases.items()):
            self.assertEqual(got[gid], c[4] if want[name] == "cost" else c[2], name)

    def test_a_pair_the_model_lacks_is_never_supported(self):
        # the runtime supports a type when every compiled tile is a pair the model exports: with
        # --min-rows 0 a pair still has to be in the model
        lists = C.tile_lists(_tools)
        pairs = [("bfloat16", t) for t in lists["bfloat16"]]

        def model(pairs, rows):
            return {
                "tile_dtype": np.array([p[0] for p in pairs]),
                "tile_name": np.array([p[1] for p in pairs]),
                "tile_rows": np.array(rows),
            }

        full = model(pairs, [5] * len(pairs))
        self.assertIn("bfloat16", evaluate.supported_dtypes(full, _tools, 0))
        self.assertIn("bfloat16", evaluate.supported_dtypes(full, _tools, 5))
        self.assertNotIn("bfloat16", evaluate.supported_dtypes(full, _tools, 6))
        # one pair missing from the model
        short = model(pairs[1:], [5] * (len(pairs) - 1))
        for min_rows in (0, 1, 5):
            self.assertNotIn("bfloat16", evaluate.supported_dtypes(short, _tools, min_rows))
        # a pair in the model with no rows: counts at --min-rows 0 only, as export.py writes it
        empty = model(pairs, [0] + [5] * (len(pairs) - 1))
        self.assertIn("bfloat16", evaluate.supported_dtypes(empty, _tools, 0))
        self.assertNotIn("bfloat16", evaluate.supported_dtypes(empty, _tools, 1))
        # no tile table at all: nothing is supported
        none = model([], [])
        self.assertEqual(evaluate.supported_dtypes(none, _tools, 0), set())

    def run_evaluate(self, tmp, model, *extra, data=DATA):
        out = os.path.join(tmp, "picks.csv")
        r = subprocess.run(
            [sys.executable, os.path.join(TOOL_DIR, "evaluate.py"), model, "--data", data,
             "--hybrid", "--out", out, *tool_flags(), *extra],
            check=True, capture_output=True, text=True,
        )  # fmt: skip
        return r.stdout, pd.read_csv(out)

    def test_evaluate_reports_the_hybrid(self):
        with tempfile.TemporaryDirectory() as tmp:
            z = dict(np.load(tiny_model()))
            # a model trained on every compiled tile of its two types, so it supports them
            lists = C.tile_lists(_tools)
            pairs = [(dt, t) for dt in ("bfloat16", "float8") for t in lists[dt]]
            z["tile_dtype"] = np.array([p[0] for p in pairs])
            z["tile_name"] = np.array([p[1] for p in pairs])
            z["tile_rows"] = np.full(len(pairs), 1000)
            model = os.path.join(tmp, "m.npz")
            np.savez(model, **z)
            full = full_sweeps(tmp)
            out, picks = self.run_evaluate(tmp, model, data=full)
            self.assertIn("hybrid vs cost model", out)
            self.assertIn("hybrid: 0 groups of a supported type left out", out)
            self.assertIn("hybrid vs model", out)
            self.assertTrue(
                (
                    (picks.hybrid_tile == picks.model_tile)
                    | (picks.hybrid_tile == picks.cost_tile)
                ).all()
            )
            self.assertTrue((picks.hybrid_regret >= 1.0).all())
            # a margin too wide to miss: every group runs the cost model's pick
            _, picks = self.run_evaluate(tmp, model, "--margin", "1e9", data=full)
            self.assertTrue((picks.hybrid_tile == picks.cost_tile).all())
            # no margin: the model's pick (the synthetic shapes are all wider than the narrow-N gate)
            _, picks = self.run_evaluate(tmp, model, "--margin", "0", data=full)
            self.assertTrue((picks.hybrid_tile == picks.model_tile).all())
            # a model whose tile table lacks tiles of the lists: the cost model alone picks
            out, picks = self.run_evaluate(tmp, tiny_model())
            self.assertIn("the cost model alone picks the types", out)
            # (a group whose cost model pick was not measured has no hybrid pick: left out, but listed)
            scored = picks.hybrid_tile.notna()
            self.assertTrue(scored.any())
            self.assertTrue((picks[scored].hybrid_tile == picks[scored].cost_tile).all())

    def test_a_group_without_every_compiled_tile_is_left_out_and_reported(self):
        # the runtime scores every compiled tile of a supported type: a group whose sweep lacks one
        # cannot be scored for the hybrid
        with tempfile.TemporaryDirectory() as tmp:
            z = dict(np.load(tiny_model()))
            lists = C.tile_lists(_tools)
            pairs = [(dt, t) for dt in ("bfloat16", "float8") for t in lists[dt]]
            z["tile_dtype"] = np.array([p[0] for p in pairs])
            z["tile_name"] = np.array([p[1] for p in pairs])
            z["tile_rows"] = np.full(len(pairs), 1000)
            model = os.path.join(tmp, "m.npz")
            np.savez(model, **z)
            d = C.read_measured([DATA])
            layer = next(
                (dt, n, k)
                for dt, n, k in sorted(set(zip(d.dtype, d.N, d.K)))
                if dt == "bfloat16"
            )
            _, whole = self.run_evaluate(tmp, model, data=full_sweeps(tmp))
            out, picks = self.run_evaluate(
                tmp, model, data=full_sweeps(tmp, drop=layer)
            )
            def of_layer(p):
                return (p.dtype == layer[0]) & (p.N == layer[1]) & (p.K == layer[2])

            hit = of_layer(whole)
            self.assertGreater(hit.sum(), 0)
            self.assertIn("hybrid: 1 groups of a supported type left out", out)
            # the group is out of the scores, the others are still scored; it stays in the CSV with
            # its model pick and regret and no hybrid or cost model result
            gone = whole[hit].M.iloc[0]
            self.assertEqual(len(picks), len(whole))
            left = of_layer(picks) & (picks.M == gone)
            self.assertEqual(int(left.sum()), 1)
            row = picks[left].iloc[0]
            self.assertTrue(isinstance(row.model_tile, str) and row.model_regret >= 1.0)
            self.assertTrue(pd.isna(row.hybrid_tile) and pd.isna(row.hybrid_regret))
            self.assertTrue(pd.isna(row.cost_regret))
            self.assertTrue(picks[~left].hybrid_tile.notna().all())
            self.assertTrue(picks.model_regret.notna().all())
            self.assertIn(f"{len(picks) - 1} groups scored", out)
            # a type the model does not support is not held to it
            out, picks = self.run_evaluate(tmp, tiny_model())
            self.assertIn("hybrid: 0 groups of a supported type left out", out)

    def test_a_group_on_a_device_the_model_is_not_run_on_is_left_out_and_reported(self):
        # the runtime runs the learned model only where tile_nn::usable() holds (a clock and a cache
        # size reported): the cost model picks elsewhere, so the hybrid is not scored there
        with tempfile.TemporaryDirectory() as tmp:
            z = dict(np.load(tiny_model()))
            lists = C.tile_lists(_tools)
            pairs = [(dt, t) for dt in ("bfloat16", "float8") for t in lists[dt]]
            z["tile_dtype"] = np.array([p[0] for p in pairs])
            z["tile_name"] = np.array([p[1] for p in pairs])
            z["tile_rows"] = np.full(len(pairs), 1000)
            model = os.path.join(tmp, "m.npz")
            np.savez(model, **z)
            full = full_sweeps(tmp)
            _, whole = self.run_evaluate(tmp, model, data=full)
            d = C.read_measured([full])
            for fact in ("clock_mhz", "llc_bytes"):
                cut = os.path.join(tmp, "cut.csv")
                d.assign(**{fact: np.where(d.run_group == "toy_b", 0.0, d[fact])}).to_csv(
                    cut, index=False
                )
                out, picks = self.run_evaluate(tmp, model, data=cut)
                gone = int((whole.run_group == "toy_b").sum())
                self.assertGreater(gone, 0, fact)
                self.assertIn(f"hybrid: {gone} groups left out: their device reports no", out)
                self.assertIn("hybrid: 0 groups of a supported type left out", out)
                self.assertIn(f"{len(whole) - gone} groups scored", out)
                # the CSV lists them, with no pick (the model is not run there)
                self.assertEqual(len(picks), len(whole))
                on_b = picks.run_group == "toy_b"
                for col in ("model_tile", "cost_tile", "hybrid_tile"):
                    self.assertTrue(picks[on_b][col].isna().all(), (fact, col))
                    self.assertTrue(picks[~on_b][col].notna().all(), (fact, col))
            # without the hybrid they are left out too, and said so
            r = subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "evaluate.py"), model, "--data", cut,
                 *tool_flags()],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
            self.assertIn(f"{gone} groups on a device without", r.stderr)
            self.assertIn(f"{len(whole) - gone} groups,", r.stdout)
            # a sweep with no group on a usable device has nothing to score
            nothing = os.path.join(tmp, "nothing.csv")
            d.assign(clock_mhz=0.0).to_csv(nothing, index=False)
            r = subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "evaluate.py"), model, "--data",
                 nothing, "--hybrid", *tool_flags()],
                capture_output=True, text=True,
            )  # fmt: skip
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no group left to score", r.stderr)

    def test_a_tile_measured_twice_counts_once(self):
        # logs parsed with the same run group repeat a (group, tile) row: every path of the scoring
        # (the model's pick, the regret, the cost model's pick, the hybrid, the CSV) sees one
        with tempfile.TemporaryDirectory() as tmp:
            once = C.read_measured([DATA])
            twice = os.path.join(tmp, "twice.csv")
            pd.concat([once, once], ignore_index=True).to_csv(twice, index=False)
            out1, picks1 = self.run_evaluate(tmp, tiny_model())
            out2, picks2 = self.run_evaluate(tmp, tiny_model(), data=twice)
            self.assertEqual(len(picks2), len(picks2.drop_duplicates(C.GROUP)))
            self.assertEqual(len(picks2), len(picks1))
            pd.testing.assert_frame_equal(picks1, picks2)
            self.assertEqual(out1, out2)  # the same rows and the same table


def shape_hash(shapes):
    return hashlib.sha1(
        json.dumps([(x["dtype"], x["M"], x["N"], x["K"]) for x in shapes]).encode()
    ).hexdigest()


class RandomShapes(unittest.TestCase):
    def test_the_unfocused_stream_is_fixed(self):
        # train.py's anchor shapes come from random_shapes(count, seed): a change of the stream
        # moves every fine-tune
        self.assertEqual(
            shape_hash(collect.random_shapes(60, 1)),
            "c51633baea59749451334b884a723b36eea35954",
        )
        self.assertEqual(shape_hash(collect.random_shapes(3000, 2)), "50d66c261085fd4646a34ac2f007728163efd0f8")  # fmt: skip

    def test_focus_on_dtype_m_n_and_k(self):
        kw = dict(
            dtypes=["float8", "mxfloat8ssa"], m=[(1, 16)], n=[(4096, 4096), (8192, 8192)],
            k=[(1024, 8192)],
        )  # fmt: skip
        s = collect.random_shapes(60, 1, **kw)
        self.assertEqual(s, collect.random_shapes(60, 1, **kw))
        self.assertNotEqual(s, collect.random_shapes(60, 2, **kw))
        self.assertEqual(len(s), 60)
        self.assertEqual({x["dtype"] for x in s}, {"float8", "mxfloat8ssa"})
        for x in s:
            self.assertTrue(1 <= x["M"] <= (3 if x["dtype"].endswith("ssa") else 16), x)
            self.assertIn(x["N"], (4096, 8192))
            self.assertTrue(1024 <= x["K"] <= 8192 and x["K"] % 256 == 0, x)
        # a range is drawn log-uniformly and kept inside, a value list is a choice
        s = collect.random_shapes(
            40, 1, ["bfloat16"], m=[(1, 1), (64, 64)], n=[(256, 1024)]
        )
        self.assertEqual({x["M"] for x in s}, {1, 64})
        self.assertTrue(all(256 <= x["N"] <= 1024 and x["N"] % 16 == 0 for x in s))

    def test_a_band_a_type_cannot_fill_is_skipped_for_that_type(self):
        # a scalar-scale-A type (M 1..3) next to a band outside M 1..3: the type's turn in that
        # band is skipped, not retried until the draw gives up
        s = collect.random_shapes(50, 1, None, [(1, 16), (17, 256)])
        self.assertEqual(len(s), 50)
        self.assertTrue(all(x["M"] <= 3 for x in s if x["dtype"].endswith("ssa")))
        self.assertTrue(any(x["M"] > 16 for x in s))
        self.assertTrue(any(x["dtype"].endswith("ssa") for x in s))
        s = collect.random_shapes(
            8, 1, ["mxfloat8ssa", "bfloat16"], [(4097, 65536), (1, 3)]
        )
        self.assertEqual(len(s), 8)
        self.assertTrue(all(x["M"] <= 3 for x in s if x["dtype"].endswith("ssa")))
        self.assertEqual({x["dtype"] for x in s}, {"mxfloat8ssa", "bfloat16"})
        self.assertEqual(
            {x["M"] > 3 for x in s if x["dtype"] == "bfloat16"}, {True, False}
        )
        # a type no N of the focus fits (scalar-scale-A: N from 1024) is left out altogether
        s = collect.random_shapes(12, 1, ["float32", "mxfloat8ssa"], [(1, 3), (4097, 8192)], n=[(512, 512)])  # fmt: skip
        self.assertEqual({x["dtype"] for x in s}, {"float32"})

    def test_an_exhausted_slot_is_left_out_and_the_others_go_on(self):
        # M = 1 has one legal shape here, M 2..4 three: the four are all there is
        kw = dict(dtypes=["bfloat16"], m=[(1, 1), (2, 4)], n=[(4096, 4096)], k=[(1024, 1024)])  # fmt: skip
        s = collect.random_shapes(4, 1, **kw)
        self.assertEqual(len(s), 4)
        self.assertEqual(len({(x["M"], x["N"], x["K"]) for x in s}), 4)
        self.assertEqual(sorted(x["M"] for x in s), [1, 2, 3, 4])
        # three of one slot and one of the other, whatever the order of the bands
        s = collect.random_shapes(4, 3, **dict(kw, m=[(2, 4), (1, 1)]))
        self.assertEqual(sorted(x["M"] for x in s), [1, 2, 3, 4])
        # fewer legal shapes in all than asked for is still an error
        with self.assertRaises(SystemExit):
            collect.random_shapes(5, 1, **kw)

    def test_a_focus_no_shape_fits_is_an_error(self):
        with self.assertRaises(SystemExit):
            collect.random_shapes(5, 1, ["mxfloat8ssa"], m=[(4097, 65536)])

    def test_the_command_line_focus(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "f.in")
            args = ["--solver-tool", _tools.path("gemm_tile_solver_tool"), "--out", out]
            subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "collect.py"), "configs", "--random", "12",
                 "--dtypes", "float8", "--m", "1-16", "--n", "4096,8192", "--k", "1024-8192", *args],
                check=True, capture_output=True,
            )  # fmt: skip
            with open(out) as f:
                rows = [r for r in map(collect.parse_line, f) if r]
            self.assertEqual({r["dtype"] for r in rows}, {"float8"})
            self.assertEqual(len({(r["M"], r["N"], r["K"]) for r in rows}), 12)
            self.assertTrue(all(r["M"] <= 16 and r["N"] in (4096, 8192) for r in rows))
            # a focus of four legal shapes in all, in two M bands: all four are drawn
            subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "collect.py"), "configs", "--random", "4",
                 "--dtypes", "bfloat16", "--m", "1,2-4", "--n", "4096", "--k", "1024", *args],
                check=True, capture_output=True,
            )  # fmt: skip
            with open(out) as f:
                rows = [r for r in map(collect.parse_line, f) if r]
            self.assertEqual(sorted({r["M"] for r in rows}), [1, 2, 3, 4])
            # the focus is for --random; with --shapes it is refused, not ignored
            r = subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "collect.py"), "configs", "--shapes", out,
                 "--dtypes", "float8", *args],
                capture_output=True,
            )  # fmt: skip
            self.assertNotEqual(r.returncode, 0)


class ConfigLines(unittest.TestCase):
    def test_every_config_line_skips_the_verification_with_none(self):
        # the benchmark takes --verify=none, and refuses --verify=false
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "c.in")
            subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "collect.py"), "configs", "--random", "6",
                 "--solver-tool", _tools.path("gemm_tile_solver_tool"), "--out", out],
                check=True, capture_output=True,
            )  # fmt: skip
            with open(out) as f:
                lines = [x for x in f.read().splitlines() if x]
        self.assertGreater(len(lines), 6)
        for line in lines:
            self.assertIn(" --verify=none", line)
            self.assertNotIn("--verify=false", line)
        self.assertIn("--verify=none", collect.config_line("bfloat16", 8, 4096, 4096))


def make_run(directory, name, m):
    """A log and its config of one pinned and one unpinned row, shape M x 4096 x 4096. -> paths."""
    os.makedirs(directory, exist_ok=True)
    cfg, log = os.path.join(directory, name + ".in"), os.path.join(
        directory, name + ".log"
    )
    tile = "8x256x32x8x32"
    write(cfg, "\n".join([collect.config_line("bfloat16", m, 4096, 4096),
                          collect.config_line("bfloat16", m, 4096, 4096, tile)]) + "\n")  # fmt: skip
    row = "GemmBF16_RRR/DenseGEMM/MNKL_%dx4096x4096x1/iterations:5/manual_time 0.1 %d 4.096k 4.096k 8.76m GemmBF16_RRR_WG8x256x32_SG8x32x32"
    write(log, "\n".join([
        "[xe-gemm] tile-select device 0: xe_cores=16 eus_per_xe_core=8 llc_bytes=16777216 clock_mhz=2000 "
        "memory_bytes=68719476736 memory_bus_bits=0 memory_clock_mhz=0",
        "Benchmark Time_ms m n k avg_runtime_ms config",
        row % (m, m), row % (m, m),
    ]) + "\n")  # fmt: skip
    return log, cfg


class ParseRunGroups(unittest.TestCase):
    def parse(self, tmp, runs, *groups):
        out = os.path.join(tmp, "m.csv")
        r = subprocess.run(
            [sys.executable, os.path.join(TOOL_DIR, "collect.py"), "parse", "--out", out,
             "--log", *[x[0] for x in runs], "--config", *[x[1] for x in runs],
             *(["--run-group", *groups] if groups else [])],
            capture_output=True, text=True,
        )  # fmt: skip
        return r, (pd.read_csv(out) if r.returncode == 0 else None)

    def test_one_name_for_several_logs_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = [make_run(tmp, "a", 64), make_run(tmp, "b", 128)]
            r, _ = self.parse(tmp, runs, "sweep")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("one name per --log", r.stderr)

    def test_a_name_per_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = [make_run(tmp, "a", 64), make_run(tmp, "b", 128)]
            _, m = self.parse(tmp, runs, "first", "second")
            self.assertEqual(dict(zip(m.M, m.run_group)), {64: "first", 128: "second"})
            _, m = self.parse(tmp, runs, "same", "same")  # one group on purpose
            self.assertEqual(set(m.run_group), {"same"})
            _, m = self.parse(tmp, runs[:1], "only")
            self.assertEqual(set(m.run_group), {"only"})

    def test_default_is_the_file_name_and_must_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = [make_run(tmp, "a", 64), make_run(tmp, "b", 128)]
            _, m = self.parse(tmp, runs)
            self.assertEqual(dict(zip(m.M, m.run_group)), {64: "a", 128: "b"})
            same = [
                make_run(os.path.join(tmp, "x"), "a", 64),
                make_run(os.path.join(tmp, "y"), "a", 128),
            ]
            r, _ = self.parse(tmp, same)
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
