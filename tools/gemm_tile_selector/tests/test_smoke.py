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

"""Host-only smoke test of the pipeline: build the features tool, train a tiny model on the
synthetic CSV, export it, build the tool again against the exported headers, and check that the
Python forward pass and the C++ model give the same times and the same picks.

  python3 tests/test_smoke.py      (or pytest)
"""

import os
import re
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

DATA = os.path.join(HERE, "synthetic_measurements.csv")


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def run(*cmd):
    subprocess.run([sys.executable, *cmd], check=True, cwd=TOOL_DIR)


class Smoke(unittest.TestCase):
    def test_train_export_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tool = C.build_tool("gemm_tile_nn_features", tmp)
            model = os.path.join(tmp, "model.npz")
            run(
                "train.py",
                "--data",
                DATA,
                "--out",
                model,
                "--features-tool",
                tool,
                "--seeds",
                "2",
                "--epochs",
                "4",
                "--aug",
                "20",
                "--jobs",
                "2",
                "--threads",
                "1",
            )
            out = os.path.join(tmp, "runner")
            run("export.py", "headers", model, "--out-dir", out, "--min-rows", "5")
            exported = C.build_tool(
                "gemm_tile_nn_features",
                os.path.join(tmp, "exported"),
                overlay={
                    h: os.path.join(out, h)
                    for h in ("gemm_tile_nn_weights.hpp", "gemm_tile_nn_tiles.hpp")
                },
            )
            z = np.load(model)
            tools = C.Tools(features_tool=tool)

            # the device-fact inputs vary here, yet keep mu 0 / sd 1 in the npz and the header
            hw = C.fact_inputs([str(n) for n in z["names"]])
            self.assertTrue((~z["zero"][hw]).any())
            self.assertTrue((z["mu"][hw] == 0).all() and (z["sd"][hw] == 1).all())
            with open(os.path.join(out, "gemm_tile_nn_weights.hpp")) as f:
                text = f.read()
            for name, want in (("kMu", 0.0), ("kSd", 1.0)):
                vals = (
                    re.search(name + r"\[kNumFeatures\] = \{([^}]*)\}", text)
                    .group(1)
                    .split(",")
                )
                self.assertTrue(
                    all(
                        float(vals[i].strip().rstrip("f")) == want
                        for i in np.flatnonzero(hw)
                    )
                )

            # numpy forward == torch on training rows
            probe = pd.read_csv(pd.io.common.StringIO(str(z["probe_rows"])))
            roof, X = C.features(probe, tools)
            dl = (
                C.forward(z, C.standardise(X, z["mu"], z["sd"], z["zero"]))
                + np.log(roof)
                - z["probe_log"]
            )
            self.assertLess(np.abs(dl).max(), 1e-4)

            # unseen shapes x every tile, on the training device and on another one
            d = C.read_measured([DATA])
            tiles = sorted(d.tile.unique())
            rng = np.random.RandomState(0)
            rows = []
            for i in range(200):
                dev = (
                    d.iloc[0][C.FACTS].to_dict()
                    if i % 2
                    else dict(d.iloc[0][C.FACTS].to_dict(), xe_cores=24.0)
                )
                m, n, k = (
                    int(rng.randint(1, 16384)),
                    16 * int(rng.randint(1, 1024)),
                    32 * int(rng.randint(1, 512)),
                )
                rows += [
                    dict(
                        dtype=["bfloat16", "float8"][i % 2],
                        M=m,
                        N=n,
                        K=k,
                        tile=t,
                        g=i,
                        **dev,
                    )
                    for t in tiles
                ]
            q = pd.DataFrame(rows)
            q["py"] = C.predict_us(z, q, tools)
            q["cpp"] = C.predict_with_tool(q, exported)
            rel = np.abs(q.cpp / q.py - 1).max()
            same = (
                C.first_min(q, "py", "g").values == C.first_min(q, "cpp", "g").values
            ).mean()
            print(
                f"parity: {len(q)} rows, max rel diff {rel:.2e}, picks agree {100 * same:.1f}% of {q.g.nunique()}"
            )
            self.assertLess(rel, 1e-4)
            self.assertEqual(same, 1.0)
            tools.close()

    def test_finetune_from_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            features = C.build_tool("gemm_tile_nn_features", tmp)
            solver = C.build_tool("gemm_tile_solver_tool", tmp)
            tools = ["--features-tool", features, "--threads", "1"]
            model = os.path.join(tmp, "model.npz")
            run("train.py", "--data", DATA, "--out", model, *tools,
                "--seeds", "1", "--epochs", "2", "--aug", "20")  # fmt: skip
            out = os.path.join(tmp, "runner")
            run("export.py", "headers", model, "--out-dir", out, "--min-rows", "5")
            header = os.path.join(out, "gemm_tile_nn_weights.hpp")

            # the exported header reads back as the model it was written from
            z, h = np.load(model), C.read_model(header)
            self.assertEqual(h["model_id"], str(z["model_id"]))
            for key in ("mu", "sd", "W1", "b1", "W2", "b2", "W3", "b3"):
                np.testing.assert_allclose(h[key], z[key], rtol=1e-6, atol=1e-7)
            self.assertTrue((h["zero"] == z["zero"]).all())

            # fine-tune from the header alone: same inputs and scaling, a new model
            tuned = os.path.join(tmp, "tuned.npz")
            run("train.py", "--finetune", "--init", header, "--data", DATA,
                "--out", tuned, *tools, "--solver-tool", solver,
                "--epochs", "2", "--anchor", "20")  # fmt: skip
            t = np.load(tuned)
            self.assertEqual(str(t["base_model"]), h["model_id"])
            self.assertNotEqual(str(t["model_id"]), h["model_id"])
            self.assertTrue((t["mu"] == h["mu"]).all() and (t["sd"] == h["sd"]).all())
            out2 = os.path.join(tmp, "tuned_runner")
            run("export.py", "headers", tuned, "--out-dir", out2, "--min-rows", "5")
            header2 = os.path.join(out2, "gemm_tile_nn_weights.hpp")
            with open(header2) as f:
                self.assertIn(f"Fine-tuned from {h['model_id']}", f.read())

    def test_parse_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "a.in")
            lines = [
                collect.config_line("bfloat16", 64, 4096, 4096),
                collect.config_line("bfloat16", 64, 4096, 4096, "8x256x32x8x32"),
                collect.config_line("bfloat16", 64, 4096, 4096, "256x256x32x64x64"),
            ]
            write(cfg, "\n".join(lines) + "\n")
            head = "Benchmark Time_ms m n k avg_runtime_ms config"
            row = "GemmBF16_RRR/DenseGEMM/MNKL_64x4096x4096x1/iterations:5/manual_time 0.1 64 4.096k 4.096k {} {}"
            log = "\n".join(
                [
                    (
                        "[xe-gemm] tile-select device 0: xe_cores=16 eus_per_xe_core=8 llc_bytes=16777216 clock_mhz=2000 "
                        "memory_bytes=68719476736 memory_bus_bits=0 memory_clock_mhz=0"
                    ),
                    head,
                    row.format("8.76m", "GemmBF16_RRR_WG8x256x32_SG8x32x32"),
                    row.format("8.76m", "GemmBF16_RRR_WG8x256x32_SG8x32x32"),
                    row.format("0.0123", "GemmBF16_RRR_WG256x256x32_SG64x64x32"),
                ]
            )
            good, bad = os.path.join(tmp, "good.log"), os.path.join(tmp, "bad.log")
            write(good, log + "\n")
            write(bad, log + "\nERROR OCCURRED\n")
            csv = os.path.join(tmp, "m.csv")
            run(
                "collect.py",
                "parse",
                "--log",
                good,
                bad,
                "--config",
                cfg,
                cfg,
                "--out",
                csv,
            )
            m = pd.read_csv(csv)
            self.assertEqual(
                list(m.tile), ["8x256x32x8x32", "256x256x32x64x64"]
            )  # unpinned row and bad log out
            np.testing.assert_allclose(m.us, [8.76, 12.3])
            self.assertEqual(list(m.N), [4096, 4096])
            self.assertEqual(m.xe_cores.iloc[0], 16)


if __name__ == "__main__":
    unittest.main()
