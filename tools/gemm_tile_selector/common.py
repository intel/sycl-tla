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

"""Shared by collect.py, train.py, export.py and evaluate.py: the measured-CSV schema, the C++ host
tools (features and tile lists come only from them), and the float32 forward pass of the model."""

import concurrent.futures
import io
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(os.path.dirname(HERE))
GEMM = os.path.join(TREE, "applications", "gemm")

# The device facts the benchmark reports, in the order of tile_solver::DeviceFacts.
FACTS = [
    "xe_cores",
    "eus_per_xe_core",
    "llc_bytes",
    "clock_mhz",
    "memory_bytes",
    "memory_bus_bits",
    "memory_clock_mhz",
    "dpas_rate",
]
# The facts the cost model's host tool takes (its flags): two devices that agree on these get the
# same cost-model pick. dpas_rate carries the device class.
DEVICE_KEY = FACTS[:3] + ["dpas_rate"]
SHAPE = ["dtype", "M", "N", "K"]
MEASURED = SHAPE + ["tile", "us"] + FACTS + ["run_group"]
# Rows of one group are ranked against each other: one device, one run, one shape.
GROUP = FACTS + ["run_group"] + SHAPE

# tile_solver::kDtypeNames order (the model's one-hot order) and the gemm type of each.
DTYPES = [
    "bfloat16",
    "float16",
    "float32",
    "tfloat32",
    "float8",
    "mxfloat8",
    "mxfloat4",
    "float8e5m2",
    "mxfloat8e5m2",
    "mxfloat8ssa",
    "mxfloat4ssa",
    "mxfloat8e5m2ssa",
]
GEMM_TYPES = [
    "GemmBF16_RRR",
    "GemmFP16_RRR",
    "GemmFP32_RRR",
    "GemmTF32_RRR",
    "GemmE4M3_RRR",
    "GemmMxE4M3_RRR",
    "GemmMxE2M1_RCR",
    "GemmE5M2_RRR",
    "GemmMxE5M2_RRR",
    "GemmMxE4M3ScalarScaleA_RRR",
    "GemmMxE2M1ScalarScaleA_RCR",
    "GemmMxE5M2ScalarScaleA_RRR",
]
TYPE_TO_DTYPE = dict(zip(GEMM_TYPES, DTYPES))


def read_measured(paths):
    """One or more measured CSVs -> one frame; extra columns (heldout, ...) are kept."""
    frames = [pd.read_csv(p, low_memory=False, comment="#") for p in paths]
    d = pd.concat(frames, ignore_index=True)
    missing = [c for c in MEASURED if c not in d]
    if missing:
        raise SystemExit(f"measured CSV lacks columns {missing}")
    d["run_group"] = d.run_group.astype(str)
    for c in FACTS:
        d[c] = d[c].astype(float)
    return d


def device_identity(d):
    """The FACTS of each row of d as one device is told apart in the hold-out: a dpas_rate of 0 (the
    run did not report it) is the 1 the C++ reads, so a card recorded with 0 and later with 1 is
    one device."""
    dev = d[FACTS].copy()
    dev["dpas_rate"] = dev.dpas_rate.where(dev.dpas_rate != 0, 1.0)
    return dev


def holdout_keys(d):
    """The hold-out key of each row of d: 'dtype,N,K,<the FACTS values>', a layer on one device (see
    device_identity()). A layer is held out per device (a card of one device can be held out while
    another trains on the same layer), as the shipped model's was."""
    facts = device_identity(d)
    dev = facts.groupby(FACTS, sort=False).ngroup()
    first = facts.loc[~dev.duplicated()]
    text = pd.Series(
        [",".join(f"{v:.17g}" for v in r) for r in first.values], index=dev[first.index]
    )
    return d.dtype + "," + d.N.astype(str) + "," + d.K.astype(str) + "," + dev.map(text)


def heldout_mask(d, entries):
    """Rows of d whose key is among the held-out `entries` of a model (the npz's heldout_layers).
    An entry of only 'dtype,N,K' is from a model trained on a single device: it names the layer on
    every device. An entry that records a dpas_rate of 0 names the device with a rate of 1."""
    entries = [str(e) for e in entries]
    entries = [
        e[:-1] + "1" if e.count(",") == len(FACTS) + 2 and e.endswith(",0") else e
        for e in entries
    ]
    layers = {e for e in entries if e.count(",") == 2}
    keys = holdout_keys(d)
    return (
        keys.isin(entries) | (keys.str.rsplit(",", n=len(FACTS)).str[0].isin(layers))
    ).values


def parse_facts(text):
    """'xe_cores=.. eus_per_xe_core=.. ...' (comma- or space-separated) -> dict over FACTS
    (unlisted = 0, not reported)."""
    out = dict.fromkeys(FACTS, 0.0)
    for kv in filter(None, re.split(r"[,\s]+", text)):
        k, v = kv.split("=")
        if k not in out:
            raise SystemExit(f"unknown device fact {k!r}; known: {', '.join(FACTS)}")
        out[k] = float(v)
    return out


# ------------------------------------------------------------------ host tools


def build_tool(name, out_dir, overlay=None):
    """Compiles applications/gemm/tools/<name>.cpp into out_dir/<name>. overlay = {runner header
    file name: path}: build against those headers instead of the tree's (an exported model)."""
    src_root = GEMM
    if overlay:
        src_root = os.path.join(out_dir, "src")
        shutil.copytree(
            os.path.join(GEMM, "runner"),
            os.path.join(src_root, "runner"),
            dirs_exist_ok=True,
        )
        os.makedirs(os.path.join(src_root, "tools"), exist_ok=True)
        shutil.copy(
            os.path.join(GEMM, "tools", name + ".cpp"), os.path.join(src_root, "tools")
        )
        for header, path in overlay.items():
            shutil.copy(path, os.path.join(src_root, "runner", header))
    exe = os.path.join(out_dir, name)
    # the scripts read features, tile lists and cost-model picks only, so a new feature set builds before its weights
    cmd = [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O2",
        "-DCUTLASS_GEMM_TILE_NN_TRAINING_TOOLS",
        "-o",
        exe,
        os.path.join(src_root, "tools", name + ".cpp"),
    ]
    subprocess.run(cmd, check=True)
    return exe


class Tools:
    """The features tool and the solver tool, built on first use into a temp dir unless given."""

    def __init__(self, features_tool=None, solver_tool=None):
        self._paths = {
            "gemm_tile_nn_features": features_tool,
            "gemm_tile_solver_tool": solver_tool,
        }
        self._tmp = None

    def path(self, name):
        if not self._paths[name]:
            if self._tmp is None:
                self._tmp = tempfile.mkdtemp(prefix="gemm_tile_selector_")
            self._paths[name] = build_tool(name, self._tmp)
        return self._paths[name]

    def close(self):
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)


def _tool_input(df):
    cols = [
        df[c].astype(str) if c in ("dtype", "tile") else df[c]
        for c in ["dtype", "M", "N", "K", "tile"] + FACTS
    ]
    frame = pd.concat(cols, axis=1)
    for c in ("M", "N", "K", "xe_cores", "eus_per_xe_core"):
        frame[c] = frame[c].astype(np.int64)
    return frame.to_csv(header=False, index=False)


def _run(exe, mode, text):
    r = subprocess.run(
        [exe, mode], check=False, input=text, capture_output=True, text=True
    )
    if r.returncode != 0:
        raise SystemExit(f"{exe} {mode}: {r.stderr.strip()}")
    return r.stdout


def feature_names(tools):
    return _run(tools.path("gemm_tile_nn_features"), "names", "").strip().split(",")[1:]


def features(df, tools, jobs=None):
    """(roofline us, float64 feature matrix) for df's dtype, M, N, K, tile and FACTS columns."""
    key = ["dtype", "M", "N", "K", "tile"] + FACTS
    u = df[key].drop_duplicates().reset_index(drop=True)
    unknown = set(u.dtype) - set(DTYPES)
    if unknown:
        raise SystemExit(
            f"unknown dtypes {sorted(unknown)}"
        )  # the tool would skip them as header lines
    exe = tools.path("gemm_tile_nn_features")
    chunks = np.array_split(
        np.arange(len(u)), max(1, min(jobs or os.cpu_count() or 1, len(u) // 2000 + 1))
    )
    with concurrent.futures.ThreadPoolExecutor(len(chunks)) as pool:
        outs = list(
            pool.map(lambda c: _run(exe, "features", _tool_input(u.iloc[c])), chunks)
        )
    vals = np.concatenate(
        [
            pd.read_csv(io.StringIO(o), header=None, dtype=np.float64).values
            for o in outs
            if o
        ]
    )
    if len(vals) != len(u):
        raise SystemExit(f"features tool returned {len(vals)} rows for {len(u)}")
    idx = df[key].merge(u.reset_index(), on=key, how="left")["index"].values
    return vals[idx, 0], vals[idx, 1:]


def predict_with_tool(df, exe):
    """The C++ model's predicted us per row (the tool's `predict` mode, built-in weights of exe)."""
    return pd.read_csv(
        io.StringIO(_run(exe, "predict", _tool_input(df))), header=None
    ).values[:, 0]


def tile_lists(tools):
    """{dtype: [tile, ...]} in the order of the compiled lists (the solver tool's `list` mode)."""
    out = {}
    for line in _run(tools.path("gemm_tile_solver_tool"), "list", "").split():
        dtype, tile = line.split(",")
        out.setdefault(dtype, []).append(tile)
    return out


def hybrid_gate(tools):
    """The constants of the runtime's hybrid (the solver tool's `hybrid-gate` mode, from
    gemm_solver.hpp): margin = how close, relative, the learned model must predict the cost model's
    pick to its own pick for the cost model's pick to run; narrow_max_n and narrow_width_factor =
    the narrow-N gate (N <= narrow_max_n and a pick with WG_N >= narrow_width_factor * N runs the
    cost model's pick instead)."""
    g = pd.read_csv(
        io.StringIO(_run(tools.path("gemm_tile_solver_tool"), "hybrid-gate", ""))
    )
    return {k: float(v) for k, v in g.iloc[0].items()}


def cost_model_picks(shapes, tools):
    """The cost model's tile per (FACTS, dtype, M, N, K) row of shapes (solver tool `select`), as the
    runtime picks on each device: the tool is given the facts the cost model reads, and the DPAS
    rate the run reported, from which the tool derives the device's class (the class is the tool's
    to decide, not this script's)."""
    exe = tools.path("gemm_tile_solver_tool")
    out = []
    for facts, g in shapes.groupby(DEVICE_KEY):
        flags = [
            "--xe-cores",
            str(int(facts[0])),
            "--eus-per-xe-core",
            str(int(facts[1])),
        ]
        if facts[2] > 0:
            flags += ["--llc-bytes", str(int(facts[2]))]
        if facts[3] > 0:  # 0 = the run did not report it
            flags += ["--dpas-rate", f"{facts[3]:g}"]
        with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
            g[SHAPE].drop_duplicates().to_csv(f, index=False)
            f.flush()
            r = subprocess.run(
                [exe, *flags, "select", f.name],
                capture_output=True,
                text=True,
                check=True,
            )
        p = pd.read_csv(io.StringIO(r.stdout))[SHAPE + ["tile"]]
        out.append(g.drop(columns=[c for c in ["tile"] if c in g]).merge(p, on=SHAPE))
    return pd.concat(out, ignore_index=True)


def header_feature_set():
    with open(os.path.join(GEMM, "runner", "gemm_tile_nn_features.hpp")) as f:
        text = f.read()
    return int(re.search(r"kFeatureSet\s*=\s*(\d+)", text).group(1))


WEIGHTS_HEADER = os.path.join(GEMM, "runner", "gemm_tile_nn_weights.hpp")
TILES_HEADER = os.path.join(GEMM, "runner", "gemm_tile_nn_tiles.hpp")


# The default of export.py --min-rows and evaluate.py --min-rows: training rows a (type, tile) pair
# needs for the learned solver to support it.
DEFAULT_MIN_ROWS = 20

# The row count read_model() gives each tile of a weights header: above any --min-rows.
TRAINED_IN_HEADER = 1 << 40


def read_model(path):
    """A model as the dict train.py saves: its .npz, or the gemm_tile_nn_weights.hpp export.py
    wrote from it (with gemm_tile_nn_tiles.hpp beside it for the trained tiles)."""
    if path.endswith(".npz"):
        return dict(np.load(path))
    with open(path) as f:
        text = f.read()

    def values(name):
        return re.search(rf"\b{name}\[[^=]*=\s*(\{{.*?\}});", text, re.DOTALL).group(1)

    def floats(name):
        return np.array(re.findall(r"-?[0-9.]+e[+-][0-9]+", values(name)), np.float32)

    nets = int(re.search(r"kNets = (\d+)", text).group(1))
    hidden = int(re.search(r"kHidden = (\d+)", text).group(1))
    mu = floats("kMu")
    z = {
        "model_id": re.search(r'kModelId = "(\w+)"', text).group(1),
        "feature_set": int(re.search(r"kWeightsFeatureSet = (\d+)", text).group(1)),
        "mu": mu,
        "sd": floats("kSd"),
        "zero": np.array(re.findall(r"true|false", values("kZero"))) == "true",
        "W1": floats("kW1T").reshape(nets, len(mu), hidden).transpose(0, 2, 1).copy(),
        "b1": floats("kB1").reshape(nets, hidden),
        "W2": floats("kW2T").reshape(nets, hidden, hidden).transpose(0, 2, 1).copy(),
        "b2": floats("kB2").reshape(nets, hidden),
        "W3": floats("kW3").reshape(nets, hidden),
        "b3": floats("kB3").reshape(nets),
    }
    tiles = os.path.join(os.path.dirname(path), os.path.basename(TILES_HEADER))
    with open(tiles) as f:
        rows = re.findall(
            r"\{(\d+) /\* \w+ \*/, (\d+), (\d+), (\d+), (\d+), (\d+), \d+\}",
            f.read(),
        )
    z["tile_dtype"] = np.array([DTYPES[int(r[0])] for r in rows])
    z["tile_name"] = np.array(["x".join(r[1:6]) for r in rows])
    # The header lists the trained tiles, not their row counts: each one counts as trained.
    z["tile_rows"] = np.full(len(rows), TRAINED_IN_HEADER, np.int64)
    return z


def net_state(z):
    """The torch state_dict (numpy arrays) of the one net of model z, for train_net(init=)."""
    if z["W1"].shape[0] != 1:
        raise SystemExit(
            f"{z['model_id']}: {z['W1'].shape[0]} nets; only a one-net model fine-tunes"
        )
    return {
        "0.weight": z["W1"][0],
        "0.bias": z["b1"][0],
        "2.weight": z["W2"][0],
        "2.bias": z["b2"][0],
        "4.weight": z["W3"][0][None],
        "4.bias": np.atleast_1d(z["b3"][0]),
    }


# ------------------------------------------------------------------ the model


def fact_inputs(names):
    """Mask of the inputs that are a device fact alone (hw_<fact>). Their standardisation is fixed
    at mu 0 / sd 1, never fitted, so the weights header carries no device number."""
    mask = np.array([n in {"hw_" + f for f in FACTS} for n in names])
    if mask.sum() != len(FACTS):
        raise SystemExit(
            f"expected {len(FACTS)} hw_<fact> inputs in the feature names, found {mask.sum()}"
        )
    return mask


def standardise(X, mu, sd, zero):
    """The C++ predict_us() input: float32 (x - mu) / sd, zeroed features 0."""
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)
    Xn[:, zero] = 0.0
    return Xn


def forward(z, Xn):
    """float32 net output (mean over the nets) of npz z for standardised inputs."""
    silu = lambda x: x / (np.float32(1) + np.exp(-x))
    out = 0
    for e in range(z["W1"].shape[0]):
        h = silu(Xn @ z["W1"][e].T + z["b1"][e])
        h = silu(h @ z["W2"][e].T + z["b2"][e])
        out = out + h @ z["W3"][e] + z["b3"][e]
    return out / z["W1"].shape[0]


def predict_us(z, df, tools):
    """Predicted us per row of df by the model in npz z (features from the C++ tool)."""
    roof, X = features(df, tools)
    if feature_names(tools) != list(z["names"]):
        raise SystemExit(
            "the features tool's feature names differ from the model's: retrain"
        )
    return roof * np.exp(
        forward(z, standardise(X, z["mu"], z["sd"], z["zero"])).astype(np.float64)
    )


def new_net(fin, hidden, layers):
    import torch

    mods = []
    for _ in range(layers):
        mods += [torch.nn.Linear(fin, hidden), torch.nn.SiLU()]
        fin = hidden
    net = torch.nn.Sequential(*mods, torch.nn.Linear(fin, 1))
    torch.nn.init.zeros_(net[-1].weight)  # start at the roofline
    torch.nn.init.zeros_(net[-1].bias)
    return net


def state_net(state, fin, hidden, layers):
    """The eval-mode net of a train_net() state_dict."""
    net = new_net(fin, hidden, layers)
    net.load_state_dict(state)
    return net.eval()


def net_output(net, Xn):
    """float32 output of a torch net for standardised numpy inputs."""
    import torch

    with torch.no_grad():
        return net(torch.from_numpy(Xn)).squeeze(-1).numpy()


def train_net(batches, seed, hidden, hp, init=None):
    """One net on padded batches [(X, target, mask, log roofline, group weight) numpy arrays];
    hp = layers, epochs, lr, wd, lam, tau, threads, weighted. init = a net_state() to start from
    (fine-tuning), else a fresh net. Returns its state_dict. Top-level and numpy-only arguments so it
    runs in a spawned worker."""
    import torch

    torch.set_num_threads(hp["threads"])
    # A batch whose groups all weigh 0 (--weight GLOB=0, --anchor-weight 0) has no loss to fit.
    if hp["weighted"]:
        batches = [b for b in batches if b[4].sum() > 0]
    if not batches:
        raise ValueError("every training batch has zero total group weight")
    batches = [[torch.from_numpy(a) for a in b] for b in batches]
    torch.manual_seed(seed)
    net = new_net(batches[0][0].shape[-1], hidden, hp["layers"])
    if init is not None:
        net.load_state_dict(
            {k: torch.from_numpy(np.asarray(v)) for k, v in init.items()}
        )
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, hp["epochs"])
    weighted, lam, tau = hp["weighted"], hp["lam"], hp["tau"]
    for _ in range(hp["epochs"]):
        for bi in torch.randperm(len(batches)).tolist():
            x, yt, mk, bb, gw = batches[bi]
            out = net(x).squeeze(-1)
            cnt = mk.sum(1).clamp(min=1)
            mse = (((out - yt) ** 2) * mk).sum(1) / cnt
            loss = (mse * gw).sum() / gw.sum() if weighted else mse.mean()
            if lam > 0:
                # rank real log times (residual + roofline)
                lt, lp = yt + bb, out + bb
                neg = torch.finfo(lt.dtype).min / 4
                tq = torch.softmax(torch.where(mk, -lt / tau, neg), 1)
                lq = torch.log_softmax(torch.where(mk, -lp / tau, neg), 1)
                ce = -(tq * lq * mk).sum(1)
                multi = (cnt > 1).float() * (gw if weighted else 1.0)
                loss = loss + lam * (ce * multi).sum() / multi.sum().clamp(
                    min=1e-6 if weighted else 1
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return net.eval().state_dict()


def first_min(df, col, by):
    """Row index of the smallest `col` per group, the first on ties (the C++ argmin)."""
    return df.groupby(by, sort=False)[col].idxmin()
