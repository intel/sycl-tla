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

"""Train the learned tile selector on measured 00_gemm sweeps (collect.py parse) into an .npz for
export.py.

  python3 train.py --data sweep.csv [more.csv ...] --out model.npz

Model: pred_us = roofline_us * exp(net(features)), features from the C++ features tool (the
runner's gemm_tile_nn_features.hpp). The target is log(us / roofline); the loss is the per-row
squared log error plus a listwise softmax ranking loss over the tiles of each group (one device,
one run group, one shape; groups of fewer than 3 tiles are dropped). --seeds teacher nets are
distilled into one student net on the training rows plus --aug unmeasured shapes near them.

Hold-out is by layer and device, (device, dtype, N, K): a `heldout` column (1 = never fitted) if
the CSV has one, else --holdout percent of the layers by a hash of the layer (the same layers on
every device). The hold-out is per device: a layer held out on one device but trained on another
makes the first device's score optimistic, and the shipped model was held out per device.
Deterministic on CPU.

--finetune starts from a trained model instead (default: the weights in this tree) and trains
that one net on the new CSVs only, keeping its input standardisation. To keep what it learned
where the new data says nothing, each step also fits --anchor random shapes x every compiled
tile on every device of the data and of --anchor-devices, at the starting model's own
predictions. No earlier measurements are needed.
"""

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import multiprocessing
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collect
import common as C


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", nargs="+", required=True, help="measured CSVs")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument(
        "--features-tool",
        help="a built gemm_tile_nn_features (default: build it from this tree)",
    )
    ap.add_argument(
        "--holdout",
        type=float,
        default=20.0,
        help="percent of (dtype, N, K) layers held out (on every device) when the data has no heldout column",
    )
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--student-hidden", type=int, default=64)
    ap.add_argument(
        "--layers",
        type=int,
        default=2,
        choices=[2],
        help="hidden layers (the exporter and the C++ net take two)",
    )
    ap.add_argument("--epochs", type=int, help="default 300, fine-tuning 60")
    ap.add_argument("--lr", type=float, help="default 3e-3, fine-tuning 5e-4")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the ranking loss")
    ap.add_argument(
        "--tau", type=float, default=0.05, help="softmax temperature, log-time units"
    )
    ap.add_argument("--seeds", type=int, default=15, help="teacher nets")
    ap.add_argument(
        "--seed0",
        type=int,
        default=0,
        help="first teacher seed; the student's is 100 + seed0",
    )
    ap.add_argument(
        "--aug", type=int, default=3000, help="unmeasured shapes added for the student"
    )
    ap.add_argument(
        "--weight",
        nargs="*",
        default=[],
        metavar="GLOB=W",
        help="loss weight of the groups whose run_group matches GLOB (others 1)",
    )
    ap.add_argument(
        "--finetune",
        action="store_true",
        help="fine-tune --init on the new data instead of training from scratch",
    )
    ap.add_argument(
        "--init",
        default=C.WEIGHTS_HEADER,
        help="model to fine-tune: a train.py .npz or a gemm_tile_nn_weights.hpp (default: this tree's)",
    )
    ap.add_argument(
        "--anchor",
        type=int,
        default=3000,
        help="fine-tuning: random shapes held at the starting model's predictions",
    )
    ap.add_argument(
        "--anchor-devices",
        nargs="*",
        default=[],
        metavar="FACTS",
        help="fine-tuning: more devices to hold, one quoted 'xe_cores=.. eus_per_xe_core=.. ...' "
        "each (comma- or space-separated); list every device the model serves",
    )
    ap.add_argument(
        "--anchor-weight",
        type=float,
        default=1.0,
        help="fine-tuning: loss weight of an anchor group (a measured group is 1)",
    )
    ap.add_argument(
        "--solver-tool",
        help="a built gemm_tile_solver_tool, for the compiled tile lists (default: build it)",
    )
    ap.add_argument("--jobs", type=int, default=3, help="teachers trained at once")
    ap.add_argument("--threads", type=int, default=4, help="torch threads per net")
    a = ap.parse_args()
    if a.finetune:
        # fine-tuning trains the starting net itself: no teachers, no student, no augmentation
        fixed = ("hidden", "student_hidden", "seeds", "aug", "jobs")
        if changed := [k for k in fixed if getattr(a, k) != ap.get_default(k)]:
            ap.error(
                "--finetune ignores "
                + ", ".join("--" + k.replace("_", "-") for k in changed)
            )
    a.epochs = a.epochs or (60 if a.finetune else 300)
    a.lr = a.lr or (5e-4 if a.finetune else 3e-3)
    return a


def group_weight(run_groups, weights):
    out = np.ones(len(run_groups), np.float32)
    for i, rg in enumerate(run_groups):
        for glob, w in weights:
            if fnmatch.fnmatchcase(rg, glob):
                out[i] = w
                break
    return out


def layer_held_out(d, percent):
    """A hash of the layer alone: the same layers on every device, and a device added to the data
    later does not move the split of the others."""
    key = (d.dtype + "," + d.N.astype(str) + "," + d.K.astype(str)).values
    return np.array([zlib.crc32(k.encode()) % 10000 < percent * 100 for k in key])


def explicit_held_out(d):
    """The data's own heldout column. It is by (device, dtype, N, K), so one device can hold a
    layer out while another trains on it; the rows of one such key must agree, and a row without
    a flag (a CSV without the column) is refused."""
    if d.heldout.isna().any():
        sys.exit("some rows have no heldout flag: give every CSV the column, or none")
    mixed = d.groupby(C.holdout_keys(d)).heldout.nunique()
    mixed = mixed[mixed > 1]
    if len(mixed):
        sys.exit(
            f"heldout differs within a (device, dtype, N, K) layer: {', '.join(mixed.index[:5])}"
        )
    return (d.heldout == 1).values


def training_rows(args):
    """-> (training rows with a group id, held-out keys: C.holdout_keys of the held-out rows)."""
    d = C.read_measured(args.data)
    d = d[d.us > 0].reset_index(drop=True)
    held = explicit_held_out(d) if "heldout" in d else layer_held_out(d, args.holdout)
    held_keys = sorted(set(C.holdout_keys(d)[held]))
    d = d[~held].reset_index(drop=True)
    d["gid"] = d.groupby(C.GROUP, sort=True).ngroup()
    d = d[d.groupby("gid").gid.transform("size") >= 3].reset_index(
        drop=True
    )  # 1-2 tiles say little of the order
    d["gid"] = d.groupby(C.GROUP, sort=True).ngroup()
    if not len(d):
        sys.exit("no training rows left")
    return d, held_keys


def standardisation(X, names):
    """mu, sd, zero over the training rows. The device-fact inputs are fixed at mu 0 / sd 1
    (C.fact_inputs). An input constant over the training rows carries nothing learned: zeroed
    (mu 0, sd 1)."""
    hw = C.fact_inputs(names)
    X64 = X.astype(np.float64)
    mu, sd = X64.mean(0), X64.std(0)
    zero = sd < 1e-6
    sd = np.where(sd < 1e-2, 1.0, sd)
    fixed = hw | zero
    mu, sd = np.where(fixed, 0.0, mu), np.where(fixed, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32), zero


def make_batches(Xn, tgt, b, gid, gw):
    """Groups sorted by tile count, ~2048 rows per batch padded to the largest group."""
    groups = sorted(
        (np.asarray(v) for v in pd.Series(gid).groupby(gid).indices.values()), key=len
    )
    batches, cur, rows = [], [], 0

    def flush(cur):
        T, G = max(len(g) for g in cur), len(cur)
        Xp = np.zeros((G, T, Xn.shape[1]), np.float32)
        Yp, Bp = np.zeros((G, T), np.float32), np.zeros((G, T), np.float32)
        Mp = np.zeros((G, T), bool)
        Wp = np.array([gw[r[0]] for r in cur], np.float32)
        for gi, r in enumerate(cur):
            Xp[gi, : len(r)], Yp[gi, : len(r)], Bp[gi, : len(r)], Mp[gi, : len(r)] = (
                Xn[r],
                tgt[r],
                b[r],
                True,
            )
        return [Xp, Yp, Mp, Bp, Wp]

    for g in groups:
        if cur and (rows + len(g) > 2048 or len(cur) >= 256):
            batches.append(flush(cur))
            cur, rows = [], 0
        cur.append(g)
        rows += len(g)
    if cur:
        batches.append(flush(cur))
    return batches


def aug_rows(d, count):
    """count training groups with M, N, K each scaled by a random factor in [1/2, 2], x every
    tile of the dtype in d; they keep the source group's device and run group."""
    tiles = d.groupby("dtype").tile.unique()
    rng = np.random.RandomState(1)
    src = (
        d.drop_duplicates("gid")
        .sample(count, replace=True, random_state=1)
        .reset_index(drop=True)
    )
    for c in ("M", "N", "K"):
        src[c] = np.maximum(
            1, np.round(src[c] * np.exp(rng.uniform(-np.log(2), np.log(2), len(src))))
        ).astype(int)
    src["N"], src["K"] = np.maximum(src.N, 16), np.maximum(src.K, 16)
    src["ag"] = np.arange(len(src))
    return src.drop(columns="tile").merge(
        tiles.explode().rename("tile").reset_index(), on="dtype"
    )


def from_scratch(args, d, roof, X, tools, names, hp, weights):
    """Teachers on d, distilled into one student. -> (mu, sd, zero, student state, hidden)."""
    base = np.log(roof)
    mu, sd, zero = standardisation(X, names)
    Xn = C.standardise(X, mu, sd, zero)
    gw = group_weight(d.run_group.values, weights)
    # target: log(us / roofline)
    batches = make_batches(
        Xn, (np.log(d.us.values) - base).astype(np.float32), base, d.gid.values, gw
    )
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    # spawn, not fork: a forked torch whose thread pool has started can hang
    with concurrent.futures.ProcessPoolExecutor(
        min(args.jobs, len(seeds)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [pool.submit(C.train_net, batches, s, args.hidden, hp) for s in seeds]
        teachers = [
            C.state_net(j.result(), Xn.shape[1], args.hidden, args.layers) for j in jobs
        ]
    print(f"{len(teachers)} teachers trained", flush=True)

    XA, BA, GA, WA = Xn, base, d.gid.values, gw
    if args.aug:
        q = aug_rows(d, args.aug)
        qroof, qX = C.features(q, tools)
        XA = np.concatenate([Xn, C.standardise(qX, mu, sd, zero)])
        BA = np.concatenate([base, np.log(qroof)])
        GA = np.concatenate([d.gid.values, q.ag.values + d.gid.max() + 1])
        WA = np.concatenate([gw, group_weight(q.run_group.values, weights)])
    soft = np.mean([C.net_output(t, XA) for t in teachers], 0).astype(np.float32)
    state = C.train_net(
        make_batches(XA, soft, BA, GA, WA), 100 + args.seed0, args.student_hidden, hp
    )
    return mu, sd, zero, state, args.student_hidden


def anchor_rows(d, args, tools):
    """--anchor random shapes x every compiled tile of their dtype, on every device of d and of
    --anchor-devices; one group per (device, shape), run group "anchor"."""
    devices = d[C.FACTS].drop_duplicates()
    if args.anchor_devices:
        more = pd.DataFrame([C.parse_facts(t) for t in args.anchor_devices])
        devices = pd.concat([devices, more]).drop_duplicates()
    tiles = C.tile_lists(tools)
    shapes = pd.DataFrame(collect.random_shapes(args.anchor, 1 + args.seed0))
    tile_of = (
        pd.Series(tiles).explode().rename("tile").rename_axis("dtype").reset_index()
    )
    q = shapes.merge(tile_of, on="dtype")
    q = q[[collect.launchable(m, n, t) for m, n, t in zip(q.M, q.N, q.tile)]]
    q = q.merge(devices, how="cross")
    q["run_group"] = "anchor"
    return q.reset_index(drop=True)


def finetune(args, d, roof, X, tools, hp, weights):
    """The --init model's net trained further on d plus the anchor rows.
    -> (starting model, mu, sd, zero, student state, hidden)."""
    z0 = C.read_model(args.init)
    if int(z0["feature_set"]) != C.header_feature_set():
        sys.exit(
            f"{args.init}: feature set {int(z0['feature_set'])}, this tree's is "
            f"{C.header_feature_set()}; a feature change needs training from scratch"
        )
    if args.layers != 2:
        sys.exit("fine-tuning keeps the starting net's two hidden layers")
    hidden = z0["W1"].shape[1]
    mu, sd, zero = z0["mu"], z0["sd"], z0["zero"].copy()
    if args.anchor > 0:
        q = anchor_rows(d, args, tools)
        qroof, qX = C.features(q, tools)
    # A device fact the starting model never saw vary (zeroed) is an input again once the new
    # data varies it; its standardisation is fixed (mu 0 / sd 1), so its meaning is unchanged.
    seen = np.concatenate([X, qX]) if args.anchor > 0 else X
    names = C.feature_names(tools)
    opened = C.fact_inputs(names) & zero & (seen.astype(np.float64).std(0) >= 1e-6)
    if opened.any():
        print("device facts now inputs: " + ", ".join(np.array(names)[opened]), flush=True)
        zero &= ~opened
    base = np.log(roof)
    Xn = C.standardise(X, mu, sd, zero)
    y = (np.log(d.us.values) - base).astype(np.float32)
    gid, w = d.gid.values, group_weight(d.run_group.values, weights)
    if args.anchor > 0:
        qXn = C.standardise(qX, mu, sd, zero)
        print(
            f"anchor rows {len(q)} on {len(q[C.FACTS].drop_duplicates())} devices",
            flush=True,
        )
        Xn = np.concatenate([Xn, qXn])
        # The target is the starting model's own prediction, on its own inputs.
        q_target = C.forward(z0, C.standardise(qX, mu, sd, z0["zero"]))
        y = np.concatenate([y, q_target.astype(np.float32)])
        base = np.concatenate([base, np.log(qroof)])
        gid = np.concatenate(
            [gid, q.groupby(C.GROUP, sort=True).ngroup().values + gid.max() + 1]
        )
        w = np.concatenate([w, np.full(len(q), args.anchor_weight, np.float32)])
    batches = make_batches(Xn, y, base, gid, w)
    hp = dict(hp, weighted=hp["weighted"] or args.anchor_weight != 1.0)
    state = C.train_net(batches, 100 + args.seed0, hidden, hp, init=C.net_state(z0))
    return z0, mu, sd, zero, state, hidden


def main():
    args = parse_args()
    import torch

    torch.set_num_threads(args.threads)
    weights = [(g, float(w)) for g, w in (kv.rsplit("=", 1) for kv in args.weight)]
    hp = {
        "layers": args.layers,
        "epochs": args.epochs,
        "lr": args.lr,
        "wd": args.wd,
        "lam": args.lam,
        "tau": args.tau,
        "threads": args.threads,
        "weighted": bool(weights),
    }
    tools = C.Tools(features_tool=args.features_tool, solver_tool=args.solver_tool)
    d, held_keys = training_rows(args)
    print(
        f"training rows {len(d)}, groups {d.gid.nunique()}, held-out layers (per device) {len(held_keys)}",
        flush=True,
    )
    names = C.feature_names(tools)
    roof, X = C.features(d, tools)
    counts = d.groupby(["dtype", "tile"]).size()
    extra = {}
    if args.finetune:
        z0, mu, sd, zero, state, hidden = finetune(args, d, roof, X, tools, hp, weights)
        # the trained tiles: the starting model's and the new data's, rows added up
        start = pd.Series(
            z0["tile_rows"],
            index=pd.MultiIndex.from_arrays(
                [z0["tile_dtype"], z0["tile_name"]], names=counts.index.names
            ),
        )
        counts = start.add(counts, fill_value=0).astype(int)
        extra = {"base_model": str(z0["model_id"])}
    else:
        mu, sd, zero, state, hidden = from_scratch(
            args, d, roof, X, tools, names, hp, weights
        )
    student = C.state_net(state, len(names), hidden, args.layers)
    pred_log = C.net_output(student, C.standardise(X, mu, sd, zero)).astype(
        np.float64
    ) + np.log(roof)

    lin = [m for m in student if isinstance(m, torch.nn.Linear)]
    W = {f"W{i + 1}": lin[i].weight.detach().numpy()[None] for i in range(3)}
    B = {f"b{i + 1}": lin[i].bias.detach().numpy()[None] for i in range(3)}
    W["W3"], B["b3"] = W["W3"][:, 0, :], B["b3"][:, 0]
    blob = b"".join(
        a.astype(np.float32).tobytes() for a in (*W.values(), *B.values(), mu, sd)
    )
    model_id = f"mlp_sroofd_h{hidden}x1_{hashlib.sha1(blob).hexdigest()[:10]}"
    # a sample of the training rows with the torch prediction, for the numpy / C++ parity checks
    probe = (
        d[["dtype", "M", "N", "K", "tile"] + C.FACTS].iloc[:2000].to_csv(index=False)
    )
    np.savez(
        args.out,
        **W,
        **B,
        mu=mu,
        sd=sd,
        zero=zero,
        names=np.array(names),
        model_id=model_id,
        feature_set=C.header_feature_set(),
        probe_rows=probe,
        probe_log=pred_log[:2000],
        n_rows=len(d),
        n_groups=d.gid.nunique(),
        heldout_layers=np.array(held_keys),
        tile_dtype=np.array([k[0] for k in counts.index]),
        tile_name=np.array([k[1] for k in counts.index]),
        tile_rows=counts.values,
        args=json.dumps(vars(args)),
        **extra,
    )
    print(
        f"wrote {args.out}: {model_id}"
        + (f", fine-tuned from {extra['base_model']}" if extra else "")
    )
    tools.close()


if __name__ == "__main__":
    main()
