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

"""Score a trained model (train.py's .npz) on held-out every-tile sweeps.

  python3 evaluate.py model.npz --data heldout_sweep.csv [more.csv ...] [--heldout] [--cost-model | --hybrid]

Per group (one device, one run group, one shape) the model picks the tile with the smallest
predicted time among the measured tiles. regret = measured us of the pick / fastest measured us
of the group; a tile measured twice in a group counts once, the first row. Reported per dtype and
overall: geomean regret %, top-1 % (the pick is the fastest), within 2 % (regret <= 2 %, about the
noise of a 5-iteration measurement).

--cost-model also scores the cost model's pick (the solver tool's `select` mode on the same
device facts) and the geomean speedup of the model's pick over it; --baseline-picks scores a
CSV of picks (dtype,M,N,K,tile) instead. A baseline pick that is not a measured tile of the group
drops the group from the comparison (reported).
--hybrid scores the runtime's default policy next to the model alone and the cost model, on the
groups whose cost-model pick is a measured tile and, for a supported type, whose sweep holds every
compiled tile of the type (the runtime scores them all; the groups left out are counted) (all three
on the same groups): the model's pick,
unless the model predicts the cost model's pick within the margin of its own, or the problem is
narrow-N and the pick's tile is far wider than N (the cost model's pick runs then), or the type has a
tile the model has too few training rows for (the cost model picks the type). The margin and the
narrow-N gate come from the headers through the solver tool's `hybrid-gate` mode; --margin tries
another margin, --min-rows is export.py's. See hybrid_picks() for the rule. The hybrid beats the cost
model when its geomean regret is below the cost model's.
A group whose device reports no clock, no cache size or no core count is scored in no mode: the runtime
does not run the model there and the features tool refuses its rows. It is counted, and the --out CSV
lists it with no pick.
--heldout keeps only the rows the model was not trained on: the npz's held-out layers on the device
they were held out on (a layer trained on another device is not held out there, so that device's
score is optimistic). A model trained on
one device before the hold-out was by device lists layers alone: those count on every device.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def regret_of(d, picks):
    """picks: one tile per group (gid, tile) -> regret ratio per group."""
    t = picks.merge(d[["gid", "tile", "us"]], on=["gid", "tile"], how="left")
    t = t.dropna(subset=["us"]).drop_duplicates("gid")
    best = d.groupby("gid").us.min()
    return pd.Series(t.us.values / best.loc[t.gid].values, index=t.gid.values)


def hybrid_picks(d, cost, gate, supported):
    """The runtime hybrid's pick per group. d: the measured rows (gid, dtype, N, tile, pred = the
    model's predicted us); cost: (gid, tile), the cost model's pick, a measured tile of the group;
    gate: C.hybrid_gate(); supported: the dtypes whose every compiled tile the model was trained on.
    The rule is gemm_solver.hpp's kHybrid, in the order it composes: DeferWithinMargin, then
    NarrowNGate, then RouteBySupport (gemm_tile_solve.hpp); its constants are the gate's.
    -> (gid, tile) for the groups of cost."""
    best = d.loc[
        C.first_min(d, "pred", "gid").values, ["gid", "dtype", "N", "tile", "pred"]
    ]
    t = best.rename(columns={"tile": "model_tile", "pred": "model_pred"}).merge(
        cost.rename(columns={"tile": "cost_tile"}), on="gid"
    )
    cost_pred = d[["gid", "tile", "pred"]].rename(
        columns={"tile": "cost_tile", "pred": "cost_pred"}
    )
    t = t.merge(cost_pred, on=["gid", "cost_tile"])
    differs = t.cost_tile != t.model_tile
    defer = differs & (t.cost_pred <= (1.0 + gate["margin"]) * t.model_pred)
    pick = t.model_tile.where(~defer, t.cost_tile)
    wg_n = pick.str.split("x").str[1].astype(int)
    narrow = (t.N <= gate["narrow_max_n"]) & (wg_n >= gate["narrow_width_factor"] * t.N)
    pick = pick.where(~narrow, t.cost_tile)
    pick = pick.where(t.dtype.isin(supported), t.cost_tile)
    return pd.DataFrame({"gid": t.gid.values, "tile": pick.values})


def supported_dtypes(z, tools, min_rows):
    """The dtypes whose every compiled tile is a (type, tile) pair of model z with at least min_rows
    training rows: the learned solver supports a problem only then (LearnedTileSolver::unsupported,
    over the pairs export.py writes). A pair absent from the model never counts, whatever min_rows."""
    rows = {
        (str(dt), str(t)): int(n)
        for dt, t, n in zip(z["tile_dtype"], z["tile_name"], z["tile_rows"])
    }
    return {
        dt
        for dt, tiles in C.tile_lists(tools).items()
        if all((dt, t) in rows and rows[(dt, t)] >= min_rows for t in tiles)
    }


def incomplete_groups(d, supported, lists):
    """The gids of the groups of a supported type whose sweep lacks a compiled tile of the type. The
    runtime scores every compiled tile (LearnedTileSolver::solve), so a hybrid pick can only be
    scored where all of them were measured. d: the measured rows (gid, dtype, tile); supported:
    supported_dtypes(); lists: C.tile_lists()."""
    seen = d.groupby("gid").tile.agg(set)
    dtype = d.drop_duplicates("gid").set_index("gid").dtype
    return {
        gid
        for gid, tiles in seen.items()
        if dtype.loc[gid] in supported and not set(lists[dtype.loc[gid]]) <= tiles
    }


def unusable_groups(d):
    """The gids of the groups whose device the runtime does not run the learned model on: its
    tile_nn::usable() (gemm_tile_nn.hpp) needs both counts, a clock and a last-level cache size, and
    the cost model picks otherwise. The model cannot score such a device either (the features tool
    refuses its rows). d: the measured rows (gid and the device facts)."""
    first = d.drop_duplicates("gid").set_index("gid")
    ok = (
        (first.xe_cores > 0)
        & (first.eus_per_xe_core > 0)
        & (first.clock_mhz > 0)
        & (first.llc_bytes > 0)
    )
    return set(first.index[~ok])


def summary(r):
    return {
        "groups": len(r),
        "geo_regret_pct": 100 * (np.exp(np.log(r).mean()) - 1),
        "top1_pct": 100 * (r <= 1 + 1e-12).mean(),
        "within2_pct": 100 * (r <= 1.02).mean(),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("model")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument(
        "--heldout",
        action="store_true",
        help="only the rows held out of the model's training (per device)",
    )
    ap.add_argument(
        "--hybrid",
        action="store_true",
        help="also score the runtime hybrid (implies --cost-model's baseline)",
    )
    ap.add_argument(
        "--margin", type=float, help="the hybrid's margin (default: the header's)"
    )
    ap.add_argument(
        "--min-rows",
        type=int,
        default=C.DEFAULT_MIN_ROWS,
        help="training rows a (type, tile) pair needs to count as trained, as in export.py",
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--cost-model", action="store_true", help="compare with the cost model's pick"
    )
    g.add_argument(
        "--baseline-picks", help="compare with these picks (dtype,M,N,K,tile)"
    )
    ap.add_argument("--features-tool")
    ap.add_argument("--solver-tool")
    ap.add_argument("--out", help="write the per-group picks and regrets to this CSV")
    a = ap.parse_args()
    if a.hybrid and a.baseline_picks:
        ap.error("--hybrid scores against the cost model: not with --baseline-picks")
    if a.margin is not None and not a.hybrid:
        ap.error("--margin is the hybrid's: use it with --hybrid")
    a.cost_model = a.cost_model or a.hybrid

    z = np.load(a.model)
    tools = C.Tools(a.features_tool, a.solver_tool)
    d = C.read_measured(a.data)
    # one measurement per (group, tile), the first: repeated rows (logs parsed into one run group)
    # would repeat a tile in every join below, and the regret and the model's pick already take
    # the first
    d = d[d.us > 0].drop_duplicates(C.GROUP + ["tile"]).reset_index(drop=True)
    if a.heldout:
        d = d[C.heldout_mask(d, z["heldout_layers"])].reset_index(drop=True)
    if not len(d):
        sys.exit("no rows to score")
    d["gid"] = d.groupby(C.GROUP, sort=True).ngroup()
    # every group, for the --out CSV
    groups = d.drop_duplicates("gid")[["gid"] + C.FACTS + ["run_group"] + C.SHAPE]
    # the groups of a device the runtime does not run the model on are not scored
    unusable = unusable_groups(d)
    if unusable:
        d = d[~d.gid.isin(unusable)].reset_index(drop=True)
        if not len(d):
            sys.exit(
                "no group left to score: every device lacks a clock, a cache size or a core count, "
                "so the runtime does not run the model on it"
            )
        if not a.hybrid:
            print(
                f"{len(unusable)} groups on a device without a clock, a cache size or a core "
                "count are not scored: the runtime does not run the model there",
                file=sys.stderr,
            )
    d["pred"] = C.predict_us(z, d, tools)
    model = d.loc[C.first_min(d, "pred", "gid").values, ["gid", "tile"]]
    res = {"model": regret_of(d, model)}
    model_regret = res["model"]  # of every group, whatever the hybrid leaves out
    base = None
    if a.cost_model or a.baseline_picks:
        shapes = d.drop_duplicates("gid")[["gid"] + C.FACTS + C.SHAPE]
        if a.cost_model:
            base = C.cost_model_picks(shapes, tools)
            name = "cost model"
        else:
            base = shapes.merge(
                pd.read_csv(a.baseline_picks)[C.SHAPE + ["tile"]], on=C.SHAPE
            )
            name = "baseline"
        res[name] = regret_of(d, base[["gid", "tile"]])
        lost = len(shapes) - len(res[name])
        if lost:
            print(
                f"{lost} groups have no measured {name} pick: left out of the {name} rows",
                file=sys.stderr,
            )
        if a.hybrid:
            gate = C.hybrid_gate(tools)
            if a.margin is not None:
                gate["margin"] = a.margin
            supported = supported_dtypes(z, tools, a.min_rows)
            skipped = incomplete_groups(d, supported, C.tile_lists(tools))
            if d.gid.isin(skipped).all():
                sys.exit(
                    "no group left for the hybrid: every sweep lacks a compiled tile of its type"
                )
            hybrid = hybrid_picks(
                d[~d.gid.isin(skipped)],
                base.loc[~base.gid.isin(skipped), ["gid", "tile"]],
                gate,
                supported,
            )
            res["hybrid"] = regret_of(d, hybrid)
            # one set of groups for all three, so the rows compare
            common = res["hybrid"].index
            res = {k: v.loc[v.index.intersection(common)] for k, v in res.items()}
            print(
                f"hybrid: margin {gate['margin']:g}, narrow-N gate N <= {gate['narrow_max_n']:g} and "
                f"WG_N >= {gate['narrow_width_factor']:g} N; the cost model alone picks the types "
                f"{sorted(set(C.DTYPES) - supported) or 'none'}; {len(common)} groups scored"
            )
            print(
                f"hybrid: {len(skipped)} groups of a supported type left out: their sweep lacks a "
                "compiled tile of the type, which the runtime scores"
            )
            print(
                f"hybrid: {len(unusable)} groups left out: their device reports no clock, no cache "
                "size or no core count, so the runtime does not run the model there"
            )
    info = d.drop_duplicates("gid").set_index("gid").dtype
    rows = []
    for who, r in res.items():
        for dt, rr in [("ALL", r)] + [
            (k, r[info.loc[r.index].values == k]) for k in C.DTYPES
        ]:
            if len(rr):
                rows.append(dict(selector=who, dtype=dt, **summary(rr.values)))
    if base is not None:
        both = res["model"].index.intersection(res[name].index)
        vs = [("model", name)] + (
            [("hybrid", name), ("hybrid", "model")] if a.hybrid else []
        )
        for who, over in vs:
            sp = res[over].loc[both] / res[who].loc[both]
            for dt, s in [("ALL", sp)] + [
                (k, sp[info.loc[sp.index].values == k]) for k in C.DTYPES
            ]:
                if len(s):
                    rows.append(
                        {
                            "selector": f"{who} vs {over}",
                            "dtype": dt,
                            "groups": len(s),
                            "speedup_pct": 100 * (np.exp(np.log(s.values).mean()) - 1),
                        }
                    )
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"model {z['model_id']}: {d.gid.nunique()} groups, {len(d)} rows")
    print(out.round(2).to_string(index=False))
    if a.out:
        o = model.rename(columns={"tile": "model_tile"}).assign(
            model_regret=model_regret.reindex(model.gid).values
        )
        if a.hybrid:
            # a group the hybrid leaves out keeps its model pick and regret; its cost model and
            # hybrid columns are empty
            o = o.merge(
                base[["gid", "tile"]].rename(columns={"tile": "cost_tile"}),
                on="gid",
                how="left",
            ).merge(
                hybrid.rename(columns={"tile": "hybrid_tile"}), on="gid", how="left"
            )
            for who in ("cost model", "hybrid"):
                o[who.replace(" model", "") + "_regret"] = (
                    res[who].reindex(o.gid).values
                )
        o = groups.merge(o, on="gid", how="left")
        o.to_csv(a.out, index=False)
    tools.close()


if __name__ == "__main__":
    main()
