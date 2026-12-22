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

  python3 evaluate.py model.npz --data heldout_sweep.csv [more.csv ...] [--heldout] [--cost-model]

Per group (one device, one run group, one shape) the model picks the tile with the smallest
predicted time among the measured tiles. regret = measured us of the pick / fastest measured us
of the group. Reported per dtype and overall: geomean regret %, top-1 % (the pick is the fastest),
within 2 % (regret <= 2 %, about the noise of a 5-iteration measurement).

--cost-model also scores the cost model's pick (the solver tool's `select` mode on the same
device facts) and the geomean speedup of the model's pick over it; --baseline-picks scores a
CSV of picks (dtype,M,N,K,tile) instead. A baseline pick that is not a measured tile of the group
drops the group from the comparison (reported).
--heldout keeps only the layers the model was not trained on (the npz's held-out layers).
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
        "--heldout", action="store_true", help="only the model's held-out layers"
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

    z = np.load(a.model)
    tools = C.Tools(a.features_tool, a.solver_tool)
    d = C.read_measured(a.data)
    d = d[d.us > 0].reset_index(drop=True)
    if a.heldout:
        layers = {str(x) for x in z["heldout_layers"]}
        d = d[
            (d.dtype + "," + d.N.astype(str) + "," + d.K.astype(str)).isin(layers)
        ].reset_index(drop=True)
    if not len(d):
        sys.exit("no rows to score")
    d["gid"] = d.groupby(C.GROUP, sort=True).ngroup()
    d["pred"] = C.predict_us(z, d, tools)
    model = d.loc[C.first_min(d, "pred", "gid").values, ["gid", "tile"]]
    res = {"model": regret_of(d, model)}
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
        sp = res[name].loc[both] / res["model"].loc[both]
        for dt, s in [("ALL", sp)] + [
            (k, sp[info.loc[sp.index].values == k]) for k in C.DTYPES
        ]:
            if len(s):
                rows.append(
                    {
                        "selector": f"model vs {name}",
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
            model_regret=res["model"].loc[model.gid].values
        )
        o = d.drop_duplicates("gid")[["gid"] + C.FACTS + ["run_group"] + C.SHAPE].merge(
            o, on="gid"
        )
        o.to_csv(a.out, index=False)
    tools.close()


if __name__ == "__main__":
    main()
