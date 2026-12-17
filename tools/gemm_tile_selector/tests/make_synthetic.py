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

"""Writes synthetic_measurements.csv for the host-only smoke test. Every number in it is made up:
the times come from the toy formula below on two invented devices, not from any measurement."""

import math
import os
import random
import zlib

DEVICE = {
    "xe_cores": 16,
    "eus_per_xe_core": 8,
    "llc_bytes": 16777216,
    "clock_mhz": 2000,
    "memory_bytes": 68719476736,
    "memory_bus_bits": 0,
    "memory_clock_mhz": 0,
}
# a second invented device for the toy_b groups, so the device-fact inputs vary over the training rows
DEVICE_B = dict(DEVICE, xe_cores=8, clock_mhz=1500)
TILES = [
    "8x256x32x8x32",
    "32x128x128x8x32",
    "256x256x32x64x64",
    "128x128x64x32x32",
    "16x64x256x8x16",
    "64x256x64x16x64",
]
DTYPES = {"bfloat16": 2, "float8": 1}  # element bytes
FLOPS_PER_US = {"bfloat16": 5e7, "float8": 1e8}
BYTES_PER_US = 4e5
SHAPES_PER_DTYPE = 40


def toy_us(dtype, m, n, k, tile, run_group, device):
    wm, wn, wk, sm, sn = map(int, tile.split("x"))
    tiles = math.ceil(m / wm) * math.ceil(n / wn)
    slots = device["xe_cores"] * max(1, 64 // ((wm // sm) * (wn // sn)))
    waves = math.ceil(tiles / slots)
    clock = device["clock_mhz"] / DEVICE["clock_mhz"]
    comp = (
        2.0
        * waves
        * slots
        * wm
        * wn
        * k
        / (FLOPS_PER_US[dtype] * clock)
        * (1.0 + 16.0 / wk)
    )
    mem = (
        (m * k + n * k) * DTYPES[dtype] * (1.0 + 0.5 * min(tiles, 8) / 8) / BYTES_PER_US
    )
    jitter = 1.0 + 0.02 * (
        (zlib.crc32(f"{dtype}{m}{n}{k}{tile}{run_group}".encode()) % 1000) / 1000 - 0.5
    )
    return (max(comp, mem) + 4.0) * jitter * (1.03 if run_group == "toy_b" else 1.0)


def main():
    rng = random.Random(7)
    lines = ["dtype,M,N,K,tile,us," + ",".join(DEVICE) + ",run_group"]
    for dtype in DTYPES:
        for i in range(SHAPES_PER_DTYPE):
            m = max(1, round(math.exp(rng.uniform(0, math.log(8192)))))
            n, k = 64 * rng.randint(4, 128), 64 * rng.randint(4, 128)
            group, device = ("toy_a", DEVICE) if i % 2 == 0 else ("toy_b", DEVICE_B)
            for t in TILES:
                us = toy_us(dtype, m, n, k, t, group, device)
                lines.append(
                    f"{dtype},{m},{n},{k},{t},{us:.4f},"
                    + ",".join(str(v) for v in device.values())
                    + f",{group}"
                )
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "synthetic_measurements.csv"
    )
    with open(path, "w") as f:
        f.write(
            "# Synthetic: times from a made-up formula (make_synthetic.py) on invented devices; not measurements.\n"
        )
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}: {len(lines) - 1} rows")


if __name__ == "__main__":
    main()
