# Depthwise causal conv1d atom benchmark

One executable, `cutlass_benchmarks_conv1d_atom_xe`, measures the CuTe conv1d atom
*on its own*: [`conv1d_atom_kernel.hpp`](conv1d_atom_kernel.hpp), block2D load/store
plus [`cute::conv1d_dw`](../../../include/cute/convolution/conv1d.hpp) over a flat,
padded `[tokens, channels]` surface. It includes no GDN code; the convolution is the
whole measurement.

## Build and run

```bash
ninja cutlass_benchmarks_conv1d_atom_xe
./benchmarks/atoms/conv1d/cutlass_benchmarks_conv1d_atom_xe \
  --config_file=../benchmarks/config_files/atoms/conv1d/cri/atom_bf16.in
```

CRI only. `cute::choose_xe_conv1d_impl` selects the Xe MAD path only under
`SYCL_INTEL_TARGET == 35` and falls back to the portable loop elsewhere, so
`benchmarks/atoms/CMakeLists.txt` gates the subdirectory on
`SYCL_TARGET_INTEL_GPU_CRI`.

| Config file | Rows | Notes |
| --- | --- | --- |
| `cri/atom_bf16.in` | 12 | the registered CTest: tile sweep (`pos_per_tile` 1/2/4/8, `blocks_per_sg=2`), seq_len and width scans, one-token sequences, silu off |

`--pos_per_tile=1 -> 8` at the same shape is what position tiling buys, which is why
the `--pos_per_tile=1` row is there.

## Config line

```
Conv1dConfig_BF16_FP32 [--bm_name=<name>]
            --batch=<B> --num_v_heads=<H> --num_k_heads=<G>
            --head_k_dim=<Dk> --head_v_dim=<Dv> --seq_len=<S>
            --conv_width=<W> [--pos_per_tile=<T>] [--blocks_per_sg=<N>]
            [--activation=<0|1>] [--inst_count=<N>] [--iterations=<N>] [--verify=<0|1>]
```

Shapes are spelled in GDN terms (batch / head counts / head dims / seq_len). They fold into the two numbers the kernel sees:

```
conv_dim   = num_k_heads * 2 * head_k_dim + num_v_heads * head_v_dim
num_tokens = batch * ceil(seq_len / 64) * 64
```

- `--conv_width` is 2, 4 or 8.
- `--pos_per_tile` (1/2/4/8) and `--blocks_per_sg` (1/2): 8 is the block2D **store**
  height limit and 2 channel blocks is the only way past 32 bf16 channels per subgroup
  (`Bits * Width <= 512`). An unsupported combination is rejected at parse time by
  `conv1d_atom_shape_ok`.
- `--activation` defaults to 1 (silu).
- `--inst_count` is an *input*: pass the `//.instCount` from the IGC dump for the
  kernel this row runs. Omitted, `instr_per_token` reports 0.
- `--iterations` defaults to `ITERATIONS` from [`../common.hpp`](../common.hpp) and
  must be `>= 1`. `--verify` checks iteration 0 only, against a host oracle.

A malformed or unsupported line is a registration failure and `conv1d_atom_main.cpp`
exits non-zero. It is never downgraded to a skip.

## Reading the counters

| Counter | Basis |
| --- | --- |
| `gflop` | `2 * num_tokens * conv_dim * W`, the convolution proper |
| `mbytes`, `avg_throughput`, `best_bandwidth` | the atom's compulsory traffic, the `W - 1` halo rows counted once |
| `conv_mbytes`, `conv_gbs` | conv channels read once and written once, taps read once: `(2*num_tokens + W) * conv_dim * sizeof(T)` |

All byte figures are on the compulsory basis (each line touched once), which is the
only basis on which a GB/s number can be compared against the DRAM peak; the halo
re-read is L2/L3 and is deliberately not counted.

`instr_per_token = inst_count * sg_launches / num_tokens`, with
`sg_launches = (conv_dim / (32 * blocks_per_sg)) * (num_tokens / pos_per_tile)`.

Timing: `GPU_Clock` with `UseManualTime()`, a 512 MiB read before every iteration
outside the timed sample (`cutlass::benchmark::clean_l2`: inputs evicted, L2 clean), a
trimmed mean (best and worst dropped), and a `timing_valid` counter that goes to 0 —
clearing the derived rates — if the mean falls under `kMinPlausibleMs = 1e-3`.

`GPU_Clock` sums the profiling intervals of the events registered in the
`EventManager` singleton, so **every launch must call
`EventManager::getInstance().addEvent(ev)`** — `compat::launch` returns the event but
does not register it. An unregistered submit reads exactly 0.0 ms and the row reports
`timing_valid=0`. `conv1d_atom_launch` registers.

## Correctness

The atom's coverage is in
[`test/unit/cute/intel_xe/conv1d_dw.cpp`](../../../test/unit/cute/intel_xe/conv1d_dw.cpp)
(widths 2/4/8, tile heights 1/4/8, the decode shape `PosPerTile=1`). `--verify` here
is a guard on the harness, not the correctness gate.

## The weight layout

`cute::conv1d_dw` needs all `W` taps of a channel in one lane's fragment, which a
channel-major `[conv_dim, conv_width]` surface cannot deliver from a block2D load, so
the benchmark generates the weights **tap-major** `[W, conv_dim]` on the host.
