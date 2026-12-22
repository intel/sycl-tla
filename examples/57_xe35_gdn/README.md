# 57_xe35_gdn: vendored GDN kernels, every instance tested

GDN (Gated DeltaNet) is developed, tested and benchmarked outside this repository.
This example keeps a copy of those kernels here so every CuTe / CUTLASS API change is
tested against them, for correctness and for perf. It is not the
product kernel; applications call GDN through the source library.

| Target | What it runs |
|---|---|
| `57_xe35_gdn_prefill_bfloat16` | Chunkwise prefill (`chunk_gated_delta_rule_launch`) |
| `57_xe35_gdn_prefill_conv_bfloat16` | Chunkwise prefill with the causal conv1d front-end (`chunk_gdn_with_conv_launch`, `chunk_causal_conv1d_launch`), the conv as its own launches or inside the chunk kernels |
| `57_xe35_gdn_decode_bfloat16` | Decode and multi-token (MTP) decode (`recurrent_gated_delta_rule_launch`, `recurrent_gated_delta_rule_mtp_launch`) |
| `57_xe35_gdn_decode_conv_bfloat16` | The decode-side causal conv1d: one-token update and MTP (`causal_conv1d_update_launch`, `causal_conv1d_mtp_launch`) |

All take bf16 activations. With no shape on the command line each driver runs its
coverage suite: one verified launch per case, the cases chosen so that together they
launch every kernel instance these headers build (580 on CRI), in the
argument forms the launchers accept (gate forms and layouts, padded and packed inputs,
varlen batches with empty and partial sequences, initial-state and slot options,
intermediate states, the launchers' rejections of invalid problems). Every output a
launch writes is checked against an fp32 host reference, and every slot or row it must
not touch is checked unchanged.

## Running

```
$ ninja 57_xe35_gdn_prefill_bfloat16 57_xe35_gdn_prefill_conv_bfloat16 \
    57_xe35_gdn_decode_bfloat16 57_xe35_gdn_decode_conv_bfloat16
$ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_bfloat16                 # coverage suite, verified
$ ./examples/57_xe35_gdn/57_xe35_gdn_prefill_bfloat16 --batch=1 --num_v_heads=32 \
    --num_k_heads=16 --seq_len=4096 --verify=0 --warmup=2 --iterations=100
$ ./examples/57_xe35_gdn/57_xe35_gdn_decode_bfloat16 --batch=256 --num_v_heads=128 --num_k_heads=16
$ ./examples/57_xe35_gdn/57_xe35_gdn_decode_bfloat16 --batch=32 --num_v_heads=32 --num_k_heads=16 \
    --num_spec_tokens=4                                                  # MTP
```

A shape on the command line runs one problem the way the production ops do: inputs packed
at real token rows, raw token-major gates, q/k L2-normalized in the kernel. `--help`
lists each driver's own flags. The two conv drivers take `--suite=sim` for a short list of
small cases.

The targets define `XPU_ENABLED_XE3P=1`, as the source library's build does: the kernels pick
their Xe3p code paths (including the 512-GRF requests) on that macro.

The kernels request 512 GRF with `maximum_registers<512>`; no `IGC_ExtraOCLOptions` setting is
needed. Each driver's `<driver>_tu_*.cpp`
files split its kernel instantiations over translation units so they compile in
parallel; the chunk kernels both prefill drivers launch compile once, in
`xe35_gdn_prefill_chunk_kernels.cpp`.

`--verify=1` checks one launch against the fp32 references (the recurrence in
`xe35_gdn_example_common.hpp`, the conv in `xe35_gdn_conv_reference.hpp` and
`xe35_gdn_decode_conv_reference.hpp`). Timing runs `--warmup` untimed launches, then one
span over `--iterations` back-to-back launches, and prints
`Performance: <GB/s>, <TFlop/s>, <ms>`. The flop and byte counts are nominal
models (`prefill_flops` / `prefill_bytes` in `xe35_gdn_prefill.cpp`, the `flops` /
`bytes` lines of `run_case` in `xe35_gdn_decode.cpp`), for tracking, not utilization.
Inputs stay warm in L2 across launches.

## Tests

- The ctests of the four targets are the example's unit test. On CRI hardware they run
  the coverage suites (each well under a minute).
- For perf, run a driver with a shape on the command line and `--verify=0` (see Running).

## Source

`vendor/` holds the source library's kernel headers, in its directory layout, so their
includes resolve as they do there:

| Here | Kernels |
|---|---|
| `vendor/gdn/kernels/gdn_attention/*.hpp` | chunk prefill, conv front-end, decode-side conv |
| `vendor/gdn/kernels/gdn_decode/*.hpp` | decode and MTP |
| `vendor/causal_conv1d/kernels/*.hpp` | conv helpers the conv front-end includes |

The copy matches one source commit plus the local changes below; the commit hash is in
the git history of this directory.

**Local changes** (one line each: file, what, why):

- All headers: the code is in the top-level namespaces `gdn` and `causal_conv1d`, without
  the source library's outer namespace, so the example names only the kernels.
- `gdn_attention/xe35_causal_conv1d_update{,_kernels}.hpp`, `xe35_chunk_causal_conv1d{,_kernels}.hpp`,
  `xe35_chunk_gated_delta_rule.hpp`: the license header carries the full Intel BSD-3 text,
  disclaimer included, which the source copy leaves out.
- `gdn_attention/xe35_chunk_causal_conv1d_kernels.hpp`: `launch_stage_conv_tiled_by_width`
  builds the width-8 conv only without the fused norm, because `conv_tiled_validate`
  rejects the fused norm at width 8 and nothing can launch those two instances. If that
  dispatch is ever reached with the fused norm, it throws `std::logic_error` instead of
  leaving q/k/v unwritten.
- `xe35_grf_request.hpp` (new) and every header that sets a kernel's GRF size: the size is
  requested through `xe35_grf::request<N>()`, which gives `maximum_registers<512>` for 512 and
  `grf_size<N>` otherwise, because DPC++ drops `grf_size<512>` in ahead-of-time builds.

A change to CuTe / CUTLASS that breaks these kernels is fixed here, in the copy, and
listed above.

## Refreshing from the source

There is no fixed schedule; refresh when the source GDN code reaches a stable point.

1. Copy the headers above from the source `main` and make them build against SYCL\*TLA
   HEAD. The source builds against an older SYCL\*TLA pin, so this may need small fixes.
   Re-apply or drop each entry of the local-changes list, then reset the list to what
   remains, plus any new build fixes.
2. Record the source commit hash in the refresh's commit message.
3. Check that the four binaries contain every GDN kernel instance of a source build at
   that commit, and extend the coverage suites for any new one (a new template
   argument, tile or launcher mode).
4. Run the four ctests on CRI.
