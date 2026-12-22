# Benchmarks

```
cd cutlass-fork/build/
```

## Compiling GEMM benchmarks with Intel Xe backend
```
# Choose DPCPP_SYCL_TARGET from 
# target = intel_gpu_pvc | intel_gpu_bmg_g21
cmake .. -GNinja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=$target -DCUTLASS_ENABLE_BENCHMARKS=ON -DCUTLASS_ENABLE_TESTS=ON

ninja cutlass_benchmarks_gemm_sycl
./benchmarks/00_gemm/cutlass_benchmarks_gemm --config_file=../benchmarks/config_files/00_gemm/pvc/bf16.in
```

## Letting the solver pick the GEMM tile

A config-file line normally names a fully-qualified config, which pins the tile:

```
GemmBF16_RRR_WG256x512x32_SG64x64x32 --m=4096 --n=4096 --k=4096
```

Dropping the tile suffix leaves just the *gemm type*, and the host-side solver in
[`applications/gemm/runner/gemm_solver.hpp`](../../applications/gemm/runner/gemm_solver.hpp) picks the tile per shape — a
learned model over the type's tile list (`applications/gemm/runner/gemm_tile_nn.hpp`, twelve
dense types) that defers to the cost-model solver's pick (`gemm_tile_solver.hpp`) when it predicts
that pick within 1 % of its own, then a per-type default tile, then the type's first compiled
config, so one line covers every shape:

```
GemmBF16_RRR --m=4096 --n=4096 --k=4096
```

Both forms work in the same file. The solver prints its choice to stderr, and
`--tile=<wg_m>x<wg_n>x<wg_k>` / `--group_size=<n>` on a line pin the tile instead.

```
# every gemm type the binary can run, and the tiles compiled for each
./benchmarks/00_gemm/cutlass_benchmarks_gemm_sycl --list_gemm_types

# every supported gemm type, one shape each
./benchmarks/00_gemm/cutlass_benchmarks_gemm_sycl --config_file=../benchmarks/config_files/00_gemm/cri/all_types.in

# every supported gemm type x every supported shape (long sweep; narrow with --benchmark_filter)
./benchmarks/00_gemm/cutlass_benchmarks_gemm_sycl --config_file=../benchmarks/config_files/00_gemm/cri/all_shapes_types.in
```

Use the combined `cutlass_benchmarks_gemm_sycl` for these two files: a name that is
not compiled into the binary aborts the run, so the per-type
`benchmarks_gemm_sycl_<type>` executables need a file limited to their own types.
For the same reason both files are CRI-only — the E4M3/E5M2/E2M1 types (23 of the 34)
are guarded by `SYCL_TARGET_INTEL_GPU_CRI` and are not registered on BMG or PVC.

## Running the same lines through the Xe GEMM launch API

Both GEMM benchmark binaries launch through the Xe GEMM launch API; they differ only in which
entry point.

`cutlass_benchmarks_gemm_sycl` (and the per-type executables) use the header-only templated
form,
[`cutlass::apps::gemm::gemm_launch<Config>(A, B, D, M, N, K, ...)`](../../applications/gemm/runner/gemm_launch.hpp),
so the configuration — and therefore the tile — is the one the benchmark name pins, and
nothing extra is compiled or linked. Argument building, validation and launch are the API's.

`cutlass_benchmarks_gemm_api` uses the by-type-name form,
[`cutlass::apps::gemm::gemm_launch(<type>, A, B, D, M, N, K, ...)`](../../applications/gemm/runner/gemm_api.hpp),
where tile selection happens inside the API too — the benchmark only supplies the problem
shape and the buffers. The tile the API picked is reported in each row's label as
`config=<full config name>`. Everything else is the runner above unchanged: same options,
allocations, verification and counters.

```
ninja cutlass_benchmarks_gemm_api

# the gemm types the API exposes, and the tiles it may pick from for each
./benchmarks/00_gemm/cutlass_benchmarks_gemm_api --list_gemm_types

# one shape per type / every type x every supported shape
./benchmarks/00_gemm/cutlass_benchmarks_gemm_api --config_file=../benchmarks/config_files/00_gemm/cri/api_all_types.in
./benchmarks/00_gemm/cutlass_benchmarks_gemm_api --config_file=../benchmarks/config_files/00_gemm/cri/api_all_shapes_types.in
```

The `api_` config files hold the lines of the pair above plus the API's own types: the launch
API exposes all 34 gemm types the benchmark registers, and four more — the `GemmBias*` types,
whose epilogue takes a per-column bias and which have no `CUTLASS_BENCHMARK_T` config in
`cutlass_benchmarks_gemm_sycl`. Those rows pass a real bias: the runner allocates and fills one
whenever the configuration's fusion has a bias operand, and adds it — and the fused activation,
where there is one — to the reference it verifies against. The files are
separate anyway because a type the binary does not have aborts the run, and the API's tile set
per type is not always the benchmark's. It is `EXCLUDE_FROM_ALL`, and its own executable
rather than a mode of `cutlass_benchmarks_gemm_sycl`, because it links `cutlass_gemm` — 191
AOT kernel instantiations that `ninja all` should not pay for.

Both binaries time the same region — one whole `gemm_launch()` call, so argument building and
`initialize()` are included, which is what a caller pays per launch — and both allocate the
workspace once up front, so no timed call allocates. The only difference between them is which
entry point the row goes through, and therefore whether the tile was pinned by the config-file
line or chosen by the solver.

Before the launch API was wired in, these benchmarks paused the timer for argument building and
`initialize()` and reported kernel time only. Comparing an older report with a current one, the
gap is host work — single-digit microseconds, visible only on shapes small enough for it to
matter — except on the `GemmStreamK_` rows, where `initialize()` zeroes the StreamK barrier
workspace and that device memset is now inside the timer.

### Unaligned M, N and K

The launch API accepts any M and N, and a K that is a whole number of 4 bytes where K is an operand's
unit-stride mode (K a multiple of 2 for 16-bit, 4 for 8-bit, 8 for fp4 elements; 32-bit elements take
any K). A K that is not is refused by `can_implement`. Where M, N or K is an operand's unit-stride mode,
the operand's row pitch is that extent rounded up to 16 bytes, and the benchmark runner allocates its
A, B, C and D buffers with that pitch (`padded_packed_stride`, `gemm_traits.hpp`). The runner zero-fills
the padding of A, B and C (D keeps its all-ones "written" check pattern), but the kernels do not depend on it: the unit tests fill the padding with NaN and the
result is unchanged. The full contract is in the comment of
[`gemm_api.hpp`](../../applications/gemm/runner/gemm_api.hpp).

## Compiling and Running GEMM benchmarks with default configurations with Intel Xe backend
```
# Choose DPCPP_SYCL_TARGET from 
# target = intel_gpu_pvc | intel_gpu_bmg_g21
cmake .. -GNinja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=$target -DCUTLASS_ENABLE_BENCHMARKS=ON -DCUTLASS_ENABLE_TESTS=ON

ninja benchmarks_gemm_sycl
```

## Compiling Flash Attention v2 benchmarks with Intel Xe backend
```
# Choose DPCPP_SYCL_TARGET from 
# target = intel_gpu_pvc | intel_gpu_bmg_g21
cmake .. -GNinja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=$target -DCUTLASS_ENABLE_BENCHMARKS=ON -DCUTLASS_ENABLE_TESTS=ON

ninja cutlass_benchmarks_flash_attention
./benchmarks/02_flash_attention/cutlass_benchmarks_flash_attention_prefill_xe --config_file=../benchmarks/config_files/02_flash_attention/bmg/prefill/bf16.in
./benchmarks/02_flash_attention/cutlass_benchmarks_flash_attention_decode_xe --config_file=../benchmarks/config_files/02_flash_attention/bmg/decode/bf16.in
```

## Compiling and Running Flash Attention v2 benchmarks with default configurations with Intel Xe backend
```
# Choose DPCPP_SYCL_TARGET from 
# target = intel_gpu_pvc | intel_gpu_bmg_g21
cmake .. -GNinja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=$target -DCUTLASS_ENABLE_BENCHMARKS=ON -DCUTLASS_ENABLE_TESTS=ON

ninja benchmarks_flash_attention
```

## Compiling and Running all benchmarks with default configurations with Intel Xe backend
```
# Choose DPCPP_SYCL_TARGET from 
# target = intel_gpu_pvc | intel_gpu_bmg_g21
cmake .. -GNinja -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=$target -DCUTLASS_ENABLE_BENCHMARKS=ON -DCUTLASS_ENABLE_TESTS=ON

ninja benchmarks
```