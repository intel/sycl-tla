# SYCL*TLA: build, test and review instructions

SYCL*TLA is a header-only C++ template library for GEMM and attention kernels on Intel GPUs, forked
from NVIDIA CUTLASS. Trust these steps first, and search the repository only when they are missing
something or fail.

## When reviewing a pull request

- Report bugs with the file, the line and the input that breaks. Skip style preferences, restating
  what the code does, and requests for comments on self-explanatory code.
- Check that loops over split or cached ranges start and end at the variable they are meant to use,
  not at 0 or the full length.
- Layout, tile shape and element type must come from template parameters, not from constants.
- `#if` on `SYCL_INTEL_TARGET` needs `cutlass/cutlass.h` included before it; without it the value is
  always 1. After it, the value is 35 for Xe3p and 20 for every other Intel target.
- `defined(__SYCL_TARGET_INTEL_GPU_CRI__)` is true for every target, because the compiler defines the
  macro as 0 elsewhere. Test the value instead.
- `long` is 32 bits on Windows. Addresses, byte offsets and CuTe strides need a 64-bit type (`int64_t`).
- A kernel change that needs more registers (wider tile, more accumulators) needs a check for spills.
- A performance claim needs before and after numbers in the pull request description.
- New names: types `CamelCase`, functions and variables `snake_case`, macros `CUTLASS_` / `CUTE_`.
  No "fast" or "optimized" in a name.

## Build

Needs Linux, CMake 3.22 or newer, Ninja, and the oneAPI DPC++ compiler (or an open source DPC++ nightly).

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCUTLASS_ENABLE_SYCL=ON \
  -DDPCPP_SYCL_TARGET=intel_gpu_bmg_g21 \
  -DCUTLASS_SYCL_RUNNING_CI=ON
ninja -C build 00_bmg_gemm
```

| `DPCPP_SYCL_TARGET` | GPU | Pull request CI |
|---|---|---|
| `intel_gpu_pvc` | Data Center GPU Max | builds and runs |
| `intel_gpu_bmg_g21` | Arc B580 | builds and runs |
| `intel_gpu_bmg_g31` | Arc Battlemage G31 | not covered |
| `intel_gpu_cri` | Xe3p | compiles `00_bmg_gemm` only, nothing runs |

- Build one target, not everything: a full build is slow and needs a lot of memory per job. Lower
  `-j` if the compiler is killed.
- Use one build directory per target, and delete it after switching compiler or target.
- Warnings are errors in Intel SYCL builds (`CUTLASS_SYCL_WERROR=ON`).

## Test

Running needs an Intel GPU that matches the target. Set what CI sets:

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
export SYCL_PROGRAM_COMPILE_OPTIONS="-ze-opt-large-register-file -gline-tables-only"
export IGC_VectorAliasBBThreshold=100000000000
```

These also affect ahead-of-time compilation, so export them before building.

| What | Command |
|---|---|
| One example | `ninja -C build test_examples_00_bmg_gemm` |
| CuTe tests for Intel Xe | `ninja -C build test_unit_cute_intel_xe` |
| GEMM tests | `ninja -C build test_unit_gemm` |
| All unit tests | `ninja -C build -j 8 test_unit` |
| All examples | `ninja -C build -j 1 test_examples` |
| Python interface | `CUTLASS_USE_SYCL=1 python test/python/cutlass/gemm/gemm_bf16_pvc.py` (needs a GPU and `dpctl`) |

Install the Python package first with `pip install -e .` from the repository root; it needs Python 3.8 or
newer and brings the dependencies in `pyproject.toml`.

A new or changed kernel needs a test against a reference result, covering each element type it supports
(bf16, fp16, fp8) and each epilogue fusion it supports.

Read the log as well as the exit code: an example prints `Disposition: Passed` when its check passed.

If a build or test fails, look at the table "If something fails" in `CONTRIBUTING.md` first.

## When changing code

- Keep the change small and limited to the task.
- Epilogues on Intel GPUs have row-major and column-major layout constraints. Start from an existing
  Xe epilogue and its test.
- Which kernels the Python library generates is decided in `python/cutlass_library/generator.py`;
  architecture numbers are in `python/cutlass_library/arch_constants.py`. Changing either needs a test.
- Do not add CUDA-only code to SYCL paths.

## Pull requests

- Target `main`. CI: `intel_test.yml` (PVC and BMG), `intel_build_cri.yml`, `intel_test_gpp_host.yml`
  (g++-13 host compiler) and `sycl_python_test.yml`. `nvidia_test.yml` and `cuda_test.yml` do not run on `main`.
- Titles start with tags, for example `[Xe] [CuTe] Fix truncated block-2D addresses on Windows`.
- Fill in `.github/PULL_REQUEST_TEMPLATE.md`: what changed, why, which targets were built, which were run.
