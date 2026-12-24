# Contributing to SYCL*TLA

This page takes you from a fresh clone to a pull request. Questions are welcome as
[issues](https://github.com/intel/sycl-tla/issues).

## 1. Set up

You need Linux, CMake 3.22 or newer, Ninja and the Intel oneAPI DPC++ compiler. Compiler and driver
versions are listed in [Building with SYCL support](media/docs/cpp/build/building_with_sycl_support.md).

To send changes, fork the repository on GitHub and clone your fork:

```bash
git clone https://github.com/<your-user>/sycl-tla.git
cd sycl-tla
```

## 2. Build and run one example

```bash
source /opt/intel/oneapi/setvars.sh
export IGC_ExtraOCLOptions="-cl-intel-256-GRF-per-thread"
export SYCL_PROGRAM_COMPILE_OPTIONS="-ze-opt-large-register-file"

cmake -S . -B build -G Ninja \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DCUTLASS_ENABLE_SYCL=ON -DDPCPP_SYCL_TARGET=intel_gpu_bmg_g21

ninja -C build 00_bmg_gemm
./build/examples/00_bmg_gemm/00_bmg_gemm
```

`intel_gpu_bmg_g21` is Arc B580. For Data Center GPU Max use `intel_gpu_pvc`. A working setup prints
`Disposition: Passed`, followed by the problem size and the performance.

Build single targets like this one. A full `ninja` builds every example, test and benchmark, which
takes long and needs a lot of memory; use a lower `-j` if the compiler is killed.

**No Intel GPU?** You can still compile. CI runs the tests on real GPUs once your pull request is open.

## 3. Learn the code

Read in this order and stop when you know enough for your change:

1. [CuTe in SYCL*TLA](media/docs/cpp/cute/10_intel_overview.md): what CuTe is, and SYCL names for the
   CUDA terms used in the older pages.
2. [Layouts](media/docs/cpp/cute/01_layout.md) and [tensors](media/docs/cpp/cute/03_tensor.md): the two
   ideas everything else builds on.
3. [`examples/00_bmg_gemm`](examples/00_bmg_gemm): a complete GEMM, start to finish.
4. [Intel GEMM companion](media/docs/cpp/cute/11_intel_gemm_companion.md): how that GEMM works.
5. [Performance guide](media/docs/cpp/cute/12_intel_performance_guide.md): when you want it faster.

Some pages come from NVIDIA CUTLASS and still use CUDA terms and NVIDIA examples.

| Folder | What is in it |
|---|---|
| `include/cute` | layouts, tensors, copies and matrix-multiply atoms |
| `include/cutlass` | GEMM kernels, schedulers and epilogues |
| `applications` | flash attention and other complete kernels |
| `examples` | one runnable program per feature |
| `test/unit` | C++ tests, arranged like `include` |

## 4. Make a change

Create a branch, make the change, then build and run only what it touches:

| You changed | Run |
|---|---|
| An example | `ninja -C build test_examples_00_bmg_gemm` (with your example's name) |
| CuTe for Intel GPUs | `ninja -C build test_unit_cute_intel_xe` |
| A GEMM kernel | `ninja -C build test_unit_gemm_device` |

These targets build and run the test, so they need an Intel GPU.

- A bug fix should come with a test that fails without it.
- Name new functions, types and files as described in
  [API naming](media/docs/cpp/sycl_tla_api_naming.md).
- Keep the existing copyright lines. Start a new file with the same license header as its neighbors.

## If something fails

| What you see | Likely cause | What to do |
|---|---|---|
| CMake passes, but compiling fails at once with unknown SYCL options or missing SYCL headers | CMake picked `g++` or `clang` from the system | Source `setvars.sh`, set `icx` / `icpx` as in step 2, and configure in a new build directory |
| `In SYCL target list ... is invalid` | Misspelled `DPCPP_SYCL_TARGET` | Use a name from the [target table](media/docs/cpp/build/building_with_sycl_support.md#building-with-oneapi-basekit) |
| `uses unknown extension 'SPV_INTEL_...'`, or a SYCL feature is missing | The compiler, driver and graphics compiler (IGC) versions do not match, or two oneAPI versions are mixed | Compare with the [validated versions](README.md#validated-software-configurations) and check `icpx --version` |
| The compiler is killed | Out of memory; some files need tens of GB | Build one target, and use a lower `-j` |
| Odd build errors after changing compiler, target or branch | Stale CMake cache | Delete the build directory and configure again |
| `Disposition: Failed`, or a crash at start | Often the driver, or a target that does not match the GPU | Check `sycl-ls` and the driver version, then open an issue with both |
| An Intel epilogue does not compile for your layout | Xe epilogues support only some row-major / column-major combinations | Start from an existing Xe epilogue and its test |
| `No module named 'cutlass_cppgen'` | The Python package is not installed | `pip install -e .` in the repository root |
| Python cannot load a CUTLASS `.so` file | It is not on the library path | Add `build/tools/library` to `LD_LIBRARY_PATH` |

Still stuck? Open an [issue](https://github.com/intel/sycl-tla/issues) with the GPU, the compiler and driver
versions, the full CMake command and the first error.

## 5. Open a pull request

1. Target `main`, and start the title with tags, for example
   `[Xe] [CuTe] Fix truncated block-2D addresses on Windows`.
2. Fill in the template: what changed, why, what you built and what you ran. If you only compiled it, say so.
3. For performance changes, include numbers from before and after, with the GPU and problem size.

CI builds and tests on Data Center GPU Max and Arc B580, builds with g++ as host compiler, and checks
that one example compiles for Xe3p. On a first contribution, a maintainer has to start CI for you.

[`REVIEW.md`](REVIEW.md) lists what reviewers look for.

## Security issues

Do not open a public issue for a vulnerability. Follow [`SECURITY.md`](SECURITY.md).
