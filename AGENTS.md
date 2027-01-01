# SYCL*TLA: guide for AI coding agents

SYCL*TLA is a header-only C++ template library for GEMM, flash attention and related kernels on
Intel GPUs, written in SYCL. It is a fork of NVIDIA CUTLASS, so many files, examples and docs are
inherited from upstream and describe NVIDIA hardware.

## Where things are

- Build and test commands, supported targets and CI: [`copilot-instructions.md`](.github/copilot-instructions.md).
  They are written for every tool, not only Copilot.
- Reading order for newcomers, and how to send a pull request: [`CONTRIBUTING.md`](CONTRIBUTING.md).
- What to look for in a review: [`REVIEW.md`](REVIEW.md).
- Before adding a public name: [`sycl_tla_api_naming.md`](media/docs/cpp/sycl_tla_api_naming.md).
- Directory layout: [`code_organization.md`](media/docs/cpp/code_organization.md).
- How CuTe maps to Xe hardware: [`xe_rearchitecture.md`](media/docs/cpp/xe_rearchitecture.md).
- Performance work: [`12_intel_performance_guide.md`](media/docs/cpp/cute/12_intel_performance_guide.md).

## Rules

- Work on the Intel code: `*xe*` headers, `examples/*bmg*`, `examples/*xe*`, `applications/`. Change
  inherited NVIDIA-only code only when the task asks for it.
- Reuse an existing CuTe layout, atom or collective before writing new index arithmetic or intrinsics.
- Select Xe code paths by the value of `SYCL_INTEL_TARGET` after including `cutlass/cutlass.h`
  (35 = Xe3p, 20 = every other Intel target, including PVC).
- Never report a build, test or speedup you did not run. If there is no Intel GPU, say that the change
  was only compiled.
- Keep existing copyright lines. New files start with the Intel copyright line and the BSD-3-Clause
  header used by neighboring files.
