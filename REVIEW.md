# REVIEW.md — SYCL*TLA code review guide

Guidance for anyone reviewing a PR here, human or AI. Nothing loads
it automatically yet. Build, CI and PR-process onboarding is
out of scope — this file is about what to flag, not how to build. Kept short on purpose; extend it only when a
review miss shows a rule is missing.

## What matters here

- **Naming.** Every new or renamed function, type, template parameter, macro, file, test or test
  helper under `include/cute`, `include/cutlass`, `applications/`, `test/` follows
  [`media/docs/cpp/sycl_tla_api_naming.md`](media/docs/cpp/sycl_tla_api_naming.md). Run its
  "Reviewer check" section against every such name in the diff.
- **Layout/shape assumptions must come from template parameters, not be hardcoded.** Anything that
  assumes a specific `Layout`, N-contiguity, tile shape or dtype without deriving it from the
  type/template parameters in scope is a bug, not a style nit.
- **Gate Xe targets on the value of `SYCL_INTEL_TARGET`, after including `cutlass/cutlass.h`.**
  CMake passes a valueless `-DSYCL_INTEL_TARGET` (so `1`); `include/cutlass/cutlass.h` redefines it
  to `20` or `35` (Xe3p) from the compiler's `__SYCL_TARGET_INTEL_GPU_*__` macros. A file
  that tests `SYCL_INTEL_TARGET == 35` before that header is included (directly or transitively)
  silently takes the non-Xe3p arm. Never guard on `defined(__SYCL_TARGET_INTEL_GPU_CRI__)` or a
  similar target macro: the compiler defines these as `0` for other targets, so `defined()` is true
  everywhere and the guard does nothing, even though it builds clean (this once let a
  `grf_size<512>` request reach a BMG build).

## What failure looks like in this repo

- Compiles and passes CI, fails only on real HW — usually a dead macro guard (above), or a GRF /
  spill limit issue only visible via `IGC_ShaderDumpEnable` / `ZEInfo`, not from the build log. A
  kernel variant that raises register pressure (wider tiles, more accumulators/fragments) without
  checking the GRF spill ceiling (512 GRF on Xe3p kernels that request `intelex::maximum_registers<512>`,
  256 on earlier targets) is the usual way this gets introduced. `intelex::grf_size<512>` is not a
  512-GRF request in an ahead-of-time build: DPC++ drops it without a diagnostic and IGC picks the
  GRF count itself. Request 512 GRF with `intelex::maximum_registers<512>`.
- A new tile/GEMM shape fails as an opaque CuTe `static_assert` deep in template instantiation —
  ask for the actual shape and which constraint it tripped (e.g. an N dimension that must be a
  multiple of 256), not just "doesn't compile."
- A verify/fill helper that assumes one fixed layout (e.g. N-contiguous) breaks the moment a
  different `LayoutB` is plugged in, and the failure shows up as a wrong-answer in the kernel under
  test, not in the harness that's actually wrong.
- A benchmark/test harness change that trusts the process exit code instead of the log — a page
  fault mid-run still exits 0 after printing `ERROR OCCURRED` on one row and running every
  remaining row broken. Any harness diff should still be `grep`-checked, not just `$?`-checked.
- A performance claim ("this should be faster" / "+X%") with no before/after numbers attached —
  not reviewable as a perf change. Ask for the table.

## Paths to skip

- Generated/vendored output (e.g. `python/cutlass_library/generator.py` output), `build/`.
- Pure documentation edits under `media/docs/` beyond checking links resolve.

## What to ask the author for

- File + line evidence for a correctness claim, not a restatement of the diff.
- A plain-language summary that starts with the count of issues found.

## Out of scope for this file

- Full API naming rules → `media/docs/cpp/sycl_tla_api_naming.md`.
