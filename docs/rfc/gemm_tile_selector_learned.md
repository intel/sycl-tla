# RFC: a learned tile selector for the dense GEMM (00_gemm), hybridised with the cost model

Status: draft
Scope: `applications/gemm` (tile selection only; no kernel changes), `tools/gemm_tile_selector/` (training)
Pull request: the PR that carries this file

## Problem

Since [the cost-model RFC](gemm_tile_solver.md), an unpinned `gemm_launch()` (and a 00_gemm config line without
`--tile`) picks its tile from `CostModelTileSolver`, a closed-form model of the kernel's time. Scored against every
compiled tile of held-out shapes, its picks still leave regret that more hand-written terms would close only at the
risk of overfitting the shapes they were tuned on.

A model trained on hardware measurements can close more of that gap, but brings back the risk the cost-model RFC
rejected learned components for: memorising its training shapes. The question is how to get the learned model's
accuracy without that risk, and without regressing below the cost model.

## Goals / Non-goals

Goals

1. A learned model that scores every compiled tile of a `(type, M, N, K)` from physical features of the shape, the tile
   and the device (no shape or tile id as an input), callable in microseconds on the host, nothing trained at run time.
2. Never regress below the cost model in aggregate. The default is a **hybrid**: the learned model's pick, unless it
   predicts the cost model's pick within a small margin of its own, and the cost model alone for any type, feature or
   tile the learned model has no training data for.
3. Hardware inputs only from run-time device queries (`tile_solver::DeviceFacts`). The one input SYCL does not report,
   the DPAS issue rate, comes from the PCI device id through the cost model's device class (2 on CRI SKU1,
   else 1); it is a physical rate, not a device switch.
4. Today's resolution order and switches unchanged for a caller that pins a tile; one override
   (`CUTLASS_GEMM_TILE_SELECTOR` / `--tile_solver=` / `GemmLaunchOptions::tile_solver`) and a kill switch (`off`).
5. One hook for every built-in solver; weights for another device are a retrain with `tools/gemm_tile_selector/` and
   regenerated in-tree headers.
6. The training is reproducible from this tree (`tools/gemm_tile_selector/`), with no benchmark data in it.
7. A bounded per-problem cache, so the host cost is paid once per distinct problem.

Non-goals

- Training at run time.
- Picking a tile the binary did not compile, batched launches, or any kernel change.

## Methodology

1. **Hold out by (dtype, N, K) layer, not by row or shape.** A model interpolates along M almost for free, so holding
   out single rows of a trained layer would measure interpolation, not generalisation.
2. **Frozen held-out sets, one scorer** (`tools/gemm_tile_selector/evaluate.py`): every compiled tile of the type timed
   once per shape.
3. **A ranking loss, not only a regression loss**: per-row log-time error plus a listwise ranking loss over the tiles
   of one shape.
4. **Distillation over a multi-seed ensemble**: the shipped network is fitted to the ensemble's predictions, keeping the
   ensemble's stability at one network's inference cost.
5. **The device is its queried facts, not an id**: XeCore and EU counts, cache, clock, memory. A new device is a change
   of inputs (and training rows), not a new model.
6. **One copy of the features**: training reads `features()` through a host tool, so training and inference cannot
   drift.
7. **A hardware gate before shipping new weights**, unpinned, against the previous selector.

## Design

Behind one interface (`TileSolver`, `gemm_tile_solve.hpp`):

- `LearnedTileSolver` (`gemm_tile_nn.hpp`): a 101 -> 64 -> 64 -> 1 SiLU MLP predicting `roofline_us(tile) *
  exp(net(features(dtype, M, N, K, tile, device facts)))`, argmin over the list. The features are
  `gemm_tile_nn_features.hpp`; the compute and memory rates come from the queried facts and the architecture rules of
  `gemm_tile_rules.hpp`. Fitted for batch 1 on a device that reports its XeCore count, EU count and clock. The model id
  is checked at compile time against the trained-tiles table (`gemm_tile_nn_tiles.hpp`), and the weights' feature set
  against the features header.
- `CostModelTileSolver` (`gemm_tile_solver.hpp`): the cost-model RFC's solver on the same `DeviceFacts`.
- The hybrid (`built_in_tile_solver()`, `gemm_solver.hpp`):
  - `DeferWithinMargin`: the learned model's pick, unless it predicts the cost model's pick within `kCostModelMargin`
    (1 %) of its own.
  - `NarrowNGate`: a narrow-N problem (N <= `kNarrowNMaxN`) whose learned pick is at least `kNarrowNWidthFactor` times
    wider than N goes to the cost model, which models that padding directly.
  - `RouteBySupport`: anything the learned model does not support goes to the cost model alone.
- An unfitted device (facts not reported) or a batched launch: the hook declines and `pick_best_solution()` picks, keyed
  on M, N and K: the cost model where the learned model lacks a fact, the type's default tile with no XeCore or EU
  count.
- One hook (`gemm_tile_selector.hpp`): `TileSelection` asks the built-in solver through `built_in_select_tile()`; the
  query (`TileQuery`) carries the device facts (with the DPAS rate), not a device id.
- Caching: keyed on `(type, M, N, K, batch, device, Xe cores, group size, per-call solver)`, bounded at
  `kMaxCacheEntries`.
- Switch parsing (`parse_tile_solver()`): `hybrid` / `model` / `cost-model` / `off`; anything else is reported in one
  warning and the hybrid is used.

## Usage

No change for a caller that names a tile. Resolution order: explicit `--tile` -> the built-in hybrid (or the solver
`CUTLASS_GEMM_TILE_SELECTOR` / `GemmLaunchOptions::tile_solver` names) -> the type's default tile.
`CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1` prints the device facts once per device and, once per problem, which solver
answered and why.

## Validation

Unit tests (`cutlass_test_unit_gemm_tile_selector`, `cutlass_test_unit_gemm_tile_selector_non_cri`) on a made-up test
device: each solver's picks, the hybrid's margin, the routing of untrained tiles, an unfitted device declining, and
golden picks over the compiled tile lists. The training tools carry a host-only smoke test on synthetic data that checks
the exported header picks the same tiles as the Python model. Held-out and hardware results of each weights export are
in the description of the pull request that ships it.

## Rollout

1. Land the hook and the hybrid behind the existing resolution order; nothing changes for a caller that names a tile.
2. Either solver can run alone (`--tile_solver=model|cost-model`) for a gate or a regression check.
3. A retrain follows `gemm_tile_nn.md`, "Retraining and updating the weights": new weights land with their regenerated
   golden picks and trained-tiles table, gated on the held-out sets and a hardware gate.
