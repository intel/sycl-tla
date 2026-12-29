# The learned tile selector (`gemm_tile_nn.hpp`)

`gemm_tile_nn.hpp` with its weights `gemm_tile_nn_weights.hpp` is the learned model behind the built-in tile solver of
an unpinned `gemm_launch()` (and of a 00_gemm config line without `--tile`). It implements the dense GEMM's
`TileSolver` interface (`gemm_tile_solve.hpp`) as `LearnedTileSolver`. The default solver is the hybrid: this model's
pick, unless it predicts the cost model's pick within 1 % of its own. Anything this model was not trained on goes to the
cost model alone. The resolution order around it (explicit tile, the built-in tile solver, default tile) and the
`CUTLASS_GEMM_TILE_SELECTOR` switches are in the [cost-model RFC](../../../docs/rfc/gemm_tile_solver.md).

## What it is

A small multilayer perceptron that predicts the kernel time of one (gemm type, M, N, K, tile) on the device, run once
per compiled tile of the type:

```
pred_us(tile) = roofline_us(tile) * exp(net(features(dtype, M, N, K, tile, device facts)))
pick          = argmin over the type's compiled tile list (GEMM_TILES_<T> in gemm_tile_list.hpp)
```

- `features()` (`gemm_tile_nn_features.hpp`): the physics of the (shape, tile, device) - padded compute, wave and
  pipeline efficiency, read-once and no-reuse memory time, cache footprint, tile geometry - and the dtype. No table keyed
  by shape or tile: the inputs are `(type, M, N, K)` and the tile list the binary carries, so it can only pick a
  configuration that exists.
- The device enters only as the facts it reports at run time (`tile_solver::DeviceFacts`, `gemm_tile_rules.hpp`):
  XeCore and EU counts, last-level cache, clock, memory size, and memory bus width and clock where reported, plus the
  DPAS issue rate, which SYCL does not report: 2 on CRI SKU1 (PCI device id 0x674c, `query_device_facts` in
  `gemm_launch.hpp`), else 1. Two devices with the same reported facts and another DPAS rate get different picks. A
  device that does not report its XeCore count, EU count, clock or last-level cache size is not fitted: the hook
  declines, and `pick_best_solution()` gives the hybrid's cost-model pick (the type's default tile with no XeCore or
  EU count).
- `net`: 101 -> 64 -> 64 -> 1, SiLU, one network; the weights and the input standardisation are generated into
  `gemm_tile_nn_weights.hpp` by `tools/gemm_tile_selector/` (do not edit; `kModelId` names the model).
- Host-only, header-only, no allocation; the hook caches one answer per (type, M, N, K, batch, device, Xe cores, group
  size, per-call solver).

It answers for the twelve searched dense types (bf16, fp16, fp32, tf32, fp8 e4m3 / e5m2, MX fp8 e4m3 / e5m2, MX fp4, and
the scalar-scale-A MX fp8 e4m3 / e5m2 and MX fp4), batch 1. The hook reaches it behind the TileSolver interface,
through `built_in_select_tile()` in `gemm_solver.hpp`. Weights for another device: retrain with the tools below and
regenerate the in-tree headers.

## Training: `tools/gemm_tile_selector/`

The training code is in this tree, in four steps ([its README](../../../tools/gemm_tile_selector/README.md)):

1. **collect**: 00_gemm config lines for a shape list, every compiled tile pinned (`--tile=`), plus one unpinned line
   so the run prints the device facts (`CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1`); then the logs to a timing CSV, each
   row with the facts its device reported. A log with `ERROR OCCURRED` is dropped whole (the binary exits 0 after a
   fault).
2. **train**: target log(kernel time / roofline time); a per-row log-time error plus a listwise ranking loss over the
   tiles of each shape, so the model is trained to put the fastest tile first; hold-out by (device, dtype, N, K) layer, so no
   layer of a test set has a training row on its device; a multi-seed ensemble distilled into the one shipped net, fitted to the
   ensemble's predictions on the training rows plus unmeasured shapes near them.
3. **export**: `gemm_tile_nn_weights.hpp`, `gemm_tile_nn_tiles.hpp` (the (type, tile) pairs with at least 20 training
   rows) and the golden picks of `test/unit/gemm_tile_selector/test_gemm_tile_nn.cpp`.
4. **evaluate**: on held-out every-tile sweeps, regret = the picked tile's time over the fastest tile's time of the
   shape (geomean), and top-1 = the pick is the fastest tile; the model alone, the cost model and the default hybrid (`evaluate.py --hybrid`).

The features are computed by the C++ only: the tools call `features()` through the host tool
`applications/gemm/tools/gemm_tile_nn_features.cpp`, so training and inference cannot drift. The tree carries no
benchmark data: only shape lists and a small synthetic CSV for the tools' host-only smoke test.

## Retraining and updating the weights

1. Collect on the devices the weights are for (one box and card per comparison, `--iterations=5 --verify=false`).
2. Train and evaluate: the held-out regret must improve beyond the seed-to-seed spread before a new export is worth
   shipping. Without the earlier sweeps (the repository carries none), fine-tune the in-tree weights on the new data
   instead (`train.py --finetune`, `tools/gemm_tile_selector/README.md`): it starts from this header and keeps the
   other served devices with anchor rows; evaluate it on every served device.
3. Export the weights, the trained-tiles table and the golden picks together. The build refuses a table whose model id
   differs from the weights' (a `static_assert` in `gemm_tile_nn.hpp`), and weights of another feature set than
   `gemm_tile_nn_features.hpp`'s.
4. Run `cutlass_test_unit_gemm_tile_selector`.
5. Hardware gate: the same binary with the old and the new weights, unpinned, in one queue on one card, over the shape
   suites under `benchmarks/config_files/00_gemm/cri/` and a held-out random-shape set; check that the model chose
   every row (`CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1`) and report the geomean speedup per suite and the worst rows.

### NarrowNGate (the hybrid's narrow-N fallback)

`NarrowNGate` (`gemm_tile_solve.hpp`, wired into `built_in_tile_solver()`'s hybrid in `gemm_solver.hpp`) routes a
narrow-N problem (N <= `kNarrowNMaxN`, 64) whose pick is at least `kNarrowNWidthFactor` (4) times wider than N to the
cost model. Narrow-N shapes are a small share of the training rows, too few for the learned model to always avoid a
wide, mostly empty tile there; the cost model models that padding directly. After a retrain that adds narrow-N rows,
check whether the gate still helps.

## Adding a feature or a tile

The learned model supports a problem only when its type, every problem feature and every candidate tile were in its
training data:
- `LearnedTileSolver::kFeatures` holds the problem features, as `TileProblem::features` bits;
- `gemm_tile_nn_tiles.hpp` holds the (type, tile) pairs with at least 20 training rows.

Anything else is unsupported, and the default hybrid (`RouteBySupport`) lets the cost model pick that problem alone,
printing one line per type and reason. So a new feature (for example a stream-K decomposition) or a new tile comes in
through the cost model first:

1. **Cost model first.** For a new problem feature: add its bit to `TileProblem::features`, set it where the launch
   knows it, model it in `gemm_tile_solver.hpp` and add the bit to `CostModelTileSolver::kFeatures`. For a new tile: add
   it to `gemm_tile_list.hpp`. Check the cost model's picks on hardware for the shapes it is for.
2. **Collect** every tile, the new one included, with the feature on.
3. **Retrain** (steps 2-4 above). For a new feature, the model needs an input for it (a new `kFeatureSet` of
   `features()`) before it can learn it.
4. **Mark the learned model as supporting it.** Add the feature bit to `LearnedTileSolver::kFeatures`; a tile is
   supported once the regenerated `gemm_tile_nn_tiles.hpp` lists it. Pass the hardware gate with `--tile_solver=` set
   to `model`, `cost-model` and `hybrid` on the same binary.

`GemmLaunchOptions::tile_solver` / `--tile_solver=cost-model|model|hybrid` runs any one solver on purpose, for that
gate or to collect a feature before the model supports it.

Each weights export's held-out and hardware results are in the description of the pull request that ships it.
