# RFC: tile solver for the dense GEMM (applications/gemm)

## 1. Status

- State: `implemented` (the solver is in `applications/gemm`); this revision records the rules-header layout and the
  DRAM segment-law term.
- Code owners: the `/applications/gemm/` entry of `.github/CODEOWNERS`.
- Scope: tile selection in `applications/gemm`, plus the work-group raster order (section 6), which needed one small,
  additive change to the Xe kernel (`include/cutlass/gemm/kernel/xe_gemm.hpp`): a `TileSwizzleMode` argument and the
  grid-index remap it selects. No other kernel change.
- Since the learned selector ([gemm_tile_selector_learned.md](gemm_tile_selector_learned.md)): this solver is
  `CostModelTileSolver` behind the `TileSolver` interface (`applications/gemm/runner/gemm_tile_solve.hpp`). The default
  hybrid runs the learned model's pick unless it predicts this solver's pick within 1 % of its own, and routes to this
  solver alone any type, feature or tile the learned model was not trained on.

## 2. Problem

`gemm_launch()` and the 00_gemm benchmark must pick one of the compiled tiles for a `(type, M, N, K)` call that names no tile.
Before the solver this came from a table of hand-tuned shapes, with the type's default tile for every other shape.

- The table covers only the shapes it lists. Every other shape, for example decode and small-M shapes, falls back to the
  default tile. That tile is often far from the best one.
- A table keyed by shape can't be explained from the kernel, says nothing about a new shape, and has to be re-tuned by hand
  whenever a kernel or a tile list changes.
- Learned replacements (trees on top of a cost model, a learned trust-the-pin guard) fit the shapes they were trained on, so
  they are tables in another form.

The evidence (per-type comparison against the hand-written pins) is in the pull request that landed the solver. This
document keeps the method, not the data.

## 3. Goals / non-goals

Goals:

1. Pick the tile from `(type, M, N, K)`, the compiled tile list and the device facts alone. Use one closed-form model of the
   kernel: no table keyed by shape or tile, nothing learned, no per-shape repair.
2. Keep every rule and coefficient of the model in one header, `gemm_tile_rules.hpp`, each under a name that says what it
   scales.
3. Get the device facts by API query at run time only. Nothing runs on the device to learn them. The device class is
   the one fact no query reports: it is read from the PCI device id (`device_class_from_pci_device_id`).
4. Make selection cheap enough to run on every launch: microseconds on the host, no allocation.

Non-goals:

- Changing a kernel's compute path. The raster-order remap (section 6) touches only how a work-group's grid index maps
  to its output tile, never the mainloop or epilogue.
- Picking among tiles the binary doesn't carry.
- Split-K or stream-K.
- Batched shapes: a batched problem is modelled as a single GEMM of its M x N x K.

The model also picks the work-groups' raster order (section 6): a strip order along M or N for a tile whose
row-by-row launch is DRAM-bound and whose A and B reads are a real share of D, on a device class whose
balance allows it (`Balance::swizzle_raster`).

## 4. API and semantics

Order of resolution in `gemm_launch()` for a call with no tile:

1. An explicit tile (`--tile`, `GemmLaunchOptions::tile`) is used as given and never second-guessed. Its raster order
   is a separate choice (section 6): `GemmLaunchOptions::log2_swizzle` defaults to "let the launcher resolve it",
   which still queries the solver for the order alone, or a caller can force a specific order (including the plain
   one, `log2_swizzle = 0`) regardless of which tile runs.
2. Otherwise the solver picks the tile. If its pick is not compiled into the binary, the compiled tile the model ranks
   next runs instead.
3. A lone `--group_size` narrows the solver to the tiles of that block-scaling group size.
4. Otherwise the type's default tile (the list row marked `IsDefault`).
5. Otherwise the first registered tile.

Further behaviour:

- The 00_gemm benchmark pins the solver's pick for its timed launches, so the timing excludes host-side selection, and
  prints the pick in its `config` column.
- `CUTLASS_GEMM_TILE_SELECTOR=off` turns the solver off, `=cost-model` runs this solver alone (also
  `GemmLaunchOptions::tile_solver`). The older `CUTLASS_GEMM_DISABLE_TILE_SOLVER`, set to anything but `0`, is taken as
  `off`, with one warning naming the replacement.
- `cutlass_gemm_tile_solver_tool` (host only, `EXCLUDE_FROM_ALL`) prints the pick and its relative cost for `dtype,M,N,K`
  rows, the cost of a given tile, the tile lists, and the host time of one selection. It takes the device facts on its
  command line: `--xe-cores`, `--eus-per-xe-core` and `--llc-bytes`, and `--device-class a` selects the class A
  balance. Its `check` mode (CMake target
  `cutlass_gemm_tile_solver_check`) compares the pick with a brute-force pick, also over subsets of the list, and tests
  the next-best compiled tile fallback.

## 5. Preconditions and boundaries

- **Types:** the twelve dense types of `tile_solver::Dtype`. Any other type skips the solver.
- **Shapes:** `M`, `N`, `K` > 0. A degenerate shape skips the solver.
- **Device facts:**
  - XeCores from `query_device_multiprocessor_count`;
  - EUs per XeCore from `max_compute_units / XeCores`, which must divide exactly;
  - the last-level cache size from `global_mem_cache_size`.

  If the XeCore or EU count is missing, the launcher warns once and uses the type default. A missing cache size (0) is read
  as "the operands never fit in the cache".
- **Target:** a device build that is not CRI always skips the solver. The model coefficients describe the Xe3p
  (target 35) kernel only.
- **Tile lists:** the solver has no legality filter, so a tile may be listed only if it builds without spills and passes
  `--verify=device`. The legality rule is in `gemm_tile_list.hpp`.

## 6. Design

`gemm_tile_rules.hpp` holds everything the prediction depends on:

- `DeviceFacts`: what the device reports at run time, and its `DeviceClass`, which indexes a compiled table of three
  rates (L1 touches, L2 lines, DRAM lines) that scale the matching coefficients. `kDefault` scales by 1.
- Architecture rules, each with its derivation: threads per EU, work-groups per XeCore, the DPAS shape, the line size, and
  the scale touches per K step.
- The DRAM law: Hockney's (r∞, n½) fixed-overhead transfer model (R. W. Hockney, Parallel Computing 20(3), 1994). A
  contiguous segment of `s` bytes costs as much as `s + n½` bytes at the peak rate, so short segments cost more per byte.
  Its constants are the overhead `n½`, the reference segment at which the DRAM rate coefficient holds, and the shortest
  segment it is applied to.
- The model coefficients, each a balance ratio of the model in DPAS issues (the unit: one DPAS issue on one EU), rounded
  to a power of two, a line or a simple fraction. They are round values near the least-regret fit against tile timings
  of the stock kernel, not hardware specifications.
- One `DtypeRules` row per type: element and output bytes, block scaling, B layout, and the per-type coefficients.

`gemm_tile_solver.hpp` reads nothing else. For each tile of the type's list it predicts a relative cost, in DPAS issues, of
one work-group per output tile:

- **Per K step:** the largest of these:
  - DPAS issue on the XeCore's EUs;
  - L1 line touches, with the row-pitch alignment cost;
  - the load-to-DPAS chain of one sub-group;
  - the L2-to-L1 lines.

  The scalar-scale-A types slow by a fraction per K group beyond the free ones, ramping in as the grid fills the XeCores.
- **Per work-group:** a prologue/epilogue cost.
- **Per grid:** waves of `XeCores * work-groups per XeCore`; compute = `waves * (K steps * step + epilogue)`.
- **DRAM:** A, B and D bytes over the device's DRAM rate, each segment charged by the DRAM law. The operand of the
  grid's shorter side is read once while it fits in the last-level cache next to two strips of the other operand, else
  once per strip of the other, less the share one wave already spans.

The relative cost is `sqrt(compute² + DRAM²)`. The solver returns the tile with the lowest cost, with ties going
to the earlier tile in the list. Selection is an argmin over the tiles of one call, so a factor common to every term, such as
the clock or the absolute rate of a DPAS issue, can't change a pick; the model therefore reads no clock and has no time unit. A per-thread cache of recent picks serves repeated shapes.

The DRAM rate is a coefficient (`kDramLinesPerDpasPerXeCore`, DRAM lines per DPAS issue per XeCore), like the L2 rate:
SYCL reports no usable DRAM rate, and timing one on the device is excluded by goal 3. Like every coefficient it is a
round value near the least-regret fit, not a hardware specification; the picks barely move across the rates of the
memory configurations scored (the class table scales them per device class). The cache size is a device fact by API query.

### 6.1 Work-group raster order

The row-by-row order (the grid's own launch order) re-reads whichever operand the grid is long in: a grid long in N
re-reads A once per column of work-groups that doesn't share a wave, a grid long in M re-reads B the same way. A
strip order instead walks the work-groups in strips of `1 << s` tiles of one dimension across the other
(`Selection::log2_swizzle`: `s > 0` strips of M tiles across N, `s < 0` strips of N tiles down M), which shortens
those re-read runs at the cost of a shorter run of D a wave stores contiguously.

`predict_tile_cost_swizzled()` (`gemm_tile_solver.hpp`) only tries an order for a tile when every one of these holds,
each a model condition, not a shape match:

- the device class's `Balance::swizzle_raster` is set (a class opts in through its row of `kBalances`, when its DRAM
  rate is far enough below its compute rate that re-reads are worth shortening);
- the type's `DtypeRules::swizzle_validated` is set — only a type whose swizzled order has measured
  `--verify=device` and perf-sweep evidence on real hardware; every other type always gets the row-by-row order,
  regardless of `swizzle_raster`;
- the row-by-row launch's predicted DRAM share of its own cost is at least `kSwizzleMinDramShare` (it has to be
  DRAM-bound before an order can help it at all);
- A and B's one-time read bytes are at least `kSwizzleMinReadShareOfD` of D's write bytes (with D far larger than A
  and B there is little to save).

Among the eligible orders (`s` in `[1, kMaxLog2Swizzle]`, both directions, and only a strip shorter than the side of the
grid it is cut from: a strip as long as the whole side turns the walk into one column or row of the grid, whose cost
the model does not follow, so it is never tried) the solver takes the lowest predicted
cost, then only keeps it over the row-by-row order if it beats it by at least `kSwizzleMinGain`. That margin is
large on purpose: the model does not account for a strip order moving work-groups between XeCores or shortening the
runs of D a wave stores, so the margin has to cover that blind spot, not just break a tie between two orders the
model scores accurately.

`select_tile()` ranks the tile on the row-by-row cost first, exactly as it always did, and only replaces that pick
with a tile whose swizzled cost is lower when: the candidate tile's own grid is at least two tiles wide in both M
and N (a one-tile-wide grid has no order at all), the model found an order eligible for it, that order is not 0
(order 0 winning would only mean the row-by-row-order branch of the swizzled-cost formula and the plain
`predict_tile_cost()` formula disagree on this tile, not a real order gain), and its margin over the row-by-row pick
is still `kSwizzleMinGain` once it is also allowed to change tile. So an order can refine which tile wins, but a
model error in the order terms can never be the only reason the tile changes.

`gemm_launch.hpp`'s `swizzle_order_for()` resolves the order for whichever tile a caller already has (by name or
pinned), and `resolved_log2_swizzle()` only calls it when the caller left
`GemmLaunchOptions::log2_swizzle` at its default (`kLog2SwizzleAuto`) and the tile solver is not off; a batched
call resolves the order of a single GEMM of its M x N x K, and the kernel remaps every batch slice with it.

## 7. Alternatives

- **Keep the shape table (do nothing).** Rejected: it covers only the shapes it lists (section 2).
- **A learned model or a learned correction.** Rejected: it fits the training shapes and can't be explained from the kernel.
- **A DRAM rate timed on the device at first use.** Rejected: it runs a probe on the device, and its rate depends on the
  probe rather than on a reported device fact. The DRAM law itself is kept, with the rate as a coefficient (section 6).
- **No DRAM term (compute only).** Rejected: on the main shape set it scores the picks worse on both held-out halves than
  the DRAM law with a round rate coefficient; on the e5m2 and scalar-scale-A shapes it scores slightly better. The scores
  are in the pull request.
- **Autotune at run time** (time every tile on first use of a shape). Rejected: it costs device time on every new shape and
  makes the pick depend on the load at that moment.
- **Put the solver into the sycl-tla library headers.** Deferred: the model describes the `applications/gemm` kernel and its
  tile lists. It moves only if another caller needs it.

## 8. Costs

- **Kernels:** one AOT kernel per listed tile; the solver adds none.
- **Configuration:** one environment variable, `CUTLASS_GEMM_TILE_SELECTOR` (`CUTLASS_GEMM_DISABLE_TILE_SOLVER` is its deprecated alias for `off`), and no build flags. The device class
  is detected, never set by the user; the offline tool takes `--device-class` for an experiment.
- **Host:** a few microseconds per uncached selection. A cache hit costs a hash and a compare.
- **Maintenance:** the code owners above own the rules header. A new tile is a list change plus its device verification; a
  changed rule is a change to the rules header only.

## 9. Validation plan

- **Accuracy:**
  - the sanity config with `--verify=device`;
  - every listed tile run once with `--verify=device`;
  - the solver's pick on every shape whose pick changes.
- **Model:** score the pick offline against per-tile timings of the stock kernel, on all shapes and on a held-out half,
  against the previous model. The scores go in the pull request.
- **Performance:** the solver against each line's config pin, in adjacent pairs on one card with alternating order. The
  per-type results go in the pull request.
- **Implementation:** the C++ solver returns the same tile as an independent reimplementation of the model.

## 10. Rollout

1. The solver and the tile lists. Landed.
2. The rules header: one place for every rule and coefficient, readable names, device facts by API query only, and the DRAM
   segment law with its rate as a coefficient.
   No change for callers that name a tile.
3. A per-part coefficient set, only if another part is targeted (open question 3).

## 11. Open questions

1. **Tiles per type.** Each listed tile is one AOT kernel. How many tiles should a type carry? The code owners decide before
   the next tile-list change.
2. **List overfit.** The lists were chosen on the evaluation shapes. Should a held-out fold of shapes and models decide the
   next list change? The code owners decide before the next tile-list change.
3. **Other parts.** The device facts follow the part at run time, but the model coefficients describe one kernel on one
   target. Should there be a coefficient set per part, or should the solver refuse a part they weren't chosen for? The code
   owners decide before another target enables the solver.
4. **Shapes that lose against their pin.** Is the cause a missing model term or a missing tile? This is open until analysed;
   no PR depends on it.
