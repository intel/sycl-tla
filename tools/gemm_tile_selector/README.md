# Training the learned GEMM tile selector

The built-in learned tile selector (`applications/gemm/runner/gemm_tile_nn.hpp`) predicts the time
of each compiled tile of a GEMM type and picks the fastest. These scripts produce its weights
(`gemm_tile_nn_weights.hpp`) and its list of trained tiles (`gemm_tile_nn_tiles.hpp`) from timed
00_gemm runs on hardware. The repository carries no measurements: only these scripts, the shape lists
in `benchmarks/config_files/00_gemm/`, and one synthetic CSV for the smoke test.

The model's inputs are computed only by the C++ header `runner/gemm_tile_nn_features.hpp`; the
scripts call it through the host tool `applications/gemm/tools/gemm_tile_nn_features.cpp`, built
on the fly with `g++` (or `$CXX`) into a temp dir, or given with `--features-tool`. The compiled tile
lists, the cost model's pick and the hybrid's constants come from
`applications/gemm/tools/gemm_tile_solver_tool.cpp` the same way (`--solver-tool`).

```
pip install -r requirements.txt
```

## 1. Collect

Write a sweep: every compiled tile of the type's list pinned with `--tile=`, per shape, with
`--iterations=5 --verify=none`, after one unpinned line from which the run reports the device facts.

```
python3 collect.py configs --shapes <00_gemm config files> --out sweep.in    # shapes of benchmarks/config_files/00_gemm/
python3 collect.py configs --random 500 --seed 1 --out random.in      # random legal shapes
python3 collect.py configs --random 200 --seed 2 --dtypes float8 mxfloat8 --m 1-16 \
    --n 4096,8192,14336-28672 --k 1024-8192 --out focus.in             # the same, focused
CUTLASS_GEMM_TILE_SELECTOR_VERBOSE=1 <00_gemm benchmark> --config_file=sweep.in > sweep.log 2>&1
python3 collect.py parse --log sweep.log --config sweep.in --out sweep.csv [--run-group NAME]
```

`--random` draws the types in turn over four M bands (1-16, 17-256, 257-4096, 4097-65536), N a
multiple of 16 and K of 256; the scalar-scale-A types take M 1..3 and N, K multiples of 256 from
1024. To focus a sweep on a weak spot: `--dtypes` lists the types (the draw alternates over them),
and `--m`, `--n`, `--k` each take a comma list of values and `LO-HI` ranges. For M every item is a
band, used in turn with the types (a value is a band of one; a range is drawn uniformly when its upper
end is at most 16, else log-uniformly; a type with no legal shape in a band, such as a scalar-scale-A
type outside M 1..3, skips that band and a type left with no band is dropped, with a note); for N and K one
item is picked at random per shape and a range is drawn log-uniformly, rounded to the multiples
above. `--seed` fixes the draw; the same options give the same shapes, and without the focus
options the draw is the one the anchors of `train.py --finetune` use. The options conflict with
`--shapes`. A focus no shape fits (a type that needs M 1..3 with `--m 4097-65536`) stops with an
error.

`parse` matches the log's rows to the config lines in order and writes the timing CSV
`dtype,M,N,K,tile,us,xe_cores,eus_per_xe_core,llc_bytes,clock_mhz,memory_bytes,memory_bus_bits,memory_clock_mhz,run_group`.
The device facts are the ones the run printed (`[xe-gemm] tile-select device ...`), never typed in.
With several `--log`, `--run-group` takes one name per log, in the order of the logs (repeat a name
to put several logs in one run group); a single name for several logs is an error. Without it the
run group of a log is its file name, and two logs with the same file name are an error.
A log with an `ERROR OCCURRED` line is dropped whole: after a device fault every later row errors
and the process still exits 0.

Rules for data that will be ranked together: one device and one build per run group; a different
device, build or date is another `--run-group` (rows of two run groups are never ranked against each
other). Sanity and verification runs are not timing data.

## 2. Train

```
python3 train.py --data sweep.csv random.csv --out model.npz
```

- Target: log(us / roofline us) of each (shape, tile, device); the roofline and the inputs are the
  feature header's.
- Loss: per-row squared log error plus a listwise softmax ranking loss over the tiles of each group
  (one device, one run group, one shape); groups of fewer than 3 tiles are dropped.
- `--seeds` teacher nets (default 15), distilled into one student net on the training rows plus
  `--aug` (default 3000) unmeasured shapes near them (M, N, K each scaled by a factor in [1/2, 2],
  every candidate tile). One student keeps the run-time cost of one net.
- Inputs constant over the training rows (e.g. a device fact when all rows come from one device) are
  zeroed. The device-fact inputs keep a fixed mu 0 / sd 1 (never fitted), so the weights header
  carries no device number; export.py refuses a model that breaks this.
- `--weight 'GLOB=W'` weights the groups whose run group matches GLOB in the loss.
- Deterministic on CPU: the same rows and options give the same model id.

**Hold-out is by layer and device, (device, dtype, N, K)**, never by row or shape: the model sees a
layer's weight matrix at several M and interpolates along M almost for free, so holding out single
shapes of a trained layer measures interpolation, not generalisation. The device is the device
facts a row carries (cards that report the same facts are one device), so the same layer can be held out on one device and trained on another (the
other device's rows of it stay in training). A `heldout` column (1 = never fitted) is used if the
CSV has one; all rows of one (device, dtype, N, K) key must agree. Without the column,
`--holdout` percent of the layers (default 20) by a hash of the layer: the same layers on every
device, and adding a device to the data does not move the split of the others. A data set of one
device splits as before. The hold-out is per device: a layer held out on one device but trained on
another makes the first device's score optimistic (the net has seen the layer elsewhere), and the
shipped model was held out per device. `evaluate.py --heldout` scores the rows the model's held-out
(device, layer) keys name; a model saved before the hold-out was by device lists layers only, and
those count on every device. Fix the split and the seed you will export before looking at the
scores; a held-out set that has been looked at many times is no longer held out.

### Fine-tuning the shipped weights

The repository carries the weights but not the timing data they were trained on, so a full
retrain needs every sweep again. To add a new device, new shapes or a re-timed tile, fine-tune the
in-tree model on the new CSVs alone:

```
python3 train.py --finetune --data new_sweep.csv --out model.npz \
    --anchor-devices 'xe_cores=..,eus_per_xe_core=..,llc_bytes=..,clock_mhz=..'
```

- Starts from `--init` (default: the in-tree `gemm_tile_nn_weights.hpp`, with
  `gemm_tile_nn_tiles.hpp` beside it; an .npz from train.py works too) and keeps its input scaling
  (mu, sd, zeroed inputs), so the inputs mean the same as before. A device fact the starting model
  never saw vary (zeroed) becomes an input once the new data or the anchors vary it. One net, no
  teachers.
- **Anchors** stand in for the old data: `--anchor` random shapes (default 3000) x every compiled
  tile of their dtype, on every device in the new CSVs and every `--anchor-devices` entry, with the
  starting model's own predictions as the target. They keep the model where the new data says
  nothing. List every device the weights serve in `--anchor-devices` (the facts the runner queries,
  `query_device_facts` in `gemm_launch.hpp`; unlisted facts are 0); a served device that is neither
  in the new data nor listed is not protected. `--anchor-weight` (default 1) is an anchor group's
  loss weight against a new group's; `--anchor 0` turns the anchors off, and the model then drifts
  on everything the new data does not cover.
- Defaults are smaller steps: `--epochs 60`, `--lr 5e-4`.
- The trained-tiles table adds the new rows to the starting model's counts; the header says
  `Fine-tuned from <model id>`.
- A change of the feature set or the net size needs a full retrain (train.py refuses), and so do
  the from-scratch options `--hidden`, `--student-hidden`, `--seeds`, `--aug` and `--jobs`.
- The .npz's held-out layers are those of the new data only: the starting model's are not known.
- Starting from the header, every tile it lists stays trained; an .npz start carries its row counts,
  so its tiles below `--min-rows` can still reach the count with the new rows.

Evaluate as below, on held-out data of every served device (the old devices too, to see that the
fine-tune kept them), and run the hardware gate before shipping.

## 3. Evaluate

```
python3 evaluate.py model.npz --data heldout_sweep.csv --cost-model
python3 evaluate.py model.npz --data sweep.csv random.csv --heldout --hybrid
```

Per group the model picks among the timed tiles. Metrics, per dtype and overall:

- regret = time of the picked tile / fastest time of the group; **geomean regret %**;
- **top-1 %**: share of groups where the pick is the fastest tile;
- **within 2 %**: share with regret <= 2 %, about the noise of a 5-iteration measurement;
- with `--cost-model`, the same for the cost model's pick (`gemm_tile_solver_tool select` on the
  group's device facts: XeCores, EUs, last-level cache and the DPAS rate the run reported, from which
  the tool derives the device class the runtime uses) and the geomean speedup of the model's pick
  over it;
- with `--hybrid` (it includes `--cost-model`), the same for the runtime's default policy, the
  hybrid (`gemm_solver.hpp`, `kHybrid`), next to the model alone and the cost model, all three on
  the groups whose cost-model pick is a measured tile (and, for a type the model supports, whose
  sweep holds every compiled tile of the type, as the runtime scores them all; the groups left out
  are counted in the output), and the geomean speedup of the hybrid over
  each. The hybrid is the model's pick, unless the model predicts the cost model's pick within a
  margin of its own, or the problem is narrow-N and the pick's tile is far wider than N (then the
  cost model's pick runs), or the type has a compiled tile the model has fewer than `--min-rows`
  (default as in `export.py`) training rows for (the cost model picks the type; the output names
  these types). The margin and the narrow-N gate are read from the headers through
  `gemm_tile_solver_tool hybrid-gate`, so a change of the constants there changes the score;
  `--margin` tries another margin. The rule itself, the order in which the three conditions apply,
  is written out in `evaluate.hybrid_picks()` and follows `gemm_tile_solve.hpp`; change both
  together. "The hybrid beats the cost model" means its geomean regret is below the cost model's on
  the same groups.

Train with a few seeds (`--seed0`) and compare the spread, not one number. Offline regret is
necessary, not sufficient: confirm on hardware, unpinned, against the cost model on the same device
and queue.

## 4. Export

```
python3 export.py headers model.npz --out-dir ../../applications/gemm/runner
python3 export.py golden model.npz --test ../../test/unit/gemm_tile_selector/test_gemm_tile_nn.cpp \
    --device xe_cores=16,eus_per_xe_core=8,llc_bytes=16777216,clock_mhz=2000,memory_bytes=68719476736
```

`headers` writes both runner headers with one model id (a `static_assert` refuses a mismatched pair).
`gemm_tile_nn_tiles.hpp` lists the (type, tile) pairs with at least `--min-rows` (default 20) training
rows; the learned solver treats any other candidate as unsupported, so the cost model picks those
problems until a sweep measures the tile. `golden` prints the test's `kGolden` rows for that device.
Then build and run the gemm_tile_selector unit tests.

## Tests

```
python3 tests/test_smoke.py
python3 tests/test_tools.py
```

`test_tools.py` checks the scoring and collection logic on synthetic data.

### Smoke test

Host-only, a few seconds: builds the features tool, trains a tiny model on
`tests/synthetic_measurements.csv` (made-up times from `tests/make_synthetic.py`), exports it,
rebuilds the tool against the exported headers and checks that the Python and C++ predictions and
picks agree. It also reads the exported header back (`common.read_model`), fine-tunes from it and
exports the result. `CMakeLists.txt` adds both tests to CTest when numpy, pandas and torch import.
