# warpember

Exact Boolean operations on oriented triangle soups, implemented in NVIDIA Warp for CPU and CUDA. This project implements the plane-based approach in [EMBER by Trettner, Nehring-Wirxel and Kobbelt](https://www.graphics.rwth-aachen.de/publication/03339/). It includes an independent rational oracle and a reproduction study.

**Exactness starts at the integer grid.** A cut vertex is the intersection of three integer planes. Native output is a collection of convex rings with signed plane references, source IDs and winding counts on both sides. T-junctions are allowed. You can subtract another tool from the result without rounding any intersections.

[CUDA performance](evidence/accelerated/README.md) · [Figures 1–26](figures/results/README.md) · [CPU and CUDA](evidence/comparison/README.md) · [Gallery](bench/README.md#figure-19) · [Verification](evidence/verification.md) · [Milling](evidence/milling/README.md) · [Finite paths](evidence/paper.md) · [Arithmetic timings](evidence/predicates.md) · [Progress](https://github.com/alecjacobson/warpember/issues?q=is%3Aissue)

[![Plate and architectural model before and after subtraction](bench/evidence/gallery-cuda1-1/fig01-1.png)](bench/README.md#figure-1-and-figure-15)

*Reconstructed plate cut using Markellov’s [Voronoi lamp](https://www.thingiverse.com/thing:584714). The adapted rendering is [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).*

## Try a difference

Run from the repository root with Python 3.11 or later and [uv](https://docs.astral.sh/uv/). A CUDA device is optional. The first call compiles the Warp modules.

```bash
uv sync --locked
uv run python -m ember_warp cases --verify --manifest cases/index.jsonl
uv run python -m ember_warp check --device cpu --suite exact --force-replay
```

The example uses integer coordinates. The two boxes have volume 64 and 16, with 8 units in common. Removing B leaves a notch in A with volume 56.

```python
import ember_warp as ew
from cases.fixtures import integration

device = "cpu"  # or "cuda:0"
a, b = [ew.import_triangles(v, f, source=i, device=device) for i, (v, f) in enumerate(integration())]
scene = ew.bind([a, b])
result = ew.boolean(scene, ew.DIFFERENCE)
ew.verify(result)
print(result.n, result.stats["bsp_splits"])
ew.save(result, "notch.npz")
stock = ew.load("notch.npz", device=device)
```

For floating coordinates, use one joint frame for every pose in a sequence. Optional transforms are affine 3 × 4 row matrices or four columns of three entries. Transform order and each indexed vertex are preserved.

```python
frame = ew.joint_frame([(va, transform_a), (vb, transform_b)], device=device)
a = ew.import_triangles(va, fa, frame=frame, source=0, transform=transform_a, device=device)
b = ew.import_triangles(vb, fb, frame=frame, source=1, transform=transform_b, device=device)
patches = ew.arrange(ew.bind([a, b]))
union = ew.select(patches, ew.UNION)
common = ew.select(patches, ew.INTERSECTION)
difference = ew.select(patches, ew.DIFFERENCE)
```

### Keep repeated CUDA calls on the device

For two freshly imported triangle operands with default unit jumps, `boolean` uses the CUDA pair solver automatically on a nonempty CUDA scene. This requires CUDA graph conditional nodes (CUDA 12.4 or newer). Pass an explicit `Config()` for the configurable subdivision solver. CPU, custom jumps, iterated exact meshes, and `arrange` continue to use that solver.

```python
scene = ew.bind([a, b])
plan = ew.PairPlan(scene, ew.DIFFERENCE)
device_result = plan.launch()  # enqueues the full Boolean, no host read
# Pass device_result to another Warp kernel on the same stream.
mesh = plan.mesh()             # reads only the final status and sizes
```

Use `plan.launch(other_scene)` to copy a replacement pair on the same CUDA device with the same combined triangle count. Either operand may change size. Later calls to `plan.launch()` use the most recently supplied pair. Every launch rebuilds the hierarchy and reconstructs the full output. The graph and scratch allocations are reusable. Keep the plan alive through device consumption. The next launch overwrites both the device result and the sized mesh views.

A kernel taking `result: ew.DeviceResult` must check `result.counts[3]` first. On success (zero), the first three entries give live lengths of `result.pool.rings`, `result.pool.edges` and `result.pool.planes`. The ring count applies to `result.attrs`, `result.front` and `result.back`. On failure the three counts are zero. Code 1 means capacity exhaustion, code 2 an invariant failure. `mesh()` turns failures into typed exceptions. For capacity exhaustion, retry with a larger `PairPlan(scene, indicator, capacity=2 * plan.capacity)`. The one-shot `boolean` grows its workspace automatically. Setup, import, and converting results to host arrays have separate costs.

### Reuse an operand across pairings

For an immutable collection of nonempty CUDA triangle imports in one grid frame, index each operand once. Each index holds only that operand's spatial data, self contacts and centroid winding contributions. Index construction reads device counts for allocation. Plan construction binds the inputs and captures the graph.

```python
left = ew.MeshIndex(a)
right = ew.MeshIndex(b)
indexed = ew.IndexedPlan(left, right, ew.DIFFERENCE)
device_result = indexed.launch()
mesh = indexed.mesh()  # optional host read of final sizes and status
```

Each launch recomputes cross contacts, partitions, winding labels, selection and packed output on the device. Keep the original meshes immutable and the plan alive until all consumers finish. A second plan can pair either index with a different partner. Use a separate plan per concurrent stream. The output lifetime, device status and capacity rules are the same as for `PairPlan`. Use `PairPlan.launch(other_scene)` when the inputs themselves change.

### Run distinct pairs concurrently

Build one indexed plan per pair on the current CUDA stream. The following example enqueues each plan once and joins the workers on the device. Keep the plans and workers alive and consume the outputs on the original stream before the next submission. Each concurrent plan needs its own scratch space.

```python
import warp as wp

# left and right are independent mesh indexes on the same device.
plans = [ew.IndexedPlan(a_index, b_index, ew.DIFFERENCE)
         for a_index, b_index in [(left, right), (right, left)]]
main = wp.get_stream(left.mesh.device)
workers = [wp.Stream(main.device) for _ in plans]
ready = main.record_event()
outputs = []
for worker, plan in zip(workers, plans, strict=True):
    worker.wait_event(ready)
    with wp.ScopedStream(worker, sync_enter=False, sync_exit=False):
        outputs.append(plan.launch())
for worker in workers:
    main.wait_stream(worker)
# On main, check each output.counts[3] before consuming it.
```

## What a call guarantees

- Input must be a closed oriented chain after snapping. A closed chain may have self-intersections, nested components, reversed shells, repeated faces or T-junctions. Open edges, collapsed triangles and invalid references raise `GeometryError` with a typed status. `quarantine=True` explicitly records the indices of zero-area faces in `mesh.quarantined` and checks the remaining chain before returning it.
- The default 26-bit grid rounds each transformed component with `floor((x - origin) * (2**bits - 1) / length + 0.5)`. The length is the longest joint extent. Quantization can change topology. With no frame, inputs must already be integer coordinates with magnitude and per-mesh extent at most 67,108,863.
- `bind` uses one unit jump per operand by default. Give it an integer jump matrix to combine shells or layers. `arrange` keeps even canceled sheets. `boolean` can prune nodes with constant indicators. `DIFFERENCE` keeps the first operand outside every later operand. Intersection and union use signed nonzero membership. `select_layers(patches, [1,2,3,4])` thresholds the first component. Use an explicit enclosing solid for relative complements.
- A successful result has `status == Status.OK`. Failure never publishes a partial result. Keep device buffers immutable. `Mesh.numpy()` downloads exact data. Use `import_exact` to validate externally supplied packed rings and `bind` to reuse the unit boundary of a selected result. Only original attributes survive rebinding. The new operation computes its own winding vectors.
- Supply per-face `material` and per-triangle `uv` with shape `(n,3,2)` on import. `interpolate` returns corner weights, UVs and material IDs. `export` produces display positions, triangle indices, UVs and triangle materials. The fan triangulation is a view and can still have T-junctions.
- `Config(max_depth=0)` forces one leaf. Set `threshold`, `split`, `max_replication` and `max_depth` to control subdivision. `force_replay=True` starts with an undersized scratch list. `fast_trace=False` exercises the default global symbolic corner ray on every ordinary cell. `paper_only=True` instead tries bounded finite classification paths with an explicit failure on exhaustion.

The [implementation notes](docs/algorithm.md) cover signs, exact bounds, layout, shortcuts, failure handling and differences from the paper. [The benchmark guide](docs/experiments.md) describes the datasets, measurement scopes and reconstruction limits.

## Results

The [CUDA comparison](evidence/accelerated/README.md) measured **0.220 ms** geometrically for an isolated solve with independently indexed operands. The [single-pass measurement](evidence/distinct/) sustained **224.75 million input triangles/s**, with each independent pair submitted once per timing window. The ratios are 7.28× for isolated latency and 15.0× for concurrent throughput against the historical parallel CPU results in Figure 13, on different hardware. Including index preparation and graph capture after import gives an [estimated 4.31 ms for one synchronized call](evidence/accelerated/README.md#setup-and-reuse).

The dynamic graph rebuilt its hierarchy on every call in **0.429 ms** geometrically, or **0.468 ms** including replacement of both operands on the GPU. All 988 successful results matched the [validated outputs](evidence/resident-check/README.md) byte for byte. The [earlier graph](evidence/resident-time/README.md) measured 0.729 ms for resident execution.

In the original subdivision study we ran all 1,000 ordered pairs from the authors’ supplement. On **988 pairs**, both Warp backends produced a verified closed boundary. Of those results, 986 matched byte for byte. The other two had different subdivisions and passed full exact comparisons of oriented coverage and winding labels. **Twelve pairs failed strict input checks** when triangles collapsed during quantization. A separate opt-in experiment removed those faces and passed on both devices. The original failures remain in the [case table](evidence/comparison/paired.csv).

| Study | What the measurements establish |
| --- | --- |
| [Exact verification](evidence/verification.md) | 1,000 seeded scenes on each backend passed the independent rational oracle. Fixtures include nested and reversed shells, coincident faces, signed winding jumps and sub-grid slivers. |
| [Earlier subdivision latency](evidence/latency/README.md) | The seven-repetition CUDA series had a 225.14 ms median and a 763.88 ms 95th percentile across successful cases. Every output digest matched the separate survey. |
| [Matched devices](evidence/comparison/README.md) | Across paired single samples the geometric mean CPU time was 4.99× the CUDA time. Four cases were faster on CPU. |
| [Milling](evidence/milling/README.md) | The reconstructed cutter sequence passed an independent cumulative comparison at every step. Eighteen full 270-step trajectories matched those buffers. |
| [Controls](evidence/policy/README.md) | The local BSP took longer than classification on 21 of 23 profiled cases. All 65 distinct policy outputs passed exact overlays. |
| [Worker scaling](evidence/subtrees/README.md) | All 432 trials with queued sibling subtrees matched the serial Warp outputs. The best geometric mean was 5.11× at 16 processes relative to one process. |
| [Gallery](bench/README.md#gallery-recipes) | All ten Figure 19 reconstructions ran on CUDA. The UV example logs the original chair’s open boundary and separately tests its closed components. |

These experiments used a four-core CPU quota and an RTX PRO 6000 Blackwell MIG slice. GPU timing jobs held a cooperative exclusive lock. GPU process visibility was limited, so hardware-wide isolation could not be established. The linked reports include CPU throttling and scheduling details.

### Reproduction limits

The subtraction convention is inferred from the secondary runner. The drill, some scene placements and cameras are reconstructions. [Historical CPU timings and digitized coordinates](ember-paper-targets.json) remain separate from this port’s measurements. A literal reference rerun requires [original inputs, executables and hardware](https://github.com/alecjacobson/warpember/issues/25). [Hardware profiling](https://github.com/alecjacobson/warpember/issues/26) needs access to performance counters. The paper comparison uses historical aggregates. [Pooled stream-order diagnostics](https://github.com/alecjacobson/warpember/issues/41) remain unresolved under Compute Sanitizer.

Rebuild the [figure ledger](figures/results/README.md) and the paired comparison without downloading any mesh assets.

```bash
uv run python -m ember_warp reproduce --figures 1-26 --include-threshold --out runs/figures
uv run python -m bench.consistency --out runs/paired
```
