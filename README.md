# warpember

Exact Boolean operations on oriented triangle soups, implemented in NVIDIA Warp for CPU and CUDA. This project implements the plane-based approach in [EMBER by Trettner, Nehring-Wirxel and Kobbelt](https://www.graphics.rwth-aachen.de/publication/03339/). It includes an independent rational oracle and a reproduction study.

**Exactness starts at the integer grid.** A cut vertex is the intersection of three integer planes. Native output is a collection of convex rings with signed plane references, source IDs and winding counts on both sides. T-junctions are allowed. You can subtract another tool from the result without rounding any intersections.

[Gallery](bench/README.md#figure-19) · [Verification](evidence/verification.md) · [Milling](evidence/milling/README.md) · [Finite paths](evidence/paper.md) · [Arithmetic timings](evidence/predicates.md) · [Progress](https://github.com/alecjacobson/warpember/issues?q=is%3Aissue)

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

## What a call guarantees

- Input must be a closed oriented chain after snapping. A closed chain may have self-intersections, nested components, reversed shells, repeated faces or T-junctions. Open edges, collapsed triangles and invalid references raise `GeometryError` with a typed status. `quarantine=True` explicitly records the indices of zero-area faces in `mesh.quarantined` and checks the remaining chain before returning it.
- The default 26-bit grid rounds each transformed component with `floor((x - origin) * (2**bits - 1) / length + 0.5)`. The length is the longest joint extent. Quantization can change topology. With no frame, inputs must already be integer coordinates with magnitude and per-mesh extent at most 67,108,863.
- `bind` uses one unit jump per operand by default. Give it an integer jump matrix to combine shells or layers. `arrange` keeps even canceled sheets. `boolean` can prune nodes with constant indicators. `DIFFERENCE` keeps the first operand outside every later operand. Intersection and union use signed nonzero membership. `select_layers(patches, [1,2,3,4])` thresholds the first component. Use an explicit enclosing solid for relative complements.
- A successful result has `status == Status.OK`. Failure never publishes a partial result. Keep device buffers immutable. `Mesh.numpy()` downloads exact data. Use `import_exact` to validate externally supplied packed rings and `bind` to reuse the unit boundary of a selected result. Only original attributes survive rebinding. The new operation computes its own winding vectors.
- Supply per-face `material` and per-triangle `uv` with shape `(n,3,2)` on import. `interpolate` returns corner weights, UVs and material IDs. `export` produces display positions, triangle indices, UVs and triangle materials. The fan triangulation is a view and can still have T-junctions.
- `Config(max_depth=0)` forces one leaf. Set `threshold`, `split`, `max_replication` and `max_depth` to control subdivision. `force_replay=True` starts with an undersized scratch list. `fast_trace=False` exercises the default global symbolic corner ray on every ordinary cell. `paper_only=True` instead tries bounded finite classification paths with an explicit failure on exhaustion.

The [implementation notes](docs/algorithm.md) cover signs, exact bounds, layout, shortcuts, failure handling and differences from the paper. [The benchmark guide](docs/experiments.md) describes the datasets, measurement scopes and reconstruction limits.

## Verification at a glance

Both CPU and CUDA passed an exact overlay for each of 1,000 seeded integer scenes, including mirrored layers, coincident surfaces and sub-grid slivers. The [reconstructed milling sequence](evidence/milling/README.md) checks all 270 exact subtractions against cumulative swept-volume geometry. Historical CPU timings and plotted coordinates are stored separately in [the paper targets](ember-paper-targets.json).

The reproductions use the authors' ordered pair list. The subtraction convention is inferred from the secondary runner. Original tool geometry, some model placements, comparator builds and the reference machine are unavailable. Treat the experimental results as measurements of this port. No equality of timings or original tessellations is implied.
