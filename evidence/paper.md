# Finite paths in a leaf

`Config(paper_only=True)` selects bounded, finite local paths for cell
classification. Subdivision still uses symbolic lower-corner references.
Each finite starting point lies in the open node box. Exact support signs
must match those at the inherited symbolic reference on every local
polygon. This proves that the straight segment connecting the two
references crosses no surface. Failure to certify a finite start or
to find a valid path raises `TRACE_UNRESOLVED`.

Two optional fast trials use the rounded vertex mean and both transverse
axis orders. The default 32 general trials shift the two edge constraints
at a genuine corner by positive integer offsets, scaling each plane by a
power of two within the normal and offset bounds. Six reference orders
and two target orders give twelve combinations. After the first twelve
trials, alternate groups of twelve may first move two coordinates of the
reference toward the chosen corner. This is a port extension. Both extra
legs are finite, strictly in the leaf box, and validated together with the
three plane exchanges. A failure on any leg discards all counts.

Every clipped excursion must leave and re-enter through the same wall.
The connecting segment on that wall must be free of surface contacts
against **all original faces**, including omitted siblings. Unclipped
bends must be in the open box. A contact with a polygon edge, a bend on
a surface or a nonsimple endpoint rejects the path. A hit on a supporting
extension outside the polygon is harmless. Open crossings contribute
their signed jumps to both sides. At the final endpoint, only strict
interior hits on coincident supports contribute to the side reached
after crossing the target. See [the finite implementation](../ember_warp/paper.py)
and [direct path tests](../tests/test_paper.py).

## CPU comparison

All 1,000 seeded scenes below agreed with the default symbolic solver by
two-way exact overlay including winding labels. Across 75,818 cells,
36,642 witnesses used the rounded centroid and 39,176 used shifted planes.
There were 7,938 accepted same-wall connectors and 146 accepted reference
adjustments. The bounded path rejected 86,867 singular proposals, 77,136
outside or disconnected proposals and 9,020 ambiguous contacts. No scene
exhausted the default budget in this sample. The direct tests also
exercise explicit budget exhaustion. The sample does not establish a
universal finite retry bound.

The comparison uses the same seeded inputs as the independent rational
checks, with even indices in one leaf and odd indices forced through
up to three levels. Replay it from the repository root.

```bash
uv run python - <<'PY'
from collections import Counter

import ember_warp as ew
from tests.oracle import compare, decode
from tests.random_scenes import bind_inputs, scene

totals = Counter()
for i in range(1000):
    _, meshes, jumps = scene(i)
    data = bind_inputs(meshes, jumps, "cpu")
    options = dict(max_depth=3 * (i % 2), threshold=5)
    finite = ew.arrange(data, ew.Config(paper_only=True, **options))
    symbolic = ew.arrange(data, ew.Config(**options))
    compare(decode(finite.numpy()), decode(symbolic.numpy()))
    totals.update({k: v for k, v in finite.stats.items() if k.startswith("paper_")})
print(totals)
PY
```
