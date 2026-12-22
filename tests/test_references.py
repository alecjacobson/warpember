"""Inspect symbolic axis traces, split references and pruning decisions."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, nested, soup
from ember_warp.frontier import advance, root, tag
from ember_warp.planes import axis, det
from ember_warp.rings import Soup, get
from ember_warp.trace import hit
from tests.oracle import compare, decode, reference, require, select
from tests.random_scenes import bind_inputs
from tests.test_constructions import pool


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def frontier(data, cfg, op=0):
    """Return the exact lower-corner winding records before each split."""
    level = root(data)
    stats = {"levels": 0, "frontiers": []}
    operands = data.operand.numpy()
    rows = []
    for depth in range(cfg.max_depth + 1):
        plan, _ = tag(data, level, op, cfg, stats, depth)
        origins = level.pool.rings.numpy()["origin"]
        for node, counts in zip(level.nodes.numpy(), level.refs.numpy(), strict=True):
            start = node["start"]
            end = start + node["n"]
            rows.append(
                {
                    "depth": depth,
                    "w": counts.tolist(),
                    "lo": node["lo"].tolist(),
                    "hi": node["hi"].tolist(),
                    "operands": sorted(set(map(int, operands[origins[start:end]]))),
                    "faces": int(node["n"]),
                    "cut": int(node["cut"]),
                    "axis": int(node["axis"]),
                    "coord": int(node["coord"]),
                }
            )
        if plan is None:
            return rows
        level = advance(data, level, plan, cfg, lambda _: None)
    raise AssertionError("Subdivision exceeded its depth bound")


def child_records(device):
    """Verify all child references globally, including an exact wall projection."""
    a = box((0, 0, 0), (8, 8, 8))
    b = box((4, 2, 2), (7, 6, 6))
    data = bind_inputs([a, b], None, device)
    cfg = ew.Config(threshold=1, max_depth=6, max_replication=128, split="midpoint")
    rows = frontier(data, cfg)
    wall = False
    for row in rows:
        x, y, z = row["lo"]
        # The positive infinitesimals choose the half-open box convention.
        expected = [int(0 <= x < 8 and 0 <= y < 8 and 0 <= z < 8), int(4 <= x < 7 and 2 <= y < 6 and 2 <= z < 6)]
        require(row["w"] == expected, f"Reference mismatch at {row}")
        wall |= x == 4 and expected == [1, 1]
    require(wall, "Missing reference on the x=4 wall")
    return rows


def test_child_references(device):
    """Propagate the signed counts even when an integer corner touches the cutter."""
    child_records(device)


@wp.kernel(enable_backward=False)
def _trace_queries(data: Soup, results: wp.array2d[int]):
    t = wp.tid()
    r = data.rings[0]
    s = get(data.planes, r.s)
    a = axis(0, 5 if t == 1 else 1)
    b = axis(1, 1)
    if t == 0:
        a = axis(1, 2)
    results[t, 0] = det(a, b, s)
    results[t, 1] = int(hit(data, r, a, b, s, 1))
    results[t, 2] = int(hit(data, r, a, b, s, -1))


def test_invalid_swaps(device):
    """Reject singular and escaping line proposals before accepting an interior line."""
    data = pool(
        device, [(0, 0, 1, -1), (0, -1, 0, 0), (1, 0, 0, -3), (0, 1, 0, -3), (-1, 0, 0, 0)], [(1, [2, 3, 4, 5])]
    )
    values = wp.empty((3, 3), dtype=int, device=device)
    wp.launch(_trace_queries, 3, inputs=[data, values], device=device)
    np.testing.assert_array_equal(values.numpy(), [[0, 0, 0], [1, 0, 0], [1, 1, 1]])


def shortcut_records(device):
    """Compare the certified shortcut with unrestricted signed windings."""
    a = box((0, 0, 0), (8, 8, 8))
    clean = ew.boolean(bind_inputs([a], None, device), indicator=ew.UNION)
    crossing = soup([a, box((3, 3, 3), (10, 10, 10))])
    nested_a = nested()[0]
    records = []
    for label, data, meshes, jumps in [
        ("certified", ew.bind([clean]), [a], None),
        ("weighted", ew.bind([clean], jumps=[[2]]), [a], [[2]]),
        ("nested", bind_inputs([nested_a], None, device), [nested_a], None),
        ("crossing", bind_inputs([crossing], None, device), [crossing], None),
    ]:
        expected = reference(meshes, jumps)
        for enabled in [True, False]:
            result = ew.arrange(data, config=ew.Config(max_depth=0, shortcuts=enabled))
            compare(decode(result.numpy()), expected)
            direct = result.stats["direct_faces"]
            require(
                direct == (12 if enabled and label == "certified" else 0), f"Unsound or inactive shortcut for {label}"
            )
            records.append(
                {"class": label, "enabled": enabled, "direct": direct, "pairs": result.stats["pair_attempts"]}
            )
    return records


def test_certified_shortcuts(device):
    """Use a direct leaf only after a unit-jump selection certifies the boundary."""
    shortcut_records(device)


def pruning_records(device):
    """Compare a cutter-only node outside and inside the stock."""
    records = []
    for extent in (2, 12):
        meshes = [box((0, 0, 0), (extent,) * 3), box((8,) * 3, (9,) * 3)]
        data = bind_inputs(meshes, None, device)
        cfg = ew.Config(threshold=12, max_depth=10, max_replication=100, split="midpoint")
        rows = frontier(data, cfg, int(ew.DIFFERENCE))
        cutter = [r for r in rows if r["operands"] == [1]]
        require(len(cutter) == 1, "Expected one cutter-only node")
        row = cutter[0]
        require(
            row["w"] == [int(extent == 12), 0] and row["cut"] == (-1 if extent == 2 else 0),
            f"Wrong pruning decision {row}",
        )
        result = ew.boolean(data, indicator=ew.DIFFERENCE, config=cfg)
        compare(decode(result.numpy()), select(reference(meshes), lambda w: w[0] != 0 and not w[1]), oriented=True)
        flip = result.flip.numpy()[result.source.numpy() == 1]
        require(
            len(flip) == (0 if extent == 2 else 12) and np.all(flip == 1), "Wrong count or orientation of new walls"
        )
        records.append({**row, "cutter_walls": len(flip), "stock_width": extent})
    return records


def test_cutter_only_node(device):
    """Prune all cutter faces only when the fixed stock winding is zero."""
    pruning_records(device)
