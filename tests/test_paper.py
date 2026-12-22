"""Exercise bounded finite paths and signed endpoint jumps independently of symbolic rescue."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import integration, sliver
from ember_warp.bsp import Node
from ember_warp.paper import event, leg, propose
from ember_warp.planes import axis
from ember_warp.rings import Soup, get
from tests.oracle import compare, decode, reference
from tests.random_scenes import bind_inputs, scene
from tests.test_constructions import pool


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _paths(clean: Soup, unsafe: Soup, results: wp.array[int]):
    node = Node()
    node.lo = wp.vec3i(0, 0, 0)
    node.hi = wp.vec3i(4, 4, 4)
    x = axis(0, 1)
    y = axis(1, 1)
    z = axis(2, 1)
    support = axis(2, 3)
    b = axis(1, 3)
    r = clean.rings[0]
    ordinary = propose(clean, node, x, y, z, axis(0, 3), b, support)
    singular = propose(clean, node, x, y, z, axis(1, 2), b, support)
    # R=(1,1,1) and a=x+y-6 give a first bend at (5,1,1).
    # Re-enter along a at (4,2,1), then turn toward z=3 at (3,3,1).
    a = get(clean.planes, 6)
    joined = propose(clean, node, x, y, z, a, b, support)
    rejected = propose(unsafe, node, x, y, z, a, b, support)
    results[0] = ordinary.reason
    results[1] = singular.reason
    results[2] = joined.reason
    results[3] = joined.connectors
    results[4] = rejected.reason
    results[5] = event(clean, r, leg(axis(0, 0), y, z, axis(2, 4)), False)
    results[6] = event(clean, r, leg(x, y, z, support), True)
    results[7] = event(clean, r, leg(x, y, axis(2, 4), support), True)
    results[8] = event(clean, r, leg(x, z, y, b), False)
    results[9] = event(clean, r, leg(x, y, z, support), False)
    results[10] = event(clean, r, leg(x, support, axis(1, -1), axis(1, 5)), False)
    results[11] = event(clean, r, leg(axis(0, 5), support, axis(1, -1), axis(1, 5)), False)
    results[12] = event(clean, r, leg(x, y, z, axis(2, 4)), False)


def path_records(device):
    """Return checked plane swaps, same-wall connections and isolated segment events."""
    equations = [
        (0, 0, 1, -3),
        (0, -1, 0, 0),
        (1, 0, 0, -4),
        (0, 1, 0, -4),
        (-1, 0, 0, 0),
        (1, 1, 0, -6),
        (0, 0, 1, -4),
        (0, 0, -1, 0),
    ]
    square = (1, [2, 3, 4, 5])
    clean = pool(device, equations, [square])
    unsafe = pool(device, equations, [square, (3, [8, 4, 7, 2])])
    results = wp.empty(13, dtype=int, device=device)
    wp.launch(_paths, 1, inputs=[clean, unsafe, results], device=device)
    codes = results.numpy().tolist()
    expected = [0, 1, 0, 1, 2, 3, -2, 2, 0, 3, 3, 0, -1]
    np.testing.assert_array_equal(codes, expected)
    labels = [
        "valid",
        "singular",
        "reconnected",
        "connector_count",
        "unsafe_wall",
        "edge",
        "endpoint_back",
        "endpoint_front",
        "parallel",
        "bend",
        "in_plane",
        "extension",
        "open_crossing",
    ]
    return [{"case": label, "code": value} for label, value in zip(labels, codes, strict=True)]


def test_paths(device):
    """Reject singular swaps, surface bends and unsafe wall travel while preserving signed hits."""
    path_records(device)


@pytest.mark.parametrize("fast,depth", [(True, 0), (False, 3)])
def test_finite_winding(device, fast, depth):
    """Compare shifted-plane endpoint counts and coverage against an exact independent overlay."""
    config = ew.Config(paper_only=True, fast_trace=fast, threshold=4, max_depth=depth)
    for meshes in (integration(), sliver()):
        data = bind_inputs(meshes, None, device)
        out = ew.arrange(data, config)
        compare(decode(out.numpy()), reference(meshes))
        np.testing.assert_equal(out.stats["rescues"], 0)
        np.testing.assert_equal(out.stats["paper_shifted"] > 0, True)
        np.testing.assert_equal(out.stats["paper_axis"] + out.stats["paper_shifted"], out.stats["cells"])


def test_exhaustion(device):
    """Raise a typed error for an insufficient finite path budget without a partial mesh."""
    data = bind_inputs(integration(), None, device)
    config = ew.Config(paper_only=True, fast_trace=False, path_attempts=1, max_depth=0)
    with pytest.raises(ew.GeometryError, match="TRACE_UNRESOLVED"):
        ew.arrange(data, config)


def test_finite_reference_transfer(device):
    """Transport a finite reference toward a skew cell when all initial orders leave the box."""
    _, meshes, jumps = scene(45)
    data = bind_inputs(meshes, jumps, device)
    options = {"threshold": 5, "max_depth": 3, "paper_only": True}
    with pytest.raises(ew.GeometryError, match="TRACE_UNRESOLVED"):
        ew.arrange(data, ew.Config(path_attempts=12, **options))
    result = ew.arrange(data, ew.Config(**options))
    np.testing.assert_equal(result.stats["paper_adjusted"] > 0, True)
    compare(decode(result.numpy()), reference(meshes, jumps))
