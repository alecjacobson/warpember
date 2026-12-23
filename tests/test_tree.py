"""Check integer hierarchy topology, inclusive traversal and replay against independent references."""

import os
from bisect import bisect_left

import numpy as np
import pytest
import warp as wp

from ember_warp.model import GeometryError, Status
from ember_warp.tree import Tree, allocate, build


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def _reference(points, bits):
    lo = points.min(axis=1).astype(np.int64)
    hi = points.max(axis=1).astype(np.int64)
    if bits is None:
        offset = lo.min(axis=0)
        extent = np.maximum(hi.max(axis=0) - offset, 1)
        centers = np.minimum((lo + hi - 2 * offset) * 512 // extent, 1023)
    else:
        centers = (lo + hi) * 512 >> bits
    codes = sum(((centers[:, k] >> b) & 1) << (3 * b + k) for b in range(10) for k in range(3))
    order = np.argsort(codes, kind="stable")
    # Appending the rank makes the Patricia trie unique even when all
    # triangles coincide. Split on the highest differing bit recursively.
    keys = ((codes[order] << 30) | np.arange(len(points))).tolist()
    count = 2 * len(points) - 1
    lower = np.empty((count, 3), dtype=np.int64)
    upper = np.empty_like(lower)
    child = np.empty(count, dtype=np.int64)
    skip = np.empty_like(child)
    span = np.empty_like(child)
    width = np.ones_like(child)

    def visit(node, first, end, escape):
        skip[node] = escape
        if end - first == 1:
            face = order[first]
            child[node] = -1 - face
            lower[node] = lo[face]
            upper[node] = hi[face]
            span[node] = np.max(hi[face] - lo[face])
        else:
            width[node] = end - first if node == first else first - end
            bit = (keys[first] ^ keys[end - 1]).bit_length() - 1
            boundary = (keys[end - 1] >> bit) << bit
            split = bisect_left(keys, boundary, first, end)
            left = split - 1 if split > first + 1 else len(points) - 1 + first
            right = split if split + 1 < end else len(points) - 1 + split
            child[node] = left
            visit(left, first, split, right)
            visit(right, split, end, escape)
            lower[node] = np.minimum(lower[left], lower[right])
            upper[node] = np.maximum(upper[left], upper[right])
            span[node] = max(span[left], span[right])

    visit(0, 0, len(points), -1)
    return order, lower, upper, child, skip, span, width


def _check_tree(tree, points, bits):
    nodes = tree.nodes.numpy()
    np.testing.assert_equal(nodes.itemsize, 32)
    actual = [
        tree.order.numpy(),
        nodes["lo"],
        nodes["hi"],
        nodes["child"],
        nodes["skip"],
        tree.max_size.numpy(),
        tree.width.numpy(),
    ]
    for field, expected in zip(actual, _reference(points, bits), strict=True):
        np.testing.assert_array_equal(field, expected)


@wp.kernel(enable_backward=False)
def _query(tree: Tree, boxes: wp.array2d[wp.vec3i], found: wp.array2d[int]):
    i = wp.tid()
    node = int(0)
    while node >= 0:
        entry = tree.nodes[node]
        lower = entry.lo
        upper = entry.hi
        child = entry.child
        node = entry.skip
        if wp.max(lower, boxes[i, 1]) == boxes[i, 1] and wp.min(upper, boxes[i, 0]) == boxes[i, 0]:
            if child < 0:
                found[i, -1 - child] = 1
            else:
                node = child


def test_bounds_and_threading(device):
    """Match every node to a recursive radix trie including duplicate codes and signed limits."""
    rng = np.random.default_rng(3530181)
    for n in (1, 2, 3, 7, 8, 9, 63, 64, 65, 510, 513, 4096, 4097):
        points = rng.integers(-(2**31), 2**31, (n, 3, 3), dtype=np.int32)
        points[0, 0] = np.iinfo(np.int32).min
        points[0, 1] = np.iinfo(np.int32).max
        points[2::3] = points[0]
        if n in (7, 65):
            points[:, :, 1] = 0
        buffer = wp.array(points, dtype=wp.vec3i, device=device)
        tree = build(allocate(n, device), buffer)
        _check_tree(tree, points, None)


def test_inclusive_queries(device):
    """Compare stackless device traversal to exhaustive closed-box overlap tests."""
    rng = np.random.default_rng(3530181)
    n = 1025
    points = rng.integers(0, 2**26 - 512, (n, 1, 3), dtype=np.int32)
    points = points + rng.integers(0, 512, (n, 3, 3), dtype=np.int32)
    probes = np.sort(rng.integers(0, 2**26, (128, 2, 3), dtype=np.int32), axis=1)
    # Exact contact at either box corner, one point outside, and all faces.
    probes[:16] = points[:16].min(axis=1, keepdims=True)
    probes[16:32] = points[16:32].max(axis=1, keepdims=True)
    probes[32] = -1
    probes[33] = [[0] * 3, [2**26 - 1] * 3]
    tree = build(allocate(n, device), wp.array(points, dtype=wp.vec3i, device=device), bits=26)
    _check_tree(tree, points, 26)
    queries = wp.array(probes, dtype=wp.vec3i, device=device)
    found = wp.zeros((len(probes), n), dtype=int, device=device)
    wp.launch(_query, len(probes), inputs=[tree, queries, found], device=device)
    overlap = (points.max(axis=1) >= probes[:, :1]) & (points.min(axis=1) <= probes[:, 1:])
    np.testing.assert_array_equal(found.numpy(), np.all(overlap, axis=2))


def test_rebuild(device):
    """Replay one fixed-size build across shuffled, coincident and rescaled geometry."""
    rng = np.random.default_rng(3530181)
    n = 2049
    workspace = allocate(n, device)
    corners = wp.zeros((n, 3), dtype=wp.vec3i, device=device)
    with wp.ScopedDevice(device):
        for bits in (None, 26):
            build(workspace, corners, bits)
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                    build(workspace, corners, bits)
            for scale in (2**26, 1, 5):
                points = rng.integers(0, scale, size=(n, 3, 3), dtype=np.int32)
                corners.assign(points)
                if wp.get_device(device).is_cuda:
                    wp.capture_launch(capture.graph)
                else:
                    build(workspace, corners, bits)
                _check_tree(workspace.tree, points, bits)


def test_validation():
    """Reject invalid counts, coordinate types, grid hints and stale workspaces before launches."""
    with pytest.raises(ValueError, match="at least one"):
        allocate(0, "cpu")
    with pytest.raises(TypeError, match="integer"):
        allocate(True, "cpu")
    with pytest.raises(GeometryError) as error:
        allocate(2**31 // 3 + 1, "cpu")
    np.testing.assert_equal(error.value.status, Status.CAPACITY)
    workspace = allocate(2, "cpu")
    with pytest.raises(ValueError, match="expected"):
        build(workspace, wp.empty((3, 2), dtype=wp.vec3i, device="cpu"))
    with pytest.raises(TypeError, match="wp.vec3i"):
        build(workspace, wp.empty((2, 3), dtype=wp.vec3, device="cpu"))
    with pytest.raises(ValueError, match="bits"):
        build(workspace, wp.empty((2, 3), dtype=wp.vec3i, device="cpu"), bits=27)
