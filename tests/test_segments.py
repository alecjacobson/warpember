"""Check exact finite-cut endpoint references for original grid triangles."""

import os

import numpy as np
import pytest
import warp as wp

from ember_warp.planes import Plane
from ember_warp.rings import soup
from ember_warp.segments import interval
from tests.oracle import cross, direction, dot, evaluate, meet, negate, require
from tests.test_contact import _pack


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _chords(planes: wp.array[Plane], tasks: wp.array[wp.vec2i], results: wp.array[wp.vec2i]):
    i = wp.tid()
    results[i] = interval(planes, tasks[i][0], tasks[i][1])


def _decode(plane):
    a, b, c, lo, mid, hi = map(int, plane)
    magnitude = lo | (mid << 32) | ((hi & 0x7FFFFFFF) << 64)
    return a, b, c, -magnitude if hi >> 31 else magnitude


def _check(points, coplanar, device):
    corners = wp.array(points.reshape(-1, 3, 3), dtype=wp.vec3i, device=device)
    n = len(corners)
    pool = soup(n, 3 * n, wp.empty(4 * n, dtype=Plane, device=device), device)
    wp.launch(_pack, n, inputs=[corners, pool], device=device)
    tasks = [
        (owner, sign * (4 * (owner ^ 1) + k))
        for owner in range(n)
        for k in ((2, 3, 4) if coplanar else (1,))
        for sign in (-1, 1)
    ]
    jobs = wp.array(tasks, dtype=wp.vec2i, device=device)
    results = wp.empty(len(tasks), dtype=wp.vec2i, device=device)
    wp.launch(_chords, len(tasks), inputs=[pool.planes, jobs, results], device=device)
    planes = [None, *map(_decode, pool.planes.numpy())]
    for (owner, cut), refs in zip(tasks, results.numpy(), strict=True):
        s = planes[4 * owner + 1]
        p = planes[cut] if cut > 0 else negate(planes[-cut])
        axis = cross(s, p)
        edges = [4 * i + k for i in (owner, owner ^ 1) for k in (2, 3, 4)]
        # Enumerate all transverse edge intersections, keep feasible ones
        # and reject segments lying on the boundary of the owner.
        candidates = {meet(s, p, planes[edge]) for edge in edges if dot(axis, planes[edge]) != 0}
        ends = {v for v in candidates if all(evaluate(planes[e], v) <= 0 for e in edges)}
        on_edge = any(all(evaluate(planes[e], v) == 0 for v in ends) for e in edges[:3])
        if len(ends) < 2 or on_edge:
            require(tuple(refs) == (0, 0), "Expected an empty chord")
            continue
        require(all(e in edges for e in refs), "Invalid segment endpoint reference")
        a, b = [meet(s, p, planes[e]) for e in refs]
        require(ends == {a, b} and dot(axis, direction(a, b)) > 0, "Incorrect finite chord or orientation")


def test_chords(device):
    """Compare rational endpoints on opposite windings, shared edges, vertex ties and full-scale cuts."""
    rng = np.random.default_rng(5914842)
    for coplanar in (True, False):
        points = rng.integers(0, 1 << 26, size=(512, 2, 3, 3), dtype=np.int64)
        if coplanar:
            points[:, :, :, 2] = 5
        points[:128, 1, 0] = points[:128, 0, 1]
        points[128:256, 1, :2] = points[128:256, 0, :2]
        points[256:320, 1] = points[256:320, 0, ::-1]
        a = [[0, 0, 0], [8, 0, 0], [0, 8, 0]]
        if coplanar:
            points[-2] = [a, [[1, 1, 0], [2, 1, 0], [1, 2, 0]]]
            points[-1] = [a, [[8, 0, 0], [8, 8, 0], [0, 8, 0]]]
        else:
            points[-2] = [a, [[2, 2, 0], [3, 3, 0], [3, 3, 1]]]
            points[-1] = [a, [[3, 0, 0], [3, 2, -1], [3, 2, 1]]]
        _check(points, coplanar, device)
