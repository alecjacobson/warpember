"""Exercise the finite segment and polygon constructions in Figures 2, 6 and 7."""

import os

import numpy as np
import pytest
import warp as wp

from ember_warp.bsp import partition
from ember_warp.planes import Plane, axis, det, side
from ember_warp.rings import Ring, Soup, bound, clip, get, relation, soup


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def pool(device, equations, faces):
    """Pack exact literal test planes and signed one-based references."""
    values = np.empty(len(equations), dtype=Plane.numpy_dtype())
    for i, (a, b, c, d) in enumerate(equations):
        values[i] = (a, b, c, abs(d), 0, int(d < 0) << 31)
    result = soup(
        len(faces), sum(len(edges) for _, edges in faces), wp.array(values, dtype=Plane, device=device), device
    )
    rings = np.zeros(len(faces), dtype=Ring.numpy_dtype())
    records = []
    for i, (support, edges) in enumerate(faces):
        rings[i] = (support, len(records), len(edges), i)
        records.extend(edges)
    result.rings = wp.array(rings, dtype=Ring, device=device)
    result.edges = wp.array(records, dtype=int, device=device)
    return result


@wp.kernel(enable_backward=False)
def _line_checks(data: Soup, results: wp.array2d[int]):
    i = wp.tid()
    r = data.rings[0]
    x = axis(0, 2 if i < 2 else 4)
    y = axis(1, -3)
    lower = axis(2, 0)
    upper = axis(2, 6 if i != 1 else 4)
    z = get(data.planes, r.s)
    inside = wp.bool(True)
    for j in range(r.n):
        if side(x, y, z, bound(data, r, j)) >= 0:
            inside = False
    results[i, 0] = det(x, y, z)
    results[i, 1] = int(inside)
    results[i, 2] = int(inside and side(x, y, z, lower) > 0)
    results[i, 3] = int(inside and side(x, y, z, lower) > 0 and side(x, y, z, upper) < 0)
    results[i, 4] = det(x, y, axis(0, 1))


def test_line_and_caps(device):
    """Move one cap past the hit and move the line outside the square."""
    data = pool(
        device, [(0, 0, 1, -5), (0, -1, 0, -4), (1, 0, 0, -3), (0, 1, 0, 2), (-1, 0, 0, 1)], [(1, [2, 3, 4, 5])]
    )
    results = wp.empty((3, 5), dtype=int, device=device)
    wp.launch(_line_checks, 3, inputs=[data, results], device=device)
    np.testing.assert_array_equal(results.numpy(), [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])


@wp.kernel(enable_backward=False)
def _cut_square(data: Soup, counts: wp.array2d[int], outputs: wp.array[int]):
    i = wp.tid()
    r = data.rings[0]
    cutter = 6 + i
    mask = relation(data, r, get(data.planes, cutter))
    counts[i, 0] = mask
    if mask == 3:
        counts[i, 1] = clip(data, r, cutter, outputs, i * 10)
        counts[i, 2] = clip(data, r, -cutter, outputs, i * 10 + 5)


def test_square_cuts(device):
    """Create zero, one and two new vertices and leave a coplanar square uncut."""
    data = pool(
        device,
        [
            (0, 0, 1, 0),
            (0, -1, 0, 0),
            (1, 0, 0, -2),
            (0, 1, 0, -2),
            (-1, 0, 0, 0),
            (1, -1, 0, 0),
            (1, -3, 0, 0),
            (1, 0, 0, -1),
            (0, 0, 1, 0),
        ],
        [(1, [2, 3, 4, 5])],
    )
    counts = wp.zeros((4, 3), dtype=int, device=device)
    edges = wp.zeros(40, dtype=int, device=device)
    wp.launch(_cut_square, 4, inputs=[data, counts, edges], device=device)
    np.testing.assert_array_equal(counts.numpy(), [[3, 3, 3], [3, 4, 3], [3, 4, 4], [0, 0, 0]])
    np.testing.assert_array_equal(
        edges.numpy().reshape(4, 10),
        [
            [4, 5, 6, 0, 0, 2, 3, -6, 0, 0],
            [3, 4, 5, 7, 0, 2, 3, -7, 0, 0],
            [2, 8, 4, 5, 0, 2, 3, 4, -8, 0],
            [0] * 10,
        ],
    )


@wp.kernel(enable_backward=False)
def _segments(data: Soup, cells: Soup, results: wp.array2d[int]):
    i = wp.tid()
    owner = data.rings[0]
    capacity = 64
    base = i * 2 * capacity
    cells.edges[base] = 3
    for k in range(3):
        cells.edges[base + 1 + k] = data.edges[k]
    end = base + 4
    for t in range(3):
        j = 1 + t
        if t == 1 and i == 1:
            j = 4
        q = data.rings[j]
        end = partition(cells, base, end, capacity, owner, q, data, q.s)
        if end < 0:
            return
        base = ((end - 1) // capacity) * capacity
        cursor = base
        n = wp.int32(0)
        while cursor < end:
            n += 1
            cursor += cells.edges[cursor] + 1
        results[i, t] = n


def test_finite_segments(device):
    """Split only touched triangle cells and repeat an existing subsegment."""
    # Triangle x+y<=12. Segment x=4, y=1..6. Then y=2, x=1..8
    # (or x=5..8 in the control), followed by y=2, x=6..7.
    data = pool(
        device,
        [
            (0, 0, 1, 0),
            (0, -1, 0, 0),
            (1, 1, 0, -12),
            (-1, 0, 0, 0),
            (1, 0, 0, -4),
            (0, 1, 0, -2),
            (0, 0, -1, -1),
            (0, 0, 1, -1),
            (0, -1, 0, 1),
            (0, 1, 0, -6),
            (-1, 0, 0, 1),
            (1, 0, 0, -8),
            (-1, 0, 0, 6),
            (1, 0, 0, -7),
            (-1, 0, 0, 5),
        ],
        [(1, [2, 3, 4]), (5, [7, 10, 8, 9]), (6, [7, 11, 8, 12]), (6, [7, 13, 8, 14]), (6, [7, 15, 8, 12])],
    )
    results = wp.zeros((2, 3), dtype=int, device=device)
    cells = soup(0, 256, data.planes, device)
    wp.launch(_segments, 2, inputs=[data, cells, results], device=device)
    np.testing.assert_array_equal(results.numpy(), [[2, 4, 4], [2, 3, 3]])
