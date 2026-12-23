"""Compare the original triangle predicate to directed exact polygon cuts."""

import os
from itertools import permutations

import numpy as np
import pytest
import warp as wp

from ember_warp.bsp import cut_kind
from ember_warp.contact import _normal, _side, contact
from ember_warp.planes import Plane, edge, triangle
from ember_warp.rings import Ring, Soup, soup


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _pack(points: wp.array2d[wp.vec3i], pool: Soup):
    i = wp.tid()
    a = points[i, 0]
    b = points[i, 1]
    c = points[i, 2]
    s = triangle(a, b, c)
    pool.planes[4 * i] = s
    for k in range(3):
        pool.planes[4 * i + k + 1] = edge(points[i, k], points[i, (k + 1) % 3], s)
        pool.edges[3 * i + k] = 4 * i + k + 2
    r = Ring()
    r.s = 4 * i + 1
    r.start = 3 * i
    r.n = 3
    r.origin = i
    pool.rings[i] = r


@wp.kernel(enable_backward=False)
def _compare(pool: Soup, points: wp.array2d[wp.vec3i], result: wp.array2d[int]):
    i = wp.tid()
    a = 2 * i
    b = a + 1
    result[i, 0] = contact(points[a, 0], points[a, 1], points[a, 2], points[b, 0], points[b, 1], points[b, 2])
    x = cut_kind(pool, pool.rings[a], pool.rings[b])
    y = cut_kind(pool, pool.rings[b], pool.rings[a])
    result[i, 1] = 4 if x == 0 else int(x == 3) + 2 * int(y == 3)


def _check(pairs, device):
    points = wp.array(np.array(pairs, dtype=np.int32).reshape(-1, 3, 3), dtype=wp.vec3i, device=device)
    n = len(points)
    pool = soup(n, n * 3, wp.empty(4 * n, dtype=Plane, device=device), device)
    result = wp.empty((n // 2, 2), dtype=int, device=device)
    wp.launch(_pack, n, inputs=[points, pool], device=device)
    wp.launch(_compare, n // 2, inputs=[pool, points, result], device=device)
    actual, expected = result.numpy().T
    np.testing.assert_array_equal(actual, expected)
    return actual


def test_contact_types(device):
    """Check endpoint ties, coincident edges, single cuts and full cuts in every winding order."""
    first = np.array([[0, 0, 0], [8, 0, 0], [0, 8, 0]])
    others = [
        (first, 4),
        ([[0, 0, 0], [8, 0, 0], [2, -3, 0]], 0),
        ([[1, 1, 0], [3, 0, 0], [0, 3, 0]], 4),
        ([[0, 0, 0], [8, 0, 0], [4, 4, 4]], 0),
        ([[2, 2, 0], [3, 3, 0], [3, 3, 1]], 1),
        ([[3, 0, 0], [3, -2, -1], [3, -2, 1]], 0),
        ([[3, 0, 0], [3, 2, -1], [3, 2, 1]], 3),
        ([[4, 0, -1], [4, 0, 1], [7, 0, 0]], 2),
        ([[3, -8, 1], [3, -4, 1], [3, -1, -1]], 0),
        ([[0, 0, 0], [3, 3, 1], [3, 3, -1]], 3),
        ([[0, 0, 0], [-3, -3, 1], [-3, -3, -1]], 0),
    ]
    pairs = []
    expected = []
    for second, mask in others:
        for a in permutations(first):
            for b in permutations(second):
                pairs.append([a, b])
                expected.append(mask)
    np.testing.assert_array_equal(_check(pairs, device), expected)


def test_contact_random(device):
    """Match both directed polygon cuts on shared, coplanar and independent random triangles."""
    rng = np.random.default_rng(2747185)
    samples = []
    for bits in (3, 26):
        pairs = rng.integers(0, 1 << bits, size=(2048, 2, 3, 3), dtype=np.int64)
        pairs[:512, 1, 0] = pairs[:512, 0, 1]
        pairs[512:1024, 1, :2] = pairs[512:1024, 0, 1:]
        pairs[1024:1280, :, :, 1] = 0
        pairs[1280:1536, :, :, 0] = pairs[1280:1536, :, :, 2]
        pairs[1536:1600, 1] -= (1 << bits) - 1
        normals = np.cross(pairs[:, :, 1] - pairs[:, :, 0], pairs[:, :, 2] - pairs[:, :, 0])
        samples.extend(pairs[np.all(np.any(normals != 0, axis=2), axis=1)])
    _check(samples, device)


@wp.kernel(enable_backward=False)
def _orientation(points: wp.array2d[wp.vec3i], result: wp.array[int]):
    i = wp.tid()
    result[i] = _side(_normal(points[i, 0], points[i, 1]), points[i, 2])


def test_integer_dot(device):
    """Resolve unit determinants despite cancellation of products far above 64 bits."""
    high = (1 << 27) - 1
    a = [high, high - 1, 0]
    b = [0, high, high - 1]
    directions = [[a, b, c] for c in [[1, 2, 1], [-1, -2, -1], a, b, [high] * 3, [-high] * 3]]
    points = wp.array(directions, dtype=wp.vec3i, device=device)
    results = wp.empty(len(directions), dtype=int, device=device)
    wp.launch(_orientation, len(directions), inputs=[points, results], device=device)
    np.testing.assert_array_equal(results.numpy(), [1, -1, 0, 0, 1, -1])
