"""Check the grid endpoint shortcut against exact plane intersection."""

import os
from itertools import permutations

import numpy as np
import pytest
import warp as wp

from ember_warp.contact import contact
from ember_warp.planes import Plane
from ember_warp.rings import soup
from ember_warp.segments import bounded, interval
from tests.test_contact import _pack


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _contacts_kernel(
    planes: wp.array[Plane],
    corners: wp.array2d[wp.vec3i],
    expected: wp.array[wp.vec2i],
    actual: wp.array[wp.vec2i],
):
    i = wp.tid()
    j = i ^ 1
    kind = contact(corners[i, 0], corners[i, 1], corners[i, 2], corners[j, 0], corners[j, 1], corners[j, 2])
    if (kind & 1) != 0:
        cut = 4 * j + 1
        expected[i] = interval(planes, i, cut)
        actual[i] = bounded(planes, corners, i, cut)


def test_support_endpoint_refs(device):
    """Preserve exact endpoint IDs through vertex ties, edge touches and both windings."""
    first = [[0, 0, 0], [8, 0, 0], [0, 8, 0]]
    examples = [
        # Equal steps through an on-plane vertex and two coincident endpoints.
        [[0, 0, 0], [3, 3, 1], [3, 3, -1]],
        [[0, 0, 0], [4, 4, 0], [0, 0, 1]],
        [[3, 0, 0], [3, 2, -1], [3, 2, 1]],
        # A constant-height edge on each triangle, away from the cut.
        [[3, 0, -1], [3, 4, -1], [3, 2, 1]],
    ]
    ties = [(a, b) for other in examples for a in permutations(first) for b in permutations(other)]
    rng = np.random.default_rng(90184)
    random = rng.integers(0, 1 << 26, size=(4096, 2, 3, 3), dtype=np.int32)
    random[:1024, 1, 0] = random[:1024, 0, 1]
    random[1024:2048, :, :, 1] -= (1 << 26) - 1
    points = np.concatenate([np.int32(ties), random]).reshape(-1, 3, 3)
    n = len(points)
    corners = wp.array(points, dtype=wp.vec3i, device=device)
    pool = soup(n, n * 3, wp.empty(n * 4, dtype=Plane, device=device), device)
    wp.launch(_pack, n, [corners, pool], device=device)
    expect = wp.zeros(n, dtype=wp.vec2i, device=device)
    actual = wp.zeros_like(expect)
    wp.launch(_contacts_kernel, n, [pool.planes, corners, expect, actual], device=device)
    reference = expect.numpy()
    np.testing.assert_equal(np.all(reference[: 2 * len(ties) : 2] > 0), True)
    np.testing.assert_array_equal(actual.numpy(), reference)
