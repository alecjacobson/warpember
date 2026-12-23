"""Validate signed-ID determinant signs against Python integers on both backends."""

import os
import random
from itertools import product

import numpy as np
import pytest
import warp as wp

from ember_warp.minors import det3, det4
from ember_warp.planes import Plane
from tests.test_predicates import _det, _plane_values, _sign


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _signs(planes: wp.array[Plane], ids: wp.array[wp.vec4i], result: wp.array2d[int]):
    i = wp.tid()
    refs = ids[i]
    a, b, c, d = refs[0], refs[1], refs[2], refs[3]
    result[i, 0] = det3(planes, a, b, c)
    result[i, 1] = det4(planes, a, b, c, d)


def _check(cases, ids, device):
    data = _plane_values(cases).reshape(-1)
    values = wp.array(data, dtype=Plane, device=device)
    refs = wp.array(ids, dtype=wp.vec4i, device=device)
    result = wp.empty((len(ids), 2), dtype=int, device=device)
    wp.launch(_signs, len(ids), inputs=[values, refs, result], device=device)
    expected = []
    planes = [row for case in cases for row in case]
    for indices in ids:
        rows = [planes[abs(int(ref)) - 1] for ref in indices]
        triple = _det(rows[:3])
        four = sum((-1) ** (3 - j) * rows[j][3] * _det(rows[:j] + rows[j + 1 :]) for j in range(4))
        s = (-1) ** sum(int(i < 0) for i in indices[:3])
        expected.append([s * _sign(triple), s * _sign(indices[3]) * _sign(four)])
    np.testing.assert_array_equal(result.numpy(), expected)


def test_signed_minors(device):
    """Preserve raw fourth-row signs for singular meets, unit cancellation and aliased IDs."""
    n, m = (1 << 54) - 1, (1 << 82) - 1
    cases = [
        [(n, n - 1, n - 1, m), (n - 1, n - 2, n - 2, m), (n - 1, n - 2, n - 3, m), (n, n - 1, n - 1, m - 1)],
        [(n, n, n, m), (n, -n, n, -m), (n, n, -n, -m), (-n, n, n, -m)],
        [(n, 0, 0, m), (0, n, 0, -m), (n, n, 0, 1), (0, 0, n, -m)],
        [(1, 0, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (1, 2, 3, -1)],
    ]
    refs = []
    for i in range(len(cases)):
        for signs in product((-1, 1), repeat=4):
            entry = [signs[k] * (4 * i + k + 1) for k in range(4)]
            refs.extend([entry, [*entry[:3], -entry[0]], [entry[0], -entry[0], *entry[2:]]])
    _check(cases, refs, device)


def test_random_minors(device):
    """Check fixed-digit carries on dense and nearly dependent plane rows."""
    rng = random.Random(8391587)
    cases = []
    refs = []
    for i in range(5000):
        n = (1 << [5, 27, 28, 29, 40, 54][i % 6]) - 1
        m = (1 << [24, 29, 54, 64, 82][i % 5]) - 1
        rows = [tuple(rng.randint(-n, n) for _ in range(3)) + (rng.randint(-m, m),) for _ in range(4)]
        if i % 7 == 0:
            rows[3] = rows[1]
        elif i % 7 == 1:
            rows[2] = (*rows[0][:3], rows[0][3] - _sign(rows[0][3]))
        elif i % 7 == 2:
            rows[1] = (rows[0][0] - _sign(rows[0][0]), *rows[0][1:])
        elif i % 7 == 3:
            rows[3] = tuple(-k for k in rows[2])
        cases.append(rows)
        refs.append([(4 * i + k + 1) * rng.choice((-1, 1)) for k in range(4)])
    _check(cases, refs, device)
