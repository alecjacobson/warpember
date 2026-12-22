"""Check signed limb arithmetic and Cramer predicates against Python integer arithmetic."""

import itertools
import random

import numpy as np
import pytest
import warp as wp

from ember_warp.planes import (
    Plane,
    approximate,
    axis,
    det,
    edge,
    estimate,
    exact_h,
    exact_w,
    neg,
    side,
    side_int,
    triangle,
    valid,
)
from ember_warp.wide import Wide, add, compare_magnitude, mul, sub


@wp.kernel(enable_backward=False)
def _incident(outputs: wp.array[wp.vec3d], checks: wp.array[int]):
    x = axis(0, 2)
    y = axis(1, -3)
    z = axis(2, 5)
    outputs[0] = approximate(x, y, z)
    outputs[1] = approximate(y, x, z)
    checks[0] = det(x, y, z)
    checks[1] = det(y, x, z)
    checks[2] = side(y, x, z, x)
    checks[3] = side(y, x, z, y)
    checks[4] = side(y, x, z, z)
    points = wp.vec3i(2, -3, 5)
    b = wp.vec3i(-1, 2, 0)
    c = wp.vec3i(-4, -2, -1)
    support = triangle(points, b, c)
    e = edge(points, b, support)
    checks[5] = side_int(neg(e), c)
    checks[6] = int(valid(support))
    checks[7] = side_int(support, b)


@pytest.fixture(params=["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def device(request):
    return request.param


def test_sign_convention(device):
    """Swap rows of a finite meet and verify the inward edge convention."""
    xyz = wp.empty(2, dtype=wp.vec3d, device=device)
    checks = wp.empty(8, dtype=wp.int32, device=device)
    wp.launch(_incident, dim=1, inputs=[xyz, checks], device=device)
    np.testing.assert_array_equal(xyz.numpy(), [[2, -3, 5], [2, -3, 5]])
    np.testing.assert_array_equal(checks.numpy(), [1, -1, 0, 0, 0, 1, 1, 0])


@wp.kernel(enable_backward=False)
def _arithmetic(x: wp.array[Wide], y: wp.array[Wide], values: wp.array2d[Wide], orders: wp.array[int]):
    i = wp.tid()
    a = x[i]
    b = y[i]
    values[i, 0] = add(a, b)
    values[i, 1] = sub(a, b)
    values[i, 2] = mul(a, b)
    orders[i] = compare_magnitude(a, b)


def _sign(x):
    return int(x > 0) - int(x < 0)


def _wide(values):
    array = np.zeros(len(values), dtype=Wide.numpy_dtype())
    for i, value in enumerate(values):
        array["words"][i] = np.frombuffer(abs(value).to_bytes(32, "little"), dtype="<u4")
        array["length"][i] = _sign(value) * ((abs(value).bit_length() + 31) // 32)
    return array


def _check_wide(array, values):
    expected = _wide([x if abs(x) < (1 << 256) else 0 for x in values])
    overflow = np.asarray([abs(x) >= (1 << 256) for x in values])
    expected["length"][overflow] = 9
    np.testing.assert_array_equal(array["length"], expected["length"])
    np.testing.assert_array_equal(array["words"][~overflow], expected["words"][~overflow])


def test_arithmetic(device):
    """Check carry, borrow, signs, normalization and overflow against arbitrary-precision integers."""
    rng = random.Random(3530181)
    boundary = [0, 1, -1, 2**32 - 1, 1 << 32, 2**128 - 1, -(1 << 224), 2**256 - 1, -(2**256 - 1)]
    cases = list(itertools.product(boundary, repeat=2))
    for _ in range(5000):
        a = rng.randrange(1, 256)
        b = rng.randrange(1, 257 - a)
        cases.append((rng.getrandbits(a) * rng.choice([-1, 1]), rng.getrandbits(b) * rng.choice([-1, 1])))
    x, y = map(list, zip(*cases))
    inputs = [wp.array(_wide(v), dtype=Wide, device=device) for v in (x, y)]
    values = wp.empty((len(x), 3), dtype=Wide, device=device)
    orders = wp.empty(len(x), dtype=int, device=device)
    wp.launch(_arithmetic, dim=len(x), inputs=inputs + [values, orders], device=device)
    _check_wide(values.numpy().reshape(-1), [r for a, b in cases for r in (a + b, a - b, a * b)])
    np.testing.assert_array_equal(orders.numpy(), [_sign(abs(a) - abs(b)) for a, b in cases])


@wp.kernel(enable_backward=False)
def _predicates(
    inputs: wp.array2d[Plane],
    magnitudes: wp.array2d[Wide],
    signs: wp.array2d[int],
    points: wp.array[wp.vec3d],
    estimates: wp.array[wp.vec3d],
):
    i = wp.tid()
    a = inputs[i, 0]
    b = inputs[i, 1]
    c = inputs[i, 2]
    p = inputs[i, 3]
    magnitudes[i, 0] = exact_w(a, b, c)
    magnitudes[i, 1] = exact_h(a, b, c, p)
    signs[i, 0] = det(a, b, c)
    signs[i, 1] = side(a, b, c, p)
    signs[i, 2] = int(valid(p))
    if signs[i, 0] != 0:
        points[i] = approximate(a, b, c)
        estimates[i] = estimate(a, b, c)


def _det(rows):
    a, b, c = rows
    return sum(a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3]) for i in range(3))


def _plane_values(planes):
    array = np.zeros((len(planes), len(planes[0])), dtype=Plane.numpy_dtype())
    for i, rows in enumerate(planes):
        for j, (a, b, c, d) in enumerate(rows):
            array[i, j] = (
                a,
                b,
                c,
                abs(d) & 0xFFFFFFFF,
                (abs(d) >> 32) & 0xFFFFFFFF,
                (abs(d) >> 64) | (int(d < 0) << 31),
            )
    return array


def test_determinants(device):
    """Compare full and filtered signs on small, large, singular and nearly singular matrices."""
    rng = random.Random(3530181)
    cases = []
    for i in range(5000):
        limit = (1 << [13, 14, 20, 26, 53, 54][i % 6]) - 1
        offset_limit = min((1 << 82) - 1, limit << (2 if limit <= 16384 else 28))
        planes = [
            tuple(rng.randint(-limit, limit) for _ in range(3)) + (rng.randint(-offset_limit, offset_limit),)
            for _ in range(4)
        ]
        if i % 7 == 0:
            planes[2] = planes[1]
        elif i % 7 == 1:
            planes[3] = planes[1]
        elif i % 7 == 2:
            planes[3] = (*planes[1][:3], planes[1][3] + 1)
        elif i % 7 == 3:
            planes[1] = (planes[0][0] - 1, *planes[0][1:])
        cases.append(planes)
    n, d = (1 << 54) - 1, (1 << 82) - 1
    cases.append([(n, n, n, d), (n, -n, n, -d), (n, n, -n, -d), (-n, n, n, -d)])
    # Determinant of a nearly rank-one integer matrix is exactly one.
    cases.append([(n, n - 1, n - 1, d), (n - 1, n - 2, n - 2, d), (n - 1, n - 2, n - 3, d), (n, n - 1, n - 1, d - 1)])
    # Force both axis and direct paths, including uncertain signs at the
    # edge of the 26-bit grid and an offset that cannot fit an int32.
    for base in [-(1 << 31), 1 << 26, 1 << 12]:
        for delta in (-1, 0, 1):
            cases.append([(1, 0, 0, -base), (0, 1, 0, base), (0, 0, 1, 0), (n, n, 1, delta)])
    count = len(cases)
    inputs = wp.array(_plane_values(cases), dtype=Plane, device=device)
    magnitudes = wp.empty((count, 2), dtype=Wide, device=device)
    signs = wp.empty((count, 3), dtype=int, device=device)
    points = wp.zeros(count, dtype=wp.vec3d, device=device)
    estimates = wp.zeros_like(points)
    wp.launch(_predicates, dim=count, inputs=[inputs, magnitudes, signs, points, estimates], device=device)
    exact, expected, xyz = [], [], []
    for case in cases:
        abc = case[:3]
        w = _det(abc)
        h = [_det([[-r[3] if i == j else r[i] for i in range(3)] for r in abc]) for j in range(3)]
        value = sum(t * u for t, u in zip([*h, w], case[3]))
        exact.extend([w, value])
        expected.append([_sign(w), _sign(value) * _sign(w), 1])
        xyz.append([x / w for x in h] if w else [0.0, 0.0, 0.0])
    _check_wide(magnitudes.numpy().reshape(-1), exact)
    np.testing.assert_array_equal(signs.numpy(), expected)
    np.testing.assert_allclose(points.numpy(), xyz, rtol=1e-15)
    np.testing.assert_allclose(estimates.numpy(), xyz, atol=0.01, rtol=1e-15)


@wp.kernel(enable_backward=False)
def _builders(vertices: wp.array2d[wp.vec3i], result: wp.array2d[Plane], checks: wp.array2d[int]):
    i = wp.tid()
    a = vertices[i, 0]
    b = vertices[i, 1]
    c = vertices[i, 2]
    s = triangle(a, b, c)
    e = edge(a, b, s)
    result[i, 0] = s
    result[i, 1] = e
    checks[i, 0] = side_int(s, a)
    checks[i, 1] = side_int(s, b)
    checks[i, 2] = side_int(s, c)
    checks[i, 3] = side_int(e, a)
    checks[i, 4] = side_int(e, b)
    checks[i, 5] = side_int(e, c)
    checks[i, 6] = int(valid(s))
    checks[i, 7] = int(valid(e))


def _cross(a, b):
    return tuple(a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3] for i in range(3))


def test_builders(device):
    """Verify every coefficient of triangle and projected edge planes, including grid corners."""
    rng = random.Random(3530181)
    m = 2**26 - 1
    vertices = [
        [(m, m, m), (m, 0, m), (0, m, m)],
        [(m, m, m), (m, 0, 0), (0, m, 0)],
        [(m, m, m), (0, m, 0), (m, 0, 0)],
        [(0, 0, 0), (0, 0, 0), (m, m, m)],
    ] + [[tuple(rng.randrange(m + 1) for _ in range(3)) for _ in range(3)] for _ in range(5000)]
    count = len(vertices)
    inputs = wp.array(np.asarray(vertices, dtype=np.int32), dtype=wp.vec3i, device=device)
    result = wp.empty((count, 2), dtype=Plane, device=device)
    checks = wp.empty((count, 8), dtype=int, device=device)
    wp.launch(_builders, dim=count, inputs=[inputs, result, checks], device=device)
    planes, expected = [], []
    for a, b, c in vertices:
        u = tuple(x - y for x, y in zip(b, a))
        v = tuple(x - y for x, y in zip(c, a))
        s = _cross(u, v)
        k = max(range(3), key=lambda j: abs(s[j]))
        pole = [0, 0, 0]
        pole[k] = _sign(s[k])
        e = _cross(u, pole)
        planes.append([(*n, -sum(t * x for t, x in zip(n, a))) for n in (s, e)])
        expected.append([0, 0, 0, 0, 0, -int(any(s)), int(any(s)), int(any(e))])
    np.testing.assert_array_equal(result.numpy(), _plane_values(planes))
    np.testing.assert_array_equal(checks.numpy(), expected)
