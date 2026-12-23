"""Classify projected triangle hits with signed base-2^28 integer arithmetic.

Queries use the two transverse coordinates in ascending order, with a
common positive denominator up to 2^26. The directed axis passes through
(x/den + eps, y/den + eps^2) for a formal positive infinitesimal eps.
The query must be strictly inside its owner and all original triangles
must satisfy the shared grid bounds.
"""

import warp as wp

from .contact import _normal
from .minors import _MASK, _SHIFT, _minor, _sign
from .tree import Tree


@wp.func
def nearest(tree: Tree, a: wp.vec3i, b: wp.vec3i, c: wp.vec3i) -> int:
    """Choose a nonparallel axis with the shortest path from the centroid to the root box."""
    n = _normal(b - a, c - a)
    center = a + b + c
    box = tree.nodes[0]
    best = int(2147483647)
    k = int(0)
    for h in range(3):
        distance = wp.min(center[h] - 3 * box.lo[h], 3 * box.hi[h] - center[h])
        if n[h] != wp.int64(0) and distance < best:
            best = distance
            k = h
    return k


@wp.func
def _project(a: wp.vec3i, k: int) -> wp.vec3i:
    # Preserve the ascending transverse order. Dropping y reverses parity.
    return wp.vec3i(
        wp.where(k == 0, a[1], a[0]), wp.where(k == 2, a[1], a[2]), wp.where(k == 0, a[0], wp.where(k == 1, a[1], a[2]))
    )


@wp.func
def _break_tie(a: wp.vec3i, b: wp.vec3i) -> bool:
    # At an exact edge, test the coefficients of eps and eps^2 in order.
    return wp.where(a[1] == b[1], b[0] > a[0], a[1] > b[1])


@wp.func
def _positive64(a: wp.vec3i, b: wp.vec3i, x: wp.int64, y: wp.int64, den: wp.int64) -> bool:
    # Edge directions are below 2^27 in magnitude, displacements
    # below 2^53. Two signed digits suffice for each displacement.
    u = x - den * wp.int64(a[0])
    v = y - den * wp.int64(a[1])
    dx = wp.int64(b[0] - a[0])
    dy = wp.int64(b[1] - a[1])
    low = dx * (v & _MASK) - dy * (u & _MASK)
    high = dx * (v >> _SHIFT) - dy * (u >> _SHIFT) + (low >> _SHIFT)
    if high != wp.int64(0):
        return high > wp.int64(0)
    return wp.where((low & _MASK) == wp.int64(0), _break_tie(a, b), True)


@wp.func
def _positive_small(a: wp.vec3i, b: wp.vec3i, x: int, y: int, den: int) -> int:
    # For den <= 8, each numerator is below 2^29 in magnitude, so both
    # differences fit int32 even for operands at opposite grid limits.
    # An edge component is below 2^27. Each product fits in 57 magnitude
    # bits and their signed difference fits comfortably in int64.
    u = wp.int64(b[0] - a[0]) * wp.int64(y - den * a[1])
    v = wp.int64(b[1] - a[1]) * wp.int64(x - den * a[0])
    return int(wp.where(u == v, _break_tie(a, b), u > v))


@wp.func
def _hit64(a: wp.vec3i, b: wp.vec3i, c: wp.vec3i, x: wp.int64, y: wp.int64, den: wp.int64) -> bool:
    if den <= wp.int64(8):
        # Centroids and coarse witnesses can use single-word edge tests.
        # Compare all three sign bits without diverging on the first miss.
        i, j, d = int(x), int(y), int(den)
        p = _positive_small(a, b, i, j, d)
        q = _positive_small(b, c, i, j, d)
        r = _positive_small(c, a, i, j, d)
        return ((p ^ q) | (p ^ r)) == 0
    positive = _positive64(a, b, x, y, den)
    return _positive64(b, c, x, y, den) == positive and _positive64(c, a, x, y, den) == positive


@wp.func
def _numerator(p: wp.vec3i, n: wp.vec3l, x: wp.int64, y: wp.int64, den: wp.int64) -> wp.vec4l:
    # n.z * den * height = dot(n, den * p - (x,y,0)). Each factor
    # has magnitude below 2**53. The result fits four radix-2**28 digits.
    u = wp.vec3l(wp.int64(p[0]) * den - x, wp.int64(p[1]) * den - y, wp.int64(p[2]) * den)
    a = wp.vec3l(u[0] & _MASK, u[1] & _MASK, u[2] & _MASK)
    b = wp.vec3l(u[0] >> _SHIFT, u[1] >> _SHIFT, u[2] >> _SHIFT)
    c = wp.vec3l(n[0] & _MASK, n[1] & _MASK, n[2] & _MASK)
    d = wp.vec3l(n[0] >> _SHIFT, n[1] >> _SHIFT, n[2] >> _SHIFT)
    low = wp.dot(a, c)
    mid = wp.dot(a, d) + wp.dot(b, c) + (low >> _SHIFT)
    high = wp.dot(b, d) + (mid >> _SHIFT)
    return wp.vec4l(low & _MASK, mid & _MASK, high & _MASK, high >> _SHIFT)


@wp.func
def _difference64(p: wp.vec4l, q: wp.vec4l, a: wp.int64, b: wp.int64) -> int:
    # Compare q * a - p * b. A coefficient contains at most four
    # signed products smaller than 2**56 plus the preceding carry.
    x, y = a & _MASK, b & _MASK
    u, v = a >> _SHIFT, b >> _SHIFT
    r0 = q[0] * x - p[0] * y
    r1 = q[1] * x - p[1] * y + q[0] * u - p[0] * v + (r0 >> _SHIFT)
    r2 = q[2] * x - p[2] * y + q[1] * u - p[1] * v + (r1 >> _SHIFT)
    r3 = q[3] * x - p[3] * y + q[2] * u - p[2] * v + (r2 >> _SHIFT)
    r4 = q[3] * u - p[3] * v + (r3 >> _SHIFT)
    return _sign(r4, (r0 | r1 | r2 | r3) & _MASK)


@wp.func
def _relative64(p: wp.vec4l, q: wp.vec4l, a: wp.vec3l, b: wp.vec3l) -> int:
    # Compare heights, then their two derivatives before declaring
    # a coplanar tie. The caller applies sign(a.z * b.z).
    sign = _difference64(p, q, a[2], b[2])
    if sign == 0:
        t = _minor(a[0], b[2], b[0], a[2])
        sign = _sign(t[3], t[0] | t[1] | t[2])
    if sign == 0:
        t = _minor(a[1], b[2], b[1], a[2])
        sign = _sign(t[3], t[0] | t[1] | t[2])
    return sign
