"""Find the exact bounded cutter chord shared by two original grid triangles."""

import warp as wp

from .contact import _normal, _side
from .minors import det3, det4
from .planes import Plane


@wp.func
def _limits(planes: wp.array[Plane], owner: int, cut: int, support: int) -> wp.vec2i:
    # Along D = owner.normal x cut.normal each inward inequality (<= 0)
    # has slope det3(owner, cut, edge). A bounded triangle supplies at
    # least one lower and one upper bound on any line in its support.
    a, b, c = support + 1, support + 2, support + 3
    x = det3(planes, owner, cut, a)
    y = det3(planes, owner, cut, b)
    z = det3(planes, owner, cut, c)
    lo = a if x < 0 else (b if y < 0 else c)
    hi = a if x > 0 else (b if y > 0 else c)
    if lo == hi:
        return wp.vec2i()
    # The chosen edges have opposite signs. The third one, recovered
    # by cancellation, either tightens an endpoint or is constant.
    extra = a ^ b ^ c ^ lo ^ hi
    slope = x + y + z
    at = hi if slope > 0 else lo
    value = det4(planes, owner, cut, at, extra)
    if slope == 0:
        # W at lo is negative. Require a strict interior for the owner,
        # but allow the other triangle to touch along its entire edge.
        if value < 0 or (value == 0 and owner == support):
            return wp.vec2i()
    elif value == slope:
        if slope > 0:
            hi = extra
        else:
            lo = extra
    return wp.vec2i(lo, hi)


@wp.func
def interval(planes: wp.array[Plane], owner: int, cut: int) -> wp.vec2i:
    """Return lower and upper edge plane IDs, or (0,0) when no finite cut exists.

    Use the original four planes per triangle, with support first. The owner
    is a zero-based triangle index. The signed, one-based cut ID denotes
    the other triangle's support or one of its edges for coplanar triangles.
    Endpoints follow the direction owner.normal x cut.normal. Their edge
    planes retain their original orientation, with negative inside.
    """
    s = 4 * owner + 1
    t = ((wp.abs(cut) - 1) & -4) + 1
    left = _limits(planes, s, cut, s)
    if left[0] == 0:
        return wp.vec2i()
    right = _limits(planes, s, cut, t)
    if right[0] == 0:
        return wp.vec2i()
    # W is negative at a lower endpoint and positive at an upper.
    lo = right[0] if det4(planes, s, cut, left[0], right[0]) < 0 else left[0]
    hi = right[1] if det4(planes, s, cut, left[1], right[1]) > 0 else left[1]
    if det4(planes, s, cut, lo, hi) <= 0:
        return wp.vec2i()
    return wp.vec2i(lo, hi)


@wp.func
def _rising(x: int, y: int, z: int) -> int:
    return 0 if x < y else (1 if y < z else 2)


@wp.func
def _compare(corners: wp.array2d[wp.vec3i], owner: int, other: int, i: int, j: int) -> int:
    p = corners[owner, i]
    q = corners[owner, wp.where(i == 2, 0, i + 1)]
    r = corners[other, j]
    s = corners[other, wp.where(j == 2, 0, j + 1)]
    return _side(_normal(q - p, s - r), r - p)


@wp.func
def bounded(planes: wp.array[Plane], corners: wp.array2d[wp.vec3i], owner: int, cut: int) -> wp.vec2i:
    """Compute the endpoint refs of an already detected directed grid contact.

    Require the positive cut ID emitted by candidates._pair and the two
    original triangles. A support contact guarantees positive overlap
    and a chord through the owner interior. Coplanar edge records still
    need the full interval test because individual edges can miss.
    """
    other = (cut - 1) // 4
    if ((cut - 1) & 3) != 0:
        return interval(planes, owner, cut)
    a, b, c = corners[owner, 0], corners[owner, 1], corners[owner, 2]
    d, e, f = corners[other, 0], corners[other, 1], corners[other, 2]
    m = _normal(e - d, f - d)
    x, y, z = _side(m, a - d), _side(m, b - d), _side(m, c - d)
    n = _normal(b - a, c - a)
    u, v, w = _side(n, d - a), _side(n, e - a), _side(n, f - a)
    # On D = n x m, the owner lower bound comes from a rising edge
    # against m, the other lower bound from a falling edge against n.
    # At a vertex, use the first incident crossing in input order.
    i, j = _rising(x, y, z), _rising(-u, -v, -w)
    h, k = _rising(-x, -y, -z), _rising(u, v, w)
    # For both pairs of edge directions I, J, the scalar
    # (I x J).D = -(I.m)(J.n) is positive. Replacing each edge origin
    # with its point on the line preserves the tetrahedron sign, so
    # _compare gives the order of the two endpoints. Keep owner ties.
    lo = wp.where(_compare(corners, owner, other, i, j) > 0, 4 * other + j + 2, 4 * owner + i + 2)
    hi = wp.where(_compare(corners, owner, other, h, k) < 0, 4 * other + k + 2, 4 * owner + h + 2)
    return wp.vec2i(lo, hi)
