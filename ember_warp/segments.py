"""Find the exact bounded cutter chord shared by two original grid triangles."""

import warp as wp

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
