"""Classify cells too narrow for a finite grid witness using symbolic corner rays."""

import warp as wp

from .minors import det3, det4
from .planes import Plane
from .rings import Ring


@wp.func(inline=False)
def _side(planes: wp.array[Plane], a: int, b: int, p: int, w: int, q: int) -> int:
    # The ray follows a(X) = -epsilon and b(X) = -epsilon^2. At the
    # intersection with p, q(X) is affine in those two perturbations.
    # Compare the constant term first, then the two Cramer coefficients.
    value = det4(planes, a, b, p, q)
    if value != 0:
        return w * value
    first = det3(planes, q, b, p)
    if first == 0:
        first = det3(planes, a, q, p)
    return -w * first


@wp.func
def trace(planes: wp.array[Plane], edges: wp.array[int], r: Ring, operand: wp.array[int]) -> wp.vec4i:
    """Trace an interior infinitesimal of the first cell corner from infinity.

    Use two operands with identity jumps and original triangles packed as
    four planes each, support first. Return front counts followed by back
    counts. A lower coincident owner suppresses this cell (-2147483647 in
    slot zero). A singular corner returns +2147483647 in slot zero.
    """
    if r.n < 3:
        return wp.vec4i(2147483647, 0, 0, 0)
    a = edges[r.start + r.n - 1]
    b = edges[r.start]
    orientation = det3(planes, a, b, r.s)
    if orientation == 0:
        return wp.vec4i(2147483647, 0, 0, 0)
    front0, front1 = int(0), int(0)
    jump0, jump1 = int(0), int(0)
    for i in range(operand.shape[0]):
        p = 4 * i + 1
        w = det3(planes, a, b, p)
        if w == 0:
            continue
        side = _side(planes, a, b, p, w, r.s)
        if side < 0:
            continue
        if _side(planes, a, b, p, w, p + 1) >= 0:
            continue
        if _side(planes, a, b, p, w, p + 2) >= 0:
            continue
        if _side(planes, a, b, p, w, p + 3) >= 0:
            continue
        slope = w * orientation
        if side == 0:
            if i < r.origin:
                return wp.vec4i(-2147483647, 0, 0, 0)
            if operand[i] == 0:
                jump0 += slope
            else:
                jump1 += slope
        elif operand[i] == 0:
            front0 += slope
        else:
            front1 += slope
    return wp.vec4i(front0, front1, front0 + jump0, front1 + jump1)


@wp.func
def contribution(planes: wp.array[Plane], a: int, b: int, s: int, owner: int, i: int) -> int:
    # The counterclockwise owner cycle guarantees det(a,b,s)>0.
    p = 4 * i + 1
    w = det3(planes, a, b, p)
    if w == 0:
        return 0
    side = _side(planes, a, b, p, w, s)
    if side < 0:
        return 0
    for j in range(3):
        if _side(planes, a, b, p, w, p + 1 + j) >= 0:
            return 0
    if side == 0:
        if i < owner:
            return 3
        return 2 * w
    return w
