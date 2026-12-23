"""Classify finite intersections of two nondegenerate original grid triangles."""

import warp as wp


@wp.func
def _normal(u: wp.vec3i, v: wp.vec3i) -> wp.vec3l:
    return wp.vec3l(
        wp.int64(u[1]) * wp.int64(v[2]) - wp.int64(u[2]) * wp.int64(v[1]),
        wp.int64(u[2]) * wp.int64(v[0]) - wp.int64(u[0]) * wp.int64(v[2]),
        wp.int64(u[0]) * wp.int64(v[1]) - wp.int64(u[1]) * wp.int64(v[0]),
    )


_MASK = wp.constant(wp.int64(2147483647))
_SHIFT = wp.constant(wp.int64(31))


@wp.func
def _side(n: wp.vec3l, p: wp.vec3i) -> int:
    # Components of a displacement are below 2^27 in magnitude, so a
    # cross product is below 2^55. Split n at bit 31. The low dot product
    # is below 3 * 2^58 and the high dot product below 3 * 2^51. Arithmetic
    # right shift carries the signed low word into the high word exactly.
    low = (n[0] & _MASK) * wp.int64(p[0]) + (n[1] & _MASK) * wp.int64(p[1]) + (n[2] & _MASK) * wp.int64(p[2])
    high = (n[0] >> _SHIFT) * wp.int64(p[0]) + (n[1] >> _SHIFT) * wp.int64(p[1]) + (n[2] >> _SHIFT) * wp.int64(p[2])
    high += low >> _SHIFT
    return int(high >> wp.int64(63)) | int((high | (low & _MASK)) != wp.int64(0))


@wp.func
def _project(v: wp.vec3i, k: int) -> wp.vec2i:
    if k == 0:
        return wp.vec2i(v[1], v[2])
    if k == 1:
        return wp.vec2i(v[2], v[0])
    return wp.vec2i(v[0], v[1])


@wp.func
def _orient(u: wp.vec2i, v: wp.vec2i) -> wp.int64:
    return wp.int64(u[0]) * wp.int64(v[1]) - wp.int64(u[1]) * wp.int64(v[0])


@wp.func
def _inside(a: wp.vec2i, b: wp.vec2i, d: wp.vec2i, e: wp.vec2i, f: wp.vec2i) -> bool:
    u = b - a
    return wp.max(_orient(u, d - a), wp.max(_orient(u, e - a), _orient(u, f - a))) > wp.int64(0)


@wp.func(inline=False)
def _coplanar(a: wp.vec3i, b: wp.vec3i, c: wp.vec3i, d: wp.vec3i, e: wp.vec3i, f: wp.vec3i, n: wp.vec3l) -> int:
    # Drop any axis with nonzero normal component. Orient both projections
    # counterclockwise and reject a separating edge of either triangle.
    k = 0 if n[0] != wp.int64(0) else (1 if n[1] != wp.int64(0) else 2)
    p = _project(a, k)
    q = _project(b, k)
    r = _project(c, k)
    s = _project(d, k)
    t = _project(e, k)
    u = _project(f, k)
    if _orient(q - p, r - p) < wp.int64(0):
        q, r = r, q
    if _orient(t - s, u - s) < wp.int64(0):
        t, u = u, t
    if not _inside(p, q, s, t, u) or not _inside(q, r, s, t, u) or not _inside(r, p, s, t, u):
        return 0
    if not _inside(s, t, p, q, r) or not _inside(t, u, p, q, r) or not _inside(u, s, p, q, r):
        return 0
    return 4


@wp.func
def _rising(a: wp.vec3i, b: wp.vec3i, c: wp.vec3i, x: int, y: int, z: int):
    # Any increasing edge meets the target plane at the same interval
    # endpoint, including the tie where two edges meet at a zero vertex.
    if x < y:
        return a, b
    if y < z:
        return b, c
    return c, a


@wp.func
def contact(a: wp.vec3i, b: wp.vec3i, c: wp.vec3i, d: wp.vec3i, e: wp.vec3i, f: wp.vec3i) -> int:
    """Return cut bits 1 for abc, 2 for def, or 4 for coplanar area overlap.

    Require two nondegenerate original triangles with integer coordinates
    of magnitude below 2^26. A point or boundary-only touch needs no cut.
    """
    # Use the first corner as origin throughout. Its translated value
    # is constant even in the endpoint tests, reducing the live inputs.
    # Every subsequent difference is still between two original points
    # and has magnitude below 2^27 per coordinate.
    b = b - a
    c = c - a
    d = d - a
    e = e - a
    f = f - a
    a = wp.vec3i()
    n = _normal(b, c)
    u = _side(n, d)
    v = _side(n, e)
    w = _side(n, f)
    if (u | v | w) == 0:
        return _coplanar(a, b, c, d, e, f, n)
    # At least two strictly same-side vertices and none opposite leave
    # at most a single contact point.
    if wp.abs(u + v + w) >= 2:
        return 0

    m = _normal(e - d, f - d)
    x = _side(m, -d)
    y = _side(m, b - d)
    z = _side(m, c - d)
    if wp.abs(x + y + z) >= 2:
        return 0
    # Opposite signs mean a proper cut. A single nonzero sign means an
    # edge lies on the line and can cut only the other triangle.
    bits = int((x * y + y * z + z * x) < 0) + 2 * int((u * v + v * w + w * u) < 0)
    if bits == 0:
        return 0
    # Along D = n x m the rising edge of abc gives the lower endpoint
    # and the rising edge of def gives the upper. For their directions
    # i and j, (i x j).D = -(i.m)(j.n) < 0. The tetrahedron sign thus
    # compares the two endpoints without rational coordinates. Falling
    # edges give the other strict inequality, with the same factor sign.
    p, q = _rising(a, b, c, x, y, z)
    r, s = _rising(d, e, f, u, v, w)
    if _side(_normal(q - p, s - r), r - p) >= 0:
        return 0
    h, i = _rising(a, b, c, -x, -y, -z)
    j, k = _rising(d, e, f, -u, -v, -w)
    if _side(_normal(i - h, k - j), j - h) <= 0:
        return 0
    return bits
