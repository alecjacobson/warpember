"""Propose projected cell centers and certify strict interior before tracing.

An estimate only suggests an axis line. The first pass certifies edge
signs with a floating-point error bound. The second constructs integer
Cramer numerators before estimating a center and checks every edge with
integer arithmetic. Zero denominator asks the caller for symbolic rescue.
"""

import warp as wp

from .minors import _MASK, _SHIFT, _cross, _product, _Triple, _triple
from .planes import Plane, _fp_offset
from .ray import _difference64

_ERROR = wp.constant(wp.float64(5.684341886080802e-14))  # 2**-44


@wp.func
def _coefficients(p: Plane, k: int) -> wp.vec4d:
    a, b, c, d = wp.float64(p.a), wp.float64(p.b), wp.float64(p.c), _fp_offset(p)
    if k == 0:
        return wp.vec4d(b, c, a, d)
    if k == 1:
        return wp.vec4d(a, c, b, d)
    return wp.vec4d(a, b, c, d)


@wp.func
def _line(s: wp.vec4d, e: wp.vec4d) -> wp.vec3d:
    return wp.vec3d(s[2] * e[0] - e[2] * s[0], s[2] * e[1] - e[2] * s[1], s[2] * e[3] - e[2] * s[3])


@wp.func
def _dominant(p: Plane) -> int:
    if wp.abs(p.c) > wp.max(wp.abs(p.a), wp.abs(p.b)):
        return 2
    return int(wp.abs(p.b) > wp.abs(p.a))


@wp.func
def _center(planes: wp.array[Plane], support: Plane, edges: wp.array[int], start: int, length: int):
    k = _dominant(support)
    s = _coefficients(support, k)
    prev = _line(s, _coefficients(planes[wp.abs(edges[start + length - 1]) - 1], k))
    x = wp.float64(0)
    y = wp.float64(0)
    for j in range(length):
        line = _line(s, _coefficients(planes[wp.abs(edges[start + j]) - 1], k))
        h = wp.cross(prev, line)
        if h[2] == wp.float64(0):
            return k, s, wp.float64(0), wp.float64(0), False
        x += h[0] / h[2]
        y += h[1] / h[2]
        prev = line
    x /= wp.float64(length)
    y /= wp.float64(length)
    # Even a severely ill-conditioned proposal must be safe to narrow.
    valid = wp.abs(x) < wp.float64(67108864) and wp.abs(y) < wp.float64(67108864)
    return k, s, x, y, valid


@wp.func
def _eval(p: wp.vec4d, x: wp.float64, y: wp.float64, den: wp.float64):
    a = p[0] * x
    b = p[1] * y
    c = p[3] * den
    return a + b + c, wp.abs(a) + wp.abs(b) + wp.abs(c)


@wp.func
def _strict(
    planes: wp.array[Plane],
    edges: wp.array[int],
    start: int,
    length: int,
    s: wp.vec4d,
    k: int,
    x: wp.float64,
    y: wp.float64,
    den: wp.float64,
) -> bool:
    # Multiply the edge evaluation by den * s[k] to eliminate division.
    # Each of its six monomials sees <=12 binary64 roundings, including
    # the signed offset reconstruction. 2^-44 exceeds gamma_12 even with
    # downward rounding in the absolute-sum bound. No subnormal operands
    # arise because the coordinates, denominator and coefficients are integral.
    base, scale = _eval(s, x, y, den)
    for j in range(length):
        ref = edges[start + j]
        e = _coefficients(planes[wp.abs(ref) - 1], k)
        value, size = _eval(e, x, y, den)
        total = value * s[2] - base * e[2]
        if (ref < 0) != (s[2] < wp.float64(0)):
            total = -total
        error = _ERROR * (size * wp.abs(s[2]) + scale * wp.abs(e[2]))
        if total >= -error:
            return False
    return True


@wp.func
def point(planes: wp.array[Plane], s: int, edges: wp.array[int], start: int, length: int) -> wp.vec4i:
    """Return axis, transverse numerators and denominator, or zero on uncertainty."""
    k, support, x, y, valid = _center(planes, planes[wp.abs(s) - 1], edges, start, length)
    if valid:
        for trial in range(2):
            den = 8 - trial
            d = wp.float64(den)
            u = wp.floor(x * d + wp.float64(0.5))
            v = wp.floor(y * d + wp.float64(0.5))
            if _strict(planes, edges, start, length, support, k, u, v, d):
                return wp.vec4i(k, int(u), int(v), den)
    return wp.vec4i()


@wp.func
def _rotate(p: Plane, k: int) -> Plane:
    q = Plane()
    q.a = p.b if k == 0 else p.a
    q.b = p.b if k == 2 else p.c
    q.c = p.a if k == 0 else (p.b if k == 1 else p.c)
    q.lo = p.lo
    q.mid = p.mid
    q.hi = p.hi
    return q


@wp.func
def _offset_product(x: wp.vec4l, p: Plane):
    return _product(_Triple(x[0], x[1], x[2], x[3], wp.int64(0), wp.int64(0)), p)


@wp.func
def _coordinate(x: wp.vec4l, y: wp.vec4l, z: wp.vec4l, a: Plane, b: Plane, c: Plane) -> wp.float64:
    # Cramer's numerator is -d_a (b x c) - d_b (c x a) + d_c (b x a).
    # Accumulate signed base-2^28 coefficients before floating conversion.
    # Six carries suffice for < 3 * 2^191. Each digit sums at most nine
    # products < 2^56, and the most significant digit stays signed.
    t = _offset_product(z, c) - _offset_product(x, a) - _offset_product(y, b)
    for j in range(6):
        t[j + 1] = t[j + 1] + (t[j] >> _SHIFT)
    value = wp.float64(t[6])
    for j in range(6):
        value = value * wp.float64(268435456) + wp.float64(t[5 - j] & _MASK)
    return value


@wp.func
def _center64(planes: wp.array[Plane], a: Plane, edges: wp.array[int], start: int, length: int, k: int):
    b = _rotate(planes[wp.abs(edges[start + length - 1]) - 1], k)
    bx, by, _bz = _cross(b, a)
    x, y = wp.float64(0), wp.float64(0)
    for j in range(length):
        c = _rotate(planes[wp.abs(edges[start + j]) - 1], k)
        cx, cy, _cz = _cross(c, a)
        u, v, w = _cross(b, c)
        t = _triple(u, v, w, a)
        den = wp.float64(t[5])
        for h in range(5):
            den = den * wp.float64(268435456) + wp.float64(t[4 - h])
        if den == wp.float64(0):
            return wp.float64(0), wp.float64(0), False
        x += _coordinate(u, cx, bx, a, b, c) / den
        y += _coordinate(v, cy, by, a, b, c) / den
        b, bx, by = c, cx, cy
    x /= wp.float64(length)
    y /= wp.float64(length)
    valid = wp.abs(x) < wp.float64(67108864) and wp.abs(y) < wp.float64(67108864)
    return x, y, valid


@wp.func
def _evaluate64(p: Plane, x: wp.int64, y: wp.int64, den: wp.int64) -> wp.vec4l:
    # The projected evaluation n.x*x + n.y*y + offset*den is below
    # 2^109 in magnitude, including the full 82-bit signed offset.
    a, b = p.a & _MASK, p.b & _MASK
    u, v = p.a >> _SHIFT, p.b >> _SHIFT
    i, j = x & _MASK, y & _MASK
    r, s = x >> _SHIFT, y >> _SHIFT
    d = _offset_product(wp.vec4l(den, wp.int64(0), wp.int64(0), wp.int64(0)), p)
    low = d[0] + a * i + b * j
    mid = d[1] + a * r + b * s + u * i + v * j + (low >> _SHIFT)
    high = d[2] + u * r + v * s + (mid >> _SHIFT)
    return wp.vec4l(low & _MASK, mid & _MASK, high & _MASK, high >> _SHIFT)


@wp.func
def _strict64(
    planes: wp.array[Plane],
    edges: wp.array[int],
    start: int,
    length: int,
    s: Plane,
    k: int,
    x: wp.int64,
    y: wp.int64,
    den: wp.int64,
) -> bool:
    base = _evaluate64(s, x, y, den)
    for j in range(length):
        ref = edges[start + j]
        e = _rotate(planes[wp.abs(ref) - 1], k)
        sign = _difference64(base, _evaluate64(e, x, y, den), s.c, e.c)
        if (ref < 0) != (s.c < wp.int64(0)):
            sign = -sign
        if sign >= 0:
            return False
    return True


@wp.func
def point64(planes: wp.array[Plane], s: int, edges: wp.array[int], start: int, length: int) -> wp.vec4l:
    """Propose a finer projected center from integer meets and certify all edge signs."""
    p = planes[wp.abs(s) - 1]
    k = _dominant(p)
    support = _rotate(p, k)
    x, y, valid = _center64(planes, support, edges, start, length, k)
    if valid:
        den = wp.int64(67108864)
        u = wp.int64(wp.floor(x * wp.float64(den) + wp.float64(0.5)))
        v = wp.int64(wp.floor(y * wp.float64(den) + wp.float64(0.5)))
        if _strict64(planes, edges, start, length, support, k, u, v, den):
            return wp.vec4l(wp.int64(k), u, v, den)
    return wp.vec4l()
