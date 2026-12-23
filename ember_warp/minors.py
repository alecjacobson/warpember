"""Return determinant signs for signed one-based references to validated planes.

Normals have magnitude below 2^54 per component, offsets below 2^82.
The exact path uses signed base-2^28 digits and signed 64-bit accumulators.
Only the most significant digit of a normalized negative integer is negative.
"""

import warp as wp

from .planes import Plane

_MASK = wp.constant(wp.int64(268435455))
_SHIFT = wp.constant(wp.int64(28))
_Triple = wp.types.vector(length=6, dtype=wp.int64)
_Product = wp.types.vector(length=8, dtype=wp.int64)


@wp.func
def _minor(a: wp.int64, b: wp.int64, c: wp.int64, d: wp.int64) -> wp.vec4l:
    # (a*b - c*d) occupies at most 109 magnitude bits. Each coefficient
    # before carry has at most four elementary products below 2^56.
    a0, a1 = a & _MASK, a >> _SHIFT
    b0, b1 = b & _MASK, b >> _SHIFT
    c0, c1 = c & _MASK, c >> _SHIFT
    d0, d1 = d & _MASK, d >> _SHIFT
    p = a0 * b0 - c0 * d0
    q = a0 * b1 + a1 * b0 - c0 * d1 - c1 * d0 + (p >> _SHIFT)
    r = a1 * b1 - c1 * d1 + (q >> _SHIFT)
    return wp.vec4l(p & _MASK, q & _MASK, r & _MASK, r >> _SHIFT)


@wp.func
def _cross(a: Plane, b: Plane):
    x = _minor(a.b, b.c, a.c, b.b)
    y = _minor(a.c, b.a, a.a, b.c)
    z = _minor(a.a, b.b, a.b, b.a)
    return x, y, z


@wp.func
def _triple(x: wp.vec4l, y: wp.vec4l, z: wp.vec4l, p: Plane) -> _Triple:
    # At most six products per output digit. The six digits cover
    # |det3| < 6 * 2^162 < 2^165.
    a, b, c = p.a & _MASK, p.b & _MASK, p.c & _MASK
    u, v, w = p.a >> _SHIFT, p.b >> _SHIFT, p.c >> _SHIFT
    t0 = x[0] * a + y[0] * b + z[0] * c
    t1 = x[1] * a + y[1] * b + z[1] * c + x[0] * u + y[0] * v + z[0] * w + (t0 >> _SHIFT)
    t2 = x[2] * a + y[2] * b + z[2] * c + x[1] * u + y[1] * v + z[1] * w + (t1 >> _SHIFT)
    t3 = x[3] * a + y[3] * b + z[3] * c + x[2] * u + y[2] * v + z[2] * w + (t2 >> _SHIFT)
    t4 = x[3] * u + y[3] * v + z[3] * w + (t3 >> _SHIFT)
    return _Triple(t0 & _MASK, t1 & _MASK, t2 & _MASK, t3 & _MASK, t4 & _MASK, t4 >> _SHIFT)


@wp.func
def _product(t: _Triple, p: Plane) -> _Product:
    # The offset uses sign-magnitude encoding with 32-bit words.
    sign = wp.int64(1) - wp.int64(2) * wp.int64(p.hi >> wp.uint32(31))
    x = sign * (wp.int64(p.lo) & _MASK)
    y = sign * (((wp.int64(p.mid) << wp.int64(4)) | (wp.int64(p.lo) >> _SHIFT)) & _MASK)
    z = sign * ((wp.int64(p.hi & wp.uint32(262143)) << wp.int64(8)) | (wp.int64(p.mid) >> wp.int64(24)))
    return _Product(
        t[0] * x,
        t[1] * x + t[0] * y,
        t[2] * x + t[1] * y + t[0] * z,
        t[3] * x + t[2] * y + t[1] * z,
        t[4] * x + t[3] * y + t[2] * z,
        t[5] * x + t[4] * y + t[3] * z,
        t[5] * y + t[4] * z,
        t[5] * z,
    )


@wp.func
def _sign(high: wp.int64, low: wp.int64) -> int:
    return int(high >> wp.int64(63)) | int((high | low) != wp.int64(0))


@wp.func(inline=False)
def _exact3(planes: wp.array[Plane], i: int, j: int, k: int) -> int:
    x, y, z = _cross(planes[i], planes[j])
    t = _triple(x, y, z, planes[k])
    return _sign(t[5], t[0] | t[1] | t[2] | t[3] | t[4])


@wp.func(inline=False)
def _exact4(planes: wp.array[Plane], i: int, j: int, k: int, l: int) -> int:
    a, b, c, d = planes[i], planes[j], planes[k], planes[l]
    x, y, z = _cross(a, b)
    t = _product(_triple(x, y, z, c), d) - _product(_triple(x, y, z, d), c)
    u, v, w = _cross(c, d)
    t += _product(_triple(u, v, w, a), b) - _product(_triple(u, v, w, b), a)
    # At most 12 products below 2^56 per coefficient. Leave the high
    # digit unmasked, its magnitude fits since |det4| < 24 * 2^244.
    m0 = t[0]
    m1 = t[1] + (m0 >> _SHIFT)
    m2 = t[2] + (m1 >> _SHIFT)
    m3 = t[3] + (m2 >> _SHIFT)
    m4 = t[4] + (m3 >> _SHIFT)
    m5 = t[5] + (m4 >> _SHIFT)
    m6 = t[6] + (m5 >> _SHIFT)
    m7 = t[7] + (m6 >> _SHIFT)
    return _sign(m7, (m0 | m1 | m2 | m3 | m4 | m5 | m6) & _MASK)


@wp.func
def det3(planes: wp.array[Plane], a: int, b: int, c: int) -> int:
    """Return the oriented normal determinant sign for three signed plane IDs."""
    i, j, k = wp.abs(a) - 1, wp.abs(b) - 1, wp.abs(c) - 1
    if i == j or j == k or i == k:
        return 0
    sign = 1 | ((a ^ b ^ c) >> 31)
    return sign * _exact3(planes, i, j, k)


@wp.func
def det4(planes: wp.array[Plane], a: int, b: int, c: int, d: int) -> int:
    """Return the raw four-row determinant sign without normalizing a meet."""
    i, j, k, l = wp.abs(a) - 1, wp.abs(b) - 1, wp.abs(c) - 1, wp.abs(d) - 1
    if i == j or i == k or i == l or j == k or j == l or k == l:
        return 0
    sign = 1 | ((a ^ b ^ c ^ d) >> 31)
    return sign * _exact4(planes, i, j, k, l)
