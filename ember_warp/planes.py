"""Exact plane predicates for bounded grid inputs on CPU and CUDA.

The caller checks |normal components| < 2**54 and |offset| < 2**82 at
import. A normal minor is below 2**109, a triple determinant below 2**165,
and the four-row determinant below 2**249. Thus every prefix of each
expansion fits in Wide. No Cartesian rational differences are formed.
"""

import warp as wp

from .wide import Wide, add, as_double, from_i64, mul, opposite, sign, sub

_SIGN_BIT = wp.constant(wp.uint32(2147483648))
_MASK = wp.constant(wp.uint32(2147483647))


@wp.struct
class Plane:
    a: wp.int64
    b: wp.int64
    c: wp.int64
    lo: wp.uint32
    mid: wp.uint32
    hi: wp.uint32


@wp.func
def normal(p: Plane) -> wp.vec3l:
    return wp.vec3l(p.a, p.b, p.c)


@wp.func
def offset(p: Plane) -> Wide:
    result = Wide()
    result.words[0] = p.lo
    result.words[1] = p.mid
    result.words[2] = p.hi & _MASK
    n = int(p.lo != wp.uint32(0))
    if p.mid != wp.uint32(0):
        n = 2
    if result.words[2] != wp.uint32(0):
        n = 3
    result.length = -n if p.hi >= _SIGN_BIT else n
    return result


@wp.func
def make_plane(n: wp.vec3l, d: Wide) -> Plane:
    """Pack a normal and an offset whose magnitude is below 2**82."""
    p = Plane()
    p.a = n[0]
    p.b = n[1]
    p.c = n[2]
    p.lo = d.words[0]
    p.mid = d.words[1]
    p.hi = d.words[2]
    if d.length < 0:
        p.hi = p.hi | _SIGN_BIT
    return p


@wp.func
def max_normal(p: Plane) -> wp.int64:
    return wp.max(wp.abs(p.a), wp.max(wp.abs(p.b), wp.abs(p.c)))


@wp.func
def valid(p: Plane) -> bool:
    """Check the plane proof bounds and reject negative zero offsets."""
    limit = wp.int64(1) << wp.int64(54)
    return (
        -limit < p.a
        and p.a < limit
        and -limit < p.b
        and p.b < limit
        and -limit < p.c
        and p.c < limit
        and (p.a != wp.int64(0) or p.b != wp.int64(0) or p.c != wp.int64(0))
        and (p.hi & _MASK) < wp.uint32(262144)
        and (p.hi != _SIGN_BIT or p.lo != wp.uint32(0) or p.mid != wp.uint32(0))
    )


@wp.func
def axis(k: int, x: int) -> Plane:
    n = wp.vec3l()
    n[k] = wp.int64(1)
    return make_plane(n, from_i64(-wp.int64(x)))


@wp.func
def neg(p: Plane) -> Plane:
    result = p
    result.a = -p.a
    result.b = -p.b
    result.c = -p.c
    if (p.lo | p.mid | p.hi) != wp.uint32(0):
        result.hi = p.hi ^ _SIGN_BIT
    return result


@wp.func
def _dot(n: wp.vec3l, a: wp.vec3i) -> Wide:
    # Below 2**29 per component the absolute sum is below 3 * 2**60.
    if wp.max(wp.abs(n[0]), wp.max(wp.abs(n[1]), wp.abs(n[2]))) < wp.int64(536870912):
        return from_i64(n[0] * wp.int64(a[0]) + n[1] * wp.int64(a[1]) + n[2] * wp.int64(a[2]))
    x = mul(from_i64(n[0]), from_i64(wp.int64(a[0])))
    y = mul(from_i64(n[1]), from_i64(wp.int64(a[1])))
    z = mul(from_i64(n[2]), from_i64(wp.int64(a[2])))
    return add(add(x, y), z)


@wp.func
def _diff(a: wp.vec3i, b: wp.vec3i) -> wp.vec3l:
    return wp.vec3l(wp.int64(a[0]) - wp.int64(b[0]), wp.int64(a[1]) - wp.int64(b[1]), wp.int64(a[2]) - wp.int64(b[2]))


@wp.func
def _cross(a: wp.vec3l, b: wp.vec3l) -> wp.vec3l:
    return wp.vec3l(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@wp.func
def triangle(a: wp.vec3i, b: wp.vec3i, c: wp.vec3i) -> Plane:
    n = _cross(_diff(b, a), _diff(c, a))
    return make_plane(n, opposite(_dot(n, a)))


@wp.func
def edge(a: wp.vec3i, b: wp.vec3i, s: Plane) -> Plane:
    """Build the inward test for a directed edge with x,y,z tie order."""
    k = 0
    if wp.abs(s.b) > wp.abs(s.a):
        k = 1
    if wp.abs(s.c) > wp.max(wp.abs(s.a), wp.abs(s.b)):
        k = 2
    pole = wp.vec3l()
    pole[k] = wp.int64(1) if normal(s)[k] > wp.int64(0) else wp.int64(-1)
    n = _cross(_diff(b, a), pole)
    return make_plane(n, opposite(_dot(n, a)))


@wp.func
def _small_offset(p: Plane) -> wp.int64:
    magnitude = (wp.int64(p.mid) << wp.int64(32)) | wp.int64(p.lo)
    return -magnitude if p.hi >= _SIGN_BIT else magnitude


@wp.func
def _sgn(x: wp.int64) -> int:
    return int(x > wp.int64(0)) - int(x < wp.int64(0))


@wp.func
def exact_at_int(p: Plane, x: wp.vec3i) -> Wide:
    return add(_dot(normal(p), x), offset(p))


@wp.func(inline=False)
def det2(a: wp.int64, b: wp.int64, c: wp.int64, d: wp.int64) -> Wide:
    return sub(mul(from_i64(a), from_i64(d)), mul(from_i64(b), from_i64(c)))


@wp.func(inline=False)
def exact_w(a: Plane, b: Plane, c: Plane) -> Wide:
    """Return the signed denominator before canonicalization."""
    x = mul(from_i64(a.a), det2(b.b, b.c, c.b, c.c))
    y = mul(from_i64(a.b), det2(b.c, b.a, c.c, c.a))
    z = mul(from_i64(a.c), det2(b.a, b.b, c.a, c.b))
    return add(add(x, y), z)


@wp.func(inline=False)
def exact_h(a: Plane, b: Plane, c: Plane, p: Plane) -> Wide:
    """Evaluate p on the homogeneous point with signed W, before normalization."""
    # Expand the four-row determinant along its last column.
    m0 = mul(offset(p), exact_w(a, b, c))
    m1 = mul(offset(c), exact_w(a, b, p))
    m2 = mul(offset(b), exact_w(a, c, p))
    m3 = mul(offset(a), exact_w(b, c, p))
    return add(sub(m0, m1), sub(m2, m3))


@wp.func
def _i64_det(a: Plane, b: Plane, c: Plane) -> wp.int64:
    return a.a * (b.b * c.c - b.c * c.b) + a.b * (b.c * c.a - b.a * c.c) + a.c * (b.a * c.b - b.b * c.a)


@wp.func
def _fp_det(a: Plane, b: Plane, c: Plane) -> wp.float64:
    x = wp.float64(a.a) * (wp.float64(b.b) * wp.float64(c.c) - wp.float64(b.c) * wp.float64(c.b))
    y = wp.float64(a.b) * (wp.float64(b.c) * wp.float64(c.a) - wp.float64(b.a) * wp.float64(c.c))
    z = wp.float64(a.c) * (wp.float64(b.a) * wp.float64(c.b) - wp.float64(b.b) * wp.float64(c.a))
    return x + y + z


@wp.func
def _fp_offset(p: Plane) -> wp.float64:
    base = wp.float64(4294967296.0)
    d = (wp.float64(p.hi & _MASK) * base + wp.float64(p.mid)) * base + wp.float64(p.lo)
    return -d if p.hi >= _SIGN_BIT else d


# Binary64 filter. Each monomial contains <= 3 rounded int64 conversions,
# <= 2 rounded offset additions, <= 3 multiplications and <= 8 additions
# along its path to the result. The absolute error is <= gamma_16 times
# the sum of absolute monomials (Higham's gamma_n = nu/(1-nu), u=2^-53).
# Use 2^-44 > 24 * gamma_16 even allowing downward rounding in the bound.
# All nonzero intermediates are normal and no exponent can exceed 249.
_ERROR = wp.constant(wp.float64(5.684341886080802e-14))


@wp.func
def side_int(p: Plane, x: wp.vec3i) -> int:
    if max_normal(p) < wp.int64(536870912) and (p.hi & _MASK) == wp.uint32(0) and p.mid < wp.uint32(1073741824):
        return _sgn(p.a * wp.int64(x[0]) + p.b * wp.int64(x[1]) + p.c * wp.int64(x[2]) + _small_offset(p))
    x0 = wp.float64(p.a) * wp.float64(x[0])
    x1 = wp.float64(p.b) * wp.float64(x[1])
    x2 = wp.float64(p.c) * wp.float64(x[2])
    d = _fp_offset(p)
    value = x0 + x1 + x2 + d
    error = _ERROR * wp.max(wp.max(wp.abs(x0), wp.abs(x1)), wp.max(wp.abs(x2), wp.abs(d)))
    if wp.abs(value) > error:
        return 1 if value > wp.float64(0) else -1
    return sign(exact_at_int(p, x))


@wp.func(inline=False)
def det(a: Plane, b: Plane, c: Plane) -> int:
    na = max_normal(a)
    nb = max_normal(b)
    nc = max_normal(c)
    if wp.max(na, wp.max(nb, nc)) < wp.int64(1048576):
        return _sgn(_i64_det(a, b, c))
    if na == wp.int64(0) or nb == wp.int64(0) or nc == wp.int64(0):
        return 0
    # Two unit axis normals and a full-size third normal are common.
    # Even rounding the product down, six terms of this size fit int64.
    scale = wp.float64(na) * wp.float64(nb) * wp.float64(nc)
    if scale <= wp.float64(1152921504606846976.0):
        return _sgn(_i64_det(a, b, c))
    estimate = _fp_det(a, b, c)
    error = _ERROR * scale
    if wp.abs(estimate) > error:
        return 1 if estimate > wp.float64(0) else -1
    if normal(a) == normal(b) or normal(a) == normal(c) or normal(b) == normal(c):
        return 0
    return sign(exact_w(a, b, c))


@wp.func
def _small(p: Plane) -> bool:
    return max_normal(p) < wp.int64(16384) and p.lo < wp.uint32(65536) and (p.mid | (p.hi & _MASK)) == wp.uint32(0)


@wp.func
def _unit_axis(p: Plane, k: int) -> bool:
    return (
        normal(p)[k] == wp.int64(1)
        and normal(p)[(k + 1) % 3] == wp.int64(0)
        and normal(p)[(k + 2) % 3] == wp.int64(0)
        and (p.mid | (p.hi & _MASK)) == wp.uint32(0)
        and p.lo < _SIGN_BIT
    )


@wp.func
def _same(a: Plane, b: Plane) -> bool:
    return a.a == b.a and a.b == b.b and a.c == b.c and a.lo == b.lo and a.mid == b.mid and a.hi == b.hi


@wp.func(inline=False)
def side(a: Plane, b: Plane, c: Plane, p: Plane) -> int:
    """Return the side of p at the meet of a,b,c, or zero for a singular meet."""
    if _small(a) and _small(b) and _small(c) and _small(p):
        # The absolute sum is at most 24 * 2**(3*14+16) < 2**63.
        w = _i64_det(a, b, c)
        h = _small_offset(p) * w - _small_offset(c) * _i64_det(a, b, p)
        h += _small_offset(b) * _i64_det(a, c, p) - _small_offset(a) * _i64_det(b, c, p)
        return _sgn(h) * _sgn(w)
    if _unit_axis(a, 0) and _unit_axis(b, 1) and _unit_axis(c, 2):
        point = wp.vec3i(int(-_small_offset(a)), int(-_small_offset(b)), int(-_small_offset(c)))
        return side_int(p, point)
    orientation = det(a, b, c)
    if orientation == 0:
        return 0
    da = _fp_offset(a)
    db = _fp_offset(b)
    dc = _fp_offset(c)
    dp = _fp_offset(p)
    estimate = dp * _fp_det(a, b, c) - dc * _fp_det(a, b, p) + db * _fp_det(a, c, p) - da * _fp_det(b, c, p)
    na = wp.float64(max_normal(a))
    nb = wp.float64(max_normal(b))
    nc = wp.float64(max_normal(c))
    np = wp.float64(max_normal(p))
    scale = wp.max(wp.abs(dp) * nc, wp.abs(dc) * np) * na * nb
    scale = wp.max(scale, wp.max(wp.abs(db) * na, wp.abs(da) * nb) * nc * np)
    if wp.abs(estimate) > _ERROR * scale:
        return orientation if estimate > wp.float64(0) else -orientation
    # h is integral. If the entire interval is inside (-1, 1), h is zero.
    if _ERROR * scale < wp.float64(0.5):
        return 0
    if _same(c, p) or _same(a, p) or _same(b, p):
        return 0
    return sign(exact_h(a, b, c, p)) * orientation


@wp.func(inline=False)
def approximate(a: Plane, b: Plane, c: Plane) -> wp.vec3d:
    """Convert a finite meet to double precision for heuristics and rendering."""
    if _small(a) and _small(b) and _small(c):
        cross_bc = _cross(normal(b), normal(c))
        cross_ca = _cross(normal(c), normal(a))
        cross_ab = _cross(normal(a), normal(b))
        xyz = cross_bc * (-_small_offset(a)) + cross_ca * (-_small_offset(b)) + cross_ab * (-_small_offset(c))
        return wp.vec3d(wp.float64(xyz[0]), wp.float64(xyz[1]), wp.float64(xyz[2])) / wp.float64(_i64_det(a, b, c))
    den = as_double(exact_w(a, b, c))
    x = as_double(exact_h(a, b, c, axis(0, 0)))
    y = as_double(exact_h(a, b, c, axis(1, 0)))
    z = as_double(exact_h(a, b, c, axis(2, 0)))
    return wp.vec3d(x, y, z) / den


@wp.func(inline=False)
def estimate(a: Plane, b: Plane, c: Plane) -> wp.vec3d:
    """Estimate a grid point for scheduling, never for a geometric decision.

    Use direct binary64 Cramer quotients when conditioning permits. Reject
    an uncertain denominator or possible centi-grid-unit cancellation and
    use the full numerator/denominator conversion instead. The witness
    built from the estimate must still pass the exact half-space tests.
    """
    if _small(a) and _small(b) and _small(c):
        return approximate(a, b, c)
    na = wp.float64(max_normal(a))
    nb = wp.float64(max_normal(b))
    nc = wp.float64(max_normal(c))
    w = _fp_det(a, b, c)
    e_w = _ERROR * na * nb * nc
    if wp.abs(w) <= e_w:
        return approximate(a, b, c)
    da = _fp_offset(a)
    db = _fp_offset(b)
    dc = _fp_offset(c)
    va = wp.vec3d(wp.float64(a.a), wp.float64(a.b), wp.float64(a.c))
    vb = wp.vec3d(wp.float64(b.a), wp.float64(b.b), wp.float64(b.c))
    vc = wp.vec3d(wp.float64(c.a), wp.float64(c.b), wp.float64(c.c))
    xyz = (wp.cross(vb, vc) * (-da) + wp.cross(vc, va) * (-db) + wp.cross(va, vb) * (-dc)) / w
    e_xyz = _ERROR * wp.max(wp.abs(da) * nb * nc, wp.max(wp.abs(db) * na * nc, wp.abs(dc) * na * nb))
    size = wp.max(wp.abs(xyz[0]), wp.max(wp.abs(xyz[1]), wp.abs(xyz[2])))
    if e_xyz + e_w * size > wp.float64(0.005) * (wp.abs(w) - e_w):
        return approximate(a, b, c)
    return xyz
