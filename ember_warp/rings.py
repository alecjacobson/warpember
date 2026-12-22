"""Device representation of an immutable plane pool and packed rings."""

import warp as wp

from .planes import Plane, det, neg, side

wp.set_module_options({"enable_backward": False})


@wp.struct
class Ring:
    s: int
    start: int
    n: int
    origin: int


@wp.struct
class Soup:
    rings: wp.array[Ring]
    edges: wp.array[int]
    planes: wp.array[Plane]


@wp.struct
class Data:
    source: wp.array[int]
    face: wp.array[int]
    operand: wp.array[int]
    flip: wp.array[int]
    original_edges: wp.array[wp.vec3i]
    corners: wp.array2d[wp.vec3i]
    uv: wp.array2d[wp.vec2d]
    material: wp.array[int]


def data(n, device):
    out = Data()
    for name, dtype in [
        ("source", int),
        ("face", int),
        ("operand", int),
        ("flip", int),
        ("material", int),
        ("original_edges", wp.vec3i),
    ]:
        setattr(out, name, wp.zeros(n, dtype=dtype, device=device))
    out.corners = wp.zeros((n, 3), dtype=wp.vec3i, device=device)
    out.uv = wp.zeros((n, 3), dtype=wp.vec2d, device=device)
    return out


def soup(n, ne, planes, device):
    out = Soup()
    out.rings = wp.empty(n, dtype=Ring, device=device)
    out.edges = wp.empty(ne, dtype=int, device=device)
    out.planes = planes
    return out


@wp.func
def shift(ref: int, offset: int) -> int:
    if ref == 0:
        return 0
    return ref + offset if ref > 0 else ref - offset


@wp.func
def copy_data(a: Data, i: int, b: Data, j: int, offset: int):
    b.source[j] = a.source[i]
    b.face[j] = a.face[i]
    b.operand[j] = a.operand[i]
    b.flip[j] = a.flip[i]
    b.material[j] = a.material[i]
    refs = a.original_edges[i]
    for k in range(3):
        refs[k] = shift(refs[k], offset)
        b.corners[j, k] = a.corners[i, k]
        b.uv[j, k] = a.uv[i, k]
    b.original_edges[j] = refs


@wp.func
def get(planes: wp.array[Plane], ref: int) -> Plane:
    p = planes[wp.abs(ref) - 1]
    if ref < 0:
        return neg(p)
    return p


@wp.func
def bound(pool: Soup, r: Ring, k: int) -> Plane:
    return get(pool.planes, pool.edges[r.start + k % r.n])


@wp.func
def vertex_side(pool: Soup, r: Ring, k: int, p: Plane) -> int:
    return side(get(pool.planes, r.s), bound(pool, r, k + r.n - 1), bound(pool, r, k), p)


@wp.func(inline=False)
def relation(pool: Soup, r: Ring, p: Plane) -> int:
    mask = int(0)
    for i in range(r.n):
        z = vertex_side(pool, r, i, p)
        if z < 0:
            mask = mask | 1
        if z > 0:
            mask = mask | 2
        if mask == 3:
            break
    return mask


@wp.func(inline=False)
def clip(pool: Soup, r: Ring, cut: int, out: wp.array[int], start: int) -> int:
    # Called only for a proper split. Keep a side iff its open edge
    # has an interior point. Insert the chord immediately on exiting.
    p = get(pool.planes, cut)
    count = int(0)
    a = vertex_side(pool, r, 0, p)
    for i in range(r.n):
        b = vertex_side(pool, r, i + 1, p)
        if a < 0 or b < 0:
            if start >= 0:
                out[start + count] = pool.edges[r.start + i]
            count += 1
        if a < 0 and b >= 0:
            if start >= 0:
                out[start + count] = cut
            count += 1
        a = b
    return count


@wp.func(inline=False)
def positive_interval(pool: Soup, r: Ring, others: Soup, q: Ring, p: Plane) -> bool:
    # Intersect the cutter line with both rings. At a transverse bound
    # keep the tighter endpoint, comparing via incidence instead of X/W.
    s = get(pool.planes, r.s)
    lo = Plane()
    hi = Plane()
    have_lo = bool(False)
    have_hi = bool(False)
    for j in range(r.n + q.n):
        e = Plane()
        if j < r.n:
            e = bound(pool, r, j)
        else:
            e = bound(others, q, j - r.n)
        d = det(s, p, e)
        if d < 0:
            if not have_lo or side(s, p, lo, e) > 0:
                lo = e
                have_lo = True
        elif d > 0:
            if not have_hi or side(s, p, hi, e) > 0:
                hi = e
                have_hi = True
        else:
            # The owner is already known to straddle. Parallel bounds of
            # the second ring are constant on the line.
            if j >= r.n and side(s, p, lo, e) > 0:
                return False
    return have_lo and have_hi and side(s, p, lo, hi) < 0
