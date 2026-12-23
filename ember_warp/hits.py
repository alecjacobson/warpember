"""Accumulate exact projected intersections of staged ray and face pairs."""

import warp as wp

from . import ray
from .rings import Data

wp.set_module_options({"enable_backward": False})


@wp.struct
class Queries:
    lo: wp.array[wp.vec3i]
    hi: wp.array[wp.vec3i]
    info: wp.array[wp.vec4l]
    node: wp.array[int]
    count: wp.array[int]


@wp.struct
class Geometry:
    queries: Queries
    attrs: Data
    owner: wp.array[int]
    winding: wp.array2d[int]


@wp.func
def contribute(geometry: Geometry, query_id: int, other_face_id: int):
    owner = geometry.owner[query_id]
    if owner == other_face_id:
        return
    d = geometry.attrs
    info = geometry.queries.info[query_id]
    k = int(info[0])
    x, y, den = info[1], info[2], info[3]
    a = ray._project(d.corners[other_face_id, 0], k)
    b = ray._project(d.corners[other_face_id, 1], k)
    c = ray._project(d.corners[other_face_id, 2], k)
    if not ray._hit64(a, b, c, x, y, den):
        return
    m = ray._normal(b - a, c - a)
    if m[2] == wp.int64(0):
        return
    u = ray._project(d.corners[owner, 0], k)
    v = ray._project(d.corners[owner, 1], k)
    w = ray._project(d.corners[owner, 2], k)
    n = ray._normal(v - u, w - u)
    p = ray._numerator(u, n, x, y, den)
    q = ray._numerator(a, m, x, y, den)
    slope = 1 if (m[2] > wp.int64(0)) == (n[2] > wp.int64(0)) else -1
    side = ray._relative64(p, q, n, m) * slope
    if side == 0:
        if other_face_id < owner:
            wp.atomic_max(geometry.winding, query_id, 4, 1)
        else:
            wp.atomic_add(geometry.winding, query_id, d.operand[other_face_id] + 2, slope)
    elif (side > 0) == (ray._project(geometry.queries.hi[query_id], k)[2] == 67108864):
        wp.atomic_add(geometry.winding, query_id, d.operand[other_face_id], slope)
