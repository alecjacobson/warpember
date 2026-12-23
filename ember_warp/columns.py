"""Accelerate exact, directed axis-ray tests on immutable grid triangles."""

from dataclasses import dataclass

import warp as wp

from . import hits, ray, tree
from .model import Mesh, check_size

wp.set_module_options({"enable_backward": False})


@wp.struct
class _Table:
    extent: wp.array[wp.vec3i]
    self_hits: wp.array2d[int]
    uniform: int
    width: int
    spans: wp.array[wp.vec2i]
    faces: wp.array[wp.vec2i]


@dataclass(frozen=True)
class _Index:
    mesh: Mesh
    table: _Table


@wp.kernel
def _layout(extent: wp.array[wp.vec3i], width: int):
    shifts = wp.vec3i()
    size = extent[1] - extent[0]
    for k in range(3):
        span = int(width)
        while span < size[k]:
            span *= 2
            shifts[k] += 1
    extent[2] = shifts


@wp.func
def _clip(a: wp.vec3i, b: wp.vec3i, x: int, dx: int, shift: int, lo: int, hi: int):
    # All coordinates relative to the projected root minimum. For the
    # counterclockwise edge a -> b, maximize orientation over this column
    # in x. Require STRICT positive orientation somewhere in the y bin.
    # The formal perturbation always lies strictly inside its floor bin.
    u = b[0] - a[0]
    v = b[1] - a[1]
    t = wp.int64(u) * wp.int64(a[1]) + wp.int64(v) * wp.int64(wp.where(v < 0, x + dx, x) - a[0])
    # Coordinates are below 2^27, so t fits 55 magnitude bits. The
    # intercept of an almost vertical edge may exceed int32 outside
    # its segment. Clamp the bounds before narrowing.
    if u > 0 and t >= wp.int64(0):
        # u * ((j+1)<<shift) > t.
        lo = wp.max(lo, int(wp.min(wp.int64(hi + 1), t // (wp.int64(u) << wp.int64(shift)))))
    if u < 0 and t < wp.int64(0):
        # (-u) * (j<<shift) < -t.
        hi = int(wp.min(wp.int64(hi), (-t - wp.int64(1)) // (wp.int64(-u) << wp.int64(shift))))
    if u <= 0 and t >= wp.int64(0):
        hi = -1
    return lo, hi


@wp.kernel
def _raster(
    corners: wp.array2d[wp.vec3i],
    table: _Table,
    counts: wp.array[wp.int64],
    offsets: wp.array[wp.int64],
    fill: bool,
):
    pair, lane = wp.tid()
    k = pair % 3
    face = pair // 3
    base = table.extent[0]
    shift = ray._project(table.extent[2], k)
    a = ray._project(corners[face, 0] - base, k)
    b = ray._project(corners[face, 1] - base, k)
    c = ray._project(corners[face, 2] - base, k)
    nz = ray._normal(b - a, c - a)[2]
    if nz == wp.int64(0):
        return
    if nz < wp.int64(0):
        b, c = c, b
    start = wp.min(a, wp.min(b, c))
    end = wp.max(a, wp.max(b, c))
    first = start[0] >> shift[0]
    last = (end[0] - 1) >> shift[0]
    dx = 1 << shift[0]
    for i in range(first + lane, last + 1, 32):
        x = i << shift[0]
        lo = start[1] >> shift[1]
        hi = (end[1] - 1) >> shift[1]
        lo, hi = _clip(a, b, x, dx, shift[1], lo, hi)
        lo, hi = _clip(b, c, x, dx, shift[1], lo, hi)
        lo, hi = _clip(c, a, x, dx, shift[1], lo, hi)
        for j in range(lo, hi + 1):
            cell = (k * table.width + i) * table.width + j
            if fill:
                at = offsets[cell + 1] - wp.atomic_sub(counts, cell, wp.int64(1))
                # Axial bounds fit signed 16-bit bins because |z| < 2^26.
                # A coarse overlap only admits an extra exact hit test.
                start_bin = (start[2] + base[k]) >> 11
                end_bin = (end[2] + base[k]) >> 11
                table.faces[int(at)] = wp.vec2i(face, end_bin * 65536 + (start_bin + 32768))
            else:
                wp.atomic_add(counts, cell, wp.int64(1))


@wp.kernel
def _narrow(offsets: wp.array[wp.int64], spans: wp.array[wp.vec2i]):
    i = wp.tid()
    spans[i] = wp.vec2i(int(offsets[i]), int(offsets[i + 1]))


@wp.kernel
def _cache(corners: wp.array2d[wp.vec3i], table: _Table):
    # Record signed contributions for both ray directions, plus
    # coplanar jumps and suppression by earlier owners. Adding an
    # operand offset to every local face preserves these tie rules.
    row, lane = wp.tid()
    owner = row // 3
    k = row % 3
    u = ray._project(corners[owner, 0], k)
    v = ray._project(corners[owner, 1], k)
    w = ray._project(corners[owner, 2], k)
    n = ray._normal(v - u, w - u)
    if n[2] == wp.int64(0):
        return
    center = u + v + w
    origin = ray._project(table.extent[0], k)
    shift = ray._project(table.extent[2], k)
    i = ((center[0] - 3 * origin[0]) // 3) >> shift[0]
    j = ((center[1] - 3 * origin[1]) // 3) >> shift[1]
    span = table.spans[(k * table.width + i) * table.width + j]
    for rank in range(span[0] + lane, span[1], 16):
        face = table.faces[rank][0]
        if face == owner:
            continue
        a = ray._project(corners[face, 0], k)
        b = ray._project(corners[face, 1], k)
        c = ray._project(corners[face, 2], k)
        x, y, den = wp.int64(center[0]), wp.int64(center[1]), wp.int64(3)
        if not ray._hit64(a, b, c, x, y, den):
            continue
        m = ray._normal(b - a, c - a)
        p = ray._numerator(u, n, x, y, den)
        q = ray._numerator(a, m, x, y, den)
        slope = 1 if (m[2] > wp.int64(0)) == (n[2] > wp.int64(0)) else -1
        side = ray._relative64(p, q, n, m) * slope
        if side == 0:
            if face < owner:
                wp.atomic_max(table.self_hits, row, 3, 1)
            else:
                wp.atomic_add(table.self_hits, row, 2, slope)
        else:
            wp.atomic_add(table.self_hits, row, int(side > 0), slope)


def index(mesh):
    """Prepare projection bins independently for one immutable triangle import.

    Rasterize projected triangles against dyadic cells on each axis.
    Read one device count per attempted resolution. If many triangles
    cover most of the grid, coarsen until storage fits the linear budget.
    The single-cell case has at most three records per triangle.
    """
    if not getattr(mesh, "_triangles", False):
        raise ValueError("expected an imported triangle mesh")
    device = mesh.device
    table = _Table()
    table.uniform = 0
    table.self_hits = wp.zeros((3 * mesh.n, 4), dtype=int, device=device)
    table.extent = wp.zeros(3, dtype=wp.vec3i, device=device)
    table.faces = wp.empty(0, dtype=wp.vec2i, device=device)
    table.spans = wp.empty(0, dtype=wp.vec2i, device=device)
    table.width = 0
    if not mesh.n:
        return _Index(mesh, table)
    wp.launch(tree._reset, 1, [mesh.corners, table.extent], device=device)
    wp.launch(tree._extent, min(1024, mesh.n), [mesh.corners, table.extent], device=device)
    width = 256
    while True:
        table.width = width
        cells = 3 * width * width
        wp.launch(_layout, 1, [table.extent, width], device=device)
        counts = wp.zeros(cells + 1, dtype=wp.int64, device=device)
        offsets = wp.empty_like(counts)
        args = [mesh.corners, table, counts, offsets]
        dim = (3 * mesh.n, 32)
        wp.launch(_raster, dim, [*args, False], device=device)
        wp.utils.array_scan(counts, offsets, inclusive=False)
        total = int(offsets[-1:].numpy()[0])
        if total <= max(3 * mesh.n, 1 << 23):
            break
        width //= 2
    check_size(total)
    table.faces = wp.empty(total, dtype=wp.vec2i, device=device)
    table.spans = wp.empty(cells, dtype=wp.vec2i, device=device)
    wp.launch(_narrow, cells, [offsets, table.spans], device=device)
    wp.launch(_raster, dim, [*args, True], device=device)
    wp.launch(_cache, (3 * mesh.n, 16), [mesh.corners, table], device=device)
    return _Index(mesh, table)


_LANES = wp.constant(16)


@wp.func
def _span(table: _Table, k: int, lower: wp.vec3i):
    shift = ray._project(table.extent[2], k)
    origin = ray._project(table.extent[0], k)
    i = (lower[0] - origin[0]) >> shift[0]
    j = (lower[1] - origin[1]) >> shift[1]
    # Width is a power of two. Negative indices also fail this test.
    if wp.uint32(i | j) >= wp.uint32(table.width):
        return wp.vec2i()
    return table.spans[(k * table.width + i) * table.width + j]


@wp.kernel
def _find(left: _Table, right: _Table, split: int, geometry: hits.Geometry, stride: int):
    t = wp.tid()
    lane = t % _LANES
    for q in range(t // _LANES, geometry.queries.count[0], stride):
        if geometry.queries.node[q] < 0:
            continue
        info = geometry.queries.info[q]
        k = int(info[0])
        lower = ray._project(geometry.queries.lo[q], k)
        upper = ray._project(geometry.queries.hi[q], k)
        owner = geometry.owner[q]
        op = int(owner >= split)
        first = _span(left, k, lower)
        second = _span(right, k, lower)
        # With no self cuts, the two one-sided winding values are
        # constant over the owner's open triangle. Use the cached axis
        # and direction contribution even for a split-cell witness.
        uniform = wp.where(op == 0, left.uniform, right.uniform)
        use_cache = uniform != 0
        if not use_cache and info[3] == wp.int64(3):
            d = geometry.attrs
            center = ray._project(d.corners[owner, 0] + d.corners[owner, 1] + d.corners[owner, 2], k)
            use_cache = wp.int64(center[0]) == info[1] and wp.int64(center[1]) == info[2]
        if use_cache:
            if op == 0:
                first = wp.vec2i()
            else:
                second = wp.vec2i()
            if lane == 0:
                row = 3 * (owner - op * split) + k
                cache = left.self_hits
                if op == 1:
                    cache = right.self_hits
                geometry.winding[q, op] = cache[row, int(upper[2] == 67108864)]
                geometry.winding[q, op + 2] = cache[row, 2]
                if cache[row, 3] != 0:
                    wp.atomic_max(geometry.winding, q, 4, 1)
        size = first[1] - first[0]
        for rank in range(lane, size + (second[1] - second[0]), _LANES):
            item = wp.vec2i()
            if rank < size:
                item = left.faces[first[0] + rank]
            else:
                item = right.faces[second[0] + (rank - size)]
                item[0] += split
            if (item[1] >> 16) >= (lower[2] >> 11) and (item[1] & 65535) <= (upper[2] >> 11) + 32768:
                hits.contribute(geometry, q, item[0])


def find(left, right, geometry):
    """Accumulate hits on the populated query prefix without a host read.

    Use zeroed winding rows and the global face order from binding the
    indexed left and right operands. Transverse coordinates in the ray
    box must be the floors of the two rational coordinates. The axial
    interval (lo, hi] conservatively bounds the directed ray. Invalid
    queries have a negative node and leave their winding rows untouched.
    """
    device = left.mesh.device
    if right.mesh.device != device or geometry.queries.count.device != device:
        raise ValueError("expected indices and queries on the same device")
    if geometry.attrs.corners.shape[0] != left.mesh.n + right.mesh.n:
        raise ValueError("expected bound corners from both indexed operands")
    stride = min(len(geometry.owner), 32768)
    if stride:
        wp.launch(
            _find,
            stride * _LANES,
            [left.table, right.table, left.mesh.n, geometry, stride],
            device=device,
            block_dim=128,
        )
