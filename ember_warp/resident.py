"""Reusable resident CUDA graph for an exact Boolean on two grid meshes."""

import warp as wp

from . import candidates, columns, corner, forest, hits, indexed, query, ray, tree, witness
from .exact_io import _ref
from .forest import Forest
from .model import GeometryError, Mesh, Status, bind, check_size
from .planes import Plane, _fp_offset
from .rings import Data, Ring, Soup, copy_data, data, soup
from .select import UNION, code

wp.set_module_options({"enable_backward": False})


@wp.struct
class DeviceResult:
    """Expose output storage to downstream kernels on the same stream.

    Read counts[3] first. Zero denotes success, one signals insufficient
    capacity and two an internal invariant failure. On success counts[0:3]
    are the live ring, edge and plane counts respectively. The front, back
    and attribute arrays use the live ring count. All views expire on
    the next launch of their plan.
    """

    pool: Soup
    attrs: Data
    front: wp.array2d[int]
    back: wp.array2d[int]
    counts: wp.array[int]


@wp.kernel
def _stage(planes: wp.array[Plane], attrs: Data, target: wp.array[Plane], staged: Data):
    i = wp.tid()
    copy_data(attrs, i, staged, i, 0)
    for j in range(4):
        target[4 * i + j] = planes[4 * i + j]


@wp.struct
class _Output:
    mesh: Soup
    attrs: Data
    front: wp.array2d[int]
    back: wp.array2d[int]
    labels: wp.array[wp.vec4i]
    flags: wp.array[int]
    live: wp.array[wp.int64]
    remap: wp.array[wp.int64]
    weights: wp.array[wp.int64]
    offsets: wp.array[wp.int64]
    symbolic: wp.array[int]
    winding: wp.array2d[int]
    op: int


@wp.func
def _inside(a: int, b: int, op: int) -> bool:
    if op == -1:
        return (a | b) != 0
    if op == -2:
        return a != 0 and b != 0
    if op == -3:
        return a != 0 and b == 0
    if op == -4:
        return (a != 0) != (b != 0)
    return a >= op


@wp.func
def _save(f: Forest, o: _Output, node: int, label: wp.vec4i):
    orient = int(_inside(label[2], label[3], o.op)) - int(_inside(label[0], label[1], o.op))
    if orient == 0:
        return
    r = f.cells.rings[node]
    o.flags[node] = orient
    o.labels[node] = label
    for k in range(4):
        wp.atomic_max(o.live, r.s - 1 + k, wp.int64(1))
    if node >= f.roots:
        for j in range(r.n):
            wp.atomic_max(o.live, wp.abs(f.cells.edges[r.start + j]) - 1, wp.int64(1))
    # Summing the leaf and edge counts in one 64-bit word is safe as
    # the packed result cannot exceed one signed 32-bit page.
    weight = wp.int64(4294967296) + wp.int64(r.n)
    p = node
    while p >= f.roots:
        if ((p - f.roots) & 1) == 0:
            wp.atomic_add(o.weights, p, weight)
        p = f.parent[p]
    wp.atomic_add(o.weights, p, weight)


@wp.func
def _translated(
    cells: Soup, index: int, support: wp.vec4d, k: int, origin: wp.vec3i, corners: wp.array2d[wp.vec3i]
) -> wp.vec3d:
    # Work relative to an owner vertex, so the support offset is zero.
    # Each four-plane input block contains the face through corner zero
    # followed by the three edge planes through corners zero, one, two.
    ref = wp.abs(cells.edges[index]) - 1
    p = cells.planes[ref]
    delta = wp.vec3l(origin - corners[ref // 4, wp.max(0, ref % 4 - 1)])
    # Translate before converting to binary64 to avoid cancellation.
    # Each term fits 55 magnitude bits, including signed high digits,
    # since |delta| < 2^27 and |normal| < 2^54 per component.
    mask = wp.int64(67108863)
    shift = wp.int64(26)
    low = wp.dot(wp.vec3l(p.a & mask, p.b & mask, p.c & mask), delta)
    high = wp.dot(wp.vec3l(p.a >> shift, p.b >> shift, p.c >> shift), delta) + (low >> shift)
    offset = wp.float64(high) * wp.float64(67108864) + wp.float64(low & mask)
    e = witness._coefficients(p, k)
    return wp.vec3d(support[2] * e[0] - e[2] * support[0], support[2] * e[1] - e[2] * support[1], support[2] * offset)


@wp.func
def _propose(cells: Soup, r: Ring, corners: wp.array2d[wp.vec3i]) -> wp.vec4l:
    # Three consecutive vertices of a convex cell span a positive-area
    # triangle. Use its centroid as a guess, then check every halfspace
    # in the original frame with integer arithmetic.
    plane = cells.planes[r.s - 1]
    k = witness._dominant(plane)
    support = witness._coefficients(plane, k)
    origin = corners[r.origin, 0]
    prev = _translated(cells, r.start + r.n - 1, support, k, origin, corners)
    x = wp.float64(0)
    y = wp.float64(0)
    for j in range(3):
        line = _translated(cells, r.start + j, support, k, origin, corners)
        h = wp.cross(prev, line)
        if h[2] == wp.float64(0):
            return wp.vec4l()
        inv = wp.float64(1) / h[2]
        x += h[0] * inv
        y += h[1] * inv
        prev = line
    delta = ray._project(origin, k)
    third = wp.float64(1) / wp.float64(3)
    x = x * third + wp.float64(delta[0])
    y = y * third + wp.float64(delta[1])
    d = wp.float64(67108864)
    if wp.abs(x) < d and wp.abs(y) < d:
        u = wp.int64(wp.floor(x * d + wp.float64(0.5)))
        v = wp.int64(wp.floor(y * d + wp.float64(0.5)))
        den = wp.int64(67108864)
        if witness._strict64(cells.planes, cells.edges, r.start, r.n, witness._rotate(plane, k), k, u, v, den):
            return wp.vec4l(wp.int64(k), u, v, den)
    return wp.vec4l()


@wp.func
def _store(g: hits.Geometry, t: int, node: int, i: int, q: wp.vec4l, x: int, y: int, z: int, box: tree.Node):
    queries = g.queries
    k = int(q[0])
    outward = 2 * z > box.lo[k] + box.hi[k]
    bottom = wp.max(-67108865, z - 2)
    top = wp.min(67108863, z + 2)
    base = wp.vec3i()
    if k == 2:
        base = wp.vec3i(x, y, 0)
    elif k == 1:
        base = wp.vec3i(x, 0, y)
    else:
        base = wp.vec3i(0, x, y)
    lo = base
    hi = base
    lo[k] = bottom if outward else -67108865
    hi[k] = 67108864 if outward else top
    queries.lo[t] = lo
    queries.hi[t] = hi
    queries.info[t] = q
    queries.node[t] = node
    g.owner[t] = i
    for h in range(5):
        g.winding[t, h] = 0


@wp.func
def _invalidate(queries: hits.Queries, t: int):
    queries.lo[t] = wp.vec3i(268435456)
    queries.hi[t] = wp.vec3i(-268435456)
    queries.node[t] = -1


@wp.kernel
def _centroid_kernel(bvh: tree.Tree, g: hits.Geometry, f: Forest, o: _Output):
    t = wp.tid()
    o.weights[t] = wp.int64(0)
    o.flags[t] = 0
    if t == 0:
        o.weights[f.roots] = wp.int64(0)
    if (f.totals[1] | f.totals[7]) != 0:
        if t == 0:
            g.queries.count[0] = 0
        return
    if t == 0:
        g.queries.count[0] = f.roots + 2 * f.totals[4]
    node = bvh.order[t]
    if f.child[node] != 0:
        _invalidate(g.queries, t)
        return
    d = g.attrs
    a, b, c = d.corners[node, 0], d.corners[node, 1], d.corners[node, 2]
    axis = ray.nearest(bvh, a, b, c)
    center = ray._project(a + b + c, axis)
    q = wp.vec4l(wp.int64(axis), wp.int64(center[0]), wp.int64(center[1]), wp.int64(3))
    _store(g, t, node, node, q, center[0] // 3, center[1] // 3, center[2] // 3, bvh.nodes[0])


@wp.kernel
def _prepare(bvh: tree.Tree, g: hits.Geometry, f: Forest, o: _Output):
    u = wp.tid()
    t = u + f.roots
    queries = g.queries
    if t >= queries.count[0]:
        return
    o.weights[t] = wp.int64(0)
    o.flags[t] = 0
    if f.child[t] != 0:
        _invalidate(queries, t)
        return
    r = f.cells.rings[t]
    q = _propose(f.cells, r, g.attrs.corners)
    if q[3] == wp.int64(0):
        wp.atomic_add(f.totals, 8, 1)
        q = witness.point64(f.cells.planes, r.s, f.cells.edges, r.start, r.n)
        if q[3] == wp.int64(0):
            row = wp.atomic_add(f.totals, 9, 1)
            o.symbolic[row] = t
            for h in range(5):
                o.winding[row, h] = 0
            _invalidate(queries, t)
            return
    k = int(q[0])
    x = int(q[1] >> wp.int64(26))
    y = int(q[2] >> wp.int64(26))
    # The projection drops a largest normal component. After division
    # each coordinate term has magnitude below 2**26 and the offset term
    # below 3*2**26. Sixteen binary64 roundings per term contribute less
    # than 2**-19 height error. Pad for truncation and endpoint ties.
    normal = witness._coefficients(f.cells.planes[r.s - 1], k)
    value = normal[0] * wp.float64(q[1]) + normal[1] * wp.float64(q[2]) + normal[3] * wp.float64(q[3])
    z = int(-value / (normal[2] * wp.float64(q[3])))
    _store(g, t, t, r.origin, q, x, y, z, bvh.nodes[0])


@wp.kernel
def _gather(g: hits.Geometry, f: Forest, o: _Output):
    t = wp.tid()
    if t >= g.queries.count[0] or g.queries.node[t] < 0 or g.winding[t, 4] != 0:
        return
    i = g.owner[t]
    k = int(g.queries.info[t][0])
    p = f.cells.planes[4 * i]
    facing = wp.vec3l(p.a, p.b, p.c)[k] > wp.int64(0)
    outward = g.queries.hi[t][k] == 67108864
    a = g.winding[t, 0]
    b = g.winding[t, 1]
    c = a + g.winding[t, 2] + int(g.attrs.operand[i] == 0)
    d = b + g.winding[t, 3] + int(g.attrs.operand[i] == 1)
    label = wp.vec4i(a, b, c, d)
    if facing != outward:
        label = wp.vec4i(-c, -d, -a, -b)
    _save(f, o, g.queries.node[t], label)


@wp.func
def _guard(p: Plane, center: wp.vec3, radius: wp.vec3) -> bool:
    n = wp.vec3(float(p.a), float(p.b), float(p.c))
    d = 2.0 * float(_fp_offset(p))
    # A valid triangle box lies in +/-2^26. Each expression contains at
    # most 12 rounded operations. Bound the absolute error by 2^-16
    # times a bound on the absolute sum before cancellation.
    error = 1.52587890625e-5 * (wp.abs(d) + 268435456.0 * (wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2])))
    return wp.abs(wp.dot(n, center) + d) <= wp.dot(wp.abs(n), radius) + error


@wp.kernel
def _global(bvh: tree.Tree, d: Data, f: Forest, o: _Output):
    t = wp.tid()
    # Cover the Cartesian product in stripes without overflowing int32.
    n = f.roots
    if f.totals[9] == 0:
        return
    pitch = (n + 31) & -32
    for row in range(t // pitch, f.totals[9], wp.max(1, 262144 // pitch)):
        i = t % pitch
        if t >= wp.max(1, 262144 // pitch) * pitch:
            return
        node = o.symbolic[row]
        r = f.cells.rings[node]
        a = f.cells.edges[r.start + r.n - 1]
        b = f.cells.edges[r.start]
        planes = f.cells.planes
        for j in range(i, n, 262144):
            box = bvh.nodes[n - 1 + j]
            center = wp.vec3(box.lo + box.hi)
            radius = wp.vec3(box.hi - box.lo)
            if not _guard(planes[wp.abs(a) - 1], center, radius) or not _guard(planes[wp.abs(b) - 1], center, radius):
                continue
            q = -1 - box.child
            value = corner.contribution(planes, a, b, r.s, r.origin, q)
            if value == 3:
                wp.atomic_max(o.winding, row, 4, 1)
            elif value != 0:
                wp.atomic_add(o.winding, row, d.operand[q] + 2 * int(wp.abs(value) == 2), 1 | (value >> 31))


@wp.kernel
def _resolve(f: Forest, o: _Output):
    t = wp.tid()
    if t >= f.totals[9] or o.winding[t, 4] != 0:
        return
    a = o.winding[t, 0]
    b = o.winding[t, 1]
    label = wp.vec4i(a, b, a + o.winding[t, 2], b + o.winding[t, 3])
    _save(f, o, o.symbolic[t], label)


@wp.kernel
def _emit(f: Forest, attrs: Data, o: _Output):
    node = wp.tid()
    if node == 0:
        # The contact pass has released status words 12 and 13.
        f.totals[13] = wp.where(f.totals[7] != 0, 2, int(f.totals[1] != 0))
        if (f.totals[1] | f.totals[7]) != 0:
            for j in range(3):
                f.totals[10 + j] = 0
            return
        total = o.offsets[f.roots] - o.offsets[0]
        f.totals[10] = int(total >> wp.int64(32))
        f.totals[11] = int(total & wp.int64(4294967295))
        f.totals[12] = int(o.offsets[0])
    if (f.totals[1] | f.totals[7]) != 0:
        return
    if node < 4 * f.roots and o.remap[node + 1] != o.remap[node]:
        o.mesh.planes[int(o.remap[node])] = f.cells.planes[node]
    if node >= f.roots + 2 * f.totals[4] or o.flags[node] == 0:
        return
    r = f.cells.rings[node]
    offset = o.offsets[r.origin] - o.offsets[0]
    p = node
    while p >= f.roots:
        if ((p - f.roots) & 1) != 0:
            offset += o.weights[p - 1]
        p = f.parent[p]
    i = int(offset >> wp.int64(32))
    start = int(offset & wp.int64(4294967295))
    flipped = o.flags[node] < 0
    label = o.labels[node]
    for k in range(2):
        o.front[i, k] = label[k + 2] if flipped else label[k]
        o.back[i, k] = label[k] if flipped else label[k + 2]
    copy_data(attrs, r.origin, o.attrs, i, 0)
    refs = attrs.original_edges[r.origin]
    for k in range(3):
        refs[k] = _ref(o.remap, refs[k])
    o.attrs.original_edges[i] = refs
    if flipped:
        o.attrs.flip[i] = 1 - attrs.flip[r.origin]
    for k in range(r.n):
        j = r.n - 1 - k if flipped else k
        o.mesh.edges[start + k] = _ref(o.remap, f.cells.edges[r.start + j])
    r.start = start
    r.origin = i
    r.s = _ref(o.remap, r.s) * o.flags[node]
    o.mesh.rings[i] = r


@wp.kernel
def _join_kernel(a: tree.Tree, b: tree.Tree, result: tree.Tree):
    # The prepared ray path needs only the joint root, Morton runs and
    # leaf boxes for symbolic rescue. Interior nodes are never visited.
    i = wp.tid()
    n = a.order.shape[0]
    m = b.order.shape[0]
    if i == 0:
        root = tree.Node()
        root.lo = wp.min(a.nodes[0].lo, b.nodes[0].lo)
        root.hi = wp.max(a.nodes[0].hi, b.nodes[0].hi)
        result.nodes[0] = root
    leaf = tree.Node()
    if i < n:
        leaf = a.nodes[n - 1 + i]
    else:
        leaf = b.nodes[m - 1 + i - n]
        leaf.child -= n
    result.order[i] = -1 - leaf.child
    result.nodes[n + m - 1 + i] = leaf


class MeshIndex:
    """Index one immutable, nonempty imported CUDA mesh in its grid frame.

    Build once per operand to reuse the same index in independent pairings.
    Setup reads allocation counts. No contact between distinct operands is
    computed until a plan is launched. Keep all mesh arrays immutable.
    """

    def __init__(self, mesh):
        if not isinstance(mesh, Mesh) or not mesh.device.is_cuda:
            raise ValueError("expected a CUDA mesh")
        self.contacts = indexed.index(mesh)
        self.columns = columns.index(mesh)
        self.columns.table.uniform = int(len(self.contacts.self_cuts.records) == 0)
        self.mesh = mesh


class _Plan:
    def _initialize(self, scene, indicator, capacity, indices=None):
        self._indices = indices
        self.scene = scene
        self.indicator = indicator
        n = scene.n
        device = scene.device
        limit = 2 * max(4096, n) if capacity is None else capacity
        if type(limit) is not int or limit < 1:
            raise ValueError("capacity must be a positive integer")
        # Include the last attempted reservation wave on an exhausted
        # arena. Live leaf edges total at most 3*n + 4*limit.
        check_size(9 * n + 26 * limit)
        self.capacity = limit
        if indices is None:
            self._bvh = tree.allocate(n, device)
            self._tree = self._bvh.tree
            self._work = candidates.allocate(n, limit, device)
            self._planes = wp.empty_like(scene.planes)
            self._attrs = data(n, device)
            self._stage_input(scene)
        else:
            a, b = indices[0].contacts, indices[1].contacts
            self._tree = tree.Tree()
            self._tree.nodes = wp.empty(2 * n - 1, dtype=tree.Node, device=device)
            self._tree.order = wp.empty(n, dtype=int, device=device)
            wp.launch(_join_kernel, n, [a.tree, b.tree, self._tree], device=device)
            self._work = indexed.allocate(a, b, limit)
            self._planes = scene.planes
            self._attrs = scene.attrs
        self._forest = forest.allocate(scene, self._work.cuts, limit)
        self.totals = self._forest.totals
        self._forest.cells.planes = self._planes
        o = _Output()
        o.op = code(indicator)
        o.mesh = soup(n + limit, 3 * n + 4 * limit, wp.empty(4 * n, dtype=Plane, device=device), device)
        o.attrs = data(n + limit, device)
        o.front = wp.empty((n + limit, 2), dtype=int, device=device)
        o.back = wp.empty_like(o.front)
        o.labels = wp.empty(n + 2 * limit, dtype=wp.vec4i, device=device)
        o.flags = wp.empty(n + 2 * limit, dtype=int, device=device)
        o.symbolic = wp.empty(2 * limit, dtype=int, device=device)
        o.winding = wp.empty((2 * limit, 5), dtype=int, device=device)
        # One exclusive scan of [4*n plane marks | n root weights | 0].
        # The first root offset also gives the total plane count. Even
        # including those marks, the low word is at most 7*n + 4*limit,
        # below 2**31 by the page check. Child weights stay out of the scan.
        self._counts = wp.empty(5 * n + 2 * limit, dtype=wp.int64, device=device)
        o.live = self._counts[: 4 * n]
        o.weights = self._counts[4 * n :]
        o.remap = wp.empty(5 * n + 1, dtype=wp.int64, device=device)
        o.offsets = o.remap[4 * n :]
        self._query = query.allocate(n + 2 * limit, device, staged=indices is None)
        g = hits.Geometry()
        g.queries = self._query.queries
        g.attrs = self._attrs
        g.owner = wp.empty(n + 2 * limit, dtype=int, device=device)
        g.winding = wp.empty((n + 2 * limit, 5), dtype=int, device=device)
        self._geometry = g
        self._out = o
        self.output = DeviceResult()
        self.output.pool = o.mesh
        self.output.attrs = o.attrs
        self.output.front = o.front
        self.output.back = o.back
        self.output.counts = self.totals[10:14]
        self._temp = wp.empty(
            wp.utils.array_scan_temp_storage_size(5 * n + 1, wp.int64, device), dtype=wp.uint8, device=device
        )
        self._launched = False
        with wp.ScopedCapture(device=device, force_module_load=False) as cap:
            self._build()
            self._classify()
            self._publish()
        self._graph = cap.graph

    def _stage_input(self, scene):
        wp.launch(_stage, scene.n, [scene.planes, scene.attrs, self._planes, self._attrs], device=scene.device)

    def _build(self):
        self.totals.zero_()
        if self._indices is None:
            tree.build(self._bvh, self._attrs.corners)
            candidates.find(self._work, self._tree, self._attrs.corners)
        else:
            a, b = self._indices
            indexed.find(self._work, a.contacts, b.contacts, self._attrs.corners)
        forest.partition(self._work.cuts, self._forest, self._attrs.corners)

    def _classify(self):
        s, f, o = self.scene, self._forest, self._out
        o.live.zero_()
        args = [self._tree, self._attrs, f, o]
        wp.launch(_centroid_kernel, s.n, [self._tree, self._geometry, f, o], device=s.device, block_dim=128)
        wp.launch(_prepare, 2 * self.capacity, [self._tree, self._geometry, f, o], device=s.device, block_dim=64)
        if self._indices is None:
            self._query.totals.zero_()
            query.find(self._query, self._tree, self._geometry)
        else:
            a, b = self._indices
            columns.find(a.columns, b.columns, self._geometry)
        wp.launch(_gather, len(o.flags), [self._geometry, f, o], device=s.device)
        wp.launch(_global, 262144, args, device=s.device, block_dim=64)
        wp.launch(_resolve, 2 * self.capacity, [f, o], device=s.device)

    def _publish(self):
        s, f, o = self.scene, self._forest, self._out
        wp.utils.array_scan(self._counts[: 5 * s.n + 1], o.remap, inclusive=False, temp_storage=self._temp)
        wp.launch(_emit, max(4 * s.n, len(o.flags)), [f, self._attrs, o], device=s.device)

    def _replay(self):
        wp.capture_launch(self._graph)
        self._launched = True
        return self.output

    def mesh(self):
        """Read the final status and return sized views valid until the next launch."""
        if not self._launched:
            raise RuntimeError("launch the plan before requesting results")
        counts = self.totals.numpy().tolist()
        if counts[7]:
            raise GeometryError(Status.INVARIANT, f"resident partition or ray failure {counts[7]}")
        if counts[1]:
            raise GeometryError(Status.CAPACITY, f"resident arena exhausted at stage {counts[1]}")
        n, m, p = counts[10:13]
        o = self._out
        pool = Soup()
        pool.rings = o.mesh.rings[:n]
        pool.edges = o.mesh.edges[:m]
        pool.planes = o.mesh.planes[:p]
        attrs = Data()
        for key in Data.vars:
            setattr(attrs, key, getattr(o.attrs, key)[:n])
        stats = {
            "cells": self.scene.n + counts[4],
            "bsp_splits": counts[4],
            "levels": counts[6],
            "cuts": counts[0],
            "refined": counts[8],
            "rescues": counts[9],
        }
        result = Mesh(pool, attrs, self.scene.frame, o.front[:n], o.back[:n], stats)
        result._selected = True
        result._computed = True
        return result


class PairPlan(_Plan):
    """Capture an exact Boolean for repeated, device-resident CUDA use.

    Args:
        scene: Nonempty result of binding two original triangle imports with
            default jumps. Requires CUDA graph conditional nodes (CUDA 12.4+).
        indicator: Selection to apply after computing signed winding pairs.
        capacity: Maximum number of directed cuts, simultaneously queued
            segments and splits. A separate edge arena reserves 16 integers
            per split. On exhaustion retry with a larger plan.

    Use the same stream for construction, launches and consumption, or
    explicitly order these operations with events. Plans own mutable scratch
    and output. Keep the plan alive until all enqueued work completes.
    """

    def __init__(self, scene, indicator=UNION, *, capacity=None):
        if not getattr(scene, "_pair", False) or not scene.n or not scene.device.is_cuda:
            raise ValueError("expected a nonempty bound CUDA pair of triangle imports with default jumps")
        self._initialize(scene, indicator, capacity)

    def launch(self, scene=None):
        """Enqueue the full Boolean and return device buffers without a host read.

        Args:
            scene: Optional replacement pair on the same CUDA device with the
                same total number of triangles. Copy its exact inputs on the
                device and retain them for subsequent calls.

        Returns:
            A DeviceResult whose counts and status become valid in stream order.
        """
        if scene is not None:
            if not getattr(scene, "_pair", False) or scene.n != self.scene.n or scene.device != self.scene.device:
                raise ValueError("replacement must be a triangle pair of the same size on the same device")
            self._stage_input(scene)
            self.scene = scene
        return self._replay()


class IndexedPlan(_Plan):
    """Capture a Boolean on independent immutable CUDA mesh indices.

    Args:
        left: First MeshIndex in the common grid frame.
        right: Second MeshIndex on the same device and in the same frame.
        indicator: Selection to apply after computing signed winding pairs.
        capacity: Maximum directed cuts, queued segments and splits. Retry
            with more space if the result reports insufficient capacity.

    Bind and capture once per pair. Each launch recomputes cross contacts,
    all subdivisions, winding labels and output. Enqueue work and consume
    the result on the same stream. Keep the plan alive through consumption.
    """

    def __init__(self, left, right, indicator=UNION, *, capacity=None):
        if not isinstance(left, MeshIndex) or not isinstance(right, MeshIndex):
            raise TypeError("expected two MeshIndex operands")
        scene = bind([left.mesh, right.mesh])
        self._initialize(scene, indicator, capacity, (left, right))

    def launch(self):
        """Enqueue a full solve, returning device buffers valid until the next launch."""
        return self._replay()
