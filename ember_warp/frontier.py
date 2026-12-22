"""Deterministic level scheduling for clipped polygon soups."""

import warp as wp

from .bsp import Level, Node, counts, scan
from .model import GeometryError, Status, check_size, launch
from .planes import Plane, axis, estimate
from .rings import Data, bound, clip, get, relation, soup
from .trace import cross_axis

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _bounds(d: Data, box: wp.array[int]):
    i = wp.tid()
    for k in range(3):
        if d.original_edges[i][0] == 0:
            wp.atomic_min(box, k, -67108864)
            wp.atomic_max(box, k + 3, 67108864)
        else:
            for j in range(3):
                v = d.corners[i, j][k]
                wp.atomic_min(box, k, v - 1)
                wp.atomic_max(box, k + 3, v + 1)


@wp.kernel
def _root(box: wp.array[int], nodes: wp.array[Node], n: int):
    node = Node()
    node.n = n
    node.lo = wp.vec3i(box[0], box[1], box[2])
    node.hi = wp.vec3i(box[3], box[4], box[5])
    nodes[0] = node


def root(scene):
    device = scene.device
    out = Level()
    out.pool = scene.pool
    out.nodes = wp.empty(1, dtype=Node, device=device)
    out.ids = wp.zeros(scene.n, dtype=int, device=device)
    out.refs = wp.zeros((1, scene.jumps.shape[1]), dtype=int, device=device)
    box = wp.array([1 << 30] * 3 + [-(1 << 30)] * 3, dtype=int, device=device)
    launch(_bounds, scene.n, [scene.attrs, box], device)
    launch(_root, 1, [box, out.nodes, scene.n], device)
    return out


@wp.func(inline=False)
def constant(level: Level, t: int, op: int, d: Data, jumps: wp.array2d[int]) -> bool:
    n = level.nodes[t]
    active = bool(False)
    for h in range(jumps.shape[1]):
        changed = bool(False)
        for j in range(n.start, n.start + n.n):
            if jumps[d.operand[level.pool.rings[j].origin], h] != 0:
                changed = True
                break
        if changed:
            active = True
        else:
            inside = level.refs[t, h] != 0
            if (op == -1 and inside) or (op == -2 and not inside):
                return True
            if op == -3 and inside == (h != 0):
                return True
            if op > 0 and h == 0:
                return True
    return not active


@wp.func(inline=False)
def center(level: Level, j: int) -> wp.vec3d:
    pool = level.pool
    r = pool.rings[j]
    x = wp.vec3d()
    for k in range(r.n):
        x += estimate(get(pool.planes, r.s), bound(pool, r, k), bound(pool, r, k + 1))
    return x / wp.float64(r.n)


@wp.kernel
def _centers(level: Level, centers: wp.array[wp.vec3d], threshold: int):
    i = wp.tid()
    if level.nodes[level.ids[i]].n > threshold:
        centers[i] = center(level, i)


@wp.func(inline=False)
def candidate(level: Level, n: Node, d: Data, policy: int, centers: wp.array[wp.vec3d]) -> wp.vec2i:
    extent = n.hi - n.lo
    k = int(0)
    for h in range(1, 3):
        if extent[h] > extent[k]:
            k = h
    cut = n.lo[k] + extent[k] // 2
    if policy == 4:
        bottom = n.hi[2] + 1
        for j in range(n.start, n.start + n.n):
            face = level.pool.rings[j].origin
            if d.operand[face] == 1 and d.original_edges[face][0] != 0:
                for e in range(3):
                    bottom = wp.min(bottom, d.corners[face, e][2])
        if n.lo[2] < bottom - 1 and bottom - 1 < n.hi[2]:
            return wp.vec2i(2, bottom - 1)
        return wp.vec2i(k, cut)
    if policy == 0 or extent[k] < 2:
        return wp.vec2i(k, cut)
    # Test separating class box walls first. Intersect original triangle
    # bounds with the active node. No estimated quantity can reject a face.
    if policy == 1:
        first = d.operand[level.pool.rings[n.start].origin]
        best = wp.float64(0)
        for group in range(2):
            lo = n.hi
            hi = n.lo
            mean = wp.vec3d()
            samples = int(0)
            found = bool(False)
            for j in range(n.start, n.start + n.n):
                r = level.pool.rings[j]
                if (d.operand[r.origin] == first) == (group == 0):
                    if samples < 64:
                        mean += centers[j]
                        samples += 1
                else:
                    found = True
                    if d.original_edges[r.origin][0] == 0:
                        lo = n.lo
                        hi = n.hi
                    for e in range(3):
                        corner = d.corners[r.origin, e]
                        lo = wp.min(lo, corner)
                        hi = wp.max(hi, corner)
            if samples > 0 and found:
                mean = mean / wp.float64(samples)
                for h in range(3):
                    low = lo[h]
                    high = hi[h]
                    if low > n.lo[h] and low < n.hi[h] and wp.float64(low) - mean[h] > best:
                        best = wp.float64(low) - mean[h]
                        k = h
                        cut = low
                    if high > n.lo[h] and high < n.hi[h] and mean[h] - wp.float64(high) > best:
                        best = mean[h] - wp.float64(high)
                        k = h
                        cut = high
        if best > wp.float64(0):
            return wp.vec2i(k, cut)
    # Fixed stride sample for moments. Use a bisection on rounded
    # centroids for the literal median control.
    stride = (n.n + 63) // 64
    mean = wp.vec3d()
    sq = wp.vec3d()
    num = int(0)
    for j in range(n.start, n.start + n.n, stride):
        x = centers[j]
        mean += x
        sq += wp.cw_mul(x, x)
        num += 1
    mean = mean / wp.float64(num)
    variance = sq / wp.float64(num) - wp.cw_mul(mean, mean)
    for h in range(3):
        if extent[h] > 1 and variance[h] > variance[k]:
            k = h
    cut = int(wp.floor(mean[k] + wp.float64(0.5)))
    if policy == 3:
        low = n.lo[k]
        high = n.hi[k]
        while low < high:
            mid = low + (high - low) // 2
            before = int(0)
            for j in range(n.start, n.start + n.n):
                if int(wp.floor(centers[j][k] + wp.float64(0.5))) <= mid:
                    before += 1
            if before > n.n // 2:
                high = mid
            else:
                low = mid + 1
        cut = low
    if cut <= n.lo[k] or cut >= n.hi[k]:
        cut = n.lo[k] + extent[k] // 2
    return wp.vec2i(k, cut)


@wp.kernel
def _tag(
    level: Level,
    d: Data,
    jumps: wp.array2d[int],
    op: int,
    threshold: int,
    policy: int,
    centers: wp.array[wp.vec3d],
    certified: wp.array[int],
    shortcuts: int,
    offset: int,
    planes: wp.array[Plane],
    sizes: wp.array[wp.int64],
    stats: wp.array[wp.int64],
):
    i = wp.tid()
    n = level.nodes[i]
    planes[i] = axis(0, 0)
    if n.n == 0 or (op != 0 and constant(level, i, op, d, jumps)):
        n.cut = -1
        wp.atomic_add(stats, 0, wp.int64(1))
    elif shortcuts != 0:
        which = d.operand[level.pool.rings[n.start].origin]
        if certified[which] != 0:
            n.direct = 1
            for j in range(n.start + 1, n.start + n.n):
                if d.operand[level.pool.rings[j].origin] != which:
                    n.direct = 0
                    break
        if n.direct == 1:
            wp.atomic_add(stats, 4, wp.int64(n.n))
    if n.cut == 0 and n.direct == 0 and n.n > threshold and n.stalled < 2:
        pair = candidate(level, n, d, policy, centers)
        k = pair[0]
        x = pair[1]
        if n.lo[k] < x and x < n.hi[k]:  # noqa: PLR1716
            n.cut = offset + i + 1
            n.axis = k
            n.coord = x
            planes[i] = axis(k, x)
            sizes[i] = wp.int64(2)
    if n.cut == 0:
        wp.atomic_add(stats, 1, wp.int64(1))
        wp.atomic_add(stats, 2, wp.int64(n.n))
        if n.direct == 0:
            wp.atomic_add(stats, 3, wp.int64(n.n) * wp.int64(n.n - 1) // wp.int64(2))
    level.nodes[i] = n


@wp.kernel
def _count(
    level: Level, left: wp.array[wp.int64], right: wp.array[wp.int64], le: wp.array[wp.int64], re: wp.array[wp.int64]
):
    i = wp.tid()
    n = level.nodes[level.ids[i]]
    if n.cut <= 0:
        return
    pool = level.pool
    r = pool.rings[i]
    mask = relation(pool, r, get(pool.planes, n.cut))
    if mask != 2:
        left[i] = wp.int64(1)
        le[i] = wp.int64(clip(pool, r, n.cut, pool.edges, -1) if mask == 3 else r.n)
    if mask >= 2:
        right[i] = wp.int64(1)
        re[i] = wp.int64(clip(pool, r, -n.cut, pool.edges, -1) if mask == 3 else r.n)


@wp.func
def position(l: wp.array[wp.int64], r: wp.array[wp.int64], n: Node, i: int, h: int) -> int:
    if h == 0:
        return int(l[i] + r[n.start])
    return int(l[n.start + n.n] + r[i])


@wp.kernel
def _children(level: Level, ids: wp.array[wp.int64], l: wp.array[wp.int64], r: wp.array[wp.int64], out: Level):
    i = wp.tid()
    n = level.nodes[i]
    if n.cut <= 0:
        return
    for h in range(2):
        j = int(ids[i]) + h
        child = Node()
        child.start = position(l, r, n, n.start, h)
        child.n = position(l, r, n, n.start + n.n, h) - child.start
        child.lo = n.lo
        child.hi = n.hi
        if h == 0:
            child.hi[n.axis] = n.coord
        else:
            child.lo[n.axis] = n.coord
        if child.n >= n.n:
            child.stalled = n.stalled + 1
        out.nodes[j] = child
        for k in range(level.refs.shape[1]):
            out.refs[j, k] = level.refs[i, k]


@wp.kernel
def _scatter(
    level: Level,
    ids: wp.array[wp.int64],
    l: wp.array[wp.int64],
    r: wp.array[wp.int64],
    le: wp.array[wp.int64],
    re: wp.array[wp.int64],
    out: Level,
    bad: wp.array[int],
):
    i = wp.tid()
    t = level.ids[i]
    n = level.nodes[t]
    if n.cut <= 0:
        return
    has_left = l[i] != l[i + 1]
    has_right = r[i] != r[i + 1]
    for h in range(2):
        if (h == 0 and has_left) or (h == 1 and has_right):
            j = position(l, r, n, i, h)
            start = position(le, re, n, i, h)
            end = position(le, re, n, i + 1, h)
            target = level.pool.rings[i]
            if has_left and has_right:
                num = clip(level.pool, target, n.cut if h == 0 else -n.cut, out.pool.edges, start)
                if num < 3 or start + num != end:
                    wp.atomic_max(bad, 0, i + 1)
                target.n = num
            else:
                for k in range(target.n):
                    out.pool.edges[start + k] = level.pool.edges[target.start + k]
            target.start = start
            out.pool.rings[j] = target
            out.ids[j] = int(ids[t]) + h


@wp.kernel
def _reference(level: Level, ids: wp.array[wp.int64], d: Data, jumps: wp.array2d[int], out: Level):
    i = wp.tid()
    t = level.ids[i]
    n = level.nodes[t]
    if n.cut > 0:
        q = level.pool.rings[i]
        dest = int(ids[t]) + 1
        sign = cross_axis(level.pool, q, n.lo, out.nodes[dest].lo, n.axis)
        if sign != 0:
            for k in range(jumps.shape[1]):
                wp.atomic_add(out.refs, dest, k, sign * jumps[d.operand[q.origin], k])


def tag(scene, level, op, cfg, stats, depth):
    device = scene.device
    n = len(level.nodes)
    sizes = counts(n, device)
    values = wp.zeros(5, dtype=wp.int64, device=device)
    offset = len(level.pool.planes)
    check_size(n + offset)
    planes = wp.zeros(n, dtype=Plane, device=device)
    threshold = (
        cfg.threshold if depth < cfg.max_depth and len(level.ids) <= cfg.max_replication * scene.n else 2147483647
    )
    policy = ("midpoint", "class", "variance", "median", "feed").index(cfg.split)
    calculate = policy in (1, 2, 3) and threshold < len(level.ids)
    centers = wp.empty(len(level.ids) if calculate else 0, dtype=wp.vec3d, device=device)
    if calculate:
        launch(_centers, len(level.ids), [level, centers, threshold], device, cfg.block_dim)
    launch(
        _tag,
        n,
        [
            level,
            scene.attrs,
            scene.jumps,
            op if cfg.prune else 0,
            threshold,
            policy,
            centers,
            scene.certified,
            int(cfg.shortcuts),
            offset,
            planes,
            sizes,
            values,
        ],
        device,
        cfg.block_dim,
    )
    summary = values.numpy()
    for key, value in zip(("pruned", "leaves", "leaf_faces", "pair_attempts", "direct_faces"), summary, strict=True):
        stats[key] = stats.get(key, 0) + int(value)
    stats["levels"] += 1
    stats["frontiers"].append([n, len(level.ids), int(summary[2])])
    if summary[0] + summary[1] == n:
        return None, int(summary[2])
    ids, m = scan(sizes)
    pool = wp.empty(offset + n, dtype=Plane, device=device)
    wp.copy(pool, level.pool.planes)
    wp.copy(pool, planes, dest_offset=offset)
    level.pool.planes = pool
    return (ids, m), int(summary[2])


def advance(scene, level, plan, cfg, mark):
    ids, m = plan
    n = len(level.ids)
    device = scene.device
    arrays = [counts(n, device) for _ in range(4)]
    launch(_count, n, [level, *arrays], device, cfg.block_dim)
    offsets, totals = zip(*(scan(a) for a in arrays), strict=True)
    nf, ne = sum(totals[:2]), sum(totals[2:])
    check_size(nf, ne, m * scene.jumps.shape[1])
    out = Level()
    out.nodes = wp.empty(m, dtype=Node, device=device)
    out.ids = wp.empty(nf, dtype=int, device=device)
    out.pool = soup(nf, ne, level.pool.planes, device)
    out.refs = wp.empty((m, scene.jumps.shape[1]), dtype=int, device=device)
    bad = wp.zeros(1, dtype=int, device=device)
    launch(_children, len(level.nodes), [level, ids, *offsets[:2], out], device, cfg.block_dim)
    launch(_scatter, n, [level, ids, *offsets, out, bad], device, cfg.block_dim)
    if bad.numpy()[0]:
        raise GeometryError(Status.INVARIANT, "clip scatter count mismatch")
    mark("split")
    launch(_reference, n, [level, ids, scene.attrs, scene.jumps, out], device, cfg.block_dim)
    mark("reference")
    return out
