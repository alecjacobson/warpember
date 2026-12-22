"""Symbolically perturbed local axis paths and exact corner rays from infinity."""

import warp as wp

from .bsp import Level
from .model import GeometryError, Status, launch
from .planes import Plane, approximate, axis, det, normal, side, side_int
from .rings import Ring, Soup, bound, get

wp.set_module_options({"enable_backward": False})


@wp.func
def ref_side(p: Plane, x: wp.vec3i) -> int:
    z = side_int(p, x)
    if z != 0:
        return z
    n = normal(p)
    for k in range(3):
        if n[k] != wp.int64(0):
            return 1 if n[k] > wp.int64(0) else -1
    return 0


@wp.func(inline=False)
def lex(a: Plane, b: Plane, c: Plane, p: Plane, direction: int) -> int:
    # Evaluate p at (a(x),b(x),c(x)) = (+/-eps,+/-eps^2,0).
    # Use the first nonzero coefficient of the affine expression.
    z = side(a, b, c, p)
    if z != 0:
        return z
    w = det(a, b, c)
    z = det(p, b, c)
    if z == 0:
        z = det(a, p, c)
    return direction * w * z


@wp.func(inline=False)
def hit(pool: Soup, r: Ring, a: Plane, b: Plane, c: Plane, direction: int) -> bool:
    for j in range(r.n):
        if lex(a, b, c, bound(pool, r, j), direction) >= 0:
            return False
    return True


@wp.func(inline=False)
def cross_axis(pool: Soup, q: Ring, x: wp.vec3i, y: wp.vec3i, k: int) -> int:
    s = get(pool.planes, q.s)
    a = ref_side(s, x)
    b = ref_side(s, y)
    if a == b:
        return 0
    i = 1 if k == 0 else 0
    j = 1 if k == 2 else 2
    if hit(pool, q, axis(i, x[i]), axis(j, x[j]), s, 1):
        return a
    return 0


@wp.func(inline=False)
def witness(pool: Soup, r: Ring, lo: wp.vec3i, hi: wp.vec3i) -> wp.vec3i:
    x = wp.vec3d()
    s = get(pool.planes, r.s)
    for j in range(r.n):
        x += approximate(s, bound(pool, r, j), bound(pool, r, j + 1))
    x = x / wp.float64(r.n)
    y = wp.vec3i()
    for k in range(3):
        y[k] = wp.clamp(int(wp.floor(x[k] + wp.float64(0.5))), lo[k], hi[k] - 1)
    return y


@wp.kernel
def _classify(
    original: Soup,
    level: Level,
    cells: Soup,
    ids: wp.array[int],
    operand: wp.array[int],
    jumps: wp.array2d[int],
    fast: int,
    front: wp.array2d[int],
    back: wp.array2d[int],
    enabled: wp.array[int],
    counts: wp.array[int],
):
    t = wp.tid()
    r = cells.rings[t]
    s = get(cells.planes, r.s)
    u = normal(s)
    node = level.nodes[ids[t]]
    k = int(0)
    if wp.abs(u[1]) > wp.abs(u[0]):
        k = 1
    if wp.abs(u[2]) > wp.abs(u[k]):
        k = 2
    i = 1 if k == 0 else 0
    j = 1 if k == 2 else 2
    a = bound(cells, r, r.n - 1)
    b = bound(cells, r, 0)
    direction = int(-1)
    x = node.lo
    y = x
    z = x
    if fast != 0:
        target = witness(cells, r, node.lo, node.hi)
        pa = axis(i, target[i])
        pb = axis(j, target[j])
        if hit(cells, r, pa, pb, s, 1):
            a = pa
            b = pb
            direction = 1
            y[i] = target[i]
            z[i] = target[i]
            z[j] = target[j]
    orient = det(a, b, s)
    if orient == 0:
        wp.atomic_max(counts, 1, t + 1)
        return
    local = direction == 1
    pool = original
    begin = int(0)
    end = original.rings.shape[0]
    width = jumps.shape[1]
    approach = int(1)
    if local:
        pool = level.pool
        begin = node.start
        end = begin + node.n
        approach = ref_side(s, z)
        for h in range(width):
            front[t, h] = level.refs[ids[t], h]
    else:
        wp.atomic_add(counts, 0, 1)
    for m in range(begin, end):
        q = pool.rings[m]
        p = get(pool.planes, q.s)
        row = operand[q.origin]
        before = 0
        transition = 0
        if local:
            if x[i] != y[i]:
                before += cross_axis(pool, q, x, y, i)
            if y[j] != z[j]:
                before += cross_axis(pool, q, y, z, j)
        slope = orient * det(a, b, p)
        if slope != 0:
            # A local segment ends at the cell. The start must precede
            # the hit along the approach, including for a reversed path.
            if not local or ref_side(p, z) == approach * slope:
                rel = lex(a, b, p, s, direction)
                if rel * approach >= 0 and hit(pool, q, a, b, p, direction):
                    if rel == 0:
                        if q.origin < r.origin:
                            return
                        transition = slope
                        if approach < 0:
                            before -= slope
                    else:
                        before += approach * slope
        if before != 0 or transition != 0:
            for h in range(width):
                front[t, h] += before * jumps[row, h]
                back[t, h] += transition * jumps[row, h]
    for h in range(width):
        back[t, h] += front[t, h]
    enabled[t] = 1


def classify(scene, level, cells, ids, cfg, stats):
    device = scene.device
    n = len(cells.rings)
    shape = (n, scene.jumps.shape[1])
    f, b = [wp.zeros(shape, dtype=int, device=device) for _ in range(2)]
    enabled = wp.zeros(n, dtype=int, device=device)
    totals = wp.zeros(2, dtype=int, device=device)
    launch(
        _classify,
        n,
        [scene.pool, level, cells, ids, scene.operand, scene.jumps, int(cfg.fast_trace), f, b, enabled, totals],
        device,
        cfg.block_dim,
    )
    rescues, bad = totals.numpy()
    if bad:
        raise GeometryError(Status.INVARIANT, f"singular corner in cell {bad - 1}")
    stats["rescues"] += int(rescues)
    return f, b, enabled
