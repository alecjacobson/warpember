"""Bounded finite local paths with explicit rejection and no global ray rescue.

Child windings are inherited from the symbolic subdivision algorithm. Each
finite start is certified to lie in the same open chamber as that reference
before any segment is traced. The signed plane bounds in planes.py apply to
all intermediate points, including wall intersections.
"""

import warp as wp

from .bsp import Level, Node
from .model import GeometryError, Status, check_size, launch
from .planes import Plane, axis, det, estimate, make_plane, max_normal, neg, normal, offset, side
from .rings import Ring, Soup, bound, get
from .trace import ref_side, witness
from .wide import add, from_i64, mul, opposite

wp.set_module_options({"enable_backward": False})

# Segment returns -1/+1 for an open crossing, -2/+2 for an endpoint,
# zero for a miss, and CONTACT for an ambiguous path.
CONTACT = wp.constant(3)
SINGULAR = wp.constant(1)
OUTSIDE = wp.constant(2)


@wp.struct
class Leg:
    x: Plane
    y: Plane
    start: Plane
    end: Plane


@wp.func
def leg(x: Plane, y: Plane, start: Plane, end: Plane) -> Leg:
    result = Leg()
    result.x = x
    result.y = y
    result.start = start
    result.end = end
    return result


@wp.func
def _cut(line: Leg, p: Plane) -> int:
    """Return -1 for empty, 1 to trim the start, 2 to trim the end or 0 to keep."""
    a = side(line.x, line.y, line.start, p)
    b = side(line.x, line.y, line.end, p)
    if a > 0 and b > 0:
        return -1
    if a > 0:
        return 1
    if b > 0:
        return 2
    return 0


@wp.func(inline=False)
def _location(pool: Soup, r: Ring, x: Plane, y: Plane, z: Plane) -> int:
    """Locate a point of the support relative to the closed polygon."""
    result = wp.int32(-1)
    for k in range(r.n):
        value = side(x, y, z, bound(pool, r, k))
        if value > 0:
            return 1
        if value == 0:
            result = 0
    return result


@wp.func(inline=False)
def event(pool: Soup, q: Ring, line: Leg, final: bool) -> int:
    """Return the signed event on a finite leg with nonsingular endpoints."""
    p = get(pool.planes, q.s)
    a = side(line.x, line.y, line.start, p)
    b = side(line.x, line.y, line.end, p)
    if a * b > 0:
        return 0
    if a == 0 and b == 0:
        # Clip a line contained in the support by each oriented bound.
        # Even a single point of contact invalidates the proposed leg.
        segment = line
        for k in range(q.n):
            e = bound(pool, q, k)
            trim = _cut(segment, e)
            if trim < 0:
                return 0
            if trim == 1:
                segment.start = e
            if trim == 2:
                segment.end = e
        return CONTACT
    # At least one endpoint is off p. A zero on an extension, outside q,
    # is a miss even if it occurs at a bend.
    location = _location(pool, q, line.x, line.y, p)
    if location > 0:
        return 0
    if location == 0 or a == 0:
        return CONTACT
    if b == 0:
        if not final:
            return CONTACT
        # q and the owner contain the target. Their normals must also be
        # proportional for this crossing to belong to the endpoint jump.
        for k in range(3):
            if det(p, line.end, axis(k, 0)) != 0:
                return CONTACT
        return 2 * a
    return a


@wp.func
def _wall(node: Node, index: int) -> Plane:
    k = wp.abs(index) - 1
    if index < 0:
        return neg(axis(k, node.lo[k]))
    return axis(k, node.hi[k])


@wp.struct
class Interval:
    segment: Leg
    enter: int
    leave: int
    empty: bool


@wp.func(inline=False)
def clip_leg(line: Leg, node: Node) -> Interval:
    """Clip a finite leg to the node and retain the wall closing each cut."""
    result = Interval()
    result.segment = line
    for j in range(6):
        index = (1 + j // 2) * (1 if j % 2 == 1 else -1)
        p = _wall(node, index)
        trim = _cut(result.segment, p)
        if trim < 0:
            result.empty = True
            return result
        if trim == 1:
            result.enter = index
            result.segment.start = p
        if trim == 2:
            result.leave = index
            result.segment.end = p
    return result


@wp.func(inline=False)
def _connect(original: Soup, node: Node, leave: int, enter: int, common: Plane, first: Plane, second: Plane) -> bool:
    if leave != enter:
        return False
    if leave == 0:
        return True
    wall = _wall(node, leave)
    connector = leg(wall, common, first, second)
    if det(wall, common, first) == 0 or det(wall, common, second) == 0:
        return False
    # Omitted sibling contacts are possible on subdivision walls. Certify
    # a contact-free connector against every original face, including both
    # bends. Only then can the winding be carried unchanged across it.
    for i in range(original.rings.shape[0]):
        if event(original, original.rings[i], connector, False) != 0:
            return False
    return True


@wp.func(inline=False)
def shifted(p: Plane, delta: int) -> Plane:
    """Scale by a power of two and add a positive offset within the proof limits."""
    maximum = max_normal(p)
    scale = wp.int64(1)
    while maximum < wp.int64(1) << wp.int64(53) and maximum > wp.int64(0):
        scale *= wp.int64(2)
        maximum *= wp.int64(2)
    source = offset(p)
    shift = from_i64(wp.int64(delta))
    while scale > wp.int64(0):
        new_offset = add(mul(source, from_i64(scale)), shift)
        if wp.abs(new_offset.length) <= 3 and new_offset.words[2] < wp.uint32(262144):
            return make_plane(normal(p) * scale, new_offset)
        scale = scale >> wp.int64(1)
    # A zero normal rejects this candidate at the triple check.
    return Plane()


@wp.func
def _dyadic(k: int, base: int, bits: int) -> Plane:
    scale = wp.int64(1) << wp.int64(bits)
    n = wp.vec3l()
    n[k] = scale
    d = add(mul(from_i64(wp.int64(base)), from_i64(scale)), from_i64(wp.int64(1)))
    return make_plane(n, opposite(d))


@wp.func(inline=False)
def _same_chamber(pool: Soup, node: Node, x: Plane, y: Plane, z: Plane) -> bool:
    # Each candidate is strictly inside the box. Matching the signs on
    # the whole local soup proves that no supporting plane separates it
    # from the positive infinitesimal corner used in reference propagation.
    for m in range(node.start, node.start + node.n):
        p = get(pool.planes, pool.rings[m].s)
        if side(x, y, z, p) != ref_side(p, node.lo):
            return False
    return True


@wp.func
def _pick(x: Plane, y: Plane, z: Plane, k: int) -> Plane:
    if k == 0:
        return x
    if k == 1:
        return y
    return z


@wp.struct
class Path:
    adjusted: bool
    move0: Leg
    move1: Leg
    first: Leg
    second: Leg
    last: Leg
    reason: int
    connectors: int


@wp.func(inline=False)
def _unsafe_bends(node: Node, first: Interval, second: Interval, last: Interval) -> bool:
    # Unclipped bends must lie in the open box. The connector test below
    # separately certifies clipped bends against omitted sibling contacts.
    # Reject an entire ordinary leg on a wall in either case.
    for j in range(6):
        wall = _wall(node, (1 + j // 2) * (1 if j % 2 == 1 else -1))
        a = first.segment
        b = second.segment
        c = last.segment
        if first.leave == 0 and side(a.x, a.y, a.end, wall) == 0:
            return True
        if side(b.x, b.y, b.end, wall) == 0 and (second.leave == 0 or side(b.x, b.y, b.start, wall) == 0):
            return True
        if side(c.x, c.y, c.start, wall) == 0 and side(c.x, c.y, c.end, wall) == 0:
            return True
    return False


@wp.func(inline=False)
def propose(original: Soup, node: Node, r0: Plane, r1: Plane, r2: Plane, a: Plane, b: Plane, s: Plane) -> Path:
    """Build a connected path, rejecting singular or unsafe excursions."""
    result = Path()
    if det(r0, r1, r2) == 0 or det(a, r1, r2) == 0 or det(a, b, r2) == 0 or det(a, b, s) == 0:
        result.reason = SINGULAR
        return result
    first = clip_leg(leg(r1, r2, r0, a), node)
    second = clip_leg(leg(a, r2, r1, b), node)
    last = clip_leg(leg(a, b, r2, s), node)
    if first.empty or second.empty or last.empty or first.enter != 0 or last.leave != 0:
        result.reason = OUTSIDE
        return result
    if _unsafe_bends(node, first, second, last):
        result.reason = OUTSIDE
        return result
    if not _connect(original, node, first.leave, second.enter, r2, r1, a):
        result.reason = OUTSIDE
        return result
    if not _connect(original, node, second.leave, last.enter, a, r2, b):
        result.reason = OUTSIDE
        return result
    if side(a, b, last.segment.start, s) == 0:
        result.reason = CONTACT
        return result
    result.first = first.segment
    result.second = second.segment
    result.last = last.segment
    result.connectors = int(first.leave != 0) + int(second.leave != 0)
    return result


@wp.func(inline=False)
def _accumulate(
    level: Level,
    node_id: int,
    path: Path,
    owner: int,
    t: int,
    operand: wp.array[int],
    jumps: wp.array2d[int],
    front: wp.array2d[int],
    back: wp.array2d[int],
    enabled: wp.array[int],
) -> bool:
    # Reset scratch state on every attempt. Only a complete path can set
    # the enabled flag and publish a result to the consumer.
    node = level.nodes[node_id]
    for h in range(jumps.shape[1]):
        front[t, h] = level.refs[node_id, h]
        back[t, h] = level.refs[node_id, h]
    approach = side(path.last.x, path.last.y, path.last.start, path.last.end)
    owned = wp.int32(1)
    reached = bool(False)
    for m in range(node.start, node.start + node.n):
        q = level.pool.rings[m]
        step1 = event(level.pool, q, path.first, False)
        step2 = event(level.pool, q, path.second, False)
        step3 = event(level.pool, q, path.last, True)
        if step1 == CONTACT or step2 == CONTACT or step3 == CONTACT:
            return False
        ahead = step1 + step2
        if path.adjusted:
            move0 = event(level.pool, q, path.move0, False)
            move1 = event(level.pool, q, path.move1, False)
            if move0 == CONTACT or move1 == CONTACT:
                return False
            ahead += move0 + move1
        jump = wp.int32(0)
        if wp.abs(step3) == 2:
            if q.origin < owner:
                owned = 0
            if q.origin == owner:
                reached = True
            jump = step3 // 2
        else:
            ahead += step3
        if ahead != 0 or jump != 0:
            row = operand[q.origin]
            for h in range(jumps.shape[1]):
                front[t, h] += (ahead + (jump if approach < 0 else 0)) * jumps[row, h]
                back[t, h] += (ahead + (jump if approach > 0 else 0)) * jumps[row, h]
    if not reached:
        return False
    enabled[t] = owned
    return True


@wp.func
def _near(node: Node, k: int, target: wp.vec3d, nudge: int) -> Plane:
    # Pick a strictly interior dyadic coordinate. The estimate only proposes
    # an axis, never a containment or winding decision.
    scale = wp.int64(16777216)
    key = wp.int64(target[k] * wp.float64(scale)) + wp.int64(nudge)
    value = wp.clamp(key, wp.int64(node.lo[k]) * scale + wp.int64(1), wp.int64(node.hi[k]) * scale - wp.int64(1))
    n = wp.vec3l()
    n[k] = scale
    return make_plane(n, from_i64(-value))


@wp.kernel
def _classify(
    original: Soup,
    level: Level,
    cells: Soup,
    ids: wp.array[int],
    operand: wp.array[int],
    jumps: wp.array2d[int],
    fast: int,
    attempts: int,
    front: wp.array2d[int],
    back: wp.array2d[int],
    enabled: wp.array[int],
    counts: wp.array[wp.int64],
):
    t = wp.tid()
    r = cells.rings[t]
    node_id = ids[t]
    node = level.nodes[node_id]
    s = get(cells.planes, r.s)
    if node.direct == 1:
        row = operand[r.origin]
        for h in range(jumps.shape[1]):
            front[t, h] = level.refs[node_id, h] if h != row else 0
            back[t, h] = level.refs[node_id, h] if h != row else 1
        enabled[t] = 1
        return
    x = Plane()
    y = Plane()
    z = _dyadic(2, node.lo[2], 53)
    found = bool(False)
    for m in range(7):
        bits = 5 + 7 * m
        x = _dyadic(0, node.lo[0], bits)
        y = _dyadic(1, node.lo[1], (bits + 53) // 2)
        if _same_chamber(level.pool, node, x, y, z):
            found = True
            break
    if not found:
        wp.atomic_add(counts, 7, wp.int64(1))
        wp.atomic_max(counts, 0, wp.int64(t + 1))
        return
    u = normal(s)
    k = wp.int32(0)
    for h in range(1, 3):
        if wp.abs(u[h]) > wp.abs(u[k]):
            k = h
    mean = wp.vec3d()
    if fast != 0:
        mean = witness(cells, r)
    for trial in range(-2 * fast, attempts):
        a = Plane()
        b = Plane()
        i = wp.int32(0)
        j = wp.int32(0)
        last = wp.int32(0)
        if trial < 0:
            i = (k + 1) % 3 if trial == -2 else (k + 2) % 3
            j = 3 - i - k
            last = k
            a = axis(i, int(wp.floor(mean[i] + wp.float64(0.5))))
            b = axis(j, int(wp.floor(mean[j] + wp.float64(0.5))))
        else:
            corner = ((r.origin % r.n) + (trial // 12) % r.n) % r.n
            e = bound(cells, r, corner + r.n - 1)
            g = bound(cells, r, corner)
            a = shifted(e, 1 + (trial % 7) * 3)
            b = shifted(g, 1 + (trial % 11) * 2)
            if trial % 2 == 1:
                temp = a
                a = b
                b = temp
            # Iterate all six reference permutations and both edge orders.
            permutation = ((trial // 2) % 6 + r.origin % 6) % 6
            i = permutation // 2
            j = (i + 1 + permutation % 2) % 3
            last = 3 - i - j
        if det(a, b, s) == 0:
            wp.atomic_add(counts, 1, wp.int64(1))
            continue
        if _location(cells, r, a, b, s) != -1:
            wp.atomic_add(counts, 2, wp.int64(1))
            continue
        r0 = _pick(x, y, z, i)
        r1 = _pick(x, y, z, j)
        r2 = _pick(x, y, z, last)
        # After one full permutation cycle, alternate with a finite local
        # reference closer to the shifted corner. Two extra axis legs
        # inside the box transport the old winding. Validate them as part
        # of the same transaction as the three plane exchanges.
        adjusted = trial >= 12 and (trial // 12) % 2 == 1
        start1 = r1
        start2 = r2
        if adjusted:
            target = estimate(a, b, s)
            start1 = _near(node, j, target, 1 + trial % 5)
            start2 = _near(node, last, target, -1 - trial % 7)
        path = propose(original, node, r0, start1, start2, a, b, s)
        if adjusted:
            path.adjusted = True
            path.move0 = leg(r0, r1, r2, start2)
            path.move1 = leg(r0, start2, r1, start1)
        if path.reason != 0:
            wp.atomic_add(counts, path.reason, wp.int64(1))
            continue
        if _accumulate(level, node_id, path, r.origin, t, operand, jumps, front, back, enabled):
            wp.atomic_add(counts, 4 if trial < 0 else 5, wp.int64(1))
            wp.atomic_add(counts, 6, wp.int64(path.connectors))
            wp.atomic_add(counts, 8, wp.int64(int(adjusted)))
            return
        wp.atomic_add(counts, 3, wp.int64(1))
    wp.atomic_max(counts, 0, wp.int64(t + 1))


def classify(scene, level, cells, ids, cfg, stats):
    """Resolve finite in-leaf paths or fail the batch without a symbolic rescue."""
    n = len(cells.rings)
    device = scene.device
    width = scene.jumps.shape[1]
    check_size(n * width)
    f, b = [wp.empty((n, width), dtype=int, device=device) for _ in range(2)]
    enabled = wp.zeros(n, dtype=int, device=device)
    totals = wp.zeros(9, dtype=wp.int64, device=device)
    launch(
        _classify,
        n,
        [
            scene.pool,
            level,
            cells,
            ids,
            scene.operand,
            scene.jumps,
            int(cfg.fast_trace),
            cfg.path_attempts,
            f,
            b,
            enabled,
            totals,
        ],
        device,
        cfg.block_dim,
    )
    bad, *counts = totals.numpy()
    names = ("singular", "outside", "contact", "axis", "shifted", "connectors", "reference_failures", "adjusted")
    for key, value in zip(names, counts, strict=True):
        name = "paper_" + key
        stats[name] = stats.get(name, 0) + int(value)
    if bad:
        raise GeometryError(
            Status.TRACE_UNRESOLVED,
            f"cell {bad - 1} exhausted the finite path budget ({cfg.path_attempts} shifted trials, "
            f"{counts[6]} uncertified references, {counts[0]} singular, "
            f"{counts[1]} outside, {counts[2]} contacts)",
        )
    return f, b, enabled
