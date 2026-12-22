"""Stream directed finite cuts through two packed active-cell lists per owner."""

import warp as wp

from .model import GeometryError, Status, check_size, launch, soup
from .rings import Ring, Soup, bound, clip, get, positive_interval, relation

wp.set_module_options({"enable_backward": False})


@wp.struct
class Node:
    lo: wp.vec3i
    hi: wp.vec3i
    start: int
    n: int
    cut: int
    axis: int
    coord: int
    stalled: int
    direct: int


@wp.struct
class Level:
    pool: Soup
    nodes: wp.array[Node]
    ids: wp.array[int]
    refs: wp.array2d[int]


def scan(counts):
    offsets = wp.empty_like(counts)
    wp.utils.array_scan(counts, offsets, inclusive=False)
    total = int(offsets[-1:].numpy()[0])
    check_size(total)
    return offsets, total


def counts(n, device):
    return wp.zeros(n + 1, dtype=wp.int64, device=device)


@wp.func(inline=False)
def partition(cells: Soup, base: int, end: int, capacity: int, owner: Ring, other: Ring, pool: Soup, cut: int) -> int:
    # Swap the two lists only when at least one cell changes.
    p = get(pool.planes, cut)
    target = base + capacity if (base // capacity) % 2 == 0 else base - capacity
    cursor = base
    out = target
    changed = bool(False)
    while cursor < end:
        r = owner
        r.start = cursor + 1
        r.n = cells.edges[cursor]
        if relation(cells, r, p) == 3 and positive_interval(cells, r, pool, other, p):
            if out + r.n + 6 > target + capacity:
                return -1
            changed = True
            for t in range(2):
                n = clip(cells, r, cut if t == 0 else -cut, cells.edges, out + 1)
                if n < 3:
                    return -2
                cells.edges[out] = n
                out += 1 + n
        else:
            if out + r.n + 1 > target + capacity:
                return -1
            for i in range(r.n + 1):
                cells.edges[out + i] = cells.edges[cursor + i]
            out += 1 + r.n
        cursor += 1 + r.n
    return out if changed else end


@wp.func(inline=False)
def cut_kind(pool: Soup, r: Ring, q: Ring) -> int:
    p = get(pool.planes, q.s)
    mask = relation(pool, r, p)
    if mask == 3:
        if positive_interval(pool, r, pool, q, p):
            return 3
    elif mask == 0:
        # A separating edge of either ring excludes positive area.
        # Closed intervals meeting along that edge need no cut either.
        for k in range(r.n):
            if (relation(pool, q, bound(pool, r, k)) & 1) == 0:
                return 1
        for k in range(q.n):
            if (relation(pool, r, bound(pool, q, k)) & 1) == 0:
                return 1
        return 0
    return 1


@wp.kernel
def _pairs(level: Level, first: int, kinds: wp.array2d[int]):
    t = wp.tid()
    stride = kinds.shape[1]
    i = first + t // stride
    node = level.nodes[level.ids[i]]
    if node.cut != 0 or node.direct != 0 or node.n > stride or t % stride >= node.n:
        return
    j = node.start + t % stride
    if i != j:
        kinds[t // stride, t % stride] = cut_kind(level.pool, level.pool.rings[i], level.pool.rings[j])


@wp.kernel
def _build(
    level: Level,
    first: int,
    capacity: int,
    kinds: wp.array2d[int],
    cells: Soup,
    starts: wp.array[int],
    nr: wp.array[wp.int64],
    ne: wp.array[wp.int64],
    bad: wp.array[int],
):
    t = wp.tid()
    i = t + first
    node = level.nodes[level.ids[i]]
    if node.cut != 0:
        return
    pool = level.pool
    r = pool.rings[i]
    base = t * 2 * capacity
    if r.n + 1 > capacity:
        wp.atomic_max(bad, 0, 1)
        return
    cells.edges[base] = r.n
    for k in range(r.n):
        cells.edges[base + k + 1] = pool.edges[r.start + k]
    end = base + 1 + r.n
    other_count = node.n if node.direct == 0 else 0
    for j in range(node.start, node.start + other_count):
        if i == j:
            continue
        q = pool.rings[j]
        mask = int(1)
        if node.n <= kinds.shape[1]:
            mask = kinds[t, j - node.start]
        else:
            mask = relation(pool, r, get(pool.planes, q.s))
        if mask == 1 or mask == 2:
            continue
        num = 1 if mask == 3 else q.n
        for k in range(num):
            cut = q.s
            if mask == 0:
                cut = pool.edges[q.start + k]
                if relation(pool, r, get(pool.planes, cut)) != 3:
                    continue
            end = partition(cells, base, end, capacity, r, q, pool, cut)
            if end < 0:
                wp.atomic_max(bad, 0, -end)
                return
            base = ((end - 1) // capacity) * capacity
    starts[t] = base
    count = int(0)
    cursor = base
    while cursor < end:
        count += 1
        cursor += 1 + cells.edges[cursor]
    nr[t] = wp.int64(count)
    ne[t] = wp.int64(end - base - count)


@wp.kernel
def _unpack(
    level: Level,
    first: int,
    cells: Soup,
    starts: wp.array[int],
    nr: wp.array[wp.int64],
    ne: wp.array[wp.int64],
    out: Soup,
    ids: wp.array[int],
):
    t = wp.tid()
    if nr[t] == nr[t + 1]:
        return
    cursor = starts[t]
    offset = int(ne[t])
    for j in range(int(nr[t]), int(nr[t + 1])):
        r = level.pool.rings[t + first]
        r.start = offset
        r.n = cells.edges[cursor]
        out.rings[j] = r
        ids[j] = level.ids[t + first]
        for k in range(r.n):
            out.edges[offset + k] = cells.edges[cursor + k + 1]
        offset += r.n
        cursor += r.n + 1


def solve(level, cfg, stats):
    """Replay an uncommitted batch from immutable owners on any spill."""
    device = level.ids.device
    first = int(0)
    capacity = 2 if cfg.force_replay else cfg.scratch
    stride = min(64, max(8, cfg.threshold)) if device.is_cuda else 0
    while first < len(level.ids):
        batch = min(len(level.ids) - first, cfg.arena_words // (2 * capacity), (2**31 - 2) // max(1, stride))
        if not batch:
            raise GeometryError(Status.CAPACITY, f"owner {first} needs more than {cfg.arena_words} scratch words")
        cells = soup(0, 2 * batch * capacity, level.pool.planes, device)
        starts = wp.empty(batch, dtype=int, device=device)
        nr, ne = counts(batch, device), counts(batch, device)
        bad = wp.zeros(1, dtype=int, device=device)
        kinds = wp.empty((batch, stride), dtype=int, device=device)
        launch(_pairs, batch * stride, [level, first, kinds], device, cfg.block_dim)
        launch(_build, batch, [level, first, capacity, kinds, cells, starts, nr, ne, bad], device, cfg.block_dim)
        code = bad.numpy()[0]
        if code == 2:
            raise GeometryError(Status.INVARIANT, "degenerate BSP cell")
        if code:
            stats["retries"] += 1
            capacity = max(cfg.scratch, capacity * 2)
            continue
        ro, n = scan(nr)
        eo, m = scan(ne)
        if n:
            out = soup(n, m, level.pool.planes, device)
            ids = wp.empty(n, dtype=int, device=device)
            launch(_unpack, batch, [level, first, cells, starts, ro, eo, out, ids], device, cfg.block_dim)
            stats["cells"] += n
            stats["scratch_bytes"] = max(stats["scratch_bytes"], cells.edges.capacity)
            stats["_active_scratch"] = cells.edges.capacity
            yield out, ids
        first += batch
