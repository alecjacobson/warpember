"""Parallel, deterministic face-local binary partitions of finite segments."""

import warp as wp

from .candidates import Cuts
from .minors import det4
from .rings import Ring, Soup, soup
from .segments import bounded

wp.set_module_options({"enable_backward": False})

# 9*n + 26*limit < 2**31 bounds every live queue below 2**27.
# Mark a failed wave larger than capacity so its successor cannot read
# partial rings. Even two new pushes per current job cannot wrap the mark.
_FAILED = wp.constant(1 << 29)


@wp.struct
class Forest:
    cells: Soup
    priority: wp.array[wp.uint64]
    parent: wp.array[int]
    child: wp.array[int]
    jobs: wp.array[wp.vec4i]
    levels: wp.array[int]
    totals: wp.array[int]
    degree: wp.array[int]
    roots: int


@wp.func
def _push(f: Forest, slot: int, queue: int, node: int, plane: int, a: int, b: int):
    begin = queue * f.jobs.shape[0] // 2
    j = wp.atomic_add(f.levels, slot, 1)
    if j >= f.jobs.shape[0] // 2:
        wp.atomic_max(f.totals, 1, 2)
        wp.atomic_max(f.levels, slot, _FAILED)
        return
    # A fixed permutation distributes nearly sorted plane IDs through
    # the tree and gives every segment within one cell a unique priority.
    key = wp.uint32(plane) * wp.uint32(2654435761)
    wp.atomic_add(f.degree, node, 1)
    edge = wp.abs(a)
    if (edge - 1) // 4 != (plane - 1) // 4:
        edge = wp.abs(b)
    # The same atomic publishes the pivot and its transverse candidate.
    packed = (wp.uint64(key) << wp.uint64(32)) | wp.uint64(edge)
    wp.atomic_max(f.priority, node, packed)
    f.jobs[begin + j] = wp.vec4i(node, plane, a, b)


@wp.kernel
def _seed(cuts: Cuts, f: Forest, corners: wp.array2d[wp.vec3i]):
    t = wp.tid()
    if t >= wp.min(cuts.totals[0], cuts.records.shape[0]):
        return
    r = cuts.records[t]
    a = bounded(f.cells.planes, corners, r[0], r[1])
    if a[0] != 0:
        # Normalize both endpoint meets to positive denominator.
        _push(f, 0, 0, r[0], r[1], -a[0], a[1])


@wp.func
def _job(f: Forest, t: int, cur: int):
    return f.jobs[t + cur * (f.jobs.shape[0] // 2)]


@wp.func
def _ring(s: int, start: int, size: int, owner: int) -> Ring:
    r = Ring()
    r.s = s
    r.start = start
    r.n = size
    r.origin = owner
    return r


@wp.kernel
def _reset_kernel(f: Forest, index: int):
    f.levels[index] = 0


@wp.func
def _route(f: Forest, node: int, job: wp.vec4i, cut: int, side_a: int, side_b: int, next_step: int, cur: int):
    plane = job[1]
    dst = f.roots + 2 * node
    if side_a * side_b < 0:
        mid = -side_a * cut
        _push(f, next_step, 1 - cur, dst + int(side_a > 0), plane, job[2], mid)
        _push(f, next_step, 1 - cur, dst + int(side_b > 0), plane, mid, job[3])
    elif (side_a | side_b) != 0:
        _push(f, next_step, 1 - cur, dst + int(side_a + side_b > 0), plane, job[2], job[3])


@wp.func
def _commit(f: Forest, node: int, r: Ring, left: int, start: int, right: int, neg: int, pos: int, next_step: int):
    count = 2 * (r.n + 1)
    if neg - start < 3 or pos - right < 3 or neg > right or pos > start + count:
        wp.atomic_max(f.totals, 7, 1)
        wp.atomic_max(f.levels, next_step, _FAILED)
        return
    f.cells.rings[left] = _ring(r.s, start, neg - start, r.origin)
    f.cells.rings[left + 1] = _ring(r.s, right, pos - right, r.origin)
    for child in range(2):
        idx = left + child
        f.child[idx] = 0
        for side in range(2):
            f.degree[f.roots + 2 * idx + side] = 0
            f.priority[f.roots + 2 * idx + side] = wp.uint64(0)
    f.child[node] = left
    f.parent[left] = node
    f.parent[left + 1] = node


@wp.func
def _write_mask(edges: wp.array[int], start: int, lane: int, first: int, second: int, edge: int, cut: int):
    # Even bits mark surviving edges. The following bit marks a chord
    # immediately after an edge whose starting vertex is strictly inside
    # but whose ending vertex is on the other side or on the chord.
    keep = (first | second) & 0x05555555
    chord = (first & (~second)) & 0x05555555
    marks = keep | (chord << 1)
    bit = 1 << (2 * lane)
    offset = start + wp.bit_count(marks & (bit - 1))
    if (keep & bit) != 0:
        edges[offset] = edge
    if (chord & bit) != 0:
        edges[offset + 1] = cut
    return start + wp.bit_count(marks)


@wp.func
def _write_small(f: Forest, r: Ring, start: int, right: int, cut: int, codes: wp.uint64, lane: int):
    # Exclude the two endpoint signs, then rotate the corner signs to
    # recover each edge's other endpoint without another determinant.
    first = int(codes & wp.uint64((1 << (2 * r.n)) - 1))
    second = (first >> 2) | ((first & 3) << (2 * r.n - 2))
    edge = int(0)
    if lane < r.n:
        edge = f.cells.edges[r.start + lane]
    neg = _write_mask(f.cells.edges, start, lane, first, second, edge, cut)
    pos = _write_mask(f.cells.edges, right, lane, first >> 1, second >> 1, edge, -cut)
    return neg, pos


@wp.func
def _target(f: Forest, key: int):
    # Route a segment without waiting for the chosen job to allocate
    # children. A virtual key encodes (parent, side). In the next
    # wave the published child index translates it to a physical ring.
    packed = f.priority[key]
    chosen = int(wp.uint32(packed >> wp.uint64(32)) * wp.uint32(244002641))
    node = key
    if key >= f.roots:
        pair = key - f.roots
        node = f.child[pair >> 1] + (pair & 1)
    test = int(wp.uint32(packed))
    use_test = f.degree[key] > 9 and ((test - 1) >> 2) == ((chosen - 1) >> 2)
    return node, chosen, test, use_test


@wp.kernel
def _shallow_kernel(f: Forest, cur: int, step: int, next_step: int, stride: int):
    block, thread = wp.tid()
    # Each clip adds at most one edge. During the first four rounds
    # a triangle has at most six corners, leaving two of eight lanes for
    # its segment endpoints. Issue four independent jobs in one warp.
    group = thread >> 3
    lane = thread & 7
    size = f.levels[step]
    if size > f.jobs.shape[0] // 2:
        return
    if block == 0 and thread == 0:
        f.totals[6] += int(size != 0)
    for index0 in range(4 * block, size, 4 * stride):
        t = index0 + group
        # Keep the warp converged at tile operations. A partial final
        # group reads a real job and never publishes any work.
        job = _job(f, wp.min(t, size - 1), cur)
        node, chosen, test, use_test = _target(f, job[0])
        plane = job[1]
        r = f.cells.rings[node]
        # Reserve space as soon as the winner is known. Both candidate
        # chords use the same bound, so their signs need not be ready.
        active = chosen == plane and t < size
        # A clipped cycle keeps at most every edge plus one chord.
        count = 2 * (r.n + 1)
        first = int(0)
        offset = int(0)
        if lane == 0 and active:
            first = f.roots + 2 * wp.atomic_add(f.totals, 4, 1)
            offset = wp.atomic_add(f.totals, 5, count)
        cut = chosen
        e0 = int(0)
        e1 = int(0)
        if lane < r.n and (plane == chosen or use_test):
            e0 = f.cells.edges[r.start + wp.where(lane == 0, r.n - 1, lane - 1)]
            e1 = f.cells.edges[r.start + lane]
        elif lane >= 6:
            e0 = plane
            e1 = job[lane - 4]
        z = int(0)
        other = int(0)
        if e0 != 0:
            if plane == chosen or lane >= 6:
                z = det4(f.cells.planes, r.s, e0, e1, chosen)
            if use_test:
                other = det4(f.cells.planes, r.s, e0, e1, test)
        word = wp.uint64(int(z < 0) + 2 * int(z > 0)) << wp.uint64(thread * 2)
        extra = wp.uint64(int(other < 0) + 2 * int(other > 0)) << wp.uint64(thread * 2)
        codes = wp.tile_sum(wp.tile(word))[0] >> wp.uint64(16 * group)
        top = wp.tile_sum(wp.tile(extra))[0] >> wp.uint64(16 * group)
        if (top & wp.uint64(0x555)) != wp.uint64(0) and (top & wp.uint64(0xAAA)) != wp.uint64(0):
            cut = test
            codes = top
        side_a = int((codes >> wp.uint64(13)) & wp.uint64(1)) - int((codes >> wp.uint64(12)) & wp.uint64(1))
        side_b = int((codes >> wp.uint64(15)) & wp.uint64(1)) - int((codes >> wp.uint64(14)) & wp.uint64(1))
        if cut != plane and lane == 0 and t < size:
            _route(f, node, job, cut, side_a, side_b, next_step, cur)
        left = wp.tile(first)[8 * group]
        start = wp.tile(offset)[8 * group]
        if left + 1 >= f.cells.rings.shape[0] or start > f.cells.edges.shape[0] - count:
            wp.atomic_max(f.totals, 1, 3)
            wp.atomic_max(f.levels, next_step, _FAILED)
            active = False
        if active:
            right = start + r.n + 1
            neg, pos = _write_small(f, r, start, right, cut, codes, lane)
            if lane == 0:
                _commit(f, node, r, left, start, right, neg, pos, next_step)


@wp.kernel
def _split_kernel(f: Forest, cur: int, step: int, next_step: int, stride: int):
    block, lane = wp.tid()
    size = f.levels[step]
    if size > f.jobs.shape[0] // 2:
        return
    if block == 0 and lane == 0:
        f.totals[6] += int(size != 0)
    for t in range(block, size, stride):
        job = _job(f, t, cur)
        node, chosen, test, use_test = _target(f, job[0])
        plane = job[1]
        r = f.cells.rings[node]
        # A clipped cycle keeps at most every edge plus one chord.
        count = 2 * (r.n + 1)
        first = int(0)
        offset = int(0)
        if lane == 0 and chosen == plane:
            first = f.roots + 2 * wp.atomic_add(f.totals, 4, 1)
            offset = wp.atomic_add(f.totals, 5, count)
        cut = chosen
        side_a = int(0)
        side_b = int(0)
        small = r.n <= 14
        codes = wp.uint64(0)
        if small:
            # Evaluate both directions in parallel plus both endpoints
            # for routing. The first fourteen lanes of each half warp
            # test consecutive corners, and the last two the segment.
            j0 = lane & 15
            z = int(0)
            if lane < 16 or use_test:
                axis = chosen if lane < 16 else test
                e0 = int(0)
                e1 = int(0)
                if j0 < r.n and (plane == chosen or lane >= 16):
                    e0 = f.cells.edges[r.start + wp.where(j0 == 0, r.n - 1, j0 - 1)]
                    e1 = f.cells.edges[r.start + j0]
                elif j0 >= 14:
                    e0 = plane
                    e1 = job[j0 - 12]
                if e0 != 0:
                    z = det4(f.cells.planes, r.s, e0, e1, axis)
            word = wp.uint64(int(z < 0) + 2 * int(z > 0)) << wp.uint64(lane * 2)
            codes = wp.tile_sum(wp.tile(word))[0]
            top = wp.uint32(codes >> wp.uint64(32))
            if (top & wp.uint32(0x05555555)) != wp.uint32(0) and (top & wp.uint32(0x0AAAAAAA)) != wp.uint32(0):
                cut = test
                codes = wp.uint64(top)
            side_a = int((codes >> wp.uint64(29)) & wp.uint64(1)) - int((codes >> wp.uint64(28)) & wp.uint64(1))
            side_b = int((codes >> wp.uint64(31)) & wp.uint64(1)) - int((codes >> wp.uint64(30)) & wp.uint64(1))
        else:
            if use_test and r.n <= 32:
                # For a long convex chain of finite cuts, the supporting lines
                # can each peel off only one ear. Try the transverse plane at
                # a chord endpoint, reusing a triangle edge from the input.
                z = int(0)
                if lane < r.n:
                    side0 = f.cells.edges[r.start + wp.where(lane == 0, r.n - 1, lane - 1)]
                    side1 = f.cells.edges[r.start + lane]
                    z = det4(f.cells.planes, r.s, side0, side1, test)
                count0 = wp.tile_sum(wp.tile(int(z < 0) + 256 * int(z > 0)))[0]
                if (count0 & 255) > 0 and count0 >= 256:
                    cut = test
            if cut != plane:
                z = int(0)
                if lane < 2:
                    z = det4(f.cells.planes, r.s, plane, job[2 + lane], cut)
                sides = wp.tile(z)
                side_a = sides[0]
                side_b = sides[1]
        if cut != plane and lane == 0:
            _route(f, node, job, cut, side_a, side_b, next_step, cur)
        if chosen != plane:
            continue
        left = wp.tile(first)[0]
        start = wp.tile(offset)[0]
        if left + 1 >= f.cells.rings.shape[0] or start > f.cells.edges.shape[0] - count:
            wp.atomic_max(f.totals, 1, 3)
            wp.atomic_max(f.levels, next_step, _FAILED)
            continue
        edges = f.cells.edges
        planes = f.cells.planes
        right = start + r.n + 1
        if small:
            if lane < 16:
                neg0, pos0 = _write_small(f, r, start, right, cut, codes, lane)
                if lane == 0:
                    _commit(f, node, r, left, start, right, neg0, pos0, next_step)
            continue
        neg = start
        pos = right
        for base in range(0, r.n, 32):
            j = base + lane
            e = int(0)
            a = int(0)
            b = int(0)
            if j < r.n:
                e = edges[r.start + j]
                prev = edges[r.start + wp.where(j == 0, r.n - 1, j - 1)]
                a = det4(planes, r.s, prev, e, cut)
            # A warp shares the signs of its consecutive vertices in
            # two bits per lane. Only chunk boundaries need another meet.
            packed = wp.uint64(a + 1) << wp.uint64(2 * lane)
            signs = wp.tile_sum(wp.tile(packed))[0]
            if j < r.n:
                if r.n <= 32 or (lane < 31 and j + 1 < r.n):
                    index = wp.where(j == r.n - 1, 0, lane + 1)
                    b = int((signs >> wp.uint64(2 * index)) & wp.uint64(3)) - 1
                else:
                    after = edges[r.start + wp.where(j == r.n - 1, 0, j + 1)]
                    b = det4(planes, r.s, e, after, cut)
            keep_neg = int(a < 0 or b < 0)
            keep_pos = int(a > 0 or b > 0)
            split_neg = int(a < 0 and b >= 0)
            split_pos = int(a > 0 and b <= 0)
            counts = keep_neg + 2 * split_neg + 4 * keep_pos + 8 * split_pos
            lows = wp.tile_sum(wp.tile(wp.uint64(counts & 3) << wp.uint64(2 * lane)))[0]
            highs = wp.tile_sum(wp.tile(wp.uint64(counts >> 2) << wp.uint64(2 * lane)))[0]
            mask = (wp.uint64(1) << wp.uint64(2 * lane)) - wp.uint64(1)
            lo = neg + wp.bit_count(lows & mask)
            hi = pos + wp.bit_count(highs & mask)
            if keep_neg != 0:
                edges[lo] = e
            if split_neg != 0:
                edges[lo + 1] = cut
            if keep_pos != 0:
                edges[hi] = e
            if split_pos != 0:
                edges[hi + 1] = -cut
            neg += wp.bit_count(lows)
            pos += wp.bit_count(highs)
        if lane == 0:
            _commit(f, node, r, left, start, right, neg, pos, next_step)


def allocate(scene, cuts, limit):
    n = scene.n
    device = scene.device
    f = Forest()
    f.roots = n
    f.totals = cuts.totals
    f.cells = soup(n + 2 * limit, 3 * n + 16 * limit, scene.planes, device)
    f.priority = wp.empty(3 * n + 4 * limit, dtype=wp.uint64, device=device)
    f.child = wp.empty(n + 2 * limit, dtype=int, device=device)
    f.degree = wp.empty(3 * n + 4 * limit, dtype=int, device=device)
    f.parent = wp.empty(n + 2 * limit, dtype=int, device=device)
    f.levels = wp.empty(18, dtype=int, device=device)
    f.jobs = wp.empty(2 * limit, dtype=wp.vec4i, device=device)
    return f


@wp.kernel
def _init(f: Forest):
    i = wp.tid()
    if i == 0:
        f.totals[5] = 3 * f.roots
    f.child[i] = 0
    f.degree[i] = 0
    f.priority[i] = wp.uint64(0)
    for side in range(2):
        f.degree[f.roots + 2 * i + side] = 0
        f.priority[f.roots + 2 * i + side] = wp.uint64(0)
    f.cells.rings[i] = _ring(4 * i + 1, 3 * i, 3, i)
    for k in range(3):
        f.cells.edges[3 * i + k] = 4 * i + 2 + k


def partition(cuts, f, corners):
    device = f.totals.device
    f.levels.zero_()
    wp.launch(_init, f.roots, [f], device=device)
    wp.launch(_seed, len(cuts.records), [cuts, f, corners], device=device)

    def level(i, j, stride):
        wp.launch_tiled(
            _shallow_kernel if i < 4 else _split_kernel,
            dim=stride,
            inputs=[f, i % 2, i, j, stride],
            device=device,
            block_dim=32,
        )

    def start():
        # Give the first waves separate counters, avoiding a reset
        # between each pair of launches. The last two slots alternate
        # for as many additional levels as the geometry requires.
        for i in range(16):
            level(i, i + 1, 1024 if i < 8 else 384)

    def step():
        for cur in range(2):
            wp.launch(_reset_kernel, 1, [f, 17 - cur], device=device, block_dim=32)
            level(16 + cur, 17 - cur, 384)

    wp.capture_if(f.levels[:1], start)
    wp.capture_while(f.levels[16:17], step)
