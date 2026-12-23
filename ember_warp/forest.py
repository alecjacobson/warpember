"""Parallel, deterministic face-local binary partitions of finite segments."""

import warp as wp

from .candidates import Cuts
from .minors import det4
from .rings import Ring, Soup, soup
from .segments import interval

wp.set_module_options({"enable_backward": False})


@wp.struct
class Forest:
    cells: Soup
    priority: wp.array[wp.uint32]
    parent: wp.array[int]
    child: wp.array[int]
    jobs: wp.array[wp.vec4i]
    totals: wp.array[int]
    degree: wp.array[int]
    pivot: wp.array[int]
    roots: int


@wp.func
def _push(f: Forest, slot: int, queue: int, node: int, plane: int, a: int, b: int):
    begin = queue * f.jobs.shape[0] // 2
    j = wp.atomic_add(f.totals, slot, 1)
    if j >= f.jobs.shape[0] // 2:
        wp.atomic_max(f.totals, 1, 2)
        return
    # A fixed permutation distributes nearly sorted plane IDs through
    # the tree and gives every segment within one cell a unique priority.
    key = wp.uint32(plane) * wp.uint32(2654435761)
    wp.atomic_add(f.degree, node, 1)
    wp.atomic_max(f.priority, node, key)
    f.jobs[begin + j] = wp.vec4i(node, plane, a, b)


@wp.kernel
def _seed(cuts: Cuts, f: Forest):
    t = wp.tid()
    if t >= wp.min(cuts.totals[0], cuts.records.shape[0]):
        return
    r = cuts.records[t]
    a = interval(f.cells.planes, r[0], r[1])
    if a[0] != 0:
        # Normalize both endpoint meets to positive denominator.
        _push(f, 2, 0, r[0], r[1], -a[0], a[1])


@wp.func
def _job(f: Forest, t: int, cur: int):
    return f.jobs[t + cur * (f.jobs.shape[0] // 2)]


@wp.func
def _chosen(f: Forest, node: int) -> int:
    return int(f.priority[node] * wp.uint32(244002641))


@wp.func
def _ring(s: int, start: int, size: int, owner: int) -> Ring:
    r = Ring()
    r.s = s
    r.start = start
    r.n = size
    r.origin = owner
    return r


@wp.kernel
def _split(f: Forest, cur: int):
    block, lane = wp.tid()
    if block == 0 and lane == 0:
        f.totals[3 - cur] = 0
        f.totals[6] += int(f.totals[2 + cur] != 0)
    for t in range(block, wp.min(f.totals[2 + cur], f.jobs.shape[0] // 2), 2048):
        job = _job(f, t, cur)
        node, cut = job[0], job[1]
        if _chosen(f, node) != cut:
            continue
        r = f.cells.rings[node]
        if f.degree[node] > 9 and r.n <= 32:
            # For a long convex chain of finite cuts, the supporting lines
            # can each peel off only one ear. Try the transverse plane at
            # a chord endpoint, reusing a triangle edge from the input.
            test = wp.abs(job[2])
            if ((test - 1) >> 2) != ((cut - 1) >> 2):
                test = wp.abs(job[3])
            z = int(0)
            if lane < r.n and ((test - 1) >> 2) == ((cut - 1) >> 2):
                side0 = f.cells.edges[r.start + wp.where(lane == 0, r.n - 1, lane - 1)]
                side1 = f.cells.edges[r.start + lane]
                z = det4(f.cells.planes, r.s, side0, side1, test)
            count0 = wp.tile_sum(wp.tile(int(z < 0) + 256 * int(z > 0)))[0]
            if (count0 & 255) > 0 and count0 >= 256:
                cut = test
        if lane == 0:
            f.pivot[node] = cut
        # A clipped cycle keeps at most every edge plus one chord.
        count = 2 * (r.n + 1)
        first = int(0)
        offset = int(0)
        if lane == 0:
            first = f.roots + 2 * wp.atomic_add(f.totals, 4, 1)
            offset = wp.atomic_add(f.totals, 5, count)
        left = wp.tile(first)[0]
        start = wp.tile(offset)[0]
        if left + 1 >= f.cells.rings.shape[0] or start > f.cells.edges.shape[0] - count:
            wp.atomic_max(f.totals, 1, 3)
            continue
        edges = f.cells.edges
        planes = f.cells.planes
        right = start + r.n + 1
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
            counts = keep_neg + split_neg + 256 * (keep_pos + split_pos)
            sums = wp.tile_scan_inclusive(wp.tile(counts))
            total = sums[31]
            prefix = wp.untile(sums) - counts
            lo = neg + (prefix & 255)
            hi = pos + (prefix >> 8)
            if keep_neg != 0:
                edges[lo] = e
            if split_neg != 0:
                edges[lo + 1] = cut
            if keep_pos != 0:
                edges[hi] = e
            if split_pos != 0:
                edges[hi + 1] = -cut
            neg += total & 255
            pos += total >> 8
        if lane == 0:
            if neg - start < 3 or pos - right < 3 or neg > right or pos > start + count:
                wp.atomic_max(f.totals, 7, 1)
                continue
            f.cells.rings[left] = _ring(r.s, start, neg - start, r.origin)
            f.cells.rings[left + 1] = _ring(r.s, right, pos - right, r.origin)
            f.child[node] = left
            f.parent[left] = node
            f.parent[left + 1] = node


@wp.kernel
def _route(f: Forest, cur: int):
    t = wp.tid()
    if t >= wp.min(f.totals[2 + cur], f.jobs.shape[0] // 2) or f.totals[7] != 0:
        return
    job = _job(f, t, cur)
    node, cut = job[0], job[1]
    left = f.child[node]
    if left == 0:
        return
    pivot = f.pivot[node]
    if cut == pivot:
        return
    s = f.cells.rings[node].s
    planes = f.cells.planes
    a = det4(planes, s, cut, job[2], pivot)
    b = det4(planes, s, cut, job[3], pivot)
    queue = 1 - cur
    if a * b < 0:
        mid = -a * pivot
        _push(f, 2 + queue, queue, left + int(a > 0), cut, job[2], mid)
        _push(f, 2 + queue, queue, left + int(b > 0), cut, mid, job[3])
    elif (a | b) != 0:
        _push(f, 2 + queue, queue, left + int(a + b > 0), cut, job[2], job[3])


def allocate(scene, cuts, limit):
    n = scene.n
    device = scene.device
    f = Forest()
    f.roots = n
    f.totals = cuts.totals
    f.cells = soup(n + 2 * limit, 3 * n + 16 * limit, scene.planes, device)
    f.priority = wp.empty(n + 2 * limit, dtype=wp.uint32, device=device)
    f.child = wp.empty(n + 2 * limit, dtype=int, device=device)
    f.degree = wp.empty_like(f.child)
    f.pivot = wp.empty_like(f.child)
    f.parent = wp.empty(n + 2 * limit, dtype=int, device=device)
    f.jobs = wp.empty(2 * limit, dtype=wp.vec4i, device=device)
    return f


@wp.kernel
def _init(f: Forest):
    i = wp.tid()
    if i == 0:
        f.totals[5] = 3 * f.roots
    f.cells.rings[i] = _ring(4 * i + 1, 3 * i, 3, i)
    for k in range(3):
        f.cells.edges[3 * i + k] = 4 * i + 2 + k


def partition(cuts, f):
    device = f.totals.device
    f.priority.zero_()
    f.child.zero_()
    f.degree.zero_()
    wp.launch(_init, f.roots, [f], device=device)
    wp.launch(_seed, len(cuts.records), [cuts, f], device=device)

    def step():
        for cur in range(2):
            wp.launch_tiled(_split, dim=2048, inputs=[f, cur], device=device, block_dim=32)
            wp.launch(_route, len(f.jobs) // 2, [f, cur], device=device, block_dim=64)

    wp.capture_while(f.totals[2:3], step)
