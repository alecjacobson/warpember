"""Enumerate finite cutting segments by querying conservative triangle boxes."""

from dataclasses import dataclass

import warp as wp

from .contact import contact
from .model import check_size
from .tree import LANES, Node, Tree, box_test, first_leaf, group_bounds, schedule

wp.set_module_options({"enable_backward": False})


@wp.struct
class Cuts:
    """Store (input triangle, one-based cutting plane) records.

    totals[0] counts stored records. A nonzero totals[1] marks an
    incomplete result. Slots 12 and 13 track proposed tasks and queue
    overflow. Slot 14 counts overlapping pairs of 64-face groups.
    """

    records: wp.array[wp.vec2i]
    totals: wp.array[int]


@wp.func
def attach(cuts: Cuts, i: int, item: int):
    entry = wp.atomic_add(cuts.totals, 0, 1)
    if entry < cuts.records.shape[0]:
        cuts.records[entry] = wp.vec2i(i, item)
    else:
        wp.atomic_max(cuts.totals, 1, 1)
        wp.atomic_min(cuts.totals, 0, cuts.records.shape[0])


@wp.func
def _pair(cuts: Cuts, corners: wp.array2d[wp.vec3i], i: int, j: int):
    kind = contact(corners[i, 0], corners[i, 1], corners[i, 2], corners[j, 0], corners[j, 1], corners[j, 2])
    if (kind & 1) != 0:
        attach(cuts, i, 4 * j + 1)
    if (kind & 2) != 0:
        attach(cuts, j, 4 * i + 1)
    if kind == 4:
        for h in range(3):
            attach(cuts, i, 4 * j + 2 + h)
            attach(cuts, j, 4 * i + 2 + h)


@wp.kernel
def _queue(tree: Tree, cuts: Cuts, pairs: wp.array[wp.vec2i], carry: wp.array[int]):
    rank = wp.tid()
    first = tree.order.shape[0] - 1
    leaf = tree.nodes[first + rank]
    lo = leaf.lo
    hi = leaf.hi
    span = hi - lo
    size = wp.max(span[0], wp.max(span[1], span[2]))
    carry[rank] = schedule(tree, first + rank, lo, hi, True, size, pairs, cuts.totals, 12)


@wp.kernel
def _evaluate(tree: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i], pairs: wp.array[wp.vec2i], stride: int):
    t = wp.tid()
    lane = t % LANES
    for task in range(t // LANES, cuts.totals[12], stride):
        item = pairs[task]
        code = tree.width[item[1]]
        if lane >= wp.abs(code):
            continue
        left = tree.nodes[item[0]]
        right = tree.nodes[first_leaf(tree, item[1], code) + lane]
        i = -1 - left.child
        j = -1 - right.child
        test = box_test(left.lo, left.hi, right)
        a = left.hi - left.lo
        b = right.hi - right.lo
        # Assign the pair to the smaller triangle, breaking ties by ID.
        # The same order admits pruning by the largest size in a subtree.
        delta = wp.max(b[0], wp.max(b[1], b[2])) - wp.max(a[0], wp.max(a[1], a[2]))
        if (test | delta) < 0 or (delta == 0 and j <= i):
            continue
        _pair(cuts, corners, i, j)


@wp.kernel
def _finish(tree: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i], carry: wp.array[int]):
    rank = wp.tid()
    if cuts.totals[13] == 0 or carry[rank] < 0:
        return
    leaf = tree.nodes[tree.order.shape[0] - 1 + rank]
    i = -1 - leaf.child
    lo = leaf.lo
    hi = leaf.hi
    span = hi - lo
    size = wp.max(span[0], wp.max(span[1], span[2]))
    node = carry[rank]
    while node >= 0:
        data = tree.nodes[node]
        test = box_test(lo, hi, data)
        delta = int(tree.max_size[node]) - size
        test = test | delta
        j = -1 - data.child
        node = wp.where((test | data.child) < 0, data.skip, data.child)
        if (test | j) < 0 or (delta == 0 and j <= i):
            continue
        _pair(cuts, corners, i, j)


# Each Morton run contains eight consecutive leaves. Group eight runs
# together for the first pass. Include the diagonal in both passes and
# require a strict ordering only at the final triangle test.
_THREADS = 262144
_RUN = 8
_TILE = _RUN * _RUN


@wp.kernel
def _runs_kernel(tree: Tree, runs: wp.array[Node], groups: wp.array[Node]):
    block, lane = wp.tid()
    rank = 32 * block + lane
    n = tree.order.shape[0]
    start = rank * _RUN
    # Repeat the final leaf to complete both the last run and group.
    # Every lane participates in the warp exchanges.
    root = n - 1 + wp.min(n - 1, start)
    lo = tree.nodes[root].lo
    hi = tree.nodes[root].hi
    for k in range(1, _RUN):
        leaf = tree.nodes[n - 1 + wp.min(n - 1, start + k)]
        lo = wp.min(lo, leaf.lo)
        hi = wp.max(hi, leaf.hi)
    box = Node()
    box.lo = lo
    box.hi = hi
    if rank < runs.shape[0]:
        runs[rank] = box
    lo, hi = group_bounds(lo, hi, lane)
    box.lo = lo
    box.hi = hi
    if lane % _RUN == 0 and rank < runs.shape[0]:
        groups[rank // _RUN] = box


@wp.kernel
def _groups_kernel(groups: wp.array[Node], entries: wp.array[wp.vec2i], totals: wp.array[int]):
    task = wp.tid()
    i = task // groups.shape[0]
    j = task % groups.shape[0]
    if i <= j:
        box = groups[i]
        if box_test(box.lo, box.hi, groups[j]) >= 0:
            slot = wp.atomic_add(totals, 14, 1)
            entries[slot] = wp.vec2i(i, j)


@wp.kernel
def _expand_kernel(runs: wp.array[Node], entries: wp.array[wp.vec2i], pairs: wp.array[wp.vec2i], totals: wp.array[int]):
    idx = wp.tid()
    lane = idx % _TILE
    for task in range(idx // _TILE, totals[14], _THREADS // _TILE):
        item = entries[task]
        i = item[0] * _RUN + lane // _RUN
        j = item[1] * _RUN + lane % _RUN
        if j < runs.shape[0] and i <= j:
            box = runs[i]
            if box_test(box.lo, box.hi, runs[j]) >= 0:
                slot = wp.atomic_add(totals, 12, 1)
                if slot < pairs.shape[0]:
                    pairs[slot] = wp.vec2i(i, j)
                elif slot == pairs.shape[0]:
                    wp.atomic_max(totals, 13, 1)


@wp.kernel
def _tiles_kernel(
    tree: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i], pairs: wp.array[wp.vec2i], entries: wp.array[wp.vec2i]
):
    idx = wp.tid()
    lane = idx % _TILE
    n = tree.order.shape[0]
    # Dense inputs may exceed the fine queue. In that case discard its
    # entire prefix and process every run pair of the coarse entries.
    dense = cuts.totals[13] != 0
    count = wp.where(dense, cuts.totals[14] * _TILE, cuts.totals[12])
    for task in range(idx // _TILE, count, _THREADS // _TILE):
        item = wp.vec2i()
        if dense:
            item = entries[task // _TILE] * _RUN + wp.vec2i(task % _TILE // _RUN, task % _RUN)
        else:
            item = pairs[task]
        i = item[0] * _RUN + lane // _RUN
        j = item[1] * _RUN + lane % _RUN
        if j < n and i < j:
            left = tree.nodes[n - 1 + i]
            right = tree.nodes[n - 1 + j]
            if box_test(left.lo, left.hi, right) >= 0:
                _pair(cuts, corners, -1 - left.child, -1 - right.child)


@dataclass(frozen=True)
class _Workspace:
    n: int
    cuts: Cuts
    pairs: wp.array
    carry: wp.array
    runs: wp.array
    groups: wp.array
    entries: wp.array


def allocate(n, limit, device):
    """Reserve output storage for an exact triangle count and cut capacity."""
    if type(n) is not int or type(limit) is not int:
        raise TypeError("triangle count and cut limit must be integers")
    if n < 1 or limit < 1:
        raise ValueError("triangle count and cut limit must be positive")
    capacity = min(128 * n, 2**23)
    # Four planes per face. An overflowing output counter can hold one
    # excess reservation per active thread before attach clamps it.
    threads = min(capacity * LANES, 262144)
    check_size(4 * n, limit + max(threads, n))
    result = Cuts()
    result.records = wp.empty(limit, dtype=wp.vec2i, device=device)
    result.totals = wp.zeros(16, dtype=int, device=device)
    # Retain a bounded linear-space traversal for very large inputs.
    # At most 2048 groups yield fewer than 2**22 unordered group pairs
    # and fewer than 2**28 candidate run pairs, even for dense inputs.
    tiled = result.totals.device.is_cuda and 128 <= n <= 131072
    runs = (n + _RUN - 1) // _RUN if tiled else 0
    groups = (runs + _RUN - 1) // _RUN
    return _Workspace(
        n,
        result,
        wp.empty(capacity, dtype=wp.vec2i, device=device),
        wp.empty(0 if tiled else n, dtype=int, device=device),
        wp.empty(runs, dtype=Node, device=device),
        wp.empty(groups, dtype=Node, device=device),
        wp.empty(groups * (groups + 1) // 2, dtype=wp.vec2i, device=device),
    )


def find(work, tree, corners):
    """Enumerate cutting records after the caller clears work.cuts.totals.

    Supply the original nondegenerate triangles in the signed 26-bit
    magnitude grid and the tree built from those same coordinates.
    Scratch saturation triggers exhaustive processing of the remaining candidates.
    Check totals[1] before using any output, then sort the records to
    obtain deterministic order across parallel launches.
    """
    device = work.cuts.totals.device
    if not isinstance(corners, wp.array) or corners.dtype != wp.vec3i:
        raise TypeError("expected a Warp array of wp.vec3i triangle corners")
    if corners.shape != (work.n, 3) or len(tree.order) != work.n:
        raise ValueError("triangle count must agree with tree and workspace")
    if tree.order.device != device or corners.device != device:
        raise ValueError("expected tree, triangles and workspace on the same device")
    if len(work.groups):
        wp.launch_tiled(
            _runs_kernel,
            dim=(len(work.runs) + 31) // 32,
            inputs=[tree, work.runs, work.groups],
            device=device,
            block_dim=32,
        )
        wp.launch(
            _groups_kernel,
            len(work.groups) ** 2,
            [work.groups, work.entries, work.cuts.totals],
            device=device,
            block_dim=128,
        )
        wp.launch(
            _expand_kernel,
            _THREADS,
            [work.runs, work.entries, work.pairs, work.cuts.totals],
            device=device,
            block_dim=128,
        )
        wp.launch(
            _tiles_kernel, _THREADS, [tree, work.cuts, corners, work.pairs, work.entries], device=device, block_dim=128
        )
        return work.cuts
    wp.launch(_queue, work.n, [tree, work.cuts, work.pairs, work.carry], device=device, block_dim=64)
    stride = min(len(work.pairs), 262144 // LANES)
    wp.launch(_evaluate, stride * LANES, [tree, work.cuts, corners, work.pairs, stride], device=device, block_dim=128)
    wp.launch(_finish, work.n, [tree, work.cuts, corners, work.carry], device=device, block_dim=64)
    return work.cuts
