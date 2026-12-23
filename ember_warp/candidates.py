"""Enumerate finite cutting segments by querying conservative triangle boxes."""

from dataclasses import dataclass

import warp as wp

from .contact import contact
from .model import check_size
from .tree import LANES, Tree, box_test, first_leaf, schedule

wp.set_module_options({"enable_backward": False})


@wp.struct
class Cuts:
    """Store (input triangle, one-based cutting plane) records.

    totals[0] counts stored records. A nonzero totals[1] marks an
    incomplete result. Slots 12 and 13 track the staged prefix and
    whether any search resumed from a saved traversal cursor.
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


@dataclass(frozen=True)
class _Workspace:
    n: int
    cuts: Cuts
    pairs: wp.array
    carry: wp.array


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
    return _Workspace(
        n, result, wp.empty(capacity, dtype=wp.vec2i, device=device), wp.empty(n, dtype=int, device=device)
    )


def find(work, tree, corners):
    """Enumerate cutting records after the caller clears work.cuts.totals.

    Supply the original nondegenerate triangles in the signed 26-bit
    magnitude grid and the tree built from those same coordinates.
    Scratch saturation is handled by finishing each outstanding search.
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
    wp.launch(_queue, work.n, [tree, work.cuts, work.pairs, work.carry], device=device, block_dim=64)
    stride = min(len(work.pairs), 262144 // LANES)
    wp.launch(_evaluate, stride * LANES, [tree, work.cuts, corners, work.pairs, stride], device=device, block_dim=128)
    wp.launch(_finish, work.n, [tree, work.cuts, corners, work.carry], device=device, block_dim=64)
    return work.cuts
