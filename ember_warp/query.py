"""Traverse the integer BVH for a resident batch of axis-ray queries."""

from dataclasses import dataclass

import warp as wp

from .hits import Geometry, Queries, contribute
from .model import check_size
from .tree import LANES, Tree, box_test, first_leaf, schedule

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


# A small batch leaves many SMs idle with one walker per ray. Split
# those walks at the first two levels. Larger batches already provide
# sufficient concurrency and retain the single traversal per ray.
_SPLIT_LIMIT = 16384
_WALKERS = 4


@dataclass(frozen=True)
class _Workspace:
    queries: Queries
    pairs: wp.array
    carry: wp.array
    totals: wp.array


def allocate(size, device, *, staged=True):
    """Reserve ray and traversal storage for a positive maximum query count."""
    if type(size) is not int:
        raise TypeError("query capacity must be an integer")
    if size < 1:
        raise ValueError("query capacity must be positive")
    capacity = min(64 * size, 2**24) if staged else 0
    check_size(size + capacity)
    queries = Queries()
    queries.lo = wp.empty(size, dtype=wp.vec3i, device=device)
    queries.hi = wp.empty(size, dtype=wp.vec3i, device=device)
    queries.info = wp.empty(size, dtype=wp.vec4l, device=device)
    queries.node = wp.empty(size, dtype=int, device=device)
    queries.count = wp.zeros(1, dtype=int, device=device)
    return _Workspace(
        queries,
        wp.empty(capacity, dtype=wp.vec2i, device=device),
        wp.empty(size, dtype=int, device=device),
        wp.zeros(2, dtype=int, device=device),
    )


@wp.kernel
def _queue(tree: Tree, queries: Queries, pairs: wp.array[wp.vec2i], carry: wp.array[int], totals: wp.array[int]):
    t = wp.tid()
    count = queries.count[0]
    if count > _SPLIT_LIMIT:
        if t < count:
            # Raise low once to express half-open ray bounds using box_test.
            low = queries.lo[t] + wp.vec3i(1)
            carry[t] = schedule(tree, t, low, queries.hi[t], False, 0, pairs, totals, 0)
        return

    q = t // _WALKERS
    if q >= count:
        return
    lane = t % _WALKERS
    if lane == 0:
        # On overflow the four walkers share one full retry at the root.
        carry[q] = 0
    node = int(0)
    for level in range(2):
        if wp.abs(tree.width[node]) <= LANES:
            # If a branch is already small, only the first walker in
            # this subtree may stage it. Unused path bits must be zero.
            if (lane >> level) != 0:
                return
            break
        left = tree.nodes[node].child
        if ((lane >> level) & 1) == 0:
            node = left
        else:
            node = tree.nodes[left].skip

    end = tree.nodes[node].skip
    lo = queries.lo[q] + wp.vec3i(1)
    hi = queries.hi[q]
    while node != end:
        saved = node
        data = tree.nodes[node]
        test = box_test(lo, hi, data)
        width = wp.abs(tree.width[node])
        node = wp.where(test < 0 or width <= LANES, data.skip, data.child)
        if test < 0 or width > LANES:
            continue
        slot = wp.atomic_add(totals, 0, 1)
        if slot >= pairs.shape[0]:
            wp.atomic_min(totals, 0, pairs.shape[0])
            wp.atomic_max(totals, 1, 1)
            return
        pairs[slot] = wp.vec2i(q, saved)


@wp.kernel
def _evaluate(tree: Tree, geometry: Geometry, pairs: wp.array[wp.vec2i], totals: wp.array[int], stride: int):
    t = wp.tid()
    if totals[1] != 0 and geometry.queries.count[0] <= _SPLIT_LIMIT:
        return
    lane = t % LANES
    for task in range(t // LANES, totals[0], stride):
        item = pairs[task]
        code = tree.width[item[1]]
        if lane >= wp.abs(code):
            continue
        q = item[0]
        leaf = tree.nodes[first_leaf(tree, item[1], code) + lane]
        lo = geometry.queries.lo[q] + wp.vec3i(1)
        if box_test(lo, geometry.queries.hi[q], leaf) >= 0:
            contribute(geometry, q, -1 - leaf.child)


@wp.kernel
def _finish(tree: Tree, geometry: Geometry, carry: wp.array[int], totals: wp.array[int]):
    q = wp.tid()
    if totals[1] == 0 or q >= geometry.queries.count[0] or carry[q] < 0:
        return
    lo = geometry.queries.lo[q] + wp.vec3i(1)
    hi = geometry.queries.hi[q]
    node = carry[q]
    while node >= 0:
        data = tree.nodes[node]
        test = box_test(lo, hi, data)
        node = wp.where((test | data.child) < 0, data.skip, data.child)
        if test >= 0 and data.child < 0:
            contribute(geometry, q, -1 - data.child)


def find(work, tree, geometry):
    """Accumulate hits for the populated prefix of work.queries.

    Set geometry.queries to work.queries, seed its count within capacity
    and clear work.totals before each call. Staged tasks retain query IDs
    even when smaller than the width of a half warp. On overflow,
    single walks resume at their first unqueued subtree. Split walks
    discard the staged prefix and retry from the root without a queue.
    """
    device = work.totals.device
    size = len(work.carry)
    if tree.order.device != device or geometry.queries.count.device != device:
        raise ValueError("expected tree, queries and workspace on the same device")
    if geometry.queries.count.ptr != work.queries.count.ptr:
        raise ValueError("expected geometry.queries to use work.queries")
    walkers = max(size, min(size, _SPLIT_LIMIT) * _WALKERS)
    wp.launch(_queue, walkers, [tree, work.queries, work.pairs, work.carry, work.totals], device=device, block_dim=64)
    stride = min(len(work.pairs), 262144 // LANES)
    wp.launch(
        _evaluate, stride * LANES, [tree, geometry, work.pairs, work.totals, stride], device=device, block_dim=128
    )
    wp.launch(_finish, size, [tree, geometry, work.carry, work.totals], device=device, block_dim=64)
