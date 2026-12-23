"""Traverse the integer BVH for a resident batch of axis-ray queries."""

from dataclasses import dataclass

import warp as wp

from .hits import Geometry, Queries, contribute
from .model import check_size
from .tree import LANES, Tree, box_test, first_leaf, schedule

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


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
    q = wp.tid()
    if q >= queries.count[0]:
        return
    # The ray uses hi - low - 1 on all three axes. Raising low once
    # preserves this half-open test inside the shared box predicate.
    lo = queries.lo[q] + wp.vec3i(1)
    carry[q] = schedule(tree, q, lo, queries.hi[q], False, 0, pairs, totals, 0)


@wp.kernel
def _evaluate(tree: Tree, geometry: Geometry, pairs: wp.array[wp.vec2i], totals: wp.array[int], stride: int):
    t = wp.tid()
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
    even when smaller than the width of a half warp. A full queue resumes
    each unfinished traversal at its first unqueued subtree.
    """
    device = work.totals.device
    size = len(work.carry)
    if tree.order.device != device or geometry.queries.count.device != device:
        raise ValueError("expected tree, queries and workspace on the same device")
    if geometry.queries.count.ptr != work.queries.count.ptr:
        raise ValueError("expected geometry.queries to use work.queries")
    wp.launch(_queue, size, [tree, work.queries, work.pairs, work.carry, work.totals], device=device, block_dim=64)
    stride = min(len(work.pairs), 262144 // LANES)
    wp.launch(
        _evaluate, stride * LANES, [tree, geometry, work.pairs, work.totals, stride], device=device, block_dim=128
    )
    wp.launch(_finish, size, [tree, geometry, work.carry, work.totals], device=device, block_dim=64)
