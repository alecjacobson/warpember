"""Collect exact directed cuts from two independently indexed triangle soups.

Every original triangle belongs to one Morton run of up to eight faces.
Each run belongs to exactly one group of up to eight runs. During a solve,
the device tests all group boxes, then only overlapping run and face
boxes. Touching boxes stay in the search. For larger Cartesian products
a two-way stackless BVH traversal avoids quadratic scratch storage.
"""

from dataclasses import dataclass

import warp as wp

from . import candidates, tree
from .candidates import Cuts, _pair
from .model import Mesh, check_size
from .tree import Node, Tree, box_test

wp.set_module_options({"enable_backward": False})

_WIDTH = 8
_FANOUT = 8
_MAX_PAIRS = 1 << 24
_THREADS = 262144


@dataclass(frozen=True)
class Index:
    """Keep the mesh, local tree, self contacts and box summaries together."""

    mesh: Mesh
    tree: Tree
    self_cuts: Cuts
    boxes: wp.array
    groups: wp.array

    @property
    def device(self):
        """Return the device holding the immutable index."""
        return self.mesh.device

    @property
    def n(self):
        """Return the number of retained input triangles."""
        return self.mesh.n


@dataclass(frozen=True)
class _Workspace:
    left: Index
    right: Index
    cuts: Cuts
    pairs: wp.array
    coarse: wp.array


@wp.kernel
def _group(index: Tree, boxes: wp.array[Node], width: int):
    rank = wp.tid()
    n = index.order.shape[0]
    first = rank * width
    root = n - 1 + first
    lo = index.nodes[root].lo
    hi = index.nodes[root].hi
    for i in range(first + 1, wp.min(n, first + width)):
        leaf = index.nodes[n - 1 + i]
        lo = wp.min(lo, leaf.lo)
        hi = wp.max(hi, leaf.hi)
    box = Node()
    box.lo = lo
    box.hi = hi
    boxes[rank] = box


def index(mesh):
    """Build a reusable index for a nonempty immutable import_triangles result.

    Use a common grid frame for any operands that may be paired.
    Preprocessing reads the self-contact count and capacity status to size
    the retained list. All face and plane IDs remain local to this mesh.
    """
    if not isinstance(mesh, Mesh) or not getattr(mesh, "_triangles", False) or not mesh.n:
        raise ValueError("expected a nonempty imported triangle mesh")
    n, device = mesh.n, mesh.device
    storage = tree.allocate(n, device)
    bvh = tree.build(storage, mesh.corners)
    boxes = wp.empty((n + _WIDTH - 1) // _WIDTH, dtype=Node, device=device)
    wp.launch(_group, len(boxes), [bvh, boxes, _WIDTH], device=device)
    groups = wp.empty((len(boxes) + _FANOUT - 1) // _FANOUT, dtype=Node, device=device)
    wp.launch(_group, len(groups), [bvh, groups, _WIDTH * _FANOUT], device=device)
    capacity = max(1024, n)
    while True:
        work = candidates.allocate(n, capacity, device)
        self_cuts = candidates.find(work, bvh, mesh.corners)
        count, status = map(int, self_cuts.totals[:2].numpy())
        if not status:
            break
        capacity *= 2
        del self_cuts, work
    records = wp.empty(count, dtype=wp.vec2i, device=device)
    if count:
        wp.copy(records, self_cuts.records, count=count)
    self_cuts.records = records
    return Index(mesh, bvh, self_cuts, boxes, groups)


def allocate(left, right, limit):
    """Reserve scratch and a hard output limit for an ordered pair of indices."""
    if not isinstance(left, Index) or not isinstance(right, Index):
        raise TypeError("expected two triangle indices")
    if left.device != right.device or left.mesh.frame != right.mesh.frame:
        raise ValueError("indices must share a device and grid frame")
    if type(limit) is not int:
        raise TypeError("cut capacity must be an integer")
    if limit < 1:
        raise ValueError("cut capacity must be positive")
    n = left.n + right.n
    count = len(left.self_cuts.records) + len(right.self_cuts.records)
    # Include one excess atomic reservation per concurrent thread when
    # the directed-cut output fills, matching candidates.attach.
    check_size(4 * n, count, limit + max(n, _THREADS))
    size = len(left.boxes) * len(right.boxes)
    if size > _MAX_PAIRS:
        size = 0
    cuts = Cuts()
    cuts.records = wp.empty(limit, dtype=wp.vec2i, device=left.device)
    cuts.totals = wp.zeros(16, dtype=int, device=left.device)
    coarse_size = len(left.groups) * len(right.groups) if size else 0
    return _Workspace(
        left,
        right,
        cuts,
        wp.empty(size, dtype=int, device=left.device),
        wp.empty(coarse_size, dtype=wp.vec2i, device=left.device),
    )


@wp.kernel
def _queue(
    a: wp.array[Node],
    b: wp.array[Node],
    pairs: wp.array[wp.vec2i],
    cuts: Cuts,
    first: wp.array[wp.vec2i],
    second: wp.array[wp.vec2i],
    offset: int,
):
    t = wp.tid()
    count = first.shape[0] + second.shape[0]
    limit = cuts.records.shape[0]
    if t == 0:
        cuts.totals[0] = wp.min(count, limit)
        cuts.totals[1] = int(count > limit)
    # Install a disjoint prefix before _evaluate appends cross contacts.
    if t < wp.min(count, limit):
        if t < first.shape[0]:
            cuts.records[t] = first[t]
        else:
            cuts.records[t] = second[t - first.shape[0]] + wp.vec2i(offset, 4 * offset)
    if count <= limit and t < pairs.shape[0]:
        i = t // b.shape[0]
        j = t % b.shape[0]
        left = a[i]
        if box_test(left.lo, left.hi, b[j]) >= 0:
            slot = wp.atomic_add(cuts.totals, 13, 1)
            pairs[slot] = wp.vec2i(i, j)


@wp.kernel
def _expand(
    a: wp.array[Node],
    b: wp.array[Node],
    cuts: Cuts,
    coarse: wp.array[wp.vec2i],
    pairs: wp.array[int],
    stride: int,
    bits: int,
):
    t = wp.tid()
    lane = t % (_FANOUT * _FANOUT)
    for task in range(t // (_FANOUT * _FANOUT), cuts.totals[13], stride):
        pair = coarse[task]
        i = pair[0] * _FANOUT + lane // _FANOUT
        j = pair[1] * _FANOUT + lane % _FANOUT
        if i >= a.shape[0] or j >= b.shape[0]:
            continue
        left = a[i]
        if box_test(left.lo, left.hi, b[j]) >= 0:
            slot = wp.atomic_add(cuts.totals, 12, 1)
            pairs[slot] = (i << bits) | j


@wp.kernel
def _evaluate(
    a: Tree, b: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i], pairs: wp.array[int], stride: int, bits: int
):
    t = wp.tid()
    offset = a.order.shape[0]
    lane = t % (_WIDTH * _WIDTH)
    for task in range(t // (_WIDTH * _WIDTH), cuts.totals[12], stride):
        pair = pairs[task]
        i = (pair >> bits) * _WIDTH + lane // _WIDTH
        j = (pair & ((1 << bits) - 1)) * _WIDTH + lane % _WIDTH
        if i >= offset or j >= b.order.shape[0]:
            continue
        lhs = a.nodes[offset - 1 + i]
        rhs = b.nodes[b.order.shape[0] - 1 + j]
        if box_test(lhs.lo, lhs.hi, rhs) >= 0:
            _pair(cuts, corners, -1 - lhs.child, offset - 1 - rhs.child)


@wp.func
def _visit(a: Tree, b: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i], rank: int, shift_a: int, shift_b: int):
    leaf_id = a.order.shape[0] - 1 + rank
    leaf = a.nodes[leaf_id]
    # Visit from the smaller leaf, with equal sizes assigned to the left
    # operand only. Subtrees whose largest leaf is smaller cannot win.
    size = int(a.max_size[leaf_id]) + int(shift_a != 0)
    node = int(0)
    while node >= 0:
        other = b.nodes[node]
        delta = int(b.max_size[node]) - size
        test = box_test(leaf.lo, leaf.hi, other) | delta
        node = wp.where((test | other.child) < 0, other.skip, other.child)
        if test >= 0 and other.child < 0:
            _pair(cuts, corners, shift_a - 1 - leaf.child, shift_b - 1 - other.child)


@wp.kernel
def _traverse(a: Tree, b: Tree, cuts: Cuts, corners: wp.array2d[wp.vec3i]):
    rank = wp.tid()
    n = a.order.shape[0]
    if rank < n:
        _visit(a, b, cuts, corners, rank, 0, n)
    else:
        _visit(b, a, cuts, corners, rank - n, n, 0)


def find(work, left, right, corners):
    """Replay self contacts and enumerate all cross contacts into work.cuts.

    Clear work.cuts.totals first. Corners must be the ordered concatenation
    of the two indexed triangle arrays on the index device. Inspect totals[1]
    before consuming any records. A nonzero value requests more capacity.
    """
    if left is not work.left or right is not work.right:
        raise ValueError("expected the ordered indices used to allocate this workspace")
    if not isinstance(corners, wp.array) or corners.dtype != wp.vec3i:
        raise TypeError("expected a Warp array of wp.vec3i triangle corners")
    n = left.n + right.n
    device = left.device
    if corners.shape != (n, 3) or corners.device != device:
        raise ValueError("corners must match the indexed triangle counts and device")
    first = left.self_cuts.records
    second = right.self_cuts.records
    count = len(first) + len(second)
    size = len(work.coarse)
    if count or size:
        args = [left.groups, right.groups, work.coarse, work.cuts, first, second, left.n]
        wp.launch(_queue, max(size, min(count, len(work.cuts.records))), args, device=device, block_dim=128)
    if count > len(work.cuts.records):
        return work.cuts
    args = [left.tree, right.tree, work.cuts, corners]
    if size:
        # Each run pair can appear at most once. Packing the right index
        # uses a power-of-two row stride, so the encoded value is below
        # twice the number of slots (at most 2^25).
        bits = (len(right.boxes) - 1).bit_length()
        stride = min(size, _THREADS // (_FANOUT * _FANOUT))
        wp.launch(
            _expand,
            stride * _FANOUT * _FANOUT,
            [left.boxes, right.boxes, work.cuts, work.coarse, work.pairs, stride, bits],
            device=device,
            block_dim=128,
        )
        stride = min(len(work.pairs), _THREADS // (_WIDTH * _WIDTH))
        wp.launch(_evaluate, stride * _WIDTH * _WIDTH, [*args, work.pairs, stride, bits], device=device, block_dim=128)
    else:
        wp.launch(_traverse, n, args, device=device, block_dim=64)
    return work.cuts
