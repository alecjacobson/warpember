"""Build a linear binary BVH over integer triangles entirely on the selected device."""

from dataclasses import dataclass

import warp as wp

from .model import check_size

wp.set_module_options({"enable_backward": False})


@wp.struct
class Node:
    """Store a box and its traversal links in 32 contiguous bytes."""

    lo: wp.vec3i
    child: int
    hi: wp.vec3i
    skip: int


@wp.struct
class Tree:
    """Traverse from node zero, following child on an internal hit and skip otherwise.

    Bounds are inclusive. A negative child encodes input triangle -(child + 1).
    Follow skip after processing a leaf. A skip of -1 ends traversal.
    max_size is the maximum single-triangle box side under each node.
    order lists input face IDs in stable Morton order.
    width is one for a leaf. At a branch it is the signed number of
    descendant leaves, positive when the branch index is their first
    rank and negative when it is their last rank.
    """

    nodes: wp.array[Node]
    max_size: wp.array[wp.uint32]
    order: wp.array[int]
    width: wp.array[int]


@dataclass(frozen=True)
class _Workspace:
    tree: Tree
    lower: wp.array
    upper: wp.array
    max_size: wp.array
    keys: wp.array
    indices: wp.array
    extent: wp.array


def allocate(n, device):
    """Reserve a reusable workspace for an exact positive count of n triangles."""
    if type(n) is not int:
        raise TypeError("triangle count must be an integer")
    if n < 1:
        raise ValueError("a tree requires at least one triangle")
    # Three input corners, two sort slots and less than 2 + 1/7 bound
    # entries per face. Doubling searches stop by 2**30 for this page.
    check_size(3 * n)
    nodes = 2 * n - 1
    lower, upper = [wp.empty(n + n // 7, dtype=wp.vec3i, device=device) for _ in range(2)]
    sizes = wp.empty(nodes + n // 7, dtype=wp.uint32, device=device)
    keys, indices = [wp.empty(2 * n, dtype=int, device=device) for _ in range(2)]
    tree = Tree()
    tree.nodes = wp.empty(nodes, dtype=Node, device=device)
    tree.max_size = sizes[:nodes]
    tree.order = indices[:n]
    tree.width = wp.empty(nodes, dtype=int, device=device)
    return _Workspace(tree, lower, upper, sizes, keys, indices, wp.empty(2, dtype=wp.vec3i, device=device))


@wp.kernel
def _reset(corners: wp.array2d[wp.vec3i], extent: wp.array[wp.vec3i]):
    extent[0] = corners[0, 0]
    extent[1] = corners[0, 0]


@wp.kernel
def _extent(corners: wp.array2d[wp.vec3i], extent: wp.array[wp.vec3i]):
    i = wp.tid()
    lo = corners[i, 0]
    hi = lo
    for j in range(i, corners.shape[0], 1024):
        for k in range(3):
            lo = wp.min(lo, corners[j, k])
            hi = wp.max(hi, corners[j, k])
    wp.atomic_min(extent, 0, lo)
    wp.atomic_max(extent, 1, hi)


@wp.func
def _spread(x: int) -> int:
    # Keep every intermediate below 2**31, including before the bit masks.
    y = (x | (x << 16)) & 0x030000FF
    y = (y | ((y & 0xFF) << 8)) & 0x0300F00F
    y = (y | (y << 4)) & 0x030C30C3
    return (y | (y << 2)) & 0x09249249


@wp.kernel
def _morton(
    corners: wp.array2d[wp.vec3i],
    extent: wp.array[wp.vec3i],
    bits: int,
    keys: wp.array[int],
    indices: wp.array[int],
):
    i = wp.tid()
    a = corners[i, 0]
    b = corners[i, 1]
    c = corners[i, 2]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    key = int(0)
    for k in range(3):
        twice = wp.int64(lo[k]) + wp.int64(hi[k])
        digit = int(0)
        if bits == 0:
            origin = wp.int64(extent[0][k])
            span = wp.int64(extent[1][k]) - origin
            # Centered numerators for arbitrary int32 endpoints fit in 42 bits.
            scale = (twice - origin * wp.int64(2)) * wp.int64(512)
            digit = wp.min(1023, int(scale // wp.max(span, wp.int64(1))))
        else:
            # Quantized coordinates map directly to the ten high bits of
            # the center. Masking keeps any out-of-grid hint conservative.
            digit = int(((twice * wp.int64(512)) >> wp.int64(bits)) & wp.int64(1023))
        key = key | (_spread(digit) << k)
    keys[i] = key
    indices[i] = i


@wp.func
def _distance(keys: wp.array[int], n: int, a: int, b: int) -> int:
    # Compare adjacent radix prefixes by XOR. The pivot is between the
    # candidates, so their highest differing bits are distinct. Stable
    # rank supplies the low bits when both Morton codes coincide.
    if b < 0 or b >= n:
        return 1073741824
    d = keys[a] ^ keys[b]
    if d == 0:
        return (a ^ b) - 1073741824
    return d


@wp.func
def _successor(keys: wp.array[int], n: int, last: int) -> int:
    # The right sibling beyond this subtree starts at last+1. It is a
    # branch exactly when its first two faces share a longer prefix.
    if last == n - 1:
        return -1
    if _distance(keys, n, last, last + 1) > _distance(keys, n, last + 1, last + 2):
        return last + 1
    return n + last


@wp.kernel
def _leaves(
    corners: wp.array2d[wp.vec3i], keys: wp.array[int], tree: Tree, lower: wp.array[wp.vec3i], upper: wp.array[wp.vec3i]
):
    rank = wp.tid()
    n = corners.shape[0]
    face = tree.order[rank]
    a = corners[face, 0]
    b = corners[face, 1]
    c = corners[face, 2]
    node = Node()
    node.lo = wp.min(a, wp.min(b, c))
    node.hi = wp.max(a, wp.max(b, c))
    node.child = -1 - face
    node.skip = _successor(keys, n, rank)
    tree.nodes[n - 1 + rank] = node
    lower[rank] = node.lo
    upper[rank] = node.hi
    span = wp.uint32(0)
    for k in range(3):
        span = wp.max(span, wp.uint32(wp.int64(node.hi[k]) - wp.int64(node.lo[k])))
    tree.max_size[n - 1 + rank] = span
    tree.width[n - 1 + rank] = 1


@wp.kernel
def _summaries(
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    start: int,
    count: int,
    offset: int,
):
    block = wp.tid()
    i = start + block * 8
    lo = lower[i]
    hi = upper[i]
    span = sizes[i + offset]
    for k in range(1, 8):
        lo = wp.min(lo, lower[i + k])
        hi = wp.max(hi, upper[i + k])
        span = wp.max(span, sizes[i + k + offset])
    lower[start + count + block] = lo
    upper[start + count + block] = hi
    sizes[start + count + block + offset] = span


@wp.kernel
def _branches(
    keys: wp.array[int],
    nodes: wp.array[Node],
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    width: wp.array[int],
    n: int,
):
    i = wp.tid()
    # Karras radix nodes are numbered by the endpoint away from the parent
    # split. Node 0 sees the left sentinel and spans the entire sorted run.
    left = _distance(keys, n, i, i - 1)
    right = _distance(keys, n, i, i + 1)
    step = int(1)
    if left < right:
        step = -1
    threshold = wp.max(left, right)
    length = int(2)
    while _distance(keys, n, i, i + step * length) < threshold:
        length *= 2
    other = i
    while length > 1:
        length >>= 1
        probe = other + step * length
        if _distance(keys, n, i, probe) < threshold:
            other = probe
    first = wp.min(i, other)
    last = wp.max(i, other)
    width[i] = step * (last - first + 1)
    low = first
    high = last
    while high - low > 1:
        mid = (low + high) >> 1
        if _distance(keys, n, first, mid) < _distance(keys, n, mid, last):
            low = mid
        else:
            high = mid
    child = low
    if child == first:
        child += n - 1
    node = Node()
    node.child = child
    node.skip = _successor(keys, n, last)

    # Reduce the exact sorted interval without reading unfinished parents.
    # Each pass peels the incomplete groups at either end and advances to
    # the next level of aligned eight-way summaries.
    start = int(0)
    count = n
    begin = first
    end = last + 1
    lo = lower[begin]
    hi = upper[begin]
    span = sizes[begin + n - 1]
    while begin < end:
        while begin < end and (begin & 7) != 0:
            lo = wp.min(lo, lower[start + begin])
            hi = wp.max(hi, upper[start + begin])
            span = wp.max(span, sizes[start + begin + n - 1])
            begin += 1
        while begin < end and (end & 7) != 0:
            end -= 1
            lo = wp.min(lo, lower[start + end])
            hi = wp.max(hi, upper[start + end])
            span = wp.max(span, sizes[start + end + n - 1])
        start += count
        count >>= 3
        begin >>= 3
        end >>= 3
    node.lo = lo
    node.hi = hi
    nodes[i] = node
    sizes[i] = span


def build(workspace, corners, bits=None):
    """Rebuild the threaded tree over a resident array of triangle corners.

    Args:
        workspace: Storage from allocate, retained until traversal completes.
        corners: Two-dimensional (n, 3) Warp array of int32 three-vectors.
        bits: Optional bit depth of an unsigned quantization grid, from 1 to
            26. This changes only Morton ordering. With no hint, recompute
            the normalization bounds on device for every invocation.

    Returns:
        The workspace tree, valid on the same stream after all launches.
    """
    tree = workspace.tree
    n = len(tree.order)
    device = tree.order.device
    if not isinstance(corners, wp.array) or corners.dtype != wp.vec3i:
        raise TypeError("expected a Warp array of wp.vec3i triangle corners")
    if corners.shape != (n, 3) or corners.device != device:
        raise ValueError(f"expected a ({n}, 3) array on {device}")
    if bits is not None and (type(bits) is not int or not 1 <= bits <= 26):
        raise ValueError("bits must be an integer between 1 and 26")
    if bits is None:
        wp.launch(_reset, 1, inputs=[corners, workspace.extent], device=device, block_dim=64)
        wp.launch(_extent, min(n, 1024), inputs=[corners, workspace.extent], device=device, block_dim=64)
    wp.launch(
        _morton,
        n,
        inputs=[corners, workspace.extent, bits or 0, workspace.keys, workspace.indices],
        device=device,
        block_dim=64,
    )
    if n > 1:
        wp.utils.radix_sort_pairs(workspace.keys, workspace.indices, n, end_bit=30)
    wp.launch(
        _leaves,
        n,
        inputs=[corners, workspace.keys, tree, workspace.lower, workspace.upper],
        device=device,
        block_dim=64,
    )
    start = 0
    count = n
    while count >= 8:
        wp.launch(
            _summaries,
            count // 8,
            inputs=[workspace.lower, workspace.upper, workspace.max_size, start, count, n - 1],
            device=device,
            block_dim=64,
        )
        start += count
        count //= 8
    if n > 1:
        wp.launch(
            _branches,
            n - 1,
            inputs=[workspace.keys, tree.nodes, workspace.lower, workspace.upper, workspace.max_size, tree.width, n],
            device=device,
            block_dim=64,
        )
    return tree


# Each deferred subtree fits one half warp. Its leaves occupy consecutive
# positions even when intermediate children are themselves branches.
LANES = 16


@wp.func
def first_leaf(tree: Tree, node: int, width: int) -> int:
    """Map a subtree to the first node of its contiguous leaf run."""
    start = node + wp.min(width + 1, 0)
    return wp.where(width == 1, start, tree.order.shape[0] - 1 + start)


@wp.func
def box_test(lo: wp.vec3i, hi: wp.vec3i, data: Node) -> int:
    """Return a negative value on separation within the signed geometry grid."""
    # Geometry differences, including the padded limits of axis rays, fit
    # in int32. Combining signs preserves exact contact at either endpoint.
    lower = hi - data.lo
    upper = data.hi - lo
    return lower[0] | lower[1] | lower[2] | upper[0] | upper[1] | upper[2]


@wp.func
def schedule(
    tree: Tree,
    query: int,
    lo: wp.vec3i,
    hi: wp.vec3i,
    prune: bool,
    size: int,
    pairs: wp.array[wp.vec2i],
    totals: wp.array[int],
    base: int,
) -> int:
    """Queue small intersecting subtrees and return the first unstaged node, or -1."""
    node = int(0)
    while node >= 0:
        saved = node
        data = tree.nodes[node]
        test = box_test(lo, hi, data)
        if prune:
            test = test | (int(tree.max_size[node]) - size)
        width = wp.abs(tree.width[node])
        node = wp.where(test < 0 or width <= LANES, data.skip, data.child)
        if test < 0 or width > LANES:
            continue
        slot = wp.atomic_add(totals, base, 1)
        if slot < pairs.shape[0]:
            pairs[slot] = wp.vec2i(query, saved)
        else:
            # Each active query can exceed capacity at most once. Clamp
            # the staged prefix and let the continuation handle the rest.
            wp.atomic_min(totals, base, pairs.shape[0])
            wp.atomic_max(totals, base + 1, 1)
            return saved
    return -1
