"""Build a linear binary BVH over integer triangles entirely on the selected device."""

from dataclasses import dataclass

import warp as wp

from .model import check_size

wp.set_module_options({"enable_backward": False})

# The high 18 Morton bits address the histogram. Sort the 12 remaining
# bits together with the original 17-bit input rank to break ties exactly.
_BUCKETS = 1 << 18
_INDEX_LIMIT = 1 << 17
_DENSE = 1024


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
    counts: wp.array
    offsets: wp.array
    temp: wp.array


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
    # A final exclusive-scan entry supplies the end of the last bucket.
    # Use the regular stable radix sort outside the packed CUDA range.
    bins = _BUCKETS + 1 if tree.order.device.is_cuda and 1024 <= n <= _INDEX_LIMIT else 1
    counts = wp.empty(bins, dtype=int, device=device)
    offsets = wp.empty_like(counts)
    temp_bytes = wp.utils.array_scan_temp_storage_size(bins, wp.int32, device) if bins > 1 else 0
    temp = wp.empty(temp_bytes, dtype=wp.uint8, device=device)
    return _Workspace(
        tree, lower, upper, sizes, keys, indices, wp.empty(2, dtype=wp.vec3i, device=device), counts, offsets, temp
    )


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


@wp.kernel
def _extent_parallel(corners: wp.array2d[wp.vec3i], extent: wp.array[wp.vec3i]):
    # One global update per warp. Repeat the last face in a partial
    # block so every lane participates in all six reductions.
    block, lane = wp.tid()
    begin = block * 128 + lane
    i = wp.min(begin, corners.shape[0] - 1)
    a = corners[i, 0]
    b = corners[i, 1]
    c = corners[i, 2]
    lo = wp.min(a, wp.min(b, c))
    hi = wp.max(a, wp.max(b, c))
    for r in range(1, 4):
        j = wp.min(begin + 32 * r, corners.shape[0] - 1)
        for v in range(3):
            lo = wp.min(lo, corners[j, v])
            hi = wp.max(hi, corners[j, v])
    for k in range(3):
        lo[k] = wp.tile_min(wp.tile(lo[k]))[0]
        hi[k] = wp.tile_max(wp.tile(hi[k]))[0]
    if lane == 0:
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
    counts: wp.array[int],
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
    if counts.shape[0] > 1:
        keys[corners.shape[0] + i] = key
        indices[i] = wp.atomic_add(counts, key >> 12, 1)
    else:
        keys[i] = key
        indices[i] = i


@wp.kernel
def _scatter(keys: wp.array[int], indices: wp.array[int], offsets: wp.array[int], n: int):
    # Atomic insertion order is arbitrary. Only the bucket span matters.
    # The second halves hold unsorted keys and packed bucket entries.
    i = wp.tid()
    key = keys[n + i]
    bucket = key >> 12
    packed = ((key & 4095) << 17) | i
    indices[n + offsets[bucket] + indices[i]] = packed


@wp.kernel
def _chunks(keys: wp.array[int], indices: wp.array[int], offsets: wp.array[int], n: int):
    # Sort disjoint, complete 256-element windows only inside dense
    # buckets. Every lane reads the same first entry and takes the same
    # branch. The input rank makes every packed key unique.
    block, _ = wp.tid()
    start = block * 256
    face = indices[n + start] & (_INDEX_LIMIT - 1)
    bucket = keys[n + face] >> 12
    begin = offsets[bucket]
    end = offsets[bucket + 1]
    if end - begin > _DENSE and start + 256 <= end:
        items = wp.tile_load(indices, shape=256, offset=n + start)
        dummy = wp.tile_zeros(shape=256, dtype=int)
        wp.tile_sort(items, dummy)
        wp.tile_store(indices, items, offset=n + start)


@wp.kernel
def _rank(keys: wp.array[int], indices: wp.array[int], offsets: wp.array[int], n: int):
    # Four lanes count strictly smaller packed keys in the bucket. The
    # last tile may have excess lanes, which participate without writing.
    block, lane = wp.tid()
    at = block * 8 + lane // 4
    i = wp.min(at, n - 1)
    item = indices[n + i]
    face = item & (_INDEX_LIMIT - 1)
    key = keys[n + face]
    bucket = key >> 12
    start = offsets[bucket]
    stop = offsets[bucket + 1]
    local = int(0)
    end = stop
    if stop - start > _DENSE:
        # Search each sorted window independently. Count the two partial
        # windows by inspection, just as for small buckets. A window has
        # 257 possible counts, so test the final entry after eight steps.
        end = (start + 255) & -256
        last = stop & -256
        for j in range(last + lane % 4, stop, 4):
            local += int(indices[n + j] < item)
        for j in range(end + 256 * (lane % 4), last, 1024):
            cursor = j
            for k in range(8):
                step = 128 >> k
                if indices[n + cursor + step - 1] < item:
                    cursor += step
            local += cursor - j + int(indices[n + cursor] < item)
    for j in range(start + lane % 4, end, 4):
        local += int(indices[n + j] < item)
    parts = wp.tile(local)
    rank = start
    for j in range(4):
        rank += parts[(lane // 4) * 4 + j]
    if lane % 4 == 0 and at < n:
        keys[rank] = key
        indices[rank] = face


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


@wp.func
def group_bounds(lo: wp.vec3i, hi: wp.vec3i, lane: int):
    """Reduce inclusive boxes in groups of eight within a 32-thread tile."""
    for k in range(3):
        for h in range(3):
            lo[k] = wp.min(lo[k], wp.tile(lo[k])[lane ^ (1 << h)])
            hi[k] = wp.max(hi[k], wp.tile(hi[k])[lane ^ (1 << h)])
    return lo, hi


@wp.func
def _summarize(
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    start: int,
    count: int,
    offset: int,
    block: int,
):
    i = start + wp.min(block, count // 8 - 1) * 8
    lo = lower[i]
    hi = upper[i]
    span = sizes[i + offset]
    for k in range(1, 8):
        lo = wp.min(lo, lower[i + k])
        hi = wp.max(hi, upper[i + k])
        span = wp.max(span, sizes[i + k + offset])
    if block < count // 8:
        lower[start + count + block] = lo
        upper[start + count + block] = hi
        sizes[start + count + block + offset] = span
    return lo, hi, span


@wp.kernel
def _summaries(
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    start: int,
    count: int,
    offset: int,
):
    _summarize(lower, upper, sizes, start, count, offset, wp.tid())


@wp.kernel
def _double_kernel(
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    start: int,
    count: int,
    offset: int,
):
    # Build two successive eight-way summaries in one launch. Padded
    # lanes in the last warp read the last complete run and never write.
    block, lane = wp.tid()
    rank = block * 32 + lane
    lo, hi, span = _summarize(lower, upper, sizes, start, count, offset, rank)
    if count >= 64:
        lo, hi = group_bounds(lo, hi, lane)
        for h in range(3):
            span = wp.max(span, wp.tile(span)[lane ^ (1 << h)])
        if lane % 8 == 0 and rank + 7 < count // 8:
            j = start + count + count // 8 + rank // 8
            lower[j] = lo
            upper[j] = hi
            sizes[j + offset] = span


@wp.kernel
def _branches(
    keys: wp.array[int],
    nodes: wp.array[Node],
    lower: wp.array[wp.vec3i],
    upper: wp.array[wp.vec3i],
    sizes: wp.array[wp.uint32],
    width: wp.array[int],
    offsets: wp.array[int],
    n: int,
):
    # Exactly one radix split lies between each pair of adjacent leaves.
    # Find both enclosing endpoints from the split so the left and right
    # searches can issue independent loads.
    low = wp.tid()
    high = low + 1
    threshold = _distance(keys, n, low, high)
    first = int(0)
    last = int(0)
    if offsets.shape[0] > 1 and threshold >= 4096:
        # All descendant Morton prefixes share the bits above the split.
        # Round the bucket down and up to the two aligned boundaries.
        mask = threshold >> 12
        mask = mask | (mask >> 1)
        mask = mask | (mask >> 2)
        mask = mask | (mask >> 4)
        mask = mask | (mask >> 8)
        mask = mask | (mask >> 16)
        bucket = keys[low] >> 12
        first = offsets[bucket & ~mask]
        last = offsets[(bucket | mask) + 1] - 1
    else:
        length = int(1)
        while wp.min(_distance(keys, n, low, low - length), _distance(keys, n, high, high + length)) < threshold:
            length *= 2
        first = low
        last = high
        while length > 1:
            length >>= 1
            first = wp.where(_distance(keys, n, low, first - length) < threshold, first - length, first)
            last = wp.where(_distance(keys, n, high, last + length) < threshold, last + length, last)

    # Retain Karras numbering. The neighboring boundary with the longer
    # prefix is the parent split. Equal sentinels select zero at the root.
    left = _distance(keys, n, first, first - 1)
    right = _distance(keys, n, last, last + 1)
    i = wp.where(left > right, last, first)
    width[i] = wp.where(left > right, first - last - 1, last - first + 1)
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
        if device.is_cuda:
            wp.launch_tiled(
                _extent_parallel, dim=(n + 127) // 128, inputs=[corners, workspace.extent], device=device, block_dim=32
            )
        else:
            wp.launch(_extent, min(n, 1024), inputs=[corners, workspace.extent], device=device, block_dim=64)
    if len(workspace.counts) > 1:
        workspace.counts.zero_()
    wp.launch(
        _morton,
        n,
        inputs=[corners, workspace.extent, bits or 0, workspace.keys, workspace.indices, workspace.counts],
        device=device,
        block_dim=64,
    )
    if len(workspace.counts) > 1:
        wp.utils.array_scan(workspace.counts, workspace.offsets, inclusive=False, temp_storage=workspace.temp)
        args = [workspace.keys, workspace.indices, workspace.offsets, n]
        wp.launch(_scatter, n, inputs=args, device=device, block_dim=64)
        wp.launch_tiled(_chunks, dim=n // 256, inputs=args, device=device, block_dim=64)
        wp.launch_tiled(_rank, dim=(n + 7) // 8, inputs=args, device=device, block_dim=32)
    elif n > 1:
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
        args = [workspace.lower, workspace.upper, workspace.max_size, start, count, n - 1]
        if device.is_cuda:
            wp.launch_tiled(_double_kernel, dim=(count // 8 + 31) // 32, inputs=args, device=device, block_dim=32)
            start += count + count // 8
            count //= 64
        else:
            wp.launch(_summaries, count // 8, inputs=args, device=device, block_dim=64)
            start += count
            count //= 8
    if n > 1:
        wp.launch(
            _branches,
            n - 1,
            inputs=[
                workspace.keys,
                tree.nodes,
                workspace.lower,
                workspace.upper,
                workspace.max_size,
                tree.width,
                workspace.offsets,
                n,
            ],
            device=device,
            block_dim=128,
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
