"""Compare stackless triangle rays to an unbounded scan of exact support equations."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, integration, reverse, sliver, soup, tetrahedron
from ember_warp import hits, query
from ember_warp.planes import Plane
from ember_warp.ray import nearest
from ember_warp.rings import Ring, Soup, data
from ember_warp.tree import Tree, allocate, build
from ember_warp.witness import point, point64
from tests.oracle import bounds, cross, decode, dot, evaluate, meet, require
from tests.random_scenes import bind_inputs


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _axes_kernel(tree: Tree, corners: wp.array2d[wp.vec3i], axes: wp.array[int]):
    i = wp.tid()
    axes[i] = nearest(tree, corners[i, 0], corners[i, 1], corners[i, 2])


def _normal(triangle):
    a, b, c = triangle
    return cross(tuple(x - y for x, y in zip(b, a, strict=True)), tuple(x - y for x, y in zip(c, a, strict=True)))


def _reference(triangles, operands, owner, k, x, y, den):
    """Start above the scene, comparing rational heights and their affine derivatives."""
    i, j = [h for h in range(3) if h != k]
    p = _normal(triangles[owner])
    center = den * dot(p, triangles[owner][0]) - p[i] * x - p[j] * y
    above = [0, 0]
    below = [0, 0]
    for index, triangle in enumerate(triangles):
        q = _normal(triangle)
        if not q[k]:
            continue
        positive = q[k] * (1 if k != 1 else -1) > 0
        for a, b in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            u, v = b[i] - a[i], b[j] - a[j]
            sign = (u * (y - den * a[j]) - v * (x - den * a[i]), -v, u)
            if (sign > (0, 0, 0)) != positive:
                break
        else:
            height = den * dot(q, triangle[0]) - q[i] * x - q[j] * y
            delta = (height * p[k] - center * q[k], p[i] * q[k] - q[i] * p[k], p[j] * q[k] - q[j] * p[k])
            if p[k] * q[k] < 0:
                delta = tuple(-value for value in delta)
            if delta == (0, 0, 0) and index < owner:
                return [-2147483647, 0, 0, 0]
            if delta > (0, 0, 0):
                above[operands[index]] += 1 if q[k] > 0 else -1
            if delta >= (0, 0, 0):
                below[operands[index]] += 1 if q[k] > 0 else -1
    return above + below if p[k] > 0 else below + above


def _check(device, meshes, queries=None):
    triangles = [triangle for v, f in meshes for triangle in v[f].tolist()]
    labels = [index for index, (_, f) in enumerate(meshes) for _ in f]
    count = len(labels)
    attrs = data(count, device)
    attrs.corners.assign(np.asarray(triangles, dtype=np.int32))
    attrs.operand.assign(np.asarray(labels, dtype=np.int32))
    tree = build(allocate(count, device), attrs.corners)
    if queries is None:
        queries = []
        points_by_axis = np.array(triangles, dtype=np.int64).reshape(-1, 3)
        lo, hi = points_by_axis.min(axis=0), points_by_axis.max(axis=0)
        for owner, triangle in enumerate(triangles):
            p = _normal(triangle)
            center = np.array(triangle).sum(axis=0)
            lengths = np.minimum(center - 3 * lo, 3 * hi - center)
            k = min((h for h in range(3) if p[h]), key=lambda h: lengths[h])
            coords = [sum(v[h] for v in triangle) for h in range(3) if h != k]
            queries.append((owner, k, *coords, 3))
        axes = wp.empty(count, dtype=int, device=device)
        wp.launch(_axes_kernel, count, inputs=[tree, attrs.corners, axes], device=device)
        np.testing.assert_array_equal(axes.numpy(), [q[1] for q in queries])

    expected = [_reference(triangles, labels, *q) for q in queries]
    size = len(queries)
    work = query.allocate(size, device)
    geom = hits.Geometry()
    geom.attrs = attrs
    geom.queries = work.queries
    owners = np.array([q[0] for q in queries], dtype=np.int32)
    geom.owner = wp.array(owners, dtype=int, device=device)
    geom.winding = wp.zeros((size, 5), dtype=int, device=device)
    work.queries.info.assign(np.array([q[1:] for q in queries], dtype=np.int64))
    work.queries.count.assign(np.int32([size]))
    work.queries.node.assign(np.arange(size, dtype=np.int32))
    for positive in (True, False):
        # Exercise both traversal directions, including the one opposite
        # to the owner's normal on inward-facing shells.
        low, high = [], []
        for owner, k, x, y, den in queries:
            axis = [v[k] for v in triangles[owner]]
            a, b = [x // den, y // den], [x // den, y // den]
            a.insert(k, min(axis) - 1 if positive else -(1 << 26) - 1)
            b.insert(k, 1 << 26 if positive else max(axis))
            low.append(a)
            high.append(b)
        work.queries.lo.assign(np.int32(low))
        work.queries.hi.assign(np.int32(high))
        geom.winding.zero_()
        work.totals.zero_()
        query.find(work, tree, geom)
        actual = []
        for (owner, k, *_), (a, b, c, d, hidden) in zip(queries, geom.winding.numpy().tolist(), strict=True):
            if hidden:
                actual.append([-2147483647, 0, 0, 0])
                continue
            c += a + int(labels[owner] == 0)
            d += b + int(labels[owner] == 1)
            facing = _normal(triangles[owner])[k] > 0
            actual.append([a, b, c, d] if facing == positive else [-c, -d, -a, -b])
        np.testing.assert_array_equal(actual, expected)
    return expected


def test_ray_centroids(device):
    """Classify signed, nested and coincident shells through shared projected vertices and edges."""
    outer = box((-7, -7, -7), (7, 7, 7))
    inner = box((-3, -3, -3), (3, 3, 3), True)
    oblique = tetrahedron([(-6, -5, -4), (4, -5, -1), (-1, 2, -2), (-3, -1, 6)])
    answers = _check(device, [soup([outer, reverse(inner), oblique]), soup([inner, reverse(outer)])])
    np.testing.assert_equal(sum(row[0] == -2147483647 for row in answers), 24)


def test_ray_close_planes(device):
    """Resolve height differences below a binary64 ulp and unequal slopes on both transverse axes."""
    n = (1 << 26) - 1
    z = n - 31
    owner = tetrahedron([(0, 0, z), (n, 0, z), (0, n, z), (0, 0, z - 11)])
    other = []
    for dx, dy, dz in [(0, 0, 1), (0, 0, -1), (1, 0, 0), (0, -1, 0), (1, -1, 0), (0, 0, 0)]:
        other.append(tetrahedron([(0, 0, z + dz), (n, 0, z + dx), (0, n, z + dy), (0, 0, z + 22)]))
    face = next(h for h, f in enumerate(owner[1]) if np.all(owner[0][f, 2] == z))
    queries = [(face, 2, x, y, d) for d in range(1, 9) for x, y in [(1, 1), (n * d - 2, 1), (1, n * d - 2)]]
    _check(device, [owner, soup(other)], queries)

    d = 1 << 26
    _check(device, [owner, soup(other)], [(face, 2, 1, 1, d), (face, 2, n * d - 2, 1, d)])


@wp.kernel(enable_backward=False)
def _witnesses_kernel(cells: Soup, fast: wp.array[wp.vec4i], precise: wp.array[wp.vec4l]):
    t = wp.tid()
    r = cells.rings[t]
    fast[t] = point(cells.planes, r.s, cells.edges, r.start, r.n)
    precise[t] = point64(cells.planes, r.s, cells.edges, r.start, r.n)


def _inside(patch, query):
    k, x, y, den = map(int, query)
    if not den:
        return False
    first = [0, 0, 0, -x]
    second = [0, 0, 0, -y]
    i, j = [axis for axis in range(3) if axis != k]
    first[i] = den
    second[j] = den
    value = meet(patch.support, first, second)
    require(all(evaluate(edge, value) < 0 for edge in bounds(patch.vertices, patch.support)), "Witness escaped patch")
    return True


def test_witnesses(device):
    """Validate every proposed witness and explicitly decline unrepresentable sliver interiors."""
    for index, meshes in enumerate([integration(), sliver(17), sliver(1 << 24), sliver(1 << 25)]):
        scene = bind_inputs(meshes, None, device)
        arrangement = ew.arrange(scene, ew.Config(max_depth=0))
        fast = wp.empty(arrangement.n, dtype=wp.vec4i, device=device)
        precise = wp.empty(arrangement.n, dtype=wp.vec4l, device=device)
        wp.launch(_witnesses_kernel, arrangement.n, inputs=[arrangement.pool, fast, precise], device=device)
        patches = decode(arrangement.numpy())
        first, second = (
            sum(_inside(patch, query) for patch, query in zip(patches, queries.numpy(), strict=True))
            for queries in (fast, precise)
        )
        if index == 0:
            np.testing.assert_equal([first, second], [arrangement.n, arrangement.n])
        elif index in (1, 2):
            require(first < second == arrangement.n, "Expected precise witnesses to resolve all moderate slivers")
        else:
            require(second < arrangement.n, "Expected at least one cell with no representable interior")


def test_witness_offset_cancellation(device):
    """Recover narrow triangles whose projected cut offset vanishes in binary64."""
    radius, level, magnitude = 1 << 20, 1 << 25, (1 << 53) - 1
    packed, rings, refs = [], [], []
    for axis in range(3):
        # x > -radius, y > radius and 2^18 (x + y) < 1 on z=level.
        # The final edge's constant loses the unit term upon conversion.
        height = -level if axis == 0 else level
        planes = [
            (0, 0, -magnitude, magnitude * height),
            (1, 0, 0, radius),
            (0, -1, 0, radius),
            (1 << 18, 1 << 18, magnitude, -magnitude * height - 1),
        ]
        support = len(packed) + 1
        rings.append((support, len(refs), 3, axis))
        refs.extend([-(support + 1), support + 2, support + 3])
        for a, b, c, d in planes:
            normal = [a, b]
            normal.insert(axis, c)
            bits = abs(d)
            packed.append((*normal, bits & 0xFFFFFFFF, (bits >> 32) & 0xFFFFFFFF, (bits >> 64) | (int(d < 0) << 31)))
    cells = Soup()
    cells.planes = wp.array(np.array(packed, dtype=Plane.numpy_dtype()), dtype=Plane, device=device)
    cells.rings = wp.array(np.array(rings, dtype=Ring.numpy_dtype()), dtype=Ring, device=device)
    cells.edges = wp.array(refs, dtype=int, device=device)
    fast = wp.empty(3, dtype=wp.vec4i, device=device)
    precise = wp.empty(3, dtype=wp.vec4l, device=device)
    wp.launch(_witnesses_kernel, 3, inputs=[cells, fast, precise], device=device)
    np.testing.assert_array_equal(fast.numpy()[:, 3], 0)
    for axis, (k, x, y, den) in enumerate(precise.numpy().tolist()):
        np.testing.assert_equal(k, axis)
        require(x > -radius * den and y > radius * den and (x + y) * (1 << 18) < den, "Expected a strict witness")
