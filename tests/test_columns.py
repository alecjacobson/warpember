"""Check prepared axis bins and cached contributions against exhaustive ray hits."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, reverse, soup, tetrahedron
from ember_warp import columns, hits, query


@pytest.fixture(params=[str(d) for d in wp.get_cuda_devices() if os.getenv("EMBER_DEVICE", str(d)) == str(d)])
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _all_hits_kernel(g: hits.Geometry):
    q, face = wp.tid()
    if q < g.queries.count[0] and g.queries.node[q] >= 0:
        hits.contribute(g, q, face)


def _rays(scene, centroids_only=False):
    owners, info, low, high = [], [], [], []
    for owner, tri in enumerate(scene.corners.numpy().astype(np.int64)):
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        for k in np.nonzero(normal)[0]:
            transverse = np.delete(tri, k, axis=1)
            proposals = [(transverse.sum(axis=0), 3)]
            if not centroids_only:
                for den in (8, 1 << 26):
                    proposals.append((transverse[0] * (den - 2) + transverse[1] + transverse[2], den))
                # Also exercise a non-centroid with denominator three.
                if np.all(transverse % 4 == 0):
                    proposals.append((np.array([6, 3, 3]) @ transverse // 4, 3))
            for (x, y), den in proposals:
                for outward in (True, False):
                    owners.append(owner)
                    info.append((k, x, y, den))
                    floor = [x // den, y // den]
                    low.append(np.insert(floor, k, tri[:, k].min() - 1 if outward else -(1 << 26) - 1))
                    high.append(np.insert(floor, k, 1 << 26 if outward else tri[:, k].max()))
    count = len(owners) + 2
    device = scene.device
    g = hits.Geometry()
    g.attrs = scene.attrs
    g.queries = query.allocate(count, device).queries
    g.queries.count.assign(np.int32([count]))
    g.queries.node.assign(np.int32([*owners, -1, -1]))
    g.queries.lo[:-2].assign(np.int32(low))
    g.queries.hi[:-2].assign(np.int32(high))
    g.queries.info[:-2].assign(np.int64(info))
    # Reading a skipped query's owner would be out of bounds.
    g.owner = wp.array(np.int32([*owners, -1, -1]), dtype=int, device=device)
    g.winding = wp.zeros((count, 5), dtype=int, device=device)
    wp.launch(_all_hits_kernel, (count, scene.n), [g], device=device)
    expected = g.winding.numpy().copy()
    g.winding.zero_()
    return g, expected


def test_projection_tables(device):
    """Replay exact centroid and split queries on three axes at both signed grid extremes."""
    limit = (1 << 26) - 1
    outer = box((-limit, -limit, -limit), (0, 0, 0))
    needle = tetrahedron([(-limit, -limit, 0), (-limit + 1, 0, -limit), (0, -1, 0), (-2, 0, -4)])
    first = ew.import_triangles(*soup([outer, reverse(outer), needle]), device=device)
    prepared = columns.index(first)
    for shape in (soup([outer, box((-1024, -1024, -1024), (0, 0, 0))]), box((0, 0, 0), (limit, limit, limit))):
        second = ew.import_triangles(*shape, device=device)
        right = columns.index(second)
        scene = ew.bind([first, second])
        g, expected = _rays(scene)
        with wp.ScopedCapture(device=device, force_module_load=False) as cap:
            columns.find(prepared, right, g)
        for count in (0, len(expected), len(expected) // 2, len(expected)):
            g.winding.zero_()
            g.queries.count.assign(np.int32([count]))
            wp.capture_launch(cap.graph)
            actual = g.winding.numpy()
            np.testing.assert_array_equal(actual[:count], expected[:count])
            np.testing.assert_array_equal(actual[count:], 0)


def test_centroid_reuse(device):
    """Prove coincident-shell centroid rays reuse exact contributions after grid coarsening."""
    cube = box((0, 0, 0), (1 << 25,) * 3)
    first = ew.import_triangles(np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=int), device=device)
    second = ew.import_triangles(*soup([cube] * 24), device=device)
    left, right = columns.index(first), columns.index(second)
    np.testing.assert_equal(right.table.width, 128)
    g, expected = _rays(ew.bind([first, second]), centroids_only=True)
    np.testing.assert_equal(expected[:, 3].max(), 23)
    np.testing.assert_equal(expected[:, 4].max(), 1)
    # Removing every direct candidate makes generic traversal incapable
    # of producing any nonzero winding or suppressing an earlier owner.
    right.table.spans.zero_()
    columns.find(left, right, g)
    np.testing.assert_array_equal(g.winding.numpy(), expected)


def test_self_winding_on_split_faces(device):
    """Reuse the same per-side contribution at every interior witness of a self-cut-free face."""
    outer = box((-24, -24, -24), (24, 24, 24))
    inner = box((-8, -8, -8), (8, 8, 8))
    shell = ew.import_triangles(*soup([outer, inner]), device=device)
    empty = ew.import_triangles(np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=int), device=device)
    index = ew.MeshIndex(shell)
    np.testing.assert_equal(index.columns.table.uniform, 1)
    g, expected = _rays(ew.bind([shell, empty]))
    # No direct candidates remain. The nested component has nonzero
    # winding on both sides, including all off-centroid probes.
    index.columns.table.spans.zero_()
    columns.find(index.columns, columns.index(empty), g)
    np.testing.assert_array_equal(g.winding.numpy(), expected)
    crossing = box((0, 0, 0), (32, 32, 32))
    mixed = ew.MeshIndex(ew.import_triangles(*soup([outer, crossing]), device=device))
    np.testing.assert_equal(mixed.columns.table.uniform, 0)
