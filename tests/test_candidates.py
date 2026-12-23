"""Compare the staged BVH search with every unordered triangle pair."""

import os
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from ember_warp import candidates, tree
from ember_warp.contact import contact
from ember_warp.model import GeometryError, Status


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _all_pairs(corners: wp.array2d[wp.vec3i], result: wp.array2d[int]):
    i, j = wp.tid()
    if i < j:
        result[i, j] = contact(corners[i, 0], corners[i, 1], corners[i, 2], corners[j, 0], corners[j, 1], corners[j, 2])


def _exhaustive(corners):
    n = len(corners)
    result = wp.zeros((n, n), dtype=int, device=corners.device)
    wp.launch(_all_pairs, (n, n), inputs=[corners, result], device=corners.device)
    kinds = result.numpy()
    cuts = []
    for i, j in zip(*np.nonzero(kinds), strict=True):
        kind = kinds[i, j]
        if kind & 1:
            cuts.append((i, 4 * j + 1))
        if kind & 2:
            cuts.append((j, 4 * i + 1))
        if kind == 4:
            cuts.extend((i, 4 * j + k) for k in (2, 3, 4))
            cuts.extend((j, 4 * i + k) for k in (2, 3, 4))
    return np.array(sorted(cuts), dtype=np.int32).reshape(-1, 2)


def _points(n):
    rng = np.random.default_rng(335121)
    points = rng.integers(-(2**26 - 1), 2**26, size=(n, 3, 3), dtype=np.int32)
    points[::3, :, 1] = 0
    points[::5] = points[0]
    return points


@pytest.mark.parametrize("n,force_full", [(1, False), (7, False), (129, False), (129, True)])
def test_candidate_search(device, n, force_full):
    """Match sorted cuts on dense inputs, including deterministic replay and forced continuation."""
    points = _points(n)
    corners = wp.array(points, dtype=wp.vec3i, device=device)
    expected = _exhaustive(corners)
    workspace = tree.allocate(n, device)
    work = candidates.allocate(n, max(1, len(expected)), device)
    if force_full:
        work = replace(work, pairs=work.pairs[:3])

    def search():
        work.cuts.totals.zero_()
        tree.build(workspace, corners)
        candidates.find(work, workspace.tree, corners)

    with wp.ScopedDevice(device):
        search()
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                search()
        for _ in range(3):
            if wp.get_device(device).is_cuda:
                wp.capture_launch(capture.graph)
            else:
                search()
            totals = work.cuts.totals.numpy()
            np.testing.assert_array_equal(totals[:2], [len(expected), 0])
            np.testing.assert_equal(totals[13], int(force_full))
            if n == 129 and corners.device.is_cuda:
                np.testing.assert_array_less(2, totals[14])
            np.testing.assert_array_less(0, totals[12])
            records = work.cuts.records.numpy()[: totals[0]]
            np.testing.assert_array_equal(records[np.lexsort(records.T[::-1])], expected)


def test_morton_run_boundaries(device):
    """Rebuild coarse and fine boxes across a warp boundary and a partial group."""
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA Morton runs")
    n = 513
    points = np.tile(np.int32([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), (n, 1, 1))
    points[:, :, 0] += 3 * np.arange(n, dtype=np.int32)[:, None]
    corners = wp.array(points, dtype=wp.vec3i, device=device)
    storage = tree.allocate(n, device)
    work = candidates.allocate(n, 12, device)
    with wp.ScopedCapture(device=device, force_module_load=False) as capture:
        work.cuts.totals.zero_()
        tree.build(storage, corners)
        candidates.find(work, storage.tree, corners)
    for touching in (False, True, False):
        updated = points.copy()
        if touching:
            updated[[256, 512]] = updated[[255, 511]]
        corners.assign(updated)
        wp.capture_launch(capture.graph)
        totals = work.cuts.totals.numpy()
        # Nine diagonal groups plus two coincident pairs on demand.
        np.testing.assert_equal(totals[14], 11 if touching else 9)
        np.testing.assert_array_equal(totals[:2], [12 if touching else 0, 0])
        if touching:
            records = work.cuts.records.numpy()
            np.testing.assert_array_equal(records[np.lexsort(records.T[::-1])], _exhaustive(corners))


def test_capacity(device):
    """Report output overflow separately from a full work queue and preserve unrelated counters."""
    n = 129
    corners = wp.array(_points(n), dtype=wp.vec3i, device=device)
    index = tree.build(tree.allocate(n, device), corners)
    work = candidates.allocate(n, 1, device)
    work.cuts.totals.assign(np.array([0, 0] + [56] * 10 + [0] * 4, dtype=np.int32))
    cuts = candidates.find(work, index, corners)
    np.testing.assert_array_equal(cuts.totals.numpy()[:12], [1, 1] + [56] * 10)


def test_validation():
    """Reject invalid cut counts, plane page overflow and mismatched tree sizes."""
    with pytest.raises(ValueError, match="positive"):
        candidates.allocate(1, 0, "cpu")
    with pytest.raises(TypeError, match="integers"):
        candidates.allocate(True, 3, "cpu")
    with pytest.raises(GeometryError) as error:
        candidates.allocate(2**29, 1, "cpu")
    np.testing.assert_equal(error.value.status, Status.CAPACITY)
    work = candidates.allocate(5, 1, "cpu")
    with pytest.raises(ValueError, match="count"):
        candidates.find(work, tree.allocate(6, "cpu").tree, wp.empty((5, 3), dtype=wp.vec3i, device="cpu"))
