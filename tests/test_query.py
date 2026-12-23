"""Check resident ray batches on duplicated horizontal triangles."""

import os
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from ember_warp import hits, query, tree
from ember_warp.rings import data


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@pytest.mark.parametrize("force_full", [False, True])
def test_ray_batches(device, force_full):
    """Preserve stable query IDs across a changing active prefix, invalid boxes and resumed searches."""
    n = 130
    indices = np.arange(n, dtype=np.int32)
    h = indices // 2
    corners = np.tile(np.int32([[0, 0, 0], [8, 0, 0], [0, 8, 0]]), (n, 1, 1))
    corners[:, :, 2] = h[:, None]
    attrs = data(n, device)
    attrs.corners.assign(corners)
    attrs.operand.assign(indices % 2)
    bvh = tree.build(tree.allocate(n, device), attrs.corners)
    work = query.allocate(n, device)
    if force_full:
        work = replace(work, pairs=work.pairs[:3])
    owners = np.random.default_rng(409).permutation(indices)
    lo = np.tile(np.int32([1, 1, 0]), (n, 1))
    hi = np.tile(np.int32([1, 1, 2**26]), (n, 1))
    lo[:, 2] = h[owners] - 1
    lo[1::9] = 2**28
    hi[1::9] = -(2**28)
    queries = work.queries
    queries.info.assign(np.tile(np.int64([2, 1, 1, 1]), (n, 1)))
    queries.lo.assign(lo)
    queries.hi.assign(hi)
    queries.node.assign(indices)
    geometry = hits.Geometry()
    geometry.queries = queries
    geometry.attrs = attrs
    geometry.owner = wp.array(owners, dtype=int, device=device)
    geometry.winding = wp.zeros((n, 5), dtype=int, device=device)
    expected = np.zeros((n, 5), dtype=np.int32)
    expected[:, :2] = (n // 2 - 1 - h[owners])[:, None]
    expected[:, 3] = owners % 2 == 0
    expected[:, 4] = owners % 2 == 1
    expected[1::9] = 0

    def traverse():
        work.totals.zero_()
        geometry.winding.zero_()
        query.find(work, bvh, geometry)

    with wp.ScopedDevice(device):
        traverse()
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device, force_module_load=False) as capture:
                traverse()
        for count in (n, 0, 31):
            queries.count.assign(np.int32([count]))
            if wp.get_device(device).is_cuda:
                wp.capture_launch(capture.graph)
            else:
                traverse()
            np.testing.assert_equal(work.totals.numpy()[1], int(force_full and count > 0))
            actual = geometry.winding.numpy()
            np.testing.assert_array_equal(actual[:count], expected[:count])
            np.testing.assert_array_equal(actual[count:], 0)
