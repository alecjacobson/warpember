"""Exercise the CUDA Morton histogram, dense windows and radix dispatch boundaries."""

import os

import numpy as np
import pytest
import warp as wp

from ember_warp.tree import allocate, build

from .test_tree import _check_tree


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else list(map(str, wp.get_cuda_devices()))
)
def cuda(request):
    if not wp.get_device(request.param).is_cuda:
        pytest.skip("Morton prefix ranking requires CUDA")
    return request.param


def test_dense_windows(cuda):
    """Replay partial, dense and sparse Morton buckets through one graph."""
    rng = np.random.default_rng(193)
    n = 4489
    workspace = allocate(n, cuda)
    corners = wp.zeros((n, 3), dtype=wp.vec3i, device=cuda)
    with wp.ScopedDevice(cuda):
        build(workspace, corners, bits=10)
        with wp.ScopedCapture(device=cuda, force_module_load=False) as cap:
            build(workspace, corners, bits=10)
        for dense in (1025, 1024, 0, 4097):
            centers = rng.integers(32, 1024, (n, 3), dtype=np.int32)
            # The second occupied cell starts at rank 137. Its unsorted
            # end fragments straddle the aligned runs of 256 elements.
            centers[:137] = 0
            centers[137 : 137 + dense] = rng.integers(16, 32, (dense, 3), dtype=np.int32)
            rng.shuffle(centers)
            points = np.repeat(centers[:, None, :], 3, axis=1)
            corners.assign(points)
            wp.capture_launch(cap.graph)
            counts = workspace.counts.numpy()
            np.testing.assert_equal(counts[7], dense)
            np.testing.assert_equal(workspace.offsets.numpy()[-1], n)
            if dense > 1024:
                packed = workspace.indices.numpy()[n + 256 : n + 512]
                np.testing.assert_array_less(packed[:-1], packed[1:])
            _check_tree(workspace.tree, points, 10)


@pytest.mark.parametrize("n,bucketed", [(1023, False), (1024, True), (131072, True), (131073, False)])
def test_morton_dispatch(cuda, n, bucketed):
    """Check exact stable order across both cutoffs, including the highest packed key."""
    points = np.full((n, 3, 3), 1023, dtype=np.int32)
    points[1::3] = 0
    points[2::3, :, 1] = 512
    points[-1] = 1023
    workspace = allocate(n, cuda)
    tree = build(workspace, wp.array(points, dtype=wp.vec3i, device=cuda), bits=10)
    np.testing.assert_equal(len(workspace.counts) > 1, bucketed)
    np.testing.assert_array_equal(tree.order.numpy(), np.argsort(points[:, 0, 1], kind="stable"))
    np.testing.assert_equal(tree.width.numpy()[0], n)
    if bucketed:
        np.testing.assert_equal(workspace.counts.numpy()[-2], np.count_nonzero(points[:, 0, 1] == 1023))
