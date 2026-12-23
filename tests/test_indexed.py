"""Compare indexed contact records to exhaustive enumeration of all original pairs."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, integration, reverse, soup, tetrahedron
from ember_warp import indexed
from tests.test_candidates import _exhaustive


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def _index(shape, device):
    return indexed.index(ew.import_triangles(*shape, device=device))


def _sorted(cuts):
    count, status = cuts.totals[:2].numpy().tolist()
    np.testing.assert_equal(status, 0)
    records = cuts.records.numpy()[:count]
    return records[np.lexsort(records.T[::-1])]


def _compare(left, right, monkeypatch):
    device = left.device
    scene = ew.bind([left.mesh, right.mesh])
    expected = _exhaustive(scene.corners)
    work = indexed.allocate(left, right, max(1, len(expected)))

    def run():
        work.cuts.totals.zero_()
        indexed.find(work, left, right, scene.corners)

    def reject_read(*args):
        pytest.fail("unexpected solve readback")

    with wp.ScopedDevice(device), monkeypatch.context() as patch:
        patch.setattr(wp.array, "numpy", reject_read)
        run()
        if device.is_cuda:
            with wp.ScopedCapture(device=device, force_module_load=False) as cap:
                run()
    for _ in range(2):
        if device.is_cuda:
            wp.capture_launch(cap.graph)
        else:
            run()
        np.testing.assert_array_equal(_sorted(work.cuts), expected)
    return work


@pytest.mark.parametrize("traverse", [False, True])
def test_contacts(device, monkeypatch, traverse):
    """Replay local cuts in either order across overlapping and disjoint partners."""
    if traverse:
        monkeypatch.setattr(indexed, "_MAX_PAIRS", 0)
    a, b = integration()
    first = _index(soup([a, b]), device)
    other = _index(tetrahedron([(-4, 0, 1), (2, 9, 0), (4, -1, -3), (6, 2, 8)]), device)
    far = _index(box((20, 20, 20), (23, 23, 23)), device)
    np.testing.assert_array_equal(_sorted(first.self_cuts), _exhaustive(first.mesh.corners))
    np.testing.assert_array_less(0, len(first.self_cuts.records))
    for left, right in [(first, other), (other, first), (far, first), (far, other)]:
        work = _compare(left, right, monkeypatch)
        np.testing.assert_equal(len(work.pairs) == 0, traverse)


def test_multiplicity(device, monkeypatch):
    """Grow local storage for duplicate shells and preserve every coplanar contact on replay."""
    shape = box((-4, -4, -4), (4, 4, 4))
    repeated = _index(soup([shape, reverse(shape)] * 4), device)
    np.testing.assert_array_less(1024, len(repeated.self_cuts.records))
    np.testing.assert_array_equal(_sorted(repeated.self_cuts), _exhaustive(repeated.mesh.corners))
    _compare(repeated, repeated, monkeypatch)


def test_limits(device):
    """Signal incomplete output for either self or cross records and reject wrong workspaces."""
    first, second = (_index(x, device) for x in integration())
    crossed = _index(soup(integration()), device)
    for a, b in ((first, second), (second, crossed)):
        scene = ew.bind([a.mesh, b.mesh])
        work = indexed.allocate(a, b, 1)
        result = indexed.find(work, a, b, scene.corners)
        np.testing.assert_array_equal(result.totals.numpy()[:2], [1, 1])
        with pytest.raises(ValueError, match="ordered"):
            indexed.find(work, b, a, scene.corners)
        with pytest.raises(ValueError, match="counts"):
            indexed.find(work, a, b, a.mesh.corners)
        with pytest.raises(ValueError, match="positive"):
            indexed.allocate(a, b, 0)
        with pytest.raises(ew.GeometryError) as error:
            indexed.allocate(a, b, 1 << 31)
        np.testing.assert_equal(error.value.status, ew.Status.CAPACITY)
        with pytest.raises(ValueError, match="nonempty"):
            indexed.index(scene)
    empty = ew.import_triangles(np.empty((0, 3), int), np.empty((0, 3), int), device=device)
    with pytest.raises(ValueError, match="nonempty"):
        indexed.index(empty)
