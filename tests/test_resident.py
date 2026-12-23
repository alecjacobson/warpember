"""Exercise CUDA graph replay, exact degeneracies, and on-device consumers."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import beams, box, coplanar, integration, nested, reverse, sliver, soup, tetrahedron
from tests.oracle import closed, compare, decode, reference, require, select, volume
from tests.random_scenes import bind_inputs, scene

_devices = [str(d) for d in wp.get_cuda_devices() if os.getenv("EMBER_DEVICE", str(d)) == str(d)]


@pytest.fixture(params=_devices)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _consume_kernel(output: ew.DeviceResult, counts: wp.array[int]):
    i = wp.tid()
    if output.counts[3] != 0 or i >= output.counts[0]:
        return
    wp.atomic_add(counts, 0, output.pool.rings[i].n)
    wp.atomic_add(counts, 1, output.attrs.flip[i])


def test_replace(device, monkeypatch):
    """Alternate geometry in one captured graph without downloads or stale status."""
    original = bind_inputs(integration(), None, device)
    same = bind_inputs([integration()[0]] * 2, None, device)
    plan = ew.PairPlan(original, ew.DIFFERENCE)
    with pytest.raises(RuntimeError, match="launch"):
        plan.mesh()
    counts = wp.zeros(2, dtype=int, device=device)

    def reject_readback(*args):
        pytest.fail("Device invocation attempted host readback")

    with monkeypatch.context() as patch:
        patch.setattr(wp.array, "numpy", reject_readback)
        output = plan.launch()
        wp.launch(_consume_kernel, len(output.pool.rings), [output, counts], device=device)
    result = plan.mesh()
    first = result.numpy()
    np.testing.assert_array_equal(counts.numpy(), [len(result.edges), first["flip"].sum()])
    np.testing.assert_equal(volume(decode(first)), 56)
    np.testing.assert_array_equal(output.counts.numpy(), [result.n, len(result.edges), len(result.planes), 0])
    plan.launch(same)
    np.testing.assert_array_equal(output.counts.numpy(), [0, 0, 0, 0])
    np.testing.assert_equal(plan.mesh().n, 0)
    plan.launch(original)
    restored = plan.mesh().numpy()
    for key, expected in first.items():
        np.testing.assert_array_equal(restored[key], expected)
    with pytest.raises(ValueError, match="same size"):
        plan.launch(bind_inputs(sliver(), None, device))
    with pytest.raises(ValueError, match="default jumps"):
        ew.PairPlan(bind_inputs(integration(), [[1], [-1]], device))


def test_exhaustion(device):
    """Reject partial output, reset the error and replay with changed contacts."""
    data = bind_inputs(integration(), None, device)
    small = ew.PairPlan(data, ew.DIFFERENCE, capacity=1)
    status = small.launch().counts
    np.testing.assert_array_equal(status.numpy(), [0, 0, 0, 1])
    with pytest.raises(ew.GeometryError) as error:
        small.mesh()
    np.testing.assert_equal(error.value.status, ew.Status.CAPACITY)
    other = bind_inputs([integration()[0], box((8, 0, 0), (9, 1, 1))], None, device)
    small.launch(other)
    # With only one split slot the node arena is much shorter than
    # the plane array. Keep the last input plane live by subtracting an empty triangle operand.
    result = small.mesh()
    np.testing.assert_equal(result.n, 12)
    np.testing.assert_array_equal(status.numpy(), [12, 36, 48, 0])
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)
    empty = (np.empty((0, 3), dtype=np.int32), np.empty((0, 3), dtype=np.int32))
    disjoint = soup([integration()[0], box((8, 0, 0), (9, 1, 1))])
    small.launch(bind_inputs([disjoint, empty], None, device))
    np.testing.assert_array_equal(status.numpy(), [24, 72, 96, 0])
    np.testing.assert_equal(ew.verify(small.mesh()), ew.Status.OK)


@pytest.mark.parametrize("bits", [24, 25])
def test_narrow(device, bits):
    """Distinguish a precise dyadic witness from a genuinely symbolic intersection."""
    meshes = sliver(1 << bits)
    result = ew.boolean(bind_inputs(meshes, None, device), ew.INTERSECTION)
    np.testing.assert_equal(result.stats["refined"] > 0, bits == 25)
    np.testing.assert_equal(result.stats["rescues"] > 0, bits == 25)
    compare(decode(result.numpy()), select(reference(meshes), all), oriented=True)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)


def test_witness_refinement(device):
    """Recover a thin cut cell from all integer meets when the first three vertices fail."""
    spike = tetrahedron([(3, 1, (1 << 26) - 4), (0, 6, 0), (5, 4, -1), (5, 0, 7)])
    meshes = [box((0, 0, 0), (8, 8, 8)), spike]
    result = ew.boolean(bind_inputs(meshes, None, device), ew.INTERSECTION)
    require(result.stats["refined"] > 0, "Expected a failed three-corner proposal")
    np.testing.assert_equal(result.stats["rescues"], 0)
    compare(decode(result.numpy()), select(reference(meshes), all), oriented=True)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)


def test_all_indicators(device):
    """Check all selection rules on crossings, overlaps, signed shells and extreme coordinates."""
    shape = box((-5, -4, -6), (2, 3, 4))
    examples = [
        nested(),
        nested(True),
        coplanar(3, True),
        coplanar(6, True),
        [soup([shape, reverse(shape)]), shape],
        [soup([shape, shape]), integration()[1]],
        *[scene(i)[1] for i in (15, 17, 18)],
    ]
    for meshes in examples:
        bound = bind_inputs(meshes, None, device)
        expected = reference(meshes)
        for op, choose in [
            (ew.UNION, any),
            (ew.DIFFERENCE, lambda w: w[0] != 0 and w[1] == 0),
            (ew.INTERSECTION, all),
            (ew.XOR, lambda w: (w[0] == 0) != (w[1] == 0)),
            (ew.at_least(2), lambda w: w[0] >= 2),
        ]:
            result = ew.boolean(bound, op)
            require("cuts" in result.stats, "Expected CUDA pair dispatch")
            actual = decode(result.numpy())
            compare(actual, select(expected, choose), oriented=True)
            closed(actual)


def test_quadratic_growth(device):
    """Grow the default plan for many coplanar crossings and verify every unit cube."""
    n = 16
    result = ew.boolean(bind_inputs(beams(n), None, device), ew.INTERSECTION)
    require(result.stats["retries"] > 0, "Expected capacity growth")
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)
    np.testing.assert_equal(volume(decode(result.numpy())), n * n)
