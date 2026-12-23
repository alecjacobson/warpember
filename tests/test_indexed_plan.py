"""Exercise the public immutable CUDA index and its reusable Boolean plans."""

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, integration, reverse, sliver, soup, tetrahedron
from ember_warp import columns, indexed, query, tree
from tests.oracle import compare, decode, reference, select, volume
from tests.test_resident import _consume_kernel, _devices


@pytest.fixture(params=_devices)
def device(request):
    return request.param


def _indices(meshes, device):
    return [ew.MeshIndex(ew.import_triangles(*shape, source=51 + i, device=device)) for i, shape in enumerate(meshes)]


def test_reuse(device, monkeypatch):
    """Share independent indices across partners and operand orders without rebuilding or downloading on launch."""
    meshes = [*integration(), tetrahedron([(-2, 0, 0), (5, 1, 0), (1, 5, 0), (1, 1, 6)])]
    indices = _indices(meshes, device)
    pairs = [(0, 1), (2, 0), (1, 0), (0, 0)]

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected index rebuild, generic traversal or host transfer")

    with monkeypatch.context() as patch:
        patch.setattr(indexed, "index", forbidden)
        patch.setattr(columns, "index", forbidden)
        patch.setattr(tree, "build", forbidden)
        patch.setattr(query, "find", forbidden)
        plans = [ew.IndexedPlan(indices[i], indices[j], ew.DIFFERENCE) for i, j in pairs]
        with pytest.raises(RuntimeError, match="launch"):
            plans[0].mesh()
        counters = [wp.zeros(2, dtype=int, device=device) for _ in pairs]
        patch.setattr(wp.array, "numpy", forbidden)
        patch.setattr(wp, "synchronize_device", forbidden)
        patch.setattr(wp, "synchronize_stream", forbidden)
        for plan, counts in zip(plans, counters, strict=True):
            output = plan.launch()
            wp.launch(_consume_kernel, len(output.pool.rings), [output, counts], device=device)

    first = plans[0].mesh().numpy()
    for (i, j), plan, counts in zip(pairs, plans, counters, strict=True):
        result = plan.mesh()
        data = result.numpy()
        np.testing.assert_array_equal(counts.numpy(), [len(result.edges), data["flip"].sum()])
        np.testing.assert_array_equal(plan.output.counts.numpy(), [result.n, len(result.edges), len(result.planes), 0])
        np.testing.assert_array_equal(data["source"], np.array([51 + i, 51 + j])[data["operand"]])
        expected = select(reference([meshes[i], meshes[j]]), lambda w: w[0] != 0 and w[1] == 0)
        compare(decode(data), expected, oriented=True)
    plans[0].launch()
    replay = plans[0].mesh().numpy()
    for key, expected in first.items():
        np.testing.assert_array_equal(replay[key], expected)


def test_signed_shells(device):
    """Cancel coincident surfaces while preserving an oppositely wound crossing shell."""
    shape = box((-5, -4, -6), (2, 3, 4))
    meshes = [soup([shape, reverse(shape)]), reverse(box((-2, -3, -1), (5, 4, 6), True))]
    plan = ew.IndexedPlan(*_indices(meshes, device), ew.UNION)
    plan.launch()
    result = plan.mesh()
    compare(decode(result.numpy()), select(reference(meshes), any), oriented=True)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)


def test_symbolic_intersection(device):
    """Compare a sliver requiring symbolic rescue with the unbounded reference."""
    meshes = sliver(1 << 25)
    plan = ew.IndexedPlan(*_indices(meshes, device), ew.INTERSECTION)
    plan.launch()
    result = plan.mesh()
    np.testing.assert_array_less(0, result.stats["rescues"])
    compare(decode(result.numpy()), select(reference(meshes), all), oriented=True)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)


def test_capacity(device):
    """Hide partial output on exhaustion and reuse both indices in a larger plan."""
    a, b = _indices(integration(), device)
    plan = ew.IndexedPlan(a, b, ew.DIFFERENCE, capacity=1)
    np.testing.assert_array_equal(plan.launch().counts.numpy(), [0, 0, 0, 1])
    with pytest.raises(ew.GeometryError) as error:
        plan.mesh()
    np.testing.assert_equal(error.value.status, ew.Status.CAPACITY)
    retry = ew.IndexedPlan(a, b, ew.DIFFERENCE)
    retry.launch()
    np.testing.assert_equal(volume(decode(retry.mesh().numpy())), 56)


def test_contract(device):
    """Reject non-imports, mixed grid frames, invalid capacities and replacing fixed operands."""
    shape = integration()[0]
    with pytest.raises(ValueError, match="CUDA"):
        ew.MeshIndex(ew.import_triangles(*shape, device="cpu"))
    empty = np.empty((0, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="nonempty"):
        ew.MeshIndex(ew.import_triangles(empty, empty, device=device))
    a, b = _indices(integration(), device)
    with pytest.raises(ValueError, match="imported"):
        ew.MeshIndex(ew.bind([a.mesh, b.mesh]))
    with pytest.raises(TypeError, match="MeshIndex"):
        ew.IndexedPlan(a, b.mesh)
    framed = ew.MeshIndex(ew.import_triangles(*shape, frame=ew.Frame((0, 0, 0), 4, 8), device=device))
    with pytest.raises(ValueError, match="frame"):
        ew.IndexedPlan(a, framed)
    with pytest.raises(ValueError, match="capacity"):
        ew.IndexedPlan(a, b, capacity=0)
    with pytest.raises(TypeError):
        ew.IndexedPlan(a, b).launch(a)


def test_centroid_point_contact(device):
    """Preserve signed winding when an isolated vertex touches a reused centroid."""
    shell = reverse(box((0, 0, 0), (12, 12, 12)))
    tip = tetrahedron([(0, 4, 8), (-6, 0, 4), (-6, 8, 4), (-6, 4, 12)])
    cutter = box((-3, 2, 3), (6, 9, 10))
    meshes = [soup([shell, tip]), cutter]
    left, right = _indices(meshes, device)
    np.testing.assert_equal(left.columns.table.uniform, 1)
    plan = ew.IndexedPlan(left, right, ew.DIFFERENCE)
    plan.launch()
    result = plan.mesh()
    np.testing.assert_equal(result.stats["bsp_splits"] > 0, True)
    expected = select(reference(meshes), lambda w: w[0] != 0 and w[1] == 0)
    compare(decode(result.numpy()), expected, oriented=True)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)
