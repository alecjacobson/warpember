"""Test scheduling, exact input boundaries and the public execution contract."""

import os
from dataclasses import replace

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, coplanar, integration, sliver
from tests.oracle import compare, decode, reference, require, select
from tests.random_scenes import bind_inputs


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@pytest.mark.parametrize("policy", ["midpoint", "class", "variance", "median"])
def test_split_equivalence(device, policy):
    """Compare every cell and the pruned oriented difference across forced split policies."""
    for shapes in (integration(), sliver(), coplanar(4, True)):
        scene = bind_inputs(shapes, None, device)
        truth = reference(shapes)
        config = ew.Config(threshold=4, max_depth=4, split=policy, force_replay=True, scratch=8)
        arrangement = ew.arrange(scene, config=config)
        require(arrangement.stats["levels"] > 1, "Did not subdivide")
        require(arrangement.stats["retries"] > 0, "Did not replay")
        compare(decode(arrangement.numpy()), truth)
        result = ew.boolean(scene, ew.DIFFERENCE, config)
        ew.verify(result)
        compare(decode(result.numpy()), select(truth, lambda w: w[0] != 0 and w[1] == 0), oriented=True)


def test_refined_path(device):
    """Exercise subgrid witnesses and compare against unpruned global rays."""
    shapes = integration()
    scene = bind_inputs(shapes, None, device)
    local = ew.arrange(scene)
    global_only = ew.arrange(scene, ew.Config(fast_trace=False))
    require(local.stats.get("refined", 0) > 0, "Did not use fractional axis planes")
    require(local.stats["rescues"] < global_only.stats["rescues"], "No global traces avoided")
    compare(decode(local.numpy()), decode(global_only.numpy()))


def test_rebind(device, tmp_path):
    """Compare sequential exact differences to joint variadic subtraction and checkpoint restart."""
    shapes = [*integration(), box((1, -1, 2), (3, 2, 6))]
    solids = [ew.import_triangles(*a, source=i, device=device) for i, a in enumerate(shapes)]
    result = ew.boolean(ew.bind(solids[:2]), ew.DIFFERENCE)
    ew.save(result, tmp_path / "stock.npz")
    restored = ew.load(tmp_path / "stock.npz", device=device)
    original = ew.boolean(ew.bind(solids), ew.DIFFERENCE, ew.Config(max_depth=0))

    def without_labels(mesh):
        return [replace(p, front=(), back=()) for p in decode(mesh.numpy())]

    for stock in (restored, result):
        out = ew.boolean(ew.bind([stock, solids[2]]), ew.DIFFERENCE, ew.Config(threshold=6, max_depth=4))
        ew.verify(out)
        compare(without_labels(out), without_labels(original), oriented=True)


def test_frame_endpoints(device):
    """Permit the joint maximum even when scaling first rounds up by one ulp."""
    v, f = integration()[0]
    points = v.astype(np.float64) * 0.31825309323004253
    frame = ew.joint_frame([(points, None)], device=device)
    result = ew.import_triangles(points, f, frame=frame, device=device)
    np.testing.assert_array_equal(result.corners.numpy(), (v[f] // 4) * ((1 << 26) - 1))
    points[-1, 0] = np.nextafter(points[-1, 0], np.inf)
    with pytest.raises(ew.GeometryError, match="RANGE"):
        ew.import_triangles(points, f, frame=frame, device=device)


def test_invalid_input(device):
    """Reject open soups, collapsed faces, bad coordinates and unsafe counts."""
    v, f = integration()[0]
    with pytest.raises(ew.GeometryError, match="UNVERIFIED_PWN"):
        ew.import_triangles(v, f[:-1], device=device)
    for bad in ([[0, 0, 0]], [[-1, 0, 1]], [[0, 1, 8]]):
        with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
            ew.import_triangles(v, bad, device=device)
    with pytest.raises(ew.GeometryError, match="RANGE"):
        ew.import_triangles(v * (1 << 24), f, device=device)
    with pytest.raises(ew.GeometryError, match="RANGE"):
        ew.bind([ew.import_triangles(v, f, device=device)], [[1 << 30]])
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        ew.import_triangles(v * np.nan, f, frame=ew.make_frame([[0] * 3, [1] * 3]), device=device)


def test_invalid_configuration():
    """Reject unchecked frame and scheduler descriptors before device narrowing."""
    for origin, length, bits in (
        ((0, 0, 0), -1, 26),
        ((0, 0, 0), 1, 27),
        ((0, 0, np.nan), 1, 24),
        ((0, 0, 0), 1, True),
    ):
        with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
            ew.Frame(origin, length, bits)
    with pytest.raises(ValueError):
        ew.Config(threshold=1 << 31)
    with pytest.raises(TypeError):
        ew.Config(scratch=4.0)


def test_attribute_import(device):
    """Reject nonfinite UV coordinates and material truncation at import."""
    v, f = integration()[0]
    with pytest.raises(ValueError):
        ew.import_triangles(v, f, device=device, uv=np.full((12, 3, 2), np.nan))
    for material in (np.full(12, 0.5), np.full(12, 1 << 40)):
        with pytest.raises(ValueError):
            ew.import_triangles(v, f, device=device, material=material)


def test_quarantine(device):
    """Remove only zero-area contributions and preserve the closed, attributed remainder."""
    v, f = integration()[0]
    raw = np.vstack([f[:2], [0, 0, 0], f[2:]])
    with pytest.raises(ew.GeometryError, match="collapsed"):
        ew.import_triangles(v, raw, device=device)
    with pytest.raises(ew.GeometryError, match="UNVERIFIED_PWN"):
        ew.import_triangles(v, raw[:-1], device=device, quarantine=True)
    mesh = ew.import_triangles(v, raw, device=device, quarantine=True, material=np.arange(13))
    np.testing.assert_array_equal(mesh.quarantined.numpy(), [2])
    np.testing.assert_array_equal(mesh.face.numpy(), np.delete(np.arange(13), 2))
    np.testing.assert_array_equal(mesh.material.numpy(), mesh.face.numpy())
    ew.verify(mesh)
    arrays = mesh.numpy()
    arrays["flip"][0] = -1
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        ew.import_exact(**arrays, device=device)


def test_certificate(device):
    """Reject duplicate coverage, winding two, crossings and inward-only components for direct emission."""
    from cases.fixtures import nested, reverse, soup

    a, b = integration()
    for shape, want in [
        (a, True),
        (soup([a, a]), False),
        (reverse(a), False),
        (nested()[0], False),
        (soup([a, b]), False),
    ]:
        mesh = ew.import_triangles(*shape, device=device)
        certified = ew.certify(mesh)
        require(certified.stats["unit_boundary"] == want, "wrong unit-boundary decision")
        result = ew.arrange(ew.bind([certified]))
        require((result.stats["direct_faces"] > 0) == want, "wrong shortcut decision")
        compare(decode(result.numpy()), reference([shape]))
