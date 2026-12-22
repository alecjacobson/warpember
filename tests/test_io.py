"""Exact checkpoint, geometry verification and live-plane compaction checks."""

import numpy as np
import pytest
import warp as wp

from ember_warp import DIFFERENCE, boolean, certify
from ember_warp.attributes import export, interpolate
from ember_warp.exact_io import compact, import_exact, load, save, verify
from ember_warp.model import GeometryError, Status, bind, import_triangles


@pytest.fixture(params=["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def device(request):
    return request.param


def _tetra(device, cut=False):
    v = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [0, 0, 6], [2, 0, 0]])
    f = [[0, 1, 3], [0, 3, 2], [1, 2, 3]]
    f.extend([[0, 2, 4], [4, 2, 1]] if cut else [[0, 2, 1]])
    return import_triangles(v, f, device=device, source=71, material=np.arange(len(f)))


def test_verify(device):
    """Verify a closed chain including a T-junction."""
    mesh = _tetra(device, True)
    np.testing.assert_equal(verify(mesh), Status.OK)
    np.testing.assert_equal(verify(compact(mesh)), Status.OK)


def test_roundtrip(device, tmp_path):
    """Save and restore every exact field, then continue the same Boolean chain."""
    mesh = _tetra(device)
    vertex = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]])
    cutter = import_triangles(vertex, [[0, 1, 3], [0, 3, 2], [1, 2, 3], [0, 2, 1]], device=device, source=73)
    first = boolean(bind([mesh, cutter]), DIFFERENCE)
    path = tmp_path / "stock.npz"
    save(first, path)
    restored = load(path, device=device)
    for k, v in first.numpy().items():
        np.testing.assert_array_equal(restored.numpy()[k], v)
    repeated = [boolean(bind([m, cutter]), DIFFERENCE).numpy() for m in [first, restored]]
    for k, v in repeated[0].items():
        np.testing.assert_array_equal(repeated[1][k], v)


def test_compact(device):
    """Remove dead planes and retain signed references including original source edges."""
    arrays = _tetra(device).numpy()
    copied = {k: v.copy() for k, v in arrays.items()}
    copied["planes"] = np.vstack([arrays["planes"][:1], arrays["planes"], arrays["planes"][:1]])
    for name in ("edges", "support", "original_edges"):
        copied[name] += 1
    # Reverse one stored plane and reference it through its negative ID.
    copied["planes"][2, :3] *= -1
    copied["edges"][0] *= -1
    copied["original_edges"][0, 0] *= -1
    mesh = import_exact(**copied, device=device)
    result = compact(mesh)
    np.testing.assert_equal(len(result.planes), len(arrays["planes"]))
    np.testing.assert_equal(verify(result), Status.OK)
    np.testing.assert_equal(result.edges.numpy()[0], -2)
    np.testing.assert_array_equal(interpolate(result)[0].numpy(), np.tile(np.eye(3), (mesh.n, 1)))
    # A compacted scene must retain its per-operand jumps and certificates.
    scene = compact(bind([certify(mesh)]))
    selected = boolean(scene)
    np.testing.assert_equal(selected.stats["direct_faces"], mesh.n)
    np.testing.assert_equal(verify(selected), Status.OK)
    np.testing.assert_array_equal(bind([compact(certify(mesh))]).certified.numpy(), [1])


def test_unattributed(device):
    """Support exact polygon input without allowing undefined barycentric queries."""
    arrays = _tetra(device).numpy()
    core = {k: arrays[k] for k in ("planes", "edges", "offsets", "support")}
    mesh = import_exact(**core, device=device)
    with pytest.raises(ValueError, match="provenance"):
        interpolate(mesh)
    np.testing.assert_array_equal(export(mesh)[2].numpy(), 0)
    np.testing.assert_array_equal(bind([mesh, mesh]).original_edges.numpy(), 0)


def test_invalid_import(device):
    """Reject open chains, invalid references, singular corners and out-of-range offsets."""
    arrays = _tetra(device).numpy()
    core = {k: arrays[k] for k in ("planes", "edges", "offsets", "support")}
    invalid = [
        (
            {"support": core["support"][:-1], "offsets": core["offsets"][:-1], "edges": core["edges"][:-3]},
            Status.UNVERIFIED_PWN,
        ),
        ({"support": [0, 5, 9, 13]}, Status.INVALID_INPUT),
        ({"support": [-1, 5, 9, 13]}, Status.INVALID_INPUT),
        ({"support": [2**32 + 1, 5, 9, 13]}, Status.RANGE),
        ({"edges": [2, *core["edges"][:-1]]}, Status.INVALID_INPUT),
        ({"offsets": [0, 2, 6, 9, 12]}, Status.INVALID_INPUT),
        ({"offsets": [0, 2**33, 6, 9, 12]}, Status.INVALID_INPUT),
        ({"offsets": [0, 3, 6, 9, 13]}, Status.INVALID_INPUT),
    ]
    bad = core["planes"].copy()
    bad[0, 5] = 1 << 18
    invalid.append(({"planes": bad}, Status.RANGE))
    for override, status in invalid:
        with pytest.raises(GeometryError) as raised:
            import_exact(**(core | override), device=device)
        np.testing.assert_equal(raised.value.status, status)


def test_empty(device, tmp_path):
    """Round-trip a zero-result difference and retire the entire input plane pool."""
    mesh = _tetra(device)
    empty = compact(boolean(bind([mesh, mesh]), DIFFERENCE))
    np.testing.assert_equal(len(empty.planes), 0)
    path = tmp_path / "empty.npz"
    save(empty, path)
    again = load(path, device=device)
    np.testing.assert_equal(again.n, 0)
    np.testing.assert_equal(again.front.shape, (0, 2))
