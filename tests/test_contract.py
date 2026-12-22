"""Check the public API for attributing successive cuts and extracting signed layers."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box
from tests.oracle import compare, decode, volume


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def test_rebind_textured_cut(device, tmp_path):
    """Preserve exact cut corners, source seams and wall orientation through a restart."""
    sources = {
        47: box((0, 0, 0), (4, 4, 4)),
        301: box((2, 1, 1), (5, 3, 3)),
        89: box((-2, 1, 1), (1, 3, 3)),
    }
    meshes = {}
    for source, (vertices, faces) in sources.items():
        uv = source + np.arange(6 * len(faces)).reshape(-1, 3, 2) / 32
        material = source * 100 + np.arange(len(faces))
        meshes[source] = ew.import_triangles(vertices, faces, source=source, uv=uv, material=material, device=device)
    path = tmp_path / "stock.npz"
    ew.save(ew.boolean(ew.bind([meshes[47], meshes[301]]), ew.DIFFERENCE), path)
    stock = ew.load(path, device=device)
    result = ew.boolean(ew.bind([stock, meshes[89]]), ew.DIFFERENCE)
    np.testing.assert_equal(ew.verify(result), ew.Status.OK)
    data = result.numpy()
    patches = decode(data)
    np.testing.assert_equal(volume(patches), 52)
    np.testing.assert_array_equal(np.unique(data["source"]), sorted(sources))
    np.testing.assert_array_equal(data["operand"], data["source"] == 89)
    np.testing.assert_array_equal(data["flip"], data["source"] != 47)
    live = np.concatenate([data["support"], data["edges"], data["original_edges"].ravel()])
    np.testing.assert_array_equal(np.unique(abs(live)), np.arange(1, len(result.planes) + 1))

    weights, uv, material = (field.numpy() for field in ew.interpolate(result))
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    corner_ring = np.repeat(np.arange(result.n), np.diff(data["offsets"]))
    vertices = np.array([v for p in patches for v in p.vertices])
    positions = vertices[:, :3] / vertices[:, 3:]
    # The first tool's face diagonals meet the stock at thirds, still exact
    # after the second subtraction and the intervening plane ID remaps.
    np.testing.assert_equal(np.any(vertices[data["source"][corner_ring] == 301, 3] == 3), True)
    for source, mesh in meshes.items():
        original = mesh.numpy()
        indices = np.flatnonzero(data["source"][corner_ring] == source)
        face = data["face"][corner_ring[indices]]
        expected_xyz = np.einsum("ij,ijk->ik", weights[indices], original["corners"][face])
        expected_uv = np.einsum("ij,ijk->ik", weights[indices], original["uv"][face])
        np.testing.assert_allclose(positions[indices], expected_xyz, atol=1e-14)
        np.testing.assert_allclose(uv[indices], expected_uv)
        np.testing.assert_array_equal(material[indices], original["material"][face])


def test_signed_layers_after_reload(device, tmp_path):
    """Select repeated, unordered thresholds of the first count across reversed walls."""
    sources = [ew.import_triangles(*box((i,) * 3, (8 - i,) * 3), source=i, device=device) for i in range(3)]
    scene = ew.bind(sources, jumps=[[1, 97], [3, -4], [-2, 17]])
    path = tmp_path / "arrangement.npz"
    ew.save(ew.arrange(scene), path)
    arrangement = ew.load(path, device=device)
    levels = [4, 2, 5, 3, 1, 4]
    layers = ew.select_layers(arrangement, levels)
    # From the outer shell to the center the first winding count is 1, 4, 2.
    expected = {1: 8**3, 2: 6**3, 3: 6**3 - 4**3, 4: 6**3 - 4**3, 5: 0}
    for k, layer in zip(levels, layers, strict=True):
        np.testing.assert_equal(ew.verify(layer), ew.Status.OK)
        data = layer.numpy()
        np.testing.assert_equal(data["front"].shape, (layer.n, 2))
        np.testing.assert_equal(volume(decode(data)), expected[k])
        np.testing.assert_array_less(data["front"][:, 0], k)
        np.testing.assert_array_less(k - 1, data["back"][:, 0])
        np.testing.assert_array_equal(data["flip"], data["source"] == 2)
    direct = ew.boolean(scene, ew.at_least(4))
    compare(decode(layers[0].numpy()), decode(direct.numpy()), oriented=True)


def test_fused_layer_decisions(device, monkeypatch):
    """Choose every layer in a single pass over winding labels."""
    import importlib

    implementation = importlib.import_module("ember_warp.select")
    original = implementation.launch
    decisions = []

    def record(kernel, *args, **kwargs):
        if kernel in (implementation._choose, getattr(implementation, "_choose_layers", None)):
            decisions.append(kernel)
        return original(kernel, *args, **kwargs)

    patch = ew.arrange(ew.bind([ew.import_triangles(*box((0,) * 3, (4,) * 3), device=device)]))
    monkeypatch.setattr(implementation, "launch", record)
    layers = ew.select_layers(patch, iter([2, 1, 3, 1]))
    np.testing.assert_equal([layer.n for layer in layers], [0, 12, 0, 12])
    np.testing.assert_equal(len(decisions), 1)
    np.testing.assert_equal(decisions[0] is implementation._choose_layers, True)
