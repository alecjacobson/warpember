"""Exercise interpolation on a rational cut, including a flipped material seam."""

import numpy as np
import pytest
import warp as wp

from ember_warp.attributes import export, interpolate
from ember_warp.model import Frame, Mesh, import_triangles
from ember_warp.planes import Plane
from ember_warp.rings import Ring, Soup, data


def _cut_triangle(device):
    # Source (0,0), (3,0), (0,3), cut by x=2/3. Use large positive
    # multiples to exercise the wide numerator and denominator. The right
    # piece is reversed and has UVs in a different chart.
    scale = (1 << 52) - 1
    rows = [(0, 0, 1, 0), (0, -1, 0, 0), (1, 1, 0, -3), (-1, 0, 0, 0), (3, 0, 0, -2)]
    coefficients = []
    for x, y, z, d in rows:
        mag = abs(d) * scale
        coefficients.append((x * scale, y * scale, z * scale, mag & 0xFFFFFFFF, mag >> 32, (1 << 31) if d < 0 else 0))
    pool = Soup()
    pool.planes = wp.array(np.array(coefficients, dtype=Plane.numpy_dtype()), dtype=Plane, device=device)
    pool.edges = wp.array([2, 5, 3, 4, -5, 3, 2], dtype=int, device=device)
    rows = [(1, 0, 4, 0), (-1, 4, 3, 1)]
    pool.rings = wp.array(np.array(rows, dtype=Ring.numpy_dtype()), dtype=Ring, device=device)
    attrs = data(2, device)
    attrs.original_edges = wp.array([[2, 3, 4]] * 2, dtype=wp.vec3i, device=device)
    attrs.corners = wp.array([[[0, 0, 0], [3, 0, 0], [0, 3, 0]]] * 2, dtype=wp.vec3i, device=device)
    attrs.uv = wp.array([[[0, 0], [1, 0], [0, 1]], [[1, 0], [2, 0], [1, 1]]], dtype=wp.vec2d, device=device)
    attrs.material = wp.array([17, 31], dtype=int, device=device)
    return Mesh(pool, attrs, None)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def test_reversed_seam(device):
    """Preserve unit weights, source seams and opposite orientations through a rational cut."""
    result = _cut_triangle(device)
    weights, uv, material = interpolate(result)
    expected = np.array([[9, 0, 0], [7, 2, 0], [0, 2, 7], [0, 0, 9], [7, 2, 0], [0, 2, 7], [0, 9, 0]]) / 9
    np.testing.assert_allclose(weights.numpy(), expected)
    np.testing.assert_allclose(weights.numpy().sum(axis=1), 1)
    np.testing.assert_array_equal(material.numpy(), [17] * 4 + [31] * 3)
    expected_uv = expected[:, 1:].copy()
    expected_uv[4:, 0] += 1
    np.testing.assert_allclose(uv.numpy(), expected_uv)
    result.frame = Frame(origin=(1.0, -2.0, 5.0), length=6.0, bits=2)
    positions, triangles, texcoords, materials = export(result)
    np.testing.assert_allclose(positions.numpy(), np.c_[expected[:, 1:] * 6, np.zeros(7)] + [1, -2, 5])
    np.testing.assert_array_equal(triangles.numpy(), [[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(texcoords.numpy(), expected_uv)
    np.testing.assert_array_equal(materials.numpy(), [17, 17, 31])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def test_original_corners(device):
    """Recover the original positions, corner UVs and face materials on a tetrahedron."""
    m = (1 << 26) - 1
    v = np.array([[0, 0, 0], [m, 0, 0], [0, m, 0], [0, 0, m]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    uv = np.arange(24).reshape(4, 3, 2) / 8
    mesh = import_triangles(v, f, device=device, uv=uv, material=[1, 2, 3, 4])
    positions, triangles, texcoords, materials = export(mesh)
    np.testing.assert_array_equal(positions.numpy()[triangles.numpy()], v[f])
    np.testing.assert_array_equal(texcoords.numpy().reshape(4, 3, 2), uv)
    np.testing.assert_array_equal(materials.numpy(), [1, 2, 3, 4])
