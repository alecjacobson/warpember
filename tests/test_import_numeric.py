"""Check numeric descriptors before narrowing to the real FP64 buffer format."""

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("kind", ["complex", "overflow"])
def test_uv_narrowing(exact, kind):
    """Reject imaginary UV components and finite inputs that overflow binary64."""
    vertices, faces = box((0, 0, 0), (1, 1, 1))
    shape = (len(faces), 3, 2)
    if kind == "complex":
        uv = np.full(shape, 1 + 2j)
    else:
        largest = np.finfo(np.longdouble).max
        if largest <= np.finfo(np.float64).max:
            pytest.skip("This platform has no wider floating-point exponent range")
        uv = np.full(shape, largest, dtype=np.longdouble)
    if exact:
        arrays = ew.import_triangles(vertices, faces).numpy()
        arrays["uv"] = uv
        with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
            ew.import_exact(**arrays)
    else:
        with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
            ew.import_triangles(vertices, faces, uv=uv)


@pytest.mark.parametrize("empty", [False, True])
def test_transform_validation(empty):
    """Reject complex transforms and check a nonfinite transform even for zero vertices."""
    if empty:
        vertices = np.empty((0, 3))
        faces = np.empty((0, 3), dtype=int)
        transform = np.full((3, 4), np.nan)
    else:
        vertices, faces = box((0, 0, 0), (1, 1, 1))
        transform = np.eye(3, 4, dtype=complex) * (1 + 2j)
    frame = ew.make_frame([[0, 0, 0], [1, 1, 1]])
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        ew.import_triangles(vertices, faces, frame=frame, transform=transform)


@pytest.mark.parametrize("field", ["bounds", "origin", "length"])
def test_frame_validation(field):
    """Reject complex frame descriptors before casting could erase their imaginary part."""
    bounds = np.array([[0, 0, 0], [1, 1, 1]], dtype=complex) + 1j
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        if field == "bounds":
            ew.make_frame(bounds)
        elif field == "origin":
            ew.Frame(bounds[0], 1, 26)
        else:
            ew.Frame((0, 0, 0), np.complex128(1 + 2j), 26)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def test_extent_validation(device):
    """Reject inverted, empty and unrepresentable frames and preserve the maximal axis."""
    lo = [-13, -15, -2]
    hi = [14, -14, 7]
    bounds = [lo, hi]
    expected = ew.Frame(tuple(lo), 27, 19)
    np.testing.assert_equal(ew.make_frame(bounds, 19, device=device), expected)
    np.testing.assert_equal(ew.joint_frame([(bounds, None)], device=device, bits=19), expected)
    for malformed in ([lo, lo], [lo, [14, -16, 7]], [[-1e308] * 3, [1e308] * 3]):
        with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
            ew.make_frame(malformed, device=device)
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        ew.joint_frame([], device=device)
    with pytest.raises(ew.GeometryError, match="INVALID_INPUT"):
        ew.import_triangles(0, np.empty((0, 3), dtype=int), device=device)
    empty = ew.import_triangles(np.empty((0, 3), dtype=int), np.empty((0, 3), dtype=int), device=device)
    np.testing.assert_equal(ew.verify(empty), ew.Status.OK)
