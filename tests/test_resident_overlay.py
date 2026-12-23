"""Test exact labelled boundary comparisons on valid closed chains."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from bench.resident_check import compare_device
from cases.fixtures import box, reverse, soup
from tests.overlay import compare_packed


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def _solid(shape, device, scale=1, change_label=False):
    v, f = shape
    data = ew.import_triangles(v, f, device=device).numpy()
    data["front"] = np.zeros((len(f), 2), dtype=int)
    data["back"] = np.tile([1, 0], (len(f), 1))
    if change_label:
        data["back"][0, 0] = -1
    # Small box offsets have a single magnitude word in column 3.
    data["planes"][:, :4] *= scale
    return ew.import_exact(**data, device=device)


def test_oriented_overlay(device):
    """Accept different diagonals and a T-junction, then reject changed support, labels or multiplicity."""
    shape = box((0, 0, 0), (4, 4, 4))
    first = _solid(shape, device)
    vertices, faces = box((0, 0, 0), (4, 4, 4), alternate=True)
    a, b, c = faces[0]
    mid = len(vertices)
    vertices = np.vstack([vertices, (vertices[a] + vertices[b]) // 2])
    faces = np.vstack([faces[1:], [a, mid, c], [mid, b, c]])
    split = _solid((vertices, faces), device, scale=3)
    np.testing.assert_equal(compare_device(first, split), compare_packed(first.numpy(), split.numpy()))
    for bad in (
        _solid(box((0, 0, 0), (4, 4, 5)), device),
        _solid(reverse(shape), device),
        _solid(soup([shape, shape]), device),
        _solid(shape, device, change_label=True),
    ):
        with pytest.raises(AssertionError, match="overlay differs"):
            compare_device(first, bad)
        with pytest.raises(AssertionError, match="coverage differs"):
            compare_packed(first.numpy(), bad.numpy())
