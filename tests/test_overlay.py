"""Check coverage equality independently of tessellation and native edge length."""

import numpy as np
import pytest
import warp as wp

from tests.oracle import require
from tests.overlay import compare_packed


def square(rings):
    """Pack exact directed cycles on z = 0, including diagonal and transverse cuts."""
    planes = [
        (0, 0, 1, 0),
        (0, -1, 0, 0),
        (1, 0, 0, -2),
        (0, 1, 0, -2),
        (-1, 0, 0, 0),
        (-1, 1, 0, 0),
        (1, 1, 0, -2),
    ]
    return {
        "planes": [(x, y, z, abs(d), 0, int(d < 0) << 31) for x, y, z, d in planes],
        "support": [1] * len(rings),
        "offsets": np.cumsum([0, *map(len, rings)]),
        "edges": [i for ring in rings for i in ring],
        "front": [(0,)] * len(rings),
        "back": [(1,)] * len(rings),
    }


def test_overlay_equivalence():
    """Match one quad to three triangles meeting at a diagonal T-junction."""
    quad = square([[2, 3, 4, 5]])
    split = square([[2, 7, 6], [3, 6, -7], [-6, 4, 5]])
    report = compare_packed(quad, split)
    require(report["rings"] == [1, 3] and report["residual_events"] == 0, "Unequal packed overlay")
    compare_packed(split, quad)
    compare_packed(square([]), square([]))


def test_overlay_disagreement():
    """Reject a duplicate, a hole, a wrong label and simultaneous orientation and label reversal."""
    quad = square([[2, 3, 4, 5]])
    lower = [2, 3, 6]
    upper = [-6, 4, 5]
    for altered in [
        square([lower, upper, lower]),
        square([lower]),
        square([lower, lower]),
        dict(square([lower, upper]), back=[(1,), (2,)]),
        dict(square([[5, 4, 3, 2]]), support=[-1], front=[(1,)], back=[(0,)]),
    ]:
        with pytest.raises(AssertionError, match="Oriented coverage"):
            compare_packed(quad, altered)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def test_untrusted_selection(device):
    """Reject an open chain selected by externally supplied side labels."""
    import ember_warp as ew

    patch = ew.import_exact(**square([[2, 3, 4, 5]]), solid=False, device=device)
    with pytest.raises(ew.GeometryError, match="UNVERIFIED_PWN"):
        ew.select(patch)
    with pytest.raises(ew.GeometryError, match="UNVERIFIED_PWN"):
        ew.select_layers(patch, [2, 1])
    np.testing.assert_equal(ew.select(patch, ew.at_least(2)).n, 0)
