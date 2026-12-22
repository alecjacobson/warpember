"""Test reference algebra, manifests and frozen geometry without a backend."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from cases.fixtures import beams, caps, integration, scenes, verify_manifest
from tests.analytic import cap_boundary, check_beams, check_caps
from tests.oracle import closed, compare, reference, require, select, split, volume


def snapshot():
    """Freeze several full rational overlays, independent of solver tessellation."""
    output = {}
    for name, meshes, volumes in scenes():
        if name not in {"notch", "sliver", "fig23-4-diag1", "fig24-2"}:
            continue
        pieces = reference(meshes)
        output[name] = {
            "volumes": {op: str(v) for op, v in volumes.items()},
            "patches": [[p.support, p.vertices, p.front, p.back] for p in pieces],
        }
    return json.loads(json.dumps(output))


def test_manifest_and_golden():
    """Reproduce frozen input streams, exact reference cells and side pairs."""
    root = Path(__file__).parent
    verify_manifest(root.parent / "cases/index.jsonl")
    expected = json.loads((root / "golden/patches.json").read_text())
    require(snapshot() == expected, "Reference cells differ from frozen golden data")


def test_reference_volumes():
    """Check the underived volume formulas with exact ray-labelled overlays."""
    selectors = {
        "union": any,
        "intersection": all,
        "difference": lambda w: w[0] != 0 and w[1] == 0,
        "reverse_difference": lambda w: w[1] != 0 and w[0] == 0,
    }
    for name, meshes, volumes in scenes():
        if name.startswith(("fig24", "fig25")):
            continue
        arrangement = reference(meshes)
        for op, expected in volumes.items():
            result = select(arrangement, selectors[op])
            closed(result)
            require(volume(result) == expected, f"{name} {op} volume differs")


def test_analytic_fixtures():
    """Cross-check a small beam grid and the independent 80-sided cap extrusion."""
    check_beams(select(reference(beams(2)), all), 2)
    expected = cap_boundary(caps())
    check_caps(expected, caps())
    require(len(expected) == 82, "Expected 80 side walls and two caps")


def test_overlay():
    """Detect missing facets, bad labels, double sheets and wrong orientation."""
    pieces = select(reference(integration()), all)
    first, *rest = pieces
    compare([first.reverse(), *rest], pieces)
    with pytest.raises(AssertionError, match="coverage"):
        compare([first.reverse(), *rest], pieces, oriented=True)
    with pytest.raises(AssertionError, match="coverage"):
        compare([replace(first, front=first.back), *rest], pieces)
    with pytest.raises(AssertionError, match="Duplicate"):
        compare([first.reverse(), *pieces], pieces)
    with pytest.raises(AssertionError, match="missing"):
        compare(rest, pieces)
    with pytest.raises(AssertionError, match="imbalance"):
        closed(rest)


def test_rational_split():
    """Check both halves of a rational cut and reject spurious zero-area faces."""
    square = ((0, 0, 0, 1), (2, 0, 0, 1), (2, 2, 0, 1), (0, 2, 0, 1))
    for plane, count in [((1, -1, 0, 0), 0), ((1, -3, 0, 0), 1), ((3, 0, 0, -2), 2), ((0, 0, 1, 0), 0)]:
        left, right = split(square, plane)
        require(len(set(left + right) - set(square)) == count, "Wrong number of new vertices")
        if plane[2]:
            require(left == square and not right, "Coplanar input must stay on the left")
        else:
            require(len(left) >= 3 and len(right) >= 3, "Missing polygon half")
    left, _ = split(square, (3, 0, 0, -2))
    require(max(Fraction(x, w) for x, _, _, w in left) == Fraction(2, 3), "Rounded intersection")
