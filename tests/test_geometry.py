"""Compare full Warp arrangements and oriented selections with rational overlays."""

import os
from fractions import Fraction

import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import PANELS, beams, box, coplanar, integration, nested, reverse, sliver, soup, tetrahedron
from tests.analytic import check_beams
from tests.oracle import axial_area, closed, compare, decode, reference, require, select, volume
from tests.random_scenes import bind_inputs


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def checked(result, expected, oriented=False):
    """Verify all regular points of a successful solver output."""
    require(result.status == ew.Status.OK, f"Unexpected status {result.status}")
    actual = decode(result.numpy())
    compare(actual, expected, oriented=oriented)
    if oriented:
        closed(actual)
    return actual


def difference(w):
    return w[0] != 0 and not any(w[1:])


@pytest.mark.parametrize("forced", [False, True])
def test_notch(device, forced):
    """Preserve the four volumes, reversed wall labels and cutter provenance."""
    cfg = ew.Config(max_depth=0, force_replay=forced, scratch=8 if forced else 64)
    meshes = integration()
    expected = reference(meshes)
    data = bind_inputs(meshes, None, device)
    arranged = ew.arrange(data, config=cfg)
    actual = checked(arranged, expected)
    if forced:
        require(arranged.stats["retries"] >= 2, "Expected at least two scratch size classes to overflow")
    walls = [patch for patch in actual if patch.support == (-1, 0, 0, 2)]
    require(walls and all(p.front == (1, 0) and p.back == (1, 1) for p in walls), "Incorrect cutter side pairs")
    for op, predicate, target in [(ew.UNION, any, 72), (ew.INTERSECTION, all, 8), (ew.DIFFERENCE, difference, 56)]:
        result = ew.select(arranged, indicator=op)
        pieces = checked(result, select(expected, predicate), oriented=True)
        require(volume(pieces) == target, f"Volume differs for {op}")
        if op == ew.DIFFERENCE:
            arrays = result.numpy()
            matches = [i for i, p in enumerate(pieces) if p.support == (1, 0, 0, -2)]
            require(matches, "Missing reversed wall")
            for i in matches:
                p = pieces[i]
                require(p.front == (1, 1) and p.back == (1, 0), "Missing swapped side counts")
                require(arrays["source"][i] == 1 and arrays["flip"][i] == 1, "Lost cutter provenance")
    swapped = bind_inputs(meshes[::-1], None, device)
    pieces = checked(
        ew.boolean(swapped, indicator=ew.DIFFERENCE, config=cfg), select(reference(meshes[::-1]), difference), True
    )
    require(volume(pieces) == 8, "B minus A volume differs")


def test_explicit_capacity(device):
    """Fail before publishing any mesh when a single owner exceeds the arena."""
    data = bind_inputs(integration(), None, device)
    with pytest.raises(ew.GeometryError) as error:
        ew.arrange(data, config=ew.Config(scratch=4, arena_words=8, max_depth=0))
    require(error.value.status == ew.Status.CAPACITY, "Wrong status for an exhausted owner arena")


@pytest.mark.parametrize("fast", [False, True])
def test_subgrid_sliver(device, fast):
    """Keep a sub-grid triangular cap and its exact volume on both trace paths."""
    m = 1 << 24
    meshes = sliver(m)
    cfg = ew.Config(max_depth=0, fast_trace=fast)
    expected = reference(meshes)
    arranged = ew.arrange(bind_inputs(meshes, None, device), config=cfg)
    checked(arranged, expected)
    result = ew.select(arranged, indicator=ew.INTERSECTION)
    pieces = checked(result, select(expected, all), True)
    if not fast:
        require(arranged.stats["rescues"] == arranged.stats["cells"], "Missing exact corner-ray attempts")
    top = [p for p in pieces if p.support == (0, 0, 1, -m)]
    require(top and all(p.front == (0, 1) and p.back == (1, 1) for p in top), "Wrong sliver side counts")
    require(axial_area(top) == Fraction(1, 2 * m * m), "Wrong sliver cap area")
    require(volume(pieces) == (Fraction(8, (m + 1) ** 2) - Fraction(1, m * m)) / 6, "Wrong sliver volume")


@pytest.mark.parametrize("cavity", [False, True])
def test_nested(device, cavity):
    """Distinguish a doubled winding count from a cavity under a shell reversal."""
    meshes = nested(cavity)
    expected = reference(meshes)
    data = bind_inputs(meshes, None, device)
    arranged = ew.arrange(data, config=ew.Config(max_depth=0))
    pieces = checked(arranged, expected)
    values = {w[0] for p in pieces for w in (p.front, p.back)}
    require(values == ({0, 1} if cavity else {0, 1, 2}), "Wrong nested winding numbers")
    result = ew.select(arranged, indicator=ew.DIFFERENCE)
    boundary = checked(result, select(expected, difference), True)
    require(volume(boundary) == (316 if cavity else 332), "Nested difference volume differs")


def test_coincident_permutations(device):
    """Resolve overlapping triangles once under two orderings of source faces."""

    def wedge(x, y):
        return tetrahedron([(x, y, 0), (x + 6, y, 0), (x, y + 6, 0), (x, y, 6)])

    a, b1, b2 = wedge(1, 1), wedge(2, 0), wedge(0, 2)
    expected = reference([b1, a, b2], [[0, 1], [1, 0], [0, 1]])
    for meshes, jumps in [([b1, a, b2], [[0, 1], [1, 0], [0, 1]]), ([a, b2, b1], [[1, 0], [0, 1], [0, 1]])]:
        arranged = ew.arrange(bind_inputs(meshes, jumps, device), config=ew.Config(max_depth=0))
        pieces = checked(arranged, expected)
        require(any((1, 2) in (p.front, p.back) for p in pieces), "Missing triple coverage")
        checked(ew.select(arranged, indicator=ew.DIFFERENCE), select(expected, difference), True)


def test_cancellation_and_identities(device):
    """Retain a canceled sheet in arrangements and check coincident Boolean identities."""
    a, b = box((0, 0, 0), (4, 4, 4)), box((0, 0, 0), (4, 4, 4), True)
    cfg = ew.Config(max_depth=0)
    meshes = [soup([a, reverse(b)])]
    arranged = ew.arrange(bind_inputs(meshes, None, device), config=cfg)
    pieces = checked(arranged, reference(meshes))
    require(pieces and all(p.front == p.back == (0,) for p in pieces), "Lost a zero-net sheet")
    require(ew.select(arranged).n == 0, "Exposed a canceled sheet")
    data = bind_inputs([a, b], None, device)
    expected = reference([a, b])
    for op in (ew.UNION, ew.INTERSECTION):
        checked(ew.boolean(data, indicator=op, config=cfg), select(expected, all), True)
    for op in (ew.DIFFERENCE, ew.XOR):
        require(ew.boolean(data, indicator=op, config=cfg).n == 0, f"Expected empty output for {op}")


@pytest.mark.parametrize("alternate", [False, True])
def test_degeneracies(device, alternate):
    """Verify all six Figure 23 volumes, wall orientations and alternate diagonals."""
    for i, (_, _, op, target) in enumerate(PANELS, 1):
        meshes = coplanar(i, alternate)
        expected = reference(meshes)
        data = bind_inputs(meshes, None, device)
        predicate = {"union": any, "intersection": all, "difference": difference}[op]
        selected = ew.boolean(data, indicator=getattr(ew, op.upper()), config=ew.Config(max_depth=0))
        pieces = checked(selected, select(expected, predicate), True)
        require(volume(pieces) == target, f"Figure 23 panel {i} has incorrect volume")


def test_beam_grid(device):
    """Verify exact orientation, area, volume and nonoverlap in the four-cube grid."""
    data = bind_inputs(beams(2), None, device)
    result = ew.boolean(data, indicator=ew.INTERSECTION, config=ew.Config(max_depth=0))
    check_beams(decode(result.numpy()), 2)


def test_weighted_layers(device):
    """Select four nested layers from crossing shells, preserving signed winding."""
    a = box((0, 0, 0), (6, 6, 6))
    b = box((2, 1, 1), (7, 5, 5))
    meshes = [a, b, reverse(box((3, 2, 2), (4, 4, 4)))]
    jumps = [[2], [2], [1]]
    expected = reference(meshes, jumps)
    data = bind_inputs(meshes, jumps, device)
    arranged = ew.arrange(data, config=ew.Config(max_depth=0))
    checked(arranged, expected)
    layers = ew.select_layers(arranged, [1, 2, 3, 4])
    require(len(layers) == 4, "Missing level")
    previous = None
    for level, result in enumerate(layers, 1):
        pieces = checked(result, select(expected, lambda w, k=level: w[0] >= k), True)
        require(volume(pieces) > 0, "Empty level")
        if previous is not None:
            outside = ew.boolean(ew.bind([result, previous]), indicator=ew.DIFFERENCE, config=ew.Config(max_depth=0))
            require(outside.n == 0, "Layers are not nested")
        previous = result
