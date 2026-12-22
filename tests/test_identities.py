"""Check Boolean algebra on non-coincident inputs and iterated exact rational rings."""

import os
from dataclasses import replace

import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, tetrahedron
from tests.oracle import closed, compare, decode, reference, select


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def material(mesh):
    """Discard scene-relative labels after checking the oriented boundary."""
    patches = decode(mesh.numpy())
    closed(patches)
    return [replace(p, front=(), back=()) for p in patches]


def test_boolean_algebra(device):
    """Commute the input order and verify both De Morgan laws inside a fixed universe."""
    meshes = [
        tetrahedron([(0, 0, 0), (5, 0, 0), (0, 5, 0), (0, 0, 5)]),
        tetrahedron([(2, -1, 1), (7, 1, 0), (1, 4, 1), (1, 0, 5)]),
    ]
    expected = reference(meshes)
    a, b = [ew.import_triangles(*mesh, source=i, device=device) for i, mesh in enumerate(meshes)]
    universe = ew.import_triangles(*box((-2, -2, -2), (8, 8, 8)), source=2, device=device)

    def combine(x, y, op):
        return ew.boolean(ew.bind([x, y]), op, ew.Config(max_depth=3, threshold=6))

    def complement(x):
        return combine(universe, x, ew.DIFFERENCE)

    not_a, not_b = complement(a), complement(b)
    for op, dual, predicate in [(ew.UNION, ew.INTERSECTION, any), (ew.INTERSECTION, ew.UNION, all)]:
        original = combine(a, b, op)
        target = select(expected, predicate)
        compare(decode(original.numpy()), target, oriented=True)
        swapped = decode(combine(b, a, op).numpy())
        compare([replace(p, front=p.front[::-1], back=p.back[::-1]) for p in swapped], target, oriented=True)
        compare(material(complement(original)), material(combine(not_a, not_b, dual)), oriented=True)
