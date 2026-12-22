"""Build the integer scenes in the verification manifest.

All coordinates here are fixture data. No predicate or classification in the
solver uses these generators or their expected results.
"""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def box(lo, hi, alternate=False):
    """Return an outward triangulated box, optionally changing all six diagonals."""
    vertices = [[(hi if i & (1 << k) else lo)[k] for k in range(3)] for i in range(8)]
    faces = []
    for quad in [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]:
        if alternate:
            quad = (*quad[1:], quad[0])
        a, b, c, d = quad
        faces.extend(((a, b, c), (a, c, d)))
    return np.asarray(vertices, dtype=np.int32), np.asarray(faces, dtype=np.int32)


def tetrahedron(vertices):
    """Orient a nondegenerate tetrahedron outward using exact Python integers."""
    a, b, c, d = [[int(v) for v in vertex] for vertex in vertices]
    x, y, z = [[u[k] - a[k] for k in range(3)] for u in (b, c, d)]
    determinant = sum(x[i] * (y[(i + 1) % 3] * z[i - 1] - z[(i + 1) % 3] * y[i - 1]) for i in range(3))
    if not determinant:
        raise ValueError("Tetrahedron must have nonzero volume")
    faces = np.asarray([(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)], dtype=np.int32)
    if determinant < 0:
        faces = faces[:, ::-1].copy()
    return np.asarray(vertices, dtype=np.int32), faces


def reverse(mesh):
    """Invert every triangle in a fixture."""
    vertices, faces = mesh
    return vertices, faces[:, ::-1].copy()


def soup(meshes):
    """Concatenate triangle soups, preserving input order."""
    vertices, faces = [], []
    offset = 0
    for points, triangles in meshes:
        vertices.append(points)
        faces.append(triangles + offset)
        offset += len(points)
    return np.concatenate(vertices), np.concatenate(faces)


def integration():
    """Construct the notched-box example."""
    return [box((0, 0, 0), (4, 4, 4)), box((2, 1, 1), (6, 3, 3))]


def sliver(m=1 << 24):
    """Construct the thin tetrahedral intersection with no integer interior ray."""
    return [
        tetrahedron([(0, 0, m), (1, 0, m), (0, 1, m), (0, 0, m - 1)]),
        tetrahedron([(0, 0, m + 1), (1, 0, 1), (0, 1, 1), (0, 0, 1)]),
    ]


def nested(cavity=False):
    """Cross two nested shells with one transverse block."""
    inner = box((2, 2, 2), (6, 6, 6))
    if cavity:
        inner = reverse(inner)
    return [soup([box((0, 0, 0), (8, 8, 8)), inner]), box((3, 1, 1), (9, 7, 7))]


PANELS = [
    ((0, 0, 4), (2, 2, 6), "difference", 208),
    ((-1, 0, 0), (1, 2, 2), "difference", 212),
    ((2, 2, 0), (4, 4, 2), "difference", 208),
    ((2, 0, 0), (8, 6, 6), "intersection", 144),
    ((2, 0, 6), (8, 6, 12), "union", 432),
    ((2, 0, 3), (8, 6, 9), "union", 360),
]


def coplanar(panel, alternate=False):
    """Return one numbered Figure 23 reconstruction (1 through 6)."""
    if not 1 <= panel <= len(PANELS):
        raise ValueError("Figure 23 panel must be in [1,6]")
    lo, hi, _, _ = PANELS[panel - 1]
    return [box((0, 0, 0), (6, 6, 6)), box(lo, hi, alternate)]


BEAM_COUNTS = [2, 4, 8, 10, 16, 20, 32, 64]


def beams(n):
    """Cross n horizontal and n vertical beams to form n² unit cubes."""
    if n < 1:
        raise ValueError("A positive number of beams is required")
    return [
        soup(box((0, 2 * i, 0), (2 * n - 1, 2 * i + 1, 1)) for i in range(n)),
        soup(box((2 * i, 0, 0), (2 * i + 1, 2 * n - 1, 1)) for i in range(n)),
    ]


# Nearest grid points to 4096 * (cos(j pi/40), sin(j pi/40)), j = 0,...,19.
# Freeze the integer half-edges so different math libraries see identical input.
HALF_EDGES = [
    (4096, 0),
    (4083, 321),
    (4046, 641),
    (3983, 956),
    (3896, 1266),
    (3784, 1567),
    (3650, 1860),
    (3492, 2140),
    (3314, 2408),
    (3115, 2660),
    (2896, 2896),
    (2660, 3115),
    (2408, 3314),
    (2140, 3492),
    (1860, 3650),
    (1567, 3784),
    (1266, 3896),
    (956, 3983),
    (641, 4046),
    (321, 4083),
]


def caps():
    """Return twenty distinct orientations with coincident top and bottom caps."""
    meshes = []
    for a, b in HALF_EDGES:
        vertices, faces = box((-1, -1, -4096), (1, 1, 4096))
        vertices[:, :2] = vertices[:, :2] @ np.asarray([[a, b], [-b, a]], dtype=np.int32)
        meshes.append((vertices, faces))
    return meshes


def digest(meshes):
    """Hash the ordered little-endian signed int32 input streams with lengths."""
    stream = hashlib.sha256()
    for vertices, faces in meshes:
        stream.update(np.asarray([len(vertices), len(faces)], dtype="<i8").tobytes())
        for array in (vertices, faces):
            stream.update(np.asarray(array, dtype="<i4").tobytes())
    return stream.hexdigest()


def scenes():
    """Enumerate the frozen verification cases and rational expected volumes."""
    yield "notch", integration(), {"union": 72, "intersection": 8, "difference": 56, "reverse_difference": 8}
    m = 1 << 24
    yield "sliver", sliver(m), {"intersection": (Fraction(8, (m + 1) ** 2) - Fraction(1, m * m)) / 6}
    for cavity in (False, True):
        yield f"fig03-{'cavity' if cavity else 'solid'}", nested(cavity), {"difference": 316 if cavity else 332}
    for panel, (_, _, operation, volume) in enumerate(PANELS, 1):
        for alternate in (False, True):
            yield f"fig23-{panel}-diag{int(alternate)}", coplanar(panel, alternate), {operation: volume}
    for n in BEAM_COUNTS:
        yield f"fig24-{n}", beams(n), {"intersection": n * n}
    yield "fig25-caps", caps(), {}


def manifest():
    """Describe each generated input independently of the solver."""
    for name, meshes, volumes in scenes():
        yield {
            "case_id": name,
            "input_sha256": digest(meshes),
            "faces": [len(faces) for _, faces in meshes],
            "volumes": {op: str(volume) for op, volume in volumes.items()},
            "fidelity": "reconstructed" if name.startswith("fig") else "design_fixture",
            "original": "unavailable" if name.startswith("fig") else "not_applicable",
        }


def verify_manifest(path="cases/index.jsonl"):
    """Rebuild all fixture streams and fail on any missing, reordered or changed record."""
    rows = [json.loads(row) for row in Path(path).read_text().splitlines()]
    expected = list(manifest())
    if len(expected) != len(rows):
        raise ValueError(f"Expected {len(expected)} records, found {len(rows)}")
    for row, item in zip(rows, expected):
        if row != item:
            raise ValueError(f"Fixture differs from manifest at {item['case_id']}")
    return len(rows)
