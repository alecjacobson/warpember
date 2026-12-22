"""Unbounded, offline reference geometry with no solver imports.

Vertices are reduced homogeneous integer tuples (x, y, z, w) with w > 0.
The reference overlays every supporting plane on the original triangles.
For an interior rational point in each piece it enumerates integer ray
directions until every intersection is unambiguous. It never follows the
solver's BSP, partition order, references, witnesses or trace paths.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, count
from math import gcd


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def direction(a, b):
    return (b[0] * a[3] - a[0] * b[3], b[1] * a[3] - a[1] * b[3], b[2] * a[3] - a[2] * b[3])


def negate(p):
    return (-p[0], -p[1], -p[2], -p[3])


def reduce4(p):
    g = gcd(*p)
    if g == 0:
        raise ValueError("Zero homogeneous vector")
    return (p[0] // g, p[1] // g, p[2] // g, p[3] // g)


def canonical(p):
    return p if p > (0, 0, 0, 0) else negate(p)


def evaluate(p, v):
    return dot(p, v) + p[3] * v[3]


def through(normal, point):
    """Build an oriented plane through a finite point."""
    return reduce4((normal[0] * point[3], normal[1] * point[3], normal[2] * point[3], -dot(normal, point)))


def bounds(vertices, plane):
    """Recover clip planes geometrically, orthogonal to the polygon plane."""
    return tuple(through(cross(direction(a, b), plane), a) for a, b in zip(vertices, vertices[1:] + vertices[:1]))


def meet(p, q, r):
    """Solve an unbounded triple by vector products."""
    u, v, w = cross(q, r), cross(r, p), cross(p, q)
    denominator = dot(p, u)
    if not denominator:
        raise ValueError("Singular ring corner")
    numerators = tuple(-p[3] * u[k] - q[3] * v[k] - r[3] * w[k] for k in range(3))
    h = (*numerators, denominator)
    return reduce4(h if denominator > 0 else negate(h))


def split(polygon, plane):
    """Clip a convex polygon to both half spaces by exact Cartesian interpolation."""
    values = [evaluate(plane, vertex) for vertex in polygon]
    if max(values) <= 0:
        return polygon, ()
    if min(values) >= 0:
        return (), polygon
    inside, outside = [], []
    for i, b in enumerate(polygon):
        a = polygon[i - 1]
        da, db = values[i - 1], values[i]
        if da * db < 0:
            # Linearity gives a homogeneous point proportional to da*b - db*a.
            h = tuple(da * b[k] - db * a[k] for k in range(4))
            hit = reduce4(h if da > 0 else negate(h))
            inside.append(hit)
            outside.append(hit)
        if db <= 0:
            inside.append(b)
        if db >= 0:
            outside.append(b)
    return tuple(inside), tuple(outside)


@dataclass(frozen=True)
class Patch:
    support: tuple
    vertices: tuple
    front: tuple
    back: tuple

    def reverse(self):
        return Patch(negate(self.support), self.vertices[::-1], self.back, self.front)


def decode(arrays):
    """Reconstruct and verify exact rings from a downloaded Warp result."""
    planes = []
    for row in arrays["planes"]:
        a, b, c, lo, mid, hi = map(int, row)
        d = lo + (mid << 32) + ((hi & 0x7FFFFFFF) << 64)
        require(0 < max(abs(a), abs(b), abs(c)) < 1 << 54 and d < 1 << 82, f"Invalid plane {row}")
        planes.append(reduce4((a, b, c, -d if hi >> 31 else d)))

    def plane(index):
        index = int(index)
        require(0 < abs(index) <= len(planes), f"Invalid plane reference {index}")
        p = planes[abs(index) - 1]
        return p if index > 0 else negate(p)

    offsets = list(map(int, arrays["offsets"]))
    require(len(offsets) == len(arrays["support"]) + 1 and offsets[0] == 0, "Invalid ring offset header")
    require(offsets[-1] == len(arrays["edges"]), "Invalid ring offset sentinel")
    patches = []
    for i, support in enumerate(arrays["support"]):
        s = plane(support)
        require(offsets[i] + 3 <= offsets[i + 1], f"Invalid edge count at ring {i}")
        edges = tuple(map(plane, arrays["edges"][offsets[i] : offsets[i + 1]]))
        vertices = tuple(meet(s, edges[j - 1], edge) for j, edge in enumerate(edges))
        for j, v in enumerate(vertices):
            for k, edge in enumerate(edges):
                value = evaluate(edge, v)
                incident = k == j or (k + 1) % len(edges) == j
                if value != 0 if incident else value >= 0:
                    raise AssertionError(f"Nonconvex or redundant ring {i}, vertex {j}, edge {k}, value {value}")
        winding = dot(s, cross(direction(vertices[0], vertices[1]), direction(vertices[0], vertices[2])))
        require(winding > 0, f"Reversed vertex order at ring {i}")
        patches.append(Patch(s, vertices, tuple(map(int, arrays["front"][i])), tuple(map(int, arrays["back"][i]))))
    return patches


def triangles(meshes, jumps=None):
    """Collect unbounded triangle equations directly from the raw test input."""
    if jumps is None:
        jumps = [[int(i == j) for j in range(len(meshes))] for i in range(len(meshes))]
    if len(jumps) != len(meshes):
        raise ValueError("Expected one jump vector per mesh")
    result = []
    for (vertices, faces), jump in zip(meshes, jumps):
        points = [(*map(int, v), 1) for v in vertices]
        for face in faces:
            a, b, c = polygon = tuple(points[i] for i in face)
            p = through(cross(direction(a, b), direction(a, c)), a)
            result.append((p, bounds(polygon, p), polygon, tuple(map(int, jump))))
    return result


def labels(point, support, faces):
    """Try rays on a moment curve from a strict interior point into the front.

    A plane through the ray origin excludes at most two parameters unless the
    constraint is identically zero. Reject parallel rays and boundary hits.
    """
    width = len(faces[0][3])
    for t in count(1):
        ray = (1, t, t * t)
        orientation = dot(ray, support)
        if orientation == 0:
            continue
        if orientation < 0:
            ray = tuple(-x for x in ray)
        front, delta = [0] * width, [0] * width
        for plane, edges, _, jump in faces:
            slope = dot(plane, ray)
            if slope == 0:
                break
            value = evaluate(plane, point)
            if value * slope > 0:
                continue
            sign = 1 if slope > 0 else -1
            if value:
                hit = (
                    sign * (point[0] * slope - value * ray[0]),
                    sign * (point[1] * slope - value * ray[1]),
                    sign * (point[2] * slope - value * ray[2]),
                    point[3] * abs(slope),
                )
            else:
                hit = point
            tests = tuple(evaluate(edge, hit) for edge in edges)
            if max(tests) > 0:
                continue
            if 0 in tests:
                if not value:
                    raise AssertionError("Witness on a face edge")
                break
            if not value and canonical(plane) != canonical(support):
                raise AssertionError("Witness on a transverse support")
            accumulator = front if value else delta
            for j, d in enumerate(jump):
                accumulator[j] += d * sign
        else:
            return tuple(front), tuple(a + b for a, b in zip(front, delta))


def witness(vertices):
    """Return a strict convex combination with weights proportional to w."""
    return tuple(map(sum, zip(*vertices)))


def reference(meshes, jumps=None):
    """Overpartition every source plane, merge coincident cells and label both sides."""
    faces = triangles(meshes, jumps)
    groups = defaultdict(list)
    for plane, edges, polygon, _ in faces:
        groups[canonical(plane)].append((plane, edges, polygon))
    result = []
    for key, group in groups.items():
        cutters = set(groups) - {key}
        cutters.update(canonical(edge) for _, edges, _ in group for edge in edges)
        cutters = sorted(cutters)
        seen = set()
        for plane, _, polygon in group:
            cells = [polygon]
            for cutter in cutters:
                cells = [piece for cell in cells for piece in split(cell, cutter) if piece]
            for cell in cells:
                region = tuple(sorted(cell))
                if region in seen:
                    continue
                seen.add(region)
                front, back = labels(witness(cell), plane, faces)
                result.append(Patch(plane, cell, front, back))
    return result


def select(patches, indicator):
    """Select the material boundary with the exterior facing forward."""
    result = []
    for patch in patches:
        front, back = indicator(patch.front), indicator(patch.back)
        if front != back:
            result.append(patch.reverse() if front else patch)
    return result


def volume(patches):
    """Sum signed tetrahedral volumes as one rational number."""
    total = Fraction()
    for patch in patches:
        a = patch.vertices[0]
        for b, c in zip(patch.vertices[1:], patch.vertices[2:]):
            total += Fraction(dot(a, cross(b, c)), a[3] * b[3] * c[3])
    return total / 6


def axial_area(patches):
    """Sum areas on axis-parallel planes exactly."""
    total = Fraction()
    for patch in patches:
        require(sum(u != 0 for u in patch.support[:3]) == 1, "Expected axis-parallel patch")
        a = patch.vertices[0]
        for b, c in zip(patch.vertices[1:], patch.vertices[2:]):
            total += Fraction(sum(map(abs, cross(direction(a, b), direction(a, c)))), a[3] ** 2 * b[3] * c[3])
    return total / 2


def closed(patches):
    """Verify a selected unit-jump boundary, including lines with T-junctions.

    On each exact supporting line, signed multiplicity is piecewise constant.
    It vanishes off the bounded soup. Vanishing jumps at all endpoints then
    prove cancellation on every elementary interval.
    """
    balance = Counter()
    for patch in patches:
        vertices = patch.vertices
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            r = direction(a, b)
            scale = gcd(*r) * (1 if r > (0, 0, 0) else -1)
            axis = tuple(x // scale for x in r)
            line = axis, reduce4((*cross(a, axis), a[3]))
            balance[line, a] += 1
            balance[line, b] -= 1
    for key, value in balance.items():
        if value:
            raise AssertionError(f"Boundary imbalance {value} at {key}")


def _subtract(subject, planes):
    remainder = subject
    for plane in planes:
        remainder, outside = split(remainder, plane)
        if outside:
            yield outside
        if not remainder:
            break


def _group(patches, oriented):
    groups = defaultdict(list)
    by_plane = defaultdict(list)
    for patch in patches:
        key = canonical(patch.support)
        if not oriented and key != patch.support:
            patch = patch.reverse()
        entry = patch.vertices, bounds(patch.vertices, patch.support)
        groups[patch.support, patch.front, patch.back].append(entry)
        by_plane[key].append(entry)
    # This test ignores labels and orientation so extra opposite sheets cannot
    # hide behind a zero contribution to volume.
    for key, entries in by_plane.items():
        for (subject, _), (_, planes) in combinations(entries, 2):
            for plane in planes:
                subject, _ = split(subject, plane)
                if not subject:
                    break
            if subject:
                raise AssertionError(f"Duplicate interiors on {key} at {subject}")
    return groups


def compare(candidate, expected, oriented=False):
    """Reject duplicate coverage and subtract like-labelled pieces both ways.

    Set oriented=True for material boundaries. For arrangements either support
    sign is valid when accompanied by the corresponding front/back swap.
    """
    a, b = _group(candidate, oriented), _group(expected, oriented)
    for first, second, label in [(a, b, "excess"), (b, a, "missing")]:
        for key, entries in first.items():
            clippers = second.get(key, [])
            for subject, _ in entries:
                pieces = [subject]
                for _, planes in clippers:
                    pieces = [v for piece in pieces for v in _subtract(piece, planes)]
                    if not pieces:
                        break
                if pieces:
                    raise AssertionError(f"{label} coverage on {key} at {pieces[0]}")
