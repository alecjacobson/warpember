"""Independent large-fixture expectations without a cubic all-plane overlay."""

from collections import defaultdict

from tests.oracle import Patch, axial_area, bounds, closed, compare, evaluate, reduce4, require, split, volume, witness


def unit_boundary(x, y, n):
    """Construct the six exact quads and side counts on one crossed beam cell."""
    points = tuple((x + (i & 1), y + ((i >> 1) & 1), (i >> 2) & 1, 1) for i in range(8))
    expected = []
    for normal, indices in [
        ((-1, 0, 0, x), (0, 4, 6, 2)),
        ((1, 0, 0, -x - 1), (1, 3, 7, 5)),
        ((0, -1, 0, y), (0, 1, 5, 4)),
        ((0, 1, 0, -y - 1), (2, 6, 7, 3)),
        ((0, 0, -1, 0), (0, 2, 3, 1)),
        ((0, 0, 1, -1), (4, 5, 7, 6)),
    ]:
        a, b, _, d = normal
        # Only the long axis may continue outside a selected cube.
        front = (int(a != 0 and d not in (0, 1 - 2 * n)), int(b != 0 and d not in (0, 1 - 2 * n)))
        expected.append(Patch(normal, tuple(points[i] for i in indices), front, (1, 1)))
    return expected


def check_beams(patches, n):
    """Check all n² cubes independently, rejecting spills and wrong side counts."""
    cubes = defaultdict(list)
    for patch in patches:
        u, v, _, w = witness(patch.vertices)
        # A point on x=2i+1 or y=2j+1 still belongs to that closed cube.
        x, y = 2 * (u // (2 * w)), 2 * (v // (2 * w))
        require(0 <= x < 2 * n and 0 <= y < 2 * n, f"Unexpected cube near {(u, v, w)}")
        cubes[x, y].append(patch)
    require(len(cubes) == n * n, f"Expected {n * n} cubes, found {len(cubes)}")
    for (x, y), pieces in cubes.items():
        compare(pieces, unit_boundary(x, y, n), oriented=True)
        closed(pieces)
    require(volume(patches) == n * n, "Incorrect beams volume")
    require(axial_area(patches) == 6 * n * n, "Incorrect beams surface area")


def cap_boundary(meshes):
    """Intersect the snapped squares in 2D and extrude through their common height."""
    # Use a padded enclosing rectangle to avoid defining the first square
    # specially. Each input footprint is CCW in bottom vertex order 0,1,3,2.
    footprint = ((-8192, -8192, 0, 1), (8192, -8192, 0, 1), (8192, 8192, 0, 1), (-8192, 8192, 0, 1))
    walls = {}
    for i, (vertices, _) in enumerate(meshes):
        points = [tuple(map(int, vertices[k, :2])) for k in [0, 1, 3, 2]]
        for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
            wall = reduce4((v - y, x - u, 0, y * u - x * v))
            walls[wall] = i
            footprint, _ = split(footprint, wall)

    def layer(height):
        return tuple((x, y, w * height, w) for x, y, _, w in footprint)

    lower, upper = layer(-4096), layer(4096)
    exposed = (0,) * len(meshes)
    covered = (1,) * len(meshes)
    result = [Patch((0, 0, -1, -4096), lower[::-1], exposed, covered), Patch((0, 0, 1, -4096), upper, exposed, covered)]
    for i, vertex in enumerate(footprint):
        edge = (footprint[i - 1], vertex)
        (wall,) = [p for p in walls if not evaluate(p, edge[0]) and not evaluate(p, edge[1])]
        front = tuple(int(index != walls[wall]) for index in range(len(meshes)))
        result.append(Patch(wall, (lower[i - 1], lower[i], upper[i], upper[i - 1]), front, covered))
    return result


def check_caps(patches, meshes):
    """Check selected facets and all twenty winding counts at a central cap point."""
    expected = cap_boundary(meshes)
    compare(patches, expected, oriented=True)
    closed(patches)
    require(volume(patches) == volume(expected), "Cap volume mismatch")
    # A rational probe near the axis avoids the common diagonal intersection.

    point = (43, 239, 4096 * 101, 101)
    covers = [
        p
        for p in patches
        if p.support == (0, 0, 1, -4096) and all(evaluate(edge, point) < 0 for edge in bounds(p.vertices, p.support))
    ]
    require(len(covers) == 1 and covers[0].back == (1,) * 20, "Incorrect ownership of the common upper cap")
