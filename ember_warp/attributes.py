"""Transfer source triangle corner attributes onto exact polygon vertices."""

import warp as wp

from .planes import approximate, exact_at_int, exact_h, exact_w
from .rings import Data, Soup, bound, get
from .wide import as_double, mul


@wp.kernel(enable_backward=False)
def _interpolate(
    pool: Soup,
    data: Data,
    weights: wp.array[wp.vec3d],
    uv: wp.array[wp.vec2d],
    material: wp.array[int],
    missing: wp.array[int],
):
    i = wp.tid()
    r = pool.rings[i]
    s = get(pool.planes, r.s)
    refs = data.original_edges[i]
    if refs[0] == 0:
        wp.atomic_max(missing, 0, i + 1)
        for j in range(r.n):
            uv[r.start + j] = wp.vec2d()
            material[r.start + j] = data.material[i]
        return
    for j in range(r.n):
        a = bound(pool, r, j + r.n - 1)
        b = bound(pool, r, j)
        w = exact_w(s, a, b)
        value = wp.vec2d()
        bary = wp.vec3d()
        for k in range(3):
            # Edge (k+1) -> (k+2) vanishes at both other corners. Its
            # scaling and the sign of W cancel in this exact ratio. With
            # 26-bit grid coordinates |W * edge(corner)| < 2**249.
            e = get(pool.planes, refs[(k + 1) % 3])
            numerator = exact_h(s, a, b, e)
            denominator = mul(w, exact_at_int(e, data.corners[i, k]))
            weight = as_double(numerator) / as_double(denominator)
            bary[k] = weight
            value += data.uv[i, k] * weight
        weights[r.start + j] = bary
        uv[r.start + j] = value
        material[r.start + j] = data.material[i]


def interpolate(result):
    """Evaluate barycentric weights, UVs and materials at every output corner.

    Args:
        result: Packed arrangement or selection with original triangles and
            per-corner attributes retained.

    Returns:
        Three device arrays (vec3d, vec2d, int) in the order of the packed
        polygon edges. The corner belonging to an edge is its start vertex.
        Weights index the original source triangle even on reversed walls.
    """
    return _attributes(result, require_weights=True)


def _attributes(result, require_weights):
    n = len(result.pool.edges)
    missing = wp.zeros(1, dtype=int, device=result.device)
    outputs = [wp.empty(n, dtype=t, device=result.device) for t in (wp.vec3d, wp.vec2d, int)]
    if result.n:
        wp.launch(
            _interpolate,
            dim=result.n,
            inputs=[result.pool, result.attrs],
            outputs=[*outputs, missing],
            device=result.device,
        )
    if require_weights and missing.numpy()[0]:
        raise ValueError("barycentric weights require original triangle provenance")
    return tuple(outputs)


@wp.kernel(enable_backward=False)
def _export(
    pool: Soup,
    data: Data,
    origin: wp.vec3d,
    spacing: wp.float64,
    positions: wp.array[wp.vec3d],
    triangles: wp.array[wp.vec3i],
    material: wp.array[int],
):
    i = wp.tid()
    r = pool.rings[i]
    s = get(pool.planes, r.s)
    for j in range(r.n):
        a = bound(pool, r, j + r.n - 1)
        b = bound(pool, r, j)
        positions[r.start + j] = origin + approximate(s, a, b) * spacing
        if j >= 2:
            # Each already packed polygon consumes two fewer triangles
            # than vertices, so this is the exclusive fan prefix.
            tri = r.start - 2 * i + j - 2
            triangles[tri] = wp.vec3i(r.start, r.start + j - 1, r.start + j)
            material[tri] = data.material[i]


def export(result):
    """Build a display-only triangle fan for each polygon, preserving seams.

    Args:
        result: Packed arrangement or selection with source attributes.

    Returns:
        Device arrays of positions (vec3d), triangle indices (vec3i), UVs
        (vec2d) and per-triangle materials (int). Positions use the original
        frame, or grid coordinates for integer inputs. The fan retains
        T-junctions and may lose fine detail in floating point. Polygons
        without source triangles receive zero UVs.
    """
    _, uv, _ = _attributes(result, require_weights=False)
    n = len(uv)
    m = n - 2 * result.n
    positions = wp.empty(n, dtype=wp.vec3d, device=result.device)
    triangles = wp.empty(m, dtype=wp.vec3i, device=result.device)
    material = wp.empty(m, dtype=int, device=result.device)
    frame = result.frame
    origin = wp.vec3d(*frame.origin) if frame is not None else wp.vec3d()
    spacing = frame.length / ((1 << frame.bits) - 1) if frame is not None else 1.0
    if result.n:
        wp.launch(
            _export,
            dim=result.n,
            inputs=[result.pool, result.attrs, origin, spacing],
            outputs=[positions, triangles, material],
            device=result.device,
        )
    return positions, triangles, uv, material
