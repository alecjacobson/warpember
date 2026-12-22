"""Compact, verify and persist exact polygon soups without re-quantization."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import warp as wp

from .model import LIMIT, Frame, GeometryError, Mesh, Status, check_size, launch
from .planes import Plane, axis, det, exact_h, exact_w, side, side_int, valid
from .rings import Data, Ring, Soup, bound, get, soup
from .wide import Wide

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _mark(pool: Soup, refs: wp.array[wp.vec3i], live: wp.array[wp.int64]):
    i = wp.tid()
    r = pool.rings[i]
    wp.atomic_max(live, wp.abs(r.s) - 1, wp.int64(1))
    for j in range(r.n):
        wp.atomic_max(live, wp.abs(pool.edges[r.start + j]) - 1, wp.int64(1))
    for j in range(3):
        ref = refs[i][j]
        if ref != 0:
            wp.atomic_max(live, wp.abs(ref) - 1, wp.int64(1))


@wp.kernel
def _copy_planes(planes: wp.array[Plane], index: wp.array[wp.int64], out: wp.array[Plane]):
    i = wp.tid()
    if index[i + 1] != index[i]:
        out[int(index[i])] = planes[i]


@wp.func
def _ref(index: wp.array[wp.int64], ref: int) -> int:
    if ref == 0:
        return 0
    rank = int(index[wp.abs(ref) - 1]) + 1
    return rank if ref > 0 else -rank


@wp.kernel
def _remap(pool: Soup, refs: wp.array[wp.vec3i], index: wp.array[wp.int64], out: Soup, new_refs: wp.array[wp.vec3i]):
    i = wp.tid()
    r = pool.rings[i]
    r.s = _ref(index, r.s)
    out.rings[i] = r
    for j in range(r.n):
        out.edges[r.start + j] = _ref(index, pool.edges[r.start + j])
    new_refs[i] = wp.vec3i(_ref(index, refs[i][0]), _ref(index, refs[i][1]), _ref(index, refs[i][2]))


def compact(mesh):
    """Return an equivalent mesh retaining only live planes in original order.

    Support, ring and source-triangle references are remapped together.
    Immutable attributes and winding arrays can be shared with the input.
    """
    device = mesh.device
    n = len(mesh.planes)
    check_size(n + 1)
    live = wp.zeros(n + 1, dtype=wp.int64, device=device)
    index = wp.empty_like(live)
    launch(_mark, mesh.n, [mesh.pool, mesh.original_edges, live], device)
    wp.utils.array_scan(live, index, inclusive=False)
    count = int(index[n:].numpy()[0])
    if count == n:
        return mesh
    planes = wp.empty(count, dtype=Plane, device=device)
    out = soup(mesh.n, len(mesh.edges), planes, device)
    attrs = Data()
    for key in Data.vars:
        setattr(attrs, key, getattr(mesh.attrs, key))
    attrs.original_edges = wp.empty_like(mesh.original_edges)
    launch(_copy_planes, n, [mesh.planes, index, planes], device)
    launch(_remap, mesh.n, [mesh.pool, mesh.original_edges, index, out, attrs.original_edges], device)
    result = Mesh(out, attrs, mesh.frame, mesh.front, mesh.back, mesh.stats, mesh.solid)
    for key in ("jumps", "certified", "_selected", "_computed", "quarantined"):
        if hasattr(mesh, key):
            setattr(result, key, getattr(mesh, key))
    return result


@wp.kernel
def _check_planes(planes: wp.array[Plane], bad: wp.array[int]):
    i = wp.tid()
    if not valid(planes[i]):
        wp.atomic_max(bad, 0, i + 1)


@wp.func
def _valid_ref(x: int, n: int) -> bool:
    return x != 0 and x >= -n and x <= n


@wp.kernel
def _check_refs(pool: Soup, attrs: Data, bad: wp.array[int]):
    i = wp.tid()
    r = pool.rings[i]
    end = pool.edges.shape[0]
    if i + 1 < pool.rings.shape[0]:
        end = pool.rings[i + 1].start
    count = pool.planes.shape[0]
    if (
        attrs.flip[i] < 0
        or attrs.flip[i] > 1
        or r.start < 0
        or end > pool.edges.shape[0]
        or end < r.start
        or (i == 0 and r.start != 0)
        or end - r.start != r.n
        or r.n < 3
        or not _valid_ref(r.s, count)
    ):
        wp.atomic_max(bad, 1, i + 1)
        return
    for j in range(r.n):
        if not _valid_ref(pool.edges[r.start + j], count):
            wp.atomic_max(bad, 1, i + 1)
    refs = attrs.original_edges[i]
    if refs[0] != 0 or refs[1] != 0 or refs[2] != 0:
        for j in range(3):
            if not _valid_ref(refs[j], count):
                wp.atomic_max(bad, 1, i + 1)


@wp.kernel
def _check_rings(pool: Soup, attrs: Data, lower: int, upper: int, bad: wp.array[int]):
    i = wp.tid()
    r = pool.rings[i]
    s = get(pool.planes, r.s)
    refs = attrs.original_edges[i]
    if refs[0] != 0 or refs[1] != 0 or refs[2] != 0:
        # Verify incidence and inward signs on the original source triangle.
        for k in range(3):
            x = attrs.corners[i, k]
            for t in range(3):
                if x[t] < lower or x[t] > upper:
                    wp.atomic_max(bad, 0, i + 1)
                    return
            if (
                side_int(s, x) != 0
                or side_int(get(pool.planes, refs[k]), x) != 0
                or side_int(get(pool.planes, refs[(k + 2) % 3]), x) != 0
                or side_int(get(pool.planes, refs[(k + 1) % 3]), x) >= 0
            ):
                wp.atomic_max(bad, 1, i + 1)
                return
    for k in range(r.n):
        prev = (k + r.n - 1) % r.n
        e = bound(pool, r, prev)
        g = bound(pool, r, k)
        if det(s, e, g) <= 0:
            wp.atomic_max(bad, 1, i + 1)
            return
        for j in range(r.n):
            if j != k and j != prev and side(s, e, g, bound(pool, r, j)) >= 0:
                wp.atomic_max(bad, 1, i + 1)
                return
        for t in range(3):
            if side(s, e, g, axis(t, lower)) < 0 or side(s, e, g, axis(t, upper)) > 0:
                wp.atomic_max(bad, 0, i + 1)
                return
            if refs[t] != 0 and side(s, e, g, get(pool.planes, refs[t])) > 0:
                wp.atomic_max(bad, 1, i + 1)
                return


@wp.func
def _modulo(x: Wide, prime: wp.int64) -> wp.int64:
    residue = wp.int64(0)
    base = (wp.int64(1) << wp.int64(32)) % prime
    for k in range(wp.abs(x.length)):
        limb = wp.int64(x.words[wp.abs(x.length) - 1 - k])
        residue = (residue * base + limb) % prime
    return (prime - residue) % prime if x.length < 0 else residue


@wp.func
def _bucket(s: Plane, e: Plane, g: Plane, prime: wp.int64, buckets: int) -> int:
    # A homogeneous point has many representations. Hash a fixed linear
    # projection modulo a prime, dividing out W in the finite field. If
    # even one W is zero modulo p the entire table must be rebuilt.
    if prime == wp.int64(0):
        return 0
    den = _modulo(exact_w(s, e, g), prime)
    if den == wp.int64(0):
        return -1
    p = Plane()
    p.a = wp.int64(1)
    p.b = wp.int64(65537)
    p.c = wp.int64(1299709)
    value = _modulo(exact_h(s, e, g, p), prime)
    power = prime - wp.int64(2)
    while power > wp.int64(0):
        if (power & wp.int64(1)) != wp.int64(0):
            value = (value * den) % prime
        den = (den * den) % prime
        power = power >> wp.int64(1)
    return int(value % wp.int64(buckets))


@wp.kernel
def _group(pool: Soup, prime: wp.int64, heads: wp.array[int], links: wp.array[wp.vec3i], retry: wp.array[int]):
    i = wp.tid()
    r = pool.rings[i]
    s = get(pool.planes, r.s)
    for k in range(r.n):
        bucket = _bucket(s, bound(pool, r, k + r.n - 1), bound(pool, r, k), prime, heads.shape[0])
        if bucket < 0:
            wp.atomic_max(retry, 0, 1)
            return
        key = r.start + k
        prev = wp.atomic_exch(heads, bucket, key + 1)
        links[key] = wp.vec3i(i, bucket, prev)


@wp.kernel
def _closed(pool: Soup, heads: wp.array[int], links: wp.array[wp.vec3i], bad: wp.array[int]):
    # On each infinite line the signed sum of oriented unit intervals is
    # compactly supported. It vanishes iff its derivative is zero, i.e.,
    # at every endpoint the number of tails equals the number of heads.
    # A T-junction through an edge contributes zero there automatically.
    i = wp.tid()
    r = pool.rings[links[i][0]]
    k = i - r.start
    s = get(pool.planes, r.s)
    e = bound(pool, r, k + r.n - 1)
    g = bound(pool, r, k)
    left = wp.int32(0)
    right = wp.int32(0)
    j = heads[links[i][1]] - 1
    while j >= 0:
        q = pool.rings[links[j][0]]
        t = j - q.start
        u = get(pool.planes, q.s)
        a = bound(pool, q, t + q.n - 1)
        b = bound(pool, q, t)
        # The hash only produces candidates. These tests establish exact
        # point equality and collinearity for both incident directions.
        if side(s, e, g, u) == 0 and side(s, e, g, a) == 0 and side(s, e, g, b) == 0:
            if det(s, e, u) == 0:
                left += int(det(s, e, b) == 0) - int(det(s, e, a) == 0)
            if det(s, g, u) == 0:
                right += int(det(s, g, b) == 0) - int(det(s, g, a) == 0)
        j = links[j][2] - 1
    if left != 0 or right != 0:
        wp.atomic_max(bad, 0, i + 1)


def verify(mesh):
    """Check exact reference ranges, convexity and the oriented boundary.

    Closed-chain verification applies to solid meshes with unit jumps. For
    arrangements and bound inputs this function checks only their geometry.
    Return Status.OK or raise GeometryError before producing an output.
    """
    device = mesh.device
    size = len(mesh.edges)
    if not mesh.n and size:
        raise GeometryError(Status.INVALID_INPUT, "edges without polygons")
    bad = wp.zeros(2, dtype=int, device=device)
    launch(_check_planes, len(mesh.planes), [mesh.planes, bad], device)
    launch(_check_refs, mesh.n, [mesh.pool, mesh.attrs, bad], device)
    plane, ring = bad.numpy()
    if plane:
        raise GeometryError(Status.RANGE, f"invalid plane {plane}")
    if ring:
        raise GeometryError(Status.INVALID_INPUT, f"invalid ring span or reference on face {ring - 1}")
    lo, hi = (-LIMIT, LIMIT) if mesh.frame is None else (0, (1 << mesh.frame.bits) - 1)
    launch(_check_rings, mesh.n, [mesh.pool, mesh.attrs, lo, hi, bad], device)
    bounds, ring = bad.numpy()
    if bounds:
        raise GeometryError(Status.RANGE, f"out-of-frame coordinate on face {bounds - 1}")
    if ring:
        raise GeometryError(Status.INVALID_INPUT, f"invalid corner, orientation or source on face {ring - 1}")
    if mesh.solid and size:
        heads = wp.zeros(size, dtype=int, device=device)
        links = wp.empty(size, dtype=wp.vec3i, device=device)
        for prime in (2147483647, 1000000007, 998244353, 0):
            launch(_group, mesh.n, [mesh.pool, prime, heads, links, bad], device)
            if not bad.numpy()[0]:
                break
            heads.zero_()
            bad.zero_()
        launch(_closed, size, [mesh.pool, heads, links, bad], device)
        edge = bad.numpy()[0]
        if edge:
            raise GeometryError(Status.UNVERIFIED_PWN, f"unbalanced line at vertex {edge - 1}")
    return Status.OK


@wp.kernel
def _rings(support: wp.array[int], offsets: wp.array[wp.int64], out: Soup, bad: wp.array[int]):
    i = wp.tid()
    begin = offsets[i]
    end = offsets[i + 1]
    if begin < wp.int64(0) or end < begin or end > wp.int64(out.edges.shape[0]):
        wp.atomic_max(bad, 0, i + 1)
        return
    r = Ring()
    r.s = support[i]
    r.start = int(begin)
    r.n = int(end - begin)
    r.origin = i
    out.rings[i] = r


def _integers(name, value, shape, dtype=np.int32):
    # Check the wire format before packing. All geometric validation
    # including the plane proof bounds is done by device kernels.
    x = np.asarray(value)
    if x.shape != shape or (x.size and x.dtype.kind not in "iu"):
        raise GeometryError(Status.INVALID_INPUT, f"{name} must be an integer array of shape {shape}")
    limits = np.iinfo(dtype)
    if x.size and (int(x.min()) < limits.min or int(x.max()) > limits.max):
        raise GeometryError(Status.RANGE, f"{name} does not fit {np.dtype(dtype)}")
    return np.ascontiguousarray(x, dtype=dtype)


def import_exact(
    planes,
    support,
    offsets,
    edges,
    *,
    frame=None,
    device="cpu",
    source=None,
    face=None,
    operand=None,
    flip=None,
    original_edges=None,
    corners=None,
    uv=None,
    material=None,
    front=None,
    back=None,
    solid=True,
):
    """Validate and load signed plane references and packed convex rings.

    Args:
        planes: Integer rows (a,b,c,lo,mid,hi) with offset sign in bit 31 of hi.
        support: One signed, one-based plane ID per polygon.
        offsets: Exclusive ring starts followed by total edge count.
        edges: Packed signed one-based edge plane IDs in cyclic order.
        frame: Shared Frame or None for the signed integer grid.
        device: Warp device storing the result.
        source: Optional source IDs.
        face: Optional original face IDs.
        operand: Optional current operand IDs.
        flip: Optional orientation parity relative to the source.
        original_edges: Three edge IDs per original triangle. All zeros
            explicitly denote an unattributed polygon.
        corners: Original integer triangle coordinates for each polygon.
        uv: Original per-corner UV pairs.
        material: One material ID per polygon.
        front: Optional integer winding vectors at fronts.
        back: Corresponding vectors at backs.
        solid: Require a closed chain of unit jumps. Set False only for
            non-bindable arrangements. Labels are metadata, not recomputed.

    Returns:
        Verified device mesh retaining the input plane order.
    """
    if frame is not None and (
        not isinstance(frame, Frame)
        or not isinstance(frame.bits, int)
        or not 1 <= frame.bits <= 26
        or len(frame.origin) != 3
        or not np.isfinite(frame.origin).all()
        or not 0 < frame.length < float("inf")
    ):
        raise GeometryError(Status.INVALID_INPUT, "invalid frame")
    if not isinstance(solid, bool):
        raise GeometryError(Status.INVALID_INPUT, "solid must be a boolean")
    n = np.size(support)
    ne = np.size(edges)
    p = np.asarray(planes)
    if p.ndim != 2 or p.shape[1] != 6:
        raise GeometryError(Status.INVALID_INPUT, "expected six integer columns per plane")
    check_size(n + 1, ne, len(p) + 1, n * 3)
    packed = np.zeros(len(p), dtype=Plane.numpy_dtype())
    for j, key in enumerate(packed.dtype.names):
        packed[key] = _integers(key, p[:, j], (len(p),), np.int64 if j < 3 else np.uint32)
    ids = _integers("support", support, (n,))
    starts = _integers("offsets", offsets, (n + 1,), np.int64)
    if starts[0] != 0 or starts[-1] != ne:
        raise GeometryError(Status.INVALID_INPUT, "invalid offset sentinel")
    out = Soup()
    out.planes = wp.array(packed, dtype=Plane, device=device)
    out.edges = wp.array(_integers("edges", edges, (ne,)), dtype=int, device=device)
    out.rings = wp.empty(n, dtype=Ring, device=device)
    bad = wp.zeros(1, dtype=int, device=device)
    launch(
        _rings,
        n,
        [wp.array(ids, dtype=int, device=device), wp.array(starts, dtype=wp.int64, device=device), out, bad],
        device,
    )
    if bad.numpy()[0]:
        raise GeometryError(Status.INVALID_INPUT, "invalid edge offsets")
    attrs = Data()
    for name, value in (
        ("source", source),
        ("face", face),
        ("operand", operand),
        ("flip", flip),
        ("material", material),
    ):
        if value is None:
            value = np.arange(n, dtype=np.int32) if name == "face" else np.zeros(n, dtype=np.int32)
        setattr(attrs, name, wp.array(_integers(name, value, (n,)), dtype=int, device=device))
    if (original_edges is None) != (corners is None) or (uv is not None and corners is None):
        raise GeometryError(Status.INVALID_INPUT, "triangle attributes require original edge IDs and corners")
    if corners is None:
        attrs.original_edges = wp.zeros(n, dtype=wp.vec3i, device=device)
        attrs.corners = wp.zeros((n, 3), dtype=wp.vec3i, device=device)
    else:
        attrs.original_edges = wp.array(
            _integers("original_edges", original_edges, (n, 3)), dtype=wp.vec3i, device=device
        )
        attrs.corners = wp.array(_integers("corners", corners, (n, 3, 3)), dtype=wp.vec3i, device=device)
    if uv is not None:
        if np.shape(uv) != (n, 3, 2) or not np.isfinite(uv).all():
            raise GeometryError(Status.INVALID_INPUT, "expected three finite UV pairs per face")
        attrs.uv = wp.array(np.ascontiguousarray(uv, dtype=np.float64), dtype=wp.vec2d, device=device)
    else:
        attrs.uv = wp.zeros((n, 3), dtype=wp.vec2d, device=device)
    if front is not None or back is not None:
        shape = np.shape(front)
        if len(shape) != 2 or shape[0] != n or not shape[1]:
            raise GeometryError(Status.INVALID_INPUT, "expected winding rows for all fronts and backs")
        check_size(shape[1], n * shape[1])
        front = wp.array(_integers("front", front, shape), dtype=int, device=device)
        back = wp.array(_integers("back", back, shape), dtype=int, device=device)
    mesh = Mesh(out, attrs, frame, front, back, solid=solid)
    verify(mesh)
    return mesh


def save(mesh, path):
    """Write exact geometry, provenance and winding labels atomically to a NumPy archive."""
    if hasattr(mesh, "jumps"):
        raise GeometryError(Status.INVALID_INPUT, "checkpoint an arrangement or a selected mesh before binding")
    path = Path(path)
    meta = {"version": 1, "frame": None if mesh.frame is None else vars(mesh.frame), "solid": mesh.solid}
    arrays = mesh.numpy()
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            np.savez(out, metadata=json.dumps(meta, allow_nan=False), **arrays)
            out.flush()
            os.fsync(out.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load(path, device="cpu"):
    """Reload and geometrically revalidate an exact checkpoint on a Warp device."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        if meta["version"] != 1:
            raise GeometryError(Status.INVALID_INPUT, "unsupported checkpoint version")
        frame = meta["frame"]
        if frame is not None:
            frame = Frame(tuple(frame["origin"]), frame["length"], frame["bits"])
        arrays = {k: archive[k] for k in archive.files if k != "metadata"}
    return import_exact(**arrays, device=device, frame=frame, solid=meta["solid"])
