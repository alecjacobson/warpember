"""Quantize once and preserve plane references and per-corner provenance."""

from dataclasses import dataclass
from enum import Enum

import numpy as np
import warp as wp

from .planes import Plane, edge, triangle, valid
from .rings import Data, Ring, Soup, copy_data, data, shift, soup

wp.set_module_options({"enable_backward": False, "fuse_fp": False})
LIMIT = (1 << 26) - 1


class Status(str, Enum):
    OK = "OK"
    INVALID_INPUT = "INVALID_INPUT"
    UNVERIFIED_PWN = "UNVERIFIED_PWN"
    RANGE = "RANGE"
    CAPACITY = "CAPACITY"
    TRACE_UNRESOLVED = "TRACE_UNRESOLVED"
    INVARIANT = "INVARIANT"


class GeometryError(ValueError):
    def __init__(self, status, detail):
        self.status = status
        super().__init__(f"{status.value} {detail}")


def _reals(value, label):
    """Reject non-real values and nonfinite results of binary64 narrowing."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise GeometryError(Status.INVALID_INPUT, f"{label} must be real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(converted).all():
        raise GeometryError(Status.INVALID_INPUT, f"{label} must be finite in float64")
    return converted


def _uv_buffer(uv, n, device):
    values = _reals(uv, "UV coordinates")
    if values.shape != (n, 3, 2):
        raise GeometryError(Status.INVALID_INPUT, "expected three finite UV pairs per face")
    return wp.array(np.ascontiguousarray(values), dtype=wp.vec2d, device=device)


def check_size(*values):
    if any(not 0 <= v < 2**31 - 1 for v in values):
        raise GeometryError(Status.CAPACITY, "array exceeds the signed page limit")


def launch(kernel, n, args, device, block=128):
    if n:
        wp.launch(kernel, n, inputs=args, device=device, block_dim=block)


@dataclass(frozen=True)
class Frame:
    origin: tuple
    length: float
    bits: int

    def __post_init__(self):
        if type(self.bits) is not int or not 1 <= self.bits <= 26:
            raise GeometryError(Status.INVALID_INPUT, "bits must be an integer between 1 and 26")
        o = _reals(self.origin, "frame origin")
        length = _reals(self.length, "frame extent")
        if o.shape != (3,) or length.ndim != 0 or float(length) <= 0:
            raise GeometryError(Status.INVALID_INPUT, "expected finite origin and positive finite extent")
        object.__setattr__(self, "origin", tuple(o))
        object.__setattr__(self, "length", float(length))


@wp.kernel
def _extent(bounds: wp.array[wp.float64], descriptor: wp.array[wp.float64]):
    length = wp.float64(0)
    for k in range(3):
        descriptor[k] = bounds[k]
    for k in range(3):
        delta = bounds[k + 3] - bounds[k]
        if not wp.isfinite(delta) or delta < wp.float64(0):
            descriptor[3] = wp.float64(-1)
            return
        length = wp.max(length, delta)
    descriptor[3] = length


def _descriptor(bounds):
    descriptor = wp.empty(4, dtype=wp.float64, device=bounds.device)
    launch(_extent, 1, [bounds, descriptor], bounds.device)
    return descriptor.numpy()


def make_frame(bounds, bits=26, device="cpu"):
    """Define a shared frame from two ordered corners and a 1 to 26 bit grid."""
    corners = _reals(bounds, "frame bounds")
    if corners.shape != (2, 3):
        raise GeometryError(Status.INVALID_INPUT, "expected two three-dimensional corners")
    descriptor = _descriptor(wp.array(corners.ravel(), dtype=wp.float64, device=device))
    return Frame(tuple(descriptor[:3]), descriptor[3], bits)


@wp.kernel
def _map(
    v: wp.array[wp.vec3d],
    m: wp.array2d[wp.float64],
    out: wp.array[wp.vec3d],
    bounds: wp.array[wp.float64],
    bad: wp.array[int],
):
    i = wp.tid()
    x = v[i]
    y = wp.vec3d()
    for k in range(3):
        t = m[k, 0] * x[0] + m[k, 1] * x[1] + m[k, 2] * x[2] + m[k, 3]
        if not wp.isfinite(t):
            wp.atomic_max(bad, 0, i + 1)
        wp.atomic_min(bounds, k, t)
        wp.atomic_max(bounds, k + 3, t)
        y[k] = t
    out[i] = y


def _mapped(vertices, transform, device):
    v = np.asarray(vertices)
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in "fiu":
        raise GeometryError(Status.INVALID_INPUT, "expected numeric (N,3) vertices")
    m = np.eye(3, 4) if transform is None else _reals(transform, "affine transform")
    if m.shape == (4, 3):
        m = m.T
    if m.shape != (3, 4):
        raise GeometryError(Status.INVALID_INPUT, "expected a 3x4 affine matrix")
    raw = wp.array(np.ascontiguousarray(v, dtype=np.float64), dtype=wp.vec3d, device=device)
    out = wp.empty_like(raw)
    bounds = wp.array([np.inf] * 3 + [-np.inf] * 3, dtype=wp.float64, device=device)
    bad = wp.zeros(1, dtype=int, device=device)
    launch(
        _map,
        len(v),
        [raw, wp.array(np.ascontiguousarray(m), dtype=wp.float64, device=device), out, bounds, bad],
        device,
    )
    if bad.numpy()[0]:
        raise GeometryError(Status.INVALID_INPUT, "nonfinite transformed vertex")
    return out, bounds


@wp.kernel
def _combine_bounds(a: wp.array[wp.float64], b: wp.array[wp.float64]):
    k = wp.tid()
    wp.atomic_min(a, k, b[k])
    wp.atomic_max(a, k + 3, b[k + 3])


def joint_frame(instances, device="cpu", bits=26):
    """Compute the common bounds of (vertices, affine matrix) instances."""
    bounds = wp.array([np.inf] * 3 + [-np.inf] * 3, dtype=wp.float64, device=device)
    for v, m in instances:
        _, b = _mapped(v, m, device)
        launch(_combine_bounds, 3, [bounds, b], device)
    descriptor = _descriptor(bounds)
    return Frame(tuple(descriptor[:3]), descriptor[3], bits)


@wp.kernel
def _snap(
    v: wp.array[wp.vec3d], o: wp.vec3d, length: wp.float64, limit: int, q: wp.array[wp.vec3i], bad: wp.array[int]
):
    i = wp.tid()
    y = wp.vec3i()
    for k in range(3):
        t = v[i][k]
        if length > wp.float64(0):
            t = t - o[k]
            if t < wp.float64(0) or t > length:
                wp.atomic_max(bad, 0, i + 1)
                return
            t = wp.floor(t * wp.float64(limit) / length + wp.float64(0.5))
        if wp.abs(t) > wp.float64(limit) or wp.floor(t) != t:
            wp.atomic_max(bad, 0, i + 1)
            return
        y[k] = int(t)
    q[i] = y


@wp.kernel
def _import(q: wp.array[wp.vec3i], f: wp.array[wp.vec3l], out: Soup, d: Data, source: int, bad: wp.array[int]):
    i = wp.tid()
    refs = f[i]
    for k in range(3):
        if refs[k] < wp.int64(0) or refs[k] >= wp.int64(q.shape[0]):
            wp.atomic_max(bad, 1, i + 1)
            return
    a = q[int(refs[0])]
    b = q[int(refs[1])]
    c = q[int(refs[2])]
    s = triangle(a, b, c)
    if not valid(s):
        out.rings[i] = Ring()
        wp.atomic_max(bad, 2, i + 1)
        return
    out.planes[4 * i] = s
    r = Ring()
    r.s = i * 4 + 1
    r.start = i * 3
    r.n = 3
    r.origin = i
    out.rings[i] = r
    d.source[i] = source
    d.face[i] = i
    d.original_edges[i] = wp.vec3i(r.s + 1, r.s + 2, r.s + 3)
    for k in range(3):
        v = q[int(refs[k])]
        d.corners[i, k] = v
        out.planes[4 * i + k + 1] = edge(v, q[int(refs[(k + 1) % 3])], s)
        out.edges[3 * i + k] = r.s + 1 + k


@wp.kernel
def _link(c: wp.array2d[wp.vec3i], heads: wp.array[int], links: wp.array[int]):
    i = wp.tid()
    a = c[i // 3, i % 3]
    b = c[i // 3, (i + 1) % 3]
    # Collisions affect work only. Always compare the two endpoints.
    h = wp.uint32(0)
    for k in range(3):
        h = (h * wp.uint32(16777619)) ^ wp.uint32(a[k] + b[k])
    slot = int(h % wp.uint32(heads.shape[0]))
    links[i] = wp.atomic_exch(heads, slot, i + 1)
    links[i + links.shape[0] // 2] = slot


@wp.kernel
def _balance(c: wp.array2d[wp.vec3i], heads: wp.array[int], links: wp.array[int], bad: wp.array[int]):
    i = wp.tid()
    a = c[i // 3, i % 3]
    b = c[i // 3, (i + 1) % 3]
    j = heads[links[i + links.shape[0] // 2]] - 1
    total = int(0)
    while j >= 0:
        x = c[j // 3, j % 3]
        y = c[j // 3, (j + 1) % 3]
        if x == a and y == b:
            total += 1
        if x == b and y == a:
            total -= 1
        j = links[j] - 1
    if total != 0:
        wp.atomic_max(bad, 0, i + 1)


class Mesh:
    """Hold a validated device soup. Treat the buffers as immutable."""

    status = Status.OK

    def __init__(self, pool, attrs, frame, front=None, back=None, stats=None, solid=True):
        self.pool, self.attrs, self.frame = pool, attrs, frame
        self.planes, self.edges, self.rings = pool.planes, pool.edges, pool.rings
        self.device = self.rings.device
        self.n = len(self.rings)
        self.front, self.back = front, back
        self.stats = {} if stats is None else stats
        self.solid = solid
        for key in Data.vars:
            setattr(self, key, getattr(attrs, key))

    def numpy(self):
        """Download exact buffers for offline inspection and serialization."""
        r = self.rings.numpy()
        p = self.planes.numpy()
        result = {
            "support": r["s"],
            "offsets": np.append(r["start"].astype(np.int64), np.int64(len(self.edges))),
            "planes": np.column_stack([p[k] for k in p.dtype.names]).astype(np.int64),
            "edges": self.edges.numpy(),
        }
        for k in Data.vars:
            result[k] = getattr(self, k).numpy()
        if self.front is not None:
            result.update(front=self.front.numpy(), back=self.back.numpy())
        return result


@wp.kernel
def _retained(pool: Soup, counts: wp.array[wp.int64]):
    i = wp.tid()
    counts[i] = wp.int64(pool.rings[i].n != 0)


@wp.kernel
def _quarantine(pool: Soup, attrs: Data, starts: wp.array[wp.int64], out: Soup, d: Data, removed: wp.array[int]):
    i = wp.tid()
    j = int(starts[i])
    r = pool.rings[i]
    if r.n == 0:
        removed[i - j] = i
        return
    copy_data(attrs, i, d, j, (j - i) * 4)
    for k in range(4):
        out.planes[4 * j + k] = pool.planes[4 * i + k]
    for k in range(3):
        out.edges[3 * j + k] = 4 * j + 2 + k
    r.start = 3 * j
    r.s = 4 * j + 1
    r.origin = j
    out.rings[j] = r


def import_triangles(
    V, F, frame=None, source=0, device="cpu", transform=None, uv=None, material=None, *, quarantine=False
):
    """Snap and validate a closed triangle soup, or use exact integer coordinates.

    Set quarantine=True to retain the indices of zero-area contributions
    in mesh.quarantined and omit them after checking closure of the remaining
    snapped soup. The default rejects any collapse, including repeated indices.
    """
    if type(quarantine) is not bool:
        raise TypeError("quarantine must be a boolean")
    v, f = np.asarray(V), np.asarray(F)
    if frame is not None and not isinstance(frame, Frame):
        raise GeometryError(Status.INVALID_INPUT, "expected a shared Frame")
    if frame is None and (v.dtype.kind not in "iu" or transform is not None):
        raise GeometryError(Status.INVALID_INPUT, "floating or transformed input requires a shared frame")
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu":
        raise GeometryError(Status.INVALID_INPUT, "expected integer (N,3) indices")
    n = len(f)
    if v.ndim == 0:
        raise GeometryError(Status.INVALID_INPUT, "expected numeric (N,3) vertices")
    check_size(len(v), n * 6)
    if not isinstance(source, (int, np.integer)) or not -(1 << 31) <= source < 1 << 31:
        raise GeometryError(Status.RANGE, "source must fit int32")
    mapped, bounds = _mapped(v, transform, device)
    if frame is None and len(v) and not 0 <= _descriptor(bounds)[3] <= LIMIT:
        raise GeometryError(Status.RANGE, "integer extent exceeds the plane proof")
    q = wp.empty(len(v), dtype=wp.vec3i, device=device)
    bad = wp.zeros(3, dtype=int, device=device)
    launch(
        _snap,
        len(v),
        [
            mapped,
            wp.vec3d(*(frame.origin if frame else (0, 0, 0))),
            frame.length if frame else 0.0,
            (1 << frame.bits) - 1 if frame else LIMIT,
            q,
            bad,
        ],
        device,
    )
    if bad.numpy()[0]:
        raise GeometryError(Status.RANGE, "out-of-frame vertex")
    out = soup(n, n * 3, wp.empty(n * 4, dtype=Plane, device=device), device)
    d = data(n, device)
    faces = wp.array(np.ascontiguousarray(f, dtype=np.int64), dtype=wp.vec3l, device=device)
    launch(_import, n, [q, faces, out, d, source, bad], device)
    _, index, collapsed = bad.numpy()
    if index or (collapsed and not quarantine):
        raise GeometryError(Status.INVALID_INPUT, f"invalid index or collapsed face {max(index, collapsed) - 1}")
    if uv is not None:
        d.uv = _uv_buffer(uv, n, device)
    if material is not None:
        m = np.asarray(material)
        if m.shape != (n,) or m.dtype.kind not in "iu":
            raise GeometryError(Status.INVALID_INPUT, "expected one integer material per face")
        if n and (int(m.min()) < -(1 << 31) or int(m.max()) >= 1 << 31):
            raise GeometryError(Status.RANGE, "material must fit int32")
        d.material = wp.array(np.ascontiguousarray(material, dtype=np.int32), dtype=int, device=device)
    removed = wp.empty(0, dtype=int, device=device)
    if collapsed:
        from .bsp import counts, scan

        flags = counts(n, device)
        launch(_retained, n, [out, flags], device)
        starts, size = scan(flags)
        clean = soup(size, 3 * size, wp.empty(4 * size, dtype=Plane, device=device), device)
        kept = data(size, device)
        removed = wp.empty(n - size, dtype=int, device=device)
        launch(_quarantine, n, [out, d, starts, clean, kept, removed], device)
        out, d, n = clean, kept, size
    heads = wp.zeros(n * 3, dtype=int, device=device)
    links = wp.empty(n * 6, dtype=int, device=device)
    launch(_link, n * 3, [d.corners, heads, links], device)
    launch(_balance, n * 3, [d.corners, heads, links, bad], device)
    if bad.numpy()[0]:
        # Nonconforming triangulations may balance only after splitting
        # T-junctions. Reuse the exact per-line endpoint check here.
        from .exact_io import verify

        verify(Mesh(out, d, frame))
    result = Mesh(out, d, frame, stats={"quarantined": len(removed)})
    result.quarantined = removed
    result._triangles = True
    return result


@wp.kernel
def _append(inp: Soup, a: Data, out: Soup, b: Data, fo: int, eo: int, po: int, operand: int):
    i = wp.tid()
    r = inp.rings[i]
    for j in range(r.n):
        out.edges[r.start + eo + j] = shift(inp.edges[r.start + j], po)
    r.start += eo
    r.s = shift(r.s, po)
    r.origin = i + fo
    out.rings[i + fo] = r
    copy_data(a, i, b, i + fo, po)
    b.operand[i + fo] = operand


def bind(meshes, jumps=None):
    """Bind oriented solids to the rows of an integer winding jump matrix."""
    if not meshes:
        raise ValueError("at least one operand is required")
    device = meshes[0].device
    frame = meshes[0].frame
    if any(not a.solid or a.device != device or a.frame != frame for a in meshes):
        raise ValueError("all operands must be oriented solids sharing one frame and device")
    j = np.eye(len(meshes), dtype=np.int32) if jumps is None else np.asarray(jumps)
    if j.ndim != 2 or j.shape[0] != len(meshes) or not j.shape[1] or j.dtype.kind not in "iu":
        raise ValueError("expected an integer jump row per operand")
    n = sum(m.n for m in meshes)
    ne = sum(len(m.edges) for m in meshes)
    np_ = sum(len(m.planes) for m in meshes)
    check_size(n, ne, np_, n * j.shape[1])
    if max(abs(int(x)) for x in j.flat) * max(n, 1) * 8 >= 2**31:
        raise GeometryError(Status.RANGE, "winding accumulation could overflow")
    out = soup(n, ne, wp.empty(np_, dtype=Plane, device=device), device)
    d = data(n, device)
    fo = eo = po = 0
    for i, a in enumerate(meshes):
        if len(a.planes):
            wp.copy(out.planes, a.planes, dest_offset=po)
        launch(_append, a.n, [a.pool, a.attrs, out, d, fo, eo, po, i], device)
        fo += a.n
        eo += len(a.edges)
        po += len(a.planes)
    result = Mesh(out, d, frame, solid=False)
    # Only a previously selected boundary is certified to have indicator
    # winding 0/1 without nested or intersecting input components. Reusing
    # that side pair requires a jump component untouched by other operands.
    certified = [int(getattr(a, "_selected", False) and jumps is None) for a in meshes]
    result.certified = wp.array(certified, dtype=int, device=device)
    result._pair = len(meshes) == 2 and jumps is None and all(getattr(a, "_triangles", False) for a in meshes)
    result.jumps = wp.array(np.ascontiguousarray(j, dtype=np.int32), dtype=int, device=device)
    return result
