"""Boundary selection with explicit winding sides, ring orientation and provenance."""

from enum import IntEnum

import warp as wp

from .bsp import counts, scan
from .exact_io import compact, verify
from .model import Mesh, check_size, launch
from .rings import Data, Soup, copy_data, data, soup

wp.set_module_options({"enable_backward": False})


class Indicator(IntEnum):
    UNION = -1
    INTERSECTION = -2
    DIFFERENCE = -3
    XOR = -4


UNION, INTERSECTION, DIFFERENCE, XOR = Indicator


def at_least(k):
    """Select count >= k in the first component of a bounded winding field."""
    if type(k) is not int or not 0 < k < 2**31:
        raise ValueError("bounded levels require a positive int32 threshold")
    return k


def code(indicator):
    if not isinstance(indicator, Indicator):
        return at_least(indicator)
    return int(indicator)


@wp.func
def inside(w: wp.array2d[int], i: int, op: int) -> bool:
    if op > 0:
        return w[i, 0] >= op
    n = int(0)
    for h in range(w.shape[1]):
        n += int(w[i, h] != 0)
    if op == -1:
        return n > 0
    if op == -2:
        return n == w.shape[1]
    if op == -3:
        return w[i, 0] != 0 and n == 1
    return n % 2 != 0


@wp.kernel
def _choose(
    pool: Soup,
    f: wp.array2d[int],
    b: wp.array2d[int],
    enabled: wp.array[int],
    op: int,
    flags: wp.array[int],
    nr: wp.array[wp.int64],
    ne: wp.array[wp.int64],
):
    t = wp.tid()
    if enabled[t] == 0:
        return
    keep = int(1)
    if op != 0:
        keep = int(inside(b, t, op)) - int(inside(f, t, op))
    if keep != 0:
        flags[t] = keep
        nr[t] = wp.int64(1)
        ne[t] = wp.int64(pool.rings[t].n)


@wp.kernel
def _emit(
    inp: Soup,
    d: Data,
    f: wp.array2d[int],
    b: wp.array2d[int],
    flags: wp.array[int],
    nr: wp.array[wp.int64],
    ne: wp.array[wp.int64],
    fo: int,
    eo: int,
    out: Soup,
    attrs: Data,
    front: wp.array2d[int],
    back: wp.array2d[int],
):
    t = wp.tid()
    if flags[t] == 0:
        return
    i = int(nr[t]) + fo
    j = int(ne[t]) + eo
    r = inp.rings[t]
    flip = flags[t] < 0
    for k in range(r.n):
        index = r.n - 1 - k if flip else k
        out.edges[j + k] = inp.edges[r.start + index]
    for h in range(f.shape[1]):
        front[i, h] = b[t, h] if flip else f[t, h]
        back[i, h] = f[t, h] if flip else b[t, h]
    copy_data(d, r.origin, attrs, i, 0)
    if flip:
        r.s = -r.s
        attrs.flip[i] = 1 - d.flip[r.origin]
    r.start = j
    r.origin = i
    out.rings[i] = r


def publish(scene, planes, groups, op, stats):
    device = scene.device
    n = m = 0
    plans = []
    for cells, f, b, enabled in groups:
        size = len(cells.rings)
        flags = wp.zeros(size, dtype=int, device=device)
        nr, ne = counts(size, device), counts(size, device)
        launch(_choose, size, [cells, f, b, enabled, op, flags, nr, ne], device)
        ro, dn = scan(nr)
        eo, dm = scan(ne)
        plans.append((cells, f, b, flags, ro, eo, n, m))
        n += dn
        m += dm
    return _emit_plans(scene, planes, plans, n, m, op, stats)


def _emit_plans(scene, planes, plans, n, m, op, stats):
    device = scene.device
    width = scene.jumps.shape[1] if hasattr(scene, "jumps") else scene.front.shape[1]
    check_size(n, m, width * n)
    out = soup(n, m, planes, device)
    attrs = data(n, device)
    front, back = [wp.empty((n, width), dtype=int, device=device) for _ in range(2)]
    for cells, f, b, flags, ro, eo, fo, offset in plans:
        launch(
            _emit,
            len(cells.rings),
            [cells, scene.attrs, f, b, flags, ro, eo, fo, offset, out, attrs, front, back],
            device,
        )
    result = compact(Mesh(out, attrs, scene.frame, front, back, stats, solid=op != 0))
    result._selected = op != 0 and (hasattr(scene, "jumps") or getattr(scene, "_computed", False))
    result._computed = hasattr(scene, "jumps")
    if result.solid and not result._selected:
        # Imported labels can expose an open chain even on well-formed rings.
        verify(result)
    return result


def select(arrangement, indicator=UNION):
    """Select a bounded oriented solid from an unpruned arrangement."""
    if arrangement.solid or arrangement.front is None:
        raise ValueError("select requires all arrangement patches")
    enabled = wp.ones(arrangement.n, dtype=int, device=arrangement.device)
    return publish(
        arrangement,
        arrangement.planes,
        [(arrangement.pool, arrangement.front, arrangement.back, enabled)],
        code(indicator),
        dict(arrangement.stats),
    )


@wp.kernel(module="unique", enable_backward=False)
def _choose_layers(
    pool: Soup,
    front: wp.array2d[int],
    back: wp.array2d[int],
    levels: wp.array[int],
    flags: wp.array2d[int],
    nr: wp.array2d[wp.int64],
    ne: wp.array2d[wp.int64],
):
    i = wp.tid()
    f = front[i, 0]
    b = back[i, 0]
    for j in range(levels.shape[0]):
        level = levels[j]
        keep = int(b >= level) - int(f >= level)
        if keep != 0:
            flags[j, i] = keep
            nr[j, i] = wp.int64(1)
            ne[j, i] = wp.int64(pool.rings[i].n)


def select_layers(arrangement, levels):
    """Select all requested positive levels in one pass over the first winding component."""
    if arrangement.solid or arrangement.front is None:
        raise ValueError("select_layers requires all arrangement patches")
    thresholds = [at_least(k) for k in levels]
    if not thresholds:
        return []
    size = arrangement.n
    device = arrangement.device
    shape = (len(thresholds), size + 1)
    check_size(shape[0] * shape[1])
    values = wp.array(thresholds, dtype=int, device=device)
    flags = wp.zeros(shape, dtype=int, device=device)
    nr, ne = [wp.zeros(shape, dtype=wp.int64, device=device) for _ in range(2)]
    inputs = (arrangement.pool, arrangement.front, arrangement.back)
    launch(_choose_layers, size, [*inputs, values, flags, nr, ne], device)
    outputs = []
    for i, level in enumerate(thresholds):
        ro, n = scan(nr[i])
        eo, m = scan(ne[i])
        plans = [(*inputs, flags[i], ro, eo, 0, 0)]
        outputs.append(_emit_plans(arrangement, arrangement.planes, plans, n, m, level, dict(arrangement.stats)))
    return outputs
