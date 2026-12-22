"""Check whether an oriented input already has unit material on every back side."""

from dataclasses import replace

import warp as wp

from .engine import Config, arrange
from .model import Mesh, bind, launch


@wp.kernel(enable_backward=False)
def _check(front: wp.array2d[int], back: wp.array2d[int], bad: wp.array[int]):
    i = wp.tid()
    if front[i, 0] != 0 or back[i, 0] != 1:
        wp.atomic_max(bad, 0, i + 1)


_DEFAULT = Config()


def certify(mesh, config=_DEFAULT):
    """Verify eligibility for direct emission on leaves with one operand.

    The returned view shares the original immutable buffers. A full unpruned
    self-arrangement checks coverage multiplicity and both signed counts.
    Nested, reversed and self-intersecting inputs remain usable through the
    general solver. Inspect stats["unit_boundary"] to distinguish them.
    """
    if not mesh.solid:
        raise ValueError("certification requires a closed input solid")
    full = arrange(bind([mesh]), replace(config, shortcuts=False, prune=False))
    bad = wp.zeros(1, dtype=int, device=mesh.device)
    launch(_check, full.n, [full.front, full.back, bad], mesh.device)
    ok = full.stats["cells"] == full.n and int(bad.numpy()[0]) == 0
    view = Mesh(mesh.pool, mesh.attrs, mesh.frame, mesh.front, mesh.back, {**mesh.stats, "unit_boundary": ok})
    view._selected = ok
    if hasattr(mesh, "quarantined"):
        view.quarantined = mesh.quarantined
    return view
