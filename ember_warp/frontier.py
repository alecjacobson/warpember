"""Deterministic level scheduling for clipped polygon soups."""

import warp as wp

from .bsp import Level, Node
from .model import launch
from .rings import Data

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _bounds(d: Data, box: wp.array[int]):
    i = wp.tid()
    for k in range(3):
        for j in range(3):
            v = d.corners[i, j][k]
            wp.atomic_min(box, k, v - 1)
            wp.atomic_max(box, k + 3, v + 1)
        if d.original_edges[i][0] == 0:
            wp.atomic_min(box, k, -67108864)
            wp.atomic_max(box, k + 3, 67108864)


@wp.kernel
def _root(box: wp.array[int], nodes: wp.array[Node], n: int):
    node = Node()
    node.n = n
    node.lo = wp.vec3i(box[0], box[1], box[2])
    node.hi = wp.vec3i(box[3], box[4], box[5])
    nodes[0] = node


def root(scene):
    device = scene.device
    out = Level()
    out.pool = scene.pool
    out.nodes = wp.empty(1, dtype=Node, device=device)
    out.ids = wp.zeros(scene.n, dtype=int, device=device)
    out.refs = wp.zeros((1, scene.jumps.shape[1]), dtype=int, device=device)
    box = wp.array([1 << 30] * 3 + [-(1 << 30)] * 3, dtype=int, device=device)
    launch(_bounds, scene.n, [scene.attrs, box], device)
    launch(_root, 1, [box, out.nodes, scene.n], device)
    return out
