"""Check the exact two-operand fallback against the global winding solver."""

import os

import numpy as np
import pytest
import warp as wp

import ember_warp as ew
from cases.fixtures import box, coplanar, nested, reverse, sliver, soup
from ember_warp.bsp import solve
from ember_warp.corner import trace
from ember_warp.frontier import root
from ember_warp.rings import Soup
from ember_warp.trace import classify


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


@wp.kernel(enable_backward=False)
def _classify_kernel(cells: Soup, operand: wp.array[int], result: wp.array[wp.vec4i]):
    i = wp.tid()
    result[i] = trace(cells.planes, cells.edges, cells.rings[i], operand)


def test_corner_trace(device):
    """Match global symbolic rays on thin cells, signed nested shells and canceled owners."""
    shape = box((-4, -3, -2), (5, 6, 7))
    overlap = [soup([shape, reverse(shape)]), shape]
    config = ew.Config(fast_trace=False, shortcuts=False, max_depth=0)
    for shapes in (sliver(), nested(True), coplanar(4, True), overlap):
        scene = ew.bind([ew.import_triangles(*mesh, device=device) for mesh in shapes])
        level = root(scene)
        stats = {"retries": 0, "cells": 0, "scratch_bytes": 0, "rescues": 0}
        for cells, ids in solve(level, config, stats):
            n = len(cells.rings)
            result = wp.empty(n, dtype=wp.vec4i, device=device)
            wp.launch(_classify_kernel, n, inputs=[cells, scene.operand, result], device=device)
            front, back, active = classify(scene, level, cells, ids, config, stats)
            expected = np.column_stack([front.numpy(), back.numpy()])
            expected[active.numpy() == 0] = [-2147483647, 0, 0, 0]
            np.testing.assert_array_equal(result.numpy(), expected)
            if shapes is overlap:
                np.testing.assert_equal(np.count_nonzero(active.numpy() == 0), 24)
                np.testing.assert_array_equal(expected[active.numpy() == 1], np.tile([0, 0, 0, 1], (12, 1)))
        np.testing.assert_equal(stats["rescues"], stats["cells"])
        np.testing.assert_array_less(0, stats["rescues"])


def test_singular_corner(device):
    """Report an invalid projection when the two incident bounds coincide."""
    shape = ew.import_triangles(*box((0, 0, 0), (1, 1, 1)), device=device)
    edges = shape.edges.numpy().copy()
    edges[0] = edges[2]
    invalid = Soup()
    invalid.planes = shape.planes
    invalid.rings = shape.rings
    invalid.edges = wp.array(edges, dtype=int, device=device)
    result = wp.empty(1, dtype=wp.vec4i, device=device)
    wp.launch(_classify_kernel, 1, inputs=[invalid, shape.operand, result], device=device)
    np.testing.assert_array_equal(result.numpy(), [[2147483647, 0, 0, 0]])
