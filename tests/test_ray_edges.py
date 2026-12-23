"""Exercise the single-word edge predicate at the signed grid extremes."""

import os

import numpy as np
import pytest
import warp as wp

from ember_warp.ray import _positive64, _positive_small


@wp.kernel(enable_backward=False)
def _edge_kernel(corners: wp.array2d[wp.vec3i], queries: wp.array[wp.vec3i], signs: wp.array[wp.vec2i]):
    i = wp.tid()
    a, b = corners[i, 0], corners[i, 1]
    q = queries[i]
    narrow = _positive_small(a, b, q[0], q[1], q[2])
    wide = _positive64(a, b, wp.int64(q[0]), wp.int64(q[1]), wp.int64(q[2]))
    signs[i] = wp.vec2i(narrow, int(wide))


@pytest.mark.parametrize(
    "device",
    [os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())],
)
def test_signed_edges(device):
    """Match both integer widths to unbounded arithmetic at ties and maximum displacements."""
    extent = (1 << 26) - 1
    endpoints, queries, expected = [], [], []
    for d in range(1, 9):
        for x0, y0 in [(-extent, -extent), (extent, extent)]:
            for dx, dy in [(extent, extent - 1), (0, extent), (extent, 0), (1, 1), (0, 0)]:
                sign = 1 if x0 < 0 else -1
                start = (x0, y0, 0)
                end = (x0 + sign * dx, y0 + sign * dy, 1)
                for a, b in [(start, end), (end, start)]:
                    for x, y in [(x0 * d, y0 * d), (-x0 * d, -y0 * d), (sign, 0), (0, sign), (0, 0)]:
                        u, v = b[0] - a[0], b[1] - a[1]
                        value = u * (y - d * a[1]) - v * (x - d * a[0])
                        positive = int((value, -v, u) > (0, 0, 0))
                        endpoints.append([a, b])
                        queries.append((x, y, d))
                        expected.append([positive, positive])
    corners = wp.array(np.int32(endpoints), dtype=wp.vec3i, device=device)
    points = wp.array(np.int32(queries), dtype=wp.vec3i, device=device)
    signs = wp.empty(len(queries), dtype=wp.vec2i, device=device)
    wp.launch(_edge_kernel, len(points), inputs=[corners, points, signs], device=device)
    np.testing.assert_array_equal(signs.numpy(), expected)
