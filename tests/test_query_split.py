"""Exercise the split BVH traversal and its queue recovery boundary."""

from dataclasses import replace

import numpy as np
import warp as wp

from ember_warp import hits, query, tree
from ember_warp.rings import data
from tests import test_query

device = test_query.device


def test_split_threshold(device):
    """Cross the walk threshold with an uneven tree and a changing active prefix."""
    n = 34
    points = np.tile(np.int32([[0, 0, 0], [4, 0, 0], [0, 4, 0]]), (n, 1, 1))
    points[:, :, 2] = np.arange(n)[:, None]
    # An early leaf beside a large branch must still be visited exactly once.
    points[-1, :, 2] = 1000000
    attrs = data(n, device)
    attrs.corners.assign(points)
    attrs.operand.zero_()
    bvh = tree.build(tree.allocate(n, device), attrs.corners)
    size = query._SPLIT_LIMIT + 1
    work = query.allocate(size, device)
    g = hits.Geometry()
    g.queries = work.queries
    g.attrs = attrs
    g.owner = wp.zeros(size, dtype=int, device=device)
    g.winding = wp.zeros((size, 5), dtype=int, device=device)
    g.queries.lo.fill_(wp.vec3i(1, 1, -1))
    g.queries.hi.fill_(wp.vec3i(1, 1, 1 << 26))
    g.queries.info.fill_(wp.vec4l(2, 1, 1, 1))
    for overflow in (False, True):
        active = replace(work, pairs=work.pairs[:1]) if overflow else work
        for count in (size, size - 1):
            g.winding.zero_()
            work.totals.zero_()
            g.queries.count.fill_(count)
            query.find(active, bvh, g)
            np.testing.assert_equal(work.totals.numpy()[1], int(overflow))
            if not overflow:
                # Only split walks keep the root as their restart point.
                np.testing.assert_equal(work.carry.numpy()[:count], -1 if count == size else 0)
            expected = np.zeros((size, 5), dtype=np.int32)
            expected[:count, 0] = n - 1
            np.testing.assert_array_equal(g.winding.numpy(), expected)
