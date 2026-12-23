"""Check exact finite triangle contact near both signed grid limits."""

import os
from itertools import permutations

import numpy as np
import pytest
import warp as wp

from tests.test_contact import _check


@pytest.fixture(
    params=[os.environ["EMBER_DEVICE"]] if "EMBER_DEVICE" in os.environ else ["cpu", *map(str, wp.get_cuda_devices())]
)
def device(request):
    return request.param


def test_extreme_origin(device):
    """Translate every corner to the origin across almost the entire signed coordinate range."""
    limit = (1 << 26) - 1
    first = [(-limit, 0, 0), (0, 0, 0), (0, limit, 0)]
    examples = [
        ([(limit, 0, 0), (0, 0, 0), (0, limit, 0)], 0),
        ([(limit, 0, 0), (0, 0, 0), (0, limit, limit)], 0),
        ([(-1, 0, 0), (limit - 1, 0, 0), (-1, limit, 0)], 4),
        ([(-1, 0, 0), (-1, limit, 0), (limit - 1, limit, limit)], 1),
        ([(-1, 0, 0), (-1, limit, -1), (limit - 1, 0, limit - 1)], 3),
        ([(-limit, 0, 0), (0, 0, -1), (0, 0, limit - 1)], 2),
    ]
    pairs, expected = [], []
    for second, mask in examples:
        for a in permutations(first):
            for b in permutations(second):
                pair = np.array([a, b])
                pairs.extend((pair, -pair))
                expected.extend((mask, mask))
    np.testing.assert_array_equal(_check(pairs, device), expected)
