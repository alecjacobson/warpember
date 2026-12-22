"""Check swept-tool continuity and cumulative subtraction at first contact."""

import json
from fractions import Fraction
from itertools import pairwise

import numpy as np

from bench.milling import run_milling


def test_milling_entry(tmp_path):
    """Cut through the first skew stock face and verify the checkpoint continuation."""
    path = run_milling("cpu", tmp_path, steps=12, save_checkpoints=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    np.testing.assert_array_equal([r["step"] for r in rows], np.arange(1, 13))
    np.testing.assert_array_equal([r["status"] for r in rows], ["OK"] * 12)
    np.testing.assert_equal(rows[1]["continued_from"], 1)
    np.testing.assert_equal(rows[0]["removed"], "0")
    volumes = [Fraction(r["volume"]) for r in rows]
    np.testing.assert_array_equal(
        [a - b for a, b in pairwise(volumes)], [Fraction(r["removed"]) for r in rows[1:]]
    )
    np.testing.assert_equal(volumes[0] > volumes[-1], True)
    np.testing.assert_equal((tmp_path / "checkpoints/stock-012.npz").exists(), True)
