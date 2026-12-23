"""Check matched CUDA timing comparisons without GPU execution."""

import json

import numpy as np
import pytest

from bench import accelerated_report as report


def test_paired_timings(tmp_path, monkeypatch):
    """Require the same full population, partition and rejection before comparing speed."""
    previous = tmp_path / "before.csv"
    previous.write_text(
        "case_id,nA,nB,status,splits,resident_ms,replace_ms,indexed_ms\n"
        "a,2,3,OK,1,6,2,0.5\nb,4,3,INVALID_INPUT,,,,\nc,3,2,OK,0,2,2,1\n"
    )
    rows = [
        {
            "case_id": "a",
            "nA": 2,
            "nB": 3,
            "status": "OK",
            "splits": 1,
            "resident_ms": 1.5,
            "replace_ms": 2,
            "indexed_ms": 1,
        },
        {"case_id": "b", "nA": 4, "nB": 3, "status": "INVALID_INPUT"},
        {
            "case_id": "c",
            "nA": 3,
            "nB": 2,
            "status": "OK",
            "splits": 0,
            "resident_ms": 2,
            "replace_ms": 2,
            "indexed_ms": 1,
        },
    ]
    monkeypatch.setattr(report, "OUT", tmp_path)
    report._progress(previous, rows)
    data = json.loads((tmp_path / "progress.json").read_text())
    np.testing.assert_equal((data["accepted"], data["rejected"]), (2, 1))
    np.testing.assert_allclose(data["resident_ms"]["geometric_speedup"], 2)
    np.testing.assert_equal(data["indexed_ms"]["slower"], 1)
    with pytest.raises(AssertionError, match="population"):
        report._progress(previous, rows[:2])
    with pytest.raises(AssertionError, match="case_id"):
        report._progress(previous, rows[::-1])
    with pytest.raises(AssertionError, match="status"):
        report._progress(previous, [rows[0], dict(rows[1], status="OK"), rows[2]])
    with pytest.raises(AssertionError, match="subdivision"):
        report._progress(previous, [dict(rows[0], splits=2), *rows[1:]])
