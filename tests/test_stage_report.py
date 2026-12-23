"""Audit the stage comparison using synthetic CPU-only evidence."""

import json

import numpy as np
import pytest

from bench import stage_report as report


def _row(i, levels, values):
    return {
        "case_id": f"pair-{i:04d}",
        "source_row": i,
        "nA": 2,
        "nB": 4,
        "status": "OK",
        "levels": levels,
        "checked": 27,
        "digest": "result",
        "snapped_hash": "input",
        "ms": {k: [1000, 1000, *([v] * 4), 100, 100, 100] for k, v in zip(report.SERIES, values, strict=True)},
    }


def test_stage_report(tmp_path, monkeypatch):
    """Group by exact level boundaries and compare paired medians before summing stage costs."""
    rows = [_row(i, level, (4, 2, 1, 2, 1, 1)) for i, level in enumerate((0, 1, 16))]
    rows.append(_row(3, 17, (8, 16, 2, 4, 2, 4)))
    rows.append(
        {
            "case_id": "pair-0004",
            "source_row": 4,
            "nA": 2,
            "nB": 4,
            "status": "INVALID_INPUT",
            "detail": "collapsed face",
        }
    )
    checks = {i: dict(r, stats={"levels": r.get("levels")}) for i, r in enumerate(rows)}
    monkeypatch.setattr(report.prepared, "_reference", lambda: checks)
    monkeypatch.setattr(report, "catalog", lambda: (rows, {}))
    monkeypatch.setattr(report, "BATCHES", [[0, 1, 2, 3, 4]])
    folder = tmp_path / "b00"
    folder.mkdir()
    raw = ("\n".join(map(json.dumps, rows)) + "\n").encode()
    (folder / "timings.jsonl").write_bytes(raw)
    cpu = {"quota": "4", "usage": "nr_throttled 1"}
    meta = {
        "machine": {"device": "cuda:0", "model": "test", "warp": "1", "cpu": cpu},
        "cpu_end": dict(cpu, usage="nr_throttled 3"),
        "repetitions": 7,
        "warmups": 2,
        "sources": report._sources(),
        "timings_sha256": report.sha(raw),
        "requested": list(checks),
    }
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(meta))
    report.summarize(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    np.testing.assert_equal(summary["cgroup_deltas"]["nr_throttled"], 2)
    np.testing.assert_equal(summary["rejected"], [4])
    np.testing.assert_equal(summary["checked_outputs"], 108)
    np.testing.assert_equal([g["count"] for g in summary["by_levels"].values()], [1, 2, 1])
    metrics = summary["all"]
    np.testing.assert_equal(metrics["unconditional_faster"], 3)
    np.testing.assert_allclose(metrics["geomean_ms"]["control"], (4**3 * 8) ** 0.25)
    np.testing.assert_allclose(metrics["geomean_speedup"], 2**0.5)
    np.testing.assert_allclose(metrics["stage_shares"]["partition"], 10 / 27)
    model = metrics["estimated_geomean_ms"]
    np.testing.assert_allclose(model["partition_2x"], ((4 * 4 / 5) ** 3 * (8 * 10 / 12)) ** 0.25)
    np.testing.assert_allclose(model["partition_3x"], ((4 * 11 / 15) ** 3 * (8 * 7 / 9)) ** 0.25)
    np.testing.assert_allclose(model["partition_and_classification_2x"], ((4 * 7 / 10) ** 3 * 6) ** 0.25)
    np.testing.assert_allclose(metrics["split_overhead_fraction"], 27 / 20 - 1)
    np.testing.assert_allclose(summary["by_levels"]["1-16"]["speedup_interval95"], [2, 2])

    for changed in ({"sources": {}}, {"timings_sha256": "bad"}, {"warmups": 3}, {"requested": [4, 3, 2, 1, 0]}):
        manifest.write_text(json.dumps({**meta, **changed}))
        with pytest.raises(AssertionError, match="Changed"):
            report.summarize(tmp_path)


def test_evidence_mismatch():
    """Reject wrong identities, changed validation, unexpected rejections and malformed series."""
    row = _row(0, 2, (1,) * 6)
    ref = dict(row, stats={"levels": 2})
    for key in ("source_row", "case_id", "nA", "nB", "checked", "levels", "status", "digest", "snapped_hash"):
        with pytest.raises(AssertionError):
            report._audit(dict(row, **{key: -1}), row, ref)
    for samples in ([], [1] * 8, [1] * 8 + [0], [float("nan")] * 9):
        with pytest.raises(AssertionError, match="event series"):
            report._audit(dict(row, ms=dict(row["ms"], publish=samples)), row, ref)
    bad = dict(row, status="INVALID_INPUT", detail="other")
    with pytest.raises(AssertionError, match="rejection"):
        report._audit(bad, row, dict(bad, detail="collapsed face"))
