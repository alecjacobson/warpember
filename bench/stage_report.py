"""Audit all indexed stage batches offline and write summary.json under --out.

Use the median of seven measured samples after two warmups for each series.
Compare intact graphs by the paired control/unconditional ratio, with a 95%
percentile interval from 2,000 case bootstrap draws (seed 3530181). For cost
attribution sum the four stage medians per case. Report the partition share
of that instrumented total and the overhead relative to the intact control.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tests.oracle import require

from . import accelerated, prepared
from .pairs import SEED, catalog
from .recover import REPO, sha
from .resident_time import BATCHES, REPS, WARMUPS

STAGES = ("contacts", "partition", "classify", "publish")
SERIES = ("control", "unconditional", *STAGES)
CHECKED = 3 * accelerated.COUNT


def _sources():
    return {
        **accelerated._sources(),
        **{p: sha((REPO / p).read_bytes()) for p in ("bench/prepared.py", "bench/stages.py")},
    }


def _audit(row, case, ref):
    i = case["source_row"]
    require(all(row[k] == case[k] for k in ("case_id", "source_row", "nA", "nB")), f"Changed case {i}")
    require(row["status"] == ref["status"], f"Changed status on {i}")
    if row["status"] != "OK":
        require(row["status"] == "INVALID_INPUT" and row["detail"] == ref["detail"], f"Changed rejection on {i}")
        require("ms" not in row and "checked" not in row, f"Timed rejection on {i}")
        return None
    require(row["digest"] == ref["digest"] and row["snapped_hash"] == ref["snapped_hash"], f"Changed geometry on {i}")
    require(row["checked"] == CHECKED, f"Missing checks on {i}")
    levels = row["levels"]
    require(type(levels) is int and levels == ref["stats"]["levels"] and levels >= 0, f"Changed levels on {i}")
    require(row["ms"].keys() == set(SERIES), f"Changed series on {i}")
    return {"levels": levels, **{k: accelerated._median(row["ms"][k]) for k in SERIES}}


def _metrics(rows):
    if not rows:
        return {"count": 0}
    times = {k: np.array([row[k] for row in rows], dtype=float) for k in SERIES}
    times["split"] = sum(times[k] for k in STAGES)
    # Attribute intact latency in proportion to the measured stage
    # medians. Apply each hypothetical saving before aggregating cases.
    scenarios = {
        "partition_2x": times["partition"] / 2,
        "partition_3x": times["partition"] * (2 / 3),
        "partition_and_classification_2x": (times["partition"] + times["classify"]) / 2,
    }
    model = {
        key: float(np.exp(np.log(times["control"] * (1 - saved / times["split"])).mean()))
        for key, saved in scenarios.items()
    }
    speed = np.log(times["control"] / times["unconditional"])
    draws = np.random.default_rng(SEED).choice(speed, size=(prepared.DRAWS, len(rows)))
    return {
        "count": len(rows),
        "unconditional_faster": int((speed > 0).sum()),
        "geomean_ms": {k: float(np.exp(np.log(t).mean())) for k, t in times.items()},
        "geomean_speedup": float(np.exp(speed.mean())),
        "speedup_interval95": prepared._interval(np.exp(draws.mean(axis=1))),
        "estimated_geomean_ms": model,
        "stage_shares": {k: float(times[k].sum() / times["split"].sum()) for k in STAGES},
        "split_overhead_fraction": float(times["split"].sum() / times["control"].sum() - 1),
        "geomean_split_over_control": float(np.exp(np.log(times["split"] / times["control"]).mean())),
    }


def summarize(out):
    """Verify hashes, ordering and exact results before summarizing accepted cases."""
    folders = [out / f"b{i:02}" for i in range(len(BATCHES))]
    require(sorted(out.glob("b[0-9][0-9]")) == folders, "Missing or extra batches")
    checks, sources = prepared._reference(), _sources()
    cases, _ = catalog()
    accepted, rejected = [], []
    protocol = None
    counters = Counter()
    for folder, indices in zip(folders, BATCHES, strict=True):
        meta = json.loads((folder / "manifest.json").read_bytes())
        raw = (folder / "timings.jsonl").read_bytes()
        require(meta["sources"] == sources and meta["timings_sha256"] == sha(raw), f"Changed files in {folder}")
        require((meta["warmups"], meta["repetitions"]) == (WARMUPS, REPS), f"Changed repeats in {folder}")
        host, end = meta["machine"], meta["cpu_end"]
        current = (host["model"], host["warp"], host["cpu"]["quota"])
        require(host["device"] == "cuda:0" and current[-1] == end["quota"], f"Changed device or quota in {folder}")
        require(protocol is None or protocol == current, f"Mixed campaign conditions in {folder}")
        protocol = current
        for sign, sample in ((-1, host["cpu"]), (1, end)):
            for line in sample["usage"].splitlines():
                key, value = line.split()
                if key in {"nr_periods", "nr_throttled", "throttled_usec"}:
                    counters[key] += sign * int(value)
        rows = list(map(json.loads, raw.splitlines()))
        require(meta["requested"] == indices == [r["source_row"] for r in rows], f"Changed order in {folder}")
        for row, i in zip(rows, indices, strict=True):
            sample = _audit(row, cases[i], checks[i])
            if sample is None:
                rejected.append(i)
            else:
                accepted.append(sample)
    groups = {"0": [], "1-16": [], ">16": []}
    for row in accepted:
        level = row["levels"]
        groups["0" if level == 0 else "1-16" if level <= 16 else ">16"].append(row)
    summary = {
        "all": _metrics(accepted),
        "by_levels": {key: _metrics(group) for key, group in groups.items()},
        "rejected": sorted(rejected),
        "checked_outputs": CHECKED * len(accepted),
        "cgroup_deltas": counters,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(summarize(parser.parse_args().out), indent=2, allow_nan=False))
