"""Join the three complete pair trials and verify their provenance and geometric results."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from figures.reproduce import paired

from .groups import verify_batches
from .recover import REPO


def load_trial(paths, repetitions, device, reference):
    """Verify manifest, device, input, status, native results and timing completeness."""
    records = verify_batches(paths, repetitions)
    successful = {}
    for i, sample in records.items():
        original = reference[i]
        for field in ("case_id", "snapped_hash", "status", "frame"):
            if original.get(field) != sample.get(field):
                raise ValueError(f"Preflight and measurement disagree on {field} at row {i}")
        if sample["device"] != device:
            raise ValueError(f"Wrong device at row {i}")
        if sample["status"] == "OK":
            successful[sample["case_id"]] = sample
    throttling = Counter()
    for path in paths:
        start = json.loads((path / "config.json").read_bytes())["machine"]["cpu"]
        end = json.loads((path / "summary.json").read_bytes())["cpu_end"]
        if start["quota"] != end["quota"]:
            raise ValueError(f"CPU quota changed in {path}")
        for sign, point in ((-1, start), (1, end)):
            for line in point["usage"].splitlines():
                name, value = line.split()
                if name in {"nr_periods", "nr_throttled", "throttled_usec"}:
                    throttling[name] += sign * int(value)
    summary = {
        "jobs": len(paths),
        "outcomes": Counter(r["status"] for r in records.values()),
        "witnesses": sum(len(s["sampled_patches"]) for s in successful.values()),
        "cgroup_deltas": throttling,
    }
    return successful, summary


def join(trials, original):
    """Emit one row per original index and identify every nonidentical native output."""
    for i, ref in enumerate(original):
        key = ref["case_id"]
        row = {"index": i, "case_id": key, "status": ref["status"]}
        if ref["status"] == "OK":
            samples = [r[key] for r in trials.values()]
            if any(len({r[k] for r in samples}) != 1 for k in ("case_hash", "nA", "nB", "snapped_hash")):
                raise ValueError(f"Inconsistent source at {key}")
            if trials["cuda"][key]["digest"] != trials["repeated"][key]["digest"]:
                raise ValueError(f"Inconsistent GPU digest at {key}")
            row.update(nA=samples[0]["nA"], nB=samples[0]["nB"], packed_equal=len({s["digest"] for s in samples}) == 1)
            for name, records in trials.items():
                for field in ("n", "ms", "end_to_end_ms"):
                    row[f"{name}_{field}"] = records[key][field]
        yield row


def audit(root, out):
    """Require all 1,000 original cases in each protocol and report paired resident ratios."""
    original = list(map(json.loads, (REPO / "bench/evidence/preflight-cpu/imports.jsonl").read_text().splitlines()))
    if len(original) != 1000:
        raise ValueError("Missing preflight data")
    trials = {}
    summary = {}
    for name, path, reps, device in (
        ("cpu", "cpu", 1, "cpu"),
        ("cuda", "survey", 1, "cuda:0"),
        ("repeated", "latency", 7, "cuda:0"),
    ):
        paths = sorted((root / path).glob("b*"))
        if reps > 1:
            paths += sorted((root / "policy").glob("ablations-*"))
        trials[name], summary[name] = load_trial(paths, reps, device, original)
    rows = list(join(trials, original))
    summary["different_packing"] = [r["case_id"] for r in rows if r.get("packed_equal") is False]
    for label, numerator, denominator in (("cpu_over_cuda", "cpu", "cuda"), ("repeated_over_cuda", "repeated", "cuda")):
        ratio = paired(trials[numerator], trials[denominator])
        ratio.pop("paired_slowdown_percent")
        summary[label] = ratio
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (out / "consistency.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("evidence"))
    parser.add_argument("--out", type=Path, default=Path("runs/join"))
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.out), indent=2))
