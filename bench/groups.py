"""Divide the fixed 1,000-row survey into replayable, bounded measurement jobs."""

import argparse
import json
import random
import statistics
from pathlib import Path

from .pairs import SEED
from .recover import REPO, sha


def groups(count, skip):
    """Select batches before the driver's seeded shuffle within each batch."""
    if count <= 0:
        raise ValueError("Batch size must be positive")
    rows = [i for i in range(1000) if i not in skip]
    random.Random(SEED).shuffle(rows)
    return [rows[i : i + count] for i in range(0, len(rows), count)]


def verify_batches(paths, expected):
    """Verify complete measured intervals and keep failed attempts in the denominator."""
    rows = {}
    inputs = {
        field: sha((REPO / "cases" / path).read_bytes())
        for field, path in (("pairs_sha256", "pairs.jsonl"), ("assets_sha256", "pairs-assets.jsonl"))
    }
    protocol = None
    for p in paths:
        raw = p / "raw.jsonl"
        meta = json.loads((p / "config.json").read_text())
        summary = json.loads((p / "summary.json").read_text())
        if sha(raw.read_bytes()) != summary["raw_sha256"]:
            raise ValueError(f"Changed raw log in {p}")
        if meta["repetitions"] != expected or "all" not in meta["variants"]:
            raise ValueError(f"Unexpected protocol in {p}")
        if any(meta[k] != v for k, v in inputs.items()):
            raise ValueError(f"Catalog mismatch in {p}")
        parameters = (meta["seed"], meta["warmups"], meta["variants"]["all"], meta["input"], meta["machine"]["device"])
        if protocol is None:
            protocol = parameters
        if protocol != parameters or meta["seed"] != SEED:
            raise ValueError(f"Mixed timing protocols in {p}")
        records = [sample for sample in map(json.loads, raw.read_text().splitlines()) if sample["variant"] == "all"]
        if list(dict.fromkeys(r["source_row"] for r in records)) != meta["requested"]:
            raise ValueError(f"Changed order or missing rows in {p}")
        for i in meta["requested"]:
            if i in rows:
                raise ValueError(f"Repeated row {i}")
            selected = [s for s in records if s["source_row"] == i]
            if any(
                s["case_id"] != f"pair-{i:04d}" or s["device"] != meta["machine"]["device"] or s["reps"] != expected
                for s in selected
            ):
                raise ValueError(f"Invalid measurement key at {i}")
            bad = [s for s in selected if s["status"] != "OK"]
            if bad:
                if len(bad) > 1 or bad[0] is not selected[-1]:
                    raise ValueError(f"Unexpected failure record on row {i}")
                rows[i] = bad[0]
                continue
            measured = [s for s in selected if s["phase"] == "measured"]
            if [s["repetition"] for s in measured] != list(range(expected)) or len(
                {s["digest"] for s in selected}
            ) != 1:
                raise ValueError(f"Missing or inconsistent result on row {i}")
            if len([s for s in selected if s["phase"] == "warmup"]) != meta["warmups"]:
                raise ValueError(f"Missing warm-up for row {i}")
            if len({s["snapped_hash"] for s in selected}) != 1 or any(
                s.get("sampled_patches") is None for s in measured
            ):
                raise ValueError(f"Missing input digest or winding check at {i}")
            rows[i] = dict(
                measured[0], **{key: statistics.median(s[key] for s in measured) for key in ("ms", "end_to_end_ms")}
            )
    if set(rows) != set(range(1000)):
        raise ValueError(f"Missing {1000 - len(rows)} rows")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--skip", type=int, nargs="*", default=[])
    parser.add_argument("--verify", type=Path, nargs="+")
    parser.add_argument("--reps", type=int, default=7)
    args = parser.parse_args()
    if args.verify:
        result = verify_batches(args.verify, args.reps)
        print(f"{sum(row['status'] == 'OK' for row in result.values())} of 1000 successful")
    else:
        for batch in groups(args.size, set(args.skip)):
            print(*batch)
