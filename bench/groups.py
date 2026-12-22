"""Divide the fixed 1,000-row survey into replayable, bounded measurement jobs."""

import argparse
import json
import random
from pathlib import Path

from .pairs import SEED


def groups(count, skip):
    """Select batches before the driver's seeded shuffle within each batch."""
    rows = [i for i in range(1000) if i not in skip]
    random.Random(SEED).shuffle(rows)
    return [rows[i : i + count] for i in range(0, len(rows), count)]


def verify_batches(paths, expected):
    """Verify complete measured intervals and keep failed attempts in the denominator."""
    from .recover import sha

    rows = {}
    for p in paths:
        raw = p / "raw.jsonl"
        meta = json.loads((p / "config.json").read_text())
        summary = json.loads((p / "summary.json").read_text())
        if sha(raw.read_bytes()) != summary["raw_sha256"]:
            raise ValueError(f"Changed raw log in {p}")
        if meta["repetitions"] != expected or "all" not in meta["variants"]:
            raise ValueError(f"Unexpected protocol in {p}")
        records = [sample for sample in map(json.loads, raw.read_text().splitlines()) if sample["variant"] == "all"]
        for i in meta["requested"]:
            if i in rows:
                raise ValueError(f"Repeated row {i}")
            selected = [s for s in records if s["source_row"] == i]
            bad = [s for s in selected if s["status"] != "OK"]
            if bad:
                rows[i] = bad[0]
                continue
            measured = [s for s in selected if s["phase"] == "measured"]
            if [s["repetition"] for s in measured] != list(range(expected)) or len(
                {s["digest"] for s in selected}
            ) != 1:
                raise ValueError(f"Missing or inconsistent result on row {i}")
            if len([s for s in selected if s["phase"] == "warmup"]) != meta["warmups"]:
                raise ValueError(f"Missing warm-up for row {i}")
            rows[i] = measured[0]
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
