"""Repeat the Figure 14 resident measurements and plot per-step medians."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .milling import STEPS, run_milling

WARMUPS = 2
REPETITIONS = 7
CHAINS = WARMUPS + REPETITIONS


def _directory(root, chain):
    return root / (f"warmup-{chain}" if chain <= WARMUPS else f"measured-{chain - WARMUPS}")


def _rows(file):
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(1, STEPS + 1)) or any(r["status"] != "OK" for r in rows):
        raise ValueError(f"Incomplete chain in {file}")
    return rows


def repeat(root, device, reference, first, last):
    """Measure a range of complete chains, each starting from an untouched stock cube."""
    if not 1 <= first <= last <= CHAINS:
        raise ValueError(f"Expected chain numbers 1 through {CHAINS}")
    run = root / device.split(":")[0]
    for chain in range(first, last + 1):
        if chain > 1:
            _rows(_directory(run, chain - 1) / "steps.jsonl")
        path = _directory(run, chain)
        path.mkdir(parents=True, exist_ok=False)
        try:
            run_milling(device=device, out=path, reference=reference)
        finally:
            # Keep all runs, including failures, outside the single-run
            # raw.jsonl convention used by the main figure ledger.
            if (path / "raw.jsonl").exists():
                (path / "raw.jsonl").rename(path / "steps.jsonl")
        times = [r["ms"] for r in _rows(path / "steps.jsonl")]
        print(f"{device} {path.name}   {len(times)} cuts   {sum(times):.2f} ms resident", flush=True)


def _usage(stats):
    return {key: int(count) for key, count in (line.split() for line in stats["usage"].splitlines())}


def summarize(root, reference):
    """Check every digest against the audited sequence and summarize the seven measured chains."""
    import matplotlib.pyplot as plt

    audited = _rows(reference)
    if any(r["geometry"] != "exact oriented overlay" for r in audited):
        raise ValueError("Expected the independently audited reference")
    summary = {
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "steps": STEPS,
        "warmups": WARMUPS,
        "repetitions": REPETITIONS,
    }
    fig, axes = plt.subplots(figsize=(9.2, 4.2), layout="constrained")
    x = np.arange(1, STEPS + 1)
    columns = {"step": x, "polygons": [r["n"] for r in audited]}
    settings = None
    for device, color in (("cpu", "#205775"), ("cuda", "#b65023")):
        samples = []
        throttles = []
        for chain in range(1, CHAINS + 1):
            path = _directory(root / device, chain)
            config = json.loads((path / "config.json").read_text())
            actual = config["config"], config["sources"]
            if settings is not None and settings != actual:
                raise ValueError(f"Different solver configuration or sources at {path}")
            settings = actual
            usage = _usage(config["cpu"])
            after = _usage(json.loads((path / "cpu-after.json").read_text()))
            throttles.append([after[k] - usage[k] for k in ("nr_throttled", "throttled_usec")])
            rows = _rows(path / "steps.jsonl")
            for row, expected in zip(rows, audited, strict=True):
                fields = ("step", "stock_hash", "tool_hash", "digest", "n", "edges", "planes", "volume", "removed")
                if row["device"].split(":")[0] != device or any(row[k] != expected[k] for k in fields):
                    raise ValueError(f"Audit mismatch at {path} step {row['step']}")
            if chain > WARMUPS:
                samples.append([r["ms"] for r in rows])
        times = np.asarray(samples)
        if not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError("Invalid resident latency")
        low, middle, high = np.percentile(times, [25, 50, 75], axis=0)
        for name, values in zip(("p25", "median", "p75"), (low, middle, high), strict=True):
            columns[f"{device}_{name}_ms"] = values
        summary[device] = {
            "chain_totals_ms": times.sum(axis=1).tolist(),
            "median_chain_total_ms": float(np.median(times.sum(axis=1))),
            "median_step_ms": float(np.median(middle)),
            "p95_step_ms": float(np.percentile(middle, 95)),
            "peak_step": int(x[middle.argmax()]),
            "peak_ms": float(middle.max()),
            "throttle_events_and_usec_including_warmups": np.sum(throttles, axis=0).tolist(),
        }
        axes.fill_between(x, low, high, color=color, alpha=0.22, linewidth=0)
        axes.plot(x, middle, color=color, label=device.upper(), linewidth=1.5)
    axes.set(xlabel="Subtraction step", ylabel="Resident latency (ms)", xlim=(1, STEPS), ylim=(0, None))
    axes.set_xticks([1, 45, 90, 135, 180, 225, 270])
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", alpha=0.25)
    axes.set_title("Triangular insert milling  ·  Median and middle 50% of seven runs", loc="left", pad=14)
    axes.legend(frameon=False, loc="upper left")
    fig.savefig(root / "medians.png", dpi=160)
    plt.close(fig)
    with (root / "steps.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", choices=("cpu", "cuda:0"))
    mode.add_argument("--plot", action="store_true")
    parser.add_argument("--reference", type=Path, default=Path("evidence/milling/raw.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/milling-repeated"))
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=CHAINS)
    args = parser.parse_args()
    if args.plot:
        summarize(args.out, args.reference)
    else:
        repeat(args.out, args.device, args.reference, args.first, args.last)
