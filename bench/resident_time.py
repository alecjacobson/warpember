"""Time resident CUDA A−B on all 1,000 manifest pairs in 20 batches of 50.

Run each --batch 0..19 separately under the cooperative exclusive GPU lock
after inspecting visible activity. Use --rows for standalone smoke tests.
--summary --checks DIR validates the entire campaign offline against the
resident_check logs and the seven-repeat archived CUDA series.

Decode and hash input assets before timing. Measure allocation and capture
with a synchronized host clock on the bound scene. Keep every attempt,
doubling capacity after exhaustion. For the successful graph, take two warmups
then seven independent launches. CUDA events bracket launch, and wall time
includes event submission and device synchronization. Read status and the
packed result afterwards. In a separate series, time two warmups then seven
fresh one-shot calls from decoded host arrays through import, allocation,
capture, solve, status and full download. Hash every output outside timing.

Each time and digest array starts with both warmups. Summarize per-case
medians on paired successes. Throughput divides total input triangles by
summed medians. Speedups divide archived CUDA times by new times, using the
geometric mean and a 95% paired percentile bootstrap over cases (2,000 draws,
seed 3530181). The archives include host-driven solver work in their event
intervals. No overlap between calls is measured. Cgroup counters include
other CPU activity. Restricted MIG visibility precludes proving isolation.
"""

import argparse
import itertools
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require

from .groups import groups, verify_batches
from .pairs import SEED, catalog, cpu_stats, digest, failure, load_asset, machine, prepare
from .recover import REPO, sha

WARMUPS, REPS = 2, 7
BATCHES = groups(50, set())
TIMES = ("ms", "wall_ms", "end_to_end_ms")


def _medians(row):
    return {key: median(row[key][WARMUPS:]) for key in TIMES}


def _fresh(meshes, device):
    wp.synchronize_device(device)
    start = perf_counter_ns()
    scene = prepare(meshes, device)
    result = ew.boolean(scene, ew.DIFFERENCE)
    data = result.numpy()
    wp.synchronize_device(device)
    elapsed = (perf_counter_ns() - start) * 1e-6
    return elapsed, digest(data), result.stats["retries"]


def _measure(meshes, device, row):
    scene = prepare(meshes, device)
    row["snapped_hash"] = digest({"corners": scene.corners.numpy()})
    row.update(attempts=[], ms=[], wall_ms=[], digests=[], end_to_end_ms=[], fresh_digests=[], fresh_retries=[])
    begin, end = [wp.Event(device, enable_timing=True) for _ in range(2)]
    capacity = None
    for attempt in range(7):
        wp.synchronize_device(device)
        start = perf_counter_ns()
        plan = ew.PairPlan(scene, ew.DIFFERENCE, capacity=capacity)
        wp.synchronize_device(device)
        setup = (perf_counter_ns() - start) * 1e-6
        info = {"capacity": plan.capacity, "setup_ms": setup}
        row["attempts"].append(info)
        for rep in range(WARMUPS + REPS):
            wp.synchronize_device(device)
            start = perf_counter_ns()
            wp.record_event(begin)
            plan.launch()
            wp.record_event(end)
            wp.synchronize_device(device)
            wall = (perf_counter_ns() - start) * 1e-6
            elapsed = wp.get_event_elapsed_time(begin, end)
            try:
                result = plan.mesh()
            except ew.GeometryError as exc:
                info.update(status=exc.status.value, detail=str(exc), ms=elapsed, wall_ms=wall)
                if exc.status != ew.Status.CAPACITY or rep or attempt == 6:
                    raise
                capacity = 2 * plan.capacity
                del plan
                break
            row["ms"].append(elapsed)
            row["wall_ms"].append(wall)
            row["digests"].append(digest(result.numpy()))
            del result
        else:
            info["status"] = "OK"
            del plan, scene
            break
    for _ in range(WARMUPS + REPS):
        elapsed, fingerprint, retries = _fresh(meshes, device)
        row["end_to_end_ms"].append(elapsed)
        row["fresh_digests"].append(fingerprint)
        row["fresh_retries"].append(retries)
    require(len(set(row["digests"] + row["fresh_digests"])) == 1, "Packed outputs changed across calls")
    row.update(status="OK", medians=_medians(row))


def run(out, rows, npz, device):
    """Write immutable batch logs, including all failed rows and capacity attempts."""
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= 1000:
        raise ValueError("Choose distinct indices in 0..999")
    device = wp.get_device(device)
    if not device.is_cuda:
        raise ValueError("Timing requires a CUDA device")
    cases, assets = catalog()
    preflight = list(map(json.loads, (REPO / "bench/evidence/preflight-cpu/imports.jsonl").read_text().splitlines()))
    sources = [
        *sorted((REPO / "ember_warp").glob("*.py")),
        *(REPO / f"bench/{name}.py" for name in ("resident_time", "groups", "pairs", "recover")),
        REPO / "cases/pairs.jsonl",
        REPO / "cases/pairs-assets.jsonl",
    ]
    out.mkdir(exist_ok=False, parents=True)
    meta = {
        "machine": machine(device),
        "requested": rows,
        "seed": SEED,
        "warmups": WARMUPS,
        "repetitions": REPS,
        "input": "npz" if npz else "raw",
        "sources": {str(p.relative_to(REPO)): sha(p.read_bytes()) for p in sources},
    }
    failed = 0
    log = out / "timings.jsonl"
    with wp.ScopedDevice(device), log.open("x") as stream:
        for i in rows:
            case = cases[i]
            row = {k: case[k] for k in ("source_row", "case_id", "nA", "nB")}
            try:
                meshes = [(*load_asset(assets[case[k]], npz), case["transform_" + k]) for k in "ab"]
                _measure(meshes, device, row)
                require(row["snapped_hash"] == preflight[i].get("snapped_hash"), "Changed snapped geometry")
            except (AssertionError, ValueError, OSError, RuntimeError, MemoryError) as exc:
                row.update(failure(exc))
                if not (row["status"] == preflight[i]["status"] == "INVALID_INPUT" and "collapsed" in str(exc)):
                    failed += 1
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(row["case_id"], row["status"], row.get("medians", row.get("detail")), flush=True)
    meta.update(cpu_end=cpu_stats(), failed=failed, timings_sha256=sha(log.read_bytes()))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return failed


def _records(root, name):
    """Verify batch logs and reject mixed revisions, altered ordering or missing rows."""
    records, counters = {}, Counter()
    protocol = None
    folders = sorted(root.glob("b[0-9][0-9]"))
    for batch, folder in enumerate(folders):
        meta = json.loads((folder / "manifest.json").read_bytes())
        log = (folder / f"{name}.jsonl").read_bytes()
        require(meta[f"{name}_sha256"] == sha(log) and not meta["failed"], f"Bad batch {folder}")
        rows = list(map(json.loads, log.splitlines()))
        indices = [r["source_row"] for r in rows]
        require(meta["requested"] == indices and meta["seed"] == SEED, f"Changed protocol in {folder}")
        host = meta["machine"]
        setup = (meta["sources"], meta["input"], host["device"], host["model"], host["warp"], host["cpu"]["quota"])
        if protocol is not None:
            require(setup == protocol, f"Mixed campaign conditions in {folder}")
        protocol = setup
        require(
            host["device"] == "cuda:0" and host["cpu"]["quota"] == meta["cpu_end"]["quota"], "Device or quota changed"
        )
        if name == "timings":
            require(indices == BATCHES[batch] and folder.name == f"b{batch:02}", "Wrong batch")
            require((meta["warmups"], meta["repetitions"]) == (WARMUPS, REPS), "Wrong repeat counts")
        for sign, sample in ((-1, host["cpu"]), (1, meta["cpu_end"])):
            for line in sample["usage"].splitlines():
                field, value = line.split()
                if field in {"nr_periods", "nr_throttled", "throttled_usec"}:
                    counters[field] += sign * int(value)
        for row in rows:
            i = row["source_row"]
            require(i not in records and row["case_id"] == f"pair-{i:04d}", f"Invalid row {i}")
            records[i] = row
    require(set(records) == set(range(1000)), f"Incomplete {name} campaign")
    return records, counters


def _metrics(values, triangles):
    times = np.asarray(values)
    require(np.all(np.isfinite(times) & (times > 0)), "Invalid timing")
    return {
        "p50_ms": float(np.median(times)),
        "p95_ms": float(np.quantile(times, 0.95)),
        "geomean_ms": float(np.exp(np.log(times).mean())),
        "triangles_per_second": float(1000 * triangles / times.sum()),
    }


def summarize(out, checks):
    """Join every timing to its validated native output and historical latency."""
    from figures.reproduce import paired

    root = REPO / "evidence"
    old = verify_batches(sorted((root / "latency").glob("b*")) + sorted((root / "policy").glob("ablations-*")), REPS)
    verified, _ = _records(checks, "checks")
    rows, counters = _records(out, "timings")
    successful = []
    for i, r in sorted(rows.items()):
        ref, base = verified[i], old[i]
        require(ref["matched"] and r["status"] == ref["status"] == base["status"], f"Status mismatch on {i}")
        require(
            base["device"] == "cuda:0" and all(r[k] == base[k] for k in ("nA", "nB", "case_id")),
            f"Input mismatch on {i}",
        )
        if r["status"] != "OK":
            require(r["status"] == "INVALID_INPUT" and "collapsed" in r["detail"], f"Unexpected failure on {i}")
            continue
        require(r["snapped_hash"] == ref["snapped_hash"] == base["snapped_hash"], f"Snap changed on {i}")
        require(ref["verified"] == "OK" and ref["overlay"]["residual_events"] == 0, f"Missing geometry check on {i}")
        require(ref["cuda_digest"] == ref["regenerated_digest"] == base["digest"], f"Archive changed on {i}")
        require(ref["digest"] == ref["repeat_digest"], f"Repeated reference changed on {i}")
        for key in ("digests", "fresh_digests"):
            require(r[key] == [ref["digest"]] * (WARMUPS + REPS), f"Output mismatch on {i} in {key}")
        attempts = r["attempts"]
        require(attempts[-1]["status"] == "OK", f"Unsuccessful setup on {i}")
        require(r["fresh_retries"] == [len(attempts) - 1] * (WARMUPS + REPS), f"One-shot capacity changed on {i}")
        for a, b in itertools.pairwise(attempts):
            require(a["status"] == "CAPACITY" and b["capacity"] == 2 * a["capacity"], f"Bad retry on {i}")
        for key in TIMES:
            t = np.asarray(r[key])
            require(t.shape == (WARMUPS + REPS,) and np.all(np.isfinite(t) & (t > 0)), f"Invalid {key} on {i}")
        require(r["medians"] == _medians(r), f"Changed medians on {i}")
        successful.append(i)
    triangles = sum(rows[i]["nA"] + rows[i]["nB"] for i in successful)
    summary = {
        "outcomes": Counter(r["status"] for r in rows.values()),
        "triangles": triangles,
        "verified_outputs": 2 * (WARMUPS + REPS) * len(successful),
        "cgroup_deltas": counters,
        "retries": sum(len(rows[i]["attempts"]) - 1 for i in successful),
        "setup": _metrics([sum(a["setup_ms"] for a in rows[i]["attempts"]) for i in successful], triangles),
    }
    for key in TIMES:
        current = {i: {"ms": rows[i]["medians"][key], "snapped_hash": rows[i]["snapped_hash"]} for i in successful}
        summary[key] = _metrics([r["ms"] for r in current.values()], triangles)
        if key != "wall_ms":
            archived = {i: {"ms": old[i][key], "snapped_hash": old[i]["snapped_hash"]} for i in successful}
            ratio = paired(archived, current)
            ratio.pop("paired_slowdown_percent")
            summary[key]["archive"] = _metrics([r["ms"] for r in archived.values()], triangles)
            summary[key]["speedup"] = ratio
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    parser.add_argument("--checks", type=Path)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--rows", type=int, nargs="+")
    method.add_argument("--batch", type=int, choices=range(len(BATCHES)))
    method.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        if not args.checks:
            parser.error("--summary requires --checks pointing to resident_check batches")
        summarize(args.out, args.checks)
    else:
        selected = args.rows if args.batch is None else BATCHES[args.batch]
        output = args.out if args.batch is None else args.out / f"b{args.batch:02}"
        raise SystemExit(int(bool(run(output, selected, args.npz, args.device))))
