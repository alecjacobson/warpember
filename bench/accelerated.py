"""Compare CUDA graph replay and device input replacement on the strict pair suite.

Run each --batch 0..19 separately under the exclusive GPU lock after checking
visible activity. Use --rows for a standalone smoke test, --summary for the
offline campaign audit. Use a new --out directory per campaign.

Measure individual A−B launches between CUDA events. First keep inputs fixed.
Then issue B−A before each timed launch and include the device copy restoring
A−B in that launch. Exclude graph setup, reverse solves, status reads, result
downloads and validation. Keep two warmups before each seven-sample median.
If the first execution runs out of space, double capacity and restart.

Match the first packed output against the archived resident digest. Compare
all subsequent outputs byte for byte. If the packing changed, regenerate
the earlier BSP output, check its archived digest, and compare the complete
oriented, winding-labelled boundary against that shared reference.

Throughput divides total input triangles by summed per-case medians. Speedup
is the geometric mean of earlier divided by new times on matched successes.
Use 2,000 case bootstrap draws (seed 3530181) for 95% percentile intervals.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require

from .pairs import SEED, catalog, check_buffers, cpu_stats, digest, failure, load_asset, machine
from .recover import REPO, sha
from .resident_check import compare_device
from .resident_time import BATCHES, REPS, WARMUPS, _metrics, _records

ROOT = REPO / "evidence"
MODES = ("resident_ms", "replace_ms")
COUNT = WARMUPS + REPS


def _reference():
    """Join both prior timing series to the verified strict result of each case."""
    checks, _ = _records(ROOT / "resident-check", "checks")
    times, _ = _records(ROOT / "resident-time", "timings")
    seen = set()
    for b in range(10):
        info = json.loads((ROOT / f"resident-replace/replace-{b}.json").read_bytes())
        require(info["machine"]["device"] == "cuda:0", "Wrong replacement device")
        for item in info["rows"]:
            i = item["source_row"]
            require(i not in seen and times[i]["status"] == "OK", f"Bad replacement index {i}")
            seen.add(i)
            times[i]["replace_ms"] = _median(item["ms"])
            require(times[i]["replace_ms"] == item["median"], f"Changed replacement median at {i}")
    for i, r in checks.items():
        t = times[i]
        require(r["matched"] and r["status"] == t["status"], f"Unvalidated case {i}")
        if r["status"] != "OK":
            require(r["status"] == "INVALID_INPUT", f"Unexpected reference failure at {i}")
            continue
        require(r["verified"] == "OK" and r["overlay"]["residual_events"] == 0, f"Unverified geometry at {i}")
        require(r["digest"] == r["repeat_digest"] and t["digests"] == [r["digest"]] * COUNT, f"Changed result at {i}")
        require(i in seen and r["snapped_hash"] == t["snapped_hash"], f"Missing or different input at {i}")
        r.update(resident_ms=_median(t["ms"]), replace_ms=t["replace_ms"])
    return checks


def _median(samples):
    values = np.asarray(samples)
    require(values.shape == (COUNT,) and np.all(np.isfinite(values) & (values > 0)), "Invalid CUDA event series")
    return median(samples[WARMUPS:])


def _validate(scene, result, data, row, ref):
    row.update(digest=digest(data), n=result.n, edges=len(result.edges), stats=result.stats)
    if row["digest"] == ref["digest"]:
        return
    check_buffers(data)
    row["verified"] = ew.verify(result).value
    require(row["verified"] == "OK", "Invalid accelerated geometry")
    for name, inside in (("front", False), ("back", True)):
        w = data[name]
        require(np.all(((w[:, 0] != 0) & (w[:, 1] == 0)) == inside), "Incorrect boundary selection")
    source, face = data["source"], data["face"]
    require(np.array_equal(source, data["operand"]) and np.all((source == 0) | (source == 1)), "Incorrect operand")
    require(np.all((face >= 0) & (face < np.where(source == 0, row["nA"], row["nB"]))), "Bad source index")
    require(np.array_equal(scene.corners.numpy()[face + source * row["nA"]], data["corners"]), "Incorrect provenance")
    baseline = ew.boolean(scene, ew.DIFFERENCE, ew.Config())
    row["regenerated_digest"] = digest(baseline.numpy())
    require(row["regenerated_digest"] == ref["regenerated_digest"] == ref["cuda_digest"], "BSP reference changed")
    row["overlay"] = compare_device(result, baseline)


def _same(first, data):
    """Compare exact bytes, including floating-point signs, without rehashing the full result."""
    require(first.keys() == data.keys(), "Packed fields changed")
    for k, a in first.items():
        b = data[k]
        require(a.shape == b.shape and a.dtype == b.dtype, f"Changed layout in {k}")
        require(
            np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)),
            f"Changed {k}",
        )


def _measure(scene, reverse, row, ref, events):
    first = None
    capacity = None
    row.update(attempts={}, medians={}, checked=0)
    for mode in MODES:
        replacing = mode == "replace_ms"
        history = row["attempts"][mode] = []
        while True:
            plan = ew.PairPlan(reverse if replacing else scene, ew.DIFFERENCE, capacity=capacity)
            capacity = plan.capacity
            history.append(capacity)
            samples = row[mode] = []
            try:
                for rep in range(COUNT):
                    if replacing:
                        plan.launch(reverse)
                        other = plan.mesh()
                        if rep == 0:
                            row["reverse_verified"] = ew.verify(other).value
                            require(row["reverse_verified"] == "OK", "Invalid reverse geometry")
                        del other
                    wp.record_event(events[0])
                    plan.launch(scene if replacing else None)
                    wp.record_event(events[1])
                    result = plan.mesh()
                    samples.append(wp.get_event_elapsed_time(*events))
                    data = result.numpy()
                    if first is None:
                        _validate(scene, result, data, row, ref)
                        first = data
                    else:
                        _same(first, data)
                    row["checked"] += 1
                    del result
            except ew.GeometryError as exc:
                if exc.status != ew.Status.CAPACITY or samples:
                    raise
                del plan
                capacity *= 2
                continue
            row["medians"][mode] = _median(samples)
            del plan
            break


def _case(case, assets, npz, device, row, ref, events):
    meshes = [(*load_asset(assets[case[k]], npz), case["transform_" + k]) for k in "ab"]
    frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
    try:
        a, b = [
            ew.import_triangles(v, f, source=i, device=device, frame=frame, transform=m)
            for i, (v, f, m) in enumerate(meshes)
        ]
    except ew.GeometryError as exc:
        if exc.status != ew.Status.INVALID_INPUT or ref["status"] != "INVALID_INPUT" or "collapsed" not in str(exc):
            raise
        row.update(status=exc.status.value, detail=str(exc))
        return
    require(ref["status"] == "OK", "Unexpected acceptance")
    scene, reverse = ew.bind([a, b]), ew.bind([b, a])
    row["snapped_hash"] = digest({"corners": scene.corners.numpy()})
    require(row["snapped_hash"] == ref["snapped_hash"], "Changed snapped input")
    _measure(scene, reverse, row, ref, events)
    row["status"] = "OK"


def _sources():
    files = [
        *sorted((REPO / "ember_warp").glob("*.py")),
        *(
            REPO / f"bench/{k}.py"
            for k in ("accelerated", "resident_check", "resident_time", "groups", "pairs", "recover")
        ),
        REPO / "cases/pairs.jsonl",
        REPO / "cases/pairs-assets.jsonl",
        REPO / "figures/reproduce.py",
        REPO / "tests/oracle.py",
    ]
    return {str(p.relative_to(REPO)): sha(p.read_bytes()) for p in files}


def _reference_sha256():
    # The manifests contain checksums of the raw logs checked by _records.
    files = [
        *(ROOT / "resident-check").glob("b*/manifest.json"),
        *(ROOT / "resident-time").glob("b*/manifest.json"),
        *(ROOT / f"resident-replace/replace-{b}.json" for b in range(10)),
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in files}
    return sha(json.dumps(hashes, sort_keys=True).encode())


def run(out, rows, npz):
    """Write one immutable batch with separate device timings and validation results."""
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= 1000:
        raise ValueError("Choose distinct indices in 0..999")
    cases, assets = catalog()
    checks = _reference()
    device = wp.get_device("cuda:0")
    meta = {
        "machine": machine(device),
        "sources": _sources(),
        "requested": rows,
        "seed": SEED,
        "warmups": WARMUPS,
        "repetitions": REPS,
        "input": "npz" if npz else "raw",
        "reference_sha256": _reference_sha256(),
    }
    failed = 0
    out.mkdir(exist_ok=False, parents=True)
    log = out / "timings.jsonl"
    with wp.ScopedDevice(device), log.open("x") as stream:
        events = [wp.Event(device, enable_timing=True) for _ in range(2)]
        for i in rows:
            row = {k: cases[i][k] for k in ("case_id", "source_row", "nA", "nB")}
            try:
                _case(cases[i], assets, npz, device, row, checks[i], events)
            except (AssertionError, ValueError, OSError, RuntimeError, MemoryError) as exc:
                row.update(failure(exc))
                failed += 1
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(row["case_id"], row["status"], row.get("detail", row.get("medians")), flush=True)
    meta.update(cpu_end=cpu_stats(), failed=failed, timings_sha256=sha(log.read_bytes()))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return failed


def summarize(out):
    """Verify every status and measurement before comparing the matched populations."""
    from figures.reproduce import paired

    rows, counters = _records(out, "timings")
    checks = _reference()
    reference = _reference_sha256()
    cases, _ = catalog()
    for batch in range(len(BATCHES)):
        meta = json.loads((out / f"b{batch:02}/manifest.json").read_bytes())
        require(meta["reference_sha256"] == reference, "Changed reference")
        for path in ("cases/pairs.jsonl", "cases/pairs-assets.jsonl"):
            require(meta["sources"][path] == sha((REPO / path).read_bytes()), "Changed catalog")
    ids = []
    overlays = []
    for i, row in sorted(rows.items()):
        ref = checks[i]
        require(all(row[k] == cases[i][k] for k in ("case_id", "nA", "nB")), f"Changed inputs at {i}")
        require(row["status"] == ref["status"], f"Changed status at {i}")
        if row["status"] != "OK":
            require("collapsed" in row["detail"], f"Unexpected rejection at {i}")
            continue
        ids.append(i)
        require(row["snapped_hash"] == ref["snapped_hash"], f"Changed snapped triangles at {i}")
        require(row["checked"] == 2 * COUNT and row["reverse_verified"] == "OK", f"Missing checks at {i}")
        if row["digest"] != ref["digest"]:
            require(
                row["regenerated_digest"] == ref["cuda_digest"] and row["verified"] == "OK", f"Bad overlay base at {i}"
            )
            require(
                row["overlay"]["residual_events"] == 0
                and row["overlay"]["rings"] == [row["n"], ref["overlay"]["rings"][1]],
                f"Missing overlay at {i}",
            )
            overlays.append(i)
        for mode in MODES:
            require(_median(row[mode]) == row["medians"][mode], f"Changed median at {i}")
            sizes = row["attempts"][mode]
            require(sizes == [sizes[0] * 2**j for j in range(len(sizes))], f"Bad retry on {i}")
    triangles = sum(rows[i]["nA"] + rows[i]["nB"] for i in ids)
    summary = {
        "outcomes": Counter(r["status"] for r in rows.values()),
        "triangles": triangles,
        "cgroup_deltas": counters,
        "digest_matches": len(ids) - len(overlays),
        "overlays": overlays,
        "checked_outputs": 2 * COUNT * len(ids),
    }

    def samples(values):
        return {i: {"ms": ms, "snapped_hash": checks[i]["snapped_hash"]} for i, ms in zip(ids, values, strict=True)}

    for mode in MODES:
        times = [rows[i]["medians"][mode] for i in ids]
        old = [checks[i][mode] for i in ids]
        ratio = paired(samples(old), samples(times))
        ratio.pop("paired_slowdown_percent")
        draws = np.random.default_rng(SEED).choice(np.log(times), (2000, len(ids))).mean(axis=1)
        summary[mode] = {
            **_metrics(times, triangles),
            "archive": _metrics(old, triangles),
            "speedup": ratio,
            "geomean_ms_interval95": np.exp(np.quantile(draws, [0.025, 0.975])).tolist(),
            "faster_pairs": int(np.sum(np.less(times, old))),
            "capacity_retries": sum(len(rows[i]["attempts"][mode]) - 1 for i in ids),
        }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--rows", type=int, nargs="+")
    method.add_argument("--batch", type=int, choices=range(len(BATCHES)))
    method.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out)
    else:
        selected = args.rows if args.batch is None else BATCHES[args.batch]
        output = args.out if args.batch is None else args.out / f"b{args.batch:02}"
        raise SystemExit(int(bool(run(output, selected, args.npz))))
