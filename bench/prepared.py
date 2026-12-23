"""Measure repeated CUDA A−B solves on two independent immutable MeshIndex operands.

Use the cooperative exclusive GPU lock after inspecting visible activity.
For each batch number B from 0 to 19, run
`uv run --no-sync python -m bench.prepared --out OUT --batch B`.
Supply --npz DIR or THINGI10K_NPZ for the checked local input archive.
Use --rows 0 1 2 4 5 6 7 8 9 10 143 instead for a separate smoke directory.
Run `uv run --no-sync python -m bench.prepared --out OUT --summary`
offline to verify all 20 manifests and reproduce the summary.

Time each index separately after import. Plan setup includes binding,
allocating and capturing. Both use a synchronized host clock and can include
first-use compilation. Retry a first-launch capacity failure by doubling the
capacity, retaining the cost of every attempt. Import, setup, status checks
and validation are excluded from solve timings.

Each plan stays on one worker stream. Time isolated launches first, then
pack successive successful cases into groups of ten within each batch,
including a smaller final group if needed. A separate timing stream records
the start, forks to all workers, joins their work and records the end. Each
worker executes six copies of its own graph per submission. CUDA event times
include the fork and drain. Host wall times include submission and waiting.
Use --single-pass for one solve per accepted row in a batch of 50 and
one stream per row. This includes every output in the verification with
no intermediate overwrites. Pass the same flag to --summary for this run.
Both series retain two warmups followed by seven measured samples.

Validate every isolated output and each worker's final output in every timed
submission against its archived resident digest or an exact overlay against
the archived BSP reference when packing differs. Intermediate timed outputs
are overwritten. An extra untimed submission checks every repetition before
reuse. The summary reports the fixed-width population and all accepted rows
separately. Sum the medians of the seven samples before dividing by
launch count for the weighted mean. Group quantiles describe amortized
costs weighted by launches. Compare isolated GPU throughput against archived
resident replay, and grouped throughput against the matching isolated
solves. For 95% percentile intervals, bootstrap independent cases for latency
and whole groups for throughput with 2,000 draws (seed 3530181). GPU process
visibility is limited on MIG and cgroup counters include other CPU activity.
"""

import argparse
import itertools
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require

from . import accelerated as prior
from .pairs import SEED, catalog, cpu_stats, digest, failure, load_asset, machine
from .recover import REPO, sha
from .resident_time import BATCHES, REPS, WARMUPS, _records

DRAWS = 2000
MODES = ("ms", "wall_ms")
REJECTIONS = [143, 325, 380, 431, 538, 632, 672, 741, 821, 937, 954, 982]
ERRORS = (AssertionError, ValueError, TypeError, OSError, RuntimeError, MemoryError)


@dataclass(frozen=True)
class _Protocol:
    width: int
    slots: int


_REPEATED = _Protocol(10, 6)
_SINGLE_PASS = _Protocol(50, 1)


@dataclass
class _Task:
    plan: ew.IndexedPlan
    worker: wp.Stream
    row: dict
    expected: dict


def _reference():
    checks = prior._reference()
    require(sorted(i for i, r in checks.items() if r["status"] != "OK") == REJECTIONS, "Changed strict rejections")
    return checks


def _setup(factory, *args, **kwargs):
    stream = wp.get_stream()
    wp.synchronize_stream(stream)
    start = perf_counter_ns()
    obj = factory(*args, **kwargs)
    wp.synchronize_stream(stream)
    return obj, (perf_counter_ns() - start) * 1e-6


def _finish(events, start, record):
    wp.record_event(events[1])
    wp.synchronize_event(events[1])
    record["wall_ms"].append((perf_counter_ns() - start) * 1e-6)
    record["ms"].append(wp.get_event_elapsed_time(*events))


def _medians(row):
    return {key: prior._median(row[key]) for key in MODES}


def _single(indices, row, ref, worker, events):
    capacity = None
    row.update(attempts=[], ms=[], wall_ms=[], checked=0)
    while True:
        plan, setup = _setup(ew.IndexedPlan, *indices, ew.DIFFERENCE, capacity=capacity)
        attempt = {"capacity": plan.capacity, "setup_ms": setup}
        row["attempts"].append(attempt)
        row["snapped_hash"] = digest({"corners": plan.scene.corners.numpy()})
        require(row["snapped_hash"] == ref["snapped_hash"], "Changed snapped input")
        for rep in range(prior.COUNT):
            start = perf_counter_ns()
            wp.record_event(events[0])
            plan.launch()
            _finish(events, start, row)
            try:
                result = plan.mesh()
            except ew.GeometryError as exc:
                if rep or exc.status != ew.Status.CAPACITY:
                    raise
                attempt.update(
                    status=exc.status.value, detail=str(exc), ms=row["ms"].pop(), wall_ms=row["wall_ms"].pop()
                )
                capacity = 2 * plan.capacity
                del plan
                break
            data = result.numpy()
            if not rep:
                prior._validate(plan.scene, result, data, row, ref)
                expected = data
            else:
                prior._same(expected, data)
            row["checked"] += 1
            del data, result
        else:
            attempt["status"] = "OK"
            row.update(status="OK", medians=_medians(row))
            return _Task(plan, worker, row, expected)


def _case(case, assets, npz, worker, row, ref, events):
    meshes = [(*load_asset(assets[case[k]], npz), case["transform_" + k]) for k in "ab"]
    device = worker.device
    with wp.ScopedStream(worker):
        frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
        try:
            inputs = [
                ew.import_triangles(v, f, source=i, device=device, frame=frame, transform=m)
                for i, (v, f, m) in enumerate(meshes)
            ]
        except ew.GeometryError as exc:
            if exc.status != ew.Status.INVALID_INPUT or ref["status"] != "INVALID_INPUT" or str(exc) != ref["detail"]:
                raise
            row.update(status=exc.status.value, detail=str(exc))
            return None
        require(ref["status"] == "OK", "Unexpected acceptance")
        indices, times = zip(*(_setup(ew.MeshIndex, mesh) for mesh in inputs), strict=True)
        row.update(index_ms=times, self_cuts=[len(q.contacts.self_cuts.records) for q in indices])
        return _single(indices, row, ref, worker, events)


def _submit(tasks):
    for task in tasks:
        # Keep the host inside a short submission loop with explicit stream
        # selection. Each plan was already launched on its worker by _single.
        wp.capture_launch(task.plan._graph, stream=task.worker)


def _compare(tasks):
    for task in tasks:
        with wp.ScopedStream(task.worker, sync_enter=False):
            prior._same(task.expected, task.plan.mesh().numpy())


def _group(tasks, events, group, protocol):
    n = len(tasks)
    require(0 < n <= protocol.width and len({id(t.worker) for t in tasks}) == n, "Stream reused inside a group")
    require(len({id(t.plan) for t in tasks}) == n and len(set(group["source_rows"])) == n, "Duplicate plan or input")
    group.update(streams=n, calls=n * protocol.slots, ms=[], wall_ms=[], checked_finals=0, audited=0)
    timing = wp.get_stream()
    for _ in range(prior.COUNT):
        start = perf_counter_ns()
        wp.record_event(events[0])
        for task in tasks:
            task.worker.wait_event(events[0])
        for _ in range(protocol.slots):
            _submit(tasks)
        for task in tasks:
            timing.wait_stream(task.worker)
        _finish(events, start, group)
        _compare(tasks)
        group["checked_finals"] += n
    # Check every slot with a readback barrier before the next overwrite.
    for _ in range(protocol.slots):
        _submit(tasks)
        _compare(tasks)
        group["audited"] += n
    group.update(
        status="OK", medians=_medians(group), amortized_ms={k: prior._median(group[k]) / group["calls"] for k in MODES}
    )


def _entry(tasks):
    return {
        "source_rows": [t.row["source_row"] for t in tasks],
        "case_ids": [t.row["case_id"] for t in tasks],
        "triangles": sum(t.row["nA"] + t.row["nB"] for t in tasks),
        "digests": [t.row["digest"] for t in tasks],
    }


def _write(stream, record):
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def run(out, rows, npz, protocol=_REPEATED):
    """Write one immutable batch or standalone smoke run, retaining every failure."""
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= 1000:
        raise ValueError("Choose distinct indices in 0..999")
    cases, assets = catalog()
    checks = _reference()
    device = wp.get_device("cuda:0")
    meta = {
        "machine": machine(device),
        "sources": {**prior._sources(), "bench/prepared.py": sha(Path(__file__).read_bytes())},
        "requested": rows,
        "seed": SEED,
        "warmups": WARMUPS,
        "repetitions": REPS,
        "streams": protocol.width,
        "slots": protocol.slots,
        "protocol": {
            "operation": "A-B",
            "index": "separate MeshIndex construction after import",
            "plan": "IndexedPlan binding, allocation and capture",
            "timing": "CUDA events and synchronized host perf_counter_ns",
            "grouping": "successes in manifest order, retaining the partial tail",
            "validation": "isolated launches, grouped finals and untimed slot audit",
        },
        "input": "npz" if npz else "raw",
        "reference_sha256": prior._reference_sha256(),
    }
    out.mkdir(exist_ok=False, parents=True)
    log, groups = out / "timings.jsonl", out / "groups.jsonl"
    failed = 0
    with wp.ScopedDevice(device), log.open("x") as stream, groups.open("x") as grouped:
        workers = [wp.Stream(device) for _ in range(protocol.width)]
        events = [wp.Event(device, enable_timing=True) for _ in range(2)]
        tasks = []
        for i in rows:
            row = {k: cases[i][k] for k in ("case_id", "source_row", "nA", "nB")}
            try:
                task = _case(cases[i], assets, npz, workers[len(tasks)], row, checks[i], events)
                if task is not None:
                    tasks.append(task)
                del task
            except ERRORS as exc:
                row.update(failure(exc))
                failed += 1
                print(row["case_id"], repr(exc), flush=True)
            _write(stream, row)
            print(row["case_id"], row["status"], row.get("medians", row.get("detail")), flush=True)
            if tasks and (len(tasks) == protocol.width or i == rows[-1]):
                group = _entry(tasks)
                try:
                    _group(tasks, events, group, protocol)
                except ERRORS as exc:
                    wp.synchronize_device(device)
                    group.update(failure(exc))
                    failed += 1
                    print("group error", repr(exc), flush=True)
                _write(grouped, group)
                print("group", group["source_rows"], group.get("amortized_ms"), flush=True)
                tasks.clear()
    meta.update(
        cpu_end=cpu_stats(), failed=failed, timings_sha256=sha(log.read_bytes()), groups_sha256=sha(groups.read_bytes())
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return failed


def _positive(values, count):
    t = np.asarray(values)
    require(t.shape == (count,) and np.all(np.isfinite(t) & (t > 0)), "Missing or invalid setup measurements")


def _audit(folder, rows, checks, cases, reference, protocol):
    """Require the exact row order, validation coverage and stream grouping."""
    meta = json.loads((folder / "manifest.json").read_bytes())
    raw = (folder / "groups.jsonl").read_bytes()
    require(meta["reference_sha256"] == reference and meta["groups_sha256"] == sha(raw), "Changed groups or reference")
    require(meta["streams"] == protocol.width and meta["slots"] == protocol.slots, "Changed stream protocol")
    require((meta["warmups"], meta["repetitions"], meta["seed"]) == (WARMUPS, REPS, SEED), "Changed repeat protocol")
    for key in ("cases/pairs.jsonl", "cases/pairs-assets.jsonl"):
        require(meta["sources"][key] == sha((REPO / key).read_bytes()), "Changed suite")
    good = []
    for i in meta["requested"]:
        r = rows[i]
        ref = checks[i]
        require(all(r[k] == cases[i][k] for k in ("case_id", "source_row", "nA", "nB")), f"Changed case {i}")
        require(r["status"] == ref["status"], f"Changed status {i}")
        if r["status"] != "OK":
            require(i in REJECTIONS and r["detail"] == ref["detail"], f"Unexpected rejection {i}")
            continue
        good.append(i)
        require(r["snapped_hash"] == ref["snapped_hash"] and r["checked"] == prior.COUNT, f"Missing validation {i}")
        if r["digest"] != ref["digest"]:
            require(r["verified"] == "OK" and r["regenerated_digest"] == ref["cuda_digest"], f"Unverified base {i}")
            require(
                r["overlay"]["residual_events"] == 0 and r["overlay"]["rings"] == [r["n"], ref["overlay"]["rings"][1]],
                f"Missing exact comparison {i}",
            )
        require(r["medians"] == _medians(r), f"Changed measurements {i}")
        _positive(r["index_ms"], 2)
        attempts = r["attempts"]
        require(attempts and attempts[-1]["status"] == "OK", f"Unsuccessful plan {i}")
        _positive([a["setup_ms"] for a in attempts], len(attempts))
        for first, second in itertools.pairwise(attempts):
            require(first["status"] == "CAPACITY" and first["capacity"] * 2 == second["capacity"], f"Changed retry {i}")
            _positive([first[k] for k in MODES], 2)
    groups = list(map(json.loads, raw.splitlines()))
    expected = [good[i : i + protocol.width] for i in range(0, len(good), protocol.width)]
    require([g["source_rows"] for g in groups] == expected, f"Missing or reordered groups in {folder}")
    for group, ids in zip(groups, expected, strict=True):
        n = len(ids)
        require(group["case_ids"] == [cases[i]["case_id"] for i in ids], "Changed group members")
        require(group["digests"] == [rows[i]["digest"] for i in ids], "Changed group outputs")
        require(group["triangles"] == sum(cases[i]["nA"] + cases[i]["nB"] for i in ids), "Changed triangle count")
        require(
            group["status"] == "OK" and group["streams"] == n and group["calls"] == protocol.slots * n,
            "Incomplete group",
        )
        require(
            group["checked_finals"] == prior.COUNT * n and group["audited"] == n * protocol.slots,
            "Missing group checks",
        )
        require(group["medians"] == _medians(group), "Changed group medians")
        require(group["amortized_ms"] == {k: group["medians"][k] / group["calls"] for k in MODES}, "Changed group cost")
    return groups


def _interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def _metrics(elapsed, triangles, calls=None, baseline=None):
    """Sum work before dividing and resample matched timing units intact."""
    ms = np.asarray(elapsed, dtype=float)
    n = len(ms)
    units = np.ones(n, dtype=int) if calls is None else np.asarray(calls)
    triangles = np.asarray(triangles)
    data = prior._metrics(np.repeat(ms / units, units), int(triangles.sum()))
    sample = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))
    seconds = ms[sample].sum(axis=1) / 1000
    sample_count = units[sample].sum(axis=1)
    data.update(
        calls=int(units.sum()),
        summed_ms=float(ms.sum()),
        weighted_mean_per_call_ms=float(ms.sum() / units.sum()),
        mean_ms_interval95=_interval(seconds * 1000 / sample_count),
        geomean_ms_interval95=_interval(np.exp((np.log(ms / units) * units)[sample].sum(axis=1) / sample_count)),
        calls_per_second=float(1000 * units.sum() / ms.sum()),
        calls_per_second_interval95=_interval(sample_count / seconds),
        triangles_per_second_interval95=_interval(triangles[sample].sum(axis=1) / seconds),
    )
    if baseline is not None:
        base = np.asarray(baseline)
        data.update(
            throughput_ratio=float(base.sum() / ms.sum()),
            ratio_interval95=_interval(base[sample].sum(axis=1) / 1000 / seconds),
        )
    return data


def _pool(groups, rows, protocol):
    """Describe amortized throughput, including unequal group sizes."""
    calls = [g["calls"] for g in groups]
    triangles = [g["triangles"] * protocol.slots for g in groups]
    summary = {
        "groups": len(groups),
        "throughput_baseline": "isolated indexed launches on these same rows",
        "widths": Counter(g["streams"] for g in groups),
        "pairs": sum(calls) // protocol.slots,
        "triangles": sum(triangles) // protocol.slots,
    }
    for key in MODES:
        times = [g["medians"][key] for g in groups]
        baseline = [protocol.slots * sum(rows[i]["medians"][key] for i in g["source_rows"]) for g in groups]
        metrics = _metrics(times, triangles, calls, baseline)
        metrics.update(
            p50_submission_ms=float(np.median(times)),
            suite_pass_ms=sum(times) / protocol.slots,
            mean_over_timed_calls_ms=sum(sum(g[key][WARMUPS:]) for g in groups) / (REPS * sum(calls)),
        )
        summary[key] = metrics
    return summary


def _summary(rows, groups, checks, counters, protocol):
    ids = [i for i, r in sorted(rows.items()) if r["status"] == "OK"]
    require(sorted(i for g in groups for i in g["source_rows"]) == ids, "Group coverage differs from isolated runs")
    triangles = [rows[i]["nA"] + rows[i]["nB"] for i in ids]
    summary = {
        "outcomes": Counter(r["status"] for r in rows.values()),
        "triangles": sum(triangles),
        "slots": protocol.slots,
        "warmups": WARMUPS,
        "repetitions": REPS,
        "rejections": sorted(set(rows) - set(ids)),
        "cgroup_deltas": counters,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "isolated_unit": "case", "concurrent_unit": "whole group"},
        "overlays": [i for i in ids if rows[i]["digest"] != checks[i]["digest"]],
        "isolated_outputs_checked": len(ids) * prior.COUNT,
        "group_finals_checked": len(ids) * prior.COUNT,
        "group_intermediates_overwritten": len(ids) * prior.COUNT * (protocol.slots - 1),
        "untimed_outputs_checked": len(ids) * protocol.slots,
        "capacity_retries": sum(len(rows[i]["attempts"]) - 1 for i in ids),
    }
    summary["digest_matches"] = len(ids) - len(summary["overlays"])
    if not ids:
        return summary
    summary["index_pair_wall_ms"] = _metrics([sum(rows[i]["index_ms"]) for i in ids], triangles)
    summary["plan_wall_ms"] = _metrics([sum(a["setup_ms"] for a in rows[i]["attempts"]) for i in ids], triangles)
    isolated = {}
    for key in MODES:
        times = [rows[i]["medians"][key] for i in ids]
        archive = [checks[i]["resident_ms"] for i in ids] if key == "ms" else None
        metrics = _metrics(times, triangles, baseline=archive)
        metrics["mean_over_measured_launches_ms"] = sum(sum(rows[i][key][WARMUPS:]) for i in ids) / (REPS * len(ids))
        if archive is not None:
            metrics["archive"] = prior._metrics(archive, sum(triangles))
            metrics["throughput_baseline"] = "archived resident launches on these same rows"
        isolated[key] = metrics
    summary["isolated_latency"] = isolated
    summary["all_groups_amortized"] = _pool(groups, rows, protocol)
    full = [g for g in groups if g["streams"] == protocol.width]
    if full:
        summary["ten_stream_amortized" if protocol == _REPEATED else "fifty_stream_amortized"] = _pool(
            full, rows, protocol
        )
    return summary


def summarize(out, smoke=False, protocol=_REPEATED):
    """Verify archived evidence and report latency and steady-state throughput."""
    checks = _reference()
    cases, _ = catalog()
    reference = prior._reference_sha256()
    if smoke:
        meta = json.loads((out / "manifest.json").read_bytes())
        raw = (out / "timings.jsonl").read_bytes()
        rows = {r["source_row"]: r for r in map(json.loads, raw.splitlines())}
        require(
            meta["timings_sha256"] == sha(raw) and not meta["failed"] and list(rows) == meta["requested"],
            "Bad smoke run",
        )
        groups = _audit(out, rows, checks, cases, reference, protocol)
        counters = None
    else:
        rows, counters = _records(out, "timings")
        groups = []
        for b in range(len(BATCHES)):
            groups.extend(_audit(out / f"b{b:02}", rows, checks, cases, reference, protocol))
        require(len(rows) == 1000 and sum(r["status"] == "OK" for r in rows.values()) == 988, "Incomplete population")
    summary = _summary(rows, groups, checks, counters, protocol)
    summary["scope"] = "smoke" if smoke else "strict"
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--rows", nargs="+", type=int)
    method.add_argument("--batch", type=int, choices=range(len(BATCHES)))
    method.add_argument("--summary", action="store_true")
    parser.add_argument("--single-pass", action="store_true", help="Run each accepted pair once per submission")
    args = parser.parse_args()
    protocol = _SINGLE_PASS if args.single_pass else _REPEATED
    if args.summary:
        summarize(args.out, protocol=protocol)
    elif args.rows:
        if run(args.out, args.rows, args.npz, protocol):
            raise SystemExit(1)
        summarize(args.out, smoke=True, protocol=protocol)
    else:
        raise SystemExit(int(bool(run(args.out / f"b{args.batch:02}", BATCHES[args.batch], args.npz, protocol))))
