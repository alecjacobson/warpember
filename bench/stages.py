"""Time the stages of indexed CUDA differences and isolate the first graph branch.

Run one batch per process under the cooperative exclusive GPU lock. The
instrumentation changes graph boundaries. Compare the intact plans for
latency and use the four consecutive graphs only for cost attribution.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import warp as wp

from ember_warp import forest, indexed
from tests.oracle import require

from . import accelerated, prepared
from .pairs import catalog, cpu_stats, machine
from .recover import REPO, sha
from .resident_time import BATCHES, REPS, WARMUPS


def _capture(plan):
    left, right = plan._indices
    cells = plan._forest
    corners = plan._attrs.corners

    def contacts():
        plan.totals.zero_()
        indexed.find(plan._work, left.contacts, right.contacts, corners)

    def partition():
        forest.partition(plan._work.cuts, cells, corners)

    def start(condition, body):
        # In this single-threaded benchmark, bypass just the initial test
        # for an empty queue. The kernels check their queue sizes as usual.
        require(condition.ptr == cells.levels.ptr and condition.size == 1, "Unexpected graph branch")
        body()

    with wp.ScopedCapture(force_module_load=False) as trial:
        contacts()
        with patch.object(wp, "capture_if", side_effect=start) as branch:
            partition()
        branch.assert_called_once()
        plan._classify()
        plan._publish()

    separate = {}
    stages = {"contacts": contacts, "partition": partition, "classify": plan._classify, "publish": plan._publish}
    for name, stage in stages.items():
        with wp.ScopedCapture(force_module_load=False) as cap:
            stage()
        separate[name] = cap.graph
    return {"control": plan._graph, "unconditional": trial.graph}, separate


def _profile(task, events):
    plan = task.plan
    intact, separate = _capture(plan)
    series = {name: [] for name in (*intact, *separate)}
    checked = 0
    for rep in range(WARMUPS + REPS):
        order = list(intact.items())
        if (rep + task.row["source_row"]) % 2:
            order.reverse()
        for name, graph in order:
            wp.record_event(events[0])
            wp.capture_launch(graph)
            wp.record_event(events[1])
            wp.synchronize_event(events[1])
            series[name].append(wp.get_event_elapsed_time(*events[:2]))
            accelerated._same(task.expected, plan.mesh().numpy())
            checked += 1
        wp.record_event(events[0])
        for j, graph in enumerate(separate.values(), 1):
            wp.capture_launch(graph)
            wp.record_event(events[j])
        wp.synchronize_event(events[-1])
        for j, name in enumerate(separate):
            series[name].append(wp.get_event_elapsed_time(events[j], events[j + 1]))
        accelerated._same(task.expected, plan.mesh().numpy())
        checked += 1
    return {"ms": series, "checked": checked, "levels": task.row["stats"]["levels"]}


def run(folder, rows, npz):
    """Check inputs against the exact survey and retain every instrumented timing."""
    cases, assets = catalog()
    checks = prepared._reference()
    device = wp.get_device("cuda:0")
    meta = {
        "machine": machine(device),
        "sources": {
            **accelerated._sources(),
            "bench/prepared.py": sha((REPO / "bench/prepared.py").read_bytes()),
            "bench/stages.py": sha(Path(__file__).read_bytes()),
        },
        "requested": rows,
        "warmups": WARMUPS,
        "repetitions": REPS,
    }
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "timings.jsonl"
    with wp.ScopedDevice(device), path.open("x") as stream:
        events = [wp.Event(device, enable_timing=True) for _ in range(5)]
        for i in rows:
            row = {k: cases[i][k] for k in ("case_id", "source_row", "nA", "nB")}
            setup = row.copy()
            task = prepared._case(cases[i], assets, npz, wp.get_stream(), setup, checks[i], events[:2])
            row["status"] = setup["status"]
            if task is None:
                row["detail"] = setup["detail"]
            else:
                require(setup["digest"] == checks[i]["digest"], "Changed exact result")
                row.update(digest=setup["digest"], snapped_hash=setup["snapped_hash"], **_profile(task, events))
                del task
            prepared._write(stream, row)
    meta.update(cpu_end=cpu_stats(), timings_sha256=sha(path.read_bytes()))
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True, choices=range(len(BATCHES)))
    parser.add_argument("--npz", type=Path, default=os.environ.get("THINGI10K_NPZ"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.npz:
        parser.error("pass --npz or set THINGI10K_NPZ")
    run(args.out / f"b{args.batch:02d}", BATCHES[args.batch], args.npz)
