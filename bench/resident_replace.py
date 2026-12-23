"""Time replacing one device-resident pair with another before every measured launch."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require

from .groups import groups
from .pairs import catalog, cpu_stats, digest, load_asset, machine
from .recover import REPO
from .resident_time import REPS, WARMUPS, _metrics, _records


def experiment(out, batch, npz):
    """Alternate B−A and A−B on the same graph and time the latter including input staging."""
    cases, assets = catalog()
    times, _ = _records(REPO / "evidence/resident-time", "timings")
    checks, _ = _records(REPO / "evidence/resident-check", "checks")
    device = wp.get_device("cuda:0")
    events = [wp.Event(device, enable_timing=True) for _ in range(2)]
    records = []
    info = {"machine": machine(device)}
    for i in groups(100, set())[batch]:
        if times[i]["status"] != "OK":
            require(checks[i]["status"] == "INVALID_INPUT", "Unexpected rejection")
            continue
        row = cases[i]
        meshes = [(*load_asset(assets[row[key]], npz), row["transform_" + key]) for key in "ab"]
        frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
        a, b = [
            ew.import_triangles(v, f, source=h, device=device, transform=m, frame=frame)
            for h, (v, f, m) in enumerate(meshes)
        ]
        first, second = ew.bind([b, a]), ew.bind([a, b])
        capacity = times[i]["attempts"][-1]["capacity"]
        while True:
            plan = ew.PairPlan(first, ew.DIFFERENCE, capacity=capacity)
            try:
                plan.launch()
                reverse = plan.mesh()
                break
            except ew.GeometryError as exc:
                if exc.status != ew.Status.CAPACITY:
                    raise
                capacity *= 2
                del plan
        require(ew.verify(reverse) == ew.Status.OK, "Invalid reverse operation")
        ms = []
        for _ in range(WARMUPS + REPS):
            plan.launch(first)
            plan.mesh()
            wp.record_event(events[0])
            plan.launch(second)
            wp.record_event(events[1])
            forward = plan.mesh()
            ms.append(wp.get_event_elapsed_time(*events))
            require(digest(forward.numpy()) == checks[i]["digest"], f"Replacement mismatch {i}")
        records.append({"source_row": i, "capacity": capacity, "ms": ms, "median": median(ms[WARMUPS:])})
        del plan, reverse, forward
    info.update(rows=records, cpu_end=cpu_stats())
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"replace-{batch}.json").open("x") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(batch, len(records))


def summarize(out):
    """Compare the device replacement pass and the hot-input pass on the same population."""
    times, _ = _records(REPO / "evidence/resident-time", "timings")
    valid = {i for i in times if times[i]["status"] == "OK"}
    rows = [r for b in range(10) for r in json.loads((out / f"replace-{b}.json").read_text())["rows"]]
    require({r["source_row"] for r in rows} == valid and len(rows) == len(valid), "Incomplete replacement series")
    for row in rows:
        require(len(row["ms"]) == WARMUPS + REPS and np.all(np.array(row["ms"]) > 0), "Bad samples")
        require(row["median"] == median(row["ms"][WARMUPS:]), "Changed median")
    triangles = sum(times[i]["nA"] + times[i]["nB"] for i in valid)
    result = _metrics([r["median"] for r in rows], triangles)
    result.update(cases=len(valid), forward_checks=len(rows) * (WARMUPS + REPS))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(10))
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    args = parser.parse_args()
    if args.batch is None:
        summarize(args.out)
    else:
        experiment(args.out, args.batch, args.npz)
