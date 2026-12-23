"""Measure the twelve diagnostic residual soups separately from the strict population."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require

from .pairs import catalog, cpu_stats, digest, load_asset, machine
from .recover import REPO, sha
from .resident_check import compare_device
from .resident_time import REPS, WARMUPS


def run(out, npz):
    """Require the archived exclusions, snapped inputs and exact labelled overlay."""
    device = wp.get_device("cuda:0")
    cases, assets = catalog()
    archive = REPO / "evidence" / "diagnostic-cuda" / "diagnostic.jsonl"
    log = list(map(json.loads, archive.read_text().splitlines()))
    require(len(log) == 12, "Incomplete diagnostic archive")
    begin, end = [wp.Event(device, enable_timing=True) for _ in range(2)]
    records = []
    experiment = {"machine": machine(device), "archive": sha(archive.read_bytes()), "warmups": WARMUPS, "reps": REPS}
    for ref in log:
        row = cases[ref["source_row"]]
        meshes = [(*load_asset(assets[row[key]], npz), row["transform_" + key]) for key in "ab"]
        frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
        operands = []
        for i, (v, f, m) in enumerate(meshes):
            mesh = ew.import_triangles(v, f, frame=frame, source=i, transform=m, device=device, quarantine=True)
            np.testing.assert_array_equal(mesh.quarantined.numpy(), ref["operands"]["AB"[i]]["removed"])
            np.testing.assert_equal(ew.verify(mesh), ew.Status.OK)
            operands.append(mesh)
        scene = ew.bind(operands)
        require(digest({"corners": scene.corners.numpy()}) == ref["snapped_hash"], "Changed residual input")
        original = ew.boolean(scene, ew.DIFFERENCE, ew.Config())
        require(digest(original.numpy()) == ref["digest"], "Changed archived result")
        plan = ew.PairPlan(scene, ew.DIFFERENCE)
        times = []
        digests = set()
        for _ in range(WARMUPS + REPS):
            wp.record_event(begin)
            plan.launch()
            wp.record_event(end)
            result = plan.mesh()
            times.append(wp.get_event_elapsed_time(begin, end))
            digests.add(digest(result.numpy()))
        require(len(digests) == 1, "Inconsistent replay")
        np.testing.assert_equal(ew.verify(result), ew.Status.OK)
        records.append(
            {
                "case_id": row["case_id"],
                "source_row": ref["source_row"],
                "n": scene.n,
                "removed": sum(len(m.quarantined) for m in operands),
                "digest": digests.pop(),
                "ms": times,
                "median_ms": median(times[WARMUPS:]),
                "overlay": compare_device(result, original),
            }
        )
        print(row["case_id"], records[-1]["median_ms"], flush=True)
    experiment.update(cpu_end=cpu_stats(), rows=records)
    out.write_text(json.dumps(experiment, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    args = parser.parse_args()
    run(args.out, args.npz)
