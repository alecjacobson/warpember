"""Compare CPU and CUDA difference boundaries in size strata or named survey rows."""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from bench.pairs import SEED, catalog, digest, load_asset, machine, prepare
from bench.recover import sha
from bench.validation import check_sample
from tests.oracle import require
from tests.overlay import compare_packed

# Freeze the nearest measured survey cases to the p10, p50, p90 input face
# counts when the sample was drawn from the first 275 measured successes.
STRATA = {374: 10, 183: 50, 71: 90}


def generate(device, npz, scratch, out, selected=STRATA):
    """Solve each input on one device and retain exact transfer buffers for offline comparison."""
    cases, assets = catalog()
    cfg = ew.Config()
    tag = "cpu" if device == "cpu" else "cuda"
    metadata = {
        "machine": machine(wp.get_device(device)),
        "input": "npz" if npz else "raw",
        "config": dataclasses.asdict(cfg),
        "sources": {
            str(p): sha(p.read_bytes())
            for p in [*sorted(Path("ember_warp").glob("*.py")), Path("bench/overlay.py"), Path("tests/overlay.py")]
        },
    }
    with (out / f"{tag}.jsonl").open("x") as log:
        for index, pct in selected.items():
            row = cases[index]
            meshes = [(*load_asset(assets[row[k]], npz), row["transform_" + k]) for k in "ab"]
            bound = prepare(meshes, device)
            result = ew.boolean(bound, ew.DIFFERENCE, cfg)
            arrays = result.numpy()
            verified = ew.verify(result).value
            corners = bound.corners.numpy()
            samples = check_sample(arrays, corners, row["nA"], SEED)
            name = row["case_id"]
            np.savez(scratch / f"{name}-{tag}.npz", **arrays)
            record = {
                "case_id": name,
                "percentile": pct,
                "device": device,
                "nA": row["nA"],
                "nB": row["nB"],
                "shape_frame": dataclasses.asdict(bound.frame),
                "input_digest": digest({"corners": corners}),
                "digest": digest(arrays),
                "n": result.n,
                "verified": verified,
                "sampled": samples,
            }
            print(json.dumps(record), file=log, flush=True)
            print(name, verified, result.n, flush=True)
    (out / f"{tag}.manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


def differences(cpu, cuda):
    """Summarize exact changes in ordering or partition choices between native buffers."""
    fields = sorted(k for k in cpu if not np.array_equal(cpu[k], cuda[k]))
    info = {"different_fields": fields}
    if fields == ["planes"] and cpu["planes"].shape == cuda["planes"].shape:
        a, b = cpu["planes"], cuda["planes"]
        ids = np.flatnonzero(np.any(a != b, axis=1))
        # Axis partition planes use a positive unit normal and a one-word offset.
        if (
            np.all(a[ids, :3] >= 0)
            and np.all(a[ids, :3].sum(axis=1) == 1)
            and np.array_equal(a[ids, :3], b[ids, :3])
            and all(np.all(table[ids, 4] == 0) and np.all(table[ids, 5] % (1 << 31) == 0) for table in (a, b))
        ):
            delta = (a[ids, 3] * np.where(a[ids, 5], -1, 1)) - (b[ids, 3] * np.where(b[ids, 5], -1, 1))
            info.update(changed_axis_offsets=len(ids), max_grid_shift=int(max(abs(delta))))
    return info


def compare(scratch, out, selected=STRATA):
    """Verify input identity and labels before accepting the cross-device overlay."""
    cpu, cuda = (
        [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()] for name in ["cpu", "cuda"]
    )
    require([r["case_id"] for r in cpu] == [f"pair-{i:04d}" for i in selected], "Incomplete CPU samples")
    with (out / "overlay.jsonl").open("x") as log:
        for a, b in zip(cpu, cuda, strict=True):
            name = a["case_id"]
            for key in ("case_id", "input_digest", "shape_frame", "nA", "nB"):
                require(a[key] == b[key], f"Differing {key} at {name}")
            with np.load(scratch / f"{name}-cpu.npz") as first, np.load(scratch / f"{name}-cuda.npz") as second:
                av, bv = dict(first), dict(second)
            require(digest(av) == a["digest"] and digest(bv) == b["digest"], "Changed transfer buffers")
            record = {
                "case_id": name,
                "status": "OK",
                "packed_match": a["digest"] == b["digest"],
                **compare_packed(av, bv),
                **differences(av, bv),
            }
            print(json.dumps(record), file=log, flush=True)
            print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cpu", "cuda:0", "compare"], required=True)
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    parser.add_argument("--scratch", type=Path, default=Path("runs/overlay-buffers"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+")
    args = parser.parse_args()
    selected = STRATA if args.rows is None else dict.fromkeys(args.rows)
    if any(not 0 <= i < 1000 for i in selected):
        parser.error("Row index out of range")
    args.scratch.mkdir(exist_ok=True, parents=True)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "compare":
        compare(args.scratch, args.out, selected)
    else:
        generate(args.stage, args.npz, args.scratch, args.out, selected)
