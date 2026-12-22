"""Audit the strict import failures separately under explicit zero-area quarantine.

This is a geometry-only experiment. It does not replace any strict import or
performance record. Quarantined triangle indices use the source's face order.
"""

import argparse
import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from bench.pairs import SEED, catalog, check_buffers, digest, failure, load_asset, machine
from bench.recover import REPO, sha
from bench.validation import check_sample
from tests.oracle import require


def check(row, assets, npz, device, cfg, record):
    """Repeat strict import, identify all zero-area contributions and verify both residual soups."""
    meshes = [(*load_asset(assets[row[k]], npz), row["transform_" + k]) for k in "ab"]
    frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
    record["frame"] = dataclasses.asdict(frame)
    operands = []
    for i, (v, f, m) in enumerate(meshes):
        label = "AB"[i]
        source = assets[row[label.lower()]]
        item = {
            "file_id": source["file_id"],
            "input_faces": len(f),
            "source_sha256": source["npz_sha256" if npz else "raw_sha256"],
        }
        record["operands"][label] = item
        try:
            strict = ew.import_triangles(v, f, frame=frame, source=i, device=device, transform=m)
        except ew.GeometryError as error:
            if error.status != ew.Status.INVALID_INPUT:
                raise
            item["strict"] = error.status.value
        else:
            item["strict"] = strict.status.value
        mesh = ew.import_triangles(v, f, frame=frame, source=i, device=device, transform=m, quarantine=True)
        removed = mesh.quarantined.numpy()
        item.update(retained=mesh.n, removed=removed.tolist())
        require((item["strict"] == "INVALID_INPUT") == bool(len(removed)), f"Strict and quarantine disagree on {label}")
        np.testing.assert_array_equal(np.sort(np.concatenate([mesh.face.numpy(), removed])), np.arange(len(f)))
        item["verification"] = ew.verify(mesh).value
        operands.append(mesh)
    require(any(len(m.quarantined) for m in operands), "Strict failure did not reproduce")
    a, b = operands
    bound = ew.bind(operands)
    corners = bound.corners.numpy()
    record.update(nA=a.n, nB=b.n, snapped_hash=digest({"corners": corners}))
    result = ew.boolean(bound, indicator=ew.DIFFERENCE, config=cfg)
    record.update(n=result.n, edges=len(result.edges), stats=result.stats)
    arrays = result.numpy()
    check_buffers(arrays)
    record["verification"] = ew.verify(result).value
    samples = check_sample(arrays, corners, a.n, SEED)
    record.update(
        status=result.status.value,
        sampled_patches=samples,
        digest=digest(arrays),
        geometry="verified residual inputs and output, sampled winding pairs",
    )


def run(out, device="cpu", npz=None):
    """Write one separate diagnostic per strictly invalid input, retaining failed attempts."""
    out.mkdir(parents=True, exist_ok=False)
    cases, assets = catalog()
    source = "npz" if npz else "raw"
    preflight = REPO / "bench/evidence" / ("preflight-cpu" if npz else "preflight-raw") / "imports.jsonl"
    rejected = {
        row["case_id"]
        for row in map(json.loads, preflight.read_text().splitlines())
        if row["status"] == "INVALID_INPUT"
    }
    selected = [r for r in cases if r["case_id"] in rejected]
    require(len(selected) == len(rejected), "Could not match rejected rows")
    cfg = ew.Config()
    metadata = {
        "machine": machine(wp.get_device(device)),
        "input": source,
        "phase": "diagnostic",
        "seed": SEED,
        "config": dataclasses.asdict(cfg),
        "preflight_sha256": sha(preflight.read_bytes()),
        "sources": {
            str(p): sha(p.read_bytes())
            for p in [
                *sorted(Path("ember_warp").glob("*.py")),
                Path("bench/diagnostic.py"),
                Path("bench/validation.py"),
            ]
        },
    }
    failed = 0
    with (out / "diagnostic.jsonl").open("x") as stream:
        for row in selected:
            record = {
                "case_id": row["case_id"],
                "source_row": row["source_row"],
                "input": source,
                "device": device,
                "strict": "INVALID_INPUT",
                "geometry": "pending",
                "operands": {},
            }
            try:
                check(row, assets, npz, device, cfg, record)
            except (AssertionError, ValueError, RuntimeError, OSError, MemoryError) as exc:
                record.update(failure(exc))
                record["geometry"] = "failed"
                failed += 1
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            print(record["case_id"], record["status"], record.get("detail", ""), flush=True)
    metadata.update(attempted=len(selected), failed=failed, results_sha256=sha((out / "diagnostic.jsonl").read_bytes()))
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(int(run(**vars(parser.parse_args())) > 0))
