"""Measure throughput of resident batches with a fixed ordered workload.

Each batch retains all exact inputs and outputs until the last operation
completes. The solver runs serial calls on one stream, including any internal
synchronization. Upload, download and verification fall outside the interval.
"""

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import warp as wp

import ember_warp as ew
from ember_warp.engine import live_bytes

from .pairs import SEED, catalog, check_buffers, cpu_stats, digest, failure, load_asset, machine, prepare
from .recover import REPO, sha
from .validation import check_sample

DEFAULT_ROWS = [34, 346, 350, 374]


def measure_group(rows, meshes, device, config, checks):
    """Time a single resident batch and retain all outputs for inspection."""
    groups = [prepare(meshes[r["source_row"]], device) for r in rows]
    buffers = [(s.pool, s.attrs, s.jumps, s.certified) for s in groups]
    if device.is_cuda:
        begin, end = (wp.Event(device, enable_timing=True) for _ in range(2))
    wp.synchronize_device(device)
    if device.is_cuda:
        wp.record_event(begin)
    start = time.perf_counter_ns()
    results = [ew.boolean(s, ew.DIFFERENCE, config) for s in groups]
    if device.is_cuda:
        wp.record_event(end)
    wp.synchronize_device(device)
    wall_ms = (time.perf_counter_ns() - start) * 1e-6
    resident = wp.get_event_elapsed_time(begin, end) if device.is_cuda else wall_ms
    high = wp.get_mempool_used_mem_high(device) if device.is_cuda and wp.is_mempool_enabled(device) else None
    items = []
    live = live_bytes(buffers)
    observed = live
    for row, scene, buf, output in zip(rows, groups, tuple(buffers), results, strict=True):
        observed = max(observed, live - live_bytes(buf) + output.stats["peak_bytes"])
        buffers.append((output.pool, output.attrs, output.front, output.back))
        live = live_bytes(buffers)
        arrays = output.numpy()
        check_buffers(arrays)
        value = digest(arrays)
        key = row["case_id"]
        if key not in checks:
            ew.verify(output)
            sampled = check_sample(arrays, scene.corners.numpy(), row["nA"], SEED)
            checks[key] = {
                "case_id": key,
                "nA": row["nA"],
                "nB": row["nB"],
                "snapped_hash": digest({"corners": scene.corners.numpy()}),
                "frame": dataclasses.asdict(scene.frame),
                "n": output.n,
                "digest": value,
                "sampled_patches": sampled,
            }
        if checks[key]["digest"] != value:
            raise AssertionError("Non-deterministic batch output")
        items.append({"case_id": key, "digest": value, "n": output.n})
    return {
        "cases": items,
        "ms": resident,
        "wall_ms": wall_ms,
        "observed_live_peak_bytes": max(observed, live),
        "process_pool_high_bytes": high,
    }


def run_batch(out, device="cpu", batch_size=1, rows=DEFAULT_ROWS, reps=7, warmups=2, npz=None):
    """Compare divisors of a fixed workload using equal work per sample."""
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) > 999:
        raise ValueError("Expected distinct pair indices from 0..999")
    if batch_size <= 0 or len(rows) % batch_size or reps < 1 or warmups < 0:
        raise ValueError("Require complete positive batches, positive repetitions and nonnegative warmups")
    device = wp.get_device(device)
    cases, assets = catalog()
    chosen = [cases[i] for i in rows]
    groups = [chosen[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    cfg = ew.Config()
    meta = {
        "machine": machine(device),
        "variant": dataclasses.asdict(cfg),
        "seed": SEED,
        "batch_size": batch_size,
        "requested": rows,
        "repetitions": reps,
        "warmups": warmups,
        "input": "npz" if npz else "raw",
        "pairs_sha256": sha((REPO / "cases/pairs.jsonl").read_bytes()),
        "assets_sha256": sha((REPO / "cases/pairs-assets.jsonl").read_bytes()),
        "sources": {
            str(p.relative_to(REPO)): sha(p.read_bytes())
            for p in [*sorted((REPO / "ember_warp").glob("*.py")), REPO / "bench/batch.py", REPO / "bench/pairs.py"]
        },
    }
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "config.json").open("x") as stream:
        json.dump(meta, stream, indent=2)
    base = {
        "suite": "batch",
        "fidelity": "reconstructed",
        "scope": "resident batches in serial order on one stream",
        "device": str(device),
        "input": meta["input"],
        "batch_size": batch_size,
        "workload": rows,
        "reps": reps,
        "triangles": sum(r["nA"] + r["nB"] for r in chosen),
    }
    checked = {}
    failed = 0
    with (out / "raw.jsonl").open("x") as stream, wp.ScopedDevice(device):
        row = dict(base, phase="load")
        try:
            data = {
                r["source_row"]: [(*load_asset(assets[r[k]], npz), r["transform_" + k]) for k in "ab"] for r in chosen
            }
            for i in range(-warmups - 1, reps):
                phase = "initial" if i < -warmups else "warmup" if i < 0 else "measured"
                row = dict(base, phase=phase, repetition=i)
                samples = [measure_group(g, data, device, cfg, checked) for g in groups]
                elapsed = sum(s["ms"] for s in samples)
                row.update(
                    status="OK",
                    geometry="device verification and sampled side labels",
                    batches=samples,
                    ms=elapsed,
                    wall_ms=sum(s["wall_ms"] for s in samples),
                    triangles_per_second=1000 * row["triangles"] / elapsed,
                    observed_live_peak_bytes=max(s["observed_live_peak_bytes"] for s in samples),
                )
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(phase, i, elapsed, flush=True)
        except (AssertionError, ValueError, RuntimeError, OSError, MemoryError) as exc:
            print(exc, flush=True)
            failed = 1
            print(json.dumps(dict(row, **failure(exc))), file=stream, flush=True)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "cases": checked,
                "failed": failed,
                "cpu_end": cpu_stats(),
                "raw_sha256": sha((out / "raw.jsonl").read_bytes()),
            },
            indent=2,
        )
        + "\n"
    )
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    raise SystemExit(run_batch(**vars(parser.parse_args())))
