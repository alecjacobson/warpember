"""Measure the authors' ordered mesh pairs on Warp, preserving failures and input hashes."""

import argparse
import dataclasses
import hashlib
import io
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import warp as wp

from .audit import triangles
from .recover import RAW, REPO, get, sha

SEED = 3530181
VARIANTS = {
    "all": {},
    "variance": {"split": "variance"},
    "median": {"split": "median"},
    "midpoint": {"split": "midpoint"},
    "no_shortcuts": {"shortcuts": False},
    "no_fast_trace": {"fast_trace": False},
    "no_prune": {"prune": False},
    "profile": {"profile": True},
}


def variants(name):
    """Change only one solver parameter per run."""
    if name == "finite":
        return {"finite": {"paper_only": True}, "shifted": {"paper_only": True, "fast_trace": False}}
    if name == "threshold":
        return {f"T{t}": {"threshold": t} for t in sorted(set(range(10, 51, 2)) | set(range(20, 31)))}
    if name == "blocks":
        return {f"block{t}": {"block_dim": t} for t in (64, 128, 256)}
    if name == "ablations":
        return {k: v for k, v in VARIANTS.items() if k != "profile"}
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant {name}")
    return {name: VARIANTS[name]}


def catalog():
    cases = [json.loads(line) for line in (REPO / "cases/pairs.jsonl").read_text().splitlines()]
    assets = [json.loads(line) for line in (REPO / "cases/pairs-assets.jsonl").read_text().splitlines()]
    return cases, {a["file_id"]: a for a in assets}


def load_asset(asset, npz=None):
    """Validate decoded source streams before timing. Keep raw STL corner order."""
    i = asset["file_id"]
    if npz:
        data = (Path(npz) / f"{i}.npz").read_bytes()
        if sha(data) != asset["npz_sha256"]:
            raise ValueError(f"NPZ hash mismatch for {i}")
        with np.load(io.BytesIO(data)) as mesh:
            return mesh["vertices"], mesh["facets"]
    directory = os.getenv("THINGI10K_RAW")
    filename = asset["raw"]
    data = (Path(directory) / filename).read_bytes() if directory else get(f"{RAW}/{filename}")
    if sha(data) != asset["raw_sha256"]:
        raise ValueError(f"Raw hash mismatch for {i}")
    v = triangles(data, asset["faces"]).reshape(-1, 3)
    return v, np.arange(len(v), dtype=np.int32).reshape(-1, 3)


def command(*args):
    try:
        return subprocess.check_output(args, cwd=REPO, timeout=5, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_stats():
    def read(name):
        path = Path("/sys/fs/cgroup") / name
        return path.read_text().strip() if path.exists() else None

    return {"quota": read("cpu.max"), "usage": read("cpu.stat")}


def machine(device):
    """Capture reproducibility information without paths, user names or environment dumps."""
    record = {
        "start": datetime.now(UTC).isoformat(),
        "revision": command("git", "rev-parse", "HEAD"),
        "dirty": bool(command("git", "status", "--porcelain")),
        "os": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "warp": wp.__version__,
        "numpy": np.__version__,
        "device": str(device),
        "model": device.name,
        "cpu": cpu_stats(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "clock": time.get_clock_info("perf_counter").implementation,
        "timer": "cuda events" if device.is_cuda else "perf_counter_ns",
    }
    if device.is_cuda:
        record.update(
            driver=wp.get_cuda_driver_version(),
            toolkit=wp.get_cuda_toolkit_version(),
            gpu=command("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"),
        )
    return record


def digest(arrays):
    """Digest native packed arrays including shapes, types and field names."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        data = np.ascontiguousarray(arrays[key])
        h.update(repr((key, data.shape, data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def check_buffers(data):
    """Catch malformed packed ranges before a timed success is recorded."""
    n = len(data["support"])
    offsets = data["offsets"]
    if len(offsets) != n + 1 or offsets[0] != 0 or offsets[-1] != len(data["edges"]) or np.any(np.diff(offsets) < 3):
        raise ValueError("Invalid ring layout")
    for field in ("support", "edges"):
        refs = data[field].astype(np.int64)
        if (refs == 0).any() or (np.abs(refs) > len(data["planes"])).any():
            raise ValueError("Plane reference outside the immutable pool")


def prepare(meshes, device):
    """Transform on device, snap into a common frame and bind unit jumps."""
    from ember_warp.model import bind, import_triangles, joint_frame

    frame = joint_frame([(v, m) for v, f, m in meshes], device=device)
    return bind(
        [
            import_triangles(v, f, frame=frame, source=i, device=device, transform=m)
            for i, (v, f, m) in enumerate(meshes)
        ]
    )


def measure(meshes, device, config, checks=None, overlay=False):
    from ember_warp import DIFFERENCE, boolean

    if device.is_cuda:
        begin, end = (wp.Event(device, enable_timing=True) for _ in range(2))
    wp.synchronize_device(device)
    t0 = time.perf_counter_ns()
    bound = prepare(meshes, device)
    if device.is_cuda:
        wp.record_event(begin)
    start = time.perf_counter_ns()
    result = boolean(bound, indicator=DIFFERENCE, config=config)
    stop = time.perf_counter_ns()
    if device.is_cuda:
        wp.record_event(end)
    arrays = result.numpy()
    wp.synchronize_device(device)
    total = (time.perf_counter_ns() - t0) * 1e-6
    resident = wp.get_event_elapsed_time(begin, end) if device.is_cuda else (stop - start) * 1e-6
    check_buffers(arrays)
    fingerprint = digest(arrays)
    report = {"geometry": "layout only"}
    if checks is not None:
        if fingerprint not in checks:
            from ember_warp import verify

            from .validation import check_sample

            verify(result)
            sampled = check_sample(arrays, bound.corners.numpy(), len(meshes[0][1]), SEED)
            compared = False
            if overlay:
                from tests.oracle import compare, decode

                patches = decode(arrays)
                if "baseline" in checks:
                    compare(patches, checks["baseline"], oriented=True)
                    compared = True
                else:
                    checks["baseline"] = patches
            checks[fingerprint] = {
                "geometry": "device verification and sampled side labels",
                "sampled_patches": sampled,
                "overlay_vs_first": compared,
            }
        report = checks[fingerprint]
    return {
        "ms": resident,
        "end_to_end_ms": total,
        "stats": result.stats,
        "n": result.n,
        "edges": len(result.edges),
        "planes": len(result.planes),
        "digest": fingerprint,
        "frame": dataclasses.asdict(bound.frame),
        "snapped_hash": digest({"corners": bound.corners.numpy()}),
        **report,
    }


def failure(exc):
    if isinstance(exc, AssertionError):
        return {"status": "INVARIANT", "error": "AssertionError", "detail": str(exc)[:400]}
    status = getattr(exc, "status", None)
    return {
        "status": status.value if status else "ERROR",
        "error": type(exc).__name__,
        "detail": str(exc)[:400] if status else "Inspect the local stderr log",
    }


def run_pairs(device="cpu", variant="all", out="runs/pairs", npz=None, rows=None, reps=7, warmups=2, overlay=False):
    """Run one case at a time. Preserve partial records and never reuse output files."""
    from ember_warp import Config

    npz = npz or os.getenv("THINGI10K_NPZ")
    cases, assets = catalog()
    configs = {name: Config(**opts) for name, opts in variants(variant).items()}
    order = list(range(len(cases))) if rows is None else list(rows)
    if not order or len(set(order)) != len(order) or min(order) < 0 or max(order) >= len(cases):
        raise ValueError("Choose distinct zero-based case indices in 0..999")
    if reps < 1 or warmups < 0:
        raise ValueError("Repetitions must be positive and warm-ups nonnegative")
    random.Random(SEED).shuffle(order)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    device = wp.get_device(device)
    if variant == "blocks" and not device.is_cuda:
        raise ValueError("Block sweep requires CUDA")
    metadata = {
        "machine": machine(device),
        "seed": SEED,
        "requested": order,
        "denominator": len(cases),
        "repetitions": reps,
        "warmups": warmups,
        "variants": {k: dataclasses.asdict(c) for k, c in configs.items()},
        "input": "npz" if npz else "raw",
        "rounding": "FP64 floor(x + 0.5)",
        "threshold_test": "<=",
        "overlay": overlay,
        "pairs_sha256": sha((REPO / "cases/pairs.jsonl").read_bytes()),
        "assets_sha256": sha((REPO / "cases/pairs-assets.jsonl").read_bytes()),
    }
    with (out / "config.json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
    failed = 0
    cold = set()
    with (out / "raw.jsonl").open("x") as stream, wp.ScopedDevice(device):

        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        for i in order:
            row = cases[i]
            base = {
                "suite": "pairs",
                "case_id": row["case_id"],
                "source_row": i,
                "reps": reps,
                "device": str(device),
                "nA": row["nA"],
                "nB": row["nB"],
                "fidelity": row["fidelity"],
                "input": "npz" if npz else "raw",
                "case_hash": sha(json.dumps([row, assets[row["a"]], assets[row["b"]]], sort_keys=True).encode()),
            }
            try:
                meshes = [(*load_asset(assets[row[k]], npz), row["transform_" + k]) for k in "ab"]
            except (OSError, ValueError) as exc:
                print(row["case_id"], exc, file=sys.stderr)
                for name in configs:
                    emit(dict(base, variant=name, status="UNAVAILABLE", error=type(exc).__name__))
                failed += len(configs)
                continue
            checks = {}
            for name, config in configs.items():
                key = dict(base, variant=name)
                reference = None
                for rep in range(-warmups - int(name not in cold), reps):
                    phase = "initial" if rep < -warmups else "warmup" if rep < 0 else "measured"
                    try:
                        sample = measure(meshes, device, config, checks if rep >= 0 else None, overlay)
                        cold.add(name)
                        if reference is not None and reference != sample["digest"]:
                            raise ValueError("Non-deterministic native output")
                        reference = sample["digest"]
                        emit(dict(key, phase=phase, repetition=rep, status="OK", **sample))
                    except (OSError, ValueError, MemoryError, RuntimeError, AssertionError) as exc:
                        print(row["case_id"], name, exc, file=sys.stderr)
                        emit(dict(key, phase=phase, repetition=rep, **failure(exc)))
                        failed += 1
                        break
    (out / "summary.json").write_text(
        json.dumps(
            {
                "failed": failed,
                "attempts": len(order) * len(configs),
                "cpu_end": cpu_stats(),
                "raw_sha256": sha((out / "raw.jsonl").read_bytes()),
            },
            indent=2,
        )
    )
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--variant", default="all")
    parser.add_argument("--out", default="runs/pairs")
    parser.add_argument("--npz")
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    raise SystemExit(int(run_pairs(**vars(parser.parse_args())) > 0))
