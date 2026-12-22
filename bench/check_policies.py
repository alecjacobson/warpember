"""Replay every distinct measured surface for exact comparison and exercise the certified shortcut."""

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from tests.oracle import require
from tests.overlay import compare_packed

from .pairs import catalog, cpu_stats, digest, load_asset, machine
from .recover import sha


def replay(index, directory, scratch, device):
    """Write immutable packed results. Each must reproduce its recorded digest."""
    device = wp.get_device(device)
    cases, assets = catalog()
    row = cases[index]
    variants = {}
    for path in directory.glob(f"*-{index}/raw.jsonl"):
        configs = json.loads(path.with_name("config.json").read_bytes())["variants"]
        for record in map(json.loads, path.read_text().splitlines()):
            if record["status"] == "OK" and record["phase"] == "measured":
                key = record["digest"]
                name = record["variant"]
                item = variants.setdefault(key, {"config": configs[name], "variants": []})
                if name not in item["variants"]:
                    item["variants"].append(name)
    if not variants:
        raise ValueError(f"No measurements on row {index}")
    scratch.mkdir(parents=True, exist_ok=False)
    details = {"machine": machine(device), "source_row": index, "variants": variants}
    meshes = [(*load_asset(assets[row[k]], os.environ.get("THINGI10K_NPZ")), row["transform_" + k]) for k in "ab"]
    frame = ew.joint_frame([(v, m) for v, _, m in meshes], device=device)
    parts = [ew.import_triangles(v, f, frame, i, device, m) for i, (v, f, m) in enumerate(meshes)]
    bound = ew.bind(parts)
    for key, entry in variants.items():
        result = ew.boolean(bound, ew.DIFFERENCE, ew.Config(**entry["config"]))
        arrays = result.numpy()
        require(digest(arrays) == key, "Failed to match native output " + key)
        np.savez(scratch / (key + ".npz"), **arrays)
    # A full self-arrangement first verifies that no input has overlapping
    # interiors or a side pair other than (0,1). This is preprocessing.
    wp.synchronize_device(device)
    start = time.perf_counter_ns()
    certified = [ew.certify(m) for m in parts]
    details["certification_ms"] = (time.perf_counter_ns() - start) / 1e6
    details["eligible"] = [part.stats["unit_boundary"] for part in certified]
    require(all(details["eligible"]), "Ineligible operand in shortcut control")
    bound = ew.bind(certified)
    timings = []
    for direct in (False, True):
        cfg = ew.Config(shortcuts=direct)
        first = None
        for rep in range(-2, 7):
            wp.synchronize_device(device)
            begin = time.perf_counter_ns()
            result = ew.boolean(bound, ew.DIFFERENCE, cfg)
            wp.synchronize_device(device)
            ms = (time.perf_counter_ns() - begin) / 1e6
            arrays = result.numpy()
            key = digest(arrays)
            if first is None:
                first = key
                ew.verify(result)
                require((result.stats["direct_faces"] > 0) == direct, "Shortcut switch did not affect the path")
                if key not in variants:
                    np.savez(scratch / (key + ".npz"), **arrays)
                    variants[key] = {"config": dataclasses.asdict(cfg), "variants": ["certified_direct"]}
            require(key == first, "Unstable output")
            timings.append(
                {
                    "direct": direct,
                    "rep": rep,
                    "resident_wall_ms": ms,
                    "digest": key,
                    "direct_faces": result.stats["direct_faces"],
                    "pairs": result.stats["pair_attempts"],
                }
            )
    details.update(timings=timings, cpu_end=cpu_stats(), replay_source_sha256=sha(Path(__file__).read_bytes()))
    (scratch / "replay.json").write_text(json.dumps(details, indent=2))


def compare(scratch, out):
    """Compare oriented multiplicities and ordered side labels offline."""
    data = json.loads((scratch / "replay.json").read_bytes())
    baseline = next(key for key, v in data["variants"].items() if "all" in v["variants"])
    with np.load(scratch / (baseline + ".npz")) as source:
        reference = dict(source)
    for key, v in data["variants"].items():
        with np.load(scratch / (key + ".npz")) as arrays:
            v["overlay"] = compare_packed(reference, arrays)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["replay", "compare"])
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--policy", type=Path, default=Path("evidence/policy"))
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.index, args.policy, args.scratch, args.device)
    else:
        compare(args.scratch, args.policy / f"check-{args.index}.json")
