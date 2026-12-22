"""Replay the plate and lamp to trace each output polygon back to its leaf.

Use unmodified runtime phases in a second, untimed traversal. Require exactly
the same output arrays as the ordinary solver before publishing provenance.
"""

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from ember_warp.bsp import Level, solve
from ember_warp.frontier import advance, root, tag
from ember_warp.planes import approximate, axis, normal
from ember_warp.rings import Soup, get
from ember_warp.select import inside, publish
from ember_warp.trace import classify, hit, witness

from .gallery import inputs, scene
from .pairs import SEED, cpu_stats, digest, machine
from .recover import REPO, sha
from .validation import check_sample


@wp.kernel(enable_backward=False)
def _mixed(level: Level, operand: wp.array[int], mixed: wp.array[int]):
    i = wp.tid()
    node = level.nodes[i]
    if node.cut == 0:
        first = operand[level.pool.rings[node.start].origin]
        for j in range(node.start + 1, node.start + node.n):
            if operand[level.pool.rings[j].origin] != first:
                mixed[i] = 1
                return


@wp.kernel(enable_backward=False)
def _capture(
    level: Level,
    cells: Soup,
    ids: wp.array[int],
    front: wp.array2d[int],
    back: wp.array2d[int],
    enabled: wp.array[int],
    mixed: wp.array[int],
    op: int,
    keep: wp.array[int],
    paths: wp.array2d[wp.vec3d],
):
    t = wp.tid()
    if enabled[t] == 0 or inside(front, t, op) == inside(back, t, op):
        return
    keep[t] = 1
    if mixed[ids[t]] == 0:
        return
    # Show only integer local paths accepted by the classification kernel.
    # The infinitesimal offsets used in its hit tests vanish on projection.
    r = cells.rings[t]
    node = level.nodes[ids[t]]
    s = get(cells.planes, r.s)
    u = normal(s)
    k = int(0)
    if wp.abs(u[1]) > wp.abs(u[0]):
        k = 1
    if wp.abs(u[2]) > wp.abs(u[k]):
        k = 2
    i = 1 if k == 0 else 0
    j = 1 if k == 2 else 2
    mean = witness(cells, r)
    target = wp.vec3i()
    for h in range(3):
        target[h] = wp.clamp(int(wp.floor(mean[h] + wp.float64(0.5))), node.lo[h], node.hi[h] - 1)
    a = axis(i, target[i])
    b = axis(j, target[j])
    if not hit(cells, r, a, b, s, 1):
        return
    keep[t] = 2
    x = wp.vec3d(node.lo)
    paths[t, 0] = x
    x[i] = wp.float64(target[i])
    paths[t, 1] = x
    x[j] = wp.float64(target[j])
    paths[t, 2] = x
    paths[t, 3] = approximate(a, b, s)


def capture(bound, cfg, expected, out):
    """Check leaf IDs against all emitted origins and save compact preimages."""
    device = bound.device
    op = int(ew.DIFFERENCE)
    stats = dict.fromkeys(("pruned", "leaves", "levels", "retries", "rescues", "scratch_bytes", "cells"), 0)
    stats["frontiers"] = []
    level = root(bound)
    depth = 0
    groups, early, boxes, paths, owners = [], [], [], [], []
    emitted = 0
    with (out / "leaves.jsonl").open("x") as index:
        while True:
            plan, ready = tag(bound, level, op, cfg, stats, depth)
            nodes = level.nodes.numpy()
            if depth == 10:
                early = np.stack([nodes["lo"], nodes["hi"]], axis=1).copy()
            if ready:
                mixed = wp.zeros(len(nodes), dtype=int, device=device)
                wp.launch(_mixed, len(nodes), inputs=[level, bound.operand, mixed], device=device)
                subset = nodes[mixed.numpy() == 1]
                boxes.extend(np.stack([subset["lo"], subset["hi"]], axis=1))
                for cells, ids in solve(level, cfg, stats):
                    sides = classify(bound, level, cells, ids, cfg, stats)
                    groups.append((cells, *sides))
                    count = len(ids)
                    keep = wp.zeros(count, dtype=int, device=device)
                    path = wp.empty((count, 4), dtype=wp.vec3d, device=device)
                    wp.launch(_capture, count, inputs=[level, cells, ids, *sides, mixed, op, keep, path], device=device)
                    flags = keep.numpy()
                    paths.append(path.numpy()[flags == 2])
                    leaf = ids.numpy()[flags > 0]
                    origin = cells.rings.numpy()["origin"][flags > 0]
                    owners.append(origin)
                    starts = np.flatnonzero(np.r_[True, leaf[1:] != leaf[:-1]]) if len(leaf) else []
                    for a, b in zip(starts, [*starts[1:], len(leaf)]):
                        record = [depth, int(leaf[a]), emitted + int(a), origin[a:b].tolist()]
                        print(json.dumps(record, separators=(",", ":")), file=index)
                    emitted += len(origin)
            if plan is None:
                break
            level = advance(bound, level, plan, cfg, lambda _: None)
            depth += 1
    replay = publish(bound, level.pool.planes, groups, op, stats)
    arrays = replay.numpy()
    if emitted != replay.n or digest(arrays) != expected:
        raise AssertionError("Instrumented traversal changed the packed result")
    origin = np.concatenate(owners)
    np.testing.assert_array_equal(arrays["source"], (origin >= 12).astype(int))
    np.testing.assert_array_equal(arrays["face"], np.where(origin >= 12, origin - 12, origin))
    if not len(early) or not boxes:
        raise AssertionError("Missing split boxes or mixed terminal nodes")
    paths = np.concatenate(paths)
    if len(paths) == 0:
        raise AssertionError("Missing accepted paths")
    return (
        early,
        np.asarray(boxes),
        paths,
        {
            "indexed_outputs": emitted,
            "index_sha256": sha((out / "leaves.jsonl").read_bytes()),
            "surviving_fraction": stats["leaves"] / (stats["leaves"] + stats["pruned"]),
            "mixed_leaves": len(boxes),
            "integer_paths_in_mixed_leaves": len(paths),
        },
    )


def draw(early, boxes, paths, frame, view, center, size, out):
    """Project subdivision, interacting leaves and accepted paths at the gallery scale."""
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection

    def project(vertices):
        scaled = vertices * (frame.length / ((1 << frame.bits) - 1))
        return ((scaled + np.array(frame.origin) - center) @ view[:, :2]) * size

    def edges(cubes):
        binary = np.array(list(np.ndindex(2, 2, 2)))
        segments = [(i, i ^ mask) for i in range(8) for mask in (1, 2, 4) if i & mask == 0]
        points = np.where(binary, cubes[:, None, 1], cubes[:, None, 0])
        return project(points[:, segments].reshape(-1, 2, 3))

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.4), layout="constrained")
    layers = [
        (edges(early), "#3074a6", 0.48, 0.44, "Frontier at depth 10"),
        (edges(boxes), "#017775", 0.33, 0.15, "Leaves containing both inputs"),
        (project(paths[:: max(1, len(paths) // 2200)]), "#ba4835", 0.55, 0.51, "Local winding paths · sample"),
    ]
    for ax, (lines, color, width, alpha, title) in zip(axes, layers, strict=True):
        ax.set(xlim=(-500, 500), ylim=(-500, 500), aspect="equal")
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.add_collection(LineCollection(lines, colors=color, linewidths=width, alpha=alpha))
    fig.suptitle("Figure 1   ·   Plate minus lamp   ·   Reconstructed placement", fontsize=15)
    fig.savefig(out / "traversal.png", dpi=145)
    plt.close(fig)


def run(out, device, npz):
    """Require matching profiled, replayed and recorded boundaries before rendering."""
    out.mkdir(exist_ok=False, parents=True)
    device = wp.get_device(device)
    cfg = ew.Config(profile=True)
    meta = {
        "machine": machine(device),
        "config": dataclasses.asdict(cfg),
        "seed": SEED,
        "sources": {
            str(p.relative_to(REPO)): sha(p.read_bytes())
            for p in [*sorted((REPO / "ember_warp").glob("*.py")), REPO / "bench/pipeline.py"]
        },
    }
    meta["machine"]["timer"] = "synchronized perf_counter_ns"
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    previous = json.loads((REPO / "bench/evidence/gallery-cuda1-1/raw.jsonl").read_text())
    _, parts = scene(1, npz=npz)
    with wp.ScopedDevice(device):
        bound = ew.bind(inputs(parts, device))
        corners = bound.corners.numpy()
        snapped = digest({"corners": corners})
        wp.synchronize_device(device)
        start = time.perf_counter_ns()
        measured = ew.boolean(bound, ew.DIFFERENCE, cfg)
        wp.synchronize_device(device)
        total = (time.perf_counter_ns() - start) * 1e-6
        ew.verify(measured)
        arrays = measured.numpy()
        value = digest(arrays)
        if value != previous["digest"][0] or snapped != previous["snapped_hash"]:
            raise AssertionError("Changed uninstrumented result or grid")
        sampled = check_sample(arrays, corners, 12, SEED)
        early, boxes, paths, report = capture(bound, cfg, value, out)
    draw(
        early,
        boxes,
        paths,
        bound.frame,
        np.array(previous["view"]),
        np.array(previous["center"]),
        previous["pixels_per_unit"],
        out,
    )
    row = {
        "suite": "gallery",
        "case_id": "fig01-1-traversal",
        "figure": 1,
        "device": str(device),
        "input": "indexed" if npz else "raw",
        "phase": "check",
        "scope": "instrumented resident wall profile",
        "fidelity": "reconstructed",
        "geometry": "device verification, sampled labels and all leaf origins",
        "status": "OK",
        "profile_ms": total,
        "stats": measured.stats,
        "snapped_hash": snapped,
        "digest": value,
        "sampled_patches": sampled,
        "render": "traversal.png",
        "cpu_end": cpu_stats(),
        **report,
    }
    (out / "raw.jsonl").write_text(json.dumps(row) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
