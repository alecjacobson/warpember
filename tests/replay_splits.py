"""Replay the differing ordered digests with two CPU rounding models for variance.

Run as a standalone process. The diagnostic wraps the split scheduler only
during each replay. It leaves geometric predicates and clipping untouched.
"""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import ember_warp as ew
from cases.fixtures import digest
from ember_warp import engine, frontier
from tests.oracle import decode, require
from tests.random_scenes import bind_inputs, scene


def _class_wall(node, centers, operands, corners):
    """Retain native class-box decisions before reaching the variance heuristic."""
    first = operands == operands[0]
    if first.all():
        return False
    for group in (first, ~first):
        sample = centers[group][:64]
        mean = sum(sample) / len(sample)
        other = corners[~group].reshape(-1, 3)
        low, high = other.min(axis=0), other.max(axis=0)
        if np.any((node["lo"] < low) & (low < node["hi"]) & (low > mean)):
            return True
        if np.any((node["lo"] < high) & (high < node["hi"]) & (high < mean)):
            return True
    return False


def _variance(node, centers, fused):
    """Evaluate the two multiply-adds with either one or two roundings each."""

    def square_plus(x, y, sign):
        if not fused:
            return y + sign * x * x
        return float(Fraction(y) + sign * Fraction(x) ** 2)

    sample = centers[:: (len(centers) + 63) // 64]
    mean = sum(sample) / len(sample)
    variance = []
    for values, mu in zip(sample.T, mean, strict=True):
        total = 0.0
        for x in values:
            total = square_plus(float(x), total, 1)
        variance.append(square_plus(float(mu), total / len(sample), -1))
    extent = node["hi"] - node["lo"]
    k = int(np.argmax(extent))
    for h in range(3):
        if extent[h] > 1 and variance[h] > variance[k]:
            k = h
    cut = math.floor(mean[k] + 0.5)
    if not node["lo"][k] < cut < node["hi"][k]:
        cut = int(node["lo"][k] + extent[k] // 2)
    return (k, cut), variance


def replay(data, fused, changes):
    """Replace variance cuts on writable CPU views immediately after tagging."""

    def tag(bound, level, op, cfg, stats, depth):
        plan, ready = frontier.tag(bound, level, op, cfg, stats, depth)
        if plan is None:
            return plan, ready
        centers = wp.empty(len(level.ids), dtype=wp.vec3d, device="cpu")
        wp.launch(frontier._centers, len(level.ids), inputs=[level, centers, cfg.threshold], device="cpu")
        origins = level.pool.rings.numpy()["origin"]
        operands = bound.attrs.operand.numpy()[origins]
        corners = bound.attrs.corners.numpy()[origins]
        planes = level.pool.planes.numpy()
        for i, node in enumerate(level.nodes.numpy()):
            if node["cut"] <= 0:
                continue
            span = slice(node["start"], node["start"] + node["n"])
            sample = centers.numpy()[span]
            if _class_wall(node, sample, operands[span], corners[span]):
                continue
            ordinary, before = _variance(node, sample, False)
            combined, after = _variance(node, sample, True)
            if fused and ordinary != combined:
                changes.append(
                    {
                        "depth": depth,
                        "node": i,
                        "separate": ordinary,
                        "fused": combined,
                        "before": before,
                        "after": after,
                    }
                )
            k, x = combined if fused else ordinary
            normal = [0, 0, 0]
            normal[k] = 1
            planes[node["cut"] - 1] = (*normal, abs(x), 0, 1 << 31 if x > 0 else 0)
            node["axis"] = k
            node["coord"] = x
        return plan, ready

    with patch.object(engine, "tag", tag):
        result = ew.arrange(data, ew.Config())
    return result.n, hashlib.sha256(repr(decode(result.numpy())).encode()).hexdigest()


def run(records, out):
    """Verify that variance rounding alone suffices to reproduce each saved digest."""
    cpu = list(map(json.loads, (records / "cpu.jsonl").read_text().splitlines()))
    cuda = [json.loads(row) for p in sorted(records.glob("cuda-*.jsonl")) for row in p.read_text().splitlines()]
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        for a, b in zip(cpu, cuda, strict=True):
            for key in ("case_id", "seed", "input_sha256", "jumps", "config"):
                require(a[key] == b[key], f"Input mismatch for {key}")
            if a["digest"] == b["digest"]:
                continue
            index = a["case_id"]
            require(not a["config"], "Expected the default class heuristic")
            _, meshes, jumps = scene(index, a["seed"])
            require(a["input_sha256"] == digest(meshes) and a["jumps"] == jumps, "Scene changed")
            data = bind_inputs(meshes, jumps, "cpu")
            changes = []
            row = {"case_id": index, "changed_splits": changes}
            for fused, target in ((False, a), (True, b)):
                cells, observed = replay(data, fused, changes)
                require((cells, observed) == (target["cells"], target["digest"]), f"Different replay at {index}")
                row["fused" if fused else "separate"] = {"cells": cells, "digest": observed}
            require(changes, f"No split changed in case {index}")
            print(json.dumps(row), file=stream)
            count += 1
    print(f"Reproduced both orders in all {count} differing cases among {len(cpu)} pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("evidence/refined"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
