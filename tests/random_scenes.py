"""Exercise seeded exact overlays and retain reproducible reduced failures."""

import argparse
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import numpy as np

from cases.fixtures import box, digest, reverse, sliver, soup, tetrahedron
from tests.oracle import closed, compare, decode, reference, require, select

FAMILIES = ("nested", "coincident", "wall", "point", "edge", "oblique", "sliver", "crossing", "large", "translated")


def scene(index, seed=3530181):
    """Generate one independent integer scene, retaining each input multiplicity."""
    rng = random.Random((seed << 32) + index)
    n = 1 + (index // len(FAMILIES)) % 5
    kind = FAMILIES[index % len(FAMILIES)]
    start = [rng.randint(-8, 8) for _ in range(3)]
    size = rng.randint(2, 8)

    def block(corner, width):
        return box(corner, [x + width for x in corner], rng.choice((False, True)))

    def oriented(mesh):
        vertices, faces = mesh
        order = list(range(len(faces)))
        rng.shuffle(order)
        rotated = np.roll(faces[order], rng.randrange(3), axis=1)
        return reverse((vertices, rotated)) if rng.choice((False, True)) else (vertices, rotated)

    def shifted():
        return block([x + rng.randint(-size, size) for x in start], size)

    meshes = []
    if kind == "sliver":
        m = rng.choice([2, 17, 1 << 24, rng.randint(3, 1 << 24)])
        meshes = sliver(m)
        meshes[0] = oriented(meshes[0])
        meshes[1] = oriented(meshes[1])
        for i in range(2, n):
            meshes.append(oriented(meshes[i % 2]))
    elif kind == "nested":
        for i in range(n + 1):
            meshes.append(oriented(block([x - i for x in start], size + 2 * i)))
    elif kind == "coincident":
        meshes = [oriented(block(start, size)) for _ in range(max(n, 2))]
    elif kind in {"wall", "edge", "point"}:
        axes = rng.sample(range(3), {"wall": 1, "edge": 2, "point": 3}[kind])
        for i in range(max(n, 2)):
            meshes.append(oriented(block([x + (size * i if k in axes else 0) for k, x in enumerate(start)], size)))
    elif kind in {"oblique", "large"}:
        limit = (1 << 26) - 1 if kind == "large" else 12
        while len(meshes) < n:
            try:
                tetra = tetrahedron([[rng.randint(0, limit) for _ in range(3)] for _ in range(4)])
            except ValueError:
                continue
            meshes.append(oriented(tetra))
    elif kind == "crossing":
        meshes = [oriented(shifted()) for _ in range(n)]
        meshes[0] = soup([meshes[0], oriented(shifted())])
    else:
        meshes = [oriented(shifted()) for _ in range(n)]
    if len(meshes) > n:
        meshes = [soup(meshes[:2]), *meshes[2:]]
    jumps = np.eye(n, dtype=np.int32).tolist()
    if rng.randrange(4) == 0:
        jumps = [[rng.choice([-2, -1, 1, 2])] for _ in range(n)]
    return kind, meshes, jumps


def bind_inputs(meshes, jumps, device):
    """Upload each shape once with a unique persistent source ID."""
    import ember_warp as ew

    return ew.bind([ew.import_triangles(v, f, source=i, device=device) for i, (v, f) in enumerate(meshes)], jumps=jumps)


def check(meshes, jumps, device, options):
    """Verify every cell, side count, selected facet and boundary line."""
    import ember_warp as ew

    expected = reference(meshes, jumps)
    data = bind_inputs(meshes, jumps, device)
    result = ew.arrange(data, config=ew.Config(**options))
    require(result.status.value == "OK", f"Invalid status {result.status}")
    actual = decode(result.numpy())
    compare(actual, expected)
    selected = decode(ew.select(result, indicator=ew.UNION).numpy())
    compare(selected, select(expected, any), oriented=True)
    closed(selected)
    return {
        "cells": len(actual),
        "reference_cells": len(expected),
        "selected": len(selected),
        "digest": hashlib.sha256(repr(actual).encode()).hexdigest(),
    }


def reduce_failure(meshes, jumps, device, options, error):
    """Greedily delete operands while preserving the same failure category."""
    i = 0
    while i < len(meshes) and len(meshes) > 1:
        subset = meshes[:i] + meshes[i + 1 :]
        weights = jumps[:i] + jumps[i + 1 :]
        try:
            check(subset, weights, device, options)
        except (AssertionError, RuntimeError, ValueError) as exc:
            if type(exc) is type(error) and str(exc).split()[:2] == str(error).split()[:2]:
                meshes, jumps = subset, weights
                continue
        i += 1
    return {"meshes": [[v.tolist(), f.tolist()] for v, f in meshes], "jumps": jumps}


def run(device, count, out, seed=3530181, start=0, one_leaf=False):
    """Write one record per attempted case, including typed failures."""
    import warp as wp

    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(Path("ember_warp").glob("*.py")) + [
        Path("cases/fixtures.py"),
        Path("tests/oracle.py"),
        Path("tests/random_scenes.py"),
    ]
    manifest = {
        "command": f"python -m tests.random_scenes --device {device} --seed {seed} --start {start} --count {count} --out {out}"
        + (" --one-leaf" if one_leaf else ""),
        "warp": wp.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "device": wp.get_device(device).name,
        "arch": platform.machine(),
        "files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    }
    failures = 0
    with out.open("x", encoding="utf-8") as stream:
        for i in range(start, start + count):
            family, meshes, jumps = scene(i, seed)
            options = ({"max_depth": 0}, {"threshold": 4, "max_depth": 3, "split": "midpoint"}, {})[i % 3]
            if one_leaf:
                options = {"max_depth": 0}
            row = {
                "case_id": i,
                "seed": seed,
                "family": family,
                "operands": len(meshes),
                "config": options,
                "jumps": jumps,
                "device": device,
                "input_sha256": digest(meshes),
            }
            try:
                row.update(check(meshes, jumps, device, options))
                row["status"] = "OK"
            except (AssertionError, RuntimeError, ValueError) as error:
                failures += 1
                status = getattr(error, "status", None)
                row.update(status=getattr(status, "value", type(error).__name__), error=str(error))
                row["reduced"] = reduce_failure(meshes, jumps, device, options, error)
                print(f"Failed case {i} ({family}) with {error}", file=sys.stderr)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
    manifest.update(
        attempted=count,
        passed=count - failures,
        failures=failures,
        records_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{count - failures} of {count} scenes passed on {device}")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=3530181)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--one-leaf", action="store_true")
    args = parser.parse_args()
    if args.count < 1 or args.start < 0:
        parser.error("Use a nonnegative start and positive scene count")
    raise SystemExit(int(run(**vars(args)) > 0))
