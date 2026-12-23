"""Check CUDA pair selection against exact rational winding and coverage on small scenes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import warp as wp

import ember_warp as ew
from tests.oracle import closed, compare, decode, reference, require, select
from tests.random_scenes import FAMILIES, scene

from .pairs import SEED, digest

_RULES = [
    ("union", ew.UNION, any),
    ("intersection", ew.INTERSECTION, all),
    ("difference", ew.DIFFERENCE, lambda w: w[0] != 0 and w[1] == 0),
    ("xor", ew.XOR, lambda w: (w[0] == 0) != (w[1] == 0)),
    ("level-2", ew.at_least(2), lambda w: w[0] >= 2),
]


def run(out, batch, device, both=False):
    """Use the two-operand subsequence with 20 scenes per family and indicator."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"oracle-{batch}.jsonl"
    with path.open("x") as stream:
        for i in range(100 * batch, 100 * (batch + 1)):
            repeat, family = divmod(i, len(FAMILIES))
            index = (5 * repeat + 1) * len(FAMILIES) + family
            kind, meshes, _ = scene(index, seed=SEED)
            name, indicator, inside = _RULES[repeat % len(_RULES)]
            imports = [ew.import_triangles(v, f, source=j, device=device) for j, (v, f) in enumerate(meshes)]
            bound = ew.bind(imports)
            result = ew.boolean(bound, indicator)
            require("cuts" in result.stats, "Expected the CUDA pair solver")
            require(ew.verify(result) == ew.Status.OK, "Failed exact incidence check")
            arrays = result.numpy()
            actual = decode(arrays)
            target = select(reference(meshes), inside)
            compare(actual, target, oriented=True)
            closed(actual)
            record = {
                "index": index,
                "family": kind,
                "indicator": name,
                "rings": result.n,
                "digest": digest(arrays),
                "status": result.status.value,
            }
            if both:
                left, right = map(ew.MeshIndex, imports)
                plan = ew.IndexedPlan(left, right, indicator)
                plan.launch()
                indexed = plan.mesh()
                require(ew.verify(indexed) == ew.Status.OK, "Failed indexed incidence check")
                record["indexed_digest"] = digest(indexed.numpy())
                require(record["indexed_digest"] == record["digest"], f"Indexed mismatch at scene {index}")
            print(json.dumps(record), file=stream, flush=True)
    print(f"Checked {path}")


def summarize(out, both=False):
    """Require all independent cases and report coverage."""
    counts = Counter()
    for batch in range(10):
        records = list(map(json.loads, (out / f"oracle-{batch}.jsonl").read_text().splitlines()))
        require(len(records) == 100, "Incomplete batch")
        for i, row in enumerate(records, 100 * batch):
            repeat, family = divmod(i, len(FAMILIES))
            expected = (5 * repeat + 1) * len(FAMILIES) + family
            require(row["index"] == expected and row["status"] == "OK", f"Failed or missing scene {expected}")
            if both:
                require(row["digest"] == row.get("indexed_digest"), f"Missing indexed match {expected}")
            counts[row["family"], row["indicator"]] += 1
    for kind in FAMILIES:
        for name, _, _ in _RULES:
            require(counts[kind, name] == 20, f"Incomplete stratum {kind} {name}")
    print(f"{sum(counts.values())} matches across {len(counts)} family and indicator combinations. Seed {SEED}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(10))
    parser.add_argument("--both", action="store_true", help="Also require a byte-identical indexed solve")
    args = parser.parse_args()
    if args.batch is None:
        summarize(args.out, args.both)
    else:
        run(args.out, args.batch, wp.get_device("cuda:0"), args.both)
