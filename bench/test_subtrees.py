"""Exercise shared sibling handoff in a fresh CPU-only interpreter."""

import gzip
import json
import os
import subprocess
import sys

import pytest

from bench.subtree_report import render
from tests.oracle import require

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux fork and CPU affinity study")


def _isolated(*args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, *args], check=True, env=env, timeout=120)


def test_sibling_handoff(tmp_path):
    """Check left-child retention, right-child dispatch and exact output across persistent workers."""
    out = tmp_path / "sweep"
    _isolated(
        "-m",
        "bench.subtrees",
        "--out",
        str(out),
        "--workers",
        "2",
        "--counts",
        "1",
        "2",
        "--reps",
        "2",
        "--warmups",
        "0",
    )
    trials = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    require(len(trials) == 8, "Missing trial")
    for count in [1, 2]:
        group = [r for r in trials if r["case_id"] == f"fig24-{count}"]
        require(len({r["digest"] for r in group}) == 1, "Packed buffers changed across measurements")
        require(all(r["status"] == "OK" for r in group), "Unexpected trial failure")
        require(all((r["stats"]["splits"] > 0) == (count == 2) for r in group), "Missing unsplit/split control")
    with gzip.open(out / "events.jsonl.gz", "rt") as events:
        row = next(r for r in map(json.loads, events) if r["case_id"] == "fig24-2" and r["workers"] == 2)
    owners = {key: worker for worker, key, *_, phase in row["events"] if phase == "subdivision"}
    require(owners[1] == owners[2] and owners[3] != owners[1], "Right sibling was not dispatched")
    require({e[0] for e in row["events"] if e[-1] == "leaf"} == {0, 1}, "Expected leaf work on both workers")
    saved = (out / "summary.json").read_bytes()
    render(out)
    require((out / "summary.json").read_bytes() == saved, "Plot regeneration changed calculated speeds")
    with (out / "raw.jsonl").open("a") as modified:
        modified.write("\n")
    with pytest.raises(ValueError, match="Changed trial records"):
        render(out)


def _check_pruning_and_exhaustion():
    from bench.subtrees import CONFIG, audit, bind_inputs, digest, ew, physical_first, trial, workers
    from cases.fixtures import box, soup

    a = soup([box((0,) * 3, (2,) * 3), box((5,) * 3, (7,) * 3)])
    b = box((20,) * 3, (30,) * 3)
    scene = bind_inputs([a, b], None, "cpu")
    reference = ew.boolean(scene, ew.INTERSECTION, CONFIG)
    affinity = physical_first()[:1]
    with workers([scene], affinity, arena_bytes=1 << 20) as resources:
        result, events, elapsed = trial(0, scene, *resources)
        audit(events, result.stats, len(affinity), elapsed)
        require(result.n == 0 and result.stats["pruned"] > 0, "Expected pruning and an empty result")
        require(digest(result.numpy()) == digest(reference.numpy()), "Incorrect empty output")
    with pytest.raises(ew.GeometryError, match="CAPACITY"), workers([scene], affinity, arena_bytes=64) as resources:
        trial(0, scene, *resources)


def test_pruning_and_exhaustion():
    """Return an empty intersection and propagate a typed worker error on shared-arena exhaustion."""
    _isolated("-c", "from bench.test_subtrees import _check_pruning_and_exhaustion; _check_pruning_and_exhaustion()")
