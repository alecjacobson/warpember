"""Check PairPlan twice per strict pair and compare all labelled surface geometry."""

import argparse
import dataclasses
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from ember_warp.exact_io import _group
from ember_warp.minors import det3, det4
from ember_warp.model import launch
from ember_warp.rings import Soup
from tests.oracle import require
from tests.overlay import compare_packed

from .consistency import verify_overlay
from .groups import groups, verify_batches
from .overlay import STRATA
from .pairs import SEED, catalog, check_buffers, cpu_stats, digest, failure, load_asset, machine, prepare
from .recover import REPO, sha
from .validation import check_sample

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _labels_kernel(front: wp.array2d[int], back: wp.array2d[int], offset: int, labels: wp.array[wp.vec4i]):
    i = wp.tid()
    labels[offset + i] = wp.vec4i(front[i, 0], front[i, 1], back[i, 0], back[i, 1])


@wp.kernel
def _compare_kernel(
    pool: Soup,
    labels: wp.array[wp.vec4i],
    split: int,
    heads: wp.array[int],
    links: wp.array[wp.vec3i],
    bad: wp.array[int],
):
    # Implement the same event cancellation as tests.overlay.compare_packed.
    # Check both incident lines at every endpoint, counting starts minus
    # ends with opposite weights for the two surfaces. The modular hash
    # only shortlists candidates. No hashed equality is accepted as exact.
    i = wp.tid()
    planes = pool.planes
    edges = pool.edges
    row = links[i][0]
    ring = pool.rings[row]
    s = ring.s
    e = edges[i - 1 if i > ring.start else i + ring.n - 1]
    g = edges[i]
    incoming = int(0)
    outgoing = int(0)
    j = heads[links[i][1]] - 1
    while j >= 0:
        h = j
        j = links[h][2] - 1
        other = links[h][0]
        if not (labels[row] == labels[other]):  # noqa: SIM201 - Warp vectors have no != operator.
            continue
        q = pool.rings[other]
        u = q.s
        if s != u:
            # The three independent normals s,e,g form a basis. Both
            # zero minors make u parallel to s, and the third tests its
            # orientation. Incidence then establishes plane equality.
            if det3(planes, s, e, u) != 0 or det3(planes, s, g, u) != 0:
                continue
            if det3(planes, u, e, g) <= 0 or det4(planes, s, e, g, u) != 0:
                continue
        a = edges[h - 1 if h > q.start else h + q.n - 1]
        b = edges[h]
        if det4(planes, s, e, g, a) != 0 or det4(planes, s, e, g, b) != 0:
            continue
        # Both vertices are now known equal. Parallel lines on this
        # oriented support through that point are the same line.
        weight = 1 if other < split else -1
        incoming += weight * (int(det3(planes, s, e, b) == 0) - int(det3(planes, s, e, a) == 0))
        outgoing += weight * (int(det3(planes, s, g, b) == 0) - int(det3(planes, s, g, a) == 0))
    if incoming != 0 or outgoing != 0:
        wp.atomic_max(bad, 0, i + 1)


def compare_device(a, b):
    """Compare all oriented support, winding and endpoint events in two verified solids.

    The caller supplies convex, correctly oriented rings in a common frame
    with two front and two back counts. Equal signed endpoint derivatives
    imply equal compactly supported line intervals even across T-junctions.
    Equal planar boundaries then imply equal oriented polygon multiplicity
    because the exterior has zero multiplicity.
    """
    joined = ew.bind([a, b])
    size, device = len(joined.edges), joined.device
    labels = wp.empty(joined.n, dtype=wp.vec4i, device=device)
    for mesh, offset in ((a, 0), (b, a.n)):
        require(mesh.front.shape == mesh.back.shape == (mesh.n, 2), "Unexpected winding shape")
        launch(_labels_kernel, mesh.n, [mesh.front, mesh.back, offset, labels], device)
    heads = wp.zeros(size, dtype=int, device=device)
    links = wp.empty(size, dtype=wp.vec3i, device=device)
    bad = wp.zeros(1, dtype=int, device=device)
    for prime in (2147483647, 1000000007, 998244353, 0):
        launch(_group, joined.n, [joined.pool, prime, heads, links, bad], device)
        if not bad.numpy()[0]:
            break
        heads.zero_()
        bad.zero_()
    launch(_compare_kernel, size, [joined.pool, labels, a.n, heads, links, bad], device)
    mismatch = int(bad.numpy()[0])
    require(mismatch == 0, f"Oriented labelled overlay differs at packed edge {mismatch - 1}")
    return {"rings": [a.n, b.n], "edges": [len(a.edges), len(b.edges)], "residual_events": 0}


def _archives():
    """Require both survey ledgers and the exact overlays for any differently packed pair."""
    root = REPO / "evidence"
    cpu = verify_batches(sorted((root / "cpu").glob("b*")), 1)
    cuda = verify_batches(sorted((root / "survey").glob("b*")), 1)
    for i, a in cpu.items():
        b = cuda[i]
        for key in ("case_id", "case_hash", "frame", "snapped_hash", "status", "nA", "nB"):
            require(a.get(key) == b.get(key), f"Conflicting survey field {key} on row {i}")
        require(a["device"] == "cpu" and b["device"] == "cuda:0", "Unexpected survey devices")
        require(a["status"] in ("OK", "INVALID_INPUT"), "Unexpected reference status")
        if a.get("digest") != b.get("digest"):
            name = a["case_id"]
            verify_overlay(root / f"differences/pair-{i}", name, {"cpu": {name: a}, "cuda": {name: b}})
    return cpu, cuda


def _replay(scene, record):
    """Rebuild on capacity exhaustion and require identical packed output on the same graph."""
    capacity = None
    record["capacities"] = []
    for attempt in range(7):
        plan = ew.PairPlan(scene, ew.DIFFERENCE, capacity=capacity)
        record["capacities"].append(plan.capacity)
        plan.launch()
        try:
            first = plan.mesh()
        except ew.GeometryError as exc:
            if exc.status != ew.Status.CAPACITY or attempt == 6:
                raise
            capacity = 2 * plan.capacity
            del plan
            continue
        record["digest"] = digest(first.numpy())
        plan.launch()
        second = plan.mesh()
        record["repeat_digest"] = digest(second.numpy())
        require(record["digest"] == record["repeat_digest"], "Non-deterministic packed graph output")
        return second


def _validate_case(row, assets, npz, device, record, reference):
    meshes = [(*load_asset(assets[row[key]], npz), row["transform_" + key]) for key in "ab"]
    try:
        scene = prepare(meshes, device)
    except ew.GeometryError as exc:
        if exc.status != ew.Status.INVALID_INPUT or reference["status"] != exc.status.value:
            raise
        require("collapsed" in str(exc), "Unrelated strict failure")
        record.update(status=exc.status.value, detail=str(exc), matched=True)
        return
    require(reference["status"] == "OK", "Strict import unexpectedly succeeded")
    corners = scene.corners.numpy()
    record["snapped_hash"] = digest({"corners": corners})
    require(record["snapped_hash"] == reference["snapped_hash"], "Snapped triangles changed")
    require(json.loads(json.dumps(dataclasses.asdict(scene.frame))) == reference["frame"], "Frame changed")
    result = _replay(scene, record)
    data = result.numpy()
    check_buffers(data)
    record.update(n=result.n, edges=len(result.edges), planes=len(result.planes), stats=result.stats)
    record["verified"] = ew.verify(result).value
    for key, inside in (("front", False), ("back", True)):
        counts = data[key]
        require(counts.shape == (result.n, 2), "Unexpected winding vector shape")
        selected = (counts[:, 0] != 0) & (counts[:, 1] == 0)
        require(np.all(selected == inside), f"Invalid {key} on difference boundary")
    source, face = data["source"], data["face"]
    require(np.array_equal(source, data["operand"]), "Changed operand provenance")
    require(np.all((source == 0) | (source == 1)), "Unknown source")
    require(np.all((face >= 0) & (face < np.where(source == 0, row["nA"], row["nB"]))), "Unknown face")
    require(np.array_equal(corners[face + source * row["nA"]], data["corners"]), "Changed source triangle")
    record["sampled"] = check_sample(data, corners, row["nA"], SEED)
    baseline = ew.boolean(scene, ew.DIFFERENCE, ew.Config())
    original = baseline.numpy()
    record["regenerated_digest"] = digest(original)
    require(record["regenerated_digest"] == reference["digest"], "Established solver no longer matches survey")
    record["overlay"] = compare_device(result, baseline)
    if row["source_row"] in STRATA:
        record["python_overlay"] = compare_packed(data, original)
    record.update(status="OK", matched=True)


def run(out, rows, npz, device="cuda:0"):
    """Check a bounded list of distinct zero-based rows, retaining every failure."""
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= 1000:
        raise ValueError("Choose distinct indices in 0..999")
    cases, assets = catalog()
    cpu, cuda = _archives()
    out.mkdir(exist_ok=False, parents=True)
    device = wp.get_device(device)
    meta = {
        "machine": machine(device),
        "requested": rows,
        "seed": SEED,
        "input": "npz" if npz else "raw",
        "sources": {
            str(path.relative_to(REPO)): sha(path.read_bytes())
            for path in [
                *sorted((REPO / "ember_warp").glob("*.py")),
                *(
                    REPO / path
                    for path in (
                        "bench/resident_check.py",
                        "bench/pairs.py",
                        "bench/validation.py",
                        "tests/oracle.py",
                        "tests/overlay.py",
                        "cases/pairs.jsonl",
                        "cases/pairs-assets.jsonl",
                    )
                ),
            ]
        },
    }
    failed = 0
    log = out / "checks.jsonl"
    with wp.ScopedDevice(device), log.open("x") as stream:
        for i in rows:
            row = cases[i]
            record = {
                "case_id": row["case_id"],
                "source_row": i,
                "matched": False,
                "expected": cuda[i]["status"],
                "cpu_digest": cpu[i].get("digest"),
                "cuda_digest": cuda[i].get("digest"),
            }
            try:
                _validate_case(row, assets, npz, device, record, cuda[i])
            except (AssertionError, ValueError, OSError, RuntimeError, MemoryError) as exc:
                record.update(failure(exc))
                failed += 1
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            print(record["case_id"], record["status"], record.get("detail", ""), flush=True)
    meta.update(failed=failed, cpu_end=cpu_stats(), checks_sha256=sha(log.read_bytes()))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return failed


def summarize(out):
    """Require exact agreement on all 1,000 survey indices and verify the log hashes."""
    cpu, cuda = _archives()
    seen = set()
    statuses = Counter()
    totals = Counter()
    sources = None
    for folder in sorted(out.glob("b*")):
        meta = json.loads((folder / "manifest.json").read_bytes())
        log = (folder / "checks.jsonl").read_bytes()
        require(meta["checks_sha256"] == sha(log) and not meta["failed"], f"Bad batch {folder}")
        if sources is not None:
            require(meta["sources"] == sources, "Mixed solver or validator revisions")
        sources = meta["sources"]
        results = list(map(json.loads, log.splitlines()))
        require(meta["requested"] == [r["source_row"] for r in results], "Changed batch order")
        for r in results:
            i = r["source_row"]
            key = r["case_id"]
            require(i not in seen and key == cuda[i]["case_id"], f"Bad row {i}")
            seen.add(i)
            require(r["matched"] and r["expected"] == r["status"] == cuda[i]["status"], f"Wrong outcome at {key}")
            statuses[r["status"]] += 1
            if r["status"] == "OK":
                require(r["snapped_hash"] == cuda[i]["snapped_hash"], f"Input changed at {key}")
                require(r["cpu_digest"] == cpu[i]["digest"], f"CPU reference changed at {key}")
                require(
                    r["cuda_digest"] == r["regenerated_digest"] == cuda[i]["digest"], f"CUDA replay changed at {key}"
                )
                require(r["digest"] == r["repeat_digest"], f"Graph replay differs at {key}")
                require(r["verified"] == "OK" and len(r["sampled"]) == min(2, r["n"]), f"Unverified result at {key}")
                require(r["overlay"]["residual_events"] == 0, f"Unmatched geometry at {key}")
                if i in STRATA:
                    require(r["python_overlay"] == r["overlay"], f"Independent overlay differs at {key}")
                totals.update(
                    rings=r["n"],
                    edges=r["edges"],
                    samples=len(r["sampled"]),
                    replays=len(r["capacities"]) - 1,
                    rescues=r["stats"]["rescues"],
                    baseline_rings=r["overlay"]["rings"][1],
                    baseline_edges=r["overlay"]["edges"][1],
                )
    require(seen == set(range(1000)), f"Missing {1000 - len(seen)} survey outcomes")
    summary = {"outcomes": dict(statuses), "totals": dict(totals), "python_overlays": sorted(STRATA)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--npz", type=Path, default=os.getenv("THINGI10K_NPZ"))
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--rows", type=int, nargs="+")
    method.add_argument("--batch", type=int, choices=range(50))
    method.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out)
    else:
        batch = args.batch
        selected = args.rows if batch is None else groups(20, set())[batch]
        output = args.out if batch is None else args.out / f"b{batch:02}"
        raise SystemExit(int(bool(run(output, selected, args.npz, args.device))))
