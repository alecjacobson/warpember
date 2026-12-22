"""Measure a CPU process analogue of Figure 18 on a single Boolean per trial.

Run this Linux-only driver as a module. One coordinator performs subdivision
and publication in Warp. Persistent CPU workers share each immutable frontier,
execute one leaf at a time, then send their packed outputs through pipes.
The clock includes subdivision, shared-memory copies, dispatch, output transfer
and deterministic publication. Worker startup and validation are excluded.
"""

import argparse
import ctypes
import dataclasses
import hashlib
import json
import multiprocessing as mp
import os
import time
from contextlib import contextmanager
from multiprocessing.connection import wait
from pathlib import Path

if __name__ == "__main__":
    # Isolate CPU launches before Warp or BLAS initialize, including for fork.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import warp as wp

import ember_warp as ew
from bench.pairs import cpu_stats, digest, machine
from cases.fixtures import beams
from cases.fixtures import digest as input_digest
from ember_warp.bsp import Level, Node, solve
from ember_warp.frontier import advance, root, tag
from ember_warp.planes import Plane
from ember_warp.rings import Ring, Soup
from ember_warp.select import publish
from ember_warp.trace import classify
from tests.analytic import check_beams
from tests.oracle import decode, require
from tests.random_scenes import bind_inputs


@wp.kernel(enable_backward=False)
def _rebase(nodes: wp.array[Node], index: int, out: wp.array[Node]):
    n = nodes[index]
    n.start = 0
    out[0] = n


def _view(buffer, offset, shape, dtype):
    return wp.array(ptr=ctypes.addressof(buffer) + offset, shape=shape, dtype=dtype, device="cpu")


def _share(level, buffer):
    """Pack the active frontier in one reusable, cache-line aligned arena."""
    offset = 0
    layout = []
    for arr in (level.pool.planes, level.pool.rings, level.pool.edges, level.nodes, level.refs):
        size = arr.numpy().nbytes
        if offset + size > len(buffer):
            raise BufferError(f"Frontier requires more than {len(buffer)} bytes")
        wp.copy(_view(buffer, offset, arr.shape, arr.dtype), arr)
        layout.append((offset, arr.shape))
        offset += (size + 63) // 64 * 64
    return layout


def _leaf(buffer, layout, index, start, n):
    planes, rings, edges, nodes, refs = (
        _view(buffer, off, shape, dtype)
        for (off, shape), dtype in zip(layout, (Plane, Ring, int, Node, int), strict=True)
    )
    task = Level()
    task.pool = Soup()
    task.pool.planes = planes
    task.pool.rings = rings[start : start + n]
    task.pool.edges = edges
    task.nodes = wp.empty(1, dtype=Node, device="cpu")
    task.refs = refs[index : index + 1]
    task.ids = wp.zeros(n, dtype=int, device="cpu")
    wp.launch(_rebase, 1, inputs=[nodes, index, task.nodes], device="cpu")
    return task


def _worker(pipe, buffer, scenes, cfg, cpu):
    os.sched_setaffinity(0, {cpu})
    pipe.send(True)
    while True:
        task = pipe.recv()
        if task is None:
            return
        which, *descriptor = task
        begin = time.monotonic_ns()
        level = _leaf(buffer, *descriptor)
        scene = scenes[which]
        stats = {"retries": 0, "cells": 0, "scratch_bytes": 0, "rescues": 0}
        groups = []
        for cells, ids in solve(level, cfg, stats):
            front, back, enabled = classify(scene, level, cells, ids, cfg, stats)
            groups.append(tuple(a.numpy() for a in (cells.rings, cells.edges, front, back, enabled)))
        pipe.send((begin, time.monotonic_ns(), groups))


def physical_first():
    """Visit one logical CPU per physical core before using SMT siblings."""
    preferred, others, seen = [], [], set()
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings = path.read_text().strip() if path.exists() else str(cpu)
        (others if siblings in seen else preferred).append(cpu)
        seen.add(siblings)
    return preferred + others


@contextmanager
def pool(affinity, scenes, cfg):
    """Fork only warmed CPU state, then reuse the same workers across all trials."""
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or wp.is_cuda_available():
        raise RuntimeError("Run as a separate CPU-only process via python -m bench.scaling")
    context = mp.get_context("fork")
    buffer = context.RawArray("B", 16 << 20)
    workers = []
    connections = []
    try:
        for cpu in affinity:
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, args=(child, buffer, scenes, cfg, cpu))
            proc.start()
            child.close()
            workers.append(proc)
            connections.append(parent)
        for pipe in connections:
            if not pipe.poll(30) or pipe.recv() is not True:
                raise TimeoutError("CPU worker startup timed out")
        yield connections, buffer
    finally:
        for pipe in connections:
            try:
                pipe.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
            pipe.close()
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=10)


def _groups(data, planes):
    for rings, edges, f, b, enabled in data:
        cells = Soup()
        cells.planes = planes
        cells.rings = wp.array(rings, dtype=Ring, copy=False, device="cpu")
        cells.edges = wp.array(edges, dtype=int, copy=False, device="cpu")
        yield (cells, *[wp.array(x, dtype=int, copy=False, device="cpu") for x in (f, b, enabled)])


def trial(which, scene, cfg, connections, buffer):
    """Issue sibling leaves to idle workers and merge in original frontier order."""
    t0 = time.monotonic_ns()
    events = []
    stats = {"levels": 0, "frontiers": [], "leaves": 0, "leaf_faces": 0, "pruned": 0, "pair_attempts": 0}
    op = int(ew.INTERSECTION)
    level = root(scene)
    depth = 0
    ordered = []
    parent_ids = [-1]
    next_id = 0
    begin = t0
    while True:
        plan, ready = tag(scene, level, op, cfg, stats, depth)
        nodes = level.nodes.numpy()
        layout = _share(level, buffer) if ready else None
        end = time.monotonic_ns()
        events.append((-1, -1, -1, depth, begin - t0, end - t0, "subdivision"))
        leaves = iter(np.flatnonzero(nodes["cut"] == 0))
        outstanding = {}
        finished = {}

        def dispatch(pipe, leaves=leaves, layout=layout, nodes=nodes, outstanding=outstanding):
            i = next(leaves, None)
            if i is not None:
                i = int(i)
                pipe.send((which, layout, i, int(nodes["start"][i]), int(nodes["n"][i])))
                outstanding[pipe] = i

        for pipe in connections:
            dispatch(pipe)
        while outstanding:
            available = wait(outstanding, timeout=60)
            if not available:
                raise TimeoutError("No leaf completed within 60 seconds")
            for pipe in available:
                i = outstanding.pop(pipe)
                start, end, values = pipe.recv()
                finished[i] = values
                events.append(
                    (connections.index(pipe), next_id + i, parent_ids[i], depth, start - t0, end - t0, "leaf")
                )
                dispatch(pipe)
        ordered.extend(finished[i] for i in sorted(finished))
        if plan is None:
            break
        parent_ids = [next_id + int(i) for i in np.flatnonzero(nodes["cut"] > 0) for _ in range(2)]
        next_id += len(nodes)
        begin = time.monotonic_ns()
        level = advance(scene, level, plan, cfg, lambda _: None)
        depth += 1
    begin = time.monotonic_ns()
    groups = [group for batch in ordered for group in _groups(batch, level.pool.planes)]
    result = publish(scene, level.pool.planes, groups, op, stats)
    end = time.monotonic_ns()
    events.append((-1, -1, -1, depth, begin - t0, end - t0, "merge"))
    return result, events, end - t0


def metrics(events, total, workers):
    busy = sum(b - a for w, _, _, _, a, b, _ in events if w >= 0)
    first = {}
    for w, _, _, _, a, _, _ in events:
        if w >= 0:
            first[w] = min(first.get(w, a), a)
    return {
        "idle_fraction": 1 - busy / (workers * total),
        "used": len(first),
        "fill_ms": max(first.values()) / 1e6 if len(first) == workers else None,
    }


def plot(out, rows, timelines):
    """Use medians per case and choose the case nearest the median final speedup."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    counts = sorted({r["workers"] for r in rows})
    cases = sorted({r["case_id"] for r in rows})
    times = np.array(
        [
            [np.median([r["ms"] for r in rows if r["case_id"] == case and r["workers"] == k]) for k in counts]
            for case in cases
        ]
    )
    speed = times[:, :1] / times
    mean = np.exp(np.mean(np.log(speed), axis=0))
    fig, axis = plt.subplots(figsize=(9, 4.7), layout="constrained")
    for name, values in zip(cases, speed, strict=True):
        axis.plot(counts, values, lw=1.4, alpha=0.72, label=name)
    axis.plot(counts, mean, color="#173d4c", lw=2.5, marker="o", ms=4, label="Geometric mean")
    axis.axhline(1, color="0.45", ls=":", lw=1)
    axis.set(
        title="Process scaling on crossed beams   /   Warp CPU",
        ylabel="Speedup relative to one worker",
        xlabel="Persistent leaf workers",
        xticks=counts,
    )
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    fig.savefig(out / "speedup.png", dpi=150)
    plt.close(fig)
    k = counts[-1]
    index = int(np.argmin(abs(speed[:, -1] - np.median(speed[:, -1]))))
    case = cases[index]
    chosen = min(
        (r for r in rows if r["case_id"] == case and r["workers"] == k),
        key=lambda r: (abs(r["ms"] - times[index, -1]), r["repetition"]),
    )
    events = timelines[case, k, chosen["repetition"]]
    colors = {"subdivision": "#248569", "leaf": "#d65449", "merge": "#364860"}
    fig, axis = plt.subplots(figsize=(11, 6.1), layout="constrained")
    for worker, _, _, _, a, b, phase in events:
        axis.broken_barh([(a / 1e6, (b - a) / 1e6)], (worker - 0.36, 0.72), facecolors=colors[phase])
    axis.set_yticks(range(-1, k), ["Coordinator", *map(str, range(1, k + 1))])
    axis.set_ylim(k - 0.3, -1.8)
    axis.set_xlim(0, chosen["ms"])
    axis.set_title(
        f"{case}   /   {k} workers   /   {chosen['ms']:.2f} ms   /   {chosen['idle_fraction']:.0%} worker idle"
    )
    axis.set_xlabel("Elapsed time (ms)")
    axis.legend(handles=[Patch(color=c, label=p.capitalize()) for p, c in colors.items()], ncol=3, loc="lower right")
    fig.savefig(out / "timeline.png", dpi=150)
    plt.close(fig)
    return {
        "workers": counts,
        "cases": cases,
        "ms": times.tolist(),
        "speedup": speed.tolist(),
        "geomean": mean.tolist(),
        "timeline_sample": chosen,
    }


def run(out, counts, workers, reps, warmups):
    out.mkdir(parents=True, exist_ok=False)
    cfg = ew.Config()
    hardware = machine(wp.get_device("cpu"))
    hardware["timer"] = "monotonic_ns"
    first_cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    hardware["cpu_info"] = {
        k.strip(): v.strip()
        for k, v in (line.split(":", 1) for line in first_cpu.splitlines() if ":" in line)
        if k.strip() in {"model name", "cpu MHz", "siblings", "cpu cores"}
    }
    hardware["scheduler"] = (
        "Serial subdivision and publication, parallel leaves. Timings include dispatch and transfer."
    )
    allowed = physical_first()
    affinity = [allowed[i % len(allowed)] for i in range(workers)]
    hardware.update(
        affinity_workers=affinity, counts=counts, reps=reps, warmups=warmups, config=dataclasses.asdict(cfg)
    )
    hardware["sources"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted(Path("ember_warp").glob("*.py")), Path("bench/scaling.py")]
    }
    scenes = []
    gold = []
    for n in counts:
        data = bind_inputs(beams(n), None, "cpu")
        expected = ew.boolean(data, indicator=ew.INTERSECTION, config=cfg).numpy()
        check_beams(decode(expected), n)
        gold.append(digest(expected))
        scenes.append(data)
    # Warm the one-leaf descriptor kernel before forking.
    nodes = root(scenes[0]).nodes
    wp.launch(_rebase, 1, inputs=[nodes, 0, wp.empty_like(nodes)], device="cpu")
    rows = []
    timelines = {}
    with (
        pool(affinity, scenes, cfg) as (pipes, buffer),
        (out / "raw.jsonl").open("x") as raw,
        (out / "events.jsonl").open("x") as log,
    ):
        for k in range(1, workers + 1):
            for which, n in enumerate(counts):
                case = f"fig24-{n}"
                source = input_digest(beams(n))
                for rep in range(-warmups, reps):
                    result, events, ns = trial(which, scenes[which], cfg, pipes[:k], buffer)
                    fingerprint = digest(result.numpy())
                    require(fingerprint == gold[which], f"Packed output differs for {case}, {k} workers")
                    row = dict(
                        suite="scaling",
                        figure=18,
                        scope="process",
                        device="cpu",
                        case_id=case,
                        workers=k,
                        repetition=rep,
                        phase="warmup" if rep < 0 else "measured",
                        ms=ns / 1e6,
                        n=result.n,
                        stats=result.stats,
                        input_sha256=source,
                        digest=fingerprint,
                        status="OK",
                        fidelity="reconstructed",
                        geometry="passed",
                        render="speedup.png",
                        timeline="timeline.png",
                        **metrics(events, ns, k),
                    )
                    print(json.dumps(row), file=raw, flush=True)
                    if rep >= 0:
                        rows.append(row)
                        print(
                            json.dumps({"case_id": case, "workers": k, "repetition": rep, "events": events}), file=log
                        )
                        timelines[case, k, rep] = events
            print(f"Validated {k} workers", flush=True)
    hardware["end_cpu"] = cpu_stats()
    hardware["event_columns"] = ["worker", "task", "parent", "depth", "start_ns", "end_ns", "phase"]
    hardware.update(plot(out, rows, timelines))
    (out / "manifest.json").write_text(json.dumps(hardware, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--counts", nargs="+", type=int, default=[8, 10, 16])
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or args.reps < 1 or args.warmups < 0 or min(args.counts) < 1:
        parser.error("Use 1–16 workers, positive counts/repetitions and nonnegative warmups")
    run(**vars(args))
