"""Run one Boolean on a persistent pool of CPU processes with sibling handoff.

Each process owns a node, runs the ordinary Warp split or leaf kernels and
continues immediately with its left child. Right children enter a shared FIFO
via descriptors. The coordinator dispatches ready jobs, then publishes in
breadth-first order. The timer covers the entire operation, including IPC.

Run as a Linux module. Warm CPU kernels are inherited across fork. Never fork
after initializing a CUDA context. Each trial has a bounded shared arena.
"""

import argparse
import ctypes
import dataclasses
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import deque
from contextlib import contextmanager
from multiprocessing.connection import wait
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

import warp as wp

import ember_warp as ew
from bench.pairs import cpu_stats, digest, machine
from bench.scaling import _groups, _leaf, _rebase, _share, _view, metrics, physical_first
from cases.fixtures import beams
from cases.fixtures import digest as input_digest
from ember_warp.bsp import solve
from ember_warp.frontier import advance, root, tag
from ember_warp.model import check_size
from ember_warp.planes import Plane
from ember_warp.select import publish
from ember_warp.trace import classify
from tests.analytic import check_beams
from tests.oracle import decode, require
from tests.random_scenes import bind_inputs

# A full binary tree has at most 2**depth live nodes at one depth. This
# disables the global replication trigger in the original level scheduler.
# Like-for-like trials therefore need no synchronization between levels.
DEPTH = 12
CONFIG = ew.Config(max_depth=DEPTH, max_replication=1 << DEPTH)
OPERATION = int(ew.INTERSECTION)
EVENTS = ["worker", "task", "parent", "depth", "start_ns", "end_ns", "phase"]


@wp.kernel(enable_backward=False)
def _tree_edges_kernel(edges: wp.array[int], original: int, task: int, depth: int):
    # Every path has the input planes followed by one plane per ancestor.
    # Rank 1 after the input maps to the root (1), rank depth to task // 2.
    # Original signed references and incoming support IDs remain unchanged.
    i = wp.tid()
    ref = edges[i]
    rank = wp.abs(ref) - original
    if rank > 0:
        parent = task >> (depth - rank + 1)
        edges[i] = (original + parent) * (1 if ref > 0 else -1)


def _reserve(level, arena, cursor):
    """Share both children once, with exclusive allocation and disjoint writes."""
    arrays = level.pool.planes, level.pool.rings, level.pool.edges, level.nodes, level.refs
    size = sum((arr.capacity + 63) // 64 * 64 for arr in arrays)
    with cursor.get_lock():
        begin = cursor.value
        if begin + size > len(arena):
            raise ew.GeometryError(ew.Status.CAPACITY, f"subtree queue exceeds {len(arena)} shared bytes")
        cursor.value = begin + size
    storage = (ctypes.c_ubyte * size).from_buffer(arena, begin)
    layout = [(begin + offset, shape) for offset, shape in _share(level, storage)]
    # A zero-length view must still have a valid starting offset.
    return tuple(
        (layout, index, int(n["start"]) if n["n"] else 0, int(n["n"])) for index, n in enumerate(level.nodes.numpy())
    )


def _run_branch(pipe, which, key, descriptor, scenes, arena, cursor, plane_storage):
    scene = scenes[which]
    base = len(scene.planes)
    planes = _view(plane_storage, 0, (base + (1 << DEPTH) - 1,), Plane)
    while True:
        start = time.monotonic_ns()
        depth = key.bit_length() - 1
        level = root(scene) if descriptor is None else _leaf(arena, *descriptor)
        stats = {"levels": 0, "frontiers": [], "retries": 0, "cells": 0, "scratch_bytes": 0, "rescues": 0}
        plan, ready = tag(scene, level, OPERATION, CONFIG, stats, depth)
        if plan is None:
            break
        # Each split owns one unique output plane. Empty heap slots will be
        # dropped by Warp's usual compaction after the workers have finished.
        wp.copy(planes, level.pool.planes, dest_offset=base + key - 1, src_offset=base + depth, count=1)
        children = advance(scene, level, plan, CONFIG, lambda _: None)
        descriptor, sibling = _reserve(children, arena, cursor)
        pipe.send(("split", key, start, time.monotonic_ns(), sibling))
        key *= 2

    tagged = time.monotonic_ns()
    groups = []
    if ready:
        for cells, ids in solve(level, CONFIG, stats):
            front, back, enabled = classify(scene, level, cells, ids, CONFIG, stats)
            wp.launch(_tree_edges_kernel, len(cells.edges), inputs=[cells.edges, base, key, depth], device="cpu")
            groups.append(tuple(a.numpy() for a in (cells.rings, cells.edges, front, back, enabled)))
    pipe.send(("done", key, start, tagged, time.monotonic_ns(), stats, groups))


def _worker(pipe, cpu, *resources):
    try:
        os.sched_setaffinity(0, {cpu})
        pipe.send(("ready", sorted(os.sched_getaffinity(0))))
        while True:
            message = pipe.recv()
            if message is None:
                return
            _run_branch(pipe, *message, *resources)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        MemoryError,
        IndexError,
        OverflowError,
        AssertionError,
    ) as exc:
        status = getattr(exc, "status", ew.Status.INVARIANT)
        pipe.send(("error", status.value, f"{type(exc).__name__} {exc}"))
    finally:
        pipe.close()


@contextmanager
def workers(scenes, affinity, arena_bytes=32 << 20):
    """Warm CPU modules, allocate shared data and fork persistent workers."""
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or wp.is_cuda_available():
        raise RuntimeError("Run as a separate CPU-only process with CUDA_VISIBLE_DEVICES=''")
    if not affinity or not scenes:
        raise ValueError("At least one worker and scene are required")
    if any(m.device.is_cuda or not m.n for m in scenes):
        raise ValueError("The scaling study requires nonempty CPU scenes")
    capacity = max(len(m.planes) for m in scenes) + (1 << DEPTH) - 1
    check_size(capacity)
    nodes = root(scenes[0]).nodes
    wp.launch(_rebase, 1, inputs=[nodes, 0, wp.empty_like(nodes)], device="cpu")
    wp.launch(_tree_edges_kernel, 1, inputs=[wp.zeros(1, dtype=int, device="cpu"), 0, 1, 0], device="cpu")
    context = mp.get_context("fork")
    arena = context.RawArray("B", arena_bytes)
    cursor = context.Value("Q", 0)
    plane_storage = context.RawArray("B", capacity * wp.types.type_size_in_bytes(Plane))
    processes = []
    pipes = []
    try:
        for cpu in affinity:
            reader, writer = context.Pipe()
            args = writer, cpu, scenes, arena, cursor, plane_storage
            proc = context.Process(target=_worker, args=args)
            proc.start()
            writer.close()
            processes.append(proc)
            pipes.append(reader)
        for pipe, cpu in zip(pipes, affinity, strict=True):
            if not pipe.poll(30):
                raise TimeoutError("CPU worker startup timed out")
            require(pipe.recv() == ("ready", [cpu]), f"Failed to bind worker to logical CPU {cpu}")
        yield pipes, cursor, plane_storage
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (ConnectionResetError, BrokenPipeError):
                pass
            pipe.close()
        for proc in processes:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)


def trial(which, scene, pipes, cursor, plane_storage):
    """Drain the sibling queue and merge one complete selected boundary."""
    begin = time.monotonic_ns()
    cursor.value = 0
    base = len(scene.planes)
    planes = _view(plane_storage, 0, (base + (1 << DEPTH) - 1,), Plane)
    wp.copy(planes, scene.planes, count=base)
    pending = deque([(1, None)])
    idle = deque(pipes)
    active = {}
    outstanding = 1
    max_ready = 1
    last_split = 0
    finished = {}
    events = []
    stats = {"splits": 0, "cells": 0, "leaf_faces": 0, "pair_attempts": 0, "leaves": 0, "pruned": 0, "retries": 0}
    while outstanding:
        while pending and idle:
            key, descriptor = pending.popleft()
            pipe = idle.popleft()
            active[pipe] = key
            pipe.send((which, key, descriptor))
        require(outstanding == len(active) + len(pending), "Inconsistent outstanding task count")
        ready = wait(active, timeout=60)
        if not ready:
            raise TimeoutError("No subtree progress within 60 seconds")
        for pipe in ready:
            message = pipe.recv()
            if message[0] == "error":
                raise ew.GeometryError(ew.Status(message[1]), message[2])
            kind, key, start, tagged, *payload = message
            require(key == active[pipe], f"Unexpected worker response for task {key}")
            identity = (pipes.index(pipe), key, key // 2, key.bit_length() - 1)
            events.append((*identity, start - begin, tagged - begin, "subdivision"))
            if kind == "split":
                active[pipe] = 2 * key
                pending.append((2 * key + 1, payload[0]))
                max_ready = max(max_ready, len(pending))
                outstanding += 1
                stats["splits"] += 1
                last_split = max(last_split, key)
            else:
                require(kind == "done" and key not in finished, "Duplicate or unrecognized response")
                end, counts, groups = payload
                if groups:
                    events.append((*identity, tagged - begin, end - begin, "leaf"))
                for name in stats:
                    stats[name] += counts.get(name, 0)
                finished[key] = groups
                del active[pipe]
                idle.append(pipe)
                outstanding -= 1
    merge = time.monotonic_ns()
    require(len(finished) == stats["splits"] + 1, "Incomplete binary tree")
    stats.update(max_ready=max_ready, shared_bytes=cursor.value, bsp_splits=stats["cells"] - stats["leaf_faces"])
    # Retire shared buffers before the next trial can overwrite them.
    planes = wp.clone(planes[: base + last_split]) if last_split else scene.planes
    groups = [group for key in sorted(finished) for group in _groups(finished[key], planes)]
    result = publish(scene, planes, groups, OPERATION, stats)
    elapsed = time.monotonic_ns() - begin
    events.append((-1, 0, 0, 0, merge - begin, elapsed, "merge"))
    return result, events, elapsed


def audit(events, stats, n_workers, duration):
    """Validate the complete tree, process ownership and nonoverlapping task intervals."""
    tags = {}
    leaves = set()
    previous = [0] * n_workers
    require(events[-1][0] == -1 and events[-1][-1] == "merge" and events[-1][5] == duration, "Missing merge")
    for worker, task, parent, depth, start, end, phase in events[:-1]:
        require(0 <= worker < n_workers and previous[worker] <= start <= end <= events[-1][4], "Invalid timing")
        previous[worker] = end
        require(parent == task // 2 and depth == task.bit_length() - 1, "Invalid binary tree ID")
        if phase == "subdivision":
            require(task not in tags, f"Task {task} scheduled twice")
            if parent:
                require(tags[parent][1] <= start, "Child started before split")
                if task % 2 == 0:
                    require(tags[parent][0] == worker, "Worker did not retain left child")
            tags[task] = worker, end
        else:
            require(phase == "leaf" and task not in leaves and tags[task] == (worker, start), "Invalid leaf")
            leaves.add(task)
    internal = {task // 2 for task in tags if task > 1}
    require(len(internal) == stats["splits"] and len(tags) == 2 * len(internal) + 1, "A child is missing")
    require(len(leaves) == stats["leaves"] and not leaves.intersection(internal), "Leaf accounting mismatch")
    require(len(tags) == len(internal) + len(leaves) + stats["pruned"], "Pruning mismatch")


def _topology(affinity):
    result = {}
    for name in Path("/proc/cpuinfo").read_text().strip().split("\n\n"):
        fields = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in name.splitlines() if ":" in line)}
        if int(fields.get("processor", -1)) in affinity:
            result[fields["processor"]] = {
                name: fields.get(name) for name in ["model name", "cpu MHz", "physical id", "core id", "siblings"]
            }
    return result


def run(out, counts, processes, reps, warmups, arena_bytes=32 << 20):
    """Measure all worker counts, with exact validation outside the timer."""
    out.mkdir(parents=True, exist_ok=False)
    allowed = physical_first()
    affinity = [allowed[i % len(allowed)] for i in range(processes)]
    hardware = machine(wp.get_device("cpu"))
    hardware.update(
        config=dataclasses.asdict(CONFIG),
        timer="monotonic_ns",
        event_columns=EVENTS,
        queue_bytes=arena_bytes,
        worker_cpus=affinity,
        topology=_topology(affinity),
        counts=counts,
        reps=reps,
        warmups=warmups,
        nice=os.nice(0),
    )
    sources = [
        *sorted(Path("ember_warp").glob("*.py")),
        *(Path("bench", name) for name in ["subtrees.py", "subtree_report.py", "scaling.py", "pairs.py"]),
        Path("cases/fixtures.py"),
        *(Path("tests", name) for name in ["oracle.py", "analytic.py", "random_scenes.py"]),
    ]
    hardware["sources"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    scenes = []
    gold = []
    for n in counts:
        data = bind_inputs(beams(n), None, "cpu")
        expected = ew.boolean(data, ew.INTERSECTION, CONFIG)
        ew.verify(expected)
        packed = expected.numpy()
        check_beams(decode(packed), n)
        gold.append(digest(packed))
        scenes.append(data)
    hardware.update(serial_digests=gold, before_trials=cpu_stats())
    (out / "manifest.json").write_text(json.dumps(hardware, indent=2) + "\n")
    with (
        workers(scenes, affinity, arena_bytes) as (pipes, cursor, storage),
        (out / "raw.jsonl").open("x") as raw,
        gzip.open(out / "events.jsonl.gz", "xt", compresslevel=2) as event_log,
    ):
        for k in range(1, processes + 1):
            for which, n in enumerate(counts):
                source = input_digest(beams(n))
                for rep in range(-warmups, reps):
                    identity = {"case_id": f"fig24-{n}", "workers": k, "repetition": rep}
                    record = {
                        **identity,
                        "suite": "subtrees",
                        "device": "cpu",
                        "figure": 18,
                        "scope": "process",
                        "phase": "warmup" if rep < 0 else "measured",
                        "input_sha256": source,
                        "fidelity": "reconstructed",
                        "render": "speedup.png",
                        "timeline": "timeline.png",
                    }
                    try:
                        result, events, elapsed = trial(which, scenes[which], pipes[:k], cursor, storage)
                        audit(events, result.stats, k, elapsed)
                        ew.verify(result)
                        fingerprint = digest(result.numpy())
                        require(fingerprint == gold[which], f"Packed output differs at {identity}")
                    except Exception as error:
                        status = getattr(error, "status", ew.Status.INVARIANT)
                        record.update(status=status.value, detail=str(error), geometry="unverified")
                        print(json.dumps(record), file=raw, flush=True)
                        raise
                    record.update(
                        ms=elapsed / 1e6,
                        n=result.n,
                        stats=result.stats,
                        digest=fingerprint,
                        status="OK",
                        geometry="passed",
                        **metrics(events, elapsed, k),
                    )
                    print(json.dumps(record), file=raw, flush=True)
                    print(json.dumps({**identity, "events": events}, separators=(",", ":")), file=event_log)
            print(f"Validated {k} workers", flush=True)
    hardware.update(after_trials=cpu_stats(), end_topology=_topology(affinity))
    hardware["files"] = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ("raw.jsonl", "events.jsonl.gz")
    }
    (out / "manifest.json").write_text(json.dumps(hardware, indent=2) + "\n")


if __name__ == "__main__":
    from bench.subtree_report import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render", action="store_true", help="Rebuild the report and plots from archived trials only")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--counts", nargs="+", type=int, default=[8, 10, 16])
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    if not args.render:
        if not 1 <= args.workers <= 16 or args.reps < 1 or args.warmups < 0:
            parser.error("Use 1–16 workers, positive repetitions and nonnegative warmups")
        if min(args.counts) < 1 or len(set(args.counts)) != len(args.counts):
            parser.error("Use distinct positive beam counts")
        run(args.out, args.counts, args.workers, args.reps, args.warmups)
    render(args.out)
