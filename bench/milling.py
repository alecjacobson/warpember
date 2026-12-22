"""Reconstruct Figure 14 with a triangular insert and 270 exact swept hulls."""

import argparse
import dataclasses
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp as wp

import ember_warp as ew
from cases.fixtures import box
from ember_warp.planes import side_int, triangle
from tests.oracle import Patch, closed, cross, decode, direction, reduce4, require, split, triangles, volume

from .pairs import cpu_stats, digest, machine

wp.set_module_options({"enable_backward": False})
MILESTONES = (1, 71, 90, 180, 270)
STEPS = 270
FEED = 12
RADIUS = 210


@wp.kernel
def _tilt(vertices: wp.array[wp.vec3i], radians: wp.float64):
    i = wp.tid()
    v = vertices[i]
    c = wp.cos(radians)
    s = wp.sin(radians)
    y = wp.float64(v[1])
    z = wp.float64(v[2])
    vertices[i] = wp.vec3i(
        v[0], int(wp.floor(y * c - z * s + wp.float64(0.5))), int(wp.floor(y * s + z * c + wp.float64(0.5)))
    )


@wp.kernel
def _poses(positions: wp.array2d[wp.vec3i], radians: wp.float64):
    i, j = wp.tid()
    angle = radians * wp.float64((i + 30 * j) % 90)
    x = int(wp.floor(wp.float64(RADIUS) * wp.cos(angle) + wp.float64(0.5)))
    y = int(wp.floor(wp.float64(RADIUS) * wp.sin(angle) + wp.float64(0.5)))
    positions[i, j] = wp.vec3i(x, y, (i - 135) * FEED)


@wp.kernel
def _hulls(poses: wp.array2d[wp.vec3i], faces: wp.array2d[wp.vec3i], bad: wp.array[int]):
    # Each supporting triple of the six vertices defines a facet iff the
    # remaining vertices are on one strict side. Reject a coplanar fourth
    # vertex or a nonsimplicial hull instead of guessing a triangulation.
    t = wp.tid()
    n = wp.int32(0)
    for a in range(4):
        for b in range(a + 1, 5):
            for c in range(b + 1, 6):
                s = triangle(poses[t + a // 3, a % 3], poses[t + b // 3, b % 3], poses[t + c // 3, c % 3])
                total = wp.int32(0)
                for j in range(6):
                    if j != a and j != b and j != c:
                        total += side_int(s, poses[t + j // 3, j % 3])
                if wp.abs(total) == 3:
                    if n < 8:
                        faces[t, n] = wp.vec3i(a, b, c) if total < 0 else wp.vec3i(a, c, b)
                    n += 1
    if n != 8:
        wp.atomic_max(bad, 0, t + 1)


def inputs(device):
    """Build a snapped 30-degree stock and all exact swept tools on a common integer grid."""
    v, f = box((-1200,) * 3, (1200,) * 3)
    stock = wp.array(v, dtype=wp.vec3i, device=device)
    poses = wp.empty((STEPS + 1, 3), dtype=wp.vec3i, device=device)
    faces = wp.empty((STEPS, 8), dtype=wp.vec3i, device=device)
    bad = wp.zeros(1, dtype=int, device=device)
    wp.launch(_tilt, 8, inputs=[stock, math.radians(30)], device=device)
    wp.launch(_poses, (STEPS + 1, 3), inputs=[poses, math.radians(4)], device=device)
    wp.launch(_hulls, STEPS, inputs=[poses, faces, bad], device=device)
    require(not bad.numpy()[0], "Expected eight supporting triangles per sweep")
    points, indices = poses.numpy(), faces.numpy()
    raw = [(stock.numpy(), f)] + [(points[i : i + 2].reshape(6, 3), indices[i]) for i in range(STEPS)]
    meshes = [ew.import_triangles(v, f, device=device, source=i) for i, (v, f) in enumerate(raw)]
    return raw, meshes


def _patches(mesh):
    return [Patch(p, polygon, (), ()) for p, _, polygon, _ in triangles([mesh])]


def _clip(patch, planes):
    polygon = patch.vertices
    for plane in planes:
        polygon, _ = split(polygon, plane)
        if not polygon:
            return None
    return Patch(patch.support, polygon, (), ())


def _events(table, patch, weight=1):
    # In each oriented plane sum the distributional derivatives of edge
    # intervals on every supporting line. A finite interval sum with zero
    # derivative vanishes, as does a compact planar multiplicity field with
    # zero boundary. Equality here checks coverage including multiplicity,
    # regardless of how the solver subdivides an edge or a polygon.
    points = patch.vertices
    for a, b in zip(points, points[1:] + points[:1]):
        d = direction(a, b)
        scale = math.gcd(*d) * (1 if d > (0, 0, 0) else -1)
        unit = tuple(x // scale for x in d)
        key = patch.support, unit, reduce4((*cross(a, unit), a[3]))
        table[key, a] += weight
        table[key, b] -= weight


class Reference:
    """Accumulate independent convex intersection volumes and oriented boundaries."""

    def __init__(self, stock):
        self.stock = _patches(stock)
        self.planes = sorted({p.support for p in self.stock})
        self.expected = volume(self.stock)
        self.events = Counter()
        self.cap = None
        for p in self.stock:
            _events(self.events, p)

    def sweep(self, tool):
        # Distinct hulls occupy disjoint open z slabs. Thus the removed
        # volumes add exactly. Only the latest upper cap can survive.
        patches = _patches(tool)
        planes = [p.support for p in patches]
        clipped = []
        for patch in self.stock:
            piece = _clip(patch, planes)
            if piece:
                clipped.append(piece)
                _events(self.events, piece, -1)
        next_cap = None
        for patch in patches:
            piece = _clip(patch, self.planes)
            if piece:
                clipped.append(piece)
                if piece.support[:2] != (0, 0):
                    _events(self.events, piece.reverse())
                elif piece.support[2] > 0:
                    next_cap = piece.reverse()
                else:
                    require(self.cap is not None and self.cap.support == piece.support, "Discontinuous bottom cap")
        self.cap = next_cap
        closed(clipped)
        removed = volume(clipped)
        require(removed >= 0, "Negative removed volume")
        self.expected -= removed
        return removed

    def check(self, patches):
        events = Counter()
        for p in patches:
            _events(events, p)
        if self.cap:
            _events(events, self.cap, -1)
        require(events == self.events, "Exact oriented coverage differs from swept union")


def _step(stock, tool, config):
    return ew.boolean(ew.bind([stock, tool]), ew.DIFFERENCE, config=config)


def _restart(stock, arrays, checkpoint, tool, config):
    """Check one continued cut after validating exact checkpoint equality."""
    ew.save(stock, checkpoint)
    restored = ew.load(checkpoint, device=stock.device)
    actual = restored.numpy()
    for key, value in arrays.items():
        np.testing.assert_array_equal(value, actual[key])
    # External files never carry certification. The original selected
    # workpiece is live here and has just been compared field by field.
    restored._selected = stock._selected
    if tool is not None:
        return digest(_step(restored, tool, config).numpy())
    return None


def _measure(stock, tool, config, events):
    if events:
        wp.record_event(events[0])
    start = time.perf_counter_ns()
    work = _step(stock, tool, config)
    ms = (time.perf_counter_ns() - start) * 1e-6
    if events:
        wp.record_event(events[1])
        ms = wp.get_event_elapsed_time(*events)
    return work, ms


def run_milling(device="cpu", out="runs/milling", save_checkpoints=False, steps=STEPS, reference=None):
    """Measure a fresh chain and verify each cut against an exact reference.

    The optional reference is a previously audited raw JSONL run. Matching
    all exact input and output hashes reuses its geometric checks.
    """
    if not 1 <= steps <= STEPS:
        raise ValueError("steps must be in 1..270")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    device = wp.get_device(device)
    config = ew.Config(max_depth=1, threshold=1, split="feed")
    verified = None
    if reference is not None:
        verified = [json.loads(row) for row in Path(reference).read_text().splitlines()]
        require(len(verified) >= steps, "Incomplete reference chain")
    info = machine(device)
    info.update(
        config=dataclasses.asdict(config),
        steps=steps,
        stock_side=2400,
        stock_tilt_degrees=30,
        insert_radius=RADIUS,
        feed=FEED,
        angle_degrees=4,
        initial_z=-135 * FEED,
        rounding="floor(x + 0.5)",
        source="one equilateral triangular insert, convex hull between poses",
        timing="single resident bind and difference per step, after two first-step warmups",
        reference=Path(reference).name if verified else None,
        sources={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*sorted(Path("ember_warp").glob("*.py")), Path("bench/milling.py"), Path("tests/oracle.py")]
        },
    )
    with wp.ScopedDevice(device), TemporaryDirectory(dir=root) as scratch, (root / "raw.jsonl").open("x") as stream:
        raw, meshes = inputs(device)
        ref = Reference(raw[0])
        stock = meshes[0]
        stock_hash = digest({"v": raw[0][0], "f": raw[0][1]})
        info["stock_hash"] = stock_hash
        info["stock_volume"] = str(ref.expected)
        t = time.perf_counter_ns()
        _step(stock, meshes[1], config)
        wp.synchronize_device(device)
        info["first_call_ms"] = (time.perf_counter_ns() - t) * 1e-6
        _step(stock, meshes[1], config)
        wp.synchronize_device(device)
        events = tuple(wp.Event(enable_timing=True) for _ in range(2)) if device.is_cuda else ()
        checkpoint_dir = root / "checkpoints" if save_checkpoints else Path(scratch)
        checkpoint_dir.mkdir(exist_ok=True)
        restart = None
        with (root / "config.json").open("x") as file:
            json.dump(info, file, indent=2)
        for step in range(1, steps + 1):
            row = {
                "suite": "milling",
                "fidelity": "reconstructed",
                "device": str(device),
                "step": step,
                "stock_hash": stock_hash,
                "tool_hash": digest({"v": raw[step][0], "f": raw[step][1]}),
            }
            try:
                stock, ms = _measure(stock, meshes[step], config, events)
                arrays = stock.numpy()
                row.update(
                    ms=ms,
                    n=stock.n,
                    edges=len(stock.edges),
                    planes=len(stock.planes),
                    stats=stock.stats,
                    digest=digest(arrays),
                )
                if restart:
                    require(restart == row["digest"], "Checkpoint continuation changed the result")
                    row["continued_from"] = step - 1
                    restart = None
                if verified is None:
                    removed = ref.sweep(raw[step])
                    patches = decode(arrays)
                    closed(patches)
                    require(volume(patches) == ref.expected, "Workpiece volume differs from swept subtraction")
                    ref.check(patches)
                    row.update(volume=str(ref.expected), removed=str(removed), geometry="exact oriented overlay")
                else:
                    match = verified[step - 1]
                    for key in ("stock_hash", "tool_hash", "step", "digest"):
                        require(row[key] == match[key], f"Reference mismatch in {key} at step {step}")
                    require(
                        match["status"] == "OK" and match["geometry"] == "exact oriented overlay",
                        "Unverified reference",
                    )
                    row.update(volume=match["volume"], removed=match["removed"], geometry="matched audited buffers")
                if step in MILESTONES or step == steps:
                    path = checkpoint_dir / f"stock-{step:03}.npz"
                    restart = _restart(stock, arrays, path, meshes[step + 1] if step < steps else None, config)
                    row["checkpoint"] = "restored"
                row["status"] = "OK"
            except Exception as exc:
                row.update(status=getattr(exc, "status", "INVARIANT"), error=str(exc))
                print(json.dumps(row), file=stream, flush=True)
                raise
            print(json.dumps(row), file=stream, flush=True)
        require(verified is not None or steps < STEPS or ref.cap is None, "Tool did not exit")
    (root / "cpu-after.json").write_text(json.dumps(cpu_stats(), indent=2))
    return root / "raw.jsonl"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/milling")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--save-checkpoints", action="store_true")
    run_milling(**vars(parser.parse_args()))
