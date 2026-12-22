"""Run, audit and render the integer reconstructions for Figures 23 through 25."""

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import ember_warp as ew
from bench.pairs import cpu_stats, digest, failure, machine
from cases.fixtures import BEAM_COUNTS, PANELS, beams, caps, coplanar
from cases.fixtures import digest as input_digest
from tests.analytic import check_beams, check_caps
from tests.oracle import closed, compare, decode, reference, require, select, volume
from tests.random_scenes import bind_inputs


def fixtures(figures, counts):
    """Build every designated case and specify the intended operator."""
    if 23 in figures:
        for alternate in (False, True):
            for panel, (_, _, op, target) in enumerate(PANELS, 1):
                yield (
                    23,
                    f"fig23-{panel}-diag{int(alternate)}",
                    coplanar(panel, alternate),
                    op,
                    target,
                    f"fig23-{int(alternate)}.png",
                )
    if 24 in figures:
        for count in counts:
            yield (
                24,
                f"fig24-{count}",
                beams(count),
                "intersection",
                count * count,
                "fig24-10.png" if count == 10 else None,
            )
    if 25 in figures:
        yield 25, "fig25-caps", caps(), "intersection", None, "fig25.png"


def validate(figure, meshes, op, target, arrays):
    """Check the complete oriented output against an exact independent construction."""
    patches = decode(arrays)
    if figure == 23:
        indicator = {"union": any, "difference": lambda w: w[0] != 0 and w[1] == 0, "intersection": all}[op]
        compare(patches, select(reference(meshes), indicator), oriented=True)
        closed(patches)
    elif figure == 24:
        check_beams(patches, len(meshes[0][1]) // 12)
    elif figure == 25:
        check_caps(patches, meshes)
    if target is not None:
        require(volume(patches) == target, "Unexpected signed volume")
    return patches


def _draw(axis, rings, color, opacity, edge_opacity, camera):
    """Draw the native polygon edges in orthographic projection."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    eye = np.array(camera, dtype=float)
    eye /= np.linalg.norm(eye)
    horizontal = np.cross([0, 0, 1], eye)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(eye, horizontal)
    view = np.stack([horizontal, vertical, eye], axis=1)
    base = np.asarray(to_rgb(color))
    pieces = []
    for ring in rings:
        points = np.asarray(ring) @ view
        n = np.cross(points[1] - points[0], points[2] - points[0])
        n /= np.linalg.norm(n)
        if n[2] < 0 and opacity > 0.98:
            continue
        luminance = 0.69 + 0.31 * np.dot(n, [-0.4, 0.6, 0.65])
        pieces.append((points[:, 2].mean(), points[:, :2], (*np.clip(base * luminance, 0, 1), opacity)))
    pieces.sort(key=lambda t: t[0])
    axis.add_collection(
        PolyCollection(
            [p[1] for p in pieces],
            facecolors=[p[2] for p in pieces],
            edgecolors=(0.06, 0.16, 0.22, edge_opacity),
            linewidths=0.45,
        )
    )
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.set_axis_off()


def _cartesian(patches):
    return [[(x / w, y / w, z / w) for x, y, z, w in p.vertices] for p in patches]


def render(directory, name, results):
    """Present only validated native output, with lattice volume in grid units."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    titles = {
        "fig23-0.png": "Coplanar boxes  /  matching diagonals",
        "fig23-1.png": "Coplanar boxes  /  alternate diagonals",
        "fig24-10.png": "Ten crossed beams per operand",
        "fig25.png": "Twenty cubes with coincident caps",
    }
    rows = 2 if name.startswith("fig23") else 1
    fig, axes = plt.subplots(rows, 3, figsize=(11.8, 3.45 * rows + 1.5), squeeze=False)
    fig.subplots_adjust(
        left=0.025, right=0.975, top=1 - 1.26 / fig.get_figheight(), bottom=0.08, wspace=0.06, hspace=0.22
    )
    fig.text(0.035, 1 - 0.38 / fig.get_figheight(), titles[name], fontsize=17, color="#132939", weight="bold")
    fig.text(
        0.035,
        1 - 0.66 / fig.get_figheight(),
        "Integer reconstruction   ·   Exact verification   ·   Native polygon edges",
        fontsize=10,
        color="#496172",
    )
    angles = (1.25, -1.75, 1.10)
    if rows == 2:
        require(len(results) == 6, "Expected six verified panels")
        for i, (axis, patches) in enumerate(zip(axes.flat, results)):
            operation = ["A − B", "A − B", "A − B", "A ∩ B", "A ∪ B", "A ∪ B"][i]
            _draw(axis, _cartesian(patches), "#37b4b5", 0.26, 0.59, (-1.35, -1.7, 1.25))
            axis.text(
                0.5,
                -0.04,
                f"{i + 1}    {operation}     ·     volume {volume(patches)}",
                transform=axis.transAxes,
                ha="center",
                color="#19384b",
                fontsize=10,
            )
    elif name == "fig24-10.png":
        angles = (1.3, -1.8, 2.2)
        for axis, (v, f), color in zip(axes[0], beams(10), ["#5f9ad7", "#e89951"]):
            _draw(axis, v[f], color, 1, 0.44, angles)
        _draw(axes[0, 2], _cartesian(results[0]), "#37b4b5", 1, 0.48, angles)
        for axis, text in zip(
            axes[0], ["A    ·    120 triangles", "B    ·    120 triangles", "A ∩ B    ·    100 unit cubes"]
        ):
            axis.set_title(text, color="#19384b", fontsize=11)
    else:
        footprints = [v[[0, 1, 3, 2, 0], :2] for v, _ in caps()]
        for i, points in enumerate(footprints):
            axes[0, 0].plot(*points.T, color=plt.cm.viridis(i / 20), lw=0.9)
        axes[0, 0].set_aspect("equal")
        axes[0, 0].set_axis_off()
        _draw(axes[0, 1], _cartesian(results[0]), "#37b4b5", 1, 0.43, angles)
        upper = [p for p in results[0] if p.support == (0, 0, 1, -4096)]
        _draw(axes[0, 2], _cartesian(upper), "#70bfc0", 1, 0.6, (0, -0.0001, 1))
        for axis, text in zip(
            axes[0], ["20 snapped footprints", "Intersection   ·   80 planar walls", "Upper cap   ·   20 contributions"]
        ):
            axis.set_title(text, color="#19384b", fontsize=11)
    fig.savefig(directory / name, dpi=155, facecolor="white")
    plt.close(fig)


def measure(bound, op, config):
    """Time a single resident exact-input through exact-output invocation."""
    device = bound.device
    if device.is_cuda:
        start, end = (wp.Event(device, enable_timing=True) for _ in range(2))
    wp.synchronize_device(device)
    if device.is_cuda:
        wp.record_event(start)
    t = time.perf_counter_ns()
    result = ew.boolean(bound, indicator=op, config=config)
    elapsed = (time.perf_counter_ns() - t) / 1e6
    if device.is_cuda:
        wp.record_event(end)
        wp.synchronize_device(device)
        elapsed = wp.get_event_elapsed_time(start, end)
    return result, elapsed


def run(out, device, figures, counts, reps=7, warmups=2):
    """Write raw timing samples and audited images for the selected scenes."""
    out.mkdir(parents=True, exist_ok=False)
    config = ew.Config()
    hardware = machine(wp.get_device(device))
    hardware.update(config=dataclasses.asdict(config), figures=figures, counts=counts, warmups=warmups, reps=reps)
    hardware["sources"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            *sorted(Path("ember_warp").glob("*.py")),
            Path("cases/fixtures.py"),
            Path("tests/analytic.py"),
            Path("tests/oracle.py"),
            Path("tests/degeneracies.py"),
        ]
    }
    outputs = {}
    failures = 0
    with (out / "raw.jsonl").open("x") as log:
        for figure, name, meshes, op, target, picture in fixtures(figures, counts):
            row = {
                "suite": "fixtures",
                "device": device,
                "case_id": name,
                "figure": figure,
                "fidelity": "reconstructed",
                "input_sha256": input_digest(meshes),
                "faces": sum(len(f) for _, f in meshes),
                "op": op,
                "scope": "resident",
                "reps": reps,
                "geometry": "unverified",
            }
            try:
                bound = bind_inputs(meshes, None, device)
                previous = None
                samples = []
                for rep in range(-warmups, reps):
                    row.update(repetition=rep, phase="warmup" if rep < 0 else "measured")
                    result, elapsed = measure(bound, getattr(ew, op.upper()), config)
                    arrays = result.numpy()
                    fingerprint = digest(arrays)
                    if previous is None:
                        patches = validate(figure, meshes, op, target, arrays)
                        previous = fingerprint
                        if picture:
                            outputs.setdefault(picture, []).append(patches)
                            row["render"] = picture
                        row.update(geometry="passed", volume=str(volume(patches)))
                    else:
                        require(fingerprint == previous, "Output changed across identical repetitions")
                    sample = dict(
                        row,
                        status=result.status.value,
                        ms=elapsed,
                        n=result.n,
                        edges=len(result.edges),
                        planes=len(result.planes),
                        stats=result.stats,
                        digest=fingerprint,
                    )
                    print(json.dumps(sample), file=log, flush=True)
                    if rep >= 0:
                        samples.append(elapsed)
                print(f"{name}   {result.n} polygons   {np.median(samples):.3f} ms", flush=True)
            except (AssertionError, ValueError, RuntimeError) as exc:
                failures += 1
                row.update(failure(exc))
                row.update(geometry="failed")
                print(json.dumps(row), file=log, flush=True)
                print(f"{name}   {exc}", flush=True)
    hardware["end_cpu"] = cpu_stats()
    hardware["failures"] = failures
    for name, results in outputs.items():
        if not name.startswith("fig23") or len(results) == 6:
            render(out, name, results)
    hardware["artifacts"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    (out / "manifest.json").write_text(json.dumps(hardware, indent=2) + "\n")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--figures", nargs="+", type=int, choices=[23, 24, 25], default=[23, 24, 25])
    parser.add_argument("--counts", nargs="+", type=int, choices=BEAM_COUNTS, default=BEAM_COUNTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args()
    if args.reps <= 0 or args.warmups < 0:
        parser.error("Specify nonnegative warmups and positive repetitions")
    raise SystemExit(int(run(**vars(args)) > 0))
