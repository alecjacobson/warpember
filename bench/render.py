"""Display native rings and measure exact line incidence outside the runtime."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection


def topology(data, positions, sources=None):
    """Count T-junctions and split each supporting line at every exact endpoint."""
    from tests.oracle import cross, decode, direction, reduce4

    lines = defaultdict(Counter)
    endings = Counter()
    if "front" not in data:
        empty = np.empty((len(data["support"]), 0), dtype=int)
        data = dict(data, front=empty, back=empty)
    patches = decode(data)
    locality = {}
    if sources is not None:
        original = sources[0].corners.numpy()
        cutter = sources[1].corners.numpy()
        lo, hi = cutter.min(axis=(0, 1)), cutter.max(axis=(0, 1))
        # A strict disjoint AABB proves that this triangle cannot have been
        # touched by a cutter. Any subdivision here is tessellation overhead.
        outside = np.any((original.max(axis=1) < lo) | (original.min(axis=1) > hi), axis=1)
        unchanged = 0
        surviving = 0
        for i, patch in enumerate(patches):
            if data["source"][i] != 0:
                continue
            face = data["face"][i]
            if outside[face]:
                surviving += 1
                if len(patch.vertices) == 3 and set(patch.vertices) == {(*map(int, v), 1) for v in original[face]}:
                    unchanged += 1
        locality = {
            "source_faces_outside_cutter_box": int(outside.sum()),
            "unchanged_outside_cutter_box": unchanged,
            "output_fragments_outside_cutter_box": surviving,
        }
        if len(original) == 2450 and len(cutter) == 51674:
            # The transformed Falcon spans nearly the entire button's
            # bounding box. Test every source box against individual cutter
            # triangles as a stronger conservative locality measurement.
            lower = np.ascontiguousarray(cutter.min(axis=1).T)
            upper = np.ascontiguousarray(cutter.max(axis=1).T)
            isolated = set()
            for i, tri in enumerate(original):
                tl, th = tri.min(axis=0), tri.max(axis=0)
                intersects = (upper[0] >= tl[0]) & (lower[0] <= th[0])
                for k in (1, 2):
                    intersects &= (upper[k] >= tl[k]) & (lower[k] <= th[k])
                if not intersects.any():
                    isolated.add(i)
            split = Counter(
                int(f) for f, s in zip(data["face"], data["source"], strict=True) if s == 0 and f in isolated
            )
            locality.update(
                disjoint_source_boxes=len(isolated),
                surviving_disjoint_sources=len(split),
                split_disjoint_sources=sum(count > 1 for count in split.values()),
                disjoint_source_fragments=sum(split.values()),
            )
    for patch in patches:
        for a, b in zip(patch.vertices, patch.vertices[1:] + patch.vertices[:1]):
            d = direction(a, b)
            factor = gcd(*d) * (1 if d > (0, 0, 0) else -1)
            axis = tuple(x // factor for x in d)
            key = axis, reduce4((*cross(a, axis), a[3]))
            if factor < 0:
                a, b = b, a
            lines[key][a] += 1
            lines[key][b] -= 1
            endings[key, b] += 1
    valence = Counter()
    junctions = set()
    for key, events in lines.items():
        axis = key[0]
        k = next(i for i, x in enumerate(axis) if x)
        total = 0
        for vertex in sorted(events, key=lambda v: Fraction(v[k], v[3])):
            before = total
            total += events[vertex]
            if before > endings[key, vertex]:
                junctions.add(vertex)
            valence[vertex] += int(before > 0) + int(total > 0)
    indices = np.arange(len(positions)) + 1
    indices[data["offsets"][1:] - 1] = data["offsets"][:-1]
    lengths = np.linalg.norm(positions - positions[indices], axis=1)
    return {
        **locality,
        "faces": len(patches),
        "sides": dict(Counter(map(int, np.diff(data["offsets"])))),
        "junction_vertices": len(junctions),
        "split_valences": dict(Counter(valence.values())),
        "edge_min_median_max": np.quantile(lengths, [0, 0.5, 1]).tolist(),
    }


def camera():
    z = np.array([0.48, 0.36, 0.8])
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def render(sources, results, figure, stem):
    """Project native ring edges under a common orthographic camera."""
    from ember_warp import export

    view = camera()
    falcon = stem.name == "fig26-2"
    if falcon:
        from .pairs import catalog

        basis = np.array(catalog()[0][14]["transform_a"])[:, :3]
        z = basis @ np.array([-0.92, 0.39, 0.88])
        z /= np.linalg.norm(z)
        x = np.cross(basis[:, 2], z)
        x /= np.linalg.norm(x)
        view = np.column_stack([x, np.cross(z, x), z])
    if figure in (1, 19, 22) or (figure == 20 and "closed-parts" in stem.name):
        from .raster import render_surfaces

        return render_surfaces(sources, results, figure, stem, view)
    plots = []
    cutter = []
    extents = []
    report = {"render": stem.name + ".png", "view": view.tolist()}
    for i, mesh in enumerate([*sources, *results]):
        v, _, uv, _ = export(mesh)
        points = v.numpy()
        data = mesh.numpy()
        if figure == 26:
            report[f"mesh_{i}"] = topology(data, points, sources if i == len(sources) else None)
        projected = points @ view
        if len(projected):
            extents.extend([projected.min(axis=0), projected.max(axis=0)])
        starts = data["offsets"][:-1]
        counts = np.diff(data["offsets"])
        normal = np.cross(projected[starts + 1] - projected[starts], projected[starts + 2] - projected[starts])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-32)
        depth = np.add.reduceat(projected[:, 2], starts) / counts
        light = np.clip(normal @ np.array([-0.45, 0.4, 0.8]), 0, 1)
        colors = np.array([[0.18, 0.52, 0.85], [0.22, 0.71, 0.53]])[data["source"]].copy()
        if figure == 20:
            mean_uv = np.add.reduceat(uv.numpy(), starts, axis=0) / counts[:, None]
            colors[:] = [0.82, 0.52, 0.28]
            material = data["material"] == 1
            colors[material] = [0.15, 0.6, 0.69]
            colors[(np.floor(10 * mean_uv).sum(axis=1) % 2) == 1] *= 0.72
        colors *= 0.46 + 0.53 * light[:, None]
        polygons = [projected[a : a + c, :2] for a, c in zip(starts, counts)]
        if falcon and i == 2:
            cutter = [polygons[k] for k in np.flatnonzero(data["source"] == 1)]
        plots.append((polygons, colors, depth))
    extent = np.array(extents)[:, :2]
    mid = (extent.max(axis=0) + extent.min(axis=0)) / 2
    radius = 0.55 * np.ptp(extent, axis=0).max()
    panels = len(results) + 1
    if falcon:
        points = np.concatenate(cutter)
        mid = np.median(points, axis=0)
        radius = np.ptp(points, axis=0).max() * 0.34
        report.update(crop_center=mid.tolist(), crop_radius=float(radius))
    fig, axes = plt.subplots(1, panels, figsize=(4.5 * panels, 4.8), layout="constrained")
    for i, ax in enumerate(axes):
        ax.set(xlim=(mid[0] - radius, mid[0] + radius), ylim=(mid[1] - radius, mid[1] + radius), aspect="equal")
        ax.axis("off")
        group = plots[: (1 if falcon else len(sources))] if not i else [plots[len(sources) + i - 1]]
        for polygons, colors, depth in group:
            order = np.argsort(depth)
            outline = figure == 26
            ax.add_collection(
                PolyCollection(
                    [polygons[k] for k in order],
                    facecolors=colors[order],
                    edgecolors="#17343f" if outline else "face",
                    linewidths=0.11 if falcon else 0.34 if outline else 0.15,
                    alpha=0.5 if i == 0 and not outline else 1,
                )
            )
        title = (
            ("Input A" if falcon else "Inputs") if i == 0 else ("Layer " + str(i) if len(results) > 1 else "Boundary")
        )
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    fig.suptitle(f"Figure {figure}   ·   Reconstructed scene", fontsize=15)
    fig.savefig(stem.with_suffix(".png"), dpi=190 if falcon else 125)
    plt.close(fig)
    return report
