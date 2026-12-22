"""Reconstructed gallery assets, deterministic proxies and exact result checks.

The scene recipes are test inputs. All instance transforms, quantization,
classification and attribute transfer are performed by the Warp runtime.
"""

import argparse
import dataclasses
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import warp as wp

from cases.fixtures import box, soup

from .pairs import SEED, digest, failure, load_asset, machine
from .recover import REPO, get, sha

# Scale denominators and centers of model bounds, rounded for reconstructed placement.
PLACEMENT = {
    5002: ("bunny", 0.15516, (0.00099, 0.07948, -0.01314)),
    345944: ("armadillo", 151.32, (0, 21.42, 0)),
    29472: (37266, 56.53, (0.0613, -27.16, 34.11)),
    2568: (121404, 38, (0, 1, 15)),
    350328: (1717684, 2.65, (1.37, 1.565, 3.49)),
    1194952: (940414, 300, (76.104, 150, 78.626)),
    221416: (313444, 149.26, (9.11, 2.14, 74.63)),
    111642: (472173, 85.52, (7.83, 22.01, 42.76)),
    674038: (135730, 370.25, (-1.45, -3.56, 185.125)),
    138380: (54725, 102.41, (0, 0, 51.21)),
    290080: (132432, 204.60, (0, 0, 26.68)),
    157726: (65904, 552.51, (-108.36, 1.95, -36.61)),
    348128: (551021, 38.36, (0, 0, 18.72)),
    153456: (551075, 47.69, (-0.26, -28.55, 15.33)),
    122880: (56630, 81.33, (0, -0.38, -0.34)),
}
BUNNY = "https://raw.githubusercontent.com/lisyarus/voxelizer/701b4d282c51bebca370fe2497085dfaa9bb6ba9/examples/bunny/bunny.obj"
ARMADILLO = "https://graphics.stanford.edu/pub/3Dscanrep/armadillo/Armadillo.ply.gz"
POLY = "https://dl.polyhaven.org/file/ph-assets/Models/"
CHAIR = POLY + "gltf/1k/bar_chair_round_01/bar_chair_round_01_1k.gltf"
BUFFER = POLY + "gltf/4k/bar_chair_round_01/bar_chair_round_01.bin"
DIFFUSE = POLY + "jpg/1k/bar_chair_round_01/bar_chair_round_01_diff_1k.jpg"
DIGESTS = {
    BUNNY: "2e522b0c0829074e2718248b401c01f988472582c7b0539a7c36537ae4661fde",
    ARMADILLO: "8b9b56cc36e66d54429b1e1e75bd89e833645bfe0dc7c1afd1205877a7356a3f",
    CHAIR: "6a8f92123245268cbb69fc96f305ee710b32a7a06761b143d3049eaabfcbdd32",
    BUFFER: "2bda85d89beb91097998b25293f10e72686b972aecffd2c14d1b5412cc1da276",
    DIFFUSE: "1b3912fe1102b4082d7421aeb2e2717d3ebe914d261700f8710c0fdb7d7463bb",
}


def asset_bytes(url):
    cache = os.getenv("EMBER_GALLERY")
    data = (Path(cache) / url.split("/")[-1]).read_bytes() if cache else get(url)
    if sha(data) != DIGESTS[url]:
        raise ValueError(f"Unexpected source digest for {url}")
    return data


def model(count, npz=None):
    """Read candidate models by count and archive ID, with no vertex repair."""
    key, span, center = PLACEMENT[count]
    if key == "bunny":
        rows = asset_bytes(BUNNY).splitlines()
        v = np.array([r.split()[1:] for r in rows if r.startswith(b"v ")], float)
        f = np.array([r.split()[1:] for r in rows if r.startswith(b"f ")], np.int32) - 1
    elif key == "armadillo":
        raw = gzip.decompress(asset_bytes(ARMADILLO)).split(b"end_header\n", 1)[1]
        v = np.frombuffer(raw, ">f4", count=172974 * 3).reshape(-1, 3).astype(float)
        faces = np.frombuffer(raw, [("intensity", "u1"), ("n", "u1"), ("index", ">i4", 3)], offset=172974 * 12)
        if np.any(faces["n"] != 3):
            raise ValueError("Expected triangle PLY")
        f = faces["index"].astype(np.int32)
    else:
        groups = json.loads((REPO / "cases/gallery.json").read_text())
        asset = next(x for g in groups for x in g["candidates"] if x["file_id"] == key)
        v, f = load_asset(asset, npz)
    if len(f) != count:
        raise ValueError("Source face count changed")
    return v, f, np.column_stack([np.eye(3), -np.array(center)]) / span, {}


def cutter_attributes(cutter):
    """Map each face of a canonical box independently to its full unit UV square."""
    v, f = cutter
    uv = []
    for triangle in v[f]:
        axis = np.ptp(triangle, axis=0) > 0
        uv.append(0.5 * triangle[:, axis] + 0.5)
    return {"uv": np.array(uv), "material": np.ones(12, dtype=np.int32)}


def chair(closed_parts=False):
    """Decode the pinned Poly Haven model and assign a textured rectangular cutter."""
    gltf = json.loads(asset_bytes(CHAIR))
    raw = asset_bytes(BUFFER)

    def attribute(i, dtype, size):
        spec = gltf["accessors"][i]
        start = gltf["bufferViews"][spec["bufferView"]]["byteOffset"]
        return np.frombuffer(raw, dtype, count=spec["count"] * size, offset=start).reshape(-1, size)

    v = attribute(0, "<f4", 3)
    f = attribute(3, "<u2", 1).reshape(-1, 3)
    if closed_parts:
        from .chair import solid_parts

        f = f[solid_parts(v, f)]
    transform = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]])
    cutter = box((-1, -1, -1), (1, 1, 1))
    cut_pose = np.array([[0.23, 0, 0, 0.18], [0, 0.42, 0, 0.57], [0, 0, 0.25, 0.15]])
    return [
        (v, f, transform, {"uv": attribute(2, "<f4", 2)[f], "material": np.zeros(len(f), dtype=np.int32)}),
        (*cutter, cut_pose, cutter_attributes(cutter)),
    ]


def icosphere(level):
    """Generate an outward sphere with twenty times 4**level triangles."""
    t = (1 + np.sqrt(5)) / 2
    vertices = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    vertices = list(np.asarray(vertices) / np.sqrt(1 + t * t))
    for _ in range(level):
        mid = {}

        def bisect(a, b, mid=mid):
            key = tuple(sorted((a, b)))
            if key not in mid:
                m = vertices[a] + vertices[b]
                mid[key] = len(vertices)
                vertices.append(m / np.linalg.norm(m))
            return mid[key]

        next_faces = []
        for a, b, c in faces:
            i, j, k = bisect(a, b), bisect(b, c), bisect(c, a)
            next_faces.extend([(a, i, k), (b, j, i), (c, k, j), (i, j, k)])
        faces = next_faces
    return np.asarray(vertices), np.asarray(faces, dtype=np.int32)


def layers(small=False):
    """Place one hundred 320-triangle spheres, with a guaranteed central overlap."""
    v, f = icosphere(0 if small else 2)
    count = 4 if small else 100
    rng = np.random.default_rng(SEED)
    params = rng.uniform(-4, 4, (count, 3))
    params[:4] = [[0.2, 0.1, 0.3], [0.15, -0.25, -0.1], [-0.3, 0.35, 0.1], [-0.1, -0.35, -0.2]]
    radii = rng.uniform(0.9, 1.4, count)
    return soup((p + r * v, f) for p, r in zip(params, radii))


def subject(rings, sectors):
    """Build a closed, gently rippled ellipsoid from latitude rings."""
    points = [(0.0, 0.0, 1.0)]
    faces = []
    for k in range(1, rings + 1):
        theta = np.pi * k / (rings + 1)
        for j in range(sectors):
            phi = 2 * np.pi * j / sectors
            radius = np.sin(theta) * (1 + 0.18 * np.cos(3 * phi) * np.sin(4 * theta))
            points.append((radius * np.cos(phi), 0.8 * radius * np.sin(phi), np.cos(theta)))
            a = 1 + (k - 1) * sectors + j
            b = 1 + (k - 1) * sectors + (j + 1) % sectors
            if k == 1:
                faces.append((0, a, b))
            else:
                faces.extend([(a - sectors, a, b), (a - sectors, b, b - sectors)])
            if k == rings:
                faces.append((b, a, 1 + rings * sectors))
    points.append((0.0, 0.0, -1.0))
    return np.asarray(points), np.asarray(faces, dtype=np.int32)


def grid(n):
    """Use pitch 2/n and a one-fifth pitch gap inside the cube [-1,1]³."""
    v, f = box((0, 0, 0), (1, 1, 1))
    return soup(((v * 0.8 + np.asarray(c) + 0.1) * (2 / n) - 1, f) for c in np.ndindex(n, n, n))


def chair_proxy():
    """Use a closed seat and four supports in the reconstructed UV case."""

    def prism(x, z, r, y, height, n):
        v = [
            (x + r * np.cos(2 * np.pi * i / n), y + j * height, z + r * np.sin(2 * np.pi * i / n))
            for j in range(2)
            for i in range(n)
        ]
        f = []
        for i in range(n):
            k = (i + 1) % n
            f.extend([(i, i + n, k), (k, i + n, k + n)])
        for i in range(1, n - 1):
            f.extend([(0, i, i + 1), (n, n + i + 1, n + i)])
        return np.array(v), np.array(f, dtype=np.int32)

    v, f = soup(
        [prism(0, 0, 0.25, 0.67, 0.08, 24)]
        + [prism(x, z, 0.022, 0, 0.67, 8) for x in (-0.125, 0.125) for z in (-0.125, 0.125)]
    )
    cutter = box((-1, -1, -1), (1, 1, 1))
    uv = v[f][:, :, [0, 2]] * 2 + 0.5
    cut_pose = np.array([[0.23, 0, 0, 0.18], [0, 0.4, 0, 0.57], [0, 0, 0.25, 0.15]])
    return [
        (v, f, None, {"uv": uv, "material": np.zeros(len(f), dtype=np.int32)}),
        (*cutter, cut_pose, cutter_attributes(cutter)),
    ]


def scene(figure, panel=1, small=False, npz=None, closed_parts=False):
    """Return the operation and transformation descriptors for one reconstruction."""
    if figure == 1:
        plate = box((-1, -1, -1), (1, 1, 1))
        return "difference", [
            (*plate, np.array([[0.39, 0, 0, 0], [0, 0.23, 0.025, 0], [0, -0.4, 0.014, 0]]), {}),
            model(1194952, npz),
        ]
    if figure in (15, 19):
        if figure == 19:
            table = json.loads((REPO / "ember-paper-targets.json").read_text())["fig19"]["row_major"]
            a, op, b, _ = table[panel - 1]
        else:
            a, op, b = 29472, "difference", 2568
        left, right = model(a, npz), model(b, npz)
        right[2][:, 3] += [0.08, 0.12, 0.03]
        return op, [left, right]
    if figure == 20:
        return "difference", chair_proxy() if small else chair(closed_parts)
    if figure == 21:
        return "layers", [(*layers(small), None, {})]
    if figure == 22:
        organism = subject(4, 8) if small else subject(100, 130)
        return "intersection", [(*organism, None, {}), (*grid(2 if small else 30), None, {})]
    if figure == 26:
        if panel == 2:
            from .pairs import catalog

            rows, assets = catalog()
            row = rows[14]
            if (row["a"], row["b"]) != (1329185, 126660):
                raise ValueError("Missing Figure 26 candidate")
            return "difference", [(*load_asset(assets[row[k]], npz), np.array(row["transform_" + k]), {}) for k in "ab"]
        first = subject(4 if small else 10, 12 if small else 24)
        second = subject(5 if small else 15, 10 if small else 30)
        return "difference", [
            (*first, np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.45, 0]]), {}),
            (*second, np.array([[0.8, 0, 0, 0.71], [0, 0.8, 0, 0.15], [0, 0, 0.8, 0.16]]), {}),
        ]
    raise ValueError("Unknown gallery figure")


def inputs(parts, device):
    """Construct one shared frame and preserve source corner data."""
    from ember_warp import import_triangles, joint_frame

    frame = joint_frame([(v, t) for v, f, t, kw in parts], device=device)
    return [
        import_triangles(v, f, frame=frame, source=i, device=device, transform=t, **kw)
        for i, (v, f, t, kw) in enumerate(parts)
    ]


def audit_layers(arrangement, results, config):
    """Check that separate threshold selections match and that higher layers are contained."""
    from ember_warp import DIFFERENCE, at_least, bind, boolean, select

    if len(results) != 4 or any(r.n == 0 for r in results):
        raise AssertionError("Expected four nonempty layers")
    for k, result in enumerate(results, 1):
        single = select(arrangement, at_least(k))
        if digest(single.numpy()) != digest(result.numpy()):
            raise AssertionError("Layer selection mismatch")
        if k > 1:
            outside = boolean(bind([result, results[k - 2]]), indicator=DIFFERENCE, config=config)
            if outside.n:
                raise AssertionError("Non-nested layers")


def audit_grid(sources, result, config):
    """Check the eight-cell grid against separate cube results on the same grid."""
    from ember_warp import INTERSECTION, bind, boolean, import_triangles
    from tests.oracle import compare, decode

    individual = []
    v, f = grid(2)
    for i in range(8):
        cube = import_triangles(
            v[8 * i : 8 * i + 8], f[12 * i : 12 * i + 12] - 8 * i, frame=result.frame, source=1, device=result.device
        )
        piece = boolean(bind([sources[0], cube]), indicator=INTERSECTION, config=config)
        individual.extend(decode(piece.numpy()))
    compare(decode(result.numpy()), individual, oriented=True)


def audit_attributes(sources, result):
    """Check source UV interpolation and the reversed material on subtraction walls."""
    from ember_warp import interpolate

    weights, uv, material = [x.numpy() for x in interpolate(result)]
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0)
    sizes = np.diff(result.numpy()["offsets"])
    basis = np.repeat(result.uv.numpy(), sizes, axis=0)
    np.testing.assert_allclose(uv, np.einsum("ij,ijk->ik", weights, basis), atol=1e-12)
    np.testing.assert_array_equal(material, np.repeat(result.source.numpy(), sizes))
    if not np.any(material == 1):
        raise AssertionError("Cutter contributed no walls")
    data = result.numpy()
    # Nonzero winding treats both positive and negative regions as solid.
    # A chair patch with negative inside winding reverses along with cut faces.
    flipped = data["flip"].astype(bool)
    source = data["source"]
    cutter = source == 1
    np.testing.assert_array_equal(flipped[cutter], True)
    np.testing.assert_array_equal(flipped[~cutter], data["back"][~cutter, 0] < 0)
    # Check order and provenance directly in barycentric space. The winding of
    # the first triangle of each convex ring changes on reversed patches.
    starts = data["offsets"][:-1]
    determinants = np.linalg.det(weights[starts[:, None] + np.arange(3)])
    if (determinants == 0).any():
        raise AssertionError("Indeterminate UV ring orientation")
    np.testing.assert_array_equal(determinants < 0, flipped)
    for i, mesh in enumerate(sources):
        mask = source == i
        np.testing.assert_array_equal(data["uv"][mask], mesh.uv.numpy()[data["face"][mask]])
        w, orig_uv, _ = [x.numpy() for x in interpolate(mesh)]
        np.testing.assert_array_equal(w.reshape(-1, 3, 3), np.tile(np.eye(3), (mesh.n, 1, 1)))
        np.testing.assert_array_equal(orig_uv, mesh.uv.numpy().reshape(-1, 2))
    return {"cut_walls": int(cutter.sum()), "reversed_chair_patches": int(flipped[~cutter].sum())}


def run_one(figure, panel, small, device, out, npz, preflight, closed_parts=False):
    """Time resident input through final output, then verify and render separately."""
    import ember_warp as ew

    name = f"fig{figure:02}-{panel}" + ("-small" if small else "")
    if closed_parts:
        name += "-closed-parts"
    record = {
        "suite": "gallery",
        "figure": figure,
        "case_id": name,
        "device": str(device),
        "fidelity": "reconstructed",
        "input": ("indexed" if npz else "raw")
        if figure in (1, 15, 19)
        else "glTF"
        if figure == 20 and not small
        else "generated",
        "phase": "preflight" if preflight else "measured",
        "scope": "import only" if preflight else "single resident wall measurement including any first compilation",
    }
    try:
        op, parts = scene(figure, panel, small, npz, closed_parts)
        if (figure, panel) == (26, 2):
            record.update(input="indexed" if npz else "raw", source_row=14, file_ids=[1329185, 126660])
        if closed_parts:
            record["omitted"] = "Open trim component containing glTF triangle 176 (6,603 triangles)"
        record.update(
            operation=op,
            faces=[len(f) for v, f, t, kw in parts],
            transforms=[None if t is None else t.tolist() for v, f, t, kw in parts],
            source_hash=[digest({"v": v, "f": f, **kw}) for v, f, t, kw in parts],
        )
        sources = inputs(parts, device)
        scene_input = ew.bind(sources)
        record.update(
            frame=dataclasses.asdict(scene_input.frame), snapped_hash=digest({"corners": scene_input.corners.numpy()})
        )
        if preflight:
            return dict(record, status="OK")
        config = ew.Config(shortcuts=figure != 21)
        wp.synchronize_device(device)
        start = time.perf_counter_ns()
        if op == "layers":
            arrangement = ew.arrange(scene_input, config=config)
            results = ew.select_layers(arrangement, [1, 2, 3, 4])
            stats = arrangement.stats
        else:
            results = [ew.boolean(scene_input, indicator=getattr(ew, op.upper()), config=config)]
            stats = results[0].stats
        wp.synchronize_device(device)
        record.update(
            ms=(time.perf_counter_ns() - start) * 1e-6,
            stats=stats,
            n=[r.n for r in results],
            edges=[len(r.edges) for r in results],
            planes=[len(r.planes) for r in results],
            digest=[digest(r.numpy()) for r in results],
        )
        for r in results:
            ew.verify(r)
        checks = "device verification"
        if figure == 20:
            record.update(audit_attributes(sources, results[0]))
            checks += " and UV transfer"
        if figure == 21:
            audit_layers(arrangement, results, config)
            checks += " and separate selections and nesting"
        if figure == 22 and small:
            audit_grid(sources, results[0], config)
            checks += " and individual cube overlay"
        from .render import render

        record.update(render(sources, results, figure, out / name))
        return dict(record, status="OK", geometry=checks)
    except (ValueError, OSError, RuntimeError, MemoryError, AssertionError) as exc:
        print(name, exc, flush=True)
        return dict(record, **failure(exc))


def run_gallery(figures, device, out, small=False, npz=None, panels=None, preflight=False, closed_parts=False):
    if closed_parts and (small or figures != [20]):
        raise ValueError("--closed-parts requires --figures 20 without --small")
    if panels and (figures not in ([19], [26]) or min(panels) < 1 or max(panels) > (10 if figures == [19] else 2)):
        raise ValueError("Select panels 1..10 for Figure 19 or 1..2 for Figure 26")
    if small and figures == [26] and panels and 2 in panels:
        raise ValueError("Figure 26 panel 2 requires the original meshes")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    npz = npz or os.getenv("THINGI10K_NPZ")
    device = wp.get_device(device)
    failed = 0
    with (out / "config.json").open("x") as stream:
        machine_info = machine(device)
        machine_info["timer"] = "perf_counter_ns"
        json.dump(
            {"machine": machine_info, "seed": SEED, "small": small, "closed_parts": closed_parts, "sources": DIGESTS},
            stream,
            indent=2,
        )
    with (out / "raw.jsonl").open("x") as stream, wp.ScopedDevice(device):
        for figure in figures:
            defaults = range(1, 11) if figure == 19 else [1, 2] if figure == 26 and not small else [1]
            for panel in panels or defaults:
                record = run_one(
                    figure, panel, small and figure in {20, 21, 22, 26}, device, out, npz, preflight, closed_parts
                )
                print(json.dumps(record), file=stream, flush=True)
                print(record["case_id"], record["status"], record.get("ms"), flush=True)
                failed += int(record["status"] != "OK")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=int, nargs="+", required=True)
    parser.add_argument("--panels", type=int, nargs="+")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    parser.add_argument("--npz", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--closed-parts", action="store_true")
    raise SystemExit(int(run_gallery(**vars(parser.parse_args())) > 0))
