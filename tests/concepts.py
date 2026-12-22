"""Regenerate the construction records for Figures 2 through 12.

These are acceptance checks on the port, including its symbolic path variant.
They are independent of the paper timing comparisons.
"""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import warp as wp

import ember_warp as ew
from cases.fixtures import integration, nested, sliver
from ember_warp.planes import axis
from ember_warp.rings import Soup, get
from ember_warp.trace import grid_axis, hit, witness
from tests import test_constructions as constructions
from tests import test_geometry as geometry
from tests import test_references as refs
from tests.oracle import axial_area, reference, require, select, volume
from tests.random_scenes import bind_inputs


@wp.kernel(enable_backward=False)
def _replay(data: Soup, axes: wp.array[int], route: wp.array2d[wp.int64]):
    # The test has unit axis-aligned supports inside a padded integer frame.
    # Replay the local witness proposals on the final immutable cells.
    t = wp.tid()
    k = axes[t]
    i = 1 if k == 0 else 0
    j = 1 if k == 2 else 2
    r = data.rings[t]
    s = get(data.planes, r.s)
    mean = witness(data, r)
    x = int(wp.floor(mean[i] + wp.float64(0.5)))
    y = int(wp.floor(mean[j] + wp.float64(0.5)))
    if hit(data, r, axis(i, x), axis(j, y), s, 1):
        route[t, 0] = wp.int64(1)
        route[t, 1] = wp.int64(x)
        route[t, 2] = wp.int64(y)
    elif hit(data, r, grid_axis(i, mean[i]), grid_axis(j, mean[j]), s, 1):
        route[t, 0] = wp.int64(16777216)
        route[t, 1] = wp.int64(mean[i] * wp.float64(16777216))
        route[t, 2] = wp.int64(mean[j] * wp.float64(16777216))


def _one_leaf(device, out):
    meshes = integration()[::-1]
    cfg = ew.Config(max_depth=0)
    data = bind_inputs(meshes, None, device)
    arrangement = ew.arrange(data, config=cfg)
    expected = reference(meshes)
    patches = geometry.checked(arrangement, expected)
    selected = ew.select(arrangement, indicator=ew.DIFFERENCE)
    result = geometry.checked(selected, select(expected, geometry.difference), True)
    require(volume(result) == 8, "Wrong reverse difference")
    axes = [next(i for i, x in enumerate(p.support[:3]) if x) for p in patches]
    routes = wp.zeros((len(patches), 3), dtype=wp.int64, device=device)
    wp.launch(
        _replay,
        len(patches),
        inputs=[arrangement.pool, wp.array(axes, dtype=int, device=device), routes],
        device=device,
    )
    arrays = arrangement.numpy()
    details = []
    for t, (p, k, route) in enumerate(zip(patches, axes, routes.numpy(), strict=True)):
        denominator, x, y = map(int, route)
        require(denominator > 0, "Expected a local route on the reverse-difference fixture")
        i, j = [v for v in range(3) if v != k]
        point = [-1] * 3
        bends = [point.copy()]
        for h, value in [
            (i, Fraction(x, denominator)),
            (j, Fraction(y, denominator)),
            (k, Fraction(-p.support[3], p.support[k])),
        ]:
            point[h] = value
            require(-1 <= value < ([7, 5, 5][h]), "Proposed route escaped the padded root")
            bends.append(point.copy())
        front, back = map(geometry.difference, (p.front, p.back))
        action = "omit" if front == back else "reverse" if front else "keep"
        begin, end = arrays["offsets"][t : t + 2]
        details.append(
            {
                "cell": t,
                "operand": int(arrays["source"][t]),
                "input_triangle": int(arrays["face"][t]),
                "support": p.support,
                "edge_ids": arrays["edges"][begin:end].tolist(),
                "corners": p.vertices,
                "route": [list(map(str, bend)) for bend in bends],
                "denominator": denominator,
                "front": p.front,
                "back": p.back,
                "decision": action,
            }
        )
    refined = sum(row["denominator"] > 1 for row in details)
    require(
        refined == arrangement.stats["refined"] and arrangement.stats["rescues"] == 0,
        "Replay differs from path counters",
    )
    (out / "cells.json").write_text(
        json.dumps({"planes": arrays["planes"].tolist(), "cells": details}, indent=2) + "\n"
    )
    counts = Counter(row["decision"] for row in details)
    return f"""On the notch fixture, B is operand 0 and A is operand 1. The solver split {data.n} input triangles into {len(details)} cells. The signed volume of B − A is {volume(result)}.

| Kept | Reversed | Omitted | Refined paths |
| ---: | ---: | ---: | ---: |
| {counts["keep"]} | {counts["reverse"]} | {counts["omit"]} | {refined} |

[All cells, cuts and path proposals](cells.json) include original source IDs, signed edge references, homogeneous corners and both winding vectors. Each replayed route starts at the padded root, changes two transverse coordinates, then reaches the support. Coordinates are the rational constant terms before formal positive perturbation. All bends were inside the root. Replaying the proposals on the output cells reproduced the aggregate path counters."""


def check(figure, device, out):
    """Return the evidence explanation only after every corresponding check passes."""
    if figure == 2:
        constructions.test_line_and_caps(device)
        return """The vertical line through (2, −3) meets the plane z = 5 at (2, −3, 5). The square has x in [1, 3] and y in [−4, −2].

| x | Upper bound | Strict interior | Positive ray from z = 0 | Segment |
| ---: | ---: | --- | --- | --- |
| 2 | 6 | Yes | Hit | Hit |
| 2 | 4 | Yes | Hit | Miss |
| 4 | 6 | No | Miss | Miss |"""
    if figure == 3:
        text = "Reversing the inner shell exposes a cavity. Both orientations were compared against the complete independent overlay.\n\n| Inner shell | Observed A counts | A − B volume |\n| --- | --- | ---: |\n"
        for cavity in [False, True]:
            meshes = nested(cavity)
            arranged = ew.arrange(bind_inputs(meshes, None, device), config=ew.Config(max_depth=0))
            expected = reference(meshes)
            patches = geometry.checked(arranged, expected)
            values = sorted({w[0] for p in patches for w in (p.front, p.back)})
            result = geometry.checked(ew.select(arranged, ew.DIFFERENCE), select(expected, geometry.difference), True)
            text += f"| {'Inward' if cavity else 'Outward'} | {', '.join(map(str, values))} | {volume(result)} |\n"
        return text
    if figure == 4:
        records = refs.child_records(device)
        (out / "references.json").write_text(json.dumps(records, indent=2) + "\n")
        text = "Every one of the [listed node references](references.json) agreed with independent box membership. An infinitesimal inward move on x = 4 puts a reference on the positive side of that wall.\n\n| Depth | Nodes | Inside both |\n| ---: | ---: | ---: |\n"
        for depth in sorted({r["depth"] for r in records}):
            group = [r for r in records if r["depth"] == depth]
            text += f"| {depth} | {len(group)} | {sum(r['w'] == [1, 1] for r in group)} |\n"
        return text
    if figure == 5:
        return _one_leaf(device, out)
    if figure == 6:
        constructions.test_square_cuts(device)
        return """The test compared signed cyclic edge IDs after clipping [0, 2]² in z = 0. The new chord has opposite signs in the two output rings.

| Cutter | New vertices | Left edges | Right edges |
| --- | ---: | ---: | ---: |
| x = y | 0 | 3 | 3 |
| x = 3y | 1 | 4 | 3 |
| 3x = 2 | 2 | 4 | 4 |
| z = 0 | 0 | 4 retained | 0 |"""
    if figure == 7:
        constructions.test_finite_segments(device)
        return """The first cut at x = 4 spans y = 1 through 6. The next segment runs along y = 2. Repeating its subsegment from x = 6 through 7 leaves the cell count unchanged.

| Second segment | First cut | Second cut | Third cut |
| --- | ---: | ---: | ---: |
| x = 1 through 8 | 2 | 4 | 4 |
| x = 5 through 8 | 2 | 3 | 3 |"""
    if figure == 8:
        geometry.test_coincident_permutations(device)
        return """Three translated tetrahedra share part of the plane z = 0. Both priority orders B₁, A, B₂ and A, B₂, B₁ produced one owner per region. The rational overlay found no duplicate interior or uncovered region. Both orders retained a region with counts (1, 2) and the same oriented A − B surface."""
    if figure == 9:
        refs.test_invalid_swaps(device)
        from tests.test_paper import path_records

        records = path_records(device)
        (out / "path-events.json").write_text(json.dumps(records, indent=2) + "\n")
        text = """The finite-path solver exchanged one plane at a time in the box [0, 4]³. From (1, 1, 1), the first swap to x + y = 6 would reach (5, 1, 1) outside the node. Clipping produced exit and entry points (4, 1, 1) and (4, 2, 1). The path reconnected along x = 4 when the wall was clear and was rejected after adding a face there.

| Proposal | Detected outcome |
| --- | --- |
| Interior | Accepted |
| Singular intermediate | Rejected |
| Same-wall reconnect | Accepted with one connector |
| Unsafe connector | Rejected |

The [segment event records](path-events.json) retain the signed codes. Open crossings contribute ±1, final endpoint events use ±2, ambiguous contacts return 3 and misses return 0. An edge, a bend on the surface and an in-plane contact were rejected. An in-plane extension outside the face missed.\n"""

        return text + "\nThe [notch paths](cells.json) also illustrate the default symbolic axis variant."
    if figure == 10:
        meshes = sliver()
        geometry.test_subgrid_sliver(device, True)
        result = ew.boolean(
            bind_inputs(meshes, None, device),
            indicator=ew.INTERSECTION,
            config=ew.Config(max_depth=0, fast_trace=False),
        )
        expected = reference(meshes)
        target = select(expected, all)
        pieces = geometry.checked(result, target, True)
        cap = [p for p in pieces if p.support == (0, 0, 1, -(1 << 24))]
        finite = ew.arrange(
            bind_inputs(meshes, None, device),
            config=ew.Config(paper_only=True, fast_trace=False, threshold=4, max_depth=3),
        )
        geometry.checked(finite, expected)
        geometry.checked(ew.select(finite, ew.INTERSECTION), target, True)
        stats = finite.stats
        require(stats["paper_shifted"] > 0 and stats["rescues"] == 0, "Missing finite shifted witness")
        return f"""At m = 2²⁴, the top patch has area {axial_area(cap)} and winding vectors (0, 1) and (1, 1). No integer vertical line passes through its interior. The intersection volume is {volume(pieces)}. The forced corner-ray run classified {result.stats["rescues"]} cells with formal perturbations and matched the same independent overlay as the local path.

The finite-path solver classified {stats["cells"]} cells after subdivision. It used {stats["paper_shifted"]} shifted-plane witnesses and {stats["paper_axis"]} axis witnesses, with no symbolic corner rays. Both the arrangement and the selected intersection agreed with the rational overlay."""
    if figure == 11:
        rows = refs.shortcut_records(device)
        text = "Only the selected unit-jump boundary was certified. Each result was compared with the unpruned rational overlay.\n\n| Input | Enabled | Direct faces | Candidate pairs |\n| --- | --- | ---: | ---: |\n"
        return text + "".join(f"| {r['class']} | {r['enabled']} | {r['direct']} | {r['pairs']} |\n" for r in rows)
    if figure == 12:
        rows = refs.pruning_records(device)
        text = "A single cutter B occupies [8, 9]³. The stock is an origin-aligned cube. Each B-only node has a fixed winding for A. Both oriented results were compared with the full arrangement.\n\n| Stock width | Node depth | A count | Action | Reversed cutter faces |\n| ---: | ---: | ---: | --- | ---: |\n"
        return text + "".join(
            f"| {r['stock_width']} | {r['depth']} | {r['w'][0]} | {'Discard' if r['cut'] == -1 else 'Classify'} | {r['cutter_walls']} |\n"
            for r in rows
        )
    raise ValueError("Unknown construction number")


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    with (out / "raw.jsonl").open("x") as log:
        for index in range(2, 13):
            page = f"fig{index:02}.md"
            report = check(index, device, out)
            contents = f"# Figure {index} · Construction check\n\n{report.strip()}\n"
            (out / page).write_text(contents)
            record = {
                "suite": "concepts",
                "figure": index,
                "case_id": f"fig{index:02}",
                "device": device,
                "status": "OK",
                "phase": "check",
                "scope": "verification",
                "geometry": "passed",
                "fidelity": "reconstructed",
                "render": page,
                "digest": hashlib.sha256(contents.encode()).hexdigest(),
            }
            print(json.dumps(record), file=log, flush=True)
    print(f"Verified Figures 2–12 on {device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
