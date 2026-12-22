"""Check sampled winding labels with standalone, unbounded integer rays."""

import random

import numpy as np

from tests.oracle import canonical, decode, dot, evaluate, triangles, witness


def sample_ring(data, i):
    """Extract a self-contained ring without decoding unrelated planes."""
    a, b = data["offsets"][i : i + 2]
    refs = np.append(data["support"][i], data["edges"][a:b])
    labels, indices = np.unique(np.abs(refs), return_inverse=True)
    remapped = (indices + 1) * np.sign(refs)
    return decode(
        {
            "planes": data["planes"][labels - 1],
            "support": remapped[:1],
            "edges": remapped[1:],
            "offsets": [0, b - a],
            "front": data["front"][i : i + 1],
            "back": data["back"][i : i + 1],
        }
    )[0]


def ray_labels(patch, corners, n_a):
    """Cull only provably disjoint projections and retry all ties with a new exact direction."""
    p = witness(patch.vertices)
    x, y, z, w = p
    # For integer corners bounded by 2**26, projecting along (1,t,t²)
    # produces values of magnitude < 2**40 for t <= 64. Project the
    # homogeneous target in Python integers before comparing to int64.
    for t in range(1, 65):
        ray = 1, t, t * t
        approach = dot(ray, patch.support)
        if not approach:
            continue
        if approach < 0:
            ray = tuple(-k for k in ray)
        mask = np.ones(len(corners), dtype=bool)
        for i, d, value in ((1, t, y), (2, t * t, z)):
            q, r = divmod(value - x * d, w)
            projected = corners[:, :, i] - corners[:, :, 0] * d
            mask &= (projected.min(axis=1) <= q) & (projected.max(axis=1) >= q + int(r != 0))
        meshes = []
        for candidate in (corners[:n_a][mask[:n_a]], corners[n_a:][mask[n_a:]]):
            meshes.append((candidate.reshape(-1, 3), np.arange(candidate.size // 3).reshape(-1, 3)))
        front, jump_sum = [0, 0], [0, 0]
        for plane, edges, _, jump in triangles(meshes):
            slope = dot(plane, ray)
            value = evaluate(plane, p)
            if not slope:
                if not value:
                    break
                continue
            if slope * value > 0:
                continue
            sign = 1 if slope > 0 else -1
            hit = tuple(sign * (p[j] * slope - ray[j] * value) for j in range(3)) + (w * abs(slope),)
            edge_max = max(evaluate(e, hit) for e in edges)
            if edge_max > 0:
                continue
            if edge_max == 0:
                break
            if not value and canonical(plane) != canonical(patch.support):
                raise AssertionError("Witness on a transverse support")
            bucket = front if value else jump_sum
            for k in range(2):
                bucket[k] += sign * jump[k]
        else:
            return tuple(front), tuple(a + b for a, b in zip(front, jump_sum))
    raise AssertionError("No clear ray for validation sample")


def check_sample(data, corners, n_a, seed):
    """Use independent rational witnesses at two reproducible output patches."""
    corners = corners.astype(np.int64)
    n = len(data["support"])
    sampled = random.Random(seed).sample(range(n), min(n, 2))
    for i in sampled:
        patch = sample_ring(data, i)
        front, back = ray_labels(patch, corners, n_a)
        if (front, back) != (patch.front, patch.back) or (front[0] and not front[1]) or not (back[0] and not back[1]):
            raise AssertionError(f"Incorrect difference boundary winding or orientation at output patch {i}")
    return sampled
