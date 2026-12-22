"""Explicit variant of the Bar Chair scene excluding the disconnected open trim."""

import numpy as np
import warp as wp


@wp.func
def _root(parent: wp.array[int], i: int) -> int:
    key = i
    while parent[key] != key:
        key = parent[key]
    return key


@wp.kernel(enable_backward=False)
def _components(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    parent: wp.array[int],
    heads: wp.array[int],
    links: wp.array[int],
    kept: wp.array[int],
    size: wp.array[int],
):
    # The pinned input has split UV seams. Group exact coincidences for
    # component discovery only, preserving UV indices in the returned faces.
    for i in range(vertices.shape[0]):
        point = vertices[i]
        h = int(0)
        for k in range(3):
            h = (h * 31 + int(10000.0 * point[k])) % heads.shape[0]
        slot = wp.abs(h)
        j = heads[slot] - 1
        parent[i] = i
        while j >= 0:
            if vertices[j] == point:
                parent[i] = j
                break
            j = links[j]
        links[i] = heads[slot] - 1
        heads[slot] = i + 1
    for i in range(faces.shape[0]):
        face = faces[i]
        a = _root(parent, face[0])
        for j in range(1, 3):
            parent[_root(parent, face[j])] = a
    trim = _root(parent, faces[176][0])
    count = int(0)
    for i in range(faces.shape[0]):
        if _root(parent, faces[i][0]) != trim:
            kept[count] = i
            count += 1
    size[0] = count


def solid_parts(vertices, faces):
    """Select the twelve closed components in original order for this pinned asset only."""
    if (len(vertices), len(faces)) != (29091, 14373):
        raise ValueError("Expected the pinned glTF asset")
    kept = wp.empty(len(faces), dtype=int, device="cpu")
    size = wp.zeros(1, dtype=int, device="cpu")
    buffers = [wp.zeros(len(vertices), dtype=int, device="cpu") for _ in range(3)]
    wp.launch(
        _components,
        1,
        inputs=[
            wp.array(vertices, dtype=wp.vec3, device="cpu"),
            wp.array(np.asarray(faces, dtype=np.int32), dtype=wp.vec3i, device="cpu"),
            *buffers,
            kept,
            size,
        ],
        device="cpu",
    )
    if size.numpy()[0] != 7770:
        raise ValueError("Unexpected number of retained faces")
    return kept.numpy()[:7770].copy()
