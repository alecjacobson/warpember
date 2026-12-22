"""Bound the display memory of million-face reconstructions with a CPU z-buffer."""

import matplotlib
import numpy as np
import warp as wp

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SIDE = 1000


@wp.kernel(enable_backward=False)
def _draw(
    points: wp.array[wp.vec3],
    triangles: wp.array[wp.vec3i],
    source: wp.array[int],
    uv: wp.array[wp.vec2],
    texture: wp.array2d[wp.vec3],
    depths: wp.array2d[float],
    colors: wp.array2d[wp.vec3],
):
    # One serial CPU launch is intentional. A GPU launch would race z writes.
    i = wp.tid()
    tri = triangles[i]
    a = points[tri[0]]
    b = points[tri[1]]
    c = points[tri[2]]
    u = b - a
    v = c - a
    normal = wp.cross(u, v)
    if normal[2] <= 0.0:
        return
    light = wp.clamp(wp.dot(wp.normalize(normal), wp.vec3(-0.45, 0.4, 0.8)), 0.0, 1.0)
    tint = wp.vec3(0.18, 0.52, 0.85)
    if source[i] == 1:
        tint = wp.vec3(0.22, 0.71, 0.53)
    lo = wp.min(wp.min(a, b), c)
    hi = wp.max(wp.max(a, b), c)
    for y in range(wp.max(0, int(lo[1])), wp.min(depths.shape[0], int(hi[1]) + 1)):
        for x in range(wp.max(0, int(lo[0])), wp.min(depths.shape[1], int(hi[0]) + 1)):
            px = float(x) + 0.5 - a[0]
            py = float(y) + 0.5 - a[1]
            r = (px * v[1] - py * v[0]) / normal[2]
            s = (py * u[0] - px * u[1]) / normal[2]
            if r >= 0.0 and s >= 0.0 and r + s <= 1.0:
                z = a[2] + r * u[2] + s * v[2]
                if z > depths[y, x]:
                    if texture.shape[0] > 1:
                        coord = uv[tri[0]] * (1.0 - r - s) + uv[tri[1]] * r + uv[tri[2]] * s
                        if source[i] == 0:
                            tx = int(wp.floor((coord[0] - wp.floor(coord[0])) * float(texture.shape[1])))
                            ty = int(wp.floor((coord[1] - wp.floor(coord[1])) * float(texture.shape[0])))
                            tint = texture[ty % texture.shape[0], tx % texture.shape[1]]
                        else:
                            tint = wp.vec3(0.12, 0.6, 0.68)
                            if (int(wp.floor(16.0 * coord[0])) + int(wp.floor(16.0 * coord[1]))) % 2 == 1:
                                tint *= 0.65
                    depths[y, x] = z
                    colors[y, x] = tint * (0.46 + 0.53 * light)


def render_surfaces(sources, results, figure, stem, view):
    """Rasterize each surface independently under the same view and physical scale."""
    from ember_warp import export

    frame = sources[0].frame
    center = np.array(frame.origin) + frame.length * 0.5
    size = 0.65 * SIDE / frame.length
    texture = wp.empty((1, 1), dtype=wp.vec3, device="cpu")
    if figure == 20:
        from io import BytesIO

        from PIL import Image

        from .gallery import DIFFUSE, asset_bytes

        with Image.open(BytesIO(asset_bytes(DIFFUSE))) as diffuse:
            texture = wp.array(np.array(diffuse.convert("RGB"), dtype=np.float32) / 255, dtype=wp.vec3, device="cpu")
        points = export(sources[0])[0].numpy()
        center = (points.min(axis=0) + points.max(axis=0)) * 0.5
        size = 0.77 * SIDE / frame.length
    layers = []
    for mesh in [*sources, *results]:
        p, t, uv, _ = export(mesh)
        texcoords = (
            wp.array(uv.numpy().astype(np.float32), dtype=wp.vec2, device="cpu")
            if figure == 20
            else wp.empty(0, dtype=wp.vec2, device="cpu")
        )
        transformed = ((p.numpy() - center) @ view) * size + 0.5 * SIDE
        coords = wp.array(np.ascontiguousarray(transformed, dtype=np.float32), dtype=wp.vec3, device="cpu")
        faces = wp.array(t.numpy(), dtype=wp.vec3i, device="cpu")
        sizes = mesh.rings.numpy()["n"] - 2
        ids = wp.array(np.repeat(mesh.source.numpy(), sizes), dtype=int, device="cpu")
        depth = wp.full((SIDE, SIDE), -1.0e10, dtype=float, device="cpu")
        colors = wp.full((SIDE, SIDE), wp.vec3(1.0, 1.0, 1.0), dtype=wp.vec3, device="cpu")
        if len(faces):
            wp.launch(_draw, len(faces), inputs=[coords, faces, ids, texcoords, texture, depth, colors], device="cpu")
        layers.append(colors.numpy().copy())
        del coords, faces, ids, depth, colors, p, t, transformed
    composite = np.mean(layers[: len(sources)], axis=0)
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(5 * (len(results) + 1), 5.2), layout="constrained")
    for i, (ax, layer) in enumerate(zip(axes, [composite, *layers[len(sources) :]])):
        ax.imshow(layer, origin="lower", interpolation="lanczos")
        ax.axis("off")
        title = "Inputs" if i == 0 else (f"Layer {i}" if len(results) > 1 else "Boundary")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    fig.suptitle(f"Figure {figure}   ·   Reconstructed scene", fontsize=15)
    fig.savefig(stem.with_suffix(".png"), dpi=130)
    plt.close(fig)
    return {"render": stem.name + ".png", "view": view.tolist(), "center": center.tolist(), "pixels_per_unit": size}
