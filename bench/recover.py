"""Rebuild the pair index and gallery census without redistributing any meshes."""

import argparse
import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SNAPSHOT = "2d5d3b2f3cd3711028ad75b12788c13b25559ec6"
SUPPLEMENT = "https://graphics.rwth-aachen.de/media/papers/339/ember-supplemental-material.zip"
ZIP_SHA = "fe78c142d73e33fa142abdec04cd762e6915acfa3a55d26abc06164c3af4f18a"
MANIFOLD = (
    "https://raw.githubusercontent.com/elalish/manifold/066e54d5d06844b96e407edd1bbcd6c8201e1348/extras/ember_tests"
)
JSON_SHA = "73e67fa510187fbaebc15936825cb79e8b09459b6edfcd1cd216dc841408cfb2"
TREE = f"https://huggingface.co/api/datasets/Thingi10K/Thingi10K/tree/{SNAPSHOT}/raw_meshes"
RAW = f"https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/{SNAPSHOT}/raw_meshes"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def raw_index():
    """Read advertised source hashes without mirroring all ten thousand files."""
    result = {}
    url = TREE
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            entries = json.load(response)
            link = re.search(r'<([^>]+)>; rel="next"', response.headers.get("link", ""))
            url = link[1] if link else None
            if url and not url.startswith(TREE + "?"):
                raise ValueError("Unexpected inventory pagination URL")
            for entry in entries:
                filename = Path(entry["path"])
                if filename.stem.isdecimal():
                    result[int(filename.stem)] = {"raw": filename.name, "raw_sha256": entry["lfs"]["oid"]}
    return result


def matrix(columns):
    """Convert explicit homogeneous columns to row-major three-by-four arrays."""
    rows = [[columns[f"col{i}"][c] for i in range(4)] for c in "xyzw"]
    if rows[3] != [0, 0, 0, 1] or not np.isfinite(rows).all():
        raise ValueError("Non-affine or invalid matrix")
    return rows[:3]


def pair_data(archive):
    """Cross-check primary and secondary catalogs byte for byte."""
    payload = archive.read_bytes() if archive else get(SUPPLEMENT)
    if sha(payload) != ZIP_SHA:
        raise ValueError("Wrong authors' ZIP digest")
    with zipfile.ZipFile(io.BytesIO(payload)) as source:
        data = source.read("benchmark-cases.json")
    if sha(data) != JSON_SHA or data != get(f"{MANIFOLD}/testfiles/ember-benchmark-cases.json"):
        raise ValueError("Pair catalogs have changed")
    rows = json.loads(data)
    if len(rows) != 1000:
        raise ValueError("Unexpected row count")
    return rows


def recover(archive, metadata, npz, output):
    """Join by file ID. A Thing can have many files of different shapes."""
    rows = pair_data(archive)
    refs = json.loads((REPO / "ember-paper-targets.json").read_text())
    raw = raw_index()

    def table(filename, key):
        with (metadata / filename).open() as stream:
            return {int(r[key]): r for r in csv.DictReader(stream)}

    source = table("input_summary.csv", "ID")
    geo = table("geometry_data.csv", "file_id")
    things = table("contextual_data.csv", "Thing ID")
    used = {q[f"id_{side}"] for q in rows for side in ("a", "b")}
    candidates = set(refs["acknowledgments_thingiverse_ids"])
    assets = {}
    for i in sorted(used | {i for i in source if int(source[i]["Thing ID"]) in candidates}):
        g = geo[i]
        thing = int(source[i]["Thing ID"])
        with (npz / f"{i}.npz").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream) as mesh:
                faces = len(mesh["facets"])
                if faces != int(g["num_faces"]):
                    raise ValueError(f"Face count mismatch for {i}")
        flags = {
            k: int(g[k])
            for k in (
                "solid",
                "PWN",
                "edge_manifold",
                "vertex_manifold",
                "oriented",
                "num_self_intersections",
                "num_connected_components",
            )
        }
        assets[i] = dict(
            file_id=i,
            thing_id=thing,
            filename=source[i]["Link"].split("/")[-1],
            faces=faces,
            npz_sha256=digest,
            **raw[i],
            metadata=flags,
        )
    output.mkdir(exist_ok=True, parents=True)
    with (output / "pairs.jsonl").open("w") as stream:
        for idx, row in enumerate(rows):
            case = {
                "case_id": f"pair-{idx:04}",
                "source_row": idx,
                "op": "A-B",
                "op_evidence": "inferred: Manifold",
                "units": "source",
                "fidelity": "reconstructed",
            }
            for key in "ab":
                i = row["id_" + key]
                case[key] = i
                case[f"n{key.upper()}"] = assets[i]["faces"]
                case[f"transform_{key}"] = matrix(row["transform_" + key])
            print(json.dumps(case, separators=(",", ":")), file=stream)
    with (output / "pairs-assets.jsonl").open("w") as stream:
        for i in sorted(used):
            print(json.dumps(assets[i], separators=(",", ":")), file=stream)
    gallery = []
    for thing in sorted(candidates):
        matches = [a for a in assets.values() if a["thing_id"] == thing]
        item = things.get(thing, {})
        gallery.append(
            {
                "thing_id": thing,
                "title": item.get("Name", "").strip(),
                "author": item.get("Author"),
                "license": item.get("License"),
                "candidates": matches,
            }
        )
    (output / "gallery.json").write_text(json.dumps(gallery, indent=2) + "\n")
    print(f"Indexed {len(rows)} pairs, {len(used)} unique files and {len(gallery)} gallery Things.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPO / "cases")
    recover(**vars(parser.parse_args()))
