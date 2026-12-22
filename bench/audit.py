"""Stream the original Thingi10K STL files and compare triangle order to the indexed NPZ files."""

import argparse
import concurrent.futures
import json
import time
import urllib.error
from pathlib import Path

import numpy as np

from .recover import RAW, REPO, get, sha


def triangles(data, count):
    """Decode triangle corners in STL order without welding or changing orientation."""
    if len(data) == 84 + 50 * count and int.from_bytes(data[80:84], "little") == count:
        layout = [("n", "<f4", 3), ("vertices", "<f4", (3, 3)), ("tag", "<u2")]
        return np.frombuffer(data, dtype=layout, offset=84)["vertices"]
    points = [line.split()[1:4] for line in data.splitlines() if line.lstrip().lower().startswith(b"vertex")]
    return np.array(points, dtype=float).reshape(count, 3, 3)


def audit(asset, npz):
    """Verify both file hashes and every oriented face against the raw source."""
    i = asset["file_id"]
    filename = npz / f"{i}.npz"
    for attempt in range(4):
        try:
            data = get(RAW + "/" + asset["raw"])
            break
        except urllib.error.HTTPError as exc:
            if attempt == 3 or exc.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(max(2**attempt, int(exc.headers.get("retry-after", "0"))))
    if sha(data) != asset["raw_sha256"] or sha(filename.read_bytes()) != asset["npz_sha256"]:
        raise ValueError("Hash mismatch")
    with np.load(filename) as mesh:
        source = triangles(data, asset["faces"])
        indexed = mesh["vertices"][mesh["facets"]]
        return "identical" if np.array_equal(source, indexed) else "mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ids", type=int, nargs="+")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    assets = [json.loads(x) for x in (REPO / "cases/pairs-assets.jsonl").read_text().splitlines()]
    if args.ids:
        assets = [a for a in assets if a["file_id"] in args.ids]

    def verify(asset):
        try:
            result = audit(asset, args.npz)
        except (OSError, ValueError) as exc:
            result = type(exc).__name__
        return {"file_id": asset["file_id"], "order": result}

    with args.out.open("x") as stream, concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(verify, assets):
            print(json.dumps(record), file=stream, flush=True)


if __name__ == "__main__":
    main()
