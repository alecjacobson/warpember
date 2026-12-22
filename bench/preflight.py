"""Validate each case's transformed import and hash snapped corners outside any timing interval."""

import argparse
import concurrent.futures
import dataclasses
import json
from collections import Counter
from pathlib import Path

import warp as wp

from .pairs import catalog, digest, failure, load_asset, machine, prepare


def run(output, device="cpu", npz=None, audited_raw=None):
    rows, assets = catalog()
    counts = Counter()
    matching = set()
    if audited_raw:
        if not npz:
            raise ValueError("Supply --npz with --audited-raw")
        matching = {
            x["file_id"]
            for line in Path(audited_raw).read_text().splitlines()
            if (x := json.loads(line))["order"] == "identical"
        }
    mode = "audited-raw" if audited_raw else "npz" if npz else "raw"

    def load(row):
        meshes = []
        for k in "ab":
            i = row[k]
            directory = npz if not audited_raw or i in matching else None
            meshes.append((*load_asset(assets[i], directory), row["transform_" + k]))
        return meshes

    output = Path(output)
    device = wp.get_device(device)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "config.json").open("x") as config:
        json.dump({"machine": machine(device), "input": mode}, config, indent=2)
    with (output / "imports.jsonl").open("x") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        batch = 6
        jobs = {i: pool.submit(load, row) for i, row in enumerate(rows[:batch])}
        for i, row in enumerate(rows):
            if i + batch < len(rows):
                jobs[i + batch] = pool.submit(load, rows[i + batch])
            record = {"case_id": row["case_id"], "device": str(device), "input": mode}
            try:
                result = prepare(jobs.pop(i).result(), device)
                record.update(
                    status="OK",
                    frame=dataclasses.asdict(result.frame),
                    snapped_hash=digest({"corners": result.corners.numpy()}),
                )
                del result
            except (OSError, ValueError) as exc:
                record.update(failure(exc))
            counts[record["status"]] += 1
            print(json.dumps(record), file=stream, flush=True)
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path)
    parser.add_argument("--audited-raw", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
