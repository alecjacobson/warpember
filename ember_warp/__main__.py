"""Run verification and reproduction jobs from the repository root."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="python -m ember_warp", description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    check = commands.add_parser("check", help="run exact regression tests")
    check.add_argument("--suite", choices=["exact"], default="exact")
    check.add_argument("--force-replay", action="store_true")
    check.add_argument("--random-scenes", type=int, default=0)
    cases = commands.add_parser("cases", help="verify the frozen input manifest")
    cases.add_argument("--verify", action="store_true", required=True)
    cases.add_argument("--manifest", type=Path, default=Path("cases/index.jsonl"))
    bench = commands.add_parser("bench", help="run a measurement campaign")
    bench.add_argument("--suite", required=True, choices=["pairs", "milling", "gallery", "fixtures"])
    bench.add_argument("--variant", default="all")
    bench.add_argument("--rows", type=int, nargs="+")
    bench.add_argument("--npz", type=Path)
    bench.add_argument("--overlay", action="store_true")
    bench.add_argument("--reps", type=int, default=7)
    bench.add_argument("--warmups", type=int, default=2)
    bench.add_argument("--save-checkpoints", action="store_true")
    bench.add_argument("--figures", type=int, nargs="+")
    bench.add_argument("--small", action="store_true")
    render = commands.add_parser("reproduce", help="rebuild plots and the figure ledger from immutable logs")
    render.add_argument("--figures", default="1-26")
    render.add_argument("--include-threshold", action="store_true")
    render.add_argument("--inputs", type=Path, nargs="+", default=[Path("evidence"), Path("bench/evidence")])
    for job in [bench, check]:
        job.add_argument("--device", default="cpu")
    for job in [bench, check, render]:
        job.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.job == "cases":
        from cases.fixtures import verify_manifest

        print(f"Verified {verify_manifest(args.manifest)} exact fixture hashes")
        return 0
    target = args.out or Path("runs") / (args.job + "-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ"))
    print(f"Artifacts in {target}", flush=True)
    if args.job == "reproduce":
        from figures.reproduce import reproduce

        reproduce(args.figures, args.include_threshold, args.inputs, target)
        return 0
    if args.job == "check":
        import pytest
        import warp as wp

        from bench.pairs import machine
        from tests.random_scenes import run

        if args.random_scenes < 0:
            parser.error("random scene count must be nonnegative")
        target.mkdir(parents=True, exist_ok=False)
        device = wp.get_device(args.device)
        os.environ["EMBER_DEVICE"] = str(device)
        metadata = {"machine": machine(device), "force_replay": args.force_replay, "random_scenes": args.random_scenes}
        (target / "config.json").write_text(json.dumps(metadata, indent=2))
        status = pytest.main(["-q", "tests", f"--junitxml={target / 'tests.xml'}"])
        if status:
            return int(status)
        if args.force_replay:
            from cases.fixtures import coplanar, integration, sliver
            from tests.oracle import compare, decode, require
            from tests.random_scenes import bind_inputs

            from .engine import Config, arrange

            with (target / "replay.jsonl").open("x") as records:
                for i, meshes in enumerate((integration(), sliver(), coplanar(6, True))):
                    scene = bind_inputs(meshes, None, device)
                    result = arrange(scene, Config(threshold=4, max_depth=4, force_replay=True, scratch=8))
                    require(result.stats["retries"] > 0, "scratch replay did not run")
                    compare(decode(result.numpy()), decode(arrange(scene, Config(max_depth=0)).numpy()))
                    print(json.dumps({"case": i, "status": "OK", "stats": result.stats}), file=records)
        if args.random_scenes:
            return int(bool(run(args.device, args.random_scenes, target / "random.jsonl")))
        return 0
    if args.suite == "pairs":
        from bench.pairs import run_pairs

        failed = run_pairs(
            args.device, args.variant, target, args.npz, args.rows, args.reps, args.warmups, args.overlay
        )
    elif args.suite == "milling":
        from bench.milling import run_milling

        run_milling(device=args.device, out=target, save_checkpoints=args.save_checkpoints)
        return 0
    elif args.suite == "fixtures":
        from cases.fixtures import BEAM_COUNTS
        from tests.degeneracies import run

        failed = run(target, args.device, args.figures or [23, 24, 25], BEAM_COUNTS, args.reps, args.warmups)
    else:
        from bench.gallery import run_gallery

        failed = run_gallery(args.figures or [1, 15, 19, 20, 21, 22, 26], args.device, target, args.small, args.npz)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
