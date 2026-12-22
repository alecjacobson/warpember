"""Render the sibling scheduler study deterministically from saved trial records."""

import gzip
import hashlib
import json

import numpy as np


def _plot(out, counts, workers, speed, mean, sample, events):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    ink = "#142f46"
    style = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.labelcolor": ink}
    with plt.rc_context(style):
        fig, axis = plt.subplots(figsize=(10, 4.8), layout="constrained")
        axis.fill_between(workers, speed.min(axis=0), speed.max(axis=0), color="#dfeef7", label="Range across cases")
        for n, series in zip(counts, speed, strict=True):
            axis.plot(workers, series, lw=1.4, label=f"n = {n}")
        axis.plot(workers, mean, color=ink, lw=2.4, marker="o", ms=4, label="Geometric mean")
        axis.axhline(1, color="#65788a", lw=0.9, linestyle=":")
        axis.set(
            xticks=workers,
            xlabel="Persistent worker processes",
            ylabel="Speedup relative to one process",
            title="Crossed beams   /   One Warp CPU intersection with sibling handoff",
        )
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.23)
        axis.legend(fontsize=8, frameon=False, ncol=2)
        fig.savefig(out / "speedup.png", dpi=160)
        plt.close(fig)

        k = sample["workers"]
        fig, axis = plt.subplots(figsize=(11.2, 2.6 + 0.265 * k), layout="constrained")
        colors = {"subdivision": "#198764", "leaf": "#d34943", "merge": ink}
        bars = {}
        for worker, _, _, _, start, end, phase in events:
            bars.setdefault((worker, phase), []).append((start / 1e6, (end - start) / 1e6))
        for (worker, phase), spans in bars.items():
            axis.broken_barh(spans, (worker - 0.36, 0.72), facecolors=colors[phase])
        axis.set_yticks(range(-1, k), ["Coordinator", *map(str, range(1, k + 1))])
        axis.set_ylim(k - 0.4, -2.7)
        axis.set_xlim(0, sample["ms"])
        axis.set_title(
            f"{sample['case_id']}   /   {k} workers   /   {sample['ms']:.2f} ms   /   "
            f"{sample['idle_fraction']:.1%} outside recorded worker tasks",
            loc="left",
            color=ink,
        )
        axis.set_xlabel("Elapsed time (ms)")
        axis.grid(axis="x", alpha=0.17)
        axis.legend(
            handles=[Patch(color=color, label=label.capitalize()) for label, color in colors.items()],
            ncol=3,
            loc="upper right",
            frameon=False,
            fontsize=9,
        )
        fig.savefig(out / "timeline.png", dpi=160)
        plt.close(fig)


def _quota(manifest):
    def stats(key):
        text = manifest[key]["usage"] or ""
        return {k: int(v) for k, v in (line.split() for line in text.splitlines())}

    start = stats("before_trials")
    end = stats("after_trials")
    quota = manifest["before_trials"]["quota"]
    if not quota or not all(key in start and key in end for key in ("nr_periods", "nr_throttled", "throttled_usec")):
        return "Cgroup CPU counters were unavailable."
    limit, period = quota.split()
    effective = "unlimited" if limit == "max" else f"{int(limit) / int(period):g} cores"
    return (
        f"The CPU quota was {effective}. The shared cgroup was throttled in "
        f"{end['nr_throttled'] - start['nr_throttled']:,} of {end['nr_periods'] - start['nr_periods']:,} "
        f"accounting periods, for {1e-6 * (end['throttled_usec'] - start['throttled_usec']):.3f} s "
        "of aggregate throttling. This includes concurrent activity."
    )


def render(out):
    """Verify archived hashes and regenerate both plots, summary and report."""
    info = json.loads((out / "manifest.json").read_text())
    for name, expected in info["files"].items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed trial records in {name}")
    rows = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    counts = info["counts"]
    workers = list(range(1, len(info["worker_cpus"]) + 1))
    if len(rows) != len(counts) * len(workers) * (info["reps"] + info["warmups"]):
        raise ValueError("Incomplete trial series")
    measured = {}
    for row in rows:
        case = int(row["case_id"].split("-")[-1])
        if row["status"] != "OK" or row["digest"] != info["serial_digests"][counts.index(case)]:
            raise ValueError("A trial did not match its reference")
        if row["phase"] == "measured":
            measured[case, row["workers"], row["repetition"]] = row
    samples = np.asarray(
        [[[measured[n, k, rep]["ms"] for rep in range(info["reps"])] for k in workers] for n in counts]
    )
    medians = np.median(samples, axis=-1)
    speed = medians[:, :1] / medians
    mean = np.exp(np.log(speed).mean(axis=0))
    middle = np.median(speed[:, -1])
    selected = min(range(len(counts)), key=lambda i: (abs(speed[i, -1] - middle), counts[i]))
    n, k = counts[selected], workers[-1]
    rep = int(np.argmin(abs(samples[selected, -1] - medians[selected, -1])))
    sample = measured[n, k, rep]
    with gzip.open(out / "events.jsonl.gz", "rt") as records:
        chosen = next(
            item
            for item in map(json.loads, records)
            if (item["case_id"], item["workers"], item["repetition"]) == (sample["case_id"], k, rep)
        )
    events = chosen["events"]
    _plot(out, counts, workers, speed, mean, sample, events)
    summary = {
        "counts": counts,
        "workers": workers,
        "median_ms": medians.tolist(),
        "quartiles_ms": np.quantile(samples, [0.25, 0.75], axis=-1).tolist(),
        "speedup": speed.tolist(),
        "geomean": mean.tolist(),
        "timeline_sample": sample,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    heading = " | ".join(f"n = {value}" for value in counts)
    table = [f"| Workers | {heading} | Geometric mean |", "| ---: " * (len(counts) + 2) + "|"]
    for worker, ratios, aggregate in zip(workers, speed.T, mean, strict=True):
        values = " | ".join(f"{x:.2f}×" for x in ratios)
        table.append(f"| {worker} | {values} | {aggregate:.2f}× |")
    fastest = int(np.argmax(mean))
    fill = f"{sample['fill_ms']:.2f} ms" if sample["fill_ms"] is not None else "unreached during this trial"
    merge_ms = (events[-1][5] - events[-1][4]) / 1e6
    cpu = next(iter(info["topology"].values()), {}).get("model name", "unreported CPU")
    command = (
        "CUDA_VISIBLE_DEVICES='' uv run python -m bench.subtrees --out runs/subtrees "
        f"--workers {k} --counts {' '.join(map(str, counts))} --warmups {info['warmups']} --reps {info['reps']}"
    )
    if info["nice"]:
        command = command.replace("uv run", f"nice -n {info['nice']} uv run")
    report = f"""# Figure 18 · CPU subtree scheduling

Each trial computes **one intersection**. Every active process can subdivide a node and classify a leaf. The best geometric mean was **{mean[fastest]:.2f}× with {workers[fastest]} workers**. The baseline is one worker in this scheduler. This process experiment uses integer crossed beams reconstructed from Figure 24 and answers a different hardware question from the paper's i9-9900K run.

![Speedup across process counts](speedup.png)

{chr(10).join(table)}

Each entry divides the one-worker median by the median for that worker count. There were {info["warmups"]} warmups and {info["reps"]} measured trials per cell. The shaded range spans the individual cases. [Quartiles and medians](summary.json) give repetition dispersion. Each input contains 24n triangles and produces n² unit cubes.

## Worker activity

![Subdivision and leaf activity across workers](timeline.png)

The timeline shows n = {n}, repetition {rep}, chosen by proximity to the median speedup across cases at {k} workers and then to the median elapsed time for that case. Smaller beam counts and earlier repetitions break ties. The last worker's first task was {fill}. The merge took {merge_ms:.2f} ms. Workers spent {sample["idle_fraction"]:.1%} of available time outside recorded tasks, including messaging, waits and publication. Intervals are wall times and include preemption. The coordinator row shows the final merge only.

The [scheduler](../../bench/subtrees.py) gives the root to one worker. Each split reserves shared space for immutable children. The worker continues with the left child and queues the right child through the coordinator. A split adds one outstanding task and completion removes one. Stable binary tree IDs index each split plane. A Warp kernel remaps signed edge references to those IDs, then publication in breadth-first order retires unused slots. The depth cap is {info["config"]["max_depth"]} and the frontier replication bound is {info["config"]["max_replication"]}. At that depth the bound cannot change the tree. Exhaustion of the {info["queue_bytes"] // (1 << 20)} MiB shared arena aborts the trial.

All {len(rows):,} executions matched the complete packed buffers of the serial Warp solver by SHA-256. The [independent rational check](../../tests/analytic.py) tested each reference against all unit cubes, including orientation, winding pairs, closure, area and volume. Every trial separately checked structural validity, closure, task ancestry and left-child retention.

## Timing and reproduction

The clock includes root creation, shared-memory copies, queueing, subdivision, leaf work, transfer of leaf results through pipes and deterministic publication. Initialization, process startup, input binding, verification and plotting are outside the clock. Workers used {cpu} with logical CPUs assigned in physical-core-first order. The coordinator was separate. {_quota(info)} The [manifest](manifest.json) records affinity, clock snapshots, source hashes and settings.

[Raw trials](raw.jsonl) · [Compressed events](events.jsonl.gz) · [Summary](summary.json)

From the repository root on Linux, use a fresh output directory for the sweep. The second command regenerates the report and both plots from the recorded trials.

```bash
{command}
CUDA_VISIBLE_DEVICES='' uv run python -m bench.subtrees --out runs/subtrees --render
```
"""
    (out / "README.md").write_text(report)
