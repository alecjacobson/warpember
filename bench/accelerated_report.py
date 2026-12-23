"""Join paired CUDA measurements, validate the solver revision and graph latency and throughput."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from tests.oracle import require

from .recover import REPO, sha
from .resident_time import _records

ROOT = REPO / "evidence"
OUT = ROOT / "accelerated"


def _plot(data, labels, rates, reference):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, ScalarFormatter

    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "warpember", "font.size": 10})
    ink, gray, rule = "#152d41", "#56677c", "#dbe4e9"
    colors = ["#087b67", "#3063a5", "#72539b", "#8796a2"]
    fig, (latency, throughput) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.23, 1]})
    fig.subplots_adjust(left=0.067, right=0.95, bottom=0.21, top=0.76, wspace=0.42)
    fig.text(0.031, 0.90, "CUDA mesh difference on the ordered EMBER pairs", size=17, weight="bold", color=ink)
    fig.text(0.031, 0.832, "988 strict successes    /    25,989,970 input triangles    /    Blackwell MIG", color=gray)
    for ax, title in [(latency, "One pair at a time"), (throughput, "Sustained throughput")]:
        ax.set_title(title, loc="left", color=ink, pad=5, size=12, weight="bold")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=gray)
    latency.set_xscale("log")
    latency.set_xlim(0.05, 5)
    latency.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    latency.xaxis.set_major_formatter(ScalarFormatter())
    latency.tick_params(which="minor", bottom=False)
    latency.set_ylim(0, 1)
    latency.yaxis.set_major_formatter(PercentFormatter(1))
    latency.grid(axis="y", color=rule, linewidth=0.8)
    latency.set_xlabel("Elapsed time per solve (ms, logarithmic scale)", color=gray, labelpad=8)
    for name, key, color in [
        ("Indexed", "indexed_ms", colors[0]),
        ("Rebuilt", "resident_ms", colors[1]),
        ("Earlier graph", "baseline_ms", colors[2]),
    ]:
        x = np.sort([r[key] for r in data])
        latency.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, label=name, lw=2.1)
    target = reference["reported_geomean_ms"]["EMBER"]
    latency.axvline(target, color=gray, ls="--", lw=1.1)
    latency.text(target * 1.08, 0.60, "Paper CPU\n1.6 ms", color=gray, fontsize=9)
    latency.axvline(target / 10, color=gray, ls=":", lw=1)
    latency.text(target / 10 * 0.92, 0.34, "10× goal\n0.16 ms", color=gray, ha="right", fontsize=9)
    latency.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink)
    throughput.set_xlim(0, 1.21 * max(rates))
    throughput.set_yticks(range(len(rates)), labels, color=ink)
    throughput.invert_yaxis()
    throughput.grid(axis="x", color=rule, linewidth=0.8)
    throughput.barh(range(len(rates)), rates, height=0.57, color=["#005045", "#08625a", *colors])
    for i, rate in enumerate(rates):
        throughput.text(rate + 2.5, i, f"{rate:.1f}", va="center", weight="bold", color=ink)
    throughput.set_xlabel("Million input triangles per second", color=gray, labelpad=8)
    fig.text(
        0.031,
        0.031,
        "Left shows the fraction completed by each time. The top two bars overlap independent pairs. "
        "The CPU values come from Figure 13 on different hardware.",
        color=gray,
        fontsize=9,
    )
    path = OUT / "comparison.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def _progress(previous, rows):
    """Pair two ordered runs by row, retaining the rejection and split checks."""
    raw = previous.read_bytes()
    before = list(csv.DictReader(io.StringIO(raw.decode())))
    require(len(before) == len(rows), "Changed population")
    keep = []
    for old, row in zip(before, rows, strict=True):
        for key in ("case_id", "nA", "nB", "status"):
            require(old[key] == str(row[key]), f"Changed {key} at {row['case_id']}")
        if row["status"] == "OK":
            require(int(old["splits"]) == row["splits"], f"Changed subdivision at {row['case_id']}")
            keep.append((old, row))
    summary = {"previous_csv_sha256": sha(raw), "accepted": len(keep), "rejected": len(rows) - len(keep)}
    for key in ("resident_ms", "replace_ms", "indexed_ms"):
        ratio = np.array([float(old[key]) / row[key] for old, row in keep])
        require(np.all(np.isfinite(ratio) & (ratio > 0)), "Invalid timing ratio")
        draws = np.random.default_rng(3530181).choice(np.log(ratio), (2000, len(ratio))).mean(axis=1)
        summary[key] = {
            "geometric_speedup": float(np.exp(np.log(ratio).mean())),
            "paired_interval95": np.exp(np.quantile(draws, [0.025, 0.975])).tolist(),
            "faster": int((ratio > 1).sum()),
            "slower": int((ratio < 1).sum()),
            "slowest_relative_case": keep[int(ratio.argmin())][1]["case_id"],
            "max_new_over_old": float(1 / ratio.min()),
        }
    (OUT / "progress.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main(previous=None):
    """Reproduce the per-pair CSV and comparison from audited raw measurements."""
    reference = json.loads((REPO / "ember-paper-targets.json").read_bytes())["fig13"]
    current, _ = _records(OUT, "timings")
    indexed, _ = _records(ROOT / "prepared", "timings")
    distinct, _ = _records(ROOT / "distinct", "timings")
    single = json.loads((ROOT / "distinct/summary.json").read_bytes())
    require(
        single["slots"] == 1
        and single["group_intermediates_overwritten"] == 0
        and single["all_groups_amortized"]["ms"]["calls"] == 988,
        "Expected a single pass with no overwritten outputs",
    )
    baseline, _ = _records(ROOT / "resident-time", "timings")
    for root in (OUT, ROOT / "prepared", ROOT / "distinct"):
        for path in root.glob("b*/manifest.json"):
            manifest = json.loads(path.read_bytes())
            for name, digest in manifest["sources"].items():
                require(sha((REPO / name).read_bytes()) == digest, f"Different benchmark source {name}")
    rows = []
    for i in range(1000):
        a, b, c = current[i], indexed[i], baseline[i]
        row = {k: a[k] for k in ("case_id", "nA", "nB", "status")}
        require(all(a[k] == b[k] == c[k] == distinct[i][k] for k in row), f"Changed case {i}")
        if row["status"] == "OK":
            require(a["digest"] == b["digest"] == c["digests"][0] == distinct[i]["digest"], f"Changed exact output {i}")
            row.update(
                baseline_ms=c["medians"]["ms"],
                resident_ms=a["medians"]["resident_ms"],
                replace_ms=a["medians"]["replace_ms"],
                indexed_ms=b["medians"]["ms"],
                indexed_wall_ms=b["medians"]["wall_ms"],
                levels=a["stats"]["levels"],
                refined=a["stats"]["refined"],
                rescues=a["stats"]["rescues"],
                index_setup_ms=sum(b["index_ms"]),
                plan_setup_ms=sum(step["setup_ms"] for step in b["attempts"]),
                splits=a["stats"]["bsp_splits"],
            )
        rows.append(row)
    good = [r for r in rows if r["status"] == "OK"]
    require(len(good) == 988 and sum(r["nA"] + r["nB"] for r in good) == 25989970, "Changed denominator")
    if previous is not None:
        _progress(previous, rows)
    # Combine the separately measured setup and synchronized worker time
    # per pair before taking the mean. These are modeled reuse costs.
    setup = np.array([r["index_setup_ms"] + r["plan_setup_ms"] for r in good])
    wall = np.array([r["indexed_wall_ms"] for r in good])
    reuse = {
        "scope": "After import, two index builds and one plan capture amortized over synchronized launches",
        "estimated_geomean_ms": {
            count: float(np.exp(np.log(wall + setup / count).mean())) for count in (1, 2, 4, 8, 16, 32, 64, 128)
        },
        "measured_warm_geomean_ms": float(np.exp(np.log(wall).mean())),
    }
    (OUT / "reuse.json").write_text(json.dumps(reuse, indent=2, allow_nan=False) + "\n")
    with (OUT / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(good[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    prepared = json.loads((ROOT / "prepared/summary.json").read_bytes())
    dynamic = json.loads((OUT / "summary.json").read_bytes())
    rates = [
        single["all_groups_amortized"]["ms"]["triangles_per_second"],
        prepared["all_groups_amortized"]["ms"]["triangles_per_second"],
        prepared["isolated_latency"]["ms"]["triangles_per_second"],
        dynamic["resident_ms"]["triangles_per_second"],
        dynamic["resident_ms"]["archive"]["triangles_per_second"],
        reference["approx_throughput_input_tri_per_s"],
    ]
    _plot(
        good,
        ["Single pass", "Repeated batch", "Indexed", "Rebuilt", "Earlier graph", "Paper CPU"],
        np.array(rates) / 1e6,
        reference,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Compare with the pairs.csv of a prior solver revision")
    main(parser.parse_args().previous)
