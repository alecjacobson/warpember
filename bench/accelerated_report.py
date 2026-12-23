"""Join paired CUDA measurements, validate the solver revision and graph latency and throughput."""

import csv
import json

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
    latency.text(target * 1.08, 0.60, "CPU mean\n1.6 ms", color=gray, fontsize=9)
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


def main():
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
                index_setup_ms=sum(b["index_ms"]),
                plan_setup_ms=sum(step["setup_ms"] for step in b["attempts"]),
                splits=a["stats"]["bsp_splits"],
            )
        rows.append(row)
    good = [r for r in rows if r["status"] == "OK"]
    require(len(good) == 988 and sum(r["nA"] + r["nB"] for r in good) == 25989970, "Changed denominator")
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
    main()
