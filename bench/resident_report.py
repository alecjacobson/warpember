"""Produce a joined case table and plot from verified CUDA and reference campaigns."""

import csv
import json

import numpy as np

from tests.oracle import require

from .recover import REPO
from .resident_time import _metrics, _records

EVIDENCE = REPO / "evidence"
OUT = EVIDENCE / "resident-time"


def chart(population, historical, path):
    """Plot all per-case medians over one common logarithmic time axis."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "warpember", "font.size": 10})
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.084, right=0.968, bottom=0.177, top=0.791)
    ink = "#172439"
    muted = "#435366"
    fig.text(0.036, 0.924, "Time to compute a mesh difference", size=16, weight="bold", color=ink)
    fig.text(
        0.036,
        0.865,
        f"{len(population):,} strict successes   /   7 trials per interval   /   one pair per launch",
        color=muted,
        size=11,
    )
    ax.set_xscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8e1e7", linewidth=0.75)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#becbd7")
    ax.tick_params(length=0, pad=9, colors=muted)
    ax.set_ylim(-0.015, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlim(0.1, 10000)
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("Median time per pair in milliseconds  ·  log scale", labelpad=11, color=muted)
    ax.axvline(historical, color="#778194", linewidth=1.1, ls="--")
    ax.text(historical * 1.09, 0.12, f"Paper CPU\n{historical:g} ms\ngeomean", fontsize=9, color=muted)
    for name, field, color, offset in [
        ("Resident CUDA", "resident_ms", "#007c72", (-12, -4)),
        ("Fresh call", "fresh_ms", "#a25300", (14, -5)),
        ("Earlier CUDA", "previous_ms", "#5853a7", (19, -4)),
    ]:
        times = np.sort(np.array([r[field] for r in population]))
        frac = np.arange(1, len(times) + 1) / len(times)
        ax.step(times, frac, where="post", color=color, lw=2.2)
        gm = np.exp(np.mean(np.log(times)))
        mid = int(len(times) * 0.52)
        ax.annotate(
            f"{name}\n{gm:.3g} ms",
            (times[mid], frac[mid]),
            xytext=offset,
            textcoords="offset points",
            ha="right" if offset[0] < 0 else "left",
            va="center",
            color=color,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            weight="bold",
            fontsize=10,
        )
    fig.text(
        0.5,
        0.012,
        "Curves show the share completed by each time. Labels give geometric means. The paper reports a separate CPU experiment.",
        ha="center",
        color=muted,
        fontsize=9,
    )
    fig.savefig(path, metadata={"Date": None})
    if path.suffix == ".svg":
        path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def main():
    """Preserve the strict denominator and report the modified-input control separately."""
    times, _ = _records(OUT, "timings")
    checks, _ = _records(EVIDENCE / "resident-check", "checks")
    with (EVIDENCE / "comparison" / "paired.csv").open() as file:
        source = list(csv.DictReader(file))
    ref = json.loads((REPO / "ember-paper-targets.json").read_bytes())["fig13"]
    target = ref["reported_geomean_ms"]["EMBER"]
    rows = []
    for i, s in enumerate(source):
        t, c = times[i], checks[i]
        require(t["status"] == c["status"] == s["status"] and t["case_id"] == s["case_id"], "Unmatched case")
        row = {k: t[k] for k in ("case_id", "status", "nA", "nB")}
        if t["status"] == "OK":
            m = t["medians"]
            old = float(s["repeated_ms"])
            row.update(
                resident_ms=m["ms"],
                wall_ms=m["wall_ms"],
                fresh_ms=m["end_to_end_ms"],
                previous_ms=old,
                speedup=old / m["ms"],
                rings=c["n"],
                splits=c["stats"]["bsp_splits"],
                levels=c["stats"]["levels"],
                rescues=c["stats"]["rescues"],
                retries=len(t["attempts"]) - 1,
            )
        else:
            row["detail"] = t["detail"]
        rows.append(row)
    require(len(rows) == 1000, "Incomplete reference")
    successful = [r for r in rows if r["status"] == "OK"]
    with (OUT / "pairs.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(successful[0]) + ["detail"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    chart(successful, target, OUT / "latency.svg")
    values = [r["resident_ms"] for r in successful]
    draws = np.random.default_rng(3530181).choice(np.log(values), (2000, len(values)))
    quantiles = np.quantile(np.exp(draws.mean(axis=1)), [0.025, 0.975])
    control = json.loads((OUT / "quarantine.json").read_text())["rows"]
    missing = {r["case_id"] for r in rows if r["status"] == "INVALID_INPUT"}
    require(len(control) == len(missing) and {r["case_id"] for r in control} == missing, "Wrong diagnostic cases")
    require(all(r["overlay"]["residual_events"] == 0 for r in control), "Unverified diagnostic")
    original = sum(r["nA"] + r["nB"] for r in successful)
    metrics = _metrics(values, original)
    stats = {
        "strict_successes": len(values),
        "resident_geomean_ms_interval95": quantiles.tolist(),
        "under_paper_geomean": sum(v < target for v in values),
        "faster_than_previous_cuda": sum(r["speedup"] > 1 for r in successful),
        "paper_geomean_divided_by_resident": target / metrics["geomean_ms"],
        "throughput_divided_by_paper": metrics["triangles_per_second"] / ref["approx_throughput_input_tri_per_s"],
        "slowest": sorted(successful, key=lambda r: r["resident_ms"], reverse=True)[:5],
        "diagnostic_exclusions": sum(r["removed"] for r in control),
        "modified_population_including_residuals": _metrics(
            values + [r["median_ms"] for r in control], original + sum(r["n"] for r in control)
        ),
    }
    (OUT / "comparison.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
