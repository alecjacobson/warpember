"""Regenerate a per-figure evidence ledger from immutable JSONL experiment records."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE = "#067075"
GRAY = "#6b7490"
TITLES = [
    "Pipeline",
    "Homogeneous queries",
    "Nested shells",
    "Reference propagation",
    "One leaf",
    "Splitter",
    "Finite cuts",
    "Coplanar priority",
    "Plane exchange",
    "Slivers",
    "Certified shortcuts",
    "Pruning",
    "Pair latency",
    "Iterated milling",
    "Representative pair",
    "Cost by stage",
    "Ablations",
    "Parallel scaling",
    "Ten models",
    "Textures",
    "Four layers",
    "Dense grid",
    "Degeneracies",
    "Beam intersections",
    "Coincident caps",
    "Native tessellation",
]
VARIANTS = ["all", "variance", "no_shortcuts", "no_fast_trace", "no_prune", "median", "midpoint", "finite", "shifted"]
SUBDIVISION = ("reference_ms", "choose_ms", "split_ms")
LEAF = ("classify_ms", "bsp_ms", "emit_ms")


def selection(spec):
    chosen = set()
    for token in spec.split(","):
        edges = token.split("-")
        if len(edges) > 2 or not 1 <= int(edges[0]) <= int(edges[-1]) <= 26:
            raise ValueError("Use comma-separated figure numbers or ranges in 1..26")
        chosen.update(range(int(edges[0]), int(edges[-1]) + 1))
    return sorted(chosen)


def read_logs(inputs):
    """Preserve evidence for errors and partial jobs, including runs with no successful timings."""
    records = []
    sources = []
    paths = []
    for item in inputs:
        path = Path(item)
        paths.extend(sorted(path.rglob("raw.jsonl")) if path.is_dir() else [path])
        if path.is_dir():
            paths.extend(sorted(path.rglob("measured-*/steps.jsonl")))
    locations = dict.fromkeys(p.resolve() for p in paths)
    repeated = {
        path.parents[3]
        for path in locations
        if path.name == "steps.jsonl" and path.parents[2].name == "milling-repeated"
    }
    for path in locations:
        if path.parent.parent in repeated and path.parent.name in {"milling", "milling-cpu", "milling-cuda"}:
            continue
        if path.parent.name == "milling" and (path.parent.parent / "milling-cpu" / "raw.jsonl").resolve() in locations:
            continue
        data = path.read_bytes()
        relative = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path.name
        sources.append({"file": str(relative), "sha256": hashlib.sha256(data).hexdigest()})
        for line in data.splitlines():
            if line.strip():
                row = json.loads(line)
                if path.name == "steps.jsonl" and row.get("suite") == "milling":
                    phase, rep = path.parent.name.rsplit("-", 1)
                    row.update(phase=phase, repetition=int(rep) - 1, reps=7)
                row["_artifacts"] = [path.parent / row[key] for key in ("render", "timeline") if row.get(key)]
                # Public evidence for these mixed-license composites is
                # numeric. A user-generated run elsewhere may link the PNG.
                if path.is_relative_to(ROOT / "bench/evidence") and row.get("case_id") in {
                    "fig15-1",
                    "fig19-6",
                    "fig26-2",
                }:
                    row["_artifacts"] = [path]
                records.append(row)
    return records, sources


def milling_series(records):
    """Check each repeated tool and workpiece before plotting per-step medians."""
    samples = defaultdict(list)
    for row in records:
        if row.get("suite") == "milling" and successfully_measured(row):
            samples[row["device"], row["step"]].append(row)
    groups = defaultdict(list)
    for (device, step), batch in sorted(samples.items()):
        reps = batch[0].get("reps", 1)
        if sorted(row.get("repetition", 0) for row in batch) != list(range(reps)):
            raise ValueError(f"Missing or overlapping milling samples at {device} step {step}")
        for field in ("digest", "tool_hash", "stock_hash"):
            if len({r[field] for r in batch}) != 1:
                raise ValueError(f"Changed {field} at {device} step {step}")
        groups[device, f"×{reps}"].append((step + 1, float(np.median([r["ms"] for r in batch]))))
    return groups


def successfully_measured(row):
    return row.get("status") == "OK" and row.get("phase", "measured") == "measured" and row.get("ms", 0) > 0


def stage_times(row):
    """Retain all disjoint ranges and signed residuals for a single repetition."""
    times = {key: row["stats"].get(key, 0.0) for key in SUBDIVISION + LEAF}
    times["subdivision_ms"] = sub = sum(times[key] for key in SUBDIVISION)
    times["leaf_ms"] = leaf = sum(times[key] for key in LEAF)
    times["residual_ms"] = row["ms"] - sub - leaf
    return {
        "repetition": row["repetition"],
        "total_ms": row["ms"],
        "ranges_ms": times,
        "of_total_percent": {key: value * 100 / row["ms"] for key, value in times.items()},
        "within_stage_percent": {
            key: times[key] * 100 / stage
            for keys, stage in ((SUBDIVISION, sub), (LEAF, leaf))
            for key in keys
            if stage > 0
        },
    }


def series(records):
    """Compute one median per case. Exclude failed or interrupted timing sequences from aggregates."""
    groups = defaultdict(list)
    failed = set()
    for row in records:
        if row.get("suite") != "pairs":
            continue
        kind = f"{row['input']} ×{row.get('reps', 1)}"
        key = (row["device"], kind, row["variant"], row["case_id"])
        if row.get("status") != "OK":
            failed.add(key)
        elif successfully_measured(row):
            groups[key].append(row)
    results = defaultdict(dict)
    for key, samples in groups.items():
        device, kind, variant, case = key
        if key in failed:
            continue
        if len({r["snapped_hash"] for r in samples}) > 1 or len({r["digest"] for r in samples}) > 1:
            raise ValueError(f"Incompatible repeated outputs for {key}")
        reps = sorted(r["repetition"] for r in samples)
        if len(set(reps)) != len(reps):
            raise ValueError(f"Overlapping runs for {key}")
        if reps != list(range(samples[0].get("reps", len(samples)))):
            continue
        results[(device, kind, variant)][case] = dict(
            samples[0],
            ms=float(np.median([r["ms"] for r in samples])),
            end_to_end_ms=float(np.median([r["end_to_end_ms"] for r in samples])),
            profiles=[stage_times(r) for r in samples] if variant == "profile" else [],
        )
    return results


def paired(values, baseline):
    """Bootstrap geometric-mean time ratios on matched case IDs only."""
    keys = sorted(set(values) & set(baseline))
    if not keys:
        return None
    for k in keys:
        if values[k].get("snapped_hash") != baseline[k].get("snapped_hash"):
            raise ValueError(f"Matched pair {k} used different snapped inputs")
    logs = np.log([values[k]["ms"] / baseline[k]["ms"] for k in keys])
    rng = np.random.default_rng(3530181)
    draws = np.exp(rng.choice(logs, (2000, len(keys))).mean(axis=1))
    return {
        "n": len(keys),
        "ratio": float(np.exp(logs.mean())),
        "interval95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "paired_slowdown_percent": dict(zip(keys, (100 * np.expm1(logs)).tolist())),
    }


def summarize(results):
    summary = {}
    for (device, kind, variant), items in sorted(results.items()):
        stats = {"cases": len(items), "denominator": 1000}
        for key in ("ms", "end_to_end_ms"):
            times = np.asarray([v[key] for v in items.values()])
            stats[key] = {
                "geomean": float(np.exp(np.log(times).mean())),
                "p50": float(np.median(times)),
                "p95": float(np.quantile(times, 0.95)),
                "triangles_per_second": float(1000 * sum(v["nA"] + v["nB"] for v in items.values()) / times.sum()),
            }
        base = "T25" if variant.startswith("T") else "block128" if variant.startswith("block") else "all"
        if variant != base:
            stats[f"paired_to_{base}"] = paired(items, results.get((device, kind, base), {}))
        if variant == "profile":
            stats["stage_timings"] = {key: r["profiles"] for key, r in items.items()}
        counters = ("leaf_faces", "leaves", "pair_attempts", "bsp_splits", "direct_faces", "pruned", "retries")
        if all("stats" in r for r in items.values()):
            stats["work_totals"] = {
                key: sum(r["stats"][key] for r in items.values())
                for key in counters
                if all(key in r["stats"] for r in items.values())
            }
            stats["peak_observed_bytes"] = max(r["stats"]["peak_bytes"] for r in items.values())
            if variant.startswith(("T", "block")) or variant in VARIANTS[1:]:
                stats["case_work"] = {
                    key: {
                        field: v
                        for field, v in r["stats"].items()
                        if field in counters + ("peak_bytes", "scratch_bytes", "frontiers")
                    }
                    for key, r in items.items()
                }
        summary[f"{device}/{kind}/{variant}"] = stats
    return summary


def batch_summary(records):
    """Report a complete, fixed amount of resident work separately from pair latency."""
    groups = defaultdict(list)
    verified = {}
    for r in records:
        if r.get("suite") == "batch":
            key = (r["device"], r["input"], tuple(r["workload"]), r["reps"], r["batch_size"])
            groups[key].append(r)
    output = []
    for (device, kind, workload, reps, size), all_rows in sorted(groups.items()):
        rows = [r for r in all_rows if successfully_measured(r)]
        if any(r["status"] != "OK" for r in all_rows) or sorted(r["repetition"] for r in rows) != list(range(reps)):
            continue
        for row in rows:
            items = [c for batch in row["batches"] for c in batch["cases"]]
            if [c["case_id"] for c in items] != [f"pair-{i:04}" for i in workload]:
                raise ValueError("Incomplete or reordered resident batch")
            if any(len(batch["cases"]) != size for batch in row["batches"]):
                raise ValueError("Incorrect batch size")
            for c in items:
                key = (device, kind, c["case_id"])
                if verified.setdefault(key, c["digest"]) != c["digest"]:
                    raise ValueError(f"Inconsistent resident batch result for {key}")
        times = [r["ms"] for r in rows]
        high = [b["process_pool_high_bytes"] for r in rows for b in r["batches"] if b["process_pool_high_bytes"]]
        output.append(
            {
                "device": device,
                "input": kind,
                "workload": list(workload),
                "reps": reps,
                "batch_size": size,
                "triangles": rows[0]["triangles"],
                "median_ms": float(np.median(times)),
                "p95_ms": float(np.quantile(times, 0.95)),
                "triangles_per_second": float(1000 * rows[0]["triangles"] / np.median(times)),
                "observed_live_peak_bytes": max(r["observed_live_peak_bytes"] for r in rows),
                "process_pool_high_bytes": max(high, default=None),
            }
        )
    return output


def horizontal(axis, labels, reference, values, unit):
    for i, label in enumerate(labels):
        if i < len(reference):
            mid, left, right = reference[i]
            axis.hlines(i, left, right, lw=8, color=GRAY, alpha=0.34)
            axis.plot(mid, i, "|", color=GRAY, ms=14, mew=2)
        if values.get(label):
            sample = values[label]
            y = i + 0.23
            axis.scatter(sample, np.full(len(sample), y), s=12, alpha=0.5, c=BLUE)
            axis.plot(np.median(sample), y, "D", ms=6, c=BLUE)
    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    axis.set_xlabel(unit)


def block_plot(results, output):
    """Keep CUDA throughput and queue sizes on separate axes from process scaling."""
    groups = defaultdict(dict)
    for (device, kind, variant), cases in results.items():
        if variant.startswith("block"):
            for case, row in cases.items():
                groups[device, kind, case][int(variant[5:])] = row
    if not groups:
        return []
    fig, (times, faces, nodes) = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    fig.suptitle("Figure 18    CUDA block sizes and frontier sizes", fontsize=15, fontweight="bold")
    for (device, kind, name), rows in sorted(groups.items()):
        xs = sorted(rows)
        line = times.plot(xs, [rows[k]["ms"] for k in xs], "o-", label=f"{name} · {device} {kind}")[0]
        if 128 in rows:
            levels = np.array(rows[128]["stats"]["frontiers"])
            faces.plot(levels[:, 1], "o-", ms=3, color=line.get_color())
            nodes.plot(levels[:, 0], "o-", ms=3, color=line.get_color())
    times.set(xlabel="Threads per block", ylabel="Resident median (ms)", xticks=[64, 128, 256])
    times.legend(fontsize=8)
    for ax, ylabel in ((faces, "Input faces at level"), (nodes, "Active nodes at level")):
        ax.set(xlabel="Tree depth · 128 threads per block", ylabel=ylabel, yscale="log")
    for ax in (times, faces, nodes):
        ax.grid(True, axis="y", alpha=0.22)
    fig.savefig(output / "18-cuda.png", dpi=130)
    plt.close(fig)
    return ["18-cuda.png"]


def plot(index, refs, records, results, output):
    """Render comparison marks without assigning invented samples to the paper."""
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    title = f"Figure {index}    {TITLES[index - 1]}" if index != "threshold" else "Terminal face threshold"
    ax.set_title(title, loc="left", fontsize=16, pad=18, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.2)
    note = "Gray marks reproduce historical CPU references. Warp samples use separate hardware."
    if index == 13:
        paper = refs["fig13"]["reported_geomean_ms"]
        names = [s.replace("Float Mesh Arrangements (resolution only)", "Float Arr. (partial)") for s in paper]
        ax.scatter(range(len(names)), list(paper.values()), s=50, c=GRAY)
        for (device, kind, variant), cases in sorted(results.items()):
            if variant != "all":
                continue
            n = len(names)
            samples = [r["ms"] for r in cases.values()]
            if len(set(samples)) > 1:
                parts = ax.violinplot(np.log10(samples), positions=[n], showextrema=False)
                for body in parts["bodies"]:
                    for path in body.get_paths():
                        path.vertices[:, 1] = 10 ** path.vertices[:, 1]
                    body.set_facecolor(BLUE)
                ax.scatter(
                    n + np.random.default_rng(42).uniform(-0.18, 0.18, len(samples)),
                    samples,
                    color=BLUE,
                    s=8,
                    alpha=0.5,
                )
            ax.scatter(n, np.exp(np.log(samples).mean()), marker="D", s=64, c=BLUE, edgecolors="white", zorder=3)
            names.append(f"Warp {device} {kind} ({len(cases)}/1000)")
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right")
        ax.set_ylabel("Resident time (ms), geometric mean")
    elif index == 14:
        for name, points in refs["fig14"]["digitized"].items():
            if name == "Float Mesh Arrangements":
                name += " (partial)"
            ax.scatter(*zip(*points), s=7, alpha=0.7, label=name)
        for key, items in milling_series(records).items():
            ax.scatter(
                *zip(*sorted(items)),
                label="Warp " + " ".join(key),
                s=14,
                color=BLUE if key[0] == "cpu" else "#b0204c",
                marker="x" if key[0] == "cpu" else "+",
            )
        ax.set_yscale("log")
        ax.set_xlabel("Published plot coordinate (Warp step + 1)")
        ax.set_ylabel("Time (ms)")
        ax.legend(fontsize=7, ncol=2)
        note = "Historical points are digitized marks. Missing values remain blank."
    elif index in (16, 17):
        marks = refs[f"fig{index}"]["digitized"]
        labels = list(marks)
        values = defaultdict(list)
        if index == 16:
            labels += ["emission", "timer residual"]
            keys = [*SUBDIVISION, "subdivision_ms", "leaf_ms", *LEAF, "residual_ms"]
            for (_, _, variant), cases in results.items():
                if variant != "profile":
                    continue
                for r in cases.values():
                    for label, key in zip(labels, keys, strict=True):
                        values[label].append(np.median([s["of_total_percent"][key] for s in r["profiles"]]))
            unit = "Share of resident time (%)"
        else:
            labels += ["literal median", "midpoint", "finite paths", "finite shifted only"]
            for (device, kind, variant), cases in results.items():
                if variant not in VARIANTS:
                    continue
                changed = set().union(*(set(results.get((device, kind, v), {})) for v in VARIANTS[1:]))
                matched = changed & set(results.get((device, kind, "all"), {}))
                values[labels[VARIANTS.index(variant)]].extend(cases[i]["ms"] for i in sorted(matched & set(cases)))
            unit = "Resident time (ms)"
        horizontal(ax, labels, list(marks.values()), values, unit)
        note = "Published central marks and boxes in gray. Warp samples and medians in teal."
        if index == 17:
            limits = ax.get_xlim()
            ax.set_xlim(0, 10)
            fig.text(0.02, -0.03, note, fontsize=8)
            fig.savefig(output / "17-crop.png", dpi=130, bbox_inches="tight", pad_inches=0.25)
            fig.texts[-1].remove()
            ax.set_xlim(0, limits[1] * 1.3)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlabel("Resident time (ms) · logarithmic above 1 ms")
    elif index in (18, "threshold"):
        threshold = index == "threshold"
        points = refs["section4_5_3" if threshold else "fig18a"]["digitized"]
        x, y, lo, hi = zip(*points)
        ax.fill_between(x, lo, hi, color=GRAY, alpha=0.20)
        ax.plot(x, y, "o-", ms=3, color=GRAY, label="Published CPU")
        if threshold:
            for device, kind in sorted({(d, k) for d, k, v in results if v.startswith("T")}):
                points = []
                for (d, k, v), items in results.items():
                    if (d, k) == (device, kind) and v.startswith("T"):
                        ratios = paired(items, results.get((d, k, "T25"), {}))
                        if ratios:
                            points.append((int(v[1:]), 100 * (ratios["ratio"] - 1)))
                if points:
                    ax.plot(*zip(*sorted(points)), "o-", ms=3, label=f"Warp {device} {kind}")
        else:
            timings = defaultdict(lambda: defaultdict(list))
            scheduler = "subtrees" if any(row.get("suite") == "subtrees" for row in records) else "scaling"
            label = "Queued subtrees" if scheduler == "subtrees" else "Parallel leaves"
            for row in records:
                if row.get("suite") == scheduler and successfully_measured(row):
                    timings[row["case_id"]][row["workers"]].append(row["ms"])
            for name, series_by_worker in timings.items():
                if 1 in series_by_worker:
                    base = np.median(series_by_worker[1])
                    points = sorted((k, base / np.median(v)) for k, v in series_by_worker.items())
                    ax.plot(*zip(*points), "o-", ms=3, label=f"{label} ({name})")
        ax.set_xlabel("Leaf face count ≤ T" if threshold else "Workers (published threads or Warp processes)")
        ax.set_ylabel("Slowdown from T = 25 (%)" if threshold else "Speedup (×)")
        ax.legend()
        note = "The published envelope has no stated statistical interpretation."
    else:
        plt.close(fig)
        return None
    fig.text(0.02, -0.03, note, fontsize=8, color="#42485c")
    name = f"{index}.png"
    fig.savefig(output / name, dpi=130, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return name


def assigned(row, index):
    if row.get("suite") == "pairs":
        v = row.get("variant")
        return (
            (index == 13 and v == "all")
            or (index == 16 and v == "profile")
            or (index == 17 and v in VARIANTS and row.get("ablation"))
            or (index == 18 and v.startswith("block"))
            or (index == "threshold" and v.startswith("T"))
        )
    return row.get("figure") == index or (row.get("suite") == "milling" and index == 14)


def reproduce(figures="1-26", include_threshold=False, inputs=(), out="runs/figures"):
    """Keep source fidelity, geometry status and timing evidence separate."""
    selected = selection(figures)
    if include_threshold:
        selected.append("threshold")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    refs = json.loads((ROOT / "ember-paper-targets.json").read_text())
    records, sources = read_logs(inputs)
    results = series(records)
    matched = {
        (r["device"], r["input"], r["reps"], r["case_id"])
        for r in records
        if r.get("suite") == "pairs" and r["variant"] in VARIANTS[1:]
    }
    for r in records:
        if r.get("suite") == "pairs":
            r["ablation"] = (r["device"], r["input"], r["reps"], r["case_id"]) in matched
    rows = []
    md = [
        "# EMBER evidence ledger",
        "",
        (
            "The [machine-readable ledger](ledger.json) includes source hashes, timing intervals and every failed attempt. "
            "Historical marks are CPU reference values. The Warp trials use reconstructed inputs or conventions."
        ),
        "",
        (
            "Counts include repeated trials. Geometry fixtures have no timed samples. "
            "Each input that fails on multiple runs contributes a failure in each series."
        ),
        "",
        "| Figure | Topic | Input | Geometry | Measured samples | Failures | Artifact |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for index in selected:
        assigned_records = [r for r in records if assigned(r, index)]
        measured = [r for r in assigned_records if successfully_measured(r)]
        failures = Counter(r["status"] for r in assigned_records if r["status"] != "OK")
        fidelity = sorted({r.get("fidelity", "unspecified") for r in assigned_records})
        checks = sorted(
            {
                r.get("geometry", "unverified")
                for r in assigned_records
                if r.get("status") == "OK" and r.get("phase", "measured") in {"measured", "check"}
            }
        )
        scopes = sorted({r.get("scope", "resident") for r in measured})
        if not checks and any(r.get("status") == "OK" and r.get("phase") == "preflight" for r in assigned_records):
            checks = ["import only"]
        artifact = plot(index, refs, records, results, out)
        renders = sorted(
            {os.path.relpath(file, out) for r in assigned_records for file in r["_artifacts"] if file.is_file()}
        )
        if index == 14 and any(r.get("reps") == 7 for r in measured):
            for directory in inputs:
                base = Path(directory) / "milling-repeated"
                if (base / "medians.png").is_file():
                    renders.append(os.path.relpath(base / "medians.png", out))
        if any(Path(folder).resolve() == ROOT / "evidence" for folder in inputs):
            guide = {
                13: "comparison",
                14: "milling",
                16: "policy",
                17: "policy",
                18: "subtrees",
                "threshold": "policy",
            }.get(index)
            if guide:
                document = ROOT / "evidence" / guide / "README.md"
                if document.exists():
                    renders.append(os.path.relpath(document, out))
        files = ([artifact] if artifact else []) + (["17-crop.png"] if index == 17 else []) + renders
        if index == 18:
            files.extend(block_plot(results, out))
        name = TITLES[index - 1] if index != "threshold" else "Threshold sweep"
        rows.append(
            {
                "figure": index,
                "name": name,
                "inputs": fidelity,
                "geometry": checks,
                "samples": len(measured),
                "timing_scopes": scopes,
                "devices": sorted({r.get("device", "unknown") for r in measured}),
                "cases": len({r.get("case_id", r.get("step")) for r in measured}),
                "failures": dict(failures),
                "artifacts": files,
            }
        )
        links = []
        for file in files:
            path = Path(file)
            label = path.parent.name if path.name == "raw.jsonl" else path.stem
            if path.suffix == ".png" and "cuda" in path.parent.name:
                label += " GPU"
            if path.parent.name.endswith("-fused"):
                label += " fused"
            if path.name == "README.md":
                label = path.parent.name + " report"
            if path.stem in ("timeline", "speedup"):
                label += f" ({path.parent.name})"
            links.append(f"[{label}]({file})")
        links = ", ".join(links)
        failure_count = str(sum(failures.values()))
        if index == 13 and failures:
            unique = {r["case_id"] for r in assigned_records if r["status"] != "OK"}
            failure_count += f" ({len(unique)} cases)"
        md.append(
            f"| {index} | {name} | {', '.join(fidelity) or 'pending'} | {', '.join(checks) or 'pending'} | "
            f"{len(measured)} | {failure_count} | {links or '—'} |"
        )
    timing = summarize(results)
    if 13 in selected and any(key.endswith("/all") for key in timing):
        md.extend(
            [
                "",
                "## Pair latency",
                "",
                "Each series uses the per-case median over the indicated repetitions. Only successful cases with complete timings enter these statistics.",
                "",
                "| Device, input and reps | Cases | Scope | Geometric mean ms | p50 ms | p95 ms | Input triangles/s |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, item in timing.items():
            if not key.endswith("/all"):
                continue
            for field, scope in (("ms", "Resident"), ("end_to_end_ms", "End to end")):
                v = item[field]
                md.append(
                    f"| {key[:-4]} | {item['cases']}/1000 | {scope} | {v['geomean']:.2f} | {v['p50']:.2f} | "
                    f"{v['p95']:.2f} | {v['triangles_per_second']:,.0f} |"
                )
    batches = batch_summary(records)
    if batches:
        md.extend(
            [
                "",
                "## Resident batch throughput",
                "",
                (
                    "Each sample solves the same ordered rows in serial batches. Inputs and outputs stay resident for each "
                    "batch. Timings exclude transfer and verification. The latency distributions above exclude these samples."
                ),
                "",
                "| Device | Pair rows | Batch | Reps | Median ms | Input triangles/s | Observed live bytes |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for b in batches:
            md.append(
                f"| {b['device']} | {', '.join(map(str, b['workload']))} | {b['batch_size']} | {b['reps']} | "
                f"{b['median_ms']:.2f} | {b['triangles_per_second']:,.0f} | {b['observed_live_peak_bytes']:,} |"
            )
    evidence = {
        "sources": sources,
        "figures": rows,
        "pair_latency": timing,
        "resident_batches": batches,
        "failed_records": [
            {k: v for k, v in r.items() if k != "_artifacts"} for r in records if r.get("status") != "OK"
        ],
    }
    (out / "ledger.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    (out / "README.md").write_text("\n".join(md) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", default="1-26")
    parser.add_argument("--include-threshold", action="store_true")
    parser.add_argument("--inputs", nargs="+", default=["evidence", "bench/evidence"])
    parser.add_argument("--out", default="runs/figures")
    reproduce(**vars(parser.parse_args()))
