"""Offline regression tests for the data and evidence tools."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cases.fixtures import box, integration
from figures.reproduce import batch_summary, paired, read_logs, selection, series, stage_times
from tests.oracle import reference

from .gallery import PLACEMENT, cutter_attributes, grid, layers, subject
from .pairs import catalog, variants
from .recover import REPO, matrix, sha
from .validation import ray_labels


class TestInputs(unittest.TestCase):
    def test_matrix(self):
        """Map a point, origin and basis with the supplement's explicit homogeneous columns."""
        cols = {
            "col" + str(i): dict(zip("xyzw", values))
            for i, values in enumerate([(0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (10, 20, 30, 1)])
        }
        m = np.array(matrix(cols))
        np.testing.assert_array_equal(m @ [1, 2, 3, 1], [8, 21, 33])
        np.testing.assert_array_equal(m @ [0, 0, 0, 1], [10, 20, 30])
        np.testing.assert_array_equal(m @ [0, 1, 0, 0], [-1, 0, 0])
        cols["col0"]["w"] = 1
        with self.assertRaises(ValueError):
            matrix(cols)

    def test_catalog(self):
        """Match every manifest ID, order, count and hash without downloading data."""
        rows, assets = catalog()
        self.assertEqual([r["source_row"] for r in rows], list(range(1000)))
        self.assertEqual(len(assets), 1499)
        self.assertEqual(sum(r["nA"] + r["nB"] for r in rows), 26178246)
        self.assertEqual({r[k] for r in rows for k in "ab"}, set(assets))
        for row in rows:
            for k in "ab":
                a = assets[row[k]]
                self.assertEqual(row["n" + k.upper()], a["faces"])
                self.assertEqual(len(a["raw_sha256"]), 64)
                self.assertGreater(np.linalg.det(np.asarray(row["transform_" + k])[:, :3]), 0)
        self.assertFalse(any((r["nA"], r["nB"]) == (29472, 2568) for r in rows))

    def test_published_counts(self):
        """Require a gallery candidate for every declared input face count."""
        panels = json.loads((REPO / "ember-paper-targets.json").read_text())["fig19"]["row_major"]
        for a, _, b, _ in panels:
            self.assertIn(a, PLACEMENT)
            self.assertIn(b, PLACEMENT)
        self.assertEqual(len(layers()[1]), 32000)
        self.assertEqual(len(grid(30)[1]) + len(subject(100, 130)[1]), 350000)

    def test_rays(self):
        """Compare the integer projection filter to the full oracle on all notched-box cells."""
        meshes = integration()
        corners = np.concatenate([v[f] for v, f in meshes]).astype(np.int64)
        for patch in reference(meshes):
            self.assertEqual(ray_labels(patch, corners, 12), (patch.front, patch.back))

    def test_cutter(self):
        """Use a nonsingular UV map on all six faces including vertical cuts."""
        values = cutter_attributes(box((-1, -1, -1), (1, 1, 1)))
        uv = values["uv"]
        area = np.linalg.det(uv[:, 1:] - uv[:, :1])
        np.testing.assert_array_equal(np.abs(area), np.ones(12))

    def test_gallery(self):
        """Check measured reconstruction IDs, device agreement and the recorded open trim."""
        folder = Path(__file__).parent / "evidence"
        rows, _ = read_logs([p for p in folder.glob("gallery*") if p.is_dir()])
        by_device = {(r["case_id"], r["device"]): r for r in rows if r.get("phase") == "measured"}
        panels = json.loads((REPO / "ember-paper-targets.json").read_text())["fig19"]["row_major"]
        for panel, (a, operation, b, _) in enumerate(panels, 1):
            row = by_device[f"fig19-{panel}", "cuda:0"]
            self.assertEqual(row["status"], "OK")
            self.assertEqual(row["operation"], operation)
            self.assertEqual(row["faces"], [a, b])
        for name in ("fig15-1", "fig20-1-closed-parts", "fig21-1", "fig22-1", "fig26-1"):
            a, b = (by_device[name, device] for device in ("cpu", "cuda:0"))
            for key in ("snapped_hash", "digest", "n", "edges", "planes"):
                self.assertEqual(a[key], b[key])
        chair = by_device["fig20-1-closed-parts", "cpu"]
        self.assertGreater(chair["cut_walls"], 0)
        self.assertGreater(chair["reversed_chair_patches"], 0)
        self.assertEqual([r["case_id"] for r in rows if r["status"] == "UNVERIFIED_PWN"], ["fig20-1"])
        self.assertIn("nesting", by_device["fig21-1", "cuda:0"]["geometry"])
        self.assertIn("individual cube overlay", by_device["fig22-1-small", "cpu"]["geometry"])
        self.assertEqual(by_device["fig26-2", "cpu"]["file_ids"], [1329185, 126660])

    def test_pipeline_index(self):
        """Account for each emitted polygon exactly once in the plate and lamp trace."""
        folder = Path(__file__).parent / "evidence"
        traversal = folder / "gallery-pipeline"
        row = json.loads((traversal / "raw.jsonl").read_text())
        measured = json.loads((folder / "gallery-cuda1-1/raw.jsonl").read_text())
        self.assertEqual(row["digest"], measured["digest"][0])
        index = traversal / "leaves.jsonl"
        self.assertEqual(sha(index.read_bytes()), row["index_sha256"])
        total = 0
        for depth, leaf, offset, ids in map(json.loads, index.read_text().splitlines()):
            self.assertEqual(offset, total)
            self.assertIn(leaf, range(row["stats"]["frontiers"][depth][0]))
            self.assertGreaterEqual(min(ids), 0)
            self.assertLess(max(ids), sum(measured["faces"]))
            total += len(ids)
        self.assertEqual(total, row["indexed_outputs"])
        self.assertEqual(total, measured["n"][0])

    def test_frozen_preflight(self):
        """Check that all indexed and raw preflights agree on snapped triangles and failures."""

        def read(name):
            folder = Path(__file__).parent / "evidence" / ("preflight-" + name)
            return [json.loads(s) for s in (folder / "imports.jsonl").read_text().splitlines()]

        cpu = read("cpu")
        self.assertEqual(Counter(r["status"] for r in cpu), {"OK": 988, "INVALID_INPUT": 12})
        for name in ("cuda", "raw"):
            rows = read(name)
            self.assertEqual(len(rows), 1000)
            for a, b in zip(cpu, rows):
                for k in ("case_id", "status", "snapped_hash"):
                    self.assertEqual(a.get(k), b.get(k))
                if name == "cuda":
                    self.assertEqual(a.get("frame"), b.get("frame"))


class TestReporting(unittest.TestCase):
    def test_resident_batches(self):
        """Keep throughput runs separate and reject reordered or changed batch digests."""
        records, _ = read_logs(sorted((Path(__file__).parent / "evidence").glob("batch-*")))
        self.assertEqual(len(batch_summary(records)), 6)
        self.assertFalse(series(records))
        measured = [r for r in records if r["phase"] == "measured"]
        measured[0]["batches"][0]["cases"][0]["digest"] = "changed"
        with self.assertRaises(ValueError):
            batch_summary(records)

    def test_stage_residual(self):
        """Include synchronization mismatches and within-phase contributions without double counting."""
        row = {"ms": 10, "repetition": 0, "stats": {"split_ms": 2, "bsp_ms": 6, "classify_ms": 3}}
        times = stage_times(row)
        self.assertEqual(times["ranges_ms"]["residual_ms"], -1)
        self.assertEqual(times["of_total_percent"]["leaf_ms"], 90)
        self.assertAlmostEqual(times["within_stage_percent"]["bsp_ms"], 200 / 3)

    def test_pairing(self):
        """Exclude failed cases and warmups, separating different sampling protocols."""
        rows = []
        for case in ("shared", "failed"):
            for reps in (1, 3):
                for i in range(-1, reps):
                    rows.append(
                        {
                            "suite": "pairs",
                            "case_id": case,
                            "reps": reps,
                            "repetition": i,
                            "input": "npz",
                            "phase": "warmup" if i < 0 else "measured",
                            "device": "cpu",
                            "variant": "all",
                            "status": "OK",
                            "ms": 100 if i < 0 else i + 1,
                            "end_to_end_ms": i + 2,
                            "digest": "d",
                            "snapped_hash": "q",
                        }
                    )
        rows[-1]["status"] = "INVARIANT"
        groups = series(rows)
        self.assertEqual(len(groups), 2)
        a = groups["cpu", "npz ×1", "all"]
        b = groups["cpu", "npz ×3", "all"]
        self.assertNotIn("failed", b)
        self.assertEqual(paired(b, a)["n"], 1)
        self.assertAlmostEqual(paired(b, a)["ratio"], 2.0)
        b["shared"]["snapped_hash"] = "different"
        with self.assertRaises(ValueError):
            paired(b, a)

    def test_selection(self):
        """Retain the dense threshold range and reject malformed figure numbers."""
        self.assertEqual(selection("2,1-3,16"), [1, 2, 3, 16])
        with self.assertRaises(ValueError):
            selection("27")
        expected = set(range(10, 51, 2)) | set(range(20, 31))
        self.assertEqual({c["threshold"] for c in variants("threshold").values()}, expected)

    def test_recursive(self):
        """Count each completed milling job once even with nested log inputs."""
        with TemporaryDirectory() as directory:
            for name in ("milling", "milling-cpu", "milling-cuda"):
                subdir = Path(directory) / name
                subdir.mkdir()
                (subdir / "raw.jsonl").write_text(json.dumps({"suite": "milling", "source": name}))
            rows, _ = read_logs([directory, subdir])
            self.assertEqual([r["source"] for r in rows], ["milling-cpu", "milling-cuda"])


def test_repeated_milling():
    """Use per-step medians across seven complete trajectories and reject digest drift."""
    from figures.reproduce import milling_series

    runs = REPO / "evidence" / "milling-repeated"
    records, _ = read_logs([runs])
    curves = milling_series(records)
    np.testing.assert_equal({key: len(v) for key, v in curves.items()}, {("cpu", "×7"): 270, ("cuda:0", "×7"): 270})
    summary = json.loads((runs / "summary.json").read_bytes())
    for (device, _), points in curves.items():
        np.testing.assert_allclose(np.median([y for x, y in points]), summary[device.split(":")[0]]["median_step_ms"])
    records[0]["digest"] = "changed"
    with np.testing.assert_raises_regex(ValueError, "Changed digest"):
        milling_series(records)


def test_rejected_pairs():
    """Keep strict pair rejections separate and compare the explicit quarantine runs."""
    path = REPO / "bench" / "evidence" / "preflight-cpu" / "imports.jsonl"
    expected = [r["case_id"] for r in map(json.loads, path.read_text().splitlines()) if r["status"] != "OK"]
    keys = ("case_id", "snapped_hash", "digest", "sampled_patches")
    reports = []
    for name in ("diagnostic", "diagnostic-cuda"):
        path = REPO / "evidence" / name / "diagnostic.jsonl"
        records = list(map(json.loads, path.read_text().splitlines()))
        np.testing.assert_equal([r["case_id"] for r in records], expected)
        np.testing.assert_equal([r["status"] for r in records], ["OK"] * 12)
        reports.append([[r[k] for k in keys] for r in records])
    np.testing.assert_equal(*reports)
