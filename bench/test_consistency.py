"""Guard the campaign join against mixed inputs and incomplete measurements."""

import json
from pathlib import Path

import pytest

from .consistency import join
from .groups import groups, verify_batches
from .recover import sha


def test_groups():
    """Replay the shuffle and cover every non-policy row once."""
    omitted = {34, 346, 350}
    batches = groups(8, omitted)
    rows = [i for b in batches for i in b]
    if len(batches) != 125 or sorted(rows) != sorted(set(range(1000)) - omitted) or groups(8, omitted) != batches:
        pytest.fail("Unexpected campaign partition")
    with pytest.raises(ValueError, match="positive"):
        groups(0, set())


def test_cross_device():
    """Report a CPU packing difference but reject inconsistent repeated CUDA results."""
    key = "pair-0000"
    inputs = [{"case_id": key, "status": "OK"}, {"case_id": "pair-0001", "status": "INVALID_INPUT"}]
    fields = {"case_hash": "hash", "snapped_hash": "grid", "nA": 12, "nB": 12, "n": 24, "ms": 10, "end_to_end_ms": 11}
    values = {k: {key: dict(fields, digest=k)} for k in ("cpu", "cuda", "repeated")}
    with pytest.raises(ValueError, match="GPU digest"):
        list(join(values, inputs))
    values["repeated"][key]["digest"] = "cuda"
    ok, bad = join(values, inputs)
    if ok["packed_equal"] or "cpu_ms" in bad:
        pytest.fail("Lost a packing disagreement or invented a timing")
    values["cpu"][key]["snapped_hash"] = "changed"
    with pytest.raises(ValueError, match="source"):
        list(join(values, inputs))


def test_tampering(tmp_path):
    """Detect an altered raw log and a missing repetition even with a matching hash."""
    path = Path("evidence/policy/ablations-346")
    raw = tmp_path / "raw.jsonl"
    samples = list(map(json.loads, (path / raw.name).read_text().splitlines()))
    raw.write_text("".join(json.dumps(s) + "\n" for s in samples if s["repetition"] != 1))
    for name in ("config.json", "summary.json"):
        (tmp_path / name).write_bytes((path / name).read_bytes())
    with pytest.raises(ValueError, match="Changed raw"):
        verify_batches([tmp_path], 7)
    summary = tmp_path / "summary.json"
    data = json.loads(summary.read_bytes())
    data["raw_sha256"] = sha(raw.read_bytes())
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing or inconsistent result"):
        verify_batches([tmp_path], 7)


def test_policy_overlays():
    """Match every policy result to an independently checked native buffer."""
    root = Path("evidence/policy")
    for index in (34, 346, 350):
        checked = json.loads((root / f"check-{index}.json").read_bytes())
        variants = checked["variants"]
        hashes = {sample["digest"] for sample in checked["timings"]}
        for path in root.glob(f"*-{index}/raw.jsonl"):
            for sample in map(json.loads, path.read_text().splitlines()):
                if sample["status"] != "OK":
                    pytest.fail(f"Failed policy on {index}")
                hashes.add(sample["digest"])
        if hashes != set(variants) or any(item["overlay"]["residual_events"] for item in variants.values()):
            pytest.fail(f"Incomplete policy overlay on {index}")
