"""Synthetic checks for DT-016's aggregate M4 audit (PLAN/DT-016-M4-VALIDATION.md)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "dt016"))
import m4_audit as M  # noqa: E402


def event(kind="P2C", q=10, mention=0, code="E11.9", target=7):
    return {
        "kind": kind, "code": code, "mention_index": mention, "char_index": 4,
        "q": q, "target_id": target, "sibling": "E11.8",
    }


def margins(event_id, kind, clean, corr, allm, ki):
    return [
        {"event": event_id, "kind": kind, "config": "clean", "margin": clean},
        {"event": event_id, "kind": kind, "config": "corr", "margin": corr},
        {"event": event_id, "kind": kind, "config": "all", "margin": allm},
        {"event": event_id, "kind": kind, "config": "ki_global", "k": 40, "margin": ki},
    ]


def write_cell(root: Path, name: str, mismatch=False, prefix="M6-"):
    nd = root / f"{prefix}{name}" / "n1"
    nd.mkdir(parents=True)
    events = [event(), event(code="E11.7"), event(q=20, mention=1), event(kind="P1", q=25),
              event(q=30), event(q=40, mention=1)]
    rows = []
    if "__mech__" in name:
        specs = [
            (4, -2, 4, 2), (3, 0, 3, 3), (4, -1, 5, 4),
            (2, -2, 4, 1), (3, 2, 1, 0), (2, -2, 1, -1),
        ]
    else:
        specs = [
            (3, -1, 5, 1), (2, 0, 4, 1), (2, 0, 0.5, 0.4),
            (2, -2, 4, 1), (3, 2, 1, 0), (2, -1, 2, 0),
        ]
    for i, (e, spec) in enumerate(zip(events, specs)):
        rows.extend(margins(i, e["kind"], *spec))
    (nd / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (nd / "patch2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (nd / "pass2.done").write_text("ok")
    other = nd.parent / "n2"
    other.mkdir()
    ea, eb = [event()], [event(q=99 if mismatch else 10)]
    (other / "events.jsonl").write_text(json.dumps(eb[0] if mismatch and "__vanilla" in name else ea[0]) + "\n")
    (other / "patch2.jsonl").write_text("\n".join(json.dumps(r) for r in margins(0, "P2C", 2, -1, 2, 1)) + "\n")
    (other / "pass2.done").write_text("ok")


def write_audit(path: Path):
    path.mkdir()
    key = [
        {"item_id": "A1", "note": "n1", "event": 0},
        {"item_id": "A2", "note": "n1", "event": 1},
    ]
    (path / "audit_key.jsonl").write_text("".join(json.dumps(x) + "\n" for x in key))
    (path / "audit_labels.csv").write_text(
        "item_id,type,meaningful,notes\n"
        "A1,rejected alternative,yes,\n"
        "A2,enumeration-list,no,\n"
    )


def test_pair_common_raw_unique_and_strata(tmp_path):
    for seed in range(3):
        write_cell(tmp_path, f"Qwen3-4B__mech__s{seed}", mismatch=True)
        write_cell(tmp_path, f"Qwen3-4B__vanilla_bf16__s{seed}", mismatch=True)
    write_audit(tmp_path / "audit")
    labels = M.read_audit_labels(tmp_path / "audit")
    public, series = M.pair_read(
        tmp_path, "Qwen3-4B", "mech", "vanilla_bf16", 0, (40,), 1.0, labels,
    )
    counts = public["ks"]["40"]["events"]
    assert counts == {"aligned": 5, "gate_A": 4, "gate_B": 3, "both": 3, "A_only": 1, "B_only": 0, "neither": 1}
    assert public["ks"]["40"]["notes_excluded_event_mismatch"] == 1
    assert public["notes_joint"] == 2
    a, b = series[40]["common"]["normalized"]["n1"]
    assert a == pytest.approx(2 / 3)
    assert b == pytest.approx(11 / 36)
    a, b = series[40]["common"]["raw_ki_gain"]["n1"]
    assert a == pytest.approx(8 / 3)
    assert b == pytest.approx(4 / 3)
    a, b = series[40]["common"]["ratio_of_sums"]["n1"]
    assert a == pytest.approx(2 / 3)
    assert b == pytest.approx(4 / 13)
    a, b = series[40]["unique_query"]["normalized"]["n1"]
    assert a == pytest.approx(7 / 12)
    assert b == pytest.approx(5 / 16)
    a, b = series[40]["unique_query"]["raw_ki_gain"]["n1"]
    assert a == pytest.approx(2.25)
    assert b == pytest.approx(1.25)
    assert "n1" in series[40]["first_mention"]["normalized"]
    assert "n1" in series[40]["repeat_mention"]["normalized"]
    assert series[40]["first_mention"]["normalized"]["n1"] == pytest.approx((5 / 6, 7 / 24))
    assert series[40]["repeat_mention"]["normalized"]["n1"] == pytest.approx((1 / 3, 1 / 3))
    pops = public["ks"]["40"]["populations"]
    assert pops["common"]["events"] == 3
    assert pops["unique_query"]["effective_events"] == pytest.approx(2.0)
    assert pops["audit_rejected"]["events"] == 1
    assert pops["audit_other"]["events"] == 1
    a, b = series[40]["common"]["flip_from_donor"]["n1"]
    assert a == pytest.approx(2 / 3)
    assert b == pytest.approx(2 / 3)


def test_event_identity_includes_sibling_and_competitors():
    base = event()
    assert M.identities([base]) != M.identities([{**base, "sibling": "E11.7"}])
    assert M.identities([base]) != M.identities([{**base, "competitor_ids": [8]}])
    assert M.identities([base]) != M.identities([{**base, "N_positions": [1, 2]}])


def test_two_level_shares_one_note_vector_and_aligns_by_id():
    values = np.random.default_rng(1).normal(0.1, 1.0, 120)
    d = {f"note{i:03d}": float(x) for i, x in enumerate(values)}
    both = M.two_level([d, d, d], np.random.default_rng(0), 2000)
    _, lo, hi = M.boot1(np.asarray(list(d.values())), np.random.default_rng(0), 2000)
    width, reference = both["hi"] - both["lo"], hi - lo
    assert abs(width - reference) / reference < 0.08
    assert both["n_valid"] == 2000
    other = {f"note{i:03d}": float(x) for i, x in enumerate(np.random.default_rng(2).normal(size=120))}
    reverse = dict(reversed(list(other.items())))
    assert M.two_level([d, other], np.random.default_rng(0), 100) == M.two_level([d, reverse], np.random.default_rng(0), 100)
    other.pop("note005")
    missing = M.two_level([d, other], np.random.default_rng(0), 100)
    assert missing["n_valid"] > 0 and missing["lo"] is not None and missing["hi"] is not None


def test_cluster_handles_missing_stratum_and_is_deterministic():
    one = {"n1": (0.8, 0.4), "n2": (0.6, 0.7)}
    two = {"n1": (0.5, 0.2)}
    a = M.clustered([one, {}, two], n_boot=100, seed=0)
    b = M.clustered([one, {}, two], n_boot=100, seed=0)
    assert a == b
    assert a["n_notes"] == 2
    assert a["mean"] == pytest.approx(0.125)
    assert a["seed_level"]["per_pair"] == pytest.approx([0.15, 0.3])
    assert a["two_level"]["mean"] == pytest.approx(0.225)
    assert M.clustered([one], n_boot=100, seed=0)["two_level"] is None


def test_main_reproduces_stored_mirror_and_writes_aggregates(tmp_path):
    write_audit(tmp_path / "audit")
    for seed in range(3):
        write_cell(tmp_path, f"SmolLM3-3B__mech__s{seed}", mismatch=True)
        write_cell(tmp_path, f"SmolLM3-3B__vanilla_bf16__s{seed}", mismatch=True)
    out = tmp_path / "result.json"
    assert M.main([
        "--artifacts", str(tmp_path), "--out", str(out), "--only", "0",
        "--audit", str(tmp_path / "audit"), "--n-boot", "20", "--test-no-lock",
    ]) == 0
    result = json.loads(out.read_text())
    block = result["contrasts"]["SmolLM3-3B|mech|vanilla_bf16"]["ks"]["40"]
    assert block["reading"]["gate_robust"] is True
    assert block["reading"]["raw_supported"] is True
    assert block["populations"]["common"]["metrics"]["normalized"]["n_notes"] == 1
    assert block["populations"]["unique_query"]["metrics"]["raw_ki_gain"]["mean"] == pytest.approx(1.0)
    assert "reading" not in result["contrasts"]["SmolLM3-3B|mech|vanilla_bf16"]["ks"]["8"]
    assert not any(p.startswith("audit_") for p in block["populations"])
    assert "n1" not in out.read_text()
    with pytest.raises(SystemExit, match="never overwritten"):
        M.main(["--artifacts", str(tmp_path), "--out", str(out), "--only", "0", "--test-no-lock"])
