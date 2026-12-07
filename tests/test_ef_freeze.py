"""Synthetic checks of ef_build_cohort.stage_freeze (DT-003 A1 Stage 5b; the user's re-review of f3e6bd6, 2026-10-18): identities,
not counts. A temp durable tree with 232 synthetic proposals, a selection of the first 60, a 60-row ledger (1 accept built with four
condition files, 59 exclusions with reasons). No enclave data, no text, no generation."""
import csv, importlib.util, json, os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ef_build_cohort", HERE.parent / "scripts" / "rebuttal" / "ef_build_cohort.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
CONDS = ("original", "flipped", "irrelevant", "order")
LED = ("case_id", "A", "B", "decision", "reason_code", "date")


class Args:
    dry_run = False


def write_ledger(tag, rows):
    with open(tag / "approval_ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LED); w.writeheader(); w.writerows(rows)


def read_ledger(tag):
    with open(tag / "approval_ledger.csv", newline="") as f:
        return list(csv.DictReader(f))


def make(tmp, k=60, n=232):
    D = tmp; prop = D / "artifacts/REBUTTAL/A1/efconf_prop"; tag = D / "artifacts/REBUTTAL/A1/efconf"
    (prop / "authored").mkdir(parents=True); tag.mkdir(parents=True)
    rows = [{"case_id": f"efc_test_{i:03d}__A{i}__B{i}", "example_id": f"efc_test_{i:03d}", "A": f"A{i}", "B": f"B{i}"} for i in range(n)]
    (prop / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (prop / "cohort_row.json").write_text(json.dumps({"final_cases": n}))
    (prop / "authored" / "FROZEN.txt").write_text("deadbeef  efc/note_flipped.txt\n")
    man = M.selection_manifest(prop, k); sel_p = prop / f"selection_first_{k}.json"; sel_p.write_text(json.dumps(man))
    sel = man["cases"]
    (tag / "cases.jsonl").write_text(json.dumps({"case_id": sel[0]["case_id"]}) + "\n")
    (tag / "cohort_row.json").write_text(json.dumps({"reviewed": k, "author_unchanged": k - 1, "n_selected": k, "selection_file": str(sel_p),
                                                     "selection_cases_sha256": man["cases_sha256"], "final_cases": 1}))
    write_ledger(tag, [{"case_id": c["case_id"], "A": c["A"], "B": c["B"], "decision": "accept" if i == 0 else "exclude",
                        "reason_code": "" if i == 0 else "rule2_evidence", "date": "2026-10-18"} for i, c in enumerate(sel)])
    for cond in CONDS:
        d = D / "data/mimic4" / f"ef_conf_{cond}" / sel[0]["case_id"]; d.mkdir(parents=True); (d / "note.txt").write_text("n")
    return D, prop, tag, sel, rows


def freeze(D):
    os.environ["MISTILL_DURABLE"] = str(D)
    return M.stage_freeze(Args(), {"commit": "test"})


def refused(D, needle):
    with pytest.raises(SystemExit) as e:
        freeze(D)
    assert "REFUSED" in str(e.value) and needle in str(e.value), str(e.value)


def test_consistent(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path); freeze(D)
    row = json.loads((tag / "cohort_row.json").read_text())
    assert (row["n_reviewed"], row["n_built"], row["n_accepted"], row["n_excluded"], row["not_reached"]) == (60, 1, 1, 59, 172)
    assert row["reconciled"] == {"accepted_plus_excluded": 60, "selected_plus_not_reached": 232}
    assert row["authoring_limit"] == 60 and row["proposals_total"] == 232 and row["selection_file"].endswith("selection_first_60.json")


def test_substituted_identity_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    led = read_ledger(tag); p61 = rows[60]
    led[-1] = {**led[-1], "case_id": p61["case_id"], "A": p61["A"], "B": p61["B"]}      # proposal 61 in place of a selected exclusion, still 60 rows
    write_ledger(tag, led); refused(D, "not selected proposals")


def test_missing_selection_manifest_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    (prop / "selection_first_60.json").unlink(); refused(D, "selection manifest")


def test_missing_selection_metadata_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    r = json.loads((tag / "cohort_row.json").read_text()); r.pop("selection_file"); r.pop("reviewed")
    (tag / "cohort_row.json").write_text(json.dumps(r)); refused(D, "selection manifest")


def test_blank_reason_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    led = read_ledger(tag); led[5]["reason_code"] = ""; write_ledger(tag, led); refused(D, "without a reason code")


def test_missing_condition_file_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    (D / "data/mimic4/ef_conf_order" / sel[0]["case_id"] / "note.txt").unlink(); refused(D, "ef_conf_order missing")


def test_proposals_changed_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    with open(prop / "cases.jsonl", "a") as f:
        f.write(json.dumps({"case_id": "efc_test_999__A__B", "example_id": "efc_test_999", "A": "A", "B": "B"}) + "\n")
    refused(D, "sha256 mismatch")


def test_altered_pair_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    led = read_ledger(tag); led[3]["B"] = "Bx"; write_ledger(tag, led); refused(D, "differ from the selection")


def test_accepted_not_built_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    led = read_ledger(tag); led[7]["decision"] = "accept"; led[7]["reason_code"] = ""; write_ledger(tag, led); refused(D, "accepted but not built")


def test_manifest_and_ledger_substituted_refused(tmp_path):
    """The user's counterexample (re-review of 5901058): proposal 61 substituted in BOTH the manifest and the ledger; the proposals file untouched."""
    D, prop, tag, sel, rows = make(tmp_path)
    man = json.loads((prop / "selection_first_60.json").read_text()); p61 = rows[60]
    man["cases"][-1] = {k: p61[k] for k in ("case_id", "example_id", "A", "B")}; (prop / "selection_first_60.json").write_text(json.dumps(man))
    led = read_ledger(tag); led[-1] = {**led[-1], "case_id": p61["case_id"], "A": p61["A"], "B": p61["B"]}; write_ledger(tag, led)
    refused(D, "does not equal the first 60 proposals")


def test_manifest_and_ledger_pair_altered_refused(tmp_path):
    """The user's second counterexample: B altered in BOTH the manifest and the ledger."""
    D, prop, tag, sel, rows = make(tmp_path)
    man = json.loads((prop / "selection_first_60.json").read_text()); man["cases"][3]["B"] = "Bx"; (prop / "selection_first_60.json").write_text(json.dumps(man))
    led = read_ledger(tag); led[3]["B"] = "Bx"; write_ledger(tag, led)
    refused(D, "does not equal the first 60 proposals")


def test_build_selection_hash_mismatch_refused(tmp_path):
    D, prop, tag, sel, rows = make(tmp_path)
    r = json.loads((tag / "cohort_row.json").read_text()); r["selection_cases_sha256"] = "0" * 64; (tag / "cohort_row.json").write_text(json.dumps(r))
    refused(D, "build row's selection_cases_sha256")

