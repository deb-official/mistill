#!/usr/bin/env python3
"""DT-004 Stage 4b (memo B2 §1b §13): freeze the EF-MQ cohort after the author's U3 adjudication -- write `FROZEN.txt` in the pair
directory BEFORE any EF-MQ evaluation output: the accepted case ids in build order with their groups (pairs and groups counted), and full
SHA-256 digests of the canonical ledger, cases.jsonl, the drafts, the screening / disposition / eligibility records, DT-004/LOCK.json and
every file of the four condition sets for the accepted cases (manifests, candidates, prompt.txt, spans.json). Refuses when a ledger row has
no decision, when the ledger is not the build's case list, or when FROZEN.txt already exists. `--dry-run` prints the summary only.

  python scripts/dt004/ef_mq_freeze.py --pairs $A/REBUTTAL/B2/ef_mq --data $D/data/musique --set-prefix ef_mq --drafts $A/REBUTTAL/B2/ef_mq_drafts.json --lock $A/DT-004/LOCK.json [--ledger ...] [--dry-run]
"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path

CONDS = ("original", "flipped", "irrelevant", "control")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True); ap.add_argument("--data", required=True); ap.add_argument("--set-prefix", default="ef_mq")
    ap.add_argument("--drafts", required=True); ap.add_argument("--lock", required=True); ap.add_argument("--ledger", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P = Path(a.pairs); led_p = Path(a.ledger) if a.ledger else P / "approval_ledger.csv"; out = P / "FROZEN.txt"
    if out.exists() and not a.dry_run:
        sys.exit(f"{out} exists: the cohort is already frozen")
    cases = [json.loads(l) for l in (P / "cases.jsonl").read_text().splitlines() if l.strip()]
    led = list(csv.DictReader(open(led_p)))
    if [r["case_id"] for r in led] != [c["case_id"] for c in cases]:
        sys.exit("the ledger's case list differs from cases.jsonl")
    undecided = [r["case_id"] for r in led if r["decision"].strip().lower() not in ("accept", "reject")]
    if undecided:
        sys.exit(f"{len(undecided)} ledger rows without an accept / reject decision: {undecided[:3]}")
    grp = {c["case_id"]: c["group_id"] for c in cases}
    acc = [r["case_id"] for r in led if r["decision"].strip().lower() == "accept"]
    files = {}
    for cond in CONDS:
        d = Path(a.data) / f"{a.set_prefix}_{cond}"
        for f in ("manifest.jsonl", "candidates.json"):
            if (d / f).exists():
                files[f"{d.name}/{f}"] = sha(d / f)
        for cid in acc:
            for f in ("prompt.txt", "spans.json"):
                files[f"{d.name}/{cid}/{f}"] = sha(d / cid / f)
    records = {n: sha(P / n) for n in ("cases.jsonl", "screening.json", "dispositions.csv", "eligibility.csv", "control_types.csv", "exclusions.csv") if (P / n).exists()}
    rec = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rule": "memo B2 §1b §13; the author's U3 adjudication",
           "ledger": {"path": led_p.name, "sha256": sha(led_p)}, "drafts_sha256": sha(a.drafts), "lock_json_sha256": sha(a.lock), "records_sha256": records,
           "accepted": [{"case_id": c, "group_id": grp[c]} for c in acc], "n_pairs": len(acc), "n_groups": len({grp[c] for c in acc}),
           "rejected": [r["case_id"] for r in led if r["decision"].strip().lower() == "reject"], "condition_files_sha256": files}
    summary = (f"EF-MQ cohort: {rec['n_pairs']} accepted pairs from {rec['n_groups']} groups ({len(rec['rejected'])} rejected); ledger {rec['ledger']['sha256'][:12]}…; "
               f"{len(files)} condition files hashed")
    if a.dry_run:
        print("[dry run] " + summary); return 0
    out.write_text("# EF-MQ cohort freeze (DT-004 memo B2 §1b §13) — written before any EF-MQ evaluation output\n" + summary + "\n" + json.dumps(rec, indent=1) + "\n")
    print(f"wrote {out}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
