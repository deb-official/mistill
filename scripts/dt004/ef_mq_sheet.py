#!/usr/bin/env python3
"""DT-004 EF-MQ: render the author's adjudication sheet (U3) from a built pair directory -- per case the question and hop chain, A and B,
the bridge sentence original / flipped, the irrelevant edit (with its control type), the meaning-preserving control, the drafter's
rationale (review flags included), the sham text in the original and flipped conditions (pairs-v2: one window per case, exact token
parity), and the screening notes (A / B strings in other passages). Also writes control_types.csv (convention 4). Public MuSiQue text.
The ledger (approval_ledger.csv) is the record; this sheet is for reading.

  python scripts/dt004/ef_mq_sheet.py --pairs $A/REBUTTAL/B2/ef_mq --drafts $A/REBUTTAL/B2/ef_mq_drafts.json --split $D/data/musique/split_v1/mq_pairs/examples.jsonl \
      --data $D/data/musique --set-prefix ef_mq --title "EF-MQ (final cohort)"
"""
import argparse, csv, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True); ap.add_argument("--drafts", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--set-prefix", default="ef_mq"); ap.add_argument("--title", default="EF-MQ")
    a = ap.parse_args()
    P = Path(a.pairs); cases = [json.loads(l) for l in (P / "cases.jsonl").read_text().splitlines() if l.strip()]
    drafts = {d["base_id"]: d for d in json.loads(Path(a.drafts).read_text())}
    ex = {}
    for l in Path(a.split).read_text().splitlines():
        if l.strip():
            r = json.loads(l); ex[r["id"]] = r
    scr = json.loads((P / "screening.json").read_text())
    def sham(cond, cid):
        d = Path(a.data) / f"{a.set_prefix}_{cond}" / cid
        pr = (d / "prompt.txt").read_text(); sp = json.loads((d / "spans.json").read_text())
        return " ".join(pr[s:e] for s, e in sp["sham"]), sp.get("sham_passage_idx")
    n_groups = len({c["group_id"] for c in cases})
    out = [f"# {a.title} adjudication sheet — {len(cases)} AI-drafted bridge edits from {n_groups} groups", "",
           "U3: the author decides; this sheet is not the record — `approval_ledger.csv` is. Fill per case: original_supports_A, flipped_supports_B, "
           "old_chain_unsupported, unrelated_coherent, controls_preserve ∈ {y, n, unsure}; decision ∈ {accept, reject}; notes; date. Public MuSiQue text.", "",
           "Locked conventions (memo B2 §1b §13): one-sentence edit of the asked relation; skip when a surviving or unresolved cue supports the old asked "
           "relation; the endpoint a different referent from the edited bridge entity, reached through the unchanged downstream relation; \"city\" = a named "
           "populated locality; controls labelled by type; pairs-v2 masks (one sham window per case, exact token parity). Several cases share a group: report "
           "pairs and groups.", ""]
    ct = []
    for i, c in enumerate(cases, 1):
        d = drafts[c["base_id"]]; r = ex[c["base_id"]]
        so, si = sham("original", c["case_id"]); sf, _ = sham("flipped", c["case_id"]); s = scr.get(c["case_id"], {})
        hops = " → ".join(f"{h['question']} = **{h['answer']}** (p{h['paragraph_support_idx']})" for h in r["question_decomposition"])
        it = d["irrelevant"].get("type", "factual_edit")
        out += [f"## {i}. `{c['case_id']}` (group {c['group_id']})", f"- **question:** {r['question']}", f"- **chain:** {hops}",
                f"- **A:** {c['A']} → **B:** {c['B']}",
                f"- **bridge p{d['bridge']['passage_idx']} original:** {d['bridge']['original']}", f"- **flipped:** {d['bridge']['flipped']}",
                f"- **irrelevant p{d['irrelevant']['passage_idx']} ({it}):** “{d['irrelevant']['original']}” → “{d['irrelevant']['edited']}”",
                f"- **control (evidence-preserving paraphrase):** {d['control']['edited']}", f"- **rationale:** {d['rationale']}",
                f"- **sham p{si} (original condition):** “{so}”  ", f"  flipped condition: “{sf}”",
                f"- **screening:** A strings in other passages {s.get('A_alias_in_other_passages')}; B strings found in passages {s.get('B_alias_in_other_passages')}"
                f"; evidence / sham tokens {s.get('evidence_tokens')} / {s.get('sham_tokens')}", ""]
        ct.append({"case_id": c["case_id"], "base_id": c["base_id"], "group_id": c["group_id"], "irrelevant_type": it,
                   "control_type": "evidence_preserving_paraphrase", "drafted_by": d.get("drafted_by", "")})
    (P / "ADJUDICATION_SHEET.md").write_text("\n".join(out) + "\n")
    with open(P / "control_types.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ct[0])); w.writeheader(); w.writerows(ct)
    print(f"wrote {P / 'ADJUDICATION_SHEET.md'} ({len(cases)} cases, {n_groups} groups) and control_types.csv")


if __name__ == "__main__":
    main()
