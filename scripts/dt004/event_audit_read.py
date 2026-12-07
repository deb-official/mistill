#!/usr/bin/env python3
"""DT-004 Stage 3 — read the filled event-audit sheet: per stratum (site × kind) the precision of each label (y / (y + n)) with
a Clopper–Pearson 95 % interval, `unsure` counted separately and never as validated, the joint "valid event" rate
(answer_role = y ∧ decision_here = y ∧ (alt_competing = y for P2C)), and the coverage table from coverage.csv (questions with
≥ 1 final P2 / P2C, answer in the passage set vs augmented, parse validity, type mismatches). Markdown out; numbers only.
2026-10-23 (after an AI review): the sampled rows are not independent (several per question, questions sharing support chains),
so the VALID rate also carries a percentile interval from a bootstrap that resamples QUESTIONS (`--cluster example_id`, 4,000 draws,
seeded) -- or groups with `--cluster group_id` when the sheet carries it; `--sheet` / `--prefix` read another labelled copy (e.g. an
AI draft with `ai_` columns) without touching the canonical sheet; distinct questions per stratum are reported.

  python scripts/dt004/event_audit_read.py --audit $A/REBUTTAL/B2/event_audit --md $A/REBUTTAL/B2/event_audit/READ.md
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve(); sys.path.insert(0, str(HERE.parents[1]))
from read_mech import cp_ci     # noqa: E402  (Clopper-Pearson, no scipy)


def rate(y, n):
    tot = y + n
    if tot == 0:
        return "—"
    lo, hi = cp_ci(y, tot)
    return f"{y / tot:.2f} [{lo:.2f}, {hi:.2f}] (n {tot})"


def cluster_ci(rs, is_valid, is_labelled, key, draws=4000, seed=20261023):
    """Percentile 95 % interval of the valid rate, resampling clusters (questions or groups) with replacement."""
    import random
    cl = defaultdict(lambda: [0, 0])
    for r in rs:
        if is_labelled(r):
            c = cl[r.get(key, "") or r["row_id"]]; c[0] += is_valid(r); c[1] += 1
    ks = list(cl)
    if len(ks) < 2:
        return "—"
    rng = random.Random(seed); est = []
    for _ in range(draws):
        s = [cl[rng.choice(ks)] for _ in ks]; n = sum(x[1] for x in s)
        if n:
            est.append(sum(x[0] for x in s) / n)
    est.sort()
    return f"[{est[int(0.025 * len(est))]:.2f}, {est[int(0.975 * len(est)) - 1]:.2f}] ({len(ks)} clusters)"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--audit", required=True); ap.add_argument("--md", default="")
    ap.add_argument("--sheet", default="event_audit_sheet.csv", help="file under --audit holding the labels")
    ap.add_argument("--prefix", default="", help="label-column prefix (e.g. `ai_` for the assistant's draft columns)")
    ap.add_argument("--cluster", default="example_id", help="bootstrap cluster column: example_id (questions) or group_id")
    a = ap.parse_args(); A = Path(a.audit)
    rows = list(csv.DictReader(open(A / a.sheet)))
    if a.prefix:
        for r in rows:
            for col in ("answer_role", "alt_competing", "decision_here"):
                r[col] = r.get(a.prefix + col, "")
    cov = list(csv.DictReader(open(A / "coverage.csv")))
    meta = json.loads((A / "export_meta.json").read_text()) if (A / "export_meta.json").exists() else {}
    L = [f"# Event audit read ({A / a.sheet}; labels: {('columns ' + a.prefix + '*') if a.prefix else ('the author' if a.sheet == 'event_audit_sheet.csv' else 'as filled in ' + a.sheet)}; prompt {meta.get('prompt_version', '?')}; {len(rows)} rows)", "",
         "| stratum | questions | answer_role y / n / unsure | precision | alt_competing | precision | decision_here | precision | VALID event (all y), CP | VALID, cluster bootstrap | unlabelled |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[f"{r['site']}/{r['kind']}"].append(r)
    for st in sorted(by):
        rs = by[st]
        def cnt(col):
            v = [r[col].strip().lower() for r in rs if r[col].strip().lower() not in ("", "n/a")]
            return v.count("y"), v.count("n"), v.count("unsure")
        ar, ac, dh = cnt("answer_role"), cnt("alt_competing"), cnt("decision_here")
        valid = sum(1 for r in rs if r["answer_role"].strip().lower() == "y" and r["decision_here"].strip().lower() == "y" and (r["kind"] != "P2C" or r["alt_competing"].strip().lower() == "y"))
        labelled = sum(1 for r in rs if r["answer_role"].strip().lower() in ("y", "n", "unsure") and r["decision_here"].strip().lower() in ("y", "n", "unsure"))
        isv = lambda r: r["answer_role"].strip().lower() == "y" and r["decision_here"].strip().lower() == "y" and (r["kind"] != "P2C" or r["alt_competing"].strip().lower() == "y")
        isl = lambda r: r["answer_role"].strip().lower() in ("y", "n", "unsure") and r["decision_here"].strip().lower() in ("y", "n", "unsure")
        L.append(f"| {st} | {len({r['example_id'] for r in rs})} | {ar[0]} / {ar[1]} / {ar[2]} | {rate(ar[0], ar[1])} | {ac[0]} / {ac[1]} / {ac[2]} | {rate(ac[0], ac[1]) if st.endswith('P2C') else 'n/a'} | {dh[0]} / {dh[1]} / {dh[2]} | {rate(dh[0], dh[1])} | {rate(valid, labelled - valid) if labelled else '—'} | {cluster_ci(rs, isv, isl, a.cluster)} | {len(rs) - labelled} |")
    n = len(cov); ok = [c for c in cov if c.get("status") == "ok"]
    g = lambda k: sum(int(c.get(k) or 0) > 0 for c in ok)
    t = lambda k: sum(1 for c in ok if str(c.get(k)).lower() == "true")
    L += ["", f"## Coverage ({n} questions; {len(ok)} with a valid parse, {sum(1 for c in cov if c.get('status') == 'no_trace')} without a trace, {sum(1 for c in cov if c.get('status') == 'parse_invalid')} parse-invalid)", "",
          "| measure | count |", "|---|---|",
          f"| ≥ 1 final-line P2 | {g('P2_final')} / {len(ok)} |", f"| ≥ 1 final-line P2C | {g('P2C_final')} / {len(ok)} |",
          f"| ≥ 1 P2 at any site | {g('P2')} / {len(ok)} |", f"| ≥ 1 P2C at any site | {g('P2C')} / {len(ok)} |",
          f"| answer in the PASSAGE candidate set | {t('answer_in_passage_candidates')} / {len(ok)} |", f"| answer in the trace-role set | {t('answer_in_trace_candidates')} / {len(ok)} |",
          f"| answer type matches the question type (heuristic) | {sum(1 for c in ok if c.get('answer_type') == c.get('question_type'))} / {len(ok)} |",
          f"| type-mismatch pairs excluded (total) | {sum(int(c.get('type_mismatch_pairs') or 0) for c in ok)} |", f"| prefix pairs (no event) | {sum(int(c.get('prefix_pairs') or 0) for c in ok)} |",
          f"| bad tokenisation (occurrences) | {sum(int(c.get('n_bad_tokenization') or 0) for c in ok)} |",
          f"| EM / F1 of the parsed answers | {sum(float(c['em']) for c in ok) / max(len(ok), 1):.2f} / {sum(float(c['f1']) for c in ok) / max(len(ok), 1):.2f} |"]
    hops = defaultdict(lambda: [0, 0, 0])
    for c in ok:
        h = hops[c.get("n_hops")]; h[0] += 1; h[1] += int(c.get("P2_final") or 0) > 0; h[2] += int(c.get("P2C_final") or 0) > 0
    L += ["", "| hops | questions | ≥ 1 final P2 | ≥ 1 final P2C |", "|---|---|---|---|"] + [f"| {k} | {v[0]} | {v[1]} | {v[2]} |" for k, v in sorted(hops.items(), key=lambda kv: str(kv[0]))]
    text = "\n".join(L) + "\n"; print(text)
    if a.md:
        Path(a.md).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
