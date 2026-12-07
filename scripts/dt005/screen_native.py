"""DT-005 screen, Stage B native competence for a label-set task: the frozen simple reference (the top-n of the gold-free ranking,
n chosen on `ret_val` by micro-F1 over n = 1..30) on the SAME inputs as the teacher / student runs, the teacher's and (with --student) the untrained
student's micro-F1 from their packed records, and paired bootstrap intervals over inputs (10,000 draws, seed 0) for teacher -
reference, teacher - 0.8 x reference (the adequacy floor) and teacher - student. Every input counts (an invalid output = an empty
prediction). Writes <out> (JSON) and prints the table.

  python scripts/dt005/screen_native.py --task eurlex --data $D/data/eurlex57k/screen/b0 --teacher $A/DT-005/eurlex/TR-b0 \
      --student $A/DT-005/eurlex/ST-b0 --ret-val $D/data/eurlex57k/retrieval_v1/ret_val_top500.jsonl --ret-val-gold eurlex-dev \
      --raw $D/data/eurlex57k/raw --out $A/DT-005/eurlex/NATIVE_b0.json
DT-006 codiesp: --ret-val = stageA/retrieval_v1/ret_val_top500.jsonl (a held-out TRAIN slice; gold from --raw train/trainD.tsv, uppercase);
the batch reference = the top-n RETRIEVED candidates of candidates.json (rank field; completed siblings carry none); predictions are
uppercased, as the adapter scores them.
  python scripts/dt005/screen_native.py --task codiesp --data $D/data/codiesp/screen/b0 --teacher $A/DT-005/codiesp/TR-b0 --student $A/DT-005/codiesp/ST-b0 \
      --ret-val $D/data/codiesp/stageA/retrieval_v1/ret_val_top500.jsonl --raw $D/data/codiesp/raw --out $A/DT-005/codiesp/NATIVE_b0.json
"""
import argparse, gzip, json, sys
from pathlib import Path

import numpy as np


def read(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def fold(s):
    return " ".join((s or "").casefold().split())


def micro(rows):
    tp = sum(r[0] for r in rows); npred = sum(r[1] for r in rows); ngold = sum(r[2] for r in rows)
    p = tp / npred if npred else 0.0; r = tp / ngold if ngold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def counts(pred, gold):
    p, g = {fold(x) for x in pred}, {fold(x) for x in gold}
    return (len(p & g), len(p), len(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=("eurlex", "eurlex_v2", "wikiseealso", "wikiseealso_v2", "codiesp")); ap.add_argument("--data", required=True)
    ap.add_argument("--teacher", required=True); ap.add_argument("--student", default="", help="omit for the teacher alone (gate 2 on conf)"); ap.add_argument("--out", required=True)
    ap.add_argument("--ret-val", required=True, help="ret_val ranking: eurlex / codiesp retrieval_v1/ret_val_top500.jsonl | wiki screen_v1 (dir)")
    ap.add_argument("--raw", default="", help="eurlex raw dir (dev gold + titles); codiesp raw dir (train gold for ret_val)")
    args = ap.parse_args()
    data = Path(args.data)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    cands = json.loads((data / "candidates.json").read_text())["examples"]
    # the ret_val tuning of n
    if args.task.startswith("eurlex"):
        titles = {r["id"]: r["title"] for r in read(Path(args.raw) / "eurovoc_concepts.jsonl")}
        gold_rv = {r["celex_id"]: [titles[g] for g in r["eurovoc_concepts"]] for r in read(Path(args.raw) / "dev.jsonl")}
        rv = [([titles[str(i)] for i, _ in r["ranked"]], gold_rv[r["celex_id"]]) for r in read(args.ret_val)]
    elif args.task == "codiesp":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "codiesp"))
        from codiesp_io import read_D   # noqa: E402
        gold_rv = read_D(args.raw, "train")                                                    # ret_val is a held-out TRAIN slice
        rv = [([c for c, _ in r["ranked"]], sorted(set(gold_rv[r["doc_id"]]))) for r in read(args.ret_val)]
    else:
        sv = Path(args.ret_val)
        title_of = {l["idx"]: l["title"] for l in read(sv / "labels_trnlead.jsonl.gz")}
        qs = {q["uid"]: q for q in read(sv / "queries_ret_val.jsonl.gz")}
        rv = []
        for r in read(sv / "retrieval_title_ret_val_top1000.jsonl.gz"):
            q = qs[r["uid"]]
            ranked = [title_of[i] for i, _ in r["ranked"] if title_of[i] != q["title"]]
            rv.append((ranked, [t for t in q["gold_titles"] if t != q["title"]]))
    f_n = {n: micro([counts(rk[:n], g) for rk, g in rv]) for n in range(1, 31)}
    n_best = max(f_n, key=lambda n: (f_n[n], -n))
    # the batch: reference = the top-n of each input's ranked candidate list (candidates.json keeps the ranking order)
    per = []
    for m in man:
        ex = m["example_id"]; gold = m["gold"]["titles"]
        if args.task == "codiesp":                                      # shuffled shortlist: the retrieved codes by their rank field
            ranked = [c["surface"] for c in sorted((c for c in cands[ex] if c.get("rank") is not None), key=lambda c: c["rank"])]
        else:
            ranked = [c["surface"] for c in cands[ex]]                  # render order = the retrieval rank
        ref = counts(ranked[:n_best], gold)
        row = {"example_id": ex, "ref": ref}
        for who, run in (("teacher", args.teacher), ("student", args.student)) if args.student else (("teacher", args.teacher),):
            f = Path(run) / "examples" / ex / "record.json"
            if f.exists():
                r = json.loads(f.read_text())
                row[who] = counts(r["pred"] if r["answer_valid"] else [], gold)
            else:
                row[who] = (0, 0, len({fold(x) for x in gold}))
        per.append(row)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(per), (10000, len(per)))

    def boot(stat):
        vals = np.array([stat([per[i] for i in b]) for b in idx])
        return [float(stat(per)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    F = lambda who: (lambda rows: micro([r[who] for r in rows]))
    res = {"task": args.task, "n_inputs": len(per), "ret_val_n_best": n_best, "ret_val_microF1_at_n": f_n[n_best],
           "ret_val_curve": {str(k): round(v, 4) for k, v in f_n.items() if k <= 15},
           "reference_microF1": boot(F("ref")), "teacher_microF1": boot(F("teacher")),
           "teacher_minus_reference": boot(lambda rows: F("teacher")(rows) - F("ref")(rows)),
           "teacher_minus_0.8ref": boot(lambda rows: F("teacher")(rows) - 0.8 * F("ref")(rows))}
    res["floor_ref_met"] = res["teacher_minus_0.8ref"][0] >= 0
    if args.student:
        res["student_microF1"] = boot(F("student")); res["teacher_minus_student"] = boot(lambda rows: F("teacher")(rows) - F("student")(rows))
        res["floor_gap_met"] = res["teacher_minus_student"][0] >= 0.03
        res["adequacy"] = "adequate" if res["floor_ref_met"] and res["floor_gap_met"] else "conditional" if (res["floor_ref_met"] or res["floor_gap_met"]) else "inadequate"
    Path(args.out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k != "ret_val_curve"}, indent=1))


if __name__ == "__main__":
    main()
