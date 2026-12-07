"""DT-005 reassessment (a) + (b), record §4.9: native behaviour of the teacher and the untrained students on their OWN generations
(no teacher context), and decision accuracy at the structural P2C pairs of each model's own trace. Descriptive; paired student -
teacher differences with a bootstrap over inputs (10,000). Run on AICR CPU with the mistill env (the adapters and a tokenizer --
the Qwen3-14B tokenizer for every model's text: only the items and their order matter here, not a model's token positions).

  python scripts/dt005/reassess_native.py --artifacts $D/artifacts/DT-005 --data $D/data --tok $D/models/Qwen3-14B --out <prefix>

EURLEX: micro-F1 / precision / recall; false positives split into near-misses (a EuroVoc broader / narrower / sibling of a gold
concept among the candidates) and others; false negatives split into retrieval misses (gold not among the candidates),
substitutions (a related concept emitted instead) and plain misses. Decision accuracy: at the adapter's final-site P2C pairs
(X kept, Y named and dropped, taxonomy-related) with exactly one of X / Y gold, the share with X gold.
Programming: pass@1 from the sandbox results; on tasks the teacher passes and the model fails, the failure class (no code /
timeout / an exception other than AssertionError / assertion only) and whether the program's module-qualified calls depart from the
canonical solution's within a module both use. Decision accuracy: at the final-site P2C pairs (X called, Y named, same module, not
called) with exactly one of X / Y called in the canonical solution, the share with X canonical.
First mention (both tasks; the measured populations `eurlex_to` / `bigcodebench_tci`): "kept / dropped" needs the final answer there --
among the model's own first-mention P2C pairs with exactly one of X / Y kept (in the final list / called in the final code) and exactly
one gold, the share where the kept one is gold (operational definition fixed 2026-10-27 17:55 EDT, commit 83b407b, before this output).
➕ EURLEX micro-F1 on finished answers only (answer_valid), paired with the teacher on the inputs both finished: a model that runs out of
the 16,384-token budget scores an empty list."""
import argparse, ast, json, random, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
from mistill.tasks import get_task               # noqa: E402
from mistill.tasks import bigcodebench as bcb    # noqa: E402

MODELS = (("teacher", "TR"), ("Qwen3-4B", "ST"), ("SmolLM3-3B", "ST-SmolLM3-3B"), ("Qwen3-1.7B", "ST-Qwen3-1.7B"))
RELATED = {"broader", "narrower", "sibling"}


def boot(fn, inputs, n=10000, seed=0):
    rng = random.Random(seed)
    v = sorted(fn(rng.choices(inputs, k=len(inputs))) for _ in range(n))
    return [round(v[int(0.025 * n)], 3), round(v[int(0.975 * n) - 1], 3)]


def eurlex(args, tok):
    task = get_task("eurlex"); task_t = get_task("eurlex_to"); A = Path(args.artifacts) / "eurlex"; res = {}
    per = defaultdict(dict)                                     # model -> example -> stats
    for batch in ("b0", "b1"):
        data = Path(args.data) / "eurlex57k" / "screen" / batch
        man = {m["example_id"]: m for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
        inv = task.load_inventory(data, tok); inv_t = task_t.load_inventory(data, tok)
        for name, pre in MODELS:
            run = A / f"{pre}-{batch}"
            if not (run / "examples").exists():
                continue
            for ex, m in man.items():
                rp = run / "examples" / ex / "record.json"
                if not rp.exists():
                    continue
                rec = json.loads(rp.read_text()); trace = (run / "examples" / ex / "trace.txt").read_text()
                pred = rec.get("pred") or []
                pred = ast.literal_eval(pred) if isinstance(pred, str) else pred
                gold = [g for g in m["gold"]["titles"]]
                gf, pf = {g.casefold() for g in gold}, {p.casefold() for p in pred}
                ctx = task.example_context(inv, ex); by = {c["surface"].casefold(): c for c in ctx}
                tp = len(gf & pf); fp = [p for p in pred if p.casefold() not in gf]; fn = [g for g in gold if g.casefold() not in pf]
                near_fp = sum(any(by.get(p.casefold()) and by.get(g.casefold()) and task.relation(by[p.casefold()], by[g.casefold()]) in RELATED
                                  for g in gold) for p in fp)
                ret_miss = sum(g.casefold() not in by for g in fn)
                subst = sum(g.casefold() in by and any(by.get(p.casefold()) and task.relation(by[p.casefold()], by[g.casefold()]) in RELATED for p in pred)
                            for g in fn)
                _, summ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
                pairs = [(p["code_gold"], p["sibling_gold"]) for p in summ.get("p2c_pairs", [])]
                dec = [x for x, y in pairs if x != y]
                ev_t, _ = task_t.extract_events(trace, tok, task_t.example_context(inv_t, ex), m["gold"], seed=0, example_id=ex)
                tp_t = [(e.code.casefold(), e.sibling.casefold()) for e in ev_t if e.kind == "P2C" and (getattr(e, "site", "") or "") == "trace"]
                tdec = [(x in pf) == (x in gf) for x, y in tp_t if (x in pf) != (y in pf) and (x in gf) != (y in gf)]   # the kept one is gold
                per[name][(batch, ex)] = {"tp": tp, "n_pred": len(pred), "n_gold": len(gold), "fp": len(fp), "near_fp": near_fp, "fn": len(fn),
                                          "ret_miss": ret_miss, "subst": subst, "dec_right": sum(dec), "dec_n": len(dec), "pairs": len(pairs),
                                          "tdec_right": sum(tdec), "tdec_n": len(tdec), "tpairs": len(tp_t),
                                          "valid": rec.get("answer_valid") in (True, "True")}
    micro = lambda rows: (2 * sum(r["tp"] for r in rows) / max(sum(r["n_pred"] + r["n_gold"] for r in rows), 1))
    for name, rows in per.items():
        R = list(rows.values()); tp = sum(r["tp"] for r in R)
        res[name] = {"inputs": len(R), "valid": sum(r["valid"] for r in R), "micro_f1": round(micro(R), 3),
                     "precision": round(tp / max(sum(r["n_pred"] for r in R), 1), 3), "recall": round(tp / max(sum(r["n_gold"] for r in R), 1), 3),
                     "labels_per_input": round(st.fmean(r["n_pred"] for r in R), 2),
                     "fp": sum(r["fp"] for r in R), "fp_near_miss": sum(r["near_fp"] for r in R),
                     "fn": sum(r["fn"] for r in R), "fn_retrieval": sum(r["ret_miss"] for r in R), "fn_substitution": sum(r["subst"] for r in R),
                     "p2c_pairs": sum(r["pairs"] for r in R), "decided_pairs": sum(r["dec_n"] for r in R),
                     "decision_accuracy": round(sum(r["dec_right"] for r in R) / max(sum(r["dec_n"] for r in R), 1), 3),
                     "first_mention_p2c_pairs": sum(r["tpairs"] for r in R), "first_mention_decided_pairs": sum(r["tdec_n"] for r in R),
                     "first_mention_decision_accuracy": round(sum(r["tdec_right"] for r in R) / max(sum(r["tdec_n"] for r in R), 1), 3),
                     "micro_f1_finished_only": round(micro([r for r in R if r["valid"]]), 3)}
        if name != "teacher" and "teacher" in per:
            common = sorted(set(rows) & set(per["teacher"]))
            both = [k for k in common if rows[k]["valid"] and per["teacher"][k]["valid"]]
            d = lambda ks: micro([rows[k] for k in ks]) - micro([per["teacher"][k] for k in ks])
            res[name]["finished_both_inputs"] = len(both); res[name]["micro_f1_finished_both"] = round(micro([rows[k] for k in both]), 3)
            res[name]["teacher_micro_f1_finished_both"] = round(micro([per["teacher"][k] for k in both]), 3)
            res[name]["micro_f1_finished_both_minus_teacher"] = round(d(both), 3); res[name]["finished_both_ci95"] = boot(d, both)
            res[name]["micro_f1_minus_teacher"] = round(d(common), 3); res[name]["ci95"] = boot(d, common); res[name]["paired_inputs"] = len(common)
            da = lambda ks: (sum(rows[k]["dec_right"] for k in ks) / max(sum(rows[k]["dec_n"] for k in ks), 1)
                             - sum(per["teacher"][k]["dec_right"] for k in ks) / max(sum(per["teacher"][k]["dec_n"] for k in ks), 1))
            res[name]["decision_accuracy_minus_teacher"] = round(da(common), 3); res[name]["decision_ci95"] = boot(da, common)
            ta = lambda ks: (sum(rows[k]["tdec_right"] for k in ks) / max(sum(rows[k]["tdec_n"] for k in ks), 1)
                             - sum(per["teacher"][k]["tdec_right"] for k in ks) / max(sum(per["teacher"][k]["tdec_n"] for k in ks), 1))
            res[name]["first_mention_decision_accuracy_minus_teacher"] = round(ta(common), 3); res[name]["first_mention_decision_ci95"] = boot(ta, common)
    return res


def programming(args, tok):
    task = get_task("bigcodebench"); task_t = get_task("bigcodebench_tci"); A = Path(args.artifacts) / "bigcodebench"; res = {}
    ex_res = {}
    for f in A.glob("EXEC_RESULTS_*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            ex_res[r["key"]] = r
    cov = json.loads((Path(args.data) / "bigcodebench" / "call_coverage_canonical.json").read_text())["per_task"]
    canon = {t: set(v.get("qualified", {})) | set(v.get("from_imports", {}).values()) for t, v in cov.items()}
    per = defaultdict(dict)
    for batch in ("b0", "b1"):
        data = Path(args.data) / "bigcodebench" / "screen" / batch
        man = {m["example_id"]: m for m in map(json.loads, (data / "manifest.jsonl").read_text().splitlines())}
        inv = task.load_inventory(data, tok); inv_t = task_t.load_inventory(data, tok)
        for name, pre in MODELS:
            run = A / f"{pre}-{batch}"
            if not (run / "examples").exists():
                continue
            for ex, m in man.items():
                tp = run / "examples" / ex / "trace.txt"
                if not tp.exists():
                    continue
                r = ex_res.get(f"{run.name}/{ex}") or {"status": "unscored"}   # no sandbox result = a failure (as exec_generated's aggregate)
                trace = tp.read_text(); cc = canon.get(m["source_id"], set())
                ctx = task.example_context(inv, ex)
                _, summ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
                pairs = [(p["code"] in cc, p["sibling"] in cc) for p in summ.get("p2c_pairs", [])]
                dec = [x for x, y in pairs if x != y]
                span = bcb.final_code_span(trace); calls = set()
                if span:
                    code = trace[span[0]:span[1]]
                    mods, names = bcb.import_maps(code, ctx)
                    calls = {f"{mo}.{at}" for _, _, mo, at in bcb.code_calls(code, mods, names, ctx)[0]}
                mod_of = lambda c: c.rsplit(".", 1)[0]
                depart = any({c for c in calls if mod_of(c) == M} - cc and {c for c in cc if mod_of(c) == M} - calls
                             for M in {mod_of(c) for c in calls} & {mod_of(c) for c in cc})   # a module both use, different attributes
                ev_t, _ = task_t.extract_events(trace, tok, task_t.example_context(inv_t, ex), m["gold"], seed=0, example_id=ex)
                tp_t = [(e.code, e.sibling) for e in ev_t if e.kind == "P2C" and (getattr(e, "site", "") or "") == "trace"]
                tdec = [(x in calls) == (x in cc) for x, y in tp_t if (x in calls) != (y in calls) and (x in cc) != (y in cc)]
                cls = set(r.get("error_classes") or [])
                status = r.get("status")
                fclass = ("pass" if status == "pass" else "no_code" if status in ("no_code", "invalid", "unscored") else "timeout" if (status == "timeout" or "TimeoutError" in cls)
                          else "exception" if cls - {"AssertionError"} else "assertion")
                per[name][(batch, ex)] = {"pass": status == "pass", "fclass": fclass, "depart": depart, "dec_right": sum(dec), "dec_n": len(dec), "pairs": len(pairs),
                                          "tdec_right": sum(tdec), "tdec_n": len(tdec), "tpairs": len(tp_t)}
    for name, rows in per.items():
        R = list(rows.values())
        res[name] = {"inputs": len(R), "pass_at_1": round(st.fmean(r["pass"] for r in R), 3), "p2c_pairs": sum(r["pairs"] for r in R),
                     "decided_pairs": sum(r["dec_n"] for r in R),
                     "decision_accuracy": round(sum(r["dec_right"] for r in R) / max(sum(r["dec_n"] for r in R), 1), 3),
                     "first_mention_p2c_pairs": sum(r["tpairs"] for r in R), "first_mention_decided_pairs": sum(r["tdec_n"] for r in R),
                     "first_mention_decision_accuracy": round(sum(r["tdec_right"] for r in R) / max(sum(r["tdec_n"] for r in R), 1), 3)}
        if name != "teacher" and "teacher" in per:
            common = sorted(set(rows) & set(per["teacher"])); T = per["teacher"]
            d = lambda ks: st.fmean(rows[k]["pass"] for k in ks) - st.fmean(T[k]["pass"] for k in ks)
            res[name].update({"paired_inputs": len(common), "pass_minus_teacher": round(d(common), 3), "ci95": boot(d, common),
                              "teacher_pass_model_fail": sum(T[k]["pass"] and not rows[k]["pass"] for k in common),
                              "model_pass_teacher_fail": sum(rows[k]["pass"] and not T[k]["pass"] for k in common)})
            lost = [rows[k] for k in common if T[k]["pass"] and not rows[k]["pass"]]
            res[name]["lost_by_class"] = dict(Counter(r["fclass"] for r in lost))
            res[name]["lost_with_api_departure"] = sum(r["depart"] for r in lost)
            da = lambda ks: (sum(rows[k]["dec_right"] for k in ks) / max(sum(rows[k]["dec_n"] for k in ks), 1)
                             - sum(T[k]["dec_right"] for k in ks) / max(sum(T[k]["dec_n"] for k in ks), 1))
            res[name]["decision_accuracy_minus_teacher"] = round(da(common), 3); res[name]["decision_ci95"] = boot(da, common)
            ta = lambda ks: (sum(rows[k]["tdec_right"] for k in ks) / max(sum(rows[k]["tdec_n"] for k in ks), 1)
                             - sum(T[k]["tdec_right"] for k in ks) / max(sum(T[k]["tdec_n"] for k in ks), 1))
            res[name]["first_mention_decision_accuracy_minus_teacher"] = round(ta(common), 3); res[name]["first_mention_decision_ci95"] = boot(ta, common)
        res[name]["fail_by_class"] = dict(Counter(r["fclass"] for r in R if not r["pass"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--data", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    res = {"eurlex": eurlex(args, tok), "programming": programming(args, tok)}
    Path(args.out + ".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
