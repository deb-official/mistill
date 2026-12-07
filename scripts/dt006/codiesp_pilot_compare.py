#!/usr/bin/env python3
"""DT-006 CodiEsp pilot: THE comparison, frozen as one route before any pilot outcome (PLAN/DT-006-CODIESP.md §1 prediction, §3 "Pilot",
§7; the programming pilot's scripts/dt005/pilot_compare.py on the codiesp task -- its statistics are IMPORTED, not re-implemented).
Refuses to run unless pilot/THRESHOLDS.json exists (the author's "meaningful" / "acceptable", fixed before any outcome is read; the
DT-005 keys with `acceptable.microF1_change_min` in place of `pass1_change_min`) and the evaluation code still matches
pilot/ARTIFACTS.lock.json (codiesp_pilot_lock.py).

Arms: cotkd = Qwen3-4B__vanilla_ce__s{0,1}, mistill = Qwen3-4B__mech_ce_l0.1__s{0,1}, random = Qwen3-4B__mech_ce_randheads_pool0_l0.1__s{0,1}.
Primary: MISTILL − CoT-KD own-heads P2C recovery at k = 40 on b1 (k = 8 the prespecified sensitivity, the gate's own second k). Per input
the mean over its evaluable events (each run's CAUSAL-b1_P2C.json, screen_causal_read.py); per input the average over the two seed pairs
of the difference; the median over inputs. The sign test (two-sided, exact; zeros dropped) is the primary test, the Wilcoxon signed-rank
supporting, the bootstrap mean [95 %] a separate summary (inputs are the resampling unit -- CodiEsp has no near-duplicate groups, so every
input is its own group in pilot_compare.cluster_boot). Common support: inputs evaluable in both arms of both seed pairs; each seed pair's
paired comparison also reported. Random-head − CoT-KD and MISTILL − random-head on their declared supports, with the three-arm
intersection as a sensitivity; beside the ratio the raw knock-in gain in nats and P2 (descriptive). The §1 prediction (MISTILL > matched
RandHeads: median ≥ the vs-random minimum, both seed pairs positive) is read from the same table.
Native: pooled micro-F1 on the 100 `conf` inputs (GEN-conf/examples/<ex>/record.json; an invalid answer = an empty prediction) as
scripts/dt006/codiesp_transfer_read.py computes it (its arm_task / pooled_contrast: the seed-averaged pooled difference with the input
bootstrap, the per-input seed-averaged F1 difference's median / sign test / Wilcoxon), per arm beside the teacher and the reference of
NATIVE_conf.json when given; computed only when every run has every conf record; an arm with validity < 0.5 is excluded (reported).
"acceptable" = the seed-averaged MISTILL − CoT-KD micro-F1 change ≥ acceptable.microF1_change_min. With two seeds every interval is
conditional on these runs. Counts and rates only; no case text.

  python scripts/dt006/codiesp_pilot_compare.py --pilot $A/DT-006/codiesp/pilot --data $D/data/codiesp --repo . \
      --native-conf $A/DT-005/codiesp/NATIVE_conf.json --out $A/DT-006/codiesp/pilot/PILOT_RESULT
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt005")); sys.path.insert(0, str(HERE.parent))
import pilot_compare as PC                 # noqa: E402  (sign_test, cluster_boot, summary, contrast, raw_gain; SEEDS = (0, 1))
import codiesp_transfer_read as TR         # noqa: E402  (arm_task, pooled_contrast, boot_idx, micro; the gate's scoring)

ARMS = {"cotkd": "Qwen3-4B__vanilla_ce__s{}", "mistill": "Qwen3-4B__mech_ce_l0.1__s{}", "random": "Qwen3-4B__mech_ce_randheads_pool0_l0.1__s{}"}
CONTRASTS = [("mistill", "cotkd"), ("random", "cotkd"), ("mistill", "random")]
SEEDS = PC.SEEDS
KS_PRIMARY, KS_SENS = 40, 8
MIN_VALID = TR.MIN_VALID


class EveryInputItsOwnGroup:
    """pilot_compare.cluster_boot resamples near-duplicate groups (group_of[input]); CodiEsp has none, so the group of an input is itself."""

    def __getitem__(self, k):
        return k


def recovery_table(P, runs, groups):
    rec, raw, per_run = {}, {}, {}
    for kind, k in (("P2C", KS_PRIMARY), ("P2C", KS_SENS), ("P2", KS_PRIMARY), ("P2", KS_SENS)):
        key = f"{kind}@{k}"; vals = {}
        for arm, by_s in runs.items():
            vals[arm] = {}
            for s, run in by_s.items():
                c = json.loads((P / "eval" / run / f"CAUSAL-b1_{kind}.json").read_text())
                vals[arm][s] = {p["input"]: p[f"rec_global@{k}"] for p in c["per_input"] if p.get(f"rec_global@{k}") is not None}
                if kind == "P2C" and k == KS_PRIMARY:
                    per_run[run] = {x: c["summary"][x] for x in ("inputs_run", "inputs_evaluable", "events", "events_evaluable")}
        sup = lambda arms: sorted(set.intersection(*[set(vals[x][s]) for x in arms for s in SEEDS]))
        rec[key] = {f"{x}_minus_{y}": PC.contrast(vals, x, y, sup((x, y)), groups) for x, y in CONTRASTS}
        tri = sup(tuple(ARMS))
        rec[key]["three_arm_intersection"] = {f"{x}_minus_{y}": PC.contrast(vals, x, y, tri, groups) for x, y in CONTRASTS}
        if kind == "P2C":
            rg = {arm: {s: PC.raw_gain(P / "eval" / run, kind, k)[0] for s, run in by_s.items()} for arm, by_s in runs.items()}
            supr = lambda arms: sorted(set.intersection(*[set(rg[x][s]) for x in arms for s in SEEDS]))
            raw[key] = {f"{x}_minus_{y}": PC.contrast(rg, x, y, supr((x, y)), groups) for x, y in CONTRASTS}
    return rec, raw, per_run


def native_table(P, runs, man, native_conf):
    """Per run the conf micro-F1 (bootstrap over inputs), validity, cap rate, mean codes; the three seed-paired contrasts on the arms
    that are complete and valid; None entries where a run lacks records (the gate is then not computed and the runs are named)."""
    ids = [m["example_id"] for m in man]; idx = TR.boot_idx(len(ids))
    out = {"n_inputs": len(ids), "arms": {}, "pending": [], "excluded": [], "contrasts": {}}
    if native_conf:
        nat = json.loads(Path(native_conf).read_text())
        out["reference_microF1"] = nat.get("reference_microF1"); out["teacher_microF1"] = nat.get("teacher_microF1")
    task = {}
    for arm, by_s in runs.items():
        for s, run in by_s.items():
            t = TR.arm_task(P / "eval", run, man)
            if t is None:
                out["pending"].append(run); continue
            rows = np.array([t["per_input"][i] for i in ids], float); boots = np.array([TR.micro(rows[b]) for b in idx])
            out["arms"][run] = {"microF1": [TR.micro(rows), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                "valid_rate": t["valid_rate"], "cap_rate": t["cap_rate"], "mean_n_pred": t["mean_n_pred"]}
            if t["valid_rate"] < MIN_VALID:
                out["excluded"].append(run)
            else:
                task.setdefault(arm, {})[s] = t["per_input"]
    if out["pending"]:
        out["note"] = "every run needs a record for every conf input; the native gate is not computed"
        return out
    for x, y in CONTRASTS:
        A, B = task.get(x, {}), task.get(y, {})
        seeds = sorted(set(A) & set(B))
        out["contrasts"][f"{x}_minus_{y}"] = TR.pooled_contrast(A, B, ids, idx) if seeds else {"n_inputs": 0, "note": "no complete valid seed pair"}
    return out


def decide(res, T):
    p = res["recovery"][f"P2C@{KS_PRIMARY}"]["mistill_minus_cotkd"]; r = res["recovery"][f"P2C@{KS_PRIMARY}"]["mistill_minus_random"]
    M, A = T["meaningful"], T["acceptable"]
    both = M.get("both_seed_pairs_positive", True)
    seeds_pos = lambda c: all(c["per_seed_common"][s]["median"] is not None and c["per_seed_common"][s]["median"] > 0 for s in SEEDS)
    met = lambda c, mn: c["seed_averaged"]["median"] is not None and c["seed_averaged"]["median"] >= mn and (seeds_pos(c) or not both)
    dec = {"primary_median": p["seed_averaged"]["median"], "primary_min": M["mistill_minus_cotkd_median_min"], "primary_met": met(p, M["mistill_minus_cotkd_median_min"]),
           "vs_random_median": r["seed_averaged"]["median"], "vs_random_min": M["mistill_minus_random_median_min"], "vs_random_met": met(r, M["mistill_minus_random_median_min"])}
    dec["meaningful"] = dec["primary_met"] and dec["vs_random_met"]
    dec["plan_s1_prediction_met"] = dec["vs_random_met"]        # §1: MISTILL > matched RandHeads at k = 40, median >= the minimum, both seed pairs positive
    nc = res["native"].get("contrasts", {}).get("mistill_minus_cotkd", {})
    if nc.get("n_inputs"):
        dec.update({"microF1_change": nc["point"], "microF1_change_ci95": nc["ci95"], "microF1_min": A["microF1_change_min"], "acceptable": nc["point"] >= A["microF1_change_min"]})
    else:
        why = f"pending runs {res['native'].get('pending')}" if res["native"].get("pending") else f"excluded / incomplete arms {res['native'].get('excluded')}"
        dec.update({"microF1_min": A["microF1_change_min"], "acceptable": None, "acceptable_note": f"not computed: {why}"})
    return dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--data", required=True, help="data/codiesp (screen/conf/manifest.jsonl)")
    ap.add_argument("--repo", default="."); ap.add_argument("--out", required=True); ap.add_argument("--native-conf", default="", help="NATIVE_conf.json (teacher + reference beside the arms)")
    ap.add_argument("--test-no-lock", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    P, Dd, repo = Path(a.pilot), Path(a.data), Path(a.repo)
    tf = P / "THRESHOLDS.json"
    if not tf.exists():
        print("no pilot/THRESHOLDS.json: the author fixes 'meaningful' and 'acceptable' before any outcome is read -- not comparing"); return 2
    T = json.loads(tf.read_text())
    assert "microF1_change_min" in T.get("acceptable", {}), "THRESHOLDS.json: acceptable.microF1_change_min is the codiesp key"
    code = {}
    if not a.test_no_lock:
        L = json.loads((P / "ARTIFACTS.lock.json").read_text())
        code = {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() == h for f, h in L["code_sha256"].items()}
        if not all(code.values()):
            print("evaluation / analysis code differs from ARTIFACTS.lock.json:", [f for f, ok in code.items() if not ok]); return 3
    man = [json.loads(l) for l in (Dd / "screen" / "conf" / "manifest.jsonl").read_text().splitlines() if l.strip()]
    runs = {arm: {s: pat.format(s) for s in SEEDS} for arm, pat in ARMS.items()}
    missing = [run for by_s in runs.values() for run in by_s.values() if not (P / "eval" / run / "CAUSAL-b1_P2C.json").exists()]
    if missing:
        print("runs without CAUSAL-b1_P2C.json (the evaluation is incomplete):", missing); return 4
    groups = EveryInputItsOwnGroup()
    res = {"thresholds": T, "code_matches_lock": code, "rule": "PLAN/DT-006-CODIESP.md §1 / §3 / §7; pilot_compare.py's statistics on the codiesp arms"}
    rec, raw, per_run = recovery_table(P, runs, groups)
    res.update({"runs": per_run, "recovery": rec, "raw_gain_nats": raw})
    res["native"] = native_table(P, runs, man, a.native_conf)
    res["decision"] = decide(res, T)
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md = [f"# CodiEsp pilot — the frozen comparison (thresholds fixed {T.get('fixed_at', '?')} by {T.get('fixed_by', '?')})\n",
          "| Readout | Contrast | Support | Seed-averaged median | Bootstrap mean [95%] | Inputs above | Sign test p (+ / −) | Wilcoxon p | Seed 0 median · seed 1 median (common support) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for key, block in list(rec.items()) + [(f"raw gain (nats) {k}", v) for k, v in raw.items()]:
        for cname, c in block.items():
            if cname == "three_arm_intersection":
                continue
            s = c["seed_averaged"]
            if not s["n"]:
                md.append(f"| {key} | {cname} | 0 | — | — | — | — | — | — |"); continue
            md.append(f"| {key} | {cname} | {c['support']} | {s['median']:+.3f} | {f(s['mean_ci'])} | {s['inputs_above']} / {s['n']} | "
                      f"{s['sign']['p_two_sided']:.3g} ({s['sign']['pos']} / {s['sign']['neg']}) | {s['wilcoxon_p']:.3g} | "
                      f"{c['per_seed_common'][0]['median']:+.3f} · {c['per_seed_common'][1]['median']:+.3f} |")
    nt = res["native"]
    md += ["", f"**Native (conf, n = {nt['n_inputs']}).**" + (f" Reference micro-F1 {f(nt['reference_microF1'])}; teacher {f(nt['teacher_microF1'])}." if nt.get("reference_microF1") else ""),
           "| run | micro-F1 [95 %] | valid | cap | mean codes |", "|---|---|---|---|---|"]
    for run, v in nt["arms"].items():
        md.append(f"| {run}{' (EXCLUDED: validity < 0.5)' if run in nt['excluded'] else ''} | {f(v['microF1'])} | {v['valid_rate']:.2f} | {v['cap_rate']:.2f} | {v['mean_n_pred']:.1f} |")
    if nt.get("pending"):
        md.append(f"\npending runs (no conf records): {nt['pending']} — the native gate is not computed")
    else:
        md += ["", "| contrast (seed-paired) | pairs | Δ micro-F1 [95 %, inputs] | per pair | per-input median | above / below | sign p | Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]
        for g, c in nt["contrasts"].items():
            if not c.get("n_inputs"):
                md.append(f"| {g} | — | {c.get('note', 'n/a')} | | | | | |"); continue
            pi = c["per_input_f1_diff"]
            md.append(f"| {g} | {len(c['seeds'])} | {c['point']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {' / '.join(f'{v:+.3f}' for v in c['per_seed_pair'].values())} | "
                      f"{pi['median']:+.3f} | {pi['sign']['pos']} / {pi['sign']['neg']} | {pi['sign']['p_two_sided']:.3g} | {pi['wilcoxon_p']:.3g} |")
    md.append(f"\n**Decision under the author's thresholds:** {json.dumps(res['decision'])}. Significance alone does not decide; the §1 prediction is `plan_s1_prediction_met`.")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
