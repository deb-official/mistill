#!/usr/bin/env python3
"""DT-006 CodiEsp pilot -- THE read of the layer-matched random control (PLAN/DT-006-CODIESP.md §7, pre-registered 2026-10-31 ≈ 20:30 before
any control code or output). The pilot's statistics, IMPORTED from scripts/dt006/codiesp_pilot_compare.py (its recovery_table / native_table
on pilot_compare.py: per input the mean over its evaluable events, per input the average over the two seed pairs of the difference, the
median over the common support of both seed pairs, the sign test primary, Wilcoxon supporting, the bootstrap mean a separate summary), run on
four arms: cotkd, mistill, random (pool 0, the pilot's) and lm = Qwen3-4B__mech_ce_randheads_lm0_l0.1__s{0,1} (the layer-matched pool,
scripts/dt006/codiesp_lm_pool.py). Contrasts: mistill − lm (PRIMARY, own-heads P2C recovery at k = 40 on b1), random − lm (the layer-footprint
effect between two random pools), lm − cotkd; k = 8, the P2 kind and raw nats beside; the native micro-F1 on conf descriptive.
Rule (the author's vs-random minimum, THRESHOLDS.json meaningful.mistill_minus_random_median_min = 0.015, as the unit):
  (a) mistill − lm median >= +unit and both seed pairs positive -> the RandHeads lead was the layer footprint; in MISTILL's layers the ranked
      heads beat random ones;
  (b) otherwise, and not (c)  -> the footprint explains the RandHeads lead; the ranked heads are no better than random heads in MISTILL's layers;
  (c) mistill − lm median <= −unit and both seed pairs negative -> not the footprint: training the ranked heads lowers the code-choice
      concentration relative to random heads even in the same layers.
The pilot's own verdict (not meaningful) is not revisited. Refuses unless pilot/LM_LOCK.json (codiesp_lm_lock.py) matches the code in --repo.
Counts and rates only; no case text.

  python scripts/dt006/codiesp_lm_compare.py --pilot $A/DT-006/codiesp/pilot --data $D/data/codiesp --repo . \
      --native-conf $A/DT-005/codiesp/NATIVE_conf.json --out $A/DT-006/codiesp/pilot/LM_RESULT
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt005")); sys.path.insert(0, str(HERE.parent))
import codiesp_pilot_compare as CPC        # noqa: E402  (recovery_table, native_table, EveryInputItsOwnGroup; SEEDS, KS)

LM = "Qwen3-4B__mech_ce_randheads_lm0_l0.1__s{}"
ARMS = dict(CPC.ARMS, lm=LM)
CONTRASTS = [("mistill", "lm"), ("random", "lm"), ("lm", "cotkd")]
SEEDS = CPC.SEEDS


def outcome(c, unit):
    med = c["seed_averaged"]["median"]; per = [c["per_seed_common"][s]["median"] for s in SEEDS]
    if med is None or any(p is None for p in per):
        return None, med, per
    if med >= unit and all(p > 0 for p in per):
        return "a", med, per
    if med <= -unit and all(p < 0 for p in per):
        return "c", med, per
    return "b", med, per


TEXT = {"a": "the RandHeads lead was the layer footprint; in MISTILL's layers the ranked heads beat random ones",
        "b": "the footprint explains the RandHeads lead; the ranked heads are no better than random heads in MISTILL's layers",
        "c": "not the footprint: training the ranked heads lowers the code-choice concentration relative to random heads even in the same layers"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--data", required=True, help="data/codiesp (screen/conf/manifest.jsonl)")
    ap.add_argument("--repo", default="."); ap.add_argument("--out", required=True); ap.add_argument("--native-conf", default="")
    ap.add_argument("--test-no-lock", action="store_true", help="synthetic tests only")
    a = ap.parse_args(argv)
    P, Dd, repo = Path(a.pilot), Path(a.data), Path(a.repo)
    T = json.loads((P / "THRESHOLDS.json").read_text()); unit = float(T["meaningful"]["mistill_minus_random_median_min"])
    code = {}
    if not a.test_no_lock:
        L = json.loads((P / "LM_LOCK.json").read_text())
        code = {f: hashlib.sha256((repo / f).read_bytes()).hexdigest() == h for f, h in L["code_sha256"].items()}
        if not all(code.values()):
            print("code differs from LM_LOCK.json:", [f for f, ok in code.items() if not ok]); return 3
    CPC.ARMS, CPC.CONTRASTS = ARMS, CONTRASTS               # the pilot's functions on the four arms (module-level lists they read)
    runs = {arm: {s: pat.format(s) for s in SEEDS} for arm, pat in ARMS.items()}
    missing = [run for by_s in runs.values() for run in by_s.values() if not (P / "eval" / run / "CAUSAL-b1_P2C.json").exists()]
    if missing:
        print("runs without CAUSAL-b1_P2C.json (the evaluation is incomplete):", missing); return 4
    man = [json.loads(l) for l in (Dd / "screen" / "conf" / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rec, raw, per_run = CPC.recovery_table(P, runs, CPC.EveryInputItsOwnGroup())
    res = {"rule": "PLAN/DT-006-CODIESP.md §7 (pre-registered 2026-10-31 ≈ 20:30): the layer-matched random control", "unit": unit,
           "code_matches_lock": code, "runs": per_run, "recovery": rec, "raw_gain_nats": raw}
    res["native"] = CPC.native_table(P, runs, man, a.native_conf)
    o, med, per = outcome(rec[f"P2C@{CPC.KS_PRIMARY}"]["mistill_minus_lm"], unit)
    res["decision"] = {"primary": "mistill_minus_lm own-heads P2C recovery at k = 40 on b1", "median": med, "per_seed_pair_median": per,
                       "outcome": o, "reading": TEXT.get(o, "not computed")}
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    md = ["# CodiEsp pilot — the layer-matched random control, the frozen read (PLAN §7, 2026-10-31)\n",
          "| Readout | Contrast | Support | Seed-averaged median | Bootstrap mean [95%] | Inputs above | Sign test p (+ / −) | Wilcoxon p | Seed 0 median · seed 1 median |",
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
    md += ["", f"**Native (conf, n = {nt['n_inputs']}), descriptive.**", "| run | micro-F1 [95 %] | valid | cap | mean codes |", "|---|---|---|---|---|"]
    for run, v in nt["arms"].items():
        md.append(f"| {run} | {f(v['microF1'])} | {v['valid_rate']:.2f} | {v['cap_rate']:.2f} | {v['mean_n_pred']:.1f} |")
    if nt.get("pending"):
        md.append(f"\npending runs (no conf records): {nt['pending']}")
    md.append(f"\n**Decision under the §7 rule (unit {unit}):** outcome **({o})** — {TEXT.get(o, 'not computed')}. "
              f"Primary mistill − lm median {med if med is None else f'{med:+.3f}'}, per seed pair {per}.")
    Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
