#!/usr/bin/env python3
"""DT-015 run C read (PLAN/DT-015-PLACEBO-R6.md §2.5), committed with the plan before any run C output.

Quantity and statistics are Part T's (scripts/dt012/read_t.py, imported, not copied): own-heads normalised P2C recovery
at k 40 (M4, `M6-<run>/`, the 150 test notes), per note as m4_paired.per_note (cfg "global", min-range 1.0); paired per
note; note-clustered means with the 10,000-draw bootstrap; m4_paired's sign test.

Arms (SmolLM3-3B, bf16 params, λ_p1 = λ_p2 = 0.1, seeds 0-2):
  PLA  SmolLM3-3B__mech_placebo_bf16_l0.1__s<s>   attention term only, at the placebo (non-decision) positions
  ATT  SmolLM3-3B__mech_attn__s<s>                 attention term only, at the decision positions (s0 exists, s1-s2 new)
  MIS  SmolLM3-3B__mech__s<s>                      MISTILL (attention + interaction)
  REF  SmolLM3-3B__vanilla_bf16__s<s>              CoT-KD

VALIDITY (before any reading; a failure makes the reading NOT READ):
  * every arm's dumped config.json: lambda_p1 = lambda_p2 = 0.1, bf16_params True, kl_mode, write_norm, epochs, lr,
    global_batch, student_head_sets equal across PLA / ATT / MIS (bf16/fp32 rule: configs, not labels); PLA and ATT
    terms 'attn'; PLA's mech_targets the placebo set with the dt015 wrapper marker;
  * every PLA / ATT run finished all 124 steps (its `done` file).

PRECONDITIONS: MIS − REF and ATT − REF clustered intervals above 0. If ATT − REF is not above 0 the primary is NOT READ
(no attention-only gain to locate), and only the secondary is reported.

PRIMARY (the attention-only gain, located): share_s = Δ(PLA_s − REF_s) / Δ(ATT_s − REF_s); pooled share = clustered
mean (PLA − REF) / clustered mean (ATT − REF); "below every ATT seed" = all 9 PLA-seed × ATT-seed pairs below (sign
p < 0.05), "not below any" = none of the 9.
  DECISION TOKENS MATTER   share ≤ 0.30 on all three seeds AND PLA below every ATT seed
  NOT NEEDED               pooled share ≥ 0.80 AND PLA not below any ATT seed
  PARTIAL                  otherwise
SECONDARY (Part T's statistic against MISTILL, the same rule as read_t): PLA and ATT, each as a variant of MISTILL.
BESIDE (deciding nothing): k 8, P2 k 40, task F1 (PLA − ATT, PLA − MIS, PLA − REF), valid-answer rate, attention-loss
levels (metrics.jsonl P1 / P2 of the last logged step).

BESIDE (amendment 3): the same primary rule on seeds 1-2 only (PLA s1, s2 vs ATT s1, s2, the same dt015 code; 4 pairs);
the placebo position-reuse share (events) from the match check.
VALIDITY adds (amendment 3): placebo_match.json verdict PASS (the placebo's effective training pairs equal ATT's in
number per pool and identity; scripts/dt015/match_check.py).

  python scripts/dt015/read_c.py --artifacts $A --runs $A/DT-001/runs --match $A/DT-015/placebo_match.json \
      --lock <read lock> --out $A/DT-015/C_RESULT
"""
from __future__ import annotations

import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "dt012"))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "src"))
from read_t import Cells, clustered, pair, strip, task, valid_rate  # noqa: E402
from boot_corpus_f1 import load_evals  # noqa: E402

ST = "SmolLM3-3B"
SEEDS = (0, 1, 2)
ARMS = {"PLA": "mech_placebo_bf16_l0.1", "ATT": "mech_attn", "MIS": "mech", "REF": "vanilla_bf16"}
MATCH = ("lambda_p1", "lambda_p2", "bf16_params", "kl_mode", "write_norm", "epochs", "lr", "global_batch",
         "student_head_sets", "positions", "lambda_kl")
STEPS = 124


def run(arm, s):
    return f"{ST}__{ARMS[arm]}__s{s}"


def check_configs(runs: Path):
    """The validity checks on the dumped configs and `done` files. Returns (met, report)."""
    rep, ok = {}, True
    cf = {}
    for arm in ("PLA", "ATT", "MIS"):
        for s in SEEDS:
            r = run(arm, s); d = runs / r
            if not (d / "config.json").exists():
                rep[r] = "missing"; ok = False; continue
            c = json.loads((d / "config.json").read_text()); cf[r] = c
            done = json.loads((d / "done").read_text()) if (d / "done").exists() else {}
            rep[r] = {k: c.get(k) for k in MATCH + ("terms", "mech_targets")} | {"steps": done.get("steps")}
            if c.get("lambda_p1") != 0.1 or c.get("lambda_p2") != 0.1 or c.get("bf16_params") is not True:
                ok = False; rep[r]["fail"] = "lambda / bf16"
            if arm in ("PLA", "ATT") and (c.get("terms") != "attn" or done.get("steps") != STEPS):
                ok = False; rep[r]["fail"] = "terms / steps"
            if arm == "PLA" and "dt015_placebo_wrapper" not in c:
                ok = False; rep[r]["fail"] = "no placebo wrapper marker"
    ref = next(iter(cf.values()), {})
    for r, c in cf.items():
        norm = lambda v: "/".join(v.rstrip("/").split("/")[-2:]) if isinstance(v, str) and v.startswith("/") else v  # box vs cluster roots
        diff = [k for k in MATCH if norm(c.get(k)) != norm(ref.get(k))]
        if diff:
            ok = False; rep[r] = rep[r] | {"differs": diff}
    return ok, rep


def share_block(cells, num_arm, den_arm, seeds=SEEDS):
    """share of num_arm's gain over REF in den_arm's, and the all-pairs comparison num vs den (Part T's rule; with
    seeds 1-2 only, the 4 pairs of the same-code seeds -- amendment 3)."""
    num = [pair(cells, run(num_arm, s), run("REF", s)) for s in seeds]
    den = [pair(cells, run(den_arm, s), run("REF", s)) for s in seeds]
    dcl, ncl = clustered(den), clustered(num)
    all9 = [pair(cells, run(num_arm, s), run(den_arm, t)) for s in seeds for t in seeds]
    shares = [None if (d["mean_delta"] is None or d["mean_delta"] <= 0 or n["mean_delta"] is None)
              else n["mean_delta"] / d["mean_delta"] for n, d in zip(num, den)]
    pooled = ncl["mean"] / dcl["mean"] if dcl["mean"] and dcl["mean"] > 0 else None
    below_every = all(p["below"] for p in all9); below_any = any(p["below"] for p in all9)
    return {"numerator": {"per_seed": [strip(p) for p in num], "clustered": ncl},
            "denominator": {"per_seed": [strip(p) for p in den], "clustered": dcl,
                            "met": dcl["ci95"][0] is not None and dcl["ci95"][0] > 0},
            "seeds": list(seeds), "all_pairs": [strip(p) for p in all9],
            "matched": clustered([pair(cells, run(num_arm, s), run(den_arm, s)) for s in seeds]),
            "share_per_seed": shares, "share_pooled": pooled,
            "below_every": below_every, "below_any": below_any}


def label(b, sup_name):
    if not b["denominator"]["met"]:
        return "NOT READ (the reference gain not detected)"
    sup = all(x is not None and x <= 0.30 for x in b["share_per_seed"]) and b["below_every"]
    nn = b["share_pooled"] is not None and b["share_pooled"] >= 0.80 and not b["below_any"]
    return sup_name if sup else ("not needed" if nn else "partial")


def last_losses(runs, r):
    f = runs / r / "metrics.jsonl"
    if not f.exists():
        return None
    last = json.loads(f.read_text().splitlines()[-1])
    return {k: last.get(k) for k in ("step", "ce", "kl", "P1", "P2", "rows")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--match", required=True)
    ap.add_argument("--lock", default=""); ap.add_argument("--repo", default=str(HERE.parents[2])); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.with_suffix(".json").exists():
        raise SystemExit(f"refusing to overwrite {out.with_suffix('.json')}")
    if a.lock:
        subprocess.run([sys.executable, str(HERE.parents[1] / "dt007" / "lock.py"), "check", "--lock", a.lock, "--repo", a.repo], check=True)
    art, runs = Path(a.artifacts), Path(a.runs)
    met, cfg_rep = check_configs(runs)
    match = json.loads(Path(a.match).read_text())
    if match.get("verdict") != "PASS":
        met = False
    res = {"rule": "PLAN/DT-015-PLACEBO-R6.md §2.5 with amendment 3", "lock": a.lock,
           "validity": {"met": met, "configs": cfg_rep, "placebo_match_verdict": match.get("verdict")},
           "placebo_reuse_share_events": match.get("reused_share"),
           "rows_per_pool_att_vs_pla": [match.get("pairs_att"), match.get("pairs_pla")]}
    if not met:
        res["reading"] = "NOT READ (validity)"
    else:
        cells = Cells(art); evals = load_evals(art, 150)
        pre = clustered([pair(cells, run("MIS", s), run("REF", s)) for s in SEEDS])
        res["precondition_mistill_minus_cotkd"] = pre
        prim = share_block(cells, "PLA", "ATT")
        prim["reading"] = label(prim, "decision tokens matter")
        res["primary_placebo_in_attention_only"] = prim
        s12 = share_block(cells, "PLA", "ATT", seeds=(1, 2))     # amendment 3: the same-code seeds only, beside
        s12["reading"] = label(s12, "decision tokens matter")
        res["beside_seeds_1_2_same_code"] = s12
        sec = {}
        for arm in ("PLA", "ATT"):
            b = share_block(cells, arm, "MIS")
            b["reading"] = label(b, "supported") if pre["ci95"][0] is not None and pre["ci95"][0] > 0 else "NOT READ"
            sec[arm] = b
        res["secondary_vs_mistill"] = sec
        bes = {}
        for kind, k in (("P2C", 8), ("P2", 40)):
            bes[f"{kind}_k{k}_PLA_minus_ATT"] = clustered([pair(cells, run("PLA", s), run("ATT", s), kind, k) for s in SEEDS])
            bes[f"{kind}_k{k}_PLA_minus_REF"] = clustered([pair(cells, run("PLA", s), run("REF", s), kind, k) for s in SEEDS])
            bes[f"{kind}_k{k}_ATT_minus_REF"] = clustered([pair(cells, run("ATT", s), run("REF", s), kind, k) for s in SEEDS])
        for x, y in (("PLA", "ATT"), ("PLA", "MIS"), ("PLA", "REF"), ("ATT", "REF")):
            bes[f"task_f1_{x}_minus_{y}"] = task(evals, ST, ARMS[x], ARMS[y])
        bes["valid_answer_rate"] = {run(arm, s): valid_rate(art, run(arm, s)) for arm in ("PLA", "ATT") for s in SEEDS}
        bes["last_logged_losses"] = {run(arm, s): last_losses(runs, run(arm, s)) for arm in ("PLA", "ATT", "MIS") for s in SEEDS}
        res["beside"] = bes
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    f = lambda x: "undef" if x is None else f"{x:.2f}"
    lines = [f"# DT-015 C read; validity met: {met}"]
    if met:
        lines.append(f"- placebo position reuse (events): {res['placebo_reuse_share_events']:.3f}")
        for name, b in [("PLA in ATT (primary)", res["primary_placebo_in_attention_only"]),
                        ("PLA in ATT, seeds 1-2 (same code; beside)", res["beside_seeds_1_2_same_code"])] + \
                       [(f"{k} in MIS (secondary)", v) for k, v in res["secondary_vs_mistill"].items()]:
            lines.append(f"- {name}: shares {' / '.join(f(x) for x in b['share_per_seed'])}, pooled {f(b['share_pooled'])}, "
                         f"below every {b['below_every']}, below any {b['below_any']} -> {b['reading']}")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
