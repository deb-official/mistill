#!/usr/bin/env python3
"""DT-004 Stage-3 cost gate (PLAN/DT-004-GENERALITY.md §4; the lock brief's arithmetic): GPU-hours and Lambda dollars for the
campaign from MEASURED rates (the Stage-2 throughput table `artifacts/DT-004/smoke10/TIMING.jsonl` + the smoke's own files, or
`--rates` overrides) and the PLAN's counting formula, for one pool and for three. Every rate used is printed with its source
(measured / assumed), and nothing here decides anything: it feeds the lock brief and the user's U1 decision.

  python scripts/dt004/dt004_cost.py --smoke $D/artifacts/DT-004/smoke10 --n-train 2000 --n-val 300 --n-eval 1000 --n-pairs 60 --md $A/REBUTTAL/B2/cost_gate.md
"""
import argparse, json, statistics
from pathlib import Path

LAMBDA_H100_USD_H = 4.29          # 1x H100 SXM5 (PCIe 3.29); memory lambda-gpu-workflow
CONTINGENCY = 0.15


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def measured_rates(S):
    """Per-unit rates from the smoke directory; None where the smoke has not produced them."""
    S = Path(S); T = {r["step"]: r for r in jl(S / "TIMING.jsonl")}; n = next((r["n"] for r in T.values()), 10)
    r = {}
    gm = jl(S / "TR-011-smoke" / "gen_meta.jsonl")
    if gm and T.get("vllm_traces"):
        r["trace_s_per_q"] = (T["vllm_traces"]["wall_s"] / len(gm), "measured: vLLM wall / question incl. engine load, one chunk")
        r["gen_tokens_median"] = (statistics.median(g["n_gen_tokens"] for g in gm), "measured")
    metas = [json.loads(p.read_text()) for p in (S / "HD-MQ-smoke").glob("*/meta.json")]
    if metas:
        r["attr_s_per_q"] = (statistics.median(m["seconds"] for m in metas), "measured: attribute_heads --mode full, median s / question")
    if T.get("targets"):
        r["targets_s_per_q"] = (T["targets"]["wall_s"] / n, "measured: logit + mech targets wall / question incl. two model loads")
    for arm in ("mech", "vanilla"):
        mj = [x for x in jl(S / f"run_{arm}_smoke" / "metrics.jsonl") if x.get("kind") != "probe"]
        if mj and T.get(f"train_{arm}"):
            r[f"train_{arm}_s_per_step"] = (T[f"train_{arm}"]["wall_s"] / max(len(mj), 1), f"measured: wall / logged step incl. load (global batch 1 on the smoke; a batch-8 step scales ~linearly)")
    if T.get("eval_base"):
        r["eval_s_per_q"] = (T["eval_base"]["wall_s"] / n, "measured: vLLM eval + scoring + M1 wall / question incl. loads")
    for reg in ("prefill", "decode"):
        tj = jl(S / f"ef_{reg}_pace" / "timing.jsonl")
        if tj:
            r[f"hf_{reg}_s_per_slot"] = (statistics.median(x["wall_s"] for x in tj), f"measured: HF {reg} regime, s per (case, cond, arm) slot at N 1 on the clinical case")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", default=""); ap.add_argument("--rates", default="", help="JSON overrides {name: value}")
    ap.add_argument("--n-train", type=int, default=2000, help="traced / trained questions (sized at Stage 2 from the pace)")
    ap.add_argument("--n-rank", type=int, default=102); ap.add_argument("--n-val", type=int, default=300); ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--n-pairs", type=int, default=60, help="EF-MQ base cases"); ap.add_argument("--n-dev-pairs", type=int, default=30)
    ap.add_argument("--conds", type=int, default=4); ap.add_argument("--n-samples", type=int, default=4); ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--global-batch", type=int, default=8)
    ap.add_argument("--usd-h", type=float, default=LAMBDA_H100_USD_H); ap.add_argument("--md", default="")
    a = ap.parse_args()
    rates = measured_rates(a.smoke) if a.smoke else {}
    for k, v in (json.loads(a.rates) if a.rates else {}).items():
        rates[k] = (float(v), "override")
    assumed = {"trace_s_per_q": 60.0, "attr_s_per_q": 120.0, "targets_s_per_q": 20.0, "train_mech_s_per_step": 25.0, "train_vanilla_s_per_step": 12.0,
               "eval_s_per_q": 30.0, "hf_prefill_s_per_slot": 600.0, "hf_decode_s_per_slot": 400.0, "knockin_s_per_q": 300.0, "recovery_eval_s_per_q": 300.0, "hf_clinical_s_per_slot": None}
    def get(k):
        if k == "hf_clinical_s_per_slot" and k not in rates:       # B1's clinical slots (27.6k-token prompts) unless measured separately
            v, src = rates.get("hf_prefill_s_per_slot", (assumed["hf_prefill_s_per_slot"], "ASSUMED (no measurement)")); return v, src + " (= hf_prefill_s_per_slot)"
        return rates.get(k, (assumed[k], "ASSUMED (no measurement)"))
    lines = [f"# DT-004 cost-gate arithmetic ({'smoke ' + a.smoke if a.smoke else 'no smoke dir'}; PLAN §4 formula)", "", "## Rates", "", "| rate | value | source |", "|---|---|---|"]
    for k in assumed:
        v, src = get(k); lines.append(f"| {k} | {v:,.1f} | {src} |")
    H = {}
    H["traces (train+val+rank+dev)"] = (a.n_train + a.n_val + a.n_rank + 100) * get("trace_s_per_q")[0] / 3600
    H["rankings HD-MQ-dev + HD-MQ + HD-MQ-base (attr + knock-in)"] = (50 + 2 * a.n_rank) * (get("attr_s_per_q")[0] + get("knockin_s_per_q")[0]) / 3600
    H["targets (logit + mech)"] = a.n_train * get("targets_s_per_q")[0] / 3600
    steps = a.epochs * a.n_train / a.global_batch
    cell_mech = steps * get("train_mech_s_per_step")[0] * a.global_batch / 3600          # the smoke step is batch 1
    cell_van = steps * get("train_vanilla_s_per_step")[0] * a.global_batch / 3600
    val_eval = (a.n_val * get("eval_s_per_q")[0]) / 3600
    out = {}
    for pools in (1, 3):
        cells = {"seed0": {"vanilla": 1, "mech": 3 + 3 * pools}, "boundary": {"mech": 2}, "seeds12": {"vanilla": 2, "mech": 2 * (1 + pools)}}
        n_mech = sum(c.get("mech", 0) for c in cells.values()); n_van = sum(c.get("vanilla", 0) for c in cells.values())
        train = n_mech * cell_mech + n_van * cell_van
        vals = (n_mech + n_van) * val_eval
        chains = 3 * (1 + 1 + pools)
        chain_h = chains * a.n_rank * (get("attr_s_per_q")[0] + get("knockin_s_per_q")[0] + get("recovery_eval_s_per_q")[0]) / 3600
        test_eval = (3 * (1 + 1 + pools) + 1) * a.n_eval * get("eval_s_per_q")[0] / 3600
        behav = (3 * (1 + 1 + pools) + 1) * a.n_pairs * a.conds * a.n_samples * 15 / 3600       # vLLM pair generations ~15 s each
        causal_slots = lambda ck, cases: ck * cases * 2 * (3 + a.draws) * a.n_samples
        b2_causal = causal_slots(3, a.n_pairs) * get("hf_prefill_s_per_slot")[0] / a.n_samples / 3600
        b2_cal = causal_slots(1, a.n_dev_pairs) * get("hf_prefill_s_per_slot")[0] / a.n_samples / 3600
        b1 = (causal_slots(3, 19) + causal_slots(3, 33)) * get("hf_clinical_s_per_slot")[0] / a.n_samples / 3600
        fixed = H["traces (train+val+rank+dev)"] + H["rankings HD-MQ-dev + HD-MQ + HD-MQ-base (attr + knock-in)"] + H["targets (logit + mech)"]
        total = (fixed + train + vals + chain_h + test_eval + behav + b2_causal + b2_cal + b1) * (1 + CONTINGENCY)
        out[pools] = {"training runs": n_mech + n_van, "train_h": train, "val_eval_h": vals, "chains": chains, "chain_h": chain_h, "test_eval_h": test_eval,
                      "behav_h": behav, "b2_causal_h": b2_causal, "b2_cal_h": b2_cal, "b1_h": b1, "fixed_h": fixed, "total_h": total, "usd_if_all_on_lambda": total * a.usd_h}
    lines += ["", f"## Counts (n_train {a.n_train}, n_val {a.n_val}, n_eval {a.n_eval}, pairs {a.n_pairs} × {a.conds} conds × N {a.n_samples}, draws {a.draws}; cell = {a.epochs} epochs × {a.n_train} / batch {a.global_batch} = {steps:.0f} steps)", "",
              "| pools | training runs | train h | val evals h | chains | chain h | test eval h | behaviour h | B2 causal h | B2 calibration h | B1 h | fixed h | TOTAL h (+15 %) | $ if all on Lambda @ {:.2f}/h |".format(a.usd_h), "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pools, o in out.items():
        lines.append(f"| {pools} | {o['training runs']} | {o['train_h']:.0f} | {o['val_eval_h']:.0f} | {o['chains']} | {o['chain_h']:.0f} | {o['test_eval_h']:.0f} | {o['behav_h']:.0f} | {o['b2_causal_h']:.0f} | {o['b2_cal_h']:.0f} | {o['b1_h']:.0f} | {o['fixed_h']:.0f} | **{o['total_h']:.0f}** | {o['usd_if_all_on_lambda']:,.0f} |")
    lines += ["", "Free lanes (AICR rtx-batch / Explorer multigpu) carry traces, rankings, targets, chains, evaluations and the HF slots where their queues allow; the Lambda",
              "dollars above are the ceiling case in which every GPU-hour is rented. U1 (≈ $1.5k) is compared with the training cells + whatever the queues cannot absorb."]
    text = "\n".join(lines) + "\n"; print(text)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True); Path(a.md).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
