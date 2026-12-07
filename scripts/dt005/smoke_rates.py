#!/usr/bin/env python3
"""DT-005 programming pilot (record §6.5, the author's §7.7): the throughput smoke -> measured rates -> the allocation across preparation,
training and evaluation, at the declared sizes. Reads <pilot>/SMOKE_LOG.jsonl (wall per stage), TR-smoke (trace lengths, valid rate),
EVENTS_smoke.json (the r1 first-mention yield per KodCode item), targets_* and no_events.json, runs/*_smoke/metrics.jsonl (s/step, peak GiB
per logged step) and SMOKE_mem_<arm>.txt (the GPU-memory trajectory). Rates are linear extrapolations from the smoke's slices (vLLM gets
faster per item in larger batches, so generation is conservative); the allocation is a planning estimate, not an envelope.
Writes <pilot>/SMOKE_RATES.{md,json}.

  python scripts/dt005/smoke_rates.py --pilot $A/DT-005/pilot --n-train 2000 --out $A/DT-005/pilot/SMOKE_RATES
"""
import argparse, json, statistics as st
from pathlib import Path

PRICE = {"H100 PCIe": 3.29, "H100 SXM5": 4.29}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-rank", type=int, default=100); ap.add_argument("--n-assess", type=int, default=80); ap.add_argument("--n-gen", type=int, default=180)
    a = ap.parse_args()
    P = Path(a.pilot)
    wall = {}
    for l in (P / "SMOKE_LOG.jsonl").read_text().splitlines():
        j = json.loads(l); wall[j["step"]] = (j["wall_s"], j["n"])
    recs = [json.loads((d / "record.json").read_text()) for d in sorted((P / "TR-smoke" / "examples").iterdir()) if (d / "record.json").exists()]
    valid = [r for r in recs if r.get("answer_valid") and r.get("think_closed") and not r.get("degenerate")]
    gen_tok = [r.get("n_gen_tokens", 0) for r in recs]
    ev = json.loads((P / "EVENTS_smoke.json").read_text())["rows"]
    p2c_t = [r.get("P2C_trace", 0) for r in ev]
    n_mech = len(list((P / "targets_mech_smoke").glob("*.mech.pt")))
    ne = json.loads((P / "targets_mech_smoke" / "no_events.json").read_text())
    train = {}
    for arm, pat in (("vanilla", "*vanilla_bcb*_smoke"), ("mech", "*mech_bcb_l*_smoke"), ("randheads", "*randheads*_smoke")):
        runs = [d for d in (P / "runs").glob(pat) if "randheads" not in d.name or arm == "randheads"]
        if arm == "mech":
            runs = [d for d in runs if "randheads" not in d.name]
        if not runs:
            continue
        m = [json.loads(l) for l in (runs[0] / "metrics.jsonl").read_text().splitlines() if '"step"' in l and '"elapsed"' in l]
        sps = [(b["elapsed"] - x["elapsed"]) / (b["step"] - x["step"]) for x, b in zip(m, m[1:]) if b["step"] > x["step"]]
        peaks = [x.get("peak_gib", 0) for x in m]
        mem = [int(l.split()[1]) for l in (P / f"SMOKE_mem_{arm}.txt").read_text().splitlines()] if (P / f"SMOKE_mem_{arm}.txt").exists() else []
        slope = (peaks[-1] - peaks[0]) / max(m[-1]["step"] - m[0]["step"], 1) if len(m) > 1 else 0.0
        train[arm] = {"s_per_step": round(st.median(sps), 2) if sps else None, "steps_logged": [x["step"] for x in m], "peak_gib_first_last": [round(peaks[0], 1), round(peaks[-1], 1)] if peaks else None,
                      "peak_gib_per_step": round(slope, 3), "nvidia_smi_max_gib": round(max(mem) / 1024, 1) if mem else None, "wall_s": wall.get(f"train_{arm}", (None,))[0]}
    steps = a.n_train * a.epochs // a.batch
    per = lambda k: wall[k][0] / max(wall[k][1], 1) if k in wall else None
    alloc = []
    def add(item, gpu_s, note):
        alloc.append({"item": item, "gpu_h": round(gpu_s / 3600, 2) if gpu_s is not None else None, "note": note})
    add(f"Teacher traces on {a.n_train} KodCode items", per("teacher_gen_kodcode") * a.n_train if per("teacher_gen_kodcode") else None, "linear from 100 (conservative: larger vLLM batches are faster per item)")
    add("Logit targets (top-32)", per("targets_logit") * a.n_train if per("targets_logit") else None, "teacher forward per trace")
    add("First-mention mech targets", per("targets_mech") * a.n_train if per("targets_mech") else None, "teacher forward + attention capture")
    for arm in ("vanilla", "mech", "randheads"):
        t = train.get(arm, {}).get("s_per_step")
        add(f"Training, {arm}, 2 seeds × {steps} steps", t * steps * 2 if t else None, "s/step from the smoke's 20 steps; + reloads for exact-resume segments in the attention arms")
    n_models = 7
    add(f"Own-heads ranking, {n_models} models × {a.n_rank} inputs", per("eval_rank_attribution") * a.n_rank * n_models if per("eval_rank_attribution") else None, "6 trained + the untrained base")
    add(f"Knock-in k = 29 / 40, {n_models} × {a.n_assess}", per("eval_knockin") * a.n_assess * n_models if per("eval_knockin") else None, "random and bottom controls in the same pass")
    add(f"M1 margins, {n_models} × {a.n_assess}", per("eval_m1") * a.n_assess * n_models if per("eval_m1") else None, "")
    add(f"Native generations, {n_models} × {a.n_gen}", per("eval_gen_b0") * a.n_gen * n_models if per("eval_gen_b0") else None, "pass@1 executed on AICR CPU in the sandbox (no GPU)")
    tot = sum(x["gpu_h"] for x in alloc if x["gpu_h"])
    res = {"smoke": {"kodcode_items": len(recs), "valid": len(valid), "gen_tokens_p50": st.median(gen_tok) if gen_tok else None,
                     "items_with_first_mention_P2C": sum(1 for x in p2c_t if x > 0), "first_mention_P2C_per_item_mean": round(st.mean(p2c_t), 2) if p2c_t else None,
                     "mech_target_files": n_mech, "no_events": ne.get("counts"), "n_usable": ne.get("n_usable"), "wall": wall, "train": train},
           "allocation": alloc, "total_gpu_h": round(tot, 1), "cost": {k: round(tot * v, 0) for k, v in PRICE.items()}, "sizes": vars(a)}
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    md = ["| Item | GPU-h (H100) | Basis |", "|---|---|---|"] + [f"| {x['item']} | {x['gpu_h']} | {x['note']} |" for x in alloc]
    md.append(f"| **Total** | **{round(tot, 1)}** | ≈ ${res['cost']['H100 PCIe']:.0f} (PCIe $3.29/h) – ${res['cost']['H100 SXM5']:.0f} (SXM $4.29/h) |")
    Path(a.out + ".md").write_text(json.dumps(res["smoke"], indent=1) + "\n\n" + "\n".join(md) + "\n")
    print(json.dumps(res["smoke"], indent=1)); print("\n".join(md))


if __name__ == "__main__":
    main()
