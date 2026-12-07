#!/usr/bin/env python3
"""The Stage-2 throughput table from the 10-question smoke (dt004_smoke.sbatch): per step the wall, the per-question pace,
the peak GPU memory, plus vLLM gen tok/s, HF steps/s per regime, the training step time; written as markdown for the memo /
the Stage-3 cost arithmetic (dt004_cost.py). Numbers only."""
import argparse, json, statistics
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args(); S = Path(a.smoke)
    T = {r["step"]: r for r in jl(S / "TIMING.jsonl")}
    n = next((r["n"] for r in T.values()), 10)
    rows = [f"# DT-004 Stage-2 throughput (smoke on {n} questions; {next((r['gpu'] for r in T.values()), '?')}; {next((r['host'] for r in T.values()), '?')})", "",
            "| step | wall s | per question s | peak GPU MiB | detail |", "|---|---|---|---|---|"]
    det = {}
    gm = jl(S / "TR-011-smoke" / "gen_meta.jsonl")
    if gm:
        toks = sum(g["n_gen_tokens"] for g in gm); wall = max((g.get("chunk_wall_s") or 0) for g in gm)
        det["vllm_traces"] = f"{len(gm)} traces, {toks:,} gen tokens, median {statistics.median(g['n_gen_tokens'] for g in gm):,.0f}/trace, {toks / max(wall, 1e-9):.0f} gen tok/s (one chunk), finish length {sum(g['finish'] == 'length' for g in gm)}"
    ev = json.loads((S / "events_smoke.json").read_text()) if (S / "events_smoke.json").exists() else []
    if ev:
        det["events"] = (f"valid {sum(r['answer_valid'] for r in ev)}/{len(ev)}, EM {sum(r['em'] for r in ev) / len(ev):.2f} F1 {sum(r['f1'] for r in ev) / len(ev):.2f}; P2 median {statistics.median(r['P2'] for r in ev)}, "
                         f"P2C>0 {sum(r['P2C'] > 0 for r in ev)}, answer in candidates {sum(r['answer_in_candidates'] for r in ev)}, extract s median {statistics.median(r['extract_s'] for r in ev)}")
    metas = [json.loads(p.read_text()) for p in (S / "HD-MQ-smoke").glob("*/meta.json")] if (S / "HD-MQ-smoke").exists() else []
    if metas:
        det["attribution"] = f"{len(metas)} questions, median {statistics.median(m['seconds'] for m in metas):.0f} s/question, events/question median {statistics.median(sum(m['summary'].get(k, 0) for k in ('P2', 'P2C', 'NULL')) for m in metas)}"
    for arm in ("mech", "vanilla"):
        mj = jl(S / f"run_{arm}_smoke" / "metrics.jsonl")
        steps = [r for r in mj if r.get("kind") != "probe" and "step_s" in r or ("loss" in r and r.get("kind") != "probe")]
        if mj:
            st = [r for r in mj if r.get("kind") != "probe"]
            if st and "wall_s" in st[-1]:
                det[f"train_{arm}"] = f"{len(st)} steps, wall/step {st[-1]['wall_s'] / max(len(st), 1):.0f} s (incl. load)"
            det.setdefault(f"train_{arm}", f"{len(st)} logged steps; last loss {st[-1].get('loss', float('nan')):.3f}" if st else "no steps")
    em = S / "eval_base" / "metrics.json"
    if em.exists():
        j = json.loads(em.read_text()); det["eval_base"] = f"base student: answer F1 {j.get('answer_f1', float('nan')):.3f} EM {j.get('answer_em', float('nan')):.3f} valid {j.get('answer_valid_rate', float('nan')):.2f} cap {j.get('hit_cap_rate', float('nan')):.2f} mean gen {j.get('mean_gen_tokens', float('nan')):.0f}"
    for reg in ("prefill", "decode"):
        tj = jl(S / f"ef_{reg}_pace" / "timing.jsonl")
        if tj:
            det[f"ef_{reg}"] = f"{len(tj)} slots: prefill s median {statistics.median(r['prefill_s'] for r in tj):.0f}, steps/s median {statistics.median(r['steps_per_s'] for r in tj):.1f}, wall median {statistics.median(r['wall_s'] for r in tj):.0f} s, prompt tokens {tj[0]['n_prompt_tokens']:,}"
    for step in ("render", "vllm_traces", "pack", "events", "attribution", "contrast", "targets", "train_mech", "train_vanilla", "eval_base", "ef_prefill", "ef_decode"):
        r = T.get(step)
        if r:
            rows.append(f"| {step} | {r['wall_s']} | {r['wall_s'] / n:.1f} | {r.get('peak_mib') or '—'} | {det.get(step, '')} |")
        elif step in det:
            rows.append(f"| {step} | — | — | — | {det[step]} |")
    text = "\n".join(rows) + "\n"; print(text)
    if a.md:
        Path(a.md).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
