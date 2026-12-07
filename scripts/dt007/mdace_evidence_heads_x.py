#!/usr/bin/env python3
"""DT-007 Stage F, the attention pass (PLAN/DT-007-EXPLAIN.md §7b, pre-registered before any Stage F output): Stage E's E-B2 instrument
(scripts/dt007/mdace_evidence_heads.py, locked by Stage E and not edited) for the 7-8B students of DT-006 Stage 1b / 1c -- Qwen3-8B,
Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B. One model on the MDACE set, TEACHER-FORCED on the teacher's own MDACE traces
(Stage E's pack, unchanged). Numbers and code strings only; no text is printed or stored.

`run` is Stage E's `run`, copied, with these differences and no others (tests/test_dt007_f.py derives this function from the locked
source by exactly these substitutions and asserts the two texts are equal):
  * --event-mode is passed to task.load_inventory (default `char` = Stage E; `token` = the prefix trie over the model's own
    tokenisation, the mode of every Llama-tokenizer student's training targets, head ranking and knock-in in Stage 1c);
  * the prompt is located in the templated chat text by `locate_prompt`: Stage E's text.index(prompt) when the template keeps the
    prompt verbatim (Qwen3, DeepSeek), and the prompt without its trailing whitespace when the template trims the user message
    (Llama-3.1 writes `content | trim`), the rule of Stage 1c's lock amendment 4 for targets.canonical_offsets;
  * the log label, and META.json records the event mode.
With --event-mode char on a model whose template keeps the prompt, the pass is Stage E's, input for input (the regression of §7b).

  python scripts/dt007/mdace_evidence_heads_x.py --arm Llama-3.1-8B-Instruct__mech_l0.03__s0 --model $A/DT-001/runs/<arm>/final \
      --data $D/data/mimic3/mdace/k --run-dir $A/DT-007/E/teacher/GEN-mdace --sup-sets $A/HD-S-Llama-3.1-8B-Instruct/head_sets_contrast.json \
      --own-sets $A/HD-S-<arm>/head_sets_contrast.json --run-config $A/DT-001/runs/<arm>/config.json --yarn-factor 1.0 --event-mode token \
      --out $A/DT-007/F/B2/<arm>/mdace
"""
import argparse, json, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[2] / "src"))
import evidence_heads as EH                                                # noqa: E402  (the locked Stage B helpers, unchanged)
import mdace_io as MI                                                      # noqa: E402
from mdace_evidence_heads import build_pools                               # noqa: E402  (Stage E's pool builder, unchanged)

RULE = "PLAN/DT-007-EXPLAIN.md §7b (Stage F, pre-registered 2026-11-11)"


def locate_prompt(text, prompt):
    """The prompt's offset in the templated chat text. Stage E's text.index(prompt) when the template keeps the prompt verbatim. A
    template that trims the user message holds the prompt without its trailing whitespace: it is located then, and must occur exactly
    once. Every category span of the pass ends at or before the instruction's last character (mdace_io.regions), so no span reaches
    the trimmed whitespace and the offsets are those of the untrimmed prompt."""
    if prompt in text:
        return text.index(prompt)
    core = prompt.rstrip()
    if not core or text.count(core) != 1:
        raise ValueError("the templated chat text does not hold the prompt, with or without its trailing whitespace, exactly once")
    return text.index(core)


def run(args):
    import torch
    from attribute_heads import build_sequence, load_model, log            # noqa: E402
    from mistill.attn_capture import AttentionCapture                       # noqa: E402
    from mistill.mech import window_positions                               # noqa: E402
    from mistill.tasks import get_task                                      # noqa: E402
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    task = get_task("icd"); data, rund = Path(args.data), Path(args.run_dir)                       # E: the clinical task
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if (rund / "examples" / m["example_id"] / "trace.txt").exists()]
    todo = [m for m in man if not (out / f"{m['example_id']}.json").exists()]
    if args.shard:                                                                                   # E: every n-th input (manifest order)
        i, n = (int(x) for x in args.shard.split("/")); pos = {m["example_id"]: j for j, m in enumerate(man)}
        todo = [m for m in todo if pos[m["example_id"]] % n == i]
    todo = todo[: args.limit or None]
    log(f"F-B2 evidence heads ({args.event_mode} events): {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    spans = MI.load_evidence(data)                                                                   # E: evidence.json
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    pools = build_pools(args, L, H)
    W = {(pn, kd): torch.as_tensor(EH.pool_matrix(pk[kd], L, H), dtype=torch.float32, device=model.device) for pn, pk in pools.items() for kd in pk}
    layers = sorted({l for (pn, kd), w in W.items() for l in range(L) if float(w[l].sum()) > 0})
    meta = {"arm": args.arm, "model": args.model, "batch": data.name, "run_dir": str(rund), "yarn_factor": args.yarn_factor, "window": EH.WINDOW, "k": EH.K_POOL,
            "tau": EH.TAU, "pools": pools, "layers": layers, "n_layers": L, "n_heads": H, "rule": RULE, "task": "icd",
            "own_sets": args.own_sets, "own_sets_cx": args.own_sets_cx, "event_mode": args.event_mode,
            "commit": subprocess.run(["git", "-C", str(HERE.parents[2]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps(meta, indent=1))
    inv = task.load_inventory(data, tok, mode=args.event_mode)                                      # F: the student's event mode
    t_run = time.time()
    for m in todo:
        if args.stop_after and time.time() - t_run > args.stop_after:
            log("wall budget spent; rerun to resume"); return 0
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        doc = m.get("source_id") or ex.split("_", 1)[1]
        note = (data / ex / "note.txt").read_text()                                                 # E: the note, not a raw CodiEsp file
        gold = set(m["gold"])
        code_spans = {c: spans[ex][c] for c in sorted(gold) if spans.get(ex, {}).get(c)}
        sp = MI.regions(prompt); d0, d1 = sp["doc"]                                                 # E: the ICD prompt's regions
        mapping = MI.mapping(prompt, note, code_spans, sp)
        rec = {"input": ex, "doc": doc, "mapping": mapping, "n_gold": len(gold), "n_evidenced_codes": len(code_spans)}
        if not mapping["doc_equal"] or mapping["n_ok"] != mapping["n_spans"]:
            rec["skipped"] = "mapping mismatch"; (out / f"{ex}.json").write_text(json.dumps(rec)); log(f"{ex}: MAPPING MISMATCH -- skipped"); continue
        ctx = task.example_context(inv, ex)
        events, _ = task.extract_events(trace, tok, ctx, m["gold"], seed=0, example_id=ex)
        MI.tag_sites(events, trace, tok)                                                            # E: the site tag
        sel = EH.select_events(events, set(code_spans), ex, args.max_p2)
        ids, n_prompt = build_sequence(tok, prompt, trace)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = locate_prompt(text, prompt)                                                            # F: a template may trim the prompt
        notes = [(b.start, b.end) for b in task.build_buckets(prompt, trace) if b.kind == "note"]
        stat, per = EH.category_index(enc["offset_mapping"], p0, sp, notes, code_spans)
        qs = EH.queries(sel, n_prompt, window_positions)
        rec.update({"n_prompt": n_prompt, "T": int(ids.shape[1]), "n_events": {k: sum(e.kind == k for e in sel) for k in ("P1", "P2C", "P2")},
                    "n_doc_tokens": int(len(stat["doc"])), "events": []})
        if not qs:
            rec["seconds"] = round(time.time() - t0, 1); (out / f"{ex}.json").write_text(json.dumps(rec)); continue
        positions = sorted({p for _, _, ps in qs for p in ps}); pidx = {p: i for i, p in enumerate(positions)}
        need = defaultdict(set)                                            # (panel, kind) -> positions that read it
        for _, role, ps in qs:
            for pn in pools:
                need[(pn, EH.kind_for(pools, pn, role))].update(ps)
        need = {k: sorted(v) for k, v in need.items()}
        pooled = {k: torch.zeros((len(v), ids.shape[1]), dtype=torch.float32, device=model.device) for k, v in need.items()}
        sel_idx = {k: torch.as_tensor([pidx[p] for p in v], device=model.device) for k, v in need.items()}
        cap = AttentionCapture(model, layers=layers, query_positions=positions)
        with torch.no_grad(), cap.capturing():
            model(input_ids=ids.to(model.device), logits_to_keep=1)
        for l in layers:
            rows = cap.attention_rows(l, positions, device=model.device)        # (H, Q, K) fp32
            for k, ix in sel_idx.items():
                w = W[k][l]
                if float(w.sum()) > 0:
                    pooled[k] += torch.einsum("h,hqk->qk", w, rows[:, ix, :])
            del rows
        cap.clear(); del cap
        prow = {k: {p: pooled[k][j] for j, p in enumerate(v)} for k, v in need.items()}
        to_t = lambda a: torch.as_tensor(a, device=model.device, dtype=torch.long)
        stat_t = {k: to_t(v) for k, v in stat.items()}; per_t = {g: {c: to_t(v) for c, v in d.items()} for g, d in per.items()}
        for i, role, ps in qs:
            e = sel[i]
            r = {"kind": e.kind, "role": role, "code": e.code, "q": int(e.q), "n_pos": len(ps),
                 "n": {"doc": int(len(stat["doc"])), "gold": int(len(per["gold"][e.code])), "gwin": int(len(per["gwin"][e.code])),
                       "other": int(len(per["other"][e.code])), "line": int(len(per["line"][e.code]))}, "mass": {}}
            for pn in pools:
                kd = EH.kind_for(pools, pn, role); acc = defaultdict(float)
                for p in ps:
                    for c, v in EH.masses(prow[(pn, kd)][p], stat_t, per_t, e.code, n_prompt, p).items():
                        acc[c] += v
                r["mass"][pn] = {c: round(acc[c], 7) for c in EH.CATS}
            rec["events"].append(r)
        rec["seconds"] = round(time.time() - t0, 1)
        tmp = out / f"{ex}.json.tmp"; tmp.write_text(json.dumps(rec)); tmp.replace(out / f"{ex}.json")
        del pooled, prow
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"{ex}: {len(sel)} events ({rec['n_events']}), {len(positions)} positions, {len(layers)} layers, {rec['seconds']}s")
    n_done = sum(1 for m in man if (out / f"{m['example_id']}.json").exists())
    if n_done == len(man):
        (out / "DONE").write_text(f"{n_done}\n")
    log(f"done: {n_done} / {len(man)}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True, help="the TEACHER's packed MDACE traces (Stage E's pack)"); ap.add_argument("--out", required=True)
    ap.add_argument("--sup-sets", default="", help="the untrained student's head sets, HD-S-<student>/head_sets_contrast.json")
    ap.add_argument("--own-sets", default="", help="the arm's in-domain MIMIC ranking (HD-S-<arm>)")
    ap.add_argument("--own-sets-cx", default="", help="unused in Stage F (no CodiEsp ranking of the 8B arms); kept for Stage E's build_pools")
    ap.add_argument("--run-config", default="", help="the arm's training config.json")
    ap.add_argument("--teacher-config", default="", help="DT-001/targets_mech_dtk/mech_config.json -> the teacher's pools (teacher run)")
    ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: the model's own tokenisation (cross-family students)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default="", help="i/n: every n-th input of the manifest (parallel jobs on one arm)"); ap.add_argument("--stop-after", type=float, default=0.0)
    a = ap.parse_args()
    assert a.teacher_config or (a.sup_sets and a.own_sets), "a student run needs --sup-sets and --own-sets; the teacher run needs --teacher-config"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
