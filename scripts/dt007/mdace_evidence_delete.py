#!/usr/bin/env python3
"""DT-007 Stage E, the deletion pass (E-D1; PLAN/DT-007-EXPLAIN.md §7 item 7, pre-registered 2026-11-01 18:56 EST before any Stage E
output): D1's gold-evidence deletion test on MDACE in the students' training format, on own heads. One model on the MDACE set,
TEACHER-FORCED on the teacher's own MDACE traces. Numbers and code strings only; no text is printed or stored.

A copy of scripts/dt007/evidence_delete.py's `run` (locked; Amendment D1-2's token-level filler; its helpers are imported unchanged:
control_runs, run_lengths, token_edit, FILLER, and Stage B's toks_in / union / build_pools) with these differences and no others (plus --shard i/n, which only splits the inputs over jobs):
  * the task is `icd` (the training prompt and extractor) instead of `codiesp`;
  * every event gets the CodiEsp adapter's site tag (mdace_io.tag_sites);
  * the document region is the note (mdace_io.regions), the gold spans are evidence.json's offsets into note.txt, with Stage B's
    mapping check against note.txt (mdace_io.mapping);
  * the mediation heads are the arm's own P1 pool from --own-sets, here the in-domain MIMIC ranking (the teacher: its prose-time set).

  python scripts/dt007/mdace_evidence_delete.py --arm Qwen3-4B__mech__s0 --model $A/DT-001/runs/Qwen3-4B__mech__s0/final \
      --data $D/data/mimic3/mdace/k --run-dir $A/DT-007/E/teacher/GEN-mdace --sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json \
      --own-sets $A/HD-S-Qwen3-4B__mech__s0/head_sets_contrast.json --out $A/DT-007/E/D1/Qwen3-4B__mech__s0/mdace
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[2] / "src"))
import evidence_delete as ED                                               # noqa: E402  (the locked D1 helpers, unchanged)
import evidence_heads as EH                                                # noqa: E402  (the locked Stage B helpers, unchanged)
import mdace_io as MI                                                      # noqa: E402

WINDOW = EH.WINDOW
RULE = "PLAN/DT-007-EXPLAIN.md §7 item 7 (pre-registered 2026-11-01 18:56 EST; D1 §6a with Amendment D1-2)"


def run(args):
    import torch
    from attribute_heads import Scorer, build_sequence, load_model, log    # noqa: E402
    from knockin_bins import prefill, restore                               # noqa: E402
    from mistill.intervene import HeadTap                                   # noqa: E402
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
    log(f"E-D1 evidence delete: {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    spans = MI.load_evidence(data)                                                                   # E: evidence.json
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    fid = tok(ED.FILLER, add_special_tokens=False)["input_ids"]
    assert len(fid) == 1, f"the filler {ED.FILLER!r} is not one token: {fid}"
    fid = fid[0]
    pools = EH.build_pools(args, L, H)
    med = pools["teacher"]["locus"] if "teacher" in pools else pools["own"]["P1"]
    med_heads = sorted(tuple(int(v) for v in h[1:].split("H")) for h in med)
    tap = HeadTap(model); tap.attach(); scorer = Scorer(model, tap)
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps({"arm": args.arm, "model": args.model, "batch": data.name, "run_dir": str(rund), "mediation_heads": [f"L{l}H{h}" for l, h in med_heads],
                                                   "mediation_pool": "teacher locus (prose-time set)" if "teacher" in pools else "own P1 (in-domain MIMIC ranking)",
                                                   "own_sets": args.own_sets, "window": WINDOW, "filler_id": int(fid), "task": "icd", "rule": RULE}, indent=1))
    inv = task.load_inventory(data, tok)
    for m in todo:
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        doc = m.get("source_id") or ex.split("_", 1)[1]
        note = (data / ex / "note.txt").read_text()                                                 # E: the note
        gold = set(m["gold"])
        code_spans = {c: spans[ex][c] for c in sorted(gold) if spans.get(ex, {}).get(c)}
        sp = MI.regions(prompt); d0, d1 = sp["doc"]                                                 # E: the ICD prompt's regions
        rec = {"input": ex, "doc": doc, "mapping": MI.mapping(prompt, note, code_spans, sp)}
        if not rec["mapping"]["doc_equal"] or rec["mapping"]["n_ok"] != rec["mapping"]["n_spans"]:
            rec["skipped"] = "mapping mismatch"; (out / f"{ex}.json").write_text(json.dumps(rec)); log(f"{ex}: MAPPING MISMATCH (not measured)"); continue
        events, _ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
        MI.tag_sites(events, trace, tok)                                                            # E: the site tag
        groups = defaultdict(list)
        for e in events:
            if e.kind in ("P1", "P2C") and (getattr(e, "site", "") or "") == "trace" and e.code in code_spans:
                groups[e.code].append(e)
        ids_cpu, n_prompt = build_sequence(tok, prompt, trace); ids = ids_cpu.to(model.device)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids_cpu[0, :n_prompt].tolist(), "templated prompt tokens differ from build_sequence"
        p0 = text.index(prompt); S = np.array([a for a, _ in enc["offset_mapping"]]); E = np.array([b for _, b in enc["offset_mapping"]])
        doc_tok = EH.toks_in(S, E, p0 + d0, p0 + d1)
        gold_tok = EH.union(*[EH.toks_in(S, E, p0 + d0 + a, p0 + d0 + b) for v in code_spans.values() for a, b in v])
        recs = []
        if groups:
            tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
            cache, snap = prefill(model, ids, tap)
            for c in sorted(groups):
                evs = sorted(groups[c], key=lambda e: e.q)
                span_toks = [EH.toks_in(S, E, p0 + d0 + a, p0 + d0 + b) for a, b in code_spans[c]]
                ev_pos = sorted({int(t) for st in span_toks for t in st})
                rng = np.random.default_rng(int.from_bytes((ex + c).encode()[-6:], "little"))
                runs = ED.control_runs(doc_tok, gold_tok, ED.run_lengths(ev_pos), rng)         # matched to the evidence's own token runs
                base = {"code": c, "n_spans": len(code_spans[c]), "k_tokens": len(ev_pos)}
                if not ev_pos or runs is None:
                    st = "evidence_no_tokens" if not ev_pos else "control_no_control"
                    recs += [{**base, "kind": e.kind, "q": int(e.q), "status": st} for e in evs]; continue
                ct_pos = sorted({i for i0, i1 in runs for i in range(i0, i1 + 1)}); base["k_control"] = len(ct_pos)
                a0 = min(ev_pos[0], ct_pos[0]); qas = [n_prompt + e.q for e in evs]
                keep = torch.as_tensor([qa - a0 for qa in qas], device=model.device)

                def read(ids_x, spec=None):
                    restore(cache, snap); scorer.crop_to(cache, a0)
                    x = ids_x[:, a0:max(qas) + 1]
                    if spec is not None:
                        with tap.patching(spec):
                            lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0].float()
                    else:
                        lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0].float()
                    return [float(Scorer.margin(lg[j], e.target_id, e.competitor_ids)) for j, e in enumerate(evs)]

                p1_pos = sorted({p - a0 for e, qa in zip(evs, qas) if e.kind == "P1" for p in window_positions(qa, WINDOW, n_prompt) + [qa]})
                spec = tap.spec_for(med_heads, p1_pos) if p1_pos else None
                ids_ev, ids_ct = ED.token_edit(ids, ev_pos, fid), ED.token_edit(ids, ct_pos, fid)
                m_id, m_ev, m_ct = read(ids), read(ids_ev), read(ids_ct)
                if spec is not None:
                    a_id, a_ev, a_ct = read(ids, spec), read(ids_ev, spec), read(ids_ct, spec)
                else:
                    a_id = a_ev = a_ct = [None] * len(evs)
                for j, e in enumerate(evs):
                    p1 = e.kind == "P1"
                    recs.append({**base, "kind": e.kind, "q": int(e.q), "status": "ok", "crop": int(a0), "m_ident": m_id[j], "m_evidence": m_ev[j],
                                 "m_control": m_ct[j], "m_ident_abl": a_id[j] if p1 else None, "m_evidence_abl": a_ev[j] if p1 else None,
                                 "m_control_abl": a_ct[j] if p1 else None})
            restore(cache, snap); del cache, snap
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        ok = [r for r in recs if r["status"] == "ok"]
        rec.update({"n_prompt": n_prompt, "T": int(ids.shape[1]), "n_codes": len(groups), "events": recs, "seconds": round(time.time() - t0, 1)})
        tmp = out / f"{ex}.json.tmp"; tmp.write_text(json.dumps(rec)); tmp.replace(out / f"{ex}.json")
        log(f"{ex}: {len(groups)} codes, {len(ok)} / {len(recs)} events read, {rec['seconds']}s")
    if all((out / f"{m['example_id']}.json").exists() for m in man):
        (out / "DONE").write_text(f"{len(man)}\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True); ap.add_argument("--model", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sup-sets", default=""); ap.add_argument("--own-sets", default=""); ap.add_argument("--run-config", default="")
    ap.add_argument("--teacher-config", default=""); ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shard", default="", help="i/n: every n-th input of the manifest (parallel jobs on one arm)")
    a = ap.parse_args()
    assert a.teacher_config or (a.sup_sets and a.own_sets), "a student run needs --sup-sets and --own-sets; the teacher run needs --teacher-config"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
