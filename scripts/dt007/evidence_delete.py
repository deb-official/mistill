#!/usr/bin/env python3
"""DT-007 Stage D1 (PLAN/DT-007-EXPLAIN.md §6a, pre-registered 2026-11-01 14:27 EST before any D1 code or output; Amendment D1-2 14:50 EST,
before any real output): the gold-evidence deletion test, on own heads. One model on test250, TEACHER-FORCED on the teacher's own traces
(identical sequences for every arm). Numbers and code strings only; no text is printed or stored.

Per evidenced gold code c (a gold code with >= 1 mapped CodiEsp-X span; Stage B's mapping check) and its trace-site P1 / P2C events, at
the TOKEN level (Amendment D1-2: a text-level filler merges with CodiEsp's punctuation and was refused for most events in the smokes):
  evidence  every case-report token overlapping a gold span of c is replaced by the filler token (' -', the content of
            scripts/evidence_edit.filler_edit's filler); nothing is re-tokenised, the sequence length is unchanged by construction
  control   per evidence span's contiguous run of k tokens, a contiguous run of k case-report tokens overlapping NO gold span of the document
            (any code) nor another control run, replaced the same way; seeded per (document, code); 'no_control' when none fits
The margin is the paper's (attribute_heads.Scorer.margin: target logit - logsumexp(competitors)), read by cropping the cached clean prefill
to the earliest edited token and re-feeding through the code's last event (the identity re-feed is the reference), as evidence_edit.py does.
On own heads: the same three re-feeds with the arm's own P1 heads (the teacher: its prose-time set) mean-ablated (HeadTap, means from the
clean prefill) at the window positions (mech.window_positions, 8) and the event position of every P1 event of c.
Per event: m_ident, m_evidence, m_control, and the three under ablation (None for P2C events). The reader forms the normalised drops.

  python scripts/dt007/evidence_delete.py --arm Qwen3-4B__mech__s0 --model $A/DT-001/runs/Qwen3-4B__mech__s0/final \
      --data $D/data/codiesp/screen/test250 --run-dir $A/DT-006/codiesp/transfer/teacher/GEN-test250 --raw $D/data/codiesp/raw --split test \
      --sup-sets $A/HD-S-Qwen3-4B/head_sets_contrast.json --own-sets <own sets> --out $A/DT-007/D1/Qwen3-4B__mech__s0/test250
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parents[1] / "dt005" / "codiesp"))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import evidence_heads as EH                                                # noqa: E402  (the locked Stage B helpers, unchanged)
from codiesp_io import norm_code, read_text                                # noqa: E402

WINDOW = EH.WINDOW
FILLER = " -"                                                              # evidence_edit.filler_edit's filler content, one token


def control_runs(doc_tok, gold_tok, k_list, rng):
    """[(i0, i1)] contiguous token runs (inclusive), one per evidence span of k tokens: every token in the case report, none a gold token
    of the document, none already chosen. None when a run does not fit."""
    free = set(int(i) for i in doc_tok) - set(int(i) for i in gold_tok); taken, out = set(), []
    for k in k_list:
        starts = [i for i in sorted(free) if all((i + j) in free and (i + j) not in taken for j in range(k))]
        if not starts:
            return None
        i = int(rng.choice(starts)); out.append((i, i + k - 1)); taken.update(range(i, i + k))
    return out


def run_lengths(pos):
    """lengths of the maximal runs of consecutive integers in the sorted positions."""
    out, prev = [], None
    for p in pos:
        if prev is not None and p == prev + 1:
            out[-1] += 1
        else:
            out.append(1)
        prev = p
    return out


def token_edit(ids, positions, filler_id):
    """A copy of the (1, T) id tensor with `positions` replaced by the filler token."""
    e = ids.clone(); e[0, list(positions)] = filler_id
    return e


def run(args):
    import torch
    from attribute_heads import Scorer, build_sequence, load_model, log    # noqa: E402
    from knockin_bins import prefill, restore                               # noqa: E402
    from mistill.intervene import HeadTap                                   # noqa: E402
    from mistill.mech import window_positions                               # noqa: E402
    from mistill.tasks import get_task                                      # noqa: E402
    torch.backends.cuda.enable_cudnn_sdp(False)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    task = get_task("codiesp"); data, rund = Path(args.data), Path(args.run_dir)
    man = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines() if l.strip()]
    man = [m for m in man if (rund / "examples" / m["example_id"] / "trace.txt").exists()]
    todo = [m for m in man if not (out / f"{m['example_id']}.json").exists()][: args.limit or None]
    log(f"evidence delete: {args.arm} on {data.name}: {len(man)} inputs with a teacher trace, {len(todo)} to do")
    if not todo:
        return 0
    spans = EH.gold_spans(args.raw, args.split)
    model, tok = load_model(args.model, args.yarn_factor); torch.set_grad_enabled(False)
    H, L = model.config.num_attention_heads, model.config.num_hidden_layers
    fid = tok(FILLER, add_special_tokens=False)["input_ids"]
    assert len(fid) == 1, f"the filler {FILLER!r} is not one token: {fid}"
    fid = fid[0]
    pools = EH.build_pools(args, L, H)
    med = pools["teacher"]["locus"] if "teacher" in pools else pools["own"]["P1"]
    med_heads = sorted(tuple(int(v) for v in h[1:].split("H")) for h in med)
    tap = HeadTap(model); tap.attach(); scorer = Scorer(model, tap)
    if not (out / "META.json").exists():
        (out / "META.json").write_text(json.dumps({"arm": args.arm, "model": args.model, "batch": data.name, "run_dir": str(rund), "mediation_heads": [f"L{l}H{h}" for l, h in med_heads],
                                                   "mediation_pool": "teacher locus (prose-time set)" if "teacher" in pools else "own P1", "window": WINDOW, "filler_id": int(fid),
                                                   "rule": "PLAN/DT-007-EXPLAIN.md §6a (pre-registered 2026-11-01 14:27 EST; Amendment D1-2 14:50 EST)"}, indent=1))
    inv = task.load_inventory(data, tok)
    for m in todo:
        ex = m["example_id"]; t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text(); trace = (rund / "examples" / ex / "trace.txt").read_text()
        doc = m.get("source_id") or ex.split("_", 1)[1]
        gold = {norm_code(c) for c in (m["gold"]["codes"] if isinstance(m["gold"], dict) else m["gold"])}
        code_spans = {c: spans[(doc, c)] for c in sorted(gold) if spans.get((doc, c))}
        sp = task.spans_from_prompt(prompt); d0, d1 = sp["doc"]; raw_doc = read_text(args.raw, args.split, doc)
        n_spans = sum(len(v) for v in code_spans.values()); n_ok = sum(prompt[d0 + a:d0 + b] == raw_doc[a:b] for v in code_spans.values() for a, b in v)
        rec = {"input": ex, "doc": doc, "mapping": {"doc_equal": prompt[d0:d1] == raw_doc, "n_spans": n_spans, "n_ok": n_ok}}
        if not rec["mapping"]["doc_equal"] or n_ok != n_spans:
            rec["skipped"] = "mapping mismatch"; (out / f"{ex}.json").write_text(json.dumps(rec)); log(f"{ex}: MAPPING MISMATCH (not measured)"); continue
        events, _ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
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
                runs = control_runs(doc_tok, gold_tok, run_lengths(ev_pos), rng)               # matched to the evidence's own token runs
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
                ids_ev, ids_ct = token_edit(ids, ev_pos, fid), token_edit(ids, ct_pos, fid)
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
    ap.add_argument("--run-dir", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--out", required=True)
    ap.add_argument("--sup-sets", default=""); ap.add_argument("--own-sets", default=""); ap.add_argument("--run-config", default="")
    ap.add_argument("--teacher-config", default=""); ap.add_argument("--yarn-factor", type=float, default=2.0); ap.add_argument("--max-p2", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert a.teacher_config or (a.sup_sets and a.own_sets), "a student run needs --sup-sets and --own-sets; the teacher run needs --teacher-config"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
