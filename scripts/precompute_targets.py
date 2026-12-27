"""Precompute the teacher's targets for every trace.

Two kinds, selected by --mech:

  (default, DT-000 §0.4) LOGIT targets. Per trace: the teacher's top-k next-token distribution
  at every trace position (ids, log-probs, log tail mass) under teacher forcing on
  [chat(prompt) ; trace] -- the target of L_CoT's KL term in every arm. Stored as one .pt per
  example (~ T x 32 x 6 bytes, ~ 0.6 MB for a 3k-token trace). Attention and hidden-state
  targets are NOT precomputed for the feature-KD arm: rows at every position are too large to
  store, so that arm runs an online teacher.

  (--mech, DT-001 §2.1) EVENT-LEVEL targets for the MISTILL objective: per decision event, the
  teacher's pool-weighted attention over span buckets, its region mass and its write scalar
  (mistill.targets -> mech.PhaseTargets). Unlike feature-KD's, these are defined only at the
  ~200 supervised positions of a note rather than at all ~3,000, so they fit on disk (~1 MB a
  note) -- which is what lets the Mech arm train with NO online teacher, on one GPU.

Same-tokenizer students consume the logit positions directly (identical chat template and
tokenizer: verified in the tokenizer audit). A cross-family student cannot, and uses the
ULD term instead (train_student.py --kl-mode). The mech targets are tokenizer-invariant by
construction: every span, anchor and bucket is in canonical coordinates (the untemplated
`prompt + trace`), so the student reuses the teacher's spans and only re-derives its own
query positions and token ids.

Resumable per example; hash-verified inputs like the teacher runner.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attribute_heads import build_sequence, load_model, log  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.attn_capture import AttentionCapture  # noqa: E402
from mistill.buckets import token_bucket  # noqa: E402
from mistill.intervene import out_proj_module  # noqa: E402
from mistill.losses import teacher_topk  # noqa: E402
from mistill.tasks import TASK_NAMES, get_task  # noqa: E402


def sha16(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def encode_sequence(tok, prompt, trace, thinking=True):
    """ids, n_prompt, token char spans in [templated prompt ; trace], and that text.
    Mirrors train_student.encode_sequence exactly, so both sides index a sequence the same way."""
    kw = {"enable_thinking": True} if thinking else {}
    try:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    t = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
    ids = p["input_ids"] + t["input_ids"]
    off = [tuple(o) for o in p["offset_mapping"]] + [(a + len(text), b + len(text)) for a, b in t["offset_mapping"]]
    return ids, len(p["input_ids"]), off, text


def build_pools(head_sets, locus_sets, k, tau_scale, n_layers, n_heads, device, task=None):
    """The head pools this objective reads through, as {layer: (H,) weights}: the task's phase emission sets (contrast
    rankings; ICD: P1 / P2 / P2C) and, for a task with a locus phase, the locus set on the P1 window. Without a locus file
    the window falls back to the P1 emission set -- that is ablation D's condition, not the design, so it is logged loudly.
    A task without a locus (MuSiQue) loads no locus pool and no P1 pool (DT-004 E15 / R5)."""
    task = task or get_task("icd")
    pools, raw = {}, {}
    for kind in task.spec.pool_kinds:
        raw[kind] = M.head_pool(head_sets, kind, k=k, tau_scale=tau_scale)
    if task.spec.has_locus:
        if locus_sets is not None:
            raw[TG.LOCUS] = M.head_pool(locus_sets, "P1_locus", k=k, tau_scale=tau_scale)
        else:
            log("WARNING: no --locus-sets; the P1 window is supervised with the EMISSION set")
            raw[TG.LOCUS] = raw["P1"]
    for kind, w in raw.items():
        pools[kind] = M.pool_tensors(w, n_layers, n_heads, device=device)
    return pools, raw


CONTROL_KINDS = ("P1", "P2", "P2C")


def control_pools(raw, mode, pool_seed, n_heads, kinds=CONTROL_KINDS):
    """DT-009, the teacher-side control: the event pools `kinds` with the ranked heads replaced; every other pool (the
    locus pool of the P1 window) is kept. `uniform`: every head of the ranked pool's own layers, equal weights (the rule
    of the student-side uniform control, mistill.mech.resample_pool). `random`: the ranked pool's weight profile carried
    by heads drawn without replacement from the ranked pool's own layers, the ranked pool's heads excluded;
    random.Random(pool_seed * 104729 + kind offset), resample_pool's offsets."""
    import random as _random
    out = dict(raw)
    for kind in kinds:
        if kind not in raw:
            continue
        w = raw[kind]
        layers = sorted({M.parse_head(h)[0] for h in w})
        if mode == "uniform":
            heads = [f"L{l}H{h}" for l in layers for h in range(n_heads)]
            out[kind] = {h: 1.0 / len(heads) for h in heads}
        elif mode == "random":
            rng = _random.Random(pool_seed * 104729 + {"P1": 1, "P2": 2, "P2C": 3}.get(kind, 0))
            cand = [f"L{l}H{h}" for l in layers for h in range(n_heads) if f"L{l}H{h}" not in w]
            heads = rng.sample(cand, len(w))
            out[kind] = dict(zip(heads, sorted(w.values(), reverse=True)))
        else:
            raise ValueError(f"unknown teacher-heads mode {mode}")
    return out


def mech_targets_for(model, tok, prompt, trace, gold, inv, args, pools, layers, W_by_layer, n_heads, task=None, ex=None,
                     pools_ctl=None, terms=("attn", "write", "inter")):
    """The teacher's PhaseTargets for one trace, plus everything the student needs to rebuild
    the identical row layout and bucket axis."""
    ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, args.thinking)
    coff = TG.canonical_offsets(off, n_prompt, text, prompt)
    task = task or get_task("icd")
    buckets = task.build_buckets(prompt, trace)                              # canonical coordinates
    n_base = len(buckets)
    base_tb = torch.tensor(token_bucket(coff, buckets))
    t_enc = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
    ctx = task.example_context(inv, ex)
    events, summ = task.extract_events(trace, tok, ctx, gold=gold, seed=args.seed, example_id=ex)
    if getattr(args, "site", ""):                                            # DT-004 L3: trace-site events never enter targets
        events = [e for e in events if (getattr(e, "site", "") or "") == args.site]
    mevents = task.teacher_events(events, [tuple(o) for o in t_enc["offset_mapping"]], len(prompt), buckets, prompt + trace, ctx=summ)
    plan = TG.build_plan(mevents, coff, text=prompt + trace, window=args.window, lo=n_prompt, phases=task.spec.loss_phases,
                         phase_of=task.spec.phase_of, pool_of=task.spec.pool_of)
    if not plan.events:
        return None
    pos_all = plan.all_positions()

    x = torch.tensor([ids], device=model.device)
    cap = AttentionCapture(model, layers=layers, query_positions=pos_all)
    tap = TG.WriteTap(model, layers).attach(pos_all) if "write" in terms or "inter" in terms else None
    inner = getattr(model, "model", model)
    try:
        with cap.capturing(), torch.no_grad():
            h = inner(x).last_hidden_state[0]
    finally:
        if tap is not None:
            tap.remove()
    U = model.lm_head.weight

    def att_fn(layer, positions):
        return cap.attention_rows(layer, positions)

    def logits_fn(positions):
        with torch.no_grad():
            return model.lm_head(h[positions].to(U.dtype)).float()

    out, ctl = {}, {}
    for phase in task.spec.loss_phases:
        pt = TG.phase_targets(plan, phase, pools, att_fn, base_tb, coff, n_base, terms=terms,
                              z_fn=tap.at if tap is not None else None, W_by_layer=W_by_layer, U=U, logits_fn=logits_fn, n_heads=n_heads)
        if pt is None:
            continue
        out[phase] = {"p": pt.p.half().cpu(), "m": pt.m.float().cpu(), "c": pt.c.float().cpu(),
                      "rows": [(r.pos, r.pool, r.ev, r.w) for r in plan.rows[phase]],
                      "keys": TG.row_keys(plan, phase)}
        if pools_ctl is not None:                                            # DT-009: the same forward pass read through the control pools
            pc = TG.phase_targets(plan, phase, pools_ctl, att_fn, base_tb, coff, n_base, terms=terms,
                                  z_fn=tap.at if tap is not None else None, W_by_layer=W_by_layer, U=U, logits_fn=logits_fn, n_heads=n_heads)
            ctl[phase] = {"p": pc.p.half().cpu(), "m": pc.m.float().cpu(), "c": pc.c.float().cpu()}
    del cap, h
    return {"phases": out, "_ctl": ctl if pools_ctl is not None else None,
            "n_base": n_base, "n_buckets": n_base + len(M.EVENT_BUCKETS),
            "n_prompt": n_prompt, "n_tokens": len(ids),
            "events": [{"kind": e.kind, "code": e.code, "mention_index": e.mention_index,
                        "char_index": e.char_index, "anchor": e.anchor, "q": e.q,
                        "target_id": e.target_id, "competitor_ids": list(e.competitor_ids),
                        "spans": e.spans} for e in plan.events]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="shortlist set (manifest + prompt.txt)")
    ap.add_argument("--traces", required=True, help="teacher run dir (examples/<ex>/trace.txt + record.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--split", default="", help="manifest split to keep (the dtk manifest interleaves train/test)")
    ap.add_argument("--limit", type=int, default=0, help="first N examples AFTER --split and --shard")
    # --- mech targets (DT-001 §2.1)
    ap.add_argument("--mech", action="store_true", help="event-level MISTILL targets instead of logit top-k")
    ap.add_argument("--head-sets", default="", help="HD-002 head_sets_contrast.json (the teacher's w^T)")
    ap.add_argument("--locus-sets", default="", help="HD-002 head_sets_locus.json (the P1 window's pool)")
    ap.add_argument("--inventory", default="", help="default <data>/inventory.json")
    ap.add_argument("--event-mode", choices=["char", "token"], default="char")
    ap.add_argument("--k", type=int, default=40, help="head-pool size")
    ap.add_argument("--tau-scale", type=float, default=1.0, help="softmax temperature scale of the pool weights")
    ap.add_argument("--window", type=int, default=8, help="P1 locus window (positions before the event)")
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="thinking", action="store_false")
    ap.add_argument("--seed", type=int, default=0, help="the event extractor's null-position seed (nulls are unused here)")
    ap.add_argument("--site", default="", help="DT-004 MuSiQue: keep only decision events of this site (final = the answer line; memo B2 §1b, L3)")
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path")
    ap.add_argument("--teacher-heads", choices=["hd", "uniform", "random"], default="hd",
                    help="DT-009 teacher-side control: replace the ranked heads of the event pools (P1, P2, P2C; the window's locus pool is kept). "
                         "Writes TWO target sets: --out (p, m and c through the control pools) and --out-attn (p through the control pools, "
                         "m and c through the ranked pools). hd = the existing path, one set")
    ap.add_argument("--teacher-pool-seed", type=int, default=0, help="seed of the --teacher-heads random draw")
    ap.add_argument("--out-attn", default="", help="second output dir of a --teacher-heads control (required with it)")
    args = ap.parse_args()
    task = get_task(args.task)
    data, traces, out = Path(args.data), Path(args.traces), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = ".mech.pt" if args.mech else ".pt"
    assert not args.mech or args.head_sets, "--mech needs --head-sets"
    control = args.mech and args.teacher_heads != "hd"
    assert args.teacher_heads == "hd" or (args.mech and args.out_attn), "--teacher-heads needs --mech and --out-attn"
    out_attn = Path(args.out_attn) if control else None
    if control:
        out_attn.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    todo = []
    for j, m in enumerate(manifest):
        ex = m["example_id"]
        if args.split and m.get("split") != args.split:
            continue
        rec = traces / "examples" / ex / "record.json"
        if not rec.exists() or ((out / f"{ex}{suffix}").exists() and (not control or (out_attn / f"{ex}{suffix}").exists())):
            continue
        if args.shard:
            i, n = (int(x) for x in args.shard.split("/"))
            if j % n != i:
                continue
        r = json.loads(rec.read_text())
        if not (r.get("answer_valid") and r.get("think_closed")) or r.get("degenerate"):
            continue
        todo.append(m)
        if args.limit and len(todo) >= args.limit:
            break
    log(f"{len(manifest)} examples in manifest, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)

    pools = layers = W_by_layer = inv = None
    if args.mech:
        cfg = model.config
        n_heads = cfg.num_attention_heads
        head_sets = json.loads(Path(args.head_sets).read_text())
        locus_sets = json.loads(Path(args.locus_sets).read_text()) if args.locus_sets else None
        pools, raw = build_pools(head_sets, locus_sets, args.k, args.tau_scale,
                                 cfg.num_hidden_layers, n_heads, device=model.device, task=task)
        pools_ctl = raw_ctl = None
        if control:
            raw_ctl = control_pools(raw, args.teacher_heads, args.teacher_pool_seed, n_heads)
            pools_ctl = {kind: M.pool_tensors(w, cfg.num_hidden_layers, n_heads, device=model.device) for kind, w in raw_ctl.items()}
            assert {l for p in pools_ctl.values() for l in p} == {l for p in pools.values() for l in p}, "a control pool left the ranked pools' layers"
        layers = sorted({l for p in pools.values() for l in p})
        W_by_layer = {l: out_proj_module(model, l).weight for l in layers}
        inv = task.load_inventory(data, tok, mode=args.event_mode, inventory_path=args.inventory or None)
        meta = {"task": task.spec.name, "k": args.k, "tau_scale": args.tau_scale, "window": args.window, "event_mode": args.event_mode,
                "head_sets": str(args.head_sets), "head_sets_sha16": sha16(args.head_sets), "site": args.site,
                "locus_sets": str(args.locus_sets), "locus_sets_sha16": sha16(args.locus_sets) if args.locus_sets else "",
                "model": args.model, "yarn_factor": args.yarn_factor, "thinking": args.thinking,
                "n_layers": cfg.num_hidden_layers, "n_heads": n_heads, "layers": layers,
                "tok_fingerprint": TG.tokenizer_fingerprint(tok),
                "pools": {k: {h: float(x) for h, x in w.items()} for k, w in raw.items()}}
        if control:
            ctl_meta = {"teacher_heads": args.teacher_heads, "teacher_pool_seed": args.teacher_pool_seed, "control_kinds": list(CONTROL_KINDS),
                        "pools_ranked": meta["pools"], "pools": {k: {h: float(x) for h, x in w.items()} for k, w in raw_ctl.items()}}
            (out / "mech_config.json").write_text(json.dumps({**meta, **ctl_meta, "control_scope": "p, m and c through the control pools"}, indent=1))
            (out_attn / "mech_config.json").write_text(json.dumps({**meta, **ctl_meta, "control_scope": "p through the control pools; m and c through the ranked pools"}, indent=1))
            log(f"DT-009 teacher control: heads={args.teacher_heads} pool_seed={args.teacher_pool_seed} kinds={CONTROL_KINDS}; "
                + ", ".join(f"{k}:{len(w)}h/{len({M.parse_head(h)[0] for h in w})}L" for k, w in raw_ctl.items()) + f"; second set -> {out_attn}")
        else:
            (out / "mech_config.json").write_text(json.dumps(meta, indent=1))
        log(f"mech targets ({task.spec.name}): {len(getattr(inv, 'codes', getattr(inv, 'examples', [])))} inventory entries, pools "
            + ", ".join(f"{k}:{len(w)}h/{len({M.parse_head(h)[0] for h in w})}L" for k, w in raw.items())
            + f"; {len(layers)} layers captured, window {args.window}")

    t0 = time.time()
    for n, m in enumerate(todo, 1):
        if args.stop_after and time.time() - t0 > args.stop_after:
            log("wall budget spent; rerun to resume"); return 0
        ex = m["example_id"]
        prompt = (data / ex / "prompt.txt").read_text()
        assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == m["prompt_sha256"][:16], ex   # DT-005 manifests carry the full digest
        trace = (traces / "examples" / ex / "trace.txt").read_text()
        if args.mech:
            rec = mech_targets_for(model, tok, prompt, trace, m.get("gold", []), inv, args,
                                   pools, layers, W_by_layer, model.config.num_attention_heads, task=task, ex=ex,
                                   pools_ctl=pools_ctl if control else None)
            if rec is None:
                log(f"  {ex}: no locatable events; skipped"); continue
            rec["example_id"] = ex
            ctl = rec.pop("_ctl")
            if control:                                                      # two sets from one forward pass (see --teacher-heads)
                ranked = rec["phases"]
                r_all = {**rec, "phases": {ph: {**ranked[ph], **ctl[ph]} for ph in ranked}}
                r_att = {**rec, "phases": {ph: {**ranked[ph], "p": ctl[ph]["p"]} for ph in ranked}}
                for o, r in ((out_attn, r_att), (out, r_all)):               # --out last: its file is the resume marker of the pair
                    torch.save(r, o / f"{ex}{suffix}.tmp")
                    (o / f"{ex}{suffix}.tmp").rename(o / f"{ex}{suffix}")
            else:
                torch.save(rec, out / f"{ex}{suffix}.tmp")
                (out / f"{ex}{suffix}.tmp").rename(out / f"{ex}{suffix}")
            if n % 10 == 0 or n == len(todo):
                sizes = {p: tuple(v["p"].shape) for p, v in rec["phases"].items()}
                log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s) last: {ex} events {len(rec['events'])} rows {sizes}")
            continue
        ids, n_prompt = build_sequence(tok, prompt, trace)
        T = ids.shape[1] - n_prompt
        t_enc = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
        assert len(t_enc["input_ids"]) == T, ex
        trace_offsets = torch.tensor(t_enc["offset_mapping"], dtype=torch.int32)   # char spans of the trace tokens (cross-tokenizer alignment)
        with torch.no_grad():
            logits = model(ids.to(model.device), logits_to_keep=T + 1).logits[0, :-1]      # positions predicting trace tokens
            top_ids, top_lp, log_tail = teacher_topk(logits, args.topk)
        torch.save({"example_id": ex, "n_prompt": n_prompt, "n_trace": T, "topk": args.topk,
                    "trace_ids": ids[0, n_prompt:].to(torch.int32).cpu(), "trace_offsets": trace_offsets,
                    "top_ids": top_ids.to(torch.int32).cpu(), "top_lp": top_lp.half().cpu(),
                    "log_tail": log_tail.half().cpu(), "model": args.model},
                   out / f"{ex}.pt.tmp")
        (out / f"{ex}.pt.tmp").rename(out / f"{ex}.pt")
        if n % 20 == 0 or n == len(todo):
            log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s) last: {ex} prompt {n_prompt} trace {T}")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
