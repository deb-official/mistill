"""TR-005a -- MIMIC teacher pilot: does Qwen3-14B show the mechanism the paper claims?

Every two-phase result in the logbook so far (TR-001..004) is claude-opus-5, via API, on
partly synthetic data, with no attention measured. This run changes all three at once, so
it runs at N=30 first with kill criteria fixed in advance.

Per example:
  1. generate a thinking-mode trace over the full 5,651-code inventory (~90k tokens)
  2. score the emitted codes against gold
  3. re-run a single forward over prompt+trace with attention capture, and measure, for
     every (layer, head), how attention over candidate-label positions is distributed
     across EARLY / MID / LATE query positions in the reasoning trace

Step 3 is the test, and the two phases predict different quantities:

  Phase 1 (coarse filtering) is CoarseScore = E[kappa(alpha) * cos(delta, anchor)] --
  a sharpness term times a semantic-alignment term. Its prediction is sharp,
  gold-aligned attention over the label block, and the paper places it EARLY. Measured
  by `gold_lift`: the share of label-directed attention landing on gold, divided by
  gold's share of label tokens. Chance-corrected, so a head spreading attention evenly
  over the inventory scores 1.0 however much total mass it puts on labels.

  Phase 2 (contrastive refinement) is gold-versus-near-miss discrimination, which
  gold_lift does not measure -- near-misses are labels too, so they sit in the
  denominator alongside everything else. Measured separately by `contrast` =
  gold_lift / nearmiss_lift, each chance-corrected against its own token count, since
  the near-miss set is an order of magnitude larger than the gold set. The prediction
  is that contrast rises from early to late.

Both ratios are only meaningful for heads that attend to the label block at all, so
every aggregate here is floored at label_mass >= MIN_LABEL_MASS.

Resumable: completed examples are skipped, and progress.jsonl is appended after each one
so an external watcher can report status without touching the GPU.
"""
import argparse, collections, hashlib, json, os, re, sys, time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture  # noqa: E402

N_QPOS = 4          # query positions sampled per CoT phase
LIFT_HEAD = 2.0     # a head "locks on" if gold_lift exceeds this
SPAN_CHANNEL = "code"   # see the spans.json shim below
MIN_LABEL_MASS = 0.01   # below this a head barely looks at labels and its gold share
                        # is noise over noise, free to reach the 1/chance ceiling
# Fractions of the reasoning trace sampled per phase. A midpoint makes the trajectory
# readable: with only two points, "early high, late low" and "monotone decay" and
# "spike then flat" are indistinguishable.
PHASE_SPANS = {"early": (0.0, 0.25), "mid": (0.375, 0.625), "late": (0.75, 1.0)}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_teacher(model_path: str, yarn_factor: float):
    """Load with YaRN built from the model's own rope config (see SMOKE-001 §8)."""
    tok = AutoTokenizer.from_pretrained(model_path)
    base = AutoConfig.from_pretrained(model_path)
    native_max = base.max_position_embeddings
    if yarn_factor <= 1:
        # shortlist prompts (~8k tokens, DT-000) sit inside the native window: no rope
        # override, so the model is exactly the released checkpoint
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
        model.eval()
        log(f"  native ctx {native_max}, no YaRN; {torch.cuda.memory_allocated()/1e9:.1f} GB weights")
        return tok, model
    theta = getattr(base, "rope_theta", None) or \
        (getattr(base, "rope_parameters", None) or {}).get("rope_theta")
    if theta is None:
        raise RuntimeError("could not determine rope_theta from model config")
    yarn = {"rope_type": "yarn", "factor": yarn_factor,
            "original_max_position_embeddings": native_max, "rope_theta": theta}
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa",
        rope_parameters=yarn, max_position_embeddings=int(native_max * yarn_factor))
    model.eval()
    log(f"  native ctx {native_max} -> yarn x{yarn_factor} = "
        f"{model.config.max_position_embeddings}; "
        f"{torch.cuda.memory_allocated()/1e9:.1f} GB weights")
    return tok, model


def token_spans(offsets, char_spans, base_off):
    """Map each label's character span to the token indices covering it."""
    starts = [o[0] for o in offsets]
    import bisect
    out = {}
    for code, (c0, c1) in char_spans.items():
        a, b = c0 + base_off, c1 + base_off
        i = max(bisect.bisect_right(starts, a) - 1, 0)
        j = bisect.bisect_left(starts, b)
        toks = [t for t in range(i, min(j + 1, len(offsets)))
                if offsets[t][1] > a and offsets[t][0] < b]
        if toks:
            out[code] = toks
    return out


CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")


def parse_answer(text: str, valid: set[str], thinking: bool = True, truncated: bool = False) -> tuple[list[str], bool]:
    """Parse the final answer. Returns (codes, valid).

    A generation that opened a reasoning block and never closed `</think>` was cut off
    mid-reasoning and has no final answer. TR-005a scraped codes out of the unfinished
    reasoning text in that case, which fabricated predictions -- truncated examples showed
    pred/gold 1.69 and micro-precision 0.089 against 0.56 and 0.250 for clean ones. Such a
    generation is invalid and must never be scored; so is one that hit the token cap.

    After a closed `</think>` the answer is the last JSON list in the tail, else the codes
    mentioned in the tail. A generation that never opened a reasoning block (a student
    answering directly) is scored from an explicit JSON list anywhere in the text -- never
    scraped codes. `thinking` is kept for call compatibility; the rule does not depend on it.
    """
    if truncated:
        return [], False
    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        return [], False
    else:
        tail = None                                                  # no reasoning block: explicit list anywhere, no scraping
    src = tail if tail is not None else text
    for m in reversed(re.findall(r"\[[^\[\]]*\]", src)):
        try:
            got = json.loads(m)
        except json.JSONDecodeError:
            continue
        codes = [str(c).strip() for c in got if isinstance(c, str)]
        if codes:
            return [c for c in dict.fromkeys(codes) if c in valid], True
    if tail is None:
        return [], False
    return [c for c in dict.fromkeys(CODE_RE.findall(tail)) if c in valid], True


def degeneracy(pred, n_gen, cap):
    """Detect list-generation collapse, which passes every other validity check.

    TR-005b's 32B canary closed `</think>` cleanly, produced parseable JSON, and was
    scored valid -- while emitting 156 codes for 6 gold, 98% monotone in ICD code order
    against 50% (chance) in the shuffled inventory order. It had stopped reading the
    candidate list and was enumerating the hierarchy from memory until the token cap.

    Monotonicity is the sharp signal: the inventory is shuffled, so a model that is
    genuinely filtering our list has no reason to emit codes in sorted order.
    """
    mono = 0.0
    if len(pred) > 1:
        mono = sum(1 for i in range(len(pred) - 1)
                   if pred[i] < pred[i + 1]) / (len(pred) - 1)
    d = {"n_pred": len(pred), "monotone_frac": round(mono, 3),
         "hit_cap": bool(n_gen >= cap),
         "enumerating": bool(len(pred) >= 10 and mono > 0.9),
         "excessive": bool(len(pred) > 50)}
    d["degenerate"] = bool(d["enumerating"] or d["excessive"] or d["hit_cap"])
    return d


def prf(pred, gold):
    p_, g_ = set(pred), set(gold)
    tp = len(p_ & g_)
    prec = tp / len(p_) if p_ else 0.0
    rec = tp / len(g_) if g_ else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(precision=round(prec, 4), recall=round(rec, 4), f1=round(f1, 4),
                n_pred=len(p_), n_gold=len(g_), tp=tp)


def head_rows(cap, layer, pos, device):
    """Attention rows for every head of one layer at one query position, in one matmul.

    Calling attention_row per head would repeat the KV expansion 40 times per layer.
    """
    from mistill.attn_capture import _repeat_kv
    q = cap.q[layer]
    k = _repeat_kv(cap.k[layer], cap.n_rep)
    qi = cap._qpos_index[pos] if cap._qpos_index is not None else pos
    qv = q[0, :, qi].to(device).float()                 # (H, D)
    kv = k[0, :, : pos + 1].to(device).float()          # (H, pos+1, D)
    scores = torch.einsum("hd,hsd->hs", qv, kv) * cap.scaling
    return torch.softmax(scores, dim=-1)                # (H, pos+1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dir from build_pilot_mimic_trace_set")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="TR-005a")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    # Wall-clock budget for *starting* new examples. The GPU partition caps at 8h and
    # a single example has run as long as 23 min, so a task that begins one near the
    # wall throws that GPU time away. Stopping early costs at most one idle example
    # slot; the next array task picks the example up from scratch.
    ap.add_argument("--stop-after", type=float, default=0,
                    help="seconds; stop starting new examples after this (0 = no limit)")
    ap.add_argument("--shard", default="", help="i/n: this lane takes every n-th undone example (DT-000 corpora run on several lanes)")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    progress = out / "progress.jsonl"

    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    if args.limit:
        manifest = manifest[: args.limit]
    inventory = json.loads((data / "inventory.json").read_text())
    valid = {c for c, _ in inventory}
    by_cat = collections.defaultdict(list)
    for c, _ in inventory:
        by_cat[c.split(".")[0]].append(c)

    done = {p.name for p in (out / "examples").iterdir() if (p / "record.json").exists()}
    todo = [m for m in manifest if m["example_id"] not in done]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        todo = [m for j, m in enumerate(manifest) if j % n == i and m["example_id"] not in done]
    log(f"{len(manifest)} examples, {len(done)} already done, {len(todo)} to run" + (f" (shard {args.shard})" if args.shard else ""))
    # Preflight: the inputs must actually be on disk and intact before we take a GPU.
    # TR-006 lost 90 GPU-minutes to a staging rsync that the login-node reaper truncated
    # after 48 of 100 examples: every directory existed (rsync creates those first), so a
    # count-based check passed, and the run died mid-flight on a missing prompt.txt -- then
    # both remaining array tasks died the same way. The manifest already records
    # prompt_sha256, so verifying content costs a second and catches truncation too.
    bad = []
    for m in todo:
        f = data / m["example_id"] / "prompt.txt"
        if not f.exists():
            bad.append(f"{m['example_id']}: missing")
        elif hashlib.sha256(f.read_bytes()).hexdigest()[:16] != m["prompt_sha256"]:
            bad.append(f"{m['example_id']}: sha256 mismatch")
    if bad:
        log(f"PREFLIGHT FAILED: {len(bad)} of {len(todo)} inputs bad -- restage before rerunning")
        for b in bad[:10]:
            log(f"    {b}")
        return 1
    log(f"preflight ok: {len(todo)} inputs present and matching manifest sha256")

    if not todo:
        # Return before touching the GPU. Under `--array=1-N%1` chaining, every task
        # after the one that finishes the set lands here, and holding an allocation to
        # load 14B parameters and do nothing is exactly the waste the cluster docs warn
        # about.
        (out / "status.json").write_text(json.dumps(
            {"run_id": args.run_id, "state": "complete", "total": len(manifest),
             "done": len(done), "updated": time.time()}))
        log("nothing to do")
        return 0

    (out / "status.json").write_text(json.dumps(
        {"run_id": args.run_id, "state": "loading", "total": len(manifest),
         "done": len(done), "started": time.time()}))

    t_start = time.time()
    tok, model = load_teacher(args.model, args.yarn_factor)
    layers = list(range(0, model.config.num_hidden_layers, args.layer_stride))
    dev = model.device

    stopped_early = False
    for n, m in enumerate(todo, 1):
        if args.stop_after and time.time() - t_start > args.stop_after:
            log(f"stop-after budget reached with {len(todo) - n + 1} left; "
                f"exiting cleanly for the next array task")
            stopped_early = True
            break
        ex_id = m["example_id"]
        t_ex = time.time()
        d = out / "examples" / ex_id
        d.mkdir(exist_ok=True)
        gold = set(m["gold"])
        near = {c for g in gold for c in by_cat[g.split(".")[0]] if c not in gold}

        prompt = (data / ex_id / "prompt.txt").read_text()
        spans = json.loads((data / ex_id / "spans.json").read_text())
        # Two on-disk formats. TR-005a..c predate DIAG-001 and store a flat
        # {code: [c0, c1]} over the code identifiers; sets built after it store all three
        # channels, {"code"|"desc"|"line": {code: [c0, c1]}}. Accepting both is what keeps
        # generation running; the channel choice itself is near-inconsequential, because
        # the only things downstream of it are gold_lift and contrast, which DIAG-001
        # retired. Nothing we still analyse reads this file: coarse_score.py and
        # rescore_attention.py both recover spans from the prompt via spans_from_prompt.
        # `code` is kept so the legacy fields stay uniform across a run that inherits 30
        # examples measured that way.
        if set(spans) == {"code", "desc", "line"}:
            spans = spans[SPAN_CHANNEL]
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        base_off = text.index(prompt)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        n_prompt = enc.input_ids.shape[1]
        lab_tok = token_spans(offsets, spans, base_off)
        log(f"[{n}/{len(todo)}] {ex_id}: {n_prompt:,} prompt tokens, "
            f"{len(lab_tok):,}/{len(spans):,} labels located")

        # ---------------------------------------------------------- generate
        torch.manual_seed(args.seed)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**{k: v.to(dev) for k, v in enc.items()},
                                 max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p,
                                 top_k=args.top_k,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        gen_s = time.time() - t0
        new_ids = gen[0][n_prompt:]
        trace = tok.decode(new_ids, skip_special_tokens=False)
        (d / "trace.txt").write_text(trace)
        pred, answer_valid = parse_answer(trace, valid)
        degen = degeneracy(pred, len(new_ids), args.max_new_tokens)
        score = prf(pred, gold)
        closed = "</think>" in trace
        if degen["degenerate"]:
            log(f"    DEGENERATE: {degen['n_pred']} codes, "
                f"{degen['monotone_frac']:.2f} monotone, cap={degen['hit_cap']} "
                f"-- enumerating, not filtering")
        if not answer_valid:
            log(f"    INVALID: hit the {args.max_new_tokens} token cap without closing "
                f"</think>; not scored")
        log(f"    gen {len(new_ids):,} tok in {gen_s:.0f}s | think_closed={closed} | "
            + (f"P={score['precision']:.2f} R={score['recall']:.2f} F1={score['f1']:.2f}"
               if answer_valid else "UNSCORED"))

        # -------------------------------------------- attention over prompt+trace
        think_end = (int((new_ids == tok.convert_tokens_to_ids("</think>")).nonzero()[0])
                     if closed and tok.convert_tokens_to_ids("</think>") in new_ids.tolist()
                     else len(new_ids))
        think_end = max(think_end, 1)
        qpos, phase_of = [], {}
        for ph, (a, b) in PHASE_SPANS.items():
            lo = n_prompt + int(a * think_end)
            hi = n_prompt + max(int(b * think_end) - 1, int(a * think_end))
            for x in torch.linspace(lo, hi, N_QPOS):
                phase_of.setdefault(int(x), ph)
                qpos.append(int(x))
        qpos = sorted(set(qpos))

        torch.cuda.empty_cache()      # release the generation KV cache before capture
        seq = gen[0][: n_prompt + think_end].unsqueeze(0)
        cap = AttentionCapture(model, layers=layers, keep_on_cpu=False,
                               query_positions=qpos)
        t0 = time.time()
        with torch.no_grad(), cap.capturing():
            # Call the base transformer, not the CausalLM wrapper: we need attention,
            # not logits, and the lm_head would materialise seq_len x vocab. At 124k
            # tokens against a 151,936 vocab that is 37.7 GB of bf16 nobody reads --
            # the difference between fitting Qwen3-32B on one H200 and not.
            trunk = getattr(model, "model", model)
            trunk(input_ids=seq.to(dev))
        attn_s = time.time() - t0

        all_tok = sorted({t for toks in lab_tok.values() for t in toks})
        gold_tok = sorted({t for c in gold for t in lab_tok.get(c, [])})
        near_tok = sorted({t for c in near for t in lab_tok.get(c, [])})
        idx_all = torch.tensor(all_tok, device=dev)
        idx_gold = torch.tensor(gold_tok, device=dev)
        idx_near = torch.tensor(near_tok, device=dev) if near_tok else None
        chance = len(gold_tok) / max(len(all_tok), 1)
        chance_near = len(near_tok) / max(len(all_tok), 1)

        rows = []
        for layer in layers:
            for p in qpos:
                A = head_rows(cap, layer, p, dev)                  # (H, p+1)
                m_all = A[:, idx_all].sum(-1)
                m_gold = A[:, idx_gold].sum(-1)
                m_near = A[:, idx_near].sum(-1) if idx_near is not None \
                    else torch.zeros_like(m_gold)
                denom = m_all.clamp_min(1e-9)
                lift = (m_gold / denom) / max(chance, 1e-9)
                nlift = ((m_near / denom) / chance_near if chance_near > 0
                         else torch.zeros_like(m_gold))
                contrast = lift / nlift.clamp_min(1e-6)
                mu = A.mean(-1, keepdim=True)
                dv = A - mu
                kurt = ((dv ** 4).mean(-1) / (dv ** 2).mean(-1).clamp_min(1e-12) ** 2) - 3
                ph = phase_of[p]
                for h in range(A.shape[0]):
                    rows.append({"layer": layer, "head": h, "pos": p, "phase": ph,
                                 "label_mass": round(float(m_all[h]), 6),
                                 "gold_mass": round(float(m_gold[h]), 6),
                                 "nearmiss_mass": round(float(m_near[h]), 6),
                                 "gold_lift": round(float(lift[h]), 4),
                                 "nearmiss_lift": round(float(nlift[h]), 4),
                                 "contrast": round(float(contrast[h]), 4),
                                 "kurtosis": round(float(kurt[h]), 3)})
        cap.clear()
        del cap
        torch.cuda.empty_cache()

        # Aggregate per (layer, head, phase), keeping only heads that actually look at
        # the label block -- see MIN_LABEL_MASS.
        agg = collections.defaultdict(list)
        for r in rows:
            if r["label_mass"] >= MIN_LABEL_MASS:
                agg[(r["layer"], r["head"], r["phase"])].append(r)
        phases = list(PHASE_SPANS)
        best_lift, best_contrast, locked = {}, {}, {}
        for ph in phases:
            v = [x for k, x in agg.items() if k[2] == ph]
            means_l = [sum(r["gold_lift"] for r in g) / len(g) for g in v]
            means_c = [sum(r["contrast"] for r in g) / len(g) for g in v]
            best_lift[ph] = round(max(means_l), 3) if means_l else 0.0
            best_contrast[ph] = round(max(means_c), 3) if means_c else 0.0
            locked[ph] = sum(1 for m in means_l if m > LIFT_HEAD)

        record = {**m, "run_id": args.run_id, "n_prompt_tokens": n_prompt,
                  "n_gen_tokens": int(len(new_ids)), "think_closed": closed,
                  "answer_valid": answer_valid, "degenerate": degen["degenerate"], "degeneracy": degen,
                  "hit_token_cap": bool(len(new_ids) >= args.max_new_tokens),
                  "max_new_tokens": args.max_new_tokens,
                  "model": args.model,
                  "think_tokens": int(think_end), "gen_seconds": round(gen_s, 1),
                  "attn_seconds": round(attn_s, 1),
                  "labels_located": len(lab_tok), "span_channel": SPAN_CHANNEL, "label_tokens": len(all_tok),
                  "gold_tokens": len(gold_tok), "chance_gold_share": round(chance, 6),
                  "nearmiss_tokens": len(near_tok),
                  "chance_nearmiss_share": round(chance_near, 6),
                  "min_label_mass": MIN_LABEL_MASS,
                  "pred": pred, "score": score,
                  "max_gold_lift": best_lift,
                  "max_contrast": best_contrast,
                  "heads_locked_on": locked,
                  "sampling": {"temperature": args.temperature, "top_p": args.top_p,
                               "top_k": args.top_k, "seed": args.seed},
                  "example_seconds": round(time.time() - t_ex, 1)}
        (d / "record.json").write_text(json.dumps(record, indent=2))
        (d / "head_scores.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))

        with progress.open("a") as fh:
            fh.write(json.dumps({
                "t": time.time(), "example_id": ex_id, "i": n, "of": len(todo),
                "f1": score["f1"], "recall": score["recall"],
                "answer_valid": answer_valid, "degenerate": degen["degenerate"],
                "gold_lift": best_lift, "contrast": best_contrast,
                "heads_locked": locked, "think_closed": closed,
                "seconds": round(time.time() - t_ex, 1)}) + "\n")
        (out / "status.json").write_text(json.dumps(
            {"run_id": args.run_id, "state": "running", "total": len(manifest),
             "done": len(done) + n, "last": ex_id, "updated": time.time()}))
        log(f"    attn {attn_s:.0f}s | gold_lift " +
            " ".join(f"{k}={best_lift[k]:.1f}" for k in phases) +
            " | contrast " + " ".join(f"{k}={best_contrast[k]:.2f}" for k in phases))

    n_done = len({p.name for p in (out / "examples").iterdir()
                  if (p / "record.json").exists()})
    (out / "status.json").write_text(json.dumps(
        {"run_id": args.run_id,
         "state": "paused" if stopped_early or n_done < len(manifest) else "complete",
         "total": len(manifest), "done": n_done, "updated": time.time()}))
    log(f"done: {n_done}/{len(manifest)}" + (" (paused)" if stopped_early else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
