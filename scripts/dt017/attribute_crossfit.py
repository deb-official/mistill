"""DT-017 fold-specific decision-margin attribution, with optional seeded exact-coverage heads.

This is the HD-001 measurement with --extra-random deterministic candidates added for coverage diagnostics.

For every first mention of a code in a trace, the model makes a sequence of token-level
decisions: the chapter letter (Phase 1, which region), then each character within the
prefix (Phase 2, which category / subcode). At each such position q the metric is the
model's own logit margin for the emitted token over its competitors (mistill.events).

Per head h and event q we compute the first-order effect of mean-ablating the head:

    A_h(q) = (mu_h - z_h(q)) . d margin(q) / d z_h(q)

i.e. attribution patching (the gradient form of activation patching), from ONE forward +
backward at position q against the note's KV cache. Direct-logit attribution (the direct
path only, no backward) is emitted alongside as the cheap cross-check. Importance is
I_h = -A_h: the margin the decision loses when the head is removed.

The same hook then performs EXACT patching at the same events for the per-example bins
(Top 3/8/16/40/100 by I, ablated = necessity; everything else ablated = sufficiency;
count-matched random and bottom-ranked heads as controls), so the ranking is validated on
the note it came from. Global bins run as a second pass once the global ranking exists.

Modes:
    audit     Step 0 -- margins and entropy at P1 and NULL events only, no grads. Decides
              whether the letter is a live decision or a copy of a decision made in prose.
              (Result 2026-09-09: a copy -- median margin +6.4 nats, p(letter) 0.998.)
    locus     Step 0b -- for each P1 event, crop the cache to earlier positions p and append
              a short FORCING SUFFIX that makes the model emit a code; the letter margin at
              the suffix's last token says what region the residual stream supports at p.
              Where it first becomes decisive is where the region was decided. Records the
              margin along a grid of p per mention; the readout picks the locus.
    selftest  hook transparency, zero-ablation equivalence, attribution-vs-exact agreement.
    full      the run. Resumable per note: attr.npz is the done-marker, writes are atomic.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mistill.rope import yarn_config  # noqa: E402
from mistill.attn_capture import AttentionCapture, _repeat_kv   # noqa: E402
from mistill.events import events_to_records                    # noqa: E402
from mistill.intervene import HeadTap                            # noqa: E402
from mistill.tasks import TASK_NAMES, get_task                   # noqa: E402
from candidates import with_extra                                # noqa: E402

BINS = (3, 8, 16, 40, 100)
LOCUS_SUFFIX = "\nThe ICD-10-CM code for this is"     # next token should be ' <letter>'
LOCUS_STEP, LOCUS_SPAN = 16, 512                      # probe every 16 tokens over the 512 before q


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_model(path, yarn):
    tok = AutoTokenizer.from_pretrained(path)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    # yarn <= 1: the released checkpoint, no rope override (shortlist prompts inside the native
    # window); else static YaRN, the condition the teacher traces were made in (mistill.rope)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map=dev, attn_implementation="sdpa", **yarn_config(path, yarn))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def build_sequence(tok, prompt, trace):
    try:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
    except TypeError:                                  # a chat template without the kwarg (cross-family student)
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt")
    tr = tok(trace, return_tensors="pt", add_special_tokens=False)
    return torch.cat([enc.input_ids, tr.input_ids], dim=1), enc.input_ids.shape[1]


def atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class Scorer:
    """Forward at one position against a cache, with margin, DLA and patching."""

    def __init__(self, model, tap):
        self.model, self.tap = model, tap
        self.H, self.d = tap.n_heads, tap.head_dim
        self.L = len(tap.layers)
        inner = getattr(model, "model", model)
        self.norm = inner.norm
        self.gamma = self.norm.weight.detach().float()
        self.eps = float(getattr(model.config, "rms_norm_eps", 1e-6))
        self.W_U = model.lm_head.weight.detach()                      # (V, D) bf16
        self._h_final = None
        self.norm.register_forward_pre_hook(lambda m, a: self._grab(a[0]))

    def _grab(self, x):
        self._h_final = x.detach()[0, -1].float()

    @staticmethod
    def crop_to(cache, n_keep):
        cur = cache.get_seq_length()
        if cur > n_keep:
            cache.crop(-(cur - n_keep))

    def step(self, cache, ids, q, grad=False, patch_spec=None):
        """Run token q against a cache of length q. Returns logits (V,) float. Cache is
        restored to length q afterwards."""
        self.crop_to(cache, q)
        x = ids[:, q:q + 1]
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if patch_spec is not None:
                with self.tap.patching(patch_spec):
                    out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            elif grad:
                with self.tap.leaf():
                    out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            else:
                out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            logits = out.logits[0, -1].float()
        return logits

    @staticmethod
    def margin(logits, target, comps):
        c = torch.as_tensor(comps, device=logits.device)
        m = logits[target] - torch.logsumexp(logits[c], 0)
        return m

    @staticmethod
    def stats(logits, target, comps):
        c = torch.as_tensor(comps, device=logits.device)
        sub = torch.cat([logits[target:target + 1], logits[c]])
        p = torch.softmax(sub, 0)
        ent = float(-(p * torch.log(p + 1e-12)).sum())
        return float(logits[target] - torch.logsumexp(logits[c], 0)), ent, float(p[0])

    def attribute(self, cache, ids, q, target, comps):
        """One forward+backward. Returns (margin, A (L*H,), DLA (L*H,), logits)."""
        logits = self.step(cache, ids, q, grad=True)
        with torch.enable_grad():          # the global switch is off: build the margin's graph here
            m = self.margin(logits, target, comps)
            m.backward()
        logits = logits.detach()
        A = np.zeros(self.L * self.H, dtype=np.float32)
        DLA = np.zeros_like(A)
        # DLA direction: d margin / d logits is e_target - softmax over competitors
        c = torch.as_tensor(comps, device=logits.device)
        pc = torch.softmax(logits[c], 0)
        dir_D = (self.W_U[target].float() - (pc[:, None] * self.W_U[c].float()).sum(0))
        rms = torch.sqrt((self._h_final ** 2).mean() + self.eps)
        dir_D = dir_D * self.gamma / rms                                # (D,)
        for i, l in enumerate(self.tap.layers):
            g = self.tap.head_grads(l).float()                          # (H, d)
            z = self.tap.head_values(l).float()
            mu = self.tap.mu(l).view(self.H, self.d)
            A[i * self.H:(i + 1) * self.H] = ((mu - z) * g).sum(-1).cpu().numpy()
            W = self.tap.mods[l].weight.detach().view(-1, self.H, self.d)     # (D, H, d)
            contrib = torch.einsum("hd,Dhd->hD", z.to(W.dtype), W).float()   # (H, D)
            DLA[i * self.H:(i + 1) * self.H] = (contrib @ dir_D).cpu().numpy()
        return float(m), A, DLA, logits

    def attribute_ig(self, cache, ids, q, target, comps, steps=5):
        """Integrated-gradients attribution (EAP-IG): average the gradient along the straight
        path from the mean-ablated input to the actual input, all heads at once."""
        z_ref, gsum = None, None
        for a in np.linspace(1.0 / steps, 1.0, steps):
            self.tap.alpha = float(a)
            logits = self.step(cache, ids, q, grad=True)
            with torch.enable_grad():
                self.margin(logits, target, comps).backward()
            g = torch.cat([self.tap.head_grads(l).float().reshape(-1) for l in self.tap.layers])
            gsum = g if gsum is None else gsum + g
            if a == 1.0 or abs(a - 1.0) < 1e-9:
                z_ref = torch.cat([self.tap.head_values(l).float().reshape(-1) for l in self.tap.layers])
        self.tap.alpha = None
        mu = torch.cat([self.tap.mu(l).reshape(-1) for l in self.tap.layers])
        return ((mu - z_ref) * (gsum / steps)).view(self.L, self.H, self.d).sum(-1).reshape(-1).cpu().numpy()

    def patched_margin(self, cache, ids, q, target, comps, head_set, complement=False):
        spec = (self.tap.spec_complement(head_set, 0) if complement else self.tap.spec_for(head_set, 0))
        logits = self.step(cache, ids, q, patch_spec=spec)
        return float(self.margin(logits, target, comps))


def head_label(i, H):
    return f"L{i // H}H{i % H}"


def run_note(args, model, tok, scorer, tap, inv, m, data, run, out, glob):
    ex = m["example_id"]
    t0 = time.time()
    task = args.task_obj
    prompt = (data / ex / "prompt.txt").read_text()
    trace = (run / "examples" / ex / "trace.txt").read_text()
    events, summ = task.extract_events(trace, tok, task.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
    summ = {k: v for k, v in summ.items() if k != "surfaces"}
    if not events:
        log(f"{ex}: no events, skipping"); return
    ids, n_prompt = build_sequence(tok, prompt, trace)
    ids = ids.to(model.device)
    T = ids.shape[1]
    H, L = tap.n_heads, len(tap.layers)
    p2c_q = sorted({n_prompt + e.q for e in events if e.kind == "P2C" and e.S_positions})
    log(f"{ex}: {T:,} tokens, events " + " ".join(f"{k} {summ.get(k, 0)}" for k in task.spec.all_kinds)
        + f" (P2C with S: {summ.get('n_P2C_with_S', 0)}); bad tokenization {summ['n_bad_tokenization']}")

    # ---- prefill: KV cache + per-head means (+ Q/K for loop-back in full mode)
    cache = DynamicCache(config=model.config)
    cap = None
    with torch.no_grad(), tap.capturing_mean():
        if args.mode == "full" and p2c_q:
            cap = AttentionCapture(model, layers=tap.layers, query_positions=p2c_q, capture_v=False)
            with cap.capturing():
                model(input_ids=ids, past_key_values=cache, use_cache=True)
        else:
            model(input_ids=ids, past_key_values=cache, use_cache=True)
    snap = [(lay.keys, lay.values) for lay in cache.layers]
    log(f"    prefill {time.time()-t0:.0f}s, cache {cache.get_seq_length():,}")

    def restore():
        for lay, (k, v) in zip(cache.layers, snap):
            lay.keys, lay.values = k, v

    # ---- QK loop-back at P2C events with a shortlist (paper's Sim_S - Sim_N)
    qk = {}
    if cap is not None:
        with torch.no_grad():
            for e in events:
                if e.kind != "P2C" or not e.S_positions:
                    continue
                qa = n_prompt + e.q
                S = torch.tensor([n_prompt + p for p in e.S_positions], device=model.device)
                N = torch.tensor([n_prompt + p for p in e.N_positions], device=model.device)
                sims = np.zeros((2, L * H), dtype=np.float32)
                for i, l in enumerate(tap.layers):
                    qv = cap.q[l][0, :, cap._qpos_index[qa]].float()               # (H, d)
                    k = _repeat_kv(cap.k[l], cap.n_rep)[0].float()                  # (H, T, d)
                    qn = torch.nn.functional.normalize(qv, dim=-1)
                    kS = torch.nn.functional.normalize(k[:, S], dim=-1)
                    kN = torch.nn.functional.normalize(k[:, N], dim=-1)
                    sims[0, i * H:(i + 1) * H] = (kS * qn[:, None]).sum(-1).mean(-1).cpu().numpy()
                    sims[1, i * H:(i + 1) * H] = (kN * qn[:, None]).sum(-1).mean(-1).cpu().numpy()
                qk[len(qk)] = (e.q, sims)
        cap.clear(); del cap; torch.cuda.empty_cache()

    # ---- events, decreasing q: margins (audit) or attribution (full)
    recs = events_to_records(events)
    ig_kinds = set(args.ig_kinds.split(","))
    exact_kinds = set(args.exact_kinds.split(","))
    A = np.zeros((len(events), L * H), dtype=np.float32)
    DLA = np.zeros_like(A)
    EX = np.full_like(A, np.nan)                                   # exact Δmargin, candidates only
    null_ids = [i for i, e in enumerate(events) if e.kind == "NULL"]
    null_exact = set(null_ids[: int(round(len(null_ids) * args.null_exact_frac))])
    n_done, n_exact = 0, 0
    for i, e in enumerate(events):
        qa = n_prompt + e.q
        if args.mode == "audit":
            if e.kind not in ("P1", "NULL"):
                continue
            logits = scorer.step(cache, ids, qa)
            mg, ent, pt = scorer.stats(logits, e.target_id, e.competitor_ids)
        else:
            mg, A[i], DLA[i], logits = scorer.attribute(cache, ids, qa, e.target_id, e.competitor_ids)
            _, ent, pt = scorer.stats(logits, e.target_id, e.competitor_ids)
            if args.ig_steps and e.kind in ig_kinds:
                A[i] = scorer.attribute_ig(cache, ids, qa, e.target_id, e.competitor_ids, steps=args.ig_steps)
            if args.mode == "full" and e.kind in exact_kinds and (e.kind != "NULL" or i in null_exact):
                cand = list(np.argsort(-np.abs(A[i]))[: args.exact_topk])
                if glob["n"] > 0 and args.exact_global:
                    cand = list(np.argsort(-(glob["sum"] / glob["n"]))[: args.exact_global])
                cand += list(np.argsort(-(glob["sum"] / glob["n"]))[: args.exact_global])
                cand = with_extra(cand, L * H, args.extra_random, args.extra_seed + i)
                for j in dict.fromkeys(int(c) for c in cand):
                    EX[i, j] = scorer.patched_margin(cache, ids, qa, e.target_id, e.competitor_ids, [(j // H, j % H)]) - mg
                    n_exact += 1
        recs[i].update({"q_abs": qa, "margin": mg, "entropy": ent, "p_target": pt})
        n_done += 1
    log(f"    {n_done} events scored ({n_exact} exact single-head patches) in {time.time()-t0:.0f}s")

    # ---- per-example exact patching at the bin kind's events (full mode): P1 for ICD; a task without P1 uses its first
    # event kind (MuSiQue: P2), so the per-note bins and the running global mean exist for it too
    patch = []
    bin_kind = task.spec.event_kinds[0]
    p1 = [i for i, e in enumerate(events) if e.kind == bin_kind]
    if args.mode == "full" and p1:
        merged = np.where(np.isfinite(EX), EX, A)                       # exact where measured, else first-order
        imp = (-merged[p1]).mean(0)                                    # importance I = -Δmargin
        glob["sum"] += (-A[p1]).mean(0); glob["n"] += 1                # running global mean of -A over the bin kind (all heads)
        order = np.argsort(-imp)
        rng = np.random.default_rng(int.from_bytes(ex.encode()[-4:], "little"))
        pool = np.nonzero(np.isfinite(imp))[0]
        for i in p1:
            e = events[i]; qa = n_prompt + e.q
            restore()
            for k in (b for b in BINS if b <= len(pool)):                # (tiny test models have < 100 heads)
                top = [(int(j) // H, int(j) % H) for j in order[:k]]
                bot = [(int(j) // H, int(j) % H) for j in order[-k:]]
                rnd = [(int(j) // H, int(j) % H) for j in rng.choice(pool, size=k, replace=False)]
                for name, hs, comp in (("top", top, False), ("suff", top, True), ("random", rnd, False), ("bottom", bot, False)):
                    mg = scorer.patched_margin(cache, ids, qa, e.target_id, e.competitor_ids, hs, complement=comp)
                    patch.append({"event": i, "k": k, "config": name, "margin": mg})
        log(f"    {len(patch)} patched margins in {time.time()-t0:.0f}s")

    # ---- write (attr.npz last: it is the done-marker)
    dd = out / ex; dd.mkdir(parents=True, exist_ok=True)
    atomic_write(dd / "events.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
    if patch:
        atomic_write(dd / "patch.jsonl", "".join(json.dumps(r) + "\n" for r in patch).encode())
    if qk:
        np.savez_compressed(dd / "qk.tmp.npz", q=np.array([v[0] for v in qk.values()]),
                            sim=np.stack([v[1] for v in qk.values()]))
        (dd / "qk.tmp.npz").replace(dd / "qk.npz")
    (dd / "meta.json").write_text(json.dumps({"example_id": ex, "n_prompt": n_prompt, "n_tokens": T,
                                              "summary": summ, "mode": args.mode, "bins": BINS, "task": task.spec.name, "bin_kind": bin_kind,
                                              "ig_steps": args.ig_steps, "ig_kinds": sorted(ig_kinds),
                                              "exact_topk": args.exact_topk, "exact_global": args.exact_global,
                                              "exact_kinds": sorted(exact_kinds), "n_exact": n_exact,
                                              "extra_random": args.extra_random, "extra_seed": args.extra_seed,
                                              "seconds": round(time.time() - t0, 1)}, indent=2))
    if args.mode == "full":
        kinds = np.array([e.kind for e in events])
        np.savez_compressed(dd / "attr.tmp.npz", A=A, DLA=DLA, EX=EX, kind=kinds,
                            q=np.array([e.q for e in events]),
                            margin=np.array([r["margin"] for r in recs], dtype=np.float32),
                            layer_head=np.array([(i // H, i % H) for i in range(L * H)], dtype=np.int16))
        (dd / "attr.tmp.npz").replace(dd / "attr.npz")
    else:
        (dd / f"{args.mode}.done").write_text("ok")
    del cache, snap; torch.cuda.empty_cache()
    log(f"    {ex} done in {time.time()-t0:.0f}s")


def locus(args, model, tok, scorer, inv, m, data, run, out):
    """Step 0b: where along the trace does the region become decided, per first mention?"""
    ex = m["example_id"]; t0 = time.time()
    prompt = (data / ex / "prompt.txt").read_text(); trace = (run / "examples" / ex / "trace.txt").read_text()
    events, _ = args.task_obj.extract_events(trace, tok, args.task_obj.example_context(inv, ex), m["gold"], seed=0, example_id=ex)
    ids, n_prompt = build_sequence(tok, prompt, trace); ids = ids.to(model.device)
    suf = tok(args.locus_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    snap = [(lay.keys, lay.values) for lay in cache.layers]
    p1 = [e for e in events if e.kind == "P1"]
    prev_q = {}
    for e in sorted(p1, key=lambda e: e.q):
        prev_q[e.q] = max([x.q for x in p1 if x.q < e.q], default=0)
    recs = []
    with torch.no_grad():
        for e in sorted(p1, key=lambda e: -e.q):
            qa = n_prompt + e.q
            lo = max(n_prompt, qa - LOCUS_SPAN, n_prompt + prev_q[e.q] + 1)
            grid = list(range(qa, lo - 1, -LOCUS_STEP))
            if grid[-1] != lo:
                grid.append(lo)
            row = {"code": e.code, "q": e.q, "q_abs": qa, "is_gold": e.is_gold, "grid": [], "margin": [], "p_target": []}
            for p in grid:
                # cache holds tokens [0, p]; feed the forcing suffix; read logits at its last token.
                # The token AT p is what the model saw last, so crop to p+1 tokens.
                scorer.crop_to(cache, p + 1)
                outp = model(input_ids=suf, past_key_values=cache, use_cache=True)
                lg = outp.logits[0, -1].float()
                mg, ent, pt = scorer.stats(lg, e.target_id, e.competitor_ids)
                row["grid"].append(int(p - qa)); row["margin"].append(round(mg, 3)); row["p_target"].append(round(pt, 4))
            # also: the ACTUAL letter margin at q (no suffix) for reference. The suffix probes
            # left suffix tokens in the cache below qa, so restore the prefill snapshot first.
            for lay, (k_, v_) in zip(cache.layers, snap):
                lay.keys, lay.values = k_, v_
            scorer.crop_to(cache, qa)
            lg = model(input_ids=ids[:, qa:qa + 1], past_key_values=cache, use_cache=True).logits[0, -1].float()
            row["margin_at_q_no_suffix"] = round(scorer.stats(lg, e.target_id, e.competitor_ids)[0], 3)
            recs.append(row)
    dd = out / ex; dd.mkdir(parents=True, exist_ok=True)
    atomic_write(dd / "locus.jsonl", "".join(json.dumps(r) + "\n" for r in recs).encode())
    (dd / "locus.done").write_text("ok")
    del cache, snap; torch.cuda.empty_cache()
    log(f"    {ex}: {len(recs)} mentions x ~{LOCUS_SPAN//LOCUS_STEP} probes in {time.time()-t0:.0f}s")


def selftest(args, model, tok, scorer, tap, inv, m, data, run):
    """Hook transparency, zero-ablation equivalence, attribution vs exact patching."""
    ex = m["example_id"]
    prompt = (data / ex / "prompt.txt").read_text(); trace = (run / "examples" / ex / "trace.txt").read_text()
    events, _ = args.task_obj.extract_events(trace, tok, args.task_obj.example_context(inv, m["example_id"]), m["gold"], seed=0, example_id=m["example_id"])
    ids, n_prompt = build_sequence(tok, prompt, trace); ids = ids.to(model.device)
    cache = DynamicCache(config=model.config)
    with torch.no_grad(), tap.capturing_mean():
        model(input_ids=ids, past_key_values=cache, use_cache=True)
    p1 = [e for e in events if e.kind == "P1"][:10]
    H = tap.n_heads
    # 1. transparency: leaf-mode forward == plain forward
    e = p1[0]; qa = n_prompt + e.q
    plain = scorer.step(cache, ids, qa)
    leafl = scorer.step(cache, ids, qa, grad=True)
    print(f"[selftest] leaf-mode vs plain: max|logit diff| {float((plain - leafl.detach()).abs().max()):.3e}, "
          f"margin diff {float(scorer.margin(plain, e.target_id, e.competitor_ids) - scorer.margin(leafl.detach(), e.target_id, e.competitor_ids)):+.4f}")
    # 2. zero-ablate all heads of layer 20 via the tap vs zeroing o_proj OUTPUT directly
    Lz = tap.layers[len(tap.layers) // 2]
    spec = {Lz: ([0], torch.ones(H, dtype=torch.bool))}
    saved = tap.mean_sum[Lz]; tap.mean_sum[Lz] = torch.zeros_like(saved)        # mu = 0 for this layer
    via_tap = scorer.step(cache, ids, qa, patch_spec=spec)
    tap.mean_sum[Lz] = saved
    hnd = tap.mods[Lz].register_forward_hook(lambda mod, a, o: torch.zeros_like(o))
    direct = scorer.step(cache, ids, qa)
    hnd.remove()
    print(f"[selftest] zero-ablate layer {Lz} via tap vs o_proj-output zero: max|diff| "
          f"{float((via_tap - direct).abs().max()):.3e}; effect on margin "
          f"{float(scorer.margin(via_tap, e.target_id, e.competitor_ids) - scorer.margin(plain, e.target_id, e.competitor_ids)):+.3f}")
    # 2b. run-to-run determinism of a plain forward: the noise floor of every exact effect
    reps = [float(scorer.margin(scorer.step(cache, ids, qa), e.target_id, e.competitor_ids)) for _ in range(6)]
    noise = float(np.std(reps))
    print(f"[selftest] determinism: 6 identical plain forwards -> margin sd {noise:.4f}, range {max(reps)-min(reps):.4f}")
    # 3. attribution (first-order and IG) vs exact single-head patching, all heads, 10 events
    res = []
    for e in p1:
        qa = n_prompt + e.q
        mg, A, DLA, _ = scorer.attribute(cache, ids, qa, e.target_id, e.competitor_ids)
        A_ig = scorer.attribute_ig(cache, ids, qa, e.target_id, e.competitor_ids, steps=5)
        exact = np.zeros_like(A)
        for j in range(len(A)):
            exact[j] = scorer.patched_margin(cache, ids, qa, e.target_id, e.competitor_ids, [(j // H, j % H)]) - mg
        floor = max(3 * noise, 0.02)
        big = np.abs(exact) > floor
        def corr(a, b): return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
        def rank(a): return np.argsort(np.argsort(a))
        te = set(np.argsort(exact)[:20])
        row = {"code": e.code, "margin": mg, "n_big": int(big.sum()), "exact_max": float(np.abs(exact).max()),
               "r_A": corr(A, exact), "r_IG": corr(A_ig, exact), "r_DLA": corr(DLA, exact),
               "r_A_big": corr(A[big], exact[big]) if big.sum() > 3 else float("nan"),
               "r_IG_big": corr(A_ig[big], exact[big]) if big.sum() > 3 else float("nan"),
               "rho_A": corr(rank(A), rank(exact)), "rho_IG": corr(rank(A_ig), rank(exact)),
               "top20_A": len(set(np.argsort(A)[:20]) & te), "top20_IG": len(set(np.argsort(A_ig)[:20]) & te),
               "top20_exact_sum": float(exact[np.argsort(exact)[:20]].sum()),
               "top20_A_exactsum": float(exact[np.argsort(A)[:20]].sum()), "top20_IG_exactsum": float(exact[np.argsort(A_ig)[:20]].sum())}
        res.append(row)
        print(f"[selftest] {e.code:9s} margin {mg:+6.2f} | heads above noise ({floor:.3f}): {row['n_big']:4d}, |exact|max {row['exact_max']:.2f} | "
              f"pearson A {row['r_A']:.2f} IG {row['r_IG']:.2f} DLA {row['r_DLA']:.2f} | on big: A {row['r_A_big']:.2f} IG {row['r_IG_big']:.2f} | "
              f"spearman A {row['rho_A']:.2f} IG {row['rho_IG']:.2f} | top20 overlap A {row['top20_A']} IG {row['top20_IG']} | "
              f"exact margin lost by top20: oracle {row['top20_exact_sum']:+.2f} A-pick {row['top20_A_exactsum']:+.2f} IG-pick {row['top20_IG_exactsum']:+.2f}")
    med = lambda k: float(np.nanmedian([r[k] for r in res]))
    print(f"[selftest] SUMMARY pearson A {med('r_A'):.2f} IG {med('r_IG'):.2f} | on big heads A {med('r_A_big'):.2f} IG {med('r_IG_big'):.2f} | "
          f"spearman A {med('rho_A'):.2f} IG {med('rho_IG'):.2f} | top20 overlap A {med('top20_A'):.0f} IG {med('top20_IG'):.0f} | "
          f"recovered share of oracle top-20 effect: A {med('top20_A_exactsum')/med('top20_exact_sum'):.2f} IG {med('top20_IG_exactsum')/med('top20_exact_sum'):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("audit", "locus", "selftest", "full"), default="full")
    ap.add_argument("--locus-suffix", default=LOCUS_SUFFIX)
    # Self-test v2 (2026-09-09): first-order attribution is a screen, not a measurement --
    # Pearson 0.47 with exact single-head effects on above-noise heads, top-20 recovers 48% of
    # the oracle effect; IG is worse; DLA is ~0. So exact mean-ablation is run for the top
    # candidates by |A| plus the running global top heads, on the kinds listed.
    ap.add_argument("--exact-topk", type=int, default=40, help="per event: exact-patch the top-k heads by |A|")
    ap.add_argument("--exact-global", type=int, default=16, help="plus the running global top-g by mean(-A) over P1")
    ap.add_argument("--extra-random", type=int, default=0, help="seeded heads outside the exact candidates for coverage diagnostics")
    ap.add_argument("--extra-seed", type=int, default=0)
    ap.add_argument("--exact-kinds", default="P1,NULL")
    ap.add_argument("--null-exact-frac", type=float, default=0.5, help="fraction of NULL events given exact refinement")
    ap.add_argument("--ig-steps", type=int, default=0,
                    help="integrated-gradients steps for attribution (0 = first-order)")
    ap.add_argument("--ig-kinds", default="P1,P2,P2C,NULL",
                    help="event kinds that use IG when --ig-steps > 0; others stay first-order")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="", help="restrict to one manifest split (e.g. test); default: all splits")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--shard", default="", help="i/n: process notes with index %% n == i (parallel GPUs)")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char", help="token: prefix trie over the model's own tokenisation (cross-family students)")
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path. A task without a locus phase has no --mode locus; --exact-kinds defaults to its first event kind + NULL")
    args = ap.parse_args()
    args.task_obj = get_task(args.task)
    if args.task != "icd" and args.exact_kinds == "P1,NULL":
        args.exact_kinds = f"{args.task_obj.spec.event_kinds[0]},NULL"
    if args.mode == "locus" and not args.task_obj.spec.locus_suffix:
        raise SystemExit(f"--mode locus: the {args.task} task has no locus phase")
    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    if args.split:            # dtk interleaves train and test, so --limit alone picks mostly train
        manifest = [m for m in manifest if m.get("split") == args.split]
        if not manifest:
            raise SystemExit(f"no manifest rows with split={args.split!r}")
    marker = "attr.npz" if args.mode == "full" else f"{args.mode}.done"
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    done = {p.name for p in out.iterdir() if (p / marker).exists()}
    # --limit defines WHICH notes the job covers, so it is applied to the eligible set before
    # anything else: after sharding it would mean "limit per lane" (4 lanes x 20 = 80 notes),
    # and after the resume filter it would pull in fresh notes on every restart.
    eligible = [m for m in manifest if m["example_id"] in have]
    if args.limit:
        eligible = eligible[: args.limit]
    todo = [m for m in eligible if m["example_id"] not in done]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [m for j, m in enumerate(eligible) if m in todo and j % k == i]
    log(f"mode={args.mode}: {len(eligible)} in scope ({len(have)} traces), {len(done)} done, {len(todo)} to do"
        + (f" (shard {args.shard})" if args.shard else ""))
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    scorer = Scorer(model, tap)
    inv = args.task_obj.load_inventory(data, tok, mode=args.event_mode)
    log(f"task {args.task}: inventory {len(getattr(inv, 'codes', getattr(inv, 'examples', [])))} entries; {len(tap.layers)} layers x {tap.n_heads} heads")
    t_run = time.time()
    glob = {"sum": np.zeros(len(tap.layers) * tap.n_heads, dtype=np.float64), "n": 0}
    for n, m in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n-1} notes -- pausing; rerun to resume"); return 0
        if args.mode == "selftest":
            selftest(args, model, tok, scorer, tap, inv, m, data, run)
            (out / m["example_id"]).mkdir(parents=True, exist_ok=True)
            (out / m["example_id"] / "selftest.done").write_text("ok")
        elif args.mode == "locus":
            locus(args, model, tok, scorer, inv, m, data, run, out)
        else:
            run_note(args, model, tok, scorer, tap, inv, m, data, run, out, glob)
        # reset the per-note mean for the next note
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
