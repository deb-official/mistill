"""Teacher-forced distillation trainer (DT-000): the baseline arms on one GPU, resumable.

One trace per step (micro-batch 1, sequences ~8k tokens, gradient accumulation to the global
batch), the student teacher-forced on [chat(prompt) ; teacher trace], logits only at trace
positions. Arms:

  vanilla     L_CoT = CE on trace tokens + lambda_kl * KL(teacher top-k || student), targets
              precomputed by precompute_targets.py (same-tokenizer students) -- the paper's
              standard CoT distillation
  feature_kd  vanilla + the MiniLM/TinyBERT-style terms from an ONLINE teacher: KL between
              head-averaged, bucket-pooled attention at n_attn sampled trace positions for
              n_pairs mapped layers, and MSE between adapted student and teacher hidden states
              at those positions -- the review's generic attention/representation-KD control
  distillm2   the vendored DistiLLM-2 objective (src/mistill/distillm2.py): skewed forward KL
              on the teacher trace + skewed reverse KL on the BASE student's own trace for the
              same prompt (--student-traces, generated once by eval_student.py on the train
              split), teacher online with full-vocabulary logits; no CE term (as upstream)
  mech        (DT-001) vanilla's L_CoT + the MISTILL phase terms lambda_P1 L_P1 + lambda_P2 L_P2
              against STORED event-level teacher targets (precompute_targets.py --mech): at the
              teacher's decision events -- and, for P1, the locus window before them -- the
              pool-weighted attention over span buckets, the pooled set's normalised
              contribution to the decision margin, and their product, each read through the
              phase's head pool (w^T from HD-002 on the teacher, w^S from HD-S on this student).
              No online teacher: one GPU. Every ablation is a flag (--phases / --heads /
              --positions / --terms / --window / --k / --tau-scale)

On-policy distillation runs from TRL (train_opd.py); this file is the shared off-policy loop.

Reproducibility contract (README): the config is dumped at execution time, every seed is
recorded, checkpoints carry model + optimiser + scheduler + RNG + data cursor so a resume is
exact, and `--stop-after` checkpoints and exits 0 for an array chain.
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.rope import max_len, yarn_config  # noqa: E402
from mistill.attn_capture import AttentionCapture, CaptureDone, rows_from_qk  # noqa: E402
from mistill.buckets import build_buckets, token_bucket  # noqa: E402
from mistill.distillm2 import Distillm2State  # noqa: E402
from mistill.events import Inventory, extract_events  # noqa: E402
from mistill.intervene import out_proj_module  # noqa: E402
from mistill.losses import attention_bucket_kl, ce_chunked, hidden_mse, l_cot, pool_attention, uld_chunked, uniform_layer_map  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill import aattn as AA  # noqa: E402
from mistill.tasks import TASK_NAMES, get_task  # noqa: E402


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ data
def load_corpus(data, traces, targets, split, limit=0, mech_targets="", only=()):
    """Examples of the split with a valid trace (and targets when present). An arm that needs
    mech targets takes only the examples that HAVE them, so a partially finished target pass
    trains on fewer notes rather than silently training some notes without the objective --
    except the examples the target pass found no events in, listed in <mech_targets>/no_events.json
    (scripts/dt004/mech_no_events.py, which checks each against the adapter): those stay in the
    corpus and train on L_CoT only (MechArm.loss_for -> None), so every arm sees the same examples
    in the same order (DT-004: 81 of the 2,000 locked training ids, 70 of them abstentions)."""
    manifest = [json.loads(l) for l in (Path(data) / "manifest.jsonl").read_text().splitlines()]
    items = []
    only = set(only or ())
    ne = Path(mech_targets) / "no_events.json" if mech_targets else None
    no_events = set(json.loads(ne.read_text())["ids"]) if ne is not None and ne.exists() else set()
    for m in manifest:
        if split and m.get("split", split) != split:
            continue
        ex = m["example_id"]
        if only and ex not in only:
            continue
        rec = Path(traces) / "examples" / ex / "record.json"
        if not rec.exists():
            continue
        r = json.loads(rec.read_text())
        if not (r.get("answer_valid") and r.get("think_closed")) or r.get("degenerate"):
            continue
        tgt = Path(targets) / f"{ex}.pt" if targets else None
        if tgt is not None and not tgt.exists():
            continue
        if mech_targets and not (Path(mech_targets) / f"{ex}.mech.pt").exists() and ex not in no_events:
            continue
        items.append({"example_id": ex, "prompt": Path(data) / ex / "prompt.txt",
                      "trace": Path(traces) / "examples" / ex / "trace.txt", "targets": tgt})
        if limit and len(items) >= limit:
            break
    return items


def event_weights(args, ex, T, n_prompt, device):
    """(T,) per-trace-token weights for the event-weighted CoT-KD control (rebuttal W2.1): 1
    everywhere, args.event_weight at the teacher's event tokens (every kind in the mech targets)
    and at the P1 window rows' positions. Event q and row positions in the targets are absolute
    in the TEACHER's sequence (its prompt + trace), so the trace token index is pos - rec["n_prompt"];
    same-tokenizer students only (the positions are the teacher's)."""
    f = Path(args.mech_targets) / f"{ex}.mech.pt"
    rec = torch.load(f, weights_only=False, map_location="cpu")
    w = torch.ones(T, dtype=torch.float32)
    pos = {e["q"] - rec["n_prompt"] for e in rec["events"] if "q" in e}   # stored absolute (teacher prompt + trace)
    for ph, v in rec["phases"].items():
        pos |= {int(r[0]) - rec["n_prompt"] for r in v["rows"]}            # rows are absolute in the TEACHER's sequence
    idx = torch.tensor(sorted(p for p in pos if 0 <= p < T), dtype=torch.long)
    w[idx] = float(args.event_weight)
    return w.to(device)


def cross_event_weights(args, ex, prompt, trace, off, n_prompt, tok, inv, task, device, coverage):
    rec = torch.load(Path(args.mech_targets) / f"{ex}.mech.pt", weights_only=False, map_location="cpu")
    own = AA.extract_events(task, tok, inv, prompt, trace, [], args.seed, ex)
    coff = TG.canonical_offsets(off, n_prompt, prompt + trace, prompt)
    cfg = json.loads((Path(args.mech_targets) / "mech_config.json").read_text())
    weights, counts = AA.aligned_event_weights(rec, own, coff, n_prompt, len(off) - n_prompt, prompt + trace,
                                               cfg["window"], task.spec, args.event_weight)
    for key, value in counts.items():
        coverage[key] = coverage.get(key, 0) + value
    coverage["notes"] = coverage.get("notes", 0) + 1
    return weights.to(device)


def chat_prefix(tok, prompt, thinking):
    kw = {"enable_thinking": True} if thinking else {}
    try:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:                                            # template without the kwarg
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def encode_sequence(tok, prompt, trace, thinking):
    """ids, n_prompt, token offsets in [templated prompt ; trace] text, and that text."""
    text = chat_prefix(tok, prompt, thinking)
    p = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    t = tok(trace, add_special_tokens=False, return_offsets_mapping=True)
    ids = p["input_ids"] + t["input_ids"]
    off = [tuple(o) for o in p["offset_mapping"]] + [(a + len(text), b + len(text)) for a, b in t["offset_mapping"]]
    return ids, len(p["input_ids"]), off, text


def char_to_token(offsets, start, ch):
    """Index of the token (>= start) whose span contains character `ch`."""
    for i in range(start, len(offsets)):
        a, b = offsets[i]
        if a <= ch < b:
            return i
        if a > ch:
            return max(i - 1, start)
    return len(offsets) - 1


# ------------------------------------------------------------------ feature-KD machinery
def capture_student_qk(model, inner, hidden_states, layers, q_pos, x):
    """Post-RoPE Q/K of the student's mapped layers, with gradient, while every layer stays
    checkpointed: each mapped layer is run once more, un-checkpointed, from its input
    hidden state (a checkpoint boundary, so it carries gradient) with the model's own
    attention code under AttentionCapture. Only the Q/K path is retained by autograd (the
    layer's output is dropped), so the cost is one extra attention block per mapped layer
    instead of a whole un-checkpointed layer's activations at 36k tokens (which OOM'd)."""
    assert len(hidden_states) == len(inner.layers) + 1, (len(hidden_states), len(inner.layers))   # embeddings + every layer's output
    cap = AttentionCapture(model, layers=layers, query_positions=q_pos, detach=False)
    pos = torch.arange(x.shape[1], device=x.device)[None]
    pe = inner.rotary_emb(hidden_states[0], pos)
    for l in layers:
        layer = inner.layers[l]                                      # only the attention block: the MLP's 36k x 9.7k intermediates OOM'd (job 859188)
        h = hidden_states[l]; pe_l = tuple(t.to(h.device) for t in pe)   # the layer's own GPU when the student is split
        with cap.capturing():
            layer.self_attn(layer.input_layernorm(h), position_embeddings=pe_l, attention_mask=None)
    return cap


def capture_student_mech(model, inner, hidden_states, layers, q_pos, x):
    """Post-RoPE Q/K/V of the mech pools' layers, with gradient, under checkpointing.

    Differences from the feature-KD re-run: V is captured too (the write term's head outputs are
    built from the rows and V), the real attention is SHORT-CIRCUITED (the pools span ~16 layers
    and the delegate would compute a full 36k x 36k attention per layer only for its output to be
    discarded), and -- the part that decides whether the arm runs at all -- each layer's
    projections are wrapped in non-reentrant checkpointing.

    Measured without it: the re-run cost **28.5 GiB for 16 layers**, ~1.78 GiB each, because
    holding Q/K/V pins the whole projection chain that produced them (the layernorm output,
    q_proj / k_proj / v_proj, the q/k norms and the RoPE'd copies) in the autograd graph. What
    the arm actually needs is ~150 MB a layer: Q at the ~600 supervised positions, and K and V.
    Checkpointing recomputes the chain in backward instead, so only the returned tensors are
    kept -- which also means they must be RETURNED rather than stashed as a hook side effect,
    since a checkpointed region's internal tensors belong to a graph that is thrown away.

    Returns {layer: (q_kept, k, v)} plus the position index, for attn_capture.rows_from_qk.
    """
    assert len(hidden_states) == len(inner.layers) + 1, (len(hidden_states), len(inner.layers))
    from torch.utils.checkpoint import checkpoint
    cap = AttentionCapture(model, layers=layers, query_positions=q_pos, detach=False,
                           capture_v=True, short_circuit=True)
    pos = torch.arange(x.shape[1], device=x.device)[None]
    pe = inner.rotary_emb(hidden_states[0], pos)
    qkv = {}
    for l in layers:
        layer = inner.layers[l]
        h = hidden_states[l]; pe_l = tuple(t_.to(h.device) for t_ in pe)

        def one(hh, p0, p1, _l=l, _layer=layer):
            cap.q.pop(_l, None); cap.k.pop(_l, None); cap.v.pop(_l, None)
            with cap.capturing():
                try:
                    _layer.self_attn(_layer.input_layernorm(hh), position_embeddings=(p0, p1), attention_mask=None)
                except CaptureDone:
                    pass
            return cap.q[_l], cap.k[_l], cap.v[_l]

        qkv[l] = checkpoint(one, h, pe_l[0], pe_l[1], use_reentrant=False) if torch.is_grad_enabled() \
            else one(h, pe_l[0], pe_l[1])
    return qkv, dict(cap._qpos_index or {}), cap.n_heads // cap.n_kv_heads, cap.scaling


class FeatureKD:
    """Online teacher + adapters for the attention / hidden terms."""

    def __init__(self, teacher_path, student, n_pairs, n_attn, device, adapter_dtype=torch.float32, yarn=1.0, teacher_device=None):
        self.tok = AutoTokenizer.from_pretrained(teacher_path)
        self.tdev = teacher_device or device                          # the 14B teacher (28 GB) does not fit beside fp32-master training on one 95 GiB card: second GPU
        self.model = AutoModelForCausalLM.from_pretrained(teacher_path, dtype=torch.bfloat16, device_map=self.tdev, attn_implementation="sdpa", **yarn_config(teacher_path, yarn)).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pairs = uniform_layer_map(student.config.num_hidden_layers, self.model.config.num_hidden_layers, n_pairs)
        self.n_attn = n_attn
        self.adapters = torch.nn.ModuleList([torch.nn.Linear(student.config.hidden_size, self.model.config.hidden_size) for _ in self.pairs]).to(device, adapter_dtype)
        self.device = device
        log(f"feature-KD: teacher {teacher_path}, layer pairs (student->teacher) {self.pairs}, {n_attn} attention positions per step")

    def teacher_pass(self, prompt, trace, thinking, rng):
        """Teacher forward; returns everything the student-side loss needs, in character space."""
        ids, n_prompt, off, text = encode_sequence(self.tok, prompt, trace, thinking)
        T = len(ids) - n_prompt
        n = min(self.n_attn, T)
        q_tok = sorted(rng.sample(range(n_prompt, n_prompt + T), n))
        q_char = [off[i][0] - len(text) for i in q_tok]              # anchor by TRACE-relative character offset (templates differ)
        buckets = build_buckets(prompt, trace, prompt_offset=text.index(prompt))
        tb = torch.tensor(token_bucket(off, buckets), device=self.device)
        cap = AttentionCapture(self.model, layers=[t for _, t in self.pairs], query_positions=q_tok)
        x = torch.tensor([ids], device=self.tdev)
        with cap.capturing(), torch.no_grad():
            out = self.model(x, output_hidden_states=True, logits_to_keep=1)
        tb_t = torch.tensor(token_bucket(off, buckets), device=self.tdev)
        att = {}
        for _, t in self.pairs:                                     # pooled over span buckets and heads here: (Q, B), not the (H, Q, K) rows
            pt = pool_attention(cap.attention_rows(t).float(), tb_t, len(buckets)).mean(0)
            att[t] = (pt / pt.sum(-1, keepdim=True).clamp_min(1e-8)).to(self.device)
        hid = {t: out.hidden_states[t + 1][0, q_tok].float().to(self.device) for _, t in self.pairs}
        del out, cap
        return {"q_char": q_char, "buckets": buckets, "tb": tb, "att": att, "hid": hid}


# ------------------------------------------------------------------ generation probe
CODE_RE = __import__("re").compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")


def generation_probe(model, tok, items, idxs, thinking, max_new, device, mode="answer", task=None):
    """Free-running generation on a few training notes, reported as STATISTICS ONLY.

    Loss health is not task health: GOLD's ULD terms were healthy to its last step while its
    answers had collapsed to 3-character ICD categories, and it scored micro-F1 0.000 — nothing
    loss-shaped saw it (LOGBOOK 2026-09-18/19). The signature that would have caught it hours
    earlier is here: `frac_bare_category`, the share of emitted codes with no decimal part.

    Sampled with the evaluation protocol's settings rather than greedily, because greedy
    decoding made the DT-000 pilot loop on 24/24 notes. No note or trace text is returned or
    logged — MIMIC text stays out of the logs (DUA).
    """
    task = task or get_task("icd")
    was_training = model.training
    model.eval()
    out = []
    # fork_rng: sampling here must not perturb the training stream. It did -- the pilot and the
    # grid's identical lambda=(1,1) cell scored 0.0441 and 0.0481 on the same seed, and the only
    # difference was that the pilot probed (LOGBOOK 2026-09-20).
    devs = [torch.device(device).index] if torch.cuda.is_available() and str(device).startswith("cuda") else []
    try:
      with torch.random.fork_rng(devices=devs), torch.no_grad():
        torch.manual_seed(12345)
        for j in idxs:
                text = chat_prefix(tok, items[j]["prompt"].read_text(), thinking)
                if mode == "answer":
                    # teacher-force the trace up to and including </think>, then generate only the
                    # answer list: this is where GOLD's collapse lived, and the 256-token probe from
                    # the prompt never got there (think_closed 0.0 on every probe of the pilot)
                    tr = items[j]["trace"].read_text()
                    cut = tr.find("</think>")
                    text = text + (tr[:cut + len("</think>")] + "\n" if cut >= 0 else tr)
                ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                gen = model.generate(ids, max_new_tokens=max_new, do_sample=True, temperature=0.6,
                                     top_p=0.95, top_k=20, use_cache=True,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
                txt = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
                out.append({"n_new": int(gen.shape[1] - ids.shape[1]), "chars": len(txt), **task.probe_stats(txt, mode)})
                del ids, gen
    finally:
        if was_training:
            model.train()
    return task.probe_summary(out)


# ------------------------------------------------------------------ MISTILL (DT-001)
def student_pools(head_sets, locus_sets, k, tau_scale, heads_mode, pool_seed, n_layers, n_heads, log=log, task=None):
    """The student's four head pools {kind: {'L{l}H{h}': weight}} exactly as MechArm builds them (and as a run's
    config.json lets them be rebuilt without a model -- DT-004 E16 / B0): the HD-S rankings at k with tau_scale, the
    locus pool from --student-locus-sets or, without it, a copy of the P1 emission pool; then, for --heads != hd, the
    resampling of mistill.mech.resample_pool with pool_seed (the locus pool is drawn from the P1 ranking, offset 4)."""
    task = task or get_task("icd")
    sets = json.loads(Path(head_sets).read_text())
    loc = json.loads(Path(locus_sets).read_text()) if locus_sets else None
    raw = {}
    for kind in task.spec.pool_kinds:
        raw[kind] = M.head_pool(sets, kind, k=k, tau_scale=tau_scale)
    if task.spec.has_locus:
        raw[TG.LOCUS] = M.head_pool(loc, "P1_locus", k=k, tau_scale=tau_scale) if loc else dict(raw["P1"])
        if not loc:
            log("WARNING: no --student-locus-sets; the P1 window uses the student's EMISSION set")
    if heads_mode != "hd":
        raw = {kind: M.resample_pool(w, sets, kind, heads_mode, pool_seed, n_layers, n_heads, locus_kind=TG.LOCUS) for kind, w in raw.items()}
    return raw


def pools_equal(a, b, tol=1e-9):
    """Same kinds, same heads per kind, weights within tol."""
    if set(a) != set(b):
        return False
    for kind in a:
        if set(a[kind]) != set(b[kind]) or any(abs(float(a[kind][h]) - float(b[kind][h])) > tol for h in a[kind]):
            return False
    return True


class MechArm:
    """The MISTILL phase terms against STORED teacher targets -- no online teacher.

    Everything the teacher contributes was computed once by precompute_targets.py --mech and is
    keyed by (kind, code, mention_index, anchor, window offset); this class rebuilds the SAME
    row layout in the student's own tokens through mistill.targets, computes the student's side
    with gradient, aligns the two by key and calls mech.mech_loss. Every ablation is a flag
    here, not a fork: which phases, which heads, which positions, which terms.
    """

    def __init__(self, targets_dir, head_sets, locus_sets, model, args, log=log, task=None):
        self.task = task or get_task("icd")
        self.dir = Path(targets_dir)
        self.cfg = json.loads((self.dir / "mech_config.json").read_text())
        cfg = model.config
        self.n_heads, self.n_layers = cfg.num_attention_heads, cfg.num_hidden_layers
        self.window = self.cfg["window"] if args.window < 0 else args.window
        self.terms = tuple(t for t in args.terms.split(",") if t)
        self.phases = tuple(p for p in {"p1": ("P1",), "p2": ("P2",), "both": ("P1", "P2")}[args.phases] if p in self.task.spec.loss_phases)
        assert self.phases, f"--phases {args.phases} selects none of the {self.task.spec.name} task's loss phases {self.task.spec.loss_phases}"
        self.lambda_p1, self.lambda_p2 = args.lambda_p1, args.lambda_p2
        self.positions_mode = args.positions
        self.row_chunk = args.row_chunk
        self.write_norm = getattr(args, "write_norm", "none")
        self.target_key = getattr(args, "target_key", "legacy")       # DT-014 run A: see mistill.targets.KEY_MODES
        self.mem_debug = getattr(args, "mem_debug", False)
        self.seed = args.seed
        # rebuttal W2.2: the random head pool is drawn from --pool-seed (default: the training seed), so a
        # pool can be frozen while the training seed varies; before this flag the draw also mixed in
        # hash(kind), which Python randomizes per process, so no earlier pool was reproducible from its seed.
        self.pool_seed = args.pool_seed if args.pool_seed is not None else args.seed
        pf = getattr(args, "pool_file", "")
        if args.heads == "attn_mass":
            if head_sets or locus_sets:
                raise ValueError("A-attn forbids causal head sets and locus sets")
            if self.terms != ("attn",) or self.target_key != "nearmiss" or args.k != 40 or not pf:
                raise ValueError("A-attn requires --terms attn --target-key nearmiss --k 40 and --pool-file")
            self.raw = AA.read_pool_file(pf, self.task.spec)
        else:
            self.raw = student_pools(head_sets, locus_sets, args.k, args.tau_scale, args.heads, self.pool_seed, self.n_layers, self.n_heads, log=log, task=self.task)
        # DT-004 E16: the pools actually used are serialised -- written to --pool-file on first use, read back and
        # ENFORCED when the file exists (a frozen pool across seeds / hosts: the file wins, a mismatch with the fresh
        # draw is logged and recorded), and copied into config.json either way.
        self.pool_source = "attention_mass" if args.heads == "attn_mass" else ("hd" if args.heads == "hd" else "drawn")
        self.pool_matches_draw = None
        if pf:
            pf = Path(pf)
            if pf.exists():
                stored = json.loads(pf.read_text())
                pools = stored.get("pools", stored)
                self.pool_matches_draw = pools_equal(pools, self.raw)
                if not self.pool_matches_draw:
                    log(f"WARNING: --pool-file {pf} differs from the pool this run would draw (heads={args.heads}, pool_seed={self.pool_seed}); the FILE is used")
                self.raw = {kind: dict(w) for kind, w in pools.items()}
                self.pool_source = f"attention_mass:{pf}" if args.heads == "attn_mass" else f"file:{pf}"
                log(f"mech: pools read from {pf} (written {stored.get('meta', {}).get('written_at', '?')}; matches a fresh draw: {self.pool_matches_draw})")
            else:
                pf.parent.mkdir(parents=True, exist_ok=True)
                pf.write_text(json.dumps({"meta": {"heads_mode": args.heads, "pool_seed": self.pool_seed, "k": args.k, "tau_scale": args.tau_scale,
                                                   "head_sets": str(head_sets), "locus_sets": str(locus_sets or ""), "n_layers": self.n_layers, "n_heads": self.n_heads,
                                                   "written_by": str(getattr(args, "out", "")), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                          "pools": self.raw}, indent=1))
                log(f"mech: pools written to {pf}")
        self.pools = {k: M.pool_tensors(w, self.n_layers, self.n_heads) for k, w in self.raw.items()}
        self.layers = sorted({l for p in self.pools.values() for l in p})
        self.W = {l: out_proj_module(model, l).weight for l in self.layers}
        log(f"mech: targets {self.dir} (k={self.cfg['k']} window={self.cfg['window']} "
            f"teacher={Path(self.cfg['model']).name}); student pools "
            + ", ".join(f"{k}:{len(w)}h/{len({M.parse_head(h)[0] for h in w})}L" for k, w in self.raw.items())
            + f"; {len(self.layers)} layers re-run, heads={args.heads}, positions={args.positions}, "
            + f"phases={args.phases}, terms={','.join(self.terms)}, write_norm={self.write_norm}, "
            + f"lambda=({self.lambda_p1},{self.lambda_p2})")

    def _resample(self, w, sets, kind, mode):
        """RandHeads / the bottom-40 control / the uniform control: keep the HD pool's WEIGHT PROFILE and change only
        which heads carry it, so the arm differs from Mech in the ranking alone and not in how peaked the pool is
        (a uniform random pool would confound the two). The algorithm lives in mistill.mech.resample_pool (unchanged;
        moved so a pool can be rebuilt from config.json without a model)."""
        return M.resample_pool(w, sets, kind, mode, self.pool_seed, self.n_layers, self.n_heads, locus_kind=TG.LOCUS)

    def events_of(self, rec):
        return [M.MechEvent(kind=e["kind"], code=e["code"], mention_index=e["mention_index"],
                            char_index=e["char_index"], anchor=e["anchor"], target_id=e["target_id"],
                            competitor_ids=list(e["competitor_ids"]),
                            spans={k: [tuple(x) for x in v] for k, v in e["spans"].items()})
                for e in rec["events"]]

    def student_ids(self, events, trace, tok, inv):
        """A cross-tokenizer student needs its OWN target / competitor ids: the write term is its
        own margin in its own vocabulary. Same-tokenizer students keep the stored ids."""
        if inv is None:
            return events
        ev, summ = self.task.extract_events(trace, tok, self.task.example_context(inv, self.example_id), gold=[], seed=self.seed, example_id=self.example_id)
        t_off = [tuple(o) for o in tok(trace, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        own = self.task.teacher_events(ev, t_off, self.prompt_len, self.buckets, self.full, ctx=summ)
        return [student for _, student in AA.matched_pairs(events, own, self.full, self.target_key)]

    def mem(self, tag):
        """Allocated / reserved GiB at a named point. The mech arm OOM'd on a 95 GiB card at
        both the median and the worst note, and the footprint is spread across the base training
        state, the retained hidden states and the layer re-run -- which of those dominates is an
        empirical question, not one to reason about from parameter counts."""
        if self.mem_debug and torch.cuda.is_available():
            log(f"    [mem] {tag:22s} alloc {torch.cuda.memory_allocated() / 2**30:6.2f} GiB  "
                f"reserved {torch.cuda.memory_reserved() / 2**30:6.2f} GiB  "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:6.2f} GiB")

    def loss_for(self, ex, prompt, trace, off, n_prompt, text, model, inner, hidden_states, x,
                 head, feats, tok, inv):
        """(loss, parts) for one example, or (None, {}) when nothing is supervisable."""
        f = self.dir / f"{ex}.mech.pt"
        if not f.exists():
            return None, {}
        rec = torch.load(f, weights_only=False, map_location="cpu")
        self.full, self.prompt_len, self.example_id = prompt + trace, len(prompt), ex
        self.buckets = self.task.build_buckets(prompt, trace)
        n_base = len(self.buckets)
        assert n_base == rec["n_base"], f"{ex}: bucket axis differs from the teacher's ({n_base} vs {rec['n_base']})"
        coff = TG.canonical_offsets(off, n_prompt, text, prompt)
        base_tb = torch.tensor(token_bucket(coff, self.buckets))
        events = self.student_ids(self.events_of(rec), trace, tok, inv)
        plan = TG.build_plan(events, coff, text=self.full, window=self.window, lo=n_prompt, phases=self.task.spec.loss_phases,
                             phase_of=self.task.spec.phase_of, pool_of=self.task.spec.pool_of)
        if not plan.events:
            return None, {}
        if self.positions_mode == "random":
            plan = self._randomise(plan, ex, n_prompt, len(off))
        positions = plan.all_positions()
        self.mem("before capture")
        qkv, qidx, n_rep, scaling = capture_student_mech(model, inner, hidden_states, self.layers, positions, x)
        self.mem(f"after capture ({len(self.layers)}L)")
        U = model.lm_head.weight
        from torch.utils.checkpoint import checkpoint

        def att_fn(layer, pos):
            """(H, len(pos), K) attention rows, recomputed in backward instead of retained.

            The other memory-critical tensor: on the corpus's worst note one pool's rows are
            (32, 1543, 41,839) fp32 = 7.7 GiB, and the pools span ~16 layers, so retaining them
            would need well over 100 GiB. Checkpointing keeps only the Q/K they are built from
            (themselves already checkpointed in capture_student_mech), and
            `weighted_rows(chunk=...)` bounds the live tensor to (H, chunk, K)."""
            q_, k_, _ = qkv[layer]
            fn = lambda a, b: rows_from_qk(a, b, pos, n_rep, scaling, qidx or None)
            return checkpoint(fn, q_, k_, use_reentrant=False) if torch.is_grad_enabled() else fn(q_, k_)

        def z_fn(layer, pos):
            """(len(pos), H*d) head outputs, chunked over rows and checkpointed WITH the rows.

            The rows and z have to be inside one checkpointed region: computing z outside it
            leaves the row tensor and the value contraction in the graph, which is what made the
            write term cost 46.8 GiB at P2."""
            q_, k_, v_ = qkv[layer]
            outs = []
            for i in range(0, len(pos), TG.ROW_CHUNK):
                blk = pos[i:i + TG.ROW_CHUNK]

                def one(a, b, c, _blk=blk):
                    return TG.head_outputs(rows_from_qk(a, b, _blk, n_rep, scaling, qidx or None),
                                           c, self.n_heads)

                outs.append(checkpoint(one, q_, k_, v_, use_reentrant=False)
                            if torch.is_grad_enabled() else one(q_, k_, v_))
            return outs[0] if len(outs) == 1 else torch.cat(outs, 0)

        def logits_fn(pos):
            idx = torch.tensor([p - (n_prompt - 1) for p in pos], device=feats.device)
            return head(feats.index_select(0, idx)).float()

        pairs, parts_out = {}, {}
        for phase in self.phases:
            st = rec["phases"].get(phase)
            if st is None or not plan.rows.get(phase):
                continue
            s_pt = TG.phase_targets(plan, phase, self.pools, att_fn, base_tb, coff, n_base,
                                    terms=self.terms, z_fn=z_fn, W_by_layer=self.W, U=U,
                                    logits_fn=logits_fn, n_heads=self.n_heads, chunk=self.row_chunk,
                                    mem=(self.mem if self.mem_debug else None))
            keys_t = TG.stored_row_keys(st, rec["events"], self.target_key)
            keys_s = TG.row_keys(plan, phase, self.target_key)
            rows_t = [TG.Row(*r) for r in st["rows"]]
            strict = self.target_key != "legacy"                # one-to-one: every teacher row its own student row
            it, is_ = TG.align(keys_t, keys_s, strict)
            if not it:
                continue
            et, es = TG.align(TG.event_keys(keys_t, rows_t), TG.event_keys(keys_s, plan.rows[phase]), strict)
            dev = s_pt.p.device
            t_pt = M.PhaseTargets(p=st["p"].float().to(dev), m=st["m"].to(dev), c=st["c"].to(dev))
            pairs[phase] = (TG.restrict(t_pt, it, et), TG.restrict(s_pt, is_, es))
            parts_out[f"{phase}_rows"] = len(it)
            self.mem(f"after {phase} ({len(plan.rows[phase])} rows)")
        if not pairs:
            return None, {}
        loss, parts = M.mech_loss(p1=pairs.get("P1"), p2=pairs.get("P2"),
                                  lambda_p1=self.lambda_p1, lambda_p2=self.lambda_p2, terms=self.terms,
                                  write_norm=self.write_norm)
        parts.update(parts_out)
        # `qkv` must stay alive: the checkpointed row computation is re-run during BACKWARD,
        # which happens after this function returns. It is freed with the graph.
        return loss, parts

    def _randomise(self, plan, ex, lo, n_tokens):
        """RandPos: the same targets read at uniformly sampled trace positions. The events (and
        so the per-event bucket maps) are untouched -- the arm receives exactly as much teacher
        signal as Mech, at the wrong places."""
        rng = random.Random(f"{self.seed}:{ex}")
        # The last legal position is n_tokens - 2, not n_tokens - 1: the write term reads logits
        # through `feats`, which covers the positions that PREDICT trace tokens, i.e. indices
        # n_prompt-1 .. n_tokens-2. A row on the final token would index one past the end.
        hi = n_tokens - 2
        for phase, rs in plan.rows.items():
            for r in rs:
                r.pos = rng.randint(lo, hi) if hi > lo else lo
        return plan


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default="", help="teacher path (needed by feature_kd)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--targets", default="", help="precompute_targets.py dir; required for --kl-mode topk")
    ap.add_argument("--split", default="train")
    ap.add_argument("--arm", choices=["vanilla", "feature_kd", "distillm2", "mech"], default="vanilla")
    ap.add_argument("--student-traces", default="", help="distillm2: dir of <example_id>.txt base-student generations for the train prompts")
    ap.add_argument("--d2-beta", type=float, default=1.0)
    ap.add_argument("--d2-gradual-beta", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--global-batch", type=int, default=8)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--kl-mode", choices=["topk", "uld", "none"], default="topk", help="topk: same-tokenizer KL; uld: cross-tokenizer sorted-probability L1 over the same bins; none: CE only")
    ap.add_argument("--lambda-attn", type=float, default=1.0)
    ap.add_argument("--lambda-hid", type=float, default=1.0)
    ap.add_argument("--n-pairs", type=int, default=4)
    ap.add_argument("--n-attn", type=int, default=64, help="feature-KD: sampled trace positions per note whose attention rows are matched (256 OOM'd on one RTX beside fp32-master training)")
    # --- mech arm (DT-001); every ablation is a flag, and all of them are dumped into config.json
    ap.add_argument("--mech-targets", default="", help="precompute_targets.py --mech output dir (required for --arm mech)")
    ap.add_argument("--student-head-sets", default="", help="HD-S head_sets_contrast.json for THIS student (w^S)")
    ap.add_argument("--student-locus-sets", default="", help="HD-S head_sets_locus.json; without it the P1 window uses the emission set")
    ap.add_argument("--phases", choices=["p1", "p2", "both"], default="both", help="ablation A")
    ap.add_argument("--heads", choices=["hd", "random", "bottom", "uniform", "attn_mass"], default="hd", help="ablation B / the appendix control: which heads carry the pool's weights; uniform = every head of the HD pool's layers with equal weight (the event-local uniform-attention control, rebuttal W2.3); attn_mass = DT-018 patch-free pools from --pool-file")
    ap.add_argument("--event-weight", type=float, default=1.0, help="rebuttal W2.1 (event-weighted CoT-KD): multiply the CE / KL loss at the teacher's event tokens and P1 window positions (from --mech-targets) by this factor; vanilla arm, same-tokenizer student")
    ap.add_argument("--positions", choices=["events", "random"], default="events", help="ablation B: RandPos reads the same targets at uniformly sampled trace positions")
    ap.add_argument("--terms", default="attn,write,inter", help="ablation C: which of the three terms each phase uses")
    ap.add_argument("--window", type=int, default=-1, help="P1 locus window; -1 = the targets' own (ablation D: 0)")
    ap.add_argument("--mem-debug", action="store_true", help="log allocated/reserved/peak GiB at each stage of the mech loss")
    ap.add_argument("--row-chunk", type=int, default=128, help="supervised rows per attention-row materialisation; the live (H, chunk, K) tensor is ~0.7 GiB at 128 on a 42k-token note")
    ap.add_argument("--k", type=int, default=40, help="student head-pool size (ablation E)")
    ap.add_argument("--tau-scale", type=float, default=1.0, help="student pool temperature scale (ablation E)")
    ap.add_argument("--lambda-p1", type=float, default=1.0)
    ap.add_argument("--lambda-p2", type=float, default=1.0)
    ap.add_argument("--write-norm", choices=["none", "znote"], default="none",
                    help="znote: standardise the write scalars over the note's events before the squared error. "
                         "The raw form has a degenerate minimum -- c^S collapses to a constant and the arm lands below "
                         "the untrained student (LOGBOOK 2026-09-20); znote is the design from 2026-09-21 on")
    ap.add_argument("--target-key", choices=list(TG.KEY_MODES), default="legacy",
                    help="DT-014 run A: how stored teacher rows are matched to the student's rows. legacy = (kind, code, "
                         "mention_index, anchor, w), the key of every earlier run (a repeated key keeps the teacher's last row: "
                         "P2C events against several near-misses diverging at one character share one target); nearmiss = the "
                         "same plus the near-miss's canonical spans, a strict one-to-one alignment (mistill.targets.KEY_MODES)")
    ap.add_argument("--event-mode", choices=["char", "token", "auto"], default="auto", help="event extraction for a cross-tokenizer student; auto = token mode when the student's tokenizer is not the teacher's")
    ap.add_argument("--thinking", action="store_true", help="enable_thinking in the chat template (Qwen3 students)")
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="static YaRN on the student (Qwen3-4B: 2, see mistill.rope); <= 1 = none")
    ap.add_argument("--teacher-yarn", type=float, default=4.0, help="static YaRN on the online teacher: the factor its traces and targets were made under")
    ap.add_argument("--teacher-device", default="", help="device for the online teacher (feature_kd / distillm2), e.g. cuda:1; default = the student's")
    ap.add_argument("--student-devices", type=int, default=1, help="split the student's layers over this many GPUs (accelerate device_map, layers in order); inputs enter on cuda:0. feature-KD on Qwen3-4B OOM'd at 92 GiB on one RTX")
    ap.add_argument("--max-seq", type=int, default=0, help="skip examples longer than this (0: the student's window after YaRN); skipped ids go to skipped.json")
    ap.add_argument("--bf16-params", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-seed", type=int, default=None, help="seed of the --heads random pool draw (default: --seed); rebuttal W2.2 freezes the pool across training seeds")
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path")
    ap.add_argument("--pool-file", default="", help="DT-004 E16: JSON {meta, pools: {kind: {head: weight}}} of the student pools actually used -- written on first use, read back and enforced when it exists (a frozen pool across seeds / hosts); the pools also go into config.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated example_ids; for fit checks on a chosen note (--limit takes the FIRST n, which on dtk are median-length)")
    ap.add_argument("--ckpt-every", type=int, default=50, help="optimizer steps")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--probe-every", type=int, default=0, help="optimizer steps between generation probes (0 = off); loss health is not task health (GOLD, LOGBOOK 2026-09-18)")
    ap.add_argument("--probe-notes", type=int, default=2)
    ap.add_argument("--probe-tokens", type=int, default=96)
    ap.add_argument("--probe-mode", choices=["answer", "trace"], default="answer",
                    help="answer: teacher-force the trace to </think> and generate the answer list (catches GOLD-style "
                         "answer collapse); trace: generate from the prompt (sees only the opening of the reasoning)")
    args = ap.parse_args()
    task = get_task(args.task)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "done").exists() and (out / "final" / "config.json").exists():
        log(f"{out} already done; nothing to do"); return 0          # array-chain resume after completion
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cuda = torch.cuda.is_available()
    items = load_corpus(args.data, args.traces, args.targets if args.kl_mode in ("topk", "uld") else "", args.split, args.limit,
                        mech_targets=args.mech_targets if args.arm == "mech" or args.event_weight != 1.0 else "",
                        only=[x for x in args.only.split(",") if x])
    assert items, "no trainable examples (valid trace + targets)"
    (out / "config.json").write_text(json.dumps({**vars(args), "n_examples": len(items),
                                                 "example_ids": [x["example_id"] for x in items],
                                                 "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    log(f"{args.arm}: {len(items)} examples x {args.epochs} epochs, global batch {args.global_batch}, seed {args.seed}")

    tok = AutoTokenizer.from_pretrained(args.student)
    dtype = torch.bfloat16 if args.bf16_params else torch.float32
    if args.student_devices > 1:
        per = int(0.92 * torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
        dmap = {"device_map": "balanced", "max_memory": {i: f"{per}GiB" for i in range(args.student_devices)}}
    else:
        dmap = {"device_map": device}
    model = AutoModelForCausalLM.from_pretrained(args.student, dtype=dtype, attn_implementation="sdpa", **dmap, **yarn_config(args.student, args.yarn_factor))
    if args.student_devices > 1:
        log(f"student over {args.student_devices} GPUs: " + ", ".join(f"{k}->{v}" for k, v in list(model.hf_device_map.items())[:3]) + " ... " + ", ".join(f"{k}->{v}" for k, v in list(model.hf_device_map.items())[-2:]))
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    max_seq = args.max_seq or max_len(args.student, args.yarn_factor)
    skipped = []
    for it in items:                                                 # length guard: nothing beyond the student's window trains
        n = len(tok(chat_prefix(tok, it["prompt"].read_text(), args.thinking), add_special_tokens=False).input_ids) + len(tok(it["trace"].read_text(), add_special_tokens=False).input_ids)
        if n > max_seq:
            skipped.append({"example_id": it["example_id"], "n_tokens": n})
    if skipped:
        items = [it for it in items if it["example_id"] not in {s_["example_id"] for s_ in skipped}]
        (out / "skipped.json").write_text(json.dumps({"max_seq": max_seq, "skipped": skipped}, indent=1))
    log(f"student window {max_seq} tokens (YaRN x{args.yarn_factor:g}); {len(skipped)} examples skipped, {len(items)} train")
    (out / "config.json").write_text(json.dumps({**vars(args), "n_examples": len(items), "max_seq": max_seq, "n_skipped": len(skipped),
                                                 "example_ids": [x["example_id"] for x in items],
                                                 "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    # Seed BEFORE anything that draws random numbers (FeatureKD's adapters are initialised in its
    # constructor, below): with the seeding left in the non-resume branch further down, --seed did not
    # control adapter init and the feature-KD `hid` term varied run to run. The resume branch's
    # set_rng_state restore stays where it is, after this, so resuming still reproduces exactly.
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    tdev = args.teacher_device or device
    fkd = FeatureKD(args.teacher, model, args.n_pairs, args.n_attn, device, yarn=args.teacher_yarn, teacher_device=tdev) if args.arm == "feature_kd" else None
    mech = None
    mech_inv = None
    if args.arm == "mech":
        assert args.mech_targets and (args.student_head_sets or args.heads == "attn_mass"), "--arm mech needs --mech-targets and --student-head-sets, except A-attn"
        mech = MechArm(args.mech_targets, args.student_head_sets, args.student_locus_sets, model, args, task=task)
        cj = json.loads((out / "config.json").read_text())                 # DT-004 E16: the pools used, in the run's own record
        cj.update({"pools": mech.raw, "pool_source": mech.pool_source, "pool_matches_draw": mech.pool_matches_draw, "pool_seed_effective": mech.pool_seed})
        (out / "config.json").write_text(json.dumps(cj, indent=1))
        fp_t = mech.cfg.get("tok_fingerprint")
        if fp_t:
            same_tok = fp_t == TG.tokenizer_fingerprint(tok)
        else:                                                        # targets built before the fingerprint existed
            same_tok = Path(mech.cfg.get("model", "")).name == Path(args.student).name
            log("WARNING: mech targets carry no tokenizer fingerprint; falling back to a model-name comparison")
        mode = args.event_mode if args.event_mode != "auto" else ("char" if same_tok else "token")
        log(f"mech: student tokenizer {'MATCHES' if same_tok else 'differs from'} the teacher's "
            f"({TG.tokenizer_fingerprint(tok)} vs {fp_t or 'unknown'})")
        if not same_tok:                                             # a cross-family student re-derives its own ids
            mech_inv = task.load_inventory(args.data, tok, mode=mode)
            log(f"mech: cross-tokenizer student, own event ids in {mode} mode ({len(getattr(mech_inv, 'codes', getattr(mech_inv, 'examples', [])))} inventory entries)")
    ew_inv = None
    ew_coverage = {}
    if args.event_weight != 1.0 and args.kl_mode == "uld":
        if args.arm != "vanilla" or not args.mech_targets or args.target_key != "nearmiss":
            raise ValueError("cross-tokenizer event weights require --arm vanilla --mech-targets and --target-key nearmiss")
        mode = args.event_mode if args.event_mode != "auto" else "token"
        ew_inv = task.load_inventory(args.data, tok, mode=mode)
    elif args.event_weight != 1.0 and args.kl_mode not in ("topk", "uld"):
        raise ValueError("event weights require topk or uld CoT-KD")
    d2 = None
    if args.arm == "distillm2":
        assert args.teacher and args.student_traces, "distillm2 needs --teacher and --student-traces"
        d2_teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16, device_map=tdev, attn_implementation="sdpa", **yarn_config(args.teacher, args.teacher_yarn)).eval()
        for p_ in d2_teacher.parameters():
            p_.requires_grad_(False)
        d2 = Distillm2State(beta=args.d2_beta, gradual_beta=args.d2_gradual_beta)
        items = [it for it in items if (Path(args.student_traces) / f"{it['example_id']}.txt").exists()]
        log(f"distillm2: {len(items)} examples with a base-student trace; teacher online")
    inner = getattr(model, "model", model)                          # the decoder without the LM head
    params = list(model.parameters()) + (list(fkd.adapters.parameters()) if fkd else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(items) / args.global_batch)
    total_steps = steps_per_epoch * args.epochs
    warm = max(int(args.warmup * total_steps), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(max(s - warm, 0) / max(total_steps - warm, 1), 1.0)))))

    # ---- resume
    state = {"epoch": 0, "cursor": 0, "step": 0}
    ck = out / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        if fkd: fkd.adapters.load_state_dict(c["adapters"])
        torch.set_rng_state(c["rng_torch"]); (torch.cuda.set_rng_state(c["rng_cuda"]) if cuda and c["rng_cuda"] is not None else None); random.setstate(c["rng_py"]); np.random.set_state(c["rng_np"])
        state = c["state"]
        log(f"resumed at epoch {state['epoch']} cursor {state['cursor']} step {state['step']}")

    def save_checkpoint():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "adapters": fkd.adapters.state_dict() if fkd else None, "state": state,
                    "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None,
                    "rng_py": random.getstate(), "rng_np": np.random.get_state()}, out / "checkpoint.pt.tmp")
        (out / "checkpoint.pt.tmp").replace(ck)

    metrics_f = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    for epoch in range(state["epoch"], args.epochs):
        order = list(range(len(items)))
        random.Random(args.seed * 1000 + epoch).shuffle(order)          # epoch order is a pure function of (seed, epoch): resumable
        cursor = state["cursor"] if epoch == state["epoch"] else 0
        SUB = ("P1_attn", "P1_write", "P1_inter", "P2_attn", "P2_write", "P2_inter")
        acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "attn": 0.0, "hid": 0.0, "P1": 0.0, "P2": 0.0, "rows": 0.0, "ev_extra": 0.0, "n": 0, **{k: 0.0 for k in SUB}}
        while cursor < len(order):
            if args.stop_after and time.time() - t0 > args.stop_after:
                state.update(epoch=epoch, cursor=cursor); save_checkpoint()
                log("wall budget spent; checkpointed"); return 0
            batch = order[cursor:cursor + args.global_batch]
            for j in batch:
                it = items[j]
                prompt, trace = it["prompt"].read_text(), it["trace"].read_text()
                ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, args.thinking)
                T = len(ids) - n_prompt
                x = torch.tensor([ids], device=device)
                tokens = x[:, n_prompt:]
                feat = fkd.teacher_pass(prompt, trace, args.thinking, random.Random(args.seed * 7919 + epoch * 131 + j)) if fkd else None
                cap = None
                if feat:
                    q_stud = [char_to_token(off, n_prompt, c + len(text)) for c in feat["q_char"]]
                    buckets_s = build_buckets(prompt, trace, prompt_offset=text.index(prompt))   # same buckets, this template's offsets
                    assert len(buckets_s) == len(feat["buckets"])
                # cache_enabled=False: autocast otherwise keeps a bf16 copy of every fp32 weight
                # (8 GB) for the whole region; re-casting per use is cheap next to the 36k-token
                # matmuls and the same numbers. Vanilla peaked at 88-92 GiB with the cache on,
                # leaving no room for the feature-KD rows (OOM x3).
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and not args.bf16_params, cache_enabled=False):
                    # The (T, V) logits are never materialised: the losses apply the LM head chunk
                    # by chunk (losses.chunked_sum(head=...)); the decoder is run directly.
                    outp = inner(x, output_hidden_states=bool(feat) or mech is not None)
                    feats = outp.last_hidden_state[0, n_prompt - 1:n_prompt - 1 + T]      # positions predicting the trace tokens
                    head = model.lm_head
                    odev = head.weight.device                                    # where the logits land (tied embeddings: cuda:0 even when the last layers sit on cuda:1)
                    feats = feats.to(odev); tokens = tokens.to(odev)
                    if feat:
                        cap = capture_student_qk(model, inner, outp.hidden_states, [s for s, _ in fkd.pairs], q_stud, x)
                    if d2 is not None:
                        # Two independent halves, each forwarded and backpropagated on its own so
                        # the two 30k-token sequences' activations never coexist (OOM otherwise);
                        # the teacher's (T, V) logits stay on the teacher's card, chunks cross.
                        beta = d2.beta_at(state["step"], total_steps)
                        with torch.no_grad():
                            tl_c = d2_teacher(x.to(tdev), logits_to_keep=T + 1).logits[0, :-1]
                        chosen, gap_c, _ = d2.chosen_half(feats, tl_c, tokens[0], head)
                        ((2 - beta) * chosen / len(batch)).backward()
                        del outp, feats, tl_c
                        ys = (Path(args.student_traces) / f"{it['example_id']}.txt").read_text()
                        ids_r, n_prompt_r, _, _ = encode_sequence(tok, prompt, ys, args.thinking)
                        T_r = len(ids_r) - n_prompt_r
                        x_r = torch.tensor([ids_r], device=device)
                        with torch.no_grad():
                            tl_r = d2_teacher(x_r.to(tdev), logits_to_keep=T_r + 1).logits[0, :-1]
                        outp = inner(x_r); feats = outp.last_hidden_state[0, n_prompt_r - 1:n_prompt_r - 1 + T_r].to(odev)
                        rejected, gap_r, _ = d2.rejected_half(feats, tl_r, x_r[0, n_prompt_r:].to(feats.device), head)
                        (beta * rejected / len(batch)).backward()
                        if d2.logp_logq is None:
                            d2._first.append((gap_c, gap_r))
                        loss = ((2 - beta) * chosen + beta * rejected).detach()
                        parts = {"ce": torch.zeros(()), "kl": (chosen + rejected).detach()}
                        del tl_r, chosen, rejected
                    elif args.kl_mode == "topk":
                        tg = torch.load(it["targets"], map_location=odev)
                        assert tg["n_trace"] == T and torch.equal(tg["trace_ids"].to(odev).long(), tokens[0]), f"{it['example_id']}: student/teacher trace tokens differ"
                        ew = event_weights(args, it["example_id"], T, n_prompt, odev) if args.event_weight != 1.0 else None
                        loss, parts = l_cot(feats, tokens[0], tg["top_ids"].long(), tg["top_lp"].float(), tg["log_tail"].float(), args.lambda_kl, head=head, weights=ew)
                    elif args.kl_mode == "uld":
                        # cross-tokenizer: teacher positions are aligned to student positions by
                        # trace character offset (the teacher's trace tokenisation is stored)
                        tg = torch.load(it["targets"], map_location=odev)
                        t_off = tg["trace_offsets"].long()                           # (T_teacher, 2) char spans in the trace
                        s_start = torch.tensor([a - len(text) for a, _ in off[n_prompt:]], device=odev, dtype=torch.long)
                        # student position i -> teacher position whose span contains the student token's start
                        map_i = torch.searchsorted(t_off[:, 0].contiguous(), s_start, right=True) - 1
                        map_i = map_i.clamp(0, t_off.shape[0] - 1)
                        ew = cross_event_weights(args, it["example_id"], prompt, trace, off, n_prompt, tok, ew_inv, task, odev, ew_coverage) if args.event_weight != 1.0 else None
                        ce = ce_chunked(feats, tokens[0], head=head, weights=ew)
                        kl = uld_chunked(feats, tg["top_lp"].float()[map_i], tg["log_tail"].float()[map_i], head=head, weights=ew)
                        loss, parts = ce + args.lambda_kl * kl, {"ce": ce.detach(), "kl": kl.detach()}
                        if ew is not None:
                            with torch.no_grad():
                                ce0 = ce_chunked(feats, tokens[0], head=head)
                                kl0 = uld_chunked(feats, tg["top_lp"].float()[map_i], tg["log_tail"].float()[map_i], head=head)
                            parts.update(ce=ce0, kl=kl0, ev_extra=loss.detach() - ce0 - args.lambda_kl * kl0)
                    else:
                        ce = ce_chunked(feats, tokens[0], head=head); loss, parts = ce, {"ce": ce.detach(), "kl": torch.zeros(())}
                    parts = {k: v.item() for k, v in parts.items()}
                    if mech is not None:
                        mech.mem("after student forward")
                        ml, mp = mech.loss_for(it["example_id"], prompt, trace, off, n_prompt, text,
                                               model, inner, outp.hidden_states, x, head, feats, tok, mech_inv)
                        if ml is not None:
                            loss = loss + ml.to(odev)
                            parts.update({k: (v.item() if torch.is_tensor(v) else v) for k, v in mp.items()})
                            parts["rows"] = mp.get("P1_rows", 0) + mp.get("P2_rows", 0)
                        else:
                            log(f"  {it['example_id']}: no supervisable mech rows; L_CoT only")
                    if feat:
                        tb_s = torch.tensor(token_bucket(off, buckets_s))
                        a_terms, h_terms = [], []
                        for (s_l, t_l), ad in zip(fkd.pairs, fkd.adapters):
                            rows = cap.attention_rows(s_l); ld = rows.device        # the mapped layer's GPU
                            a_terms.append(attention_bucket_kl(feat["att"][t_l].to(ld), rows, None, tb_s.to(ld), len(feat["buckets"]), teacher_pooled=True).to(odev))
                            hs = outp.hidden_states[s_l + 1][0, q_stud]
                            h_terms.append(hidden_mse(hs, feat["hid"][t_l].to(hs.device), ad.to(hs.device)).to(odev))
                        la, lh = torch.stack(a_terms).mean(), torch.stack(h_terms).mean()
                        loss = loss + args.lambda_attn * la + args.lambda_hid * lh
                        parts.update(attn=la.item(), hid=lh.item())
                if d2 is None:
                    (loss / len(batch)).backward()                   # distillm2 backpropagated its halves above
                acc["loss"] += loss.item(); acc["n"] += 1
                for k in ("ce", "kl", "attn", "hid", "P1", "P2", "rows", "ev_extra") + SUB:
                    acc[k] += parts.get(k, 0.0)
                del outp, feats, loss; cap = None
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            cursor += len(batch); state["step"] += 1
            if d2 is not None:
                d2.end_of_first_step()
            if state["step"] % args.log_every == 0:
                keys = ("loss", "ce", "kl", "attn", "hid") + (("ev_extra",) if args.event_weight != 1.0 else ()) + (("P1", "P2", "rows") + SUB if mech else ())
                rec = {"epoch": epoch, "step": state["step"], "lr": sched.get_last_lr()[0], "elapsed": time.time() - t0,
                       **{k: acc[k] / max(acc["n"], 1) for k in keys}, "peak_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else 0.0}
                metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()
                log(f"ep {epoch} step {state['step']}/{total_steps} loss {rec['loss']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.4f}"
                    + (f" attn {rec['attn']:.4f} hid {rec['hid']:.4f}" if fkd else "")
                    + (f" P1 {rec['P1']:.4f} [a {rec['P1_attn']:.3f} w {rec['P1_write']:.3f} i {rec['P1_inter']:.3f}]"
                       f" P2 {rec['P2']:.4f} [a {rec['P2_attn']:.3f} w {rec['P2_write']:.3f} i {rec['P2_inter']:.3f}] rows {rec['rows']:.0f}" if mech else "")
                    + f" lr {rec['lr']:.2e} peak {rec['peak_gib']:.1f} GiB")
                acc = {k: 0.0 for k in acc}; acc["n"] = 0
            if args.probe_every and state["step"] % args.probe_every == 0:
                pr = generation_probe(model, tok, items, list(range(min(args.probe_notes, len(items)))),
                                      args.thinking, args.probe_tokens, device, args.probe_mode, task=task)
                pr.update(step=state["step"], epoch=epoch, kind="probe")
                metrics_f.write(json.dumps(pr) + "\n"); metrics_f.flush()
                log("  probe " + " ".join(f"{k.replace('probe_', '')} {v}" for k, v in pr.items() if k.startswith("probe_")))
            if state["step"] % args.ckpt_every == 0:
                state.update(epoch=epoch, cursor=cursor); save_checkpoint()
        state.update(epoch=epoch + 1, cursor=0)
        save_checkpoint()
        log(f"epoch {epoch} done ({time.time() - t0:.0f}s)")

    final = out / "final"
    model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
    tok.save_pretrained(final)
    final_cfg = json.loads((final / "config.json").read_text())
    optimizer_dtypes = sorted({str(v.dtype) for state_ in opt.state.values() for key, v in state_.items()
                               if key in ("exp_avg", "exp_avg_sq") and torch.is_tensor(v)})
    (out / "precision.json").write_text(json.dumps({"master_weights": str(dtype), "autocast_bf16": bool(cuda and not args.bf16_params),
                                                    "optimizer_state_dtypes": optimizer_dtypes,
                                                    "inference_checkpoint": final_cfg.get("dtype") or final_cfg.get("torch_dtype"),
                                                    "event_weight_coverage": ew_coverage}, indent=1))
    (out / "done").write_text(json.dumps({"steps": state["step"], "seconds": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    ck.unlink(missing_ok=True)                                       # 45 GB of optimizer state per run; final/ is the artifact
    log(f"saved {final}; {state['step']} steps in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
