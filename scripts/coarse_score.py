"""CoarseScore as the paper defines it (content.tex:392-401), not the proxy.

    CoarseScore(h) = E_{q in Q_early} [ kappa(alpha^h_q) * cos(Delta^h(q), c_anchor) ]

Three things separate this from the `gold_lift` proxy every earlier run reported:

  1. Delta^h(q) -- the residual-stream WRITE of head h. gold_lift only ever looked at
     the QK side (where a head reads). The alignment term is about the OV side (what it
     writes), which required capturing V and the output projection.

  2. c_anchor -- a centroid of SEMANTIC ANCHOR embeddings ("heart failure", "pulmonary
     edema"), not the gold label set. A head can align with the right clinical concepts
     while attending nowhere near the gold code strings.

  3. Q_early -- the paper restricts to the first 10-30 GENERATED tokens. The proxy
     sampled the first quarter of traces that ran to 16,384 tokens, a different regime.

Anchors are supplied two ways so the score always comes with its own null:

    oracle    anchors are this case's gold code descriptions. Leaks gold by
              construction, and is the paper's own framing (anchors are given).
    mismatch  ANOTHER example's gold descriptions. This is the null that matters.
              Combining per-example z across examples showed ~97 heads surviving
              Bonferroni -- and ~67 surviving in the NEGATIVE tail, which exposed it
              as an artifact: each head has a stable idiosyncratic alignment with any
              fixed anchor direction, and combining amplifies that instead of
              averaging it out. A random-description anchor does not control for it,
              because it is not the same KIND of vector. Another case's gold anchors
              are: same construction, same size distribution, same clinical register --
              differing only in which case they describe. Any head-level bias appears
              on both sides and cancels.
    random    same count, randomly chosen descriptions. Kept as the weaker control.

The claim being tested is therefore sharp: does a head align with THIS case's clinical
semantics more than with ANOTHER case's? Stable per-head bias cannot fake that.

Components are reported separately as well as multiplied: kurtosis runs to 10^4-10^5
and would otherwise dominate the product entirely, hiding what the cosine does.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture, _repeat_kv  # noqa: E402
from mistill.prompts import spans_from_prompt  # noqa: E402

Q_EARLY_LO, Q_EARLY_HI = 10, 30      # paper: first 10-30 generated tokens
# Offset-anchored windows do not survive contact with these traces. Generated tokens
# 10-30 are BYTE-IDENTICAL across cases -- a fixed task-restating sentence (the trace text is not
# reproduced here) -- Qwen3 thinking-mode preamble, before the model has
# engaged with the case at all. The first ICD code does not appear until token 125-186.
# Asking "does this head prefer THIS case's semantics" during case-independent
# boilerplate can only return zero, and did: 0 of 1,572 heads, every variant.
#
# Mention mode anchors query positions to content instead: the run-up to each of the
# first N candidate codes the model actually names. Those are moments it is
# demonstrably filtering, which is also what makes them a positive control -- if no
# head aligns with a code's own description while the model is emitting that code, the
# instrument cannot see alignment at all and no null result from it means anything.
N_MENTIONS = 0                       # 0 = every distinct in-inventory code the trace names
MENTION_WINDOW = 3                   # positions ending at the code's first token
N_SELF_MM = 200                      # other-code anchors, the per-mention null (was 20 through CS-003)
N_CONC_SUB = 8                       # individual concept-null draws kept per position, for calibration
CODE_RE = None                       # compiled in main()
N_RANDOM_SETS = 20
N_SINK = 8                           # attention-sink prefix, measured in DIAG-001
MIN_BLOCK_MASS = 1e-3                # below this the renormalised block row is noise

# The kurtosis term as literally defined does not discriminate at this context length.
# Excess kurtosis of a distribution over n positions is n-3 when one-hot; here n is
# ~107k, and the MEDIAN head measures 61,331 -- effectively ~1.8 positions. DIAG-001
# located the cause: 25.4% of head mass sits on the first 8 tokens. Nearly every head
# looks "sharply peaked" because of sinks, so kappa carries no information and
# CoarseScore collapses to a rescaled cosine.
#
# Three variants are therefore computed and all three reported:
#   full    the paper's definition, unmodified, for disclosure
#   nosink  sinks dropped and renormalised -- isolates whether sinks alone explain it
#   block   restricted to candidate-label positions and renormalised -- "sharply peaked
#           AMONG CANDIDATES", which is what Phase-1 filtering actually claims
# `n_eff` (inverse participation ratio) accompanies them because "attends to ~12
# labels" is interpretable in a way that "kurtosis 61,331" is not.
KURT_VARIANTS = ("full", "nosink", "block")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


_ANCHOR_CACHE: dict = {}


def anchor_vec(model, tok, phrase, device):
    """Mean input-embedding vector of one phrase's tokens, cached by phrase text.

    The 5,651-label inventory is shared across every example, so each description is
    embedded once per run rather than once per example. This is what makes N_SELF_MM=200
    and the per-concept null (~1,300 anchors per example) cost nothing measurable.
    """
    v = _ANCHOR_CACHE.get(phrase)
    if v is None:
        emb = model.get_input_embeddings().weight
        ids = tok(phrase, add_special_tokens=False).input_ids
        if not ids:
            return None
        v = emb[torch.tensor(ids, device=emb.device)].float().mean(0).to(device)
        _ANCHOR_CACHE[phrase] = v
    return v


def anchor_centroid(model, tok, phrases, device):
    """Mean input-embedding vector over the anchor phrases' tokens.

    Delta^h(q) lives in the residual stream, so the anchor must live there too; the
    input embedding matrix is the natural d_model-space representation of a phrase.
    """
    vecs = [v for v in (anchor_vec(model, tok, p, device) for p in phrases) if v is not None]
    if not vecs:
        return None
    return torch.stack(vecs).mean(0)


def main() -> int:
    global N_SELF_MM
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qpos-mode", choices=("offset", "mention"), default="mention")
    # The self-mismatch null must mirror the observation's structure. The observation holds
    # one anchor across a mention's WIN positions and changes it between mentions, so the
    # null draws one wrong code per mention, not one per position. Drawing per position
    # makes each null slot an average over WIN*N_MENTIONS different codes, which shrinks its
    # variance and inflates z by 15-30% (LOGBOOK section 10, null_construction_check.py).
    ap.add_argument("--null-construction", choices=("matched", "redrawn"),
                    default="matched",
                    help="matched: one wrong code per mention (default). "
                         "redrawn: one per position -- CS-001/CS-002 behaviour, inflates z")
    ap.add_argument("--n-mentions", type=int, default=N_MENTIONS,
                    help="cap on distinct codes scored per trace; 0 = all (CS-004 default)")
    ap.add_argument("--n-self-mm", type=int, default=N_SELF_MM,
                    help="wrong-code anchors per mention in the self null")
    # The seeded RNG used to advance once per example across the run, so the SAME trace
    # scored in two runs of different size drew different comparison codes and a head's
    # z moved (LOGBOOK section 10: L33H32 6.32 -> 3.69 with nothing about the head changed).
    # `example` seeds the draw from the example id so every null is reproducible on its own.
    ap.add_argument("--seed-mode", choices=("example", "run"), default="example",
                    help="example: per-example seed (default). run: CS-003 behaviour")
    ap.add_argument("--stop-after", type=float, default=0.0,
                    help="seconds of wall budget; exit cleanly between examples once spent "
                         "so a Slurm array chain can resume (0 = no budget)")
    args = ap.parse_args()
    N_SELF_MM = args.n_self_mm
    import re
    global CODE_RE
    CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")

    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    gold_by_ex = {m["example_id"]: m["gold"] for m in manifest}
    have = {p.name for p in (run / "examples").iterdir() if (p / "trace.txt").exists()}
    done = {p.name for p in out.iterdir() if (p / "coarse.jsonl").exists()}
    todo = [m for m in manifest if m["example_id"] in have and m["example_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"{len(have)} traces, {len(done)} scored, {len(todo)} to do")
    if not todo:
        return 0

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoConfig.from_pretrained(args.model)
    theta = getattr(base, "rope_theta", None) or \
        (getattr(base, "rope_parameters", None) or {}).get("rope_theta")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        rope_parameters={"rope_type": "yarn", "factor": args.yarn_factor,
                         "original_max_position_embeddings": base.max_position_embeddings,
                         "rope_theta": theta},
        max_position_embeddings=int(base.max_position_embeddings * args.yarn_factor))
    model.eval()
    dev = model.device
    layers = list(range(0, model.config.num_hidden_layers, args.layer_stride))
    H, D = model.config.num_attention_heads, None
    g = torch.Generator().manual_seed(0)

    t_run = time.time()
    for n, m in enumerate(todo, 1):
        ex = m["example_id"]
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget {args.stop_after:.0f}s spent after {n-1} examples -- "
                f"pausing; rerun to resume (done-detection is per example)")
            return 0
        t0 = time.time()
        if args.seed_mode == "example":
            g_ex = torch.Generator().manual_seed(
                int(hashlib.sha256(ex.encode()).hexdigest()[:8], 16))
        else:
            g_ex = g
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        sp = spans_from_prompt(prompt)
        desc = {c: prompt[a:b] for c, (a, b) in sp["desc"].items()}

        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        n_prompt = enc.input_ids.shape[1]
        base_off = text.index(prompt)
        tr_enc = tok(trace, return_tensors="pt", add_special_tokens=False,
                     return_offsets_mapping=True)
        tr_off = tr_enc.pop("offset_mapping")[0].tolist()
        tr_ids = tr_enc.input_ids
        mentions = []          # (abs_pos_of_code_first_token, code)
        if args.qpos_mode == "mention":
            import bisect
            tstarts = [o[0] for o in tr_off]
            seen = set()
            for mt in CODE_RE.finditer(trace):
                c = mt.group(1)
                if c not in desc or c in seen:
                    continue
                ti = max(bisect.bisect_right(tstarts, mt.start()) - 1, 0)
                mentions.append((n_prompt + ti, c))
                seen.add(c)
                if args.n_mentions and len(mentions) >= args.n_mentions:
                    break
            if not mentions:
                log(f"[{n}/{len(todo)}] {ex}: no in-inventory code mentions, skipping")
                continue
            qpos, pos_code = [], {}
            for abs_p, c in mentions:
                for d_ in range(MENTION_WINDOW):
                    pp = abs_p - (MENTION_WINDOW - 1 - d_)
                    if pp > n_prompt:
                        pos_code.setdefault(pp, c)
                        qpos.append(pp)
            qpos = sorted(set(qpos))
            need = max(qpos) + 1 - n_prompt
            seq = torch.cat([enc.input_ids, tr_ids], dim=1)[:, : n_prompt + need]
            phase_of = {p: "mention" for p in qpos}
            # Per-mention metadata for the analysis side. A mention is a code's FIRST
            # occurrence, so every one is a retrieval act; what distinguishes them is
            # whether the code enters a fresh ICD region or is a sibling of one already on
            # the table (N18.9 after N18.1) -- a within-category contrast, Phase-2
            # behaviour at a first mention. Category = the 3-character ICD-10-CM prefix.
            gold_set = set(m["gold"])
            ment_meta, seen_cat = {}, set()
            for mi, (abs_p, c) in enumerate(mentions):
                cat = c.split(".")[0]
                ment_meta[c] = {"index": mi, "tok_offset": abs_p - n_prompt,
                                "is_gold": c in gold_set,
                                "is_sibling_of_prior": cat in seen_cat}
                seen_cat.add(cat)
        else:
            if tr_ids.shape[1] < Q_EARLY_HI:
                log(f"[{n}/{len(todo)}] {ex}: trace too short, skipping")
                continue
            seq = torch.cat([enc.input_ids, tr_ids], dim=1)[:, : n_prompt + Q_EARLY_HI]
            qpos = list(range(n_prompt + Q_EARLY_LO, n_prompt + Q_EARLY_HI))
            pos_code, phase_of = {}, {p: "early" for p in qpos}
            ment_meta = {}

        gold = [c for c in m["gold"] if c in desc]
        codes = sorted(desc)
        anchors = {"oracle": anchor_centroid(model, tok, [desc[c] for c in gold], dev)}
        # mismatched: every OTHER example's gold anchors, same construction
        for other, og in gold_by_ex.items():
            if other == ex:
                continue
            og = [c for c in og if c in desc]
            if not og:
                continue
            a = anchor_centroid(model, tok, [desc[c] for c in og], dev)
            if a is not None:
                anchors[f"mm::{other}"] = a
        for r in range(N_RANDOM_SETS):
            sel = torch.randperm(len(codes), generator=g)[: max(len(gold), 1)].tolist()
            anchors[f"random{r}"] = anchor_centroid(
                model, tok, [desc[codes[i]] for i in sel], dev)
        anch = torch.stack([anchors[k] for k in anchors])                # (A, d_model)
        anch = torch.nn.functional.normalize(anch, dim=-1)
        keys = list(anchors)
        # POSITIVE CONTROL: at each position, the anchor is the description of the code
        # the model is about to emit there, against N_SELF_MM other codes' descriptions.
        # Same construction on both sides, differing only in WHICH code.
        self_vec, self_mm = {}, {}
        if pos_code:
            # Group positions by the code being emitted. Each code appears at exactly one
            # mention (the scan dedupes), so this is a grouping by mention.
            by_mention = {}
            for pp, c in pos_code.items():
                by_mention.setdefault(c, []).append(pp)
            for c, pps in by_mention.items():
                v = anchor_centroid(model, tok, [desc[c]], dev)
                if v is None:
                    continue
                vn = torch.nn.functional.normalize(v, dim=-1)
                if args.null_construction == "matched":
                    # one draw for the whole mention, shared by its positions
                    sel = torch.randperm(len(codes), generator=g_ex)[: N_SELF_MM + 1].tolist()
                    others = [codes[i] for i in sel if codes[i] != c][:N_SELF_MM]
                    mv = [x for x in (anchor_centroid(model, tok, [desc[o]], dev)
                                      for o in others) if x is not None]
                    if not mv:
                        continue
                    mvn = torch.nn.functional.normalize(torch.stack(mv), dim=-1)
                    for pp in pps:
                        self_vec[pp], self_mm[pp] = vn, mvn
                else:
                    for pp in pps:
                        sel = torch.randperm(len(codes),
                                             generator=g_ex)[: N_SELF_MM + 1].tolist()
                        others = [codes[i] for i in sel if codes[i] != c][:N_SELF_MM]
                        mv = [x for x in (anchor_centroid(model, tok, [desc[o]], dev)
                                          for o in others) if x is not None]
                        if not mv:
                            continue
                        self_vec[pp] = vn
                        self_mm[pp] = torch.nn.functional.normalize(torch.stack(mv), dim=-1)

        # PER-CONCEPT ANCHOR (replaces the centroid as the case-level anchor). One anchor
        # per gold code, reduced by MAX over the note's gold codes: "is the head pointed at
        # SOME true diagnosis". The centroid stays in `anchors["oracle"]` for disclosure only;
        # CS-003 measured it at chance (7/100 vs 5.0) and 100/100 notes span >1 ICD chapter.
        #
        # The null must be a max over a MATCHED number of concepts -- a max over 13 draws is
        # biased against a mean and against a max over 25. So each other example's gold set
        # is subsampled to this note's gold count before its max is taken. Same construction,
        # same count, differing only in which case.
        conc_groups = [list(gold)]
        for other, og in gold_by_ex.items():
            if other == ex:
                continue
            og = [c for c in og if c in desc]
            if not og:
                continue
            if len(og) > len(gold):
                perm = torch.randperm(len(og), generator=g_ex)[: len(gold)].tolist()
                og = [og[i] for i in perm]
            conc_groups.append(og)
        conc_flat = [c for grp in conc_groups for c in grp]
        conc_all = torch.nn.functional.normalize(torch.stack(
            [anchor_vec(model, tok, desc[c], dev) for c in conc_flat]), dim=-1)  # (Ntot, d)
        G = max(len(grp) for grp in conc_groups)
        conc_idx = torch.full((len(conc_groups), G), len(conc_flat), dtype=torch.long)
        off = 0
        for gi, grp in enumerate(conc_groups):
            conc_idx[gi, : len(grp)] = torch.arange(off, off + len(grp))
            off += len(grp)
        conc_idx = conc_idx.to(dev)                     # pad index -> the -inf column
        n_conc_null = len(conc_groups) - 1

        n_mm = sum(1 for k in anchors if k.startswith("mm::"))
        log(f"[{n}/{len(todo)}] {ex}: {seq.shape[1]:,} tokens, "
            f"Q_early={len(qpos)} positions, {len(gold)} gold anchors, "
            f"{n_mm} mismatched, {N_RANDOM_SETS} random"
            + (f", {len(self_vec)} self-anchored positions over {len(mentions)} mentions "
               f"[{', '.join(c for _, c in mentions[:4])}...]" if pos_code else "")
            + f", concept null {n_conc_null} x max-of-{len(gold)}")

        # candidate-block token positions: the whole "CODE - description" line
        import bisect
        starts = [o[0] for o in offsets]
        blk = set()
        for c, (c0, c1) in sp["line"].items():
            a0, b0 = c0 + base_off, c1 + base_off
            i = max(bisect.bisect_right(starts, a0) - 1, 0)
            j = bisect.bisect_left(starts, b0)
            blk.update(x for x in range(i, min(j + 1, len(offsets)))
                       if offsets[x][1] > a0 and offsets[x][0] < b0)
        blk_idx = torch.tensor(sorted(blk), device=dev)

        cap = AttentionCapture(model, layers=layers, query_positions=qpos, capture_v=True)
        with torch.no_grad(), cap.capturing():
            getattr(model, "model", model)(input_ids=seq.to(dev))

        rows = []
        P = len(qpos)
        pp_keys = ("cos_self", "cos_selfmm_mean", "cos_selfmm_sd",
                   "cos_concept", "cos_conceptmm_mean", "cos_conceptmm_sd",
                   "s_block", "n_eff_block", "block_mass",
                   "kurt_full", "kurt_nosink", "kurt_block")
        pp_out = {k: [] for k in pp_keys}          # per layer (H, P) -> concat over layers
        pp_sub_out, layer_head = [], []
        torch.set_grad_enabled(False)
        for layer in layers:
            q, k = cap.q[layer], _repeat_kv(cap.k[layer], cap.n_rep)
            v = _repeat_kv(cap.v[layer], cap.n_rep)
            # detach: the scoring loop runs outside no_grad, and o_proj is a live
            # Parameter -- without this every einsum builds an autograd graph.
            wo = cap._out_proj(layer).detach().float()                    # (d_model, H*d)
            d = cap.head_dim
            if D is None:
                D = wo.shape[0]
            wor = wo.view(D, H, d)
            acc = {(kk, kv): torch.zeros(H, device=dev)
                   for kk in keys for kv in KURT_VARIANTS}
            acck = {kv: torch.zeros(H, device=dev) for kv in KURT_VARIANTS}
            accn = torch.zeros(H, device=dev)
            accbm = torch.zeros(H, device=dev)
            acc_self = {kv: torch.zeros(H, device=dev) for kv in KURT_VARIANTS}
            acc_selfmm = {kv: torch.zeros(H, N_SELF_MM, device=dev)
                          for kv in KURT_VARIANTS}
            acc_conc = {kv: torch.zeros(H, device=dev) for kv in KURT_VARIANTS}
            acc_concmm = {kv: torch.zeros(H, n_conc_null, device=dev)
                          for kv in KURT_VARIANTS}
            pp = {k: torch.full((H, P), float("nan"), device=dev) for k in pp_keys}
            pp_sub = torch.full((H, P, N_CONC_SUB), float("nan"), device=dev)
            n_self = 0
            for pi, p in enumerate(qpos):
                qi = cap._qpos_index[p]
                A = torch.softmax(
                    torch.einsum("hd,hsd->hs", q[0, :, qi].float(),
                                 k[0, :, : p + 1].float()) * cap.scaling, dim=-1)
                def kurt_of(x):
                    m = x.mean(-1, keepdim=True); d_ = x - m
                    return ((d_ ** 4).mean(-1)
                            / (d_ ** 2).mean(-1).clamp_min(1e-12) ** 2) - 3

                def renorm(x):
                    return x / x.sum(-1, keepdim=True).clamp_min(1e-12)

                a_blk = A[:, blk_idx]
                blk_mass = a_blk.sum(-1)
                a_blk_n = renorm(a_blk)
                kv = {"full": kurt_of(A),
                      "nosink": kurt_of(renorm(A[:, N_SINK:])),
                      "block": kurt_of(a_blk_n)}
                n_eff = 1.0 / (a_blk_n ** 2).sum(-1).clamp_min(1e-12)
                accn += n_eff
                accbm += blk_mass
                z = torch.einsum("hs,hsd->hd", A, v[0, :, : p + 1].float())
                delta = torch.einsum("mhd,hd->hm", wor, z)                # (H, d_model)
                dn = torch.nn.functional.normalize(delta, dim=-1)
                cos = dn @ anch.T                                         # (H, A)
                # sharpness weights and descriptors, stored per position so the analysis
                # side chooses the weighting (s = 1/n_eff is primary; kurtosis is disclosure)
                pp["s_block"][:, pi] = (a_blk_n ** 2).sum(-1)
                pp["n_eff_block"][:, pi] = n_eff
                pp["block_mass"][:, pi] = blk_mass
                for name_k, val in kv.items():
                    pp[f"kurt_{name_k}"][:, pi] = val
                # per-concept max: observation group 0, then n_conc_null matched null groups
                cc_all = dn @ conc_all.T                                   # (H, Ntot)
                cc_ext = torch.cat([cc_all, torch.full((H, 1), float("-inf"), device=dev)], 1)
                cc_grp = cc_ext[:, conc_idx].max(-1).values                # (H, 1+null)
                cs_conc, cm_conc = cc_grp[:, 0], cc_grp[:, 1:]
                for name_k, val in kv.items():
                    acc_conc[name_k] += val * cs_conc
                    acc_concmm[name_k] += val.unsqueeze(-1) * cm_conc
                pp["cos_concept"][:, pi] = cs_conc
                pp["cos_conceptmm_mean"][:, pi] = cm_conc.mean(-1)
                pp["cos_conceptmm_sd"][:, pi] = cm_conc.std(-1)
                ksub = min(N_CONC_SUB, cm_conc.shape[1])
                pp_sub[:, pi, :ksub] = cm_conc[:, :ksub]
                if p in self_vec:
                    cs = dn @ self_vec[p]                          # (H,)
                    cm = dn @ self_mm[p].T                         # (H, N_SELF_MM)
                    for name_k, val in kv.items():
                        acc_self[name_k] += val * cs
                        acc_selfmm[name_k] += val.unsqueeze(-1) * cm[:, :N_SELF_MM]
                    pp["cos_self"][:, pi] = cs
                    pp["cos_selfmm_mean"][:, pi] = cm.mean(-1)
                    pp["cos_selfmm_sd"][:, pi] = cm.std(-1)
                    if layer == layers[0]:
                        n_self += 1
                for name_k, val in kv.items():
                    acck[name_k] += val
                for j, kk in enumerate(keys):
                    for name_k, val in kv.items():
                        acc[(kk, name_k)] += val * cos[:, j]
            nq = len(qpos)
            rnd = {kvar: torch.stack([acc[(kk, kvar)] for kk in keys
                                      if kk.startswith("random")])
                   for kvar in KURT_VARIANTS}
            mm = {kvar: torch.stack([acc[(kk, kvar)] for kk in keys
                                     if kk.startswith("mm::")])
                  for kvar in KURT_VARIANTS}
            for h in range(H):
                r = {"layer": layer, "head": h,
                     "n_eff_block": round(float(accn[h] / nq), 2),
                     "block_mass": round(float(accbm[h] / nq), 6),
                     "cos_oracle": round(float(acc[("oracle", "full")][h]
                                               / acck["full"][h].clamp_min(1e-9)), 5)}
                ns = max(len(self_vec), 1)
                for kvar in KURT_VARIANTS:
                    r[f"kurt_{kvar}"] = round(float(acck[kvar][h] / nq), 3)
                    if self_vec:
                        r[f"self_{kvar}"] = round(float(acc_self[kvar][h] / ns), 4)
                        r[f"self_{kvar}_mm_mean"] = round(
                            float(acc_selfmm[kvar][h].mean() / ns), 4)
                        r[f"self_{kvar}_mm_sd"] = round(
                            float(acc_selfmm[kvar][h].std() / ns), 4)
                    r[f"concept_{kvar}"] = round(float(acc_conc[kvar][h] / nq), 4)
                    r[f"concept_{kvar}_mm_mean"] = round(
                        float(acc_concmm[kvar][h].mean() / nq), 4)
                    r[f"concept_{kvar}_mm_sd"] = round(
                        float(acc_concmm[kvar][h].std() / nq), 4)
                    r[f"coarse_{kvar}_oracle"] = round(
                        float(acc[("oracle", kvar)][h] / nq), 4)
                    r[f"coarse_{kvar}_random_mean"] = round(
                        float(rnd[kvar][:, h].mean() / nq), 4)
                    r[f"coarse_{kvar}_random_sd"] = round(
                        float(rnd[kvar][:, h].std() / nq), 4)
                    if mm[kvar].shape[0]:
                        r[f"coarse_{kvar}_mm_mean"] = round(
                            float(mm[kvar][:, h].mean() / nq), 4)
                        r[f"coarse_{kvar}_mm_sd"] = round(
                            float(mm[kvar][:, h].std() / nq), 4)
                        r[f"coarse_{kvar}_mm_pctile"] = round(
                            float((mm[kvar][:, h] < acc[("oracle", kvar)][h])
                                  .float().mean()), 4)
                rows.append(r)
            for k in pp_keys:
                pp_out[k].append(pp[k].cpu().numpy())
            pp_sub_out.append(pp_sub.cpu().numpy().astype(np.float16))
            layer_head.extend((layer, h) for h in range(H))
        cap.clear(); del cap; torch.cuda.empty_cache()

        dd = out / ex
        dd.mkdir(exist_ok=True)
        pc = [pos_code.get(p, "") for p in qpos]
        mm_of = lambda p, key, default: ment_meta.get(pos_code.get(p), {}).get(key, default)
        np.savez_compressed(
            dd / "per_position.npz.tmp.npz",
            **{k: np.concatenate(pp_out[k], 0) for k in pp_keys},
            cos_conceptmm_sub=np.concatenate(pp_sub_out, 0),
            layer_head=np.array(layer_head, dtype=np.int16),
            qpos=np.array(qpos, dtype=np.int64),
            pos_code=np.array(pc),
            mention_of=np.array([mm_of(p, "index", -1) for p in qpos], dtype=np.int16),
            mention_index=np.array([mm_of(p, "index", -1) for p in qpos], dtype=np.int16),
            mention_token_offset=np.array([mm_of(p, "tok_offset", -1) for p in qpos],
                                          dtype=np.int32),
            is_gold_mention=np.array([mm_of(p, "is_gold", False) for p in qpos]),
            is_sibling_of_prior=np.array([mm_of(p, "is_sibling_of_prior", False)
                                          for p in qpos]),
        )
        (dd / "per_position.npz.tmp.npz").rename(dd / "per_position.npz")
        (dd / "meta.json").write_text(json.dumps(
            {"example_id": ex, "n_gold_anchors": len(gold), "qpos": [qpos[0], qpos[-1]],
             "n_random_sets": N_RANDOM_SETS, "qpos_mode": args.qpos_mode,
             "null_construction": args.null_construction,
             "seed_mode": args.seed_mode, "n_self_mm": N_SELF_MM,
             "n_mentions": len(mentions), "n_concept_null": n_conc_null,
             "n_concept_sub": N_CONC_SUB,
             "mentions": [[int(a), c] for a, c in mentions],
             "mention_meta": ment_meta,
             "n_self_positions": len(self_vec),
             "seconds": round(time.time() - t0, 1)},
            indent=2))
        # coarse.jsonl last and atomically: its presence is the done-marker for resume
        tmp = dd / "coarse.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.rename(dd / "coarse.jsonl")
        log(f"    {len(rows):,} heads in {time.time()-t0:.0f}s")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
