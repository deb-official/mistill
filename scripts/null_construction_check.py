"""Does redrawing the 20 comparison codes at every position tighten the null?

`coarse_score.py` draws its N_SELF_MM comparison codes *inside* the query-position loop,
so slot j accumulates a different code at each of the 24 positions. mm_sd is then the
spread across 20 slots of position-*averaged* scores. Averaging 24 independent draws
shrinks variance ~sqrt(24), so this construction may produce a tighter null -- and hence a
larger z -- than holding one wrong code fixed across the mention, which is the comparison
the positive control is meant to make.

Reports z under three readings of the same data so the difference is measurable, not
argued.
"""
import argparse, bisect, json, re, sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture, _repeat_kv  # noqa: E402
from mistill.prompts import spans_from_prompt                  # noqa: E402

N_MENTIONS, WIN, N_MM = 8, 3, 20
CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")


def emb_of(model, tok, phrase, dev):
    e = model.get_input_embeddings().weight
    ids = tok(phrase, add_special_tokens=False).input_ids
    if not ids:
        return None
    return e[torch.tensor(ids, device=e.device)].float().mean(0).to(dev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--example", default="mimic_007_nodx")
    ap.add_argument("--heads", default="22:36,33:32,27:17")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    heads = [tuple(int(x) for x in h.split(":")) for h in args.heads.split(",")]
    data, run = Path(args.data), Path(args.run_dir)
    prompt = (data / args.example / "prompt.txt").read_text()
    trace = (run / "examples" / args.example / "trace.txt").read_text()
    sp = spans_from_prompt(prompt)
    desc = {c: prompt[a:b] for c, (a, b) in sp["desc"].items()}
    codes = sorted(desc)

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

    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    base_off = text.index(prompt)
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    n_prompt = enc.input_ids.shape[1]
    tr = tok(trace, add_special_tokens=False, return_tensors="pt",
             return_offsets_mapping=True)
    tr_off = tr.pop("offset_mapping")[0].tolist()
    tstarts = [o[0] for o in tr_off]

    seen, mentions = set(), []
    for mt in CODE_RE.finditer(trace):
        c = mt.group(1)
        if c not in desc or c in seen:
            continue
        mentions.append((n_prompt + max(bisect.bisect_right(tstarts, mt.start()) - 1, 0), c))
        seen.add(c)
        if len(mentions) >= N_MENTIONS:
            break
    qpos, pos_code = [], {}
    for abs_p, c in mentions:
        for d_ in range(WIN):
            pp = abs_p - (WIN - 1 - d_)
            if pp > n_prompt:
                pos_code.setdefault(pp, c); qpos.append(pp)
    qpos = sorted(set(qpos))
    seq = torch.cat([enc.input_ids, tr.input_ids], dim=1)[:, : max(qpos) + 1]

    starts = [o[0] for o in offsets]
    blk = set()
    for c, (c0, c1) in sp["line"].items():
        a0, b0 = c0 + base_off, c1 + base_off
        i = max(bisect.bisect_right(starts, a0) - 1, 0)
        j = bisect.bisect_left(starts, b0)
        blk.update(x for x in range(i, min(j + 1, len(offsets)))
                   if offsets[x][1] > a0 and offsets[x][0] < b0)
    blk_idx = torch.tensor(sorted(blk), device=dev)

    g = torch.Generator().manual_seed(args.seed)
    # A: redrawn per position (what coarse_score.py does)
    draw_per_pos = {p: [codes[i] for i in
                        torch.randperm(len(codes), generator=g)[: N_MM + 1].tolist()
                        if codes[i] != pos_code[p]][:N_MM] for p in qpos}
    # B: one fixed set of 20 held across every position
    fixed = [codes[i] for i in torch.randperm(len(codes), generator=g)[: N_MM].tolist()]
    # D: MATCHED to the observation's structure -- the observation holds one anchor across
    # the 3 positions of a mention and changes it between mentions, so the null must too:
    # 8 wrong codes per slot, each used for that mention's 3 positions.
    n_ment = len(mentions)
    matched = [[codes[i] for i in
                torch.randperm(len(codes), generator=g)[: n_ment].tolist()]
               for _ in range(N_MM)]
    ment_of = {}
    for mi, (abs_p, _) in enumerate(mentions):
        for d_ in range(WIN):
            pp = abs_p - (WIN - 1 - d_)
            if pp in pos_code:
                ment_of.setdefault(pp, mi)

    cache = {}
    def E(c):
        if c not in cache:
            cache[c] = torch.nn.functional.normalize(emb_of(model, tok, desc[c], dev), dim=-1)
        return cache[c]

    layers = sorted({l for l, _ in heads})
    cap = AttentionCapture(model, layers=layers, query_positions=qpos, capture_v=True)
    with torch.no_grad(), cap.capturing():
        getattr(model, "model", model)(input_ids=seq.to(dev))

    print(f"{args.example}: {len(qpos)} positions, {N_MM} comparison codes, seed {args.seed}\n")
    for (L, H) in heads:
        q, k = cap.q[L], _repeat_kv(cap.k[L], cap.n_rep)
        v = _repeat_kv(cap.v[L], cap.n_rep)
        wo = cap._out_proj(L).detach().float()
        wor = wo.view(wo.shape[0], cap.n_heads, cap.head_dim)
        kappa, delta = [], []
        for p in qpos:
            qi = cap._qpos_index[p]
            A = torch.softmax((q[0, H, qi].float() @ k[0, H, : p + 1].float().T)
                              * cap.scaling, dim=-1)
            ab = A[blk_idx]; ab = ab / ab.sum().clamp_min(1e-12)
            d_ = ab - ab.mean()
            kappa.append(float(((d_ ** 4).mean() / (d_ ** 2).mean().clamp_min(1e-12) ** 2) - 3))
            z_ = A @ v[0, H, : p + 1].float()
            delta.append(torch.nn.functional.normalize((wor[:, H, :] @ z_).detach(), dim=-1))

        obs = sum(kappa[i] * float(delta[i] @ E(pos_code[p]))
                  for i, p in enumerate(qpos)) / len(qpos)
        # A: slot j sums a DIFFERENT code at each position, then average over positions
        slotA = [sum(kappa[i] * float(delta[i] @ E(draw_per_pos[p][j]))
                     for i, p in enumerate(qpos)) / len(qpos) for j in range(N_MM)]
        # B: slot j is ONE code held across all positions
        slotB = [sum(kappa[i] * float(delta[i] @ E(fixed[j]))
                     for i, p in enumerate(qpos)) / len(qpos) for j in range(N_MM)]
        # C: every (position, code) term treated as its own sample
        termsC = [kappa[i] * float(delta[i] @ E(draw_per_pos[p][j]))
                  for i, p in enumerate(qpos) for j in range(N_MM)]
        # D: one wrong code per mention, held across that mention's 3 positions
        slotD = [sum(kappa[i] * float(delta[i] @ E(matched[j][ment_of[p]]))
                     for i, p in enumerate(qpos)) / len(qpos) for j in range(N_MM)]

        def stat(v):
            m = sum(v) / len(v)
            sd = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
            return m, sd
        print(f"=== L{L}H{H} ===   observed self score {obs:8.2f}")
        for nm, v, note in (
                ("A  redrawn per position (current)", slotA, "20 slots, each a 24-position mean"),
                ("B  one code fixed per slot", slotB, "20 slots, each a 24-position mean"),
                ("C  every (pos, code) term", termsC, f"{len(termsC)} individual terms"),
                ("D  MATCHED: 1 wrong code per mention", slotD,
                 "20 slots; mirrors the observation's structure")):
            m, sd = stat(v)
            zz = (obs - m) / sd if sd else float("nan")
            print(f"  {nm:36} mean {m:8.2f}  sd {sd:8.2f}  z {zz:6.2f}   [{note}]")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
