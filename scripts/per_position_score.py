"""Break a head's CoarseScore back down into its per-query-position terms.

The scores in coarse.jsonl are means over all 24 query positions, so a z says nothing
about whether a head aligns consistently or is carried by one position. This reports the
terms before the averaging, for named heads on one example.
"""
import argparse, bisect, json, re, sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture, _repeat_kv  # noqa: E402
from mistill.prompts import spans_from_prompt                  # noqa: E402

N_SINK, N_MENTIONS, WIN = 8, 8, 3
CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?)\b")


def anchor_centroid(model, tok, phrases, device):
    emb = model.get_input_embeddings().weight
    vecs = []
    for p in phrases:
        ids = tok(p, add_special_tokens=False).input_ids
        if ids:
            vecs.append(emb[torch.tensor(ids, device=emb.device)].float().mean(0))
    return torch.stack(vecs).mean(0).to(device) if vecs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--example", default="mimic_007_nodx")
    ap.add_argument("--heads", default="22:36,33:32,27:17")
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    args = ap.parse_args()

    heads = [tuple(int(x) for x in h.split(":")) for h in args.heads.split(",")]
    data, run = Path(args.data), Path(args.run_dir)
    prompt = (data / args.example / "prompt.txt").read_text()
    trace = (run / "examples" / args.example / "trace.txt").read_text()
    gold = next(json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()
                if json.loads(l)["example_id"] == args.example)["gold"]
    sp = spans_from_prompt(prompt)
    desc = {c: prompt[a:b] for c, (a, b) in sp["desc"].items()}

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

    case_anchor = torch.nn.functional.normalize(
        anchor_centroid(model, tok, [desc[c] for c in gold if c in desc], dev), dim=-1)
    self_vec = {p: torch.nn.functional.normalize(
        anchor_centroid(model, tok, [desc[pos_code[p]]], dev), dim=-1) for p in qpos}

    layers = sorted({l for l, _ in heads})
    cap = AttentionCapture(model, layers=layers, query_positions=qpos, capture_v=True)
    with torch.no_grad(), cap.capturing():
        getattr(model, "model", model)(input_ids=seq.to(dev))

    print(f"{args.example}: {len(qpos)} query positions, {len(gold)} gold codes\n")
    for (L, H) in heads:
        q, k = cap.q[L], _repeat_kv(cap.k[L], cap.n_rep)
        v = _repeat_kv(cap.v[L], cap.n_rep)
        wo = cap._out_proj(L).detach().float()
        wor = wo.view(wo.shape[0], cap.n_heads, cap.head_dim)
        print(f"=== L{L}H{H} ===")
        print(f"  {'pos':>8} {'code':9} {'kurt_blk':>10} {'cos_self':>9} "
              f"{'k*cos_self':>11} {'cos_case':>9} {'k*cos_case':>11}")
        rows = []
        for p in qpos:
            qi = cap._qpos_index[p]
            A = torch.softmax((q[0, H, qi].float() @ k[0, H, : p + 1].float().T)
                              * cap.scaling, dim=-1)
            ab = A[blk_idx]; ab = ab / ab.sum().clamp_min(1e-12)
            d_ = ab - ab.mean()
            kb = float(((d_ ** 4).mean() / (d_ ** 2).mean().clamp_min(1e-12) ** 2) - 3)
            z = A @ v[0, H, : p + 1].float()
            delta = torch.nn.functional.normalize((wor[:, H, :] @ z).detach(), dim=-1)
            cs = float(delta @ self_vec[p]); cc = float(delta @ case_anchor)
            rows.append((kb, cs, cc))
            print(f"  {p:8,} {pos_code[p]:9} {kb:10.0f} {cs:9.4f} {kb*cs:11.2f} "
                  f"{cc:9.4f} {kb*cc:11.2f}")
        ks = [r[0] * r[1] for r in rows]; kc = [r[0] * r[2] for r in rows]
        mean = sum(ks) / len(ks)
        top = sorted(ks, reverse=True)
        print(f"  mean k*cos_self {mean:.2f}  (coarse.jsonl self_block)")
        print(f"  top position contributes {top[0]/sum(ks)*100:.1f}% of the total; "
              f"top 3 contribute {sum(top[:3])/sum(ks)*100:.1f}%")
        print(f"  positive at {sum(1 for x in ks if x > 0)}/{len(ks)} positions; "
              f"mean k*cos_case {sum(kc)/len(kc):.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
