"""Dump one head's attention row at one query position, annotated by what each key is.

Documentation aid, not a measurement: it exists so the walkthrough can show what the
vector CoarseScore consumes actually looks like -- which positions carry the mass, and
which label each of those positions belongs to -- instead of describing it abstractly.
"""
import argparse, bisect, json, sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture  # noqa: E402
from mistill.prompts import spans_from_prompt      # noqa: E402

N_SINK = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--example", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--head", type=int, required=True)
    ap.add_argument("--qpos", type=int, required=True, help="absolute query position")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    args = ap.parse_args()

    data, run = Path(args.data), Path(args.run_dir)
    prompt = (data / args.example / "prompt.txt").read_text()
    trace = (run / "examples" / args.example / "trace.txt").read_text()
    sp = spans_from_prompt(prompt)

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
    tr = tok(trace, add_special_tokens=False, return_tensors="pt")
    seq = torch.cat([enc.input_ids, tr.input_ids], dim=1)[:, : args.qpos + 1]
    print(f"sequence {seq.shape[1]:,} tokens (prompt {n_prompt:,} + trace "
          f"{seq.shape[1] - n_prompt:,}); query position {args.qpos:,}")

    # position -> (code, channel) for every candidate-block token
    starts = [o[0] for o in offsets]
    owner = {}
    for chan in ("code", "desc"):
        for c, (c0, c1) in sp[chan].items():
            a0, b0 = c0 + base_off, c1 + base_off
            i = max(bisect.bisect_right(starts, a0) - 1, 0)
            j = bisect.bisect_left(starts, b0)
            for x in range(i, min(j + 1, len(offsets))):
                if offsets[x][1] > a0 and offsets[x][0] < b0:
                    owner.setdefault(x, (c, chan))
    blk = sorted(owner)
    blk_lo, blk_hi = blk[0], blk[-1]

    cap = AttentionCapture(model, layers=[args.layer], query_positions=[args.qpos],
                           capture_v=True)
    with torch.no_grad(), cap.capturing():
        getattr(model, "model", model)(input_ids=seq.to(dev))
    a = cap.attention_row(args.layer, args.head, args.qpos, device=dev).float()

    def region(i):
        if i < N_SINK:
            return "sink"
        if blk_lo <= i <= blk_hi and i in owner:
            return "block"
        if i < n_prompt:
            return "note/instr"
        return "trace"

    ids = seq[0].tolist()
    tot = {}
    for i in range(a.numel()):
        tot[region(i)] = tot.get(region(i), 0.0) + float(a[i])
    print("\nmass by region:")
    for k in ("sink", "block", "note/instr", "trace"):
        print(f"  {k:11s} {tot.get(k, 0.0):.4f}")

    blk_idx = torch.tensor([i for i in blk if i <= args.qpos], device=a.device)
    ab = a[blk_idx]
    abn = ab / ab.sum()
    n_eff = float(1.0 / (abn ** 2).sum())
    print(f"\nblock_mass {float(ab.sum()):.4f}   n_eff_block {n_eff:.2f} "
          f"of {blk_idx.numel():,} block tokens")

    print(f"\ntop {args.topk} key positions by attention weight:")
    print(f"  {'pos':>8} {'weight':>8}  {'region':11} {'label':10} {'chan':4} token")
    top = torch.topk(a, args.topk)
    for w, i in zip(top.values.tolist(), top.indices.tolist()):
        c, ch = owner.get(i, ("", ""))
        print(f"  {i:8,} {w:8.4f}  {region(i):11} {c:10} {ch:4} "
              f"{tok.decode([ids[i]])!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
