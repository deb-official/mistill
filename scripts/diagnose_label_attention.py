"""Diagnose whether `gold_lift` is measuring filtering or a positional artifact.

Median gold_lift sits at 0.36-0.48 across every example and phase in TR-005b -- i.e.
the typical eligible head attends to gold BELOW its share of label tokens. With a
seed-shuffled inventory that should not happen, and it makes every criterion-2/3
conclusion suspect, TR-005a's included.

Hypothesis: attention sinks contaminate the denominator. Heads dump mass on the first
few sequence positions, the label block begins at character ~38, so its earliest codes
sit against the sink. That inflates `label_mass` without touching `gold_mass`.

Three things are measured here:

  1. REGION DECOMPOSITION -- where attention actually goes (sink / code tokens /
     description tokens / note / instruction). `label_mass` counts only code tokens,
     so if most of the block's mass lands on descriptions the ratio is already odd.

  2. POSITIONAL PROFILE -- attention over the label block in position bins. A flat
     profile means position is not confounding; a front-loaded one means it is.

  3. PERMUTATION NULL -- the fix. Instead of assuming the chance baseline is
     n_gold/n_label, draw many random code sets of the same size and compute lift for
     each. If the null centres on 1.0 the analytic baseline was right; if it centres
     on 0.4 then 0.4 IS chance here, and observed lift must be read against that.

No generation: the saved trace is re-tokenised and replayed, so this reproduces the
exact measurement the runner made, at one forward pass per example.
"""
import argparse, json, sys, time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture, _repeat_kv  # noqa: E402

PHASE_SPANS = {"early": (0.0, 0.25), "mid": (0.375, 0.625), "late": (0.75, 1.0)}
N_QPOS = 2
N_PERM = 200
N_BINS = 20


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def token_spans(offsets, char_spans, base_off):
    import bisect
    starts = [o[0] for o in offsets]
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True, help="run holding the saved traces")
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", default="", help="comma-separated ids; default first 3")
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    args = ap.parse_args()

    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    manifest = [m for m in manifest if m["arm"] == "nodx"]
    want = ([e for e in args.examples.split(",") if e] or
            [m["example_id"] for m in manifest[:3]])

    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoConfig.from_pretrained(args.model)
    theta = getattr(base, "rope_theta", None) or \
        (getattr(base, "rope_parameters", None) or {}).get("rope_theta")
    yarn = {"rope_type": "yarn", "factor": args.yarn_factor,
            "original_max_position_embeddings": base.max_position_embeddings,
            "rope_theta": theta}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
        rope_parameters=yarn,
        max_position_embeddings=int(base.max_position_embeddings * args.yarn_factor))
    model.eval()
    dev = model.device
    layers = list(range(0, model.config.num_hidden_layers, args.layer_stride))
    g = torch.Generator(device="cpu").manual_seed(0)

    results = []
    for ex_id in want:
        m = next(x for x in manifest if x["example_id"] == ex_id)
        prompt = (data / ex_id / "prompt.txt").read_text()
        spans = json.loads((data / ex_id / "spans.json").read_text())
        trace = (run / "examples" / ex_id / "trace.txt").read_text()

        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        base_off = text.index(prompt)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        n_prompt = enc.input_ids.shape[1]
        lab = token_spans(offsets, spans, base_off)

        tr_ids = tok(trace, return_tensors="pt", add_special_tokens=False).input_ids
        think_end = tr_ids.shape[1]
        seq = torch.cat([enc.input_ids, tr_ids], dim=1)[:, : n_prompt + think_end]
        log(f"{ex_id}: prompt {n_prompt:,} + trace {think_end:,} = {seq.shape[1]:,} tokens")

        qpos, phase_of = [], {}
        for ph, (a, b) in PHASE_SPANS.items():
            lo = n_prompt + int(a * think_end)
            hi = n_prompt + max(int(b * think_end) - 1, int(a * think_end))
            for x in torch.linspace(lo, hi, N_QPOS):
                phase_of.setdefault(int(x), ph)
                qpos.append(int(x))
        qpos = sorted(set(qpos))

        code_tok = sorted({t for v in lab.values() for t in v})
        gold = [c for c in m["gold"] if c in lab]
        gold_tok = sorted({t for c in gold for t in lab[c]})
        blk0, blk1 = min(code_tok), max(code_tok)
        codes_all = sorted(lab)
        idx_codes = torch.tensor(code_tok, device=dev)
        idx_gold = torch.tensor(gold_tok, device=dev)

        # permutation null: random code sets of the same size as gold
        perms = []
        for _ in range(N_PERM):
            sel = torch.randperm(len(codes_all), generator=g)[: len(gold)].tolist()
            pt = sorted({t for i in sel for t in lab[codes_all[i]]})
            perms.append(pt)
        maxlen = max(len(p) for p in perms)
        perm_idx = torch.full((N_PERM, maxlen), code_tok[0], dtype=torch.long)
        perm_mask = torch.zeros((N_PERM, maxlen))
        for i, p in enumerate(perms):
            perm_idx[i, : len(p)] = torch.tensor(p)
            perm_mask[i, : len(p)] = 1
        perm_idx, perm_mask = perm_idx.to(dev), perm_mask.to(dev)

        cap = AttentionCapture(model, layers=layers, query_positions=qpos)
        with torch.no_grad(), cap.capturing():
            getattr(model, "model", model)(input_ids=seq.to(dev))

        rows = []
        for layer in layers:
            q = cap.q[layer]
            k = _repeat_kv(cap.k[layer], cap.n_rep)
            for p in qpos:
                qi = cap._qpos_index[p]
                A = torch.softmax(
                    torch.einsum("hd,hsd->hs", q[0, :, qi].float(),
                                 k[0, :, : p + 1].float()) * cap.scaling, dim=-1)
                m_codes = A[:, idx_codes].sum(-1)
                m_gold = A[:, idx_gold].sum(-1)
                chance = len(gold_tok) / len(code_tok)
                lift = (m_gold / m_codes.clamp_min(1e-9)) / chance
                # null lift for the same head, over N_PERM random code sets
                pm = (A[:, perm_idx] * perm_mask).sum(-1)              # (H, N_PERM)
                nl = (pm / m_codes.clamp_min(1e-9).unsqueeze(-1)) / chance
                # region decomposition
                reg = {
                    "sink": A[:, :8].sum(-1),
                    "pre_block": A[:, 8:blk0].sum(-1),
                    "block_desc": A[:, blk0:blk1 + 1].sum(-1) - m_codes,
                    "codes": m_codes,
                    "post_block": A[:, blk1 + 1: n_prompt].sum(-1),
                    "trace": A[:, n_prompt:].sum(-1) if p >= n_prompt else torch.zeros_like(m_codes),
                }
                # positional profile across the label block
                edges = torch.linspace(blk0, blk1 + 1, N_BINS + 1).long().tolist()
                prof = [float(A[:, edges[i]:edges[i + 1]].sum(-1).mean())
                        for i in range(N_BINS)]
                for h in range(A.shape[0]):
                    rows.append({
                        "layer": layer, "head": h, "pos": p, "phase": phase_of[p],
                        "gold_lift": round(float(lift[h]), 4),
                        "null_lift_mean": round(float(nl[h].mean()), 4),
                        "null_lift_sd": round(float(nl[h].std()), 4),
                        "null_pctile": round(float((nl[h] < lift[h]).float().mean()), 4),
                        **{f"reg_{kk}": round(float(vv[h]), 6) for kk, vv in reg.items()},
                    })
                if layer == layers[len(layers) // 2] and p == qpos[0]:
                    results.append({"example_id": ex_id, "profile_bins": prof,
                                    "block": [blk0, blk1], "n_prompt": n_prompt})
        cap.clear(); del cap; torch.cuda.empty_cache()

        d = out / ex_id
        d.mkdir(exist_ok=True)
        (d / "diag.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        log(f"  wrote {len(rows):,} rows")

    (out / "profiles.json").write_text(json.dumps(results, indent=2))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
