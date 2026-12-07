"""Re-score a completed run's attention on the description channel, without regenerating.

DIAG-001 found that attention over the candidate block lands on descriptions (30.8% of
head mass) rather than code identifiers (2.9%), which is the sensible behaviour -- the
semantics are in "Congestive heart failure, unspecified", not in "I50.9". Every earlier
mechanism number was computed over the code channel only.

Fixing that costs no generation. Saved traces are re-tokenised and replayed, so this is
one forward pass per example -- ~20 s against the ~3 min it took to produce the trace.
TR-005a, TR-005b, and TR-005c can all be corrected in place.

Both channels are scored in the same pass so the contrast can be REPORTED rather than
silently chosen, and every lift is accompanied by a permutation null: random code sets
of the same size, so "chance" is measured per head rather than assumed to be
n_gold/n_candidates.
"""
import argparse, collections, json, sys, time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.attn_capture import AttentionCapture, _repeat_kv  # noqa: E402
from mistill.prompts import spans_from_prompt  # noqa: E402

PHASE_SPANS = {"early": (0.0, 0.25), "mid": (0.375, 0.625), "late": (0.75, 1.0)}
N_QPOS, N_PERM = 4, 100
CHANNELS = ("code", "desc")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def tok_spans(offsets, char_spans, base):
    import bisect
    starts = [o[0] for o in offsets]
    out = {}
    for key, (c0, c1) in char_spans.items():
        a, b = c0 + base, c1 + base
        i = max(bisect.bisect_right(starts, a) - 1, 0)
        j = bisect.bisect_left(starts, b)
        t = [x for x in range(i, min(j + 1, len(offsets)))
             if offsets[x][1] > a and offsets[x][0] < b]
        if t:
            out[key] = t
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data, run, out = Path(args.data), Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    have = {p.name for p in (run / "examples").iterdir()
            if (p / "trace.txt").exists()} if (run / "examples").exists() else set()
    todo = [m for m in manifest if m["example_id"] in have]
    done = {p.name for p in out.iterdir() if (p / "rescored.jsonl").exists()} \
        if out.exists() else set()
    todo = [m for m in todo if m["example_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"{len(have)} traces available, {len(done)} already re-scored, {len(todo)} to do")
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
    g = torch.Generator().manual_seed(0)

    for n, m in enumerate(todo, 1):
        ex = m["example_id"]
        t0 = time.time()
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        spans = spans_from_prompt(prompt)

        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        base_off = text.index(prompt)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        n_prompt = enc.input_ids.shape[1]
        tr_ids = tok(trace, return_tensors="pt", add_special_tokens=False).input_ids
        think_end = max(tr_ids.shape[1], 1)
        seq = torch.cat([enc.input_ids, tr_ids], dim=1)

        qpos, phase_of = [], {}
        for ph, (a, b) in PHASE_SPANS.items():
            lo = n_prompt + int(a * think_end)
            hi = n_prompt + max(int(b * think_end) - 1, int(a * think_end))
            for x in torch.linspace(lo, hi, N_QPOS):
                phase_of.setdefault(int(x), ph)
                qpos.append(int(x))
        qpos = sorted(set(qpos))

        gold = set(m["gold"])
        by_cat = collections.defaultdict(list)
        for c in spans["code"]:
            by_cat[c.split(".")[0]].append(c)
        near = {c for gc in gold for c in by_cat[gc.split(".")[0]] if c not in gold}

        ch = {}
        for name in CHANNELS:
            t = tok_spans(offsets, spans[name], base_off)
            allt = sorted({x for v in t.values() for x in v})
            gt = sorted({x for c in gold for x in t.get(c, [])})
            nt = sorted({x for c in near for x in t.get(c, [])})
            codes = sorted(t)
            perms = []
            for _ in range(N_PERM):
                sel = torch.randperm(len(codes), generator=g)[: len(gold)].tolist()
                perms.append(sorted({x for i in sel for x in t[codes[i]]}))
            ml = max(len(p) for p in perms)
            pi = torch.full((N_PERM, ml), allt[0], dtype=torch.long)
            pm = torch.zeros((N_PERM, ml))
            for i, p in enumerate(perms):
                pi[i, : len(p)] = torch.tensor(p)
                pm[i, : len(p)] = 1
            ch[name] = {"all": torch.tensor(allt, device=dev),
                        "gold": torch.tensor(gt, device=dev),
                        "near": torch.tensor(nt, device=dev) if nt else None,
                        "pi": pi.to(dev), "pm": pm.to(dev),
                        "chance": len(gt) / max(len(allt), 1),
                        "chance_near": len(nt) / max(len(allt), 1),
                        "n_all": len(allt), "n_gold": len(gt), "n_near": len(nt)}
        log(f"[{n}/{len(todo)}] {ex}: {seq.shape[1]:,} tokens | "
            + " ".join(f"{k}: {v['n_all']:,} tok ({v['n_gold']} gold)"
                       for k, v in ch.items()))

        cap = AttentionCapture(model, layers=layers, query_positions=qpos)
        with torch.no_grad(), cap.capturing():
            getattr(model, "model", model)(input_ids=seq.to(dev))

        rows = []
        for layer in layers:
            q, k = cap.q[layer], _repeat_kv(cap.k[layer], cap.n_rep)
            for p in qpos:
                qi = cap._qpos_index[p]
                A = torch.softmax(
                    torch.einsum("hd,hsd->hs", q[0, :, qi].float(),
                                 k[0, :, : p + 1].float()) * cap.scaling, dim=-1)
                mu = A.mean(-1, keepdim=True); dv = A - mu
                kurt = ((dv ** 4).mean(-1) / (dv ** 2).mean(-1).clamp_min(1e-12) ** 2) - 3
                rec = {"layer": layer, "head": None, "pos": p, "phase": phase_of[p]}
                per = {}
                for name, c in ch.items():
                    ma = A[:, c["all"]].sum(-1)
                    mg = A[:, c["gold"]].sum(-1)
                    mn = A[:, c["near"]].sum(-1) if c["near"] is not None \
                        else torch.zeros_like(mg)
                    den = ma.clamp_min(1e-9)
                    lift = (mg / den) / max(c["chance"], 1e-9)
                    nlift = ((mn / den) / c["chance_near"] if c["chance_near"] > 0
                             else torch.zeros_like(mg))
                    nullm = (A[:, c["pi"]] * c["pm"]).sum(-1) / den.unsqueeze(-1) \
                        / max(c["chance"], 1e-9)
                    per[name] = (ma, mg, mn, lift, nlift,
                                 (nullm < lift.unsqueeze(-1)).float().mean(-1),
                                 nullm.mean(-1))
                for h in range(A.shape[0]):
                    r = dict(rec, head=h, kurtosis=round(float(kurt[h]), 3))
                    for name, (ma, mg, mn, lift, nlift, pct, nmean) in per.items():
                        r[f"{name}_mass"] = round(float(ma[h]), 6)
                        r[f"{name}_gold_mass"] = round(float(mg[h]), 6)
                        r[f"{name}_gold_lift"] = round(float(lift[h]), 4)
                        r[f"{name}_contrast"] = round(
                            float(lift[h] / nlift[h].clamp_min(1e-6)), 4)
                        r[f"{name}_null_pctile"] = round(float(pct[h]), 4)
                        r[f"{name}_null_mean"] = round(float(nmean[h]), 4)
                    rows.append(r)
        cap.clear(); del cap; torch.cuda.empty_cache()

        d = out / ex
        d.mkdir(exist_ok=True)
        (d / "rescored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "meta.json").write_text(json.dumps(
            {**{k: m[k] for k in ("example_id", "arm", "gold", "n_gold") if k in m},
             "n_tokens": int(seq.shape[1]), "n_prompt": n_prompt,
             "think_end": int(think_end), "qpos": qpos,
             "channels": {k: {kk: v[kk] for kk in ("n_all", "n_gold", "n_near", "chance")}
                          for k, v in ch.items()},
             "seconds": round(time.time() - t0, 1)}, indent=2))
        log(f"    {len(rows):,} rows in {time.time()-t0:.0f}s")
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
