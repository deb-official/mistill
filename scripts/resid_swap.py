#!/usr/bin/env python3
"""S2-B (rebuttal Stage 3/5): residual interchange at the locus vs at the code token -- does the emission set
TRANSPORT a chapter decided in the prose, or DECIDE it at the code?

For every chapter mention decided in the reasoning (HD-001 locus.jsonl, category "window"), a DONOR is the nearest
other window mention of the same note with a different chapter letter. From a clean natural forward over the donor's
window we capture the residual stream after each layer of a grid at the donor's locus tail (p*_d - 7 .. p*_d) and at
its code token. In the target mention's forwards we overwrite (ResidTap) the residual after layer l with the donor's:
  locus     the locus token p* only
  tail      the last 8 window positions, aligned by offset from the locus
  code      the code token q (natural read only)
and read the FORCED chapter margin at p* (suffix A, as the locus pass) and the NATURAL chapter margin at the code
(original continuation, teacher-forced), each for the target's letter (drop) and the donor's letter (rise).
Reading: a locus/tail swap that moves the natural decision toward the donor means the code reads the chapter from
the prose (the emission set transports it); a locus/tail swap that moves only the forced margin while the code-token
swap flips the decision only from the emission layers on means the chapter is (re)decided at the code.
Records: resid_swap.jsonl (+ .done) per note; resumable; --shard i/n.

  python scripts/resid_swap.py --model models/Qwen3-14B --data data/mimic4/tr006 --run-dir artifacts/TR-006 \
      --hd artifacts/HD-001 --out artifacts/REBUTTAL/S2-B/teacher --limit 2
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from attribute_heads import Scorer, atomic_write, build_sequence, load_model, log      # noqa: E402
from prose_locus import SUFFIXES, Cursor                                             # noqa: E402
from mistill.events import Inventory, extract_events                                 # noqa: E402
from mistill.resid import ResidTap                                                   # noqa: E402

TAIL = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--hd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="comma-separated layer grid (default: every 4th, plus the last)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    args = ap.parse_args()
    data, run, hd, out = Path(args.data), Path(args.run_dir), Path(args.hd), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    order = [m for m in manifest if (hd / m["example_id"] / "locus.done").exists()
             and (run / "examples" / m["example_id"] / "trace.txt").exists()]
    if args.limit:
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "resid_swap.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"residual swap: {len(order)} notes, {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    rt = ResidTap(model); rt.attach()
    NL = model.config.num_hidden_layers
    grid = [int(x) for x in args.layers.split(",")] if args.layers else sorted(set(list(range(0, NL, 4)) + [NL - 1]))
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode=args.event_mode)
    log(f"layer grid {grid}")
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes -- pausing; rerun to resume"); return 0
        ex = m["example_id"]; nd = out / ex; nd.mkdir(exist_ok=True)
        t0 = time.time()
        locs = [json.loads(l) for l in (hd / ex / "locus.jsonl").read_text().splitlines()]
        meta = json.loads((hd / ex / "locus_meta.json").read_text())
        win = [r for r in locs if r["kind"] == "P1" and r.get("category") == "window" and r.get("locus") is not None]
        if len(win) < 2 or len({r["code"][0] for r in win}) < 2:
            (nd / "resid_swap.jsonl").write_text(""); (nd / "resid_swap.done").write_text("no_donor"); continue
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        events, _ = extract_events(trace, tok, inv, m["gold"], seed=0)
        p1_at = {e.q: e for e in events if e.kind == "P1"}
        ids, n_prompt = build_sequence(tok, prompt, trace)
        ids = ids.to(model.device)
        suf = tok(SUFFIXES[meta["suffix"]], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cur = Cursor(model, cache, ids)
        log(f"{ex}: {ids.shape[1]:,} tokens; {len(win)} window mentions; prefill {time.time() - t0:.0f}s")

        def fwd(w0, x, readouts, spec=None):
            """One forward of x against the cache cropped to w0; returns [margin for (tgt, comps) in readouts]."""
            cur.set_len(w0)
            with torch.no_grad():
                if spec:
                    with rt.patching(spec):
                        lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
                else:
                    lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
            cur.mark(w0)
            return [float(Scorer.margin(lg, t, c)) for t, c in readouts]

        def capture(r):
            """Donor residuals after every grid layer at its locus tail and its code token (natural forward)."""
            w0, ps, qa = r["w0"], r["locus"], r["qa"]
            tail = [ps - k for k in range(TAIL - 1, -1, -1) if ps - k >= w0]
            pos = [p - w0 for p in tail] + [qa - w0]
            cur.set_len(w0)
            with torch.no_grad(), rt.capturing(grid, pos):
                model(input_ids=ids[:, w0:qa + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cur.mark(w0)
            return {l: v for l, v in rt.captured.items()}, len(tail)

        # donor residuals first (captures need clean forwards over the donors' windows; order by w0 descending)
        donors = {}
        for r in win:
            cands = [d for d in win if d["code"][0] != r["code"][0]]
            donors[r["q"]] = min(cands, key=lambda d: abs(d["q"] - r["q"]))
        need = {d["q"]: d for d in donors.values()}
        caps = {}
        for q_d in sorted(need, key=lambda q: -need[q]["w0"]):
            caps[q_d] = capture(need[q_d])
        recs = []
        for r in sorted(win, key=lambda r: -r["w0"]):
            e = p1_at.get(r["q"])
            if e is None or e.code != r["code"]:
                recs.append({"q": r["q"], "code": r["code"], "status": "event_mismatch"}); continue
            d = donors[r["q"]]; dv, nt_d = caps[d["q"]]
            w0, ps, qa = r["w0"], r["locus"], r["qa"]
            L_t, L_d = r["code"][0], d["code"][0]
            spaced = e.target_id == inv.letter_contrast(L_t, True)[0]
            f_t = inv.letter_contrast(L_t, True); f_d = inv.letter_contrast(L_d, True)
            n_t = (e.target_id, e.competitor_ids); n_d = inv.letter_contrast(L_d, spaced)
            xf = torch.cat([ids[:, w0:ps + 1], suf], 1)
            xn = ids[:, w0:qa + 1]
            tail_t = [ps - k for k in range(TAIL - 1, -1, -1) if ps - k >= w0]
            k_al = min(len(tail_t), nt_d)                         # aligned by offset from the locus
            pos_tail = [p - w0 for p in tail_t[-k_al:]]
            rec = {"code": r["code"], "q": r["q"], "qa": qa, "locus": ps, "d": qa - ps, "w0": w0, "donor_code": d["code"],
                   "donor_q": d["q"], "tail_n": k_al, "status": "ok", "grid": grid}
            rec["F0"] = fwd(w0, xf, [f_t, f_d]); rec["N0"] = fwd(w0, xn, [n_t, n_d])
            for l in grid:
                v = dv[l]                                            # (nt_d + 1, d): tail rows then the code row
                v_tail, v_locus, v_code = v[nt_d - k_al:nt_d], v[nt_d - 1:nt_d], v[nt_d:nt_d + 1]
                rec[f"F_locus_{l}"] = fwd(w0, xf, [f_t, f_d], {l: ([ps - w0], v_locus)})
                rec[f"N_locus_{l}"] = fwd(w0, xn, [n_t, n_d], {l: ([ps - w0], v_locus)})
                rec[f"F_tail_{l}"] = fwd(w0, xf, [f_t, f_d], {l: (pos_tail, v_tail)})
                rec[f"N_tail_{l}"] = fwd(w0, xn, [n_t, n_d], {l: (pos_tail, v_tail)})
                rec[f"N_code_{l}"] = fwd(w0, xn, [n_t, n_d], {l: ([qa - w0], v_code)})
            recs.append(rec)
        ok = [x for x in recs if x["status"] == "ok"]
        mid = grid[len(grid) // 2]
        dF = [x["F0"][0] - x[f"F_tail_{mid}"][0] for x in ok]; dN = [x["N0"][0] - x[f"N_tail_{mid}"][0] for x in ok]
        dC = [x["N0"][0] - x[f"N_code_{grid[-1]}"][0] for x in ok]
        log(f"    {len(ok)} mentions; tail swap at L{mid}: forced drop median {np.median(dF) if dF else float('nan'):+.2f}, "
            f"natural drop {np.median(dN) if dN else float('nan'):+.2f}; code swap at L{grid[-1]}: natural drop "
            f"{np.median(dC) if dC else float('nan'):+.2f}; {time.time() - t0:.0f}s")
        atomic_write(nd / "resid_swap.jsonl", "".join(json.dumps(x) + "\n" for x in recs).encode())
        (nd / "resid_swap.done").write_text("ok")
        del cache, cur
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
