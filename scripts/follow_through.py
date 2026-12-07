#!/usr/bin/env python3
"""W3.3 (rebuttal Stage 3/5): forcing-probe follow-through -- is the chapter elicited at the locus also USED at the code?

The prose-locus pass (prose_locus.py) found, for every chapter mention decided in the reasoning, the earliest
position p* from which a forcing suffix elicits the chapter (category "window"), and the locus-sets pass
(locus_sets.py) showed that mean-ablating the global prose-time head set over the window [w0, p*] lowers that FORCED
margin. Elicitable is not the same as decided: the original continuation might re-derive the chapter at the code.
This pass applies the same window ablation and then lets the ORIGINAL trace run on, teacher-forced, from p*+1 to the
code token, and reads the NATURAL chapter margin where the letter is actually emitted.

Per attributed mention (HD-001 locus.jsonl, category "window"), with the mean baselines of the clean prefill:
  F0 / N0              forced margin at p* (suffix A) / natural margin at the code, no intervention
  F_S, N_S_win         set S mean-ablated over the window positions [w0, p*] only: forced / natural
  N_S_all              set S ablated over every position from w0 to the code token (sustained)
  N_emis_q             the emission-time P1 set ablated at the code token only (the paper's write side; reference)
Sets S: prose_top8, prose_top16 (global prose-time ranking, head_sets_locus.json P1_locus), emission_top16
(head_sets_contrast.json P1), random16 and prose_bottom16 -- locus_sets.py's panel (same seed), so the sets match.
Natural-margin target and competitors are the event's own (as the knock-in pass); forced ones the spaced letter.
F0 is also compared with pass A's stored clean margin (drift check). Records: follow_through.jsonl (+ .done).

  python scripts/follow_through.py --model models/Qwen3-14B --data data/mimic4/tr006 --run-dir artifacts/TR-006 \
      --hd artifacts/HD-001 --out artifacts/REBUTTAL/W3.3/teacher --limit 2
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
from locus_sets import build_panel                                                   # noqa: E402
from prose_locus import SUFFIXES, Cursor                                             # noqa: E402
from mistill.events import Inventory, extract_events                                 # noqa: E402
from mistill.intervene import HeadTap                                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--hd", required=True, help="the HD-001 directory (locus.jsonl per note, head_sets_locus.json, head_sets_contrast.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", default="window")
    ap.add_argument("--panel-k", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--stop-after", type=float, default=0.0)
    ap.add_argument("--yarn-factor", type=float, default=4.0)
    ap.add_argument("--event-mode", choices=("char", "token"), default="char")
    args = ap.parse_args()
    data, run, hd, out = Path(args.data), Path(args.run_dir), Path(args.hd), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cats = set(args.categories.split(","))
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    order = [m for m in manifest if (hd / m["example_id"] / "locus.done").exists()
             and (run / "examples" / m["example_id"] / "trace.txt").exists()]
    if args.limit:
        order = order[: args.limit]
    todo = [(i, m) for i, m in enumerate(order) if not (out / m["example_id"] / "follow_through.done").exists()]
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        todo = [(j, m) for j, m in todo if j % k == i]
    log(f"follow-through: {len(order)} notes with a locus pass, {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return 0
    model, tok = load_model(args.model, args.yarn_factor)
    torch.set_grad_enabled(False)
    tap = HeadTap(model); tap.attach()
    H, L = tap.n_heads, len(tap.layers)
    _, groups, _, _ = build_panel(hd / "head_sets_locus.json", hd / "head_sets_contrast.json", H, L * H, args.panel_k, args.panel_k)
    sets = {"prose_top8": groups["prose_top"][:8], "prose_top16": groups["prose_top"], "emission_top16": groups["emission_top"],
            "random16": groups["random"], "prose_bottom16": groups["prose_bottom"]}
    sets = {k: [(int(j) // H, int(j) % H) for j in v] for k, v in sets.items()}
    log("sets: " + "; ".join(f"{k} {[f'L{l}H{h}' for l, h in v[:4]]}..." for k, v in sets.items()))
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok, mode=args.event_mode)
    t_run = time.time()
    for n, (_, m) in enumerate(todo, 1):
        if args.stop_after and time.time() - t_run > args.stop_after:
            log(f"wall budget spent after {n - 1} notes -- pausing; rerun to resume"); return 0
        ex = m["example_id"]; nd = out / ex; nd.mkdir(exist_ok=True)
        t0 = time.time()
        locs = [json.loads(l) for l in (hd / ex / "locus.jsonl").read_text().splitlines()]
        meta = json.loads((hd / ex / "locus_meta.json").read_text())
        recs_in = sorted([r for r in locs if r["kind"] == "P1" and r.get("category") in cats and r.get("locus") is not None],
                         key=lambda r: -r["w0"])                      # descending w0: the cursor only crops
        if not recs_in:
            (nd / "follow_through.jsonl").write_text(""); (nd / "follow_through.done").write_text("empty"); continue
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (run / "examples" / ex / "trace.txt").read_text()
        events, _ = extract_events(trace, tok, inv, m["gold"], seed=0)
        p1_at = {e.q: e for e in events if e.kind == "P1"}
        ids, n_prompt = build_sequence(tok, prompt, trace)
        ids = ids.to(model.device)
        suf = tok(SUFFIXES[meta["suffix"]], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        tap.mean_sum = {l: None for l in tap.layers}; tap.mean_n = 0
        cache = DynamicCache(config=model.config)
        with torch.no_grad(), tap.capturing_mean():
            model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cur = Cursor(model, cache, ids)
        log(f"{ex}: {ids.shape[1]:,} tokens; {len(recs_in)} mentions with a window locus; prefill {time.time() - t0:.0f}s")

        def fwd(w0, x, tgt, comps, spec=None):
            cur.set_len(w0)
            with torch.no_grad():
                if spec is not None:
                    with tap.patching(spec):
                        lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
                else:
                    lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
            cur.mark(w0)
            return float(Scorer.margin(lg, tgt, comps))

        recs = []
        for r in recs_in:
            e = p1_at.get(r["q"])
            if e is None or e.code != r["code"]:
                recs.append({"q": r["q"], "code": r["code"], "status": "event_mismatch"}); continue
            w0, ps, qa = r["w0"], r["locus"], r["qa"]
            nwin = ps - w0 + 1
            ftgt, fcomps = inv.letter_contrast(r["code"][0], True)
            ntgt, ncomps = e.target_id, e.competitor_ids
            xf = torch.cat([ids[:, w0:ps + 1], suf], 1)
            xn = ids[:, w0:qa + 1]
            win = list(range(nwin)); alln = list(range(xn.shape[1])); at_q = [xn.shape[1] - 1]
            rec = {"code": r["code"], "q": r["q"], "qa": qa, "locus": ps, "d": qa - ps, "w0": w0, "is_gold": r.get("is_gold"),
                   "F_passA": r.get("clean"), "status": "ok"}
            rec["F0"] = fwd(w0, xf, ftgt, fcomps)
            rec["N0"] = fwd(w0, xn, ntgt, ncomps)
            for name, hs in sets.items():
                rec[f"F_{name}"] = fwd(w0, xf, ftgt, fcomps, tap.spec_for(hs, win))
                rec[f"N_{name}_win"] = fwd(w0, xn, ntgt, ncomps, tap.spec_for(hs, win))
                rec[f"N_{name}_all"] = fwd(w0, xn, ntgt, ncomps, tap.spec_for(hs, alln))
            rec["N_emis_q"] = fwd(w0, xn, ntgt, ncomps, tap.spec_for(sets["emission_top16"], at_q))
            recs.append(rec)
        ok = [x for x in recs if x["status"] == "ok"]
        drift = [abs(x["F0"] - x["F_passA"]) for x in ok if x.get("F_passA") is not None]
        dF = [x["F0"] - x["F_prose_top16"] for x in ok]; dN = [x["N0"] - x["N_prose_top16_win"] for x in ok]
        dNr = [x["N0"] - x["N_random16_win"] for x in ok]
        log(f"    {len(ok)} mentions: |F0 - pass A| max {max(drift) if drift else float('nan'):.3f}; prose_top16 over the window: "
            f"forced drop median {np.median(dF) if dF else float('nan'):+.3f}, natural drop {np.median(dN) if dN else float('nan'):+.3f} "
            f"(random16 {np.median(dNr) if dNr else float('nan'):+.3f}); regrown {cur.regrown:,} tokens; {time.time() - t0:.0f}s")
        atomic_write(nd / "follow_through.jsonl", "".join(json.dumps(x) + "\n" for x in recs).encode())
        (nd / "follow_through.done").write_text("ok")
        del cache, cur
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
