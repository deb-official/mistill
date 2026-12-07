#!/usr/bin/env python3
"""Self-check of a mech-target set (PLAN/DT-002-QWQ.md §6.1 item 4 and the Stage 1c exit): for every *.mech.pt the
MISTILL phase loss computed with the stored teacher targets on BOTH sides (student = teacher) must be < tol -- the
identity tests/test_mech.py states, re-asserted on the real tensors (attn + inter terms, znote write norm, i.e. the
tier-1 objective; the full three-term loss is checked too). Also asserts mech_config.json describes the intended
teacher (n_layers x n_heads, pool layers inside --layer-range, head-set path, model path, tokenizer fingerprint
present), and, with --logit-targets, that every logit target's top ids are below --vocab (D7: the student's 151,669
ids) with finite log-probs. Writes SELFCHECK.json next to the targets; exit 1 on any failure.

  python scripts/dt002/check_targets_self.py --targets $D/artifacts/DT-002/smoke/targets_mech_dtk --n-layers 64 --n-heads 40 \\
      --layer-range 32-63 --expect-model QwQ-32B-dt002 --expect-heads HD-QWQ --logit-targets $D/artifacts/DT-002/smoke/targets_dtk
"""
import argparse, json, sys, time
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mistill import mech as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True); ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--n-layers", type=int, default=64); ap.add_argument("--n-heads", type=int, default=40)
    ap.add_argument("--layer-range", default="32-63"); ap.add_argument("--expect-model", default="QwQ-32B-dt002"); ap.add_argument("--expect-heads", default="HD-QWQ")
    ap.add_argument("--logit-targets", default=""); ap.add_argument("--vocab", type=int, default=151669)
    args = ap.parse_args()
    T = Path(args.targets); fails = []
    cfg = json.loads((T / "mech_config.json").read_text())
    lo, hi = (int(x) for x in args.layer_range.split("-"))
    pool_layers = sorted({M.parse_head(h)[0] for w in cfg["pools"].values() for h in w})
    checks = {"n_layers": cfg.get("n_layers") == args.n_layers, "n_heads": cfg.get("n_heads") == args.n_heads,
              "pool_layers_in_range": bool(pool_layers) and min(pool_layers) >= lo and max(pool_layers) <= hi,
              "model": args.expect_model in str(cfg.get("model", "")), "head_sets": args.expect_heads in str(cfg.get("head_sets", "")),
              "tok_fingerprint": bool(cfg.get("tok_fingerprint")), "event_mode_char": cfg.get("event_mode") == "char"}
    fails += [f"config:{k}" for k, ok in checks.items() if not ok]
    files = sorted(T.glob("*.mech.pt")); per = []; worst = 0.0
    for f in files:
        rec = torch.load(f, weights_only=False, map_location="cpu"); row = {"example_id": rec.get("example_id", f.stem), "n_events": len(rec["events"]), "phases": {}}
        for ph, st in rec["phases"].items():
            t = M.PhaseTargets(p=st["p"].float(), m=st["m"].float(), c=st["c"].float())
            l_tier1, _ = M.phase_loss(t, t, terms=("attn", "inter"), write_norm="znote")
            l_full, _ = M.phase_loss(t, t, terms=("attn", "write", "inter"), write_norm="znote")
            fin = bool(torch.isfinite(t.p).all() and torch.isfinite(t.m).all() and torch.isfinite(t.c).all())
            psum = float((t.p.sum(-1) - 1).abs().max()) if t.p.numel() else 0.0
            row["phases"][ph] = {"rows": int(t.p.shape[0]), "events": int(t.m.numel()), "buckets": int(t.p.shape[1]), "self_loss_tier1": float(l_tier1), "self_loss_full": float(l_full), "finite": fin, "max_abs_p_sum_minus_1": psum}
            worst = max(worst, float(l_tier1), float(l_full))
            if not fin or float(l_tier1) >= args.tol or float(l_full) >= args.tol:
                fails.append(f"{row['example_id']}:{ph}")
        per.append(row)
    logit = None
    if args.logit_targets:
        L = Path(args.logit_targets); lf = sorted(L.glob("*.pt")); mx = -1; bad = []
        for f in lf:
            r = torch.load(f, weights_only=False, map_location="cpu")
            m = int(r["top_ids"].max()); mx = max(mx, m)
            ok = m < args.vocab and bool(torch.isfinite(r["top_lp"].float()).all()) and int(r["n_trace"]) == int(r["trace_ids"].numel()) and r["top_ids"].shape[0] == int(r["n_trace"])
            if not ok:
                bad.append(f.stem)
        logit = {"n_files": len(lf), "top_ids_max": mx, "vocab": args.vocab, "bad": bad}
        fails += [f"logit:{b}" for b in bad]
        if not lf:
            fails.append("logit:no files")
    if not files:
        fails.append("mech:no files")
    out = {"targets": str(T), "config_checks": checks, "pool_layers": pool_layers, "n_mech_files": len(files), "worst_self_loss": worst, "tol": args.tol,
           "per_example": per, "logit": logit, "fails": fails, "verdict": "PASS" if not fails else "FAIL", "written_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (T / "SELFCHECK.json").write_text(json.dumps(out, indent=1))
    print(f"selfcheck {T.name}: {len(files)} mech files, worst self-loss {worst:.2e} (tol {args.tol}), config {checks}, pool layers {pool_layers[:1]}..{pool_layers[-1:]}"
          + (f"; logit {logit['n_files']} files top_ids.max {logit['top_ids_max']} < {logit['vocab']}: {not logit['bad']}" if logit else "") + f" -> {out['verdict']}"
          + (f" {fails[:8]}" if fails else ""), flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
