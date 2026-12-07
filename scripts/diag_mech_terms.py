"""Per-term diagnosis of the MISTILL objective on a checkpoint (DT-001).

The trainer logs the two phase totals, so when one phase stops moving -- as P2 did in the pilot,
4.853 -> 4.689 over ten steps while P1 went 4.505 -> 1.540 -- there is no way to see which of its
three terms is responsible, or whether the student's quantity is merely far from the teacher's or
is a different quantity altogether. This prints, per phase and per term, on a handful of notes:

  * the term's value, so attn / write / inter can be compared directly
  * for the write term, the paired distributions of c^S and c^T: medians, the spread of each, the
    correlation, and the regression slope. A student that is far away but tracking gives a high
    correlation and a slope below 1; a student computing something else gives no correlation at
    all, and that is a specification bug rather than a training one.
  * the same for the interaction term's m, which is bounded in [0, 1] and so cannot hide a
    scale problem

Read-only: no training, no writes to the run directory.

  python scripts/diag_mech_terms.py --student <ckpt-or-model> --mech-targets <dir> \\
      --student-head-sets <HD-S .../head_sets_contrast.json> --data <set> --traces <run> --limit 4
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.buckets import build_buckets, token_bucket  # noqa: E402
from train_student import MechArm, capture_student_mech, encode_sequence, load_corpus, log  # noqa: E402
from mistill.attn_capture import rows_from_qk  # noqa: E402


def stats(a, b):
    """Paired summary of a student quantity against its teacher target."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return "n<3"
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    slope = float(np.polyfit(b, a, 1)[0]) if b.std() > 0 else float("nan")
    return (f"n {a.size:4d}  student med {np.median(a):+.3f} [sd {a.std():.3f}]  "
            f"teacher med {np.median(b):+.3f} [sd {b.std():.3f}]  r {r:+.3f}  slope {slope:+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--mech-targets", required=True)
    ap.add_argument("--student-head-sets", required=True)
    ap.add_argument("--student-locus-sets", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--tau-scale", type=float, default=1.0)
    ap.add_argument("--window", type=int, default=-1)
    ap.add_argument("--row-chunk", type=int, default=64)
    ap.add_argument("--yarn-factor", type=float, default=2.0)
    ap.add_argument("--thinking", action="store_true", default=True)
    ap.add_argument("--event-mode", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-norm", choices=["none", "znote"], default="none")
    args = ap.parse_args()
    args.phases, args.heads, args.positions = "both", "hd", "events"
    args.terms, args.lambda_p1, args.lambda_p2 = "attn,write,inter", 1.0, 1.0
    args.mem_debug = False

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mistill.rope import yarn_config
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.bfloat16, device_map=dev,
                                                 attn_implementation="sdpa",
                                                 **yarn_config(args.student, args.yarn_factor)).eval()
    inner = getattr(model, "model", model)
    arm = MechArm(args.mech_targets, args.student_head_sets, args.student_locus_sets, model, args)
    items = load_corpus(args.data, args.traces, args.targets, args.split, args.limit,
                        mech_targets=args.mech_targets)
    log(f"{len(items)} notes")

    agg = {p: {"c_s": [], "c_t": [], "m_s": [], "m_t": [], "terms": []} for p in ("P1", "P2")}
    for it in items:
        ex = it["example_id"]
        prompt, trace = it["prompt"].read_text(), it["trace"].read_text()
        ids, n_prompt, off, text = encode_sequence(tok, prompt, trace, args.thinking)
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            outp = inner(x, output_hidden_states=True)
            feats = outp.last_hidden_state[0, n_prompt - 1:]
        rec = torch.load(Path(args.mech_targets) / f"{ex}.mech.pt", weights_only=False, map_location="cpu")
        arm.full, arm.prompt_len = prompt + trace, len(prompt)
        arm.buckets = build_buckets(prompt, trace)
        n_base = len(arm.buckets)
        coff = TG.canonical_offsets(off, n_prompt, text, prompt)
        base_tb = torch.tensor(token_bucket(coff, arm.buckets))
        events = arm.events_of(rec)
        plan = TG.build_plan(events, coff, text=arm.full, window=arm.window, lo=n_prompt)
        qkv, qidx, n_rep, scaling = capture_student_mech(model, inner, outp.hidden_states, arm.layers,
                                                        plan.all_positions(), x)

        def att_fn(layer, pos):
            q_, k_, _ = qkv[layer]
            return rows_from_qk(q_, k_, pos, n_rep, scaling, qidx or None)

        def z_fn(layer, pos):
            return TG.head_outputs(att_fn(layer, pos), qkv[layer][2], arm.n_heads)

        def logits_fn(pos):
            return model.lm_head(feats[[p - (n_prompt - 1) for p in pos]]).float()

        for phase in ("P1", "P2"):
            st = rec["phases"].get(phase)
            if st is None or not plan.rows.get(phase):
                continue
            with torch.no_grad():
                s_pt = TG.phase_targets(plan, phase, arm.pools, att_fn, base_tb, coff, n_base,
                                        z_fn=z_fn, W_by_layer=arm.W, U=model.lm_head.weight,
                                        logits_fn=logits_fn, n_heads=arm.n_heads, chunk=arm.row_chunk)
            keys_t, keys_s = [tuple(k) for k in st["keys"]], TG.row_keys(plan, phase)
            rows_t = [TG.Row(*r) for r in st["rows"]]
            it_, is_ = TG.align(keys_t, keys_s)
            et, es = TG.align(TG.event_keys(keys_t, rows_t), TG.event_keys(keys_s, plan.rows[phase]))
            t_pt = M.PhaseTargets(p=st["p"].float().to(s_pt.p.device), m=st["m"].to(s_pt.p.device),
                                  c=st["c"].to(s_pt.p.device))
            a, b = TG.restrict(t_pt, it_, et), TG.restrict(s_pt, is_, es)
            _, parts = M.phase_loss(a, b, write_norm=args.write_norm)
            agg[phase]["terms"].append({k: float(v) for k, v in parts.items()})
            agg[phase]["c_s"] += b.c.tolist(); agg[phase]["c_t"] += a.c.tolist()
            agg[phase]["m_s"] += b.m.tolist(); agg[phase]["m_t"] += a.m.tolist()
        del qkv, outp, feats

    print()
    for phase in ("P1", "P2"):
        d = agg[phase]
        if not d["terms"]:
            continue
        mean = {k: float(np.mean([t[k] for t in d["terms"]])) for k in d["terms"][0]}
        print(f"== {phase} ==  " + "  ".join(f"{k} {v:.4f}" for k, v in sorted(mean.items())))
        print(f"   write  c: {stats(d['c_s'], d['c_t'])}")
        print(f"   inter  m: {stats(d['m_s'], d['m_t'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
