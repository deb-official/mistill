#!/usr/bin/env python3
"""DT-005 gate 3 (record §6.5): does a segmented run (S: --stop-after, then a fresh process resumes from checkpoint.pt) reproduce the
uninterrupted run (U) through the resume boundary? The device's own run-to-run floor is a second uninterrupted run (U2). Checks:
  (a) the stop landed mid-run, and the resume restored epoch / cursor / step exactly where segment 1 checkpointed (the trainer's log);
  (b) the learning rate of every optimizer step is identical in U, S and U2 (the scheduler state);
  (c) every logged step's loss terms differ between S and U by no more than twice the largest U2-vs-U difference (exactly equal when the
      device is deterministic) -- the data order, the RNG and the accumulated-gradient handling all enter the loss;
  (d) the final parameters: max |S - U| per tensor no larger than twice max |U2 - U| (or both zero).
PASS only if all four hold. Writes <out>.json and <out>.md.
  python scripts/dt005/resume_check.py --u <U run dir> --s <S run dir> --u2 <U2 run dir> --log <S's log> --out <prefix>
"""
import argparse, glob, json, re
from pathlib import Path


def steps(run):
    out = {}
    for l in (Path(run) / "metrics.jsonl").read_text().splitlines():
        if '"step"' in l and '"lr"' in l:
            j = json.loads(l); out[j["step"]] = j
    return out


def weights_maxdiff(a, b):
    import torch
    from safetensors import safe_open
    fa = sorted(glob.glob(str(Path(a) / "final" / "*.safetensors"))); fb = sorted(glob.glob(str(Path(b) / "final" / "*.safetensors")))
    if not fa or not fb:
        return None
    ib = {}
    for f in fb:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                ib[k] = f
    mx, n = 0.0, 0
    for f in fa:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                with safe_open(ib[k], "pt") as g:
                    d = (h.get_tensor(k).float() - g.get_tensor(k).float()).abs().max().item()
                mx = max(mx, d); n += 1
    return {"max_abs": mx, "tensors": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--u", required=True); ap.add_argument("--s", required=True); ap.add_argument("--u2", required=True)
    ap.add_argument("--log", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    U, S, U2 = steps(a.u), steps(a.s), steps(a.u2)
    log = Path(a.log).read_text()
    stopped = "wall budget spent; checkpointed" in log
    m = re.search(r"resumed at epoch (\d+) cursor (\d+) step (\d+)", log)
    res = {"stopped_mid_run": stopped, "resume": None, "checks": {}}
    seg1_last = None
    if m:
        e, c, s = map(int, m.groups()); res["resume"] = {"epoch": e, "cursor": c, "step": s}
        seg1_last = s
    n = max(U) if U else 0
    res["checks"]["a_resume_mid_run"] = bool(stopped and m and 0 < seg1_last < n and res["resume"]["cursor"] == seg1_last * 8)
    common = sorted(set(U) & set(S) & set(U2))
    res["steps_compared"] = len(common); res["steps_U"] = n
    res["checks"]["b_lr_identical"] = bool(common) and all(U[k]["lr"] == S[k]["lr"] == U2[k]["lr"] for k in common) and set(U) == set(S)
    terms = [t for t in ("loss", "ce", "kl", "P2") if t in U.get(common[0], {})] if common else []
    floor = {t: max(abs(U2[k][t] - U[k][t]) for k in common) for t in terms}
    diff = {t: max(abs(S[k][t] - U[k][t]) for k in common) for t in terms}
    res["loss_terms"] = {t: {"max_S_minus_U": diff[t], "max_U2_minus_U": floor[t]} for t in terms}
    res["checks"]["c_losses_within_floor"] = bool(terms) and all(diff[t] <= 2 * floor[t] + (0.0 if floor[t] > 0 else 1e-12) for t in terms)
    w_su, w_u2u = weights_maxdiff(a.s, a.u), weights_maxdiff(a.u2, a.u)
    res["weights"] = {"S_vs_U": w_su, "U2_vs_U": w_u2u}
    res["checks"]["d_weights_within_floor"] = bool(w_su and w_u2u) and w_su["max_abs"] <= 2 * w_u2u["max_abs"] + (0.0 if w_u2u["max_abs"] > 0 else 1e-12)
    res["deterministic_device"] = bool(w_u2u) and w_u2u["max_abs"] == 0.0 and all(v == 0 for v in floor.values())
    res["verdict"] = "PASS" if all(res["checks"].values()) else "FAIL"
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    md = [f"# Exact-resume check — {Path(a.u).name} / {Path(a.s).name} / {Path(a.u2).name}: **{res['verdict']}**", "",
          f"- (a) stop mid-run and exact restore: {res['checks']['a_resume_mid_run']} (resume {res['resume']}, {n} steps)",
          f"- (b) lr identical at every step: {res['checks']['b_lr_identical']} ({len(common)} steps compared)",
          f"- (c) loss terms S − U within 2 × the U2 − U floor: {res['checks']['c_losses_within_floor']} " + ", ".join(f"{t}: {diff[t]:.3g} vs {floor[t]:.3g}" for t in terms),
          f"- (d) final parameters: max |S − U| {w_su['max_abs'] if w_su else None} vs max |U2 − U| {w_u2u['max_abs'] if w_u2u else None}: {res['checks']['d_weights_within_floor']}",
          f"- deterministic device (U2 ≡ U): {res['deterministic_device']}"]
    Path(a.out + ".md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
