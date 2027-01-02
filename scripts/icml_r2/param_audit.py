#!/usr/bin/env python3
"""ICML round 2, track P0-REC, PLAN/ICML-R2-ZERO-GPU-READS.md section 5: parameter-update audit, bf16 vs fp32 (CPU).

For each listed final checkpoint against the untrained model (both read as bf16 tensors from safetensors): per module
group, the fraction of elements whose bf16 value changed and the relative Frobenius norm of the update. The fp32 runs
are saved in bf16 (train_student.py casts before saving), so their numbers are the bf16-rounded result of fp32 training.
Weights only; no data. Writes <out>/PARAM_AUDIT.json (+ PARAM_AUDIT_LOCK.json first).
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, subprocess
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
W = os.environ.get("MISTILL_DURABLE", ".")
SCR = f"/scratch/{os.environ['USER']}/dt012_pull/boxA/tree/artifacts"
RUNS = {
    "SmolLM3-3B": dict(base=f"{W}/models/SmolLM3-3B",
                       cot_bf16=f"{W}/artifacts/DT-001/runs/SmolLM3-3B__vanilla_bf16__s0/final",
                       mistill_bf16=f"{W}/artifacts/DT-001/runs/SmolLM3-3B__mech__s0/final",
                       cot_fp32=f"{W}/artifacts/DT-000/runs/SmolLM3-3B__vanilla__s0/final",
                       mistill_fp32=f"{SCR}/DT-001/runs/SmolLM3-3B__mech_fp32_l0.001__s0/final"),
    "Qwen3-4B": dict(base=f"{W}/models/Qwen3-4B",
                     cot_bf16=f"{W}/artifacts/DT-001/runs/Qwen3-4B__vanilla_bf16__s0/final",
                     mistill_bf16=f"{W}/artifacts/DT-001/runs/Qwen3-4B__mech__s0/final",
                     cot_fp32=f"{W}/artifacts/DT-000/runs/Qwen3-4B__vanilla__s0/final",
                     mistill_fp32=f"{W}/artifacts/DT-001/runs/Qwen3-4B__mech_fp32_l0.01__s0/final"),
}
EXPECT = {"cot_bf16": (True, None), "mistill_bf16": (True, 0.1), "cot_fp32": (False, None)}
EXPECT_FP = {"SmolLM3-3B": 0.001, "Qwen3-4B": 0.01}


def staged_commit():
    """(dirty listing, commit): a git checkout reports its status; a `git archive` staging copy (AICR) carries the
    commit it was archived from in COMMIT and cannot be dirty by construction."""
    if (ROOT / ".git").exists():
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/icml_r2", "PLAN/ICML-R2-ZERO-GPU-READS.md"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return dirty, head
    c = ROOT / "COMMIT"
    if not c.is_file():
        raise SystemExit("neither a git checkout nor a staged archive with COMMIT")
    return "", c.read_text().strip()


def group(name):
    if "embed_tokens" in name or "lm_head" in name:
        return "embed"
    if "norm" in name:
        return "norm"
    m = re.search(r"\.(q_proj|k_proj|v_proj|o_proj)\.", name)
    if m:
        return "attn_" + m.group(1)[0]
    if "mlp" in name:
        return "mlp"
    return "other"


def tensors(d):
    d = Path(d)
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no safetensors in {d}")
    out = {}
    for f in files:
        with safe_open(str(f), framework="pt") as h:
            for k in h.keys():
                out[k] = (f, k)
    return out


def load(ref):
    f, k = ref
    with safe_open(str(f), framework="pt") as h:
        return h.get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirty, head = staged_commit()
    if dirty:
        raise SystemExit("dirty tree")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "PARAM_AUDIT_LOCK.json").write_text(json.dumps({"commit": head, "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
    res = {}
    for S, runs in RUNS.items():
        base = tensors(runs["base"])
        res[S] = {}
        for arm, d in runs.items():
            if arm == "base":
                continue
            cfg = json.loads((Path(d).parent / "config.json").read_text())
            bp, lam = cfg.get("bf16_params"), cfg.get("lambda_p1")
            exp_bp, exp_l = EXPECT.get(arm, (False, EXPECT_FP[S]))
            if bool(bp) != exp_bp or (exp_l is not None and abs(lam - exp_l) > 1e-12):
                raise SystemExit(f"{S} {arm}: config bf16_params {bp} lambda {lam}, expected {exp_bp} {exp_l}")
            fin = tensors(d)
            acc = defaultdict(lambda: [0, 0, 0.0, 0.0])        # changed, total, |dW|^2, |W0|^2
            saved_dtypes = set()
            for k, ref in fin.items():
                if k not in base:
                    continue
                w1 = load(ref); saved_dtypes.add(str(w1.dtype))
                w0 = load(base[k]).to(torch.bfloat16)
                w1b = w1.to(torch.bfloat16)
                g = acc[group(k)]
                g[0] += int((w1b != w0).sum()); g[1] += w0.numel()
                g[2] += float(((w1.float() - w0.float()) ** 2).sum()); g[3] += float((w0.float() ** 2).sum())
            res[S][arm] = dict(run=d, bf16_params=bp, lambda_p1=lam, saved_dtypes=sorted(saved_dtypes),
                               groups={g: dict(changed_frac=v[0] / v[1], rel_update=(v[2] ** 0.5) / (v[3] ** 0.5), n=v[1])
                                       for g, v in sorted(acc.items())})
        # reading (plan section 5): bf16 changed fraction of attention + MLP < half of fp32's, per arm
        def frac(arm):
            gs = res[S][arm]["groups"]
            ch = sum(gs[g]["changed_frac"] * gs[g]["n"] for g in gs if g.startswith("attn_") or g == "mlp")
            n = sum(gs[g]["n"] for g in gs if g.startswith("attn_") or g == "mlp")
            return ch / n
        res[S]["attn_mlp_changed"] = {arm: frac(arm) for arm in runs if arm != "base"}
    per = []
    for S in RUNS:
        f = res[S]["attn_mlp_changed"]
        for a_, b_ in (("cot_bf16", "cot_fp32"), ("mistill_bf16", "mistill_fp32")):
            per.append("lt_half" if f[a_] < 0.5 * f[b_] else ("ge" if f[a_] >= f[b_] else "between"))
    res["reading"] = "supported" if all(x == "lt_half" for x in per) else ("contradicted" if all(x == "ge" for x in per) else "mixed")
    res["per_comparison"] = per
    (out / "PARAM_AUDIT.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "PARAM_AUDIT.json")


if __name__ == "__main__":
    main()
