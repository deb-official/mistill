#!/usr/bin/env python3
"""ICML round 2, track P0-REC: the zero-GPU reads pre-registered in PLAN/ICML-R2-ZERO-GPU-READS.md (sections 1-4, 6-8, F).

Reads stored artifacts only (attr.npz, patch2.jsonl, events.jsonl, predictions.jsonl, spans.json code keys, metrics.json,
config.json, stored target keys) and writes AGGREGATES to <out>/R2_RESULT.json. Nothing here prints or stores note text,
trace text or generations. Run on AICR inside `srun -p cpu` / an sbatch on the cpu partition:

  PYTHONPATH=src python scripts/icml_r2/read_r2.py --artifacts $A --data $DATA/mimic4/dtk --out $A/ICML-R2

The lock (<out>/R2_LOCK.json: commit, sha256 of this file, the plan) is written before anything is computed; the run refuses
a dirty tree.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, subprocess, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import read_attribution as RA  # noqa: E402
import read_mech  # noqa: E402
import m4_paired  # noqa: E402
from boot_corpus_f1 import load_evals  # noqa: E402

PLAN = ROOT / "PLAN" / "ICML-R2-ZERO-GPU-READS.md"
B = 10_000
MARGIN = -0.02
FLOOR = 1.0              # mech.MARGIN_FLOOR
MIN_RANGE = 1.0          # the knock-in range gate (read_knockin / m4_paired default)
BINS = (3, 8, 16, 40, 100)
KINDS = ("P1", "P2", "P2C")
SCRATCH = f"/scratch/{os.environ['USER']}/dt012_pull"
CONFIG_ROOTS = [f"{SCRATCH}/boxA/tree/artifacts", f"{SCRATCH}/boxB/tree/artifacts",
                os.path.join(os.environ.get("MISTILL_DURABLE", "."), "artifacts/ICML-R2/configs_explorer")]  # Amendment 1 (Qwen3-8B, Explorer copies)
# Amendment 1: the 7-8B cells whose config.json the AICR scratch purge removed and no cluster keeps (Llama, DeepSeek)
NAME_ONLY = {"Llama-3.1-8B-Instruct", "DeepSeek-R1-Distill-Llama-8B"}

# (student, arm, ref, seeds, expected (precision, lambda) of arm / ref)
H = [("SmolLM3-3B", "mech", "vanilla_bf16", (0, 1, 2), ("bf16", 0.1), ("bf16", None)),
     ("SmolLM3-3B", "mech_fp32_l0.001", "vanilla", (0, 1, 2), ("fp32", 0.001), ("fp32", None)),
     ("Qwen3-4B", "mech", "vanilla_bf16", (0, 1, 2), ("bf16", 0.1), ("bf16", None)),
     ("Qwen3-4B", "mech_fp32_l0.01", "vanilla", (0, 1, 2), ("fp32", 0.01), ("fp32", None))]
EIGHT = [("Qwen3-8B", "mech_l0.1", "vanilla_bf16", (0, 1), ("bf16", 0.1), ("bf16", None)),
         ("Llama-3.1-8B-Instruct", "mech_l0.03", "vanilla_bf16", (0, 1), ("bf16", 0.03), ("bf16", None)),
         ("DeepSeek-R1-Distill-Llama-8B", "mech_l0.01", "vanilla_bf16", (0, 1), ("bf16", 0.01), ("bf16", None))]
PARTT = ("tteven", "ttconst", "ttshuf", "ttattn", "ttequal", "randl_lm0")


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


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(out: Path):
    dirty, head = staged_commit()
    if dirty:
        raise SystemExit(f"dirty tree, refusing to read:\n{dirty}")
    out.mkdir(parents=True, exist_ok=True)
    lk = {"commit": head, "reader_sha256": sha(Path(__file__)), "plan_sha256": sha(PLAN)}
    (out / "R2_LOCK.json").write_text(json.dumps(lk, indent=1))
    return lk


def tci(x):
    """t interval of the mean over seed pairs (df = n - 1); None below two pairs."""
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return None
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))
    q = float(stats.t.ppf(0.975, len(x) - 1))
    return dict(mean=m, lo=m - q * se, hi=m + q * se, n=len(x), per_pair=[float(v) for v in x])


def boot1(v, rng):
    v = np.asarray(v, float)
    if len(v) == 0:                       # recorded, not silent: the caller's stack goes to the log
        import traceback
        print("boot1: empty input at\n" + "".join(traceback.format_stack(limit=4)), file=sys.stderr)
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(v), (B, len(v)))
    bs = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def two_level(per_pair, rng, stat=None):
    """Seed x note bootstrap. Each replicate draws seed pairs with replacement and ONE note index set, shared by every
    drawn pair (amendment 6: all pairs are read on the same notes, so drawing notes independently per pair understated
    the note variance). Statistic = mean over the drawn pairs.

    per_pair: list of {note_id: per-note difference} dicts (one per seed pair; aligned here by note id over the union,
    a pair missing a drawn note averages over the drawn notes it has), or, with `stat`, payloads that share the same
    note order and carry "n" (the caller checks the alignment); stat(payload, idx) -> float."""
    P = len(per_pair)
    out = np.empty(B)
    if stat is None:
        ids = sorted(set().union(*per_pair))
        M = np.full((P, len(ids)), np.nan)
        for j, d in enumerate(per_pair):
            for i, n in enumerate(ids):
                if n in d:
                    M[j, i] = d[n]
        U = len(ids)
        for b in range(B):
            js = rng.integers(0, P, P)
            idx = rng.integers(0, U, U)
            acc = 0.0
            for j in js:
                acc += float(np.nanmean(M[j, idx]))
            out[b] = acc / P
    else:
        ns = {x["n"] for x in per_pair}
        if len(ns) != 1:
            raise SystemExit(f"two_level: payloads on different note counts {sorted(ns)}")
        n = ns.pop()
        for b in range(B):
            js = rng.integers(0, P, P)
            idx = rng.integers(0, n, n)
            out[b] = sum(stat(per_pair[j], idx) for j in js) / P
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ---------------------------------------------------------------------------------------------- per-event knock-in records
def note_events(nd: Path):
    """event -> dict(kind, clean, corr, all, donor_kind, ki{(k,cfg)}, nec{(k,cfg)})"""
    ev = defaultdict(lambda: {"ki": {}, "nec": {}})
    for line in (nd / "patch2.jsonl").read_text().splitlines():
        r = json.loads(line)
        e = ev[r["event"]]
        e["kind"] = r["kind"]
        if "k" in r:
            cfg = r["config"]
            if cfg.startswith("ki_"):
                e["ki"][(r["k"], cfg[3:])] = r["margin"]
            elif cfg.startswith("nec_"):
                e["nec"][(r["k"], cfg[4:])] = r["margin"]
        else:
            if r["config"] == "clean":
                e["clean"] = r["margin"]
            elif r["config"] == "corr":
                e["corr"] = r["margin"]; e["donor_kind"] = r.get("donor_kind")
            elif r["config"] == "all":
                e["all"] = r["margin"]
    return ev


def cell_events(d: Path):
    return {nd.name: note_events(nd) for nd in sorted(d.iterdir()) if (nd / "pass2.done").exists()}


def usable(e):
    return "corr" in e and "all" in e and (e["all"] - e["corr"]) > MIN_RANGE


def rec(e, k, cfg="global"):
    v = e["ki"].get((k, cfg))
    return None if v is None else (v - e["corr"]) / (e["all"] - e["corr"])


def per_note_rec(cev, kind, k, keep=None, donor=None, cfg="global"):
    out = {}
    for n, ev in cev.items():
        vals = []
        for i, e in ev.items():
            if e.get("kind") != kind or not usable(e):
                continue
            if keep is not None and i not in keep.get(n, ()):
                continue
            if donor is not None and e.get("donor_kind") != donor:
                continue
            r = rec(e, k, cfg)
            if r is not None:
                vals.append(r)
        if vals:
            out[n] = float(np.mean(vals))
    return out


EV_IDENT = ("kind", "code", "mention_index", "char_index", "q", "target_id")


def evrecs(p: Path):
    """the event identities of an events.jsonl (amendment 5: the files also carry per-arm measured fields, `margin` and
    `site`, so only the identity fields are compared)."""
    return [tuple(json.dumps(e.get(k), sort_keys=True) for k in EV_IDENT)
            for e in (json.loads(l) for l in p.read_text().splitlines() if l.strip())]


def clustered(pairs_pn, rng):
    """pairs_pn: [(per_note_a, per_note_b)] -> note-clustered mean + note bootstrap, seed-level t, two-level."""
    by, per_pair, per_pair_id = {}, [], []
    for pa, pb in pairs_pn:
        sh = sorted(set(pa) & set(pb))
        d = np.array([pa[n] - pb[n] for n in sh])
        per_pair.append(d)
        per_pair_id.append(dict(zip(sh, d)))
        for n, x in zip(sh, d):
            by.setdefault(n, []).append(x)
    cl = np.array([float(np.mean(v)) for v in by.values()])
    m, lo, hi = boot1(cl, rng)
    res = dict(n_notes=len(cl), mean=m, lo=lo, hi=hi, higher=int((cl > 0).sum()), lower=int((cl < 0).sum()),
               seed_level=tci([x.mean() for x in per_pair]))
    if len(per_pair) > 1:
        a, b = two_level(per_pair_id, rng)
        res["two_level"] = dict(mean=float(np.mean([x.mean() for x in per_pair])), lo=a, hi=b)
    return res


# ---------------------------------------------------------------------------------------------- lambda / precision check
def run_config(A: Path, model_path: str):
    if "/artifacts/" not in model_path:
        return None
    rel = model_path.split("/artifacts/", 1)[1]
    rel = rel[: -len("/final")] if rel.endswith("/final") else rel
    for root in [str(A)] + CONFIG_ROOTS:
        p = Path(root) / rel / "config.json"
        if p.is_file():
            return json.loads(p.read_text())
    return None


def check_arm(A, evals, S, arm, seeds, exp):
    out = []
    for s in seeds:
        r = evals.get((S, arm), {}).get(s)
        if r is None:
            raise SystemExit(f"lambda check: no test evaluation for {S} {arm} s{s}")
        mj = json.loads((Path(r["dir"]) / "metrics.json").read_text())
        cfg = run_config(A, mj.get("model", ""))
        if cfg is None and S in NAME_ONLY:
            lam = float(arm.split("_l", 1)[1]) if "mech" in arm else None
            if exp[0] != "bf16" or (exp[1] is not None and abs(lam - exp[1]) > 1e-12):
                raise SystemExit(f"lambda check FAILED (name only): {S} {arm} s{s}, expected {exp}")
            out.append(dict(seed=s, precision="bf16 (run name; config purged)", lambda_p1=lam, lambda_p2=lam, seed_cfg=None,
                            config="purged"))
            continue
        if cfg is None:
            raise SystemExit(f"lambda check: no config.json for {S} {arm} s{s} ({mj.get('model')})")
        prec = "bf16" if cfg.get("bf16_params") is True else "fp32"
        lam = cfg.get("lambda_p1") if "mech" in arm else None
        if prec != exp[0] or (exp[1] is not None and (lam is None or abs(lam - exp[1]) > 1e-12 or abs(cfg.get("lambda_p2", lam) - exp[1]) > 1e-12)):
            raise SystemExit(f"lambda check FAILED: {S} {arm} s{s} is {prec} lambda {lam}, expected {exp}")
        out.append(dict(seed=s, precision=prec, lambda_p1=lam, lambda_p2=cfg.get("lambda_p2") if lam is not None else None,
                        seed_cfg=cfg.get("seed")))
    return out


# ---------------------------------------------------------------------------------------------- sections
def s1_null(run: Path):
    notes = [RA.Note(d) for d in sorted(run.iterdir()) if (d / "attr.npz").exists()]
    labels = notes[0].labels
    sets = json.loads((run / "head_sets_contrast.json").read_text())
    I0 = np.stack([nt.importance("NULL") for nt in notes])
    res = {"n_notes": len(notes)}
    for kind in KINDS:
        per = [nt.importance(kind) for nt in notes]
        keep = [i for i, x in enumerate(per) if x is not None]
        raw = np.stack([per[i] for i in keep]); nul = I0[keep]
        Ir, In, Ic = raw.mean(0), nul.mean(0), (raw - nul).mean(0)
        order_c = np.argsort(-Ic)
        top = [labels[j] for j in order_c[:16]]
        if top != sets[kind]["ranking_contrast"][:16]:
            raise SystemExit(f"section 1: recomputed {kind} contrast top-16 differs from head_sets_contrast.json")
        rank_raw = {labels[j]: r for r, j in enumerate(np.argsort(-Ir), 1)}
        heads = [dict(head=labels[j], I_kind=float(Ir[j]), I_null=float(In[j]), I_c=float(Ic[j]), raw_rank=rank_raw[labels[j]])
                 for j in order_c[:16]]
        n_neg = sum(h["I_null"] < 0 for h in heads)
        amp = sum(max(0.0, -h["I_null"]) for h in heads) / max(sum(h["I_c"] for h in heads), 1e-12)
        ov = len(set(top) & {labels[j] for j in np.argsort(-Ir)[:16]})
        lab = "supported" if (n_neg >= 9 and amp >= 0.5) else ("partly" if (n_neg >= 9 or amp >= 0.5) else "not supported")
        res[kind] = dict(heads=heads, n_neg=n_neg, amp=amp, overlap_raw_top16=ov, n_notes=len(keep), reading=lab)
    return res


def s2_necessity(cev):
    sp = read_mech.sign_p
    res = {}
    for kind in KINDS:
        rk = {}
        for k in BINS:
            for cfg in ("global", "random", "bottom"):
                fl, rs, flips_note = [], [], []
                n_pos = n_flip = 0
                for n, ev in cev.items():
                    a, num, den, fpos, fflip = [], 0.0, 0.0, 0, 0
                    for e in ev.values():
                        if e.get("kind") != kind or "clean" not in e or (k, cfg) not in e["nec"]:
                            continue
                        c, x = e["clean"], e["nec"][(k, cfg)]
                        a.append((c - x) / max(abs(c), FLOOR)); num += c - x; den += abs(c)
                        if c > 0:
                            fpos += 1; fflip += int(x < 0)
                    if a:
                        fl.append((n, float(np.mean(a))))
                        if den > 0:
                            rs.append((n, num / den))
                        if fpos:
                            flips_note.append(fflip / fpos)
                        n_pos += fpos; n_flip += fflip
                rk[(k, cfg)] = dict(fl=dict(fl), rs=dict(rs), flip_pooled=(n_flip / n_pos) if n_pos else None,
                                    flip_note_median=float(np.median(flips_note)) if flips_note else None)
        out = {}
        for k in BINS:
            row = {}
            for cfg in ("global", "random", "bottom"):
                c = rk[(k, cfg)]
                row[cfg] = dict(floored_median=float(np.median(list(c["fl"].values()))) if c["fl"] else None,
                                ratio_of_sums_median=float(np.median(list(c["rs"].values()))) if c["rs"] else None,
                                flip_pooled=c["flip_pooled"], flip_note_median=c["flip_note_median"])
            for est in ("fl", "rs"):
                g, r = rk[(k, "global")][est], rk[(k, "random")][est]
                sh = sorted(set(g) & set(r))
                w = sum(g[n] > r[n] for n in sh)
                row[f"global_gt_random_{est}"] = dict(wins=int(w), n=len(sh), p=sp(max(w, len(sh) - w), len(sh)))
            out[str(k)] = row
        ok = all(out[str(k)][f"global_gt_random_{e}"]["p"] < 0.05 and out[str(k)][f"global_gt_random_{e}"]["wins"] * 2 > out[str(k)][f"global_gt_random_{e}"]["n"]
                 and (out[str(k)]["global"]["floored_median" if e == "fl" else "ratio_of_sums_median"]
                      > out[str(k)]["random"]["floored_median" if e == "fl" else "ratio_of_sums_median"])
                 for k in (8, 40) for e in ("fl", "rs"))
        out["reading"] = "holds" if ok else "fails in a cell"
        res[kind] = out
    return res


def donor_counts(cev):
    c = defaultdict(int)
    for ev in cev.values():
        for e in ev.values():
            if e.get("kind") in ("P2", "P2C") and usable(e):
                c[f"{e['kind']}<-{e.get('donor_kind')}"] += 1
    return dict(c)


def s3_teacher(cev, stored_p2c40):
    sp = read_mech.sign_p
    g = per_note_rec(cev, "P2C", 40, donor="P2C")
    r = per_note_rec(cev, "P2C", 40, donor="P2C", cfg="random")
    sh = sorted(set(g) & set(r)); w = sum(g[n] > r[n] for n in sh)
    med = float(np.median(list(g.values())))
    return dict(counts=donor_counts(cev), samekind_global_median=med, samekind_random_median=float(np.median(list(r.values()))),
                notes=len(g), wins=int(w), n=len(sh), p=sp(max(w, len(sh) - w), len(sh)), stored_global_median=stored_p2c40,
                within_0_10=abs(med - stored_p2c40) <= 0.10)


def s8_task(evals, S, arm, ref, seeds, rng):
    """mean-note F1 and corpus micro-F1: note bootstrap (seed-averaged), seed-level t, two-level; NI lower bounds."""
    A_, R_ = evals[(S, arm)], evals[(S, ref)]
    rs = sorted(R_)
    pairs = [(A_[s], R_[s if s in R_ else rs[0]]) for s in seeds if s in A_]
    ids = pairs[0][0]["ids"]
    for a, b in pairs:
        if a["ids"] != ids or b["ids"] != ids:
            raise SystemExit(f"task {S} {arm}: note sets differ")
    n = len(ids)

    def pf(x, idx):
        t, a, g = x["tp"][idx].sum(), x["np"][idx].sum(), x["ng"][idx].sum()
        p = t / a if a else 0.0; r = t / g if g else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0

    allidx = np.arange(n)
    # mean-note F1 (read_dt's estimand): seed-averaged per note, paired note bootstrap
    da = np.mean([a["f1_note"] for a, _ in pairs], 0) - np.mean([b["f1_note"] for _, b in pairs], 0)
    m, lo, hi = boot1(da, rng)
    mn = dict(mean=m, lo=lo, hi=hi, seed_level=tci([(a["f1_note"] - b["f1_note"]).mean() for a, b in pairs]))
    if len(pairs) > 1:
        mn["two_level"] = dict(zip(("lo", "hi"), two_level([dict(zip(ids, a["f1_note"] - b["f1_note"])) for a, b in pairs], rng)))
    # corpus micro-F1
    point = float(np.mean([pf(a, allidx) - pf(b, allidx) for a, b in pairs]))
    bs = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        bs[i] = np.mean([pf(a, idx) for a, _ in pairs]) - np.mean([pf(b, idx) for _, b in pairs])
    cp = dict(mean=point, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
              seed_level=tci([pf(a, allidx) - pf(b, allidx) for a, b in pairs]))
    if len(pairs) > 1:
        payload = [dict(n=n, a=a, b=b) for a, b in pairs]
        cp["two_level"] = dict(zip(("lo", "hi"), two_level(payload, rng, stat=lambda x, idx: pf(x["a"], idx) - pf(x["b"], idx))))
    out = dict(n_notes=n, pairs=[(int(s), int(s if s in R_ else rs[0])) for s in seeds if s in A_], mean_note_f1=mn, corpus_micro_f1=cp)
    ni = {}
    for est in ("mean_note_f1", "corpus_micro_f1"):
        for it in ("note", "seed_level", "two_level"):
            d = out[est] if it == "note" else out[est].get(it)
            if d:
                ni[f"{est}|{it}"] = dict(lower=d["lo"], noninferior=d["lo"] > MARGIN)
    out["ni"] = ni
    return out


def s6_offshortlist(evals, data: Path):
    short = {}
    res = {}
    for (S, arm), seeds in sorted(evals.items()):
        for s, r in sorted(seeds.items()):
            rows = [json.loads(l) for l in (Path(r["dir"]) / "predictions.jsonl").read_text().splitlines() if l.strip()]
            npred = noff = noff_ok = 0
            tp = pr = gd = 0
            for x in rows:
                ex = x["example_id"]
                if ex not in short:
                    short[ex] = set(json.loads((data / ex / "spans.json").read_text())["code"])
                sl, gold = short[ex], set(x["gold"])
                pred = list(dict.fromkeys(x["pred"]))
                npred += len(pred)
                off = [c for c in pred if c not in sl]
                noff += len(off); noff_ok += sum(c in gold for c in off)
                kept = [c for c in pred if c in sl]
                tp += len(set(kept) & gold); pr += len(set(kept)); gd += len(gold)
            p = tp / pr if pr else 0.0; rc = tp / gd if gd else 0.0
            f_enf = 2 * p * rc / (p + rc) if p + rc else 0.0
            res[f"{S}__{arm}__s{s}"] = dict(pred=npred, off=noff, off_gold=noff_ok, micro_f1=r["micro_f1_reported"],
                                             micro_f1_enforced=f_enf, delta=f_enf - r["micro_f1_reported"])
    return res


def s7_collision(paths):
    import torch
    res = {}
    for p in paths:
        d = Path(p)
        n_rows = n_dup_rows = n_groups = n_unused = 0
        sizes = []
        for f in sorted(d.glob("*.mech.pt")):
            rec_ = torch.load(f, map_location="cpu", weights_only=False)
            st = rec_["phases"].get("P2")
            if st is None:
                continue
            keys = [tuple(k) for k in st["keys"]]
            n_rows += len(keys)
            cnt = defaultdict(int)
            for k in keys:
                cnt[k] += 1
            for v in cnt.values():
                if v > 1:
                    n_groups += 1; n_dup_rows += v; n_unused += v - 1; sizes.append(v)
        res[str(d)] = dict(p2_rows=n_rows, rows_in_groups=n_dup_rows, groups=n_groups, unused=n_unused,
                           unused_share=n_unused / n_rows if n_rows else None,
                           size_min=min(sizes) if sizes else None, size_max=max(sizes) if sizes else None)
    return res


def sF_crossfit(run: Path, rng):
    notes = [RA.Note(d) for d in sorted(run.iterdir()) if (d / "attr.npz").exists()]
    labels = notes[0].labels
    sets = json.loads((run / "head_sets_contrast.json").read_text())
    I0 = np.stack([nt.importance("NULL") for nt in notes])
    res = {"n_notes": len(notes), "splits": 200}
    for kind in KINDS:
        per = [nt.importance(kind) for nt in notes]
        keep = [i for i, x in enumerate(per) if x is not None]
        D = np.stack([per[i] for i in keep]) - I0[keep]
        glob = {k: set(sets[kind]["ranking_contrast"][:k]) for k in (3, 8, 16, 40)}
        same = {k: 0 for k in glob}; diff = {k: [] for k in glob}
        for _ in range(200):
            perm = rng.permutation(len(keep)); h = len(keep) // 2
            for half in (perm[:h], perm[h:]):
                order = np.argsort(-D[half].mean(0))
                for k in glob:
                    s = {labels[j] for j in order[:k]}
                    same[k] += int(s == glob[k]); diff[k].append(len(glob[k] - s))
        res[kind] = {str(k): dict(share_identical=same[k] / 400, mean_heads_differing=float(np.mean(diff[k])),
                                  max_heads_differing=int(np.max(diff[k])), crossfit_equivalent=same[k] == 400) for k in glob}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--data", required=True, help="the shortlist set (spans.json per note)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of sections to run (debugging; the locked run runs all)")
    a = ap.parse_args()
    A, out = Path(a.artifacts), Path(a.out)
    lk = lock(out)
    only = set(a.only.split(",")) if a.only else None
    want = lambda s: only is None or s in only
    rng = lambda: np.random.default_rng(0)
    R = {"lock": lk}
    evals = load_evals(A, 150)
    # lambda / precision of every arm in a contrast, from its dumped config (memory bf16-fp32-check-lambda)
    # Amendment 2: Llama / DeepSeek have a test evaluation at seed 0 only (seed 1 was trained for the own-heads reads);
    # their task contrast is the one seed pair, with no seed-level or two-level interval
    tseeds = lambda S, arm, seeds: [s for s in seeds if s in evals.get((S, arm), {})] if S in NAME_ONLY else seeds
    R["lambda_check"] = {f"{S}|{arm}|{ref}": dict(arm=check_arm(A, evals, S, arm, tseeds(S, arm, seeds), ea), ref=check_arm(A, evals, S, ref, sorted(evals[(S, ref)]), er))
                         for S, arm, ref, seeds, ea, er in H + EIGHT}
    if want("1"):
        R["s1_null"] = {"HD-001": s1_null(A / "HD-001"), "HD-002": s1_null(A / "HD-002")}
    teach = {}
    if want("2") or want("3"):
        for run in ("HD-001", "HD-002"):
            teach[run] = cell_events(A / run)
    if want("2"):
        R["s2_necessity"] = {run: s2_necessity(cev) for run, cev in teach.items()}
    if want("3") or want("4") or want("8"):
        cells = {}
        def cev(name):
            if name not in cells:
                cells[name] = cell_events(A / f"M6-{name}")
            return cells[name]
        if want("3"):
            s3 = {}
            for run, c in teach.items():
                fj = json.loads((A / run / "faithfulness2.json").read_text())
                s3[run] = s3_teacher(c, fj["P2C"]["knockin"]["40"]["global"])
            for S, arm, ref, seeds, _, _ in H:
                pairs = [(cev(f"{S}__{arm}__s{s}"), cev(f"{S}__{ref}__s{s}")) for s in seeds]
                key = f"{S}|{arm}|{ref}"
                s3[key] = dict(counts={f"{S}__{x}__s{s}": donor_counts(cev(f"{S}__{x}__s{s}")) for s in seeds for x in (arm, ref)},
                               samekind=clustered([(per_note_rec(x, "P2C", 40, donor="P2C"), per_note_rec(y, "P2C", 40, donor="P2C"))
                                                   for x, y in pairs], rng()),
                               all=clustered([(per_note_rec(x, "P2C", 40), per_note_rec(y, "P2C", 40)) for x, y in pairs], rng()))
            R["s3_donor"] = s3
        if want("4") or want("8"):
            s4, s8m = {}, {}
            for S, arm, ref, seeds, _, _ in H + EIGHT:
                key = f"{S}|{arm}|{ref}"
                pairs = [(f"{S}__{arm}__s{s}", f"{S}__{ref}__s{s}") for s in seeds]
                for k in (40, 8):
                    stored = []
                    common = []
                    excl = 0
                    for x, y in pairs:
                        cx, cy = cev(x), cev(y)
                        px, py = per_note_rec(cx, "P2C", k), per_note_rec(cy, "P2C", k)
                        # self-check against m4_paired.per_note (the stored per-arm-gate read)
                        mx = m4_paired.per_note(A / f"M6-{x}", "P2C", k, "global", MIN_RANGE)
                        if set(mx) != set(px) or any(abs(mx[n] - px[n]) > 1e-12 for n in mx):
                            raise SystemExit(f"per-note mirror differs from m4_paired.per_note on M6-{x} k{k}")
                        stored.append((px, py))
                        keep = {}
                        for n in set(cx) & set(cy):
                            ex_, ey_ = A / f"M6-{x}" / n / "events.jsonl", A / f"M6-{y}" / n / "events.jsonl"
                            if ex_.is_file() and ey_.is_file() and evrecs(ex_) != evrecs(ey_):   # amendment 4: parsed records
                                excl += 1; continue
                            keep[n] = {i for i, e in cx[n].items() if e.get("kind") == "P2C" and usable(e)
                                       and i in cy[n] and usable(cy[n][i]) and cy[n][i].get("kind") == "P2C"}
                        common.append((per_note_rec(cx, "P2C", k, keep=keep), per_note_rec(cy, "P2C", k, keep=keep)))
                    st, cm = clustered(stored, rng()), clustered(common, rng())
                    if want("4") and key.split("|")[0] in ("SmolLM3-3B", "Qwen3-4B"):
                        det = lambda d: (d["lo"] > 0) - (d["hi"] < 0)
                        s4[f"{key}|k{k}"] = dict(stored=st, common=cm, notes_excluded=excl,
                                                 robust=(np.sign(st["mean"]) == np.sign(cm["mean"]) and det(st) == det(cm)))
                    s8m[f"{key}|k{k}"] = st
            if want("4"):
                R["s4_common"] = s4
            # Part T and MCD seed-matched own-heads lines (seed-level / two-level beside the stored reads)
            for S in ("SmolLM3-3B", "Qwen3-4B"):
                for v in PARTT:
                    arm = f"mech_{v}_bf16_l0.1"
                    pairs = [(per_note_rec(cev(f"{S}__{arm}__s{s}"), "P2C", 40), per_note_rec(cev(f"{S}__mech__s{s}"), "P2C", 40)) for s in (0, 1, 2)]
                    s8m[f"{S}|{arm}|mech|k40"] = clustered(pairs, rng())
            for arm, ref in (("cotkd_mcd", "vanilla_bf16"), ("mech", "cotkd_mcd")):
                pairs = [(per_note_rec(cev(f"Qwen3-4B__{arm}__s{s}"), "P2C", 40), per_note_rec(cev(f"Qwen3-4B__{ref}__s{s}"), "P2C", 40)) for s in (0, 1, 2)]
                s8m[f"Qwen3-4B|{arm}|{ref}|k40"] = clustered(pairs, rng())
            R["s8_own"] = s8m
    if want("8"):
        R["s8_task"] = {f"{S}|{arm}|{ref}": s8_task(evals, S, arm, ref, seeds, rng()) for S, arm, ref, seeds, _, _ in H + EIGHT}
        R["s8_task"]["Qwen3-4B|cotkd_mcd|vanilla_bf16"] = s8_task(evals, "Qwen3-4B", "cotkd_mcd", "vanilla_bf16", (0, 1, 2), rng()) \
            if ("Qwen3-4B", "cotkd_mcd") in evals else None
    if want("6"):
        R["s6_offshortlist"] = s6_offshortlist(evals, Path(a.data))
    if want("7"):
        paths = set()
        for S, arm, ref, seeds, _, _ in H + EIGHT:
            for s in seeds:
                r = evals.get((S, arm), {}).get(s)
                if r is None:
                    continue                    # amendment 2: no test evaluation for this seed
                cfg = run_config(A, json.loads((Path(r["dir"]) / "metrics.json").read_text()).get("model", ""))
                if cfg and cfg.get("mech_targets"):
                    p = cfg["mech_targets"]
                    if "/artifacts/" in p and not Path(p).exists():   # a box or Explorer path: the same tree under A
                        p = str(A / p.split("/artifacts/", 1)[1])
                    paths.add(p)
        R["s7_collision"] = s7_collision(sorted(paths))
    if want("F"):
        R["sF_crossfit"] = sF_crossfit(A / "HD-001", np.random.default_rng(0))
    (out / "R2_RESULT.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"wrote {out / 'R2_RESULT.json'}")


if __name__ == "__main__":
    main()
