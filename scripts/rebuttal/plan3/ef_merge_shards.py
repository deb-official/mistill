#!/usr/bin/env python
"""Merge the per-box shards of one arm's HF causal half (ef_intervene_generate.py --shard I/N, one shard per Lambda box)
into the arm's single out root:  <tag>/hf_shards/<arm>/shard*/  ->  <tag>/hf/<arm>/.
Generation files are disjoint by construction (cases[I::N]) and are checked to be; gen_meta.jsonl and timing.jsonl are
concatenated in shard order; selection.json: the `cases` dicts are unioned (disjoint keys) and model / yarn / regime / `sets`
(the random draws, seeded by set name and draw index) must be identical across shards; config.json is shard 0's with the
shard list recorded. Refuses a non-empty destination unless --force. With --cases (+ --ledger --accepted-only) and
--n-samples it checks that every accepted case has all n generation files for every (set dir, condition) and exits 1
otherwise (--allow-partial downgrades that to a report). CPU only.
  python scripts/rebuttal/plan3/ef_merge_shards.py --tag-dir $A/REBUTTAL/A1/pilot_dev30_au2 --arm teacher --n-shards 2 \
      --cases $A/REBUTTAL/A1/pilot_dev30_au2/cases.jsonl --ledger $A/REBUTTAL/A1/pilot_dev30_au2/approval_ledger.csv --accepted-only --n-samples 4
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ef_common import load_cases  # noqa: E402


def _norm(x):
    """Paths relative to the host's mistill tree root ("/home/ubuntu/mistill/..." on a box == "/work/.../mistill/..." on AICR); everything else strict."""
    import re
    if isinstance(x, str):
        return re.sub(r"^.*?/mistill/", "<root>/", x)
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag-dir", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--cases", default=""); ap.add_argument("--ledger", default=""); ap.add_argument("--accepted-only", action="store_true")
    ap.add_argument("--n-samples", type=int, default=4); ap.add_argument("--conds", default="original,flipped")
    ap.add_argument("--force", action="store_true"); ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    tag = Path(a.tag_dir); dst = tag / "hf" / a.arm
    shards = [tag / "hf_shards" / a.arm / f"shard{i}" for i in range(a.n_shards)]
    for s in shards:
        assert (s / "config.json").exists(), f"missing shard: {s}"
    if dst.exists() and any(dst.iterdir()):
        if not a.force:
            sys.exit(f"{dst} exists and is not empty (use --force to replace)")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    seen = {}; dups = 0
    meta, timing, sel = {}, [], None
    for si, s in enumerate(shards):
        for f in sorted(s.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(s)
            if rel.name in ("config.json", "selection.json", "timing.jsonl") or rel.name == "gen_meta.jsonl":
                continue
            if rel in seen:                                 # a helper shard (--reverse) may have redone a slot: identical bytes required
                assert f.read_bytes() == (dst / rel).read_bytes(), f"collision with different content {rel}: shard {seen[rel]} vs shard {si}"
                dups += 1; continue
            seen[rel] = si
            (dst / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst / rel)
        for f in sorted(s.rglob("gen_meta.jsonl")):
            meta.setdefault(f.relative_to(s), []).extend(l for l in f.read_text().splitlines() if l.strip())
        if (s / "timing.jsonl").exists():
            timing.extend(l for l in (s / "timing.jsonl").read_text().splitlines() if l.strip())
        sj = json.loads((s / "selection.json").read_text())
        if sel is None:
            sel = dict(sj); sel["cases"] = dict(sj.get("cases", {}))
        else:
            for k in ("model", "yarn_factor", "regime", "sets"):          # shards may come from different hosts (Lambda boxes vs AICR):
                assert json.dumps(_norm(sj.get(k)), sort_keys=True) == json.dumps(_norm(sel.get(k)), sort_keys=True), \
                    f"selection.{k} differs in shard {si} (beyond the host's tree root)"   # paths compared relative to the mistill tree root
            for cid, v in sj.get("cases", {}).items():     # overlap allowed only if identical (helper shard)
                if cid in sel["cases"]:
                    assert json.dumps(v, sort_keys=True) == json.dumps(sel["cases"][cid], sort_keys=True), f"selection.cases differs for {cid}"
                else:
                    sel["cases"][cid] = v
    for rel, lines in meta.items():
        keep, keys = [], set()
        for l in lines:                                    # duplicates from a helper shard: keep the first row per (case, sample, cond, arm)
            r = json.loads(l); k = (r.get("example_id"), r.get("sample"), r.get("cond"), r.get("arm"))
            if k in keys: continue
            keys.add(k); keep.append(l)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True); (dst / rel).write_text("\n".join(keep) + "\n")
    (dst / "timing.jsonl").write_text("\n".join(timing) + ("\n" if timing else ""))
    sel["merged_from"] = [str(s) for s in shards]
    (dst / "selection.json").write_text(json.dumps(sel, indent=1))
    scfg = [json.loads((s / "config.json").read_text()) for s in shards]
    cfg = dict(scfg[0]); cfg["shards"] = [c.get("shard") for c in scfg]
    cfg["shard_models"] = [c.get("model") for c in scfg]; cfg["shard_keymask_fast"] = [c.get("keymask_fast") for c in scfg]   # per-shard host provenance
    (dst / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"merged {len(seen)} generation/aux files ({dups} identical duplicates skipped), {sum(len(v) for v in meta.values())} gen_meta rows (pre-dedupe), {len(timing)} timing rows, "
          f"{len(sel['cases'])} selection cases from {len(shards)} shards -> {dst}")
    if a.cases:
        cases = load_cases(a.cases, a.ledger or None, a.accepted_only)
        conds = [c for c in a.conds.split(",") if c]
        # set dirs are nested (clean/<cond>/generations, top40/sham/<cond>/generations, ...): a set dir is any dir two levels above a generations/
        arm_dirs = sorted({str(p.parent.parent.relative_to(dst)) for p in dst.rglob("generations") if p.is_dir()})
        missing = [(c["case_id"], cond, ad, k) for c in cases for cond in conds for ad in arm_dirs for k in range(a.n_samples)
                   if not (dst / ad / cond / "generations" / f"{c['case_id']}__s{k}.txt").exists()]
        covered = sum(1 for c in cases if all((dst / ad / cond / "generations" / f"{c['case_id']}__s{k}.txt").exists()
                                             for cond in conds for ad in arm_dirs for k in range(a.n_samples)))
        print(f"coverage: {covered} / {len(cases)} cases complete over {len(arm_dirs)} set dirs {arm_dirs} x {len(conds)} conds x n {a.n_samples}; "
              f"missing generation files: {len(missing)}" + (f" (first: {missing[:3]})" if missing else ""))
        if missing and not a.allow_partial:
            sys.exit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
