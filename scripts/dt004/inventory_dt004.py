#!/usr/bin/env python3
"""DT-004 B0 item 3: the inventory of everything the campaign reuses, on one cluster, by file count and bytes, with
sha256 of the small provenance files (configs, head-set rankings, selection files, case lists, ledgers, reference-means
provenance, the A1 lock) -- never the model weights (count + bytes only). Run on each cluster (`srun -p cpu` on AICR,
`srun -p short` on Explorer) and compare the two JSON files with --compare. Prints nothing but paths, counts and hashes.

  python scripts/dt004/inventory_dt004.py --durable $MISTILL_DURABLE --host aicr --out $A/REBUTTAL/B0/inventory_aicr.json
  python scripts/dt004/inventory_dt004.py --compare inventory_aicr.json inventory_explorer.json --md inventory.md
"""
import argparse, hashlib, json, time
from pathlib import Path

# (label, relative path under the durable root, [files to hash by name, relative to that path]); globs allowed in the path
ITEMS = [
    ("teacher weights", "models/Qwen3-14B", []),
    ("student weights", "models/Qwen3-4B", []),
    ("A1 bf16 pair: MISTILL s0", "artifacts/DT-001/runs/Qwen3-4B__mech__s0", ["config.json", "final/config.json"]),
    ("A1 bf16 pair: CoT-KD s0", "artifacts/DT-001/runs/Qwen3-4B__vanilla_bf16__s0", ["config.json", "final/config.json"]),
    ("bf16 MISTILL s1 / s2", "artifacts/DT-001/runs/Qwen3-4B__mech__s[12]", ["config.json"]),
    ("bf16 CoT-KD s1 / s2", "artifacts/DT-001/runs/Qwen3-4B__vanilla_bf16__s[12]", ["config.json"]),
    ("fp32 pair (A3)", "artifacts/DT-001/runs/Qwen3-4B__mech_fp32_l0.01__s[012]", ["config.json"]),
    ("fp32 CoT-KD (DT-000)", "artifacts/DT-000/runs/Qwen3-4B__vanilla__s[012]", ["config.json"]),
    ("A2 picks: MISTILL λ 0.03", "artifacts/DT-001/runs/Qwen3-4B__mech_l0.03__s[012]", ["config.json"]),
    ("A2 picks: RandHeads pool 0 λ 0.3", "artifacts/DT-001/runs/Qwen3-4B__mech_randheads_pool0_l0.3__s[012]", ["config.json"]),
    ("A2 other pool-0 cells", "artifacts/DT-001/runs/Qwen3-4B__mech_randheads_pool0_l0.03__s0", ["config.json"]),
    ("A2 other pool-0 cells", "artifacts/DT-001/runs/Qwen3-4B__mech_randheads_pool0_l0.1__s0", ["config.json"]),
    ("A2 other pool-0 cells", "artifacts/DT-001/runs/Qwen3-4B__mech_randheads_pool0_l1__s0", ["config.json"]),
    ("W2.2 pool-0 λ 0.1 s1 / s2", "artifacts/DT-001/runs/Qwen3-4B__mech_randheads_pool0_t1__s[12]", ["config.json"]),
    ("teacher ranking HD-002", "artifacts/HD-002", ["head_sets_contrast.json", "head_sets.json"]),
    ("base student ranking HD-S", "artifacts/HD-S-Qwen3-4B", ["head_sets_contrast.json"]),
    ("HD-S bf16 pair s0", "artifacts/HD-S-Qwen3-4B__mech__s0", ["head_sets_contrast.json"]),
    ("HD-S bf16 pair s0", "artifacts/HD-S-Qwen3-4B__vanilla_bf16__s0", ["head_sets_contrast.json"]),
    ("HD-S bf16 s1 / s2", "artifacts/HD-S-Qwen3-4B__mech__s[12]", ["head_sets_contrast.json"]),
    ("HD-S bf16 s1 / s2", "artifacts/HD-S-Qwen3-4B__vanilla_bf16__s[12]", ["head_sets_contrast.json"]),
    ("HD-S fp32 pair", "artifacts/HD-S-Qwen3-4B__mech_fp32_l0.01__s[012]", ["head_sets_contrast.json"]),
    ("HD-S fp32 CoT-KD", "artifacts/HD-S-Qwen3-4B__vanilla__s[012]", ["head_sets_contrast.json"]),
    ("HD-S A2 picks", "artifacts/HD-S-Qwen3-4B__mech_l0.03__s[012]", ["head_sets_contrast.json"]),
    ("HD-S A2 picks", "artifacts/HD-S-Qwen3-4B__mech_randheads_pool0_l0.3__s[012]", ["head_sets_contrast.json"]),
    ("A1 lock", "artifacts/REBUTTAL/A1/LOCK.json", ["."]),
    ("A1 development cases (pass 1 + 2)", "artifacts/REBUTTAL/A1/pilot_dev30_au2", ["cases.jsonl", "approval_ledger.csv", "approval_ledger.frozen-20261017T0017.csv", "exclusions.csv",
                                                                                   "read_ef.json", "read_ef.md", "read_ef_extra.json", "score_behav.json"]),
    ("A1 development ref means", "artifacts/REBUTTAL/A1/pilot_dev30_au2/ref_means", ["teacher.json", "teacher.pt", "Qwen3-4B__mech__s0.json", "Qwen3-4B__mech__s0.pt",
                                                                                     "Qwen3-4B__vanilla_bf16__s0.json", "Qwen3-4B__vanilla_bf16__s0.pt", "PROVENANCE.txt"]),
    ("A1 development HF outputs", "artifacts/REBUTTAL/A1/pilot_dev30_au2/hf/*", ["config.json", "selection.json"]),
    ("A1 development vLLM outputs", "artifacts/REBUTTAL/A1/pilot_dev30_au2/gen/*", []),
    ("EF-conf", "artifacts/REBUTTAL/A1/efconf", ["cases.jsonl", "approval_ledger.csv", "approval_ledger.frozen-20261018T2224.csv", "approval_ledger.sensitivity29.csv",
                                                 "exclusions.csv", "read_ef.json", "read_ef.md", "pooled_pairs.json", "score_behav.json"]),
    ("EF-conf ref means", "artifacts/REBUTTAL/A1/efconf/ref_means", ["teacher.json", "teacher.pt", "Qwen3-4B__mech__s0.json", "Qwen3-4B__mech__s0.pt",
                                                                     "Qwen3-4B__vanilla_bf16__s0.json", "Qwen3-4B__vanilla_bf16__s0.pt"]),
    ("EF-conf HF outputs", "artifacts/REBUTTAL/A1/efconf/hf/*", ["config.json", "selection.json"]),
    ("EF-conf vLLM outputs", "artifacts/REBUTTAL/A1/efconf/gen/*", []),
    ("development condition sets", "data/mimic4/ef_pilot30a2_*", ["manifest.jsonl", "inventory.json"]),
    ("EF-conf condition sets", "data/mimic4/ef_conf_*", ["manifest.jsonl", "inventory.json"]),
    ("characterization notes + traces (ref means source)", "data/mimic4/tr006k", ["manifest.jsonl"]),
    ("teacher traces TR-007", "artifacts/TR-007", []),
    ("DT-002 record (U2; code repo only)", "artifacts/DT-002", ["D1PRIME_GATE.txt", "D1PRIME_target_stats.json", "READ_DT002_stage2.md", "READ_DT002_stage3_primary.md"]),
    ("MuSiQue raw (Stage 1)", "data/musique/raw", ["musique_v1.0.zip.sha256"]),
    ("MuSiQue split (Stage 1)", "data/musique/split_v1", ["split_manifest.json"]),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scan(root, rel, hash_names):
    paths = sorted(root.glob(rel)) if any(ch in rel for ch in "*?[") else [root / rel]
    out = []
    for p in paths:
        r = {"path": str(p.relative_to(root)), "exists": p.exists(), "n_files": 0, "bytes": 0, "hashes": {}}
        if p.is_file():
            r["n_files"], r["bytes"] = 1, p.stat().st_size
            if hash_names:
                r["hashes"]["."] = sha(p)
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file():
                    r["n_files"] += 1; r["bytes"] += f.stat().st_size
            for hn in hash_names:
                q = p / hn
                r["hashes"][hn] = sha(q) if q.is_file() else None
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--durable", default=""); ap.add_argument("--host", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, default=None); ap.add_argument("--md", default="")
    args = ap.parse_args()
    if args.compare:
        a, b = (json.loads(Path(x).read_text()) for x in args.compare)
        ia, ib = {r["path"]: r for r in a["rows"]}, {r["path"]: r for r in b["rows"]}
        lines = [f"# DT-004 inventory — {a['host']} vs {b['host']} ({a['written_at']} / {b['written_at']})", "",
                 f"| item | path | {a['host']} files / bytes | {b['host']} files / bytes | count + bytes | hashes |", "|---|---|---|---|---|---|"]
        n_ok = n_bad = 0
        for path in sorted(set(ia) | set(ib), key=lambda p: (a["label_of"].get(p) or b["label_of"].get(p) or "", p)):
            ra, rb = ia.get(path), ib.get(path)
            lab = a["label_of"].get(path) or b["label_of"].get(path) or ""
            def cell(r): return "missing" if not r or not r["exists"] else f"{r['n_files']:,} / {r['bytes']:,}"
            same = bool(ra and rb and ra["exists"] and rb["exists"] and ra["n_files"] == rb["n_files"] and ra["bytes"] == rb["bytes"])
            hk = sorted(set((ra or {}).get("hashes", {})) | set((rb or {}).get("hashes", {})))
            hs = [k for k in hk if (ra or {}).get("hashes", {}).get(k) != (rb or {}).get("hashes", {}).get(k)]
            hcell = "—" if not hk else ("all equal" if not hs else "DIFFER: " + ", ".join(hs))
            n_ok += same and not hs; n_bad += not (same and not hs)
            lines.append(f"| {lab} | `{path}` | {cell(ra)} | {cell(rb)} | {'✓' if same else '✗'} | {hcell} |")
        lines += ["", f"{n_ok} rows equal on both clusters (count, bytes and every hashed file); {n_bad} rows differ or are missing."]
        text = "\n".join(lines); print(text)
        if args.md:
            Path(args.md).write_text(text)
        return 0
    root = Path(args.durable); assert root.is_dir(), args.durable
    rows, label_of = [], {}
    for lab, rel, hn in ITEMS:
        for r in scan(root, rel, hn):
            rows.append(r); label_of[r["path"]] = lab
            print(f"{lab:45s} {r['path']:70s} {'' if r['exists'] else 'MISSING ':8s}{r['n_files']:>8,} files {r['bytes']:>16,} B  " + " ".join(f"{k}={('' if v is None else v[:12]) or 'none'}" for k, v in r["hashes"].items()))
    res = {"host": args.host, "durable": str(root), "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": rows, "label_of": label_of}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"{len(rows)} rows; {sum(r['exists'] for r in rows)} present; {sum(r['bytes'] for r in rows):,} B total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
