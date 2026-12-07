#!/usr/bin/env python3
"""DT-005 screen, Stage A (programming): the separate training-source check. KodCode-V1 (HF KodCode/KodCode-V1, pinned
revision) -> subset counts, test presence, libraries imported by the library-centric subsets (Package, Docs), and a
TF-IDF overlap check of those subsets against BigCodeBench v0.1.4 (doc_struct text vs question text; max cosine per
BigCodeBench task). Static only: nothing is executed. Writes <out>/kodcode_v1_check.json.

  python -I training_source.py --shards <dir of train-*.parquet> --bcb $D/data/bigcodebench/raw/v0.1.4.parquet --out <dir>
"""
import argparse, ast, hashlib, json, math, random, re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_WORD = re.compile(r"[a-z][a-z0-9_]+")
SUBSETS = ("Package", "Docs")


def imports(code):
    try:
        t = ast.parse(code)
    except Exception:
        return set()
    out = set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module.split(".")[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True); ap.add_argument("--bcb", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = sorted(Path(args.shards).glob("train-*.parquet"))
    cols = ["subset", "style", "question_id", "question", "solution", "test", "gpt_pass_percentage", "benchmark_similarity", "benchmark_task_id"]
    parts = [pd.read_parquet(f, columns=cols) for f in files]
    df = pd.concat(parts, ignore_index=True)
    res = {"n_rows": len(df), "n_shards": len(files), "subsets": dict(Counter(df["subset"])), "style": dict(Counter(df["style"]))}
    lib = df[df["subset"].isin(SUBSETS)].reset_index(drop=True)
    res["library_subsets"] = {s: int((lib["subset"] == s).sum()) for s in SUBSETS}
    res["tests_nonempty"] = {s: int(((lib["subset"] == s) & (lib["test"].str.len() > 0)).sum()) for s in SUBSETS}
    res["test_uses_pytest_style"] = int(lib["test"].str.contains(r"def test_", regex=True).sum())
    imp = Counter()
    n_imp = 0
    for code in lib["solution"]:
        s = imports(code); imp.update(s); n_imp += bool(s)
    res["solutions_with_imports"] = n_imp; res["top_imports"] = imp.most_common(40)
    bench = Counter(t for t in df["benchmark_task_id"] if t)
    res["benchmark_task_ids_nonempty"] = sum(bench.values()); res["benchmark_task_id_prefixes"] = dict(Counter(t.split("/")[0] for t in bench))
    rng = random.Random(0)
    samp = [lib.iloc[i] for i in rng.sample(range(len(lib)), 6)]
    res["samples"] = [{"subset": r["subset"], "question": r["question"][:500], "solution_head": r["solution"][:300], "test_head": r["test"][:300]} for r in samp]
    # overlap: BigCodeBench descriptions vs the library subsets' questions
    bcb = pd.read_parquet(args.bcb)
    btxt = [" ".join(json.loads(d).get("description", [])) for d in bcb["doc_struct"]]
    ktxt = list(lib["question"])
    docs = [Counter(_WORD.findall(t.lower())) for t in btxt + ktxt]
    dfc = Counter(w for d in docs for w in d)
    n = len(docs)
    vocab = {w: i for i, w in enumerate(w for w, c in dfc.items() if c >= 2)}
    idf = {w: math.log((1 + n) / (1 + dfc[w])) + 1 for w in vocab}

    def vec(d):
        v = {vocab[w]: (1 + math.log(c)) * idf[w] for w, c in d.items() if w in vocab}
        z = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / z for k, x in v.items()}
    bv = [vec(d) for d in docs[:len(btxt)]]; kv = [vec(d) for d in docs[len(btxt):]]
    inv = {}
    for j, v in enumerate(kv):
        for k, x in v.items():
            inv.setdefault(k, []).append((j, x))
    best = []
    for i, v in enumerate(bv):
        acc = Counter()
        for k, x in v.items():
            for j, y in inv.get(k, ()):
                acc[j] += x * y
        j, s = acc.most_common(1)[0] if acc else (-1, 0.0)
        best.append((s, i, j))
    sims = np.array([b[0] for b in best])
    res["overlap"] = {"n_bcb": len(bv), "n_kodcode_library": len(kv), "max_cos": {"p50": round(float(np.percentile(sims, 50)), 3),
                      "p90": round(float(np.percentile(sims, 90)), 3), "p99": round(float(np.percentile(sims, 99)), 3), "max": round(float(sims.max()), 3)},
                      "n_ge_0.5": int((sims >= 0.5).sum()), "n_ge_0.6": int((sims >= 0.6).sum()), "n_ge_0.8": int((sims >= 0.8).sum()),
                      "top5": [{"cos": round(s, 3), "bcb": bcb["task_id"][i], "bcb_text": btxt[i][:220], "kodcode": lib["question_id"][j], "kodcode_text": ktxt[j][:220]}
                               for s, i, j in sorted(best, reverse=True)[:5]]}
    res["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "kodcode_v1_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1)[:5000])
    for s in res["samples"][:3]:
        print("----", s["subset"]); print(s["question"][:400]); print(">> sol:", s["solution_head"][:200]); print(">> test:", s["test_head"][:200])


if __name__ == "__main__":
    main()
