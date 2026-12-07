#!/usr/bin/env python3
"""DT-005 screen, Stage A (programming / BigCodeBench v0.1.4): everything that needs NO code execution.

  data card      task count, fields, libs per task (stdlib vs third-party), prompt variants, test format
  split_v1       near-duplicate groups (TF-IDF cosine of the docstring text >= 0.8, union-find) and a seeded group-level
                 split: `dev` (200 tasks) / `heldout` (the rest); a frozen dev order with each group contiguous
  call coverage  per task, module-qualified calls `alias.attr(...)` resolved through the solution's own imports, calls of
                 from-imported names, and method calls on objects -- parsed with `ast` (static; nothing is executed)
  tokens         Qwen3 token percentiles of complete_prompt / canonical_solution; in-context pieces of dot-calls

  python -I stage_a_static.py --raw $D/data/bigcodebench/raw/v0.1.4.parquet --tok $D/models/Qwen3-14B --out $D/data/bigcodebench
"""
import argparse, ast, hashlib, json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261027
N_DEV = 200
DUP_THRESHOLD = 0.8
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
_WORD = re.compile(r"[a-z][a-z0-9_]+")


def doc_text(row):
    d = json.loads(row["doc_struct"])
    return " ".join(d.get("description", []) + d.get("notes", []) + d.get("returns", []) + d.get("raises", []))


def tfidf(texts):
    docs = [Counter(_WORD.findall(t.lower())) for t in texts]
    df = Counter(w for d in docs for w in d)
    vocab = {w: i for i, w in enumerate(sorted(df))}
    n = len(docs)
    X = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for w, c in d.items():
            X[i, vocab[w]] = (1 + math.log(c)) * (math.log((1 + n) / (1 + df[w])) + 1)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    return X


def groups_from(sim, ids, thr):
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    pairs = []
    ii, jj = np.where(np.triu(sim, 1) >= thr)
    for i, j in zip(ii.tolist(), jj.tolist()):
        pairs.append((ids[i], ids[j], round(float(sim[i, j]), 3)))
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[rb] = ra
    g = defaultdict(list)
    for i in range(len(ids)):
        g[find(i)].append(ids[i])
    out = sorted((sorted(v, key=lambda t: int(t.split("/")[1])) for v in g.values()), key=lambda v: int(v[0].split("/")[1]))
    return out, pairs


def imports_of(tree):
    mods, names = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    mods[a.asname] = a.name
                else:
                    mods[a.name.split(".")[0]] = a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                names[a.asname or a.name] = f"{node.module}.{a.name}"
    return mods, names


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id); return list(reversed(parts))
    return None


def call_coverage(code):
    """Static call census of one program: module-qualified calls (alias.attr / alias.sub.attr resolved through `import`),
    from-imported names called directly or as name.attr (a from-imported module / class), method calls on anything else."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"parse_error": str(e)}
    mods, names = imports_of(tree)
    c = Counter(); qual = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name):
            c["from_import_name_calls" if f.id in names else "bare_calls"] += 1
            continue
        parts = dotted(f) if isinstance(f, ast.Attribute) else None
        if parts and parts[0] in mods:
            c["module_qualified_calls"] += 1; qual[mods[parts[0]] + "." + ".".join(parts[1:])] += 1
        elif parts and parts[0] in names:
            c["from_import_attr_calls"] += 1
        else:
            c["method_calls"] += 1
    return {**c, "qualified": dict(qual), "import_aliases": mods, "from_imports": names}


def pct(v, qs=(50, 90, 99)):
    v = np.asarray(v)
    return {**{f"p{q}": int(np.percentile(v, q)) for q in qs}, "max": int(v.max()), "mean": round(float(v.mean()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); sp = out / "split_v1"; sp.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.raw)
    rows = df.to_dict("records")
    ids = [r["task_id"] for r in rows]
    assert len(set(ids)) == len(ids)
    # ---- data card
    libs = [json.loads(r["libs"].replace("'", '"')) for r in rows]
    n_std = [sum(l.split(".")[0] in STDLIB for l in L) for L in libs]
    n_3p = [len(L) - s for L, s in zip(libs, n_std)]
    lib_count = Counter(l for L in libs for l in L)
    card = {"n_tasks": len(rows), "fields": list(df.columns), "entry_points": dict(Counter(r["entry_point"] for r in rows)),
            "libs_per_task": pct([len(L) for L in libs]), "stdlib_per_task": pct(n_std), "third_party_per_task": pct(n_3p),
            "tasks_with_third_party": sum(x > 0 for x in n_3p), "n_distinct_libs": len(lib_count),
            "n_distinct_stdlib": sum(1 for l in lib_count if l.split(".")[0] in STDLIB),
            "top_libs": lib_count.most_common(40), "test_class": dict(Counter(("class TestCases(unittest.TestCase)" in r["test"]) for r in rows))}
    # ---- near-duplicate groups + split
    X = tfidf([doc_text(r) for r in rows]); sim = X @ X.T
    groups, pairs = groups_from(sim, ids, DUP_THRESHOLD)
    rng = random.Random(SEED); order = list(range(len(groups))); rng.shuffle(order)
    dev, held, dev_groups = [], [], []
    for gi in order:
        g = groups[gi]
        if len(dev) + len(g) <= N_DEV:
            dev += g; dev_groups.append(gi)
        else:
            held += g
    assert len(dev) == N_DEV, len(dev)
    gid = {t: f"g{gi:04d}" for gi, g in enumerate(groups) for t in g}
    dev_order = [t for gi in dev_groups for t in groups[gi]]        # groups contiguous, in the seeded group order
    split = {"version": "split_v1", "seed": SEED, "n_dev": len(dev), "n_heldout": len(held), "dup_threshold": DUP_THRESHOLD,
             "dev_order": dev_order, "heldout": sorted(held, key=lambda t: int(t.split("/")[1])), "group_of": gid,
             "rule": "groups = union-find over TF-IDF cosine >= 0.8 of the doc_struct text (description + notes + returns + raises); "
                     "groups shuffled with random.Random(20261027); groups taken into dev while dev stays <= 200; dev order = that group order, "
                     "each group contiguous, tasks within a group by task number. Nothing outcome-dependent is used."}
    (sp / "split.json").write_text(json.dumps(split, indent=1))
    sizes = Counter(len(g) for g in groups)
    (sp / "groups.json").write_text(json.dumps({"groups": {f"g{gi:04d}": g for gi, g in enumerate(groups)}, "pairs_ge_threshold": pairs,
                                                "size_histogram": dict(sorted(sizes.items()))}, indent=1))
    # ---- call coverage on the canonical programs (complete_prompt + canonical_solution, as the harness composes them)
    cov = {}
    for r in rows:
        cov[r["task_id"]] = call_coverage(r["complete_prompt"] + "\n" + r["canonical_solution"])
    agg = Counter(); qual_all = Counter(); n_with = 0; per_task_q = []
    for t, c in cov.items():
        for k in ("module_qualified_calls", "from_import_name_calls", "from_import_attr_calls", "method_calls", "bare_calls"):
            agg[k] += c.get(k, 0)
        qual_all.update(c.get("qualified", {})); n_with += c.get("module_qualified_calls", 0) > 0; per_task_q.append(c.get("module_qualified_calls", 0))
    coverage = {"totals": dict(agg), "tasks_with_module_qualified_call": n_with, "module_qualified_per_task": pct(per_task_q),
                "parse_errors": [t for t, c in cov.items() if "parse_error" in c], "top_qualified": qual_all.most_common(60),
                "n_distinct_qualified": len(qual_all)}
    (out / "call_coverage_canonical.json").write_text(json.dumps({"summary": coverage, "per_task": cov}, indent=1))
    # ---- tokens
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    ntp = [len(tok(r["complete_prompt"], add_special_tokens=False).input_ids) for r in rows]
    nts = [len(tok(r["canonical_solution"], add_special_tokens=False).input_ids) for r in rows]
    ntt = [len(tok(r["test"], add_special_tokens=False).input_ids) for r in rows]
    pieces = {}
    for s in ("    m = re.fullmatch(pattern, s)", "    m = re.search(pattern, s)", "    i = np.argmax(a)", "    i = np.argsort(a)",
              "    df = pd.concat([a, b])", "    df = pd.merge(a, b)", "    p = os.path.join(d, f)", "    d = datetime.strptime(s, fmt)",
              "x = random.choice(xs)", "x = random.choices(xs)", "`re.fullmatch`", "use re.match or re.fullmatch"):
        enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
        pieces[s] = [s[a:b] for a, b in enc["offset_mapping"]]
    toks = {"complete_prompt": pct(ntp), "canonical_solution": pct(nts), "test": pct(ntt), "dot_call_pieces": pieces}
    stats = {"data_card": card, "groups": {"n_groups": len(groups), "size_histogram": dict(sorted(sizes.items())),
                                           "largest": sorted(groups, key=len, reverse=True)[:5], "n_pairs_ge_threshold": len(pairs),
                                           "dev_groups": len(dev_groups), "dev_multi_task_groups": sum(len(groups[g]) > 1 for g in dev_groups)},
             "split": {"n_dev": len(dev), "n_heldout": len(held), "first_50_groups": len({gid[t] for t in dev_order[:50]})},
             "call_coverage": coverage, "tokens": toks}
    (out / "stage_a_static.json").write_text(json.dumps(stats, indent=1))
    h = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (sp / "BUILD.txt").write_text(f"built by scripts/dt005/bcb/stage_a_static.py sha256 {h}\nraw {args.raw} sha256 "
                                  f"{hashlib.sha256(Path(args.raw).read_bytes()).hexdigest()}\nseed {SEED} n_dev {N_DEV} dup_threshold {DUP_THRESHOLD}\n")
    (sp / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((sp / f).read_bytes()).hexdigest()}  {f}\n" for f in ("split.json", "groups.json", "BUILD.txt")))
    print(json.dumps({k: v for k, v in stats.items() if k != "call_coverage"}, indent=1)[:6000])
    print(json.dumps({k: v for k, v in coverage.items() if k != "top_qualified"}, indent=1)); print("top qualified:", coverage["top_qualified"][:40])
    print("script sha256", h)


if __name__ == "__main__":
    main()
