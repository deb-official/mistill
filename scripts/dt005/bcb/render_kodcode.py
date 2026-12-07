#!/usr/bin/env python3
"""DT-005 programming pilot (record §6.5, work package 2): render the KodCode-V1 TRAINING items in the BigCodeBench prompt shape, as
declared before any teacher output on KodCode. Source: HF KodCode/KodCode-V1 revision 97d81f0695ddd7c5c02bfe16436db9a17a4a21e5 (CC BY-NC
4.0; noncommercial research use with attribution, the author's §7.8), the library-centric subsets.

Eligible (outcome-independent; nothing generated is read): subset Package or Docs, style "instruct" (the task described in prose -- the
"complete" style often carries partial code that prescribes the calls); the tests import exactly one name from `solution`; the
reference solution parses and defines that name as a top-level function, which `test_info` declares; the solution makes >= 1
module-qualified call that resolves in the BigCodeBench API inventory (the adapter's own import_maps / code_calls), so the events come
from the same adapter and inventory as the evaluation; the question's TF-IDF cosine to every BigCodeBench task < 0.5 (training_source.py's
representation, here the max over BigCodeBench tasks per item); the rendered prompt <= 2,048 Qwen3 tokens. Order: random.Random(20261029) over the eligible question ids sorted;
--offset / --n take a contiguous slice (the throughput smoke takes [0:100], the training set [0:N] including it).

Prompt (the BigCodeBench `complete_prompt` shape, then the adapter's instruction v1 through bcb.build_prompt): the solution's top-level
import lines in order, a blank line, the declared signature, and a docstring holding the question text verbatim (indented; a
triple quote inside it becomes ''' ). Layout as render_bcb.py: <out>/manifest.jsonl (split "train"), <out>/<id>/prompt.txt,
api_inventory.json + api_kinds.json (copied), RENDER.json, ELIGIBLE.json (the counts at each rule).

  python scripts/dt005/bcb/render_kodcode.py --bcb $D/data/bigcodebench --tok $D/models/Qwen3-14B --offset 0 --n 100 \
      --out $D/data/bigcodebench/kodcode/smoke
"""
import argparse, ast, glob, hashlib, json, math, random, re, shutil, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from mistill.tasks import bigcodebench as bcb   # noqa: E402

SEED, MAX_COS, MAX_PROMPT = 20261029, 0.5, 2048
_WORD = re.compile(r"[a-z][a-z0-9_]+")                                   # training_source.py's word pattern
REVISION = "97d81f0695ddd7c5c02bfe16436db9a17a4a21e5"


def imported_names(test):
    names = []
    for x in re.findall(r"^\s*from\s+solution\s+import\s+(.+)$", test, re.M):
        names += [n.strip() for n in x.strip("() \\").split(",") if n.strip()]
    return set(names)


def import_lines(solution, tree):
    lines = solution.splitlines()
    out = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out.append("\n".join(lines[n.lineno - 1:n.end_lineno]))
    return out


def complete_prompt(imports, declaration, question):
    q = question.strip("\n").replace('"""', "'''")
    body = "\n".join(("    " + l) if l.strip() else "" for l in q.splitlines())
    return ("\n".join(imports) + "\n\n" if imports else "") + declaration.rstrip() + '\n    """\n' + body + '\n    """\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcb", required=True); ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from transformers import AutoTokenizer
    B, out = Path(args.bcb), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    src = B / "train_sources" / "kodcode_v1"
    assert REVISION in (src / "SOURCE.txt").read_text(), "KodCode revision differs from the declared one"
    inv = bcb.ApiInventory.from_file(B / "api_inventory.json")
    cols = ["style", "subset", "question_id", "question", "solution", "test", "test_info"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(str(src / "train-*.parquet")))])
    c, keep = Counter(), []
    for r in df.itertuples():
        if r.subset not in ("Package", "Docs"):
            continue
        c["library_subsets"] += 1
        if r.style != "instruct":
            continue
        c["instruct"] += 1
        names = imported_names(r.test)
        if len(names) != 1:
            continue
        name = next(iter(names)); c["one_import"] += 1
        try:
            tree = ast.parse(r.solution)
        except SyntaxError:
            continue
        if name not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}:
            continue
        info = [t for t in (list(r.test_info) if r.test_info is not None else []) if t.get("function_name") == name]
        if len(info) != 1 or not (info[0].get("function_declaration") or "").startswith("def "):
            continue
        c["one_toplevel_declared_fn"] += 1
        mods, nm = bcb.import_maps(r.solution, inv)
        calls, _ = bcb.code_calls(r.solution, mods, nm, inv)
        if not calls:
            continue
        c["inventory_call"] += 1
        keep.append({"qid": r.question_id, "subset": r.subset, "question": r.question, "imports": import_lines(r.solution, tree),
                     "declaration": info[0]["function_declaration"], "n_inv_calls": len(calls)})
    # overlap with BigCodeBench in training_source.py's representation (Stage A): the BigCodeBench doc_struct description vs the KodCode
    # question, words [a-z][a-z0-9_]+, vocabulary = words in >= 2 documents of BigCodeBench + every library-subset question, weight
    # (1 + log tf) * (log((1 + n) / (1 + df)) + 1), L2-normalised; here the max over BigCodeBench tasks per KodCode item
    bcbdf = pd.read_parquet(B / "raw" / "v0.1.4.parquet")
    btxt = [" ".join(json.loads(d).get("description", [])) for d in bcbdf["doc_struct"]]
    lib_q = list(df.loc[df["subset"].isin(["Package", "Docs"]), "question"])
    docs = [Counter(_WORD.findall(t.lower())) for t in btxt + lib_q]
    dfc = Counter(w for d in docs for w in d)
    n_docs = len(docs)
    vocab = {w: i for i, w in enumerate(w for w, k in dfc.items() if k >= 2)}
    idf = np.array([math.log((1 + n_docs) / (1 + dfc[w])) + 1 for w in vocab])

    def mat(counters):
        rows, cols_, vals = [], [], []
        for r_, d in enumerate(counters):
            for w, k in d.items():
                if w in vocab:
                    rows.append(r_); cols_.append(vocab[w]); vals.append((1 + math.log(k)) * idf[vocab[w]])
        m = sp.csr_matrix((vals, (rows, cols_)), shape=(len(counters), len(vocab)))
        z = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel()); z[z == 0] = 1.0
        return sp.diags(1 / z) @ m
    Bm = mat(docs[:len(btxt)])
    Km = mat([Counter(_WORD.findall(k["question"].lower())) for k in keep])
    mx = np.asarray((Km @ Bm.T).max(axis=1).todense()).ravel()
    kept = []
    for k, m in zip(keep, mx):
        if m < MAX_COS:
            k["max_cos_bcb"] = round(float(m), 3); kept.append(k)
    c["below_max_cos"] = len(kept)
    tok = AutoTokenizer.from_pretrained(args.tok)
    order = sorted(kept, key=lambda k: k["qid"])
    random.Random(SEED).shuffle(order)
    man, stats, pos = [], [], 0
    for k in order:
        if len(man) >= args.n:
            break
        prompt, _ = bcb.build_prompt({"complete_prompt": complete_prompt(k["imports"], k["declaration"], k["question"])})
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        n_tok = len(tok(chat, add_special_tokens=False).input_ids)
        if n_tok > MAX_PROMPT:
            c["over_prompt_cap_seen"] += 1; continue
        pos += 1
        if pos <= args.offset:
            continue
        ex = "kc_" + re.sub(r"[^A-Za-z0-9_]", "_", k["qid"])
        (out / ex).mkdir(exist_ok=True); (out / ex / "prompt.txt").write_text(prompt)
        man.append({"example_id": ex, "split": "train", "set": out.name, "gold": {"task_id": k["qid"]}, "source_id": f"KodCode/{k['qid']}",
                    "subset": k["subset"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "max_cos_bcb": k["max_cos_bcb"]})
        stats.append({"example_id": ex, "n_prompt_tokens": n_tok, "n_inv_calls": k["n_inv_calls"]})
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    for f in ("api_inventory.json", "api_kinds.json"):
        shutil.copy(B / f, out / f)
    pt = sorted(s["n_prompt_tokens"] for s in stats)
    summ = {"task": "bigcodebench (KodCode training items)", "revision": REVISION, "seed": SEED, "offset": args.offset, "n": len(man),
            "eligible": dict(c), "subsets": dict(Counter(m["subset"] for m in man)), "prompt_tokens_p50": pt[len(pt) // 2] if pt else None,
            "prompt_tokens_max": pt[-1] if pt else None, "prompt_version": bcb.PROMPT_VERSION, "per_example": stats}
    (out / "RENDER.json").write_text(json.dumps(summ, indent=1))
    (out / "ELIGIBLE.json").write_text(json.dumps({"counts": dict(c), "order_head": [k["qid"] for k in order[:5]]}, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_example"}, indent=1))


if __name__ == "__main__":
    main()
