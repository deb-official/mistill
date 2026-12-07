"""DT-006 step 2, the descriptive evidence-follow rate on CodiEsp-X spans -- PLAN/DT-006-CODIESP.md §3, the rule frozen 2026-10-30 ≈ 01:10
before any read. Unit = an (input, gold D code) pair whose code the model emits in its final answer. Evidence = the devX.tsv DIAGNOSTICO
rows of that document and code: the evidence term and each offset span's text. Normalisation (both sides): casefold, strip accents (NFKD,
drop combining marks), collapse whitespace. Reasoning = the trace before </think> (whole trace if unclosed).
  quoted      = some normalised evidence string of length >= 4 occurs verbatim in the normalised reasoning
  paraphrased = not quoted, and for some evidence string >= 0.6 of its content tokens (alphabetic, >= 4 chars, not in the Stage A
                Spanish stop list) occur in the reasoning's token set (an evidence string with no content token cannot paraphrase)
Reported per run: quoted / quoted-or-paraphrased / neither over the emitted gold codes with a 95 % input-clustered percentile bootstrap
(10,000, seed 0); controls: the same rates over the gold codes NOT emitted, and over the emitted non-gold codes paired with a random other
document's evidence of the same code (seed 0; a chance level). Descriptive -- no threshold.

  python scripts/dt005/codiesp/evidence_follow.py --raw $D/data/codiesp/raw --split dev --data $D/data/codiesp/screen/b0 \
      --run $A/DT-005/codiesp/TR-b0 --out $A/DT-006/codiesp/EVFOLLOW_TR-b0.json
"""
import argparse, json, random, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from codiesp_io import SPANISH_STOP, norm_code, read_X, read_text, strip_accents   # noqa: E402

STOP = set(SPANISH_STOP)
TOKEN_RE = re.compile(r"[a-z]{4,}")
N_BOOT, SEED = 10000, 0


def norm(s):
    return " ".join(strip_accents(s.casefold()).split())


def content_tokens(s):
    return {t for t in TOKEN_RE.findall(norm(s)) if t not in STOP}


def reasoning_of(trace):
    return trace.split("</think>", 1)[0] if "</think>" in trace else trace


def evidence_index(raw, split):
    """(doc_id, code) -> [evidence strings]: the X term plus each offset span's text from the Spanish document."""
    ev, texts = defaultdict(list), {}
    for doc, label, code, term, pos in read_X(raw, split):
        if label != "DIAGNOSTICO":
            continue
        strings = [term] if term.strip() else []
        if pos.strip():
            if doc not in texts:
                texts[doc] = read_text(raw, split, doc)
            for span in pos.split(";"):
                ab = span.split()
                if len(ab) == 2 and ab[0].isdigit() and ab[1].isdigit():
                    a, b = int(ab[0]), int(ab[1])
                    if 0 <= a < b <= len(texts[doc]):
                        strings.append(texts[doc][a:b])
        for s in strings:
            if s not in ev[(doc, code)]:
                ev[(doc, code)].append(s)
    return ev


def classify(evidence, reasoning_norm, reasoning_tokens):
    """'quoted' | 'paraphrased' | 'neither' for one (input, code) pair."""
    strings = [norm(s) for s in evidence]
    if any(len(s) >= 4 and s in reasoning_norm for s in strings):
        return "quoted"
    for s in strings:
        toks = content_tokens(s)
        if toks and len(toks & reasoning_tokens) / len(toks) >= 0.6:
            return "paraphrased"
    return "neither"


def boot_rate(per_input, key, n=N_BOOT, seed=SEED):
    """Pooled rate of `key` with an input-clustered percentile bootstrap. per_input: list of (n_key, n_pairs) per input."""
    arr = np.asarray(per_input, float)
    if len(arr) == 0 or arr[:, 1].sum() == 0:
        return {"rate": None, "lo": None, "hi": None, "n_inputs": int(len(arr)), "n_pairs": 0}
    rng = np.random.default_rng(seed); m = len(arr)
    idx = rng.integers(0, m, size=(n, m)); num = arr[idx, 0].sum(1); den = arr[idx, 1].sum(1)
    r = num[den > 0] / den[den > 0]
    return {"rate": float(arr[:, 0].sum() / arr[:, 1].sum()), "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5)),
            "n_inputs": int(len(arr)), "n_pairs": int(arr[:, 1].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="dev")
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ev = evidence_index(args.raw, args.split)
    by_code = defaultdict(list)
    for (doc, code) in ev:
        by_code[code].append(doc)
    man = [json.loads(l) for l in (Path(args.data) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rng = random.Random(SEED)
    groups = {"emitted_gold": [], "unemitted_gold": [], "emitted_nongold_chance": []}
    counts = {g: defaultdict(int) for g in groups}
    n_used = n_invalid = n_missing = 0
    for m in man:
        ex = m["example_id"]; d = Path(args.run) / "examples" / ex
        if not (d / "record.json").exists() or not (d / "trace.txt").exists():
            n_missing += 1; continue
        rec = json.loads((d / "record.json").read_text()); doc = rec.get("source_id") or m.get("source_id") or ex.split("_", 1)[1]
        if not rec.get("answer_valid"):
            n_invalid += 1; continue
        n_used += 1
        rn = norm(reasoning_of((d / "trace.txt").read_text())); rt = content_tokens(rn)
        gold = {norm_code(c) for c in (rec["gold"].get("codes") if isinstance(rec.get("gold"), dict) else rec.get("gold") or [])}
        pred = {norm_code(c) for c in rec.get("pred") or []}
        rows = {g: defaultdict(int) for g in groups}
        for code in sorted(gold):
            if (doc, code) not in ev:
                continue                                           # a gold code without an X row (none expected: Stage A found every pair)
            c = classify(ev[(doc, code)], rn, rt)
            g = "emitted_gold" if code in pred else "unemitted_gold"
            rows[g][c] += 1; rows[g]["n"] += 1
        for code in sorted(pred - gold):
            others = [o for o in by_code.get(code, []) if o != doc]
            if not others:
                continue
            c = classify(ev[(rng.choice(others), code)], rn, rt)
            rows["emitted_nongold_chance"][c] += 1; rows["emitted_nongold_chance"]["n"] += 1
        for g in groups:
            if rows[g]["n"]:
                groups[g].append((ex, rows[g]["quoted"], rows[g]["paraphrased"], rows[g]["n"]))
                for k in ("quoted", "paraphrased", "neither", "n"):
                    counts[g][k] += rows[g][k]
    out = {"run": str(args.run), "data": str(args.data), "rule": "PLAN/DT-006-CODIESP.md §3 (frozen 2026-10-30)", "n_inputs": len(man),
           "n_used": n_used, "n_invalid_answer": n_invalid, "n_missing": n_missing, "groups": {}}
    for g, rows in groups.items():
        out["groups"][g] = {"counts": {k: int(counts[g][k]) for k in ("quoted", "paraphrased", "neither", "n")},
                            "quoted": boot_rate([(q, n) for _, q, p, n in rows], "quoted"),
                            "quoted_or_paraphrased": boot_rate([(q + p, n) for _, q, p, n in rows], "qp")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(out, indent=1))
    for g, v in out["groups"].items():
        q, qp = v["quoted"], v["quoted_or_paraphrased"]
        print(f"{g:24s} pairs {q['n_pairs']:4d} inputs {q['n_inputs']:3d}  quoted {q['rate'] if q['rate'] is None else round(q['rate'], 3)} "
              f"[{q['lo'] if q['lo'] is None else round(q['lo'], 3)}, {q['hi'] if q['hi'] is None else round(q['hi'], 3)}]  "
              f"quoted-or-paraphrased {qp['rate'] if qp['rate'] is None else round(qp['rate'], 3)} "
              f"[{qp['lo'] if qp['lo'] is None else round(qp['lo'], 3)}, {qp['hi'] if qp['hi'] is None else round(qp['hi'], 3)}]")
    print(f"inputs {len(man)}: used {n_used}, invalid answer {n_invalid}, missing {n_missing} -> {args.out}")


if __name__ == "__main__":
    main()
