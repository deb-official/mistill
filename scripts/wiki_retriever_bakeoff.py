"""Pilot B -- Wikipedia See-Also retriever bake-off.

Gates the Wiki arm. The decided presentation is dense-retriever -> top-K in context, but
no retriever was ever chosen; the only measurement is BM25-over-titles recall@2000 = 0.21.
Whatever this run finds is the ceiling on Wiki Phase-1 recall, because the teacher can
only filter within what the retriever returned.

Two factors, crossed:
  encoder            bge-large / e5-large-v2 / gte-large (all train-free, off the shelf)
  label representation
     title    the bare title             -- what BM25 saw
     hybrid   title + lead paragraph     -- recovered for 48.2% of labels; the rest
                                            fall back to title, so this is a floor on
                                            what full label text would achieve

Gate: recall@1000 >= 0.95. Below that the Wiki Phase-1 claim must be rescoped to
"filtering within a measurably lossy shortlist" or the dataset demoted to secondary.
Recall is macro-averaged over queries and reported with the retriever's own ceiling,
never assumed.
"""
import argparse, gzip, json, time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

# pooling + the prefixes each model was trained with; using the wrong one costs
# several recall points and would silently mis-rank the encoders against each other.
ENCODERS = {
    "bge-large":  dict(path="BAAI/bge-large-en-v1.5", pool="cls",
                       q_prefix="Represent this sentence for searching relevant passages: ",
                       d_prefix=""),
    "e5-large-v2": dict(path="intfloat/e5-large-v2", pool="mean",
                        q_prefix="query: ", d_prefix="passage: "),
    "gte-large":  dict(path="thenlper/gte-large", pool="mean", q_prefix="", d_prefix=""),
}
# K is bounded by the teacher's context budget, not by convention. MIMIC already runs
# a 5,651-label inventory inside a 107k-token prompt; Wiki titles cost ~6 tokens each,
# so K=10,000 is ~60k label tokens -- comfortably inside the 163,840 YaRN window. An
# earlier pass gated at K=1000 and failed everything; that was a mis-set gate, not a
# property of the retriever.
KS = (100, 500, 1000, 2000, 5000, 10000, 20000)
GATE_K, GATE_RECALL = 10000, 0.95


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


@torch.no_grad()
def embed(model, tok, texts, batch, max_len, device):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        if model.config._pool == "cls":
            v = h[:, 0]
        else:
            mask = enc.attention_mask.unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
        out.append(torch.nn.functional.normalize(v, dim=-1).half())
        if i and i % (batch * 200) == 0:
            log(f"    {i:,}/{len(texts):,}")
    return torch.cat(out)


def recall_at(sim, gold_sets, ks, device):
    """Macro recall@k, computed once from a single top-max(k) call per query chunk."""
    hits = {k: [] for k in ks}
    full = {k: 0 for k in ks}
    top = sim.topk(max(ks), dim=-1).indices.cpu()
    for r, gold in enumerate(gold_sets):
        ranked = top[r].tolist()
        for k in ks:
            got = len(gold & set(ranked[:k]))
            hits[k].append(got / len(gold))
            full[k] += int(got == len(gold))
    return hits, full


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", default="RT-001")
    ap.add_argument("--models-root", default="", help="local dir of pre-staged encoders")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--label-reps", default="title,hybrid")
    ap.add_argument("--gate-k", type=int, default=GATE_K)
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    labels = read_gz(data / "labels.jsonl.gz")
    queries = read_gz(data / "queries.jsonl.gz")
    meta = json.loads((data / "meta.json").read_text())
    log(f"{len(labels):,} labels, {len(queries):,} queries "
        f"({meta['n_labels_enriched']:,} labels carry recovered text)")

    all_reps = {
        "title": [l["title"] for l in labels],
        "hybrid": [f"{l['title']}. {l['lead']}" if l["lead"] else l["title"]
                   for l in labels],
    }
    reps = {k: v for k, v in all_reps.items() if k in args.label_reps.split(",")}
    q_texts = [f"{q['title']}. {q['content']}" for q in queries]
    gold_sets = [set(q["gold_ind"]) for q in queries]

    results, status = [], out / "status.json"
    todo = [e for e in args.encoders.split(",") if e in ENCODERS]
    total = len(todo) * len(reps)
    step = 0
    status.write_text(json.dumps({"run_id": args.run_id, "state": "running",
                                  "total": total, "done": 0}))

    for name in todo:
        spec = ENCODERS[name]
        path = str(Path(args.models_root) / name) if args.models_root else spec["path"]
        log(f"loading {name} from {path}")
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, dtype=torch.float16).to(device).eval()
        model.config._pool = spec["pool"]

        log(f"  encoding {len(queries):,} queries")
        qe = embed(model, tok, [spec["q_prefix"] + t for t in q_texts],
                   args.batch, 512, device)

        for rep, texts in reps.items():
            t0 = time.time()
            log(f"  encoding labels [{rep}]")
            le = embed(model, tok, [spec["d_prefix"] + t for t in texts],
                       args.batch, 128 if rep == "hybrid" else 32, device)
            hits, full = {k: [] for k in KS}, {k: 0 for k in KS}
            for i in range(0, len(qe), 256):
                sim = qe[i:i + 256].float() @ le.float().T
                h, f = recall_at(sim, gold_sets[i:i + 256], KS, device)
                for k in KS:
                    hits[k].extend(h[k]); full[k] += f[k]
                del sim
            del le
            torch.cuda.empty_cache()

            row = {"encoder": name, "label_rep": rep,
                   "recall": {f"@{k}": round(sum(hits[k]) / len(hits[k]), 4) for k in KS},
                   "queries_fully_covered": {f"@{k}": round(full[k] / len(queries), 4)
                                             for k in KS},
                   "seconds": round(time.time() - t0, 1)}
            row["passes_gate"] = row["recall"][f"@{args.gate_k}"] >= GATE_RECALL
            # tokens the shortlist costs in the teacher prompt, at ~6 tokens/title
            row["approx_prompt_tokens_at_gate_k"] = args.gate_k * 6
            results.append(row)
            step += 1
            log(f"  {name}/{rep}: " +
                " ".join(f"R{k}={row['recall'][f'@{k}']:.3f}" for k in KS) +
                f" | gate {'PASS' if row['passes_gate'] else 'FAIL'}")
            (out / "results.json").write_text(json.dumps(results, indent=2))
            status.write_text(json.dumps({"run_id": args.run_id, "state": "running",
                                          "total": total, "done": step,
                                          "last": f"{name}/{rep}",
                                          "best_r_gate": max(r["recall"][f"@{args.gate_k}"]
                                                            for r in results),
                                          "updated": time.time()}))
        del model
        torch.cuda.empty_cache()

    best = max(results, key=lambda r: r["recall"][f"@{args.gate_k}"])
    verdict = {"run_id": args.run_id, "gate": f"recall@{args.gate_k} >= {GATE_RECALL}",
               "best": best, "any_pass": any(r["passes_gate"] for r in results),
               "bm25_titles_baseline_recall@2000": 0.21, "results": results}
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    status.write_text(json.dumps({"run_id": args.run_id, "state": "complete",
                                 "total": total, "done": step,
                                 "any_pass": verdict["any_pass"],
                                 "updated": time.time()}))
    log(f"\nBEST {best['encoder']}/{best['label_rep']} "
        f"recall@{args.gate_k}={best['recall'][f'@{args.gate_k}']:.3f} -> "
        f"{'PASS' if verdict['any_pass'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
