"""DT-005 screen, Stage A (Wikipedia): gold-free dense retrieval over all 312,330 labels for the screen carve (screen_v1).

gte-large (mean pooling, no prefixes; the RT-002 choice) over two DECLARED label representations -- `title` (no feature
access) and `trnlead` (title + the 240-char lead of the label's article only when that article is a TRAIN instance; the
inductive replacement of RT-002's transductive `hybrid`) -- and the query text `<title>. <first 2,000 chars of content>` as in
RT-002. The query article's own title is removed from its ranking before anything is counted (an article is never its own
See also in test; a retriever that ranks it first would inflate nothing but would waste a slot). Recall@K on `ret_val` picks
the representation and K by the rule written in the screen record; the frozen top-K_MAX lists for both sets are written with
scores. No gold link is used for anything but scoring.

  python scripts/dt005/wiki/wiki_screen_retrieval.py --data $D/data/wikiseealso/screen_v1 --encoder $D/models/encoders/gte-large
"""
import argparse, gzip, json, time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

KS = (20, 50, 100, 150, 200, 300, 500, 1000)
K_MAX = 1000
QUERY_CHARS = 2000


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def read_gz(p):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


@torch.no_grad()
def embed(model, tok, texts, batch, max_len):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
        h = model(**enc).last_hidden_state
        m = enc.attention_mask.unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp_min(1e-6)
        out.append(torch.nn.functional.normalize(v.float(), dim=-1).half())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--encoder", required=True)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    data = Path(args.data)
    labels = read_gz(data / "labels_trnlead.jsonl.gz")
    reps = {"title": [l["title"] for l in labels], "trnlead": [f"{l['title']}. {l['lead']}" if l["lead"] else l["title"] for l in labels]}
    idx_of_title = {}
    for l in labels:
        idx_of_title.setdefault(l["title"], l["idx"])
    sets = {s: read_gz(data / f"queries_{s}.jsonl.gz") for s in ("ret_val", "screen_pool")}
    tok = AutoTokenizer.from_pretrained(args.encoder)
    model = AutoModel.from_pretrained(args.encoder, dtype=torch.float16).to("cuda").eval()
    qe = {s: embed(model, tok, [f"{q['title']}. {' '.join(q['content'][:QUERY_CHARS].split())}" for q in qs], 64, 512) for s, qs in sets.items()}
    res = {"encoder": str(args.encoder), "query_chars": QUERY_CHARS, "ks": KS, "k_max": K_MAX, "reps": {}}
    for rep, texts in reps.items():
        t0 = time.time()
        le = embed(model, tok, texts, args.batch, 128 if rep == "trnlead" else 32)
        log(f"{rep}: {len(texts):,} labels embedded in {time.time() - t0:.0f}s")
        row = {}
        for s, qs in sets.items():
            ranked_all = []
            for i in range(0, len(qs), 128):
                sim = qe[s][i:i + 128].float() @ le.float().T
                for r, q in enumerate(qs[i:i + 128]):
                    own = idx_of_title.get(q["title"])
                    if own is not None:
                        sim[r, own] = -1e4                                      # never the article itself
                top = sim.topk(K_MAX, dim=-1)
                for r in range(top.indices.shape[0]):
                    ranked_all.append(list(zip(top.indices[r].tolist(), [round(x, 4) for x in top.values[r].tolist()])))
            rec = {k: [] for k in KS}; full = {k: 0 for k in KS}
            for q, rk in zip(qs, ranked_all):
                g = set(q["gold_ind"]) - ({idx_of_title.get(q["title"])} - {None})
                if not g:
                    continue
                ids = [i for i, _ in rk]
                for k in KS:
                    got = len(g & set(ids[:k])); rec[k].append(got / len(g)); full[k] += int(got == len(g))
            row[s] = {"n": len(rec[KS[0]]), "recall": {f"@{k}": round(sum(v) / len(v), 4) for k, v in rec.items()},
                      "fully_covered": {f"@{k}": round(full[k] / len(rec[KS[0]]), 4) for k in KS}}
            with gzip.open(data / f"retrieval_{rep}_{s}_top{K_MAX}.jsonl.gz", "wt", encoding="utf-8") as fh:
                for q, rk in zip(qs, ranked_all):
                    fh.write(json.dumps({"uid": q["uid"], "ranked": rk}) + "\n")
            log(f"  {rep}/{s}: " + " ".join(f"R{k}={row[s]['recall'][f'@{k}']:.3f}" for k in KS))
        res["reps"][rep] = row
        del le; torch.cuda.empty_cache()
    (data / "retrieval_results.json").write_text(json.dumps(res, indent=2))
    print("WIKI_RETRIEVAL_DONE")


if __name__ == "__main__":
    main()
