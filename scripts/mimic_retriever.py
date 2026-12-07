"""RT-003 -- first-stage retrieval for the MIMIC shortlist arm: train, bake off, and serve.

Why this exists. Distillation runs on a retrieved shortlist (~500 codes, ~8k tokens) instead
of the 107k-token full inventory. Retriever recall@K is then a hard ceiling every arm shares,
so it has to be measured, and the zero-shot measurement already on record is not good enough:
TR-005d (gte-large, note chunks vs code descriptions, max over chunks) gives recall@500 = 0.48
on TR-005c's notes. The Wiki bake-off (RT-001/002) found the same for off-the-shelf encoders.

Arms, all over the same 5,651-code inventory:

  dense     gte-large zero-shot: max over note chunks of cos(chunk, "code. description")  (TR-005d)
  bm25      lexical: BM25 over the descriptions, the note's terms as the query
  linear    SUPERVISED first stage, the standard one in extreme multi-label classification:
            a multi-label linear head over frozen note features (max-pool ++ mean-pool of the
            chunk embeddings), trained with BCE on the MIMIC-IV *train* split. The corpus this
            serves is drawn from the *test* split only, so nothing leaks into it.
  fusions   reciprocal-rank fusion of the above

and, for every arm, CATEGORY COMPLETION: every inventory sibling (same 3-character category)
of a retrieved code is added to the shortlist. Phase 2 of the mechanism is a within-category
contrast, so the near-miss structure has to survive retrieval; completion is a deterministic
function of the retrieved set and is applied identically at train and test.

Recall is reported at the code level, at the category level, and after completion, macro
(mean over notes) and micro (pooled), at K in K_SWEEP. Nothing here decides K; the plan's rule
(smallest K with completed code recall >= 0.9, else 500 disclosed) is applied by the reader.

Modes:
  train    embed the train split, fit the head, save the retriever directory
  bakeoff  recall tables for every arm on an evaluation set (manifest + note text)
Serving (building shortlist prompts) lives in build_mimic_shortlist_set.py, which imports
`Retriever` from here.

No scikit-learn / rank_bm25: the head is one torch Linear, BM25 is scipy sparse -- the pinned
cluster environment stays as it is.
"""
from __future__ import annotations

import argparse, json, math, random, re, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.prompts import INSTRUCTION, NOTE_MARK  # noqa: E402

CHUNK_CHARS, CHUNK_STRIDE = 1600, 1200      # ~400-token windows, 25% overlap (TR-005d)
K_SWEEP = (100, 200, 300, 500, 750, 1000, 2000)
CATEGORY_LEN = 3
DX_MARKER = "discharge diagnosis"
RRF_K = 60
ARMS = ("dense", "bm25", "linear", "dense+bm25", "linear+dense", "linear+bm25", "linear+dense+bm25")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def strip_dx(text: str) -> tuple[str, bool]:
    """Byte-identical to build_mimic_trace_set_v2.strip_dx (duplicated on purpose: that
    module imports pandas and simple_icd_10_cm, which the cluster env does not carry)."""
    cut = text.lower().find(DX_MARKER)
    return (text[:cut].rstrip(), True) if cut != -1 else (text, False)


def chunks(text):
    return [text[i:i + CHUNK_CHARS]
            for i in range(0, max(len(text) - CHUNK_CHARS, 0) + 1, CHUNK_STRIDE)] or [text]


def read_note(example_dir: Path) -> str:
    """The note of an example: `note.txt` if the set carries it, else cut out of the
    full-inventory prompt exactly as TR-005d did."""
    if (example_dir / "note.txt").exists():
        return (example_dir / "note.txt").read_text()
    prompt = (example_dir / "prompt.txt").read_text()
    return prompt.split(NOTE_MARK, 1)[1].rsplit("\n\n" + INSTRUCTION, 1)[0]


# ------------------------------------------------------------------------- encoder
class Encoder:
    def __init__(self, path, device):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, texts, batch=256, max_len=512):
        out = []
        for i in range(0, len(texts), batch):
            e = self.tok(texts[i:i + batch], padding=True, truncation=True,
                         max_length=max_len, return_tensors="pt").to(self.device)
            h = self.model(**e).last_hidden_state
            m = e.attention_mask.unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp_min(1e-6)            # gte-large: mean pooling
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).half())
        return torch.cat(out) if out else torch.zeros(0, self.model.config.hidden_size, dtype=torch.float16, device=self.device)

    def note_chunk_embeddings(self, notes, batch=256):
        """Embeddings of every chunk of every note, plus the note index of each chunk."""
        texts, owner = [], []
        for i, n in enumerate(notes):
            cs = chunks(n)
            texts += cs
            owner += [i] * len(cs)
        return self.embed(texts, batch=batch), torch.tensor(owner, device=self.device)


def pool_features(cemb, owner, n_notes):
    """Per-note feature = [max-pool ; mean-pool] over its chunk embeddings (2 x d)."""
    d = cemb.shape[1]
    mx = torch.full((n_notes, d), -1.0, dtype=torch.float32, device=cemb.device)
    mx.scatter_reduce_(0, owner[:, None].expand(-1, d), cemb.float(), reduce="amax", include_self=True)
    sm = torch.zeros(n_notes, d, dtype=torch.float32, device=cemb.device)
    sm.index_add_(0, owner, cemb.float())
    cnt = torch.zeros(n_notes, dtype=torch.float32, device=cemb.device).index_add_(0, owner, torch.ones_like(owner, dtype=torch.float32))
    return torch.cat([mx, sm / cnt.clamp_min(1)[:, None]], 1).half()


# ------------------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 over the code descriptions; the note's unique terms are the query."""

    def __init__(self, docs, k1=1.2, b=0.75):
        from scipy import sparse
        self.k1, self.b = k1, b
        vocab = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(len(docs))
        for i, d in enumerate(docs):
            tf = defaultdict(int)
            for t in TOKEN_RE.findall(d.lower()):
                tf[t] += 1
            lens[i] = sum(tf.values())
            for t, c in tf.items():
                j = vocab.setdefault(t, len(vocab))
                rows.append(i); cols.append(j); vals.append(c)
        self.vocab = vocab
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)), dtype=np.float32)
        df = np.asarray((tf > 0).sum(0)).ravel()
        n = len(docs)
        self.idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        avg = lens.mean() if len(lens) else 1.0
        norm = self.k1 * (1 - self.b + self.b * lens / avg)
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row])
        self.w = sparse.csr_matrix((w * self.idf[tf.col], (tf.row, tf.col)), shape=tf.shape, dtype=np.float32)

    def scores(self, note):
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for t in set(TOKEN_RE.findall(note.lower())):
            j = self.vocab.get(t)
            if j is not None:
                q[j] = 1.0
        return np.asarray(self.w @ q).ravel()

    def state(self):
        return {"vocab": self.vocab, "k1": self.k1, "b": self.b}


# ------------------------------------------------------------------------- head
def train_head(X, Y_idx, n_codes, epochs=40, lr=2e-3, wd=1e-5, batch=1024, seed=0, dev_frac=0.05, device="cuda", log_fn=log):
    """Multi-label logistic regression on frozen features. Returns (head, dev_report)."""
    g = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    perm = torch.randperm(n, generator=g)
    n_dev = max(int(n * dev_frac), 1)
    dev, tr = perm[:n_dev], perm[n_dev:]
    head = torch.nn.Linear(X.shape[1], n_codes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(len(tr) / batch))
    Xd = X.to(device)

    def dense_targets(idx):
        t = torch.zeros(len(idx), n_codes, device=device)
        for r, i in enumerate(idx.tolist()):
            if len(Y_idx[i]):
                t[r, Y_idx[i]] = 1.0
        return t

    def dev_recall(k=500):
        head.eval()
        with torch.no_grad():
            hit = tot = 0
            for s in range(0, len(dev), 2048):
                idx = dev[s:s + 2048]
                top = head(Xd[idx].float()).topk(min(k, n_codes), dim=1).indices.cpu()
                for r, i in enumerate(idx.tolist()):
                    gold = set(Y_idx[i]); tot += len(gold)
                    hit += len(gold & set(top[r].tolist()))
        head.train()
        return hit / max(tot, 1)

    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        order = tr[torch.randperm(len(tr), generator=g)]
        tot_loss = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            logits = head(Xd[idx].float())
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, dense_targets(idx))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot_loss += loss.item() * len(idx)
        r = dev_recall()
        hist.append({"epoch": ep + 1, "loss": tot_loss / len(tr), "dev_recall@500": r})
        if r > best:
            best, best_state = r, {k: v.detach().clone() for k, v in head.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            log_fn(f"  epoch {ep + 1:3d} loss {tot_loss / len(tr):.4f} dev recall@500 {r:.4f}")
    head.load_state_dict(best_state)
    return head, {"n_train": int(len(tr)), "n_dev": int(len(dev)), "best_dev_recall@500": best, "history": hist}


# ------------------------------------------------------------------------- retriever
class Retriever:
    """Every arm behind one `rank(note) -> {arm: ranked code indices}` call.

    Loads from a retriever directory written by `train`: codes.json (label order = the
    inventory order), desc_emb.pt, head.pt, bm25.json, meta.json."""

    def __init__(self, rdir: Path, encoder_path=None, device="cuda"):
        self.dir = Path(rdir)
        meta = json.loads((self.dir / "meta.json").read_text())
        self.inventory = json.loads((self.dir / "codes.json").read_text())      # [[code, desc], ...]
        self.codes = [c for c, _ in self.inventory]
        self.index = {c: i for i, c in enumerate(self.codes)}
        self.device = device
        self.encoder = Encoder(encoder_path or meta["encoder"], device)
        self.desc_emb = torch.load(self.dir / "desc_emb.pt", map_location=device)
        self.head = torch.nn.Linear(meta["feat_dim"], len(self.codes)).to(device)
        self.head.load_state_dict(torch.load(self.dir / "head.pt", map_location=device))
        self.head.eval()
        self.bm25 = BM25([f"{c} {d}" for c, d in self.inventory])
        cats = defaultdict(list)
        for i, c in enumerate(self.codes):
            cats[c[:CATEGORY_LEN]].append(i)
        self.cat_members = dict(cats)
        self.meta = meta

    @torch.no_grad()
    def scores(self, note):
        cemb, owner = self.encoder.note_chunk_embeddings([note])
        dense = (cemb.float() @ self.desc_emb.float().T).max(0).values.cpu().numpy()
        feat = pool_features(cemb, owner, 1)
        linear = self.head(feat.float())[0].cpu().numpy()
        return {"dense": dense, "bm25": self.bm25.scores(note), "linear": linear}

    def rank(self, note, arms=ARMS):
        sc = self.scores(note)
        ranks = {a: np.argsort(-sc[a], kind="stable") for a in ("dense", "bm25", "linear")}
        out = {}
        for arm in arms:
            parts = arm.split("+")
            out[arm] = ranks[arm] if len(parts) == 1 else rrf([ranks[p] for p in parts])
        return out

    def shortlist(self, ranked, k, complete=True, complete_top=None):
        """Top-k code indices, plus the inventory siblings of the top-`complete_top` retrieved
        codes (all k when None) when `complete`. RT-003 chose k=1000, complete_top=200: full
        completion triples the list for two recall points; siblings of the top-200 keep the
        near-miss structure where the model is deciding at a fifth of the cost."""
        top = [int(i) for i in ranked[:k]]
        if not complete:
            return top
        n = k if complete_top is None else min(complete_top, k)
        seen, out = set(), []
        for i in top:
            seen.add(i); out.append(i)
        for i in top[:n]:
            for j in self.cat_members[self.codes[i][:CATEGORY_LEN]]:
                if j not in seen:
                    seen.add(j); out.append(j)
        return out


def rrf(rankings, k=RRF_K):
    n = len(rankings[0])
    score = np.zeros(n, dtype=np.float64)
    for r in rankings:
        score[r] += 1.0 / (k + np.arange(1, n + 1))
    return np.argsort(-score, kind="stable")


# ------------------------------------------------------------------------- evaluation
def recall_report(retr: Retriever, examples, ks=K_SWEEP, arms=ARMS):
    """examples: list of (id, arm_label, note, gold_codes). Returns nested dict + rows."""
    per = []                                                        # one row per (example, arm)
    for ex_id, label, note, gold in examples:
        gidx = {retr.index[c] for c in gold if c in retr.index}
        gcat = {retr.codes[i][:CATEGORY_LEN] for i in gidx}
        ranked = retr.rank(note, arms)
        row = {"example_id": ex_id, "arm_label": label, "n_gold": len(gidx)}
        for arm in arms:
            r = ranked[arm]
            for k in ks:
                top = set(int(i) for i in r[:k])
                comp = set(retr.shortlist(r, k, complete=True))
                row[f"{arm}|code@{k}"] = len(gidx & top)
                row[f"{arm}|cat@{k}"] = len(gcat & {retr.codes[i][:CATEGORY_LEN] for i in top})
                row[f"{arm}|comp@{k}"] = len(gidx & comp)
                row[f"{arm}|size@{k}"] = len(comp)
            row[f"{arm}|n_cat"] = len(gcat)
        per.append(row)
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for k in ks:
            code_macro = float(np.mean([r[f"{arm}|code@{k}"] / max(r["n_gold"], 1) for r in per]))
            code_micro = sum(r[f"{arm}|code@{k}"] for r in per) / max(sum(r["n_gold"] for r in per), 1)
            cat_macro = float(np.mean([r[f"{arm}|cat@{k}"] / max(r[f"{arm}|n_cat"], 1) for r in per]))
            comp_macro = float(np.mean([r[f"{arm}|comp@{k}"] / max(r["n_gold"], 1) for r in per]))
            comp_micro = sum(r[f"{arm}|comp@{k}"] for r in per) / max(sum(r["n_gold"] for r in per), 1)
            size = float(np.mean([r[f"{arm}|size@{k}"] for r in per]))
            summary[arm][f"@{k}"] = {"code_macro": round(code_macro, 4), "code_micro": round(code_micro, 4),
                                     "cat_macro": round(cat_macro, 4), "completed_macro": round(comp_macro, 4),
                                     "completed_micro": round(comp_micro, 4), "completed_size": round(size, 1)}
    return summary, per


def print_report(summary, ks=K_SWEEP, arms=ARMS):
    print(f"\n{'arm':20s} " + " ".join(f"{'@' + str(k):>22s}" for k in ks))
    print(f"{'':20s} " + " ".join(f"{'code / cat / comp(size)':>22s}" for _ in ks))
    for arm in arms:
        cells = []
        for k in ks:
            v = summary[arm][f"@{k}"]
            cells.append(f"{v['code_macro']:.2f}/{v['cat_macro']:.2f}/{v['completed_macro']:.2f}({v['completed_size']:.0f})".rjust(22))
        print(f"{arm:20s} " + " ".join(cells))


def load_eval_examples(data_dir: Path, arm_filter=None, limit=0):
    manifest = [json.loads(l) for l in (data_dir / "manifest.jsonl").read_text().splitlines()]
    out = []
    for m in manifest:
        if arm_filter and m.get("arm", "nodx") != arm_filter:
            continue
        out.append((m["example_id"], m.get("arm", "nodx"), read_note(data_dir / m["example_id"]), m["gold"]))
        if limit and len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------------- CLI
def cmd_train(args):
    import pandas as pd
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(Path(args.inventory).read_text())
    codes = [c for c, _ in inventory]
    index = {c: i for i, c in enumerate(codes)}
    log(f"inventory {len(codes):,} codes; reading {args.csv}")
    df = pd.read_csv(args.csv, usecols=["note_id", "subject_id", "text", "icd10_diag", "split"])
    df = df[df.split == "train"].copy()
    df["dx"] = df.icd10_diag.fillna("[]").apply(lambda s: [c for c in re.findall(r"'([^']+)'", s) if c in index])
    df = df[df.dx.apply(len) > 0]
    if args.exclude_subjects:
        ex = set(json.loads(Path(args.exclude_subjects).read_text()))
        df = df[~df.subject_id.isin(ex)]
    if args.n_train and len(df) > args.n_train:
        df = df.sample(n=args.n_train, random_state=args.seed)
    notes = [strip_dx(str(t))[0] for t in df.text]
    log(f"train split: {len(notes):,} notes with >= 1 inventory code (dx section stripped)")

    enc = Encoder(args.encoder, device)
    log("embedding code descriptions")
    desc_emb = enc.embed([f"{c}. {d}" for c, d in inventory])
    feats_path = out / "train_feats.pt"
    if feats_path.exists() and not args.reembed:
        X = torch.load(feats_path, map_location="cpu")
        log(f"loaded cached features {tuple(X.shape)}")
    else:
        t0 = time.time()
        X = []
        B = 512
        for s in range(0, len(notes), B):
            cemb, owner = enc.note_chunk_embeddings(notes[s:s + B], batch=args.batch)
            X.append(pool_features(cemb, owner, len(notes[s:s + B])).cpu())
            if (s // B) % 20 == 0:
                log(f"  embedded {s + len(notes[s:s + B]):,}/{len(notes):,} notes ({time.time() - t0:.0f}s)")
        X = torch.cat(X)
        torch.save(X, feats_path)
        log(f"features {tuple(X.shape)} in {time.time() - t0:.0f}s")
    Y = [[index[c] for c in dx] for dx in df.dx]
    log(f"training the linear head ({args.epochs} epochs)")
    head, rep = train_head(X, Y, len(codes), epochs=args.epochs, lr=args.lr, wd=args.wd, seed=args.seed, device=device)
    torch.save(head.state_dict(), out / "head.pt")
    torch.save(desc_emb, out / "desc_emb.pt")
    (out / "codes.json").write_text(json.dumps(inventory))
    meta = {"encoder": str(args.encoder), "feat_dim": int(X.shape[1]), "n_codes": len(codes),
            "csv": str(args.csv), "n_train_notes": len(notes), "seed": args.seed, "epochs": args.epochs,
            "lr": args.lr, "wd": args.wd, "chunk_chars": CHUNK_CHARS, "chunk_stride": CHUNK_STRIDE,
            "dev": rep, "note_ids_sha256": __import__("hashlib").sha256("\n".join(df.note_id.astype(str)).encode()).hexdigest()[:16]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"wrote retriever to {out}; best dev recall@500 = {rep['best_dev_recall@500']:.4f}")
    return 0


def cmd_bakeoff(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    retr = Retriever(args.retriever, args.encoder, device)
    examples = load_eval_examples(Path(args.eval_set), args.arm, args.limit)
    log(f"bake-off on {len(examples)} examples from {args.eval_set}")
    summary, per = recall_report(retr, examples)
    print_report(summary)
    by_label = defaultdict(list)
    for r in per:
        by_label[r["arm_label"]].append(r)
    out = {"eval_set": str(args.eval_set), "n_examples": len(examples), "retriever": retr.meta,
           "arms": list(ARMS), "ks": list(K_SWEEP), "summary": summary, "by_arm_label": {}}
    # per-label summaries (nodx vs full), recomputed from the rows without re-ranking
    for lab, rows in by_label.items():
        s = {}
        for arm in ARMS:
            s[arm] = {f"@{k}": {"code_macro": round(float(np.mean([r[f"{arm}|code@{k}"] / max(r["n_gold"], 1) for r in rows])), 4),
                                "completed_macro": round(float(np.mean([r[f"{arm}|comp@{k}"] / max(r["n_gold"], 1) for r in rows])), 4)}
                      for k in K_SWEEP}
        out["by_arm_label"][lab] = {"n": len(rows), "summary": s}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    if args.rows:
        Path(args.rows).write_text("".join(json.dumps(r) + "\n" for r in per))
    log(f"wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--csv", required=True)
    t.add_argument("--inventory", required=True, help="inventory.json of the trace set (label order)")
    t.add_argument("--encoder", required=True)
    t.add_argument("--out", required=True, help="retriever directory")
    t.add_argument("--n-train", type=int, default=0, help="subsample the train split (0 = all)")
    t.add_argument("--exclude-subjects", default="", help="json list of subject_ids to drop from training")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--wd", type=float, default=1e-5)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--reembed", action="store_true")
    b = sub.add_parser("bakeoff")
    b.add_argument("--retriever", required=True)
    b.add_argument("--encoder", default=None, help="override the encoder path recorded in meta.json")
    b.add_argument("--eval-set", required=True, help="data dir with manifest.jsonl and prompt.txt/note.txt per example")
    b.add_argument("--arm", default="", help="restrict to one manifest arm (nodx/full); default all")
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--out", required=True)
    b.add_argument("--rows", default="")
    args = ap.parse_args()
    return cmd_train(args) if args.cmd == "train" else cmd_bakeoff(args)


if __name__ == "__main__":
    raise SystemExit(main())
