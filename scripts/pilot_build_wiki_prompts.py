"""Build Wikipedia See-Also pilot prompts (public data — API-safe).

Task: given an article (title + content), select its "See also" links from a candidate
list. Candidate list mirrors the MIMIC pilot: gold + near-misses + distractors.

Near-misses (no ontology tree here, unlike ICD):
  1. co-occurrence neighbors — labels that frequently co-occur with this article's gold
     labels across training articles, but are not gold for this article;
  2. lexical siblings — universe titles sharing a distinctive token with the article
     title or gold titles.
Caveat recorded in LOGBOOK: See-Also gold is incomplete by nature, so a "near-miss" here
may be a genuinely valid link that editors never added — unlike ICD, where gold is
near-exhaustive. Interpret near-miss FPs accordingly.

Deterministic: seed 0.
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

SEED = 0
N_ARTICLES = 5
N_CANDIDATES = 120
MAX_CONTENT_CHARS = 6000
N_COOC_NM, N_LEX_NM = 15, 5

raw = Path("data/wikiseealso/raw/LF-WikiSeeAlso-320K")
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/wikiseealso/pilot")
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

labels = [json.loads(l)["title"] for l in open(raw / "lbl.json")]
print(f"label universe: {len(labels):,}")

# --- pick 5 test articles: moderate content, 3-8 golds ---
picks = []
with open(raw / "tst.json") as f:
    for i, line in enumerate(f):
        d = json.loads(line)
        if 2000 <= len(d["content"]) <= 8000 and 3 <= len(d["target_ind"]) <= 8:
            picks.append(d)
        if i >= 50_000 and len(picks) > 500:
            break
rng.shuffle(picks)
picks = picks[:N_ARTICLES]
print(f"picked: {[p['title'] for p in picks]}")

# --- co-occurrence pass over train for the union of gold indices ---
gold_union = {g for p in picks for g in p["target_ind"]}
cooc = {g: Counter() for g in gold_union}
with open(raw / "trn.json") as f:
    for line in f:
        ti = json.loads(line)["target_ind"]
        hits = gold_union.intersection(ti)
        for g in hits:
            for o in ti:
                if o != g:
                    cooc[g][o] += 1
print(f"co-occurrence pass done over train ({len(gold_union)} gold labels tracked)")

STOP = set("the a an of and in on for list history timeline".split())
def distinctive_tokens(titles):
    toks = set()
    for t in titles:
        toks |= {w.lower() for w in re.findall(r"[A-Za-z]{4,}", t)}
    return toks - STOP

TASK = ("You are a Wikipedia editor choosing the \"See also\" section for an article. "
        "From the candidate article titles listed below, select ALL that belong in this "
        "article's See-also section. Think step by step, then give your final answer as "
        "a semicolon-separated list of the exact candidate titles.")

records = []
for k, p in enumerate(picks):
    gold_idx = p["target_ind"]
    gold = [labels[i] for i in gold_idx]
    # co-occurrence near-misses
    merged = Counter()
    for g in gold_idx:
        merged.update(cooc[g])
    for i in gold_idx:
        merged.pop(i, None)
    nm_cooc = [labels[i] for i, _ in merged.most_common(N_COOC_NM)]
    # lexical near-misses
    toks = distinctive_tokens([p["title"]] + gold)
    lex_pool = [t for t in labels
                if t not in gold and t != p["title"] and t not in nm_cooc
                and distinctive_tokens([t]) & toks]
    rng.shuffle(lex_pool)
    nm_lex = lex_pool[:N_LEX_NM]
    near_miss = nm_cooc + nm_lex
    # distractors
    excl = set(gold) | set(near_miss) | {p["title"]}
    distractors = []
    while len(distractors) < N_CANDIDATES - len(gold) - len(near_miss):
        t = labels[rng.randrange(len(labels))]
        if t not in excl:
            distractors.append(t); excl.add(t)
    candidates = gold + near_miss + distractors
    rng.shuffle(candidates)
    content = p["content"].strip()[:MAX_CONTENT_CHARS]
    cand_block = "\n".join(f"- {c}" for c in candidates)
    prompt = (f"{TASK}\n\n=== ARTICLE: {p['title']} ===\n{content}\n\n"
              f"=== CANDIDATE TITLES ({len(candidates)}) ===\n{cand_block}\n\nFinal answer:")
    vid = f"wiki{k}_{re.sub(r'[^A-Za-z0-9]+', '_', p['title'])[:40]}"
    (out_dir / f"{vid}.txt").write_text(prompt)
    records.append(dict(vid=vid, article=p["title"], gold=gold, near_miss=near_miss,
                        n_candidates=len(candidates), prompt_chars=len(prompt),
                        content_truncated=len(p["content"]) > MAX_CONTENT_CHARS))
    print(f"  {vid}: gold={len(gold)} nm={len(near_miss)} prompt≈{len(prompt)//4:,} tok")

with open(out_dir / "pilot_manifest.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(records)} prompts to {out_dir}")
