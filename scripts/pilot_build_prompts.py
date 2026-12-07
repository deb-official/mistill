"""Pilot: build reasoning-model coding prompts from a handful of MIMIC-IV notes.

Purpose (exploratory, precedes any formal DS run): construct prompts in the style of
the paper's early/late-CoT figure — discharge summary + task + candidate label list —
to test whether a modern reasoning model exhibits coarse shortlisting then contrastive
refinement. Outputs go under data/ (gitignored: MIMIC text must never enter git).

Selection and candidate construction are seeded and fully deterministic.
"""
import json, random, re, sys
from pathlib import Path
import pandas as pd
import simple_icd_10_cm as cm

SEED = 0
N_NOTES = 5
N_CANDIDATES = 120
MAX_NEARMISS_PER_GOLD = 4

csv_path, out_dir = sys.argv[1], Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

df = pd.read_csv(csv_path)
assert (df.is_valid == (df["split"] == "test")).all(), "is_valid should mark the test split"

universe = sorted({c for row in df.labels.str.split(";") for c in row})
desc = {c: cm.get_description(c) if cm.is_valid_item(c) else None for c in universe}
missing = [c for c, d in desc.items() if d is None]
print(f"label universe: {len(universe):,} codes; descriptions missing for {len(missing)} "
      f"({len(missing)/len(universe)*100:.1f}%)  e.g. {missing[:5]}")

# --- note selection: test split, moderate length, 8-18 labels, ≥1 cardiac (I50*) ---
pool = df[(df["split"] == "test")
          & df.num_words.between(1000, 2000)
          & df.labels.str.split(";").str.len().between(8, 18)].copy()
cardiac = pool[pool.labels.str.contains(r"I50\.", regex=True)]
picks = [cardiac.sample(1, random_state=SEED).index[0]]
rest = pool.drop(index=picks).sample(N_NOTES - 1, random_state=SEED)
picks += list(rest.index)
print(f"selection pool: {len(pool):,} notes; picked {len(picks)}")

def near_misses(gold_codes):
    """Sibling codes: same 3-char ICD category, present in the label universe, not gold."""
    out = {}
    gold = set(gold_codes)
    for g in gold_codes:
        cat = g.split(".")[0]
        sibs = [c for c in universe
                if c.split(".")[0] == cat and c not in gold and desc.get(c)]
        rng.shuffle(sibs)
        if sibs:
            out[g] = sibs[:MAX_NEARMISS_PER_GOLD]
    return out

records = []
for k, idx in enumerate(picks):
    row = df.loc[idx]
    gold = row.labels.split(";")
    gold = [g for g in gold if desc.get(g)]          # drop desc-less codes from pilot
    nm = near_misses(gold)
    nm_flat = sorted({c for v in nm.values() for c in v})
    n_dist = N_CANDIDATES - len(gold) - len(nm_flat)
    gold_cats = {g.split(".")[0] for g in gold}
    dist_pool = [c for c in universe
                 if c.split(".")[0] not in gold_cats and desc.get(c)]
    distractors = rng.sample(dist_pool, n_dist)
    candidates = gold + nm_flat + distractors
    rng.shuffle(candidates)

    text_full = row.text
    cut = text_full.find("discharge diagnosis")
    text_stripped = text_full[:cut].rstrip() if cut != -1 else text_full

    cand_block = "\n".join(f"{c} — {desc[c]}" for c in candidates)
    task = ("You are an expert medical coder. From the candidate ICD-10-CM codes listed "
            "below, assign ALL codes supported by this discharge summary. Think step by "
            "step, then give your final answer as a comma-separated list of codes.")
    for variant, text in [("full", text_full), ("nodx", text_stripped)]:
        prompt = f"{task}\n\n=== DISCHARGE SUMMARY ===\n{text}\n\n=== CANDIDATE CODES ({len(candidates)}) ===\n{cand_block}\n\nFinal answer:"
        (out_dir / f"note{k}_{row.note_id}_{variant}.txt").write_text(prompt)
        records.append(dict(
            pilot_idx=k, variant=variant, note_id=row.note_id, split=row["split"],
            num_words=int(row.num_words), gold=gold, near_miss=nm,
            n_candidates=len(candidates), prompt_chars=len(prompt),
        ))
    print(f"  note {k}: {row.note_id}  words={row.num_words}  gold={len(gold)} "
          f"near-miss={len(nm_flat)}  prompt≈{len(prompt)//4:,} tokens  "
          f"cardiac={'I50' in row.labels}")

with open(out_dir / "pilot_manifest.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r) + "\n")
print(f"\nwrote {len(records)} prompts + manifest to {out_dir}")
