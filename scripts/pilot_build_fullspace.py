"""Full-space variant of the synthetic vignette pilot: ~8,000 candidates in-context.

Tests the Gate-3 hypothesis for MIMIC-style presentation: a reasoning model can filter a
full ICD-scale inventory (~8k codes ≈ 86k tokens) in one context. Candidates are a seeded
sample of PUBLIC ICD-10-CM leaf codes (matching MIMIC's inventory size but zero MIMIC
derivation — DUA-safe for API use), guaranteed to include each vignette's gold + near-miss.
"""
import json, random, re
from pathlib import Path
import simple_icd_10_cm as cm

SEED, N_CANDIDATES = 0, 8000
src, out = Path("data/synthetic/pilot"), Path("data/synthetic/pilot_fullspace")
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

leaves = [c for c in cm.get_all_codes(with_dots=True) if cm.is_leaf(c) and "." in c]
records = [json.loads(l) for l in open(src / "pilot_manifest.jsonl")]
pinned = sorted({c for r in records for c in r["gold"] + r["near_miss"]})
pool = [c for c in leaves if c not in set(pinned)]
inventory = pinned + rng.sample(pool, N_CANDIDATES - len(pinned))
rng.shuffle(inventory)
inv_block = "\n".join(f"{c} — {cm.get_description(c)}" for c in inventory)
print(f"inventory: {len(inventory):,} codes, {len(inv_block):,} chars ≈ {len(inv_block)//4:,} tokens")

TASK = ("You are an expert medical coder. From the candidate ICD-10-CM codes listed "
        "below, assign ALL codes supported by this clinical summary. Think step by "
        "step, then give your final answer as a comma-separated list of codes.")

out_records = []
for r in records:
    old = (src / f"{r['vid']}.txt").read_text()
    text = re.search(r"=== CLINICAL SUMMARY ===\n(.*?)\n\n=== CANDIDATE", old, re.S).group(1)
    prompt = (f"{TASK}\n\n=== CLINICAL SUMMARY ===\n{text}\n\n"
              f"=== CANDIDATE CODES ({len(inventory)}) ===\n{inv_block}\n\nFinal answer:")
    vid = r["vid"] + "_full"
    (out / f"{vid}.txt").write_text(prompt)
    out_records.append({**r, "vid": vid, "n_candidates": len(inventory),
                        "prompt_chars": len(prompt)})
    print(f"  {vid}: prompt ≈ {len(prompt)//4:,} tokens")

with open(out / "pilot_manifest.jsonl", "w") as f:
    for r in out_records:
        f.write(json.dumps(r) + "\n")
