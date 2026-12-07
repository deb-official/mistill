"""Ground the Gate-3 decision (candidate presentation) with measured sizes.

Prints the in-context footprint of each label space under several presentation designs.
Token estimates use chars/4 (validated within ~10% against API token counts on pilots).
"""
import json
import pandas as pd
import simple_icd_10_cm as cm

# --- MIMIC ---
df = pd.read_csv("data/mimic4/raw/mimic4_demo/mimic4_icd10_full.csv", usecols=["labels"])
universe = sorted({c for row in df.labels.str.split(";") for c in row})
cmset = [c for c in universe if cm.is_valid_item(c)]
def block(codes, with_desc=True):
    if with_desc:
        return "\n".join(f"{c} — {cm.get_description(c)}" for c in codes)
    return "\n".join(codes)
full = block(cmset); bare = block(cmset, False)
print("=== MIMIC-IV ===")
print(f"universe: {len(universe):,} total; {len(cmset):,} CM diagnosis (desc available)")
print(f"inventory w/ descriptions: {len(full):,} chars ≈ {len(full)//4:,} tokens")
print(f"inventory codes only:      {len(bare):,} chars ≈ {len(bare)//4:,} tokens")
print(f"+ median note ~2.3k tok → full-inventory prompt ≈ {len(full)//4 + 2300:,} tokens")

# --- Wiki ---
titles = [json.loads(l)["title"] for l in open("data/wikiseealso/raw/LF-WikiSeeAlso-320K/lbl.json")]
tot = sum(len(t) + 3 for t in titles)
print("\n=== LF-WikiSeeAlso-320K ===")
print(f"universe: {len(titles):,} titles")
print(f"full inventory: {tot:,} chars ≈ {tot//4:,} tokens  → infeasible in any context")
import statistics
mt = statistics.mean(len(t) for t in titles)
for K in (200, 500, 1000, 2000):
    est = int(K * (mt + 3) / 4)
    print(f"retrieved top-{K:>4}: ≈ {est:,} tokens for the candidate block")
