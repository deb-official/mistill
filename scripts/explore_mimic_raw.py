"""Exploratory inventory of the raw MIMIC-IV ICD-10 CSV.

Read-only. Prints structural stats used to fill LOGBOOK.md §4 (dataset registry)
and to sanity-check the file against the paper's claimed statistics.

Usage: .venv/bin/python scripts/explore_mimic_raw.py <path-to-csv>
"""
import sys, json
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path)

print(f"rows: {len(df):,}")
print(f"columns: {list(df.columns)}")
print(f"note_type values: {df.note_type.value_counts().to_dict()}")
print(f"split values: {df['split'].value_counts().to_dict()}")
print(f"is_valid values: {df.is_valid.value_counts().to_dict()}")
print(f"unique subject_id: {df.subject_id.nunique():,}")
print(f"unique note_id: {df.note_id.nunique():,}")

# --- label structure: how are codes stored? ---
for col in ("icd10_diag", "icd10_proc", "labels"):
    s = df[col].dropna()
    print(f"\n{col}: non-null {len(s):,} / sample value (truncated):")
    print("   ", str(s.iloc[0])[:200])

# labels appear semicolon- or space-separated; detect
sep = ";" if ";" in str(df.labels.dropna().iloc[0]) else " "
lab = df.labels.dropna().astype(str).str.split(sep)
all_codes = pd.Series([c for row in lab for c in row])
print(f"\nlabel separator detected: {sep!r}")
print(f"labels per note: mean {lab.str.len().mean():.2f}  median {lab.str.len().median():.0f}  max {lab.str.len().max()}")
print(f"unique codes in 'labels': {all_codes.nunique():,}")
print(f"code frequency: median {all_codes.value_counts().median():.0f}, "
      f"codes appearing <=5 times: {(all_codes.value_counts()<=5).sum():,} "
      f"({(all_codes.value_counts()<=5).mean()*100:.1f}%)")

# --- note length ---
nw = df.num_words.astype(float)
print(f"\nnum_words: mean {nw.mean():.0f}  median {nw.median():.0f}  "
      f"p90 {nw.quantile(.9):.0f}  max {nw.max():.0f}")
tl = df.text.str.len()
print(f"text chars: mean {tl.mean():.0f}  median {tl.median():.0f}  p90 {tl.quantile(.9):.0f}")
print(f"approx tokens (chars/4): median {tl.median()/4:.0f}  p90 {tl.quantile(.9)/4:.0f}")

# --- deid / preprocessing fingerprint ---
t0 = df.text.iloc[0]
print(f"\nfirst 300 chars of a note:\n{t0[:300]}")
print(f"\nuppercase present: {any(c.isupper() for c in t0)}  punctuation present: {any(c in ',.;:' for c in t0)}")
