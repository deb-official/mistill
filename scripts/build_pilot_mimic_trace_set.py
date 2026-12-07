"""Build the TR-005a input set: full-inventory MIMIC coding prompts.

CPU-only and deterministic, so it runs on the workstation; only the built prompts
are staged to the cluster (the raw 1.2 GB CSV never leaves this machine).

Emits, per example:
  prompt.txt      the exact string fed to the teacher
  spans.json      character spans of every candidate label in the prompt

The spans are the load-bearing output. Head discovery needs to know which token
positions carry which label; the runner maps these char spans to token indices via
the tokenizer's offset mapping, so the mapping is never inferred from string search.

Arms:
  nodx (primary)  'discharge diagnosis' section stripped -- the honest task
  full (n=6)      section retained, paired with its nodx twin, to quantify leakage
"""
import argparse, hashlib, json, random, re, sys
from pathlib import Path

import pandas as pd
import simple_icd_10_cm as cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.prompts import INSTRUCTION, build_prompt  # noqa: E402

SEED = 0
N_PRIMARY = 24          # nodx examples
N_PAIRED = 6            # of those, also built with the dx section retained
# MIMIC-IV note text in this release is preprocessed: lowercased, punctuation and
# newlines stripped, de-identified. There are therefore no section headers to match --
# `discharge diagnosis` occurs as a plain substring, ~92% of the way through the note.
DX_MARKER = "discharge diagnosis"


def strip_dx(text: str) -> tuple[str, bool]:
    """Truncate at the discharge-diagnosis block; report whether it was found.

    That block restates the coded diagnoses in prose, so leaving it in turns label
    assignment into copying. The primary arm removes it.
    """
    cut = text.lower().find(DX_MARKER)
    return (text[:cut].rstrip(), True) if cut != -1 else (text, False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    df = pd.read_csv(args.csv)

    # `icd10_diag` is a numpy-repr string ("['E78.5' 'F02.80']"), not a ;-list.
    df["dx"] = df.icd10_diag.fillna("[]").apply(lambda s: re.findall(r"'([^']+)'", s))

    # --- label universe: diagnosis codes carrying a description (PCS out of scope) ---
    universe = sorted({c for row in df.dx for c in row})
    desc = {c: cm.get_description(c) for c in universe if cm.is_valid_item(c)}
    inventory = sorted(desc.items())
    rng.shuffle(inventory)                        # defeat ontology-order positional cues
    print(f"inventory: {len(inventory):,} codes "
          f"({len(universe) - len(inventory)} dropped: no description)")

    # --- note selection: test split, stratified over label count ---
    pool = df[(df["split"] == "test") & df.num_words.between(800, 2500)].copy()
    pool["n_dx"] = pool.dx.apply(lambda cs: sum(1 for c in cs if c in desc))
    pool = pool[pool.n_dx.between(5, 25)]
    pool["stratum"] = pd.qcut(pool.n_dx, 4, labels=False, duplicates="drop")
    picks = (pool.groupby("stratum", group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), N_PRIMARY // 4), random_state=SEED))
                 .head(N_PRIMARY))
    print(f"pool {len(pool):,} notes -> picked {len(picks)}")

    manifest = []
    for k, (_, row) in enumerate(picks.iterrows()):
        gold = [c for c in row.dx if c in desc]
        note_nodx, removed = strip_dx(str(row.text))
        arms = [("nodx", note_nodx)] + ([("full", str(row.text))] if k < N_PAIRED else [])
        for arm, note in arms:
            ex_id = f"mimic_{k:03d}_{arm}"
            prompt, spans = build_prompt(inventory, note)
            d = out / ex_id
            d.mkdir(exist_ok=True)
            (d / "prompt.txt").write_text(prompt)
            (d / "spans.json").write_text(json.dumps(spans))  # {code,desc,line}
            manifest.append({
                "example_id": ex_id, "arm": arm, "note_id": row.note_id,
                "gold": gold, "n_gold": len(gold), "n_candidates": len(inventory),
                "dx_section_removed": bool(removed) if arm == "nodx" else False,
                "prompt_chars": len(prompt),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            })

    (out / "manifest.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in manifest))
    (out / "inventory.json").write_text(json.dumps(inventory))

    n_removed = sum(m["dx_section_removed"] for m in manifest if m["arm"] == "nodx")
    chars = [m["prompt_chars"] for m in manifest]
    print(f"\nwrote {len(manifest)} prompts to {out}")
    print(f"  dx section found+stripped in {n_removed}/{N_PRIMARY} nodx examples")
    print(f"  prompt size: {min(chars):,}-{max(chars):,} chars "
          f"(~{min(chars)//4:,}-{max(chars)//4:,} tokens)")
    print(f"  gold labels/example: {min(m['n_gold'] for m in manifest)}"
          f"-{max(m['n_gold'] for m in manifest)}")
    if n_removed < N_PRIMARY:
        print(f"\n  WARNING: {N_PRIMARY - n_removed} notes had no matching dx section; "
              f"their nodx arm is identical to full", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
