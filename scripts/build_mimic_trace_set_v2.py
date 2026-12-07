"""Extend a MIMIC trace set to N examples without disturbing the ones already run.

TR-005c produced 30 usable traces (24 notes: 24 `nodx` + 6 paired `full`) at ~4 GPU-min
each. Scoring is cheap relative to generation, so the way to buy statistical power is to
generate more traces now and score them later.

Two properties this script guarantees, both checked rather than assumed:

  1. Every example already generated is reproduced byte-identically -- same example_id,
     same note, same shuffled inventory, same prompt_sha256. The existing traces stay
     valid, and the runner's resume logic skips them, so `--extend` costs zero GPU time
     for work already done.

  2. New notes are chosen for *condition* diversity, not just label-count diversity.
     The original selection stratified on how many codes a note carries, which says
     nothing about which conditions they are. Here the new picks are chosen greedily to
     cover previously-unseen ICD-10 blocks (`N17-N19`), round-robined across the same
     four label-count strata so the count distribution is preserved, and capped at one
     note per subject so a single patient's comorbidities cannot dominate.

CPU-only and deterministic: the raw 1.2 GB CSV never leaves this machine, only prompts.
"""
import argparse, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

import pandas as pd
import simple_icd_10_cm as cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.prompts import build_prompt  # noqa: E402

SEED = 0
DX_MARKER = "discharge diagnosis"
N_STRATA = 4


def strip_dx(text: str) -> tuple[str, bool]:
    """Truncate at the discharge-diagnosis block; report whether it was found.

    Byte-identical to build_pilot_mimic_trace_set.strip_dx -- the pinned examples
    depend on it, so it is duplicated here rather than imported across a script
    boundary that may drift.
    """
    cut = text.lower().find(DX_MARKER)
    return (text[:cut].rstrip(), True) if cut != -1 else (text, False)


def block_of(code: str) -> str | None:
    """ICD-10 block ('N17-N19'), the condition-family level used for the diversity gain."""
    anc = cm.get_ancestors(code)
    return anc[-2] if len(anc) >= 2 else None


def chapter_of(code: str) -> str | None:
    anc = cm.get_ancestors(code)
    return anc[-1] if anc else None


def build_inventory(df):
    """The candidate list, identical for every example and every run at this seed."""
    universe = sorted({c for row in df.dx for c in row})
    desc = {c: cm.get_description(c) for c in universe if cm.is_valid_item(c)}
    inventory = sorted(desc.items())
    random.Random(SEED).shuffle(inventory)        # defeat ontology-order positional cues
    return inventory, desc


def build_pool(df, desc):
    """Same eligibility filter as the original set, so old and new picks are comparable."""
    pool = df[(df["split"] == "test") & df.num_words.between(800, 2500)].copy()
    pool["n_dx"] = pool.dx.apply(lambda cs: sum(1 for c in cs if c in desc))
    pool = pool[pool.n_dx.between(5, 25)]
    pool["stratum"] = pd.qcut(pool.n_dx, N_STRATA, labels=False, duplicates="drop")
    return pool


def select_diverse(pool, n_new, seen_blocks, rng):
    """Round-robin over label-count strata, greedily taking the largest block gain.

    Greedy coverage alone would prefer notes with the most codes -- more codes, more
    chances at an unseen block -- which would quietly undo the stratification. Cycling
    the strata keeps the label-count distribution and spends the greedy choice only on
    which note *within* a stratum to take.
    """
    blocks_of = {}                                # note_id -> frozenset of blocks
    for nid, gold in zip(pool.note_id, pool.gold):
        blocks_of[nid] = frozenset(b for b in (block_of(c) for c in gold) if b)
    by_stratum = {s: g.sample(frac=1.0, random_state=SEED).to_dict("records")
                  for s, g in pool.groupby("stratum")}
    covered, picks, order = set(seen_blocks), [], sorted(by_stratum)
    used_subjects, i = set(), 0
    while len(picks) < n_new and any(by_stratum.values()):
        s = order[i % len(order)]
        i += 1
        cands = by_stratum.get(s) or []
        if not cands:
            continue
        best, best_key, keep = None, None, []
        for r in cands:
            if r["subject_id"] in used_subjects:
                continue
            keep.append(r)
            bl = blocks_of[r["note_id"]]
            key = (len(bl - covered), len(bl))
            if best_key is None or key > best_key:
                best, best_key = r, key
        if best is None:
            by_stratum[s] = []
            continue
        by_stratum[s] = [r for r in keep if r["note_id"] != best["note_id"]]
        used_subjects.add(best["subject_id"])
        covered |= blocks_of[best["note_id"]]
        picks.append(best)
    return picks


def emit(out: Path, ex_id: str, inventory, note: str):
    prompt, spans = build_prompt(inventory, note)
    d = out / ex_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "prompt.txt").write_text(prompt)
    (d / "spans.json").write_text(json.dumps(spans))
    return prompt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--extend", required=True, help="existing data dir to reproduce exactly")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-total", type=int, default=100, help="examples, pinned included")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    df = pd.read_csv(args.csv)
    df["dx"] = df.icd10_diag.fillna("[]").apply(lambda s: re.findall(r"'([^']+)'", s))
    inventory, desc = build_inventory(df)
    print(f"inventory: {len(inventory):,} codes")

    old_inv = Path(args.extend) / "inventory.json"
    if old_inv.exists():
        assert json.loads(old_inv.read_text()) == [list(x) for x in inventory], \
            "inventory drifted from the extended set -- pinned prompts would not match"
        print("inventory matches the extended set exactly")

    # --- 1. pin: reproduce every existing example byte-for-byte ---
    pinned = [json.loads(l) for l in
              (Path(args.extend) / "manifest.jsonl").read_text().splitlines()]
    by_note = df.set_index("note_id")
    manifest = []
    for m in pinned:
        row = by_note.loc[m["note_id"]]
        note_nodx, removed = strip_dx(str(row.text))
        note = note_nodx if m["arm"] == "nodx" else str(row.text)
        prompt = emit(out, m["example_id"], inventory, note)
        sha = hashlib.sha256(prompt.encode()).hexdigest()[:16]
        assert sha == m["prompt_sha256"], f"{m['example_id']}: {sha} != {m['prompt_sha256']}"
        manifest.append(dict(m))
    print(f"pinned {len(manifest)} examples, all sha256 verified")

    pinned_notes = {m["note_id"] for m in pinned}
    pinned_gold = [c for m in pinned for c in m["gold"]]
    seen_blocks = {b for b in (block_of(c) for c in pinned_gold) if b}
    seen_chaps = {c for c in (chapter_of(c) for c in pinned_gold) if c}
    pinned_subjects = set(df[df.note_id.isin(pinned_notes)].subject_id)

    # --- 2. select the new notes ---
    n_new = args.n_total - len(manifest)
    pool = build_pool(df, desc)
    pool["gold"] = pool.dx.apply(lambda cs: [c for c in cs if c in desc])
    avail = pool[~pool.note_id.isin(pinned_notes) & ~pool.subject_id.isin(pinned_subjects)]
    print(f"pool {len(pool):,} notes -> {len(avail):,} available -> picking {n_new}")
    picks = select_diverse(avail, n_new, seen_blocks, rng)
    assert len(picks) == n_new, f"only {len(picks)} notes available, wanted {n_new}"

    k = max(int(m["example_id"].split("_")[1]) for m in pinned) + 1
    for row in picks:
        note_nodx, removed = strip_dx(str(row["text"]))
        ex_id = f"mimic_{k:03d}_nodx"
        prompt = emit(out, ex_id, inventory, note_nodx)
        manifest.append({
            "example_id": ex_id, "arm": "nodx", "note_id": row["note_id"],
            "gold": row["gold"], "n_gold": len(row["gold"]),
            "n_candidates": len(inventory), "dx_section_removed": bool(removed),
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
        })
        k += 1

    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest))
    (out / "inventory.json").write_text(json.dumps(inventory))

    # --- 3. report what the diversity objective actually bought ---
    new_gold = [c for r in picks for c in r["gold"]]
    all_gold = pinned_gold + new_gold
    nb = {b for b in (block_of(c) for c in new_gold) if b}
    nc = {c for c in (chapter_of(c) for c in new_gold) if c}
    print(f"\nwrote {len(manifest)} prompts to {out}")
    print(f"  new notes: {len(picks)}, one per subject, "
          f"{sum(not m['dx_section_removed'] for m in manifest[len(pinned):])} without a dx section")
    print(f"  ICD blocks   {len(seen_blocks):3d} -> {len(seen_blocks | nb):3d} "
          f"(+{len(nb - seen_blocks)})")
    print(f"  ICD chapters {len(seen_chaps):3d} -> {len(seen_chaps | nc):3d} "
          f"(+{len(nc - seen_chaps)})")
    chars = [m["prompt_chars"] for m in manifest]
    golds = [m["n_gold"] for m in manifest]
    print(f"  prompt size {min(chars):,}-{max(chars):,} chars; "
          f"gold/example {min(golds)}-{max(golds)} (median {sorted(golds)[len(golds)//2]})")
    top = Counter(chapter_of(c) for c in all_gold).most_common(6)
    print("  most common chapters: " +
          ", ".join(f"{cm.get_description(ch).split(' (')[0][:34]} {n}" for ch, n in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
