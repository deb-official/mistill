#!/usr/bin/env python3
"""W3.6(a): build the neutral-prompt data dir -- 30 of HD-001's 100 notes (seed 0), TR-006's prompts with the
narrow-then-decide sentence removed; inventory, spans and every other byte unchanged.

  python scripts/rebuttal/w36_build_neutral.py --src data/mimic4/tr006 --hd artifacts/HD-001 --out data/mimic4/tr006_w36a
"""
import argparse, hashlib, json, re, shutil
from pathlib import Path

import numpy as np

SENT = ("Work through it: first narrow to the clinically plausible region, then decide among the specific codes in "
        "that region.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src, hd, out = Path(args.src), Path(args.hd), Path(args.out)
    man = [json.loads(l) for l in (src / "manifest.jsonl").read_text().splitlines()]
    in_hd = [m for m in man if (hd / m["example_id"] / "attr.npz").exists()]
    ids = sorted(m["example_id"] for m in in_hd)
    pick = sorted(np.random.default_rng(args.seed).choice(ids, size=args.notes, replace=False).tolist())
    rows = [m for m in in_hd if m["example_id"] in pick]
    pats = {re.sub(r"_(full|nodx)$", "", x) for x in ids}
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(src / "inventory.json", out / "inventory.json")
    new_rows = []
    for m in rows:
        ex = m["example_id"]
        p = (src / ex / "prompt.txt").read_text()
        assert p.count(SENT) == 1, (ex, p.count(SENT))
        q = p.replace(" " + SENT, "") if (" " + SENT) in p else p.replace(SENT, "")
        assert SENT not in q and len(q) < len(p)
        (out / ex).mkdir()
        (out / ex / "prompt.txt").write_text(q)
        shutil.copy(src / ex / "spans.json", out / ex / "spans.json")
        r = dict(m); r["prompt_chars"] = len(q); r["prompt_sha256"] = hashlib.sha256(q.encode()).hexdigest()[:16]
        r["variant"] = "w36a_neutral_prompt"
        new_rows.append(r)
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new_rows))
    print(f"{len(ids)} HD-001 notes over {len(pats)} patients; picked {len(pick)} notes over "
          f"{len({re.sub(r'_(full|nodx)$', '', x) for x in pick})} patients: {pick}")
    print(f"wrote {len(new_rows)} examples to {out}; removed {len(p) - len(q)} chars per prompt")


if __name__ == "__main__":
    main()
