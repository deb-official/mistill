"""HD-001 Step 0 (CPU half): the decision-event inventory over all traces.

Runs `mistill.events` with the real tokenizer (the `tokenizers` library only -- no torch, so
it survives the login node) and reports per-note counts of P1 / P2 / P2C / NULL events, the
tokenization check, and agreement of the sibling flag with CS-004's `is_sibling_of_prior`.
"""
import argparse, json, sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.events import Inventory, extract_events, events_to_records  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tokenizer", required=True, help="path to tokenizer.json")
    ap.add_argument("--cs004-mentions", default="", help="cs004_mentions.json for the sibling cross-check")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    data, run = Path(args.data), Path(args.run_dir)
    inv = Inventory([c for c, _ in json.loads((data / "inventory.json").read_text())], tok)
    print(f"inventory: {len(inv.codes)} codes, {len(inv.letter_ids)//2} chapter letters "
          f"(spaced ids for {sum(1 for (L, s) in inv.letter_ids if s)}), "
          f"{sum(1 for v in inv.char_ids.values() if v is not None)}/{len(inv.char_ids)} chars single-token")
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    cs = {}
    if args.cs004_mentions:
        for r in json.load(open(args.cs004_mentions)):
            cs[r["example_id"]] = {m["code"]: m["is_sibling_of_prior"] for m in r["mentions"]}
    rows, agree, total, out = [], 0, 0, {}
    for m in manifest:
        ex = m["example_id"]; tf = run / "examples" / ex / "trace.txt"
        if not tf.exists():
            continue
        ev, s = extract_events(tf.read_text(), tok, inv, m["gold"], seed=0)
        s["example_id"] = ex; rows.append(s); out[ex] = events_to_records(ev)
        if ex in cs:
            for e in ev:
                if e.kind == "P1" and e.code in cs[ex]:
                    total += 1; agree += (e.is_sibling_of_prior == cs[ex][e.code])
    n = len(rows)
    print(f"\n{n} traces")
    for k in ("P1", "P2", "P2C", "n_P2C_with_S", "NULL", "n_bad_tokenization"):
        v = [r[k] for r in rows]
        print(f"  {k:18s} total {sum(v):6d}   per note min {min(v):3d} median {median(v):5.0f} max {max(v):3d}")
    print(f"  first mentions total {sum(r['n_first_mentions'] for r in rows)}; P1 events cover "
          f"{sum(r['P1'] for r in rows)/max(sum(r['n_first_mentions'] for r in rows),1)*100:.1f}% of them")
    if total:
        print(f"  sibling flag agrees with CS-004 on {agree}/{total} first mentions")
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": rows, "events": out}))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
