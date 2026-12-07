"""DT-006 CodiEsp-D Stage A: the task inventory -- the union of the D codes observed in train + dev + test (as the clinical task's
inventory was the codes observed in MIMIC, 5,651), UPPERCASED, each with its Spanish description from the CIE-10-ES release
(codiesp-D_codes.tsv), in one fixed shuffled order (sorted, then random.Random(20261027).shuffle). Writes <out>/inventory.json
([[code, desc], ...]), <out>/inventory_stats.json and <out>/BUILD.txt, and prints the stats line. Public data, CPU only.

  python -I scripts/dt005/codiesp/build_inventory.py --raw data/codiesp/raw --out data/codiesp/stageA
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codiesp_io import SEED, SPLITS, read_D, read_codes_file, sha   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="data/codiesp/raw (final_dataset_v4_to_publish + codiesp_codes)")
    ap.add_argument("--codes", default="", help="codiesp-D_codes.tsv (default: <raw>/codiesp_codes/codiesp-D_codes.tsv)")
    ap.add_argument("--out", required=True, help="output dir (inventory.json, inventory_stats.json, BUILD.txt)")
    a = ap.parse_args()
    codes_path = Path(a.codes) if a.codes else Path(a.raw) / "codiesp_codes" / "codiesp-D_codes.tsv"
    desc, skipped = read_codes_file(codes_path)
    per_split = {s: read_D(a.raw, s) for s in SPLITS}
    observed = {s: {c for v in d.values() for c in v} for s, d in per_split.items()}
    union = sorted(set().union(*observed.values()))
    order = list(union); random.Random(SEED).shuffle(order)
    inv = [[c, desc.get(c, ("", ""))[0]] for c in order]
    no_desc = [c for c in order if c not in desc or not desc[c][0]]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=0))
    freq = Counter(c for v in per_split["train"].values() for c in v)
    stats = {"n_codes": len(inv), "n_without_description": len(no_desc), "codes_without_description": no_desc,
             "observed_per_split": {s: len(v) for s, v in observed.items()},
             "only_in": {s: len(observed[s] - set().union(*(observed[t] for t in SPLITS if t != s))) for s in SPLITS},
             "absent_from_train": sum(1 for c in union if freq[c] == 0), "categories_3char": len({c[:3] for c in union}),
             "chapters": len({c[0] for c in union}), "no_dot_codes": sum("." not in c for c in union),
             "codes_file": {"path": str(codes_path), "sha256": sha(codes_path), "n_codes": len(desc), "skipped_lines": skipped},
             "order": f"sorted(union of D codes in train+dev+test), random.Random({SEED}).shuffle", "seed": SEED,
             "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "script_sha256": sha(__file__), "inventory_sha256": sha(out / "inventory.json")}
    (out / "inventory_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    (out / "BUILD.txt").write_text(f"DT-006 CodiEsp-D inventory, built {stats['built_at']} by build_inventory.py (sha256 {stats['script_sha256']})\n"
                                   f"{stats['n_codes']} codes = the union of the D codes observed in train + dev + test (uppercased), Spanish descriptions "
                                   f"from {codes_path.name} (sha256 {stats['codes_file']['sha256']}); {stats['n_without_description']} without a description; "
                                   f"order: {stats['order']}\ninventory.json sha256 {stats['inventory_sha256']}\n")
    print(f"inventory: {stats['n_codes']} codes ({stats['n_without_description']} without a description); observed train / dev / test "
          f"{stats['observed_per_split']['train']} / {stats['observed_per_split']['dev']} / {stats['observed_per_split']['test']}; "
          f"{stats['absent_from_train']} absent from train; {stats['categories_3char']} categories; codes file {len(desc)} codes, "
          f"{len(skipped)} non-code lines skipped -> {out / 'inventory.json'}")


if __name__ == "__main__":
    main()
