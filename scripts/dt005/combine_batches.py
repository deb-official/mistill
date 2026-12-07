#!/usr/bin/env python3
"""DT-005 (record §6.5): a combined VIEW of rendered batches and their runs, so a ranking reads one batch -- the proposed programming
r1 ranking batch is b0 + b2 (100 development tasks; b0 alone keeps 30 inputs with first-mention P2C under r1). The data view gets the
concatenated manifests (in the order given) and symlinks to each example's prompt dir, plus the first batch's api_inventory.json /
api_kinds.json / candidates.json (refused if the batches' copies differ); each run view gets symlinks to the examples and the
concatenated gen_meta.jsonl. Links are RELATIVE, so a view mirrored between clusters still resolves. Nothing is copied or regenerated;
an example id present twice is refused.

  python scripts/dt005/combine_batches.py --data-out $D/data/bigcodebench/screen/b02 --data $D/data/bigcodebench/screen/b0 $D/data/bigcodebench/screen/b2 \
      --run-out $A/DT-005/bigcodebench/TR-b02 --runs $A/DT-005/bigcodebench/TR-b0 $A/DT-005/bigcodebench_v2/TR-b2
"""
import argparse, filecmp, json, os
from pathlib import Path


def relink(target, link):
    """A RELATIVE symlink (replacing a stale one): the view resolves on either cluster's tree (AICR /work, Explorer /projects)."""
    rel = os.path.relpath(target, Path(link).parent.resolve())
    if os.path.lexists(link) and os.readlink(link) != rel:
        os.unlink(link)
    if not os.path.lexists(link):
        os.symlink(rel, link)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-out", required=True); ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--run-out", default=""); ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.data_out); out.mkdir(parents=True, exist_ok=True)
    man, seen = [], set()
    for d in map(Path, a.data):
        for l in (d / "manifest.jsonl").read_text().splitlines():
            if not l.strip():
                continue
            m = json.loads(l); ex = m["example_id"]
            assert ex not in seen, f"{ex} in two batches"; seen.add(ex)
            m["view_of"] = d.name; man.append(m)
            relink((d / ex).resolve(), out / ex)
    for f in ("api_inventory.json", "api_kinds.json", "candidates.json"):
        srcs = [Path(d) / f for d in a.data if (Path(d) / f).exists()]
        if srcs:
            assert all(filecmp.cmp(srcs[0], s, shallow=False) for s in srcs[1:]), f"{f} differs across the batches"
            relink(srcs[0].resolve(), out / f)
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    (out / "VIEW.json").write_text(json.dumps({"view_of": a.data, "n": len(man)}, indent=1))
    if a.run_out:
        ro = Path(a.run_out); (ro / "examples").mkdir(parents=True, exist_ok=True); meta = []
        for r in map(Path, a.runs):
            for e in (r / "examples").iterdir():
                if e.name in seen:
                    relink(e.resolve(), ro / "examples" / e.name)
            if (r / "gen_meta.jsonl").exists():
                meta += [l for l in (r / "gen_meta.jsonl").read_text().splitlines() if l.strip()]
        (ro / "gen_meta.jsonl").write_text("".join(l + "\n" for l in meta))
        (ro / "VIEW.json").write_text(json.dumps({"view_of": a.runs, "n_examples": len(list((ro / "examples").iterdir()))}, indent=1))
    print(f"view {out}: {len(man)} examples" + (f"; run view {a.run_out}" if a.run_out else ""))


if __name__ == "__main__":
    main()
