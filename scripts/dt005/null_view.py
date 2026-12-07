"""DT-005 screen: a VIEW of an attribution run dir (symlinks) holding only the inputs that carry NULL events. read_attribution's
contrast stacks every input's NULL baseline; under bigcodebench_t / _tci an input whose final code makes no module-qualified call
has no NULL events (the final-site extractor samples them from the called modules' first tokens) while its reasoning still yields
trace-site events -- such an input has no baseline, so it is left out of the ranking (counted), and the shared reader stays as pinned.

  python scripts/dt005/null_view.py $O/HD-rank-b0 $O/HD-rank-b0.nullview
  python scripts/read_attribution.py --contrast --run-dir $O/HD-rank-b0.nullview --site trace --out $O/HD-rank-b0/head_sets_contrast_trace.json
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from read_attribution import Note   # noqa: E402


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    kept, left = 0, []
    for d in sorted(src.iterdir()):
        if not (d / "attr.npz").exists():
            continue
        if (Note(d).kind == "NULL").any():
            link = dst / d.name                                     # RELATIVE links: the view resolves on either cluster's tree
            target = os.path.relpath(d.resolve(), dst.resolve())
            if os.path.lexists(link) and os.readlink(link) != target:
                link.unlink()
            if not os.path.lexists(link):
                link.symlink_to(target)
            kept += 1
        else:
            left.append(d.name)
    print(f"null view {dst.name}: {kept} inputs kept; {len(left)} without NULL events left out of the ranking: {' '.join(left)}")


if __name__ == "__main__":
    main()
