"""DT-004 selection view: the pinned select_lambda.py skips any eval whose metrics.json says split != 'val' (a guard written for the
clinical layout); MuSiQue's mq_val is its own data dir whose rows carry the source split 'train'. For each cell whose verify_eval record is
PASS and whose predictions cover exactly the mq_val ids, make <view>/<cell>/ with every file symlinked to the real evaluation except
metrics.json, a copy whose only change is split -> 'val' (+ split_source / view_of). F1 and validity are read from the untouched values.
Then: select_lambda.py --eval-dir <view> --task musique --family <fam> --tie-rule smaller --tie 0.017 --valid-floor 0.95 (the pinned selector).
  python scripts/dt004/select_view.py $A/DT-004/eval/_selview_<fam>_s0 <mech_mq | mech_mq_randheads_pool0>"""
import json, os, sys
from pathlib import Path
D = Path(os.environ["MISTILL_DURABLE"]); A = D / "artifacts"; EV = A / "DT-004/eval"; VIEW = Path(sys.argv[1]); fam = sys.argv[2]
ids = {json.loads(l)["example_id"] for l in (D / "data/musique/mq_val" / "manifest.jsonl").read_text().splitlines() if l.strip()}
VIEW.mkdir(parents=True, exist_ok=True)
for d in sorted(EV.iterdir()):
    n = d.name
    if not (n.startswith(f"Qwen3-4B__{fam}_l") and n.endswith("__s0_val")):
        continue
    rest = n[len(f"Qwen3-4B__{fam}_l"):-len("__s0_val")]
    if not rest.replace(".", "").isdigit():
        continue                                   # another family whose name extends this prefix
    v = EV / "_verify" / f"{n}.json"
    ok = v.exists() and json.loads(v.read_text()).get("verdict") == "PASS"
    pred = {json.loads(l)["example_id"] for l in (d / "predictions.jsonl").read_text().splitlines() if l.strip()}
    if not ok or pred != ids:
        print(f"NOT IN VIEW {n}: verify {'PASS' if ok else 'missing/FAIL'}, ids equal {pred == ids}"); continue
    out = VIEW / n; out.mkdir(exist_ok=True)
    for f in d.iterdir():
        if f.name != "metrics.json" and not (out / f.name).exists():
            os.symlink(f, out / f.name)
    m = json.loads((d / "metrics.json").read_text())
    m["split_source"], m["split"], m["view_of"] = m.get("split"), "val", str(d)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(f"view {n}: F1 {m['answer_f1']:.4f} valid {m['answer_valid_rate']:.4f}")
