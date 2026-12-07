#!/usr/bin/env python3
"""DT-005 programming screen: render a development batch of BigCodeBench (v0.1.4 `complete`) into the layout every consumer reads:
<out>/manifest.jsonl, <out>/<example_id>/prompt.txt (the adapter's build_prompt: complete_prompt + instruction v1),
<out>/api_inventory.json (the frozen inventory, copied), <out>/RENDER.json. Inputs: the frozen split (split_v1/split.json: dev_order)
and the canonical verification (results_r1/r2). Declared exclusion (record §3.4): a dev task whose canonical solution does not pass
in BOTH verification rounds is skipped and the next task of the frozen order is taken (model-independent). Public data.

  python scripts/dt005/bcb/render_bcb.py --bcb $D/data/bigcodebench --canonical $A/DT-005/code/canonical --offset 0 --n 50 \
      --tok $D/models/Qwen3-14B --out $D/data/bigcodebench/screen/b0
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from mistill.tasks import bigcodebench as bcb   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bcb", required=True); ap.add_argument("--canonical", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--n", type=int, default=50); ap.add_argument("--tok", required=True)
    ap.add_argument("--take", action="append", default=[],
                    help="record §6.5: dev:<a>:<b> (usable dev positions) or heldout_v1:<allocation> (split_v1/heldout_order_v1.json), "
                         "repeatable and in order; replaces --offset / --n")
    args = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tok)
    B, C, out = Path(args.bcb), Path(args.canonical), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    split = json.loads((B / "split_v1" / "split.json").read_text())
    order = split["dev_order"]
    ok = {}
    for r in ("r1", "r2"):
        for l in (C / f"results_{r}.jsonl").read_text().splitlines():
            if l.strip():
                j = json.loads(l); ok[j["task_id"]] = ok.get(j["task_id"], True) and j["status"] == "pass"
    excluded = [t for t in order if not ok.get(t, False)]
    usable = [t for t in order if ok.get(t, False)]
    pick, pool = usable[args.offset: args.offset + args.n], {}
    if args.take:
        pick, ho = [], None
        for spec in args.take:
            src, *rest = spec.split(":")
            if src == "dev":
                part = usable[int(rest[0]):int(rest[1])]
            elif src == "heldout_v1":
                ho = ho or json.loads((B / "split_v1" / "heldout_order_v1.json").read_text())
                part = ho["allocation"][rest[0]]
            else:
                raise SystemExit(f"--take {spec}: unknown source")
            pick += part; pool.update({t: spec for t in part})
        assert len(set(pick)) == len(pick), "a task taken twice"
    df = pd.read_parquet(B / "raw" / "v0.1.4.parquet").set_index("task_id")
    man, stats = [], []
    for t in pick:
        r = df.loc[t]
        ex = "bcb" + t.split("/")[-1].zfill(4)
        prompt, spans = bcb.build_prompt({"task_id": t, "complete_prompt": r["complete_prompt"]})
        (out / ex).mkdir(exist_ok=True); (out / ex / "prompt.txt").write_text(prompt)
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        n = len(tok(chat, add_special_tokens=False).input_ids)
        man.append({"example_id": ex, "split": "dev", "set": out.name, "gold": {"task_id": t}, "source_id": t, "libs": r["libs"],
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), **({"pool": pool[t]} if pool else {})})
        stats.append({"example_id": ex, "task_id": t, "n_prompt_tokens": n})
    (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    shutil.copy(B / "api_inventory.json", out / "api_inventory.json")
    if (B / "api_kinds.json").exists():
        shutil.copy(B / "api_kinds.json", out / "api_kinds.json")                  # bigcodebench_tci_r1 reads it beside the inventory
    pt = sorted(s["n_prompt_tokens"] for s in stats)
    summ = {"task": "bigcodebench", "n": len(man), "offset": args.offset, "take": args.take, "prompt_version": bcb.PROMPT_VERSION, "adapter": bcb.ADAPTER_VERSION,
            "excluded_dev_canonical_nonpass": excluded, "prompt_tokens_p50": pt[len(pt) // 2], "prompt_tokens_max": pt[-1], "per_example": stats}
    (out / "RENDER.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_example"}, indent=1))


if __name__ == "__main__":
    main()
