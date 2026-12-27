#!/usr/bin/env python3
"""Build DT-018 A-attn teacher targets through fixed attention-mass pools."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from attribute_heads import load_model  # noqa: E402
from mistill import aattn as AA  # noqa: E402
from mistill import mech as M  # noqa: E402
from mistill import targets as TG  # noqa: E402
from mistill.tasks import get_task  # noqa: E402
from precompute_targets import mech_targets_for  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_layout(stored, built):
    if set(stored["phases"]) != set(built["phases"]):
        raise ValueError("phase coverage differs from the stored decision layout")
    for phase, old in stored["phases"].items():
        new = built["phases"][phase]
        expected = TG.stored_row_keys(old, stored["events"], "nearmiss")
        got = TG.stored_row_keys(new, built["events"], "nearmiss")
        if got != expected or TG.duplicate_keys(got):
            raise ValueError(f"{phase}: corrected row identities differ or repeat")
        if new["rows"] != old["rows"] or new["p"].shape != old["p"].shape:
            raise ValueError(f"{phase}: row layout differs")
        if torch.count_nonzero(new["c"]):
            raise ValueError(f"{phase}: attention-only targets contain write scalars")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", required=True)
    ap.add_argument("--pool-file", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="icd")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="")
    args = ap.parse_args(argv)
    ranked, data, traces, out = Path(args.ranked), Path(args.data), Path(args.traces), Path(args.out)
    task = get_task(args.task)
    cfg = json.loads((ranked / "mech_config.json").read_text())
    raw = AA.read_pool_file(args.pool_file, task.spec)
    model, tok = load_model(args.model, cfg["yarn_factor"])
    n_layers, n_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    pools = {kind: M.pool_tensors(pool, n_layers, n_heads, device=model.device) for kind, pool in raw.items()}
    layers = sorted({layer for pool in pools.values() for layer in pool})
    inv = task.load_inventory(data, tok, mode=cfg.get("event_mode", "char"))
    ns = SimpleNamespace(thinking=cfg.get("thinking", True), seed=0, window=cfg["window"], site=cfg.get("site", ""))
    manifest = {json.loads(line)["example_id"]: json.loads(line) for line in (data / "manifest.jsonl").read_text().splitlines() if line.strip()}
    files = sorted(ranked.glob("*.mech.pt"))
    if args.shard:
        index, count = (int(x) for x in args.shard.split("/"))
        files = files[index::count]
    todo = [path for path in files if not (out / path.name).is_file()]
    if args.limit:
        todo = todo[:args.limit]
    out.mkdir(parents=True, exist_ok=True)
    config = {"task": args.task, "k": 40, "tau_scale": 1.0, "window": cfg["window"], "event_mode": cfg.get("event_mode", "char"),
              "model": args.model, "yarn_factor": cfg["yarn_factor"], "thinking": ns.thinking,
              "n_layers": n_layers, "n_heads": n_heads, "layers": layers, "tok_fingerprint": TG.tokenizer_fingerprint(tok),
              "pools": raw, "dt018": {"control": "A-attn", "terms": ["attn"], "target_key": "nearmiss",
                                      "pool_rule": AA.POOL_RULE, "pool_file_sha256": sha256(args.pool_file),
                                      "causal_inputs": False, "ranked_layout_sha256": sha256(ranked / "mech_config.json")}}
    (out / "mech_config.json").write_text(json.dumps(config, indent=1))
    start = time.time()
    for index, path in enumerate(todo, 1):
        ex = path.name[:-len(".mech.pt")]
        stored = torch.load(path, weights_only=False, map_location="cpu")
        prompt = (data / ex / "prompt.txt").read_text()
        trace = (traces / "examples" / ex / "trace.txt").read_text()
        built = mech_targets_for(model, tok, prompt, trace, manifest[ex].get("gold", []), inv, ns, pools, layers, {},
                                 n_heads, task=task, ex=ex, terms=("attn",))
        if built is None:
            raise ValueError("a stored decision note has no attention-only plan")
        built.pop("_ctl")
        check_layout(stored, built)
        built["example_id"] = ex
        torch.save(built, out / f"{path.name}.tmp")
        (out / f"{path.name}.tmp").rename(out / path.name)
        if index % 10 == 0 or index == len(todo):
            print(f"AATTN_TARGETS {index}/{len(todo)} seconds={time.time() - start:.0f}", flush=True)
    print(f"AATTN_TARGET_SHARD_OK files={len(todo)} seconds={time.time() - start:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
