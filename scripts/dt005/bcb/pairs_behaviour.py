#!/usr/bin/env python3
"""DT-005 programming screen, additional test (record §1.7, the functional angle): does the model CHANGE its API choice when the
requirement changes? Host side, three subcommands (no task code runs on the host):
  render --pairs <pairs.json> --out <dir> --n 4   -> a batch with every pair's ORIGINAL and DERIVED prompt x n samples (seed = index),
                                                     the screen's prompt v1 (bigcodebench.build_prompt), api_inventory.json copied
  prep   --pairs ... --runs <TR dir> [<ST dir>] --run <sandbox run dir>   -> gen_tasks.jsonl with each program and the matching tests
  read   --pairs ... --runs ... --run <sandbox run dir> --out <json>      -> per pair and version: pass rate, P(uses the original API),
                                                     P(uses the derived API) -- classify_ab on the final code
"""
import argparse, hashlib, json, shutil, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from mistill.tasks import bigcodebench as bcb   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("render", "prep", "read")); ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", default=""); ap.add_argument("--n", type=int, default=4); ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--run", default=""); ap.add_argument("--inventory", default="")
    a = ap.parse_args()
    pairs = {p["id"]: p for p in json.loads(Path(a.pairs).read_text())}
    if a.cmd == "render":
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True); man = []
        for pid, p in pairs.items():
            for ver, cp in (("orig", p["original_prompt"]), ("der", p["derived_prompt"])):
                prompt, _ = bcb.build_prompt({"complete_prompt": cp})
                for k in range(a.n):
                    ex = f"{pid}_{ver}_s{k}"
                    (out / ex).mkdir(exist_ok=True); (out / ex / "prompt.txt").write_text(prompt)
                    man.append({"example_id": ex, "split": "dev", "set": out.name, "gold": {"task_id": p["base"], "pair": pid, "version": ver},
                                "source_id": p["base"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
        (out / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
        shutil.copy(a.inventory, out / "api_inventory.json"); print(f"{len(man)} prompts -> {out}"); return
    run = Path(a.run); run.mkdir(parents=True, exist_ok=True)
    if a.cmd == "prep":
        n = 0
        with open(run / "gen_tasks.jsonl", "w") as f:
            for R in a.runs:
                for d in sorted((Path(R) / "examples").iterdir()):
                    rec = json.loads((d / "record.json").read_text()); g = rec["gold"]; p = pairs[g["pair"]]
                    test = p["original_test"] if g["version"] == "orig" else p["derived_test"]
                    f.write(json.dumps({"key": f"{Path(R).name}/{d.name}", "task_id": p["base"], "solution": rec["pred"] if rec["answer_valid"] else "",
                                        "test": test, "entry_point": p["entry_point"]}) + "\n"); n += 1
        print(f"prep: {n} programs"); return
    res = {}
    for l in (run / "results_gen.jsonl").read_text().splitlines():
        if l.strip():
            j = json.loads(l); res[j["key"]] = j
    table = {}
    for R in a.runs:
        agg = defaultdict(lambda: {"n": 0, "pass": 0, "uses_orig_api": 0, "uses_der_api": 0})
        for d in sorted((Path(R) / "examples").iterdir()):
            rec = json.loads((d / "record.json").read_text()); g = rec["gold"]; p = pairs[g["pair"]]
            code = rec["pred"] if rec["answer_valid"] else ""
            ab = bcb.classify_ab(code, p["flip"][0], p["flip"][1])
            c = agg[f"{g['pair']}:{g['version']}"]; c["n"] += 1
            c["pass"] += int(res.get(f"{Path(R).name}/{d.name}", {}).get("status") == "pass")
            c["uses_orig_api"] += int(ab in ("A_only", "both")); c["uses_der_api"] += int(ab in ("B_only", "both"))
        table[Path(R).name] = dict(agg)
    Path(a.out).write_text(json.dumps(table, indent=1)); print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
