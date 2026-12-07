"""Run pilot prompts through the Claude API and record full traces.

Records per LOGBOOK.md §2.2: dumps the executed config, saves every response block
(thinking summary, visible CoT text), usage, timing; writes manifest + metrics.

HARD GUARD: refuses to run on anything under a path containing 'mimic'. The PhysioNet
DUA prohibits sending MIMIC data to external APIs. Synthetic vignettes and public
Wikipedia data only.

Usage:
  .venv/bin/python scripts/pilot_run_api.py --run-id TR-001 \
      --manifest data/synthetic/pilot/pilot_manifest.jsonl \
      --prompts-dir data/synthetic/pilot
"""
import argparse, hashlib, json, re, subprocess, time
from pathlib import Path
import anthropic, yaml

MODEL = "claude-opus-5"
MAX_TOKENS = 16000
THINKING = {"type": "adaptive", "display": "summarized"}
OUTPUT_CONFIG = {"effort": "high"}

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--prompts-dir", required=True)
ap.add_argument("--out-root", default="artifacts")
ap.add_argument("--parser", choices=["icd", "titles"], default="icd",
                help="how to extract predictions from the answer tail")
args = ap.parse_args()

for p in (args.manifest, args.prompts_dir):
    if "mimic" in str(Path(p).resolve()).lower():
        raise SystemExit("REFUSED: MIMIC data must not be sent to external APIs "
                         "(PhysioNet DUA). Use synthetic or public data for API runs.")

out = Path(args.out_root) / args.run_id
out.mkdir(parents=True, exist_ok=True)
(out / "responses").mkdir(exist_ok=True)

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip())

records = [json.loads(l) for l in open(args.manifest)]
config = dict(run_id=args.run_id, model=MODEL, max_tokens=MAX_TOKENS, thinking=THINKING,
              output_config=OUTPUT_CONFIG, manifest=args.manifest,
              manifest_sha256=sha256(Path(args.manifest)),
              code_commit=commit, working_tree_dirty=dirty,
              n_prompts=len(records), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
(out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

client = anthropic.Anthropic()
metrics = []
for rec in records:
    vid = rec.get("vid") or f"note{rec['pilot_idx']}_{rec['note_id']}_{rec['variant']}"
    pf = next(Path(args.prompts_dir).glob(f"{vid}*.txt"))
    prompt = pf.read_text()
    print(f"--- {vid} ({len(prompt)//4:,}~tokens) ...", flush=True)
    t0 = time.time()
    with client.messages.stream(
        model=MODEL, max_tokens=MAX_TOKENS, thinking=THINKING,
        output_config=OUTPUT_CONFIG,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        resp = stream.get_final_message()
    wall = time.time() - t0

    blocks = [{"type": b.type,
               "text": getattr(b, "text", None) or getattr(b, "thinking", None)}
              for b in resp.content]
    text = "".join(b.text for b in resp.content if b.type == "text")
    m = re.search(r"final answer[:\s]*(.+)$", text, re.I | re.S)
    tail = (m.group(1) if m else text[-2000:])
    if args.parser == "icd":
        predicted = sorted(set(re.findall(r"\b[A-TV-Z]\d[0-9A-Z]*\.\d[0-9A-Z]*\b", tail)))
    else:  # titles: exact-match answer fragments against the prompt's candidate list
        cands = re.findall(r"^- (.+)$", prompt.split("=== CANDIDATE TITLES")[1], re.M)
        norm = lambda t: re.sub(r"\s+", " ", t).strip().lower().rstrip(".")
        frags = {norm(x) for x in re.split(r"[;\n]", tail) if x.strip()}
        frags = {re.sub(r"^[*\-\u2022\s]+|[*\s]+$", "", f) for f in frags}
        predicted = sorted({c for c in cands if norm(c) in frags})
    gold = set(rec["gold"])
    nm = set(c for v in [rec["near_miss"]] for c in (v if isinstance(v, list) else [x for xs in v.values() for x in xs]))
    tp = len(gold & set(predicted))
    res = dict(vid=vid, prompt_sha256=sha256(pf), wall_s=round(wall, 1),
               stop_reason=resp.stop_reason,
               input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
               predicted=predicted, gold=sorted(gold),
               tp=tp, fp=len(set(predicted) - gold), fn=len(gold - set(predicted)),
               near_miss_predicted=sorted(set(predicted) & nm),
               precision=round(tp / len(predicted), 3) if predicted else 0.0,
               recall=round(tp / len(gold), 3))
    (out / "responses" / f"{vid}.json").write_text(json.dumps(dict(result=res, blocks=blocks), indent=2))
    metrics.append(res)
    print(f"    {wall:.0f}s  out={res['output_tokens']:,}tok  "
          f"P={res['precision']} R={res['recall']}  near-miss-FPs={res['near_miss_predicted']}")

(out / "metrics.json").write_text(json.dumps(metrics, indent=2))
(out / "manifest.json").write_text(json.dumps(dict(
    config_sha256=sha256(out / "config.yaml"),
    responses={f.name: sha256(f) for f in sorted((out / "responses").glob("*.json"))},
), indent=2))
print(f"\nrun {args.run_id} complete → {out}")
