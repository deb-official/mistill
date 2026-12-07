"""Evaluate a student (or the teacher, or a base checkpoint) on the test split (DT-000 §0.3).

Per example: generation from the shortlist prompt (chat template; thinking mode for Qwen3
students) under the TEACHER'S decoding -- temperature 0.6 / top-p 0.95 / top-k 20, seeded per
example, cap 16,384 tokens: Qwen3's documented thinking-mode setting (its model card warns that
greedy decoding gives "endless repetitions" in thinking mode, which is exactly what the pilot
showed: 24/24 capped loops), and the same cap the teacher had, so a student that reproduces the
teacher's traces (median 6.1k tokens on the shortlist, 49% above 6,144) is not truncated.
The same setting for every arm and both students. The final answer is parsed exactly as for
the teacher (pilot_teacher_mimic.parse_answer: JSON list after </think>, codes restricted to
the candidate set), then

  external   micro / macro F1, head / tail macro-F1, P@8, P@15, PSP@8/15, PSnDCG@8/15
             (propensities from the MIMIC-IV train split, computed once and cached in the
             data dir as propensities.json)
  fidelity   teacher-trace perplexity under the model (teacher-forced pass over the
             teacher's trace), BLEU-4 between the teacher's trace and the model's trace
  LAS        by las_simulator.py, from the predictions file this writes

Per-instance values are stored with the predictions so read_dt.py can run paired
bootstrap / Wilcoxon between arms on identical instances. Resumable per example.
Generation runs in vLLM (scripts/vllm_generate.py, envs/opd) and falls back to HF generate
in small left-padded batches with the same sampling; both write the same files.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistill.metrics import head_tail_macro_f1, macro_f1, micro_f1, propensities, ranking_report  # noqa: E402
from mistill.rope import yarn_config  # noqa: E402
from mistill.tasks import TASK_NAMES, get_task  # noqa: E402
from train_student import chat_prefix, encode_sequence, log  # noqa: E402


def bleu4(hyp, ref):
    """Corpus-free sentence BLEU-4 with brevity penalty, on whitespace tokens (no smoothing)."""
    h, r = hyp.split(), ref.split()
    if not h or not r:
        return 0.0
    logp = 0.0
    for n in range(1, 5):
        hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        match = sum(min(c, rc[g]) for g, c in hc.items())
        total = max(sum(hc.values()), 1)
        if match == 0:
            return 0.0
        logp += math.log(match / total) / 4
    bp = 1.0 if len(h) > len(r) else math.exp(1 - len(r) / len(h))
    return bp * math.exp(logp)


def train_propensities(data, csv, inventory):
    cache = Path(data) / "propensities.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import re
    import pandas as pd
    df = pd.read_csv(csv, usecols=["icd10_diag", "split"])
    df = df[df.split == "train"]
    labels = [c for c, _ in inventory]
    lab = set(labels)
    rows = [[c for c in re.findall(r"'([^']+)'", s) if c in lab] for s in df.icd10_diag.fillna("[]")]
    prop = propensities(rows, labels)
    counts = Counter(c for r in rows for c in r)
    cache.write_text(json.dumps({"propensities": prop, "train_counts": {c: counts.get(c, 0) for c in labels}, "n_train": len(rows)}))
    return json.loads(cache.read_text())


@torch.no_grad()
def trace_ppl(model, tok, prompt, trace, thinking, device):
    ids, n_prompt, _, _ = encode_sequence(tok, prompt, trace, thinking)
    x = torch.tensor([ids], device=device)
    T = len(ids) - n_prompt
    logits = model(x, logits_to_keep=T + 1).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, x[0, n_prompt:], reduction="mean")
    return float(torch.exp(nll)), T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="shortlist set with the test split")
    ap.add_argument("--traces", required=True, help="teacher run dir (for fidelity)")
    ap.add_argument("--csv", default="", help="raw MIMIC csv for propensities (needed once per data dir)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=16384, help="the teacher's cap")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="per-example seed = seed + index in the split")
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="static YaRN on the model (Qwen3-4B: 2)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--vllm-python", default="", help="python of a venv with vLLM: generate there first (scripts/vllm_generate.py), score here")
    ap.add_argument("--task", choices=TASK_NAMES, default="icd", help="task registry entry (mistill.tasks); icd = the existing path (parser, set metrics, propensities)")
    args = ap.parse_args()
    task = get_task(args.task)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    manifest = [json.loads(l) for l in (data / "manifest.jsonl").read_text().splitlines()]
    items = [m for m in manifest if m.get("split", args.split) == args.split]
    if args.limit:
        items = items[: args.limit]
    valid = task.valid_set(data)
    prop = None
    if task.spec.name == "icd":
        inventory = json.loads((data / "inventory.json").read_text())
        prop = train_propensities(data, args.csv, inventory) if args.csv or (data / "propensities.json").exists() else None

    pred_f = out / "predictions.jsonl"
    done = {}
    if pred_f.exists():
        for l in pred_f.read_text().splitlines():
            r = json.loads(l); done[r["example_id"]] = r
    todo = [m for m in items if m["example_id"] not in done]
    log(f"{len(items)} {args.split} examples, {len(done)} done, {len(todo)} to generate")
    if todo and args.vllm_python:
        import subprocess
        cmd = [args.vllm_python, str(Path(__file__).parent / "vllm_generate.py"), "--model", args.model, "--data", str(data), "--split", args.split,
               "--out", str(out), "--max-new-tokens", str(args.max_new_tokens), "--temperature", str(args.temperature), "--top-p", str(args.top_p),
               "--top-k", str(args.top_k), "--seed", str(args.seed), "--yarn-factor", str(args.yarn_factor)] + (["--thinking"] if args.thinking else []) + (["--limit", str(args.limit)] if args.limit else [])
        log("generating with vLLM: " + " ".join(cmd))
        rc = subprocess.run(cmd).returncode                            # generations it wrote are kept either way
        if rc != 0:
            log(f"vLLM generation failed (rc={rc}); falling back to HF generate for the rest")
    gen_meta = {}
    if (out / "gen_meta.jsonl").exists():
        for l in (out / "gen_meta.jsonl").read_text().splitlines():
            g = json.loads(l); gen_meta[g["example_id"]] = g
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    if todo and torch.cuda.is_available():
        for _ in range(60):                                          # the vLLM engine's memory is released a moment after its process dies
            free, total = torch.cuda.mem_get_info(0)
            if free > 0.6 * total:
                break
            time.sleep(2)
        log(f"GPU free {free / 2**30:.0f} GiB of {total / 2**30:.0f} before scoring")
    if todo:
        tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa", **yarn_config(args.model, args.yarn_factor)).eval()
        index = {m["example_id"]: i for i, m in enumerate(items)}
        for s in range(0, len(todo), args.batch):
            if args.stop_after and time.time() - t0 > args.stop_after:
                log("wall budget spent; rerun to resume"); break
            batch = todo[s:s + args.batch]
            prompts = [(data / m["example_id"] / "prompt.txt").read_text() for m in batch]
            pre = [(out / "generations" / f"{m['example_id']}.txt") for m in batch]
            if all(p_.exists() for p_ in pre):                       # generated already (vLLM or an earlier pass)
                gen = None
            else:
                texts = [chat_prefix(tok, p, args.thinking) for p in prompts]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                sample = args.temperature > 0
                torch.manual_seed(args.seed + index[batch[0]["example_id"]])          # HF batches share one stream; vLLM seeds per example
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=sample, pad_token_id=tok.pad_token_id,
                                         **({"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k} if sample else {}))
            for i_, (m, p) in enumerate(zip(batch, prompts)):
                if gen is None:
                    text = pre[i_].read_text(); gm = gen_meta.get(m["example_id"], {})
                    n_new, hit = gm.get("n_gen_tokens", len(tok(text, add_special_tokens=False).input_ids)), gm.get("finish") == "length"
                else:
                    new = gen[i_][enc.input_ids.shape[1]:]
                    text = tok.decode(new, skip_special_tokens=True)
                    n_new = int((new != tok.pad_token_id).sum()); hit = n_new >= args.max_new_tokens      # per row, not the batch's longest
                pred, ok = task.parse_answer(text, valid, thinking=args.thinking, truncated=bool(hit))
                tr_path = Path(args.traces) / "examples" / m["example_id"] / "trace.txt"
                teacher_trace = tr_path.read_text() if tr_path.exists() else ""
                ppl, n_tr = trace_ppl(model, tok, p, teacher_trace, args.thinking, device) if teacher_trace else (float("nan"), 0)
                rec = {"example_id": m["example_id"], "gold": m["gold"], "pred": pred, "answer_valid": ok,
                       "n_gen_tokens": int(n_new), "hit_cap": bool(hit),
                       "teacher_trace_ppl": ppl, "n_teacher_trace_tokens": n_tr,
                       "bleu4_vs_teacher": bleu4(text, teacher_trace) if teacher_trace else float("nan"),
                       "retriever_recall": m.get("retriever_recall")}
                (out / "generations").mkdir(exist_ok=True)
                (out / "generations" / f"{m['example_id']}.txt").write_text(text)
                with open(pred_f, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done[m["example_id"]] = rec
            log(f"  {len(done)}/{len(items)} ({time.time() - t0:.0f}s)")
    rows = [done[m["example_id"]] for m in items if m["example_id"] in done]
    if len(rows) < len(items):
        log(f"incomplete: {len(rows)}/{len(items)}; metrics not written"); return 0
    decoding = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed, "max_new_tokens": args.max_new_tokens,
                "yarn_factor": args.yarn_factor, "backend": "vllm" if gen_meta else "hf"}
    if task.spec.name != "icd":                                           # DT-004: the task's own scorer (official semantics; every question counts)
        res = {"model": args.model, "split": args.split, "task": task.spec.name, "decoding": decoding, **task.aggregate(rows),
               "teacher_trace_ppl_median": float(sorted(r["teacher_trace_ppl"] for r in rows)[len(rows) // 2]),
               "bleu4_mean": sum(r["bleu4_vs_teacher"] for r in rows) / len(rows)}
        res["per_instance"].update({"ppl": [r["teacher_trace_ppl"] for r in rows], "bleu4": [r["bleu4_vs_teacher"] for r in rows]})
        (out / "metrics.json").write_text(json.dumps(res, indent=1))
        log(f"{task.spec.name}: answer F1 {res['answer_f1']:.4f} EM {res['answer_em']:.4f} valid {res['answer_valid_rate']:.2f} "
            f"cap {res['hit_cap_rate']:.2f} PPL {res['teacher_trace_ppl_median']:.2f} BLEU4 {res['bleu4_mean']:.3f}")
        return 0
    preds, golds = [r["pred"] for r in rows], [r["gold"] for r in rows]
    mi, ma = micro_f1(preds, golds), macro_f1(preds, golds)
    res = {"model": args.model, "n": len(rows), "split": args.split,
           "decoding": decoding,
           "micro_f1": mi["micro_f1"], "micro_p": mi["micro_p"], "micro_r": mi["micro_r"], "macro_f1": ma["macro_f1"],
           "answer_valid_rate": sum(r["answer_valid"] for r in rows) / len(rows),
           "hit_cap_rate": sum(r["hit_cap"] for r in rows) / len(rows),
           "mean_gen_tokens": sum(r["n_gen_tokens"] for r in rows) / len(rows),
           "teacher_trace_ppl_median": float(sorted(r["teacher_trace_ppl"] for r in rows)[len(rows) // 2]),
           "bleu4_mean": sum(r["bleu4_vs_teacher"] for r in rows) / len(rows),
           "per_instance": {"micro_f1": mi["per_instance_f1"], "ppl": [r["teacher_trace_ppl"] for r in rows], "bleu4": [r["bleu4_vs_teacher"] for r in rows]}}
    if prop:
        rk = ranking_report(preds, golds, prop["propensities"], ks=(8, 15))
        res.update({k: v for k, v in rk.items() if not k.startswith("per_instance")})
        res["per_instance"].update({k: v for k, v in rk.items() if k.startswith("per_instance")})
        res.update(head_tail_macro_f1(preds, golds, prop["train_counts"]))
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    log(f"micro-F1 {res['micro_f1']:.4f} macro-F1 {res['macro_f1']:.4f} valid {res['answer_valid_rate']:.2f} "
        f"PPL {res['teacher_trace_ppl_median']:.2f} BLEU4 {res['bleu4_mean']:.3f}" + (f" PSP@15 {res['PSP@15']:.4f}" if prop else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
