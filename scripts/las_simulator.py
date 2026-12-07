"""Leakage-Adjusted Simulatability (Wang et al. 2023, SCOTT) adapted to multi-label ICD coding
(DT-000 §0.3, fidelity tier).

One simulator for every arm: Qwen3-1.7B (no thinking), fine-tuned ONCE on the teacher's
training traces to map  note ⊕ rationale -> the teacher's answer  and, mixed in at equal
weight,  note -> the teacher's answer, so it can read a rationale but does not depend on one.
The candidate list is not given to the simulator (it would be 30k tokens); the simulator's
absolute F1 is low and irrelevant -- LAS is the difference.

Scoring an arm: for each test note, the simulator predicts the teacher's answer from
(note ⊕ the arm's rationale) and from (note) alone; per note
    LAS = microF1(sim(note ⊕ r), a_T) - microF1(sim(note), a_T)
with a_T the teacher's own final answer on that note (teacher-faithfulness LAS, as in the
paper). The note-only term is shared by all arms and cached. Per-note values are stored for the
paired tests. The rationale is the text between <think> and </think> of the arm's generation.

  train  --model Qwen3-1.7B --data dtk --traces TR-008 --out <sim dir>
  score  --sim <sim dir>/final --data dtk --traces TR-008 --generations <eval dir>/generations --out <file>
"""
from __future__ import annotations

import argparse, json, math, random, re, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimic_retriever import read_note  # noqa: E402
from mistill.metrics import set_prf  # noqa: E402
from pilot_teacher_mimic import CODE_RE  # noqa: E402

SYS = "You are a clinical coding simulator. Given a discharge summary and, if present, a coder's reasoning, output the ICD-10-CM diagnosis codes the coder assigned, as a JSON list."


def rationale_of(text):
    """The reasoning block only. A text with no opener but a closer (QwQ-32B's templates put `<think>` in the prompt, so
    its raw generations carry only `</think>`; DT-002 PLAN D8) yields the text BEFORE the closer -- before this guard the
    whole text, final answer included, was returned, which leaked the teacher's answer into the simulator's rows and into
    scoring. Texts with the opener (every DT-000 / DT-001 trace and generation) are handled exactly as before."""
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    if m:
        return m.group(1).strip()
    if "</think>" in text:
        return text.split("</think>", 1)[0].strip()
    return text.strip()


def sim_prompt(tok, note, rationale):
    user = f"DISCHARGE SUMMARY\n\n{note}\n\n" + (f"CODER'S REASONING\n\n{rationale}\n\n" if rationale else "") + "Codes assigned (JSON list):"
    kw = {"enable_thinking": False}
    try:
        return tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        return tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


def teacher_answer(traces, ex):
    r = json.loads((Path(traces) / "examples" / ex / "record.json").read_text())
    return r.get("pred", []), r


def cmd_train(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if args.bf16 else torch.float32, device_map=device, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    manifest = [json.loads(l) for l in (Path(args.data) / "manifest.jsonl").read_text().splitlines()]
    rows = []
    for m in manifest:
        if m.get("split", "train") != "train":
            continue
        ex = m["example_id"]
        rec = Path(args.traces) / "examples" / ex / "record.json"
        if not rec.exists():
            continue
        ans, r = teacher_answer(args.traces, ex)
        if not (r.get("answer_valid") and r.get("think_closed")):
            continue
        note = read_note(Path(args.data) / ex)
        rat = rationale_of((Path(args.traces) / "examples" / ex / "trace.txt").read_text())[: args.max_rationale_chars]
        target = json.dumps(ans)
        rows.append((sim_prompt(tok, note, rat), target))
        rows.append((sim_prompt(tok, note, ""), target))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_rows": len(rows)}, indent=1))
    print(f"simulator: {len(rows)} training rows (with/without rationale), {args.epochs} epochs", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(rows) / args.global_batch) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(int(0.05 * steps), 1), 0.5 * (1 + math.cos(math.pi * min(s / max(steps, 1), 1.0)))))
    rng = random.Random(args.seed); step = 0; t0 = time.time()
    for ep in range(args.epochs):
        order = list(range(len(rows))); rng.shuffle(order)
        for s in range(0, len(order), args.global_batch):
            batch = order[s:s + args.global_batch]; tot = 0.0
            for j in batch:
                p, t = rows[j]
                p_ids = tok(p, add_special_tokens=False).input_ids[-args.max_prompt_tokens:]
                t_ids = tok(t + tok.eos_token, add_special_tokens=False).input_ids
                x = torch.tensor([p_ids + t_ids], device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device != "cpu" and not args.bf16):
                    logits = model(x, logits_to_keep=len(t_ids) + 1).logits[0, :-1].float()
                loss = torch.nn.functional.cross_entropy(logits, x[0, len(p_ids):])
                (loss / len(batch)).backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0:
                print(f"ep {ep} step {step}/{steps} loss {tot / len(batch):.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.to(torch.bfloat16).save_pretrained(out / "final", safe_serialization=True); tok.save_pretrained(out / "final")
    print(f"saved {out / 'final'}", flush=True)
    return 0


@torch.no_grad()
def predict(model, tok, prompts, device, max_new=256, batch=4):
    outs = []
    tok.padding_side = "left"
    for s in range(0, len(prompts), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=False, truncation=True, max_length=12000).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for g in gen:
            text = tok.decode(g[enc.input_ids.shape[1]:], skip_special_tokens=True)
            m = re.search(r"\[[^\[\]]*\]", text)
            try:
                codes = [c for c in json.loads(m.group(0)) if isinstance(c, str)] if m else []
            except json.JSONDecodeError:
                codes = CODE_RE.findall(text)
            outs.append(list(dict.fromkeys(codes)))
    return outs


def note_only_cache(data, sim):
    """(path, dict) of the note-only predictions of simulator `sim` on set `data`, cached per SIMULATOR. The cache used
    to be named after the simulator's parent dir alone (las_note_only_las_sim.json), so DT-002's simulator
    (DT-002/las_sim/final) silently read DT-000's (DT-000/las_sim/final) note-only predictions and its LAS mixed two
    simulators (2026-10-13). The name now carries the run dir too and the dict records which simulator wrote it
    ("__simulator__"); DT-000's simulator keeps the legacy file every DT-000 / DT-001 LAS was scored with."""
    sim = Path(sim)
    tag = f"{sim.parent.parent.name}/{sim.parent.name}"
    cache_f = Path(data) / f"las_note_only_{sim.parent.parent.name}_{sim.parent.name}.json"
    legacy = Path(data) / f"las_note_only_{sim.parent.name}.json"
    if not cache_f.exists() and legacy.exists() and sim.parent.parent.name == "DT-000":
        cache_f = legacy
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    if cache.get("__simulator__", tag) != tag:
        raise ValueError(f"{cache_f} holds {cache['__simulator__']}'s note-only predictions, not {tag}'s")
    cache["__simulator__"] = tag
    return cache_f, cache


def cmd_score(args):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.sim)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.sim, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa").eval()
    manifest = [json.loads(l) for l in (Path(args.data) / "manifest.jsonl").read_text().splitlines()]
    items = [m for m in manifest if m.get("split", args.split) == args.split][: args.limit or None]
    cache_f, cache = note_only_cache(args.data, args.sim)
    res, todo = {}, []
    for m in items:
        ex = m["example_id"]
        g = Path(args.generations) / f"{ex}.txt"
        if not g.exists() or not (Path(args.traces) / "examples" / ex / "record.json").exists():
            continue
        note = read_note(Path(args.data) / ex)
        rat = rationale_of(g.read_text())[: args.max_rationale_chars]
        todo.append((ex, note, rat))
    with_r = predict(model, tok, [sim_prompt(tok, n, r) for _, n, r in todo], device)
    need = [(ex, n) for ex, n, _ in todo if ex not in cache]
    if need:
        for (ex, _), p in zip(need, predict(model, tok, [sim_prompt(tok, n, "") for _, n in need], device)):
            cache[ex] = p
        cache_f.write_text(json.dumps(cache))
    per = []
    for (ex, _, _), pr in zip(todo, with_r):
        a_t, _ = teacher_answer(args.traces, ex)
        f_r = set_prf(pr, a_t)[5]; f_0 = set_prf(cache[ex], a_t)[5]
        per.append({"example_id": ex, "f1_with_rationale": f_r, "f1_note_only": f_0, "las": f_r - f_0})
    las = sum(x["las"] for x in per) / max(len(per), 1)
    out = {"generations": args.generations, "simulator": args.sim, "note_only_cache": str(cache_f), "n": len(per), "LAS": las,
           "mean_f1_with_rationale": sum(x["f1_with_rationale"] for x in per) / max(len(per), 1),
           "mean_f1_note_only": sum(x["f1_note_only"] for x in per) / max(len(per), 1), "per_instance": per}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"LAS {las:+.4f} over {len(per)} notes (with rationale {out['mean_f1_with_rationale']:.3f}, note only {out['mean_f1_note_only']:.3f})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True); t.add_argument("--data", required=True); t.add_argument("--traces", required=True); t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=2); t.add_argument("--lr", type=float, default=1e-5); t.add_argument("--global-batch", type=int, default=8)
    t.add_argument("--max-prompt-tokens", type=int, default=10000); t.add_argument("--max-rationale-chars", type=int, default=20000)
    t.add_argument("--bf16", action="store_true"); t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--sim", required=True); s.add_argument("--data", required=True); s.add_argument("--traces", required=True)
    s.add_argument("--generations", required=True); s.add_argument("--split", default="test"); s.add_argument("--out", required=True)
    s.add_argument("--max-rationale-chars", type=int, default=20000); s.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    return cmd_train(args) if args.cmd == "train" else cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
