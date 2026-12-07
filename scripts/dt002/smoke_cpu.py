#!/usr/bin/env python3
"""Stage 1a items 1-2 (PLAN/DT-002-QWQ.md §6.1), CPU only: (1) QwQ-32B's and Qwen3-4B's tokenizers agree on len(tok), the
think-tag ids and TG.tokenizer_fingerprint; (2) QwQ's generation prompt ends with "<think>\\n", the trimmed dir's does
not and is otherwise identical, and on --n shortlist notes tok(orig_prompt) == tok(trimmed_prompt) + tok("<think>\\n")
(the prompt half of D8's identity; the trace half is tr009_normalize.py's check, run here too when --traces has the
notes). Also records the student's own generation prompt (Qwen3-4B emits the opener itself, so its stream is
student_prompt + "<think>\\n" + text, TR-008's convention). Writes --out; exit 1 on any failure.

  srun -p cpu -c 4 --mem=16G python scripts/dt002/smoke_cpu.py --teacher $D/models/QwQ-32B --teacher-trim $D/models/QwQ-32B-dt002 \\
      --student $D/models/Qwen3-4B --data $D/data/mimic4/dtk --n 4 --traces $D/artifacts/TR-009 --out $D/artifacts/DT-002/smoke/cpu_checks.json
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from transformers import AutoTokenizer  # noqa: E402
from mistill import targets as TG  # noqa: E402

OPENER = "<think>\n"


def gen_prompt(tok, text, thinking):
    kw = {"enable_thinking": True} if thinking else {}
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True); ap.add_argument("--teacher-trim", required=True); ap.add_argument("--student", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--n", type=int, default=4); ap.add_argument("--traces", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tq, tt, ts = (AutoTokenizer.from_pretrained(p) for p in (args.teacher, args.teacher_trim, args.student))
    ids = lambda t, s: t(s, add_special_tokens=False).input_ids
    r = {"len_tok": {"qwq": len(tq), "trim": len(tt), "student": len(ts)},
         "think_ids": {k: (t.convert_tokens_to_ids("<think>"), t.convert_tokens_to_ids("</think>")) for k, t in (("qwq", tq), ("trim", tt), ("student", ts))},
         "fingerprint": {k: TG.tokenizer_fingerprint(t) for k, t in (("qwq", tq), ("trim", tt), ("student", ts))},
         "opener_ids": ids(tq, OPENER), "notes": []}
    man = [json.loads(l) for l in (Path(args.data) / "manifest.jsonl").read_text().splitlines()][: args.n]
    for m in man:
        ex = m["example_id"]; prompt = (Path(args.data) / ex / "prompt.txt").read_text()
        po, pt_, ps = gen_prompt(tq, prompt, False), gen_prompt(tt, prompt, False), gen_prompt(ts, prompt, True)
        row = {"example_id": ex, "orig_ends_with_opener": po.endswith(OPENER), "trim_ends_with_opener": pt_.endswith(OPENER),
               "trim_plus_opener_is_orig": pt_ + OPENER == po, "student_ends_with_opener": ps.endswith(OPENER), "student_tail": repr(ps[-40:]),
               "orig_tail": repr(po[-40:]), "trim_tail": repr(pt_[-40:])}
        io, it = ids(tq, po), ids(tt, pt_)
        row["prompt_identity"] = io == it + r["opener_ids"]; row["n_prompt_tokens"] = len(io)
        if args.traces:
            d = Path(args.traces) / "examples" / ex
            raw = (d / "trace.raw.txt").read_text() if (d / "trace.raw.txt").exists() else ((d / "trace.txt").read_text() if (d / "trace.txt").exists() else None)
            if raw is not None and raw.startswith("<think>"):
                raw = raw[len(OPENER):]
            if raw is not None:
                a = ids(tt, OPENER + raw); b = r["opener_ids"] + ids(tq, raw)
                row["trace_identity"] = a == b; row["stream_identity"] = (it + a) == (io + ids(tq, raw)); row["n_trace_tokens"] = len(ids(tq, raw))
        r["notes"].append(row)
    r["pass"] = {"len_equal": len({v for v in r["len_tok"].values()}) == 1, "think_ids_equal": len({v for v in r["think_ids"].values()}) == 1,
                 "fingerprint_equal": len({v for v in r["fingerprint"].values()}) == 1,
                 "orig_opener": all(n["orig_ends_with_opener"] for n in r["notes"]), "trim_no_opener": all(not n["trim_ends_with_opener"] for n in r["notes"]),
                 "trim_plus_opener": all(n["trim_plus_opener_is_orig"] for n in r["notes"]), "prompt_identity": all(n["prompt_identity"] for n in r["notes"]),
                 "trace_identity": all(n.get("trace_identity", True) for n in r["notes"]), "stream_identity": all(n.get("stream_identity", True) for n in r["notes"]),
                 "student_no_opener_in_prompt": all(not n["student_ends_with_opener"] for n in r["notes"])}
    r["verdict"] = "PASS" if all(r["pass"].values()) else "FAIL"; r["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True); Path(args.out).write_text(json.dumps(r, indent=1))
    print(f"cpu smoke: len {r['len_tok']}, think ids {r['think_ids']['qwq']}, fingerprints {r['fingerprint']}, checks {r['pass']} -> {r['verdict']}", flush=True)
    sys.exit(0 if r["verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
