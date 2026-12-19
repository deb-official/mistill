"""DT-013 stage 1 (PLAN/DT-013-MCD.md §3.1): MCD's transcoders, and the teacher's layer-0 MLP inputs the circuit
loss reads, from one pass of each model over the training corpus.

Upstream (trainer.py MetaCircuitKDTrainer.train, stage 1) trains four transcoders one after another -- teacher layer
0, teacher layer L-1, student layer 0, student layer L-1 -- each for "1ep" (one pass over the training set, one
sequence per step), each pass running the whole model to collect that one layer's MLP I/O. Here one pass per model
feeds both of its transcoders from the same forward: each transcoder sees the same sequences in the same order with
the same optimiser, so the result is the same as four passes (the transcoders never interact). The teacher pass also
stores the teacher's layer-0 MLP inputs at the rows stage 2 reads (the first 512 trace tokens and the decision
events), because MCD's teacher side is a fixed function of the frozen teacher and its frozen first-layer transcoder:
stage 2 then needs no teacher on the GPU, as our CoT-KD trainer does not.

  --side teacher : Qwen3-14B (YaRN x4, as its traces and targets) -> teacher_first.pt, teacher_last.pt,
                   teacher_rows/<example_id>.pt, teacher.done
  --side student : the BASE student (what our arms start from) -> student_first.pt, student_last.pt, student.done

Both sides read the corpus exactly as train_student.py's vanilla arm does (load_corpus with the logit targets, the
student-window length guard) and, with --rejected-traces, the base student's own generation for each prompt (the
"rejected" half of upstream's preference-format data; DT-000's DistiLLM-2 used the same files).

  python scripts/dt013/mcd_stage1.py --side teacher --model .../Qwen3-14B --student .../Qwen3-4B --yarn-factor 4 \
      --student-yarn 2 --thinking --data .../dtk --traces .../TR-008 --targets .../targets_dtk \
      --mech-targets .../targets_mech_dtk --rejected-traces .../Qwen3-4B__base_traingen/generations --out .../mcd_stage1/Qwen3-4B
  python scripts/dt013/mcd_stage1.py --dry-run --out /tmp/x       # tiny random models, synthetic sequences, CPU
"""
from __future__ import annotations

import argparse, hashlib, json, random, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import mcd_adapter as A  # noqa: E402


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ids_sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------ sequences
def real_sequences(args, tok, s_tok):
    """One dict per training note, in load_corpus order (upstream iterates its dataset in order, rank 0 first)."""
    import train_student as TS
    items = TS.load_corpus(args.data, args.traces, args.targets, args.split, args.limit, only=[x for x in args.only.split(",") if x])
    A.check_only(args.only.split(","), items)
    from mistill.rope import max_len
    max_seq = args.max_seq or max_len(args.student, args.student_yarn)
    thinking = True if args.side == "teacher" else args.thinking        # the teacher's sequence: attribute_heads.build_sequence
    for it in items:
        prompt, trace = it["prompt"].read_text(), it["trace"].read_text()
        n_s = len(s_tok(TS.chat_prefix(s_tok, prompt, args.thinking), add_special_tokens=False).input_ids) + len(s_tok(trace, add_special_tokens=False).input_ids)
        if n_s > max_seq:                                                # train_student.py's guard: this note does not train
            continue
        ids, n_prompt, off, text = TS.encode_sequence(tok, prompt, trace, thinking)
        rec = {"example_id": it["example_id"], "ids": ids, "n_prompt": n_prompt,
               "trace_offsets": torch.tensor([(a - len(text), b - len(text)) for a, b in off[n_prompt:]], dtype=torch.int32),
               "events": [], "rej_ids": None, "rej_n_prompt": None}
        if args.mech_targets:
            f = Path(args.mech_targets) / f"{it['example_id']}.mech.pt"
            if f.exists():
                m = torch.load(f, map_location="cpu", weights_only=False)
                if args.side == "teacher":
                    assert m["n_prompt"] == n_prompt, f"{it['example_id']}: mech targets' n_prompt {m['n_prompt']} != {n_prompt}"
                rec["events"] = [{"kind": e["kind"], "q": e["q"]} for e in m["events"]]
        if args.rejected_traces:
            f = Path(args.rejected_traces) / f"{it['example_id']}.txt"
            if f.exists():
                ys = f.read_text()
                n_r = len(s_tok(TS.chat_prefix(s_tok, prompt, args.thinking), add_special_tokens=False).input_ids) + len(s_tok(ys, add_special_tokens=False).input_ids)
                if n_r <= max_seq:
                    rids, rn, _, _ = TS.encode_sequence(tok, prompt, ys, thinking)
                    rec["rej_ids"], rec["rej_n_prompt"] = rids, rn
        yield rec


def synthetic_sequences(n, vocab, seed=0, prompt=(40, 60), trace=(30, 90), rejected=True):
    """Dry run: random token sequences with a few fake events (no data)."""
    g = random.Random(seed)
    for i in range(n):
        p, t = g.randint(*prompt), g.randint(*trace)
        ids = [g.randrange(vocab) for _ in range(p + t)]
        ev = [{"kind": k, "q": p + g.randrange(t)} for k in ("P1", "P2", "P2C", "NULL") for _ in range(2)]
        offs = torch.tensor([(3 * j, 3 * j + 3) for j in range(t)], dtype=torch.int32)
        rec = {"example_id": f"syn{i:03d}", "ids": ids, "n_prompt": p, "trace_offsets": offs, "events": ev,
               "rej_ids": None, "rej_n_prompt": None}
        if rejected and i % 3 != 2:                                       # some notes without a rejected half
            rt = g.randint(*trace)
            rec["rej_ids"], rec["rej_n_prompt"] = ids[:p] + [g.randrange(vocab) for _ in range(rt)], p
        yield rec


# ------------------------------------------------------------------ the pass
def mlp_io(inner, ids, layers, device):
    x = torch.tensor([ids], device=device)
    with torch.no_grad(), A.tap_mlp(inner, layers, outputs=True) as cap:
        inner(x)
    return cap


def run_pass(side, model, seqs, out, seed=307, n_features=None, dump_rows=True, log=log, ckpt_every=25, stop_after=0):
    """Train the side's first/last transcoders over `seqs` (one epoch, one sequence per step) and, on the teacher
    side, write teacher_rows/<ex>.pt. Resumable (a checkpoint every `ckpt_every` notes)."""
    L, TM = A.vendored()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    inner = getattr(model, "model", model)
    nl = len(A.decoder_layers(inner)); first, last = 0, nl - 1
    d = model.config.hidden_size
    dtype = next(model.parameters()).dtype                               # upstream: the transcoder takes the model's dtype
    dev = next(model.parameters()).device
    nf = n_features or A.hp("n_features")
    ck = out / f"stage1_{side}.ckpt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        tcs = {k: A.new_transcoder(TM, d, nf, dtype, dev) for k in ("first", "last")}
        trs = {k: A.StreamingTranscoderTrainer(TM, tcs[k]) for k in tcs}
        for k in tcs:
            tcs[k].load_state_dict(c["tc"][k]); trs[k].opt.load_state_dict(c["opt"][k]); trs[k].n = c["n"][k]; trs[k].updates = c["updates"][k]
        done_ids = set(c["done_ids"])
        log(f"{side}: resumed after {len(done_ids)} notes")
    else:
        tcs = {}
        for j, k in enumerate(("first", "last")):                       # upstream order: first, then last, per model
            torch.manual_seed(seed * 10 + (0 if side == "teacher" else 2) + j)
            tcs[k] = A.new_transcoder(TM, d, nf, dtype, dev)
        trs = {k: A.StreamingTranscoderTrainer(TM, tcs[k]) for k in tcs}
        done_ids = set()
    rows_dir = out / "teacher_rows"
    if side == "teacher" and dump_rows:
        rows_dir.mkdir(exist_ok=True)
    mf = open(out / f"metrics_{side}.jsonl", "a")
    model.eval()
    t0 = time.time(); n_new = 0
    for rec in seqs:
        ex = rec["example_id"]
        if ex in done_ids:
            continue
        if stop_after and time.time() - t0 > stop_after:
            break
        cap = mlp_io(inner, rec["ids"], [first, last], dev)
        T = len(rec["ids"]) - rec["n_prompt"]
        io = {k: (cap[l]["input"][0], cap[l]["output"][0]) for k, l in (("first", first), ("last", last))}
        rej = None
        if rec["rej_ids"] is not None:
            rej = mlp_io(inner, rec["rej_ids"], [first, last], dev)
            io = {k: (torch.cat([io[k][0], rej[l]["input"][0]]), torch.cat([io[k][1], rej[l]["output"][0]]))
                  for k, l in (("first", first), ("last", last))}
        mets = {k: trs[k].feed(*io[k]) for k in ("first", "last")}
        if side == "teacher" and dump_rows:
            r512 = A.first_answer_rows(rec["n_prompt"], T)
            rev = A.event_rows(rec["events"], rec["n_prompt"], T)
            rows = torch.unique(torch.cat([r512, rev])).sort().values
            x0 = cap[first]["input"][0][rows.to(dev)]
            d_rec = {"example_id": ex, "n_prompt": rec["n_prompt"], "n_trace": T, "ids_sha": ids_sha(rec["ids"]),
                     "trace_ids": torch.tensor(rec["ids"][rec["n_prompt"]:], dtype=torch.int32),
                     "trace_offsets": rec["trace_offsets"], "rows": rows, "x0": x0.to(torch.bfloat16).cpu(),
                     "first_rows": r512, "event_rows": rev, "rej": None}
            if rej is not None:
                Tr = len(rec["rej_ids"]) - rec["rej_n_prompt"]
                rr = A.first_answer_rows(rec["rej_n_prompt"], Tr)
                d_rec["rej"] = {"n_prompt": rec["rej_n_prompt"], "n_trace": Tr, "ids_sha": ids_sha(rec["rej_ids"]),
                                "rows": rr, "x0": rej[first]["input"][0][rr.to(dev)].to(torch.bfloat16).cpu()}
            torch.save(d_rec, rows_dir / f"{ex}.pt.tmp"); (rows_dir / f"{ex}.pt.tmp").replace(rows_dir / f"{ex}.pt")
        del cap, rej, io
        done_ids.add(ex); n_new += 1
        mf.write(json.dumps({"side": side, "n": len(done_ids), "tokens": mets["first"]["tokens"],
                             **{f"{k}_{m}": mets[k][m] for k in mets for m in ("mse_loss", "dead_features")},
                             "n_ids": len(rec["ids"]), "n_rej_ids": len(rec["rej_ids"]) if rec["rej_ids"] is not None else 0,
                             "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0,
                             "elapsed": time.time() - t0}) + "\n"); mf.flush()
        if len(done_ids) % 10 == 0:
            log(f"  {side} {len(done_ids)} notes; mse first {mets['first']['mse_loss']:.4g} last {mets['last']['mse_loss']:.4g} ({time.time() - t0:.0f}s)")
        if ckpt_every and len(done_ids) % ckpt_every == 0:
            torch.save({"tc": {k: tcs[k].state_dict() for k in tcs}, "opt": {k: trs[k].opt.state_dict() for k in trs},
                        "n": {k: trs[k].n for k in trs}, "updates": {k: trs[k].updates for k in trs}, "done_ids": sorted(done_ids)}, str(ck) + ".tmp")
            Path(str(ck) + ".tmp").replace(ck)
    else:
        for k in trs:
            trs[k].finish()
            A.save_transcoder(tcs[k], out / f"{side}_{k}.pt")
        (out / f"{side}.done").write_text(json.dumps({"notes": len(done_ids), "updates": {k: trs[k].updates for k in trs},
                                                      "layers": [first, last], "n_features": nf, "d_in": d, "dtype": str(dtype),
                                                      "seconds": time.time() - t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        ck.unlink(missing_ok=True)
        log(f"{side}: done, {len(done_ids)} notes, {trs['first'].updates} transcoder updates each")
        return True
    torch.save({"tc": {k: tcs[k].state_dict() for k in tcs}, "opt": {k: trs[k].opt.state_dict() for k in trs},
                "n": {k: trs[k].n for k in trs}, "updates": {k: trs[k].updates for k in trs}, "done_ids": sorted(done_ids)}, str(ck) + ".tmp")
    Path(str(ck) + ".tmp").replace(ck)
    log(f"{side}: wall budget spent after {len(done_ids)} notes; checkpointed")
    return False


# ------------------------------------------------------------------ tiny models for the dry run and the tests
def tiny_qwen3(hidden, layers, heads, kv, inter, vocab=97, seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, head_dim=hidden // heads,
                      max_position_embeddings=512, tie_word_embeddings=True)
    m = Qwen3ForCausalLM(cfg)
    m.config.use_cache = False
    return m


def tiny_pair(seed=0):
    """(teacher, student): Qwen3 architecture, random init, teacher wider and deeper than the student."""
    return tiny_qwen3(48, 4, 4, 2, 96, seed=seed), tiny_qwen3(32, 3, 4, 2, 64, seed=seed + 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["teacher", "student"])
    ap.add_argument("--model", help="the side's model (teacher: Qwen3-14B; student: the BASE student)")
    ap.add_argument("--student", help="the student (its tokenizer and window define the corpus, as in train_student.py)")
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="static YaRN of --model (teacher 4, Qwen3-4B 2)")
    ap.add_argument("--student-yarn", type=float, default=1.0, help="the student's YaRN, for the length guard")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--data"); ap.add_argument("--traces"); ap.add_argument("--targets", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--mech-targets", default="", help="teacher side: event positions for the events arm")
    ap.add_argument("--rejected-traces", default="", help="dir of <example_id>.txt: the base student's own generations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-features", type=int, default=A.hp("n_features"))
    ap.add_argument("--seed", type=int, default=A.hp("seed"))
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--dry-run", action="store_true", help="tiny random Qwen3 models and synthetic sequences, CPU, both sides")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"config_stage1_{args.side or 'dry'}.json").write_text(json.dumps({**vars(args), "mcd": A.describe(), "vendored_ok": A.check_vendored(),
                                                                               "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1, default=str))
    if args.dry_run:
        T, S = tiny_pair()
        for side, m in (("teacher", T), ("student", S)):
            run_pass(side, m, synthetic_sequences(6, m.config.vocab_size), out, seed=args.seed, n_features=64)
        return 0
    assert args.side and args.model and args.student and args.data and args.traces
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mistill.rope import yarn_config
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model); s_tok = AutoTokenizer.from_pretrained(args.student)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=dev, attn_implementation="sdpa",
                                                 **yarn_config(args.model, args.yarn_factor))
    for p in model.parameters():
        p.requires_grad_(False)
    ok = run_pass(args.side, model, real_sequences(args, tok, s_tok), out, seed=args.seed, n_features=args.n_features,
                  stop_after=args.stop_after)
    return 0 if ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
