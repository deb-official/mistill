"""DT-013 stage 2 (PLAN/DT-013-MCD.md §3.2): our off-policy trainer with MCD's circuit term added.

The loop is train_student.py's (DT-001 recipe: one note per micro-batch, gradient accumulation to the global batch,
the same seeds, order, LR schedule, clipping, checkpoint / resume, the same run-directory format), restricted to the
two arms DT-013 needs and imported, not copied, wherever a function exists there:

  --arm vanilla  L_CoT (CE + lambda_kl * top-k KL, or ULD for a cross-tokenizer student), precomputed teacher targets
  --arm mech     + the MISTILL phase terms (train_student.MechArm, unchanged)

plus, for every note, MCD's circuit term (scripts/dt013/mcd_adapter.py; the vendored third_party/mcd losses):

  L = L_arm + alpha * warmup(step) * L_MCD,   alpha = 1e5 (MCD's config)
  L_MCD = mean over {chosen, rejected} of [ sum over <= 512 answer rows of SWD(top-K pathway distributions) / n_answer ]

  --mcd-positions first512 : MCD as released -- the answer mask is every trace token, of which upstream reads the
                             first 512; n_answer = the trace length (arm 1, "CoT-KD + MCD"; arm 3 with --arm mech)
  --mcd-positions events   : the same loss with the answer mask restricted to the teacher's P1 / P2 / P2C decision
                             tokens; n_answer = their count (arm 2, "MCD at our events")

The teacher side comes from stage 1 (mcd_stage1.py: the frozen teacher transcoders and the teacher's layer-0 MLP
inputs at those rows), so no teacher runs here, as in our CoT-KD arm. The student's layer-0 MLP input is read by a
hook during the forward pass the CoT-KD loss already makes (upstream runs the student a second time for it; the
values are the same, the model has no dropout). The rejected half (the base student's own generation for the prompt,
--mcd-rejected-traces) runs the student only up to layer 0's MLP, all the circuit term needs of it.

The student's MCD transcoders start from stage 1's (trained on the base student) and are retrained, as upstream,
every 500 micro-batches for 256 sequences of the upcoming data; the retrain count, the transcoders and the counter
are in the checkpoint, so a resume is exact.

  python scripts/dt013/train_mcd.py --student .../Qwen3-4B --data .../dtk --traces .../TR-008 --targets .../targets_dtk \
      --arm vanilla --mcd-stage1 .../DT-013/mcd_stage1/Qwen3-4B --mcd-positions first512 \
      --mcd-rejected-traces .../Qwen3-4B__base_traingen/generations --out .../DT-001/runs/Qwen3-4B__cotkd_mcd__s0 \
      --thinking --yarn-factor 2 --bf16-params --seed 0
  python scripts/dt013/train_mcd.py --dry-run --out /tmp/x     # stage 1 + stage 2 on tiny random Qwen3 models, CPU
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import mcd_adapter as A  # noqa: E402
import mcd_stage1 as S1  # noqa: E402


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    # ---- train_student.py's options for the two arms (same names, same defaults)
    ap.add_argument("--student"); ap.add_argument("--teacher", default="")
    ap.add_argument("--data"); ap.add_argument("--traces"); ap.add_argument("--targets", default="")
    ap.add_argument("--split", default="train")
    ap.add_argument("--arm", choices=["vanilla", "mech"], default="vanilla")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--global-batch", type=int, default=8)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--kl-mode", choices=["topk", "uld", "none"], default="topk")
    ap.add_argument("--mech-targets", default="")
    ap.add_argument("--student-head-sets", default="")
    ap.add_argument("--student-locus-sets", default="")
    ap.add_argument("--phases", choices=["p1", "p2", "both"], default="both")
    ap.add_argument("--heads", choices=["hd", "random", "bottom", "uniform"], default="hd")
    ap.add_argument("--positions", choices=["events", "random"], default="events")
    ap.add_argument("--terms", default="attn,write,inter")
    ap.add_argument("--window", type=int, default=-1)
    ap.add_argument("--mem-debug", action="store_true")
    ap.add_argument("--row-chunk", type=int, default=128)
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--tau-scale", type=float, default=1.0)
    ap.add_argument("--lambda-p1", type=float, default=1.0)
    ap.add_argument("--lambda-p2", type=float, default=1.0)
    ap.add_argument("--write-norm", choices=["none", "znote"], default="none")
    ap.add_argument("--event-mode", choices=["char", "token", "auto"], default="auto")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--teacher-yarn", type=float, default=4.0)
    ap.add_argument("--student-devices", type=int, default=1)
    ap.add_argument("--max-seq", type=int, default=0)
    ap.add_argument("--bf16-params", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-seed", type=int, default=None)
    ap.add_argument("--task", default="icd")
    ap.add_argument("--pool-file", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--stop-after", type=float, default=0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--probe-every", type=int, default=0)
    ap.add_argument("--probe-notes", type=int, default=2)
    ap.add_argument("--probe-tokens", type=int, default=96)
    ap.add_argument("--probe-mode", choices=["answer", "trace"], default="answer")
    # ---- MCD (defaults = MCD's released config / code; mcd_adapter.MCD_HPARAMS names the source of each)
    ap.add_argument("--mcd-stage1", default="", help="mcd_stage1.py output dir (teacher_*.pt, student_*.pt, teacher_rows/)")
    ap.add_argument("--mcd-positions", choices=["first512", "events"], default="first512")
    ap.add_argument("--mcd-rejected-traces", default="", help="dir of <example_id>.txt (the base student's generations): upstream's rejected half")
    ap.add_argument("--mcd-alpha", type=float, default=A.hp("alpha"))
    ap.add_argument("--mcd-top-k", type=int, default=A.hp("top_k"))
    ap.add_argument("--mcd-temperature", type=float, default=A.hp("temperature"))
    ap.add_argument("--mcd-projections", type=int, default=A.hp("num_projections"))
    ap.add_argument("--mcd-swd-iters", type=int, default=A.hp("num_swd_iterations"))
    ap.add_argument("--mcd-warmup", type=int, default=-1,
                    help="optimizer steps of the circuit term's linear warm-up; -1 = this run's LR warm-up (MCD's config sets the two equal, 100 = 100)")
    ap.add_argument("--mcd-retrain-interval", type=int, default=A.hp("retrain_interval"))
    ap.add_argument("--mcd-retrain-samples", type=int, default=A.hp("retrain_samples"))
    ap.add_argument("--dry-run", action="store_true", help="tiny random Qwen3 teacher/student, synthetic notes and targets, CPU; runs stage 1 first")
    ap.add_argument("--mcd-alpha-lenmatch", type=float, default=0.0,
                    help="PLAN §5.3 fallback cell cotkd_mcd_lenmatched: alpha x n_trace / N per note (N = MCD's response length, 500; "
                         "0 = off, MCD as released)")
    ap.add_argument("--config-only", action="store_true", help="write config.json and stop before training (the config-diff check)")
    ap.add_argument("--mcd-grad-probe", action="store_true",
                    help="smoke only (PLAN §6): per micro-batch, mcd_probe.jsonl gets L_CoT, the circuit term, rho, the layer-0 gradient "
                         "norms of the circuit term vs the whole loss, seconds and peak memory (aggregates, no ids)")
    return ap.parse_args(argv)


# ------------------------------------------------------------------ the MCD state of one run
class MCD:
    def __init__(self, args, model, inner, device, same_tok, log=log):
        L, TM = A.vendored()
        self.L, self.TM, self.args, self.log = L, TM, args, log
        d = Path(args.mcd_stage1)
        for f in ("teacher.done", "student.done"):
            assert (d / f).exists(), f"stage 1 incomplete: no {d / f}"
        self.dev = device
        tf, tl = A.load_transcoder(TM, d / "teacher_first.pt", device), A.load_transcoder(TM, d / "teacher_last.pt", device)
        self.C_t = A.cross_layer_contrib(tf, tl); del tl
        self.sf = A.load_transcoder(TM, d / "student_first.pt", device)
        self.sl = A.load_transcoder(TM, d / "student_last.pt", device)
        n_layers = len(A.decoder_layers(inner))
        assert self.sf.cfg.d_in == model.config.hidden_size, "stage-1 student transcoders were trained on another model"
        self.first, self.last = 0, n_layers - 1
        self.closs = A.CircuitLoss(L, tf, self.sf, self.C_t, A.cross_layer_contrib(self.sf, self.sl), top_k=args.mcd_top_k,
                                   temperature=args.mcd_temperature, num_projections=args.mcd_projections,
                                   num_swd_iterations=args.mcd_swd_iters, device=device)
        self.rows_dir = d / "teacher_rows"
        self.same_tok = same_tok
        self.counter, self.retrains = 0, 0
        assert not (args.mcd_positions == "events" and args.mcd_rejected_traces), "the events arm reads the teacher's events on its own trace only"
        assert same_tok or not args.mcd_rejected_traces, "the rejected half is wired for a same-tokenizer student only"

    # -- checkpoint
    def state_dict(self):
        return {"sf": self.sf.state_dict(), "sl": self.sl.state_dict(), "counter": self.counter, "retrains": self.retrains}

    def load_state_dict(self, s):
        self.sf.load_state_dict(s["sf"]); self.sl.load_state_dict(s["sl"])
        self.counter, self.retrains = s["counter"], s["retrains"]
        self.closs.set_student(self.sf, A.cross_layer_contrib(self.sf, self.sl))

    # -- which rows
    def teacher(self, ex):
        f = self.rows_dir / f"{ex}.pt"
        return torch.load(f, map_location="cpu", weights_only=False) if f.exists() else None

    def pairs(self, rec, ids, n_prompt, off, text):
        """(teacher x0 rows (n, d_T), student absolute rows (n,), n_answer) for the chosen sequence."""
        T = len(ids) - n_prompt
        t_abs = rec["first_rows"] if self.args.mcd_positions == "first512" else rec["event_rows"]
        idx = torch.searchsorted(rec["rows"], t_abs)
        assert torch.equal(rec["rows"][idx], t_abs)
        if self.same_tok:
            assert rec["ids_sha"] == S1.ids_sha(ids), f"{rec['example_id']}: the stage-1 teacher sequence is not this one"
            s_abs = t_abs
            n_answer = T if self.args.mcd_positions == "first512" else int(t_abs.numel())
        else:
            s_starts = torch.tensor([a - len(text) for a, _ in off[n_prompt:]], dtype=torch.long)
            s_abs = n_prompt + A.char_map_rows(t_abs - rec["n_prompt"], rec["trace_offsets"], s_starts)
            n_answer = T if self.args.mcd_positions == "first512" else int(t_abs.numel())
        return rec["x0"][idx], s_abs, n_answer

    # -- the term
    def chosen(self, rec, t_x0, s_x0, n_answer):
        return self.closs.sequence(t_x0, s_x0, n_answer)

    def rejected(self, rec, inner, ids_r, n_prompt_r):
        r = rec.get("rej") if rec is not None else None
        if r is None or ids_r is None:
            return None
        assert r["ids_sha"] == S1.ids_sha(ids_r), f"{rec['example_id']}: rejected sequence differs from stage 1's"
        x_r = torch.tensor([ids_r], device=self.dev)
        s_x0 = A.layer0_input(inner, x_r, r["rows"])
        return self.closs.sequence(r["x0"], s_x0, r["n_trace"])

    # -- the stage-2 retrain (trainer._retrain_student_transcoders)
    def tick(self):
        """Call at the start of every micro-batch: True when the retrain is due (upstream checks, retrains, resets,
        then counts the micro-batch)."""
        due = self.args.mcd_retrain_interval > 0 and self.counter >= self.args.mcd_retrain_interval
        return due

    def count(self):
        self.counter += 1

    def retrain(self, model, inner, seqs):
        """seqs: (ids, rej_ids or None) of the upcoming `retrain_samples` notes. Fresh optimiser per transcoder, the
        student frozen and in eval mode, both transcoders fed from one forward (as in stage 1)."""
        t0 = time.time()
        was_training = model.training
        model.eval()
        trs = {"first": A.StreamingTranscoderTrainer(self.TM, self.sf), "last": A.StreamingTranscoderTrainer(self.TM, self.sl)}
        n = 0
        for ids, rids in seqs:
            cap = S1.mlp_io(inner, ids, [self.first, self.last], self.dev)
            io = {k: (cap[l]["input"][0], cap[l]["output"][0]) for k, l in (("first", self.first), ("last", self.last))}
            if rids is not None:
                rc = S1.mlp_io(inner, rids, [self.first, self.last], self.dev)
                io = {k: (torch.cat([io[k][0], rc[l]["input"][0]]), torch.cat([io[k][1], rc[l]["output"][0]]))
                      for k, l in (("first", self.first), ("last", self.last))}
            for k in trs:
                trs[k].feed(*io[k])
            n += 1
            del cap, io
        for k in trs:
            trs[k].finish()
        self.closs.set_student(self.sf, A.cross_layer_contrib(self.sf, self.sl))
        self.retrains += 1; self.counter = 0
        if was_training:
            model.train()
        self.log(f"  MCD: student transcoders retrained on {n} upcoming notes ({time.time() - t0:.0f}s; retrain #{self.retrains})")

    def save(self, path):
        torch.save({"student_first": self.sf.state_dict(), "student_last": self.sl.state_dict(), "retrains": self.retrains}, path)


# ------------------------------------------------------------------ the dry run's data
class DryData:
    """Synthetic notes: token ids, top-k 'teacher' targets, events and rejected halves; no tokenizer, no text."""

    def __init__(self, n, vocab, topk=8, seed=0):
        self.seqs = list(S1.synthetic_sequences(n, vocab, seed=seed))
        g = torch.Generator().manual_seed(seed)
        self.targets = {}
        for s in self.seqs:
            T = len(s["ids"]) - s["n_prompt"]
            lp = torch.log_softmax(torch.randn(T, topk, generator=g), -1) - 0.1
            self.targets[s["example_id"]] = {"n_trace": T, "trace_ids": torch.tensor(s["ids"][s["n_prompt"]:]),
                                             "top_ids": torch.randint(0, vocab, (T, topk), generator=g),
                                             "top_lp": lp, "log_tail": torch.log1p(-lp.exp().sum(-1).clamp(max=0.999))}


def main(argv=None) -> int:
    args = parse(argv)
    from mistill.losses import ce_chunked, l_cot, uld_chunked
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "done").exists() and (out / "final" / "config.json").exists():
        log(f"{out} already done; nothing to do"); return 0
    cuda = torch.cuda.is_available() and not args.dry_run
    device = "cuda:0" if cuda else "cpu"
    dry = None
    if args.dry_run:
        teacher, model = S1.tiny_pair()
        args.mcd_stage1 = str(out / "stage1")
        dry = DryData(6, model.config.vocab_size)
        if not (out / "stage1" / "student.done").exists():
            S1.run_pass("teacher", teacher, iter(dry.seqs), out / "stage1", n_features=64)
            S1.run_pass("student", model, iter(dry.seqs), out / "stage1", n_features=64)
        del teacher
        items = [{"example_id": s["example_id"]} for s in dry.seqs]
        by_id = {s["example_id"]: s for s in dry.seqs}
        tok = None
        args.arm, args.kl_mode, args.thinking = "vanilla", "topk", False
        if args.mcd_positions == "first512":
            args.mcd_rejected_traces = "<synthetic>"
        max_seq = 10 ** 9
    else:
        import train_student as TS
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from mistill.rope import max_len, yarn_config
        items = TS.load_corpus(args.data, args.traces, args.targets if args.kl_mode in ("topk", "uld") else "", args.split, args.limit,
                               mech_targets=args.mech_targets if args.arm == "mech" else "", only=[x for x in args.only.split(",") if x])
        A.check_only(args.only.split(","), items)
        assert items, "no trainable examples" + (" (the mech arm keeps only notes with mech targets)" if args.arm == "mech" else "")
        tok = AutoTokenizer.from_pretrained(args.student)
        dtype = torch.bfloat16 if args.bf16_params else torch.float32
        if args.student_devices > 1:
            per = int(0.92 * torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
            dmap = {"device_map": "balanced", "max_memory": {i: f"{per}GiB" for i in range(args.student_devices)}}
        else:
            dmap = {"device_map": device}
        model = AutoModelForCausalLM.from_pretrained(args.student, dtype=dtype, attn_implementation="sdpa", **dmap, **yarn_config(args.student, args.yarn_factor))
        max_seq = args.max_seq or max_len(args.student, args.yarn_factor)
    # train_student.py: gradient checkpointing (transformers >= 5 defaults to use_reentrant=False, which the layer-0
    # tap relies on: the hooked tensor keeps its graph; asserted on the first note), cache off, train mode
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    skipped = []
    if not args.dry_run:
        for it in items:                                                   # train_student.py's length guard
            n = len(tok(TS.chat_prefix(tok, it["prompt"].read_text(), args.thinking), add_special_tokens=False).input_ids) + len(tok(it["trace"].read_text(), add_special_tokens=False).input_ids)
            if n > max_seq:
                skipped.append({"example_id": it["example_id"], "n_tokens": n})
        if skipped:
            items = [it for it in items if it["example_id"] not in {s_["example_id"] for s_ in skipped}]
            (out / "skipped.json").write_text(json.dumps({"max_seq": max_seq, "skipped": skipped}, indent=1))
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    inner = getattr(model, "model", model)
    same_tok = True
    if not args.dry_run:
        from mistill import targets as TG
        assert args.teacher, "--teacher is needed: its tokenizer decides how teacher rows pair with student rows"
        same_tok = TG.tokenizer_fingerprint(AutoTokenizer.from_pretrained(args.teacher)) == TG.tokenizer_fingerprint(tok)
    mcd = MCD(args, model, inner, device, same_tok)
    mech = mech_inv = task = None
    if args.arm == "mech":
        assert args.mech_targets and args.student_head_sets
        from mistill.tasks import get_task
        task = get_task(args.task)
        mech = TS.MechArm(args.mech_targets, args.student_head_sets, args.student_locus_sets, model, args, task=task)
        if not same_tok:
            mech_inv = task.load_inventory(args.data, tok, mode=args.event_mode if args.event_mode != "auto" else "token")
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(items) / args.global_batch)
    total_steps = steps_per_epoch * args.epochs
    warm = max(int(args.warmup * total_steps), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(max(s - warm, 0) / max(total_steps - warm, 1), 1.0)))))
    mcd_warm = A.lr_warmup_steps(args.warmup, total_steps) if args.mcd_warmup < 0 else args.mcd_warmup
    cfg = {**vars(args), "n_examples": len(items), "n_skipped": len(skipped), "max_seq": max_seq, "example_ids": [x["example_id"] for x in items],
           "dt013": {"mcd": A.describe(), "vendored_ok": A.check_vendored(), "mcd_warmup_effective": mcd_warm, "same_tokenizer": same_tok,
                     "stage1": {f: json.loads((Path(args.mcd_stage1) / f).read_text()) for f in ("teacher.done", "student.done")}},
           "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if mech is not None:
        cfg.update({"pools": mech.raw, "pool_source": mech.pool_source, "pool_matches_draw": mech.pool_matches_draw, "pool_seed_effective": mech.pool_seed})
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
    if args.config_only:
        log(f"config only: {out / 'config.json'}"); return 0
    log(f"{args.arm}+MCD[{args.mcd_positions}{'+rejected' if args.mcd_rejected_traces else ''}]: {len(items)} examples x {args.epochs} epochs, "
        f"global batch {args.global_batch}, seed {args.seed}; alpha {args.mcd_alpha:g}, circuit warm-up {mcd_warm} steps")

    state = {"epoch": 0, "cursor": 0, "step": 0}
    ck = out / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); mcd.load_state_dict(c["mcd"])
        torch.set_rng_state(c["rng_torch"]); (torch.cuda.set_rng_state(c["rng_cuda"]) if cuda and c["rng_cuda"] is not None else None); random.setstate(c["rng_py"]); np.random.set_state(c["rng_np"])
        state = c["state"]
        log(f"resumed at epoch {state['epoch']} cursor {state['cursor']} step {state['step']}")

    def save_checkpoint():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "mcd": mcd.state_dict(), "state": state,
                    "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None,
                    "rng_py": random.getstate(), "rng_np": np.random.get_state()}, out / "checkpoint.pt.tmp")
        (out / "checkpoint.pt.tmp").replace(ck)

    def order_of(epoch):
        o = list(range(len(items))); random.Random(args.seed * 1000 + epoch).shuffle(o); return o

    def sequences_of(j):
        """(ids, n_prompt, off, text, rejected ids, rejected n_prompt) of item j."""
        it = items[j]
        if dry is not None:
            s = by_id[it["example_id"]]
            return s["ids"], s["n_prompt"], None, None, s["rej_ids"], s["rej_n_prompt"]
        prompt, trace = it["prompt"].read_text(), it["trace"].read_text()
        ids, n_prompt, off, text = TS.encode_sequence(tok, prompt, trace, args.thinking)
        rids = rn = None
        if args.mcd_rejected_traces:
            f = Path(args.mcd_rejected_traces) / f"{it['example_id']}.txt"
            if f.exists():
                rids, rn, _, _ = TS.encode_sequence(tok, prompt, f.read_text(), args.thinking)
                if len(rids) > max_seq:
                    rids = rn = None
        return ids, n_prompt, off, text, rids, rn

    def upcoming(epoch, pos, n):
        """The next n items of the data stream from (epoch, pos): upstream's lookahead retrain data."""
        out_, e, p = [], epoch, pos
        while len(out_) < n and e < epoch + 4:
            o = order_of(e)
            out_ += o[p:]; e += 1; p = 0
        return out_[:n]

    metrics_f = open(out / "metrics.jsonl", "a")
    probe_f = open(out / "mcd_probe.jsonl", "a") if args.mcd_grad_probe else None
    l0_params = [(n, p) for n, p in model.named_parameters() if n.startswith(("model.embed_tokens.", "model.layers.0."))]
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    t0 = time.time()
    checked_graph = False
    for epoch in range(state["epoch"], args.epochs):
        order = order_of(epoch)
        cursor = state["cursor"] if epoch == state["epoch"] else 0
        SUB = ("P1_attn", "P1_write", "P1_inter", "P2_attn", "P2_write", "P2_inter")
        KEYS = ("loss", "ce", "kl", "P1", "P2", "rows", "mcd", "mcd_w", "mcd_rows", "mcd_none", "mcd_rej") + SUB
        acc = {**{k: 0.0 for k in KEYS}, "n": 0}
        while cursor < len(order):
            if args.stop_after and time.time() - t0 > args.stop_after:
                state.update(epoch=epoch, cursor=cursor); save_checkpoint()
                log("wall budget spent; checkpointed"); return 0
            batch = order[cursor:cursor + args.global_batch]
            for b_i, j in enumerate(batch):
                if probe_f is not None:
                    if cuda:
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    t_mb = time.time(); t_rt = 0.0
                if mcd.tick():                                           # upstream: at the start of compute_loss
                    up = upcoming(epoch, cursor + b_i, args.mcd_retrain_samples)
                    seqs = ((s[0], s[4]) for s in map(sequences_of, up))
                    t_r = time.time()
                    with torch.no_grad():
                        mcd.retrain(model, inner, seqs)
                    if probe_f is not None:
                        t_rt = time.time() - t_r
                mcd.count()
                it = items[j]; ex = it["example_id"]
                ids, n_prompt, off, text, rids, rn = sequences_of(j)
                T = len(ids) - n_prompt
                x = torch.tensor([ids], device=device)
                tokens = x[:, n_prompt:]
                trec = mcd.teacher(ex)
                pair = mcd.pairs(trec, ids, n_prompt, off, text) if trec is not None else None
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and not args.bf16_params, cache_enabled=False):
                    with A.tap_mlp(inner, [0], rows=pair[1] if pair is not None else torch.zeros(0, dtype=torch.long)) as cap:
                        outp = inner(x, output_hidden_states=mech is not None)
                    feats = outp.last_hidden_state[0, n_prompt - 1:n_prompt - 1 + T]
                    head = model.lm_head
                    odev = head.weight.device
                    feats = feats.to(odev); tokens = tokens.to(odev)
                    if args.kl_mode == "topk":
                        tg = dry.targets[ex] if dry is not None else torch.load(it["targets"], map_location=odev)
                        assert tg["n_trace"] == T and torch.equal(tg["trace_ids"].to(odev).long(), tokens[0]), f"{ex}: student/teacher trace tokens differ"
                        loss, parts = l_cot(feats, tokens[0], tg["top_ids"].to(odev).long(), tg["top_lp"].to(odev).float(), tg["log_tail"].to(odev).float(), args.lambda_kl, head=head)
                    elif args.kl_mode == "uld":
                        tg = torch.load(it["targets"], map_location=odev)
                        t_off = tg["trace_offsets"].long()
                        s_start = torch.tensor([a - len(text) for a, _ in off[n_prompt:]], device=odev, dtype=torch.long)
                        map_i = (torch.searchsorted(t_off[:, 0].contiguous(), s_start, right=True) - 1).clamp(0, t_off.shape[0] - 1)
                        ce = ce_chunked(feats, tokens[0], head=head)
                        kl = uld_chunked(feats, tg["top_lp"].float()[map_i], tg["log_tail"].float()[map_i], head=head)
                        loss, parts = ce + args.lambda_kl * kl, {"ce": ce.detach(), "kl": kl.detach()}
                    else:
                        ce = ce_chunked(feats, tokens[0], head=head); loss, parts = ce, {"ce": ce.detach(), "kl": torch.zeros(())}
                    parts = {k: v.item() for k, v in parts.items()}
                    l_cot_val = loss.item()
                    if mech is not None:
                        ml, mp = mech.loss_for(ex, it["prompt"].read_text(), it["trace"].read_text(), off, n_prompt, text,
                                               model, inner, outp.hidden_states, x, head, feats, tok, mech_inv)
                        if ml is not None:
                            loss = loss + ml.to(odev)
                            parts.update({k: (v.item() if torch.is_tensor(v) else v) for k, v in mp.items()})
                            parts["rows"] = mp.get("P1_rows", 0) + mp.get("P2_rows", 0)
                    # ---- MCD's circuit term
                    wf = A.warmup_factor(state["step"], mcd_warm)
                    pc = pr = None
                    if pair is not None:
                        s_x0 = cap[0]["input"][0]
                        if not checked_graph:
                            assert s_x0.requires_grad, "layer-0 MLP input has no graph: reentrant gradient checkpointing?"
                            checked_graph = True
                        pc = mcd.chosen(trec, pair[0], s_x0, pair[2])
                        if args.mcd_rejected_traces and args.mcd_positions == "first512":
                            pr = mcd.rejected(trec, inner, rids, rn)
                    lm = A.combine(pc, pr) if pc is not None else None
                    if lm is not None and args.mcd_alpha_lenmatch > 0:              # §5.3 fallback: alpha x n_trace / 500
                        lm = lm * (T / args.mcd_alpha_lenmatch)
                    if lm is not None:
                        loss = loss + args.mcd_alpha * wf * lm.to(odev)
                        parts.update(mcd=lm.item(), mcd_w=args.mcd_alpha * wf * lm.item(), mcd_rows=pc.n_rows, mcd_rej=float(pr is not None and pr.value is not None))
                    else:
                        parts.update(mcd_none=1.0)
                if probe_f is not None:
                    ps = [p for _, p in l0_params]
                    g_m = (torch.autograd.grad(args.mcd_alpha * wf * lm.to(odev), ps, retain_graph=True, allow_unused=True)
                           if lm is not None and lm.requires_grad else [None] * len(ps))
                    before = [p.grad.detach().clone() if p.grad is not None else None for p in ps]
                (loss / len(batch)).backward()
                if probe_f is not None:
                    def _n(gs, emb):
                        v = [g.float().pow(2).sum() for (n, _), g in zip(l0_params, gs) if g is not None and n.startswith("model.embed_tokens.") == emb]
                        return float(torch.stack(v).sum().sqrt()) if v else 0.0
                    tot = [(p.grad - b if b is not None else p.grad) * len(batch) if p.grad is not None else None for p, b in zip(ps, before)]
                    if cuda:
                        torch.cuda.synchronize()
                    pv = pc.value.item() if pc is not None and pc.value is not None else None
                    rec_p = {"step": state["step"], "micro": b_i, "n_trace": T, "n_answer": pc.n_answer if pc is not None else None,
                             "mcd_rows": pc.n_rows if pc is not None else 0, "l_cot": l_cot_val, "mcd": lm.item() if lm is not None else None,
                             "mcd_chosen": pv, "rej": pr is not None and pr.value is not None, "w": wf,
                             "rho": (args.mcd_alpha * lm.item() / l_cot_val) if lm is not None else None,
                             "rho_chosen": (args.mcd_alpha * pv / l_cot_val) if pv is not None else None,
                             "rho_chosen_len500": (args.mcd_alpha * pv * pc.n_answer / 500 / l_cot_val) if pv is not None else None,
                             "g_mcd_l0": _n(g_m, False), "g_mcd_emb": _n(g_m, True), "g_all_l0": _n(tot, False), "g_all_emb": _n(tot, True),
                             "tied_embeddings": tied, "seconds": time.time() - t_mb, "retrain_seconds": t_rt,
                             "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0}
                    probe_f.write(json.dumps(rec_p) + "\n"); probe_f.flush()
                    del g_m, before, tot
                acc["loss"] += loss.item(); acc["n"] += 1
                for k in KEYS[1:]:
                    acc[k] += parts.get(k, 0.0)
                del outp, feats, loss, cap
            torch.nn.utils.clip_grad_norm_(params, args.clip)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            cursor += len(batch); state["step"] += 1
            if state["step"] % args.log_every == 0:
                keys = ("loss", "ce", "kl", "mcd", "mcd_w", "mcd_rows", "mcd_none", "mcd_rej") + (("P1", "P2", "rows") + SUB if mech else ())
                rec = {"epoch": epoch, "step": state["step"], "lr": sched.get_last_lr()[0], "elapsed": time.time() - t0,
                       **{k: acc[k] / max(acc["n"], 1) for k in keys}, "mcd_warm": A.warmup_factor(state["step"] - 1, mcd_warm),
                       "mcd_retrains": mcd.retrains, "peak_gib": (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else 0.0}
                metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()
                log(f"ep {epoch} step {state['step']}/{total_steps} loss {rec['loss']:.4f} ce {rec['ce']:.4f} kl {rec['kl']:.4f} "
                    f"mcd {rec['mcd']:.3g} (x alpha x warm {rec['mcd_w']:.4f}; rows {rec['mcd_rows']:.0f}, none {rec['mcd_none']:.2f}, rej {rec['mcd_rej']:.2f})"
                    + (f" P1 {rec['P1']:.4f} P2 {rec['P2']:.4f} rows {rec['rows']:.0f}" if mech else "")
                    + f" lr {rec['lr']:.2e} peak {rec['peak_gib']:.1f} GiB")
                acc = {**{k: 0.0 for k in KEYS}, "n": 0}
            if args.probe_every and state["step"] % args.probe_every == 0 and dry is None:
                pr_ = TS.generation_probe(model, tok, items, list(range(min(args.probe_notes, len(items)))), args.thinking,
                                          args.probe_tokens, device, args.probe_mode, task=task)
                pr_.update(step=state["step"], epoch=epoch, kind="probe")
                metrics_f.write(json.dumps(pr_) + "\n"); metrics_f.flush()
            if state["step"] % args.ckpt_every == 0:
                state.update(epoch=epoch, cursor=cursor); save_checkpoint()
        state.update(epoch=epoch + 1, cursor=0)
        save_checkpoint()
        log(f"epoch {epoch} done ({time.time() - t0:.0f}s)")

    final = out / "final"
    model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
    if tok is not None:
        tok.save_pretrained(final)
    mcd.save(out / "mcd_student_transcoders.pt")
    (out / "done").write_text(json.dumps({"steps": state["step"], "seconds": time.time() - t0, "mcd_retrains": mcd.retrains,
                                          "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    ck.unlink(missing_ok=True)
    log(f"saved {final}; {state['step']} steps in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    raise SystemExit(main())
