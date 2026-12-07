"""On-policy distillation baseline (DT-000 §0.2) -- TRL's official trainers, unchanged.

  same tokenizer (Qwen3-4B):   trl.DistillationTrainer  (GKD, Agarwal et al. 2024: the student
                               samples its own completions, the teacher's next-token
                               distribution is matched under a generalized JSD; TRL's default
                               beta = 1.0 is the reverse KL, the on-policy distillation
                               setting of Thinking Machines 2025)
  cross tokenizer (Llama):     trl.experimental.gold.GOLDTrainer with use_uld_loss (Universal
                               Logit Distillation with text-span token alignment; experimental
                               in TRL, disclosed)

Same prompts, epochs and seeds as the off-policy arms; the student generates on a vLLM server
(a second GPU, `vllm serve` started by the job file) so the trainer GPU holds student +
teacher. Runs in the separate `envs/opd` venv (TRL + vLLM), never in the pinned analysis env.
The config is dumped at start; TRL checkpoints every `save_steps` and resumes with
`--resume`. Output: <out>/final (HF checkpoint) for eval_student.py.
"""
from __future__ import annotations

import argparse, json, os, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mistill.rope import max_len, yarn_config  # noqa: E402


def make_lean_gold(GOLDTrainer, build_teacher_inputs_from_texts, torch):
    """LeanGOLDTrainer, built on the imported GOLDTrainer (factory so tests can pass a fake base)."""

    class LeanGOLDTrainer(GOLDTrainer):
        """Upstream GOLD's ULD path runs both models over the whole [prompt ; completion]
        sequence with full-vocabulary logits and only afterwards keeps the completion rows
        (labels != -100): at our 30k-token prompts that is 16 GiB (student, 128k vocab) +
        28 GiB (teacher, 152k vocab, fp32) per sequence before gradients -- OOM on a 95 GiB
        RTX at per-device 1 (job 863938) and on a 141 GB H200 at 2. This override computes
        the logits only from the completion's predictor position onward (`logits_to_keep`,
        supported by every HF causal LM) and hands the loss tensors sliced to that window
        consistently; the loss itself, the alignment by byte offsets and the on-policy
        machinery are upstream's, untouched (TRL 1.13.0)."""

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not (self.use_uld_loss and self.teacher_tokenizer is not None) or self._teacher_processor is not None:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            dev = self.accelerator.device
            t_ids, t_labels, t_mask, t_boff = build_teacher_inputs_from_texts(
                self.teacher_tokenizer, inputs["original_prompt_text"], inputs["original_completion_text"])
            t_ids, t_labels, t_mask = t_ids.to(dev), t_labels.to(dev), t_mask.to(dev)

            def window(labels):                       # rows from the completion's predictor position to the end
                starts, _ = self.uld_loss_fn._get_start_and_size_answers(labels)
                L = labels.shape[1]
                return max(L - max(min(starts) - 1, 0), 1)

            k_s, k_t = window(inputs["labels"]), window(t_labels)
            outputs_student = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                    use_cache=False, logits_to_keep=k_s, **self._get_model_forward_kwargs(inputs))
            self.teacher_model.eval()
            with torch.no_grad():
                outputs_teacher = self.teacher_model(input_ids=t_ids, attention_mask=t_mask, logits_to_keep=k_t)
            s0, t0 = inputs["labels"].shape[1] - k_s, t_labels.shape[1] - k_t
            s_boff = inputs.get("byte_offsets")
            loss = self.uld_loss_fn(
                student_logits=outputs_student.logits, teacher_logits=outputs_teacher.logits,
                student_labels=inputs["labels"][:, s0:], teacher_labels=t_labels[:, t0:],
                student_input_ids=inputs["input_ids"][:, s0:], teacher_input_ids=t_ids[:, t0:],
                student_byte_offsets=None if s_boff is None else s_boff[:, s0:],
                teacher_byte_offsets=t_boff[:, t0:] if hasattr(t_boff, "shape") else t_boff)
            if hasattr(self.uld_loss_fn, "last_matched_loss") and hasattr(self.uld_loss_fn, "last_unmatched_loss"):
                step_eq = 1.0 / max(1, int(self.args.gradient_accumulation_steps))
                self._matched_sum += self.uld_loss_fn.last_matched_loss.item() if self.uld_loss_fn.last_matched_loss is not None else 0.0
                self._unmatched_sum += self.uld_loss_fn.last_unmatched_loss.item() if self.uld_loss_fn.last_unmatched_loss is not None else 0.0
                self._matched_step_eq += step_eq; self._unmatched_step_eq += step_eq
            torch.cuda.empty_cache()
            return (loss, outputs_student) if return_outputs else loss

    return LeanGOLDTrainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--global-batch", type=int, default=8)
    ap.add_argument("--per-device", type=int, default=2, help="prompts rolled out and trained per micro-step; 1 on a 95 GiB RTX (2 OOM), 2 on a 141 GB H200 (4 OOM at the second step, job 10366329); the smoke run at 1 left vLLM decoding 1-2 sequences at a time (≈ 100 s per prompt)")
    ap.add_argument("--max-completion", type=int, default=16384, help="the teacher's cap (cap parity with the off-policy arms' evaluation)")
    ap.add_argument("--beta", type=float, default=1.0, help="DistillationConfig.beta (1.0 = reverse KL, TRL default)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--uld", action="store_true", help="cross-tokenizer: GOLDTrainer with the ULD loss")
    ap.add_argument("--lmbda", type=float, default=0.5, help="GOLD/GKD on-policy fraction: 1.0 trains only on the student's own rollouts and collapsed on SmolLM3 (the hybrid ULD matched term went negative at step ~28/62 as the policy degenerated to one repeated token, and the total loss kept falling); 0.5 is GKD's mixture -- half the batches are the teacher's traces, which anchors the objective")
    ap.add_argument("--vllm-server", default="", help="http://host:port of a running vLLM server (server mode); empty = colocate")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.35, help="colocate mode: fraction of the GPU the in-process vLLM engine may take at start (it sleeps at level 2 during the optimizer step)")
    ap.add_argument("--traces", default="", help="teacher run dir (examples/<ex>/trace.txt): the completion of each prompt -- GOLD needs a prompt-completion dataset, and at lmbda < 1 it trains on these traces on the off-policy half of the steps")
    ap.add_argument("--max-model-len", type=int, default=0, help="0: the student's window after YaRN")
    ap.add_argument("--yarn-factor", type=float, default=1.0, help="static YaRN on the student (Qwen3-4B: 2; mistill.rope)")
    ap.add_argument("--teacher-yarn", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-steps", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    import torch
    from datasets import Dataset
    import trl

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    # Heartbeat lock: the same run may be queued on several partitions of one cluster (queue
    # insurance); if another copy is live on this filesystem, refuse rather than corrupt its
    # TRL checkpoints. Exit 3 so the batch chain does not treat it as done.
    lock = out / "lock.json"
    if lock.exists():
        try:
            prev = json.loads(lock.read_text())
            if time.time() - prev.get("beat", 0) < 600:
                print(f"another copy is live ({prev.get('host')} job {prev.get('job')}, beat {time.time() - prev['beat']:.0f}s ago); refusing", flush=True)
                return 3
        except (ValueError, KeyError):
            pass
    def _beat():
        while True:
            lock.write_text(json.dumps({"host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID", ""), "beat": time.time()}))
            time.sleep(60)
    threading.Thread(target=_beat, daemon=True).start()
    args.max_model_len = args.max_model_len or max_len(args.student, args.yarn_factor)
    manifest = [json.loads(l) for l in (Path(args.data) / "manifest.jsonl").read_text().splitlines()]
    items = [m for m in manifest if m.get("split", args.split) == args.split][: args.limit or None]
    rows = [{"prompt": [{"role": "user", "content": (Path(args.data) / m["example_id"] / "prompt.txt").read_text()}]} for m in items]
    if args.uld:
        # GOLD's ULD loss keeps full-vocabulary softmaxes, sorted copies and int64 sort indices for
        # every completion position of both models (≈ 45 GiB for one 16k-token completion, jobs
        # 863938_1/_2 on a 95 GiB RTX; upstream has no chunked ULD). Bound it: rollouts capped at
        # 6,144 tokens (the teacher's median trace; p90 9.7k; the evaluation cap stays 16,384) and one
        # sequence per micro-step -- ≈ 100 GiB, an H200 arm. Both are forced here so a queued job
        # picks them up; disclosed in the walkthrough as the GOLD row's budget.
        # 8,192 still OOM'd inside the hybrid ULD loss on a 141 GB H200 at step 29 (10405823_1, 138 GiB
        # in use on a near-cap rollout): 6,144 = the teacher's median trace length (p90 9.7k).
        if args.max_completion > 6144 or args.per_device != 1:
            print(f"GOLD: rollout cap {args.max_completion} -> 6144, per-device {args.per_device} -> 1 (ULD loss memory)", flush=True)
            args.max_completion = min(args.max_completion, 6144); args.per_device = 1
        # GOLDTrainer tokenises a prompt-completion dataset at setup (KeyError 'completion' otherwise,
        # job 10372319); at lmbda < 1 the teacher's trace is also trained on directly (the anchor).
        if not args.traces:                                        # jobs queued before the flag existed run the old batch script: derive it
            args.traces = str(Path(args.data).resolve().parents[2] / "artifacts" / "TR-008")   # $DURABLE/data/mimic4/<set> -> $DURABLE/artifacts/TR-008
        assert (Path(args.traces) / "examples").is_dir(), f"--uld needs --traces (examples/<ex>/trace.txt); {args.traces} has none"
        # The off-policy half trains on the teacher's own trace, which is NOT bounded by the rollout
        # cap (median 6.1k tokens, p90 9.7k, up to the teacher's 16,384): at 8,192 and at 6,144
        # rollouts the hybrid ULD loss OOM'd on an off-policy step (10405823_1, pod step 16) while
        # on-policy steps of the same run fit. Truncate the completion to the rollout cap so both
        # halves cost the same; disclosed with the arm (the teacher's trace tail is dropped).
        from transformers import AutoTokenizer as _AT
        _tok = _AT.from_pretrained(args.student)
        n_trunc = 0
        for r, m in zip(rows, items):
            tr = Path(args.traces) / "examples" / m["example_id"] / "trace.txt"
            txt = tr.read_text() if tr.exists() else ""
            ids = _tok(txt, add_special_tokens=False).input_ids
            if len(ids) > args.max_completion:
                txt = _tok.decode(ids[: args.max_completion], skip_special_tokens=True); n_trunc += 1
            r["completion"] = [{"role": "assistant", "content": txt}]
            if args.thinking:
                r["chat_template_kwargs"] = {"enable_thinking": True}   # per-row: GOLDConfig has no chat_template_kwargs
        print(f"GOLD: {n_trunc}/{len(rows)} teacher traces truncated to {args.max_completion} tokens (off-policy half)", flush=True)
    ds = Dataset.from_list(rows)
    (out / "config.json").write_text(json.dumps({**vars(args), "n_examples": len(items), "trl": trl.__version__, "torch": torch.__version__,
                                                 "example_ids": [m["example_id"] for m in items], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    common = dict(output_dir=str(out / "trl"), num_train_epochs=args.epochs, learning_rate=args.lr, per_device_train_batch_size=args.per_device,
                  gradient_accumulation_steps=max(args.global_batch // args.per_device, 1), seed=args.seed, bf16=True, gradient_checkpointing=True,
                  logging_steps=1, save_steps=args.save_steps, save_total_limit=2, report_to="none",
                  max_completion_length=args.max_completion, temperature=args.temperature,
                  model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa", **yarn_config(args.student, args.yarn_factor)},
                  teacher_model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa", **yarn_config(args.teacher, args.teacher_yarn)},
                  lr_scheduler_type="cosine", warmup_steps=max(int(0.05 * len(items) * args.epochs / args.global_batch), 1), max_grad_norm=1.0,   # TRL 1.13: warmup_steps, no warmup_ratio
                  use_vllm=True, vllm_mode="server" if args.vllm_server else "colocate",
                  vllm_max_model_length=args.max_model_len, vllm_gpu_memory_utilization=args.vllm_gpu_util,
                  # colocate: one GPU serves rollouts AND trains; the engine sleeps (weights discarded, KV freed)
                  # during the optimizer step. The 2-GPU server layout leaves one card idle for minutes at a time
                  # and Explorer's idle-GPU policy cancels such jobs (10382099_1, 2026-09-17).
                  vllm_enable_sleep_mode=not args.vllm_server)
    if args.vllm_server:
        common["vllm_server_base_url"] = args.vllm_server
        # the trainer<->vLLM NCCL weight-sync group binds a port on the node; two of our jobs on one
        # node collided on TRL's default 51216 (10382100 on d4052, "Address already in use")
        common["vllm_group_port"] = 51000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 4000
    if args.thinking and not args.uld:
        common["chat_template_kwargs"] = {"enable_thinking": True}        # GOLDConfig has no such field (its students use their own template anyway)
    if args.uld:
        from trl.experimental.gold import GOLDConfig, GOLDTrainer
        from trl.experimental.gold.gold_trainer import build_teacher_inputs_from_texts

        LeanGOLDTrainer = make_lean_gold(GOLDTrainer, build_teacher_inputs_from_texts, torch)
        cfg = GOLDConfig(**common, teacher_model_name_or_path=args.teacher, teacher_tokenizer_name_or_path=args.teacher,
                         use_uld_loss=True, uld_use_hybrid_loss=True, beta=args.beta, lmbda=args.lmbda, max_length=None)
        trainer = LeanGOLDTrainer(model=args.student, teacher_model=args.teacher, args=cfg, train_dataset=ds)
    else:
        from trl import DistillationConfig, DistillationTrainer
        cfg = DistillationConfig(**common, beta=args.beta)
        trainer = DistillationTrainer(model=args.student, teacher_model=args.teacher, args=cfg, train_dataset=ds)
    if not args.vllm_server:
        # Colocate hazard (Runpod smoke, 2026-09-18): a student vLLM serves through its *transformers*
        # backend (SmolLM3 in vLLM 0.29 -- no native implementation) gets its HF model CLASS wrapped
        # in-process by vLLM's torch.compile decorator, so the trainer's own instances hit the wrapper
        # ("'SmolLM3Model' object has no attribute 'do_not_compile'"). The wrapper defers to the plain
        # forward when the instance says do_not_compile, which vLLM sets per instance on its own copy.
        student = trainer.accelerator.unwrap_model(trainer.model)
        n = 0
        for m in student.modules():
            if type(m).__call__ is not torch.nn.Module.__call__ and not hasattr(m, "do_not_compile"):
                m.do_not_compile = True; n += 1
        if n:
            print(f"colocate: {n} student module(s) of a vLLM-decorated class marked do_not_compile", flush=True)
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(str(out / "final"))
    (out / "done").write_text(json.dumps({"finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
