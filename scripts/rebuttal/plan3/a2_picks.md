# DT-003 A2 — the picks stage (written 2026-10-15, before any pick exists)

1. **Gather** every validation cell of a family on AICR (`DT-001/eval/<student>__<family>_l<L>__s0` unsuffixed = val; the λ 0.1
   cell may be `<student>__<family>__s0_val`); Explorer-trained cells are pulled with AICR's explorer key via xfer.
2. **Pick** with the unchanged rule: `python scripts/select_lambda.py --eval-dir $A/DT-001/eval --family <mech|mech_randheads_pool0>
   --json $A/REBUTTAL/A2/select_<family>.json` — only when it prints neither INCOMPLETE nor EDGE; an EDGE pick triggers the
   boundary rule (one step outward, once, disclosed: train that cell first, then re-run the selector). Log the pick in memo A2 §3.
3. **Test, once, at the locked pick:** the s0 test eval as `<arm>_test` (the unsuffixed dir holds the val eval) — on a cluster:
   `env OUT_ROOT=DT-001 RUN_NAME=<arm>_test MODEL_PATH=$A/DT-001/runs/<arm>/final SRC_DATA=dtk SRC_RUN=TR-008 SPLIT=test THINKING=1
   EVENT_MODE=char YARN_FACTOR=2.0 sbatch -p <rtx-devel|multigpu> --gres=<gpu:1|gpu:h200:1> --time=04:00:00 slurm/dt_eval.sbatch`;
   or on a box: `SEED=0 EVAL_SPLIT=test lambda_a2_box.sh <arm>__s0 <pick>` (skips the training, runs the eval, pulls `_test`).
4. **Seeds 1 and 2 at the pick (core):** `SEED=1 EVAL_SPLIT=test lambda_a2_box.sh <family-arm>_l<pick>__s1 <pick>` and `SEED=2 …`
   (each trains and runs its TEST eval, unsuffixed, as A3's seeds); or on Explorer `SEEDS="1 2" ARMS=<arm-token> MODE=full EVAL_ON=test
   P_TRAIN=multigpu P_EVAL=multigpu bash slurm/rebuttal_stage2.sh` (budget the 8-job submit cap). If the pick is λ 0.1, the existing
   seeds serve (MISTILL `mech__s1/s2`; RandHeads pool 0 `mech_randheads_pool0_t1__s1/s2`).
5. **Chains** at the picks: `ARMS="<arm>__s0 <arm>__s1 <arm>__s2" bash slurm/dt001_s6_chain.sh` (site file sourced; Explorer: budget
   the cap; a refused stage is resubmitted later with `STAGES=<stage>` once its predecessor completed).
6. **Readers:** recovery `m4_paired.py --prefix M6- --kind P2C --k 40 --min-range 1.0 --cluster-notes --pairs <mistill_pick_si>:<randheads_pick_si>,…`
   (three seed pairs); task `boot_corpus_f1.py --pairs Qwen3-4B:<mistill-arm>:<randheads-arm>` (corpus + per-note); the outcomes of
   memo A2 §1.4 (recovery A / B / D + the task qualifier). No "comparable" / "equivalent" wording.
