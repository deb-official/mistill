#!/usr/bin/env python3
r"""The MISTILL paper's numbers pipeline: every result number and table in the paper is generated from the
experiment artefacts by the existing readers, never typed by hand.

Run on AICR from the repo root, inside an `srun -p cpu` allocation (scripts/paper_numbers.sh does both):

    PYTHONPATH=src python scripts/paper_numbers.py --artifacts ../artifacts --out ~/paper_numbers_out

Readers wrapped -- no statistic is re-implemented here:
  read_dt.py        run as a subprocess over a temporary directory of symlinks to every complete 150-note test
                    evaluation (DT-000/eval + DT-001/eval, as DT-001/eval_main/ does on Explorer); its --out JSON gives
                    task / fidelity / M1 per (student, arm) as mean and sd over seeds, and the paired bootstrap 95% CI
                    and Wilcoxon p of the per-note differences (seed-averaged per note) against --reference, run once
                    per reference: vanilla (fp32), vanilla_bf16, mech, base
  read_dt.load_run  per-seed task values (Table 45's per-seed rows, the learning curve)
  read_m4.load/cell M4 own-heads knock-in from M6-<arm>/faithfulness2.json: MEDIAN over notes of the per-note mean
  read_mech         M2 region lift (m2), M3 loop-back (m3), M5 locus (m5); sign_p and cp_ci for the pooled M2 line
  m4_paired         per_note() = the per-note MEAN recovery; the pairing below mirrors m4_paired.py main() line for
                    line (shared notes, A - B, np.median, higher / lower, two-sided sign test, pooled over seed-matched
                    pairs), and is checked against the m4_paired.py CLI on one pair at every run (fails loudly)
  read_shares.py    subprocess: the prefix share (trace_prefix) of each arm's own top P2C heads
  pilot_compare.py  subprocess: the learning curve's paired per-note tests (task F1, M1 P2C)
  HD-001 / HD-002   their readout JSONs (faithfulness2, head_sets_contrast, readside, locus, locus_sets,
                    head_sets_locus; compare.json) and READOUT.log's audit block (the event counts of Table 6)

Statistics, as labelled in every table and macro comment: read_m4.py values are MEDIANS over notes of the per-note
mean; m4_paired values are the paired MEDIAN of per-note differences (its per-note MEANS are kept in numbers.json
under ...MeanA / ...MeanB); read_dt values are means over seeds with the between-seed sd.

Outputs (all in --out; aggregate statistics, head names and public ICD codes only -- no note or trace text):
  numbers.json      key -> {macro, value, text, stat, source, pending}; pending cells have value null
  numbers.tex       one \newcommand per number; a cell not yet measured expands to \TODORESULT{... pending}
  tab_*.tex         one complete tabular per table (booktabs, no float wrapper), every one \input by the paper: tab_events,
                    tab_faithfulness, tab_heads, tab_main, tab_mech, tab_hdcompare, tab_mech_main (Table 3
                    as the main text prints it: one row per arm, seed mean with sd; tab_mech keeps the per-seed rows and
                    the seed-matched comparisons for the appendix), and tab_ablate, tab_paired, tab_curve (appendix tables)
  fig_data.json     the numbers scripts/fig_ablation.py and scripts/fig_curve.py plot (matplotlib is not in the AICR
                    env; the figure scripts run wherever matplotlib is)
  paper_numbers.log inputs used, evaluations skipped as incomplete, every pending cell, warnings
  logs/             the readers' own stdout (aggregates only)

Macro naming scheme -- \N followed by CamelCase tokens, letters only (every digit spelled out):
  students    Qwen (Qwen3-4B), Smol (SmolLM3-3B)
  arms        Base, Vanilla (CoT-KD, fp32 master weights), VanillaBf (CoT-KD, --bf16-params), FeatKD, Distillm, OPD,
              GOLD (the run named SmolLM3-3B__opd), Mistill (the runs named mech), MistillFp (mech_fp32), RandHeads,
              RandPos, RandBoth, Bottom (bottom-40), POneOnly, PTwoOnly, LowDose (lambda 0.03/0.03), AttnOnly,
              InterOnly, KEight, KHundred
  seeds       SZero / SOne / STwo (absent = aggregated over seeds)
  metrics     MicroF, MacroF, PSP (PSP@15), TailF (tail macro-F1), Valid, PPL, BLEU, LAS, MOnePOne / MOnePTwo /
              MOnePTwoC (M1 P(margin > 0) at P1 / P2 / P2C), MicroP, MicroR, PFifteen, HitCap, GenTokens
  statistics  (none) = value or mean; Sd; Seeds; paired: Vs<Ref>Delta / Lo / Hi (95% CI) / P / N
  phases      POne (P1), PTwo (P2), PTwoC (P2C), Null;  bins KThree ... KOneHundred, knock-in KiEight / KiForty
  heads       L39H38 -> LThirtyNineHThirtyEight
  families    Ev (events, Table 6), Faith (necessity / knock-in, Tables 1 and 10), Head (phase structure, Table 11),
              Read / Locus (read side and prose locus, for prose), Short (HD-002 vs HD-001), <Student><Arm>... (Table 2),
              Own<Student><Arm><Seed>... (own-heads mechanism, Tables 2 and 44 / ablations), Pair<Student><A><SeedA>Vs<B><SeedB>
              <Phase>[KiEight]... (per-note paired M4), Pool<Student>MistillVs<Vanilla|VanillaBf>... (seed-matched,
              pooled), Curve<Arm><Size>... (learning curve)
  examples    \NQwenMistillMicroF = Qwen3-4B MISTILL micro-F1 (mean over seeds); \NQwenMistillMicroFVsVanillaDelta its
              paired difference from fp32 CoT-KD; \NOwnQwenMistillSZeroPTwoCKiForty = M4 P2C knock-in at k = 40 on seed 0's
              own heads (median over notes); \NPoolQwenMistillVsVanillaPTwoCDelta = the seed-matched pooled median.
Every macro is listed, with its statistic and source, in a comment line above its definition in numbers.tex.

The revision (reviews/results/ memos W0.x-W3.x, S2-A..E in the paper repo) adds its results through
paper_numbers_rebuttal.py (same registry; macro families and tables listed in its header), the fp32 lambda-sweep rows
(arms mech_fp32_l<L>, test evals under a _test suffix), the third SmolLM3-3B MISTILL seed, the training controls of
Table tab_ablate's tier E, and note-clustered seed-matched lines (m4_paired --cluster-notes, mirrored and self-checked).
The discussion revision adds paper_numbers_dt005.py (\NXT..., the cross-task screen and programming pilot), paper_numbers_dt006.py
(\NZs..., the zero-shot transfer) and paper_numbers_dt007.py (\NEa / \NEb / \NEd / \NEs / \NEm..., the evidence attention reads and
the deletion test) and paper_numbers_dt009.py (\NTp..., the later controls on SmolLM3-3B: DT-008 RandBoth, DT-009 the teacher's pools
replaced, DT-010 the positive control; tab_teacherpool); each lists its macro families, checks and tables in its header.
The ICML version adds paper_numbers_icml.py (\NIc..., DT-011-USE, DT-012 Parts T / P / S / I, DT-013 MCD; tab_partt, tab_mcd), which
reads only the stored outputs of the locked readers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO / "src"))
import read_dt  # noqa: E402  (imports mistill.metrics; main() is not run)
import read_m4  # noqa: E402
import read_mech  # noqa: E402
import m4_paired  # noqa: E402
import paper_numbers_rebuttal as PR  # noqa: E402  (the revision's results; run after the submission-era tables)
import paper_numbers_dt005 as PD  # noqa: E402  (the discussion revision's cross-task screen and programming pilot)
import paper_numbers_dt006 as PZ  # noqa: E402  (DT-006: the zero-shot transfer of the installed mechanism, positive reads only)
import paper_numbers_dt007 as PE  # noqa: E402  (DT-007: evidence attention on the students' own decision heads, and the deletion test)
import paper_numbers_dt009 as PT  # noqa: E402  (DT-008 / DT-009 / DT-010: the later controls on SmolLM3-3B -- RandBoth, the teacher's pools, the positive control)
import paper_numbers_icml as PI  # noqa: E402  (the ICML version: DT-011-USE, DT-012 Parts T / P / S / I, DT-013 MCD; stored locked reads)

STUDENTS = ("Qwen3-4B", "SmolLM3-3B")
STOK = {"Qwen3-4B": "Qwen", "SmolLM3-3B": "Smol"}
ARM_TOK = {
    "base": "Base", "vanilla": "Vanilla", "vanilla_bf16": "VanillaBf", "feature_kd": "FeatKD", "distillm2": "Distillm",
    "opd": "OPD", "mech": "Mistill", "mech_fp32": "MistillFp", "mech_randheads_t1": "RandHeads",
    "mech_randpos_t1": "RandPos", "mech_randboth_t1": "RandBoth", "mech_bottom_t1": "Bottom",
    "mech_p1only_lam0_t1": "POneOnly", "mech_p2only_lam0_t1": "PTwoOnly", "mech_l0.03_0.03": "LowDose",
    "mech_attnonly_t1": "AttnOnly", "mech_interonly_t1": "InterOnly", "mech_k8_t1": "KEight", "mech_k100_t1": "KHundred",
    "mech_l0.03_0.1": "LowPOneDose", "mech_attn": "AttnTerm",
    # the revision (reviews/results/ memos): fp32 lambda sweep (W1.2; l0.01 = the lambda selected for fp32), the training
    # controls (W2.1 event-weighted CoT-KD, W2.3 uniform attention, S2-F no window) and the fixed-pool RandHeads seeds (W2.2)
    "mech_fp32_l0.01": "MistillFpSel", "mech_fp32_l0.03": "MistillFpLPointZeroThree", "mech_fp32_l0.3": "MistillFpLPointThree",
    "mech_l0.03": "MistillLPointZeroThree", "mech_randheads_pool0_l0.3": "RandHeadsPoolLPointThree",   # DT-003 A2: the matched-selection picks
    "mech_fp32_l1": "MistillFpLOne", "vanilla_evw4_t1": "EventWeighted", "mech_uniform_t1": "Uniform",
    "mech_nowindow_t1": "NoWindow", "mech_randheads_pool0_t1": "RandHeadsPool",
    # the ICML version (DT-012 Part P): fp32 SmolLM3-3B MISTILL at lambda* 0.001 and the pre-extension pick 0.003
    "mech_fp32_l0.001": "MistillFpLPointZeroZeroOne", "mech_fp32_l0.003": "MistillFpLPointZeroZeroThree",
}
CURVE_ONLY_ARMS = {"vanilla_c100", "mech_c100", "vanilla_250", "mech_250"}   # learning-curve runs: Curve... macros
# LaTeX row labels (the paper's name macros from styles/mistill.sty)
ARM_TEX = {
    "base": "Base", "vanilla": r"\vanillakd", "vanilla_bf16": r"\vanillakd{} (bf16)", "feature_kd": r"\featkd",
    "distillm2": r"\distillm", "opd": r"\opd", "gold": r"\gold{} (6{,}144 cap)", "mech": r"\mistill",
    "mech_fp32": r"\mistill{} (fp32, $\lambda$ 0.1)", "mech_randheads_t1": r"\randheads", "mech_randpos_t1": r"\randpos",
    "mech_fp32_l0.01": r"\mistill{} (fp32, $\lambda$ 0.01)", "mech_fp32_l0.03": r"\mistill{} (fp32, $\lambda$ 0.03)",
    "mech_l0.03": r"\mistill{} ($\lambda$ 0.03, matched pick)", "mech_randheads_pool0_l0.3": r"\randheads{} (pool 0, $\lambda$ 0.3, matched pick)",
    "mech_fp32_l0.3": r"\mistill{} (fp32, $\lambda$ 0.3)", "mech_fp32_l1": r"\mistill{} (fp32, $\lambda$ 1)",
    "vanilla_evw4_t1": r"event-weighted \vanillakd", "mech_uniform_t1": "uniform attention, all heads", "mech_nowindow_t1": "no window",
    "mech_randheads_pool0_t1": r"\randheads{} (pool 0)",
    "mech_fp32_l0.001": r"\mistill{} (fp32, $\lambda$ 0.001)", "mech_fp32_l0.003": r"\mistill{} (fp32, $\lambda$ 0.003)",
    "mech_randboth_t1": "RandBoth", "mech_bottom_t1": "bottom-40", "mech_p1only_lam0_t1": r"\Pone{}-only",
    "mech_p2only_lam0_t1": r"\Ptwo{}-only", "mech_l0.03_0.03": r"$\lambda$ 0.03\,/\,0.03", "mech_attnonly_t1": "attention-only",
    "mech_interonly_t1": "interaction-only", "mech_k8_t1": "$k=8$", "mech_k100_t1": "$k=100$",
    "mech_l0.03_0.1": r"$\lambda_{\mathrm{P1}}$ 0.03", "mech_attn": "attention term only",
}
ARM_HUMAN = {
    "mech_fp32_l0.001": "MISTILL (fp32, lambda 0.001)", "mech_fp32_l0.003": "MISTILL (fp32, lambda 0.003)",
    "base": "base", "vanilla": "vanilla (fp32)", "vanilla_bf16": "vanilla (bf16)", "feature_kd": "feature-KD",
    "distillm2": "DistiLLM-2", "opd": "OPD", "gold": "GOLD", "mech": "MISTILL", "mech_fp32": "MISTILL (fp32)",
    "mech_randheads_t1": "RandHeads", "mech_randpos_t1": "RandPos", "mech_randboth_t1": "RandBoth",
    "mech_bottom_t1": "bottom-40", "mech_p1only_lam0_t1": "P1-only", "mech_p2only_lam0_t1": "P2-only",
    "mech_l0.03_0.03": "lambda 0.03/0.03", "mech_attnonly_t1": "attention-only", "mech_interonly_t1": "interaction-only",
    "mech_k8_t1": "k=8", "mech_k100_t1": "k=100", "mech_l0.03_0.1": "lambda_P1 0.03", "mech_attn": "attention term only",
    "mech_fp32_l0.01": "MISTILL (fp32, lambda 0.01)", "mech_fp32_l0.03": "MISTILL (fp32, lambda 0.03)", "mech_fp32_l0.3": "MISTILL (fp32, lambda 0.3)",
    "mech_l0.03": "MISTILL (lambda 0.03, matched pick)", "mech_randheads_pool0_l0.3": "RandHeads pool 0 (lambda 0.3, matched pick)",
    "mech_fp32_l1": "MISTILL (fp32, lambda 1)", "vanilla_evw4_t1": "event-weighted vanilla (bf16)", "mech_uniform_t1": "uniform attention",
    "mech_nowindow_t1": "no window", "mech_randheads_pool0_t1": "RandHeads pool 0",
}
MET_TOK = {
    "micro_f1": "MicroF", "macro_f1": "MacroF", "PSP@15": "PSP", "tail_macro_f1": "TailF", "answer_valid_rate": "Valid",
    "teacher_trace_ppl_median": "PPL", "bleu4_mean": "BLEU", "LAS": "LAS", "M1_P1": "MOnePOne", "M1_P2": "MOnePTwo",
    "M1_P2C": "MOnePTwoC", "micro_p": "MicroP", "micro_r": "MicroR", "P@15": "PFifteen", "hit_cap_rate": "HitCap",
    "mean_gen_tokens": "GenTokens",
}
MET_HUMAN = {
    "micro_f1": "micro-F1", "macro_f1": "macro-F1", "PSP@15": "PSP@15", "tail_macro_f1": "tail macro-F1",
    "answer_valid_rate": "valid rate", "teacher_trace_ppl_median": "teacher-trace PPL", "bleu4_mean": "BLEU-4",
    "LAS": "LAS", "M1_P1": "M1 P1", "M1_P2": "M1 P2", "M1_P2C": "M1 P2C", "micro_p": "micro-P", "micro_r": "micro-R",
    "P@15": "P@15", "hit_cap_rate": "hit-cap rate", "mean_gen_tokens": "mean generated tokens",
}
METRICS_ALL = ["micro_f1", "micro_p", "micro_r", "macro_f1", "tail_macro_f1", "P@15", "PSP@15", "answer_valid_rate",
               "hit_cap_rate", "mean_gen_tokens", "teacher_trace_ppl_median", "bleu4_mean", "LAS", "M1_P1", "M1_P2",
               "M1_P2C"]
NEEDS_LAS = {"LAS"}
NEEDS_MECH = {"M1_P1", "M1_P2", "M1_P2C"}
PAIRED_METRICS = ["micro_f1", "P@15", "PSP@15", "bleu4_mean", "LAS"]          # read_dt.PAIRED
REFS = ["vanilla", "vanilla_bf16", "mech", "base"]
PH_TOK = {"P1": "POne", "P2": "PTwo", "P2C": "PTwoC", "NULL": "Null"}
TASK_ONLY = set()   # was {"mech_fp32"} (planned task-only); its evaluation computed LAS and M1 too, so they are reported (2026-09-25)
N_TEST = 150

# Table 2 (tab:main): rows per student -- (arm, expected seeds)
MAIN_ROWS = {
    "Qwen3-4B": [("base", 1), ("vanilla", 3), ("vanilla_bf16", 3), ("feature_kd", 3), ("distillm2", 1), ("opd", 1),
                 ("mech", 3), ("mech_fp32", 3),   # fp32 MISTILL at the bf16-selected lambda 0.1: seed 0 (Lambda), seeds 1-2 (AICR B200, user 2026-09-25)
                 ("mech_fp32_l0.01", 3)],         # fp32 MISTILL at the lambda selected for fp32 (W1.2 seed 0, its test eval under a _test suffix; seeds 1-2 = DT-003 A3)
    "SmolLM3-3B": [("base", 1), ("vanilla", 3), ("vanilla_bf16", 3), ("feature_kd", 1), ("opd", 1), ("mech", 3),   # third seed: W2.4
                   ("mech_fp32_l0.001", 3)],   # ICML R2 seed manifest: CoT-KD seeds 0-2 in both precisions (DT-012 Part S / P) and fp32 MISTILL at its selected lambda 0.001 (DT-012 A1)
}
TAB4_COLS = [("micro_f1", r"\textsf{micro}"), ("macro_f1", r"\textsf{macro}"), ("tail_macro_f1", r"\textsf{tail}"),
             ("PSP@15", r"\pspfifteen"), ("answer_valid_rate", "valid"), ("teacher_trace_ppl_median", r"\ppl"),
             ("LAS", r"\las"), ("M1_P2C", r"\genhead{M1}{\Ptwoc}")]
# Presentation revision (2026-11-16): the main-text Tables 2 and 3 group their rows by training precision, so that each
# matched pair is adjacent and every row names its precision (two cold readers read the old order as "MISTILL loses":
# plain Vanilla CoT-KD was the fp32 row and plain MISTILL the bf16 row). DISPLAY ONLY: the cells, the order in which the
# numbers are registered and every appendix table are unchanged. The default since the paper branch that carries the
# regrouped tables was merged (stamp a2d55de, 2026-11-18); MISTILL_TABLES_BY_PRECISION=0 restores the earlier order.
TABLES_BY_PRECISION = os.environ.get("MISTILL_TABLES_BY_PRECISION", "1") == "1"
MAIN_DISPLAY = {   # per student: the untrained model, the arms trained with bf16 weights, the arms with fp32 master weights
    "Qwen3-4B": ["base", "vanilla_bf16", "mech", "opd", "vanilla", "feature_kd", "distillm2", "mech_fp32", "mech_fp32_l0.01"],
    "SmolLM3-3B": ["base", "vanilla_bf16", "mech", "opd", "vanilla", "feature_kd", "mech_fp32_l0.001"],
}
MAIN_TEX = {       # row labels of the main-text Tables 2 and 3 (the appendix keeps ARM_TEX)
    "base": "Base", "vanilla": r"\vanillakd{} (fp32)", "vanilla_bf16": r"\vanillakd{} (bf16)", "feature_kd": r"\featkd{} (fp32)",
    "distillm2": r"\distillm{} (fp32)", "opd": r"\opd{} (bf16)", "gold": r"\gold{} (bf16; 6{,}144 cap)", "mech": r"\mistill{} (bf16)",
    "mech_fp32": r"\mistill{} (fp32, $\lambda$ 0.1)", "mech_fp32_l0.01": r"\mistill{} (fp32, $\lambda$ 0.01)",
    "mech_fp32_l0.001": r"\mistill{} (fp32, $\lambda$ 0.001)",
}


def main_label(S, arm):
    """The row label of a main-text table: MAIN_TEX when the tables are grouped by precision, else the appendix label."""
    key = arm_key(S, arm)
    return MAIN_TEX.get(key, ARM_TEX[key]) if TABLES_BY_PRECISION else ARM_TEX[key]


def display_order(S, arms):
    """arms (in registration order) -> the order the main-text tables print them in."""
    if not TABLES_BY_PRECISION:
        return list(arms)
    want = [a for a in MAIN_DISPLAY[S] if a in arms]
    return want + [a for a in arms if a not in want]
# Table 45 (tab:app-mech-seeds; main-text view Table 3, tab:mech): own-heads rows per student -- (arm, seeds); seed None = the base student's cell M6-<student>__base
OWN_ROWS = {
    "Qwen3-4B": [("base", [None]), ("vanilla", [0, 1, 2]), ("vanilla_bf16", [0, 1, 2]), ("feature_kd", [0]),
                 ("mech", [0, 1, 2]), ("mech_fp32", [0, 1, 2]), ("mech_fp32_l0.01", [0, 1, 2]),   # fp32 own heads: W1.1 (lambda 0.1) and W1.2 + DT-003 A3 (lambda 0.01, three seeds)
                 ("mech_randheads_t1", [0]), ("mech_randpos_t1", [0])],
    "SmolLM3-3B": [("base", [None]), ("vanilla", [0, 1, 2]), ("vanilla_bf16", [0, 1, 2]), ("feature_kd", [0]), ("mech", [0, 1, 2]),
                   ("mech_fp32_l0.001", [0, 1, 2]),   # ICML R2 seed manifest (one seed set per arm everywhere)
                   ("mech_randheads_t1", [0]), ("mech_randpos_t1", [0])],
}
# cells with an M4 (knock-in) pass but no read-side pass (readside.json, prefix share, M3): their read-side cells print
# "---" (not measured), never a pending marker, and the seed means of read-side columns run over the seeds that have one
NO_READSIDE = {"SmolLM3-3B__vanilla__s2", "SmolLM3-3B__vanilla_bf16__s1", "SmolLM3-3B__vanilla_bf16__s2"} \
    | {f"SmolLM3-3B__mech_fp32_l0.001__s{s}" for s in (0, 1, 2)}
# own-heads cells loaded for the figure data only (fig_data.json["ablation"]): DT-012 Part T, bf16, lambda 0.1, seeds 0-2
FIG_EXTRA_CELLS = {S: [f"{S}__mech_{v}_bf16_l0.1__s{s}" for v in ("tteven", "ttconst", "ttshuf", "ttattn", "ttequal", "randl_lm0")
                       for s in (0, 1, 2)] for S in ("Qwen3-4B", "SmolLM3-3B")}
# ... and the DT-012 P / S / I cells (their M4 knock-in numbers: paper_numbers_icml.run_own; no read-side pass exists for them)
FIG_EXTRA_CELLS["SmolLM3-3B"] += ["SmolLM3-3B__vanilla__s2", "SmolLM3-3B__vanilla_bf16__s1", "SmolLM3-3B__vanilla_bf16__s2"] \
    + [f"SmolLM3-3B__{a}__s{s}" for a in ("mech_fp32_l0.001", "mech_fp32_l0.003", "mech_interonly_t1") for s in (0, 1, 2)]
FIG_EXTRA_CELLS["Qwen3-4B"] += ["Qwen3-4B__mech_interonly_t1__s1", "Qwen3-4B__mech_interonly_t1__s2"]
# own-heads cells read by the revision but not rows of Table 45 (the other swept fp32 lambdas; their prefix share is loaded too)
EXTRA_OWN_CELLS = ["Qwen3-4B__mech_fp32_l0.03__s0", "Qwen3-4B__mech_fp32_l0.3__s0", "Qwen3-4B__mech_fp32_l1__s0"]
# The ablation table (DT-001 §7, walkthrough §5.8; the layout of reviews/docs-sync-2026-09-24/gen_s58_tables.py)
ABL_ROWS = {
    "Qwen3-4B": [("mech_randboth_t1", 0, "A"), ("mech_bottom_t1", 0, "A"), ("mech_p1only_lam0_t1", 0, "A"),
                 ("mech_p2only_lam0_t1", 0, "A"), ("mech_l0.03_0.03", 0, "B"), ("mech_attnonly_t1", 0, "B"),
                 ("mech_interonly_t1", 0, "B"), ("mech_randheads_t1", 1, "C"), ("mech_randheads_pool0_t1", 1, "C"),
                 ("mech_randheads_pool0_t1", 2, "C"), ("mech_k8_t1", 0, "D"), ("mech_k100_t1", 0, "D"),
                 # E: the revision's discriminating controls (W2.1, W2.3, S2-F)
                 ("vanilla_evw4_t1", 0, "E"), ("mech_uniform_t1", 0, "E"), ("mech_nowindow_t1", 0, "E")],
    "SmolLM3-3B": [("mech_bottom_t1", 0, "A$'$"), ("mech_bottom_t1", 1, "A$'$"), ("mech_k8_t1", 0, "A$'$")],
}
MECH_SEEDS = {"Qwen3-4B": [0, 1, 2], "SmolLM3-3B": [0, 1, 2]}
# read_ablations.sh's reference lists: every ablation arm is paired against VS at P2C and VS2 at P2 (macros)
ABL_VS = {"Qwen3-4B": ["mech__s0", "mech__s1", "mech__s2", "base"],
          "SmolLM3-3B": ["mech__s0", "mech__s1", "mech_randheads_t1__s0", "base", "vanilla__s0", "vanilla__s1"]}
ABL_VS2 = {"Qwen3-4B": ["mech__s0", "mech__s1", "mech__s2"], "SmolLM3-3B": ["mech__s0", "mech__s1", "mech_randheads_t1__s0"]}
# read_ablations.sh's secondary pairs and a few more the prose cites (numbers.json / macros only)
SECONDARY = {
    "Qwen3-4B": [("P2C", "mech_randheads_t1__s1", "mech_randheads_t1__s0"), ("P2", "mech_randheads_t1__s1", "mech_randheads_t1__s0"),
                 ("P2C", "mech__s1", "mech__s0"), ("P2", "mech__s1", "mech__s0"),
                 ("P2C", "mech_attnonly_t1__s0", "mech_interonly_t1__s0"),
                 ("P2C", "mech_p2only_lam0_t1__s0", "mech_p1only_lam0_t1__s0"),
                 ("P2C", "mech_randboth_t1__s0", "mech_randpos_t1__s0"), ("P2C", "mech_randboth_t1__s0", "mech_randheads_t1__s0"),
                 ("P2C", "mech_randboth_t1__s0", "vanilla__s0"), ("P2C", "mech_randboth_t1__s0", "vanilla__s1"),
                 ("P2C", "mech_randboth_t1__s0", "vanilla__s2"), ("P2C", "mech_bottom_t1__s0", "mech_randheads_t1__s0"),
                 ("P2", "mech_k100_t1__s0", "mech__s1"), ("P2", "mech_k100_t1__s0", "mech__s2"),
                 ("P2C", "mech_randheads_t1__s0", "mech__s0"), ("P2C", "mech_randpos_t1__s0", "mech__s0"),
                 ("P2C", "mech_randpos_t1__s0", "base"), ("P2", "mech_randheads_t1__s0", "mech__s0"),
                 ("P2C", "vanilla__s2", "vanilla__s1"), ("P2", "vanilla__s2", "vanilla__s1"),
                 # seed-vs-seed within each three-seed arm (the seed-spread comparisons of finding (3) and \S7.6)
                 ("P2C", "vanilla__s1", "vanilla__s0"), ("P2C", "vanilla__s2", "vanilla__s0"),
                 ("P2C", "mech__s2", "mech__s0"), ("P2C", "mech__s2", "mech__s1"),
                 ("P2C", "vanilla_bf16__s1", "vanilla_bf16__s0"), ("P2C", "vanilla_bf16__s2", "vanilla_bf16__s0"),
                 ("P2C", "vanilla_bf16__s2", "vanilla_bf16__s1"), ("P2", "vanilla_bf16__s1", "vanilla_bf16__s0"),
                 ("P2", "vanilla_bf16__s2", "vanilla_bf16__s0"), ("P2", "vanilla_bf16__s2", "vanilla_bf16__s1")],
    "SmolLM3-3B": [("P2C", "mech__s1", "mech__s0"), ("P2", "mech__s1", "mech__s0"), ("P2C", "vanilla__s1", "vanilla__s0"),
                   ("P2", "vanilla__s1", "vanilla__s0"), ("P2C", "mech_randheads_t1__s0", "mech__s0"),
                   ("P2C", "mech_randheads_t1__s0", "mech__s1"), ("P2C", "mech_k8_t1__s0", "mech_bottom_t1__s0"),
                   ("P2", "mech_k8_t1__s0", "mech_bottom_t1__s0"), ("P2C", "mech_bottom_t1__s1", "mech_bottom_t1__s0"),
                   ("P2", "mech_bottom_t1__s1", "mech_bottom_t1__s0"), ("P2C", "mech_k8_t1__s0", "mech_bottom_t1__s1"),
                   ("P2C", "mech_randpos_t1__s0", "base"), ("P2C", "mech_randpos_t1__s0", "mech__s0"),
                   ("P2C", "mech__s0", "vanilla__s0"), ("P2C", "mech_randheads_t1__s0", "vanilla__s0")],
}
# The learning curve (walkthrough §5.7): (arm, eval run, nominal training notes); 500 = every training note (config limit 0)
CURVE_RUNS = ([("base", "Qwen3-4B__base__s0", 0),
               ("vanilla", "Qwen3-4B__vanilla_c100__s0", 100), ("mech", "Qwen3-4B__mech_c100__s0", 100),
               ("vanilla", "Qwen3-4B__vanilla_250__s0", 250), ("mech", "Qwen3-4B__mech_250__s0", 250)]
              + [("vanilla", f"Qwen3-4B__vanilla__s{s}", 500) for s in (0, 1, 2)]
              + [("vanilla_bf16", f"Qwen3-4B__vanilla_bf16__s{s}", 500) for s in (0, 1, 2)]
              + [("mech", f"Qwen3-4B__mech__s{s}", 500) for s in (0, 1, 2)])
SIZE_TOK = {0: "Zero", 100: "OneHundred", 250: "TwoFifty", 500: "Full"}
EXPECTED_PREC = {"vanilla_bf16": "bf16"}   # a label for a row whose runs have not landed (bf16 by the arm's definition)
# Table 11 (tab:heads-app): the representative heads and their profile (interpretation from WALKTHROUGH/CHARACTERIZATION.md §7.1)
HEADS = [("L39H38", "shared (emission)"), ("L26H36", "chapter"), ("L26H37", "chapter"), ("L27H11", "chapter"),
         ("L27H13", "chapter"), ("L39H10", "shared, character-heavy"), ("L39H37", "character"), ("L39H12", "character"),
         ("L38H22", "character"), ("L36H10", "character"), ("L30H11", "contrastive"), ("L38H39", "contrastive")]
N_HEADS_TEACHER = 40                  # Qwen3-14B: 40 layers x 40 heads = 1,600 (index = layer * 40 + head)
LAYER_BINS = [(0, 11), (12, 23), (24, 31), (32, 39)]
KS = (3, 8, 16, 40, 100)
SUFFIX_OK = re.compile(r"^[A-Za-z]+$")


# ------------------------------------------------------------------ logging
class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, msg):
        self.lines.append(msg)
        print(msg, file=sys.stderr, flush=True)

    def warn(self, msg):
        self("WARNING: " + msg)


LOG = Log()


# ------------------------------------------------------------------ formatting (LaTeX-ready text)
ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen "
        "Seventeen Eighteen Nineteen").split()
TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + "Hundred" + (words(n % 100) if n % 100 else "")
    return words(n // 1000) + "Thousand" + (words(n % 1000) if n % 1000 else "")


def head_tok(h: str) -> str:
    m = re.fullmatch(r"L(\d+)H(\d+)", h)
    return "L" + words(int(m.group(1))) + "H" + words(int(m.group(2)))


def head_tex(h: str) -> str:
    m = re.fullmatch(r"L(\d+)H(\d+)", h)
    return r"\head{%s}{%s}" % (m.group(1), m.group(2))


def isnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and not math.isinf(v)


MINUS = r"\ensuremath{-}"


def fnum(v, d=3):
    """0.187 / \\ensuremath{-}0.150 (a true minus in text and math); -0.000 prints as 0.000."""
    if not isnum(v):
        return None
    s = f"{abs(v):.{d}f}"
    return (MINUS + s) if (v < 0 and float(s) != 0) else s


def fsgn(v, d=3):
    """+0.034 / \\ensuremath{-}0.034, as m4_paired.py and read_dt.py print their differences."""
    if not isnum(v):
        return None
    s = f"{abs(v):.{d}f}"
    return (MINUS + s) if (v < 0 and float(s) != 0) else ("+" + s)


def fsd(v, d=3):
    """sd without the leading zero (.007), for the stacked sd line."""
    if not isnum(v):
        return None
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("0.") else s


def fp(p):
    """p-values as gen_s58_tables.py prints them: 2 decimals >= 0.01, 3 decimals >= 0.001, else m x 10^-e."""
    if not isnum(p):
        return None
    if p >= 0.995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.0e}".split("e")
    e = int(e)
    return (r"\ensuremath{10^{%d}}" % e) if m == "1" else (r"\ensuremath{%s{\times}10^{%d}}" % (m, e))


def fint(n):
    if not isnum(n):
        return None
    return f"{int(round(n)):,}".replace(",", "{,}")


def fpct(v, d=0):
    if not isnum(v):
        return None
    return f"{100 * v:.{d}f}" + r"\%"


def tex_escape(s: str) -> str:
    return (s.replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("{", "(").replace("}", ")").replace("^", "").replace("$", ""))


PEND = r"\TODORESULT{--}"            # a table cell not yet measured (red in draft mode, an error in final mode)
NA = "---"                            # not measured by design (e.g. LAS / M1 of a task-only run)


# ------------------------------------------------------------------ the number registry
class Reg:
    def __init__(self):
        self.items = {}
        self.macros = set()
        self.order = []

    def add(self, toks, value=None, text=None, *, stat="", src="", desc="", na=False, section=""):
        """Register one number. value None -> pending (\\TODORESULT), unless na (not measured by design)."""
        toks = [t for t in toks if t]
        for t in toks:
            if not SUFFIX_OK.match(t):
                raise ValueError(f"non-letter macro token {t!r} in {toks}")
        key = ".".join(toks)
        macro = "N" + "".join(toks)
        if macro in self.macros:
            raise ValueError(f"duplicate macro \\{macro} (key {key})")
        self.macros.add(macro)
        if isinstance(value, float) and value != value:
            # a reader returned NaN: not computable (e.g. read_dt's Wilcoxon needs >= 6 non-zero per-note differences;
            # GOLD scores 0 on every note), which is not the same as not yet measured
            value, na = None, True
            stat = (stat + "; " if stat else "") + "not computable (the reader returned NaN)"
        pending = value is None and not na
        if na:
            text = NA
        elif pending:
            text = r"\TODORESULT{%s pending}" % tex_escape(desc or key)
        elif text is None:
            text = fnum(value) if isinstance(value, float) else str(value)
        self.items[key] = dict(macro=macro, value=value, text=text, stat=stat, source=src, desc=desc,
                               pending=pending, na=na, section=section)
        self.order.append(key)
        return self.items[key]

    def cell(self, toks, value, text, **kw):
        """Register and return the table-cell text (PEND for a pending cell, NA for not-measured)."""
        it = self.add(toks, value, text, **kw)
        return NA if it["na"] else (PEND if it["pending"] else it["text"])

    def pending(self):
        return [k for k in self.order if self.items[k]["pending"]]

    def write(self, out: Path, meta: dict):
        (out / "numbers.json").write_text(json.dumps({"meta": meta, "numbers": {k: self.items[k] for k in self.order}},
                                                     indent=1, default=float))
        lines = [
            "% GENERATED FILE -- do not edit by hand.",
            f"% Written by mistill/scripts/paper_numbers.py at {meta['generated']} (repo {meta['repo_commit']}), "
            f"from {meta['artifacts']}.",
            "% Every result number in the paper is a macro defined here (naming scheme: the header of paper_numbers.py);",
            "% prose never carries literals. A number not yet measured expands to \\TODORESULT{... pending}.",
            f"% {len(self.order)} macros, {len(self.pending())} pending.",
            r"\providecommand{\genmissing}[1]{\TODORESULT{#1 (paper\_numbers.py)}}",
            "% table helpers: a mean with its sd stacked below, a value with a second line, a two-line header",
        ] + HELPERS
        sec = None
        for k in self.order:
            it = self.items[k]
            if it["section"] != sec:
                sec = it["section"]
                lines += ["", "% " + "=" * 100, f"% {sec}", "% " + "=" * 100]
            note = it["stat"] + (f" | {it['source']}" if it["source"] else "")
            lines.append(f"% {k}" + (f" | {note}" if note else ""))
            lines.append(r"\newcommand{\%s}{%s}" % (it["macro"], it["text"]))
        (out / "numbers.tex").write_text("\n".join(lines) + "\n")


R = Reg()


# ------------------------------------------------------------------ small helpers
def jload(p):
    p = Path(p)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError) as e:
        LOG.warn(f"unreadable {p}: {e}")
        return None


def dig(j, *path):
    for k in path:
        if j is None:
            return None
        if isinstance(j, dict):
            j = j.get(k)
        elif isinstance(j, (list, tuple)) and isinstance(k, int) and -len(j) <= k < len(j):
            j = j[k]
        else:
            return None
    return j


def run_cmd(cmd, log_name, out_dir):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env, cwd=REPO)
    logs = out_dir / "logs"
    logs.mkdir(exist_ok=True)
    with open(logs / log_name, "a") as f:
        f.write("$ " + " ".join(str(c) for c in cmd) + "\n" + r.stdout + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
                + f"\n[exit {r.returncode}]\n\n")
    if r.returncode:
        raise RuntimeError(f"{cmd[1]} failed (exit {r.returncode}); see logs/{log_name}\n{r.stderr[-2000:]}")
    return r.stdout


HELPERS = [
    r"\providecommand{\gensd}[2]{\begin{tabular}[t]{@{}c@{}}#1\\[-2pt]{\scriptsize$\pm$#2}\end{tabular}}",
    r"\providecommand{\genstack}[2]{\begin{tabular}[t]{@{}c@{}}#1\\[-2pt]{\scriptsize #2}\end{tabular}}",
    r"\providecommand{\genstackl}[2]{\begin{tabular}[t]{@{}l@{}}#1\\[-2pt]{\scriptsize #2}\end{tabular}}",
    r"\providecommand{\genhead}[2]{\begin{tabular}[b]{@{}c@{}}#1\\#2\end{tabular}}",
    r"\providecommand{\genstackiii}[3]{\begin{tabular}[t]{@{}c@{}}#1\\[-2pt]{\scriptsize #2}\\[-3pt]{\scriptsize #3}\end{tabular}}",
]


def tabular(colspec, header, body, *, pre="", note="", wrap=False):
    """A complete booktabs tabular. body items: list of cells | 'mid' | ('panel', text, ncols) | ('raw', latex).
    wrap: shrink to the line width if (and only if) wider (adjustbox, loaded by styles/debstyle.sty)."""
    out = ["%% GENERATED FILE -- written by mistill/scripts/paper_numbers.py; do not edit by hand."]
    out += [f"%% {ln}" for ln in note.splitlines() if ln.strip()]
    out += HELPERS
    if pre:
        out.append(pre)
    if wrap:
        out.append(r"\begin{adjustbox}{max width=\linewidth}")
    out.append(r"\begin{tabular}{%s}" % colspec)
    out.append(r"\toprule")
    out += header
    out.append(r"\midrule")
    for row in body:
        if row == "mid":
            out.append(r"\midrule")
        elif isinstance(row, tuple) and row[0] == "panel":
            out.append(r"\multicolumn{%d}{@{}l}{%s} \\" % (row[2], row[1]))
        elif isinstance(row, tuple) and row[0] == "raw":
            out.append(row[1])
        else:
            out.append(" & ".join(row) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    if wrap:
        out.append(r"\end{adjustbox}")
    return "\n".join(out) + "\n"


def strip_trailing_mid(body):
    while body and body[-1] == "mid":
        body.pop()
    return body


# ------------------------------------------------------------------ characterization (HD-001, HD-002)
AUDIT_RE = re.compile(r"^\s+(P1|P2|P2C|NULL)\s+n=\s*(\d+)\s+margin p10\s+([+-]?[\d.]+)\s+median\s+([+-]?[\d.]+)\s+p90\s+([+-]?[\d.]+)")
EVENT_FALLBACK = {"P1": 2064, "P2": 7688, "P2C": 3855, "NULL": 2000}   # WALKTHROUGH/CHARACTERIZATION.md §3


def parse_readout_audit(path: Path):
    """READOUT.log's 'AUDIT: is the chapter letter a live decision?' block (read_readout.py): event counts and margins."""
    if not path.is_file():
        return None
    out = {}
    for line in path.read_text().splitlines():
        m = AUDIT_RE.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = dict(n=int(m.group(2)), p10=float(m.group(3)), median=float(m.group(4)), p90=float(m.group(5)))
    return out if len(out) == 4 else None


def head_index(h):
    m = re.fullmatch(r"L(\d+)H(\d+)", h)
    return int(m.group(1)) * N_HEADS_TEACHER + int(m.group(2))


def characterization(A: Path, T: dict):
    hd1, hd2 = A / "HD-001", A / "HD-002"
    fa, hc, rs = jload(hd1 / "faithfulness2.json"), jload(hd1 / "head_sets_contrast.json"), jload(hd1 / "readside.json")
    lc, ls, hl = jload(hd1 / "locus.json"), jload(hd1 / "locus_sets.json"), jload(hd1 / "head_sets_locus.json")
    cmp_ = jload(hd2 / "compare.json")
    src_f = "HD-001/faithfulness2.json"

    # ---------------- Table 6 (App. C): events
    sec = "Table 6 (tab:events-app, App. C) -- decision events over the 100 characterization traces (HD-001)"
    audit = parse_readout_audit(hd1 / "READOUT.log") or parse_readout_audit(hd1 / "ANALYSIS.log")   # AICR: ANALYSIS.log
    fallback_note = ""
    if audit is None:
        LOG.warn("HD-001 READOUT.log / ANALYSIS.log audit block not found: Table 6 counts are the literal fallback (TODO)")
        fallback_note = "\nTODO: READOUT.log not found -- the Events column is the LITERAL of WALKTHROUGH/CHARACTERIZATION.md §3."
    rows = []
    desc = {"P1": r"chapter letter (region of the label space)",
            "P2": r"each character (code within the prefix)",
            "P2C": r"character diverging from a named sibling",
            "NULL": r"prose position, random target (calibration)"}
    for ph in ("P1", "P2", "P2C", "NULL"):
        t = PH_TOK[ph]
        if audit:
            n = R.cell(("Ev", t, "Count"), audit[ph]["n"], fint(audit[ph]["n"]), stat="events over the 100 traces",
                       src="HD-001/READOUT.log or ANALYSIS.log (audit block)", section=sec)
            med = R.cell(("Ev", t, "Margin"), audit[ph]["median"], fsgn(audit[ph]["median"], 2),
                         stat="median decision margin (nats) over events", src="HD-001/READOUT.log or ANALYSIS.log (audit block)", section=sec)
        else:
            R.add(("Ev", t, "Count"), EVENT_FALLBACK[ph], fint(EVENT_FALLBACK[ph]), stat="LITERAL FALLBACK (TODO)", section=sec)
            n = fint(EVENT_FALLBACK[ph])                       # TODO literal (see the file header)
            med = R.cell(("Ev", t, "Margin"), None, None, desc=f"{ph} median margin", section=sec)
        if ph == "NULL":
            sub = NA
        else:
            ne = dig(fa, ph, "n_events")
            nn = dig(fa, ph, "wins_ki_global_vs_random", "40", 1)   # notes with such events (P2C: 92 of the 100 traced)
            sub = R.cell(("Ev", t, "FaithCount"), ne, fint(ne), stat="events in the faithfulness pass", src=src_f,
                         desc=f"{ph} faithfulness events", section=sec)
            nn_t = R.cell(("Ev", t, "FaithNotes"), nn, fint(nn), stat="notes with such events", src=src_f,
                          desc=f"{ph} notes", section=sec)
            sub = f"{sub} ({nn_t})"
        rows.append([{"P1": r"\Pone", "P2": r"\Ptwo", "P2C": r"\Ptwoc", "NULL": r"\Pnull"}[ph], desc[ph], n, sub, med])
    T["tab_events.tex"] = tabular(
        "@{}llrrr@{}",
        [r"Event & Decision & \genhead{Events}{(100 traces)} & \genhead{Faithfulness}{pass (notes)} & \genhead{Median}{margin} \\"],
        rows, note="Table 6 (tab:events-app). Counts and median margins (nats): HD-001/READOUT.log audit block (read_readout.py);\n"
                   "faithfulness-pass counts: HD-001/faithfulness2.json n_events / n_notes (P2 <= 50 per note, P2C <= 40, seeded)."
                   + fallback_note)

    # ---------------- Tables 1 and 10: necessity and knock-in bins
    sec = "Table 1 (tab:faithfulness; every k: Table 10, tab:faithfulness-app) -- necessity and knock-in of the global per-phase sets at every k (HD-001; median over notes of per-note means)"
    body = []
    denom = {}
    for ph in ("P1", "P2", "P2C"):
        denom[ph] = dig(fa, ph, "wins_ki_global_vs_random", "40", 1)      # notes with events of this kind (P2C: 92)
        R.add(("Faith", PH_TOK[ph], "Notes"), denom[ph], fint(denom[ph]), stat="notes with events of this kind (sign-test denominator)",
              src=src_f, desc=f"{ph} notes", section=sec)
    for test, ttok, title in (("necessity", "Nec", r"\textit{Necessity: share of the clean margin destroyed by mean-ablating the set ($>1$: decision flipped)}"),
                              ("knockin", "Ki", r"\textit{Sufficiency by knock-in: share of the clean decision restored in another patient's context}")):
        body.append(("panel", title, 13))
        wins_key = "wins_nec_global_vs_random" if test == "necessity" else "wins_ki_global_vs_random"
        for k in KS:
            row = [str(k)]
            for ph in ("P1", "P2", "P2C"):
                for var, vtok in (("global", "Global"), ("random", "Random"), ("bottom", "Bottom")):
                    v = dig(fa, ph, test, str(k), var)
                    row.append(R.cell(("Faith", PH_TOK[ph], ttok, "K" + words(k), vtok), v, fnum(v, 2),
                                      stat="median over notes of per-note means", src=src_f,
                                      desc=f"{ph} {test} k={k} {var}", section=sec))
                v = dig(fa, ph, test, str(k), "local")
                R.add(("Faith", PH_TOK[ph], ttok, "K" + words(k), "Own"), v, fnum(v, 2),
                      stat="median over notes of per-note means (the note's own ranking)", src=src_f,
                      desc=f"{ph} {test} k={k} own", section=sec)
                w = dig(fa, ph, wins_key, str(k))
                row.append(R.cell(("Faith", PH_TOK[ph], ttok, "K" + words(k), "Wins"), w[0] if w else None,
                                  fint(w[0]) if w else None, stat=f"notes where global > random (of {w[1] if w else '?'})",
                                  src=src_f, desc=f"{ph} {test} k={k} notes", section=sec))
            body.append(row)
        body.append("mid")
    strip_trailing_mid(body)
    for ph in ("P1", "P2", "P2C"):
        cm = dig(fa, ph, "donor", "corr_median")
        R.add(("Faith", PH_TOK[ph], "CorrMargin"), -cm if isnum(cm) else None, fnum(-cm, 1) if isnum(cm) else None,
              stat="median margin (nats) against the clean decision in the corrupted (donor) run, sign flipped", src=src_f,
              desc=f"{ph} donor margin", section=sec)
    hdr = [r" & \multicolumn{4}{c}{\Pone{} (chapter)} & \multicolumn{4}{c}{\Ptwo{} (character)} & \multicolumn{4}{c}{\Ptwoc{} (contrastive)} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
           r"$k$ & global & random & bottom & notes & global & random & bottom & notes & global & random & bottom & notes \\"]
    T["tab_faithfulness.tex"] = tabular(
        "@{}r cccc cccc cccc@{}", hdr, body, pre=r"\setlength{\tabcolsep}{3.5pt}",
        note=f"Table 10 (tab:faithfulness-app). {src_f}: global top-k / random-k / global bottom-k, median over notes of per-note\n"
             f"means; 'notes' = notes on which the global set beats random (sign-test counts; P1 and P2 of {denom.get('P1')} /\n"
             f"{denom.get('P2')} notes, P2C of {denom.get('P2C')}).")
    # the main text prints k = 3, 8, 40, 100 (the k = 16 rows stay in the appendix copy, tab_faithfulness.tex)
    T["tab_faithfulness_main.tex"] = tabular(
        "@{}r cccc cccc cccc@{}", hdr, [r for r in body if not (isinstance(r, list) and r[0] in KS_APPENDIX_ONLY)],
        pre=r"\setlength{\tabcolsep}{3.5pt}",
        note="Table 1 as the main text prints it (tab:faithfulness): tab_faithfulness.tex without the k in KS_APPENDIX_ONLY;\n"
             "the same registered cells (no new numbers).")

    # ---------------- Table 11 (App. D): phase structure
    sec = "Table 11 (tab:heads-app, App. D) -- decision-specific importance I_c per phase (HD-001 head_sets_contrast.json; mean over notes)"
    src_h = "HD-001/head_sets_contrast.json"
    ok_index = False
    if hc:
        I = hc["P1"]["I_contrast"]
        top = hc["P1"]["ranking_contrast"][0]
        ok_index = len(I) == N_HEADS_TEACHER ** 2 and abs(I[head_index(top)] - max(I)) < 1e-12
        if not ok_index:
            LOG.warn("head_sets_contrast.json: I_contrast is not indexed by layer*40+head as assumed -- Table 11 left pending")
    ex = dig(fa, "P2C_exact")
    rank_of = {}
    if hc and ok_index:
        for ph in ("P1", "P2", "P2C"):
            rank_of[ph] = {h: i + 1 for i, h in enumerate(hc[ph]["ranking_contrast"])}
    ex_ok = bool(ex) and abs(ex["I"][head_index(ex["ranking_exact_merged"][0])] - max(ex["I"])) < 1e-12
    ex_rank = {h: i + 1 for i, h in enumerate(ex["ranking_exact_merged"])} if ex_ok else {}
    if ex and not ex_ok:
        LOG.warn("faithfulness2.json P2C_exact: I is not indexed by layer*40+head as assumed -- raw-I column pending")
    body = []
    for h, prof in HEADS:
        ht = head_tok(h)
        row = [head_tex(h)]
        for ph in ("P1", "P2", "P2C"):
            if rank_of:
                v = hc[ph]["I_contrast"][head_index(h)]
                r_ = rank_of[ph][h]
                t = R.cell(("Head", ht, PH_TOK[ph], "Ic"), v, fnum(v, 2), stat="I_c (nats), mean over notes", src=src_h,
                           section=sec)
                rt = R.cell(("Head", ht, PH_TOK[ph], "Rank"), r_, fint(r_), stat="rank of 1,600 by I_c", src=src_h,
                            section=sec)
                row.append(f"{t} ({rt})")
            else:
                R.add(("Head", ht, PH_TOK[ph], "Ic"), None, desc=f"{h} {ph} I_c", section=sec)
                R.add(("Head", ht, PH_TOK[ph], "Rank"), None, desc=f"{h} {ph} rank", section=sec)
                row.append(PEND)
        if ex_ok:
            v, r_ = ex["I"][head_index(h)], ex_rank[h]
            t = R.cell(("Head", ht, "PTwoCExact"), v, fnum(v, 2), stat="raw I (nats), exact-merged P2C ranking, mean over notes",
                       src="HD-001/faithfulness2.json P2C_exact", section=sec)
            rt = R.cell(("Head", ht, "PTwoCExactRank"), r_, fint(r_), stat="rank of 1,600, exact-merged",
                        src="HD-001/faithfulness2.json P2C_exact", section=sec)
            row.append(f"{t} ({rt})")
        else:
            R.add(("Head", ht, "PTwoCExact"), None, desc=f"{h} P2C exact I", section=sec)
            row.append(PEND)
        row.append(prof)
        body.append(row)
    lay_cells = []
    if rank_of:
        top40 = hc["P1"]["ranking_contrast"][:40]
        vals = {h: hc["P1"]["I_contrast"][head_index(h)] for h in top40}
        tot = sum(vals.values())
        for lo, hi in LAYER_BINS:
            hs = [h for h in top40 if lo <= int(re.match(r"L(\d+)", h).group(1)) <= hi]
            bt = "Layers" + words(lo) + "To" + words(hi)
            c = R.cell(("Head", "POneTopForty", bt, "Count"), len(hs), str(len(hs)), stat="heads of the P1 top-40 in these layers",
                       src=src_h, section=sec)
            share = sum(vals[h] for h in hs) / tot
            s = R.cell(("Head", "POneTopForty", bt, "Share"), share, fpct(share), stat="share of the top-40's summed I_c",
                       src=src_h, section=sec)
            lay_cells.append(f"{lo}--{hi}: {c} ({s})")
        for a, b in (("P1", "P2"), ("P1", "P2C"), ("P2", "P2C")):
            r_ = float(np.corrcoef(hc[a]["I_contrast"], hc[b]["I_contrast"])[0, 1])
            R.add(("Head", "Corr", PH_TOK[a], PH_TOK[b]), r_, fnum(r_, 2), stat="Pearson correlation of I_c over 1,600 heads",
                  src=src_h, section=sec)
            ov = len(set(hc[a]["ranking_contrast"][:40]) & set(hc[b]["ranking_contrast"][:40]))
            R.add(("Head", "OverlapForty", PH_TOK[a], PH_TOK[b]), ov, str(ov), stat="top-40 overlap (of 40)", src=src_h, section=sec)
        for ph in ("P1", "P2", "P2C"):
            R.add(("Head", PH_TOK[ph], "BhPos"), hc[ph].get("bh_pos"), fint(hc[ph].get("bh_pos")),
                  stat="heads with I_c > 0 at BH q = 0.05", src=src_h, section=sec)
    body.append("mid")
    body.append([r"\multicolumn{6}{@{}l}{\Pone{} top-40 by layer: " + (r" \quad ".join(lay_cells) if lay_cells else PEND) + "}"])
    T["tab_heads.tex"] = tabular(
        "@{}l ccc c l@{}",
        [r" & \multicolumn{3}{c}{$I_c$ (nats; rank of 1{,}600)} & raw $I$ & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
         r"Head & \Pone & \Ptwo & \Ptwoc & \Ptwoc{} exact & profile \\"],
        body, note="Table 11 (tab:heads-app). I_c and ranks: HD-001/head_sets_contrast.json (index = layer*40 + head, checked);\n"
                   "raw I: HD-001/faithfulness2.json P2C_exact (exact-merged refinement; raw, not NULL-calibrated, so not comparable\n"
                   "with the I_c columns). Profiles: WALKTHROUGH/CHARACTERIZATION.md §7.1. Layer shares: of the top-40's summed I_c.")

    # ---------------- read side (prose macros)
    sec = "Read side (HD-001 readside.json; medians over notes)"
    src_r = "HD-001/readside.json"
    for ph in ("P1", "P2", "P2C"):
        g = dig(rs, ph, "groups") or {}
        for grp, gt in ((f"top_{ph}", "Top"), ("random", "Rand"), (f"bottom_{ph}", "Bottom")):
            if ph == "P2" and gt == "Bottom":
                continue                                        # the panel has no bottom-16 for P2
            v = dig(g, grp, "lift_median")
            R.add(("Read", PH_TOK[ph], gt, "Lift"), v, fnum(v, 2), stat="median region lift of the top-16 / random-16 / bottom-16",
                  src=src_r, desc=f"{ph} {gt} lift", section=sec)
        w = g.get("lift_top_gt_random")
        R.add(("Read", PH_TOK[ph], "Wins"), w[0] if w else None, fint(w[0]) if w else None, stat="notes where top > random lift",
              src=src_r, desc=f"{ph} read wins", section=sec)
    for h in ("L26H36", "L28H21", "L26H37", "L39H38", "L39H13", "L38H24", "L27H11"):
        hh = dig(rs, "P1", "heads", h)
        if not hh:
            continue
        sh = hh["shares"]
        reg = sh.get("blk_self_line", 0) + sh.get("blk_same_category", 0) + sh.get("blk_same_chapter", 0)
        R.add(("Read", head_tok(h), "Region"), reg, fnum(reg, 2), stat="share of attention on the emitted chapter's inventory lines (P1)",
              src=src_r, section=sec)
        R.add(("Read", head_tok(h), "Prose"), sh.get("trace_prose"), fnum(sh.get("trace_prose"), 2),
              stat="share of attention on the trace prose (P1)", src=src_r, section=sec)
        R.add(("Read", head_tok(h), "Lift"), hh["lift"], fnum(hh["lift"], 1), stat="region lift (P1)", src=src_r, section=sec)
        R.add(("Read", head_tok(h), "R"), hh["r_share_imp"], fsgn(hh["r_share_imp"], 2),
              stat="Pearson r (region share, importance) across events", src=src_r, section=sec)
    for h in ("L30H11", "L38H39", "L38H22"):
        hh = dig(rs, "P2C", "heads", h)
        if not hh:
            continue
        R.add(("Read", head_tok(h), "Sibling"), hh["shares"].get("trace_sibling"), fnum(hh["shares"].get("trace_sibling"), 2),
              stat="share on the near-miss's earlier mentions (P2C)", src=src_r, section=sec)
        R.add(("Read", head_tok(h), "Own"), hh["shares"].get("trace_self"), fnum(hh["shares"].get("trace_self"), 2),
              stat="share on the code's own earlier mentions (P2C)", src=src_r, section=sec)
        R.add(("Read", head_tok(h), "PTwoCR"), hh["r_share_imp"], fsgn(hh["r_share_imp"], 2),
              stat="Pearson r (share, importance), P2C", src=src_r, section=sec)
    v = dig(rs, "P2C", "groups", "random", "shares", "trace_sibling")
    R.add(("Read", "PTwoC", "RandSibling"), v, fnum(v, 2), stat="random-16 share on the near-miss's earlier mentions",
          src=src_r, section=sec)

    # ---------------- prose locus (prose macros)
    sec = "Prose locus (HD-001 locus.json, locus_sets.json, head_sets_locus.json)"
    c = dig(lc, "categories", "all") or {}
    for k, t in (("window", "Window"), ("inherited", "Inherited"), ("probe_fail", "ProbeFail"), ("at_q", "AtQ")):
        R.add(("Locus", t), c.get(k), fnum(c.get(k), 2), stat=f"share of the {c.get('n', '?')} chapter mentions",
              src="HD-001/locus.json", section=sec)
        R.add(("Locus", t, "Pct"), c.get(k), fpct(c.get(k)), stat="the same, in percent", src="HD-001/locus.json", section=sec)
    R.add(("Locus", "Mentions"), c.get("n"), fint(c.get("n")), stat="chapter mentions", src="HD-001/locus.json", section=sec)
    R.add(("Locus", "DMedian"), c.get("d_median"), fint(c.get("d_median")), stat="median locus distance (tokens before the letter)",
          src="HD-001/locus.json", section=sec)
    fo = dig(lc, "categories", "first_of_note", "d_median")
    R.add(("Locus", "FirstCodeD"), fo, fint(fo), stat="median locus distance, first code of a note", src="HD-001/locus.json", section=sec)
    jm = dig(lc, "transition", "jump_median")
    R.add(("Locus", "Jump"), jm, fnum(jm, 1), stat="median one-step jump of the forced margin at the locus (nats)",
          src="HD-001/locus.json", section=sec)
    lt = dig(lc, "locus_token") or {}
    if lt.get("classes") and "desc_self" in lt["classes"]:
        i = lt["classes"].index("desc_self")
        own, base_ = lt["locus_window"][i], lt["base"][i]
        R.add(("Locus", "OwnDesc"), own, fnum(own, 2), stat="share of window loci at a word of the code's own description",
              src="HD-001/locus.json", section=sec)
        R.add(("Locus", "OwnDesc", "Pct"), own, fpct(own), stat="the same, in percent", src="HD-001/locus.json", section=sec)
        R.add(("Locus", "OwnDesc", "Lift"), own / base_, fnum(own / base_, 0), stat="over its base rate", src="HD-001/locus.json",
              section=sec)
    ov = dig(lc, "rankings", "win_all", "overlap_emission") or {}
    for k in ("8", "16", "40"):
        R.add(("Locus", "OverlapEmission", "K" + words(int(k))), ov.get(k), fint(ov.get(k)),
              stat="prose-time top-k shared with the emission top-k", src="HD-001/locus.json rankings.win_all", section=sec)
    lay = dig(lc, "rankings", "win_all", "layers_top") or {}
    for b, n in lay.items():
        lo, hi = (int(x) for x in b.split("-"))
        R.add(("Locus", "TopForty", "Layers" + words(lo) + "To" + words(hi)), n, fint(n), stat="prose-time top-40 heads in these layers",
              src="HD-001/locus.json rankings.win_all", section=sec)
    for k in (8, 16, 40):
        v = dig(ls, "necessity", "all", f"prose_top{k}_win", "median")
        R.add(("Locus", "ProseWin", "K" + words(k)), v, fnum(v, 2),
              stat="window-only ablation of the global prose-time top-k: share of the forced margin destroyed (median over notes)",
              src="HD-001/locus_sets.json", section=sec)
        v = dig(ls, "necessity", "all", f"rand{k}_win", "median")
        R.add(("Locus", "RandWin", "K" + words(k)), v, fnum(v, 2), stat="the same for random-k", src="HD-001/locus_sets.json", section=sec)
        w = dig(ls, "necessity", "all", f"sign_k{k}", "prose_gt_rand_win")
        R.add(("Locus", "ProseWin", "K" + words(k), "Wins"), w[0] if w else None, fint(w[0]) if w else None,
              stat=f"notes where prose-time > random (of {w[1] if w else '?'})", src="HD-001/locus_sets.json", section=sec)
    v = dig(lc, "faithfulness", "all", "loc_top16_win", "median")
    R.add(("Locus", "OwnSetWin", "KSixteen"), v, fnum(v, 2), stat="window-only ablation of each note's own locus top-16 (pass A, median over notes)",
          src="HD-001/locus.json faithfulness.all", section=sec)
    for k in (8, 16, 40):
        v = dig(lc, "faithfulness", "all", f"emis_top{k}_win", "median")
        if v is not None:
            R.add(("Locus", "EmissionWin", "K" + words(k)), v, fnum(v, 2), stat="window-only ablation of the emission top-k (median over notes)",
                  src="HD-001/locus.json faithfulness.all", section=sec)
    for grp, gt in (("prose_top", "Prose"), ("emission_top", "Emission"), ("random", "Random")):
        for cat, ct in (("note", "Note"), ("region", "Region"), ("prose", "ProseText")):
            v = dig(ls, "read", "locus", grp, cat)
            R.add(("Locus", "Read", gt, ct), v, fnum(v, 2), stat=f"top-16 share of attention on the {cat} at the locus token",
                  src="HD-001/locus_sets.json read.locus", section=sec)
    if hl:
        for i, h in enumerate(hl["P1_locus"]["ranking_contrast"][:3]):
            R.add(("Locus", "TopHead", words(i + 1)), h, head_tex(h), stat="prose-time ranking position",
                  src="HD-001/head_sets_locus.json", section=sec)

    # ---------------- HD-002 vs HD-001 (appendix table)
    sec = "HD-002 (retrieved shortlist) vs HD-001 (full inventory), same 100 notes (HD-002/compare.json + each run's locus files)"
    src_c = "HD-002/compare.json"
    body = [("panel", r"\textit{Contrast rankings over 1{,}600 heads (agreement between the two; \Pone{} / \Ptwo{} / \Ptwoc)}", 3)]
    for lab, key, fmt_ in (("Spearman", "spearman", lambda v: fnum(v, 2)), ("top-40 shared (of 40)", "overlap40", fint),
                           ("top-8 shared (of 8)", "overlap8", fint)):
        cells = []
        for ph in ("P1", "P2", "P2C"):
            r_ = dig(cmp_, "rankings", ph) or {}
            v = r_.get("spearman") if key == "spearman" else dig(r_, "overlap", "40" if key == "overlap40" else "8")
            tok = {"spearman": "Spearman", "overlap40": "OverlapForty", "overlap8": "OverlapEight"}[key]
            cells.append(R.cell(("Short", PH_TOK[ph], tok), v, fmt_(v), stat=lab, src=src_c, desc=f"{ph} {lab}", section=sec))
        body.append([lab, r"\multicolumn{2}{c}{" + " / ".join(cells) + "}"])
    body.append("mid")
    body.append(("panel", r"\textit{Global per-phase sets (median over notes; \Pone{} / \Ptwo{} / \Ptwoc)}", 3))
    for lab, test, k, var in (("knock-in, $k=8$", "knockin", 8, ""), ("knock-in, $k=40$", "knockin", 40, ""),
                              ("knock-in, random-40", "knockin", 40, "random_"), ("necessity, $k=40$", "necessity", 40, "")):
        full, short = [], []
        for ph in ("P1", "P2", "P2C"):
            cell = dig(cmp_, "faithfulness", ph, f"{test}@{k}") or {}
            a, b = cell.get(var + "a"), cell.get(var + "b")
            tok = ("Ki" if test == "knockin" else "Nec") + "K" + words(k) + ("Rand" if var else "")
            full.append(R.cell(("Short", PH_TOK[ph], tok, "Full"), a, fnum(a, 2), stat=f"{lab}, full inventory", src=src_c,
                               desc=f"{ph} {lab} full", section=sec))
            short.append(R.cell(("Short", PH_TOK[ph], tok, "Short"), b, fnum(b, 2), stat=f"{lab}, shortlist", src=src_c,
                                desc=f"{ph} {lab} shortlist", section=sec))
        body.append([lab, " / ".join(full), " / ".join(short)])
    body.append("mid")
    body.append(("panel", r"\textit{Read side (top-16 heads)}", 3))
    for lab, ph, key, tok, d in ((r"\Pone{} share on the emitted chapter's lines", "P1", "region", "Region", 2),
                                 (r"\Pone{} region lift", "P1", "lift", "Lift", 2),
                                 (r"\Ptwoc{} share on the near-miss's mentions", "P2C", "near_miss", "NearMiss", 3)):
        a, b = dig(cmp_, "readside", ph, key + "_a"), dig(cmp_, "readside", ph, key + "_b")
        body.append([lab, R.cell(("Short", "Read", PH_TOK[ph], tok, "Full"), a, fnum(a, d), stat=lab, src=src_c, section=sec),
                     R.cell(("Short", "Read", PH_TOK[ph], tok, "Short"), b, fnum(b, d), stat=lab, src=src_c, section=sec)])
    body.append("mid")
    body.append(("panel", r"\textit{Prose locus (chapter mentions)}", 3))
    for lab, key, tok, f_ in (("median distance (tokens)", "d_median", "DMedian", fint),
                              ("decided in the window", "window", "Window", lambda v: fnum(v, 2)),
                              ("inherited from an earlier code", "inherited", "Inherited", lambda v: fnum(v, 2)),
                              ("never decisive under the probe", "probe_fail", "ProbeFail", lambda v: fnum(v, 2))):
        a, b = dig(cmp_, "locus", key, "a"), dig(cmp_, "locus", key, "b")
        body.append([lab, R.cell(("Short", "Locus", tok, "Full"), a, f_(a), stat=lab, src=src_c, section=sec),
                     R.cell(("Short", "Locus", tok, "Short"), b, f_(b), stat=lab, src=src_c, section=sec)])
    ptr = dig(cmp_, "locus", "prose_time_ranking") or {}
    body.append(["prose-time ranking: Spearman / top-40 shared",
                 r"\multicolumn{2}{c}{" + R.cell(("Short", "Locus", "ProseSpearman"), ptr.get("spearman"), fnum(ptr.get("spearman"), 2),
                                                  stat="prose-time ranking Spearman", src=src_c, section=sec)
                 + " / " + R.cell(("Short", "Locus", "ProseOverlapForty"), dig(ptr, "overlap", "40"), fint(dig(ptr, "overlap", "40")),
                                  stat="prose-time top-40 shared", src=src_c, section=sec) + "}"])
    # window-only ablations: pass A (locus.json: each note's own locus top-16 vs the emission top-16, matched k) and
    # pass B (locus_sets.json: the GLOBAL prose-time top-8, the paper's §3.4 number)
    for lab, fname, key, tok in (("window-only ablation, locus top-16 (pass A)", "locus.json", ("faithfulness", "all", "loc_top16_win", "median"), "LocusWinSixteen"),
                                 ("window-only ablation, emission top-16 (pass A)", "locus.json", ("faithfulness", "all", "emis_top16_win", "median"), "EmissionWinSixteen"),
                                 ("window-only ablation, global prose-time top-8 (pass B)", "locus_sets.json", ("necessity", "all", "prose_top8_win", "median"), "ProseWinEight")):
        v = [dig(jload(d / fname), *key) for d in (hd1, hd2)]
        body.append([lab, R.cell(("Short", "Locus", tok, "Full"), v[0], fnum(v[0], 2), stat=lab + ", median over notes", src=f"HD-001/{fname}", section=sec),
                     R.cell(("Short", "Locus", tok, "Short"), v[1], fnum(v[1], 2), stat=lab + ", median over notes", src=f"HD-002/{fname}", section=sec)])
    T["tab_hdcompare.tex"] = tabular(
        "@{}lcc@{}", [r"Quantity & Full inventory (HD-001) & Shortlist (HD-002) \\"], body,
        note="App. G table (tab:hdcompare). HD-002/compare.json (scripts/compare_hd.py) for the rankings, faithfulness, read\n"
             "side and locus shares; the window-only rows from each run's locus_sets.json / locus.json.")


# ------------------------------------------------------------------ distillation: evaluation runs and read_dt
RUN_RE = re.compile(r"^(Qwen3-4B|SmolLM3-3B)__([A-Za-z0-9_.]+)__s(\d+)(_test)?$")   # _test: the fp32 lambda sweep's test evals (W1.2)


# Artifacts to leave out of a build although they exist (comma-separated run / cell names, exact): DT-003 Stage 1 regenerates the
# A0 numbers while A3's seed cells already sit in artifacts/ -- nothing from a campaign enters the paper before the user's review.
EXCLUDE_RUNS = {x.strip() for x in os.environ.get("PN_EXCLUDE_RUNS", "").split(",") if x.strip()}


class Evals:
    """Every complete 150-note test evaluation under DT-000/eval and DT-001/eval (DT-000 wins on a name clash, as in
    read_precision.sh). Complete = metrics.json on the test split with n = 150, plus las.json and mechanism.json unless
    the arm is evaluated for the task only (playbook rule 37: an eval can exit 0 with LAS / M1 never run)."""

    def __init__(self, A: Path):
        self.A = A
        self.runs, self.meta, self.skipped = {}, {}, []
        for root in ("DT-000/eval", "DT-001/eval"):
            base = A / root
            if not base.is_dir():
                LOG.warn(f"no {root} under {A}")
                continue
            for d in sorted(base.iterdir()):
                m = RUN_RE.match(d.name)
                if not m or not d.is_dir():
                    continue
                mj = jload(d / "metrics.json")
                if mj is None:
                    self.skipped.append(f"{root}/{d.name}: no metrics.json yet")
                    continue
                if mj.get("split") != "test" or mj.get("n") != N_TEST:
                    continue                                  # val-set pilots (n = 100) and other splits: not paper rows
                arm = m.group(2)
                need = [] if arm in TASK_ONLY else ["las.json", "mechanism.json"]
                miss = [f for f in need if not (d / f).is_file() or (d / f).stat().st_size == 0]
                if miss:
                    self.skipped.append(f"{root}/{d.name}: missing {', '.join(miss)} (incomplete evaluation, not read)")
                    continue
                name = d.name[:-len("_test")] if m.group(4) else d.name   # the sweep's val cells hold the unsuffixed names (n = 100: skipped above)
                if name in EXCLUDE_RUNS:                                  # PN_EXCLUDE_RUNS: artifacts that exist but must not enter this build (unreviewed campaign cells)
                    self.skipped.append(f"{root}/{d.name}: excluded by PN_EXCLUDE_RUNS"); continue
                if name in self.runs:
                    LOG.warn(f"{name} exists in DT-000/eval and DT-001/eval; the DT-000 copy is read")
                    continue
                self.runs[name] = d
                self.meta[name] = self._run_meta(mj)
        for s in self.skipped:
            LOG(f"eval skipped: {s}")

    def _run_meta(self, mj):
        model = mj.get("model", "")
        meta = {"model": model, "precision": None, "thinking": None, "limit": None}
        if "/artifacts/" in model:
            rel = model.split("/artifacts/", 1)[1]
            run = (self.A / rel).parent if rel.endswith("final") else self.A / rel
            cfg = jload(run / "config.json")
            if cfg:
                bp = cfg.get("bf16_params")
                meta["precision"] = "bf16" if bp is True else ("fp32" if bp is False else None)
                meta["thinking"], meta["limit"] = cfg.get("thinking"), cfg.get("limit")
                meta["run"] = str(run.relative_to(self.A))
        return meta

    def row(self, name):
        d = self.runs.get(name)
        if d is None:
            return None
        r = read_dt.load_run(d)
        return r[0] if r else None


def run_read_dt(evals: Evals, out: Path):
    """read_dt.py once per reference over one directory of symlinks; returns {ref: its --out JSON}."""
    res = {}
    with tempfile.TemporaryDirectory(prefix="paper_numbers_eval_") as tmp:
        for name, d in evals.runs.items():
            os.symlink(d.resolve(), Path(tmp) / name)
        for ref in REFS:
            js = Path(tmp) / f"_dt_{ref}.json"
            run_cmd([sys.executable, SCRIPTS / "read_dt.py", "--eval-dir", tmp, "--reference", ref, "--out", js],
                    "read_dt.log", out)
            res[ref] = json.loads(js.read_text())
    return res


def arm_key(student, arm):
    return "gold" if (student == "SmolLM3-3B" and arm == "opd") else arm


def atok(student, arm):
    return "GOLD" if arm_key(student, arm) == "gold" else ARM_TOK[arm]


def human(student, arm, seed=None):
    return f"{student} {ARM_HUMAN[arm_key(student, arm)]}" + (f" s{seed}" if seed is not None else "")


def student_panel(S, ncols):
    return ("panel", r"\qwenfour" if S == "Qwen3-4B" else r"\smol", ncols)


def register_arm(evals: Evals, dt: dict, S, arm, seeds, exp_seeds, sec):
    """Every read_dt number of one (student, arm): per-seed values (read_dt.load_run), mean / sd over seeds, and the paired
    differences against each reference. Returns (seeds cell, Table 3 cells in TAB4_COLS order)."""
    st, at = STOK[S], atok(S, arm)
    agg = dig(dt, "vanilla", f"{S}__{arm}") or {}
    task_only = arm in TASK_ONLY
    for s in seeds:                                          # per-seed values straight from the eval dirs
        row = evals.row(f"{S}__{arm}__s{s}")
        for met in METRICS_ALL:
            na = task_only and met in (NEEDS_LAS | NEEDS_MECH)
            v = row.get(met) if row else None
            v = v if isnum(v) else None
            R.add((st, at, "S" + words(s), MET_TOK[met]), v, fint(v) if met == "mean_gen_tokens" else fnum(v),
                  stat="one seed", src=f"eval dir {S}__{arm}__s{s}", desc=f"{human(S, arm, s)} {MET_HUMAN[met]}",
                  na=na, section=sec)
    ns = dig(agg, "micro_f1", "n_seeds")
    seeds_t = R.cell((st, at, "Seeds"), ns, str(ns) if ns else None, stat="seeds with a complete evaluation",
                     src="read_dt.py", desc=f"{human(S, arm)} seeds", section=sec)
    if ns and ns < exp_seeds:
        seeds_t += r"\TODORESULT{of %d}" % exp_seeds
    if ns and ns > exp_seeds and sec.startswith("Table 2"):
        raise RuntimeError(f"seed manifest: {S} {arm} has {ns} evaluated seeds, MAIN_ROWS says {exp_seeds} (the means would mix seed sets)")
    cellmap = {}                                             # metric -> cell text; emitted in TAB4_COLS (header) order
    for met in METRICS_ALL:
        na = task_only and met in (NEEDS_LAS | NEEDS_MECH)
        a = agg.get(met)
        d = 0 if met == "mean_gen_tokens" else 3
        mt = R.add((st, at, MET_TOK[met]), a["mean"] if a else None, (fint(a["mean"]) if d == 0 else fnum(a["mean"], d)) if a else None,
                   stat=f"mean over {a['n_seeds'] if a else '?'} seeds", src="read_dt.py",
                   desc=f"{human(S, arm)} {MET_HUMAN[met]}", na=na, section=sec)
        sdv = a["sd"] if (a and a["n_seeds"] > 1) else None
        if a and a["n_seeds"] > 1:
            R.add((st, at, MET_TOK[met], "Sd"), sdv, fint(sdv) if d == 0 else fnum(sdv, d), stat="between-seed sd",
                  src="read_dt.py", section=sec)
        if mt["na"]:
            cellmap[met] = NA
        elif mt["pending"]:
            cellmap[met] = PEND
        else:
            c = mt["text"]
            if a["n_seeds"] > 1:
                c = r"%s{\scriptsize$\pm$%s}" % (c, fsd(sdv, d))   # inline sd (one line per row; the revision's page fit)
            if a["n_seeds"] < exp_seeds:
                c += r"\TODORESULT{%d/%d seeds}" % (a["n_seeds"], exp_seeds)
            cellmap[met] = c
    for ref in REFS:                                         # read_dt.py's paired bootstrap + Wilcoxon, per reference
        if ref == arm:
            continue
        t_ = dig(dt, ref, f"{S}__{arm}") or {}
        for met in PAIRED_METRICS:
            t = t_.get(f"{met}_vs_{ref}")
            na = task_only and met in NEEDS_LAS
            bt = (st, at, MET_TOK[met], "Vs" + ARM_TOK[ref])
            lab = f"{human(S, arm)} {MET_HUMAN[met]} vs {ARM_HUMAN[ref]}"
            stt = f"paired over {N_TEST} notes (seed-averaged per note), arm - {ARM_HUMAN[ref]}"
            R.add(bt + ("Delta",), t and t["delta"], t and fsgn(t["delta"]), stat=stt + ": mean difference",
                  src="read_dt.py", desc=lab + " delta", na=na, section=sec)
            R.add(bt + ("Lo",), t and t["ci_lo"], t and fsgn(t["ci_lo"]), stat="95% bootstrap CI, low",
                  src="read_dt.py", desc=lab + " CI low", na=na, section=sec)
            R.add(bt + ("Hi",), t and t["ci_hi"], t and fsgn(t["ci_hi"]), stat="95% bootstrap CI, high",
                  src="read_dt.py", desc=lab + " CI high", na=na, section=sec)
            R.add(bt + ("P",), t and t["wilcoxon_p"], t and fp(t["wilcoxon_p"]), stat="Wilcoxon p",
                  src="read_dt.py", desc=lab + " p", na=na, section=sec)
    return seeds_t, [cellmap[met] for met, _ in TAB4_COLS]


def other_arms(evals: Evals, dt: dict):
    """read_dt numbers (macros only) for every other arm with a complete evaluation: the controls and ablations."""
    sec = "Other arms (controls, ablations; read_dt.py): task, fidelity and M1, mean over seeds, paired vs each reference"
    main = {(S, a) for S in STUDENTS for a, _ in MAIN_ROWS[S]}
    for key in sorted(dig(dt, "vanilla") or {}):
        S, arm = key.split("__", 1)
        if (S, arm) in main or arm in CURVE_ONLY_ARMS:
            continue
        if arm not in ARM_TOK:
            LOG(f"read_dt arm without a macro token (not registered): {key}")
            continue
        seeds = sorted(int(n.rsplit("__s", 1)[1]) for n in evals.runs if n.startswith(f"{S}__{arm}__s"))
        register_arm(evals, dt, S, arm, seeds, len(seeds), sec)


def main_table(evals: Evals, dt: dict, T: dict):
    sec = "Table 2 (tab:main; paired, per seed: Table 43, tab:app-paired) -- task, fidelity and M1 per arm (read_dt.py; mean and sd over seeds; paired vs each reference)"
    body = []
    for S in STUDENTS:
        st = STOK[S]
        body.append(student_panel(S, 10))
        rows = {}
        for arm, exp_seeds in MAIN_ROWS[S]:
            seeds_t, cells = register_arm(evals, dt, S, arm, list(range(exp_seeds)), exp_seeds, sec)
            label = main_label(S, arm) + (r"\seedmark{1}" if exp_seeds == 1 else "")
            rows[arm] = [label, seeds_t] + cells
            MAIN_CELLS[(S, arm)] = rows[arm]
        for arm in display_order(S, list(rows)):
            body.append(rows[arm])
        body.append("mid")
    strip_trailing_mid(body)
    hdr = [r" & & \multicolumn{4}{c}{external (task)} & & \multicolumn{2}{c}{fidelity} & mech. \\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){8-9}\cmidrule(lr){10-10}",
           r" & & \multicolumn{3}{c}{\textsf{F1}} & & & & & \\",
           r"\cmidrule(lr){3-5}",
           "Arm & Seeds & " + " & ".join(lab for _, lab in TAB4_COLS) + r" \\"]
    T["tab_main.tex"] = tabular(
        "@{}l c cccc c cc c@{}", hdr, body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="Table 2 (tab:main). read_dt.py over every complete 150-note test evaluation (DT-000/eval + DT-001/eval): mean over\n"
             "seeds with the between-seed sd inline; single-seed rows carry \\seedmark{1}. The run named\n"
             "SmolLM3-3B__opd is GOLD (6,144-token cap). \\vanillakd{} rows are DT-000's fp32-master runs; (bf16) rows train\n"
             "--bf16-params like MISTILL. Pending cells are \\TODORESULT; --- = not measured by design (task-only run).")

    # appendix: paired differences against the fp32 and the bf16 vanilla
    body = []
    for S in STUDENTS:
        body.append(student_panel(S, 4))
        for ref in ("vanilla", "vanilla_bf16"):
            body.append(("panel", r"\quad\textit{against %s}" % ARM_TEX[ref], 4))
            for arm, _ in MAIN_ROWS[S]:
                if arm == ref:
                    continue
                at = atok(S, arm)
                row = [r"\quad " + ARM_TEX[arm_key(S, arm)]]
                for met in ("micro_f1", "PSP@15", "LAS"):
                    toks = (STOK[S], at, MET_TOK[met], "Vs" + ARM_TOK[ref])
                    it = [R.items[".".join(toks + (x,))] for x in ("Delta", "Lo", "Hi", "P")]
                    state = lambda x: NA if x["na"] else (PEND if x["pending"] else None)
                    ci = state(it[0]) or r"\pci{%s}{%s}{%s}" % (it[0]["text"], it[1]["text"], it[2]["text"])
                    pv = state(it[3]) or it[3]["text"]
                    row.append(ci if ci in (PEND, NA) else r"\genstack{%s}{$p$ %s}" % (ci, pv))
                body.append(row)
        body.append("mid")
    strip_trailing_mid(body)
    T["tab_paired.tex"] = tabular(
        "@{}l ccc@{}",
        [r"Arm & $\Delta$ per-note F1 [95\% CI] & $\Delta$ \pspfifteen{} [95\% CI] & $\Delta$ \las{} [95\% CI] \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="App. K table (tab:paired). read_dt.py paired tests: arm - reference on the same 150 notes, seed-averaged per note;\n"
             "percentile bootstrap 95% CI (1,000 resamples) and Wilcoxon signed-rank p.")


# ------------------------------------------------------------------ distillation: own-heads mechanism
class Own:
    """M4 / M2 / M3 / M5 / prefix share on each arm's own heads (M6-<cell>/), plus paired per-note M4."""

    def __init__(self, A: Path, out: Path):
        self.A, self.out = A, out
        self._pn, self._m4, self._rs = {}, {}, {}
        self.prefix = {}

    def dir(self, cell):
        return self.A / ("HD-002" if cell == "teacher" else f"M6-{cell}")

    def m4(self, cell):
        if cell not in self._m4:
            self._m4[cell] = read_m4.load(self.dir(cell))
        return self._m4[cell]

    def rs(self, cell):
        if cell not in self._rs:
            self._rs[cell] = read_mech.load_readside(self.dir(cell))
        return self._rs[cell]

    def per_note(self, cell, kind, k=40):
        key = (cell, kind, k)
        if key not in self._pn:
            self._pn[key] = (m4_paired.per_note(self.dir(cell), kind, k, "global", 1.0)
                             if cell != "teacher" and self.m4(cell) else None)
        return self._pn[key]

    def load_prefix(self, cells):
        """read_shares.py over every cell with a readable readside.json; parses 'trace_prefix <share> (<random>)'."""
        ok = [c for c in cells if self.rs(c)]
        if not ok:
            return
        dirs = [self.dir(c) for c in ok]
        txt = run_cmd([sys.executable, SCRIPTS / "read_shares.py", "--kind", "P2C", "--top", "20"] + dirs,
                      "read_shares.log", self.out)
        byname = {d.name: c for d, c in zip(dirs, ok)}
        for line in txt.splitlines():
            parts = line.split()
            if not parts or parts[0] not in byname:
                continue
            m = re.search(r"\btrace_prefix ([\d.]+) \(([\d.]+)\)", line)
            if m:
                self.prefix[byname[parts[0]]] = (float(m.group(1)), float(m.group(2)))

    def pair(self, pairs, kind, k=40):
        """Mirror of m4_paired.py main(): per pair A - B on the shared notes (median of per-note differences, higher /
        lower, two-sided sign test, Clopper-Pearson CI on the win rate) and, for more than one pair, the pooled line."""
        rows, pooled = [], []
        for a, b in pairs:
            pa, pb = self.per_note(a, kind, k), self.per_note(b, kind, k)
            if not pa or not pb:
                return None
            shared = sorted(set(pa) & set(pb))
            d = [pa[n] - pb[n] for n in shared]
            pooled += d
            w, l = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
            lo, hi = read_mech.cp_ci(w, len(d))
            rows.append(dict(a=a, b=b, n=len(shared), median=float(np.median(d)) if d else float("nan"),
                             mean_a=float(np.mean([pa[n] for n in shared])) if shared else float("nan"),
                             mean_b=float(np.mean([pb[n] for n in shared])) if shared else float("nan"),
                             higher=w, lower=l, p=read_mech.sign_p(max(w, l), w + l), ci=(lo, hi)))
        pool = None
        if len(rows) > 1:
            w, l = sum(1 for x in pooled if x > 0), sum(1 for x in pooled if x < 0)
            lo, hi = read_mech.cp_ci(w, len(pooled))
            pool = dict(n=len(pooled), median=float(np.median(pooled)), higher=w, lower=l,
                        p=read_mech.sign_p(max(w, l), w + l), ci=(lo, hi))
        return rows, pool

    def cluster(self, pairs, kind, k=40):
        """m4_paired.py --cluster-notes over the pairs (the note as the unit; W0.2); None if a cell is missing."""
        pts = [(self.per_note(a, kind, k), self.per_note(b, kind, k)) for a, b in pairs]
        if not pts or any(x is None or y is None for x, y in pts):
            return None
        return PR.cluster(pts, read_mech.sign_p)

    def m2_cluster(self, pairs, kind="P2C"):
        pts = []
        for a, b in pairs:
            x = dig(self.rs(a), kind, "groups", f"top_{kind}", "per_note_lift")
            y = dig(self.rs(b), kind, "groups", f"top_{kind}", "per_note_lift")
            if not x or not y or len(x) != len(y):
                return None
            pts.append(({f"#{i:03d}": float(v) for i, v in enumerate(x)}, {f"#{i:03d}": float(v) for i, v in enumerate(y)}))
        return PR.cluster(pts, read_mech.sign_p)

    def m2_pool(self, pairs, kind="P2C"):
        """Seed-matched M2 comparison from read_side's per-note lifts (readside.json per_note_lift, same note order),
        with read_mech's sign test: the pooled line read_mech.py --paired does not print (walkthrough §5.5's +0.113)."""
        pooled = []
        for a, b in pairs:
            x = dig(self.rs(a), kind, "groups", f"top_{kind}", "per_note_lift")
            y = dig(self.rs(b), kind, "groups", f"top_{kind}", "per_note_lift")
            if not x or not y or len(x) != len(y):
                return None
            pooled += [u - v for u, v in zip(x, y)]
        w, l = sum(1 for t in pooled if t > 0), sum(1 for t in pooled if t < 0)
        return dict(n=len(pooled), median=float(np.median(pooled)), upper_median=sorted(pooled)[len(pooled) // 2],
                    higher=w, lower=l, p=read_mech.sign_p(max(w, l), w + l), pairs=len(pairs))

    def selfcheck(self, a, b, kind="P2C"):
        """The mirror above against the m4_paired.py CLI on one pair; raises if they disagree."""
        got = self.pair([(a, b)], kind)
        if not got:
            return False
        r = got[0][0]
        txt = run_cmd([sys.executable, SCRIPTS / "m4_paired.py", "--artifacts", self.A, "--kind", kind, "--pairs", f"{a}:{b}"],
                      "m4_paired_selfcheck.log", self.out)
        # m4_paired.py (e40bcf4, 2026-10-16) prints "mean Δ x [lo, hi]" between the median and the counts; the mirror checks the median and the counts
        m = re.search(r"median Δ ([+-][\d.]+)\s+(?:mean Δ [+-][\d.]+ \[[^\]]*\]\s+)?higher (\d+) lower (\d+)", txt)
        if not m or f"{r['median']:+.3f}" != m.group(1) or r["higher"] != int(m.group(2)) or r["lower"] != int(m.group(3)):
            raise RuntimeError(f"paired-M4 mirror disagrees with m4_paired.py on {a}:{b}: {r} vs {txt.strip()}")
        LOG(f"self-check: paired-M4 mirror == m4_paired.py on {a} - {b} ({kind}: {m.group(1)}, {m.group(2)}/{m.group(3)})")
        return True


def cellname(S, arm, seed):
    return f"{S}__base" if arm == "base" else f"{S}__{arm}__s{seed}"


def own_tokens(S, arm, seed):
    return ("Own", STOK[S], ARM_TOK[arm]) + (("S" + words(seed),) if seed is not None else ())


def with_rand(v, r):
    return v if v in (PEND, NA) else r"%s\,{\scriptsize(%s)}" % (v, r)


def register_own(own: Own, S, arm, seed, sec):
    """Every own-heads number of one cell (once per cell); returns its table cells."""
    cell = cellname(S, arm, seed)
    if cell in own.__dict__.setdefault("_registered", {}):
        return own._registered[cell]
    toks = own_tokens(S, arm, seed)
    lab = human(S, arm, seed)
    m = own.m4(cell)
    j, n = (m if m else (None, None))
    srcm = f"read_m4.py (M6-{cell}/faithfulness2.json)"
    out = {}
    R.add(toks + ("Notes",), n, fint(n), stat="notes in the M4 readout", src=srcm, desc=lab + " M4 notes", section=sec)
    if n is not None and n != N_TEST:
        LOG.warn(f"M6-{cell} read on {n} notes, not {N_TEST}: not comparable with the other rows")
    for ph in ("P1", "P2", "P2C"):
        for k in (8, 40):
            v = read_m4.cell(j, ph, "knockin", k, "global") if j else None
            vr = read_m4.cell(j, ph, "knockin", k, "random") if j else None
            out[(ph, k)] = R.cell(toks + (PH_TOK[ph], "Ki" + words(k)), v, fnum(v), stat="M4 knock-in recovery, median over notes",
                                  src=srcm, desc=f"{lab} {ph} ki@{k}", section=sec)
            out[(ph, k, "rand")] = R.cell(toks + (PH_TOK[ph], "Ki" + words(k), "Rand"), vr, fnum(vr),
                                          stat="random-set floor, median over notes", src=srcm, desc=f"{lab} {ph} ki@{k} random", section=sec)
        v = read_m4.cell(j, ph, "necessity", 40, "global") if j else None
        R.add(toks + (PH_TOK[ph], "NecForty"), v, fnum(v), stat="necessity (margin drop, nats), median over notes", src=srcm,
              desc=f"{lab} {ph} nec@40", section=sec)
    rs = own.rs(cell)
    NAR = dict(na=True) if (rs is None and cell in NO_READSIDE) else {}   # no read-side pass for this cell: "---", not pending
    srcr = f"read_mech.py (M6-{cell}/readside.json)"
    for ph in ("P1", "P2C"):
        m2 = read_mech.m2(rs, ph) if rs else None
        out[("M2", ph)] = R.cell(toks + ("MTwo", PH_TOK[ph], "Lift"), m2 and m2[0], m2 and fnum(m2[0], 2),
                                 stat="M2 region lift of the own top heads, median over notes", src=srcr, desc=f"{lab} M2 {ph} lift", section=sec, **NAR)
        out[("M2", ph, "rand")] = R.cell(toks + ("MTwo", PH_TOK[ph], "LiftRand"), m2 and m2[1], m2 and fnum(m2[1], 2),
                                         stat="random-head lift", src=srcr, desc=f"{lab} M2 {ph} random lift", section=sec, **NAR)
        R.add(toks + ("MTwo", PH_TOK[ph], "Wins"), m2 and m2[2], m2 and fint(m2[2]), stat="notes where top > random",
              src=srcr, desc=f"{lab} M2 {ph} wins", section=sec, **NAR)
    m3 = read_mech.m3(rs) if rs else None
    R.add(toks + ("MThree", "NearMiss"), m3 and m3[0], m3 and fnum(m3[0]), stat="M3: top P2C heads' share on the near-miss's earlier mentions",
          src=srcr, desc=f"{lab} M3 near-miss", section=sec, **NAR)
    R.add(toks + ("MThree", "Own"), m3 and m3[1], m3 and fnum(m3[1]), stat="M3: share on the code's own earlier mentions",
          src=srcr, desc=f"{lab} M3 own", section=sec, **NAR)
    lc = read_mech.load_locus(own.dir(cell))
    m5 = read_mech.m5(lc) if lc else None
    if m5:
        R.add(toks + ("MFive", "Locus"), m5[0], fint(m5[0]), stat="M5: median locus distance (tokens)",
              src=f"read_mech.py (M6-{cell}/locus.json)", section=sec)
    pre = own.prefix.get(cell)
    out["prefix"] = R.cell(toks + ("Prefix",), pre and pre[0], pre and fnum(pre[0]),
                           stat="share of the own top P2C heads' attention on the code prefix in the trace",
                           src=f"read_shares.py (M6-{cell})", desc=f"{lab} prefix share", section=sec, **NAR)
    out["p2c"] = with_rand(out[("P2C", 40)], out[("P2C", 40, "rand")])
    out["m2c"] = with_rand(out[("M2", "P2C")], out[("M2", "P2C", "rand")])
    own._registered[cell] = out
    return out


def m4_pair_register(toks, r, lab, sec, src="m4_paired (per-note means, paired median)"):
    """Register one paired M4 row (or pending) under toks, once; returns the dict or None."""
    if ".".join(toks + ("Delta",)) in R.items:
        return r
    if r is None:
        for x in ("Delta", "Higher", "Lower", "P"):
            R.add(toks + (x,), None, desc=f"{lab} {x.lower()}", section=sec)
        return None
    R.add(toks + ("Delta",), r["median"], fsgn(r["median"]), stat="median of per-note differences (A - B)", src=src, section=sec)
    R.add(toks + ("Higher",), r["higher"], str(r["higher"]), stat="notes (or note-pairs) where A > B", src=src, section=sec)
    R.add(toks + ("Lower",), r["lower"], str(r["lower"]), stat="where A < B", src=src, section=sec)
    R.add(toks + ("P",), r["p"], fp(r["p"]), stat="two-sided sign test", src=src, section=sec)
    R.add(toks + ("N",), r["n"], str(r["n"]), stat="note-pairs", src=src, section=sec)
    if "mean_a" in r:
        R.add(toks + ("MeanA",), r["mean_a"], fnum(r["mean_a"]), stat="MEAN over notes of A's per-note recovery (not the table's median)",
              src=src, section=sec)
        R.add(toks + ("MeanB",), r["mean_b"], fnum(r["mean_b"]), stat="MEAN over notes of B's per-note recovery", src=src, section=sec)
    return r


def cluster_register(toks, r, sec, src, desc=""):
    """Register one note-clustered comparison (median / mean of the per-note mean differences, bootstrap CI of the mean,
    notes higher / lower, sign and Wilcoxon p) under toks, once; returns r (or None when pending)."""
    if ".".join(toks + ("Delta",)) in R.items:
        return r
    if r is None:
        for x in ("Delta", "Mean", "Lo", "Hi", "Higher", "Lower", "N", "P", "WilcoxonP"):
            R.add(toks + (x,), None, desc=f"{desc} {x}", section=sec)
        return None
    R.add(toks + ("Delta",), r["median"], fsgn(r["median"]), stat="median over notes of the per-note mean difference (note-clustered)", src=src, section=sec)
    R.add(toks + ("Mean",), r["mean"], fsgn(r["mean"]), stat="mean over notes of the per-note mean difference", src=src, section=sec)
    R.add(toks + ("Lo",), r["lo"], fsgn(r["lo"]), stat="bootstrap-over-notes 95% CI of the mean, low (10,000 resamples, seed 0)", src=src, section=sec)
    R.add(toks + ("Hi",), r["hi"], fsgn(r["hi"]), stat="the same, high", src=src, section=sec)
    R.add(toks + ("Higher",), r["higher"], str(r["higher"]), stat="notes with a positive per-note mean difference", src=src, section=sec)
    R.add(toks + ("Lower",), r["lower"], str(r["lower"]), stat="notes with a negative one", src=src, section=sec)
    R.add(toks + ("N",), r["n"], str(r["n"]), stat="notes (the unit)", src=src, section=sec)
    R.add(toks + ("P",), r["p"], fp(r["p"]), stat="two-sided sign test over notes", src=src, section=sec)
    R.add(toks + ("WilcoxonP",), r["wp"], fp(r["wp"]), stat="two-sided Wilcoxon signed-rank test over notes", src=src, section=sec)
    return r


def cluster_cell(r):
    return PEND if r is None else r"\genstackiii{%s}{%d/%d}{$p$ %s}" % (fsgn(r["median"]), r["higher"], r["lower"], fp(r["p"]))


def split_cell(spec):
    """'mech__s1' -> ('mech', 1); 'base' -> ('base', None)."""
    if spec == "base":
        return "base", None
    arm, s = spec.rsplit("__s", 1)
    return arm, int(s)


def pair_tokens(S, a, b, kind, k=40):
    """a / b are cell specs without the student prefix ('mech__s0', 'base')."""
    (aa, sa), (bb, sb) = split_cell(a), split_cell(b)
    t = ("Pair", STOK[S], ARM_TOK[aa]) + (("S" + words(sa),) if sa is not None else ()) + ("Vs", ARM_TOK[bb]) \
        + (("S" + words(sb),) if sb is not None else ()) + (PH_TOK[kind],)
    return t + (("KiEight",) if k == 8 else ())


def unprefix(S, cell):
    return cell.split("__", 1)[1] if cell != f"{S}__base" else "base"


def mech_table(own: Own, evals: Evals, dt: dict, T: dict, F: dict):
    sec = "Table 45 (tab:app-mech-seeds, App. L) -- mechanism on each arm's own heads (M6-*; M4 medians over notes, M2, prefix share, task)"
    cells = ["teacher"] + [cellname(S, arm, s) for S in STUDENTS for arm, seeds in OWN_ROWS[S] for s in seeds] \
        + [cellname(S, arm, s) for S in STUDENTS for arm, s, _ in ABL_ROWS[S]] + EXTRA_OWN_CELLS
    own.load_prefix(list(dict.fromkeys(cells)))
    body = []
    # teacher reference (HD-002, 100 val notes)
    tj = own.m4("teacher")
    j = tj[0] if tj else None
    tm2 = read_mech.m2(own.rs("teacher"), "P2C") if own.rs("teacher") else None
    tpre = own.prefix.get("teacher")
    tv = {}
    for ph in ("P2C", "P2", "P1"):
        v = read_m4.cell(j, ph, "knockin", 40, "global") if j else None
        tv[ph] = R.cell(("Own", "Teacher", PH_TOK[ph], "KiForty"), v, fnum(v), stat="HD-002 knock-in at k = 40, median over its 100 val notes",
                        src="read_m4.py (HD-002/faithfulness2.json)", desc=f"teacher {ph} ki@40", section=sec)
    vr = read_m4.cell(j, "P2C", "knockin", 40, "random") if j else None
    tvr = R.cell(("Own", "Teacher", "PTwoC", "KiForty", "Rand"), vr, fnum(vr), stat="random floor", src="read_m4.py (HD-002)",
                 desc="teacher P2C floor", section=sec)
    tl = R.cell(("Own", "Teacher", "MTwo", "PTwoC", "Lift"), tm2 and tm2[0], tm2 and fnum(tm2[0], 2), stat="M2 P2C lift",
                src="read_mech.py (HD-002/readside.json)", desc="teacher M2", section=sec)
    tlr = R.cell(("Own", "Teacher", "MTwo", "PTwoC", "LiftRand"), tm2 and tm2[1], tm2 and fnum(tm2[1], 2), stat="random lift",
                 src="read_mech.py (HD-002)", desc="teacher M2 random", section=sec)
    tp = R.cell(("Own", "Teacher", "Prefix"), tpre and tpre[0], tpre and fnum(tpre[0]), stat="prefix share",
                src="read_shares.py (HD-002)", desc="teacher prefix share", section=sec)
    body.append([r"\genstackl{Teacher (\teacher)}{HD-002, 100 val.\ notes}", with_rand(tv["P2C"], tvr), tv["P2"], tv["P1"], with_rand(tl, tlr), tp, NA])
    body.append("mid")
    F["ablation"] = {"teacher": {"p2c": read_m4.cell(j, "P2C", "knockin", 40, "global") if j else None,
                                 "rand": read_m4.cell(j, "P2C", "knockin", 40, "random") if j else None}}
    for S in STUDENTS:
        body.append(student_panel(S, 7))
        for arm, seeds in OWN_ROWS[S]:
            for i, s in enumerate(seeds):
                c = register_own(own, S, arm, s, sec)
                ev = f"{S}__{arm}__s{0 if s is None else s}"
                row = evals.row(ev)
                f1 = row.get("micro_f1") if row else None
                f1t = R.cell(own_tokens(S, arm, s) + ("MicroF",), f1, fnum(f1), stat="task micro-F1 of this seed",
                             src=f"eval dir {ev}", desc=f"{human(S, arm, s)} micro-F1", section=sec)
                if i == 0:
                    label = ARM_TEX[arm_key(S, arm)] + (f" s{s}" if (s is not None and len(seeds) > 1) else "")
                else:
                    label = rf"\quad s{s}"
                body.append([label, c["p2c"], c[("P2", 40)], c[("P1", 40)], c["m2c"], c["prefix"], f1t])
        # seed spread of every multi-seed arm: max - min over its seeds of the P2C ki@40 medians
        for arm, seeds in OWN_ROWS[S]:
            if len([s for s in seeds if s is not None]) < 2:
                continue
            vals = []
            for s in seeds:
                m = own.m4(cellname(S, arm, s))
                vals.append(read_m4.cell(m[0], "P2C", "knockin", 40, "global") if m else None)
            sp = (max(vals) - min(vals)) if all(v is not None for v in vals) else None
            R.add(("Own", STOK[S], ARM_TOK[arm], "SeedSpread", "PTwoC"), sp, fnum(sp) if sp is not None else None,
                  stat="max - min over the seeds of the P2C ki@40 medians", src=f"read_m4.py (M6-{S}__{arm}__s*/faithfulness2.json)",
                  desc=f"{S} {ARM_HUMAN.get(arm, arm)} P2C seed spread", section=sec)
        # seed-matched comparisons: seed i against seed i (a one-seed reference pairs with every seed, W2.4), pooled over the
        # note-pairs and, as the table prints since the revision (W0.2), note-clustered (per-note mean of the pairs' differences)
        for arm, atok_, atex in (("mech", "Mistill", r"\mistill"), ("mech_fp32", "MistillFp", r"\mistill{} (fp32, $\lambda$ 0.1)"),
                                 ("mech_fp32_l0.01", "MistillFpSel", r"\mistill{} (fp32, $\lambda$ 0.01)"),
                                 ("mech_fp32_l0.001", "MistillFpLPointZeroZeroOne", r"\mistill{} (fp32, $\lambda$ 0.001)")):
            arm_seeds = [s for a, ss in OWN_ROWS[S] if a == arm for s in ss]
            if not arm_seeds:
                continue
            for ref, rtok, rtex in (("vanilla", "Vanilla", r"\vanillakd"), ("vanilla_bf16", "VanillaBf", r"\vanillakd{} (bf16)"), ("mech", "Mistill", r"\mistill{} (bf16)")):
                if ref == arm or (arm in ("mech_fp32_l0.01", "mech_fp32_l0.001") and ref != "vanilla"):   # the lambda 0.01 arm: only its pre-registered fp32 reference (A3)
                    continue
                ref_seeds = [s for a, ss in OWN_ROWS[S] if a == ref for s in ss]
                pairs = [(cellname(S, arm, s), cellname(S, ref, s if s in ref_seeds else ref_seeds[0])) for s in arm_seeds] if ref_seeds else []
                toks = ("Pool", STOK[S], atok_ + "Vs" + rtok)
                R.add(toks + ("Pairs",), len(pairs), str(len(pairs)), stat="seed-matched pairs (seed i vs seed i; a one-seed reference pairs with every seed)", section=sec)
                cells_ = []
                for ph in ("P2C", "P2", "P1"):
                    got = own.pair(pairs, ph) if pairs else None
                    if got:
                        r = got[1] if len(pairs) > 1 else got[0][0]
                        m4_pair_register(toks + (PH_TOK[ph],), r, "", sec, src=f"m4_paired mirror (seed-matched, {len(pairs)} pairs, note-pairs pooled)")
                        for rr in got[0]:
                            m4_pair_register(pair_tokens(S, unprefix(S, rr["a"]), unprefix(S, rr["b"]), ph), rr, "", sec)
                    else:
                        m4_pair_register(toks + (PH_TOK[ph],), None, f"{S} {ARM_HUMAN[arm]} - {ARM_HUMAN[ref]} {ph}", sec)
                    rc = own.cluster(pairs, ph) if pairs else None
                    cluster_register(toks + (PH_TOK[ph], "Cluster"), rc, sec, f"m4_paired --cluster-notes mirror (M6-{S}__{arm}__s* vs M6-{S}__{ref}__s*)", f"{S} {arm} - {ref} {ph}")
                    cells_.append(cluster_cell(rc))
                # seed manifest: the read side (M2) exists only for the seed pairs whose two cells had a read-side pass
                rpairs = [pp for pp in pairs if own.m2_cluster([pp], "P2C") is not None] if pairs else []
                m2_na = bool(pairs) and not rpairs
                m2p = own.m2_pool(rpairs, "P2C") if rpairs else None
                mt = toks + ("MTwo", "PTwoC")
                if m2p:
                    R.add(mt + ("Delta",), m2p["median"], fsgn(m2p["median"]), stat="median of pooled per-note lift differences (np.median)",
                          src="readside.json per_note_lift + read_mech.sign_p", section=sec)
                    R.add(mt + ("Higher",), m2p["higher"], str(m2p["higher"]), stat="note-pairs higher", section=sec)
                    R.add(mt + ("Lower",), m2p["lower"], str(m2p["lower"]), stat="note-pairs lower", section=sec)
                    R.add(mt + ("P",), m2p["p"], fp(m2p["p"]), stat="two-sided sign test", section=sec)
                else:
                    for x in ("Delta", "Higher", "Lower", "P"):
                        R.add(mt + (x,), None, desc=f"{S} {ARM_HUMAN[arm]} - {ARM_HUMAN[ref]} M2 P2C {x.lower()}", na=m2_na, section=sec)
                m2c_r = own.m2_cluster(rpairs, "P2C") if rpairs else None
                src_m2 = f"readside.json per_note_lift (M6-{S}__{arm}__s* vs M6-{S}__{ref}__s*; {len(rpairs)} of {len(pairs)} seed pairs have a read side)"
                if m2_na:
                    for sub in (("PTwoC", "Cluster"), ("POne", "Cluster")):
                        for x in ("Delta", "Mean", "Lo", "Hi", "Higher", "Lower", "N", "P", "WilcoxonP"):
                            R.add(toks + ("MTwo",) + sub + (x,), None, na=True, desc=f"{S} {arm} - {ref} M2 {sub[0]} {x} (no read side)", section=sec)
                    m2c = NA
                else:
                    cluster_register(mt + ("Cluster",), m2c_r, sec, src_m2, f"{S} {arm} - {ref} M2 P2C")
                    cluster_register(toks + ("MTwo", "POne", "Cluster"), own.m2_cluster(rpairs, "P1") if rpairs else None, sec, src_m2, f"{S} {arm} - {ref} M2 P1")
                    m2c = cluster_cell(m2c_r)
                    if m2c_r is not None and len(rpairs) < len(pairs):
                        m2c += r"\textsuperscript{\tiny(%d\,pair%s)}" % (len(rpairs), "s" if len(rpairs) != 1 else "")
                t = dig(dt, ref, f"{S}__{arm}", f"micro_f1_vs_{ref}")
                task = (r"\genstack{%s}{[%s, %s]}" % (fsgn(t["delta"]), fsgn(t["ci_lo"]), fsgn(t["ci_hi"]))) if t else PEND
                n_ = f"{len(pairs)} pair" + ("s" if len(pairs) != 1 else "")
                body.append([r"\genstackl{%s $-$ %s}{seed-matched, %s; note-clustered}" % (atex, rtex, n_)] + cells_ + [m2c, NA, task])
        fs = F["ablation"][S] = {"arms": {}}
        base = own.m4(f"{S}__base")
        fs["base"] = dict(p2c=read_m4.cell(base[0], "P2C", "knockin", 40, "global"),
                          rand=read_m4.cell(base[0], "P2C", "knockin", 40, "random")) if base else None
        body.append("mid")
    strip_trailing_mid(body)
    T["tab_mech.tex"] = tabular(
        "@{}l cccccc@{}",
        [r" & \multicolumn{3}{c}{M4 knock-in, own top-40} & \multicolumn{2}{c}{read side (\Ptwoc)} & task \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
         r"Arm & \genhead{\Ptwoc}{(random)} & \Ptwo & \Pone & \genhead{M2 lift}{(random)} & \genhead{prefix}{share} & \microf \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="Table 45 (tab:app-mech-seeds). Each arm's OWN heads (HD-S-<arm>, 100 val traces), read on all 150 test notes (M6-<arm>/).\n"
             "M4: read_m4.py, MEDIAN over notes of the per-note mean recovery at k = 40, random-40 floor in parentheses.\n"
             "M2: read_mech.py lift of the own top-16 P2C heads (random-16). Prefix share: read_shares.py. Task: that seed's micro-F1.\n"
             "Seed-matched lines (seed i vs seed i; a one-seed reference pairs with every seed): M4 = m4_paired per-note differences,\n"
             "NOTE-CLUSTERED (per-note mean over the pairs; median; notes higher/lower; sign test over notes; W0.2) -- the pooled\n"
             "note-pair statistics stay in numbers.json; M2 = the same over readside.json per-note lifts; task = read_dt.py paired\n"
             "mean difference [95% CI]. Floors differ by student, so absolute values are not comparable across students.\n"
             "DistiLLM-2, OPD and GOLD have no own-heads reads.")


KS_APPENDIX_ONLY = {"3", "16", "100"}         # faithfulness rows the main-text table leaves to the appendix copy (ICML R2: the main text keeps k = 8 and 40)
MECH_MAIN_SKIP = {"mech_randheads_t1", "mech_randpos_t1", "feature_kd"}   # own-heads rows the main-text Table 3 leaves to the appendix (Fig. 2 / Table 51)


READSIDE_KEYS = ("m2", "m2_rand", "prefix")
MAIN_CELLS, MECH_CELLS = {}, {}   # (student, arm) -> the row of Table 2 / Table 3, for the merged main-text table


def main_table_icml(T: dict, teacher_row):
    """The ICML main-text table (tab_main_icml.tex, labels tab:main and tab:mech): Tables 2 and 3 merged into one row per
    arm, same cells (no new number): task micro-F1, valid-answer rate and M1 at P2C from Table 2; own-heads M4 and the
    read side from Table 3. Every other Table 2 column stays in tab_main.tex (appendix)."""
    body = [[teacher_row[0], "", NA, NA, NA] + teacher_row[2:]]
    body.append("mid")
    for S in STUDENTS:
        body.append(student_panel(S, 10))
        arms = [a for a, _ in MAIN_ROWS[S]]
        for arm in display_order(S, arms):
            t = MAIN_CELLS[(S, arm)]
            m = MECH_CELLS.get((S, arm))
            mech = m[2:] if m else [NA] * 5
            if m and m[1] != t[1]:
                raise RuntimeError(f"seed manifest: {S} {arm} has {t[1]} task seeds and {m[1]} own-heads seeds")
            body.append([t[0], t[1], t[2], t[6], t[9]] + mech)
        body.append("mid")
    strip_trailing_mid(body)
    hdr = [r" & & \multicolumn{3}{c}{task and agreement} & \multicolumn{3}{c}{own-heads recovery (M4), top-40} & \multicolumn{2}{c}{read side (\Ptwoc)} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
           r"Arm & Seeds & \microf & valid & \genhead{M1}{\Ptwoc} & \genhead{\textbf{\Ptwoc}}{(floor)} & \Ptwo & \Pone & \genhead{M2 lift}{(floor)} & \genhead{prefix}{share} \\"]
    T["tab_main_icml.tex"] = tabular(
        "@{}l c ccc ccc cc@{}", hdr, body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="ICML main-text table (tab:main = tab:mech): Table 2's micro-F1, valid and M1 P2C cells (read_dt.py; mean and sd over\n"
             "seeds) beside Table 3's own-heads cells (mean over seeds of per-seed medians over notes; random-40 floor). One seed set\n"
             "per arm (MAIN_ROWS = OWN_ROWS; checked). --- = not measured for this arm (no own-heads read; or the teacher).")


def mech_table_main(own: Own, T: dict):
    """Table 3 as the main text prints it (tab_mech_main.tex): one row per arm, the mean over its seeds of the per-seed
    medians over notes with the between-seed sd inline (sd with ddof 1, as Table 2). The per-seed rows and the
    seed-matched comparisons stay in tab_mech.tex (the appendix); the text cites the comparisons. Run after mech_table,
    which registers every per-seed cell and loads the prefix shares."""
    sec = "Table 3 (tab:mech, main text) -- own-heads readouts per arm: mean (sd) over seeds of the per-seed medians"

    def seed_vals(S, arm, seeds):
        """per seed: P2C ki@40, its random floor, P2 ki@40, P1 ki@40, M2 P2C lift, its random lift, prefix share"""
        out = []
        for s in seeds:
            c = cellname(S, arm, s)
            m = own.m4(c)
            j = m[0] if m else None
            rs = own.rs(c)
            m2 = read_mech.m2(rs, "P2C") if rs else None
            pre = own.prefix.get(c)
            out.append(dict(
                p2c=read_m4.cell(j, "P2C", "knockin", 40, "global") if j else None,
                p2c_rand=read_m4.cell(j, "P2C", "knockin", 40, "random") if j else None,
                p2=read_m4.cell(j, "P2", "knockin", 40, "global") if j else None,
                p1=read_m4.cell(j, "P1", "knockin", 40, "global") if j else None,
                m2=m2[0] if m2 else None, m2_rand=m2[1] if m2 else None, prefix=pre[0] if pre else None))
        return out

    def mean_sd(S, arm, vals, key, tok, what, d=3, sd=True):
        """register the seed mean (and sd) of one readout; return the cell text (PEND if any seed is missing)"""
        v = [x[key] for x in vals]
        ok = all(isnum(x) for x in v)
        mark = ""
        if not ok and key in READSIDE_KEYS and any(isnum(x) for x in v):
            # seed manifest (ICML R2): a read-side column of an arm whose later seeds have no read-side pass is the mean
            # over the seeds that have one, marked with their number; the M4 columns always cover every seed
            v = [x for x in v if isnum(x)]
            ok = True
            mark = r"\seedmark{1}" if len(v) == 1 else r"\textsuperscript{\tiny(%d\,seeds)}" % len(v)
        # seed manifest: an arm none of whose seeds had a read-side pass shows "---" in a read-side column, not pending
        nar = (not ok and key in READSIDE_KEYS and not any(isnum(x) for x in v)
               and all(f"{S}__{arm}__s{i}" in NO_READSIDE for i in range(len(v))))
        mu = float(np.mean(v)) if ok else None
        base = ("Own", STOK[S], ARM_TOK[arm], "SeedMean") + tok
        if nar:
            t = R.cell(base, None, None, na=True, desc=f"{human(S, arm)} {what} seed mean (no read-side pass)", section=sec)
            if sd and len(v) >= 2:
                R.add(("Own", STOK[S], ARM_TOK[arm], "SeedSd") + tok, None, na=True, desc=f"{human(S, arm)} {what} seed sd", section=sec)
            return t
        lab = f"{human(S, arm)} {what}"
        src = f"read_m4.py / read_mech.py / read_shares.py (M6-{S}__{arm}__s*), mean over {len(v)} seeds"
        t = R.cell(base, mu, fnum(mu, d) if ok else None, stat=f"mean over {len(v)} seeds of the per-seed medians over notes",
                   src=src, desc=lab + " seed mean", section=sec)
        if not sd or len(v) < 2:
            return t if t in (PEND, NA) else t + mark
        sdv = float(np.std(v, ddof=1)) if ok else None
        R.add(("Own", STOK[S], ARM_TOK[arm], "SeedSd") + tok, sdv, fsd(sdv, d) if ok else None,
              stat=f"between-seed sd (ddof 1) over {len(v)} seeds", src=src, desc=lab + " seed sd", section=sec)
        return t if t in (PEND, NA) else r"%s{\scriptsize$\pm$%s}%s" % (t, fsd(sdv, d), mark)

    body = []
    body.append([r"Teacher (\teacher; shortlist run HD-002)" if TABLES_BY_PRECISION else r"Teacher (\teacher; HD-002)", "",
                 R.items["Own.Teacher.PTwoC.KiForty"]["text"] + r"\,{\scriptsize(%s)}"
                 % R.items["Own.Teacher.PTwoC.KiForty.Rand"]["text"], R.items["Own.Teacher.PTwo.KiForty"]["text"],
                 R.items["Own.Teacher.POne.KiForty"]["text"], R.items["Own.Teacher.MTwo.PTwoC.Lift"]["text"]
                 + r"\,{\scriptsize(%s)}" % R.items["Own.Teacher.MTwo.PTwoC.LiftRand"]["text"],
                 R.items["Own.Teacher.Prefix"]["text"]])
    body.append("mid")
    for S in STUDENTS:
        body.append(student_panel(S, 7))
        rows = {}
        for arm, seeds in OWN_ROWS[S]:
            if arm in MECH_MAIN_SKIP:
                continue
            label = main_label(S, arm)
            real = [s for s in seeds if s is not None]
            if len(real) < 2:                      # one cell: the per-seed texts mech_table registered
                c = own._registered[cellname(S, arm, seeds[0])]
                rows[arm] = [label + r"\seedmark{1}", "1", c["p2c"], c[("P2", 40)], c[("P1", 40)], c["m2c"], c["prefix"]]
                continue
            vals = seed_vals(S, arm, seeds)
            p2c = mean_sd(S, arm, vals, "p2c", ("PTwoC", "KiForty"), "P2C ki@40")
            fl = mean_sd(S, arm, vals, "p2c_rand", ("PTwoC", "KiForty", "Rand"), "P2C ki@40 random floor", sd=False)
            p2 = mean_sd(S, arm, vals, "p2", ("PTwo", "KiForty"), "P2 ki@40")
            p1 = mean_sd(S, arm, vals, "p1", ("POne", "KiForty"), "P1 ki@40")
            m2 = mean_sd(S, arm, vals, "m2", ("MTwo", "PTwoC", "Lift"), "M2 P2C lift", d=2)
            m2r = mean_sd(S, arm, vals, "m2_rand", ("MTwo", "PTwoC", "LiftRand"), "M2 P2C random lift", d=2, sd=False)
            pre = mean_sd(S, arm, vals, "prefix", ("Prefix",), "prefix share")
            rows[arm] = [label, str(len(real)), with_rand(p2c, fl), p2, p1, with_rand(m2, m2r), pre]
        for arm, r in rows.items():
            MECH_CELLS[(S, arm)] = r
        for arm in display_order(S, list(rows)):
            body.append(rows[arm])
        body.append("mid")
    strip_trailing_mid(body)
    if TABLES_BY_PRECISION:   # "(random)" under P2C read as a random condition: it is the floor from 40 random heads
        hdr = [r" & & \multicolumn{3}{c}{own-heads recovery (M4), top-40} & \multicolumn{2}{c}{read side (\Ptwoc)} \\",
               r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
               r"Arm & Seeds & \genhead{\textbf{\Ptwoc}}{(floor)} & \Ptwo & \Pone & \genhead{M2 lift}{(floor)} & \genhead{prefix}{share} \\"]
    else:
        hdr = [r" & & \multicolumn{3}{c}{M4 knock-in, own top-40} & \multicolumn{2}{c}{read side (\Ptwoc)} \\",
               r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
               r"Arm & Seeds & \genhead{\Ptwoc}{(random)} & \Ptwo & \Pone & \genhead{M2 lift}{(random)} & \genhead{prefix}{share} \\"]
    main_table_icml(T, body[0])
    T["tab_mech_main.tex"] = tabular(
        "@{}l c ccc cc@{}",
        hdr,
        body, pre=r"\footnotesize\setlength{\tabcolsep}{4pt}", wrap=True,
        note="Table 3 as printed in the main text (tab:mech). One row per arm: the MEAN over its seeds of the per-seed MEDIANS\n"
             "over notes (read_m4.py k = 40 knock-in; read_mech.py M2 lift of the own top-16 P2C heads; read_shares.py prefix\n"
             "share), with the between-seed sd (ddof 1) inline; random floors in parentheses are seed means. Single-seed rows\n"
             "carry \\seedmark{1}. The per-seed rows and the seed-matched comparisons are tab_mech.tex (appendix); arms in\n"
             "MECH_MAIN_SKIP (RandHeads: the ablation figure shows it) are appendix-only.")


def ablation_table(own: Own, dt: dict, T: dict, F: dict):
    sec = "Ablations (DT-001 §7; walkthrough §5.8) -- own-heads M4, paired against each MISTILL seed and the base"
    body = []
    for S in STUDENTS:
        mech_specs = [f"mech__s{s}" for s in MECH_SEEDS[S]]
        body.append(student_panel(S, 8))
        for arm, s, tier in ABL_ROWS[S]:
            spec = f"{arm}__s{s}"
            cell = cellname(S, arm, s)
            c = register_own(own, S, arm, s, sec)
            vs, ps = [], []
            for ms in mech_specs:
                got = own.pair([(cell, f"{S}__{ms}")], "P2C")
                r = m4_pair_register(pair_tokens(S, spec, ms, "P2C"), got[0][0] if got else None, f"{S} {spec} - {ms} P2C", sec)
                vs.append(fsgn(r["median"]) if r else PEND)
                ps.append(fp(r["p"]) if r else PEND)
            got = own.pair([(cell, f"{S}__base")], "P2C")
            rb = m4_pair_register(pair_tokens(S, spec, "base", "P2C"), got[0][0] if got else None, f"{S} {spec} - base P2C", sec)
            vb = r"\genstack{%s}{%d/%d}" % (fsgn(rb["median"]), rb["higher"], rb["lower"]) if rb else PEND
            for ms in mech_specs[:2]:                                  # own top-8 against MISTILL s0 / s1
                got = own.pair([(cell, f"{S}__{ms}")], "P2C", 8)
                m4_pair_register(pair_tokens(S, spec, ms, "P2C", 8), got[0][0] if got else None, f"{S} {spec} - {ms} P2C ki@8", sec)
            for kind, refs in (("P2C", ABL_VS[S]), ("P2", ABL_VS2[S] + mech_specs)):   # read_ablations.sh's VS / VS2
                for ref in dict.fromkeys(refs):
                    rc = f"{S}__base" if ref == "base" else f"{S}__{ref}"
                    got = own.pair([(cell, rc)], kind)
                    m4_pair_register(pair_tokens(S, spec, ref, kind), got[0][0] if got else None, f"{S} {spec} - {ref} {kind}", sec)
            agg = dig(dt, "mech", f"{S}__{arm}") or {}
            a = agg.get("micro_f1")
            t = agg.get("micro_f1_vs_mech")
            if a:
                f1 = fnum(a["mean"]) + (r"\seedmark{%d}" % a["n_seeds"] if a["n_seeds"] > 1 else "")
                ci = (r"\pci{%s}{%s}{%s}" % (fsgn(t["delta"]), fsgn(t["ci_lo"]), fsgn(t["ci_hi"]))) if t else PEND
                f1 = r"\genstack{%s}{%s}" % (f1, ci)
            else:
                f1 = PEND
            label = ARM_TEX[arm] + (f" s{s}" if s else "") + f" ({tier})"
            dv = PEND if PEND in vs else r"\genstack{%s}{$p$ %s}" % (" / ".join(vs), " / ".join(ps))
            body.append([label, c["p2c"], dv, vb, c[("P2", 40)], c["m2c"], c["prefix"], f1])
        for kind, a, b in SECONDARY[S]:                               # read_ablations.sh's secondary pairs (macros only)
            got = own.pair([(f"{S}__{a}" if a != "base" else f"{S}__base", f"{S}__{b}" if b != "base" else f"{S}__base")], kind)
            m4_pair_register(pair_tokens(S, a, b, kind), got[0][0] if got else None, f"{S} {a} - {b} {kind}", sec)
        body.append("mid")
        # figure data: every own-heads cell of this student (+ the DT-012 Part T cells, figure data only)
        for cell in FIG_EXTRA_CELLS.get(S, []):
            own.m4(cell)
        fs = F["ablation"][S]["arms"]
        for cell, m in own._m4.items():
            if not cell.startswith(S + "__") or not m or cell == f"{S}__base":
                continue
            arm, s = split_cell(cell.split("__", 1)[1])
            fs.setdefault(arm, [])
            if not any(x["seed"] == s for x in fs[arm]):
                fs[arm].append(dict(seed=s, p2c=read_m4.cell(m[0], "P2C", "knockin", 40, "global"),
                                    rand=read_m4.cell(m[0], "P2C", "knockin", 40, "random"),
                                    p2=read_m4.cell(m[0], "P2", "knockin", 40, "global")))
        for arm in fs:
            fs[arm].sort(key=lambda x: x["seed"])
    strip_trailing_mid(body)
    T["tab_ablate.tex"] = tabular(
        "@{}l c c c c c c c@{}",
        [r"Arm (tier) & \genhead{\Ptwoc}{(random)} & \genhead{$\Delta$ \Ptwoc{} vs \mistill,}{per seed (sign $p$)} & \genhead{vs base}{(higher/lower)} & \Ptwo & \genhead{M2 \Ptwoc}{lift (random)} & prefix & \genhead{\microf}{($\Delta$ vs \mistill)} \\"],
        body, pre=r"\scriptsize\setlength{\tabcolsep}{3pt}", wrap=True,
        note="Ablation table (DT-001 §7; the layout of walkthrough §5.8 / reviews/docs-sync-2026-09-24/gen_s58_tables.py).\n"
             "P2C / P2: read_m4.py MEDIANS over notes (k = 40, own heads). Delta vs MISTILL (s0 / s1 / s2; SmolLM3-3B s0 / s1) and\n"
             "vs base: m4_paired per-note differences (median; two-sided sign test; vs base with higher/lower counts).\n"
             "M2: read_mech.py; prefix: read_shares.py. Task: read_dt.py over the arm's seeds (\\seedmark when > 1) with the\n"
             "paired difference from MISTILL's seed-averaged notes [95% CI].")


# ------------------------------------------------------------------ the learning curve
PC_RE = re.compile(r"^\s+(task: per-note F1|M1 P2C: per-note frac\(margin>0\))\s+n\s+(\d+)\s+A>B\s+(\d+)\s+A<B\s+(\d+)\s+"
                   r"ties\s+(\d+)\s+sign p ([\d.]+)\s+mean A−B ([+-][\d.]+)")


def pilot_compare(evals: Evals, out: Path, pairs):
    """pilot_compare.py paired / pooled over (A, B) eval runs; returns {'task': {...}, 'P2C': {...}} or None."""
    if not all(a in evals.runs and b in evals.runs for a, b in pairs):
        return None
    if len(pairs) == 1:
        cmd = [sys.executable, SCRIPTS / "pilot_compare.py", "paired", evals.runs[pairs[0][0]], evals.runs[pairs[0][1]]]
    else:
        cmd = [sys.executable, SCRIPTS / "pilot_compare.py", "pooled", "--pairs",
               ",".join(f"{evals.runs[a]}:{evals.runs[b]}" for a, b in pairs)]
    txt = run_cmd(cmd, "pilot_compare.log", out)
    res = {}
    for line in txt.splitlines():
        m = PC_RE.match(line)
        if m:
            res["task" if m.group(1).startswith("task") else "P2C"] = dict(
                n=int(m.group(2)), higher=int(m.group(3)), lower=int(m.group(4)), ties=int(m.group(5)),
                p=float(m.group(6)), mean=float(m.group(7)))
    if len(res) != 2:
        LOG.warn(f"pilot_compare.py output not parsed for {pairs}")
        return None
    return res


def curve(evals: Evals, out: Path, T: dict, F: dict):
    sec = "Learning curve (walkthrough §5.7): task micro-F1 and M1 P2C by training-set size, Qwen3-4B"
    pts = []
    for arm, run, nominal in CURVE_RUNS:
        row = evals.row(run)
        meta = evals.meta.get(run, {})
        lim = meta.get("limit")
        n_train = 0 if arm == "base" else (500 if lim == 0 else lim)
        if row is not None and n_train != nominal:
            LOG.warn(f"curve: {run} trained with limit={lim}, expected {nominal}")
        seed = int(run.rsplit("__s", 1)[1])
        prec = meta.get("precision") if arm != "base" else None
        pts.append(dict(arm=arm, run=run, seed=seed, n_train=nominal, precision=prec,
                        micro_f1=row.get("micro_f1") if row else None, m1_p2c=row.get("M1_P2C") if row else None))
        tok = ("Curve", ARM_TOK[arm], SIZE_TOK[nominal]) + (("S" + words(seed),) if nominal == 500 else ())
        for met in ("micro_f1", "M1_P2C"):
            v = row.get(met) if row else None
            R.add(tok + (MET_TOK[met],), v, fnum(v), stat=f"one seed; master weights {prec or 'n/a'}",
                  src=f"eval dir {run}", desc=f"curve {ARM_HUMAN[arm]} n={nominal} s{seed} {MET_HUMAN[met]}", section=sec)
    F["curve"] = {"points": pts, "note": "n_train 500 = every training note (config limit 0; 493 notes carry teacher targets); "
                                         "precision = master weights from each run's config.json (bf16_params)"}
    comps = [("OneHundred", [("Qwen3-4B__mech_c100__s0", "Qwen3-4B__vanilla_c100__s0")], "Vanilla"),
             ("TwoFifty", [("Qwen3-4B__mech_250__s0", "Qwen3-4B__vanilla_250__s0")], "Vanilla"),
             ("Full", [(f"Qwen3-4B__mech__s{s}", f"Qwen3-4B__vanilla__s{s}") for s in (0, 1, 2)], "Vanilla"),
             ("Full", [(f"Qwen3-4B__mech__s{s}", f"Qwen3-4B__vanilla_bf16__s{s}") for s in (0, 1, 2)], "VanillaBf")]
    paired = {}
    for size, pairs, rtok in comps:
        res = pilot_compare(evals, out, pairs)
        paired[(size, rtok)] = res
        for what, wt in (("task", "Task"), ("P2C", "MOnePTwoC")):
            toks = ("Curve", "Pair", size, "MistillVs" + rtok, wt)
            r = res.get(what) if res else None
            src = f"pilot_compare.py {'paired' if len(pairs) == 1 else 'pooled'} ({len(pairs)} pair(s))"
            R.add(toks + ("Higher",), r and r["higher"], r and str(r["higher"]), stat="notes where MISTILL > vanilla", src=src,
                  desc=f"curve {size} {what} vs {rtok} higher", section=sec)
            R.add(toks + ("Lower",), r and r["lower"], r and str(r["lower"]), stat="notes where MISTILL < vanilla", src=src,
                  desc=f"curve {size} {what} vs {rtok} lower", section=sec)
            R.add(toks + ("P",), r and r["p"], r and (fp(r["p"]) if r["p"] > 0 else r"\ensuremath{<10^{-4}}"),
                  stat="exact two-sided sign test (printed to 4 decimals)", src=src, desc=f"curve {size} {what} vs {rtok} p", section=sec)
            R.add(toks + ("Mean",), r and r["mean"], r and fsgn(r["mean"]), stat="mean per-note difference", src=src,
                  desc=f"curve {size} {what} vs {rtok} mean", section=sec)

    def val(arm, n, met, seed=0):
        for p in pts:
            if p["arm"] == arm and p["n_train"] == n and p["seed"] == seed:
                return p[met]
        return None

    def mean_sd(arm, met):
        v = [p[met] for p in pts if p["arm"] == arm and p["n_train"] == 500 and isnum(p[met])]
        return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) if v else None

    def cellv(v):
        return fnum(v) if isnum(v) else PEND

    def ptxt(res, what):
        r = res.get(what) if res else None
        if not r:
            return PEND
        p = fp(r["p"]) if r["p"] > 0 else r"\ensuremath{<10^{-4}}"
        return r"\genstack{%d/%d}{$p$ %s}" % (r["higher"], r["lower"], p)

    body = [["0 (base)", "---", r"\multicolumn{2}{c}{%s}" % cellv(val("base", 0, "micro_f1")),
             r"\multicolumn{2}{c}{%s}" % cellv(val("base", 0, "m1_p2c")), "---", "---"]]
    for n, size in ((100, "OneHundred"), (250, "TwoFifty")):
        precs = "{} / {}".format(*(next((p["precision"] or "?" for p in pts if p["arm"] == a and p["n_train"] == n), "?")
                                   for a in ("vanilla", "mech")))
        body.append([str(n), precs, cellv(val("vanilla", n, "micro_f1")), cellv(val("mech", n, "micro_f1")),
                     cellv(val("vanilla", n, "m1_p2c")), cellv(val("mech", n, "m1_p2c")),
                     ptxt(paired[(size, "Vanilla")], "task"), ptxt(paired[(size, "Vanilla")], "P2C")])
    for ref, rtok in (("vanilla", "Vanilla"), ("vanilla_bf16", "VanillaBf")):
        get = {}
        for arm in (ref, "mech"):
            for met in ("micro_f1", "m1_p2c"):
                ms = mean_sd(arm, met)
                get[(arm, met)] = (r"\gensd{%s}{%s}" % (fnum(ms[0]), fsd(ms[1])) if ms[2] > 1 else fnum(ms[0])) if ms else PEND
        precs = "{} / {}".format(*(next((p["precision"] or "?" for p in pts if p["arm"] == a and p["n_train"] == 500
                                         and p["micro_f1"] is not None), EXPECTED_PREC.get(a, "?")) for a in (ref, "mech")))
        body.append([r"500, 3 seeds", precs, get[(ref, "micro_f1")], get[("mech", "micro_f1")], get[(ref, "m1_p2c")],
                     get[("mech", "m1_p2c")], ptxt(paired[("Full", rtok)], "task"), ptxt(paired[("Full", rtok)], "P2C")])
    T["tab_curve.tex"] = tabular(
        "@{}l l cc cc c c@{}",
        [r" & & \multicolumn{2}{c}{\microf} & \multicolumn{2}{c}{M1 \Ptwoc} & \multicolumn{2}{c}{paired, per note} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"\genhead{training}{notes} & \genhead{precision}{(CoT-KD / \mistill)} & CoT-KD & \mistill & CoT-KD & \mistill & task & M1 \Ptwoc \\"],
        body, pre=r"\footnotesize\setlength{\tabcolsep}{3.5pt}", wrap=True,
        note="Learning-curve table (walkthrough §5.7). Seed 0 at 100 / 250 notes; three seeds at 500 (mean, sd below). Precision =\n"
             "master weights (CoT-KD / MISTILL) from each run's config.json. Paired: pilot_compare.py (per-note F1 and per-note\n"
             "M1 P2C fraction, exact sign test; pooled over the seed pairs at 500). The second 500 row is precision-matched.")


# ------------------------------------------------------------------ main
def git_commit():
    try:
        c = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="MISTILL paper numbers pipeline (see the module docstring)")
    ap.add_argument("--artifacts", default="../artifacts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A, out = Path(args.artifacts).expanduser().resolve(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "logs").is_dir():
        for f in (out / "logs").iterdir():
            f.unlink()
    t0 = time.time()
    T, F = {}, {}
    characterization(A, T)
    evals = Evals(A)
    LOG(f"{len(evals.runs)} complete test evaluations linked for read_dt.py")
    dt = run_read_dt(evals, out) if evals.runs else {r: {} for r in REFS}
    main_table(evals, dt, T)
    other_arms(evals, dt)
    own = Own(A, out)
    if own.m4("Qwen3-4B__mech__s0") and own.m4("Qwen3-4B__vanilla__s0"):
        own.selfcheck("Qwen3-4B__mech__s0", "Qwen3-4B__vanilla__s0")
    mech_table(own, evals, dt, T, F)
    mech_table_main(own, T)
    ablation_table(own, dt, T, F)
    curve(evals, out, T, F)
    PR.run(sys.modules[__name__], A, out, T, F, evals, dt, own)      # the revision's results (reviews/results/ memos)
    PD.run(sys.modules[__name__], A, out, T, F)                       # DT-005: the cross-task characterization and the programming pilot
    PZ.run(sys.modules[__name__], A, out, T, F)                       # DT-006: the zero-shot transfer (CodiEsp-D, English, SmolLM3, MuSiQue)
    PE.run(sys.modules[__name__], A, out, T, F)                       # DT-007: evidence attention (CodiEsp-X, MDACE) and the deletion test
    PT.run(sys.modules[__name__], A, out, T, F, evals, dt, own)      # DT-008 / DT-009 / DT-010: the later controls on SmolLM3-3B (Appendix V)
    PI.run(sys.modules[__name__], A, out, T, F, own)                       # ICML: DT-011-USE, DT-012 Part T / P / S / I, DT-013 (stored reads)
    meta = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), repo_commit=git_commit(), artifacts=str(A),
                n_eval_runs=len(evals.runs), eval_runs=sorted(evals.runs), eval_meta=evals.meta, skipped=evals.skipped)
    for name, txt in T.items():
        (out / name).write_text(txt)
    F["meta"] = {k: meta[k] for k in ("generated", "repo_commit", "artifacts")}
    (out / "fig_data.json").write_text(json.dumps(F, indent=1, default=float))
    R.write(out, meta)
    pend = R.pending()
    LOG(f"{len(R.order)} numbers, {len(pend)} pending; tables: {', '.join(sorted(T))}; {time.time() - t0:.0f} s")
    for k in pend:
        LOG(f"pending: {k}  ({R.items[k]['desc']})")
    (out / "paper_numbers.log").write_text("\n".join(LOG.lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
