<!-- Plan for DT-001, the MISTILL campaign of the DISTILLATION half (the mechanistic objective, its selection on val, the Mech rows, the mechanism-recovery readouts and the ablations), rewritten to current state after each run; the baseline campaign it builds on is PLAN/DT-000-BASELINES.md (closed 2026-09-19); the paper-facing account of the whole half is WALKTHROUGH/DISTILLATION.md (one main table for both campaigns); run-by-run history, and the rationale behind every decision recorded here, in LOGBOOK.md. -->

# DT-001 — MISTILL: distilling the two-phase mechanism, and showing it is the mechanism that helps

> **Status (closed 2026-09-26): §1–§7 complete and measured; §7.6 answered; the paper written from this plan and
> `WALKTHROUGH/DISTILLATION.md` was submitted (ICLR 2027, 2026-09-26), which meets §10's closing rule — §4–§7 are in
> the walkthrough with CIs (§5.3–5.9) and the §6 mechanism-recovery account is written. With bf16 weights Mech ties
> vanilla on the task (branch A); with fp32 master weights (fp32 MISTILL, three seeds) it trails fp32 vanilla by
> 0.024 [0.009, 0.039] — the task cost depends on the precision (user: the paper says so, 2026-09-25). Own heads at
> matched precision: Qwen3-4B P2C +0.032 (304 / 146; P2 reverses, −0.019), SmolLM3-3B +0.317 (130 / 150); bf16
> vanilla's seed spread 0.013 (Mech 0.004, fp32 vanilla 0.052). Nothing is running.** §6 answers the circularity objection — on Qwen3-4B, Mech beats (fp32) vanilla on
> all three phases of causal knock-in at the students' *own* ranked heads, seed-matched and pooled (P2C +0.011,
> 250 / 450, p 0.02; M2 +0.113) — and the controls on both students settle what carries it: **the supervised heads at
> random positions push P2C recovery below the untrained base on both students (Qwen 0.631 vs 0.788; SmolLM3 0.304 vs
> 0.416); random heads at the teacher's events reproduce Mech on Qwen (0.869), where the base already has the
> mechanism, but reach only 0.585 against Mech's 0.789 on SmolLM3, where it must be installed.** Mech installs it there
> on two seeds (0.789 / 0.774, +0.238 / +0.225 over fp32 vanilla seed 0, each on 129/150) and its seeds agree on both
> students (Qwen within 0.004; SmolLM3 s1 = s0, p 0.93) where fp32 vanilla's spread 0.04–0.10. §7 then located what
> the objective installs: **in every arm, on both students, the causal carriers after training are the base's own
> top-ranked heads, whichever heads were supervised** — on SmolLM3 the base's 40 most negatively attributed heads
> install at least as much as its top-40 (0.841 / 0.835 on two seeds against 0.789 / 0.774), its top-8 less (0.671),
> random heads least (0.585) — so the supervised heads are an injection point, not the carriers (§7.4; §6.5 finding
> (2)). **Precision (§7.6):** every Mech-family run trained bf16 parameters without an fp32 master copy (as did DT-000's
> OPD and GOLD, through TRL with the model loaded in bf16), DT-000's vanilla, feature-KD and DistiLLM-2 fp32 master
> weights. Vanilla trained at Mech's precision scores at Mech's task level on both students —
> Qwen3-4B 0.143 ± 0.007 (three seeds) against Mech's 0.149 ± 0.002, per note −0.007 [−0.019, +0.005]; SmolLM3-3B
> 0.055 against 0.051, +0.002 [−0.016, +0.019] — and 0.041 / 0.069 below fp32 vanilla; at matched precision Mech's
> supervised readout still leads (M1 P2C, pooled over three seed pairs: 348 / 29 note-pairs, +0.035).
> ✅ §2.1 code + tests · ✅ teacher targets · ✅ fit · ✅ pilot and λ selection on val (§2.3, §3) ·
> ✅ §4 learning curve (100 / 250 / 500 train notes, 150 test notes) · ✅ §5 tier 1: Qwen3-4B Mech × 3
> seeds, the λ_P1 = 0.03 cell, a same-seed replicate, SmolLM3-3B × 2 (both terms; attention only), all on the
> 150 test notes · ✅ §6 mechanism recovery (2026-09-22/23): 14 arms incl. the RandHeads / RandPos controls
> trained at tier-1 size, M4 / M2 / M3 on every arm's own heads and M5 on three, all 150 test notes; the six
> 20-note DT-000 M4 cells re-run; the SmolLM3-3B RandHeads / RandPos controls, Mech seed 1 and vanilla seed 1 (§6.2) · ✅ §7 (2026-09-24): Qwen3-4B tiers A–D (RandBoth = Mech, bottom-40 below base, the P2C gain is Phase-2's, dose / terms / pool size do not move P2C, tier C fails — §7.2–7.3) and SmolLM3-3B tier A′ (bottom-40 0.841 / 0.835 ≥ Mech 0.789 / 0.774 > k = 8 0.671 > RandHeads 0.585; the carriers are the base's top heads in every arm — §7.4) · ✅ §7.6 task (2026-09-24 21:25; branch A) · ✅ §7.6 own-heads reads (2026-09-25) · ✅ fp32 MISTILL (three seeds; LOGBOOK 2026-09-25 12:30) · ✅ §10 closing (2026-09-26: submitted; LOGBOOK 2026-09-26 22:45).
> **The arm:** `L = L_CoT + 0.1 (L_attn + L_inter)` per phase; the pre-registered write term was
> removed after measurement and is reported as a negative (§1, §2.3). **Tier 1 (§5):** Mech installs
> the supervised contrastive mechanism better than any other arm — M1 P2C 0.803 against vanilla's 0.791 (fp32; 241
> of 441 note-pairs, p < 1e-4) and 0.773 (bf16) — and its task micro-F1 **0.149 ± 0.002** sits 0.034 below fp32
> vanilla's **0.187 ± 0.007** (p 0.001, 450 pairs; = feature-KD's 0.153), **a gap §7.6 attributes to the bf16
> training, not the objective** (bf16 vanilla 0.143 ± 0.007). The learning curve (§4) ties the two arms on the task at
> every size at which both trained bf16 (100, 250 notes; 493 via §7.6), with Mech ahead on P2C by +0.024–0.035.
> SmolLM3-3B Mech (0.051 ± 0.013 over two seeds; 68% cap hits on seed 0) is level with bf16 vanilla (0.055).
> **The stock-take's "task held" premise holds at matched precision; the mechanism half held too.** Rationale and
> every intermediate table: LOGBOOK 2026-09-20 → 2026-09-24.

> **Storage note (2026-10-24):** the trained weights of every `DT-001/runs/*` directory (the `final/` model shards and other files ≥ 100 MiB) were removed from AICR to free its 1 TB `/work` project quota, after a sha256 match of all 917 AICR files under `DT-000/runs` + `DT-001/runs` against Explorer; Explorer (`${EXPLORER_DURABLE}/artifacts/DT-001/runs/`) holds them; configs, metrics, logs and tokenizer files stay on both clusters; manifests `artifacts/DT-001/runs_weights_on_explorer.sha256` and `artifacts/_storage/` (both clusters); a `WEIGHTS_ON_EXPLORER.txt` in each affected directory. Evaluations and own-heads cells are unchanged on both clusters.

## Context

The previous submission's distillation section failed review for reasons DT-000 was built to
remove: numbers that could not be traced, an identical rank order across every metric
("written rather than measured"), gains only on metrics we invented, no generic attention-KD
control, and the circularity objection — if the loss matches attention at the heads the loss
was built from, a metric on those heads proves nothing. DT-000 answered the first four (run IDs
and dumped configs behind every number, pre-registered metrics with established parents, three
seeds on the decisive comparison, the feature-KD row, and — new since this plan was first
written — M4 causal recovery on every baseline arm). DT-001's job is the last one and the claim
itself: **that supervising the decision-carrying heads at the decision positions — the pair
HD-001/HD-002 found — transfers more of the teacher than the same machinery aimed anywhere
else, and that the student ends up carrying the mechanism, measured on its own heads rather
than on the pooled target.**

Three facts from DT-000 shape the design. (i) Feature-KD — every head, every position,
bucket-pooled attention + normalised hidden MSE — lands **below** vanilla CoT-KD on both
students (Qwen3-4B 0.153 ± 0.010 vs 0.187 ± 0.007, Δ −0.035 [−0.049, −0.021]; SmolLM3-3B 0.062
vs 0.148) at higher training CE: undirected matching costs capacity. Mech must therefore be
*sparse*: ≈ 40 heads at a median of 562 supervised rows per note (§2.2 gate 0a), not 32 × 3,000. (ii) **Phase 1 is not where
the students differ.** M4 shows the undistilled students already carry a causally sufficient
chapter set (knock-in at k = 40 restores 0.94 / 0.97 of the decision, above the teacher's own
0.915); Phase 2 contrastive refinement is where they separate (SmolLM3-3B base 0.418 against a
0.118 random floor; vanilla 0.685). (iii) The base Qwen3-4B decides every phase with one late
head (L35H25 tops P1, P2 and P2C in HD-S) while the teacher's decision is spread over
phase-specific mid-layer sets; whether distillation moves the student toward the teacher's
*organisation* — not only its answers — is what M2–M4 read, and after (ii) the reading has to
be made at P2 / P2C.

## 0. What DT-000 hands over

Everything is in hand; DT-000 owes nothing (its plan is frozen, every gate ✅ for the two
students in use; Llama-3.2-3B remains gated on HF and is not a blocker).

**Data and targets:** corpus `dtk` (500 train / 150 test; the manifest interleaves the two, so
every script that reads it takes `--split`) + val = the 100 TR-007 traces; teacher traces
TR-008 (teacher micro-F1 **0.227** on the 150 test notes — the fixed denominator for
gap-to-teacher); `precompute_targets.py` outputs (events with text spans, top-32 + tail per
trace position, span buckets); HD-002 sets (`artifacts/HD-002/head_sets_contrast.json` P1 / P2
/ P2C with softmax weights, `head_sets_locus.json`, locus window = 9 tokens median).

**Student-side head sets (w^S), all six arms:** base students `artifacts/HD-S-Qwen3-4B/`,
`HD-S-SmolLM3-3B/`; **and the four trained baselines**
`HD-S-{Qwen3-4B,SmolLM3-3B}__{vanilla,feature_kd}__s0/` (100 val traces each, run 2026-09-19).
§6 therefore needs HD-S only on the arms this plan creates (Mech, RandHeads, RandPos).

**Code that ran the baseline grid:** `train_student.py` (arms vanilla / feature_kd / distillm2,
YaRN, resume, multi-GPU placement, chunked losses, `capture_student_qk`, `AttentionCapture`,
`HeadTap`); `train_opd.py` (OPD / GOLD; not used here); `eval_student.py` (vLLM, task metrics,
LAS) and `eval_mechanism.py` (M1); `read_dt.py --markdown` (every pre-registered metric as the
walkthrough's §5.3 tables) and `read_m4.py` (the §5.4 M4 table); the evaluation protocol
(teacher's sampling, seed + index, 16,384 cap, YaRN ×2 for Qwen3-4B, token-mode events for
SmolLM3-3B); `dt_grid.sh` / `dt_pack.sbatch` on AICR + Explorer; `hds_trained_chain.sh`,
`m4_chain.sh` (Slurm) and `lambda_dt000_chain.sh` + `site-lambda.sh` (a rented box) for the HD
passes; `scripts/sync_clusters.sh` to push HEAD to GitHub and fast-forward both checkouts.

**Baseline rows, final (150 test notes; walkthrough §5.3 has every metric):**

| arm | Qwen3-4B micro-F1 | SmolLM3-3B micro-F1 |
|---|---|---|
| base | 0.104 | 0.003 |
| vanilla CoT-KD | **0.187 ± 0.007** (3 seeds: the number to beat) | **0.148** |
| DistiLLM-2 | 0.187 (= vanilla, p 0.57) | n/a (same-tokenizer loss) |
| OPD (on-policy) | 0.179 (= vanilla on the answer; LAS −0.038, p 0.006; valid 0.973) | GOLD 0.000 — a located null (cap-truncated teacher traces; PLAN/DT-000 §0.3a) |
| feature-KD | 0.153 ± 0.010 | 0.062 |

**M4 on every baseline arm (20 test notes, each arm's own global top-k; walkthrough §5.4):**

| arm | P1 ki@40 (rand) | P2C ki@40 (rand) |
|---|---|---|
| teacher (HD-002) | 0.915 (0.041) | 0.847 (0.015) |
| Qwen3-4B base / vanilla / feature-KD | 0.942 / 0.932 / 0.954 (≈ 0.07) | 0.791 / **0.881** / 0.814 (≈ 0.05) |
| SmolLM3-3B base / vanilla / feature-KD | 0.972 / 0.978 / 0.986 (≈ 0.13) | **0.418** / **0.685** / 0.677 (≈ 0.13) |

### 0.1 What DT-000 taught that changes this plan

These are the lessons a session that did not run DT-000 would otherwise re-learn at GPU cost.

1. **Make the mechanism claim on Phase 2 — and on M2.** Every arm, including the *undistilled*
   students, restores 0.93–0.99 of the chapter decision under knock-in, so **M4** on P1 cannot
   discriminate Mech from anything and must not be presented as if it does. Measured on all 150
   test notes 2026-09-20, the same is true of **M3**: the near-miss loop-back is already present
   in the undistilled students and barely moves (Qwen3-4B's L24H21 carries 0.262 / 0.254 / 0.238
   across base / vanilla / feature-KD against the teacher's L30H11 at 0.263; SmolLM3-3B flat at
   ≈ 0.19–0.20, and its group-level near-miss share *falls* 0.081 → 0.058 while the task score
   rises fifty-fold). A quantity that moves the wrong way across a fifty-fold task improvement is
   not measuring what the task depends on. **M2 does discriminate, and reproduces the task-metric
   ordering on both students** (walkthrough §5.5): paired per note, vanilla beats base
   (123/150 and 145/150, both p < 0.001) and beats feature-KD on Qwen3-4B (95/150, p 0.001) and
   on SmolLM3-3B (**150/150**) — the same direction as micro-F1 in both cases. So DT-001's
   discriminating read-outs are **M2 and M4 at P2C**; M3 and M4-P1 are reported as shared
   properties, with their negatives stated.
   *(An earlier 20-note pass had the Qwen3-4B vanilla-vs-feature-KD comparison at 11/20, p 0.82,
   and it was briefly read as a dissociation; at n = 20 the sign test has 25% power against a
   true 0.65 split and the interval was [0.32, 0.77]. The dissociation was an artefact of the
   note count and is withdrawn — the rule this produced is in the playbook.)* The claim the
   design is looking for (§6) is therefore about P2C: that Mech's student carries the near-miss
   mechanism (M2 region lift and M4 knock-in at its own P2C heads, on all 150 test notes, paired)
   better than vanilla's and than RandHeads / RandPos. If λ_P1 and λ_P2 pull in different directions on val, the
   pre-registered tie-break favours the pair that helps P2C.
2. **The trainer's seed ordering was wrong and is now fixed (`e553f8b`); DT-000's feature-KD
   rows carry a disclosed caveat.** `FeatureKD(...)` was constructed before
   `torch.manual_seed` ran (it sat in the non-resume branch of the resume check), so `--seed`
   did not control adapter init: at a fixed seed the `hid` term differed run to run
   (2.1258 / 2.0238 on two identical pre-fix runs) while `ce` / `kl` / `attn` were identical,
   which is why it survived the whole baseline grid. The three seed calls now run before
   anything draws a random number and the resume branch's `set_rng_state` restore stays after
   them; two post-fix runs agree to all sixteen printed digits. Consequences to carry: the
   four DT-000 feature-KD runs are not bit-reproducible and their quoted spread
   (0.153 ± 0.010) is an **upper** bound on true seed variance — stated where the row is read,
   not re-run (LOGBOOK §8/§9, 2026-09-19) — and every Mech seed in this plan is drawn on the
   fixed trainer.
3. **The GOLD null is about truncation, not ULD.** SmolLM3's L_CoT here is the *vanilla* ULD
   path (0.148, proven), not GOLD's hybrid on-policy loss. Do not read GOLD's 0.000 as a
   cross-tokenizer problem; it is a rollout-cap problem and it does not touch this plan.
4. **Keep all three fidelity metrics.** OPD posts the best BLEU-4 (0.200) and a significantly
   worse LAS (−0.038) than fp32 vanilla — but OPD trains bf16 weights, and against bf16 vanilla it
   is higher on both (BLEU-4 +0.031, LAS +0.046), so the dissociation holds against the fp32
   reference only; the paper's main text does not use it and the appendix states it with that
   caveat. GOLD's parseable zero-score lists carry the metric-tier point. The headline stays on the external tier;
   LAS is the fidelity number that tracks decision-carrying rationale. Do not drop it to save
   an eval hour.
5. **Read every M4 cell against its random floor, per student.** Floors differ (SmolLM3
   0.12–0.15 vs Qwen3-4B 0.04–0.08); absolute recovery is not comparable across students.
   `read_m4.py` prints the floor beside every number for this reason.
6. **M4 mechanics that bit us:** `knockin_bins.py` is HD-001 *pass 2* — it enumerates notes
   from pass-1 `attr.npz` in its own `--out`, so pass 1 must run **first, into the same
   directory**, or it silently processes 0 notes and the readout still writes a
   success-looking `faithfulness2.json`. Always pass `--split test` on `dtk` (the manifest
   interleaves train/test, and `--limit 20` alone takes mostly *train* notes). The note count
   in the readout is `j["P1"]["n_notes"]`, not a top-level key. `--limit` scopes the job
   before `--shard`, so N lanes × `--limit 20` is 20 notes, not 20N.
7. **The HD passes are CPU-bound, not GPU-bound — which makes the GH200 the dearest box for
   them, not the cheapest.** One process pegs a core while the GPU idles ~80%; run 3 shards per
   GPU (≈ 21 GB each). Measured per lane from file timestamps (§6): pass 1 costs 2.1 min per note
   on an x86 RTX and 8.5 on a GH200's aarch64 core, pass 2 10.6 on the GH200 — a GH200 box at 3
   lanes does one x86 lane's work, so per note it is ≈ 2.5× an H100's price despite the lower
   hourly rate. DT-000's "per lane-hour, the GH200 beats any A100" compared lane-hours of unequal
   work. Route these passes to x86 GPUs (cluster RTX / H200; rented H100); GH200 only when
   nothing x86 is in stock. Rented boxes are DUA-cleared (Runpod, Lambda); nothing is left on
   them.
8. **Seeds policy (from the 2026-09-15 cuts):** three seeds on the decisive comparison only —
   here Mech vs vanilla vs feature-KD on Qwen3-4B — one seed elsewhere; every table prints its
   seed count so a one-seed row is never read as three.
9. **The learning curve's 100-note vanilla point has to be re-made.** DT-000's pilot was
   evaluated on 100 of the 150 test notes and its checkpoint was not kept, so §4 retrains
   vanilla at 100 notes (≈ 37 min) and evaluates all curve points on the identical 150.

## 1. The objective

`L = L_CoT + λ_P1 L_P1 + λ_P2 L_P2` on `z^T(x) = [prompt ; teacher trace]`, teacher and
student both teacher-forced on the teacher's trace, **λ_P1 = λ_P2 = 0.1** (selected on val, §3;
the tier-1 batch also runs λ_P1 = 0.03 / λ_P2 = 0.1 once, §5). Positions and targets are the
teacher's; the student's own quantities are read at the same character offsets (Qwen3-4B:
identical tokenisation; SmolLM3-3B: character → token map from `encode_with_offsets`, events in
token mode — the same path M1 already uses for that student).

- **L_CoT** — identical to the vanilla arm: CE on trace tokens + λ_KL · top-32 KL (Qwen3-4B) or
  ULD (SmolLM3-3B). Unchanged code path.
- **L_P1**, at each P1 event q (the token before the chapter letter) **and the W = 8 tokens
  before it** (HD-002's median locus distance is 9; the exact locus probe is evaluation-only),
  two terms:
  1. *attention*: `KL(A^T_w ‖ A^S_w)` between teacher and student attention pooled over
     **span buckets** (one per shortlist line, per note sentence, per trace sentence;
     tokenizer-invariant) and over heads with weights **w^T** (HD-002 P1 top-40 at q;
     `head_sets_locus.json` on the window) on the teacher side and **w^S** (HD-S P1 top-40)
     on the student side. `mech.pooled_attention` / `attention_term`.
  2. *interaction*: `m · c` with `m` = pooled mass on the emitted chapter's inventory lines
     (the region-lift quantity) and `c` = the pooled set's contribution to the decision margin,
     matched as a scalar at the events. `mech.interaction_term`.
- **L_P2**, at P2 and P2C events: the same two terms with buckets = the code-prefix tokens, the
  shortlist mention span (S) and the near-miss mention span (N); `c` on the P2 / P2C margin with
  the event's own competitor set. **This is the term §0.1(1) says the claim rests on, and the
  pilot bears that out (§2.3): it is the P2C readouts that move.**
- **The write term — pre-registered, measured, removed.** The plan as first written had a third
  term per phase, `(c^S − c^T)²` on the pooled set's margin-normalised contribution `c`. At pilot
  size it is harmful in both forms tried. *As pre-registered* the squared error is minimised by a
  constant `c^S` when the student does not yet correlate with the teacher: the P1 term fell 93%
  while the student–teacher correlation of `c` went +0.11 → −0.06, the pooled heads stopped
  carrying the chapter margin (M1 P1 0.815 → 0.300), and every cell of the pre-registered 3 × 3 λ
  grid scored below the *untrained* student. *Standardised per note* (`--write-norm znote`,
  z-scoring both sides over the note's events) it learns the teacher's pattern (correlation
  +0.38) and still scores below same-size vanilla at every λ (0.056 / 0.071 / 0.066 at
  λ = 1 / 0.3 / 0.1, vanilla 0.101), below the base on completed answers, with M1 down in every
  phase. Removing it clears the base and gives the arm above. `c` remains an evaluation quantity
  (M1 reads the same margin); both forms stay in the code (`--terms`, `--write-norm`) and in the
  paper as a measured negative (§2.3 table A; diagnostics and the four options that were weighed:
  LOGBOOK 2026-09-20 afternoon/evening and the 2026-09-21 archive).
- **Head pools are fixed for the run** (w^T from HD-002, w^S from HD-S on the *base* student):
  a stationary objective, disclosed; re-ranking w^S at mid-training is ablation E3.
- **The window is read through different KINDS of pool on the two sides, by design.** The
  teacher's window rows use its *locus* set (HD-002 `head_sets_locus.json`, the shortlist's
  mid-layer prose-time heads, top three L22H16 / L24H19 / L22H17 carrying 0.53 of the 40-head
  pool's weight; checked 2026-09-24). On the shortlist the pool is *not* disjoint from the
  emission set: its top-8 shares L24H1 with the P1 emission top-8, and the two 40-head pools share
  8 heads carrying 0.27 of the locus pool's weight (HD-001's two top-8s are disjoint, 0 shared); the
  student's use its **P1 emission** set, because no student locus set exists and obtaining one
  needs a `prose_locus.py` pass per student. This is what §1 pre-registered and what the code
  does (confirmed 2026-09-20: `HD-S-Qwen3-4B/head_sets_locus.json` is absent and the trainer
  logs the fallback loudly). The asymmetry is real and is disclosed rather than hidden: on the
  window the student's emission heads are asked to reproduce the teacher's prose-time heads'
  attention. Two things bound it — ablation D (no-window) measures what the window contributes
  at all, and if M5's locus pass is later run on the base students it yields
  `HD-S-<student>/head_sets_locus.json` as a by-product, which would make a **symmetric-window**
  arm possible. That would be a different configuration and gets its own row; it is not a
  silent swap mid-campaign.
- **Sparsity is the point, and it fits:** per note, each P1 event and the 8 positions before it plus
  every P2/P2C event — a median of 562 supervised rows (max 2,903; §2.2 gate 0a), 40 heads each — against feature-KD's 64 sampled positions × all
  heads × 4 layer pairs plus hidden states everywhere. Student attention rows are captured only at
  those positions (`AttentionCapture` restricted by query index), and the teacher's event-level
  quantities are precomputed (§2.1), so Mech runs on **one** GPU with no online teacher: peak
  37.5 GiB, flat in note size (§2.2 gate 2).

## 2. Implementation

### 2.1 Code (CPU, tests first)

- ✅ `src/mistill/mech.py` — `parse_head`, `softmax_weights`, `head_pool(sets, kind, k=40,
  tau_scale)`, `pool_tensors`, `pooled_attention`, `attention_term`, `region_mass`,
  `margin_direction`, `head_effects`, `set_contribution`, `write_term`, `interaction_term`,
  `PhaseTargets`, `phase_loss(t, s, terms)`, `mech_loss(p1, p2, λ_p1, λ_p2, terms)`,
  `MechEvent`, `teacher_events`, `event_token_buckets`, `pair_events`, `locate`,
  `window_positions`. Pure tensor / span functions, no model imports.
- ✅ `src/mistill/targets.py` + `scripts/precompute_targets.py --mech` (+
  `slurm/dt_targets_mech.sbatch`): per trace, per event — the teacher's pooled attention over
  buckets for the P1 / P2 / P2C sets and its `c^T`, `m^T` scalars (`PhaseTargets`), keyed so
  the student can line its own rows up with them. Feature-KD had to run the teacher online
  because rows at every position are too large to store; Mech's *event-only* rows are
  ≈ 560 × B floats per note (median; §2.2 gate 0a) and are stored, so **Mech needs no online teacher** — one GPU per
  run, the biggest cost saver in this plan. Three design points settled while building it, each
  with a real alternative (LOGBOOK decisions 2026-09-19):
  - *Coordinates are canonical* — offsets in the untemplated `prompt + trace`, because the two
    models' chat templates differ in length and their own token offsets are therefore not
    comparable. One bucket list and one set of anchors then serve both, and the student reuses
    the **teacher's** spans rather than re-deriving its own, so the KL's two arguments are
    distributions over the identical bucket axis.
  - *The write term lives at the events only.* The attention term is taken at every supervised
    row; write and interaction only where a code has been emitted. In the locus window the
    margin exists only under HD-001's forcing suffix — an evaluation-time intervention (M5)
    that cannot be applied under teacher forcing — so `PhaseTargets.p` has one row per position
    while `.c` / `.m` have one entry per event. The three terms are independent, so the loss
    code needs no change.
  - *An event the student cannot decide at is dropped, not relocated.* A tokenizer that merges
    the decision into a chunk (SmolLM3's `18` for the `8` of N18.9) has no query position for
    that character; snapping to the nearest token would match the teacher's attention at the
    `1` against the student's at the `N`. `mech.decides_at` drops them and `targets.align`
    selects the rows both sides kept, so a cross-tokenizer student is supervised on a subset of
    the teacher's rows — the rule `pair_events` already applies. Window rows pair by ordinal
    distance from the code: exact for the same-tokenizer student, approximate across
    tokenizers, and ablation D is what measures whether the window earns its place.

  Verified rather than assumed: `tests/test_targets.py` (CPU) checks the coordinates, the row
  layout, that the row-weighting shortcut equals `mech.pooled_attention` computed the slow way,
  and that `p` and `m` are identical across two tokenizers reading identical attention in
  character space; `tests/test_targets_model.py` re-derives the stored `p` from
  `output_attentions=True` and the stored `c` from per-head effects through the layer's own
  `o_proj` — independent routes, on a tiny Qwen3 driven through the real script.
- ✅ `scripts/train_student.py`: `--arm mech`, with flags that make every ablation a flag and
  not a fork: `--phases {p1,p2,both}`, `--heads {hd,random,bottom}`, `--positions
  {events,random}`, `--terms attn,write,inter`, `--window`, `--k`, `--tau-scale`,
  `--lambda-p1`, `--lambda-p2`, all dumped into `config.json`. `MechArm` rebuilds the teacher's
  row layout in the student's own tokens, aligns the two sides by row key, and adds
  λ_P1 L_P1 + λ_P2 L_P2 to the unchanged L_CoT. Two things worth knowing:
  - *The student cannot read `z` the way the teacher does.* Under gradient checkpointing the
    forward runs with grad disabled, so a pre-hook on `o_proj` captures tensors outside the
    graph. The arm re-runs the pooled layers' attention from their checkpoint-boundary hidden
    states (feature-KD's trick) and builds z as Σ_k a(q,k) v(k) — exactly o_proj's input — from
    the rows it already needs. The real attention is **short-circuited**
    (`AttentionCapture(short_circuit=True)`): Mech's pools span ≈ 25 layers to feature-KD's 4,
    and letting the delegate compute a full 36k × 36k attention per pooled layer only to
    discard its output is the one cost worth removing before the fit check. The model's own
    projections, RoPE and q/k norms still run, so the captured tensors are the model's.
  - *RandHeads and the bottom-40 control keep the HD pool's weight PROFILE* and change only
    which heads carry it, so the arm differs from Mech in the ranking alone and not in how
    peaked the pool is. RandPos moves the rows and leaves the events (and their bucket maps)
    alone, so it receives exactly as much teacher signal, at the wrong places.

  `dt_train_body.sh` gained `OUT_ROOT` and `MECH_TARGETS` / `STUDENT_HEAD_SETS` /
  `STUDENT_LOCUS_SETS` passthroughs, all defaulted, so the queued-job contract is unchanged.
  (`--rerank-at`, ablation E3's mid-training re-ranking, is **not** implemented: it needs a
  second HD-S pass on a mid-training checkpoint, which is a separate job rather than a flag.
  If E3 is run, produce those sets first and pass them as `--student-head-sets`.)
- ✅ §6's read side is `slurm/m2m3m5_chain.sh` + `scripts/read_mech.py`, **not** new code in
  `eval_mechanism.py` as this plan first said. M2 and M3 are `read_side.py` → `read_readout.py`
  and M5 is `prose_locus.py` → `read_locus.py`; both are pass-2 passes that enumerate notes
  from the pass-1 `attr.npz` in their `--out` directory, and `artifacts/M4-<arm>/` already
  holds pass 1 for the 20 held-out **test** notes (all 150 after §6's re-run). Pointing them there with `--sets` at
  `HD-S-<arm>/head_sets_contrast.json` (ranked on the 100 val traces) gives heads selected on
  val and behaviour measured on test, at no attribution cost — and takes the note set from
  pass 1 rather than from `--limit`, which on the interleaved `dtk` manifest would have taken
  mostly *train* notes. `read_mech.py` emits the §6 table and was checked on the one row that
  already exists, the teacher's: M2 lift **3.04** vs random **1.25** (99/100 notes), M3 L30H11
  near-miss **0.263** vs own-mention **0.088**, M5 locus median **9** [2, 60]. Those are
  HD-002's shortlist values; the 3.5 / 0.33 / 7 quoted elsewhere are HD-001's full-inventory
  ones — which is exactly why the table is regenerated and never copied.
- ✅ Tests: `tests/test_targets.py` and `tests/test_targets_model.py` (the stored-vs-online
  check, on a synthetic 4-layer model whose head sets are known and written in the artifacts'
  own format, **plus the identity the arm rests on** — the student's live path reproduces the
  stored teacher `p`, `m` and `c`, and `phase_loss` between them is zero, by two deliberately
  different routes); `tests/smoke_train.py` trains the arm end to end and asserts each ablation
  flag changes what it claims to and nothing else; `tests/_toktoys.py` holds the toy tokenizers.

### 2.2 Gates — all ✅ (each one line; the measurements behind them are in LOGBOOK 2026-09-19/20)

0a. ✅ **Teacher event-level targets** (2026-09-20): 493 of the 500 train notes (the 7 absent
    have invalid or degenerate teacher traces — the filter every DT-000 arm applies), 1.28 GiB,
    ≈ 1 GPU-h. Corpus shape from them: tokens p50 35.8k / max 47.4k; events median 255 / max
    2,047; supervised rows median 562 / max 2,903.
0. ✅ **Seed ordering fixed and proven** (`e553f8b`, 2026-09-19): two post-fix smoke runs agree to
   sixteen digits, two pre-fix runs differ; DT-000's feature-KD rows carry the disclosed caveat
   (§0.1(2)).
1. ✅ **Unit tests** green in an AICR `srun -p cpu` allocation (never a login node; playbook).
2. ✅ **Fit check on the real trainer, worst note** (2026-09-20): **37.5 GiB peak, flat in note
   size, ≈ 27 s a note**, after three shape fixes (row chunking + checkpointed row computation
   returning q/k/v; GQA expansion inside the checkpoint; contraction order in `head_effects`).
   The terms are unchanged by them — a memory transformation, not a redefinition. A first attempt
   without them was ≈ 177 GiB by arithmetic, beyond both the RTX and the H200.
3. ✅ **Smoke before a cluster slot** — superseded on the day: `rtx-devel` had free GPUs within
   minutes, so the fit check and the first pilot ran there directly; the rented-smoke rule stands
   for contended queues (a pod was rented once for that reason and returned unused when
   both clusters started the same runs within 15 minutes).
4. ✅ **Pilot** (Mech as pre-registered, λ = (1,1), 100 train notes, val): ran end to end, no NaN,
   and found the write term's degenerate minimum (§1) — the reason the objective is what it is.
   The generation-level probe (`--probe-every`, answer mode after `</think>`, its own forked RNG)
   was built and fixed on this run; it never showed GOLD's collapse signature on any arm.
5. ✅ **Selection on val, three seeds** (§2.3, §3): the arm and λ used from §4 on.

### 2.3 What the pilot decided (val, 100 train notes, 2 epochs, Qwen3-4B; commands in §9) ✅

Everything in this section is on the **100 val notes** (`tr006k` / TR-007), never on test, and
is what the paper reports as the *selection* stage. The comparison arm throughout is **vanilla
CoT-KD trained on the same 100 notes** ("vanilla-100"), because DT-000's vanilla rows are
500-note rows and a like-for-like pilot bar did not exist; the untrained student ("base") and the
teacher's own M1 on its own traces anchor the mechanism numbers.

**Table A — the write term, and the objective without it** (seed 0 unless stated):

| arm (λ_P1 = λ_P2 = λ) | val micro-F1 | valid | M1 P2C |
|---|---|---|---|
| base (untrained student) | 0.0758 | 0.99 | 0.752 |
| vanilla-100 | 0.1012 (3 seeds: 0.095 ± 0.006) | 0.90 | 0.752 |
| **pre-registered objective** (attention + write + interaction), best of the 3 × 3 λ grid; range 0.033–0.048 | 0.048 | 0.99 | 0.766 |
| standardised write (`znote`), λ = 1 / 0.3 / 0.1 | 0.056 / 0.071 / 0.066 | 0.71 / 0.76 / 0.89 | 0.743 / 0.743 / 0.750 |
| **attention + interaction**, λ = 1 / 0.3 / 0.1 | 0.086 / 0.074 / **0.110** (3 seeds: **0.104 ± 0.006**) | 0.75 / 0.83 / 0.92 | 0.778 / 0.775 / **0.773** |

Two facts decided the design. The write term lowers task accuracy in both forms at every λ,
independently of validity (at λ = 0.1 the standardised form's over-generation is gone and it is
still below the base on completed answers, 0.073 vs 0.077). And the mechanism terms outweigh the
task loss ≈ 10 : 1 at λ = 1 (phase losses ≈ 5 against a CE of 0.55), which is why the
pre-registered floor of 0.3 was extended to 0.1 — disclosed as an extension (§3).

**Table B — the mechanism shift is dose-dependent, and the dose has a task cost** (attention +
interaction, paired per note against vanilla-100 seed 0, 99 val notes with events in every phase):

| λ | M1 P2C Δ | M1 P1 Δ | M1 P2 Δ | task micro-F1 | valid |
|---|---|---|---|---|---|
| 0.1 | **+0.024** (69 / 11 notes, p < 1e-4) | −0.007 (18 / 33, p 0.05) | −0.002 (p 0.25) | **0.110** | 0.92 |
| 0.3 | **+0.034** (73 / 14, p < 1e-4) | −0.015 (15 / 46, p 1e-4) | −0.011 (34 / 56, p 0.03) | 0.074 | 0.83 |
| 1 | **+0.041** (67 / 16, p < 1e-4) | −0.020 (19 / 48, p 5e-4) | −0.016 (26 / 64, p 1e-4) | 0.086 | 0.75 |

Monotonic in every column: the objective moves the contrastive decision toward the teacher in
proportion to λ, moves the chapter and character decisions slightly away in the same proportion,
and the task holds only at the smallest λ. The λ = 0.03 / 0.1 cell in the tier-1 batch (§5) asks
whether the P1 cost can be removed while keeping the P2C gain.

**Table C — the selected arm against same-size vanilla, three seeds each, paired per note:**

| | vanilla-100 (seeds 0 / 1 / 2) | Mech, λ = 0.1 (seeds 0 / 1 / 2) | seed-matched paired test, 300 note-pairs |
|---|---|---|---|
| **task** micro-F1 | 0.1012 / 0.0924 / 0.0906 = **0.095 ± 0.006** | 0.1097 / 0.0986 / 0.1034 = **0.104 ± 0.006** | Mech higher on 116, lower on 86, tied 98: **p 0.041**, mean +0.012; on completed answers 105 / 75, p 0.03 |
| valid | 0.90 / 0.95 / 0.91 | 0.92 / 0.91 / 0.97 | — |
| **M1 P2C** (base 0.752, teacher 0.807) | 0.752 / 0.751 / 0.752 — at the base | 0.773 / 0.772 / 0.772 — **37% of the gap** | higher on 202, lower on 31: **p < 1e-4**, +0.024 |
| M1 P1 (base 0.815, teacher 0.887) | 0.839 / 0.837 / 0.840 — 33% of the gap | 0.832 / 0.831 / 0.832 — 24% | lower on 100, higher on 42: p < 1e-4, **−0.007** |
| M1 P2 (base 0.647, teacher 0.750) | 0.665 / 0.664 / 0.671 | 0.663 / 0.663 / 0.667 | 105 / 146, p 0.011, −0.003 |
| **M2 region lift**, supervised heads, top-16 median (P1 / P2 / P2C) | 2.01–2.09 / 3.29–3.31 / 2.61–2.68 (seed-to-seed within ±0.03) | 2.28–2.33 / 3.56–3.58 / 2.84–2.89 | all nine Mech × vanilla seed pairings higher on **78–99 of 100 notes**, median +0.20 to +0.32, every one p < 1e-4 |

Seed-level (3 vs 3 means) the task difference is +0.009 ± 0.005 (Welch t ≈ 2.0, not significant
at n = 3); the paired test over the 300 pairs is. **Reading:** on the task Mech is at least
vanilla, with a small edge the paired test supports; on the mechanism the two arms are
unambiguously different — Mech's supervised heads read the teacher's region an order of magnitude
more than seed noise moves it (attention leaves the sink token for the same-category block lines
and the code prefix, the teacher's pattern of walkthrough §5.5), and carry the near-miss decision
a third of the way to the teacher where vanilla-100 leaves it at the base on every seed — at a
small, significant cost on the chapter decision, the phase both DT-000 and the teacher anchor show
to be nearly saturated already.

**Measurement notes carried forward** (each cost something to learn; LOGBOOK 2026-09-20):
- 94 of the 100 val notes are the no-discharge-diagnosis (`nodx`) variant, and every generation
  that hits the 16,384-token cap is one of them; the Mech arms' early task losses were
  over-generation on those notes, not wrong codes. Report `valid` and F1-on-completed-answers
  beside micro-F1 wherever an arm caps more than vanilla.
- Noise at this size: one seed replicated across clusters (same code, same seed) differs by 0.005
  micro-F1; the seed-to-seed sd is 0.006 for both arms; a single-seed λ curve was non-monotonic.
  One-seed differences below ≈ 0.01 are not evidence; `select_lambda.py --tie` is 0.004 for the
  same-seed band and the seed spread is quoted beside every selection.
- M1 is read paired per note from `margins.jsonl` (`pilot_compare.py paired / pooled`), never
  from aggregate event counts, because events cluster by note.
- The pilot's M2 is on the *supervised* head set (the pools the loss targets) — the direct test of
  the objective; §6's protocol ranks each arm's own heads and is the paper's mechanism table.
- The teacher's M1 on val (its own TR-007 traces, YaRN 1.0, NULL control 0.023 = the students')
  is 0.887 / 0.750 / 0.807 (P1 / P2 / P2C) — the anchor for "fraction of the gap closed".
- The mech step is not GPU-bound: ≈ 3.1 min per 8-note step on an RTX Pro 6000 *and* on an H200.
  Sizing for tier 1 follows from that (§5, §8).

## 3. λ selection ✅ (on val, Qwen3-4B, pilot size)

**Rule, pre-registered:** λ_P1, λ_P2 ∈ {0.3, 1, 3}, 9 runs at 100 train notes, evaluated on the
100 val notes, selection by **micro-F1 on val** with ties broken by **M1 P2C** (§0.1(1)); the
chosen pair is used for every Mech and ablation run; the surface is reported as λ-sensitivity.
`scripts/select_lambda.py` implements it and was self-tested before the grid ran.

**Outcome.** (i) On the pre-registered objective the 3 × 3 surface is **flat and below the
untrained student**: 0.041 / 0.043 / 0.043 · 0.046 / 0.048 / 0.045 · 0.048 / 0.033 / 0.046
(λ_P1 rows × λ_P2 columns; base 0.0758), spread 0.015 against a measured one-seed noise of
0.005 — not rankable, and reported as the write term's negative rather than as λ-sensitivity
(§1, §2.3 table A). (ii) The range was **extended below its floor to 0.1, disclosed as an
extension**, because at λ = 1 the mechanism terms carry ≈ 10× the task loss's gradient and at 0.3
still ≈ 3×. (iii) On the selected objective (attention + interaction) the diagonal λ = 1 / 0.3 /
0.1 gives 0.086 / 0.074 / 0.110, and only λ = 0.1 reaches same-size vanilla; three seeds of that
cell against three of vanilla are table C. **Selected: λ_P1 = λ_P2 = 0.1.** The second axis is
exercised once, at tier 1, as λ_P1 = 0.03 / λ_P2 = 0.1 (the user's decision, §5), because table B
says the P1 cost and the P2C gain both scale with λ and the question is whether they separate.
`select_lambda.py --tie` (default 0.004, the same-seed band) is a floor; the seed sd of 0.006 is
the number quoted beside any selection. The same tuning budget is owed to each baseline's own
hyper-parameter (λ_attn / λ_hid for feature-KD, β for DistiLLM-2) and is charged in §8 — run only
if time allows; until then those arms stand at their published defaults, stated.

## Decision before §4 / §5 (user, 2026-09-21) ✅

The paper's thesis is that a mechanism-distilled student is *significantly* better on the
mechanism than a vanilla-distilled one, with the downstream task at least held. Against that bar
the pilot evidence (§2.3) was put to the user with three options — proceed as planned; one more
pilot cell to remove the P1 cost first; or reframe the contribution around the characterisation
and the measured negatives (the options as written: LOGBOOK 2026-09-21 archive). **Decision:
proceed to §4–§5 with the selected arm (A), and fold the P1 question into the tier-1 batch as one
extra cell, λ_P1 = 0.03 / λ_P2 = 0.1 (B).** Nothing below this line had been started before that
decision.

## 4. Learning curve (Vanilla vs Mech, Qwen3-4B, 1 seed) ✅ measured 2026-09-21

**Design.** 100 / 250 / 500 train notes, every point evaluated on the identical 150 test notes, one
seed (seed 0; the 500-note points are the tier-1 s0 rows). It was to decide two things: whether the
Mech − vanilla margin is still rising at 500 (→ extend the corpus to 1,000) and at which size the
ablations run (the smallest size where Mech − vanilla exceeds the seed spread). The 100-note points are
the pilot's checkpoints evaluated on test (no retraining; §0.1(9) satisfied); the 250-note points were
trained on AICR (1006924 → 1006925, 1006926 → 1006927); the 100-note evaluations ran on AICR (1010382,
1010391). Every number from the eval dirs via `pilot_compare.py`.

**Result (150 test notes, seed 0, vanilla / Mech λ = 0.1):**

| train notes | micro-F1 | valid | PSP@15 | LAS | M1 P1 | M1 P2 | **M1 P2C** | paired per note (task; P2C) |
|---|---|---|---|---|---|---|---|---|
| 0 (base) | 0.104 | 0.99 | 0.074 | 0.093 | 0.813 | 0.660 | 0.759 | — |
| 100 | 0.114 / 0.104 | 0.95 / 0.86 | 0.078 / 0.071 | 0.139 / 0.119 | 0.846 / 0.841 | 0.682 / 0.679 | 0.757 / **0.774** | 58 / 59, p 1.0; P2C 102 / 21, p < 1e-4, +0.024 |
| 250 | 0.119 / **0.132** | 0.91 / 0.91 | 0.084 / 0.090 | 0.151 / 0.157 | 0.856 / 0.854 | 0.704 / 0.708 | 0.768 / **0.793** | 67 / 54, p 0.28, +0.011; P2C 111 / 15, p < 1e-4, +0.032 |
| 500 | **0.193** / 0.151 | 0.85 / 0.91 | 0.143 / 0.114 | 0.271 / 0.201 | 0.888 / 0.857 | 0.746 / 0.712 | 0.794 / **0.802** | 3 seeds: p 0.001, −0.038; P2C 3 seeds: p < 1e-4, +0.012 |

**Reading.** The arms tie on the task at 100 and 250 notes and separate at 500, where vanilla gains
+0.068 from 250 → 500 and Mech +0.018: the mechanism terms act as a brake on task learning once CoT
distillation has enough data to pull ahead. Mech leads on the supervised readout, M1 P2C, at every size
(+0.024 / +0.032 / +0.012, all p < 1e-4), by the most at 250 and by the least at 500, where vanilla
reaches 0.79 on its own. Validity is vanilla's at 100 (0.95 vs 0.86), level at 250 (0.91 both) and Mech's at
500 (0.91 vs 0.85). **Both decisions the
curve was to make are made:** the Mech − vanilla margin is negative and widening at 500, so the corpus
is not extended to 1,000; and there is no size at which Mech beats vanilla on the task by more than the
seed spread, so if §7 runs, its size is set by cost alone (the cuts' 100–250 band; 250 is where the P2C
margin is largest).

## 5. Mech tier 1 — the main-table rows ✅ measured 2026-09-21

| student | arm | seeds | trained on | eval |
|---|---|---|---|---|
| Qwen3-4B | Mech, λ_P1 = λ_P2 = 0.1 | 3 | Explorer `multigpu` <node>, 10476352 / 54 / 56, 6 h 50 m each (3.3 min/step, three jobs on one node) | Explorer 10476353 / 55, 10484935 |
| Qwen3-4B | Mech, λ_P1 = 0.03 / λ_P2 = 0.1 (the P1 question, decision B) | 1 | Lambda GH200, 8 h 40 m | Explorer 10486279 |
| Qwen3-4B | Mech, λ = 0.1, seed 2 — same-seed replicate on other hardware | (1) | Lambda GH200, 8 h 44 m | Explorer 10486280 |
| SmolLM3-3B | Mech, λ = 0.1 (token-mode events; cross-tokenizer path) | 1 | AICR `rtx-devel` 1006922, 4 h 20 m over the 2-task resume array (2.1 min/step) | AICR 1006923 |

All arms: 493 train notes (the 7 with invalid teacher traces excluded, as in DT-000), 2 epochs, global
batch 8, lr 1e-5, bf16 master weights, `--terms attn,inter --write-norm znote`, evaluated with the DT-000
protocol on the 150 test notes (teacher's sampling, 16,384 cap, YaRN ×2 for Qwen3-4B; M1 and LAS on
every row). Peak 52 GiB. The first submissions carried the write term by a launcher default and were
cancelled at step 20 and resubmitted (LOGBOOK 00:05); the racing copies on Runpod and two Lambda H100s
were released once Explorer's proved (LOGBOOK 01:15, 02:05); routing rules are §8.

**Result (150 test notes; every number from the eval dirs via `pilot_compare.py`; the walkthrough's
§5.3 table is regenerated by `read_dt.py --markdown` over `artifacts/DT-001/eval_main/`, which links the
DT-000 baseline rows and these Mech rows into one directory):**

| Qwen3-4B, 500 train notes | base | feature-KD (3 seeds) | vanilla (3 seeds) | **Mech λ = 0.1 (3 seeds)** | Mech − vanilla, seed-matched, paired |
|---|---|---|---|---|---|
| micro-F1 | 0.104 | 0.153 ± 0.010 | **0.187 ± 0.007** | 0.151 / 0.147 / 0.150 = **0.149 ± 0.002** | lower on 234, higher on 167 of 450 pairs, **p 0.001**, −0.034; on completed answers −0.054, p < 1e-4 |
| valid / hit-cap | 0.99 / 0.01 | 0.75 / 0.25 | 0.79–0.85 / 0.15–0.21 | **0.89–0.91 / 0.09–0.11** | — |
| PSP@15 | 0.074 | 0.096–0.112 | **0.133–0.143** | 0.104–0.114 | — |
| LAS | 0.093 | 0.194–0.227 | **0.264–0.271** | 0.185–0.201 | — |
| M1 P1 | 0.813 | 0.871–0.874 | **0.887–0.888** | 0.857–0.859 | −0.033 (lower on 303 / 37 of 441), p < 1e-4 |
| M1 P2 | 0.660 | 0.724–0.727 | **0.745–0.746** | 0.712–0.715 | −0.036 (385 / 30), p < 1e-4 |
| **M1 P2C** | 0.759 | 0.768–0.773 | 0.790–0.794 | **0.802–0.804** | **+0.012 (higher on 241 / 137), p < 1e-4**; vs feature-KD +0.037 (327 / 70) |

**Reading.** The objective does the one thing it supervises: Mech has the highest contrastive
recovery of any arm, seed-stable to the third decimal and significantly above vanilla and feature-KD.
It pays for it on every unsupervised readout — P1 and P2 below even feature-KD, task micro-F1 and LAS at
feature-KD's level, 0.034 below vanilla — and its higher validity does not compensate. The learning
curve (§4) shows the task gap opening between 250 and 500 notes: vanilla gains +0.068 there, Mech +0.018;
at 500 notes vanilla reaches P2C 0.79 on its own, so the mechanism margin shrinks from the pilot's +0.03 to
+0.012. The pre-registered mechanism claim ("Mech's student carries the near-miss mechanism better than
vanilla's") is **supported on M1 P2C at tier 1**; the task-held premise of the 2026-09-21 stock-take is
**not**. `SmolLM3-3B__mech__s0`: 0.060 micro-F1, valid 0.32 (vanilla 0.148 / 0.59; feature-KD 0.062 /
0.36) — the cross-tokenizer interaction term's flat offset doubles the effective λ (LOGBOOK 05:35).

**The two extra cells (one seed each):**
- **λ_P1 = 0.03 / λ_P2 = 0.1 (decision B):** micro-F1 **0.152**, valid 0.89, PSP@15 0.108, macro-F1 0.057 —
  indistinguishable from λ_P1 = 0.1's 0.151 (paired 57 / 63, p 0.65) and 0.041 below vanilla (46 / 87,
  p 0.0005). **Lowering the P1 weight three-fold buys back none of the task cost**, so the cost sits with
  the P2 term — the phase the mechanism claim rests on. M1 0.860 / 0.714 / 0.804 and LAS 0.187: identical to
  λ_P1 = 0.1 within noise on every phase (paired 25 / 14, 56 / 46, 43 / 34, all n.s.) — the P1 term at these
  weights does not move P1 recovery either.
- **Same-seed cross-hardware replicate** (`Qwen3-4B__mech__s2_gh200` vs Explorer's `mech__s2`): 0.155 vs
  0.150, paired 60 / 64, p 0.79 — **the one-seed noise band at tier-1 size is ≈ 0.005**, as at pilot size,
  so the 0.038 gap to vanilla is ≈ 8× noise. M1 0.858 / 0.715 / 0.802 vs 0.859 / 0.715 / 0.804 (P2C paired
  24 / 47 / 76 tied, −0.003, p 0.009 — the M1 noise floor is ≈ 0.003 on P2C, so the +0.012 Mech − vanilla
  gap is ≈ 4× it); LAS 0.167 vs 0.185 (LAS's one-seed noise ≈ 0.02). Enters no mean.

**The SmolLM3-3B row: one more cell, and a negative in both forms of the objective.** The tier-1 row
(0.060, valid 0.32) is not undertrained — vanilla reaches 0.148 in the same two epochs — and its failure
is feature-KD's over-generation (68% cap hits) with M1 P2 / P2C *below* vanilla's (0.538 / 0.741 vs 0.592 /
0.789), where on Qwen3-4B the objective wins P2C at every size. The suspected cause was the interaction
term: `m · c` is matched as a scalar and `c` is in each model's own vocabulary units, so across
tokenizers the target carries an offset the student cannot remove (SmolLM3's P2 interaction loss sat at
≈ 1.5 for the whole run; Qwen's fell 0.88 → 0.65). Rather than train longer, which would amplify that
gradient and would require re-running every SmolLM3 baseline to stay apples-to-apples, the test was one
run at the same two epochs with the attention term only — the tokenizer-invariant form of the objective
(`SmolLM3-3B__mech_attn__s0`, `--terms attn`, λ = 0.1; AICR 1014030 → 1014031, 2026-09-21).

| SmolLM3-3B, 150 test notes | base | feature-KD | vanilla | Mech, both terms | Mech, attention only |
|---|---|---|---|---|---|
| micro-F1 | 0.003 | 0.062 | **0.148** | 0.060 | 0.036 |
| valid / hit-cap | 0.15 / 0.85 | 0.36 / 0.64 | 0.59 / 0.41 | 0.32 / 0.68 | 0.30 / 0.70 |
| codes per note | 0.6 | 2.2 | 4.9 | 2.1 | 1.7 |
| micro-F1 on completed answers | 0.021 | 0.151 | 0.225 | 0.157 | 0.104 |
| M1 P1 / P2 / P2C | 0.731 / 0.379 / 0.721 | 0.861 / 0.560 / 0.746 | **0.880 / 0.592 / 0.789** | 0.845 / 0.538 / 0.741 | 0.844 / 0.535 / 0.736 |
| LAS | −0.019 | 0.117 | **0.237** | 0.081 | 0.082 |

Removing the interaction term changes nothing: the cap-hit rate is the same, the task is no better
(paired vs the both-terms row 25 / 32, p 0.43; vs vanilla 18 / 75, p < 1e-4), and M1 is identical to the
third decimal (paired P1 9 / 9, P2 47 / 60, P2C 34 / 67). The offset was real in the loss but is not the
cause. The attention term alone reproduces the failure while training well by its own measure (P2
attention 0.99 → 0.24, P1 0.75 → 0.49). What survives is the reading the Qwen learning curve gives in
milder form: the SmolLM3 base runs to the cap on 85% of notes and vanilla CoT distillation is what teaches
it to stop (valid 0.15 → 0.59, 4.9 codes per note). Part of Mech's looping is the bf16 training's: vanilla trained at
Mech's precision (§7.6) also runs to the cap on 62% of notes (valid 0.380, against Mech's 0.297 and fp32 vanilla's
0.547), so the attention term is not shown to cause it. **The cross-family row is
reported as a negative in both forms.** The one lever not tried is λ itself (0.03 or 0.01, attention only),
which the Qwen dose-response says moves the arm toward vanilla; a third ≈ 4 h cell, for the user to weigh
against reporting the row as it stands.

**Where §5 leaves the claim, and what §6 did with it.** Tier 1 fixed the task result and left the mechanism
claim resting on a single number — M1 P2C, measured at the teacher's heads and events, the ones the loss
matched. That is the circularity objection in its sharpest form, and no amount of further training at this
size answers it: the question is not whether a lighter λ recovers some task score, it is whether anything of
the teacher's mechanism is in the student at all. §6 therefore went ahead on these checkpoints, on all 150 test
notes, reading each arm on the heads its own causal attribution ranks. **It answers the objection in the
affirmative** — the P2C advantage survives at +0.011 pooled over three seed pairs on the students' own heads —
**and it relocates the claim**: the controls show the teacher's event *positions* carry the transfer and its
head identities do not, and the size of the gain tracks how much of the mechanism the base student was missing
(§6.1, §6.2). The alternatives weighed at the time — a lighter λ_P2 first, or reframing around the
characterisation without §6 — are archived in LOGBOOK 2026-09-21 12:20 and 2026-09-22 00:30; both are moot now
that the causal reads exist. **The SmolLM3-3B row stands as reported here, a negative in both forms of the
objective**, and §6.2 gives it its counterpart: on that student the mechanism the base lacks *is* installed,
by the largest margin in the campaign. A third cell at λ = 0.03 / 0.01 attention-only would say whether the task
cost can be bought down as well; it is not needed for any claim the paper now makes, and remains open.

The rows are read into `WALKTHROUGH/DISTILLATION.md` §5.3 by regenerating the tables (`read_dt.py
--markdown --reference vanilla --teacher-f1 0.227` over `eval_main/`; the exact command is in the
walkthrough's §7 — never transcribed): paired bootstrap CI and Wilcoxon of Mech vs vanilla and vs
feature-KD on identical notes, gap-to-teacher recovered. The headline is made on the external tier
(micro-F1, PSP@15, tail macro-F1); fidelity (PPL, BLEU-4, LAS) and M1 are reported beside it. Rank
inversions are left standing.

## 6. Mechanism recovery — M2, M3, M4, M5 on each arm's own heads, all 150 test notes ✅ measured 2026-09-22/23

**What this section had to settle.** Tier 1 (§5) left the mechanism claim resting on one number: M1 P2C, measured
at the teacher's heads and events — the same heads and events the loss matched. Three questions follow, and §6
answers all three on the *student's own* causally ranked heads (HD-S on the trained checkpoint, 100 val traces),
read on the 150 test notes, with the knock-in that DT-000 could only afford on 20: (i) is the P2C gain mechanism
transfer or margin-matching on the supervised target — the circularity objection; (ii) does it need *these* heads
and *these* positions, or would any sparse attention supervision do — the RandHeads / RandPos controls; (iii)
does the picture hold on the cross-family student, where the task row is a negative.

**Protocol.** M4 knock-in and necessity at each arm's own global top-8 / top-40 against a count-matched random
set, paired per note within a seed and pooled over seed pairs (the tier-1 convention); M2 region lift and M3
loop-back on the same 150 notes at P1 and P2C; M5 locus on the pre-registered three (base / vanilla / Mech).
Pass 2 runs **without pass 1** (`--no-attr`, gated below) at bins k = 8 / 40 — the bins the table reads. Outputs in
`artifacts/M6-<arm>/`, kept apart from DT-000's 20-note `M4-<arm>/`. Tables: `read_m4.py --prefix M6-`,
`read_mech.py --prefix M6- --paired`, `m4_paired.py`, `read_shares.py`; runners `slurm/dt001_s6_arm.sbatch`
(cluster) and `slurm/lambda_dt001_chain.sh` (rented box).

**The `--no-attr` gate (05:25, `M4na-Qwen3-4B__vanilla__s0/GATE.log`).** Pass 1 gives pass 2 the note list, an
events guard, and the attribution behind the `local` configs and the exact refinement — none of which the M4
table reads. Re-running DT-000's 20-note vanilla s0 cell without pass 1 reproduces every reported cell: P1 ki@8 /
ki@40 0.758 / 0.932 vs 0.757 / 0.931, P2 0.260 / 0.746 vs 0.257 / 0.751, P2C 0.522 / 0.881 vs 0.535 / 0.873,
random floors within 0.005; largest global-or-random difference 0.014 (P2C ki@8, the noisiest cell at 20 notes).
Raw per-event margins differ by a median 0.045 nats, but so does the *unpatched* clean margin between the two runs
(DT-000's cell ran on a GH200, the gate on an H100) — that is the forward pass's own cross-hardware floor, not the
mode's. ≈ 28 GPU-h saved; the "empty pass-1 dir → 0 notes → success-looking readout" trap goes with pass 1.

### 6.1 Qwen3-4B — the decisive comparison, and what the controls do to it

All cells: M4 ki@40 on the arm's own top-40, 150 test notes, **median over notes** (what `read_m4.py` prints;
the paired tests below are on the per-note values), random floor in brackets. Task micro-F1 from §5. "HD pool" is
the student-side head set the objective supervises — the base student's own causal ranking (HD-S), whose attention
at the teacher's HD-002 events is matched to the teacher's; RandHeads keeps the pool's weight profile on random heads.

| arm | supervises | P1 | P2 | **P2C** | M2 P2C lift (rand) | prefix share at P2C | task |
|---|---|---|---|---|---|---|---|
| teacher HD-002 (100 val notes) | — | 0.915 | 0.821 | 0.847 | 3.38 (1.95) | 0.260 | 0.227 |
| base | nothing | 0.946 (0.043) | 0.815 | 0.788 (0.030) | 2.56 (1.17) | 0.185 | 0.104 |
| vanilla s0 / s1 / s2 | CoT only | 0.945 / 0.948 / 0.943 | 0.749 / 0.763 / 0.664 | 0.840 / 0.848 / 0.891 | 3.23 / 3.30 / 3.81 | 0.196 / 0.193 | **0.187** |
| feature-KD s0 | all heads, all positions | 0.962 | 0.888 | 0.844 (0.048) | 3.05 (1.57) | 0.228 | 0.153 |
| **Mech s0 / s1 / s2** | HD pool, teacher events | 0.956 / 0.955 / 0.958 | 0.736 / 0.736 / 0.734 | **0.873 / 0.870 / 0.874** | 3.65 / 3.67 / 3.57 | 0.264 / 0.265 / 0.277 | 0.149 |
| **RandHeads** | *random* heads, teacher events | 0.958 | **0.880** | **0.869** (0.032) | 3.66 (2.21) | 0.290 | 0.133 |
| **RandPos** | HD pool, *random* positions | 0.907 | 0.771 | **0.631** (0.042) | 2.93 (1.45) | **0.076** | 0.129 |

**Seed-matched and pooled (450 note-pairs), Mech − vanilla:** P1 **+0.011** (319 / 131, p 4 × 10⁻¹⁹),
P2 **+0.011** (254 / 196, p 0.007), P2C **+0.011** (250 / 200, p 0.02) — re-read 2026-09-24 with `m4_paired.py
--pooled` on both clusters (identical); the earlier +0.012 / 317 / 249 / 251 were from an earlier state of the cells. On M2 (own top-16 heads, per-note lifts):
P1 **+0.170** (348 / 102, p 2 × 10⁻³²), P2C **+0.113** (273 / 177, p 7 × 10⁻⁶).

**Against the controls, per note:** Mech − RandPos at P2C **+0.223 to +0.228** on 136–138 of 150 notes
(p < 10⁻²⁶) in every seed; RandPos − vanilla **−0.199** (13 / 137) — *below the untrained base*.
Mech − RandHeads at P2C: **no difference** (70 / 80, 73 / 77, 79 / 71; p 0.46, 0.81, 0.57), and at P2 RandHeads
beats every Mech seed on **150 of 150** notes. RandHeads − vanilla at P2C +0.021 (99 / 51, p 10⁻⁴) — the same
advantage Mech has.

**Three findings, in the order they bear on the paper.**

1. **The circularity objection is answered.** Tier 1 measured M1 P2C +0.012 on the *supervised* heads and events;
   §6 measures +0.011 on the heads each student's own causal attribution ranked, by knock-in into a donor note's
   context, and +0.113 on what those heads read. Same size, same direction, no reference to the training target.
   The gain is a property of the student's circuit, not of the scoring set.
2. **It is the positions, not the heads.** This is the 2 × 2 the controls were built for, and it comes out
   asymmetric. Supervising *random* heads at the teacher's decision events reproduces Mech's P2C recovery exactly
   and exceeds it at P2; supervising the student's own top-ranked heads (the HD pool) at random positions destroys
   the near-miss circuit,
   dropping P2C recovery 0.23 below Mech and 0.16 below the undistilled base, and cutting the prefix-reading share
   to 0.076 against the base's 0.185. **The event locations carry the transfer; head identity contributes nothing
   measurable on this student.** On SmolLM3-3B, where the mechanism must be installed, head identity does matter
   (§6.2) — so the pre-registered claim that the heads-and-positions *pair* matters holds where there is something
   to install, and its positions half holds on both students.
3. **The gain tracks what the base is missing (§6.2).** Qwen3-4B's base already restores 0.788 at P2C, 93% of the
   teacher's own 0.847, so Mech adds +0.011. SmolLM3-3B's base restores 0.416 and Mech reaches 0.789.

**Seed stability, reported as its own result.** Mech's three seeds land within 0.004 on every phase (P2C
0.873 / 0.870 / 0.874); vanilla's spread 0.051 at P2C and **0.099** at P2, and the read side shows the same band
(+0.249 between vanilla seeds at P2C, 112 / 150). A single-seed Mech-vs-vanilla comparison on Qwen is therefore
uninterpretable — vanilla s2 beats Mech at P2C and loses to it at P2 on 144 of 150 notes — which is why every
comparison here is seed-matched and pooled. The mechanism objective pins down how strongly the student's own circuit
restores the decision; *which* heads carry it is seed-stable under CoT-KD as well (own top-40 overlap at P2C
36–38 / 40 between vanilla seed pairs, 39 / 40 between Mech seed pairs).

### 6.2 SmolLM3-3B — where the mechanism is absent it is installed, and which heads are supervised sets how much

The cross-family student is the test §6.1 cannot give: its base is causally near-absent on the near-miss decision
(P2C 0.416 against a 0.107 floor), so there is something to install. It carries the full 2 × 2 and a second Mech
seed, all at tier-1 size with the `dt001_grid.sh` SmolLM3 recipe (§6.4).

| arm | supervises | P1 | P2 | **P2C** | M2 P2C lift (rand) | prefix share at P2C | task |
|---|---|---|---|---|---|---|---|
| base | nothing | 0.985 (0.134) | 0.809 | 0.416 (0.107) | 3.57 (1.51) | 0.121 | 0.003 |
| vanilla s0 / s1 | CoT only | 0.975 / 0.978 | 0.735 / 0.714 | 0.541 / 0.523 (0.105 / 0.098) | 3.75 / 3.87 (1.64 / 1.34) | 0.165 / 0.180 | **0.148 / 0.113** |
| feature-KD | all heads, all positions | 0.988 | 0.933 | 0.628 (0.099) | 2.74 (1.37) | 0.097 | 0.062 |
| **Mech s0 / s1** | HD pool, teacher events | 1.004 / 1.006 | 0.866 / 0.868 | **0.789 / 0.774** (0.121 / 0.127) | 2.65 / 2.65 | 0.439 / 0.441 | 0.060 / 0.042 |
| **RandHeads** | *random* heads, teacher events | 0.999 | 0.725 | **0.585** (0.116) | 3.93 (2.01) | 0.284 | 0.061 |
| **RandPos** | HD pool, *random* positions | 0.993 | **0.891** | **0.304** (0.095) | 2.52 (1.36) | **0.050** | 0.063 |

**Mech installs the mechanism, on both seeds, against both vanilla seeds.** Paired per note at P2C, Mech s0 / s1 −
vanilla s0 **+0.238 / +0.225**, each on **129 / 150** (p ≈ 4 × 10⁻²⁰), and − vanilla s1 +0.245 / +0.267 (134 / 128 of
150); seed-matched and pooled over the two seed pairs (300 note-pairs) **+0.248** (257 / 43, p 3 × 10⁻³⁸), P2 +0.137,
P1 +0.028. Mech − base +0.35 on 136–138 / 150; feature-KD − vanilla s0 +0.101 on 101 / 150.
At k = 8 Mech and vanilla are indistinguishable (0.23 vs 0.21), so the gain lives in the top-40 set.

**Both halves of the 2 × 2 point the same way here.** *Random positions destroy:* RandPos − base **−0.089**, lower on
94 / 150 (p 0.002) — below the untrained student, as on Qwen — and −0.470 against Mech (139 / 150); its prefix share
collapses to 0.050. *Random heads install only a fraction:* RandHeads − Mech **−0.188 / −0.165** (lower on 123 / 121
of 150, p ≈ 10⁻¹⁵); RandHeads − vanilla +0.070 at P2C (88 / 62, p 0.04) and −0.003 at P2 (p 0.81); − base +0.182. So
where the mechanism must be installed the objective needs the right positions, and which heads it supervises sets how
much is installed; on Qwen, where the base already restores 93% of the teacher, the positions alone reproduce Mech
(§6.1). §7.4 completes the head side: the base's top-8 install 0.671 and its 40 most negatively attributed heads
0.841, and in every arm the carriers after training are the base's own top-ranked heads — the supervised heads are an
injection point, not the carriers. The arms' own rankings say the same from the other side: RandHeads' own top-40 at
P2C shares 34 heads with Mech s0's, RandPos's 29 (Mech s1's 39; vanilla's 31; the base's 32).

**Reproducible on a second student.** Mech s1 reproduces s0 on every instrument: P2C per note indistinguishable
(median Δ +0.001, 76 / 74, p 0.93; P1 / P2 differ by +0.002 / +0.005, detectable and negligible), M2 lift 2.90 / 2.65
vs 2.89 / 2.65 (P1 / P2C), M3 0.025 / 0.017 at both seeds, own top-40 39 / 40 shared with the top six in the same
order. **Against a same-student vanilla band** (vanilla seed 1, run to close this caveat, §6.4): vanilla's two seeds
differ by 0.022 in mean P2C recovery (0.550 / 0.528) where Mech's differ by 0.002 (0.786 / 0.788), but neither pair
separates per note at P2C (vanilla p 0.68, Mech p 0.93); at P2 vanilla's seeds do (−0.021, lower on 94 / 150, p 0.002)
and Mech's barely (+0.005, p 0.03); on the read side vanilla's seeds differ in M2 P2C lift on 139 / 150 notes (+0.141)
where Mech's differ by −0.010. Head identity is seed-stable in both arms (own top-40 at P2C: 39 / 40 shared between
the vanilla seeds, 39 / 40 between Mech's). So on this student CoT-KD alone is steady at P2C per note — unlike
Qwen3-4B, whose vanilla seed pairs differ by up to 0.05 — and Mech's reproducibility shows in magnitude, at P2 and on
the read side.

**Task.** Every attention-supervising arm scores at feature-KD's level (0.042–0.063 against vanilla's 0.148 / 0.113 —
two vanilla seeds, 0.130 ± 0.025; Mech − vanilla −0.071 over both, p 1.2 × 10⁻¹²), and
RandHeads and RandPos do not differ from Mech on the task (paired +0.008 / +0.009, p 0.40 / 0.44): the task cost is
the objective's, wherever it points; the mechanism gain is Mech's alone. Both feature-matching methods install more
P2C mechanism than CoT-KD here while scoring far below it — on this student causal recovery and task quality come
apart, which DT-000's 20-note reading (vanilla 0.685 > feature-KD 0.677) had the wrong way round.

**The read side on this student follows the supervision target, not the mechanism.** The pre-registered M2 at P2C is
lower for Mech than vanilla (2.65 vs 3.75, lower on 149 / 150), RandPos's is the same as Mech's (2.52; paired −0.09)
and RandHeads' sits at vanilla's (3.93): M2 separates the arms that supervise the HD pool from those that do not, and
Mech and RandPos share it while their P2C recovery is 0.789 vs 0.304. The **prefix share** does follow recovery, on
both students — here RandPos 0.050 < base 0.121 < vanilla 0.165 < RandHeads 0.284 < Mech 0.44, the order of their
P2C knock-in; on Qwen RandPos's 0.076 is likewise the floor. M3's loop-back is not transferred (0.025 vs the
teacher's 0.054). All are reported.

### 6.3 The non-discriminators, stated as such

**M3 (near-miss loop-back)** is flat across all eight Qwen arms (0.066–0.081; L24H21 carries it everywhere at
0.23–0.26) and falls with distillation on SmolLM3 — as §0.1(1) recorded at 20 notes and 150 notes confirm.
**M4 at P1** is saturated: every arm restores 0.90–1.00 against floors of 0.03–0.15, the base included.
**M5 (locus)**, the pre-registered three-way, does not discriminate either:

| M5, Qwen3-4B | notes | median [p10, p90] | at q / window / inherited |
|---|---|---|---|
| teacher HD-002 | 100 | 9 [2, 60] | 0.01 / 0.27 / 0.35 |
| base | 150 | 8 [1, 47] | 0.03 / 0.29 / 0.28 |
| vanilla s0 | 150 | 7 [1, 48] | 0.02 / 0.25 / 0.25 |
| Mech s0 | 150 | 7 [1, 39] | 0.02 / 0.24 / 0.21 |

Every student decides the chapter 7–8 tokens before the letter against the teacher's 9, and distillation moves the
median by one token. Mech's tail is tighter (p90 39 vs 47) and it inherits the region from an earlier code least
often (0.21 vs 0.28) — descriptive, one seed, consistent with the tighter circuit the knock-in shows, not a
discriminator. **M2 on SmolLM3-3B** tracks which heads are supervised, not recovery (§6.2: Mech and RandPos share a
P2C lift of 2.65 / 2.52 at recovery 0.789 / 0.304). **DT-001's discriminating readout is M4 at P2C on both students;
across §6's arms M2 agrees with it on Qwen and the prefix share on both, but across the §7 ablations neither does
(§7.3); M3, M4-P1 and M5 are shared properties.**

### 6.4 What ran, what it cost

14 arms × (HD-S where missing → M4 at 150 → M2/M3), M5 on three, on four rented Lambda H100 PCIe boxes
(2026-09-22 00:00–01:00 UTC, all terminated), Explorer `gpu`/`multigpu` and AICR
`rtx-devel`/`rtx-batch`, every arm raced on two or three machines and the losers cancelled once a winner finished.
Measured per note per lane (3 lanes per GPU): pass 2 at five bins 9.3–10.2 min on an H100 PCIe, at two bins
4.6–4.9 (H200 3.3–3.6; RTX 1.9 for SmolLM3); HD-S on a *trained* Qwen checkpoint 7–7.5 min (≈ 4.1 h per arm), not
the base students' 2.1; locus ≈ 8 min per note, and it OOMs a third lane on an 80 GB card (`M5_LANES`, default 2).
The controls were trained at tier-1 size first (493 notes, 2 epochs, λ = 0.1, AICR 3 h 48 m each): RandHeads
micro-F1 0.133, RandPos 0.129, against Mech's 0.149 and vanilla's 0.187 — all three mechanism arms pay a similar
task cost. Every `M6-*` and `HD-S-*` directory is on both clusters, verified by file count and bytes. Full record:
LOGBOOK 2026-09-22 00:30 → 2026-09-23.

**The SmolLM3-3B block (2026-09-23 04:00–17:00 UTC).** Three runs at tier-1 size (493 notes, 2 epochs, λ = 0.1,
`--kl-mode uld --yarn-factor 1.0 --terms attn,inter --write-norm znote --probe-mode answer`), launched on three
Lambda GH200s with racing copies on AICR `rtx-devel`. The AICR copies won Mech s1 and RandHeads (3 h 46 m + a 20 min
resume each); RandPos trained on a GH200 (5.7 h) and was pulled GH200 → Explorer → AICR, verified. Evaluations on `rtx-devel`; own-heads chains on `rtx-devel` (Mech s1, RandHeads) and `b200-devel`
(RandPos, whose HD-S lanes grew in host memory on the B200 node to 100.6 GB against a 96 GB request — killed, resumed
per note with nothing lost; the same code holds 5–11 GB on `rtx-devel`, cause not diagnosed).

**SmolLM3-3B vanilla seed 1 (2026-09-23 18:25 → 2026-09-24 00:50 UTC; closes §6.5 finding (3)'s caveat).** Seed 0's
recipe read from its dumped config (arm vanilla, ULD, YaRN 1.0, **no `--thinking`, fp32 master weights**, 2 epochs, 493
notes; its evaluation 858546 passed no thinking flag either — for this model the flag is nominal: without it the chat
template's default applies, which renders the identical thinking-mode prompt, verified 2026-09-24, §7.6), written under `DT-001/runs` and `DT-001/eval` so DT-000's
frozen directories are untouched. On a Runpod RTX PRO 6000 (US-NC-1; a first pod, in Iceland, staged at ≈ 0 MB/s and
was replaced): trained 18:39–20:12 (peak 66.7 GiB; micro-F1 0.113 against seed 0's 0.148, M1 identical to the third
decimal), evaluated 20:12–21:23, own-heads chain (HD-S → M4 at 150 → M2 / M3) 21:23–00:50. Checkpoint, evaluation and
cell pulled to both clusters and verified; pod terminated.

### 6.5 The paper's story, in a nutshell (agreed 2026-09-23; restated 17:00 after the SmolLM3 block; ✅ closed 18:25; cross-references written 2026-09-24 — finding (3) 01:00, findings (1), (2) and (5) 01:50; finding (2) restated 04:55 after tier A′, its ordering revised 16:10 after bottom-40 seed 1; §7.6's task answer 21:30 — branch A; its own-heads reads pending)

What the paper rests on after §6, in the order it should be argued. Each line names the number it stands on
and the caveat that must travel with it. The SmolLM3 block (§6.2) confirmed the destructive half of the first
agreed finding, **withdrew its "heads add nothing" half as a general statement**, and extended the other two to a
second student; findings (1) and (2) below are the agreed ones restated accordingly. §7's tier A′ then restated
finding (2) once more (user, 2026-09-24): the heads the objective supervises are an injection point, not the carriers.

**Primary findings**

1. **The teacher's decision positions are necessary — on both students.** The supervised heads at random positions
   push causal recovery of the near-miss decision *below the undistilled base*: Qwen3-4B RandPos P2C 0.631 vs base
   0.788 (lower than every Mech seed on 136–138 of 150); SmolLM3-3B 0.304 vs base 0.416 (lower on 94 of 150,
   p 0.002; below Mech on 139). The prefix-reading share collapses with it (0.076 / 0.050). This is the line of the
   2 × 2 that holds identically on both students, and it is what licenses "the transfer is located at the teacher's
   decision events". **§7 tier A makes it precise:** what destroys the mechanism is the student's *own causally
   ranked* heads pointed at the wrong positions — random heads at random positions are inert (Qwen3-4B RandBoth P2C
   0.863 = Mech, no paired difference against any Mech seed, inside vanilla's band; §7.3). *Caveat:* one seed per
   control.
2. **Where the mechanism is absent the objective installs it — into the student's own top-ranked heads, whichever
   heads it supervises; where it is present, random heads at the teacher's positions reproduce the gain.** SmolLM3-3B
   base P2C 0.416 → Mech **0.789 / 0.774** (two seeds, +0.238 / +0.225 over vanilla seed 0, each on 129 of 150, p ≈ 4 ×
   10⁻²⁰). Which heads receive the supervision, and how many, set how much is installed (§7.4): the base's 40 most
   *negatively* attributed heads — those whose contribution opposes the decision — **0.841 / 0.835** on two seeds
   (seed 0 above both Mech seeds per note, +0.034 / +0.070; seed 1 level with them, +0.010 / +0.026), its top-40 0.789
   / 0.774, its top-8 **0.671** (−0.085 / −0.089), 40 random heads **0.585** (+0.07 over vanilla at P2C, none at P2).
   But the supervised heads are an injection point, not the carriers: in every arm, on both students, the causal
   carriers after training are the base's own top-ranked heads (the bottom-40 arm's own top-40 at P2C holds 1 of its
   40 supervised heads and 30 of the base's top-40 — seed 1: 0 and 31 — Mech's holds 32; on Qwen3-4B 0 and 32 against
   Mech's 31). Qwen3-4B base 0.788 (93% of the teacher) → Mech +0.011 pooled; there the pool size does not matter and
   random heads equal the top ones (k = 8 0.881, k = 100 0.875, RandHeads 0.869), but the most negatively attributed
   heads damage the circuit (bottom-40 0.717, below the base on 113 of 150). So the base's top-40 is the robust target
   — within noise of the best pool on Qwen3-4B and level with the opposing heads on SmolLM3-3B, whereas the opposing
   heads are among the best pools on one student and the worst on the other — while the gain itself lands in the
   student's natural top heads. *Caveats:* the controls and k = 8 are one seed each, bottom-40 two on SmolLM3 (its
   seeds differ at P2C by 0.023, p 0.004, where Mech's do not); feature-KD also installs some (0.628 on SmolLM3), so
   the claim is "event-local supervision installs the most, into the student's own top-ranked heads"; the gain *over
   vanilla* is measured against fp32 vanilla (+0.248) and, on SmolLM3-3B, against the precision-matched vanilla too:
   +0.317, 130 / 150 notes (§7.6, 23:10) — against the untrained base it is +0.35.
3. **The mechanism objective makes the strength of the recovered circuit reproducible — and it is Mech's heads that
   do it.** Qwen: Mech's three seeds within 0.004 at every phase (P2C 0.873 / 0.870 / 0.874) against vanilla's 0.05 at
   P2C and 0.10 at P2. SmolLM3 (two seeds per arm): Mech's seeds agree to 0.002 in mean P2C recovery (0.786 / 0.788)
   against vanilla's 0.022 (0.550 / 0.528); at P2 vanilla's seeds separate per note (−0.021, 94 / 150, p 0.002) and
   Mech's barely (+0.005); on the read side vanilla's seeds differ in M2 P2C lift on 139 of 150 notes (+0.141), Mech's
   by −0.010. *Which* heads a student uses is seed-stable under CoT-KD too (own top-40 overlap at P2C 36–38 / 40
   between Qwen's vanilla seeds, 39 / 40 between SmolLM3's; 39 / 40 between Mech seeds), so the reproducibility is of
   recovery magnitude and read-side pattern, not of head identity. It is not a property of position supervision as
   such (§7 tier C): RandHeads' two Qwen seeds differ (P2C −0.033, lower on 111 / 150; P2 −0.089, 147 / 150) where
   Mech's are identical (+0.000, 75 / 75). *Caveat:* on SmolLM3 CoT-KD alone is steady at P2C per note (neither seed
   pair separates there: vanilla p 0.68, Mech p 0.93), so on that student the advantage shows in magnitude, at P2 and
   on the read side rather than as a P2C per-note separation. *Precision caveat:* vanilla's seeds trained fp32 master
   weights and Mech's bf16 (§7.6); tier C's RandHeads seeds, bf16 like Mech's, already show that bf16 training alone
   does not make seeds agree, and on SmolLM3 bottom-40's two bf16 seeds differ at P2C (p 0.004) where Mech's do not.
   **The direct test (§7.6, 2026-09-25):** the three bf16 vanilla seeds spread 0.013 at P2C (0.834 / 0.835 / 0.847),
   against fp32 vanilla's 0.052 and Mech's 0.004 — bf16 training narrows the spread by itself, most of the fp32
   contrast — but two of bf16 vanilla's three seed pairs still separate per note (s2 − s0 +0.009, 99 / 51, p 10⁻⁴;
   s2 − s1 +0.007, p 0.04; s1 − s0 +0.000, p 1.0) where no pair of Mech's does. Restated: Mech's recovery is the
   most reproducible of the arms at matched precision, by a smaller margin than against fp32 vanilla.

**The task cost depends on the precision (§7.6: bf16 answered 2026-09-24 21:25; fp32 MISTILL seed 0 2026-09-25 03:24, seeds 1–2 12:06).** Every
event-supervised arm trained bf16 parameters with no fp32 master copy, the vanilla rows fp32 master weights. Vanilla
trained at Mech's precision scores at Mech's level on both students — Qwen3-4B 0.143 ± 0.007 over three seeds against
0.149 ± 0.002, per note −0.007 [−0.019, +0.005]; SmolLM3-3B 0.055 against 0.051, +0.002 [−0.016, +0.019] — and
0.041 / 0.069 below fp32 vanilla; paired and pooled over the three Qwen3-4B seed pairs the task splits 205 / 184
note-pairs (p 0.31) while M1 P2C still favours Mech 348 / 29. At matched precision the arms tie on the task at every
training size (100, 250 notes, §4; 493, §7.6). Across §6–§7 the event-supervised arms span 0.114–0.157 (single seeds)
around bf16 vanilla's 0.143 ± 0.007 (SmolLM3: 0.042–0.063 around 0.055). What the bf16 training itself costs against
fp32 master weights is ≈ 0.04 micro-F1 on Qwen3-4B (≈ 0.07 on SmolLM3-3B) — **for vanilla. Mech does not share it:**
fp32 MISTILL (three seeds) scores 0.165 ± 0.004, +0.010 [−0.005, +0.025] over Mech's bf16 seeds (n.s.), and trails
fp32 vanilla by −0.024 [−0.039, −0.009] (p 0.001) on the task and −0.039 [−0.058, −0.021] on LAS, with its M1 P2C lead
gone (0.779 vs 0.791). So with bf16 weights the objectives tie; with fp32 master weights the mechanism terms cost
≈ 0.02 micro-F1. λ was selected in bf16 (§1–§3) and not re-selected
for fp32. The paper states the task result by precision (user, 2026-09-25).

**Secondary / corollary**

4. **The circularity objection is answered.** The P2C gain measured at the supervised heads (tier 1, M1
   +0.012) reappears at the same size on the students' own causally ranked heads (§6, M4 +0.011 pooled over
   three seed pairs; M2 +0.113). A guarantee about the measurement rather than a finding — but it was the
   reviewers' stated objection, and it is what lets (1)–(3) be said at all.
5. **M3, M4-P1 and M5 do not separate the arms, and M2 does not on SmolLM3** (§6.3): the near-miss loop-back is a
   shared property and falls with distillation on SmolLM3; Phase-1 recovery is at ceiling in every arm including
   the undistilled students; every student decides the chapter 7–8 tokens before the letter, the teacher at 9;
   SmolLM3's M2 follows which heads are supervised. The prefix share follows recovery on both students across §6's
   arms, **but across the §7 ablations neither M2 nor the prefix share does** (Qwen3-4B RandBoth restores 0.863 with an
   M2 lift of 2.69 and a prefix share of 0.139, below the base's 0.185; bottom-40 0.717 with a lift of 3.68; §7.3), so
   M4 at P2C is the readout the claims rest on. Reported as such, because a metric set is evidence only if its
   failures are stated beside its successes.

**Framing to hold onto.** "Mechanistic distillation compromises on the task and does transfer the mechanism" is
revised by §7.6: **mechanistic distillation transfers the mechanism, at no task cost when both objectives train bf16
weights and a small one (≈ 0.03 micro-F1, seed 0) when both keep fp32 master weights** — fp32 lifts vanilla by 0.041
and Mech by 0.008. The transfer is located at the teacher's decision events (the student's own ranked heads at
random positions destroy it on both students); where the student lacks the mechanism it is installed — into the
student's own top-ranked heads, whichever heads receive the supervision, which sets how much; the strength of the
recovered circuit is reproducible across seeds. What does not survive: "head identity never matters" (random heads
suffice only where the mechanism is already present, and even there the most negatively attributed do not), that the
supervised heads become the carriers, any claim that the mechanism ordering follows the task ordering, M2 or the
prefix share as a general proxy for the mechanism, and "MISTILL costs task accuracy" (it is the precision, §7.6).

**Cross-references — written; two pending.** Finding (3) 2026-09-24 01:00 (SmolLM3 vanilla seed 1; §7 tier C);
findings (1), (2) and (5) 01:50 (§7 tier A and its read side); finding (2) restated 04:55 (§7 tier A′) and its
ordering revised 16:10 (bottom-40 seed 1 is level with Mech, not above it); §7.6's task answer 21:30 (the task
paragraph, the framing, the status block). *Pending:* §7.6's own-heads reads (finding (2)'s gain over vanilla at
matched precision; finding (3)'s vanilla side) and fp32 MISTILL (how much of the bf16 cost an fp32 Mech recovers).

## 7. Ablations — each one built to test a line of §6.5 ✅ measured 2026-09-24 (Qwen3-4B tiers A–D 01:30; SmolLM3-3B tier A′ 04:55, bottom-40 seed 1 12:06); ✅ §7.6 precision control (task 2026-09-24 21:25; own-heads reads and fp32 MISTILL three seeds 2026-09-25)

§6.5 replaced the question the ablations were first written for ("which part of the objective helps the task?")
with three findings, each with a named caveat, and §7 was built to close those caveats. **Every arm is read on the
same instruments as §6** — task micro-F1 on the 150 test notes, and M4 P2C knock-in (with M2) on the arm's *own*
ranked heads (HD-S on the trained checkpoint, 100 val traces → M4 at 150 notes, `--no-attr`, bins 8 / 40 → read side).
An ablation read on the task alone would say nothing about the mechanism claim, which is the claim. All arms at
**tier-1 size** (493 notes, 2 epochs, seed 0, λ = 0.1 unless the arm varies it). Reading rule, fixed in advance: an
arm whose P2C effect is inside the Mech seed band and whose task effect is inside the tier-1 noise band is reported
as "no effect", not re-run; every P2C comparison below is paired per note against **each** of Mech's three seeds.
*Operational reading (2026-09-24, applied uniformly):* the seed band itself (0.870–0.874 in medians) is narrower than
the instrument's own spread — the same checkpoint measured on two GPUs differs by 0.006 in median (§7.4) — so the rule
is applied through the paired tests: a difference is read as an effect only when it holds against all three Mech seeds
(p < 0.05 against each).

### 7.1 Design — pre-registered 2026-09-23 04:15, before any result (unchanged)

| tier | arm (Qwen3-4B unless stated) | tests | what §6.5 line it closes | expected if §6.5 holds |
|---|---|---|---|---|
| **A — positions, not heads** | **RandBoth** (random heads, random positions) | the 4th cell of the 2 × 2 | (1): is RandPos's collapse the positions or the combination | ≈ RandPos (P2C < base): random positions destroy regardless of heads |
| A | **Bottom-40 heads at the true events** (HD-001's negative control, promoted from the appendix) | the *worst*-ranked heads at the right positions | (1): "head identity contributes nothing" at its extreme | ≈ Mech / RandHeads at P2C; if it falls, head identity has a floor |
| A | **P2-only** and **P1-only** (phases) | which *events* carry the P2C gain | (1) at event granularity — positions means *decision* positions | P2-only keeps the P2C gain and most of the task cost; P1-only keeps neither |
| **B — the trade-off** | **λ = 0.03 / 0.03**, both terms (user, 2026-09-23: the reported objective at a lighter dose — one knob; the attention-only λ = 0.03 question belongs to SmolLM3 and is lower priority) | dose on the cost side | (1)'s trade-off: can the causal gain survive a lighter dose that costs less task | gain shrinks with the cost (the val dose-response) — or not, which changes the recommendation |
| B | **attention-only** and **interaction-only**, both phases (`--terms attn` / `--terms inter`; see note below) | which term carries the gain, which the cost | (1)'s trade-off; SmolLM3's attention-only cell (§5) says the attention term alone reproduces the failure there | attention carries both; interaction adds the P2C margin |
| **C — reproducibility** | **RandHeads seed 1** | a second control seed | (3): is the seed-stability a property of event-supervision or of Mech's heads | RandHeads s1 within 0.01 of s0 → property of the positions |
| **A′ — heads where the mechanism must be installed** (SmolLM3-3B; added 2026-09-23 15:50, user) | **Bottom-40 heads at the true events** and **k = 8** (top-8 pool), SmolLM3 recipe | which heads and how many, on the student where head identity is live: RandHeads there restores 0.585 at P2C against Mech's 0.789 (§6.2), whereas on Qwen3-4B RandHeads = Mech, so the Qwen head-side cells (bottom-40, k = 8 / 100, RandHeads s1) are expected flat | the restated (1): on a student that lacks the mechanism, the teacher-ranked heads carry most of what is installed | bottom-40 ≤ RandHeads (0.585) at P2C; k = 8 at or near Mech (0.789) if the top of the ranking carries it, between RandHeads and Mech if the pool size does |
| D — sensitivity (if time) | k = 8 / 100; τ × 0.5 / × 2; no-window; symmetric window (a student locus set now exists: `M6-Qwen3-4B__base/head_sets_locus.json`) | pool size, weight temperature, the P1 window's asymmetry | none directly; robustness of the operating point | within seed noise of Mech |

### 7.2 Results — Qwen3-4B, all ten cells (150 test notes; own-heads M4 and M2; task)

M4 ki@40, **median over notes** (random floor in brackets); "vs Mech" is the per-note paired median difference
against Mech s0 / s1 / s2 (`m4_paired.py`; p for the sign test); prefix share = the fraction of the arm's own top P2C
heads' attention on the emitted code's prefix in the trace (`read_shares.py`); task = micro-F1 with the paired
difference against Mech's three seeds, seed-averaged per note (`read_dt.py --compact`). Reference rows from §6.1.

| arm (tier) | supervises | **P2C** (rand) | P2C vs Mech s0 / s1 / s2 (p) | vs base | P2 | M2 P2C lift (rand) | prefix share | task (Δ vs Mech [95% CI]) | against the pre-registration |
|---|---|---|---|---|---|---|---|---|---|
| base | — | 0.788 (0.030) | — | — | 0.815 | 2.56 (1.17) | 0.185 | 0.104 | — |
| vanilla s0 | CoT only | 0.840 (0.035) | — | — | 0.749 | 3.23 (1.46) | 0.196 | 0.187 ± 0.007 (3 seeds) | — |
| Mech s0 / s1 / s2 | HD pool, teacher events | 0.873 / 0.870 / 0.874 | — (s1 − s0 +0.000, 75 / 75) | +0.08 | 0.736 | 3.65 / 3.67 / 3.57 | 0.264 / 0.265 / 0.277 | 0.149 ± 0.002 | — |
| RandHeads s0 (§6) | random heads, teacher events | 0.869 (0.032) | no difference | +0.08 | 0.880 | 3.66 (2.21) | 0.290 | 0.133 | — |
| RandPos (§6) | HD pool, random positions | 0.631 (0.042) | −0.23 | **below** | 0.771 | 2.93 (1.45) | 0.076 | 0.129 | — |
| **RandBoth** (A) | random heads, random positions | **0.863** (0.035) | −0.005 / −0.007 / −0.006 (0.16 / 0.37 / 0.22) | +0.071 (119 / 150) | 0.738 | 2.69 (1.24) | 0.139 | 0.138 (−0.010 [−0.028, +0.007]) | ✗ expected ≈ RandPos (< base); it is = Mech |
| **bottom-40** (A) | the 40 heads ranked last (most negatively attributed), teacher events | **0.717** (0.049) | −0.173 / −0.175 / −0.180 (≤ 10⁻²⁴; 134–136 / 150 lower) | **−0.088 (37 / 113)** | 0.851 | 3.68 (0.80) | 0.146 | **0.114 (−0.036 [−0.054, −0.020])** | ✗ expected ≈ Mech; it falls below base — the pre-registered "floor" branch |
| **P1-only** (A; λ_P2 = 0) | Phase-1 events only | **0.802** (0.033) | −0.057 / −0.055 / −0.062 (≤ 10⁻⁷) | +0.028 (p 0.03) | 0.794 | 3.40 (1.59) | 0.189 | 0.131 (−0.022 [−0.040, −0.001]) | gain lost ✓; cost kept ✗ (expected "neither") |
| **P2-only** (A; λ_P1 = 0) | Phase-2 events only | **0.864** (0.026) | −0.006 / −0.006 / −0.008 (0.0008 / 0.02 / 0.0002) | +0.073 | 0.732 | 3.53 (1.42) | 0.283 | 0.154 (+0.004 [−0.011, +0.020]) | ✓ keeps the cost and ≈ 0.9 of the P2C gain (below every Mech seed by 0.006–0.008) |
| **λ 0.03 / 0.03** (B) | Mech at a third of the dose | **0.880** (0.026) | +0.009 / +0.009 / +0.004 (0.22 / 0.03 / 0.81) | +0.091 | 0.748 | 3.75 (1.43) | 0.233 | 0.150 (−0.002 [−0.021, +0.017]) | "or not": neither the gain nor the cost moves |
| **attention-only** (B) | attention term, both phases | **0.861** (0.039) | −0.008 / −0.009 / −0.012 (0.29 / 0.09 / 0.02) | +0.078 | 0.766 | 3.67 (1.71) | 0.219 | **0.130 (−0.019 [−0.038, −0.002])** | partly: carries the cost; P2C = Mech |
| **interaction-only** (B) | interaction term, both phases | **0.866** (0.023) | −0.010 / −0.010 / −0.015 (≤ 10⁻³) | +0.064 | 0.712 | 3.24 (1.18) | 0.285 | 0.157 (+0.010 [−0.008, +0.027]) | ✗ "adds the margin": alone it keeps ≈ 4/5 of the P2C gain (below every Mech seed by 0.010–0.015) at no measurable cost |
| **RandHeads s1** (C) | random heads, teacher events | **0.838** (0.040) | −0.031 / −0.027 / −0.028 (0.001 / 10⁻⁵ / 10⁻⁶); vs RandHeads s0 **−0.033 (39 / 111, 3 × 10⁻⁹)** | +0.051 | **0.791** (vs s0 −0.089, 3 / 147) | 4.10 (1.82) | 0.244 | 0.117 (s0 0.133) | ✗ expected within 0.01 of s0 |
| **k = 8** (D) | Mech, 8-head pool | **0.881** (0.029) | +0.007 / +0.008 / +0.007 (0.12 / 0.01 / 0.29) | +0.086 | 0.753 | 3.35 (1.65) | 0.248 | 0.153 (+0.005 [−0.013, +0.023]) | ✓ within noise of Mech |
| **k = 100** (D) | Mech, 100-head pool | **0.875** (0.030) | +0.006 / +0.006 / +0.001 (0.37 / 0.09 / 0.81) | +0.083 | **0.861** | 3.31 (1.76) | 0.268 | 0.141 (−0.008 [−0.025, +0.009]) | ✓ at P2C (P2 +0.117, 150 / 150) |

P1 recovery is at ceiling in every arm (0.938–0.967), as in §6.3.

### 7.3 What tiers A–D say, against what was pre-registered

- **Tier A — "positions, not heads" (§6.5 finding (1)).** Both head-side expectations failed, and together they sharpen
  the finding rather than overturn it. *RandBoth = Mech* (0.863; no paired difference against any Mech seed), inside
  vanilla's seed band: random positions are harmless when the supervised heads are random, so RandPos's collapse
  (0.631) is not "wrong positions" as such but **the student's own causally ranked heads pointed at wrong
  positions**. *Bottom-40 falls below the untrained base* (0.717; −0.088, 113 / 150): loading the objective onto the
  heads ranked **last** — the most negatively attributed, whose contribution opposes the decision (§7.4) — at the
  right events damages the circuit even on the student where random heads are interchangeable — head identity has a
  floor on Qwen3-4B too. At event granularity the pre-registration holds for
  the gain: the P2C gain is the **Phase-2** supervision's (P2-only keeps ≈ 0.9 of it — 0.006–0.008 below every Mech
  seed per note, a small but real deficit; P1-only loses most of it);
  but P1-only keeps the task cost (0.131), so the cost is not tied to the P2C gain.
- **Tier B — the trade-off.** *Dose:* at a third of the weight neither the P2C gain (0.880) nor the task cost (0.150)
  moves — λ = 0.1 sits on a plateau, and "a lighter dose buys the task back" is not available in this range.
  *Terms:* attention-only keeps Mech's P2C gain over the base (+0.078 against Mech's +0.075 to +0.083; below Mech
  only against seed 2) and carries the task cost (0.130); interaction-only keeps ≈ 4/5 of it (+0.064; below every
  Mech seed by 0.010–0.015, p ≤ 10⁻³) at no measurable cost (0.157, CI overlapping Mech's 0.149); the two do not
  differ from each other per note (p 0.37).
- **Tier C — reproducibility (§6.5 finding (3)).** The pre-registered test fails: RandHeads' two seeds differ at P2C
  (−0.033) and P2 (−0.089) and on the task (0.133 / 0.117) where Mech's are identical per note. The seed-stability is
  Mech's — the student's own ranked heads — not position supervision's; written into finding (3) (2026-09-24 01:00).
- **Tier D — sensitivity.** The pool size does not move P2C (k = 8 0.881, k = 100 0.875, Mech 0.873); only the widest
  pool lifts P2 (0.861, as RandHeads 0.880 and bottom-40 0.851 do — Mech's own P2, 0.736, sits below the base's 0.815).
  τ × 0.5 / × 2, no-window and the symmetric window were not run (time).
- **The read side does not track recovery across the ablations.** Across §6's arms M2 at P2C agreed with M4 on Qwen
  and the prefix share followed recovery on both students (§6.3); the ablations break both: RandBoth restores 0.863
  with an M2 lift of 2.69 and a prefix share of 0.139 (below the base's 0.185), bottom-40 restores 0.717 with an M2
  lift of 3.68. M4 at P2C is the readout the §7 conclusions rest on.

**Consequences for §6.5** — written into findings (1), (2) and (5) as one-line cross-references (2026-09-24 01:50);
tier A′ changed (2)'s reading, and (2) was restated (04:55; §7.4).

### 7.4 SmolLM3-3B tier A′ — which heads, and how many, where the mechanism must be installed ✅ measured 2026-09-24 04:55 (bottom-40 on two seeds, 12:06)

Same instruments, statistic and reading rule as §7.2 (M4 ki@40 median over notes, random floor in brackets; paired
per-note medians with the sign test); every P2C comparison is against both Mech seeds and against RandHeads, the §6.2
arm tier A′ was built around (random heads at the true events install 0.585 against Mech's 0.789). Reference rows from
§6.2.

| arm (tier) | supervises | **P2C** (rand) | P2C vs Mech s0 / s1 (p) | vs RandHeads | vs base | P2 | M2 P2C lift (rand) | prefix share | task (Δ vs Mech [95% CI]) | against the pre-registration |
|---|---|---|---|---|---|---|---|---|---|---|
| base | — | 0.416 (0.107) | — | — | — | 0.809 | 3.57 (1.51) | 0.121 | 0.003 | — |
| vanilla s0 / s1 | CoT only | 0.541 / 0.523 | — | — | — | 0.735 / 0.714 | 3.75 / 3.87 | 0.165 / 0.180 | 0.130 ± 0.025 | — |
| Mech s0 / s1 | the base's top-40 (HD pool), teacher events | 0.789 / 0.774 | — (s1 − s0 +0.001, p 0.93) | +0.188 / +0.165 | +0.35 | 0.866 / 0.868 | 2.65 / 2.65 | 0.439 / 0.441 | 0.051 ± 0.013 | — |
| RandHeads (§6.2) | random heads, teacher events | 0.585 (0.116) | −0.188 / −0.165 | — | +0.182 | 0.725 | 3.93 (2.01) | 0.284 | 0.061 | — |
| RandPos (§6.2) | HD pool, random positions | 0.304 (0.095) | −0.470 (139 / 150 lower) | — | −0.089 (94 / 150 lower) | 0.891 | 2.52 (1.36) | 0.050 | 0.063 | — |
| **bottom-40** (A′) | the base's 40 *most negatively attributed* heads, teacher events | **0.841** (0.098) | **+0.034 / +0.070** (0.04 / 0.002) | **+0.278** (117 / 150) | +0.409 (141 / 150) | 0.857 | 2.45 (1.93) | 0.279 | 0.052 (−0.003 [−0.019, +0.014]) | ✗ expected ≤ RandHeads (0.585); above Mech on this seed |
| **bottom-40 seed 1** (A′) | the same, seed 1 | **0.835** (0.096) | +0.010 / +0.026 (0.81 / 0.29) | +0.262 (117 / 150) | +0.407 (137 / 150) | 0.862 | 2.46 (1.70) | 0.277 | two seeds 0.048 ± 0.005 (−0.004 [−0.018, +0.009]) | ✗ level with Mech (seed 0 above); − seed 0 −0.023 (93 / 150 lower, p 0.004) |
| **k = 8** (A′) | the base's top-8, teacher events | **0.671** (0.115) | **−0.085 / −0.089** (p ≤ 10⁻¹⁰; lower on 117 / 114) | +0.114 (104 / 150) | +0.298 (130 / 150) | 0.860 | 3.11 (1.29) | 0.388 | 0.047 (−0.004 [−0.020, +0.012]) | ✓ the pool-size branch: between RandHeads and Mech |

**What "bottom-40" is.** `--heads bottom` gives the pool's weights to the 40 heads the base's contrast ranking puts
last. The attribution is signed, so these are not inert heads but the most *negatively* attributed ones — heads whose
contribution works against the decision: at P2C on SmolLM3-3B their importances run −0.035 to −0.334 (sum −3.66)
against +0.048 to +0.319 (sum +4.49) for the top-40, with the median head at zero (Qwen3-4B: −2.66 against +3.71). The
pre-registration called them "the worst-ranked heads"; the results below are read with what they are.

**Which heads, and how many.** On the student that lacks the mechanism, both matter. The base's 40 most negatively
attributed heads install at least as much as its top-40 (**0.841 / 0.835** on two seeds — seed 0 above both Mech seeds
per note, seed 1 level with them; Mech 0.789 / 0.774), its top-8 less (**0.671**: −0.085 / −0.089 against Mech, lower
on 117 / 114 of 150; +0.114 over RandHeads, 104 / 150; −0.127 / −0.111 against bottom-40's seeds, 116 / 107 of 150),
40 random heads least (0.585). P2 does not separate the three structured pools (bottom-40 0.857, k = 8 0.860, Mech
0.866 / 0.868, against RandHeads' 0.725; bottom-40 and k = 8 each +0.15 over RandHeads per note, p < 10⁻¹⁷). On
Qwen3-4B, where the base already restores 93% of the teacher, the same pools come out differently: pool size does not
matter (k = 8 0.881, k = 100 0.875, Mech 0.873), random heads equal the top ones (0.869), and the most negatively
attributed heads damage the circuit (0.717, below the base; §7.2).

**Where the installed mechanism lives.** In every arm, on both students, the causal carriers after training are the
base's own top-ranked heads, whichever heads were supervised. Bottom-40's own top-40 holds 0 / 0 / 1 of its 40
supervised heads at P1 / P2 / P2C and 38 / 28 / 30 of the base's top-40 — as many as Mech s0's (37 / 30 / 32), whose
supervised heads *are* the base's top-40; its own top-8 at P2C are the base's ranks 0–4, 6, 9 and 18; seed 1 repeats
it (0 / 0 / 0 supervised heads in its own top-40, 38 / 28 / 31 of the base's, the same top-8). On Qwen3-4B likewise: 0
/ 0 / 0 supervised and 35 / 29 / 32 of the base's top-40 (Mech s0 36 / 32 / 31). SmolLM3-3B k = 8's own top-40 holds all 8 of
its supervised heads — they are the base's top-8 — and 38 / 31 / 33 of the base's top-40. Every one of the 29 arms read
this way (10 SmolLM3-3B, 19 Qwen3-4B, controls and vanilla at both precisions included; the bf16 vanilla arms 30–38) shares 27–38 of its own top-40 with the base's at
every phase. How strongly the installed mechanism concentrates in those heads follows the amount installed: knock-in
at the arm's own top-8 restores a mean 0.342 / 0.334 for bottom-40's two seeds, 0.232 / 0.228 for Mech and 0.170 for k
= 8 (against Mech +0.108 / +0.111 and −0.059 / −0.049 per note, p ≤ 10⁻⁸).

**Against the pre-registration.** Bottom-40 was expected at or below RandHeads (0.585); on two seeds it is level with
or above Mech — the highest cells on this student. k = 8 was expected near Mech if the top of the ranking carries the
installed mechanism, between RandHeads and Mech if the pool size does; it is between (0.671), so on this student the
pool size matters, where on Qwen3-4B it did not. The line the tier was built to test — "on a student that lacks the
mechanism, the teacher-ranked heads carry most of what is installed" — fails as written: the heads the objective
supervises are an injection point, not the carriers, and §6.5 finding (2) is restated on that reading (04:55). The
read side again does not follow recovery: M2's P2C lift runs opposite to recovery across the three structured pools (k
= 8 3.11, Mech 2.65, bottom-40 2.45 at P2C 0.671 / 0.789 / 0.841), and the prefix share puts bottom-40 (0.279) at
RandHeads' level (0.284), below k = 8 (0.388) and Mech (0.439); seed 1's are the same (2.46, 0.277). Task: all = Mech
(bottom-40 0.048 ± 0.005 over two seeds, k = 8 0.047; paired −0.004 / −0.004, p 0.5 / 0.38), like every
attention-supervising arm on this student. *Caveat:* k = 8 is one seed; bottom-40's two seeds agree at P2, on the read
side and in their carriers but differ at P2C (seed 1 − seed 0 −0.023, lower on 93 of 150, p 0.004), where Mech's seeds
do not (p 0.93) — on this student too the seed-stability is Mech's (§6.5 finding (3)).

**The instrument's floor.** k = 8's cell was computed twice from the same checkpoint — on AICR's RTX PRO 6000 (the
cell of record) and on the Runpod H200 that raced it (kept as `_race_h200pod.*` on both clusters). HD-S's top-40 is
identical at every phase, the top-8 in the same order, and M4 differs per note by +0.002 / +0.000 / +0.001 at P2C / P2
/ P1 (p 0.57 / 0.93 / 0.16). Every per-note difference this section reads as an effect is ≥ 0.034, over ten times that
floor.

### 7.5 How it ran

| arm | trained | task evaluation | own-heads chain |
|---|---|---|---|
| RandBoth, bottom-40, P1-only, P2-only | Lambda 4× H100 SXM5 node 1, one GPU each (`box_abl.sh`) | AICR `rtx-devel` (RandBoth, bottom-40 — the latter's LAS / M1 in a resubmit, §9); Runpod eval pod (P1-only, P2-only) | on the same node-1 GPU |
| λ 0.03 / 0.03, attention-only, interaction-only, RandHeads s1 | node 2, one GPU each | AICR `rtx-devel` (λ 0.03, interaction-only, RandHeads s1); Runpod eval pod (attention-only) | on the same node-2 GPU |
| k = 100 | AICR `b200-devel` | AICR `rtx-devel` (a first B200 evaluation fell back to HF generate, §9) | AICR `b200-devel` (resumed at 184 GB after a host-RAM kill) |
| k = 8 | Lambda GH200 | AICR `rtx-devel` | AICR `b200-devel` (184 GB) |
| SmolLM3 bottom-40 / k = 8 (A′) | Runpod RTX PRO 6000 / H200 | on the pod (k = 8); AICR `rtx-devel` (bottom-40: its pod's GPU has ≈ 28 GB held outside the container, too little for vLLM) | bottom-40 on its pod; k = 8 on AICR `rtx-devel` (1036317, done 04:49), ahead of the H200 pod's copy — kept as a cross-hardware replicate (§7.4), the pod terminated |
| SmolLM3 bottom-40 seed 1 (A′ replicate) | AICR `rtx-devel` 1037896 (done 08:37, the winner) raced by a Runpod RTX PRO 6000 (done 10:14) | AICR 1037897 | AICR 1037898 (12:06); the pod ran its own full copy — kept as a same-seed replicate (`_race_pod_bs1.*`), the pod terminated |

Every checkpoint, evaluation and own-heads cell was pulled to both clusters and verified (file count + file bytes)
before its machine was released; node 2 spent ≈ 3 h marked `unhealthy` in Lambda's API while running normally and was
snapshotted to Explorer every 15–30 min meanwhile. Compute: Lambda two 4× H100 SXM5 nodes (≈ 19 h each) + k =
8's 8.4 GH200 hours; Runpod pods from 2026-09-23
16:20 (including SmolLM3 vanilla s1, §6.4), plus the bottom-40 seed-1 pod (11.9 h); §8 has the full account.
Racing copies were cancelled only after the winner was verified. Full record: LOGBOOK 2026-09-23 04:15 → 2026-09-24.

**Note — the single-phase arms are run as λ-zero arms.** With `--phases p1` or `--phases p2` the trainer needs
two to three times the memory of the two-phase objective on the *same notes in the same order*: P1-only reached
122 GiB by step 10 and 162 GiB by step 15 on an AICR B200 (the logged peak is the running maximum, so it grows as
longer notes arrive), against 50–64 GiB for every two-phase arm, and ran out of memory twice on 80 GB H100s.
`self.layers` is the union of all pools whatever `--phases` is, so the cause is not found by reading the code,
and it is not debugged on deadline day. **P1-only is the full objective with λ_P2 = 0, and P2-only with λ_P1 = 0**
— the loss is λ₁·L₁ + λ₂·L₂, so a zero weight contributes exactly zero gradient — and run that way the arm takes
the two-phase code path, flat at ≈ 50 GiB, on node 1's H100s (`mech_p1only_lam0_t1__s0`,
`mech_p2only_lam0_t1__s0`, from 07:22). The unweighted term of the switched-off phase is still logged, a free
diagnostic. The literal `--phases` runs on AICR B200s were stopped: P1-only failed beyond ≈ 180 GB after step 15, and
P2-only reached 167.7 GiB by step 45 and was cancelled to give its B200 to a SmolLM3 chain. The Explorer H200 copies (141 GB — already too
small at 162 GiB) were cancelled. The tier-D k = 8 / 100 cells that had filled node 1's GPUs 2–3 moved to the
freed SmolLM3 GH200 (k = 8) and to an AICR B200 (k = 100).

**Note — terms are global in the trainer, not per phase.** `--terms` applies to both phases, so tier B's
term arms are attention-only and interaction-only *on both phases*, not "at P2 with P1 as Mech" as first
written. The two are near-equivalent here: the λ_P1 = 0.03 cell (§5) moved nothing, so the P1 term is inert
at this dose. Per-phase terms would need a trainer change on deadline day; not made.

Every arm is one flag away from Mech (`dt001_grid.sh MODE=ablations`, `--heads bottom`, `--heads random
--positions random`, `--phases p1|p2`, `--terms attn|inter`, `--lambda-p1/-p2`, `--k`, `--tau-scale`,
`--window 0`) and shares corpus, epochs, optimiser, global batch 8 and the evaluation script; the config dump makes
the single difference auditable. The write term's two forms are already measured at pilot size (§2.3 table A) and
are reported from there.

### 7.6 Precision control — vanilla at Mech's master-weight precision (added 2026-09-24 15:50, user) ✅ task in bf16 (21:25, branch A) · ✅ own heads, both students · ✅ fp32 MISTILL, three seeds (the objective costs a little task with fp32 master weights)

**Why.** Every Mech-family run in §5–§7 trained with `--bf16-params` — the model in bf16 with no fp32 master copy,
plain AdamW at lr 1e-5 — and so did DT-001's own vanilla runs (vanilla-100 × 3, vanilla-250); of the DT-000 baselines in
the main table, vanilla, feature-KD and DistiLLM-2 trained fp32 parameters under bf16 autocast, while OPD and GOLD (TRL,
the model loaded in bf16) trained bf16 weights with no fp32 master copy, as Mech did. With plain AdamW an update smaller
than about half of bf16's spacing at the weight's magnitude rounds away (bf16 keeps 8 significant bits, so at
|w| = 0.02 the spacing is 2⁻¹³ ≈ 1.2 × 10⁻⁴ and updates below ≈ 6 × 10⁻⁵ are lost). A natural experiment
measures the effect: DT-000's vanilla pilot (fp32) and DT-001's vanilla-100 seed 0 (bf16) share their 100 notes,
recipe, seed and 25 steps, and their training CE falls 0.536 → 0.419 and 0.532 → 0.478 — the bf16 run learns about
half as much. **What it confounds:** every Mech-vs-vanilla comparison at tier-1 size — the task cost (Mech 0.149 ± 0.002
against vanilla's 0.187 ± 0.007), finding (3)'s vanilla side (vanilla's seed spread), the 500-note point of the learning
curve (§4: at 100 and 250 notes both arms were bf16 and tied on the task; the one point where the gap opens is the one
that mixes precisions) and SmolLM3's Mech-vs-vanilla. (SmolLM3's vanilla configs also lack `--thinking`, but that flag is
nominal: without it the trainer and the evaluation use the chat template's default, and for both students the default
renders the byte-identical prompt to `enable_thinking=True` — verified by rendering both, 2026-09-24 18:50, as the
LOGBOOK recorded on 2026-09-14. Every arm, vanilla included, trained and was evaluated in thinking mode; precision is
the one real difference.) **What it does
not:** every comparison inside the Mech family (the §6 controls, §7's tiers A–D and A′, tier C's RandHeads seeds — all
bf16) and every comparison against the untrained base. Found 2026-09-24 by diffing the dumped configs of compared arms
(playbook rule 41); the documents had mentioned the precision only in passing.

**Design.** The DT-000 vanilla recipe (all 493 notes, 2 epochs, lr 1e-5, global batch 8, thinking) with `--bf16-params`,
so each control differs from Mech in the objective only (the dumped configs differ in the arm and the mechanism flags):
`Qwen3-4B__vanilla_bf16__s{0,1,2}` (top-k KL, YaRN 2.0) and `SmolLM3-3B__vanilla_bf16__s0` (ULD, YaRN 1.0, thinking — as
Mech's SmolLM3 runs). Each is evaluated on the 150 test notes (task, LAS, M1) and read on its own heads (HD-S → M4 at
150 → M2 / M3). Qwen seeds 0 and 1 run on AICR `rtx-devel` (training 1041390 / 1041392, evaluations 1041391 / 1041393,
chains 1041398 / 1041399). Qwen seed 2 and SmolLM3 seed 0 run on two Runpod RTX PRO 6000 pods (`9sdq9mn0eg6js9`,
`xvzdm9zzgl213c`; the same command, evaluation and chain on the pod) because the `b200-devel` / `rtx-batch` queues
would have put them ≈ 24 h out; their AICR copies (1041394–1041397, 1041400–1041401) were cancelled at 16:47 once the
pods were training healthily. **Reading, fixed before the result:** if
bf16 vanilla scores at Mech's level (≈ 0.149 on Qwen3-4B), the tier-1 task cost is the precision's, not the objective's;
at fp32 vanilla's level (≈ 0.187), the objective's; between, both — read against the three-seed bands on each side
(paired per note against Mech's seed-averaged notes, `read_dt.py --compact`). The mechanism comparisons (Mech −
vanilla at P2C; the seed spread; SmolLM3's installation over vanilla) are re-read against the bf16 vanilla cells with
the §6 instruments. **fp32 MISTILL** (added 2026-09-24 17:58, user-approved paper-plan decision 3, kept only under
branches A / C): `Qwen3-4B__mech_fp32__s0`, Mech seed 0's recipe without `--bf16-params` (config otherwise identical
bar `student_devices` / `stop_after` / the unloaded `--teacher`), the student split over the two H100s of a Lambda box
(≈ 97 GiB on one GPU otherwise; the trainer's logged peak 48.2 GiB, 53 / 62 GB in use on the two 80 GB cards); task only.

**Result — the task (2026-09-24 21:25; `scripts/read_precision.sh`, 150 test notes; LOGBOOK 19:30 and 21:25).**

| student | arm | seeds | micro-F1 | LAS | valid | M1 P2C | Δ vs Mech's notes [95% CI] | Δ vs fp32 vanilla's notes |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | vanilla (fp32) | 3 | 0.187 ± 0.007 | 0.267 ± 0.004 | 0.824 | 0.791 | +0.034 [+0.018, +0.050] | — |
| Qwen3-4B | **vanilla (bf16)** | 3 | **0.143 ± 0.007** | 0.183 ± 0.008 | 0.898 | 0.773 | **−0.007 [−0.019, +0.005], p 0.27** | **−0.041 [−0.056, −0.026]** |
| Qwen3-4B | Mech (bf16) | 3 | 0.149 ± 0.002 | 0.192 ± 0.008 | 0.893 | 0.803 | — | −0.034 [−0.050, −0.018] |
| SmolLM3-3B | vanilla (fp32) | 2 | 0.130 ± 0.025 | 0.226 ± 0.016 | 0.547 | 0.787 | +0.071 [+0.053, +0.089] | — |
| SmolLM3-3B | **vanilla (bf16)** | 1 | **0.055** | 0.081 | 0.380 | 0.756 | **+0.002 [−0.016, +0.019], p 0.94** | **−0.069 [−0.092, −0.047]** |
| SmolLM3-3B | Mech (bf16) | 2 | 0.051 ± 0.013 | 0.080 | 0.297 | 0.741 | — | −0.071 [−0.089, −0.053] |

**Reading (the rule above): the tier-1 task cost is the precision's, not the objective's — on both students; with bf16
weights (fp32 MISTILL, below, shows the objective does cost task accuracy with fp32 master weights).** bf16
vanilla lands at Mech's task level, not fp32 vanilla's. Paired per note (`pilot_compare.py pooled`), Mech − bf16
vanilla on Qwen3-4B over the three seed pairs: task 205 / 184 (61 ties, p 0.31, mean +0.007); M1 P2C 348 / 29 (p < 10⁻⁴,
mean +0.035) — the supervised readout's lead holds, and is larger, at matched precision; M1 P1 65 / 131 (mean −0.006);
M1 P2 n.s. SmolLM3-3B, one seed pair: task 32 / 26 (p 0.51); M1 P2C 36 / 82 (mean −0.013) — as against fp32 vanilla,
SmolLM3's gain is on its own heads (M4), not in M1. The training loss agrees: bf16 vanilla's CE tracks Mech's (Qwen3-4B
step 120: 0.446 / 0.454 / 0.456 against Mech's 0.453; SmolLM3-3B 0.517 against 0.516) while fp32 vanilla's falls below
both (0.376–0.387; 0.424 / 0.431). **SmolLM3-3B own heads (2026-09-24 23:10):** bf16 vanilla restores 0.476 of the
P2C decision on its own top-40 (random 0.098; P2 0.867, P1 0.985), against fp32 vanilla's 0.541 / 0.523 and Mech's
0.789 / 0.774; Mech − bf16 vanilla, seed-matched (one pair): **P2C +0.317, higher on 130 / 150 notes, p 6 × 10⁻²¹**
(against fp32 vanilla +0.248, 257 / 300), P2 +0.009 (86 / 64, p 0.09), P1 +0.017 (115 / 35); M2 P2C lift −0.656
(5 / 145) — M2 follows the supervised heads, not recovery, as against fp32 vanilla (−1.279). **The installation is
larger at matched precision, not smaller.** **Qwen3-4B own heads (2026-09-25 03:40):** bf16 vanilla P2C 0.834 / 0.835 /
0.847 (random 0.036–0.037), P2 0.751 / 0.758 / 0.764, P1 0.952 / 0.951 / 0.952, M2 P2C lift 3.36 / 3.60 / 3.47,
prefix share 0.187 / 0.188 / 0.188. Mech − bf16 vanilla, seed-matched and pooled (450 note-pairs): **P2C +0.032, 304 /
146, p 8 × 10⁻¹⁴** (against fp32 vanilla +0.011, 250 / 200); **P2 −0.019, 129 / 321, p 6 × 10⁻²⁰** (against fp32
vanilla +0.011) — the matched gain is at the contrastive decisions, and at character-level decisions it reverses;
P1 +0.006 (286 / 164, p 10⁻⁸); M2 P2C +0.268 (340 / 110, p 2 × 10⁻²⁸). Seed spread at P2C 0.013 (finding (3)).
**fp32 MISTILL, three seeds (seed 0 evaluated 2026-09-25 03:24 on Lambda, seeds 1 and 2 at 11:15 and 12:06 on Runpod
B200s):** micro-F1 0.161 / 0.165 / 0.169, mean 0.165 ± 0.004 (macro 0.059, tail 0.046, PSP@15 0.115, valid 0.824, cap
0.176, PPL 1.52, BLEU-4 0.174), LAS 0.228 ± 0.014 (0.212 / 0.239 / 0.232), M1 P1 / P2 / P2C 0.882 / 0.718 / 0.779. Per
note, seed-averaged: against fp32 vanilla −0.024 [−0.039, −0.009], p 0.001 (LAS −0.039 [−0.058, −0.021], p 4 × 10⁻⁵);
against Mech's bf16 seeds +0.010 [−0.005, +0.025], p 0.16 (LAS +0.036 [+0.017, +0.053]); against bf16 vanilla +0.017
[+0.004, +0.030], p 0.02. Training CE at step 120 0.385 / 0.394 / 0.396 (fp32 vanilla 0.376–0.387). **fp32 lifts vanilla
by 0.041 and Mech by 0.010 on the task: the objective's task cost appears with fp32 master weights** (§6.5), and the
three seeds leave the seed-0 reading unchanged (−0.026 → −0.024). How seeds 1–2 ran (user, 2026-09-25): the seed-0
recipe on one Runpod B200 each (Lambda had no capacity; AICR's b200-batch queue was at #590 of 946). Seed 2 on
`2kpt5zonscuik1` from 04:03 (3.2–3.9 min / step); seed 1 first on `os9ox1m9n6fysn`, whose host ran it at 6.1 min / step
(the step is CPU-bound, §8), restarted at 05:15 on `l9m3rmzviqwp72` (2.6 min / step; step-5 losses identical to the
first pod's) and the slow pod released after its logs were saved (`_race_pod_vf1_slow.logs`). The trainer's epoch-end
resume checkpoints (48 GB each) were copied to AICR while epoch 2 ran (user: back up the pods), then deleted once the
final pulls were verified. Seed 1's first evaluation failed at vLLM start-up — `ninja` lived in the vLLM env's `bin/`,
off the PATH of the process that launches it — and the evaluator fell back to Hugging Face generation; that fallback was
stopped at once (a different generation engine from every other arm), `ninja` linked into `/usr/local/bin` on both
pods, and the evaluation rerun under vLLM from an empty directory (seed 2's then ran first time). Runs, evaluations and
pod logs (`_pod_vf1b.slurmlogs`, `_pod_vf2.slurmlogs`) are verified on both clusters; both pods terminated.

## 8. Budget and compute routing (with the 2026-09-15 cuts; measured through 2026-09-25 06:15)

| item | GPU-h | status |
|---|---|---|
| §2.1 code + tests, gate 0 seed fix (CPU) | 0 | ✅ |
| teacher mech targets over the corpus (`dt_targets_mech.sbatch`) | ≈ 1 | ✅ |
| §2.2 fit check + pilot | ≈ 3 | ✅ |
| §2.3 / §3 selection on val: pre-registered 3 × 3 grid (9) + write-term diagnostics + extension cells (4) + three seeds of the decisive pair (4 more) + vanilla-100 × 3 + M2-on-val reads (7) + teacher anchor | ≈ 45 (measured) | ✅ |
| §4 learning curve: 250-note Mech + vanilla (3.3 h + 0.6 h) + four evaluations | ≈ 9 (measured) | ✅ |
| §5 Mech tier 1: Qwen3-4B × 3 (6.85 h each) + λ_P1 = 0.03 cell + same-seed replicate (8.7 h each, rented) + SmolLM3-3B (4.3 h) + six evaluations (≈ 1.1 h each); plus ≈ 5 h of racing copies released | ≈ 55 (measured; ≈ 20 of it rented on Lambda and Runpod) | ✅ |
| §6 HD-S on 8 arms; M4 at 150 test notes on all 14 arms without pass 1, bins k = 8 / 40, the six 20-note baseline cells re-run; M5 on 3; M2 / M3 on all 14 into `M6-`; RandHeads + RandPos trained at tier-1 size (AICR, 3 h 48 m each) | ≈ 75 x86 GPU-h of HD passes measured across four Lambda H100 PCIe (all released 2026-09-23 00:40 UTC), Explorer and AICR, + 16 GPU-h training | ✅ measured 2026-09-22/23 (§6.4) |
| §6.2's SmolLM3 block (Mech s1, RandHeads, RandPos; vanilla s1) + §7 (ten Qwen3-4B cells, tiers A–D; SmolLM3 tier A′: bottom-40, k = 8), all at tier-1 size and read on the §6 instruments | **≈ 285 (measured):** Lambda two 4× H100 SXM5 (19.1 + 19.9 h = 156 GPU-h) + three GH200s (24 GPU-h); AICR 67 (`rtx-devel` 37: SmolLM3 trainings, evaluations, chains; `b200-devel` 30: k = 100's training, the chains needing 184 GB of host memory, the stopped `--phases` runs, a B200 evaluation that fell back to HF generate); Explorer 5 (racing copies, cancelled); Runpod ≈ 35 on seven pods (the k = 8 H200, bottom-40, vanilla s1, the evaluation pod, two pods that never worked) | ✅ 2026-09-23 04:05 → 2026-09-24 04:49 (§6.4, §7.5) |
| §7 tier-A′ replicate: SmolLM3 bottom-40 seed 1 | ≈ 9 on AICR (training 4 h incl. a 12-min resume, evaluation 1.3 h, chain 3.5 h) + the pod's full same-seed copy (11.9 GPU-h) | ✅ 2026-09-24 12:06 (AICR won the training at 08:37; the pod's copy kept as a replicate) |
| §7.6 precision control: vanilla `--bf16-params`, Qwen3-4B × 3 + SmolLM3-3B × 1 (training, evaluation, own-heads chain) | ≈ 55 (measured): Qwen seeds 0 / 1 on AICR (≈ 4 h training + 1.5 h evaluation + ≈ 5–7 h chain each), Qwen seed 2 and SmolLM3 on two Runpod RTX PRO 6000 pods (11.1 h and 6.6 h), seed 1's chain finished on a third pod after its AICR task hit the wall (2.7 h) | ✅ 2026-09-25 03:40 |
| §7.6 fp32 MISTILL (user decisions 3 and, 2026-09-25, two more seeds) | seed 0: Lambda 2× H100 SXM5, 9.4 h; seeds 1 / 2: one Runpod B200 each (a first seed-1 pod on a slow host released after 1.5 h) | ✅ seed 0 2026-09-25 03:24, seeds 1 / 2 11:15 / 12:06 |
| docs, table reads, re-runs of anything that fails once | ≈ 10 | ✅ (walkthrough final and §10 closed 2026-09-26) |
| **DT-001 total** | **≈ 550 (≈ 206 through §6 + ≈ 285 for the SmolLM3 block and §7 + ≈ 21 for bottom-40 seed 1 incl. the pod's copy + ≈ 55 for §7.6 + ≈ 34 for fp32 MISTILL, measured: 18.8 on Lambda, 15.5 on the B200s incl. the slow pod). Rented: Lambda and Runpod (every pod terminated by 12:10 on 09-25)** | |
| if the curve says extend to 1,000 notes: traces + tier-1 reruns | +60 | not run (conditional; no time before the deadline) |
| baseline tuning (feature-KD λ, DistiLLM-2 β), if time allows | +18 | not run (conditional; no time before the deadline) |

**Measured and used above (Qwen3-4B, §2–§6):** vanilla trains 100 notes × 2 epochs in 24–34 min, 250 in 34 min; Mech
in 76–78 min at 100 notes, 3.3 h at 250, 6 h 50 m at 500 on an H200 (3.3 min per 8-note step with three jobs on one
node; 3.1 alone; the same on an RTX Pro 6000 — the step is largely CPU-bound). Rented boxes for the same step: GH200
3.8–4.2 min, H100 SXM5 3.7–3.9, H100 PCIe 6.4 (avoid), Runpod H200 / H100 4.4. A 150-note test evaluation with M1 and
LAS takes ≈ 1.05 h on an H200, 1.5–2 h on an RTX when many generations run to the cap.

**Measured in the SmolLM3 block and §7 (2026-09-23/24):** a SmolLM3-3B Mech-family arm at tier-1 size (124 steps)
takes 1.8 min / step on AICR `rtx-devel` (3 h 46 m, plus a ≈ 20 min resume across the 3 h 45 m stop point), 2.7–2.9
min / step on a Runpod RTX PRO 6000 — the same GPU model, 1.6× slower — and 5.7 h on a GH200 (RandPos); SmolLM3
vanilla trains in 1.5 h on the Runpod RTX. A Qwen3-4B §7 arm trained in ≈ 10–12 h with four arms sharing a 4× H100
SXM5 node, one GPU each (4.7–5.5 min / step, against 3.7–3.9 for one job alone — the step is largely CPU-bound, so
co-located arms slow each other). The own-heads chain (HD-S on 100 val traces → M4 at 150 → read side) takes ≈ 3.5 h
per SmolLM3 arm on `rtx-devel` (k = 8: 01:20 → 04:49), where the Runpod H200 ran M4 at about two-thirds of AICR's pace (85 notes to its 56 between 03:18 and 04:07); on
Qwen3-4B the chain's HD-S ran at ≈ 2.5 min per note per H100 SXM5 GPU with 3 lanes, slower than budgeted (§7.5).
Evaluations of either student take ≈ 1–2 h on `rtx-devel`.

**Measured in §7.6 (2026-09-24/25).** The Mech step is CPU-bound, so the host's CPU sets its pace more than the GPU: fp32 MISTILL (fp32 master weights, ≈ 94 GiB) ran 3.9 min / step on a Lambda 2× H100 SXM5 box with the student split over the two GPUs, and on single Runpod B200s 6.1 min / step on a Xeon Platinum 8568Y+ host (≈ 20 CPUs of quota; a one-core Python loop 0.37 s), 3.5 on a Xeon 6960P host (0.24 s) and 2.6 on an AMD EPYC 9555 host (0.16 s) — the same B200 and price. **Rule: before staging a CPU-bound job on a rented box, check `lscpu` and a one-core loop; replace a slow host at once** (the slow seed-1 pod was replaced after 1.5 h and the run still finished ≈ 4 h earlier, and cheaper). The own-heads chain for a Qwen3-4B arm took ≈ 5–7 h on AICR `rtx-batch` and ≈ 5 h on a Runpod RTX PRO 6000 (HD-S ≈ 3.2 h, M4 ≈ 1.5 h, read side ≈ 25 min); AICR's 4 h wall splits it across array tasks, and a task that waits on `Resources` can be handed to a pod mid-M4 (`handoff_m6_pod.sh`: M4 resumes per note). AICR's `b200-batch` is not a fallback on a busy day (two runs queued at #590 of 946 pending, ≈ 1 start / h).

**Routing rule (user, 2026-09-21; memory `gpu-routing-rule`), and how it played out.** Cluster copies first (queueing
is free) — AICR `rtx-devel` started every SmolLM3 and §7 job within minutes and won most races (SmolLM3 Mech s1 and
RandHeads, k = 8's own-heads chain, bottom-40 seed 1's training). A lane not started within 30–45 min moves to Lambda
(stock rotates, so probe repeatedly; rent what the job needs — single H100 SXM5 were out of stock on
2026-09-23, so two 4× SXM5 nodes and three GH200s after a step-time check). Runpod is used
sparingly, and left as soon as Lambda or a cluster frees. Explorer fairshare is not spent on insurance copies; it is kept for H200 jobs above
96 GB. Racing copies are cancelled once the winner has proven it will finish; rented boxes are torn down as soon as
their artefacts are pulled and verified. Staging to a rented box: public model from Hugging Face; private artefacts
from AICR (`stage_par.sh`: one rsync stream per path, each verified by count and bytes — 18 GB in ≈ 7 min to a US
Runpod pod) or from Explorer's transfer node by `tar | ssh`; never through Explorer's login node (its reaper kills
rsync) or the laptop. Runpod pods in US data centres only (an Iceland pod staged at ≈ 0 MB/s; a CA-MTL pod never
mapped its SSH port).

**Where each kind of job runs (measured in DT-000 and DT-001, not assumed):**

- *Training* → the clusters. AICR `rtx-devel` first (RTX Pro 6000, 95 GiB, 2 GPUs per user, starts in minutes);
  `b200-devel` for jobs above 96 GB (Qwen3-4B k = 100's training; chains that need 184 GB of host memory); AICR
  `rtx-batch` (400+ pending; priority is pure fairshare, age weight 10, so a cancelled ticket costs nothing to
  resubmit) and Explorer `multigpu` (H200 141 GB; age weight 5000, so a ticket that has waited is worth keeping; the
  idle-GPU bot cancels any job whose GPUs alternate or idle — one card, or data-parallel, never trainer + server).
  Race each arm; cancel the loser only after the winner has logged steps, memory headroom and a wall estimate inside
  its limit. Single-phase arms need two to three times the memory of the two-phase objective: run them as λ-zero
  arms (§7.5).
- *vLLM evaluation* → AICR `rtx-devel` only. On a B200, vLLM 0.29 selects FLASHINFER, whose decode kernel JIT-builds
  with `ninja` (absent), and the evaluation falls back to HF generate at ≈ 10× the time (§9). vLLM takes 88% of the
  GPU's memory, so a rented GPU with memory held outside the container (a Runpod pod had 28 GB) cannot run it —
  check `nvidia-smi` on a new box first.
- *HD passes (attribution, knock-in, locus) — CPU-bound* → x86 GPUs at 3 lanes each (≈ 21 GB per lane): cluster RTX /
  H200 / B200 first (on `b200-devel` request 184 GB of host memory — the same code held 100.6 GB there against 5–11 GB
  on `rtx-devel`); Lambda H100 when the queue holds a lane > 30–45 min; **GH200 only when nothing x86 is in stock** —
  its aarch64 lane is 4× slower per note, so a GH200 box at 3 lanes does one x86 lane's work and costs
  ≈ 2.5× an H100 per note (§0.1(7), corrected 2026-09-21). Stage from AICR or Explorer's transfer node, never through
  a laptop. `lambda_dt000_chain.sh` / `lambda_dt001_chain.sh` are the templates for a rented box; give each box
  disjoint arms (`ONLY=` / `ARMS=`) so results merge by rsync.
- *First run of any new configuration* → a short Runpod H200 smoke (or a Lambda box already up) before it takes a
  cluster slot.
- *Evaluation of a rented-box checkpoint* → relay the checkpoint to a cluster first (the box is ephemeral), verify by
  file count + file bytes (never `du -sb` across filesystems), then evaluate on `rtx-devel`.
- **Tear rented boxes down the moment their artefacts are pulled and verified** — by an explicit list, after a
  full-tree diff against the cluster, verified by containment (every source file present at the destination with its
  size; playbook rules 33–34). A racing copy's unique outputs go to an underscore side directory (`_race_<box>.*`,
  outside the readers' `M6-*` / `HD-S-*` globs): the k = 8 H200 copy is kept that way and gave the instrument's floor
  (§7.4). The watcher that tears a box down must read the box's own completion marker, not a derived log: a stale
  watcher writing to a truncated log billed idle GH200 time in DT-000.

## 9. Files

New in DT-001: `src/mistill/targets.py` (✅ canonical coordinates, the supervised-row layout,
event-level pooled attention + write scalars, alignment), `tests/test_targets.py` /
`test_targets_model.py` / `_toktoys.py` (✅), `slurm/dt_targets_mech.sbatch` (✅),
`slurm/dt001_grid.sh` (✅ pilot / λ grid / tier-1 / ablations as named configs under
`artifacts/DT-001/`; defaults `--write-norm znote --probe-mode answer`, `NAME_SUFFIX` for a
re-run at another λ; `dt_grid.sh` stays frozen as DT-000's record), `scripts/select_lambda.py`
(✅ the §3 rule, `--tie`), `scripts/diag_mech_terms.py` (✅ per-term diagnosis of a checkpoint:
term values and the paired student–teacher statistics of `c` and `m`), `scripts/pilot_compare.py`
(✅ `breakdown` / `paired` / `pooled` / `m2`: per-note validity breakdown, paired sign tests on F1
and on M1 per phase, pooled over seeds, and paired region lift from `readside.json`),
`slurm/m2val.sh` (✅ M2 on the val notes for one checkpoint on the supervised head set; the
§2.3 read), `scripts/read_mech.py` + `slurm/m2m3m5_chain.sh` (✅ M2 / M3 / M5 over the HD passes,
§6's protocol). Extended: `src/mistill/mech.py` (✅ `importances`, `decides_at`, `znote`,
`write_term(norm)`), `tests/test_mech.py` (✅), `scripts/precompute_targets.py` (✅ `--mech`),
`scripts/train_student.py` (✅ seed fix `e553f8b`; `--arm mech` + every ablation flag; `--probe-every`
/ `--probe-mode`, `--only`, `--row-chunk`, `--write-norm`, per-term logging), `slurm/dt_train_body.sh`
(✅ `OUT_ROOT` + the `MECH_*` passthroughs), `slurm/dt_eval_body.sh` (✅ `OUT_ROOT` + `FORCE_M1`, M1 on
the run's own split), `src/mistill/attn_capture.py` (✅ `short_circuit`, `rows_from_qk`),
`scripts/read_side.py` (✅ `--no-attr`, `--split` tolerant of a single-split manifest).
**§6 tooling (✅ 2026-09-22):** `knockin_bins.py --no-attr --bins`, `prose_locus.py --no-attr --split`,
`scripts/read_mech.py --prefix --paired --paired-kinds` (M2 at P1 and P2C), `scripts/read_m4.py --prefix`,
`scripts/m4_cell.py`, `scripts/m4_paired.py` (paired per-note knock-in, pooling, `--dump / --from-dumps` for
arms on different hosts), `scripts/read_shares.py`, `scripts/gate_noattr.py`, `scripts/s6_status.sh`,
`slurm/lambda_dt001_chain.sh` (one x86 GPU, `LANES` / `M5_LANES` / `STAGES` / `PREFIX` / `M4_BINS`),
`slurm/dt001_s6_arm.sbatch` + `slurm/hd001_multilane.sbatch` + `slurm/dt001_s6_chain.sh` (Slurm),
`dt001_grid.sh EVAL_ON=test`; `scripts/read_dt.py --compact <cols> --reference mech --student <s>` (the §7 task
table: one row per arm, paired micro-F1 difference against the reference arm's seed-averaged notes).
Evaluations run on AICR `rtx-devel` only: on a B200 vLLM 0.29 picks the FLASHINFER attention backend, whose
trtllm-gen decode kernel JIT-builds with `ninja` (absent), so vLLM dies and `eval_student.py` falls back to HF
generate at ≈ 10× the time (1030824: 24 / 150 notes in 2.5 h). The `VLLM_ATTENTION_BACKEND=FLASH_ATTN` export added to
`slurm/vllm_env.sh` / `dt_eval_body.sh` (b5ef374) is **ignored by vLLM 0.29**: the B200 smoke (1032375) still selected
FLASHINFER — and generated, but at an 8k context, where the failing trtllm-gen long-context decode path is not
exercised. So nothing is pinned; `rtx-devel` auto-selects FLASH_ATTN (every evaluation in the tables), and
evaluations stay there. The comment in those two files says so since `f6e1e47` (made with no evaluation reading the
body from the repo, playbook rule 37).

**§6 artefacts (both clusters, verified by file count and bytes 2026-09-23):** `artifacts/M6-<arm>/` for the 14
arms (`faithfulness2.json`, `KNOCKIN.log`, `readside.json`, `READSIDE.log`, `read_panel.json`, 150 per-note
`patch2.jsonl` / `meta2.json` / `read.npz`; `locus.json`, `LOCUS.log` and per-note `locus.*` for base, vanilla
s0, Mech s0); `HD-S-<arm>/` for the 8 new rankings; `DT-001/runs/` and `eval/` for the two controls. **Not
retained:** the `--no-attr` gate cell `M4na-Qwen3-4B__vanilla__s0/` (20 notes) lived on Lambda box 1 only and
went with its termination — its readout-level numbers are in §6 and LOGBOOK 2026-09-22 10:00; a re-run costs
≈ 1 GPU-h if the artefact is wanted. `scripts/eval_mechanism.py` stays as it is — it is M1. Reused unchanged:
everything in DT-000's §4.

**Pilot artefacts (both clusters unless noted):** `artifacts/DT-001/targets_mech_dtk/` (teacher
targets); `artifacts/DT-001/runs/<arm>/` and `eval/<arm>/` for every pilot arm — the 3 × 3
pre-registered grid `Qwen3-4B__mech_l{λ1}_{λ2}__s0`, `mech_pilot`, `mech_nowrite` (λ 1),
`mech_znote` (λ 1), `mech_znote_l{0.3,0.1}_*`, `mech_nowrite_l{0.3,0.1}_*__s{0,1,2}`,
`vanilla_100__s{0,1,2}` (vanilla seeds 1–2 trained on AICR; their eval files are mirrored under
`eval_aicr/` on Explorer), `Qwen3-4B__base__val`, `Qwen3-14B__teacher__val` (the anchor);
`artifacts/DT-001/M2val-<arm>/readside.json` for base, vanilla-100 × 3, Mech × 3.

**Tier-1 and curve artefacts (2026-09-21):** `runs/` + `eval/` for `Qwen3-4B__mech__s{0,1,2}`,
`Qwen3-4B__mech_l0.03_0.1__s0`, `Qwen3-4B__mech__s2_gh200` (the replicate) on Explorer;
`SmolLM3-3B__mech__s0`, `Qwen3-4B__mech_250__s0`, `Qwen3-4B__vanilla_250__s0` on AICR (their eval
directories, minus generations, mirrored to Explorer); `eval/Qwen3-4B__mech_c100__s0` and
`eval/Qwen3-4B__vanilla_c100__s0` (the pilot checkpoints on the test split) on AICR, mirrored likewise.
`artifacts/DT-001/eval_main/` on Explorer links the DT-000 baseline rows and the tier-1 Mech rows into
one directory for `read_dt.py`. Checkpoints trained off-cluster were pulled through
`${EXPLORER_XFER_HOST}` and verified by file count and bytes before evaluation.

## 10. Docs and closing rule

`PLAN/DT-001-MISTILL.md` (this file) rewritten to current state after each step — a status
block a new session can start from, never a diary. **Decisions are stated here with their
evidence tables; the deliberation that led to them (options weighed, intermediate readings)
lives in the LOGBOOK, with a pointer from here** — so the paper is written from a plan that
continues DT-000's rather than from a diary of the campaign (cleanup rule, 2026-09-21). `WALKTHROUGH/DISTILLATION.md` is the single
paper-facing account: §5.3 gains the Mech rows beside the baselines by **regenerating** the
tables (`read_dt.py --markdown`; the §7 artefact index maps every row to its directory), §5.4
gains the new M4 cells by regenerating with `read_m4.py`, §5.5–5.6 are filled from §6, §4 and
§7 here. LOGBOOK gets the DT-001 run record, a decision row per pre-registered choice above
(λ selection rule with the P2C tie-break, ablation size rule, head-pool stationarity), and
every incident. After every commit: `scripts/sync_clusters.sh`; after every artefact: both
clusters hold it, compared by file count and bytes. DT-001 closes when §5–§7 are read into the
walkthrough with CIs and the mechanism-recovery paragraph (§6) is written either way.
