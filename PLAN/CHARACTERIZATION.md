<!-- Living plan for the CHARACTERIZATION half of the paper (the head-discovery instrument and the teacher mechanism it found: HD-001 on the full inventory, replicated on the retrieved shortlist as HD-002), rewritten to current state after each run; the run-by-run history is in LOGBOOK.md. The distillation half has its own plan and walkthrough (PLAN/DT-000-BASELINES.md + PLAN/DT-001-MISTILL.md / WALKTHROUGH/DISTILLATION.md). -->

# Characterization (HD-001; replicated on the shortlist as HD-002) — the teacher's two-phase mechanism: which heads carry each coding decision, where the chapter is decided, and what the heads read

> **Status (2026-09-24): closed — HD-001 complete 2026-09-13; replicated as HD-002 2026-09-14; consumed by DT-001
> (via HD-002).** HD-001 ran five passes (attribution, faithfulness, read side, prose locus A and B); HD-002 ran them
> unchanged on the retrieved shortlist (DT-000 §0.0; §HD-002 below). DT-001 took `w^T` and the locus pool from HD-002
> (DT-001 §1), and its findings (DT-001 §6.5) take this half as their premise. Not run, and disclosed as limitations:
> the P2 re-rank under the intact hook, and attention-pattern patching.
> The attribution pass (2026-09-10, AICR, 6.3 GPU-h) ranked all 1,600 heads per phase with per-example validation; the
> faithfulness pass (2026-09-13, AICR, ≈ 12 GPU-h) validated the *global* per-phase sets by necessity and by knock-in
> sufficiency at chapter, character and contrastive events, and completed the contrastive importances with exact
> patching. Headline: the global chapter top-8 removes 62% of the decision when ablated and restores 67% of it when
> knocked into another patient's context; top-40 flips / restores 86%; random 0; knock-in above random on 100/100
> notes, necessity on 92–100/100. Deliverable: HD-001's global sets (`head_sets_contrast.json`, `w_h` at
> k ∈ {3, 8, 16, 40, 100} per phase; `head_sets_locus.json`) are the paper's characterization; the distillation reads
> the same files from HD-002 (same instrument, shortlist), operating point top-40. The read side (2026-09-13, AICR,
> ≈ 1 GPU-h) then showed the chapter set splits into mid-layer region readers (L26H36 / L28H21: 45–47% of attention on
> the emitted chapter's inventory lines, lift 9, effect rising with that share) and late-layer prose readers (L39H38,
> L39H13, L38H24) and L27H11 (chapter-specific on the write side, a prose reader on the read side), and that the
> contrastive head L30H11 puts a third of its attention on the near-miss's earlier mentions. The prose-locus pass
> (2026-09-13 evening, AICR B200, ≈ 9.3 GPU-h + pass B) located the chapter decision — for the 36% of chapter mentions
> decided in the reasoning window (750 of 2,064), a median of 7 tokens before the letter; 29% inherit the region from
> an earlier code; 32% never become decisive under the probe — and found it made by a mid-layer set (L24H19, L22H16,
> L24H1, …; top-8 in L18–24, top-40 in L15–26 with 31 of 40 in L15–23; none of the emission top-8) that the emission
> set only transports: restricted to the prose positions, at k = 16 the emission set removes 16% of the forced margin
> and the prose-time set 132% (it flips it); the prose-time top-8 alone removes 100% (1.00, 100/100 notes; random
> 0.02). At the locus those heads read mainly the note (0.25 of attention, 3× random) and the reasoning (0.42), with a
> small but selective share on the emitted chapter's lines (0.08, lift 4.5). Paper-facing account with every
> statistic: `WALKTHROUGH/CHARACTERIZATION.md`; the distillation half: `PLAN/DT-000-BASELINES.md`,
> `PLAN/DT-001-MISTILL.md`, `WALKTHROUGH/DISTILLATION.md`.

## Terms used here

One name per object; the definitions are the walkthrough's (`WALKTHROUGH/CHARACTERIZATION.md`, same block).
- **note** — one teacher trace, the unit of analysis: 100 traces over 94 distinct notes, so "/100 notes" counts
  traces.
- **P1 event (chapter letter)** — the decision of a code's first character; the inventory lines sharing that letter
  are the **emitted chapter** (its **region**). The 25 inventory letters map imperfectly onto the 22 ICD-10-CM
  chapters (A–B, S–T and V–Y each form one; D and H are each split across two), which are named as such when meant.
  **P2 event (character)** — each later character; **P2C event (contrastive)** — the character where the code diverges
  from the **near-miss**, a sibling code the trace named earlier (never "contrasts"). **Category siblings** share the
  3-character category. Phase 1 = P1 (coarse filtering); Phase 2 = P2 and P2C (refinement; P2C its contrastive case).
- **S / N** — at a P2C event, the earlier mentions of the code (S) and of the near-miss (N). **Shortlist** means only
  the retrieved candidate list of the distillation half (RT-003; HD-002).
- **I_c** (decision-specific importance) — a head's importance minus its NULL-event importance, per note. `contrast`
  in file and flag names (`--contrast`, `ranking_contrast`, `head_sets_contrast.json`) means this NULL calibration,
  and `head_sets_contrast.json` holds P1, P2 and P2C; raw I is uncalibrated.
- **global set (top-k)** — the per-phase ranking by I_c (HD-001 unless HD-002 is named); **note's own ranking** (key
  `local`) — fitted to that note's own events; **bottom-k** — the most negative I_c, heads that oppose the decision.
  At P2C the global set is the **first-order** ranking; the **exact-merged** ranking (raw I) is its exact refinement.
- **emission set** — the P1 global set, ranked at the code token; **shared core** — L39H38. **prose-time set** — the
  P1 ranking by I_c over the attribution window (`P1_locus`); **transport ranking** — the same over the suffix.
- **region / prose / note readers** — read-side families (prose readers occur at the code token and at the locus, so
  the position is named); **shared / chapter- / character- / contrastive-specific** — write-side profiles. Never
  swapped.
- **locus (p\*)** — the earliest position from which the forced chapter margin stays ≥ 2 nats; outcomes: at the code
  token, in the window, inherited, probe failure, censored. "Clinical term" names a token class, not the locus.
- **attribution window** — the 64 tokens ending at p\* (plus the suffix); not DT-001's **supervision window**, the
  8 tokens before a P1 event.
- **necessity** — share of the clean margin destroyed; **locus necessity** — share of the forced margin destroyed;
  **knock-in** (sufficiency by denoising) and **recovery** as in the walkthrough's §4.3.
- **near-miss loop-back** — L30H11's attention to N; not the earlier draft's QK term `Sim_S − Sim_N` (retired).
- **the earlier draft** — an earlier version of the paper; "the paper" is the version these documents feed.

## Context

**The problem the instrument solves.** The paper claims (as the earlier draft did) a two-phase mechanism — coarse
filtering of the label space, then contrastive refinement — carried by identifiable attention
heads, and proposes distilling it by supervising pooled head behaviour per phase. That needs,
per phase, a **ranked head set with causal standing on every example**, in the form the
pooled loss consumes (`w_h^T`).

**Why the earlier draft's Phase-1 instrument was replaced.** Four runs of the anchor-cosine score
(`CoarseScore = κ(α) · cos(Δ^h, c_anchor)`; CS-001 → CS-004, LOGBOOK §6) established that
(i) `c_anchor` is not well-formed on real notes (100/100 span > 1 chapter; 6/100 pass vs 5 by
chance; per-concept max 19/100 but diffuse, 209 heads, none recurring); (ii) every head has a
stable idiosyncratic alignment with any fixed direction, so per-note tests on the cosine do
not calibrate (800/800 discoveries under a complete null); (iii) the surviving readout,
recurrence, finds two heads (L27H17 42/100 notes, L11H10) that HD-001 shows are not causal
(ranks 128, 364); the per-head cosine has 81.5% sign consistency across mentions under the
null, and the positive control moves from 73/100 to 44/100 when the null goes from 20 to 200
draws. The replacement was in the earlier draft's own Phase-2 score: `Δ^h(q) · ∂margin/∂h_final(q)`, a
first-order causal effect on the model's own margin. HD-001 makes that the instrument for both
phases and validates every set by intervention.

**Deliverable (decided with the user 2026-09-09):** global ranked head sets per phase with
softmax weights, plus per-example causal faithfulness on every note. Per-example attribution
vectors are stored, not claimed: CS-004 showed per-note sets are not identifiable at ~19
events per note, and the faithfulness pass showed the global set carries the chapter decision better
than a note's own ranking at k ≥ 8 (0.67 vs 0.45 at k = 8). On knock-in, for character events the note's own ranking is
better at every k (on necessity at every k but 100: 2.14 against the global 2.21), and for contrastive events at every
k except 8; it is fitted to the events it is tested on.

## The instrument

### Events (token level)
Qwen3 tokenises a code as one chapter-letter token then one token per character
(`' N' '1' '8' '.' '9'`). P1 is the **chapter-letter** decision (the code's first character; 25 letters in the
inventory); the inventory lines sharing that letter are the emitted "chapter". Letters map imperfectly onto the 22
ICD-10-CM chapters (A–B, S–T and V–Y each form one chapter; D and H are each split across two). P1 and P2 are scored
at the first mention of each inventory code in a trace; P2C at the first mention and the first repeat per (code,
sibling) pair:

| kind | decision | q | target vs competitors | count (100 traces) |
|---|---|---|---|---|
| P1 | chapter letter (region) | token before the letter | emitted letter vs other inventory letters | 2,064 |
| P2 | character within the prefix | token before each character | emitted char vs chars continuing the prefix to another code | 7,688 (4,587 in the faithfulness pass, ≤ 50/note) |
| P2C | the divergence character vs an earlier-named sibling (the near-miss) | that position | emitted char vs the sibling's char; records S (earlier mentions of the code) and N (of the sibling) | 3,855 (1,959 in the faithfulness pass, ≤ 40/note) |
| NULL | none — calibration | 20 prose positions/trace, ≥ 8 tokens from any code | random letter vs other letters | 2,000 |

`margin(q) = logit(target) − logsumexp(competitors)`; `src/mistill/events.py`, unit-tested
(`tests/test_events.py`). All 25 inventory chapter letters and all 36 code characters are
single tokens in both spacing variants; 2,131 first mentions over 100 traces (median 19/note),
67 excluded for tokenisation, 30% siblings of an earlier mention; P2C capped at 2 per (code,
sibling) pair (9,474 → 3,855). Corpus TR-006: 100 traces over 94 distinct notes — the unit is the trace; we call it
a note — 235 blocks, 21 of the 22 ICD-10-CM chapters, micro-F1 0.168 over all 100 traces (0.170 on the 70 traces
generated for TR-006, 0.165 on the 30 carried over from TR-005c; recomputed from the records 2026-09-24). No note or trace text in any document in the
repo (PhysioNet DUA); the anchor-cosine-era walkthrough that quoted traces is archived outside the repo.

### Per-head effect (`scripts/attribute_heads.py`, `src/mistill/intervene.py`)
1. Prefill prompt + trace once per note (KV cache, ≈ 17 GB at 110k tokens) with a streaming
   per-head mean `μ_h` of the pre-`o_proj` head output (the mean-ablation baseline).
2. Events in decreasing q; `cache.crop` to q; single-token forward + backward with every
   layer's `o_proj` input replaced by a grad leaf → **attribution** `A_h = (μ_h − z_h)·∂margin/∂z_h`
   for all 1,600 heads, plus direct-logit attribution.
3. **Exact** mean-ablation for the top-40 by |A| plus the running global top-16 (48 per P1
   event, 26 per NULL event; all 56 at P2C events in the faithfulness pass). Importance
   `I = −Δmargin`, exact where measured, first-order elsewhere.
   Measured fidelity of the screen (P1 self-test): Pearson with exact 0.36 over all heads, 0.47 on above-noise heads
   (top-20 recovers 48% of the oracle effect; IG worse; DLA ≈ 0 against exact effects, and in the full run median
   per-event Pearson −0.32 against first-order attribution); 0.72 at P2C — measured with the hook *detaching* the
   graph at every layer (only the direct residual path survived). Fixed 2026-09-13 (commit 002b491): same self-test
   0.84 over all heads (0.85 on above-noise heads), oracle top-20 effect recovered 92%.
   P1 and NULL rankings rest on exact patches. The P2C ranking in `head_sets_contrast.json`, used for the bins and
   weights, is first-order (I_c; the attribution pass made 0 exact patches at P2C). Its exact-merged refinement (raw
   I, `faithfulness2.json` `P2C_exact`) reorders the top: L39H12 0.64, L39H10 0.36, L30H11 0.28; 33/40 overlap. P2
   is first-order under the old hook (re-rank not run; disclosed as a limitation).
   Hook validation: no-op forward byte-identical; zero-ablation through the hook equals zeroing
   the layer's attention output; all-heads knock-in equals the clean margin (tiny model and
   real run). Step 0 audit: P1 margin median +6.02 (42% under 5 nats, 6% negative), P2 +2.76
   (68% / 15%), NULL −4.95; the full-corpus locus is in the prose-locus section below.
4. Noise floor: margin sd 0.046 nats across identical forwards (72 ms per single-token
   forward on an H200); effects < 0.14 not
   individually meaningful; all reporting on sets and means over notes.

### From events to sets (`scripts/read_attribution.py --contrast`)
- Per note: mean `I_h` over the note's events of a kind. Global: mean over notes, bootstrap CI
  (notes as units), one-sample t per head.
- **Calibration.** The raw procedure on NULL events discovers 309/282 heads (generic
  letter-logit heads). **Decision-specific importance `I_c = I_kind − I_NULL` per note**
  calibrates (null half vs null half: 0/0) and leaves the top ranking unchanged (raw top-10
  keep their ranks; raw-vs-NULL Spearman −0.25). Under contrast 429 heads have I_c > 0 and 546
  I_c < 0 at q = 0.05 (consistent effects, not a sparse set; sparsity is a magnitude question).
  `ranking_contrast` per kind is **the global set** (`contrast` in file and flag names means NULL-calibrated, I_c;
  `head_sets_contrast.json` holds P1, P2 and P2C; "contrastive" always means P2C); weights `softmax(I_c/τ)`, τ = sd
  of the top-k importances, at k ∈ {3, 8, 16, 40, 100}. At the top-40 operating point the weights are concentrated:
  L39H38 holds 0.742 (P1), 0.813 (P2) and 0.444 (P2C) of the weight, so HD-001's pooled top-40 is essentially one
  head; HD-002's, which DT-001 used, is spread (P1 / P2 / P2C leaders L27H11 0.254, L39H10 0.303, L39H29 0.215). Cross-phase
  correlation of I_c: P1–P2 0.75, P1–P2C 0.63, P2–P2C 0.80; top-40 overlaps 25 / 24 / 26.
- Recurrence of per-note top-20 by raw I (binomial + Bonferroni×1,600; raw readout, `READOUT.log`): 41 heads;
  L39H38, L39H13 in 100/100. Sparsity: 92 heads carry 80% of P1 I_c (289 above the split-half floor); per note
  (raw I above the note's own NULL floor) median 64.

### Faithfulness of the global sets (`scripts/knockin_bins.py`, `read_knockin.py`)
At every P1 event and a seeded subset of P2 / P2C events of every note, four count-matched
sets per bin k ∈ {3, 8, 16, 40, 100}: global top-k, the note's own top-k, random-k, global
bottom-k.
- **Necessity:** mean-ablate the set in the note's own context; fraction of the clean margin
  destroyed.
- **Sufficiency by knock-in (denoising):** the corrupted run is the *next note in the corpus*
  at a matched event (same kind; prefer same input token at q and same character depth) whose
  decision differs; the clean note's token at q is run against that context with the set's
  clean per-head outputs written in. Ceiling = all 1,600 heads knocked in (= clean margin, by
  construction; verified: median difference 0.000 on every kind).
  `recovery = (knocked − corrupted)/(ceiling − corrupted)`; events with range < 1 nat excluded
  (0% P1, 9% P2, 29% P2C).
- **Exact refinement** of the 56 candidates at every P2C event → exact-merged contrastive
  ranking.
- Statistics: median over notes of per-note means (necessity is a ratio to the clean margin
  and is unstable on near-zero margins, hence medians); sign test global > random across
  notes. Donor input token matched at q for 55% / 75% / 95% of P1 / P2 / P2C events.
- The attribution pass also ran the bins with each note's OWN ranking at P1 events: destroyed
  0.29 / 0.62 / 0.88 / 1.22 / 1.42 at k = 3…100, top > random on 96–100/100 notes, isolation
  (keep only top-k): the margin that remains is −0.6 of the clean margin at every k (patched / clean, −0.55 to −0.63
  — it flips; not a share destroyed).

## Results — the global sets (attribution and faithfulness passes)

Full tables and readings: `WALKTHROUGH/CHARACTERIZATION.md` §6–7.

| | P1 chapter | P2 character | P2C contrastive |
|---|---|---|---|
| necessity, global top-8 / top-40 | 0.62 / 1.24 (flips) | 0.78 / 1.61 | 0.63 / 0.86 |
| necessity, random-8 | 0.00 | 0.00 | 0.00 |
| notes global > random (k = 8) | 95/100 | 98/100 | 90/92 |
| knock-in recovery, global top-8 / 16 / 40 / 100 | **0.67 / 0.76 / 0.86 / 0.96** | 0.48 / 0.64 / 0.79 / 0.89 | 0.69 / 0.73 / 0.85 / 0.94 |
| knock-in, random-8 / bottom-8 | 0.00 / −0.28 | 0.01 / −0.54 | 0.00 / −0.54 |
| notes global > random, knock-in (all k) | 100/100 | 100/100 | 92/92 (80/92 at k = 3) |
| corrupted margin for the clean target (median) | −8.74 | −3.62 | −0.38 |
| global vs note's own, knock-in k = 8 | **0.67 vs 0.45** | 0.48 vs 0.59 | 0.69 vs 0.63 |

- P1 top-8 knock-in recovery across notes: p10 0.56, median 0.67, p90 0.74; ≥ 0.5 on 99/100.
  The jump is between k = 3 (0.16) and k = 8 (0.67): heads 4–8 act jointly with the top three.
  For P2 the note's own ranking beats the global one on both necessity (1.10 vs 0.78 at k = 8) and knock-in (0.59
  vs 0.48 at k = 8, and at every k). That is the expected advantage of a ranking fitted to the events it is tested
  on. The global set's knock-in advantage is consistent only for P1 (k ≥ 8); for contrastive events it holds at
  k = 8 only (0.69 vs 0.63), and the note's own ranking is the better carrier at every other k.
  313 heads BH-positive at P2C after exact refinement.
- Heads: L39H38 shared emission head (rank 1 by I_c in every phase, first-order at P2C; 4th in the exact-merged P2C
  ranking; outside the P1 top-8 on the shortlist, HD-002); L26H36/L26H37/L27H11/L27H13 chapter-specific;
  character-specific L39H37, L39H12, L38H22, L36H10; shared but character-heavy L39H10, L39H29; **L30H11, L38H39
  contrastive-specific** (ranks ~1,500 elsewhere). Exact refinement of P2C: L39H12 0.64,
  L39H10 0.36, L30H11 0.28, L39H38 0.22 (first-order had under-estimated L39H12 3× and
  over-estimated L30H11 2×; top-40 overlap 33/40).
- Layers: P1 top-40 has 0 / 2 / 24 / 14 heads in L0–11 / 12–23 / 24–31 / 32–39 (the 24 in L24–31 carry 53% of its
  importance) and spans L21–39 — the earlier draft's early-layer claim does not hold for Qwen3-14B at emission; at
  the prose locus the set is one block earlier still (mid-layer: top-8 in L18–24, top-40 in L15–26 with 31 of 40 in
  L15–23; prose-locus results below).
- The earlier draft's QK term `Sim_S − Sim_N` tops out at 0.02, layer-wise (L34/35), not head-specific.

### Prose locus — method (pass A, pass B)
Scripts `scripts/prose_locus.py`, `read_locus.py`; pass B `locus_sets.py`, `read_locus_sets.py`.
Where the chapter is decided, and by which heads. Per chapter mention: **forcing probe** —
crop the cache to p, append suffix B, `"\nSo the code here is"`, read the letter margin at the
suffix's last token; walk back in steps of 8 (≤ 512) until it drops below θ = 2, four more
steps, refine to the token; **locus** = earliest position from which it stays ≥ θ;
*inherited* if at or before the previous mention's code. **Window attribution**: 64 tokens
ending at the locus + suffix, every head at every position a grad leaf (intact graph), one
backward; `I_c` over window positions (prose-time) and suffix positions (transport),
NULL-calibrated. **Exact bins** over the same positions: emission global top-k, own top-k,
random, bottom, and window-only / suffix-only splits at k = 16. Pass B: the *global*
prose-time set (top-8/16/40 of `head_sets_locus.json`) ablated at window-only / suffix-only /
both vs random and bottom; attention rows of a 64-head panel (prose top-16 ∪ emission top-16 ∪
prose bottom-16 ∪ 16 random) at the locus token and the three window positions where the
prose set's importance is largest, in the natural context. Token classes for the window
(description word of the emitted code / of its chapter / of another chapter, code string,
punctuation, prose). B200 only for pass A (130 GiB peak: the backward keeps every layer's
GQA-expanded K/V); no cache snapshot (crop and regrow).

### Read side — what the heads attend to (method and results)
Scripts `scripts/read_side.py`, `read_readout.py`. Panel of 68 heads (global top-16 per kind, bottom-16 for P1 and
P2C, 16 random); at every P1 event, the P2C subset (1,959) and the P2 subset (4,587): each head's causal attention
row at q, decomposed over 15 position categories (own inventory line, category siblings, chapter,
other chapters, sibling line, block gaps, note, instruction, earlier mentions of the code /
sibling / other codes, the code's emitted prefix, prose, sink, template); region lift =
emitted-chapter share of block mass / its token prior; n_eff over the block; per-event
importance stored for the link. One prefill with Q/K capture per note (32 GiB), ~20 s/note.

| | P1 | P2 | P2C |
|---|---|---|---|
| region lift, top-16 / random / bottom | 3.54 / 0.87 / 3.11 | 4.08 / 1.32 / — | 3.94 / 1.89 / 3.61 |
| notes top > random | 100/100 | 100/100 | 92/92 |

- P1 families: **region readers** L26H36 (0.47 of attention on the emitted chapter's lines,
  lift 9.4, n_eff 23, r(region, importance) +0.44), L28H21 (0.45, 9.1, 44, +0.35), L26H37,
  L26H18, L24H1; **prose readers** L39H38 (0.84 on prose), L39H13, L38H24 and L27H11 (chapter-specific on the write
  side; r ≈ 0); block-diffuse L35H18, L37H6; sink L39H10 (0.60). Spearman(lift, I_c) over the top-16 = 0.00.
- P2: character heads read the code's emitted prefix (L39H25 0.74, L39H10 0.61, L39H29 0.60,
  L36H10 0.55; random panel as a group 0.135, top-16 as a group 0.251); category readers L28H21, L38H35, L30H13, L38H22
  (lift 9–14).
- P2C: **L30H11 0.33 on the near-miss's earlier mentions** (0.13 on the code's own; sibling >
  own on 91/92 notes; > random panel 0.018 on 92/92; r +0.30); L38H39 0.14 (92/92); the
  earlier draft's `Sim_S − Sim_N` has the sign backwards for this mechanism.
- Caveat: attention patterns were not intervened on (attention-pattern patching was not run; disclosed as a
  limitation).

### Prose locus — results
Full tables: `WALKTHROUGH/CHARACTERIZATION.md` §5, §7.5.

| where the chapter is decided (2,064 mentions) | all | gold | wrong | prev. same chapter | prev. other chapter | first of note |
|---|---|---|---|---|---|---|
| at the code token | 2% | 2% | 2% | 1% | 4% | 1% |
| in the window (d ≥ 1) | **36%** | **59%** | 34% | 12% | 54% | 71% |
| inherited from an earlier code | 29% | 23% | 30% | **67%** | 0% | 0% |
| probe failure | 32% | 15% | 34% | 20% | 42% | 27% |

- Window mentions: d median 7 (p10–p90 1–55; 413 ≤ 8 tokens); first code of a note median
  23. Note alone decisive for 3% (12% of first codes). Transition +8.25 nats in one step; 21%
  flicker. Locus token = word of the emitted code's description 32% (lift 13.8), of its
  chapter 22% (4.2). Importance: locus 8%, −1..−3 9%, −4..−15 13%, −16..−63 21%, suffix 48%
  (NULL 3 / 5 / 14 / 31 / 47).
- **Prose-time set** (I_c over window positions): L24H19 0.27, L22H16 0.25, L24H1 0.23, L18H4
  0.18, L22H15 0.18, L21H11 0.16, L18H3 0.16, L22H17 0.16, L22H18 0.15, L20H19 0.14, …;
  top-40 layers 0 / 31 / 9 / 0 (L0–11 / 12–23 / 24–31 / 32–39); overlap with the emission
  set 0/8, 1/16, 9/40, Spearman +0.12. **Transport set** (suffix positions): L21H25, L26H37,
  L27H13, L25H23, L26H36, …, L39H38, L39H13; overlap 4/8, 9/16, 21/40, Spearman +0.34.
- **Exact at the locus** (share of forced margin destroyed, median over 100 notes): emission
  top-8/16/40 0.74 / 1.08 / 1.58, own top-k 1.62 / 1.95 / 2.16, random 0.00 / 0.09 / 0.20,
  bottom −0.58 / −0.14 / 1.38, 100/100 notes. k = 16 by position: emission set **window-only
  0.16**, suffix-only 1.01; own set **window-only 1.08**, suffix-only 1.57.
- **Pass B (global prose-time set, ≈ 2.75 GPU-h):** window-only top-8 / 16 / 40 **1.00 / 1.32 /
  1.69**; suffix-only 0.45 / 0.48 / 0.77; random window 0.02 / 0.01 / 0.07; prose bottom −0.11 /
  −0.01 / 0.09; prose > random 100 / 100 / 99 of 100 notes. Read side at the locus token
  (prose top-16 vs emission top-16 vs bottom vs random): region 0.080 / 0.060 / 0.054 / 0.047
  (lift 4.5 / 3.1 / 2.9 / 1.9), **note 0.25** / 0.20 / 0.17 / 0.08, prose 0.42 / 0.36 / 0.56 /
  0.27; families: note readers L24H19, L24H1, L22H17, L21H1, L21H11, L18H4, L18H3, L24H16
  (30–53% on the note, 7–16% on the region at lift 3–9); region reader L22H15 (0.31, lift 6);
  prose readers L22H16, L22H18, L19H38, L19H37, L17H18, L20H19 (60–79% on the reasoning).
  r(region, importance) ≤ 0.21.

## HD-002 — the same instrument on the retrieved shortlist (pointer)
HD-002 (2026-09-14, AICR `rtx-devel`, `slurm/hd002_chain.sh`) ran the five passes unchanged on the same 100
characterization notes with the full inventory replaced by the retrieved shortlist of the distillation half (RT-003:
K = 1000 + the siblings of the top 200, ≈ 1,550 lines, median 30k prompt tokens; TR-007 traces, teacher micro-F1
0.199 vs 0.168). Design: DT-000 §0.0; run record: LOGBOOK `#### HD-002`; results: `WALKTHROUGH/DISTILLATION.md` §5.1
and `WALKTHROUGH/CHARACTERIZATION.md` §7.6; numbers: `artifacts/HD-002/compare.json` (`scripts/compare_hd.py`).
Agreement: I_c rankings Spearman 0.55 / 0.63 / 0.55 (P1 / P2 / P2C), top-40 overlap 31 / 31 / 32; knock-in at k = 40
0.92 / 0.82 / 0.85 on the shortlist vs 0.86 / 0.79 / 0.85 on the full inventory (at k = 8 the shortlist's P1
knock-in is lower, 0.47 vs 0.67); locus median 9 vs 7 tokens, by the same prose-time set (Spearman 0.79, top-40
overlap 31). **The distillation targets come from HD-002** (`artifacts/HD-002/head_sets_contrast.json`,
`head_sets_locus.json`; DT-001 §1); HD-001 remains the paper's primary characterization.

## What changed along the way (pointers; details in LOGBOOK)
- Sufficiency was first tested by *isolation* (keep the set, mean-ablate the rest): it flips
  the margin at every k. That removes the residual stream's base, not competitors; knock-in
  replaced it.
- Bootstrap percentile p-values were too coarse for BH at n = 100 → one-sample t.
- The faithfulness pass ran on AICR devel partitions (four lanes) after explorer's estimates
  slipped to the next morning; the RTX Pro 6000 (95 GiB) needed three memory fixes for two
  resident caches (prefill logits kept to one position; no snapshot of the own cache; donor
  cache restored before every step). Peak 78.5 GiB.
- The attribution hook detached the graph at every layer until the prose-locus pass; the
  window attribution came back zero off the last position, which exposed it. Fixed; the
  single-position screen's fidelity went from 0.36 to 0.84 over all heads (0.47 → 0.85 on above-noise heads).
- The 8-note locus probe's "35% carried from earlier prose" was same-chapter inheritance;
  the full-corpus probe with the inherited category settles it. The forcing suffix B (`"\nSo the code here is"`) was
  chosen on 2 notes; on 100 notes suffix D (`" The corresponding ICD-10-CM code is"`) agrees 5 points more often
  (73% vs 68% decisive at the code token) — recorded, not rerun.

## Hand-off to the distillation half, and what was not run
Consumed by DT-001 via HD-002 (the same instrument on the shortlist; DT-001 §1, §6). Each object and its consumer:
- **Events** (`events.py`) → the supervision positions (`L_P1` at each P1 event q and the W = 8 tokens before it;
  `L_P2` at P2 and P2C events) and the RandPos control (Mech's student heads at random positions).
- **Global sets** (`head_sets_contrast.json`, top-40 per phase with softmax weights) → the teacher-side pool `w^T`
  (HD-002's file). The same instrument run on each student (HD-S) gives `w^S`, whose weight profile the RandHeads
  control keeps on random heads.
- **Bottom-k** (heads that oppose the decision) → the reading of DT-001's bottom-40 arm (the base student's 40 most
  negatively attributed heads; DT-001 §6.5, §7.4).
- **Read-side categories** (`read_side.py`) → the span buckets of the attention term (shortlist lines, note and
  trace sentences at P1; code prefix, S and N at P2 / P2C), M2 (region lift), M3 (near-miss loop-back) and the
  prefix-share readout.
- **Prose-time set** (`head_sets_locus.json`, `P1_locus`) → the teacher-side pool on the W = 8 window (HD-002's file).
- **Forcing probe** (`prose_locus.py`) → M5 (locus distance).
- **Knock-in** (`knockin_bins.py`) → M4, on the students' own heads.

Not run (limitations):
1. **P2 re-rank with the intact-graph hook** (≈ 6 GPU-h, `attribute_heads.py --mode full`): the P2 ranking stays
   first-order under the detached hook; disclosed.
2. **Attention-pattern patching**: the read side stays descriptive; disclosed.

## Files
`src/mistill/events.py`, `src/mistill/intervene.py` (`HeadTap`: mean / leaf / capture /
patch-with-values), `scripts/attribute_heads.py`, `scripts/read_attribution.py`,
`scripts/knockin_bins.py`, `scripts/read_knockin.py`, `scripts/read_side.py`,
`scripts/read_readout.py`, `scripts/prose_locus.py`, `scripts/read_locus.py`,
`scripts/locus_sets.py`, `scripts/read_locus_sets.py`, `scripts/count_events.py`,
`tests/test_events.py`, `slurm/hd001_attribute.sbatch`, `slurm/hd001_readout.aicr.sbatch` (raw readout →
`head_sets.json`; contrast readout → `head_sets_contrast.json`, `PHASE_TABLE.log`), `slurm/hd001_knockin.sbatch`,
`slurm/hd001_knockin.multigpu.sbatch`, `slurm/hd001_knockin_readout{,.aicr}.sbatch`,
`slurm/hd001_readside.sbatch`, `slurm/hd001_readside_readout.aicr.sbatch`,
`slurm/hd001_locus.sbatch`, `slurm/hd001_locus_readout.aicr.sbatch`,
`slurm/hd001_locus_sets.sbatch`, `slurm/hd001_locus_sets_readout.aicr.sbatch`, `slurm/hd001_multilane.sbatch`
(several shards of one HD pass on one GPU; DT-001 §6).
Artifacts `artifacts/HD-001/` on AICR and explorer (identical by hash). Also in the local repo checkout (`artifacts/`
is git-ignored): `READOUT.log`, `KNOCKIN.log`, `READSIDE.log`, `LOCUS.log`, `LOCUS_SETS.log`, `head_sets.json`,
`head_sets_contrast.json`, `head_sets_locus.json`, `faithfulness2.json`, `readside.json`, `read_panel.json`,
`read_locus_panel.json`, `locus.json`, `locus_sets.json`; `ANALYSIS.log` and `PHASE_TABLE.log` are on the clusters
only. `READOUT.log` is the raw readout (its calibration verdict is FAIL); cite `PHASE_TABLE.log` /
`head_sets_contrast.json` for importances.
