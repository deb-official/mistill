# The teacher's two-phase mechanism (HD-001): the heads that carry each coding decision, where the chapter is decided, and what the heads read

*Living document. Current as of 2026-09-24. This walkthrough describes the instrument that
found the Phase-1 and Phase-2 heads, what it measured, and why each number means what we say
it means. It is written to be read top to bottom and to be the source for the characterization half of the paper.
It contains no note or trace text — only public ICD-10-CM codes, head names, and statistics —
so it lives in the code repository. The technical plan is `PLAN/CHARACTERIZATION.md`; the run-by-run history,
including what was tried and changed, is `LOGBOOK.md`. HD-001 was replicated on the retrieved shortlist as HD-002
(2026-09-14; design DT-000 §0.0, results `WALKTHROUGH/DISTILLATION.md` §5.1, numbers `artifacts/HD-002/compare.json`),
which supplied the distillation targets; §7.6 gives the comparison and the teacher values the distillation half
uses, and §9 what it consumed. The distillation half is `PLAN/DT-000-BASELINES.md`, `PLAN/DT-001-MISTILL.md` and
`WALKTHROUGH/DISTILLATION.md`. The earlier walkthrough covering the anchor-cosine instrument (CS-001 → CS-004) is
retired and archived outside the repository; §2 summarises what it established and why the instrument changed.*

---

## Terms used here

One name per object; `PLAN/CHARACTERIZATION.md` carries the same block.
- **note** — one teacher trace, the unit of analysis: 100 traces over 94 distinct notes, so "/100 notes" counts
  traces.
- **P1 event (chapter letter)** — the decision of a code's first character; the inventory lines sharing that letter
  are the **emitted chapter** (its **region**). The 25 inventory letters map imperfectly onto the 22 ICD-10-CM
  chapters (A–B, S–T and V–Y each form one; D and H are each split across two), which are named as such when meant.
  **P2 event (character)** — each later character; **P2C event (contrastive)** — the character where the code
  diverges from the **near-miss**, a sibling code the trace named earlier (never "contrasts"). **Category siblings**
  share the 3-character category. Phase 1 = P1 (coarse filtering); Phase 2 = P2 and P2C (refinement; P2C its
  contrastive case).
- **S / N** — at a P2C event, the earlier mentions of the code (S) and of the near-miss (N). **Shortlist** means only
  the retrieved candidate list of the distillation half (RT-003; HD-002).
- **I_c** (decision-specific importance, §6.2) — a head's importance minus its NULL-event importance, per note.
  `contrast` in file and flag names (`--contrast`, `ranking_contrast`, `head_sets_contrast.json`) means this NULL
  calibration, and `head_sets_contrast.json` holds P1, P2 and P2C; raw I is uncalibrated.
- **global set (top-k)** — the per-phase ranking by I_c (HD-001 unless HD-002 is named); **note's own ranking** (key
  `local`) — fitted to that note's own events; **bottom-k** — the most negative I_c, heads that oppose the decision.
  At P2C the global set is the **first-order** ranking; the **exact-merged** ranking (raw I, §7.1) is its exact
  refinement.
- **emission set** — the P1 global set, ranked at the code token; **shared core** — L39H38. **prose-time set** — the
  P1 ranking by I_c over the attribution window (`P1_locus`, §7.5); **transport ranking** — the same over the suffix.
- **region / prose / note readers** — read-side families (§7.4, §7.5; prose readers occur at the code token and at
  the locus, so the position is named); **shared / chapter- / character- / contrastive-specific** — write-side
  profiles (§7.1). Never swapped.
- **locus (p\*)** — the earliest position from which the forced chapter margin stays ≥ 2 nats; outcomes: at the code
  token, in the window, inherited, probe failure, censored (§5.2). "Clinical term" names a token class, not the
  locus.
- **attribution window** — the 64 tokens ending at p\* (plus the suffix) of §4.6; not DT-001's **supervision
  window**, the 8 tokens before a P1 event.
- **necessity** — share of the clean margin destroyed (§6.3); **locus necessity** — share of the forced margin
  destroyed (§7.5); **knock-in** (sufficiency by denoising) and **recovery** as in §4.3.
- **near-miss loop-back** — L30H11's attention to N (§7.4); not the earlier draft's QK term `Sim_S − Sim_N`
  (retired, §7.3).
- **the earlier draft** — an earlier version of the paper; "the paper" is the version these documents feed.

---

## 0. The claims — the premise the distillation half builds on

For a reasoning model coding a clinical note against a 5,651-code inventory, **a small,
stable, per-phase set of attention heads causally carries each coding decision**, and the
same global set is both necessary and sufficient for it on essentially every note:

- **Necessary.** Removing the top **8** heads (of 1,600) at the moment the model commits to a
  code's *chapter* removes **62%** of the model's own decision margin; removing the top **40**
  flips the decision. Removing 8 or 40 random heads does nothing. On **92–100 of 100 notes**.
- **Sufficient.** Writing those same 8 heads' outputs into a *different patient's* context —
  one where the model is committed to another chapter by 8.7 nats — carries **67%** of the way
  to the original decision; 40 heads carry **86%**, 100 heads **96%**. Random heads carry
  nothing; the bottom-ranked heads push the wrong way. On **100 of 100 notes**.
- **Phase-structured.** The set differs by decision type: a shared "emission" core; heads that
  matter only for the chapter decision; heads that matter only for the characters; and heads,
  led by **L30H11**, that matter only when a previously named near-miss must be ruled out. The
  character and contrastive sets pass the same necessity and sufficiency tests.
- **Located.** The emission set's top-40 lies in **layers 21–39** (38 of 40 in 24–39), none in layers 0–11.
- **Read.** Inside the chapter set, the mid-layer heads (L26H36, L28H21, L26H37, L26H18,
  L24H1) put up to 47% of their attention on the emitted chapter's inventory lines — nine
  times the chapter's token share — and matter more on the events where they do so; the
  prose readers (L39H38, L39H13 and L38H24 in the last two layers, and L27H11) read the reasoning prose
  instead. The contrastive head L30H11 puts a third of its attention on the earlier mentions
  of the near-miss it is ruling out, nineteen times the random rate (0.333 against 0.018).
- **Decided earlier, by other heads.** The chapter is settled before the code token: for the
  36% of mentions decided in the reasoning window it is settled a median of **7 tokens** before the
  letter, in one sharp step (+8 nats). A third of those loci (32%, 14× the base rate) are a word of the code's own
  inventory description, and another 22% a word of another description in the same chapter. The heads that make
  that decision at the prose positions are a **different set** — mid-layer (top-8 in L18–24; top-40 in L15–26, 31 of
  40 in L15–23), none of the emission set's top eight — and ablating
  them at the prose positions alone removes the decision, while the emission set ablated at
  the same positions removes 16% of it (at k = 16: prose-time 1.32 vs emission 0.16; the prose-time top-8 alone
  removes 1.00). The emission set acts at the emission (§7.5).

Every one of those statements is a measured, controlled, per-example causal effect, and this
document walks through how each was obtained.

**What the distillation half takes from this.** DT-001 consumed the events (§3), the global sets and their bottom-k
(§6), the read-side categories (§7.4), the prose-time set (§7.5), and the knock-in and forcing-probe instruments
(§4.3, §4.6), all re-measured on the shortlist as HD-002 (§7.6); §9 maps each to its consumer. Its findings (DT-001
§6.5) rest on P2C, because Phase 1 is already at ceiling in the students (DT-001 §6.3), and they take four results of
this document as premises: (i) the teacher's event positions — the tokens of §3, with the chapter settled in the few
tokens before the letter (§5) — are where its decisions are made and carried; (ii) the P2C global set has causal
standing (§6.3–6.4); (iii) the most negatively attributed heads oppose the decision (§6.3 reading 3, §6.4 reading 5,
§7.4), which is how DT-001 reads its bottom-40 arm; (iv) the teacher reference values for M3, M4, M5 and the prefix
share, which are HD-002's (§7.6).

---

## 1. Setup

**Task.** Assign ICD-10-CM diagnosis codes to an ICU discharge summary (MIMIC-IV). The prompt
lists the complete assignable inventory — **5,651 codes with descriptions** — then the note,
then the instruction. Prompts are ≈ 106,000 tokens.

**Model.** Qwen3-14B in thinking mode, bf16, YaRN ×4 (context 163,840), sampling temperature
0.6. 40 layers × 40 heads = **1,600 attention heads**.

**Corpus.** 100 teacher traces over 94 distinct notes (TR-006), chosen to span 235 ICD-10
blocks and 21 of the 22 ICD-10-CM chapters. The unit of analysis is the trace, called a note below. Micro-F1 0.168,
precision 0.246, recall 0.128 over all 100 traces, all valid (0.170 / 0.260 on the 70 traces generated for TR-006 and
0.165 on the 30 carried over from TR-005c — the LOGBOOK's 0.170 is the 70-trace figure; recomputed from the records
2026-09-24). Traces are several thousand tokens of reasoning followed by a JSON answer.

**Where the instrument runs.** One forward pass builds a KV cache per note; every subsequent
measurement is a single-token forward (72 ms on an H200, ~100 ms on an RTX Pro 6000) or a
forward + backward at one position. Five passes over the corpus: the attribution pass (every
event on every note, **6.3 GPU-hours**) and the faithfulness pass (global-set necessity,
knock-in sufficiency, exact refinement of the contrastive events; ≈ 7,000 single-token
forwards per note, **≈ 12 GPU-hours**). A third pass read the attention rows of a 68-head panel at the
same events (one prefill with Q/K capture per note; **≈ 1 GPU-hour**). A fourth pass located
where in the reasoning each chapter decision is made and attributed every head at every
position of a 64-token window there (≈ 900 short forwards and 25 forward + backward passes
per note; **≈ 9.3 GPU-hours**, B200 only — the multi-position backward retains the expanded
keys and values of every layer, 130 GiB), and a fifth tested the resulting head set at those
positions and read its attention there (**≈ 3 GPU-hours**). Each pass ran in
under five hours of wall time on two to seven lanes.

---

## 2. Why the anchor-cosine instrument was retired (disclosure for App. B)

The earlier draft's Phase-1 score, `CoarseScore(h) = E_q[ κ(α^h_q) · cos(Δ^h(q), c_anchor) ]`, asks
whether a head's write into the residual stream *points toward a direction we chose*. Four
runs (CS-001 → CS-004, LOGBOOK §6) established, with controls:

- The draft's `c_anchor` (a centroid of the note's gold-code embeddings) is not a well-formed
  object on real notes: 100/100 notes span more than one ICD chapter (median 8), and the score
  passes **6/100** notes against 5 expected by chance. A per-concept maximum does better
  (19/100) but diffusely — 209 heads shift together, none recurs.
- Every head has a **stable idiosyncratic alignment with any fixed direction**, so per-note
  tests on the cosine cannot be calibrated (800/800 discoveries under a complete null, 81.5%
  sign consistency across mentions), and per-note head sets are empty regardless.
- The positive control (a head aligned with the code being emitted) passes 44/100 notes with
  a 200-draw null, against 73/100 with the earlier 20-draw null — the size of the null matters.
- The only robust readout was cross-note recurrence, which found **two heads** (L27H17 in
  42/100 notes, L11H10). HD-001 later measured their causal effect on the decision: ranks
  **128 and 364** of 1,600. The recurrence was real as a correlation and was about something
  other than the decision.

The replacement was already in the earlier draft: its Phase-2 score contains `Δ^h(q) · ∂margin/∂h_final(q)`
— a head's first-order *causal effect on the model's own logit margin*. HD-001 makes that the
instrument for both phases, grounds the margins at the token level where they are mechanical,
and validates every set by intervention. The numbers above are the disclosure the paper needs
for the change.

---

## 3. Decisions are tokens

Qwen3 tokenises an ICD-10-CM code as **one chapter-letter token followed by one token per
character**: `N18.9` → `' N' '1' '8' '.' '9'`. Verified on the tokenizer: all 25 chapter letters
present in the inventory and all 36 characters used by codes are single tokens, in both the
leading-space and bare variants.

Throughout, a code's **chapter** is its first letter, the *chapter letter*: "the emitted chapter's lines" of region
lift (§7.4) are the inventory lines sharing the emitted letter. Letters map imperfectly onto the 22 ICD-10-CM
chapters (A–B, S–T and V–Y each form one chapter; D and H are each split across two); where a true ICD-10-CM chapter
is meant (§1's "21 of the 22"), it is named as such.

That gives the two phases the earlier draft argued for a concrete, mechanical footing:

| event | the decision | position *q* | target | competitors | count over 100 traces |
|---|---|---|---|---|---|
| **P1** (Phase 1, coarse) | which *chapter* (first letter) — i.e. which region of the label space | the input token whose *output* is the letter | the emitted letter | the other chapter letters in the inventory (same spacing variant) | **2,064** (96.9% of 2,131 first mentions; 67 excluded for tokenisation) |
| **P2** (Phase 2, refine) | which category / subcode *within the prefix so far* | the input token whose output is the character | the emitted character | characters that continue the prefix to some *other* inventory code (skipped when none) | **7,688** (4,587 in the faithfulness pass: ≤ 50 per note, seeded) |
| **P2C** (Phase 2, contrastive) | same, at the character where the code diverges from a **sibling the trace named earlier** (`N18.9` after `N18.1` — the earlier draft's near-miss) | that character's position | the emitted character | the sibling's character | **3,855** (2,208 with earlier mentions of the code itself; 1,959 in the faithfulness pass: ≤ 40 per note; 92 notes have any) |
| **NULL** (calibration) | no decision | 20 prose positions per trace, ≥ 8 tokens from any code | a *random* chapter letter | the other letters | **2,000** |

Contrastive events are capped at two per (code, sibling) pair — the first mention and the
first repeat (a mention with earlier mentions of the code, S) — which brought them from 9,474 (one note alone had
1,098) to 3,855. Only first mentions are scored for P1 and P2 (2,131 first mentions over the corpus, median 19 per
note); P2C also scores the first repeat per (code, sibling) pair. A first mention is by construction
the moment the model pulls that candidate out of the space. Whether that mention is a fresh
region entry or a within-category contrast is recorded per event (30% are siblings of an
earlier mention).

**The metric.** At every event, `margin(q) = logit(target) − logsumexp(logits of competitors)`.
This is the log-odds the model assigns to the emitted token against its alternatives —
*its own* measure of how decided it is. In the literature this contrast is the standard
patching metric (a logit difference between the correct and a competing completion, as in
the IOI work of Wang et al. 2022); using log-sum-exp over the whole competitor set rather
than one alternative makes it the log-odds of "this chapter vs any other chapter", which is
the coarse decision itself. Positive = the model favours what it emitted; the entropy over
{target ∪ competitors} says how close the call was.

---

## 4. The measurement

### 4.1 Activation patching, and why we mean-ablate

**In the literature.** Activation patching (Vig et al. 2020; the "causal tracing" of Meng et
al. 2022; Heimersheim & Nanda 2024, which the earlier draft cites) replaces one internal activation
with a substitute and reads the change in a downstream metric. It answers a causal question —
*what does the model do without this component?* — rather than a correlational one about what
the component's activation looks like. The substitute matters: zeroing puts the model far off
its training distribution; replacing with the component's **mean** over a reference
distribution (Wang et al. 2022) removes the component's *information* while leaving its
typical contribution to the residual stream in place. We use the per-head mean over all
positions of the same note.

**What we patch.** Each attention layer's output projection `o_proj` takes the concatenation of
its 40 heads' outputs. A hook on that input sees every head of the layer at once and can
replace any head's slice at the scored position — with its mean (ablation) or with a value
taken from another run (knock-in, §4.3). So the unit of intervention is *one head's output at
one position*, and the measured quantity is the change in the decision margin at that position.

**Importance.** `I_h(q) = margin(q) − margin(q | head h mean-ablated)`: the margin the
decision *loses* when the head is removed. Positive = the head supports the decision the model
made; negative = it opposes it.

### 4.2 Attribution patching: all 1,600 heads from one backward pass

**In the literature.** Exact patching costs one forward per head per event — 1,600 forwards
per event here, two minutes at 72 ms each. Attribution patching (Nanda 2023; Syed, Rager &
Conmy 2023) replaces that with a first-order Taylor estimate: the effect of changing a head's
output from `z_h` to `μ_h` is approximately `(μ_h − z_h) · ∂margin/∂z_h`, and one backward pass
gives the gradient for every head simultaneously. Syed et al. report it recovers circuit
components about as well as exact patching in the settings they tested; it is known to
degrade for components with large, nonlinear effects.

**What it does here.** We measured its fidelity on the actual task before trusting it
(self-test: one note, ten chapter decisions, exact patching of all 1,600 heads at each):

| what | first-order attribution | integrated gradients (5 steps) | direct-logit attribution |
|---|---|---|---|
| Pearson with the exact effect, all heads | 0.36 | 0.22 | ≈ 0 (−0.11 … +0.07) |
| Pearson on heads with exact effect above noise | **0.47** | 0.25 | — |
| top-20 by score: share of the exact top-20's effect recovered | **48%** | 29% | — |

So attribution was a **screen, not a measurement**: it ranked well enough to nominate
candidates but not well enough to be the reported number. That verdict was partly the hook's
fault: until the prose-locus pass (§4.6) the leaf tensor was *detached* from the graph at
every layer, which cut every path that runs through a later attention layer — a head's effect
via later layers' queries, keys and values — and left only the direct residual path. With the
graph kept intact the same self-test gives **Pearson 0.84** (0.85 on above-noise heads),
Spearman 0.51, top-20 overlap 16/20 and **92%** of the oracle top-20 effect recovered; the
integrated-gradients variant stays worse (0.63). The rankings in §7.1 were produced under the
cut graph. Chapter and null rankings rest on exact patches. The contrastive ranking used for the sets, the bins
(§6.3–6.4) and the weights is first-order (the attribution pass made no exact patches at contrastive events); its
exact-merged refinement (§7.1, raw I, not NULL-calibrated) is the better estimate of individual effects and
reorders the top. The character ranking is first-order and would improve under the fixed hook (not run, §9).
Integrated gradients — averaging the gradient along a path from the mean-ablated input to the actual one — is
*worse* here, presumably because interpolating every layer at once moves the model off-distribution.
Direct-logit attribution (the head's write projected straight onto the unembedding, Elhage et
al. 2021) is uncorrelated with the exact effect in the self-test; in the full run it *anti*-correlates with
first-order attribution (median per-event Pearson −0.32). These heads act through later layers, not through their
direct path.

**The two-stage score actually used.** Events are visited in decreasing position so the KV
cache is only ever cropped, never rebuilt. At each event: attribution over all 1,600 heads, then
**exact** mean-ablation of the top-40 by |attribution| plus the running global top-16 —
48 exact patches per chapter event, 26 per null event, and the same 56 candidates at every
contrastive event in the faithfulness pass. Importance is the exact effect where measured and
the first-order estimate elsewhere. At the contrastive events, where both are available for
every candidate, the first-order and exact effects correlate at **0.72** (median per event) —
better than at chapter events, but with individual heads mis-estimated up to threefold
(§7.1). The exact-merged ranking is therefore the better estimate of individual contrastive effects; the
contrastive global set tested in §6.3–6.4 and weighted in `head_sets_contrast.json` is the first-order one.

### 4.3 Knock-in: sufficiency by denoising

**In the literature.** Ablation shows a component is *necessary*; it cannot show that a set is
*sufficient*, because everything else is still in place. The standard sufficiency test
(Heimersheim & Nanda 2024 call it *denoising*) starts from a **corrupted run** — a context in
which the model makes a *different* decision — and writes the *clean* run's activations for
the candidate set into it. If the clean decision comes back, the set carried it. The
corruption has to be a real counterfactual: Wang et al. 2022 use a prompt with a different
answer; "resample ablation" (Chan et al. 2022) uses another example from the same
distribution.

**What we do.** For each note, the corrupted context is the **next note in the corpus** (a
different patient), at a matched event: the same event kind, ideally the same input token at
*q* and the same character depth, whose emitted decision is a *different* chapter letter (P1)
or a different character (P2, P2C). The clean note's own token at *q* is run against that
context, and the clean run's per-head outputs at *q* are written in for the heads of the
candidate set. The clean decision's margin is read off. The donor event shared the input
token at *q* for 55% of chapter events, 75% of character events and 95% of contrastive
events, and the character depth for 100% / 87% / 85%; because the clean token is always the
one run, the ceiling below is exact either way.

**The ceiling.** Writing in *all 1,600* heads' clean outputs reproduces the clean residual
stream at *q* — the MLPs then see exactly what they saw in the clean run — so the all-heads
knock-in must equal the clean margin. It does, to the noise floor, on every event of every
kind (median difference 0.000 nats, 10th–90th percentile 0.00–0.00). That is the built-in
proof that the intervention is wired correctly, and it defines the scale:

`recovery(set) = (margin with the set knocked in − corrupted margin) / (all-heads knock-in − corrupted margin)`

0 = still the other patient's decision; 1 = the clean decision fully restored by the set alone.
Events whose ceiling range is under 1 nat are excluded (the corruption did not produce a
different decision there): none of the chapter events, 9% of character events, 29% of
contrastive events.

**How different the corrupted run is.** For chapter events the other patient's context favours
the clean chapter by **−8.74 nats** (median; negative on 99% of events) — the model is
committed to a different chapter. For character events, −3.62 (87% negative). For contrastive
events, −0.38 (54% negative): a same-depth digit decision in another patient's context is
close to indifferent between the clean digit and its sibling, so the contrastive knock-in
measures how far the set moves an undecided context, with a median range of 3.1 nats.

### 4.4 The noise floor

The forward pass is not deterministic on this hardware: six identical single-token forwards
gave a margin standard deviation of **0.046 nats** (range 0.09). Every exact effect is a
difference of two such forwards, so effects below roughly 0.14 (three sigma) are not
individually distinguishable from nothing. Between **71 and 397 heads per event** have exact
effects above that floor — the decision is influenced by many heads, most of them weakly.

### 4.5 Validation built into the hook

Before any run: with no intervention active, the hooked forward is byte-identical to a plain
forward (max logit difference 0); zeroing every head of one layer through the hook equals
zeroing that layer's attention output directly (difference 0); and on a tiny random model
with the same code path, the all-heads knock-in reproduces the clean margin exactly on every
event. The first version of the self-test reported 0.25 differences — that turned out to be
the nondeterminism of §4.4, not the hook, and is what led to measuring it.

### 4.6 Attribution at prose positions: the forcing probe and the window

Everything above measures heads *at the code token*. To measure where the region is decided
and by which heads, two additions were needed.

**The forcing probe.** Crop the cache to an earlier position p, append a short suffix that
makes the model name a code — suffix B, `"\nSo the code here is"` — and read the chapter-letter margin
(target = the letter that was eventually emitted, competitors = the other inventory letters)
at the suffix's last token. That asks the residual stream at p: *which region do you support
right now?* Four wordings were compared at the code token on a two-note pilot and the best
there was taken; on the full corpus the four agree with the emitted letter (margin ≥ 2 nats
at the code token) for 64–73% of mentions, the chosen one for 68% and the best, suffix D
(`" The corresponding ICD-10-CM code is"`), for 73% — a suffix cannot make the
model name a code it was listing without endorsing, which is the probe's known limit (§5).

**The locus.** Walk back from the code token in steps of 8 tokens (up to 512, or the start of
the trace) until the forced margin first drops below θ = 2 nats, record four more steps for
the shape, then refine the last transition to the token. The locus p* is the earliest
position from which the forced margin *stays* ≥ θ up to the code token. A mention whose locus
falls at or before the end of the previous mention's code is **inherited** — the region was
settled with an earlier code — and is counted, not attributed.

**Window attribution.** One forward of the 64 tokens ending at p* plus the suffix against the
cropped cache, with every head's output at every one of those positions exposed as a
gradient leaf, and one backward from the forced margin. `A[p, h] = (μ_h − z_h(p)) · ∂margin/∂z_h(p)`
is the first-order effect of mean-ablating head h at position p on the decision made there.
Heads at the **window positions** are the prose-time computation; heads at the **suffix
positions** are its transport into an emission — the same distinction as §5's question, now
per head. NULL events (20 prose positions per trace with a random letter as target) get the
same window and define the noise floor: prose-time importance is reported as `I_c = I − I_NULL`
summed over window positions, transport importance likewise over suffix positions.

**Exact validation at the locus.** Over the same positions, exact mean-ablation of the
emission-time global chapter set (top-8/16/40 of §6.2), the event's own top-k by window
attribution, random-k and bottom-k; and, at k = 16, the two sets restricted to the window
positions only and to the suffix positions only. A second pass (§7.5) then ablates the
*global* prose-time set — a fixed set, not fitted to the event — at the window positions,
against random and bottom controls, and reads its attention at the locus in the natural
context (no suffix).

Cost: the probes are short forwards against the cropped cache (≈ 0.1 s), 4–9 per mention;
the window backward retains the GQA-expanded keys and values of every layer, 130 GiB at 111k
tokens, so this pass ran on B200s. The cache is never snapshotted: it is cropped and, when a
later event needs more of it, regrown from the token ids.

---

## 5. Where the chapter is decided

### 5.1 Step 0 — is the chapter decision live at the code token?

Before scoring ≈ 15,600 events, the plan required checking that the letter is a decision and
not a copy of one made earlier in the reasoning. Over all 100 notes:

| event | margin p10 | median | p90 | entropy (median) | share with margin < 5 | share negative |
|---|---|---|---|---|---|---|
| P1 letter | +0.74 | **+6.02** | +10.85 | 0.02 | 42% | 6% |
| P2 character | −0.49 | +2.76 | +9.19 | 0.26 | 68% | 15% |
| P2C vs sibling | 0.00 | +3.38 | +8.00 | 0.15 | 66% | 10% |
| NULL | −10.44 | −4.95 | −2.68 | 1.80 | 100% | 99% |

**Reading it.** A median margin of 6 nats means the emitted letter carries about 99.8% of the
probability among letters: at the code token the *chapter is usually a foregone conclusion*.
Character decisions are far more often live (68% under 5 nats, 15% actually against the
emitted character — the sampled token was not the model's favourite). The NULL row confirms
the contrast behaves: a random letter at a prose position sits at −5 nats with high entropy.

### 5.2 The locus, on every mention of every note

The forcing probe of §4.6 was run on all 2,064 chapter mentions (median 21 per note; 18,400
probes in all):

| where the chapter is decided | all | gold codes | wrong codes | previous code, same chapter | previous code, other chapter | first code of the note |
|---|---|---|---|---|---|---|
| n | 2,064 | 226 | 1,838 | 906 | 1,058 | 100 |
| at the code token (d = 0) | 2% | 2% | 2% | 1% | 4% | 1% |
| **in the window** (d ≥ 1) | **36%** | **59%** | 34% | 12% | 54% | **71%** |
| inherited from an earlier code | 29% | 23% | 30% | **67%** | 0% | 0% |
| probe failure (not decisive even at the code token) | 32% | 15% | 34% | 20% | 42% | 27% |
| censored (decisive 512 tokens back) | 0.3% | — | — | — | 1% | 1% |

For the 750 mentions decided in the window, the distance d from the locus to the code token
is **median 7 tokens** (p10–p90 1–55): 413 within 8 tokens, 118 at 9–16, 151 at 17–64, 68 at
65–512. The first code of a note is decided further back (median 23). Per note, the window
share is 37% (p10–p90 21–55%), the inherited share 26% (0–42%).

**The note alone.** With the cache cropped to the end of the prompt — nothing written yet —
the forced margin is decisive for the emitted letter of 3% of mentions, 12% of first codes,
13% of gold first codes (median −3.6 nats). The region is not read off the note; it is
written down in the reasoning.

**How sharp, and how robust.** Across the 8-token step where the forced margin crosses θ it
jumps by a median of **+8.25 nats**; the curve flickers back above θ at some earlier grid
point for 21% of mentions, so "earliest position from which it *stays* decisive" is the
right definition and the 8-token grid is fine enough. Lowering θ to 1 or raising it to 3
moves the share decisive at the code token from 68% to 77% / 60%.

**What the earlier probe had seen.** The 8-note probe of the first run (LOGBOOK, `#### HD-001` run record, Step 0b
locus probe) reported the chapter "carried from earlier prose" for 35% of mentions. On the full corpus that mass is
the **inherited** row: two-thirds of the mentions whose previous code shares the chapter, and
63% of the sibling-of-a-prior mentions, are decided with the earlier code and never
re-decided. It is not evidence of narrowing far upstream.

**The probe's limit.** For 32% of mentions the model does not name the emitted letter even
with the cache cut one token before it — 34% of wrong codes, 15% of gold ones. The suffix asks
for *the* code, and the model answers with its best-supported one; a mention it is listing
without endorsing (a differential, a rejected candidate) does not register. Those mentions
are excluded from everything below, so the locus results are about endorsed mentions.

### 5.3 What the locus token is

Trace tokens were classed by the word they belong to: a word from the emitted code's own
inventory description (4+ letters, structural words like "unspecified" removed), a word from
another description in the same chapter, a word from a description in another chapter, part
of a code string, punctuation, or other prose.

| class of the locus token | base rate over window tokens | at the locus (d ≥ 1) | lift |
|---|---|---|---|
| word of the emitted code's own description | 2.3% | **32.0%** | **13.8** |
| word of another description in the same chapter | 5.4% | **22.4%** | 4.2 |
| other prose | 48.0% | 34.7% | 0.7 |
| word of a description in another chapter | 15.8% | 4.8% | 0.3 |
| punctuation | 13.9% | 3.7% | 0.3 |
| inside a code string | 14.5% | 2.4% | 0.2 |

A third of the loci are a word of the emitted code's own inventory description, and over half (54%) are a
description word from the emitted code's chapter — the model commits to the region at the moment it writes
"hypertension", "sepsis", "fracture", a median of seven tokens before it types the letter.

**Consequence for the rest of the document.** Attribution at the code token (§6–7.4)
measures the heads that *execute* the region decision at emission; the locus attribution
(§7.5) measures the ones that *make* it, a median of seven tokens earlier, at the locus. §7.5
shows they are different heads.

---

## 6. The global sets: calibration, necessity, sufficiency, recurrence, sparsity

### 6.1 Averaging, and the uncertainty on it

Per note, a head's importance for a phase is the mean of `I_h(q)` over that note's events of
the phase. The global importance is the mean over the 100 notes — the paper's expectation over
examples and positions.

**Bootstrap confidence interval.** *Usually:* resample the units with replacement many times,
recompute the statistic, report the 2.5th–97.5th percentiles (Efron 1979); it gives an
interval without assuming a distribution. *Here:* the unit is the note (notes are independent;
events within a note are not), 1,000 resamples, and every head in the tables below has a 95%
interval that excludes zero.

**One-sample *t* across notes.** *Usually:* tests whether a mean differs from zero, with the
sample's own spread as the yardstick, valid when the units are independent. *Here:* used to
get a p-value per head for "importance > 0" from the 100 per-note means. (Bootstrap
percentile p-values were tried first and were too coarse at n = 100 to feed a multiple-
comparison correction — 13 "discoveries" on pure noise in a synthetic check.)

### 6.2 Calibration: run the whole procedure where there is no decision

**What a null is for.** A ranking procedure over 1,600 heads will always produce a top-20. The
question is whether the top-20 reflects the *decision* or reflects the procedure. The check is
to run the identical procedure on positions where no decision is being made and see what it
"finds". That is what the NULL events are: prose positions, a random letter as target.

**Benjamini–Hochberg (BH) false-discovery-rate control.** *Usually:* when testing many
hypotheses, BH picks a p-value threshold so that the *expected fraction* of false positives
among the rejected set is at most *q* (Benjamini & Hochberg 1995) — the right control when you
want a *set* and can tolerate a few mistakes in it, unlike Bonferroni which controls the chance
of *any* mistake. *Here:* under a complete null it should reject essentially nothing.

**What happened.** On NULL events the raw procedure rejected **309 positive and 282 negative
heads** at *q* = 0.05, and the null top-16 effects averaged 0.16 nats against 0.26 at real
decisions. The *raw* discovery counts are therefore not reportable as a set of decision heads.

**The diagnosis.** Some heads have a *generic* effect on the letter logits — sharpening or
flattening the output distribution — and a generic effect moves any letter margin at any
position, consistently. That is the same class of problem the anchor-cosine had (a stable
per-head offset), appearing on the causal side.

**The fix, and its proof.** Report **decision-specific importance**: `I_c = I_P1 − I_NULL`, per
note, so each head's generic effect is subtracted out. Then calibrate *that* procedure the
same way — contrast one half of the NULL events against the other half. Result: **0 positive,
0 negative discoveries.** The contrast is calibrated. And the decision heads and the generic
heads turn out to be *different heads*: the raw and null rankings are unrelated (Spearman
−0.25; zero overlap in the top-16, one head in the top-40), and the raw top-10 keep their exact
ranks under the contrast. Under the calibrated contrast, **429 heads have I_c > 0 and 546 have
I_c < 0** at *q* = 0.05 — consistent, real effects in both directions, not a sparse set; the
sparse set is a matter of *magnitude* (§6.6), not significance. **The ranking by `I_c` per
phase is the global set** used in everything that follows; its weights are `softmax(I_c/τ)`
over the top-k, with τ the standard deviation of the top-k importances, so the leader gets
0.81 of the weight at k = 3 for chapters and 0.66 for contrastive (P2C) events. At the top-40 operating point L39H38
still holds 0.742 / 0.813 / 0.444 of the weight (P1 / P2 / P2C): HD-001's pooled top-40 is close to one head. On
the shortlist (HD-002, whose sets the distillation used) the weights are spread out (P1 / P2 / P2C leaders L27H11
0.254, L39H10 0.303, L39H29 0.215).

### 6.3 Necessity: ablate the global set, per example

**In the literature.** Circuit-discovery work validates a proposed component set by
*intervening on it* and measuring how much of the model's behaviour disappears (Wang et al.
2022; Conmy et al. 2023). The earlier draft's Phase-1 figure does this with cumulative bins of
top-ranked heads (Top 3, 8, 16, 40, 100) against random and low-ranked count-matched controls —
on a metric (`Focus`, a cosine to `c_anchor`) that §2 showed is not well-formed. HD-001 runs
the identical bin protocol on the model's own margin, **at every event of every note**, with
four count-matched sets at each bin size: the **global** top-k of §6.2 (the set distillation
consumes), the **note's own** top-k (its own events' importances), **random** heads, and the
global **bottom**-k (the most negative `I_c`).

Reported: the fraction of the clean margin destroyed when the set is exactly mean-ablated
(1 = margin gone; > 1 = decision flipped), as the median over notes of each note's mean.

**Chapter decisions (P1, 2,064 events, 100 notes):**

| k | global top-k | note's own top-k | random-k | global bottom-k | notes global > random | notes global ≥ own |
|---|---|---|---|---|---|---|
| 3 | 0.24 | 0.30 | 0.00 | −0.15 | 92 / 100 | 38 |
| 8 | **0.62** | 0.63 | 0.00 | −0.36 | 95 / 100 | 47 |
| 16 | **0.88** | 0.91 | 0.02 | −0.05 | 97 / 100 | 36 |
| 40 | **1.24** — flips | 1.26 | 0.04 | +0.89 | 100 / 100 | 52 |
| 100 | 1.60 | 1.45 | 0.09 | +1.57 | 100 / 100 | 72 |

**Character decisions (P2, 4,587 events, 100 notes)** and **contrastive decisions (P2C, 1,959
events, 92 notes)**, same layout:

| k | P2 global | P2 own | P2 random | P2 bottom | global > random | P2C global | P2C own | P2C random | P2C bottom | global > random |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.41 | 0.55 | 0.01 | −0.04 | 95 / 100 | 0.26 | 0.45 | 0.00 | −0.06 | 90 / 92 |
| 8 | **0.78** | 1.10 | 0.00 | −0.18 | 98 / 100 | **0.63** | 0.75 | 0.00 | −0.06 | 90 / 92 |
| 16 | **1.10** | 1.38 | 0.06 | +0.11 | 97 / 100 | **0.72** | 0.84 | −0.01 | −0.12 | 90 / 92 |
| 40 | 1.61 | 1.81 | 0.06 | +0.76 | 97 / 100 | **0.86** | 0.97 | 0.04 | −0.50 | 90 / 92 |
| 100 | 2.21 | 2.14 | 0.26 | +1.41 | 99 / 100 | 0.89 | 1.00 | 0.07 | −0.16 | 90 / 92 |

**Sign test.** *Usually:* counts how often one condition beats the other across paired units
and asks whether that count could arise by coin-flipping; it makes no assumption about the
size of the differences. *Here:* the unit is the note; "global top-k destroys more than
random-k" wins at every k on 92–100 of 100 notes for chapters and characters and on 90 of 92 for contrastive
events, p ≈ 0. The causal standing is not an average hiding a few strong notes; it holds on essentially every note.

**Readings.**
1. *Necessity is sharp, for every decision type.* Eight global heads take 62% of the chapter
   margin, 78% of the character margin, 63% of the contrastive margin; forty flip the chapter
   and character decisions. Count-matched random heads do nothing.
2. *The global set loses nothing against the note's own ranking* for the chapter decision
   (0.62 vs 0.63 at k = 8; "global ≥ own" is a coin flip across notes). For characters the
   note's own ranking is somewhat stronger (1.10 vs 0.78 at k = 8): a note's own ranking is
   fitted to the very events it is tested on, from ~70 events rather than ~19, so this is the
   expected overfit. It carries over to sufficiency for characters too (0.59 vs 0.48 at k = 8). Only for the
   chapter decision does the global set beat the note's own ranking on knock-in consistently (k ≥ 8; for
   contrastive events only at k = 8, §6.4).
3. *The bottom-ranked heads oppose the decision.* Removing the 8 most negative heads *raises*
   the chapter margin by 36%. The negative tail of the importance distribution is real —
   heads that push toward competing chapters — which is why §6.2's negative discoveries are
   effects, not noise. (At k = 40–100 the bottom set is large enough to include heads with big
   generic effects, and removing it destroys the margin too.)
4. *Spread.* Across notes, the chapter global top-8 destroys between 0.30 (10th percentile)
   and 1.79 (90th) of the margin; the ratio is unstable on the few notes whose clean margins
   sit near zero, which is why medians rather than means are reported. For character events
   the tail is heavier (15% of character margins are negative, §5); the medians stand.
5. *Isolation is not a sufficiency test.* Keeping only the top-k and mean-ablating the other
   ~1,560 heads at the position *flips* the margin (what remains is −0.6 of the clean margin at every k — patched over
   clean, not a share destroyed — measured in the attribution pass with each note's own ranking, where the necessity bins read
   0.29 / 0.62 / 0.88 / 1.22 / 1.42 with top > random on 96–100 of 100 notes — the same
   picture as the global set above). That removes the residual stream's base, not just the competitors; the
   sparse set is necessary on top of a broad base. Sufficiency is tested by knock-in (§6.4).

### 6.4 Sufficiency: knock the global set into another patient's context

The same four sets, written from the clean run into the corrupted run of §4.3 at the same bin
sizes. Reported: recovery of the clean decision (0 = the other patient's decision stands; 1 =
the clean decision fully restored), as the median over notes of each note's mean.

| k | **P1 global** | P1 own | P1 random | P1 bottom | global > random | **P2 global** | P2 own | P2 random | P2 bottom | **P2C global** | P2C own | P2C random | P2C bottom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.16 | 0.18 | 0.00 | −0.16 | 100 / 100 | 0.24 | 0.33 | 0.00 | −0.45 | 0.05 | 0.35 | 0.00 | −0.33 |
| 8 | **0.67** | 0.45 | 0.00 | −0.28 | 100 / 100 | **0.48** | 0.59 | 0.01 | −0.54 | **0.69** | 0.63 | 0.00 | −0.54 |
| 16 | **0.76** | 0.61 | 0.02 | −0.48 | 100 / 100 | **0.64** | 0.69 | 0.01 | −0.63 | **0.73** | 0.76 | 0.00 | −0.56 |
| 40 | **0.86** | 0.78 | 0.04 | −0.30 | 100 / 100 | **0.79** | 0.82 | 0.02 | −0.81 | **0.85** | 0.87 | 0.02 | −0.63 |
| 100 | **0.96** | 0.89 | 0.09 | −0.33 | 100 / 100 | **0.89** | 0.91 | 0.05 | −0.80 | **0.94** | 0.98 | 0.05 | −0.78 |

Global > random on 100/100 notes for P1 and P2 at every k, and on 92/92 (k ≥ 8) or 80/92
(k = 3) for P2C; sign-test p ≈ 0 throughout.

**Readings.**
1. *Eight heads carry two thirds of a chapter decision into a context committed to another
   chapter.* The other patient's context is 8.7 nats against the clean chapter; the global
   top-8's clean outputs, and nothing else from the clean run, bring the margin 67% of the way
   back. Forty heads bring 86%, a hundred 96%. Across notes the top-8 recovery lies between
   0.56 (10th percentile) and 0.74 (90th), above 0.5 on 99 of 100 notes — the tightest
   statistic in this document, because the ceiling normalisation removes the per-note scale.
2. *The jump is between three and eight heads.* Three heads recover 16%; eight recover 67%.
   Heads four to eight of the chapter ranking (L38H24, L28H21, L26H37, L27H11, L27H13) act
   jointly with the top three; the decision is carried by the set, not by its leader.
3. *For the chapter decision at k ≥ 8 the global set is a better carrier than the note's own ranking* (0.67 vs 0.45
   at k = 8). A ranking fitted to a note's own ~19 events picks up heads that were necessary
   on those events by happenstance; the cross-note ranking picks the heads that carry the
   decision as such. On knock-in the note's own ranking is better for characters at every k (on necessity at every k
   but 100, where the global set destroys more, 2.21 against 2.14, §6.3), and for contrastive events at every k
   except 8. The case for global sets as the distillation target therefore rests on identifiability
   (per-note sets are not identifiable, CS-004), calibration (§6.2), knock-in within 0.04 of the note's own ranking
   at the top-40 operating point for characters and contrastive events (0.79 vs 0.82, 0.85 vs 0.87), and a
   top-40 largely shared across candidate presentations (31–32 of 40 with HD-002, §7.6).
4. *Character and contrastive decisions behave the same way,* with the global top-8 recovering about half
   of a character decision and two thirds of a contrastive one, and forty heads recovering
   about 80% of either. For the contrastive events the global top-3 is not enough (5%) while
   the note's own top-3 is (35%): the first-order ranking put L30H11 second, and §7.1's exact
   refinement shows the top of the contrastive set is broader than three heads.
5. *The bottom sets push the wrong way* (recovery −0.3 to −0.8): writing in the most negative
   heads' clean outputs moves the corrupted context further from the clean decision. They are
   the heads that argue for the alternative.
6. *Random heads carry nothing* (0.00–0.09 at every k). The recovery is not a side effect of
   restoring any 8 or 40 dimensions of the residual stream.

Together with §6.3: the global per-phase set is **necessary** (its removal destroys the
decision) and **sufficient in the denoising sense** (its clean outputs alone restore the
decision in a context that had made a different one), on essentially every note, for all three
decision types.

### 6.5 Recurrence: is the set the same set on every note?

**Binomial test with Bonferroni.** *Usually:* if each note's top-20 were a random draw of 20
from 1,600 heads, a given head would appear with probability 20/1,600 = 1.25%, so the count of
notes in which it appears is Binomial(100, 0.0125); Bonferroni multiplies the tail
probability by the 1,600 heads scanned so that a head is called recurrent only if it would
survive being searched for among all of them. *Here* (each note's top-20 by raw importance I, not NULL-calibrated;
computed by the raw readout, `READOUT.log`): **41 heads survive**; expected under chance, 1.25 of 100 notes per head.

| head | notes in top-20 | head | notes in top-20 |
|---|---|---|---|
| **L39H38** | **100 / 100** | L26H18 | 78 |
| **L39H13** | **100 / 100** | L27H13 | 75 |
| L26H36 | 95 | L27H11 | 74 |
| L26H37 | 94 | L24H1 | 71 |
| L28H21 | 84 | L39H10 | 68 |

### 6.6 Sparsity: how many heads is "the set"?

*Usually:* rank components by effect and count how many are needed to account for a fixed
share of the total. *Here*, counting only heads above the calibration noise floor (the 95th
percentile of |null-half contrast|, 0.004 nats): **289 chapter heads are above the floor and
92 carry 80% of the decision-specific importance**; per note (raw I above the note's own NULL floor, raw
readout), median 64. About 5% of the
model. Not three heads, not diffuse — and consistent with the bins: importance is not additive
under ablation, so forty heads flipping the decision, forty heads restoring 86% of it, and
ninety heads carrying 80% of summed importance are the same picture from three sides.

---

## 7. The heads: phase structure, layers, read side, prose-time set

### 7.1 Per phase

Decision-specific importance `I_c` in nats (mean over 100 notes; every 95% CI excludes zero),
with the rank among 1,600 heads in parentheses. Chapter importances are exact for every
candidate; character importances are first-order; contrastive importances are shown twice —
as ranked (first-order) and after exact refinement of the 56 candidates at every contrastive
event.

| head | P1 letter | P2 character | P2C vs named sibling | profile |
|---|---|---|---|---|
| **L39H38** | **0.91** (1) | **0.97** (1) | **0.62** (1) | shared — the emission head |
| L39H13 | 0.47 (2) | 0.12 (17) | 0.02 (68) | chapter, some character |
| **L26H36** | **0.43** (3) | 0.08 (29) | 0.04 (28) | **chapter-specific** |
| L38H24 | 0.39 (4) | 0.27 (7) | 0.27 (5) | shared |
| L28H21 | 0.36 (5) | 0.27 (6) | 0.11 (14) | shared |
| **L26H37** | **0.29** (6) | 0.10 (21) | 0.05 (22) | **chapter-specific** |
| **L27H11** | **0.24** (7) | 0.06 (44) | 0.04 (32) | **chapter-specific** |
| **L27H13** | **0.21** (8) | 0.08 (34) | 0.03 (37) | **chapter-specific** |
| L35H18 | 0.21 (9) | 0.13 (16) | 0.14 (11) | shared |
| L39H29 | 0.19 (10) | 0.31 (3) | 0.31 (3) | shared, character-heavy |
| L37H6 | 0.19 (11) | 0.28 (5) | 0.28 (4) | shared |
| L26H18 | 0.18 (12) | 0.06 (47) | 0.02 (74) | chapter-specific |
| L39H10 | 0.18 (13) | **0.42** (2) | 0.24 (7) | shared, character-heavy |
| L39H37 | 0.05 (72) | **0.29** (4) | 0.07 (18) | **character-specific** |
| L39H12 | −0.07 (1580) | **0.27** (8) | 0.24 (6) | **character-specific** |
| L38H22 | −0.06 (1572) | **0.23** (10) | 0.22 (8) | **character-specific** |
| L36H10 | 0.06 (59) | **0.24** (9) | 0.02 (64) | **character-specific** |
| **L30H11** | −0.02 (1500) | −0.08 (1588) | **0.51** (2) | **contrastive-specific: fires only when a named sibling must be ruled out** |
| L38H39 | −0.02 (1485) | −0.04 (1565) | 0.19 (9) | contrastive-specific |

Correlation of `I_c` across all 1,600 heads: P1–P2 0.75, P1–P2C 0.63, P2–P2C 0.80; top-40
overlaps 25, 24 and 26 of 40. **The structure is a shared core that writes the code string,
plus phase-specific heads around it**: mid-layer heads (L26–L28) for the chapter, final-layer
heads (L36–L39) for the characters, and L30H11 — ranked 1,500 of 1,600 on the chapter decision
— jumping to second when the decision is against a specific previously named alternative.
That is the paper's two-phase claim, with the phases defined by *decision type*; §7.5 then locates where in the
trace the chapter decision is made.

**The contrastive set after exact refinement** (raw importance, mean over 92 notes, exact
where measured for the 56 candidates per event; the first-order ranking above was the screen):

| rank | head | I (exact-merged) | 95% CI | first-order I | rank by first-order contrast |
|---|---|---|---|---|---|
| 1 | **L39H12** | **0.64** | [0.54, 0.75] | 0.19 | 6 |
| 2 | **L39H10** | **0.36** | [0.29, 0.42] | 0.23 | 7 |
| 3 | **L30H11** | **0.28** | [0.25, 0.32] | 0.53 | 2 |
| 4 | L39H38 | 0.22 | [0.20, 0.25] | 0.25 | 1 |
| 5 | L39H29 | 0.16 | [0.14, 0.19] | 0.16 | 3 |
| 6 | L39H25 | 0.14 | [0.13, 0.16] | 0.14 | 10 |
| 7 | L38H39 | 0.12 | [0.11, 0.14] | 0.21 | 9 |
| 8 | L28H21 | 0.05 | [0.04, 0.06] | 0.06 | 14 |

These are raw importances (not NULL-calibrated) and are not comparable with the I_c columns above; in the paper they go in
a separate column labelled raw I.

Under BH at *q* = 0.05, 313 heads have positive exact-merged contrastive importance across
notes (consistent small effects, as for the chapter set in §6.2; the set is again a matter of
magnitude). First-order attribution *under*-estimated L39H12 threefold and *over*-estimated L30H11
twofold; the top-40 sets overlap 33/40 and all eight heads above are in both. The reading of
the contrastive phase stands — L30H11 and L38H39 remain contrastive-specific (ranks ~1,500 on
chapter and character decisions) — with two final-layer character heads, L39H12 and L39H10,
carrying the largest exact effect at the divergence character. Together this is why the
contrastive global top-3 is not sufficient while the top-8 is (§6.4).

### 7.2 Where the Phase-1 heads are

Of the 40 highest-importance chapter heads:

| layers | heads in top-40 | share of top-40 importance |
|---|---|---|
| 0–11 | **0** | 0% |
| 12–23 | 2 | 2% |
| 24–31 | **24** | **53%** |
| 32–39 | 14 | 45% |

The earlier draft reported Phase-1 heads in layers 1–6 of Llama-3.3-70B. For Qwen3-14B at the
emission token, **the region decision is executed mid-to-late.** At the prose locus (§7.5)
the picture shifts one block earlier — the top-40 prose-time heads are 31 in layers 12–23
(75% of the importance) and 9 in layers 24–31, still none in layers 0–11 — so the narrowing
is a mid-layer computation and its transport a late one. The early-layer claim as stated is
not supported for this model at either position.

### 7.3 The earlier draft's Phase-2 QK term (retired)

The earlier draft's RefineScore multiplies OV-helpfulness by a "loop-back" term — the head's query at
a refinement position against its keys at the earlier mentions of the code (S) minus those of the near-miss (N).
Computed as written, at the 2,208 contrastive events with earlier mentions of the
code: the term tops out at **0.02** and its top-20 is a flat block of layer-34/35 heads with
near-identical values — a layer-wise property, not head-specific re-attention. RefineScore
products are ~10⁻³ (L28H21 first). The structure in Phase 2 lives in the OV half (§7.1); the QK
half as defined does not discriminate here.

### 7.4 What the heads read: the QK side of the same heads

**In the literature.** Reading a head's attention pattern — which positions it attends to —
is the oldest interpretability tool (Clark et al. 2019; Voita et al. 2019) and, since Elhage
et al. 2021, is understood as the QK half of the head, distinct from what the head writes (the
OV half that §4–6 measured). On its own an attention pattern proves nothing about function.
Here it is read on heads whose function is already established causally, against the same
random and bottom-ranked controls, and linked event by event to the head's measured effect.

**What was measured.** A fixed panel of 68 heads — the global top-16 of each phase, the global
bottom-16 of the chapter and contrastive rankings, and 16 random heads — at every chapter
event, every contrastive event of the faithfulness subset and the same character subset. For
each head at each event: the causal attention row at *q*, decomposed over what the key
positions *are*: the emitted code's own inventory line; the other lines of its 3-character
category; the other lines of its chapter; other chapters' lines; the note; the instruction;
earlier trace mentions of the same code, of the named sibling, of other codes; the characters
of the code being written so far; prose; the attention sink (first 8 tokens); template.
**Region lift** = the share of the head's block mass that falls on the emitted chapter's lines,
divided by that chapter's share of block tokens: 1 = reads the inventory indifferently, 9 =
nine times its token share. `n_eff` is the effective number of block tokens attended (the
inverse participation ratio; the block is 104,712 tokens on every note, 98% of the ≈ 106,600-token prompt, so 23
means a handful of lines).

**Group level** (median over notes of per-note means; top > random by sign test):

| kind | top-16 lift | random-16 | bottom-16 | top > random | top-16 on sink / block / note / prose |
|---|---|---|---|---|---|
| P1 chapter | **3.54** (p10–p90 2.7–4.9) | 0.87 | 3.11 | 100 / 100 | 0.10 / 0.28 / 0.07 / 0.38 |
| P2 character | **4.08** | 1.32 | — | 100 / 100 | 0.11 / 0.37 / 0.02 / 0.16 (+ 0.25 on the code's own characters) |
| P2C contrastive | **3.94** | 1.89 | 3.61 | 92 / 92 | 0.07 / 0.32 / 0.02 / 0.14 (+ 0.25 on the code's own characters, random 0.15; + 0.07 on the sibling's earlier mentions) |

Region selectivity is a property of heads that *matter*, with either sign: the bottom-16
(the heads that oppose the decision) read the emitted region as selectively as the top-16.
What a head reads does not say which way it writes; the write side (§6) does.

**Two families inside the chapter set.** Per head, medians over notes; "on region" is the
share of the head's *total* attention on the emitted chapter's inventory lines (the random
panel puts 0.03 there); `r` is the Pearson correlation, across the head's 2,064 events,
between its on-region share and its measured importance at that event:

| head | I_c | on region | on prose | on sink | lift | n_eff | r(region, importance) | family |
|---|---|---|---|---|---|---|---|---|
| **L26H36** | 0.43 | **0.47** | 0.03 | 0.00 | **9.4** | 23 | **+0.44** | region reader |
| **L28H21** | 0.36 | **0.45** | 0.01 | 0.00 | **9.1** | 44 | **+0.35** | region reader |
| **L26H37** | 0.29 | 0.17 (+0.23 note) | 0.34 | 0.00 | **8.7** | 56 | +0.29 | region reader |
| **L26H18** | 0.18 | 0.06 (+0.25 note) | 0.48 | 0.00 | 6.1 | 60 | +0.22 | region reader |
| **L24H1** | 0.17 | 0.16 | 0.30 | 0.00 | 5.0 | 38 | +0.11 | region reader |
| L25H28 | 0.17 | 0.09 | 0.30 | 0.05 | 3.2 | 70 | +0.32 | mixed |
| **L39H38** | 0.91 | 0.00 | **0.84** | 0.00 | 1.1 | 727 | +0.06 | prose reader |
| **L39H13** | 0.47 | 0.00 | **0.73** | 0.17 | 1.2 | 1,950 | −0.10 | prose reader |
| **L38H24** | 0.39 | 0.01 | **0.79** | 0.02 | 1.0 | 32 | −0.12 | prose reader |
| **L27H11** | 0.24 | 0.00 | **0.78** | 0.00 | 2.5 | 54 | −0.01 | prose reader |
| L27H13 | 0.21 | 0.02 | 0.52 | 0.03 | 0.5 | 24 | −0.08 | prose reader (+0.32 on other chapters) |
| L39H29 | 0.19 | 0.01 | 0.52 | 0.35 | 0.9 | 355 | −0.03 | prose reader |
| L35H18 | 0.21 | 0.08 | 0.05 | 0.17 | 2.2 | 33 | +0.11 | block, diffuse (0.56 on other chapters) |
| L37H6 | 0.19 | 0.07 | 0.06 | 0.14 | 1.9 | 107 | +0.05 | block, diffuse |
| L39H10 | 0.18 | 0.01 | 0.20 | **0.60** | 1.1 | 1,468 | −0.09 | sink |
| L26H33 | 0.17 | 0.01 | 0.12 | 0.00 | 1.6 | 227 | −0.09 | — |

**Readings.**
1. *The region readers are five mid-layer heads: L26H36, L28H21, L26H37, L26H18 and L24H1.* L26H36 and L28H21 put 45–47% of
   their attention on the emitted chapter's inventory lines — nine times the chapter's token
   share — over an effective 23–44 block tokens, i.e. a few lines. L26H37 and L26H18 split
   between the region and the note, L24H1 between the region and the prose. All five are in layers 24–28; three
   (L26H36, L26H37, L26H18) are chapter-specific in §7.1 and L28H21 is shared, and not every mid-layer
   chapter-specific head reads the region — L27H11 and L27H13 read the prose (reading 3). This is the earlier draft's
   "attend sharply to the relevant region", measured on heads with causal standing.
2. *For the region readers, reading the region is what makes them matter.* Event by event,
   the more L26H36 reads the emitted chapter's lines, the larger its measured effect on that
   decision (r = +0.44; +0.35 for L28H21; +0.22 to +0.29 for L26H18 / L26H37). For the prose
   readers r ≈ 0: their effect does not depend on where in the prose they look.
3. *The prose readers read the reasoning, not the inventory.* L39H38, L39H13 and L38H24 (the
   last two layers) and L27H11 put 73–84% of their attention on the trace prose. They carry a decision
   that the prose has already made into the output — §5 finds the chapter settled a median
   of seven tokens before the letter for the mentions decided in the window, and §7.5 finds it settled there
   by a different, mid-layer set of heads that read the note; the prose readers here are its
   transport. Both families are necessary (§6.3) and, together, sufficient (§6.4). The top three already
   contain both (the prose readers L39H38, L39H13 and the region reader L26H36); heads 4–8, which make §6.4's jump
   from 16% to 67%, add the second and third region readers (L28H21, L26H37) and three more prose readers
   (L38H24, L27H11, L27H13).
4. *Importance does not rank by selectivity.* Across the top-16, Spearman(lift, I_c) = 0.00 —
   because the most important head of all (L39H38) is a prose reader. "Coarse filtering" and
   "emission" are different jobs done by different heads at the same token.

**Character decisions.** The character-specific heads read the **code being written**: the
share of attention on the current mention's already-emitted characters is 0.74 for L39H25,
0.61 for L39H10, 0.60 for L39H29, 0.55 for L36H10, 0.39 for L39H36, 0.35 for L39H37 and 0.28
for L39H12, against 0.135 for the random panel as a group (the top-16 as a group: 0.251; `READSIDE.log`) — a
copy-and-continue mechanism over the code
string. A second group reads the **category's lines in the inventory**: L28H21 (0.24 of its
attention on the emitted code's category siblings, lift 10), L38H35 (0.20, lift 14), L30H13
(0.17, lift 13), L38H22 (0.10, lift 9). That is refinement within the category, on the read side.

**Contrastive decisions — the near-miss loop-back.** At the character where the code diverges
from a sibling the trace named earlier:

| head | I_c (P2C) | on the sibling's earlier mentions | on the code's own earlier mentions | sibling > own |
|---|---|---|---|---|
| **L30H11** | 0.51 | **0.33** (p10–p90 0.20–0.45) | 0.13 | 91 / 92 notes |
| L38H22 | 0.22 | 0.21 | 0.15 | 72 / 92 |
| L38H39 | 0.19 | 0.14 | 0.02 | 92 / 92 |
| L38H35 | 0.12 | 0.11 | 0.10 | 49 / 92 |
| random-16 (mean) | — | 0.02 | 0.01 | — |
| bottom-16 (mean) | — | 0.05 | 0.04 | — |

The contrastive-specific head L30H11 puts a third of its attention on the earlier mentions
of the **near-miss** — nineteen times the random rate, above the random panel on 92/92 notes,
and more than on the code's own earlier mentions on 91/92 — and its measured effect grows
with that share (r = +0.30). L38H39, the other contrastive-specific head, does the same
(0.14, sibling > own on every note). This is the earlier draft's Phase-2 loop-back as a mechanism:
the head re-reads the alternative it is ruling out. It also explains §7.3: the draft's QK
term is `Sim_S − Sim_N` (earlier mentions of the code, S, minus those of the near-miss, N), and the head that
actually loops back attends to N more than S, so the term as defined ranks it *negatively*. The read side says
the term's sign is backwards for the mechanism the model uses.

**Caveat.** The read side is descriptive, linked to the write side by correlation across
events; the attention patterns themselves were not intervened on (attention-pattern patching
is the direct test and is not run here). The families are read off medians over notes and are
robust across notes (the region readers' lift is above 4 on every note); the boundary between
"mixed" heads and the two families is a judgement call and the table gives the numbers.

### 7.5 The prose-time heads: who narrows the region before the code token

The window attribution of §4.6 ran on the 804 attributed chapter mentions (750 decided in the
window, 48 at the code token, 6 censored) and on all 2,000 NULL positions.

**Where the importance sits.** Per event, the positive importance over window + suffix
positions normalised to one:

| events | at the locus token | 1–3 tokens before | 4–15 before | 16–63 before | suffix (transport) |
|---|---|---|---|---|---|
| chapter, decided in the window (750) | **8%** | **9%** | 13% | 21% | 48% |
| chapter, decided at the code token (48) | 9% | 13% | 21% | 26% | 32% |
| NULL, random letter (2,000) | 3% | 5% | 14% | 31% | 47% |

Half of a chapter decision's importance is at the suffix — the transport — and the other half
in the prose, concentrated at the locus token and the three before it (17% vs 8% for NULL,
where nothing was decided). The window is long enough: importance falls off with distance
rather than piling up at its far edge.

**The prose-time ranking.** `I_c` summed over window positions, mean over 100 notes, with the
head's rank in the emission-time chapter ranking of §7.1:

| head | I_c (prose-time) | 95% CI | emission rank | emission I_c |
|---|---|---|---|---|
| **L24H19** | **0.265** | [0.244, 0.288] | 36 | 0.10 |
| **L22H16** | **0.249** | [0.221, 0.276] | 49 | 0.07 |
| **L24H1** | 0.228 | [0.206, 0.251] | 14 | 0.17 |
| L18H4 | 0.184 | [0.111, 0.251] | 127 | 0.02 |
| L22H15 | 0.177 | [0.141, 0.213] | 43 | 0.08 |
| L21H11 | 0.160 | [0.122, 0.198] | 67 | 0.05 |
| L18H3 | 0.158 | [0.104, 0.216] | 332 | 0.00 |
| L22H17 | 0.155 | [0.123, 0.186] | 41 | 0.09 |
| L22H18 | 0.151 | [0.127, 0.175] | 169 | 0.01 |
| L20H19 | 0.143 | [0.117, 0.170] | 1,557 | −0.04 |
| L24H16 | 0.128 | [0.108, 0.149] | 37 | 0.09 |
| L19H38 | 0.115 | [0.075, 0.156] | 123 | 0.02 |
| L21H1 | 0.113 | [0.087, 0.141] | 40 | 0.09 |
| L19H37 | 0.109 | [0.081, 0.139] | 1,362 | −0.01 |
| L16H38 | 0.109 | [0.081, 0.135] | 1,259 | 0.00 |
| L17H18 | 0.106 | [0.091, 0.121] | 1,224 | 0.00 |

Every CI excludes zero. **Overlap with the emission-time chapter set: 0 of the top 8, 1 of
the top 16, 9 of the top 40**; Spearman between the two importances over all 1,600 heads
+0.12. Layers of the top-40: 0 in L0–11, **31 in L12–23** (75% of the importance), 9 in
L24–31, 0 in L32–39. The ranking on the 750 window-decided mentions alone has the same top-16 (ranks 6–7 swap
and ranks 13–15 reverse). The emission set's members that do appear are its mid-layer region readers (L24H1 at
3, L26H37 at 18, L26H36 at 29); its final-layer prose readers (L39H38, L39H13, L38H24) are absent.

**The transport ranking** (`I_c` over the suffix positions): L21H25
0.92, L26H37 0.77, L27H13 0.77, L25H23 0.71, L26H36 0.66, L20H20 0.59, L26H18 0.54, L27H11
0.51, L24H1 0.50, then the prose-time heads L22H16 (10th) and L24H19 (12th), with L39H38 and L39H13 14th and 15th.
It overlaps the emission set (4/8, 9/16, 21/40; Spearman +0.34, +0.45 over the emission top-100) and also contains
the layer-22/24 prose-time heads; its top-16 has 5 heads in L12–23 (32% of the importance), 9 in L24–31 (58%) and
2 in L32–39. The same suffix, the same decision, two rankings: what was decided in the prose was decided mostly
by heads one block earlier than the ones that carry it out, and the dissociation is by position (window-only vs
suffix-only ablation; pass B below), not by disjoint heads.

**Where the top prose-time heads act.** Share of each head's positive importance at the locus
token / 1–3 before / earlier / the suffix: L24H19 19 / 10 / 18 / 52; L22H16 15 / 10 / 24 /
51; L24H1 20 / 8 / 17 / 55; L18H4 17 / 15 / 41 / 27; L22H15 27 / 16 / 30 / 27; L18H3 23 / 14
/ 39 / 25. The layer-24 heads and L22H16 split their work between the prose and the transport (51–55% at the
suffix); L22H15 and the layer-18 heads act mostly in the prose (73–75%), at and before the locus token.

**Exact faithfulness at the locus (pass A: emission set and per-event sets).** Share of the
forced margin destroyed by mean-ablating a set over window + suffix positions, median over
notes of per-note means (1 = margin gone, > 1 = decision flipped); 804 mentions, 100 notes:

| k | emission-time global top-k | the event's own top-k (window attribution) | random-k | emission bottom-k | notes emission > random |
|---|---|---|---|---|---|
| 8 | 0.74 (p10–p90 0.55–0.98) | 1.62 | 0.00 | −0.58 | 100 / 100 |
| 16 | 1.08 (0.80–1.34) | 1.95 | 0.09 | −0.14 | 100 / 100 |
| 40 | 1.58 (1.35–1.84) | 2.16 | 0.20 | 1.38 | 100 / 100 |

and the same two sets at k = 16 restricted by position:

| set, k = 16 | window positions only | suffix positions only | both |
|---|---|---|---|
| emission-time global top-16 | **0.16** | **1.01** | 1.08 |
| the event's own top-16 | **1.08** | 1.57 | 1.95 |

The emission set flips the forced decision — through the suffix. Restricted to the prose
positions it removes 16% of the margin; the heads ranked at the prose positions remove all of
it from there (1.08). The per-event set is fitted to the event it is tested on; the global
prose-time set is the fair test, in pass B.

**Pass B: the global prose-time set, and what it reads.** The fixed global prose-time set
(top-k of the ranking above, the same set on every note) mean-ablated at the locus, against
count-matched random heads and the bottom of the prose-time ranking; 804 mentions, 100 notes,
median over notes of per-note means:

| k | prose-time set, **window positions only** | suffix positions only | both | random-k, window | prose bottom-k, window | notes prose > random (window) |
|---|---|---|---|---|---|---|
| 8 | **1.00** (p10–p90 0.58–1.38) | 0.45 | 1.26 | 0.02 | −0.11 | **100 / 100** |
| 16 | **1.32** (0.88–1.76) | 0.48 | 1.48 | 0.01 | −0.01 | 100 / 100 |
| 40 | **1.69** (1.18–2.14) | 0.77 | 1.71 | 0.07 | 0.09 | 99 / 100 |

Eight heads, fixed across notes, removed only at the prose positions, remove the whole forced
decision; the emission-time set's top-16 removed 16% from the same positions. The same eight
heads at the suffix remove less than half (0.45) — the mirror image of the emission set
(1.01 at the suffix). On the 750 window-decided mentions alone the numbers agree within 0.04.
**The chapter is narrowed in the prose by one set of heads and executed at
the code token by another.**

*What the prose-time heads read* (attention rows at the locus token in the natural context,
no suffix; panel = prose top-16 ∪ emission top-16 ∪ prose bottom-16 ∪ 16 random; share of
attention, mean over 804 loci; region = the emitted chapter's inventory lines; lift = region
share of block mass over the chapter's token share):

| group | region | other chapters' lines | **note** | reasoning prose | sink | lift | n_eff (block) |
|---|---|---|---|---|---|---|---|
| prose-time top-16 | 0.080 | 0.123 | **0.253** | 0.417 | 0.04 | **4.5** | 328 |
| emission top-16 | 0.060 | 0.205 | 0.199 | 0.363 | 0.11 | 3.1 | 174 |
| prose bottom-16 | 0.054 | 0.138 | 0.171 | 0.560 | 0.01 | 2.9 | 287 |
| random-16 | 0.047 | 0.359 | 0.080 | 0.270 | 0.21 | 1.9 | 148 |

The prose-time set's region share beats the random panel's on 84/100 notes (71/100 at the
three window positions where its importance is largest). But its distinctive reading is the
**note**: a quarter of its attention, three times the random panel's, against 0.07 for the
emission top-16 at the code token (§7.4). Per head:

| head | I_c (prose-time) | on the note | on the region (lift) | on the prose | family |
|---|---|---|---|---|---|
| L24H19 | 0.27 | **0.45** | 0.14 (6.8) | 0.29 | note reader, region-aware |
| L24H1 | 0.23 | **0.47** | 0.09 (6.2) | 0.26 | note reader, region-aware |
| L22H17 | 0.16 | **0.53** | 0.07 (4.9) | 0.24 | note reader |
| L21H1 | 0.11 | 0.43 | 0.09 (4.7) | 0.30 | note reader |
| L21H11 | 0.16 | 0.38 | 0.09 (3.4) | 0.30 | note reader |
| L18H4 | 0.18 | 0.36 | **0.16 (8.7)** | 0.32 | note + region |
| L18H3 | 0.16 | 0.32 | 0.09 (7.7) | 0.37 | note + prose |
| L24H16 | 0.13 | 0.30 | 0.15 (3.7) | 0.17 | note + region |
| L22H15 | 0.18 | 0.12 | **0.31 (6.0)** | 0.04 | region reader |
| L22H16 | 0.25 | 0.17 | 0.02 (2.7) | **0.64** | prose reader |
| L22H18 | 0.15 | 0.07 | 0.01 | **0.69** | prose reader |
| L19H38 | 0.12 | 0.05 | 0.00 | **0.79** | prose reader |
| L19H37 | 0.11 | 0.06 | 0.00 | 0.73 | prose reader |
| L17H18 | 0.11 | 0.01 | 0.00 | 0.69 (+0.25 sink) | prose reader |
| L20H19 | 0.14 | 0.13 | 0.02 | 0.60 | prose reader |
| L16H38 | 0.11 | 0.20 | 0.06 | 0.24 | diffuse |

Two families again, but different ones from the code token's: **note readers** in layers
18–24 (L24H19, L24H1, L22H17, L21H1, L21H11, L18H4, L18H3, L24H16: 30–53% of attention on
the discharge summary, with a sharp 7–16% on the emitted chapter's inventory lines at lifts
of 3–9 over 27–64 effective block tokens) and **prose readers** in layers 17–22 (L22H16,
L22H18, L19H38, L19H37, L17H18, L20H19: 60–79% on the reasoning so far). One head, L22H15, is
a region reader at the locus (0.31, lift 6). The link between reading the region and
mattering is weak here (r = 0.21 for L24H1 and L24H16, 0.12–0.15 for L24H19 and L22H15, ≈ 0
for the rest): at the locus the prose-time heads' effect does not depend on how much
of the inventory they look at — consistent with a narrowing driven by the note's evidence
and the reasoning, which the emission set's region readers then match against the inventory
lines at the code token (§7.4).

**Caveat.** The prose-time ranking is first-order (fidelity 0.84 under the intact graph); its
standing as a set is the exact ablation above. Attention patterns were not intervened on.
Cost of pass B: ≈ 3 GPU-hours on four devel lanes (no gradients).

### 7.6 The same mechanism on the retrieved shortlist (HD-002), and the teacher values the distillation half uses

HD-002 (2026-09-14) ran the five passes above, unchanged, on the same 100 characterization notes with the full
inventory replaced by the retrieved shortlist the distillation half uses (RT-003: K = 1000 retrieved codes plus the
siblings of the top 200, ≈ 1,550 lines; TR-007 traces on those prompts). Design: DT-000 §0.0; run record: LOGBOOK
`#### HD-002`; the comparison: `artifacts/HD-002/compare.json` (`scripts/compare_hd.py`), read in
`WALKTHROUGH/DISTILLATION.md` §5.1. The I_c rankings agree at Spearman 0.55 / 0.63 / 0.55 (chapter / character /
contrastive) over all 1,600 heads, with 31 / 31 / 32 of the top-40 shared; knock-in at k = 40 restores
0.92 / 0.82 / 0.85 on the shortlist against 0.86 / 0.79 / 0.85 here; the chapter is decided a median of 9 tokens
before the letter against 7, by the same prose-time set (Spearman 0.79, 31 of the top-40 shared). Two things
shift: L39H38 leaves the chapter top-8 on the shortlist, and at k = 8 the shortlist's chapter knock-in is lower
(0.47 vs 0.67). DT-001 took its targets from HD-002 (`head_sets_contrast.json` for `w^T`, `head_sets_locus.json`
for the window pool), so the teacher reference values in the distillation half are HD-002's:

| quantity | HD-001 (full inventory) | HD-002 (shortlist) | used by |
|---|---|---|---|
| P1 knock-in, global top-8 / top-40 | 0.667 / 0.864 | 0.472 / 0.915 | M4 teacher row (DISTILLATION §5.4) |
| P2C knock-in, global top-40 | 0.849 | 0.847 | M4 at P2C; "93% of the teacher" (DT-001 §6.1) |
| locus distance, median (tokens) | 7 | 9 | M5 teacher row; the W = 8 supervision window (DT-001 §1) |
| L30H11 share on the near-miss's earlier mentions | 0.333 | 0.263 | M3 teacher reference (DT-001 §0.1) |
| P2C top-16 share on the code prefix (random) | 0.254 (0.151) | 0.260 (0.087) | prefix-share readout (DT-001 §6.1) |
| P1 top-16 share on the emitted chapter's lines; region lift (random) | 0.102; 3.54 (0.87) | 0.142; 3.04 (1.25) | M2 at P1 |
| P2C top-16 region lift (random) | 3.94 (1.89) | 3.38 (1.95) | M2 at P2C |
| prose-time top-3 | L24H19, L22H16, L24H1 | L22H16, L24H19, L22H17 | the teacher's window pool (DT-001 §1) |

---

## 8. What can be claimed, and what cannot

**Supported by controlled, per-example causal measurement:**
- A ranked global set of heads is *necessary* for the chapter, character and contrastive
  decisions on essentially every note, with random and bottom-ranked controls showing the
  effect is specific (§6.3).
- The same set is *sufficient* in the denoising sense: its clean outputs alone restore the
  decision in another patient's context, on every note, for all three decision types (§6.4);
  the global set carries the chapter decision better than a note's own ranking does.
- The set is stable across notes (§6.5) and calibrated against positions with no decision
  (§6.2).
- The set is phase-structured: shared core, chapter-specific, character-specific,
  contrastive-specific heads (§7.1), with the contrastive top confirmed by exact patching.
- Phase-1 heads are mid-to-late layer in this model at emission (§7.2).
- The chapter set contains region readers (mid-layer, up to 47% of attention on the emitted
  chapter's inventory lines, effect rising with that share) and prose readers (L39H38, L39H13,
  L38H24 and L27H11); the contrastive heads re-read the near-miss's earlier mentions (§7.4),
  with random and bottom controls.
- The anchor-cosine survivors are not causal for the decision (§2).
- The chapter is decided before the code token — for the 36% of mentions decided in the reasoning window, a median
  of seven tokens earlier, in one step, a third of the time at a word of the code's own inventory description — and
  by a different, mid-layer set of heads: restricted to the prose positions, at k = 16 the emission set removes 16%
  of the forced margin and the prose-time set 132%; the prose-time global top-8 removes all of it (1.00, 100/100
  notes; random 0.02, bottom −0.11) (§5, §7.5).

**Not claimed:**
- *A locus for every mention.* The forcing probe registers endorsed mentions; for 32% of
  mentions (34% of wrong codes, 15% of gold) it never becomes decisive and those are excluded.
  A further 29% inherit the region from an earlier code and are not attributed.
- *Per-example head sets as an object.* Rankings are global with per-example validation; the
  distillation loss needs no more, CS-004 showed per-example sets are not identifiable at this
  event count, and §6.4 shows the global set carries the chapter decision better than a note's own ranking at
  k ≥ 8 (for characters the note's own ranking is better, §6.3–6.4).
- *That attention patterns are causal.* The read side is linked to the write side by
  correlation across events, not by intervening on the patterns (§7.4 caveat).
- *Generality.* One teacher model and tokeniser (whose code structure happens to make the decisions mechanical),
  one dataset, two candidate presentations (the full inventory here, the retrieved shortlist in HD-002, §7.6).

**Caveats on the numbers:**
- The chapter and character rankings come from the attribution pass; the faithfulness pass
  validated them as fixed sets. Character importances are first-order (under the detached
  hook of §4.2) except at contrastive events, where exact refinement reordered the top (§7.1) and changed 7 of the
  top-40 (33/40 overlap); every head of the exact top-8 is in the first-order top-40, and the contrastive global set
  tested in §6.3–6.4 is the first-order one (§4.2).
- Necessity is a ratio to the clean margin and is unstable on events with near-zero clean
  margins (more common for characters); medians over notes are reported for that reason.
  Knock-in recovery is normalised by a per-event ceiling and does not have this problem.
- Character and contrastive faithfulness used a seeded subset of events per note (≤ 50 and
  ≤ 40); chapter faithfulness used every event.
- The noise floor is 0.046 nats per forward; single-head effects near that are not
  individually meaningful, which is why all reporting is on ranked sets and means over notes.
- The prose-time ranking is first-order (under the intact graph, fidelity 0.84 against exact
  effects); its causal standing as a set comes from the exact ablations of §7.5, not from the
  ranking itself. The forcing suffix was chosen on two notes; on the full corpus another
  wording (suffix D, `" The corresponding ICD-10-CM code is"`) agrees with the emitted letter for 73% of mentions
  against 68% — a rerun would recover a few more mentions, not change the picture.

---

## 9. Hand-off: what the distillation half consumes (via HD-002), and what was not run

DT-001 consumed this half through HD-002, the same instrument re-run on the shortlist (§7.6; DT-001 §1). Each
object and its consumer:
- **Events** (§3) → the supervision positions of the objective (`L_P1` at each P1 event q and the W = 8 tokens
  before it; `L_P2` at P2 and P2C events) and the RandPos control, which supervises Mech's student heads at
  random positions.
- **Global sets** (§6; `head_sets_contrast.json`, top-40 per phase with softmax weights — the bin that flips the
  chapter decision when removed and restores 86% of it when knocked in) → the teacher-side pool `w^T` (HD-002's
  file). The same instrument run on each student (HD-S) gives the student-side pool `w^S`, whose weight profile the
  RandHeads control keeps on random heads.
- **Bottom-k** (§6.3 reading 3, §6.4 reading 5, §7.4) → the reading of DT-001's bottom-40 arm (the base student's
  40 most negatively attributed heads, read as heads that oppose the decision; DT-001 §6.5, §7.4).
- **Read-side categories** (§7.4) → the span buckets of the attention term (shortlist lines, note and trace
  sentences at P1; code prefix, S and N at P2 / P2C), M2 (region lift), M3 (near-miss loop-back) and the
  prefix-share readout.
- **Prose-time set** (§7.5; `head_sets_locus.json`, `P1_locus`) → the teacher-side pool on the W = 8 window
  (HD-002's file).
- **Forcing probe** (§4.6) → M5 (locus distance).
- **Knock-in** (§4.3) → M4.

The distillation half re-uses these instruments on the students' own heads: HD-S (the attribution pass on each
student) for their global sets, then M2–M5 (`WALKTHROUGH/DISTILLATION.md` §5.4–5.5).

**Not run** (disclosed as limitations):
1. **Character ranking under the intact graph.** The P2 ranking is first-order and was
   computed with the detached hook (§4.2); one attribution pass with the fixed hook (≈ 6
   GPU-h) would put it on the same footing as the others.
2. **Attention-pattern patching**: intervening on the region readers' rows would test the read side causally and
   close §7.4's caveat.

---

## 10. From the earlier draft to the new results (mapping for the disclosure appendix)

The draft's names appear only in the first two columns, which are retired; the third is what this document measured.

| Earlier-draft element | in the draft (retired) | now |
|---|---|---|
| Phase-1 score (`eq:coarse_score`) | `κ · cos(Δ, c_anchor)` | decision-margin attribution with exact patching; `c_anchor` retired with its numbers disclosed (§2) |
| patching metric (`Focus`) | cosine to `c_anchor` | the model's own chapter margin |
| Phase-1 location | early-layer heads (L1–6, Llama-70B) | mid-to-late at emission (top-40 in L21–39), mid at the prose locus (top-40 in L15–26), for Qwen3-14B; report both layer tables |
| where coarse filtering happens | implied at the code token | in the reasoning: for the 36% of mentions decided in the window, a median of 7 tokens before the letter (§5); the emission set transports it, a mid-layer prose-time set that shares none of the emission top-8 makes it (§7.5) |
| "attend sharply to the region" | asserted from CoarseScore | measured on causal heads (§7.4): L26H36 / L28H21 put 45–47% of attention on the emitted chapter's lines, lift 9, n_eff 23–44, effect rising with that share (r = 0.44 / 0.35); the prose readers (L39H38, L39H13, L38H24, L27H11) read the reasoning instead |
| Phase-2 score (`eq:refine_score`) | loop-back × OV-helpfulness | decision-specific importance I_c at token-level character decisions (first-order), with an exact refinement at contrastive events (raw I, §7.1); the QK term as defined does not discriminate (§7.3) |
| near-miss definition | prose-marked | mechanical: the character where the code diverges from an earlier-named sibling; present **L30H11**, **L39H12**, **L39H10** |
| QK term (`Sim_S − Sim_N`, the "loop-back") | earlier mentions of the code (S) minus those of the near-miss (N) | the contrastive head attends to the **near-miss** (0.33 of its mass on its earlier mentions vs 0.13 on the code's own): the term's sign is backwards for the mechanism; report the near-miss loop-back (attention mass on N) instead (§7.4) |
| head-set validation | cumulative bins on `Focus` | necessity bins on the margin with random and bottom controls (§6.3) **and** knock-in sufficiency into another patient's context (§6.4), per example, for all three decision types |
| calibration | none | null-position procedure and the decision-specific contrast (§6.2) |
| the set the loss uses | per-example | global per phase: identifiable (CS-004), calibrated (§6.2), better than a note's own ranking for the chapter decision at k ≥ 8 and within 0.04 of it on knock-in at top-40 for characters and contrastive events (§6.4), a top-40 largely shared across candidate presentations (31–32 of 40 with HD-002, §7.6) |

---

## 11. Reproducing

Code (`scripts/`, `src/mistill/`): `events.py` (event extraction, unit tests in
`tests/test_events.py`), `intervene.py` (`HeadTap`: mean capture, gradient leaf, mean-ablation
and value knock-in through one `o_proj` pre-hook), `attribute_heads.py` (modes `audit`,
`locus`, `selftest`, `full`; resumable per note), `read_attribution.py` (rankings, calibration,
recurrence; `--contrast` for the decision-specific readout), `knockin_bins.py` (global-set
necessity, knock-in sufficiency, exact contrastive refinement; resumable, sharded),
`read_knockin.py` (the §6.3–6.4 tables and §7.1's refined ranking), `read_side.py` /
`read_readout.py` (§7.4: panel attention rows by position category), `prose_locus.py` /
`read_locus.py` (§5.2–5.3, §7.5 pass A: forcing probe, window attribution, exact bins at the
locus; the readout writes `head_sets_locus.json`), `locus_sets.py` / `read_locus_sets.py`
(§7.5 pass B: global prose-time set necessity at the locus, read side at the locus),
`count_events.py` (event inventory, CPU). Slurm: `slurm/hd001_attribute.sbatch`,
`slurm/hd001_knockin*.sbatch`, `slurm/hd001_readside*.sbatch`, `slurm/hd001_locus*.sbatch`,
the readout twins.

Artifacts (`artifacts/HD-001/` on both clusters, hash-verified identical): per note
`events.jsonl` (every event with margin, entropy, positions), `attr.npz` (`A` first-order,
`DLA`, `EX` exact where measured, all 1,600 heads × events), `patch.jsonl` (attribution-pass
bins), `qk.npz` (loop-back), `patch2.jsonl` (every faithfulness-pass margin: clean, corrupted,
ceiling, and each set at each k, with the donor event), `exact2.npz` (contrastive refinement), `read.npz` (attention mass per event × panel head ×
category, block n_eff, category token counts, importances), `locus.jsonl` (every mention's
probe curve, locus, category, window token classes and exact bins), `locus.npz` (window
attribution, positions × 1,600 heads, float16), `locus_sets.jsonl` / `read_locus.npz` (pass
B). Summaries: `READOUT.log` (the raw readout; its calibration verdict is FAIL, so it is not cited for
importances), `PHASE_TABLE.log` (the contrast readout: I_c rankings, BH counts, global sparsity), `ANALYSIS.log`,
`KNOCKIN.log`, `READSIDE.log`, `LOCUS.log`, `LOCUS_SETS.log`, `head_sets.json` (raw I), `head_sets_contrast.json`
(I_c; cite it or `PHASE_TABLE.log` for importances), `head_sets_locus.json`, `faithfulness2.json`, `readside.json`,
`read_panel.json`, `read_locus_panel.json`, `locus.json`, `locus_sets.json`. The local checkout (`artifacts/` is
git-ignored) has every summary except `ANALYSIS.log` and `PHASE_TABLE.log`, which are on the clusters only. HD-002's
are in `artifacts/HD-002/`, with `compare.json`.

---

## Appendix — the statistics, in one place

| statistic | what it usually does | what it tells us here |
|---|---|---|
| **logit margin** | log-odds of the chosen token against its alternatives | the model's own measure of how decided a chapter/character choice is; the metric every effect is measured on |
| **mean-ablation** | removes a component's information while keeping its typical contribution | the necessity intervention; "the head is gone" without pushing the model off-distribution |
| **knock-in (denoising)** | writes clean activations into a corrupted run; recovery of the clean behaviour shows sufficiency | the sufficiency intervention; the corrupted run is another patient's context at a matched event; the all-heads knock-in reproduces the clean margin exactly and sets the scale |
| **recovery** | (patched − corrupted) / (ceiling − corrupted) | global top-8 restores 67% of a chapter decision, top-40 86%; random 0 |
| **attribution patching** | first-order estimate of every component's patching effect from one backward pass | with the graph intact, 0.84 correlation with exact effects over all heads (0.85 above noise) and 92% of the oracle top-20 effect (0.36 / 0.47 / 48% under the detached hook the first passes used); nominates the top-40 for exact patching; at the locus, every head at every window position from one backward |
| **forcing probe** | a suffix that elicits the behaviour of interest from a truncated context | "which region does the residual stream support at p"; the chapter's locus is the earliest position from which the forced margin stays ≥ 2 nats (68% of mentions decisive at the code token, +8 nats across the transition step) |
| **token-class lift** | share of a class among selected tokens over its base rate | the locus is a word of the emitted code's own description 14× more often than chance |
| **bootstrap CI** | distribution-free interval for a statistic by resampling units | notes are the units; every reported head's CI excludes zero |
| **one-sample *t*** | is a mean different from zero, given the sample's spread | per-head p-value across the 100 notes |
| **Benjamini–Hochberg** | controls the expected fraction of false positives in a rejected set | raw: 309 rejections on null positions → not reportable; contrast: 0 on null halves → calibrated |
| **null / calibration set** | positions where the answer is known to be "nothing" | exposed the generic-logit heads; defines the noise floor for sparsity |
| **necessity bins** | ablate the top-k against count-matched controls | global top-8 removes 62% (chapter), 78% (character), 63% (contrastive); top-40 flips the chapter and character decisions (1.24 / 1.61) and removes 86% of the contrastive margin; random ≈ 0 |
| **sufficiency bins** | knock the top-k in against count-matched controls | global top-8 restores 67% / 48% / 69%; top-40 86% / 79% / 85%; random ≈ 0; bottom negative |
| **sign test** | how often A beats B across paired units | global beats random on 92–100 of 100 notes for chapters and characters and 90 of 92 for contrastive events (necessity); on 100 of 100, and 92 of 92 for contrastive events except 80 of 92 at k = 3 (sufficiency) |
| **binomial + Bonferroni** | is a head's recurrence count beyond chance, corrected for scanning all heads | 41 recurrent heads (per-note top-20 by raw I); two in every note |
| **Spearman rank correlation** | agreement of two orderings | raw vs null rankings −0.25: different heads |
| **Pearson correlation** | linear agreement of two vectors | attribution vs exact 0.36 → 0.84 over all heads (0.47 → 0.85 above noise); 0.72 first-order vs exact at P2C (detached hook); direct-logit vs first-order −0.32 |
| **attention row / region lift** | which positions a head attends to; mass on a region over the region's token share | region readers L26H36 / L28H21 at lift 9 with n_eff 23–44; top-16 lift 3.5 vs random 0.9 on 100/100 notes; L30H11 0.33 of its mass on the near-miss's mentions |
| **noise floor** | run-to-run variation of the measurement itself | 0.046 nats per forward; effects below ~0.14 are not individually meaningful; the knock-in ceiling holds to 0.000 |
