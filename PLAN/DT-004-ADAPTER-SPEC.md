<!-- The MuSiQue task adapter, one page (DT-004 Stage 2 artifact; PLAN/DT-004-GENERALITY.md E5 / E6 / §5.2). PROVISIONAL: every rule here is the initial development design that the Stage-3 event audit validates and the Stage-4 lock freezes (memo B2 §1b); until then it may change with a dated note in §6. The ICD task is the existing code wrapped unchanged (tasks/icd.py); this page is only the second task. -->

# DT-004 — the MuSiQue adapter (`src/mistill/tasks/musique.py`), specification v1.4 (2026-10-23, PROVISIONAL; v1 → v1.1 by the user's decisions of 2026-10-23; v1.2–v1.4 from the development audits, §6)

**Registry (both tasks).** A task declares, separately, `event_kinds` (what the extractor emits), `pool_kinds` (which head pools are
loaded), `loss_phases` with `phase_of` / `pool_of` (what the loss sums over), `has_locus`, and supplies `build_prompt`,
`spans_from_prompt`, `build_buckets`, `load_inventory`, `extract_events`, `teacher_events`, `parse_answer`, `score_example` /
`aggregate`, `probe_stats`, `primary_metric_key`, `validity_key`, `locus_suffix`, `donor_compatible`, `classify_ab`.
ICD: kinds = pools = (P1, P2, P2C) + locus, phases (P1, P2), `phase_of` = `targets.PHASE_OF`. MuSiQue: kinds = pools = (P2, P2C),
phases (P2,), no locus, no P1 anywhere (nothing is fabricated to stand in for a chapter).

**1. Data (`data/musique/<set>/`, rendered from `split_v1/<set>/examples.jsonl`).** `manifest.jsonl` rows: `example_id` (the MuSiQue
id), `split` (`train` for the train-origin sets, `test` for the reserved dev-origin sets), `set`, `order`, `group_id`, `n_hops`,
`gold` = `{"answer", "aliases"}`, `support_idx` (evaluation only), `prompt_sha256`, `prompt_chars`, `n_passages`;
`<ex>/prompt.txt`, `<ex>/spans.json` (`passage:{idx: [s, e]}`, `title:{idx: [s, e]}`, `question`, `instr`); `candidates.json`
(`{version: "cand-v1", examples: {ex: [{surface, kind, aliases, passages}]}}`). Pair sets add the `evidence` / `sham` channels.

**2. Prompt (E6).** `PASSAGES\n\n` then, per passage in the example's order, `[i] Title: <title>\n<text>\n\n` (i = idx + 1), then
`QUESTION\n<question>\n\n`, then the instruction (**prompt v2**): *Use only the passages above. After your reasoning, write exactly one
final line: `Answer: <short answer>`. Give only the requested name, entity, date, number, or brief phrase. Do not include an
explanatory sentence on that line.* (`PROMPT_VERSION` recorded in every manifest; v1 was the 2026-10-23 smoke's.) Thinking on (Qwen3 chat template, `enable_thinking`), the teacher's
decoding (0.6 / 0.95 / 20, cap 16,384, seed per example) — the ICD protocol unchanged.

**3. Parser / validity.** The text after `</think>`; the last line matching `Answer: <text>` (case-insensitive, `**` tolerated) is
the answer, stripped of surrounding quotes and a trailing period. Valid iff `</think>` closed, not truncated at the cap, and the
answer is non-empty; a generation with no reasoning block is scored from an `Answer:` line anywhere, never scraped. `degenerate`:
answer > 30 words, or the cap hit. Invalid → pred `""` → EM 0, F1 0; **every question stays in the denominator**.

**4. Scorer (official semantics).** `metrics.qa_normalize` (lower, strip punctuation, drop a / an / the, collapse whitespace),
`qa_em`, `qa_f1` (token overlap); each the max over `[answer] + aliases` separately; per example unrounded; the task's
`primary_metric_key` = `answer_f1` (macro-average), `answer_em` beside, `answer_valid_rate` = `validity_key`. A comparison suite
runs the vendored official functions (`StonyBrookNLP/musique`, CC BY 4.0) against the port on aliases, punctuation / articles,
empty strings, quantities and unicode.

**5. Candidate set (label-free; `cand-v1`).** From the passages: (T) every title, plus its base form without a trailing
parenthetical; (D) years and month-day-year expressions; (Q) numbers with a unit word; (E) capitalised phrases of 1–6 words
(inner function words allowed; a lone stop-word or sentence-initial function word is not a candidate). From the trace: (R)
phrases that follow an answer cue (*answer is / answer: / final answer / so the answer / could be / might be / would be / is
likely / should be*), cut at the sentence or clause end, ≤ 8 words — the trace-role candidates. Each candidate has one canonical
surface and aliases (base form, normalised form); duplicates by normalised form merge; **the gold answer never repairs the list**;
whether the emitted answer is in the set is reported as coverage.

**6. Events (E5) — the ICD token-trie rule applied to candidate strings, anchored on the final answer line (v1.1).** Decision
candidates of a trace = {the emitted final answer A} ∪ {the trace-role candidates}. Occurrences = exact surface / alias matches in
the trace, tokenised in context; an occurrence whose in-context tokens differ from the candidate's standalone tokenisation (per
spacing variant) is `tokenization_ok = False` and counted, not supervised. Every event carries a **site**: `final` (the parsed
answer on the final `Answer:` line — the PRIMARY location, which governs the nominated training / ranking / readout protocol) or
`trace` (a reasoning mention — SECONDARY, a separately labelled continuity / diagnostic analysis; a first mention in free-form
reasoning may be a copied fact, a bridge entity or a considered possibility).
- **P2** at every token k of the answer on the final line where the trie over all candidates' sequences (same spacing) has a
  continuation other than A's: target = A's token k, competitors = the other continuations (k = 0 competes with every other
  candidate's first token). The same construction at the FIRST reasoning mention of each decision candidate gives the secondary
  P2 events. `char_index` = the character offset of token k in the surface; `prefix` = the text before it.
- **P2C** on the final line, against every earlier-named alternative b of the SAME answer-role type (date / quantity / entity;
  `cand_type`, label-free: passage kinds D / Q / T / E, trace- and answer-derived candidates typed by their text): the first token
  index kd at which A and b differ (one a prefix of the other → `prefix_pair`, no event); target A[kd], competitor [b[kd]]; S =
  earlier occurrences of A, N = occurrences of b. The final-line P2C is **reserved**: no cap applies to it. Secondary P2C events at
  reasoning occurrences keep the ICD cap (≤ 2 per pair: first mention, first repeat with S), counted separately. A type mismatch
  ("1960" vs "Rice University" for a *when* question) is counted (`type_mismatch_pairs`) and never an event.
- **NULL** (calibration): 20 prose positions ≥ 8 tokens from any candidate token; target = a random candidate's first token.
- Shared first tokens, prefix answers, aliases, dates / numbers and empty competitor sets are therefore handled by one rule each
  (trie divergence; `prefix_pair`; one canonical surface; D / Q candidates; no event, the question stays in behavioural scoring).

**7. Regions and buckets (E6).** Buckets: `header`, `passage:<idx>:<w>` (32-word windows), `question`, `instr`, `trace:<i>`
(sentences), `other`. Per-event spans use the existing names so `mech.event_token_buckets` is untouched: `self_line` = the
**answer-mention region** (every passage containing a surface form of c — a supervision proxy, not the bridge); `sibling_lines`
= the alternative-mention region (passages containing b; P2 events: none); `S`, `N`, `prefix` as above; `region` = self_line + S +
prefix (the interaction term's m). Gold support and the decomposition never enter.

**8. Rankings, knock-in, M1, selection.** `attribute_heads --task musique --mode full` (no locus mode; `exact-kinds` has no P1);
`read_attribution --contrast` tolerant of absent kinds; knock-in donors: same kind, a different target token, prefer the same
input token at q then the same character depth (P2 ↔ P2, P2C ↔ P2C), audited at Stage 3; `eval_mechanism --task musique` gives
the M1-type P2C fraction-positive; `select_lambda --task musique`: highest `answer_f1` above `--valid-floor`, ties within the
measured `--tie` broken by M1 P2C, missing measurement → INCOMPLETE, residual → the smaller λ, edge → one step outward once.

**9. Coverage reported with every development read.** Answer in the PASSAGE candidate set and, separately, after the trace-role
augmentation (`answer_in_passage_candidates` / `answer_in_candidates`; the emitted answer added as its own candidate is not gold
leakage but must not inflate the passage inventory's completeness); the final line found; P2 / P2C at the final site and at the
trace site; questions with ≥ 1 P2 / ≥ 1 P2C event;
events per question by hop count; trace-role candidates per trace; `n_bad_tokenization`; `prefix_pair`; parse validity; cap hits.

**Pass condition (Stage 3; PLAN §6).** Audited precision of the P2C events as actual alternative-answer decisions and of the
P2 events as answer emissions on a finite audited subset (target 95 %, interval stated); coverage and failures tabulated; the
donor audit; enough evaluable questions. Otherwise: "adapter failed its development gate" → EURLEX57K or a named
answer-event-only adaptation with its narrower claim.

## 6. Dated notes (before the lock)
- 2026-10-23 evening (**v1.3 → v1.4**, after two independent AI drafts of the 100-row v1.3 audit — the assistant's `ai_*` columns and the
  Codex review `stamp/review simulation/dt004_stage3_adjudication_review_2026-10-23.md`; neither is the author's adjudication). The two
  drafts agree on the shape: **final-line P2 23 / 25 valid** (the two failures are abstentions), **final-line P2C 4–5 / 25** (2 / 25 if
  alternatives must be mutually exclusive), trace P2 0–6 / 25, trace P2C 0 / 25. The final-line P2C failures were aliases of the same
  answer ("Wilson" / "Woodrow Wilson", "1940-1944" / "1940–1944", coarse vs precise dates), truncated conjunctions ("both World War I",
  "between December"), wrong roles ("25th Amendment" for a president, "[7]", question restatements, bridge entities) and clauses ("Wilson
  was the president during", "there was no king of Cameroon in 1306"). v1.4 (label-free, all in `musique.py` with tests): (1) an
  **abstaining** final answer contributes no mechanism events (behavioural scoring unchanged); (2) **same referent**: equal referent keys
  (NFKC, lower case, punctuation / symbols / dashes as spaces, articles and range / conjunction words dropped), a contiguous token run,
  or token-set containment without function words → no P2C — a P2C alternative must be **mutually exclusive** with the answer, so a
  one-war vs two-war revision does not count; (3) a trace-role candidate keeps a conjunction when "and" precedes a capitalised word or a
  number ("or" cuts), loses leading "both / either / between / from", must open with a capital or a digit (or contain a digit), must not
  be a clause (auxiliary / finite verbs, contractions, "there …"), must have balanced parentheses, and is not a wh-word restatement or a
  citation marker; an initial's period no longer truncates a name. Known cost: lower-case descriptive alternatives ("the church in New
  Rochelle", one of the genuine pairs) are lost. **Effect on the 100 first-batch traces** (`REBUTTAL/B2/event_audit_dev_v14`): final-line
  P2 on 96 / 100 questions (v1.3 99; the abstentions left), **final-line P2C 10 events on 8 questions (v1.3 54 events on 27)**, of which
  the assistant reads 3–5 as genuine (Harding / Wilson, Emily / Rachel, Biden / Trump, two theatre-vs-war answers) and the rest as wrong
  roles no label-free rule separates ("25th Amendment", "Norway" / "Today FM", "Cameroon" for a when-question). **What this means for the
  lock (the author's decision, memo B2 §1.1a):** final-line P2 is a usable answer-emission event; P2C on MuSiQue is both sparse (≈ 8 %
  of questions) and low-precision after repair, so the plan's permitted **answer-event-only adaptation** (P2 pool, loss, primary recovery
  estimand, donors, coverage and claims amended together) is the candidate; no alternatives are added to traces to manufacture coverage.
  The first batch is one component (split_v1's prefix), so the fresh audit runs on `dev2` = one question per group (order_v2, §9 of the
  PLAN amendment) under the frozen v1.4.
- 2026-10-23 (**v1.2 → v1.3**, from the first development audit rows): the "so the answer …" cue branch won the regex alternation with a
  narrower verb list, so "should be X" / "probably the X" became candidates, and content-free phrases ("the period", "both", "that there",
  "based on the passages") passed as alternatives; the clause cut at commas broke "6,643 feet"; date ranges typed as entities. v1.3: one
  verb list for every answer-anchored cue; the captured phrase stripped of leading hedges / articles and **required to carry content**
  (a digit or a capital letter, or a passage candidate's normalised form); a thousands separator is not a clause break; year ranges and
  "mid-1960s" type as dates. On the 100 development traces: final-line P2 99 / 100 (v1.2: 90), **final-line P2C 27 / 100 (v1.2: 51 — the
  difference was junk alternatives)**, trace-role candidates median 1, type-mismatch pairs 253, prefix pairs 162. The Stage-3 audit sheet
  is the v1.3 export (`REBUTTAL/B2/event_audit_dev_v13`). `HD-MQ-dev` is re-ranked under v1.3 (the v1.2 ranking kept as `HD-MQ-dev_v12`).
- 2026-10-23 (**v1.1 → v1.2**, after the prompt-v2 smoke `DT-004/smoke10_v2`): (1) prompt v2 did what it was for — answers of 2.5 words on
  average (v1: 6.1), 10 / 10 valid, EM 0.50 / F1 0.59, two of ten are abstentions ("Not mentioned in the passages"), now flagged
  (`abstained`) for the audit and scored 0 as before; (2) one hedging trace (1,245 tokens) had named 16 "alternatives" through generic
  cues and produced 241 P2C events (15 on the final line), so **trace-role candidates come only from answer-anchored cues** ("the answer
  is / was / would be / could be / might be / :", "final answer", "so the answer") — generic hedges ("could be", "is likely", "probably"
  …) are counted as `n_weak_cues` and never make a candidate; the test fixture uses anchored cues; (3) `eval_mechanism --task musique`
  reports M1 per site (`P2@final`, `P2C@final`, `…@trace`) so the selector's tie-break can be read on the primary site; (4) under v1.2
  on the same v2 traces: P2 median 5 per trace, P2C on 6 / 10, trace-role candidates median 2, prefix pairs 13 (date ranges such as
  "1940–1944" against "1940"), bad tokenisation 0.
- 2026-10-23 (Stage-3 item from the v2 smoke's per-site M1): base-student M1 under v1.2 is P2@final 0.947 (n 19), P2C@final 1.000
  (n 13), P2C@trace 0.90 (n 70); 62 of 83 P2C events come from the one ABSTAINING trace (its anchored "the answer is …" hedges name 7
  alternatives). Proposed for the audit's decision, not yet applied: a trace whose final answer is an abstention contributes no
  mechanism events (it stays in behavioural scoring and coverage); the tie-break's reach is measured on the development set with that
  rule in place.
- 2026-10-23 (**v1 → v1.1; the user's decisions**, recorded in the paper repo's `review simulation/dt004_plan_review_2026-10-23.md`,
  "Stage-2 adapter smoke — requested decisions"): (1) **tighten** the answer instruction to the v2 wording of §2, version the prompt,
  regenerate the affected development traces and derived events / targets, the same prompt for every arm, no question removed and
  no change to the official scoring; the v1 smoke (`DT-004/smoke10`) stays as development history. (2) **The final answer line is the
  primary event location; first mentions are secondary** (§6 above); the final-line P2C is reserved from the pair cap; questions
  without a valid P2C stay in behavioural evaluation and in the coverage accounting. (3) **Answer-role validity is a separate check
  from trie correctness**: the synthetic "1960" vs "Rice University" contrast is now a negative test case and a date-vs-date
  alternative the positive one (`tests/test_musique_task.py`); cue expressions do not establish answer role or rejection on their
  own — the Stage-3 audit samples across questions and event sites and labels wrong-role candidates and unresolved alternative
  semantics explicitly. (4) Passage-only coverage reported separately from augmented coverage (§9). (5) **M1 is reassessed after
  these corrections**; if the audited development measurement stays saturated, the tie rule is a prospectively fixed simpler one
  (the smaller λ within the task-score tie band), never a reading of tiny M1 differences as mechanism differences. (6) The event
  export and the EF-MQ pair ledger are distinct reviews; AI may draft public-text annotations, the author's adjudication is the
  record, and `unsure` never counts as validated. Clinical-source mirroring deferred.
- 2026-10-23 (the 10-question teacher smoke, AICR rtx-devel 1471710 / 1472047; `DT-004/smoke10`): (a) the teacher's `Answer:` line is
  not always a short answer — 3 of 10 were sentences ("There is no information provided in the …", "France was occupied by Germany from
  194…", "The civil war in Colombia, where …"; 8–10 words, below the 30-word degeneracy cap); they parse as valid, score 0 and are not in
  the candidate set. Stage 3 decides whether the instruction is tightened (a one-line answer rule the teacher follows) or the parser keeps
  them and the audit classifies them; the rule must be fixed before any reserved output. (b) `answer_in_candidates` 6 / 10 on real traces
  (the four misses: the three sentences and an alias "Kilkenny Castle in Kilkenny, Ireland"); the emitted answer is added as its own
  candidate in that case (`role = answer`), so events still exist, and the miss is reported as coverage. (c) Event yields on real traces:
  P2 median 4.5 per trace (≥ 1 on 10 / 10), P2C on 7 / 10 (0–20 per trace), trace-role candidates median 2.5, NULL 20, bad tokenisation 1,
  prefix pair 1, max P2 competitors median 130 (the `cand-v1` set is broad: 226 candidates per question); traces are short (median 472
  generated tokens). (d) The base student's M1-type fraction-positive on the teacher's traces is 0.90 (P2, n 40) and 0.987 (P2C, n 76)
  — near the ceiling, so the selector's tie-break may not discriminate on this task; Stage 3 measures it on `mq_val`-scale development
  data before the lock and the lock states the rule's reach. (e) A 10-note smoke ranking is dominated by one late head (L39H37, pool
  weight 0.77 at P2) — smoke only, never a frozen set; the development ranking `HD-MQ-dev` uses ≈ 50 questions.
- 2026-10-23: **YaRN off** for MuSiQue (teacher and student at their native 32k windows): prompts are ≈ 2.5–3.5k tokens and the cap is 16,384, so the clinical ×4 / ×2 overrides are not needed; `--yarn-factor 1.0` everywhere in `dt004_smoke.sbatch` and the launchers.
