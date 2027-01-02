# DT-015 run log (append; not locked)


* 2026-12-19 16:11 EST. Reproduction check (AICR cpu job 2274566, `dt015_code/repro.py` from the staged tree): stored
  HD-001 / HD-002 contrast rankings reproduce exactly from attr.npz (every kind equal; P2C on 92 notes for HD-001, 100
  for HD-002). NULL margins as §3.2.
* 2026-12-19 16:46 EST. `placebo.py stats` (AICR cpu job 2274631, staged tree 9e48837 = placebo.py as committed in
  b553352; output `/scratch/$USER/dt015_code/out/placebo_stats.json`), 493 notes, 155,112 source events, all
  placed (missing 0) at every G. Reused share: G 8 0.052, G 16 0.290, G 24 0.605, G 32 0.772; |q' − q| median 103 /
  317 / 305 / 427 tokens. By the §2.1 rule (committed before this output) no G in {16, 24, 32} has reuse ≤ 10%, so
  **G = 16**. Flag for the lead: at G = 16, 29% of placebo events share a position with another placebo event (their
  bucket axes and keys differ, the teacher row is the same), so PLA's rows cover fewer distinct positions than ATT's.
  The rule stands unless amended before the teacher pass; G ∈ 9..15 (still off every MISTILL row) is the only
  lower-reuse option the rule left out.
* 2026-12-19 17:30 EST. After amendment 1 (AICR cpu job 2275227, tree 7dfde52; 14 unit tests pass in the same job;
  output `/scratch/$USER/dt015_code/out/placebo_stats_a1.json`): every event still placed (missing 0) at every
  G; reused share unchanged (G 8 0.052, G 16 0.290, G 24 0.605, G 32 0.772); |q' − q| median 105 / 337 / 337 / 459.
  **G = 16** by the same rule.
* 2026-12-19 15:55–17:35 EST. Unit tests: 13 pass (AICR cpu job 2274811, tree 748ecef), then 14 with amendment 1's test
  (job 2275227). GPU smokes on Lambda box 81b9663f (gpu_1x_h100_pcie, USD (withheld)/hr), table in §4.
* 2026-12-19 17:28 EST. Box 81b9663f terminated (up 16:24–17:28 EST ≈ 1.1 h ≈ USD (withheld)). Nothing pulled back: the smoke
  outputs are not results; their numbers are in §4. Staging was from Explorer xfer (count + bytes verified; HD-001
  and HD-S-SmolLM3-3B differ only by their *.log files, excluded).

* 2026-12-19 17:40 EST. Amendment 3 committed (a8d4cdd, pushed to private) before any lock. Row-key-group placement at
  G = 16 (AICR cpu job 2275728, tree a8d4cdd; 16 unit tests pass in the same job; output
  `/scratch/$USER/dt015_code/out/placebo_stats_a3.json`): all 155,112 events placed, missing 0; reused share
  0.230 (events; the per-event figure before amendment 3 was 0.290); |q' − q| median 399, p90 2931.
* 2026-12-19 17:47 EST. LOCK_E written (AICR cpu job 2275789, tree repo_a8d4cdd):
  `${AICR_DURABLE}/artifacts/DT-015/LOCK_E.json`, 36 code files + 5 inputs, sha256 ee747120...f0.
  E submitted on AICR RTX (strict gate first, lead's decision 4): null HD-001 0/2, 1/2 = 2275807, 2275808; null HD-002
  0/2, 1/2 = 2275809, 2275810; rerank 2275811 (afterok); knock-in HD-001 shards 0–11/12 = 2275812–2275823 (afterok).
  Fallback to Lambda / Explorer under the cross-hardware gate only if these have not started by 2026-12-22 12:00 EST.
* 2026-12-19 17:42–17:46 EST. C boxes launched, all Lambda gpu_1x_h100_pcie at USD (withheld)/hr, us-west-3:
  dt015-c1 e539249fb0764403b8032826d6b5e35e (ATT s1; vLLM eval smoke first), dt015-c2 e0aea6ee84874b7d931ae2cf51c4fab0
  (ATT s2), dt015-c3 e727bc2b000848a6a2a2f1f8de1fcc75 (PLA s0; hub), dt015-c4 3256826c9b69484b9b5d2f2ea2efea31 (PLA s1),
  dt015-c5 835863af8da446cd9d9a55fef1d491fb (PLA s2), dt015-c6 d72ad2301ad9420b8421a70ebe06cede (ATT s0 chain only).
  Each runs one sixth of the placebo pass first. Setup (uv envs from the locks, vLLM 0.29.0, torch 2.13.0+cu129, driver
  570.148.08) done on all six by 17:55 EST; staging from Explorer xfer, verified by count + bytes per path.
* 2026-12-19 17:52 EST. `placebo.py check` fixed for amendment 3 before LOCK_C (1174c1a): a moved row-key group repeats
  its key exactly as often as the ranked record does, so the check now requires equal key multiplicities instead of no
  duplicate keys. New test file `tests/test_dt015_check.py` (tests/test_dt015.py is under LOCK_E); 17 tests pass on c1.
* 2026-12-19 18:15 EST. vLLM eval smoke on c1 before any training: base SmolLM3-3B, 2 test notes, metrics / las /
  mechanism written, no HF fallback, no Traceback (6 min). LOCK_C written on c1 from tree 3d9a3ab (110 code files + 7
  inputs, sha256 f2fdd8d4951a5182...), copied to all six boxes, `lock.py check` OK on each.
* 2026-12-19 18:18–18:22 EST. Placebo pass shards 0–4/6 started on c1–c5 (each after its Explorer staging logged
  STAGE_DONE with no mismatch); shard 5/6 on c6 starts when c6's staging (Qwen3-14B + the ATT s0 run) completes.
  Pace ≈ 25 s/note, 82–83 notes per shard. ATT cells (c1 s1, c2 s2, c6 s0 chain only) start as soon as their shard
  ends; c3–c5 wait for the hub (gather, check, match on c3's CPU), so they are idle while it runs (the set does not
  exist before then). AICR pull-back job 2276257 (cpu, tree repo_3d9a3ab) polls every 10 min; each box is terminated
  after its PULLED_OK, c3 only after the placebo set and its JSONs are copied to /work.

- 2026-12-19 19:36 EST (lead): the laptop orchestrator's `cell()` guard (`pgrep -f box_cell_c.sh` inside the remote command)
  matched its own command line, printed RUNNING and never started any cell, while recording each as started
  (orch.log CELL_STARTED 18:48–19:05). No C cell had run; all six boxes sat idle ~32–48 min (≈ USD (withheld)). Found by the lead's
  stall watcher; all six cells started by hand at 00:37:33 UTC (19:37 EST) with the same command line as `box_cell_c.sh`
  expects (ARM_C/SEED/GPUS=0/EVAL/CHAIN=1; c6 EVAL=none), logs `cell_<run>.log`, LOCK_C unchanged. The same self-match
  disabled term.sh's failed-cell detection; fixed (bracketed `ps | grep`) and restarted. Hub verdicts (19:05) unaffected:
  CHECK PASS, MATCH PASS (pairs equal per pool, 0 bad notes on seeds 0–2), manifest 557d99d0f6779700, 494 files.

## 2026-12-20 ~01:30 EST — run E read (lead)

E jobs 2275807–2275823 all COMPLETED 2026-12-19 (20:10–22:59 EST). LOCK_E checked OK; read lock
`artifacts/DT-015/READLOCK_E.json` (sha256 58749dfe…) written before the read (reader read_e.py, lock.py, plan; inputs
LOCK_E, HD-001/HD-002 head_sets_contrast). Read on AICR cpu from repo_3d9a3ab (= LOCK_E code; HEAD differs by this log only)
→ `artifacts/DT-015/E_RESULT.{json,md}`.

Validity (§3.3): STRICT met (clean |Δ| median 0.00 over 8,610 events; sets |Δ| median 0.00, p90 0.18 over 103,320).
Agreement with P0-REC's stored-record floored necessity (reference all): P1/P2/P2C global k8 0.49/0.49/0.50 both; P1 k3
0.21 both; P1 bottom k40 0.37 vs 0.36 → agree.

Pre-registered readings (§3.4):
- (i) reference: bottom-40 anomaly reproduces at P1 and P2, and stays under trace and resample references →
  "large-set ablation not selective": Table 1's necessity column is not head-specific at k = 40. Global k = 8
  necessity "stands" for P1, P2, P2C.
- (ii) layer-matched random: "special beyond their layers" for P1, P2, P2C (knock-in of layer-matched random ≈ 0).
- (iii) NULL with the top-letter target: P1 "sets stable" (6/8, 32/40; pools stand, 31/40) BUT set-level effect not
  robust (K(global_tn, 8) 0.31 vs K(global, 8) 0.67) → by the rule Table 1 is re-ranked at P1 and the change disclosed;
  P2 "partial" (5/8, 25/40), set-level robust, "pool caveat" (24/40); P2C "sets change" (3/8, 13/40), set-level robust
  (0.72 vs 0.70), "pool caveat" (11/40). Pool caveat = disclosure in the method; no retraining from E alone.
- (iv) floor: not robust (floored vs raw global k8: P1 0.49/0.61, P2 0.49/0.76, P2C 0.50/0.63) → floored values replace
  the printed ones; "top-40 flips" does NOT stand (median flip share 0.24/0.22/0.23 < 0.5).
Paper consequences go to the round-3 panel before any paper edit.

## 2026-12-20 ~10:45 EST — run C complete and read (lead)

Terminations (term.sh, each after PULLED_OK in AICR pull job 2276257): c6 03:09, c5 09:56, c3 10:08 (after the placebo set
+ placebo_meta copied to /work), c4 10:18, c1 10:28, c2 10:29 EST; ALL_PULLED 10:25. No dt015 box remains; term.sh stopped.
Box-hours ≈ 92.1 (launched 17:42–17:46 EST Dec 19) ≈ USD (withheld) at USD (withheld)/hr, including ≈ USD (withheld) idle from the orchestrator bug.
LOCK_C and placebo_match.json landed in `artifacts/DT-015/placebo_meta/` (not DT-015/): LOCK_C sha256 f2fdd8d4… = the
recorded one; its 110 code hashes match repo_3d9a3ab (its inputs are box paths, so `lock.py check` cannot run on AICR).
Read lock `DT-015/READLOCK_C.json` (sha256 523410a8…) before the read; `read_c.py --match placebo_meta/placebo_match.json`
→ `DT-015/C_RESULT.{json,md}`. Validity met (configs equal across arms; 124 steps each; match PASS).

Preconditions: MIS − REF +0.283 [0.245, 0.322]; ATT − REF +0.316 [0.276, 0.356] (134/150 higher).
PRIMARY (pre-registered): PLA − REF −0.005 [−0.022, +0.011]; share per seed −0.01 / −0.00 / −0.03, pooled −0.02; PLA below
every ATT seed (9/9 pairs, each p < 1e-18) → **DECISION TOKENS MATTER**. Seeds 1–2 only (same code): same reading.
Secondary: PLA as a MISTILL variant "supported" (below); ATT in MIS pooled share 1.12, not below any → the interaction
term is not needed for the gain (bf16 SmolLM3, λ 0.1).
Beside (deciding nothing): P2C k8 all ≈ 0 (PLA − REF +0.007, ATT − REF −0.003); P2 k40 PLA − REF +0.013 [0.007, 0.019];
task F1 ATT − REF [−0.021, −0.0001] (a small detected cost for attention-only, lower end just past −0.02),
PLA − REF [−0.011, +0.010].
Paper consequences go to the round-3 panel.
