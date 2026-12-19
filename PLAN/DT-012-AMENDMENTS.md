# DT-012 amendments (dated; the locked plan PLAN/DT-012-CONTROLS.md is not edited while its cells run)

## A1 — 2026-12-16 01:45 EST: one step outward on the λ grid (author's decision)

- The pre-registered selection (`select_lambda.py --family mech_fp32 --student SmolLM3-3B`, W1.2's rule) over
  λ ∈ {0.003, 0.01, 0.03, 0.1} picked **λ = 0.003**: val micro-F1 0.124 / 0.120 / 0.123 / 0.104, three cells within the
  0.004 tie band, tie broken by M1 P2C fraction positive (0.770 / 0.766 / 0.762). 0.003 is the grid's lower EDGE.
- The plan (§2.1) says an edge winner is reported as such and does not extend the grid unless the author decides so.
  The author decided to extend it by ONE step: **λ = 0.001, seed 0, val evaluation only**, same locked launcher and source
  (49e9fa1), Box A GPUs 5–6, started 06:43 UTC.
- λ* = 0.003 seeds 1 and 2 (and s0's test evaluation + chain) were started at 06:40 UTC before the decision and keep running.
- Reading, fixed now: the selection is rerun over the five cells by the same rule. If 0.003 stays selected, nothing changes.
  If 0.001 is selected, its seeds 1 and 2 are trained and the 0.003 seeds 1-2 are reported as the pre-extension pick; the
  extension is not repeated (no further step outward). Disclosed in the paper either way.

### A1 outcome — 2026-12-16 (≈ 17:00 UTC)

- The λ = 0.001 cell finished (CELL_DONE, no errors). Selection rerun by the same rule over the five cells:
  val micro-F1 / M1 P2C = 0.126 / 0.770 (0.001), 0.124 / 0.770 (0.003), 0.120 / 0.766 (0.01), 0.123 / 0.762 (0.03),
  0.104 / 0.748 (0.1). Three cells within the 0.004 band; the P2C tie-break is level to three decimals
  (0.7703 vs 0.770), then the smaller λ → **λ = 0.001 selected**, again on the edge of the swept range.
- By the reading fixed above: no further step outward; 0.001 seeds 1 and 2 trained (Box A GPUs 3–4 and 5–6) and s0's test
  evaluation + chain run (GPU 1), same locked launcher and source 49e9fa1. The 0.003 seeds 1–2 are reported as the
  pre-extension pick. Disclosed in the paper: both picks sit on the grid's lower edge, and the 0.001 vs 0.003 choice rests
  on a val micro-F1 gap (0.002) inside the tie band and a tie-break level at three decimals.
