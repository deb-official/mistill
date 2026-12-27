# DT-016 B1 — fixed-ranking by checkpoint crossing

All contrasts are MISTILL − bf16 CoT-KD on SmolLM3-3B at P2C, k = 40, note-clustered over three seed pairs.
Normalized values use common events and note-bootstrap intervals. Raw nats and ratio of sums are common-event
point contrasts. Intervals are note bootstrap, seed-level t, and seed × shared-note. No note identifiers are included.

| Ranking | normalized Δ [note 95%] | unique-query Δ | raw nats | ratio of sums | seed-level | seed × note | seed means |
|---|---|---|---:|---:|---|---|---|
| untrained-base ranking | +0.063 [+0.041, +0.084] | +0.054 | +0.487 | +0.063 | [+0.035, +0.091] | [+0.038, +0.087] | +0.076 / +0.059 / +0.054 |
| CoT-KD ranking | +0.060 [+0.037, +0.082] | +0.051 | +0.439 | +0.055 | [+0.032, +0.087] | [+0.035, +0.085] | +0.069 / +0.063 / +0.047 |
| MISTILL ranking | +0.120 [+0.095, +0.146] | +0.115 | +0.975 | +0.130 | [+0.071, +0.169] | [+0.087, +0.152] | +0.138 / +0.099 / +0.124 |

Primary base-ranking result: positive = true, large = false, raw-supported = true.
All three fixed rankings are positive on every seed; only the MISTILL ranking exceeds the +0.10 bar. Ranking-source range: 0.0607.
The large re-ranked gain is therefore partly ranking-dependent, with a smaller positive effect under every fixed ranking.
