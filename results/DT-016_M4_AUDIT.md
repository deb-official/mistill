# DT-016 M4 audit — generated summary

Source: `M4_AUDIT_A2.json` (Amendment 2). All contrasts are MISTILL − precision-matched CoT-KD at P2C, k = 40,
note-clustered over three seed pairs. Intervals in the table are note-bootstrap, seed-level t, and seed × shared-note.
Raw nats and ratio of sums are point contrasts on common events. No note or patient identifiers are included.

| Contrast | readout | normalized Δ [note 95%] | seed-level 95% | seed × note 95% | raw nats | ratio of sums |
|---|---|---|---|---|---:|---:|
| SmolLM3-3B bf16 | per-arm gates | +0.283 [+0.245, +0.322] | [+0.264, +0.301] | [+0.242, +0.324] | — | — |
| SmolLM3-3B bf16 | common events | +0.313 [+0.280, +0.346] | [+0.266, +0.360] | [+0.276, +0.351] | +2.171 | +0.308 |
| SmolLM3-3B bf16 | unique-query | +0.302 [+0.269, +0.337] | [+0.259, +0.345] | [+0.265, +0.341] | +2.098 | +0.300 |
| SmolLM3-3B fp32 | per-arm gates | +0.036 [+0.023, +0.049] | [+0.015, +0.056] | [+0.017, +0.054] | — | — |
| SmolLM3-3B fp32 | common events | +0.042 [+0.036, +0.049] | [+0.014, +0.071] | [+0.028, +0.055] | +0.257 | +0.033 |
| SmolLM3-3B fp32 | unique-query | +0.043 [+0.036, +0.050] | [+0.010, +0.076] | [+0.027, +0.057] | +0.248 | +0.033 |
| Qwen3-4B bf16 | per-arm gates | +0.031 [+0.019, +0.044] | [+0.028, +0.035] | [+0.019, +0.044] | — | — |
| Qwen3-4B bf16 | common events | +0.025 [+0.015, +0.035] | [+0.018, +0.032] | [+0.015, +0.036] | +0.267 | +0.033 |
| Qwen3-4B bf16 | unique-query | +0.021 [+0.011, +0.030] | [+0.013, +0.028] | [+0.010, +0.031] | +0.251 | +0.029 |
| Qwen3-4B fp32 | per-arm gates | +0.030 [+0.023, +0.037] | [-0.030, +0.090] | [+0.004, +0.051] | — | — |
| Qwen3-4B fp32 | common events | +0.029 [+0.023, +0.036] | [-0.034, +0.093] | [+0.001, +0.050] | +0.097 | +0.028 |
| Qwen3-4B fp32 | unique-query | +0.028 [+0.022, +0.034] | [-0.029, +0.085] | [+0.003, +0.046] | +0.095 | +0.027 |

Every headline contrast keeps its sign on common events and in raw nats and ratio of sums. The large SmolLM3 bf16
contrast also remains large with one vote per decision query. The Qwen fp32 seed-level interval includes zero; its
note and seed × shared-note intervals are reported beside it. SmolLM3 bf16 at k = 8 changes zero-exclusion verdict
between per-arm and common gates; Qwen fp32 at k = 8 reverses sign. These are secondary outcomes, not hidden caveats.

First-mention strata are sparse. Unique-query weighting preserves the main effect. Rejection labels apply only to Qwen
event indices and are a small labeled sample, not population estimates.

| Contrast | stratum | event–seed pairs | notes | normalized Δ [note 95%] |
|---|---|---:|---:|---|
| SmolLM3-3B bf16 | first mention | 335 | 55 | +0.693 [+0.484, +0.928] |
| SmolLM3-3B bf16 | repeat mention | 9035 | 150 | +0.299 [+0.265, +0.334] |
| SmolLM3-3B fp32 | first mention | 356 | 59 | +0.060 [+0.006, +0.122] |
| SmolLM3-3B fp32 | repeat mention | 10183 | 150 | +0.041 [+0.034, +0.048] |
| Qwen3-4B bf16 | first mention | 333 | 55 | +0.109 [+0.056, +0.169] |
| Qwen3-4B bf16 | repeat mention | 9950 | 150 | +0.023 [+0.012, +0.033] |
| Qwen3-4B bf16 | rejected alternatives | 63 | 19 | +0.036 [-0.045, +0.117] |
| Qwen3-4B bf16 | other labeled events | 76 | 22 | +0.091 [-0.034, +0.254] |
| Qwen3-4B fp32 | first mention | 340 | 56 | +0.055 [+0.018, +0.099] |
| Qwen3-4B fp32 | repeat mention | 10341 | 150 | +0.028 [+0.021, +0.035] |
| Qwen3-4B fp32 | rejected alternatives | 69 | 21 | +0.075 [+0.031, +0.121] |
| Qwen3-4B fp32 | other labeled events | 78 | 23 | +0.038 [+0.003, +0.076] |
