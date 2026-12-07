# scripts/dt007 — explanation interpretability (PLAN/DT-007-EXPLAIN.md)

New files only: nothing that a DT-006 lock hashes is edited. The DT-006 / DT-005 readers' functions are imported unchanged.

| file | stage | what it does |
|---|---|---|
| `a_units.py` | A (§3) | per-unit records of the frozen evidence-follow rule (DT-006 §3; `evidence_follow.py`'s loop replicated in its order) plus each emitted code's traceability to the reasoning; codes and flags only |
| `a_read.py` | A (§3) | THE Stage A read: per-arm rates (the frozen `boot_rate`), the §6 seed-paired contrasts (`codiesp_transfer_read.mean_contrast`), the room flags; refuses unless every arm's counts equal the frozen reader's own (rule 59); never overwrites |
| `a_run.sbatch` | A (§3) | cpu job: the frozen reader + `a_units.py` per arm × batch (`conf`, `test250`), then `a_read.py` per batch |
| `evidence_heads.py` | B (§4) | one model on one batch, teacher-forced on the teacher's traces: the pooled attention of the `sup` / `trained` / `own` / `random` (or teacher) pools at the evidenced P1 windows, P1, P2C and P2 events, as masses on the gold span, the gold note windows, the other codes' evidence, the case text and the rest; numbers and code strings only |
| `evidence_heads.sbatch` | B (§4) | one GPU job over ARMS × BATCHES; checks the lock before every arm × batch (the real run); `OUT_ROOT=…/B_smoke LIMIT=n` for the smoke |
| `evidence_heads_read.py` | B (§4) | THE Stage B read: lifts per input, the teacher validity rule, the primary and the secondaries (incl. vs no-window); refuses on a lock or mapping mismatch; never overwrites |
| `read_b.sbatch` | B (§4) | the guarded read: refuses a batch unless all 18 models have DONE, then the frozen reader under the lock |
| `lock.py`, `lock_b.sbatch` | B (§4) | the lock: sha256 of the code + import path + inputs, written once before the first output; `check` used by the launcher and the reader |
| `pull_nowindow.sbatch` | B (§2) | the Explorer-only no-window checkpoint back to AICR, sha256 two-sided |
| `evidence_heads_posthoc.py` | B (§4 item 12) | the POST-HOC decomposition (absolute share on the gold windows / spans), registered after the read; descriptive |
| `rank_own.sbatch` | B2 (§4b) | an arm's own CodiEsp ranking on b0 by the §6 protocol (the transfer launcher's ranking commands verbatim) — for the no-window student |
| `evidence_heads_b2.sbatch` | B2 (§4b) | the locked `evidence_heads.py` on test250 (a copy of the B launcher with the B2 differences); `PERHEAD=1` runs the per-head pass |
| `evidence_heads_perhead.py` | B2 (§4b item 7) | per-head masses (doc, gold windows, gold spans, other evidence) at the window / P1 / P2C for every pooled head; .npz per input |
| `evidence_heads_b2_read.py` | B2 (§4b) | THE B2 read: own-heads window lift primary, POSITIVE = detected with the teacher validity met; secondaries; refuses on lock / mapping |
| `perhead_read.py` | B2 (§4b item 7) | descriptive: per-head MISTILL − CoT-KD on the shared own heads, the sup- vs own-weighted averages |
| `read_b2.sbatch`, `lock_b2.sbatch` | B2 (§4b) | the guarded reads (pooled / per-head) and the B2 lock (after the no-window ranking, before any output) |
| `evidence_delete.py` | D1 (§6a) | the gold-evidence deletion test: per evidenced code, the gold spans vs a matched non-evidence control deleted (evidence_edit's filler), the decision margins by crop-and-refeed, and the same with the arm's own P1 heads ablated |
| `evidence_delete.sbatch`, `evidence_delete_read.py`, `read_d1.sbatch`, `lock_d1.sbatch` | D1 (§6a) | the launcher, THE D1 read (the author's thresholds), the guarded read, the lock (thresholds file included) |
| `mdace_extract.py` | E (§7) | the MDACE note ids out of the author's NOTEEVENTS.csv, read as MDACE reads it; linkage + offset checks; counts only on stdout (DUA storage for the output) |
| `mdace_build.py` | E (§7 item 2) | the MDACE set in the students' `nodx` format (PHI → `___`, the training `strip_dx`, mapped evidence offsets, in-inventory gold); the data card |
| `mdace_prep.sbatch` | E (§7 item 2) | the build (idempotent) + the shortlist with the DT corpus's construction (RT-003, linear+dense, K 1000, completion 200) |
| `mdace_gen.sbatch` | E (§7 item 3) | the teacher's MDACE traces: vLLM at TR-008's decoding, YaRN ×2, sharded; the guarded pack + `PACK_SUMMARY.json` |
| `mdace_io.py` | E | the ICD prompt's regions, the evidence offsets, the CodiEsp adapter's site tag, Stage B's mapping check |
| `mdace_evidence_heads.py`, `mdace_evidence_delete.py` | E (§7 items 6–7) | copies of the locked B / D1 passes' `run` with only the ICD-task + MDACE differences (and `--shard`); own = in-domain HD-S ranking, `own_cx` = B2's |
| `mdace_e.sbatch`, `mdace_read.py`, `read_e.sbatch`, `lock_e.sbatch` | E (§7 item 8) | the launcher (both passes per arm), THE E read (the frozen readers' rules; equality-tested), the guarded read, the lock |
| `mirror.sbatch` | all | artifacts/DT-007 to Explorer, verified by file count + size sum + spot sha256 |

Tests: `tests/test_dt007_a.py` (synthetic CodiEsp layout, the frozen reader's own fixtures), `tests/test_dt007_b.py` (no model: spans, categories, events, pools, masses; the reader end to end incl. the lock / mapping refusals and the validity label). `tests/test_dt007_e.py` (no model, no MIMIC text: the PHI map, strip_dx = the training copies, the build on a synthetic chart, the ICD regions, the site tag; the E reader equal to the frozen B2 / D1 readers on synthetic trees, its refusals).
