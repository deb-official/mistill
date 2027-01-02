# Pre-registration locks

Each file here fixes a comparison before its test was scored: the outcome rules and thresholds, the checksums of
the inputs, and the sha256 of every code file the comparison runs (`code_sha256`), with the commit of the
development repository it was locked at (`code_commit`, `preregistration_commit`). The plan of each campaign
(`PLAN/DT-*.md`) states the reading, records every amendment with its time, and gives the outcome.

**Commit ids.** Until this repository was made public (December 2026), development happened in a private
repository whose history also holds the run-by-run logbook, which records per-note details under the MIMIC-IV
data use agreement, so that history cannot be published. This repository starts from one commit of the same
tree. The commit ids in the locks refer to the private history, which is kept frozen.

**Hashes.** `integrity.json` lists 355 files: 304 whose sha256 a lock records or a lock or plan cites, and 51 more
lock files. Of the 304, 238 match every lock and citation; 66 differ for a recorded reason (site-value
sanitization, post-lock amendments, different code versions between locks, or authorized public documentary derivatives). The
manifest gives each current SHA-256 and the reason for every difference; the historical public-release differences are
listed below.

| File | sha256 as locked (first 12) | What differs here |
|---|---|---|
| `scripts/dt005/bcb/exec_runs.sh` | `8cbe79cdcece` | 2 line(s) → 2: site values → `${AICR_DURABLE}` |
| `scripts/dt005/bcb/sandbox.sh` | `77be759715e1` | 1 line(s) → 1: site values → `${AICR_DURABLE}` |
| `scripts/dt006/lambda/s1c_box_prep.sh` | `ad9e46dd8f7a` | 1 line(s) → 1: site values → `${AICR_DURABLE}`, `${EXPLORER_DURABLE}` |
| `scripts/dt006/stage1_8b_s1_explorer.sh` | `79f93389bd69` | 1 line(s) → 1: site values → `${EXPLORER_DURABLE}` |
| `scripts/dt006/stage1b_8b_lambda_aicr.sh` | `b5d155a76cae` | 1 line(s) → 1: site values → `${AICR_DURABLE}` |
| `scripts/dt006/stage1b_8b_lambda_explorer.sh` | `b089c4782812` | 1 line(s) → 1: site values → `${EXPLORER_DURABLE}` |
| `scripts/dt010/launch_pc.sh` | `7357ac06727d` | 1 line(s) → 1: site values → `${AICR_DURABLE}` |
| `slurm/site-aicr.sh` | `5a6ae17221a5` | 1 line(s) → 5: site values → `${AICR_DURABLE}`; the four lines that read `slurm/site.local.sh` added |
| `slurm/site-explorer.sh` | `3e298e0827c8` | 1 line(s) → 5: site values → `${EXPLORER_DURABLE}`; the four lines that read `slurm/site.local.sh` added |

4 hashed files changed after their lock in the development history, so their current sha256 differs from the
locked one in the private history as well. What changed:

- `scripts/dt005/dt005_stageb.sbatch` (DT-005-CHAR_LOCK.json): the YaRN factor, fixed at 1.0, became the variable
  `YARN` with default 1.0 (DT-006's CodiEsp prompts needed 2.0)
- `scripts/dt005/gate2_confirm.sbatch` (DT-005-CHAR_LOCK.json): DT-006 added the `codiesp` case, with its own lock file
- `scripts/dt006/s8b_ownheads_submit.sh` (DT-006-8B-OWNHEADS.lock.json): launcher settings (lanes and host memory per
  job; the attribution stage's default lanes went from 3 to 2) and skipping the stages whose outputs exist, so that a
  re-run resumes
- `src/mistill/tasks/__init__.py` (DT-005-CHAR_LOCK.json): DT-006 added the `codiesp` task to the registry

5 more hashed files match one or more locks and differ from another, which recorded another version of the file (the
code changed between the two locks: `scripts/precompute_targets.py`, `scripts/train_student.py`, `src/mistill/targets.py`,
`scripts/dt004/gate_weighting_sensitivity.py`, `scripts/dt005/pilot_compare.py`).

**Checked in CI** (every push to `main` and every pull request). `integrity.json` lists every file whose sha256 a
lock records or a lock or plan cites, and every lock file, with its sha256 here and, for each of the 18 files above
that differ from a lock, why. `scripts/ci/check_locks.py` recomputes them in CI, together with the hash of DT-010's
pre-registered Section 2, and fails if any locked file or lock changes; its docstring says what to do when a change
is intended.

## DT-018 public-release derivatives

The DT-018 public-tree cleanup preserves the original Stage A evidence at commit
`b29c55d64d7b0d9243fdc0bd7cd460153638b9b3` and records every current byte hash and difference reason in
`integrity.json`. Site-specific paths and account identifiers are environment placeholders, historical IP addresses are
withheld or replaced by documentation addresses, and monetary amounts in prose are withheld; approved numeric runtime
aggregates required by the numbers pipeline are retained. GPU-hours, timings, experimental
settings, numerical outcomes, and artifact hashes are retained.

The byte-identical Stage A A1 lock has SHA-256
`ed558249bfe3f457184193aae607fd4e4f8ba7533dfd31dc08e094795d4192ec`. Its explicitly authorized public documentary
derivative, `PLAN/locks/DT-018-STAGE-A-A1.lock.json`, has SHA-256
`3a22f3dc191e5711e9fe08581ca87f4654daacbb6cd4784227f1bd8196effa3f`. The derivative replaces protected site values and
withholds the cost cap; it does not replace the original lock for execution-time verification on AICR.

Two pre-existing DT-014 locks also have public site-value derivatives:

| File | Original SHA-256 at `b29c55d` | Public derivative SHA-256 |
|---|---|---|
| `PLAN/locks/DT-014/LOCK_B_READ.json` | `933a3f3cfb63b5a85b97eda8ee26937ebe1bde79001314554add5f8bb2e53c10` | `3b9600c57141473588d2c458ceac900ba52504d845e9637b88936424b888e992` |
| `PLAN/locks/DT-014/LOCK_D.json` | `bc537a7d5b18726a6a8caf9c2a551bc4abecd3a1cac8455dcc58022bc9e74294` | `7c53f01bad5212d27d56286eae33d6f7deca79266d60b9afb9f7feb47b39bdaa` |

`results/DT-018_STAGE_A.json` is byte-identical to the approved aggregate, SHA-256
`cd01ee40e8f1d2fb46ff744273c7c45e6132c192839a77d7e28e4cad2e5868a0`. The original pre-result plan hash and every
protected input hash remain recorded; no frozen Stage A input was regenerated or repaired for this public cleanup.

## DT-018 Stage B public-release derivatives

The original Stage B A1 execution lock is `/scratch/$USER/dt018/locks/DT-018-STAGE-B-A1.lock.json`, SHA-256
`ab28143d51ab99da59746d00ea3d5e3e4faf6d3e3e7724ab70871f694d7a0df6`. It passed full verification on AICR and
covers 111 code files and 137 inputs, including the 180-row protected candidate manifest, 15 selected checkpoints and
90 checkpoint files, 15 validation-derived own-head ranking files, A-attn pools and rule, the 18.600793 event multiplier,
evaluation/intervention orchestration, aggregate reader, tests, and the pinned cohort dependency wheel. Cohort prompt
verification covers 544 files. Protected manifests, paths, checkpoints, and rankings stay on AICR.

The public documentary derivative `PLAN/locks/DT-018-STAGE-B-A1.lock.json` has SHA-256
`3c3389676c87fe870ffc2a65aa9979ef42ed066f8d18727132206328a7f3d0c9`. It covers the same 111 public code files and
seven public inputs at implementation commit `657e7fe9da70e10b02d9a0c7f42a4fc8fb1f1574`. Public inventory paths use
environment placeholders. The public frozen inventory and sealed cohort aggregate have SHA-256
`5755375fa4508b4894f96f07e924acd3afc4819e503fa762ac827e14201644fd` and
`e49fcc3f03a1297552eca882dd757a157a42cf9813e61ee129083b3822bffd65`, respectively; the sealed candidate
manifest hash is `2c0b269d282eb8ff3612bb919acab0f93d487dc5a2cda25446ac7c9f7cb431d8`.
