# Pre-registration locks

Each file here fixes a comparison before its test was scored: the outcome rules and thresholds, the checksums of
the inputs, and the sha256 of every code file the comparison runs (`code_sha256`), with the commit of the
development repository it was locked at (`code_commit`, `preregistration_commit`). The plan of each campaign
(`PLAN/DT-*.md`) states the reading, records every amendment with its time, and gives the outcome.

**Commit ids.** Until this repository was made public (December 2026), development happened in a private
repository whose history also holds the run-by-run logbook, which records per-note details under the MIMIC-IV
data use agreement, so that history cannot be published. This repository starts from one commit of the same
tree. The commit ids in the locks refer to the private history, which is kept frozen.

**Hashes.** 144 files have their sha256 recorded in a lock or cited in a record. 135 of them are
byte-identical here. 9 differ, only where a site value (a cluster project path, a user name, a host
name or address) was replaced by a variable that the job scripts read from `slurm/site.local.sh` (see
`slurm/site.example.sh`); nothing else in these files was edited. Every Python file among them is byte-identical.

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

4 hashed files changed after their lock in the development history, so their current
sha256 differs from the locked one in the private history as well; the plans record these amendments:

- `scripts/dt005/dt005_stageb.sbatch` (DT-005-CHAR_LOCK.json)
- `scripts/dt005/gate2_confirm.sbatch` (DT-005-CHAR_LOCK.json)
- `scripts/dt006/s8b_ownheads_submit.sh` (DT-006-8B-OWNHEADS.lock.json)
- `src/mistill/tasks/__init__.py` (DT-005-CHAR_LOCK.json)
