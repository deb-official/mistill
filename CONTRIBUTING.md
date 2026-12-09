# Contributing

Issues and pull requests are welcome: bug reports, ports to new models, tasks or datasets, and new controls.

## Before a pull request

With Python 3.11 on Linux x86_64, the platform the hash-pinned files are resolved for:

```bash
pip install --require-hashes -r requirements.lock.cpu.txt -r requirements.test.txt -r requirements.dev.txt
pip install --no-deps -e .
pre-commit install                    # the repository's checks, on every commit
python scripts/ci/fetch_tokenizer.py ~/.cache/mistill/qwen3-tokenizer
BCB_TOK=~/.cache/mistill/qwen3-tokenizer python -m pytest      # the tests (CPU)
```

On macOS with Apple silicon (PyTorch 2.11 publishes no Intel macOS build), replace the first line: install
`requirements.test.txt` and `requirements.dev.txt` the same way, then the versions in `requirements.lock.cluster.txt`
without its `torch`, `triton`, `cuda-*` and `nvidia-*` lines, and `torch==2.11.0`.

On either platform, `pre-commit run --all-files` (the pull request checklist) and every commit that changes a workflow
also need actionlint 1.7.12 on the `PATH`, which `requirements.dev.txt` does not install: a single binary from the
[release](https://github.com/rhysd/actionlint/releases/tag/v1.7.12) (CI checks the sha256 given in
`.github/workflows/ci.yml`).

CI runs the same checks and tests on every pull request (`scripts/ci/README.md`). Some tests are scripts
(`python tests/<file>.py`, the command in each docstring); `tests/test_scripts.py` runs each of them in its own
interpreter. Without `BCB_TOK`, the two script tests that need a tokenizer are skipped, and
`tests/test_task_bigcodebench.py` fetches `Qwen/Qwen3-14B`'s tokenizer from the Hugging Face Hub.

Never add data, model outputs or anything derived from credentialed datasets (MIMIC-III, MIMIC-IV) to the repository:
no note text, reasoning-trace text, per-note labels or note identifiers, not even in a test, a comment or a log.

## How this repository is maintained

- **One repository, one branch.** All development happens here, on `main`. Work in progress lives on short-lived
  branches and is merged once it is tested and documented.
- **Where things go.** The library in `src/mistill/`, entry points and readers in `scripts/` (one folder per later
  campaign, with a README), job scripts in `slurm/`, tests in `tests/`, one plan per campaign in `PLAN/`, the
  paper-facing record in `WALKTHROUGH/`, the numbers pipeline's output in `results/`, and `RESULTS_INDEX.md` mapping
  each result id to its scripts.
- **This is the live version.** `PLAN/` and `WALKTHROUGH/` describe what the current code does and what each run
  measured. When a run closes or a protocol changes, update them in the same change.
- **Comparisons on test data** are fixed before the test is scored: the plan states the reading, and a lock in
  `PLAN/locks/` records the outcome rules, the thresholds and the sha256 of the code it runs. Amendments are added to
  the plan with their time; the outcome is added to the same plan.
- **Numbers come from the pipeline.** Every number the paper reports is written by `scripts/paper_numbers*.py` from
  the artifacts, or is a hand-sourced macro whose comment names its source.
- **Private working files.** A maintainer's clone may hold a `local/` folder (the run-by-run logbook, site files,
  notes). Git ignores it and nothing in it is ever committed. If your clone has one, read `local/README.md` first.
- **Nothing site-specific in tracked files:** no absolute paths, user names, cluster accounts or credentials. Job
  scripts take every location from the environment (`MISTILL_DURABLE`, `MISTILL_ROOT`, and the values in
  `slurm/site.example.sh`).
