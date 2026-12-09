# Continuous integration

`.github/workflows/ci.yml` runs on every push to `main`, every pull request, weekly and on demand:

- **Checks** install the checkers (`requirements.dev.txt`) and actionlint's release binary (its sha256 checked), then
  run `pre-commit run --all-files` (`.pre-commit-config.yaml`): the repository's hygiene, the pre-registration locks,
  ruff (errors only), shell syntax and shellcheck (errors only), actionlint and zizmor on the workflows, and the JSON,
  YAML and TOML files parse. zizmor gets the job's read-only token, so that its online audits (known-vulnerable
  actions, impostor commits) run too. No hook rewrites a file.
- **Tests** install the cluster environment's versions (CPU build, `requirements.lock.cpu.txt`) and the test tools
  (`requirements.test.txt`), fetch and verify the tokenizer the paper used, and run `python -m pytest` with coverage;
  the job page shows a summary, and the JUnit, coverage and `pip freeze` reports are kept as an artifact.
- **CI passed** passes only if both jobs passed: the one check for a ruleset on `main` to require.

Every Python package CI installs comes from a hash-pinned file, as a wheel (`--only-binary :all:`).
`.github/workflows/scorecard.yml` runs OpenSSF Scorecard weekly and on every push to `main`, and uploads its findings
to code scanning; Dependabot (`.github/dependabot.yml`) updates the pinned actions monthly. GitHub pauses a scheduled
workflow after 60 days without activity in the repository; after a quiet period, re-enable the weekly runs with
`gh workflow enable ci.yml` and `gh workflow enable scorecard.yml`, or from the Actions tab.

| Script | What it does |
|---|---|
| `check_hygiene.py` | fails on anything that must never be committed: data, run or private paths, file types that can hold data, files over 1 MiB, MIMIC note identifiers (also in file names), MIMIC-IV's and MIMIC-III's de-identification placeholders, discharge-summary section headers, notebooks with outputs, keys and tokens, personal home directories |
| `check_locks.py` | recomputes the sha256 of every file a pre-registration lock records or cites, and of every lock, against `PLAN/locks/integrity.json`, and the hash of DT-010's pre-registered Section 2; `--update` rewrites `integrity.json` |
| `fetch_tokenizer.py` | fetches the Qwen3 tokenizer at the revision the paper pins and checks every file's sha256 |
| `junit_summary.py` | the Markdown summary on the job page |
| `lock_requirements.sh` | regenerates `requirements.lock.cpu.txt`, `requirements.test.txt` and `requirements.dev.txt` (hash-pinned, with uv; a rerun reproduces them) |

To run the same locally, see `CONTRIBUTING.md` (Before a pull request); `pre-commit run --all-files` runs every check
on every file, and needs actionlint 1.7.12 on the `PATH` for its actionlint hook.
