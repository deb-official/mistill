## What this changes and why



## Checks

- [ ] `python -m pytest` passes (CONTRIBUTING.md sets up the environment)
- [ ] `pre-commit run --all-files` passes (with actionlint on the `PATH`, see CONTRIBUTING.md)
- [ ] No data from credentialed datasets (MIMIC-III, MIMIC-IV, MIMIC-IV-Note): no note text, reasoning-trace text,
      per-note labels or note identifiers, not even in a test, a comment or a log
- [ ] No file that a pre-registration lock records was changed, or the change is a site value recorded in
      `PLAN/locks/README.md` and `PLAN/locks/integrity.json`
- [ ] If this changes what a run does, `PLAN/` and `WALKTHROUGH/` describe the new behaviour
