# Security policy

## Reporting a problem

Report security problems privately, through GitHub's private vulnerability reporting: the repository's **Security**
tab, then **Report a vulnerability** (https://github.com/deb-official/mistill/security/advisories/new). Please do not
open a public issue. Reports are acknowledged within a week where possible.

## Data from credentialed datasets

This repository must never contain data from MIMIC-III, MIMIC-IV or MIMIC-IV-Note: no note text, reasoning-trace
text, per-note labels or note identifiers. If you find any, report it the same way, privately, naming only the file
and the line. Do not quote it, in the report or anywhere else.

## Scope

The code on `main` and the latest release. The requirement locks (`requirements.lock*.txt`) record the environments
the experiments ran in (`requirements.lock.cpu.txt` is the cluster environment with PyTorch's CPU build, for CI), so
they stay as they are when a pinned package later publishes a security fix: use them to reproduce the paper, and
current releases of the packages for anything else.
