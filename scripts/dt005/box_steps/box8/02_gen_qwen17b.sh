#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (a) native: Qwen3-1.7B free generations on b0 and b1 (EURLEX, programming)
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
for T in eurlex bigcodebench; do for B in b0 b1; do gen Qwen3-1.7B $T $B; done; done
