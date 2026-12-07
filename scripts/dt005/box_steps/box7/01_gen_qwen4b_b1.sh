#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (a) native: Qwen3-4B free generations on b1 (EURLEX, programming)
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
gen Qwen3-4B eurlex b1
gen Qwen3-4B bigcodebench b1
