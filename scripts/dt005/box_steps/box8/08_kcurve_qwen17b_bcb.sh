#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (e) head-budget curve, Qwen3-1.7B, programming first mention
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
kcurve Qwen3-1.7B bigcodebench_tci 2,6,8,11,22,40
