#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (e) head-budget curve, Qwen3-4B, programming first mention
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
kcurve Qwen3-4B bigcodebench_tci 6,8,14,29,40,58
