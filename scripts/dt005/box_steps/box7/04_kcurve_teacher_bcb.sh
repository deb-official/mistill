#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (e) head-budget curve, teacher, programming first mention
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
kcurve Qwen3-14B bigcodebench_tci 8,20,40,80
