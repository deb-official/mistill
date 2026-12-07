#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (e) head-budget curve, SmolLM3-3B, programming first mention
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
kcurve SmolLM3-3B bigcodebench_tci 3,7,8,14,29,40
