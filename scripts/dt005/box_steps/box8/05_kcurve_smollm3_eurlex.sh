#!/bin/bash
# DT-005 reassessment (the review's Step 1; record §4.9, design fixed 2026-10-27 16:00 before any output): (e) head-budget curve, SmolLM3-3B, EURLEX first naming
source $HOME/mistill/repo/scripts/dt005/reassess_lib.sh
kcurve SmolLM3-3B eurlex_to 3,7,8,14,29,40
