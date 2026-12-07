#!/bin/bash
# DT-005 programming screen: run a command INSIDE the official BigCodeBench evaluation image with no view of the host's /work,
# /home or the admin bind paths: --containall (fresh /tmp, /dev/shm, IPC, PID, env), --no-home, --no-mount bind-paths,cwd,
# --cleanenv, and ONE writable bind: a fresh per-run directory at /sandbox; the container's /tmp and /var/tmp live in a work
# directory INSIDE that run directory (--workdir; without it /tmp is apptainer's 64 MB session tmpfs and tasks writing files fail
# spuriously). SANDBOX_WORK overrides the work directory (one per round). Usage: sandbox.sh <run dir> <command...>
set -uo pipefail
SIF=${AICR_DURABLE}/envs/bcb_image/bcb_eval_v0.2.4.sif
RUN="$1"; shift
WORK="${SANDBOX_WORK:-$RUN/work}"
# the work dir is either inside the run dir or a FRESH node-local directory under /tmp/$USER/ (local disk: the harness's
# temp-dir cleanup and SQLite misbehave on NFS); it must not exist yet in the second case
case "$WORK" in
  "$RUN"/*) mkdir -p "$WORK" ;;
  /tmp/"$USER"/dt005bcb.*) [ -e "$WORK" ] && { echo "SANDBOX_WORK $WORK already exists"; exit 2; }; mkdir -p "$WORK" ;;
  *) echo "SANDBOX_WORK must be inside the run dir or a fresh /tmp/$USER/dt005bcb.* dir"; exit 2 ;;
esac
mkdir -p "$RUN"
# matplotlib config in the fresh /tmp; NLTK data
# the tasks expect is provided read from /sandbox/nltk_data. No DNS by default (the admin binds of /etc/hosts, /etc/resolv.conf
# are off): SANDBOX_DNS=1 binds those two files read-only (the NLTK download and the network-dependence diagnostic only).
DNS=(); [ "${SANDBOX_DNS:-0}" = 1 ] && DNS=(--bind /etc/resolv.conf:/etc/resolv.conf:ro --bind /etc/hosts:/etc/hosts:ro)
# env v2 (2026-10-27): no --no-home -- under --containall the home is an EMPTY directory in the work dir (not the host's; the
# probe checks), because libraries resolve ~ from the passwd entry, not $HOME (2 tasks failed writing it read-only); numba
# caches (librosa) in /tmp, the image's site-packages being read-only.
exec apptainer exec --containall --no-mount bind-paths,cwd --cleanenv --workdir "$WORK" --pwd /sandbox --bind "$RUN":/sandbox \
  "${DNS[@]}" --env MPLCONFIGDIR=/tmp/matplotlib --env NUMBA_CACHE_DIR=/tmp/numba --env NLTK_DATA=/sandbox/nltk_data "$SIF" "$@"
