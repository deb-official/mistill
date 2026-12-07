#!/bin/bash
# push_repo_to_box.sh <ip> -- ON THE LAPTOP: ship HEAD to a rented box as a git archive (rule 2: a box runs whatever archive it holds)
# into a FRESH directory, then swap it in by rename: a step already running keeps its open files and cwd (the old tree, renamed),
# the next step sees the new tree. Never extracts over files a running bash script is reading (rule 10).
set -uo pipefail
IP="${1:?ip}"; KEY=~/.ssh/lambda-gpu; REPO=~/research/code/mistill; SHA=$(git -C "$REPO" rev-parse --short HEAD)
SSHB="ssh -i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes ubuntu@$IP"
(cd "$REPO" && git archive --format=tar HEAD) | $SSHB "rm -rf ~/mistill/repo.new && mkdir -p ~/mistill/repo.new && tar -x -C ~/mistill/repo.new && echo $SHA > ~/mistill/repo.new/.archive_sha" || { echo "push failed"; exit 1; }
$SSHB "mv ~/mistill/repo ~/mistill/repo.old.\$(date +%s) && mv ~/mistill/repo.new ~/mistill/repo && cat ~/mistill/repo/.archive_sha" && echo "BOX_REPO_AT $SHA"
