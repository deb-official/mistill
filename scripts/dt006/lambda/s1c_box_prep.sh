#!/bin/bash
# DT-006 Stage 1c, lock amendment 11 (LAPTOP side): make a freshly launched Lambda box ready to train C3 cells, every step checked.
#   bash scripts/dt006/lambda/s1c_box_prep.sh <box-ip>        (then start s1c_box_train.sh on the box)
# 1) box: MTU 1500 on the default route (bulk transfers stall at 9000, lambda-gpu-workflow), dirs, GPU line;
# 2) AICR's ~/.ssh/id_ed25519_lambda.pub authorised on the box (AICR pushes; the box never holds a cluster credential);
# 3) the repo as `git archive` of AICR's HEAD (no data: checked), unpacked at ~/mistill/repo with COMMIT;
# 4) AICR pushes data + traces + targets (~/bin/push-to-lambda.sh: file count + bytes) and Qwen3-14B's small files;
# 5) from Explorer through the laptop (small, no note text): the student's three tokenizer_config files + SOURCE.txt and the gate's
#    head sets (sha256 against the lock / Explorer); the head sets also go to AICR;
# 6) s1c_box_setup.sh on the box (env from the lock, student download at the locked revision, pinned sha256, GPU smoke).
set -euo pipefail
IP="${1:?usage: s1c_box_prep.sh <box-ip>}"; CAND=DeepSeek-R1-Distill-Llama-8B
B=${AICR_DURABLE}; X=${EXPLORER_DURABLE}; R=/home/ubuntu/mistill
BOX="ssh -i $HOME/.ssh/lambda-gpu -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ServerAliveInterval=30 -o LogLevel=ERROR ubuntu@$IP"
AI="ssh -o BatchMode=yes -o ConnectTimeout=40 -o ServerAliveInterval=30 -o LogLevel=ERROR aicr-jump"
EX="ssh -o BatchMode=yes -o ConnectTimeout=30 -o LogLevel=ERROR explorer"
AK="-i ~/.ssh/id_ed25519_lambda -o StrictHostKeyChecking=no -o ConnectTimeout=30 -o ServerAliveInterval=30"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
step () { echo "== [$(date '+%H:%M:%S')] $*"; }
step "1 box basics"
$BOX 'bash -s' <<'EOS'
set -e
dev=$(ip route show default | awk '{print $5; exit}'); sudo ip link set dev "$dev" mtu 1500
mkdir -p ~/mistill/repo ~/mistill/models ~/mistill/data/mimic4 ~/mistill/artifacts/DT-000 ~/mistill/artifacts/DT-001/runs ~/mistill/slurmlogs
echo "  $(hostname) $(uname -m) $dev $(ip link show "$dev" | grep -o 'mtu [0-9]*'); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1); GPUs $(nvidia-smi -L | wc -l); disk $(df -h ~ | awk 'NR==2{print $4}') free"
EOS
step "2 AICR key on the box"
PUB=$($AI 'cat ~/.ssh/id_ed25519_lambda.pub'); [ -n "$PUB" ] || { echo "no AICR pubkey"; exit 1; }
printf '%s\n' "$PUB" | $BOX 'k=$(cat); grep -qxF "$k" ~/.ssh/authorized_keys || echo "$k" >> ~/.ssh/authorized_keys; echo "  authorized_keys: $(wc -l < ~/.ssh/authorized_keys) keys"'
$AI "ssh $AK ubuntu@$IP true" && echo "  AICR -> box ssh OK"
step "3 code (git archive of AICR HEAD)"
C=$($AI "cd $B/repo && git rev-parse --short HEAD && git archive --format=tar.gz -o /tmp/s1c-src.tgz HEAD && tar tzf /tmp/s1c-src.tgz | grep -iE '\.(parquet|arrow|csv|ckpt|safetensors|pt|npz)\$|^data/|^artifacts/' | grep -vxF artifacts/REBUTTAL/A1/LOCK.json | wc -l" | tr '\n' ' ')
set -- $C; [ "${2:-x}" = 0 ] || { echo "archive check failed: [$C]"; exit 1; }; COMMIT=$1; echo "  commit $COMMIT, no data files in the archive"
$AI "scp -q $AK /tmp/s1c-src.tgz ubuntu@$IP:/home/ubuntu/s1c-src.tgz"
$BOX "rm -rf $R/repo && mkdir -p $R/repo && tar xzf ~/s1c-src.tgz -C $R/repo && echo $COMMIT > $R/repo/COMMIT && echo \"  repo: \$(find $R/repo -type f | wc -l) files\""
step "4 data from AICR"
$AI "LAMBDA_HOST=ubuntu@$IP PATHS='data/mimic4/dtk artifacts/TR-008 artifacts/DT-000/targets_dtk artifacts/DT-001/targets_mech_dtk' bash ~/bin/push-to-lambda.sh" | tee $T/push.log
grep -q MISMATCH $T/push.log && { echo "PUSH MISMATCH"; exit 1; }; [ "$(grep -c '  OK ' $T/push.log)" = 4 ] || { echo "push incomplete"; exit 1; }
$AI "rsync -a -e 'ssh $AK' --exclude='*.safetensors' --exclude='*.bin' --exclude='.cache' $B/models/Qwen3-14B/ ubuntu@$IP:$R/models/Qwen3-14B/" && echo "  Qwen3-14B small files OK"
step "5 Explorer files through the laptop"
$EX "cd $X && tar cf - models/$CAND/tokenizer_config.json models/$CAND/tokenizer_config.orig.json models/$CAND/tokenizer_config.templatefix.json models/$CAND/SOURCE.txt artifacts/HD-S-$CAND/head_sets_contrast.json" > $T/small.tar
mkdir -p $T/x && tar xf $T/small.tar -C $T/x
shasum -a 256 $T/x/models/$CAND/tokenizer_config.json | grep -q '^30e9c9d5b299f6f3' || { echo "tokenizer_config.json sha256 differs from the lock"; exit 1; }
HS=$(shasum -a 256 $T/x/artifacts/HD-S-$CAND/head_sets_contrast.json | cut -c1-64); HX=$($EX "sha256sum $X/artifacts/HD-S-$CAND/head_sets_contrast.json" | cut -c1-64)
[ "$HS" = "$HX" ] || { echo "head sets sha256 mismatch"; exit 1; }; echo "  head sets ${HS:0:16} (= Explorer), tokenizer_config 30e9c9d5 (= lock)"
$BOX "mkdir -p $R/models/$CAND $R/artifacts/HD-S-$CAND && tar xf - -C $R" < $T/small.tar
$AI "mkdir -p $B/artifacts/HD-S-$CAND && tar xf - -C $B artifacts/HD-S-$CAND/head_sets_contrast.json && sha256sum $B/artifacts/HD-S-$CAND/head_sets_contrast.json | cut -c1-16" < $T/small.tar | sed 's/^/  on AICR: /'
step "6 setup on the box (env, student, sha256, GPU smoke)"
$BOX "cd $R/repo && bash scripts/dt006/lambda/s1c_box_setup.sh" | tee $T/setup.log
grep -q SETUP_OK $T/setup.log && echo "PREP_OK $IP commit $COMMIT" || { echo "PREP_FAILED $IP"; exit 1; }
