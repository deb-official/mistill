# shellcheck shell=bash
# Site values for the job scripts. Copy this file to slurm/site.local.sh (ignored by git) and fill it in;
# slurm/site-aicr.sh and slurm/site-explorer.sh source it, so `source slurm/site-aicr.sh` sets everything.
# Every value below is an example.
#
# #SBATCH lines cannot read variables: the few that name a site path (e.g. an --output under ${AICR_DURABLE}) show the
# variable; override them on the command line (sbatch --output=... --chdir=...).

# Cluster A ("AICR" in the job scripts): the project's durable space and the experiment root under it
# (repo, envs, models, data, artifacts, logs)
export AICR_PROJECT="/work/<group>/<project>"
export AICR_DURABLE="$AICR_PROJECT/mistill"

# Cluster E ("Explorer"): the lab's durable space, the experiment root, and the data-transfer host
export EXPLORER_PROJECT="/projects/<lab>"
export EXPLORER_DURABLE="$EXPLORER_PROJECT/mistill"
export EXPLORER_XFER_HOST=xfer.cluster-e.example.edu
export EXPLORER_XFER="$USER@$EXPLORER_XFER_HOST"

# Rented boxes (slurm/site-lambda.sh, scripts/*/lambda/): the box's address, the transfer hosts whose route the setup
# script pins to MTU 1500, and the public key the clusters use to reach the box
export BOX_IP=203.0.113.10
export XFER_ROUTE_IPS="198.51.100.1 198.51.100.2"
export AICR_TO_LAMBDA_PUBKEY="ssh-ed25519 <key> aicr-to-lambda"
