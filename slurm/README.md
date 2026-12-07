# Running MISTILL jobs on the H200 cluster

## Cluster facts that shape every job

| Fact | Consequence |
|---|---|
| **Compute nodes have no internet** (verified: HF/PyPI/CDN all fail) | Stage env + weights from the login node; run with `HF_HUB_OFFLINE=1` |
| **Walltime: `gpu` 8h is our maximum** | Long work must checkpoint + resume |
| We can use ONLY: `gpu` (8h), `gpu-short`/`gpu-interactive` (2h), `short` (2d, CPU-only), `sharing` (1h) | `multigpu` and all ~60 PI-owned partitions reject us: "User's group not permitted" |
| QOS **per-job** GPU caps: `gpu` **1**, `gpu-short` **2**, `gpu-interactive` 1 (per-user: `gpu` 4, `gpu-short` 2) | 1-GPU array tasks on `gpu`; `gpu-short` is the only way we can run 2 GPUs in one job |
| `sbatch --test-only` reports **schedulability, not entitlement** | It accepted `gpu:h200:8` on `gpu`; the real job sat in `PENDING(QOSMaxGRESPerJob)` forever. Use `sacctmgr show qos` for limits |
| **NCCL segfaults on the H200 nodes** unless IB is disabled | `export NCCL_IB_DISABLE=1` in every distributed job — see below |
| `hf download --local-dir` **cannot resume** under the login-node reaper | Use a `curl -L -C -` loop for anything over ~1 GB — see below |
| Heavy contention (54 pending GPU jobs observed) | Small jobs schedule far sooner than 8-GPU requests |
| sbatch inherits submitting cwd | `--chdir` + absolute output paths are mandatory |
| H200 = 141GB VRAM | Qwen3-14B (30GB weights + ~14GB KV @ 90k ctx) leaves ~97GB for hooks/patching |
| `/tmp` on compute = 298GB NVMe | Use `$TMPDIR` for fast intermediate I/O |
| `module` unavailable in batch scripts | We manage our own `uv` venv; don't rely on cluster modules |

## Distributed (multi-GPU) jobs: `NCCL_IB_DISABLE=1` is mandatory

Any job that initializes a process group on d[4052-4055] dies with **SIGSEGV and no Python
traceback**:

```
[0] NCCL INFO NET/IB : Using [0]irdma0:1/RoCE [RO]
[0] NCCL INFO Initialized NET plugin IB
Signal 11 (SIGSEGV) received by PID ...
```

Localized to a **bare `dist.all_reduce`** — not DDP, not the model, not gradient
checkpointing. Environment: torch 2.11.0+cu128, NCCL 2.28.9+cuda12.9, driver 570.86.15.

```bash
export NCCL_IB_DISABLE=1
```

Everything we run is single-node, where NCCL moves data over NVLink/P2P and never touches
the net plugin, so this costs no performance. Verified: with it set, `all_reduce`, DDP over
a toy module, and DDP over a real Qwen3 model all pass.

**A SIGSEGV leaves no traceback.** Instrument distributed entry points with flushed stage
markers before each major step (`set_device`, `init_process_group`, `from_pretrained`,
`DDP wrap`, `optimizer`, …) — the last marker printed is the only evidence of where it died.

## Staging large models: `hf download --local-dir` cannot resume

`hf download --local-dir` writes each attempt to a **new randomly-suffixed** `.incomplete`
blob, so a reaper kill restarts that shard from zero. Staging Qwen3-4B this way burned 24
attempts and **12 GB of orphaned partials** against the group quota while landing only the
smallest of three shards. Growing `du` looks like progress and is not — check for
materialized files, not directory size.

Use a resumable loop instead; `curl -C -` continues the same file, so every attempt makes
real progress:

```bash
url="https://huggingface.co/$REPO/resolve/main/$f"
exp=$(curl -sIL "$url" | awk 'BEGIN{IGNORECASE=1}/^content-length:/{v=$2} END{gsub(/\r/,"",v);print v}')
until [ "$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)" = "$exp" ]; do
  curl -sL -C - -o "$DEST/$f" "$url"; sleep 2
done
```

Verify the final size against the remote `Content-Length` — never trust exit status alone.
Working implementation: `gpu-scaling-bench/scripts/stage_model_resumable.sh`.

## Memory: DDP replicates optimizer state

Measured on one H200 (141 GB) at seq_len 8192, micro-batch 1:

| student | master weights | outcome |
|---|---|---|
| Qwen3-4B | fp32 (standard mixed precision, ~16 B/param) | **OOM at 129.6 / 139.8 GiB** |
| Qwen3-4B | bf16 (~8 B/param) | runs, 106.2 GB peak |

The cost is structural, not batch-related — micro-batch was already 1. ~64 GB of fp32
optimizer state plus ~57 GB of logits/activations (151k vocab x 8192 positions). Shrinking
the global batch does not help; only sharding (ZeRO/FSDP) or bf16 master weights does.
Also set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which recovered ~6.7 GB of
reserved-but-unallocated fragmentation.

## Layout on the cluster

```
/scratch/$USER/mistill/
  envs/mistill/      uv venv (Python 3.11) — shared by login + compute
  models/            HF weights, downloaded on the LOGIN node
  data/              staged datasets
  artifacts/<RUN_ID>/   run outputs (configs, metrics, traces)
  artifacts/slurm/   slurm stdout/stderr
```

## Staging (login node only — it has internet)

```bash
export PATH="$HOME/.local/bin:$PATH"
source /scratch/$USER/mistill/envs/mistill/bin/activate
uv pip install <pkg>                       # env changes happen here
hf download <repo> --local-dir /scratch/$USER/mistill/models/<name>
```

## Submitting

```bash
export MISTILL_DURABLE=/projects/<group>/mistill
sbatch --export=ALL,RUN_ID=TR-005,MISTILL_DURABLE=$MISTILL_DURABLE,MISTILL_COMMIT=$(git rev-parse HEAD) \
       slurm/template.sbatch
sbatch --array=0-7%4 --export=ALL,RUN_ID=TR-005,MISTILL_DURABLE=$MISTILL_DURABLE,MISTILL_COMMIT=$(git rev-parse HEAD) \
       slurm/template.sbatch
```

Always pass `MISTILL_COMMIT` — the run record needs the code SHA, and the cluster
copy of the repo may not be a git checkout.
