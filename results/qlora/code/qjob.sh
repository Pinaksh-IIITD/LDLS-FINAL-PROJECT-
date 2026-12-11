#!/bin/bash
#SBATCH --job-name=pk-qlora-r1
#SBATCH --partition=gpu
#SBATCH --reservation=bhaskera
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
# QLoRA round-1 comparison, not part of the main lineage: rl/job.sh of the project with the NF4 switch.
# Runs one script of the isolated rl/ copy on one GPU; bitsandbytes 0.50.2 comes from the isolated folder SITE.
set -euo pipefail
G=${GROUP_DIR:-/scratch/ldls-iiitd/ldls2026/group_5}
MASTER=${MASTER_DIR:-/scratch/ldls-iiitd/ldls2026/master}
R=${RUN_DIR:-$G/pk-qlora-feas/r1}
SITE=${SITE:-$G/pk-qlora-feas/site}
export TRITON_CACHE_DIR=$G/cache/triton
if [ -f "$MASTER/env.sh" ]; then
    source "$MASTER/env.sh"
fi
export HF_HOME=$G/cache/hf HF_HUB_CACHE=$G/cache/hf/hub HF_DATASETS_CACHE=$G/cache/hf/datasets
export TORCH_HOME=$G/cache/torch UV_CACHE_DIR=$G/cache/uv TORCHINDUCTOR_CACHE_DIR=$G/cache/inductor
export TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$SITE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$TRITON_CACHE_DIR" "$HF_HUB_CACHE" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"
BASE=${BASE:-$G/cache/hf/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi
sha256sum qjob.sh rl/common.py rl/losses.py rl/prepass.py rl/train.py
python -c "import torch, bitsandbytes; print('torch', torch.__version__, 'bitsandbytes', bitsandbytes.__version__)"
python "$1" --base "$BASE" "${@:2}"
echo "done at $(date -Is)"
