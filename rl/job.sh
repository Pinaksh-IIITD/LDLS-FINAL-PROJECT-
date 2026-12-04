#!/bin/bash
# SLURM job for rl/prepass.py or rl/train.py on PARAM Rudra: one GPU, at most 40 minutes, every cache inside group_5.
#SBATCH --job-name=rl
#SBATCH --partition=gpu
#SBATCH --reservation=bhaskera
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=rl_%j.out
set -euo pipefail

G=${GROUP_DIR:-/scratch/ldls-iiitd/ldls2026/group_5}
MASTER=${MASTER_DIR:-/scratch/ldls-iiitd/ldls2026/master}
export TRITON_CACHE_DIR=$G/cache/triton
if [ -f "$MASTER/env.sh" ]; then
    source "$MASTER/env.sh"
fi
export HF_HOME=$G/cache/hf HF_HUB_CACHE=$G/cache/hf/hub HF_DATASETS_CACHE=$G/cache/hf/datasets
export TORCH_HOME=$G/cache/torch UV_CACHE_DIR=$G/cache/uv TORCHINDUCTOR_CACHE_DIR=$G/cache/inductor
export TMPDIR=$G/tmp HF_HUB_OFFLINE=1
mkdir -p "$TRITON_CACHE_DIR" "$HF_HUB_CACHE" "$TORCH_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"
BASE=${BASE:-$G/cache/hf/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
python "$1" --base "$BASE" "${@:2}"
echo "done at $(date -Is)"
