#!/bin/bash
#SBATCH --job-name=pk-init3
#SBATCH --partition=gpu
#SBATCH --reservation=bhaskera
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ldls-iiitd/ldls2026/group_5/pk-smoke/init3_%j.out
# Gate D on the cluster, CPU only, no GPU: the real base model with the dpo-r2 adapter loaded the way the round-3 job
# loads it, then one rl/train.py step from --init-adapter dpo-r2 on the round-1 pairs and their prepass (base reference).
set -euo pipefail
G=/scratch/ldls-iiitd/ldls2026/group_5
export TRITON_CACHE_DIR=$G/cache/triton
source /scratch/ldls-iiitd/ldls2026/master/env.sh
export HF_HOME=$G/cache/hf HF_HUB_CACHE=$G/cache/hf/hub HF_DATASETS_CACHE=$G/cache/hf/datasets
export TORCH_HOME=$G/cache/torch UV_CACHE_DIR=$G/cache/uv TORCHINDUCTOR_CACHE_DIR=$G/cache/inductor
export TMPDIR=$G/tmp HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
BASE=$G/cache/hf/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6
cd $G/pk-repo
T=$G/pk-smoke/init3
rm -rf $T
echo "init smoke on $(hostname) at $(date -Is), commit $(git rev-parse HEAD), gpus: none"
git diff --quiet HEAD -- rl
sha256sum adapters/dpo-r2/adapter_model.safetensors data/r1/rollouts.jsonl data/r1/prepass-b2-r1.jsonl data/r1/pairs.jsonl
python $G/pk-smoke/bonus_init_smoke.py . $T data/r1/rollouts.jsonl data/r1/prepass-b2-r1.jsonl data/r1/pairs.jsonl $BASE
echo "init smoke passed at $(date -Is)"
