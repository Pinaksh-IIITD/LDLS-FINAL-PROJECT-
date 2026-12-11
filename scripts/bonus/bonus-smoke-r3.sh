#!/bin/bash
#SBATCH --job-name=pk-smoke3
#SBATCH --partition=gpu
#SBATCH --reservation=bhaskera
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/ldls-iiitd/ldls2026/group_5/pk-smoke/smoke3_%j.out
# CPU smoke test of the round-3 DPO path before any bonus GPU job: the same scripts on the real round-2 files with the
# tiny random model (--dry-run, 2 steps), no GPU. Any failure fails the job, so the GPU jobs that depend on it never start.
set -euo pipefail
G=/scratch/ldls-iiitd/ldls2026/group_5
export TRITON_CACHE_DIR=$G/cache/triton
source /scratch/ldls-iiitd/ldls2026/master/env.sh
export HF_HOME=$G/cache/hf HF_HUB_CACHE=$G/cache/hf/hub HF_DATASETS_CACHE=$G/cache/hf/datasets
export TORCH_HOME=$G/cache/torch UV_CACHE_DIR=$G/cache/uv TORCHINDUCTOR_CACHE_DIR=$G/cache/inductor
export TMPDIR=$G/tmp HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
cd $G/pk-repo
T=$G/pk-smoke/out3
rm -rf $T
mkdir -p $T/data/r2 $T/adapters
echo "bonus smoke on $(hostname) at $(date -Is), commit $(git rev-parse HEAD), gpus: none"
git diff --quiet HEAD -- rl tools
sha256sum -c $G/pk-smoke/bonus-inputs.sha256
python rl/prepass.py --rollouts data/r2/rollouts.jsonl --dry-run --out $T/data/r2/prepass-base.jsonl
python tools/validate.py $T/data/r2/prepass-base.jsonl --rollouts data/r2/rollouts.jsonl
python tools/validate.py data/r2/pairs.jsonl --rollouts data/r2/rollouts.jsonl
python rl/train.py --loss dpo --round 3 --dry-run --out $T/adapters/dpo-r3 --rollouts data/r2/rollouts.jsonl \
    --prepass $T/data/r2/prepass-base.jsonl --pairs data/r2/pairs.jsonl
python tools/validate.py $T/adapters/dpo-r3
test "$(wc -l < $T/adapters/dpo-r3/train_log.csv)" -eq 3
echo "bonus smoke passed at $(date -Is)"
