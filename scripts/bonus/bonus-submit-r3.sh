#!/bin/bash
# Bonus jobs on PARAM Rudra, in two stages.
#   bonus-submit-r3.sh smoke        CPU smoke test of the round-3 path on the real round-2 files (no GPU).
#   bonus-submit-r3.sh gpu JOBID    only if smoke job JOBID completed and passed: the round-2 prepass under dpo-r2
#                                   (pi_old = dpo-r2, base reference with the adapter disabled), then dpo-r3 from dpo-r2
#                                   with the round-2 DPO settings (rl/train.py defaults, base reference from the prepass).
# One GPU and at most 40 minutes per job (rl/job.sh); dpo-r3 starts only if the prepass succeeded.
set -euo pipefail
G=/scratch/ldls-iiitd/ldls2026/group_5
cd $G/pk-repo
test "$(git rev-parse HEAD)" = 34eb280461bf47dde8d7cc9aed46579848c23a00
git diff --quiet HEAD -- rl tools
sha256sum -c $G/pk-smoke/bonus-inputs.sha256
test ! -e adapters/dpo-r3
test ! -e data/r2/prepass-dpo-r2.jsonl
case "${1:-}" in
smoke)
    S=$(sbatch --parsable $G/pk-smoke/bonus-smoke-r3.sh)
    echo "$(date -Is) bonus smoke $S" | tee -a $G/pk-smoke/jobs.txt
    squeue -j "$S" -o "%.10i %.12j %.8T %.10M %R"
    ;;
gpu)
    S=$2
    test "$(sacct -j "$S" -X -n -o State | tr -d ' ')" = COMPLETED
    grep -q "^bonus smoke passed at " $G/pk-smoke/smoke3_$S.out
    A=$(sbatch --parsable rl/job.sh rl/prepass.py --policy dpo-r2 --adapter adapters/dpo-r2 \
        --rollouts data/r2/rollouts.jsonl)
    B=$(sbatch --parsable --dependency=afterok:$A rl/job.sh rl/train.py --loss dpo --round 3 \
        --init-adapter adapters/dpo-r2 --out adapters/dpo-r3 --rollouts data/r2/rollouts.jsonl \
        --prepass data/r2/prepass-dpo-r2.jsonl --pairs data/r2/pairs.jsonl)
    echo "$(date -Is) bonus after smoke $S: prepass $A dpo-r3 $B" | tee -a $G/pk-smoke/jobs.txt
    squeue -j "$A,$B" -o "%.10i %.12j %.8T %.10M %R"
    ;;
*)
    echo "usage: bonus-submit-r3.sh smoke | gpu SMOKE_JOBID" >&2
    exit 64
    ;;
esac
