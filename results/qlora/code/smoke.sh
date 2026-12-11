#!/bin/bash
# CPU smoke of the exact production job script and arguments, with --dry-run (tiny random Llama, 2 steps) and --qlora.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
repo="$here/../../The Final Project"
export PATH="$repo/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export GROUP_DIR=${TMPDIR:-/tmp}/qsmoke-g MASTER_DIR=/nonexistent RUN_DIR=${TMPDIR:-/tmp}/qsmoke-r SITE="$here/site-laptop" BASE=unused
D=../data/r0sub
rm -rf smoke/b2 smoke/dpo smoke/naive_b2 smoke/prepass-nf4-dry.jsonl
bash qjob.sh rl/prepass.py --qlora --rollouts $D/rollouts.jsonl --out smoke/prepass-nf4-dry.jsonl --dry-run
echo "EXIT prepass 0"
bash qjob.sh rl/train.py --qlora --loss b2 --round 1 --out smoke/b2 --rollouts $D/rollouts.jsonl --prepass smoke/prepass-nf4-dry.jsonl --dry-run
echo "EXIT b2 0"
bash qjob.sh rl/train.py --qlora --loss dpo --round 1 --out smoke/dpo --rollouts $D/rollouts.jsonl --prepass smoke/prepass-nf4-dry.jsonl --pairs $D/pairs.jsonl --dry-run
echo "EXIT dpo 0"
bash qjob.sh rl/train.py --qlora --loss naive_b2 --round 1 --out smoke/naive_b2 --rollouts $D/rollouts.jsonl --prepass smoke/prepass-nf4-dry.jsonl --dry-run
echo "EXIT naive_b2 0"
echo "SMOKE PASSED $(date -Is)"
