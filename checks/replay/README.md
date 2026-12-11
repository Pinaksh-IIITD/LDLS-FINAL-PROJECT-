# Scoring replay

These checks score every stored completion again with the lab verifier and compare the result with the stored reward. They also check the task split, the sampler settings, the token lists and the stop reasons, and that each completion's text equals its decoded `token_ids`. They need the repository's `.venv` (the decode check uses the tokenizer in `models/hf/`).

```bash
python scripts/bonus/bonus_audit.py --root . --round 0 --policy base --rollouts data/r0/rollouts.jsonl \
    --pairs data/r0/pairs.jsonl --out checks/replay/audit-r0.json      # round 0, and the pairs mined again
python checks/replay/replay_eval.py --out checks/replay/eval.json     # every held-out file under data/eval/
```

`audit-r0.json` covers the 212 train tasks of round 0 and mines the pairs again with the lab settings; the rounds sampled later have the same audit in `results/bonus/gate/audit-r1.json` and `audit-r2.json`. `eval.json` covers every policy under `data/eval/` (40 held-out tasks, 16 completions each), and a full run fails if a policy of `models/models.lock` has no evaluation there. It also checks that every policy saw the same `prompt_ids` and names the locked GGUF hashes, that no completion is longer than 384 tokens, and that every verifier call returned normally (a timeout or crash also gives 0, so it cannot confirm a stored 0). It recomputes pass@1 and pass@8 from the completions. For the eight policies with per-task counts in `results/eval/<policy>.jsonl` (all but `b2-r2-c5`, the Q5 ablation, which is scored from its rollouts only), it checks those counts, with no repeated task, and the rounded values in `results/eval/summary.csv` or `bonus.csv`. Both scripts exit with 1 if any check fails; `checks/tests/test_replay.py` shows that a changed reward, a completion over the cap and a missing policy fail.
