# Fixtures

| File | What it is | Made by |
|---|---|---|
| `synthetic_rollouts.jsonl` | Hand-made rows in format I2 (`sampler.mode` = `synthetic`), for testing scripts before real data existed | `fixtures/make_synthetic.py` |
| `rollouts_small.jsonl` | Real sampler output for 3 train tasks, G = 8, round 0 (the M1 chain-check input, `PLAN.md` I2) | `build/bin/sampler`, command below |

## `rollouts_small.jsonl`

Shard used: `--shard 1/71` (tasks T01-01, T09-02, T18-03).

PLAN.md I2 starts at k = 1 and moves to the next k only if the three tasks, once scored and mined, give no DPO pair. For k = 1 the scored file gives at least one DPO pair and one task with mixed rewards (`tools/chain_check.sh` prints the counts), so k = 1 is used.

```bash
build/bin/sampler --split train --shard 1/71 --n 8 --round 0 --out fixtures/rollouts_small.jsonl
python tools/validate.py fixtures/rollouts_small.jsonl --lock models/models.lock --split train --shard 1/71
```

| | |
|---|---|
| SHA-256 | `869cea053e68c79e722896f0b8423eabeeab3876402394b137424eaeba659444` |
| Model | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (hash in `models/models.lock`) |
| Host, threads | `ASUS-ROG-GL553VE`, 4 threads |

The file is raw sampler output (no `rewards`). `tools/chain_check.sh` scores it with `exp/score.py`, mines pairs with `exp/mine_pairs.py`, and runs the RL dry runs on the result.
