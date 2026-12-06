# Progress: Pinaksh Kumar (inference lead and integrator)

Update this at the end of every work session. The others read it with `git show origin/pinaksh:team/progress/pinaksh.md`.

## Status

- Working on: round-0 shard 1/3 (tonight, performance mode, no swap).
- Next: Mon 7: the A2 proposal (open item 7), the `dpo-r1` pilot (`--shard 1/7`), the timing rows (naive and A1), C5 and C1 with an adapter once `dpo-r1`, `b2-r1` and `naive-r1` exist, then M2 at 18:00.
- Waiting for (from whom): round-0 shards 2/3 (Reehan) and 3/3 (Ishan), tonight. Each of you: please confirm that the sampler builds and runs on your laptop (the fixture task in my brief is done only then), and that your Hugging Face access is approved (open item 2). Mine is still pending.
- Questions for the team: the A2 option (open item 7, decide at M2).

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-06 12:28 | `fixtures/rollouts_small.jsonl` (repository) | 869cea053e68 | 3 | Reehan, Ishan |
| 2026-12-06 12:28 | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (drive `LDLS-Final-Data/models/`; hash in `models/models.lock`) | 59a46f096af5 | – | All |

## Log (newest first)

### 2026-12-06 (M1)
- M1 merged on `main` (8db2608) at 14:16, before the 16:00 deadline: Reehan's `rl/` (PR #3, reviewed at 2eb11e6) and my part (PR #4, reviewed at 5ca8e9a). `pinaksh` and `reehan` fast-forwarded to `main`.
- Fix before merging PR #4 (5ca8e9a): the scripts are executable in git, `tools/chain_check.sh` also runs under `sh`, and SLURM logs (`rl_*.out`) are ignored.
- On the merged `main`: the build from `sampler/README.md` works from a clean copy; all test suites pass (sampler, scripts, checks, tools, rl, exp; `exp/tests/test_plots.py` needs matplotlib in my environment); `sh tools/chain_check.sh` passes (1 pair; dpo, b2 and naive_b2 take 2 steps each).
- Review of PR #3: the losses match the spec, and `rl/` log-probs agree with the sampler's µ on the fixture (mean |log π_old/µ| 0.13, mean w 0.99). Follow-ups sent to Reehan: tests for the KL term, the one-token shift and the Σ|y_i| normaliser; `dpo_reference` must name the base model (before round 2); `nvidia-smi || true` in `rl/job.sh`.

### 2026-12-06
- Revised the schedule after the missed M1 of Fri 4 (`PLAN.md` section 5, `team/MERGE.md`, `team/WORKFLOW.md`, `team/README.md`): M1 Sun 6 16:00, M2 Mon 7 18:00, M3 Tue 8 20:00, M4 unchanged. Closed open item 6 (code style).
- `scripts/build_llamacpp.sh`: llama.cpp `b12286` (commit `77e2db8c`), CPU only; builds `sampler`, `llama-quantize` and `llama-tokenize`.
- `models/`: Llama-3.2-1B-Instruct at revision `9213176` (the revision used on PARAM Rudra), f16 GGUF, then Q4_K_M; `models/models.lock` and `models/README.md`. `scripts/make_model.sh` repeats every step.
- I1 (`checks/i1_template/`): the GGUF tokenizer gives the Hugging Face token IDs for all 252 prompts (`result.json`).
- `sampler/`: A1 mode, naive mode, and `--rescore` for C1; format I2 v1.2; `--resume` after a stop. `sampler/README.md` covers Linux and WSL.
- C1 (`results/c1/fixture.*`): 24 completions, 1608 tokens, largest difference 0 in the sampling layout. Rescoring each completion alone in one batch gives different logprobs (mean difference 0.025 nats), so C1 must use the sampling layout. C1 also holds in naive mode (one task, 8 completions).
- `fixtures/rollouts_small.jsonl`: shard 1/71 (k = 1). Scored and mined, it gives one DPO pair.
- `tools/chain_check.sh` passes on this branch with `exp/` from `main` and `rl/` from `origin/reehan`.
- `scripts/convert_adapter.sh`: both routes tested on a random adapter made on CPU. The LoRA GGUF loads with `--lora`, and C1 holds with it loaded (24 completions, 9216 tokens, difference 0). The merge route gives a Q4_K_M GGUF with the same tensors and tokenizer as the base, and both routes add the same weight change (checked on nine weight matrices). The merge route peaks at about 7.1 GiB of memory, so only I run it (16 GB laptop), and only if the LoRA route fails.
- `scripts/timing.sh`: writes I7 rows to `results/timing.csv`; the timing runs wait for performance mode with no swap.
- Checked from a clean folder (only the files of this commit, llama.cpp cloned fresh): the build works, the sampler repeats `fixtures/rollouts_small.jsonl` exactly, and all smoke tests pass (the chain check waits for `rl/` on `main`). C1 does not depend on the number of threads (2, 4 and 8 give the same logprobs).
- Smoke tests for every script of my part (`sampler/tests`, `checks/tests`, `scripts/tests`, `tools/tests`, run with pytest). The run commands in `sampler/README.md` now create their output folders first (`data/**/parts/` is not in git).

### 2026-12-03
- Brief received.
