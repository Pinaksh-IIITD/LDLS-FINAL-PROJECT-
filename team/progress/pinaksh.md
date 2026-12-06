# Progress: Pinaksh Kumar (inference lead and integrator)

Update this at the end of every work session. The others read it with `git show origin/pinaksh:team/progress/pinaksh.md`.

## Status

- Working on: M1. The sampler, the model files, checks I1 and C1, the fixture and `tools/chain_check.sh` are ready on `pinaksh`; the pull request "M1: pinaksh" is next.
- Next: review and merge Reehan's pull request #3 and mine (M1, Sun 6 16:00), run `tools/chain_check.sh` on `main`, then round-0 shard 1/3. After that: timing rows (naive and A1) in performance mode with no swap, and C5 when the first adapters exist.
- Waiting for (from whom): nothing that blocks M1. My Hugging Face access request is still pending; the checkpoint was copied from the team cache on PARAM Rudra at the pinned revision, and its SHA-256 is in `models/README.md`.
- Questions for the team: the A2 option (open item 7 in `PLAN.md` section 7).

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-06 12:28 | `fixtures/rollouts_small.jsonl` (repository) | 869cea053e68 | 3 | Reehan, Ishan |
| 2026-12-06 12:28 | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (drive `LDLS-Final-Data/models/`; hash in `models/models.lock`) | 59a46f096af5 | – | All |

## Log (newest first)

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
