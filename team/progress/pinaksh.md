# Progress: Pinaksh Kumar (inference lead and integrator)

Update this at the end of every work session. The others read it with `git show origin/pinaksh:team/progress/pinaksh.md`.

## Status

- Working on: Ishan's work too, while he is unavailable (from 6 Dec night; `PLAN.md` section 2). Round 0 after the retune is done: scored rollouts and pairs are on the drive for Reehan (7 Dec 00:45).
- Next: C5/C1 on the first adapter, the pilots `dpo-r1` and `b2-r1`, A2 proposal, timing rows, Q1 and the round-0 plots; M2 at 18:00 (`final-project-checklist.md` section 1).
- Waiting for (from whom): Reehan: prepass 1 and the round-1 adapters; the review fixes listed in the handoff. Ishan and Reehan: agreement to the take-over.
- Questions for the team: the A2 option (open item 7, decide at M2).

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-07 00:45 | `data/r0/rollouts.jsonl` (drive `LDLS-Final-Data/data/r0/`; scored, 212 tasks) | a5046c4817b8 | 212 | Reehan |
| 2026-12-07 00:45 | `data/r0/pairs.jsonl` (drive `LDLS-Final-Data/data/r0/`) | 849a0f41ca52 | 99 | Reehan |
| 2026-12-07 00:45 | `data/r0/parts/retune-new.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`; the 16 new tasks, raw) | 5e62b8562624 | 16 | Reehan |
| 2026-12-06 12:28 | `fixtures/rollouts_small.jsonl` (repository) | 869cea053e68 | 3 | Reehan, Ishan |
| 2026-12-06 15:45 | `data/r0/parts/shard-1.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`) | 3347bf09486e | 71 | Ishan |
| 2026-12-06 12:28 | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (drive `LDLS-Final-Data/models/`; hash in `models/models.lock`) | 59a46f096af5 | – | All |

## Log (newest first)

### 2026-12-07 (early: round 0 after the retune)
- Sampled the 16 new tasks at `42d40aa` (6 min, 1.5 GB RSS); joined with the 196 kept rows; validated with `--split train`; the kept rows score exactly as before.
- Result: 117/212 all wrong (55%), 95 mixed, 99 pairs from 73 tasks, mean reward 0.136; 13 of the 16 new tasks are mixed. Shared prefix 570.
- `exp/calibrate.sh` passes the task list (Ishan's open fix); exp tests pass. Files on the drive; hashes in the table above.

### 2026-12-06 (night: take-over and retune)
- Ishan is unavailable for now; I take over his paths until he returns (`PLAN.md` section 2, `team/owners.txt`, `team/README.md` section 2).
- Retune applied with `exp/retune_tasks.py` (README in `exp/`): 16 all-wrong tasks dropped from T18, T21, T22, T24, T26, T27 (all after train position 142, so the fixture stays `--shard 1/71`); 16 new tasks from T04, T11 (single-table) and T12, T13 (one join) with the lab's templates and filters (seed 20261206), appended to the train order. Held-out rows byte-identical; I1 passes on all 252 prompts; `sampler/keep_rows.py` keeps 196 rows, every prompt ID checked. `tasks.jsonl` SHA-256 `2962a50610bb`.

### 2026-12-06 (late night: retune batch and C5)
- Agreed plan: one retune batch only. The base prompt and the original round-0 baseline (130/212 tasks with k = 0, 82 mixed tasks, 84 pairs) are kept. No second retune.
- Rebuilt llama.cpp and the sampler from `main` (926e901; llama.cpp b12286, 77e2db8c). The new build repeats round 0 exactly: train task T01-01 sampled again gives the same token IDs, logprobs and text as shard 1; only `git_commit` differs.
- `sampler/keep_rows.py`: after the retune it copies the old rows of the 196 tasks that stay (each row's `prompt_ids` must equal the new prompts) so that `sampler --resume` samples only the 16 new tasks, then copies the 16 new rows to their own file. Steps in `sampler/README.md` section 7; tests in `sampler/tests/test_keep_rows.py`.
- C5 ready: `checks/c5_roundtrip/c5.py` with `build/bin/c5_greedy` (`sampler/README.md` section 5). It compares greedy token IDs on 20 prompts, top-1 agreement under teacher forcing, and the perplexity of both models on a fixed sample, with an optional base reference. The Hugging Face side runs in bfloat16 with float32 logits: float32 needs about 7.8 GB of memory. Tested on a random adapter; the C5 run is added to the adapter test in `scripts/tests/test_scripts.py`.

### 2026-12-06 (night: round 0 complete, calibration check)
- Shards 2/3 (Reehan, `fcc17dc454c4`, 71 rows) and 3/3 (Ishan, `e7ab47aeca77`, 70 rows) downloaded from the drive. Both hashes match the hand-offs, and each shard passes `tools/validate.py --split train --shard k/3`.
- Check scoring with `exp/score.py` (unchanged) on all three shards: 212 tasks, 1,696 completions, mean reward 0.119, 130 tasks with k = 0 (61.3%) and none with k = 8. The 60% rule allows at most 127, so it calls for a retune. Tasks with k = 0 by shard: 44, 41, 45; by tier: 10/40, 18/50, 45/60, 57/62. Eight train templates (T16, T18, T21, T22, T24, T25, T26, T27; 71 tasks) have no correct answer at all. The scorer writes the same bytes on every run (SHA-256 `61c2cdfe4720`), so Ishan's official `data/r0/rollouts.jsonl` should match my copy, `data/r0/pilot/base-r0.scored.jsonl`.
- Few-shot summary redone on all 31 pilot tasks (`sampler/fewshot-pilot.json`, `PLAN.md` section 8): 29 tasks with k = 0 against 17 for base, and 3/248 correct answers against 28/248. Few-shot stays out, so the fix is the tier retune.
- For the retune: `env/lab/data/make_tasks.py` draws every template from one random stream (seed 2026), so generating the tasks again with other counts would also change the 40 held-out tasks. The retune must leave the held-out rows byte-identical.
- Second review: the sampler checks the prompts against the task list (`--tasks`); `tools/validate.py` requires one `mode` across the files of one call and takes `--policy`; both round-1 pilots run on my laptop (`PLAN.md` section 5). Tools and sampler tests: 25 passed. Dropping the eight all-wrong templates is withdrawn: it keeps the same 82 mixed tasks and 84 pairs and only changes the percentages. The retune I support replaces about 16 all-wrong questions with easier ones chosen before sampling, with new task IDs, keeping every template family (Ishan decides).

### 2026-12-06 (evening: few-shot pilot and review fixes)
- Few-shot prompt variant tried on train shard 1/7 and not adopted (`PLAN.md` section 8): it lowered the reward and gave far fewer usable tasks. The 1B model copies the pattern of the examples and writes several SQL statements in one answer. Pilot files saved in `data/r0/pilot/` (to upload); summary in `sampler/fewshot-pilot.json`, made by `sampler/compare_prompts.py`. Redo the summary on the joined round-0 file, where all 31 pilot tasks have base rollouts with the same seeds.
- Correction: the held-out questions use years from 2010 to 2025, not only 2023 to 2025 as I first said. I read them while writing the examples; this is disclosed in `PLAN.md` section 8.
- Fixes after a review: the sampler stops when `--adapter` does not match the weights it loads; `tools/validate.py` checks the adapter against `model_file`, the `a2` setting, and one `prompt_variant` across training and evaluation files. New tests for each fail on the broken case. Sampler, tools and the random-adapter round trip pass.
- For the report (`report/sections/sampler.tex`): C1 holds exactly only in the sampling layout; rescoring each completion alone moves some logprobs by up to 0.585 nats (`results/c1/fixture-full-layout.json`). So the CPU–GPU gap in Q1 includes numerical layout effects as well as the Q4_K_M quantization. Also state that the GPU jobs of 4–5 Dec were set-up and smoke tests on synthetic data, and that C1–C4 passed on CPU before the first training job.

### 2026-12-06 (M1)
- Open item 2 closed: all three of us have Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct`.
- Round-0 shard 1/3 started on my laptop (performance mode, swap off, GGUF hash checked).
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
