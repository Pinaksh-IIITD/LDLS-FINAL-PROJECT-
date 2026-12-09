# Progress: Pinaksh Kumar (inference lead and integrator)

Update this at the end of every work session. The others read it with `git show origin/pinaksh:team/progress/pinaksh.md`.

## Status

- Working on: the A2 option (a), a grammar for the SQL answer block inside the sampler, with its timing rows. On 9 Dec the team split changed: I now also write the report, the results and the plots (with the Q2 and Q3 answers), and Ishan does the sampling and evaluation runs.
- Next: A2 measurements and the answer the specification asks for; Q4; `report/sections/sampler.tex`; the report, the plots and the README; merging all three branches into `main`; M4 (Thu 10 Dec, 14:00) and the full review.
- Waiting for (from whom): the pushes of the hand-overs I prepared for Reehan (one commit) and Ishan (two commits).
- Questions for the team: none.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-09 12:27 | Held-out shard 1/3, my share, of the seven models and `b2-r2-c5`: `data/eval/<model>/parts/shard-1.jsonl` (drive `LDLS-Final-Data/data/eval/<model>/parts/`) | 8d0952ba0573, c1439debe91d, 1d78756b7055, f1a4b3f62743, 3bcdb6e95c68, 927240b4b08b, 7de144ec992b, ca3c92507594 (`base`, `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2`, `b2-r2-fresh`, `b2-r2-c5`) | 14 each | all |
| 2026-12-09 12:03 | `adapters/{dpo-r2,b2-r2,b2-r2-fresh,b2-r2-c5}.gguf` (hashes in `models/models.lock`; drive `LDLS-Final-Data/adapters/`, 45,104,192 bytes each) | 8d35ce494dff, 9286d5fe1146, fb9aed80290c, 87065c21f870 | – | all |
| 2026-12-09 03:01 | `data/r1/parts/shard-1.jsonl`, my shard of round 1 (drive `LDLS-Final-Data/data/r1/parts/`) | 3d8c4663848e | 71 | Ishan (scoring) |
| 2026-12-09 01:17 | `data/r1/pilot/dpo-r1.jsonl` (drive `LDLS-Final-Data/data/r1/pilot/`; raw, 248 completions) | 9183ab098b9e | 31 | Ishan |
| 2026-12-09 01:17 | `data/r1/pilot/b2-r1.jsonl` (drive `LDLS-Final-Data/data/r1/pilot/`; raw, 248 completions) | 3948b76f6e66 | 31 | Ishan |
| 2026-12-08 19:07 | `adapters/{dpo-r1,b2-r1,naive-r1}.gguf` (hashes in `models/models.lock`, pushed 9 Dec; drive `LDLS-Final-Data/adapters/`, uploaded 9 Dec 01:42, 45,104,192 bytes each) | 9f05b0b670e8, 34d313639153, 8086fe533700 | – | All |
| 2026-12-07 00:45 | `data/r0/rollouts.jsonl` (drive `LDLS-Final-Data/data/r0/`; scored, 212 tasks) | a5046c4817b8 | 212 | Reehan |
| 2026-12-07 00:45 | `data/r0/pairs.jsonl` (drive `LDLS-Final-Data/data/r0/`) | 849a0f41ca52 | 99 | Reehan |
| 2026-12-07 00:45 | `data/r0/parts/retune-new.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`; the 16 new tasks, raw) | 5e62b8562624 | 16 | Reehan |
| 2026-12-06 12:28 | `fixtures/rollouts_small.jsonl` (repository) | 869cea053e68 | 3 | Reehan, Ishan |
| 2026-12-06 15:45 | `data/r0/parts/shard-1.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`) | 3347bf09486e | 71 | Ishan |
| 2026-12-06 12:28 | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (drive `LDLS-Final-Data/models/`; hash in `models/models.lock`) | 59a46f096af5 | – | All |

## Log (newest first)

### 2026-12-09 (day: round 1, held-out evaluation, round-2 conversions, hand-overs)
- **Round 1 sampled from the pilot winner `b2-r1`** (67 of 248 pilot completions correct against 54 for `dpo-r1`): all three shards on my laptop so that nobody waited, at `52ab5b2`. My shard 1/3: 71 tasks, 568 completions, 28 min 37 s, 1,191 rollouts per hour, 35.1 decode tokens/s, peak RSS 1.47 GiB; every part passes `tools/validate.py --policy b2-r1 --lock models/models.lock --split train --shard k/3`. Details of the other two shards are in Reehan's and Ishan's logs.
- **Round-2 adapters converted** (`dpo-r2`, `b2-r2`, `b2-r2-fresh`, `b2-r2-c5`) with `convert_lora_to_gguf.py`, the same route as round 1: hashes in `models/models.lock`, rows in `models/conversions.csv`, 45,104,192 bytes each, on the drive. Before the evaluation, `sha256sum -c --ignore-missing models/models.lock` passed and one task per adapter passed `tools/validate.py`.
- **Held-out evaluation, my share (shard 1/3, 14 tasks x 16 completions)** with `build/bin/sampler --split heldout --shard 1/3 --n 16 --threads 4` (plus `--lora adapters/<model>.gguf --adapter <model>`). Wall time with model load and decode speed: `base` 11:20, 43.8 tokens/s; `b2-r1` 10:06, 42.5; `dpo-r1` 13:27, 42.9; `naive-r1` 13:18, 43.4; `dpo-r2` 16:50, 33.2 and `b2-r2` 12:56, 31.2 (other jobs shared the CPU then, among them the scoring of the first four models); `b2-r2-fresh` 10:30, 41.5; `b2-r2-c5` 10:42, 38.1. Peak RSS 1.53 to 1.57 GiB. Each part passes `tools/validate.py --policy <model> --lock models/models.lock --split heldout --shard 1/3` and is on the drive. I also sampled Reehan's and Ishan's shares and scored all eight models for Ishan (`results/eval/summary.csv` in his hand-over).
- **C5 as the specification states it** (`--reference merged_bf16`) for `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2` and `b2-r2`: greedy outputs identical over the whole length on 0 or 1 of the 20 prompts, top-1 token agreement 0.910 to 0.921, perplexity of the sampled completions 3.64 to 3.72 with the GGUF against 3.75 to 3.82 with the merged HF model (`results/c5/<name>.merged-bf16.json`). `b2-r2-fresh` and `b2-r2-c5` follow in the same queue.
- **Cluster access.** From about 05:35 the IUAC firewall dropped connections from the campus network, while the login node stayed up (8 of 8 outside probes reached it). The round-2 outputs came over a phone hotspot at 11:42. From now on the cluster is reached only through a rate-limited ssh wrapper (one shared connection, new connections spaced out), so the network is not blocked again.
- **Hand-overs.** Reehan's round 2 (prepass 2, four runs, Q5, `rl/report_numbers.py` with paired held-out differences, `report/sections/rl.tex`, slides) and Ishan's data and evaluation files, each to be committed on their own branch, with every step I did marked as mine in their logs.

### 2026-12-09 (night: review of the round-1 hand-off)
- Independent read-only review of the round-1 hand-off: hand off with fixes, no blocker. It confirmed the hash chain, the 224 equal tensors per adapter, the pilots' coverage and C1 on its own.
- C5 follows the specification again by default: `--reference merged_bf16` merges the adapter into the bfloat16 model, as at 6780622; `--reference float32` is the diagnostic. Results are named `results/c5/NAME.merged-bf16.json` and `NAME.float32.json`; the first `dpo-r1` run is kept as `dpo-r1.merged-bf16.6780622.json`.
- The specification defines π_θ and π_old as the bfloat16 model (`kb/final-project.md` lines 52 and 149), so the trainer stays as it is. The note to Reehan is now for the report only (Q1, Q2).
- Ishan's message: score into separate copies (`NAME.scored.jsonl`) and send the printed lines; rewards are 0 or 1, so the four-decimal mean gives the number of successes. Pilot rule (`PLAN.md`): a difference below 0.02, that is fewer than 5 of 248 successes, is a tie and goes to `b2-r1`.
- Tests: `checks/tests/test_hf_ref.py` checks the float32 reference against a float32 merge on a tiny random Llama: maximum logit error 2.4e-7 against an adapter effect of 2.75e-3, every module output float32. Plain bfloat16 (error 3.5e-3) and two broken patches fail it. The smoke test runs C5 with both references and no longer assumes `kept_share` ≤ 1, since rounding can overshoot; `shift.py` also records the absolute logprob differences.
- Overnight queue (charger in, governor powersave; other apps already had 3.9 GB in swap before it started; C5 is not timing evidence): C5 on `b2-r1` and `naive-r1`, `shift.py` on 20 rows with all three adapters and both bases, then `dpo-r1` with base to repeat the 6780622 run.

### 2026-12-08 (evening and night: round-1 adapters, C5, pilots, C1)
- Received `dpo-r1`, `b2-r1`, `naive-r1` from the drive. The weights match `meta.json` and Reehan's hashes (cec85e57b7db, 4bf8c6681c89, a783429add18) and the base revision is 9213176. `tools/validate.py` passes on all three after fetching `data/r0/prepass-base.jsonl` (4e17ea76f322, 212 rows).
- Converted with `scripts/convert_adapter.sh` (LoRA route, f32): GGUF hashes 9f05b0b670e8, 34d313639153, 8086fe533700, in `models/models.lock` and `models/conversions.csv`.
- C5 on `dpo-r1` with base, against a bfloat16 merge (`results/c5/dpo-r1.merged-bf16.json`): 0/20 identical (base 1/20), top-1 agreement 0.910 (base 0.913), perplexity 3.642 GGUF and 3.778 HF (base 3.618 and 3.782). The adapter run looked just like the base run, so I checked the reference.
- `checks/c5_roundtrip/merge_loss.py`: a base weight is already a bfloat16 number, so a merge into bfloat16 keeps only 13% (`dpo-r1`), 30% (`b2-r1`) and 34% (`naive-r1`) of the update in weight space (`results/c5/merge_loss.json`).
- `checks/c5_roundtrip/gguf_tensors.py`: all 224 LoRA tensors of each GGUF equal the trained tensors exactly (q and k rows in llama.cpp's rotary order), F32, alpha 32; llama.cpp applies scale alpha / rank = 2, as PEFT does (`results/c5/gguf_tensors.json`). The conversion is exact.
- Applying the adapter unmerged in plain bfloat16 does not fix the reference: every layer output is rounded to bfloat16 after the adapter term is added, so most of a small update is lost there as well. `checks/c5_roundtrip/hf_ref.py` keeps the bfloat16 checkpoint weights but computes in float32, with the adapter unmerged in float32. That is the exact function, and llama.cpp computes it the same way (float32 activations). `shift.py` uses it, and `c5.py` offers it as a diagnostic (9 Dec).
- `checks/c5_roundtrip/shift.py` measures how much an adapter changes each token's logprob. On 5 rows (505 tokens), against the exact reference (`results/c5/shift-5rows-float32-reference.json`), an f16 GGUF base (`models/llama-3.2-1b-instruct-f16.gguf`, diagnostic only, not in the lock) with each adapter follows it exactly: correlation 1.000, slope 0.999 to 1.001, top-1 agreement 1.000, base perplexity 3.390 on both. So the conversion and llama.cpp's LoRA path are exact. On the Q4_K_M base the shift has correlation 0.77 and 0.73 and slope 0.78 and 0.69 (`dpo-r1`, `b2-r1`): this is the quantization (µ ≠ π), not a conversion error. Plain bfloat16 shows a shift with a standard deviation of only 0.048 and 0.072, against 0.137 and 0.130 exact, so about 35% and 55% of it (`results/c5/shift-5rows-bf16-reference.json`, whose "exact" fields are plain bfloat16). `results/c5/shift-20rows-bf16-reference.json` used plain bfloat16 as its reference and is superseded.
- The trainer computes π_θ and π_old in bfloat16 (`rl/common.py`: bfloat16 weights, bfloat16 autocast), as the specification defines them, so this rounding is part of the trained policy (9 Dec).
- `scripts/tests/test_scripts.py` now also runs `gguf_tensors.py`, `merge_loss.py` and `shift.py` on the random adapter, with an f16 base (correlation above 0.99, slope within 0.03 of 1) and a loose check on Q4_K_M. C5 reruns are next.
- Pilots at 6780622 (A1, 4 threads, seed 12345, train shard 1/7, 31 tasks × 8 = 248 completions, the same task and prompt IDs in both): `dpo-r1` 9183ab098b9e (14.0 min), `b2-r1` 3948b76f6e66 (11.8 min). Both pass `tools/validate.py --policy NAME --lock models/models.lock --split train --shard 1/7`. The first `b2-r1` run was marked `6780622-dirty` because I edited `sampler/README.md` during the `dpo-r1` run; the rerun with the edit stashed equals the first run in every field except `git_commit`.
- C1 with the adapter loaded, on both pilots: maximum difference 0 over 24 completions (`b2-r1` 1827 tokens, `dpo-r1` 2066 tokens); the full layout differs by up to 0.59 and 0.54, as expected (`results/c1/pilot-*.json`).
- Laptop: the laptop shut down once on low battery during the shift test; after the restart every adapter, GGUF, data file and binary matched its hash, and the test was rerun. Charger in since; CPU governor `powersave` (performance mode needs sudo). Peak RSS 1.5 GB for the pilots and 4.0 GB for the shift test. The pilot times are not timing evidence.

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
