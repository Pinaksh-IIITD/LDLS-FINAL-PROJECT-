# Progress: Reehan Sarmah (RL lead)

Update this at the end of every work session. The others read it with `git show origin/reehan:team/progress/reehan.md`.

## Status

- Working on: round 1 done on PARAM Rudra (prepass 1, `dpo-r1`, `b2-r1`, `naive-r1`; about 15 GPU minutes); review fixes for `d5cec60` with tests; M2 pull request.
- Next: round-1 shard 2/3 on my laptop once the pilot winner and its GGUF hash are posted (Mon evening); prepass 2 and round 2 on Tue; the Q5 switch-rule measurement (stale and fresh share of w > 2) before `b2-r2-c5`.
- Waiting for (from whom): Pinaksh: pilot winner and its GGUF hash (after C5), then the scored round-1 rollouts and pairs (Tue about 09:00).
- Questions for the team:
  1. On PARAM Rudra, `master/env.sh` sets `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME` and `UV_CACHE_DIR` to the shared `master/cache` without a fallback, so they must be exported again into `group_5` after sourcing it, before any download.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-08 19:30 | `data/r0/prepass-b2-r1.jsonl` (drive `LDLS-Final-Data/data/r0/`) | 2c79ad487693 | 212 | Ishan (Q2), me (`b2-r2`, Q5) |
| 2026-12-07 14:40 | `data/r0/prepass-base.jsonl` (drive `LDLS-Final-Data/data/r0/`) | 4e17ea76f322 | 212 | Pinaksh (Q1) |
| 2026-12-07 14:50 | `adapters/dpo-r1/` (drive `LDLS-Final-Data/adapters/`; weights SHA-256) | cec85e57b7db | – | Pinaksh (GGUF, C5, pilot) |
| 2026-12-07 16:00 | `adapters/naive-r1/` (drive `LDLS-Final-Data/adapters/`; weights SHA-256) | a783429add18 | – | Pinaksh (GGUF, evaluation) |
| 2026-12-07 14:50 | `adapters/b2-r1/` (drive `LDLS-Final-Data/adapters/`; weights SHA-256) | 4bf8c6681c89 | – | Pinaksh (GGUF, C5, pilot) |
| 2026-12-06 16:44 | `data/r0/parts/shard-2.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`) | fcc17dc454c4 | 71 | Ishan (scoring), Pinaksh |

## Log (newest first)

### 2026-12-08
- Stale prepass on PARAM Rudra, from `group_5/repo` at `8d4b8dc` (the round-1 training commit; PR #8 only adds a check this call does not reach): `sbatch rl/job.sh rl/prepass.py --policy b2-r1 --adapter adapters/b2-r1 --rollouts data/r0/rollouts.jsonl`, job 820102, A100, 3 min 29 s. `data/r0/prepass-b2-r1.jsonl`: 212 tasks, 194,584 tokens, SHA-256 `2c79ad4876937314d9f21ef2666627d201fd726c45ea0ec1bcb9e88fa7b8f5cb`; passes `tools/validate.py --rollouts data/r0/rollouts.jsonl`; `weights_sha256` 4bf8c6681c89 (b2-r1), `rollouts_sha256` a5046c4817b8.
- Q5 switch, measured before any held-out score: stale completion tokens in the 95 retained mixed-reward groups with uncapped π_old/µ > 2 under `b2-r1`: 800 of 76,095 = 1.051%, at or above 1%, so the Q5 run is `b2-r2-c5` (C = 5, baseline β).

### 2026-12-07
- Review fixes after `d5cec60`, each with a test that fails on the old code (checked by running the new tests against the old files: 4 failed): `prepass.py` refuses `--adapter` with `--policy base`; `train.py` refuses identical `--rollouts` files (fresh and stale in round 2) and refuses `--resume` from a checkpoint made from other inputs (the checkpoint stores the SHA-256 of every data file and of the init adapter); `rl/job.sh` goes on when `nvidia-smi` exists but cannot reach the driver (tested with a fake `nvidia-smi` that exits 9). The round-2 test now uses a different stale file. `rl/tests`: 33 passed.
- Round 0 received from Pinaksh: `rollouts.jsonl` (212 rows, `a5046c4817b8`) and `pairs.jsonl` (99 rows, `849a0f41ca52`); hashes match; both pass `tools/validate.py` (from `origin/pinaksh`, task list `2962a50610bb`). 1,696 completions, 95 mixed tasks, mean reward 0.136.
- CPU smoke tests: `rl/tests` 29 passed; dry runs on the real round-0 files pass for prepass and `dpo-r1` on the laptop. The `b2-r1` dry run ran out of memory on the laptop (WSL capped at 5 GB; one group of 8 sequences of about 950 tokens gives about 4 GB of logits), so the B2 and naive B2 dry runs ran on a PARAM Rudra CPU node (job 818963, `cpu` partition): 95 groups, 760 completions, 2 steps each, ρ check passed.
- Prepass 1 (job 818961, A100, 3:01): `data/r0/prepass-base.jsonl`, 212 rows, 194,584 tokens, validates against the rollouts. Per token, log(π_old/µ): mean −0.045, mean absolute 0.150, 99th percentile of the absolute value 1.35; 1.19% of tokens have w > 2 (truncated at C = 2). `nvidia-smi` lists both GPUs of the node; the job uses one.
- `dpo-r1` (job 818966, 2:30): 99 pairs, 26 steps. Loss 0.6925 at step 1 (log 2 = 0.6931; margin 0.0013 from bf16 batching, not zero) to 0.671 at step 26, margin 0.045. It moves the model only a little (lr 5e-6, 26 steps).
- `b2-r1` (job 818967, 3:13): 95 groups, 760 completions, 48 steps. Step 1: clip_frac 0 and the ρ check passed (|log ρ| ≈ 0); mean_w 0.989, trunc_frac 1.25%. Step 48: KL 0.0018, clip_frac 2.2%, mean_w 0.991, trunc_frac 1.0%.
- Weights SHA-256: `dpo-r1` `cec85e57b7dbbe491ff60a92094c474896e885f94c7174b986928f3fda07de4f`, `b2-r1` `4bf8c6681c89cb0796fc1e2591ba3d477e127ec9f091ed8b077420b74135e3d7`; both adapters pass `tools/validate.py`. `naive-r1` submitted (job 819131).
- `naive-r1` (job 819131, 3:28): 95 groups, 48 steps. Step 1: clip_frac 20.2% (π_old = µ, so the CPU–GPU gap alone pushes a fifth of the tokens outside the clip range before any update; B2 has 0%). Step 48: KL 0.0097 (about 5 times `b2-r1`'s 0.0018), clip_frac 17.8%. For Q1. Weights SHA-256 `a783429add188e802f1b88b79a7b081588f795bce58333011f3b845fa6038994`; passes `tools/validate.py`.
- Q5 agreed with Pinaksh for M2 (open item 8): `b2-r2-c5` is `b2-r2` with C = 5 instead of 2, from the same `b2-r1` checkpoint with the same data, order, seed and step count. Switch rule, measured on Tuesday from the existing prepass: the share of stale tokens in B2's retained (mixed) groups whose raw weight π_old/µ is above 2. At 1% or more we run C = 5; below 1% we run `b2-r2-beta0` (β = 0) instead. The same share is reported for the fresh tokens, since the cap applies to both. Pinaksh converts the Wednesday adapter and scores it; the 40 held-out tasks are split 20 each between his laptop and mine. The Q5 GPU slot comes before the bonus round, because Q5 is required.

### 2026-12-06
- Round 0, shard 2/3 on my laptop (i5-1135G7, 4 physical cores, WSL 4.8 GiB, swap 0, charger in): sampler built from `main` `8db2608` (llama.cpp `b12286`, `77e2db8c`, 14 min while the tests ran), GGUF hash OK against `models/models.lock`. `--threads 4`, 16:17 to 16:44 IST: wall 27:09, 71 rows, 568 completions (544 stop, 24 length), 67,753 completion tokens, about 42 tok/s, peak RSS 1,497,692 kB (1.43 GiB), exit 0. `tools/validate.py --lock models/models.lock --split train --shard 2/3`: OK. SHA-256 `fcc17dc454c4ec6da290fb9fbc4ff2cdb5561858b6ea3a269a40fd64ba650c6f`. Held-out evaluation share (about 1,490 completions, 2.6 times as many) should take about 70 minutes at the same speed.
- PR #3 review fixes (`d5cec60`): tests for the KL term, the one-token shift in `completion_logprobs` and the Σ|y_i| normaliser in `b2_step` (each one fails on a deliberately broken version of the code); `dpo_reference` is `base`; `nvidia-smi || true` in `rl/job.sh`. `rl/tests`: 29 passed.

### 2026-12-05
- Sampler still not on any branch (Pinaksh's log unchanged since 3 Dec); round 0, scoring, prepass 1 and the round-1 runs wait for it. Asked in the team chat.
- `rl/job.sh` (SLURM, one GPU, 40 minutes, every cache in `group_5`, offline, `--base` set to the local model folder) with a CPU smoke test, `rl/tests/test_job.py`. The reservation refuses `--mem=64G`, so the script takes the default memory.
- Repository cloned on the cluster at `group_5/repo` (branch `reehan`). GPU smoke test of our own code on the real Llama in bf16, on the 3-task synthetic fixture (copied to `group_5/smoke/`, SHA-256 checked): prepass job 818377 completed in 2:16 (3 tasks, 653 tokens); B2 job 818378 with `--max-steps 2` completed in 1:47, passed the ρ check before the first update (|log ρ| ≤ 0.01 on GPU), KL 0 at step 1 and positive at step 2, clip fraction 0. Mean w is about 2e-4 because the fixture's behaviour logprobs are made up and not Llama's; on real round-0 data w should be near 1. Peak host memory 0.4 GB. Both rows in `gpu_budget.csv`.

### 2026-12-04
- First GPU jobs (TA sample job, `group_5/sample/`, own 2,000-row alpaca file, local model folder, LoRA dropout 0, no merged export; dataset, Triton, inductor caches and TMPDIR exported into `group_5`, `HF_HUB_OFFLINE=1`). Job 817651 failed: with `--cpus-per-task=24` Ray could not start the worker (Bhaskera asks for 32 CPUs per GPU worker); cancelled after 7:15. Job 817654 with the guide's flags (`--gres=gpu:1 --time=00:40:00`) completed in 4:04 on one A100 (rpgpu005, reservation `bhaskera`): queue wait under 1 minute, 21 steps, loss 2.32 to 0.05, about 8,500 tok/s, peak GPU memory 4.5 GiB. Both rows in `gpu_budget.csv`.
- PARAM Rudra: course environment checked by hand (Python 3.12.16, torch 2.6.0+cu124, transformers 5.11.0, PEFT 0.22.0, huggingface_hub 1.16.1). Model `meta-llama/Llama-3.2-1B-Instruct` downloaded on the login node into `group_5/cache/hf/hub` (2.4 GB, weights, configs and tokenizer only), revision `9213176726f574b556790deb65791e0c5aa438b6`; every cache exported into `group_5` after sourcing `master/env.sh`. `--base` for real runs: `/scratch/ldls-iiitd/ldls2026/group_5/cache/hf/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6`. Partition `gpu`: 4 idle, 8 mixed, 10 reserved nodes; reservation `bhaskera` on `rpgpu[005-006]` until 27 Dec.
- Clone on branch `reehan` at `8e7db89` (same as `main`); kit not yet unzipped into the clone (I run the kit steps myself).
- WSL memory: `%USERPROFILE%\.wslconfig` set to `memory=5GB`, `swap=0`; after `wsl --shutdown`, `free -h` shows 4.8 GiB total, 0 B swap, 4.4 GiB available.
- WSL (Ubuntu 24.04, Python 3.12.3) environment `~/ldls-venv`: torch 2.6.0+cpu, transformers 5.11.0, PEFT 0.22.0, TRL 1.19.0, Bhaskera 3.0.0 (`3e2af08`, editable install).
- Bhaskera CPU tests (`pytest src/bhaskera/tests src/bhaskera/inference/tests -q`): 176 passed, 1 skipped, 3 failed, 3 errors in 106 s. All six are torch 2.6 incompatibilities in parts we do not use (`torch.optim.Muon`, DCP `save(no_dist=...)`, an FSDP mixed-precision default); details in `rl/README.md`.
- PARAM Rudra (read-only look): login works; `group_5` exists (holds only an empty `reehan.txt`); `master/Bhaskera` is at `3e2af08`, the commit I read and tested; reservation `bhaskera` is active on `rpgpu[005-006]` for `ldls-iiitd` until 27 Dec. Nothing created or downloaded yet.
- Route (decided in `PLAN.md` section 1) implemented: `rl/common.py` loads every model through Bhaskera's `build_model` (bf16 LoRA r 16, alpha 32 on q,k,v,o,gate,up,down; `fused_linear_ce: false`, `use_liger_kernel: false`, `sdpa`, `ddp`), and both `prepass.py` and `train.py` use it and the same logprob function.
- `rl/losses.py`: DPO, B2, naive B2. B2 choices: population σ with ϵ 1e-6; zero-variance groups dropped and their tokens left out of Σ|y|; KL normalised like the policy-gradient term; ε 0.2, C 2, β 0.02, 2 passes; LoRA r 16, alpha 32; lr 1e-5 (B2) and 5e-6 (DPO) with a 10-step warm-up. DPO β 0.1 (TRL default). All in `rl/README.md` and each `meta.json`.
- Tests `python -m pytest rl/tests -q`: 25 passed (C2 bandit, C3 against TRL 1.19 `DPOTrainer` within 1e-4 at β 0.1 and 1.0 with equal gradients, C4 gradient equality, prepass and training smoke tests with `tools/validate.py`, including round-2 prepass with an adapter and B2 on fresh plus stale data).
- C2 finding: with a behaviour policy that gives the best action only 5% of samples, B2 with C = 2 settles between the best action and a mediocre one; with C = 100 it converges. Truncation caps learning on actions µ rarely samples (useful for Q1 and Q5).
- Chain steps 4 and 5 run from the README commands on the synthetic fixture (scored with its expected rewards): prepass and all three adapters pass `tools/validate.py`; each loss made 2 optimizer updates.
- Fast-forwarded to `main` at `0f2bcce` (Ishan's `exp/` merged). Chain rerun with the real `exp/score.py` and `exp/mine_pairs.py`: scoring, prepass, `b2-r1` and `naive-r1` pass `tools/validate.py`; `dpo-r1` stops with "nothing to learn from" because the synthetic fixture gives no pair at length ratio 1.5 (as `exp/README.md` says), so the DPO dry run uses length-matched pairs in the tests.
- LoRA dropout set to 0 for every run (DPO, B2, naive B2, both rounds), so the training forward pass equals the prepass and ρ = 1 at the first step (I3); recorded in `meta.json` and `rl/README.md`, Pinaksh logs it in `PLAN.md` section 8.
- matplotlib installed in the WSL environment; `python -m pytest rl/tests exp -q` run in full.
- Ishan's request: each B2 adapter's `meta.json` now stores the truncation constant as `hyperparameters.C` (and the clip as `hyperparameters.epsilon`), which `exp/plots.py` reads.
- `gpu_budget.csv` created with the header `date,purpose,minutes,outcome,gpu_type,job_id` (no GPU job yet).

### 2026-12-03
- Brief received.
