# Progress: Reehan Sarmah (RL lead)

Update this at the end of every work session. The others read it with `git show origin/reehan:team/progress/reehan.md`.

## Status

- Working on: M1 pull request #3 for `rl/` (open, waiting for review); GPU route checked end to end with `rl/job.sh`; round-0 shard 2/3 as soon as `sampler/README.md` is on `main`.
- Next: Colab backup check, Q5 proposal and the round-2 DPO reference (both by Sun 6), then prepass 1 when the scored round-0 rollouts arrive.
- Waiting for (from whom): `sampler/README.md`, `models/models.lock` and `fixtures/rollouts_small.jsonl` (Pinaksh, M1); `exp/score.py` and `exp/mine_pairs.py` (Ishan) for the chain check; scored `data/r0/rollouts.jsonl` and `data/r0/pairs.jsonl` (Ishan, Sat 5 midday).
- Questions for the team:
  1. On PARAM Rudra, `master/env.sh` sets `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME` and `UV_CACHE_DIR` to the shared `master/cache` without a fallback, so they must be exported again into `group_5` after sourcing it, before any download.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|

## Log (newest first)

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
