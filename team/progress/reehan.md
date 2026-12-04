# Progress: Reehan Sarmah (RL lead)

Update this at the end of every work session. The others read it with `git show origin/reehan:team/progress/reehan.md`.

## Status

- Working on: M1 pull request for `rl/` (losses, C2–C4, prepass, training dry runs); round-0 shard 2/3 tonight once `sampler/README.md` is on `main`.
- Next: model download into `group_5` on PARAM Rudra (needs my Hugging Face token), the TA's sample job (first GPU job), the SLURM job script for prepass and training, then prepass 1 when the scored round-0 rollouts arrive.
- Waiting for (from whom): `sampler/README.md`, `models/models.lock` and `fixtures/rollouts_small.jsonl` (Pinaksh, M1); `exp/score.py` and `exp/mine_pairs.py` (Ishan) for the chain check; scored `data/r0/rollouts.jsonl` and `data/r0/pairs.jsonl` (Ishan, Sat 5 midday).
- Questions for the team:
  1. On PARAM Rudra, `master/env.sh` sets `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME` and `UV_CACHE_DIR` to the shared `master/cache` without a fallback, so they must be exported again into `group_5` after sourcing it, before any download.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|

## Log (newest first)

### 2026-12-04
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
