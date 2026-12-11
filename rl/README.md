# rl/: losses, checks C2–C4, prepass and training

Owner: Reehan Sarmah (RL lead). Formats: `PLAN.md` section 3, interfaces v1.2 (I3 prepass, I5 adapter, I6 training log).

| File | What it does |
|---|---|
| `losses.py` | DPO, B2 (off-policy clipped policy gradient) and naive B2, on per-token log-probabilities |
| `common.py` | The one model loader (Bhaskera's `build_model` with bf16 LoRA), the one teacher-forced logprob pass, file helpers, the tiny random Llama for dry runs |
| `prepass.py` | Teacher-forced π_old and π_ref logprobs for a scored rollout file → `data/r{s}/prepass-{policy}.jsonl` (I3) |
| `train.py` | LoRA training with `dpo`, `b2` or `naive_b2` → `adapters/{name}/` (I5) with `train_log.csv` (I6) and `meta.json` |
| `report_numbers.py` | The measured numbers of `report/sections/rl.tex` and of Q1–Q3 and Q5, read from the training logs, `meta.json`, `gpu_budget.csv`, the round files and the scored held-out files → `rl/numbers.tex` (LaTeX macros) and `rl/numbers.json` |
| `slides.in.md`, `slides.md` | Slide content for the RL part of the talk: `slides.in.md` holds the text with each number as a key in double braces, and `report_numbers.py` writes `slides.md` with the values filled in |
| `tests/` | C2 (`test_bandit.py`), C3 (`test_dpo_trl.py`), C4 (`test_losses.py`), KL term, token shift and normaliser (`test_losses.py`, `test_logprobs.py`), smoke tests for `prepass.py`, `train.py` and `report_numbers.py` |

## How we use Bhaskera

The course asks us to fine-tune with Bhaskera (https://github.com/dcll-iiitd/Bhaskera, commit `3e2af08`, the same commit as `master/Bhaskera` on PARAM Rudra). Its trainer computes only next-token cross-entropy on supervised data and has no hook for another loss, so it cannot run DPO or B2 as they are. We therefore use (decision of 4 Dec, `PLAN.md` section 1):

- **From Bhaskera:** `bhaskera.models.build_model`, which loads the Hugging Face model, inspects its structure and applies PEFT LoRA; its config object; and the course environment on PARAM Rudra (`master/env.sh`: PyTorch 2.6, transformers 5.11, PEFT 0.22).
- **Our own:** the loss loop in `train.py` (about 270 lines), so that the losses are the ones in `losses.py` and the adapter is saved unmerged, as I5 requires.

`common.load_policy` is the only place a model is loaded. Both `prepass.py` and `train.py` call it with the same settings, and both compute log-probabilities with the same function, `common.completion_logprobs`, so ρ = π_θ/π_old is exactly 1 before the first update. `train.py` checks this on its first B2 batch and stops if `|log ρ| > 0.01`.

Settings passed to `build_model`: `dtype: bfloat16`, `attn_impl: sdpa`, `fused_linear_ce: false` (we need the logits), `use_liger_kernel: false` (Liger is switched on automatically on a GPU when the fused head is off, which would make GPU and CPU numerics differ), `training.distributed.strategy: ddp` (LoRA weights stay in fp32), LoRA rank 16, alpha 32, dropout 0 on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`. The forward pass runs under `torch.autocast(bfloat16)`, as in Bhaskera's DDP path.

## Settings (also written to every `adapters/{name}/meta.json`, under `hyperparameters`; C is `hyperparameters.C`, read by `exp/plots.py`)

| Setting | Value |
|---|---|
| Precision | bf16 base, LoRA weights fp32, autocast bf16 (no QLoRA, `PLAN.md` section 1) |
| LoRA | r 16, alpha 32, dropout 0 for every run (DPO, B2, naive B2, both rounds; see below), targets as above |
| Optimizer | AdamW, weight decay 0, gradient clip 1.0, linear warm-up over 10 steps then constant |
| Learning rate | B2 and naive B2 1e-5; DPO 5e-6 |
| Batch | B2: 4 groups (32 completions) per optimizer step; DPO: 8 pairs per step |
| Passes | 2 over each round's data (`--max-steps` overrides, cycling the data) |
| B2 | ε 0.2, C 2, β 0.02 |
| Advantage | A_i = (r_i − mean r)/(σ_r + 1e-6), σ_r the population standard deviation of the group |
| Zero-variance groups | dropped (k = 0 or k = G); their tokens are not counted in Σ\|y_i\| |
| Normalisation | B2: sum over the tokens of the step's kept completions divided by their number, for both the policy-gradient and the KL term. DPO: mean over the step's pairs |
| KL | k3 = κ − 1 − log κ with κ = π_ref/π_θ per token |
| Naive B2 | w_t = 1 and π_old = µ (`behavior_logprobs`); π_ref still from the prepass |
| DPO | β 0.1 (TRL's default; the spec does not fix it); sequence logprob = sum over completion tokens, including the stop token; reference = `ref_logprobs` of the prepass (the base model in round 1) |
| Logged metrics | DPO: loss, margin, accuracy, lr. B2: loss, pg_loss, kl, clip_frac (share of tokens with ρ outside [1−ε, 1+ε]), mean_w, trunc_frac (share with π_old/µ > C), lr |

`train.py` stops with an error when it has nothing to learn from (no pair for DPO, no task with mixed rewards for B2), when a prepass was computed from a different rollout file (its `rollouts_sha256` differs), when a rollout file is not scored, when prepass lengths differ from `token_ids`, when two `--rollouts` files are identical (round 2 needs different fresh and stale files), or when `--resume` finds a checkpoint made from other input files (each checkpoint stores the SHA-256 of every data file and of `--init-adapter`). `prepass.py` refuses `--adapter` with `--policy base`, so a prepass labelled `base` never comes from an adapter. It prints how many pairs or groups and completions it learns from, and writes the same counts to `meta.json` under `used` (for analysis Q3).

## Set-up on a laptop (WSL, Ubuntu 24.04, Python 3.12)

```bash
python3 -m venv ~/ldls-venv && . ~/ldls-venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
printf "torch==2.6.0\ntransformers==5.11.0\npeft==0.22.0\n" > ~/ldls-constraints.txt
pip install -c ~/ldls-constraints.txt numpy transformers peft trl pytest
git clone https://github.com/dcll-iiitd/Bhaskera.git ~/Bhaskera && git -C ~/Bhaskera checkout 3e2af08
pip install -c ~/ldls-constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu -e "$HOME/Bhaskera[dev]"
```

Versions used for the tests: torch 2.6.0+cpu, transformers 5.11.0, PEFT 0.22.0, TRL 1.19.0, Bhaskera 3.0.0 (`3e2af08`), Python 3.12.3.

Bhaskera's own CPU tests (`pytest src/bhaskera/tests src/bhaskera/inference/tests -q`, run in `~/Bhaskera`) give 176 passed, 1 skipped, 3 failed and 3 errors with torch 2.6. The six are torch-version effects outside the parts we use: `torch.optim.Muon` does not exist in 2.6 (2 tests), the checkpoint export calls `save(no_dist=...)`, which 2.6 lacks (3 tests), and one FSDP mixed-precision default. Bhaskera was validated on torch 2.14.

## Tests (CPU, about 5 minutes)

```bash
python -m pytest rl/tests -q
```

| Check | Test | What it shows |
|---|---|---|
| C2 | `test_bandit.py` | A softmax policy over 5 actions, trained with B2 on samples from a fixed µ = (0.4, 0.2, 0.2, 0.1, 0.1) that rarely picks the best action, converges to the best action (π > 0.8, three seeds). DPO on pairs from the same bandit prefers it too |
| C3 | `test_dpo_trl.py` | Our DPO loss is exactly log 2 with a fresh adapter (π_θ = π_ref), through the real loader and tiny model. On 8 hand-built pairs with a perturbed adapter, our loss, margin, accuracy and gradients equal those of TRL 1.19 `DPOTrainer._compute_loss` (sigmoid loss, β 0.1 and 1.0) within 1e-4 |
| C4 | `test_losses.py` | With µ = π_old = π_θ, β = 0 and no clipping, the autograd gradient of B2 equals that of REINFORCE with the group-normalised baseline (`torch.allclose`, float64) |
| KL term | `test_losses.py` | With A = 0 and β > 0, the KL statistic equals Σ(e^k − 1 − k), k = log π_ref − log π_θ, and the gradient is β(1 − e^k) / (number of tokens) per token |
| Token shift | `test_logprobs.py` | `completion_logprobs` on a padded batch of two lengths equals, for each sequence alone, the log-softmax of the logits at position p − 1 + j taken at token p + j |
| Normaliser | `test_logprobs.py` | On two groups of different lengths, `b2_step` divides the token sum by the total token count once: `pg_loss` and the parameter gradients equal those of the same loss written by hand |

Note on C3: the spec points to `Lec27/train/dpo_sql.py` for the TRL set-up, which was never posted (`PLAN.md` open item 3). TRL 1.19 has no stand-alone DPO loss function, so the test runs TRL's own loss code (`DPOTrainer._compute_loss`, settings from a real `DPOConfig`) on our per-token log-probabilities, which avoids re-tokenizing text.

Note on C2: with a harsher µ that gives the best action only 5% of the samples, B2 with C = 2 settles between the best action and a mediocre one that µ samples more often, while C = 100 converges. Truncating w at C caps each action's update at about C·µ(a), so actions that µ rarely samples are learned slowly. This is relevant to analysis Q1 and to the choice of C in Q5.

## Dry runs (the M1 chain check, steps 4 and 5)

From the repository root, with a scored rollout file and its pairs file (`exp/score.py`, `exp/mine_pairs.py`) in `$C/data/r0/`:

```bash
python rl/prepass.py --rollouts $C/data/r0/rollouts.jsonl --dry-run
python tools/validate.py $C/data/r0/prepass-base.jsonl --rollouts $C/data/r0/rollouts.jsonl
python rl/train.py --loss dpo --round 1 --dry-run --out $C/adapters/dpo-r1 --rollouts $C/data/r0/rollouts.jsonl --prepass $C/data/r0/prepass-base.jsonl --pairs $C/data/r0/pairs.jsonl
python rl/train.py --loss b2 --round 1 --dry-run --out $C/adapters/b2-r1 --rollouts $C/data/r0/rollouts.jsonl --prepass $C/data/r0/prepass-base.jsonl
python rl/train.py --loss naive_b2 --round 1 --dry-run --out $C/adapters/naive-r1 --rollouts $C/data/r0/rollouts.jsonl --prepass $C/data/r0/prepass-base.jsonl
python tools/validate.py $C/adapters/dpo-r1 $C/adapters/b2-r1 $C/adapters/naive-r1
```

On `fixtures/synthetic_rollouts.jsonl`, `exp/mine_pairs.py` finds no pair (its wrong answers are much shorter than its right ones), so `dpo` stops with "nothing to learn from" there; `rl/tests` use length-matched pairs instead.

Round 2 (the CPU smoke test before the round-2 GPU jobs), on the real scored files `data/r1/rollouts.jsonl`, `data/r1/pairs.jsonl` and `data/r0/rollouts.jsonl`, with `$T` an empty folder. The dry-run prepass gives π_old from the tiny model, so the ρ check passes; a real round-1 adapter does not fit the tiny model, so `--init-adapter` is left out here (`rl/tests` cover it):

```bash
python rl/prepass.py --rollouts data/r1/rollouts.jsonl --dry-run --out $T/data/r1/prepass-base.jsonl
python rl/prepass.py --rollouts data/r0/rollouts.jsonl --dry-run --out $T/data/r0/prepass-base.jsonl
python tools/validate.py $T/data/r1/prepass-base.jsonl --rollouts data/r1/rollouts.jsonl
python tools/validate.py $T/data/r0/prepass-base.jsonl --rollouts data/r0/rollouts.jsonl
R2="--rollouts data/r1/rollouts.jsonl data/r0/rollouts.jsonl --prepass $T/data/r1/prepass-base.jsonl $T/data/r0/prepass-base.jsonl"
python rl/train.py --loss b2 --round 2 --dry-run --out $T/adapters/b2-r2 $R2
python rl/train.py --loss b2 --round 2 --dry-run --cap 5 --out $T/adapters/b2-r2-c5 $R2
python rl/train.py --loss b2 --round 2 --dry-run --out $T/adapters/b2-r2-fresh --rollouts data/r1/rollouts.jsonl --prepass $T/data/r1/prepass-base.jsonl
python rl/train.py --loss dpo --round 2 --dry-run --out $T/adapters/dpo-r2 --rollouts data/r1/rollouts.jsonl --prepass $T/data/r1/prepass-base.jsonl --pairs data/r1/pairs.jsonl
python tools/validate.py $T/adapters/b2-r2 $T/adapters/b2-r2-c5 $T/adapters/b2-r2-fresh $T/adapters/dpo-r2
```

On PARAM Rudra these ran as a CPU-only batch job inside the reservation (the same `#SBATCH` lines as `rl/job.sh` without `--gres`, plus `CUDA_VISIBLE_DEVICES=`), because the `cpu` partition had no free node; such a job uses no GPU time. The course environment has no `pytest`, so `rl/tests` run on a laptop.

`--dry-run` uses a tiny random Llama with the real vocabulary size (128256) on the CPU and runs 2 optimizer steps unless `--max-steps` is given. The tiny model is built once in the system temporary folder (`rl-tiny-llama`).

The tiny model cannot load a real adapter, so the dry run does not exercise `--init-adapter`, and it does not use the real prepass files. Before a GPU job that continues from an adapter (round 2, and round 3 of the bonus), also run that job's own command for one step on the CPU, with the real base model and the real prepass files, changing only `--max-steps 1 --batch 1 --device cpu` and `--out`. For `b2-r2`, once the round-2 prepass files exist:

```bash
set -e
python rl/train.py --loss b2 --round 2 --init-adapter adapters/b2-r1 --rollouts data/r1/rollouts.jsonl data/r0/rollouts.jsonl --prepass data/r1/prepass-b2-r1.jsonl data/r0/prepass-b2-r1.jsonl --max-steps 1 --batch 1 --device cpu --out $T/init/b2-r2
python tools/validate.py $T/init/b2-r2
```

The other runs of the table below take the same change. This step needs the memory of the full model (a CPU node, not the laptop). The round-2 smoke test before the round-2 GPU jobs ran only the dry run, without `--init-adapter` and without the fresh-only `--max-steps` (stated in the report). For the bonus, the same kind of step (load `dpo-r2` on the real base, then one `rl/train.py` step from `--init-adapter`) ran as a separate CPU job, `scripts/bonus/bonus-init-r3.sh` (gate D in `results/bonus/README.md`).

## Real runs (GPU, PARAM Rudra)

`rl/job.sh` runs one script on one GPU for at most 40 minutes (reservation `bhaskera`). It sources `master/env.sh`, then points every cache (`HF_HOME`, `HF_DATASETS_CACHE`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TMPDIR`) into `group_5`, works offline, and passes `--base` (the local `snapshots/<revision>` folder of the pinned model, revision `9213176726f574b556790deb65791e0c5aa438b6`) to the script. Its log is `rl_<jobid>.out`. `rl/tests/test_job.py` runs it on CPU.

Set-up, once, on the login node (the repository is public, so no login is stored on the shared account):

```bash
G=/scratch/ldls-iiitd/ldls2026/group_5
git clone https://github.com/Pinaksh-IIITD/LDLS-FINAL-PROJECT-.git $G/repo && git -C $G/repo checkout reehan
```

Data files come from the shared drive and are copied in with `scp -P 4422 <file> ldls-iiitd@paramrudra.iuac.res.in:$G/repo/<same path>`; check their SHA-256 after copying. The round-1 jobs ran from `$G/repo` at `8d4b8dc`. The round-2 jobs ran from a second clone, `$G/pk-repo`, at `34eb280` (branch `reehan`), with the round-1 adapter weights and `data/r0/rollouts.jsonl` copied in from `$G/repo` and the round-1 files copied in from the drive, every SHA-256 checked. Each run, from the clone:

```bash
sbatch rl/job.sh rl/prepass.py --rollouts data/r0/rollouts.jsonl
squeue -j <jobid>; tail -f rl_<jobid>.out
sacct -j <jobid> --format=JobID,State,Elapsed -X     # minutes for gpu_budget.csv
```

| Run | Arguments to `sbatch rl/job.sh` |
|---|---|
| Prepass 1 | `rl/prepass.py --rollouts data/r0/rollouts.jsonl` → `data/r0/prepass-base.jsonl` |
| `dpo-r1` | `rl/train.py --loss dpo --round 1 --out adapters/dpo-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl --pairs data/r0/pairs.jsonl` |
| `b2-r1` | `rl/train.py --loss b2 --round 1 --out adapters/b2-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl` |
| `naive-r1` | `rl/train.py --loss naive_b2 --round 1 --out adapters/naive-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl` |
| Prepass 2 | `rl/prepass.py --policy b2-r1 --adapter adapters/b2-r1 --rollouts data/r1/rollouts.jsonl`, and the same with `data/r0/rollouts.jsonl` |
| `b2-r2` | `rl/train.py --loss b2 --round 2 --init-adapter adapters/b2-r1 --out adapters/b2-r2 --rollouts data/r1/rollouts.jsonl data/r0/rollouts.jsonl --prepass data/r1/prepass-b2-r1.jsonl data/r0/prepass-b2-r1.jsonl` |
| `b2-r2-fresh` | as `b2-r2` with only the round-1 files and `--max-steps` equal to the last step in `adapters/b2-r2/train_log.csv` |
| `dpo-r2` | `rl/train.py --loss dpo --round 2 --init-adapter adapters/dpo-r1 --out adapters/dpo-r2 --rollouts data/r1/rollouts.jsonl --prepass data/r1/prepass-b2-r1.jsonl --pairs data/r1/pairs.jsonl` (only the prepass's `ref_logprobs`, the base model, are used) |
| `b2-r2-c5` (Q5) | as `b2-r2` with `--cap 5` (same start, data, seed, batch order and step count) |

`dpo-r2` and `b2-r2-fresh` read only the fresh prepass (`data/r1/prepass-b2-r1.jsonl`); the mixed runs `b2-r2` and `b2-r2-c5` also read the stale one (`data/r0/prepass-b2-r1.jsonl`). Submit each run after the prepass files it reads, with `sbatch --dependency=afterok:<prepass job ids> rl/job.sh ...`, each on its own GPU. `b2-r2` takes 2 passes × ⌈groups / 4⌉ steps; the round-2 dry run prints the group count and the steps per pass, which gives the `--max-steps` value for `b2-r2-fresh` before `b2-r2` has run.

LoRA dropout is 0 in every run (team decision of 4 Dec, logged in `PLAN.md` section 8). With dropout on, the training forward pass differs from the prepass forward pass, so ρ ≠ 1 at the first step and the π_old of I3 would not be the policy being trained; `train.py` stops if `|log ρ| > 0.01` on the first B2 batch. DPO uses 0 too, so all runs share one LoRA setting. The value is written to `meta.json` (`hyperparameters.lora_dropout`) and `adapter_config.json`; `--lora-dropout` exists only for an ablation.

Every job: CPU smoke test first, one GPU, at most 40 minutes (`--resume` continues from `adapters/{name}/checkpoints/last.pt`, saved every 10 steps), and a row in `gpu_budget.csv` (`date,purpose,minutes,outcome,gpu_type,job_id`). The round-2 DPO reference stays the base model (decided 6 Dec; `meta.json` field `dpo_reference`): the KL anchor is the same in both rounds, so the two DPO rounds are comparable, and the fresh prepass already holds the base log-probabilities, so `dpo-r1` needs no extra scoring pass (`data/r1/prepass-dpo-r1.jsonl` is not made, `PLAN.md` I3).

## Report numbers

```bash
python rl/report_numbers.py
```

It writes `rl/numbers.tex` and `rl/numbers.json` from the files of both rounds, and names every input it skips because the file is missing. It also fills `rl/slides.in.md` into `rl/slides.md` and lists any key that has no value yet; such a key shows as `[missing: key]` in the slides. `report/sections/rl.tex` loads `rl/numbers.tex` and prints each number with `\rl{key}`, for example `\rl{b2-r2.kl.last}`. A key without a value stops the LaTeX build, so the report shows no typed or missing number. The section finds `rl/numbers.tex` whether the report is built from `report/` or from the repository root. Run it again after any new training log, prepass, budget row or scored held-out file. The keys:

| Key | Source |
|---|---|
| `<run>.<column>.<first, last, min, max, mean>` | `adapters/<run>/train_log.csv`; `clip` and `trunc` in percent |
| `<run>.<steps, groups, pairs, completions, available, usedpct, lr, beta, epsilon, C, passes, batch, ...>` | `adapters/<run>/meta.json`; `available` counts the completions of the rollout files the run read, `usedpct` the share it learns from (Q3) |
| `r0.*`, `r1.*` | `data/r{0,1}/rollouts.jsonl`: tasks, completions, mixed and zero-variance groups, mean reward |
| `share.<stale, fresh>.<c2, c5>` | percent of the completion tokens in mixed groups with π_old/µ above C, from `data/r{0,1}/prepass-b2-r1.jsonl` and the rollouts (Q5) |
| `eval.<model>.<pass1, pass8>` | scored `data/eval/<model>/rollouts.jsonl`, unbiased pass@k over 16 samples; this covers `b2-r2-c5`, which `results/eval/summary.csv` leaves out |
| `diff.<a>.<b>.<pass1, se>` | the same files, paired by task: mean of the per-task pass@1 of `a` minus that of `b`, and its standard error over the tasks, for `naive-r1` against `b2-r1` (Q1), `b2-r2-fresh` against `b2-r2` (Q2) and `b2-r2-c5` against `b2-r2` (Q5) |
| `budget.*` | `gpu_budget.csv`: minutes per job name (`budget.b2-r2`), wall time (`budget.b2-r2.wall`), totals and the groups set-up, round 1, round 2 and ablation |
