# Brief: Reehan Sarmah, RL lead

**You own:** both losses and checks C2–C4 (Part B, 25% together with C1 and C5), all GPU training in both rounds (Part C, 20%), analysis question Q5 (own ablation), and the GPU budget.
**Your paths:** `rl/` (including `rl/tests/` and `rl/README.md`), `gpu_budget.csv`, `adapters/` (metadata files), `data/r*/prepass-*.jsonl`, `report/sections/rl.tex`.
**You receive:** rollouts (I2, scored by Ishan) and pairs (I4) for each round.
**You deliver:** prepass files (I3), the adapters `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2` and the staleness control `b2-r2-fresh` (I5) with their training logs (I6), passing tests for C2–C4, the GPU budget, and the ablation.

Tick each box when its "done when" holds.

## Thu 3 Dec: GPU environment, Bhaskera, start the losses

- [x] Request access to `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face.
- [x] GPU environment (decided 4 Dec: PARAM Rudra main, Colab backup; `PLAN.md` section 1). Log in to PARAM Rudra (`ssh-add` first if your key has a passphrase), check `master/env.sh`, `sinfo -p gpu` and the `bhaskera` reservation, confirm the team folder name with the TAs, then create it and download the model there on the login node, with every cache inside the team folder (`PLAN.md` section 6). Check that Colab can run the same CPU smoke test as the backup. Report the GPU type and the first queue wait in the team chat.
- [x] Bhaskera (route decided 4 Dec, `PLAN.md` section 1). On PARAM Rudra nothing needs installing: `source /scratch/ldls-iiitd/ldls2026/master/env.sh`, then run the TA's sample job with `sbatch --gres=gpu:1 --time=00:40:00 …/submit.sh --config config.yaml` (about 5 minutes; a row in `gpu_budget.csv`). On your laptop use WSL with Python 3.12, torch 2.6 (CPU), transformers 5.11, PEFT 0.22 and TRL; install Bhaskera there and run its CPU tests. Write one shared loader in `rl/` on top of `bhaskera.models.build_model` (`fused_linear_ce: false`, `use_liger_kernel: false`, `attn_impl: sdpa`, bf16 LoRA on `q,k,v,o,gate,up,down`), used by both `prepass.py` and `train.py`. Check that the cluster's `master/Bhaskera` commit matches what you read. Write the route and what we use from Bhaskera in `rl/README.md`.
- [x] Make a tiny-model test set-up on CPU (a small random Llama) for all tests below. `fixtures/synthetic_rollouts.jsonl` has the I2 shape; its token IDs are fake, so map them into the tiny model's vocabulary for tests. For `fixtures/rollouts_small.jsonl` (real IDs, Fri 4) give the tiny model the real vocabulary size, 128256, so the IDs fit; the M1 chain check uses it.

## Fri 4 Dec: losses, C2–C4, prepass (merge M1 at 20:00)

- [x] `rl/losses.py` (about 150 lines, written by us; TRL only as the C3 reference):
  - Per-token logprobs by a teacher-forced pass over `prompt_ids + token_ids` (log-softmax of the logits at T = 1). Use the stored IDs; never re-tokenize.
  - **DPO:** `L = −log σ(β[(log π_θ(y⁺) − log π_ref(y⁺)) − (log π_θ(y⁻) − log π_ref(y⁻))])`, sequence logprob = sum over completion tokens. Return loss, implicit reward margin, preference accuracy.
  - **B2:** group advantage `A_i = (r_i − r̄)/(σ_r + ϵ)`; per token `ρ_t = π_θ/π_old`, `w_t = sg[min(π_old/µ, C)]`; `L_PG = −(1/Σ_i|y_i|) Σ w_t · min(ρ_t A_i, clip(ρ_t, 1−ε, 1+ε) A_i) + β·KL̂_k3(π_θ‖π_ref)`, with the k3 estimator `κ − 1 − log κ`, `κ = π_ref/π_θ` per token. Start values ε = 0.2, C = 2, β = 0.02, 2 passes. Return loss, pg_loss, kl, clip_frac, mean_w, trunc_frac.
  - **Naive B2** (required ablation): the same code with `w_t = 1` and `π_old = µ`.
  - Decide and write down: how σ_r is computed (population or sample), the value of ϵ, and that zero-variance groups (k = 0 or 8) give A = 0 and are skipped.
- [x] `rl/tests/` as pytest tests, all on CPU:
  - **C2 toy bandit:** softmax policy over 5 actions, samples from a fixed, different µ; B2 converges to the best action; DPO on pairs from the same bandit prefers it.
  - **C3:** DPO loss equals **log 2** when π_θ = π_ref; matches TRL `DPOTrainer` on 8 fixture pairs within **1e-4** with a tiny model. (Open item 3: the cited `train/dpo_sql.py` is missing from `lab.zip`; use TRL's default sigmoid DPO with the same β, and write down the settings.)
  - **C4:** with µ = π_old = π_θ and no clipping active, the autograd gradient of B2 (β = 0) equals the gradient of REINFORCE with a group baseline (`torch.allclose`).
- [x] `rl/prepass.py`: writes I3 v1.2 to `data/r{s}/prepass-{policy}.jsonl` (`old_logprobs`, `ref_logprobs`, and `meta` with `policy`, `weights_sha256`, `rollouts`, `rollouts_sha256` of the scored rollout file, `dtype`, `hf_revision`, `job_id`), aligned with `token_ids` (same lengths, checked). Its `--dry-run` is step 4 of the M1 chain check (`MERGE.md`). **Load the model exactly as training loads it** (same 4-bit config, same compute dtype, same LoRA targets), so that ρ = 1 at the first step; π_ref is the same model with the adapter disabled.
- [x] `rl/train.py` with `--dry-run` (2 batches, tiny model, CPU). Writes `adapters/{name}/` with `adapter_config.json`, `train_log.csv` (I6) and `meta.json` (base revision, round, loss, every hyperparameter, data files with hashes, GPU type, git commit). Saves a checkpoint often enough to survive a disconnect. Stops with an error when there is nothing to learn from (no pair for DPO; no task with mixed rewards for B2 and naive B2), and logs how many pairs or groups it used (`PLAN.md` I6). Has `--max-steps` (needed for `b2-r2-fresh`). *Done when* the dry run passes for DPO, B2 and naive B2, each with at least one optimizer update.
- [x] Sanity check before any real job: on the first real batch, before the first update, `|log ρ_t|` is ≈ 0 for every token. If not, π_old and π_θ are not computed the same way.
- [x] Merge M1.

## Fri 4 night: round 0

- [x] Build the sampler from `sampler/README.md` (after M1), check the GGUF hash against `models/models.lock`, and sample your shard (`--shard 2/3`) on your laptop (charger in, performance mode). Upload it as `data/r0/parts/shard-2.jsonl` after `python tools/validate.py <part> --lock models/models.lock --split train --shard 2/3` passes.

## Sat 5 Dec: prepass 1 and round 1 on the GPU

- [x] Prepass 1 on the scored round-0 rollouts → `data/r0/prepass-base.jsonl` (π_old = π_ref = base, one pass fills both). Check it with `python tools/validate.py data/r0/prepass-base.jsonl --rollouts data/r0/rollouts.jsonl`. Hand it to Ishan (Q1 histogram).
- [x] Three bf16 LoRA runs from the base: `dpo-r1` (round-0 pairs), `b2-r1`, `naive-r1` (all round-0 rollouts). LoRA on the attention and MLP projections (`q,k,v,o,gate,up,down`); record rank, alpha and learning rate.
- [x] Every job, failed ones too: a row in `gpu_budget.csv` (date, purpose, minutes, outcome, GPU type, job ID). One GPU, at most 40 minutes, CPU smoke test first. (The five rows of 9 Dec are the jobs that Pinaksh ran because of the time constraints.)
- [x] Upload the adapters to `LDLS-Final-Data/adapters/` and tell Pinaksh, who converts them and runs C5.

## Sun 6 Dec: check the curves, prepare round 2 (merge M2 at 18:00)

- [x] Check the training curves (I6): DPO loss, margin, accuracy; B2 clip fraction, mean w_t, KL. Anything odd goes in your progress log with the numbers. (Checked by Pinaksh because of the time constraints.)
- [x] Round-2 code, tested on CPU: B2 on fresh round-1 data plus stale round-0 data reweighted to the new π_old (`w = min(π_old_new/µ_r0, C)`, where µ_r0 is the stored round-0 behaviour logprob). Iterative DPO on fresh pairs: choose the reference (base or round-1 policy) and write down why.

## Mon 7 Dec: prepass 2 and round 2 (merge M3 at 20:00)

- [x] Prepass 2 (table in `PLAN.md` I3): π_old = `b2-r1` (adapter enabled) on the fresh round-1 rollouts → `data/r1/prepass-b2-r1.jsonl`, **and** on the stale round-0 rollouts → `data/r0/prepass-b2-r1.jsonl`; π_ref = base in both. DPO never uses π_old, so `dpo-r1` is scored (`data/r1/prepass-dpo-r1.jsonl`) only if `dpo-r2` uses it as the reference or Q5 compares references. Validate each against its own rollout file. Hand them to Ishan (ESS, Q2). (The stale part by me on 8 Dec; prepass 2 on the fresh data run by Pinaksh because of the time constraints.)
- [x] `dpo-r2` and `b2-r2`, continuing from the round-1 adapters. Note for the report: round-1 rollouts come from the better round-1 policy, so for the other run even the fresh data is off-policy, and w handles it. (Run by Pinaksh because of the time constraints.)
- [x] `b2-r2-fresh`, the staleness control (`PLAN.md` section 5): B2 from the same `b2-r1` start with the same settings, on fresh round-1 data only, with `--max-steps` set to the number of optimizer steps `b2-r2` took (it goes through the fresh data more than once). *Done when* both `train_log.csv` files end at the same step. (Run by Pinaksh because of the time constraints.)
- [x] Upload, tell Pinaksh. (Pinaksh converted and uploaded the round-2 adapters, because of the time constraints.)
- [x] Evaluation night: after the M3 load check on your laptop (`MERGE.md`), sample your share (`--shard 2/3`) of the 7 models × 40 held-out tasks × 16 samples. (Run by Pinaksh because of the time constraints.)

## Tue 8 – Thu 10 Dec

- [x] Q5, one ablation inside the GPU reserve (about 15 minutes): for example C (1 vs 2 vs 5), β, ε, no std normalisation of A (Dr. GRPO), LoRA rank or targets, or the round-2 DPO reference. Propose it, and agree on it with the team by Sun 6, M2 (open item 8). (Chosen and measured by me on 8 Dec; `b2-r2-c5` run by Pinaksh because of the time constraints.)
- [x] Numbers for Q1 (does the naive run hurt reward, stability or KL?), Q2 (training reward and KL of `b2-r2` vs `b2-r2-fresh`, at the same step count) and Q3 (completions each loss learns from), from your logs, for Ishan. (Written by Pinaksh because of the time constraints.)
- [x] `report/sections/rl.tex`: losses, checks C2–C4, both rounds, Q5, GPU budget kept. Slide content for the same (both kept on the team drive, not in git). `rl/README.md`: how to rerun every job. (`rl.tex`, the slide content and the round-2 part of `rl/README.md` written by Pinaksh because of the time constraints.)
- [ ] Final merge M4 at 14:00 Thu 10.

## GPU budget (spec suggestion for a 1B model; measure the first job and adjust)

| Job | Minutes |
|---|---|
| Prepass 1 | 5–10 |
| Round 1: DPO, B2, naive B2 | 15 + 20 + 20 |
| Prepass 2 + round 2: DPO, B2 | 10 + 15 + 20 |
| Staleness control `b2-r2-fresh` (our addition for Q2; same step count as `b2-r2`) | about 20 |
| Reserve (failures, own ablation) | about 15 |
| Total | about 2 hours 20 minutes (the spec's estimate is about 2 hours) |

## Viva focus for you

Why there are two ratios (ρ for the trust region around π_old, w for µ ≠ π_old), and what goes wrong if µ is put inside the clip; why w is truncated and stop-gradient; what C2, C3 and C4 each prove; the k3 estimator; why DPO's loss is log 2 at the start; why zero-variance groups give no gradient; how stale data is reweighted in round 2. Also learn the others' parts from `VIVA.md`.
