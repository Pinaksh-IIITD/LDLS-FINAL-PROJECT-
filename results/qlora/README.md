# QLoRA round-1 comparison (separate from the main results)

This folder holds an additional comparison made on 11 December 2026, after the main project was complete. The three round-1 runs of the project (DPO, corrected B2 and naive B2) were trained again on a 4-bit NF4 base (QLoRA) with the same data, settings and code path, and compared with the round-1 adapters of the main pipeline, which train LoRA on a bf16 base. Page 4 of the specification asks for three short QLoRA runs in round 1, while page 1 allows LoRA or QLoRA; the main pipeline chose bf16 LoRA (see the report). This comparison does not replace any main result: rounds 2 and 3 (the bonus round) and every main result in the report come from the bf16 lineage, and no QLoRA adapter was used to sample later rounds. The plan kept the report, the slides, the speaker scripts and the recording as they were. After the results, the report gained a separate paragraph on this comparison (Section 4) and a supplementary deck adds one slide; the 13-slide talk, the speaker scripts and the recording are unchanged in content, and no main result changed.

The plan, the checks and the comparison rule were fixed before the first production job and are kept unchanged in `preregistration.md` (file time 04:02 IST; its heading says 04:05; the first production job started at 04:23). Nothing in the plan was changed. Three checks were added afterwards and are marked as added: the checkpoint check, the sampler-build reruns and, for context only, the base model's pass rates.

## Setup

- Base: Llama-3.2-1B-Instruct at the main pipeline's revision, loaded with Bhaskera's QLoRA path: 4-bit NF4 with double quantization on and compute dtype bfloat16, 112 4-bit linear layers (the `QUANT` line of every job; bitsandbytes 0.50.2).
- LoRA and training settings: exactly those of the bf16 round-1 runs (r 16, alpha 32, dropout 0, the seven projection matrices, float32 adapter weights, the same learning rates, batches, steps and seed). `checks/<model>.json` compares each `meta.json` with its main counterpart (bf16 base): the hyperparameters differ only in `quantization` (`nf4-qlora`).
- Data: the round-0 rollouts and pairs of the main pipeline, unchanged (SHA-256 in `adapters/*/meta.json` and `cluster/cluster-sha256.txt`, equal to those of the main round-1 adapters).
- References: a new NF4 prepass of round 0 under the adapter-free NF4 base (`data/prepass-base-nf4.jsonl`, 212 tasks, 194584 tokens, 5283 tokens/s). It gives the B2 old policy (in round 1 the policy at the start of the update is the base) and the reference for DPO and for the KL terms. No bf16 prepass value is reused: over all 194584 round-0 tokens, the NF4 and bf16 base log-probabilities (`data/r0/prepass-base.jsonl`) differ by more than 0.01 on 64.6% of tokens (mean absolute difference 0.248). The prepass stores identical old and reference log-probabilities in every row, as expected in round 1.
- Behaviour policy: the sampler's log-probabilities µ (Q4_K_M base on the CPU) stay in the rollout file and are never replaced. Corrected B2 uses w = π_old/µ truncated at C = 2; naive B2 uses w = 1 with π_old = µ, as in the main naive run.
- Code: `code/` holds the files exactly as run. `code/rl/` is a copy of the project's `rl/common.py`, `losses.py`, `prepass.py` and `train.py` with a `--qlora` switch, a printed record of the quantization settings, timing lines and a per-step check that stops the job on a non-finite loss or gradient norm; the project's own `rl/` is not changed. `code/qjob.sh` is the project's `rl/job.sh` with bitsandbytes taken from a separate folder in the group directory. SHA-256 of the files as uploaded: `code/code-sha256.txt` (all copies match).

Commands (in the cluster run folder, after `sha256sum -c` of the uploaded files):

```
sbatch --job-name=pk-q-prepass qjob.sh rl/prepass.py --qlora --rollouts data/r0/rollouts.jsonl --out data/r0/prepass-base-nf4.jsonl
sbatch --job-name=pk-q-b2 --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss b2 --round 1 --out adapters/b2-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl
sbatch --job-name=pk-q-dpo --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss dpo --round 1 --out adapters/dpo-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl --pairs data/r0/pairs.jsonl
sbatch --job-name=pk-q-naive --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss naive_b2 --round 1 --out adapters/naive-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl
```

These are the round-1 commands of the main runs in `rl/README.md` with `--qlora`, the NF4 prepass and new output names. On the laptop, in a copy of the repository: `tools/validate.py` and `check_adapter.py` on each adapter, `scripts/convert_adapter.sh`, `checks/c5_roundtrip/gguf_tensors.py`, `checks/c5_roundtrip/c5.py`, then `eval_one.sh` (the project's held-out protocol) and `qlora_eval.py`, in the fixed order B2, DPO, naive B2 (`code/chain.sh`).

## Checks before and during training

- CPU smoke of the same job script and entry points with `--dry-run --qlora` (tiny random Llama, 2 steps, prepass and all three objectives): passed at 04:07:14 IST (`smoke/smoke.log`).
- GPU jobs (SLURM, one A100 each, `cluster/sacct.txt`):
  - `pk-q-prepass` job 820739: COMPLETED, exit code 0, 00:02:55 on rpgpu005
  - `pk-q-b2` job 820740: COMPLETED, exit code 0, 00:03:31 on rpgpu005
  - `pk-q-dpo` job 820741: COMPLETED, exit code 0, 00:02:48 on rpgpu006
  - `pk-q-naive` job 820742: COMPLETED, exit code 0, 00:03:25 on rpgpu006
- `b2-r1-nf4`: 48 steps, loss and gradient norm finite at every step: yes (gradient norm before clipping 0.298 to 0.577); peak GPU memory 19.76 GiB; step-1 max |log(π/π_old)| = 0 (the job stops above 0.01).
- `dpo-r1-nf4`: 26 steps, loss and gradient norm finite at every step: yes (gradient norm before clipping 4.64 to 11.8); peak GPU memory 4.63 GiB.
- `naive-r1-nf4`: 48 steps, loss and gradient norm finite at every step: yes (gradient norm before clipping 0.334 to 1.58); peak GPU memory 19.76 GiB.
- `b2-r1-nf4` adapter (`checks/b2-r1-nf4.json`; checkpoint check added after the pre-registration, `checks/checkpoint-b2-r1-nf4.json`): all checks passed (224 tensors of type float32, all finite, every LoRA B trained; norm of LoRA B 0.217233, main counterpart 0.218811); the checkpoint of step 48 holds the same 224 LoRA tensors as the saved adapter, bitwise, with finite optimizer state.
- `dpo-r1-nf4` adapter (`checks/dpo-r1-nf4.json`; checkpoint check added after the pre-registration, `checks/checkpoint-dpo-r1-nf4.json`): all checks passed (224 tensors of type float32, all finite, every LoRA B trained; norm of LoRA B 0.085358, main counterpart 0.088389); the checkpoint of step 26 holds the same 224 LoRA tensors as the saved adapter, bitwise, with finite optimizer state.
- `naive-r1-nf4` adapter (`checks/naive-r1-nf4.json`; checkpoint check added after the pre-registration, `checks/checkpoint-naive-r1-nf4.json`): all checks passed (224 tensors of type float32, all finite, every LoRA B trained; norm of LoRA B 0.249513, main counterpart 0.251445); the checkpoint of step 48 holds the same 224 LoRA tensors as the saved adapter, bitwise, with finite optimizer state.
- DPO reference: the step-1 loss is 0.6916 with margin 0.0031 (`dpo-r1` on the bf16 base: 0.6925 and 0.0013), close to ln 2 as expected when the reference equals the starting policy. Had the bf16 prepass been used as the reference for the NF4 policy, the step-0 margins of a 25-pair test subset would have had mean |margin| 0.451 (largest 1.554) and mean loss 0.6839 (`dpo-reference-check.txt`).

## Results

Held-out evaluation with the project's protocol: the converted GGUF adapter with `--lora` on the Q4_K_M base, the three held-out shards, 16 samples per task, the same sampler settings and seed, the same scoring (`exp/score.py`), pass@k with `exp/eval.py`. NF4 minus bf16 pass@1 is paired over the held-out tasks with the formula of `rl/report_numbers.py`. Pre-registered rule: a difference is called measurable only if it is larger than 2 standard errors; pass@8 is reported without a test. One seed per model.

| Model | NF4 pass@1 | bf16 pass@1 | Paired difference (SE) | Verdict | Tasks up / down / same | NF4 pass@8 | bf16 pass@8 |
|---|---|---|---|---|---|---|---|
| `b2-r1-nf4` (corrected B2) | 0.145 | 0.180 | -0.034 (0.011) | measurable | 2 / 14 / 24 | 0.285 | 0.385 |
| `dpo-r1-nf4` (DPO) | 0.131 | 0.141 | -0.009 (0.007) | no measurable difference | 4 / 7 / 29 | 0.272 | 0.285 |
| `naive-r1-nf4` (naive B2) | 0.180 | 0.122 | +0.058 (0.014) | measurable | 16 / 0 / 24 | 0.386 | 0.299 |

For context, not part of the comparison: the base model without an adapter has pass@1 0.127 and pass@8 0.256 on the same tasks (main results, `results/eval/base.jsonl`).

Sampler build (check added after the pre-registration): the main adapters (bf16 base) were evaluated on 9 December with an earlier build of the sampler, and the QLoRA adapters with the current one (built later that day; `sampler/sampler.cpp` changed in between). Rerunning the main adapters `b2-r1`, `dpo-r1`, `naive-r1` with the current build on held-out task T05-01 gave 16 of 16, 16 of 16, 16 of 16 completions identical to the stored evaluations, with identical log-probabilities, and the load check of each QLoRA adapter repeated its evaluation's completions (16 of 16, 16 of 16, 16 of 16). Sampling is seeded, and these reruns found no effect of the build change on the evaluation path (`replay/`).

Hash links checked for `b2-r1-nf4`, `dpo-r1-nf4`, `naive-r1-nf4`: the weights hash in `meta.json` equals the evaluated `adapter_model.safetensors`; the GGUF hash in the conversion record equals the evaluated GGUF, the `adapter_sha256` of every evaluation row and the GGUF of the C5 run; the scored rollouts equal their recorded hash.

Training logs at the last step (`adapters/<model>/train_log.csv`; the main counterpart on the bf16 base in brackets):

- `b2-r1-nf4` step 48: loss 0.2553 (0.254), kl 0.002354 (0.001848), clip_frac 0.02751 (0.02165), mean_w 0.9586 (0.9907), trunc_frac 0.02706 (0.009923)
- `dpo-r1-nf4` step 26: loss 0.6812 (0.6711), margin 0.02478 (0.04515), accuracy 0.6667 (0.6667)
- `naive-r1-nf4` step 48: loss 0.3067 (0.2711), kl 0.01415 (0.009723), clip_frac 0.272 (0.1782), mean_w 1 (1), trunc_frac 0 (0)

## Conversion and C5

Each adapter was converted with the project's LoRA route (`scripts/convert_adapter.sh`, `convert_lora_to_gguf.py`) and checked like the main adapters. C5 uses the same definition as for the main adapters: greedy outputs on 20 prompts of the GGUF adapter with `--lora` on the Q4_K_M base against the Hugging Face bf16 base with the adapter merged in bf16, with the agreement rate and both perplexities on a fixed sample. Exact GGUF tensors are not a C5 pass.

| Model | GGUF tensors equal to the trained ones | C5 identical outputs | Agreement rate | Top-1 agreement | Perplexity GGUF / HF | Main counterpart (bf16 base): identical, top-1 |
|---|---|---|---|---|---|---|
| `b2-r1-nf4` | 224 of 224, max abs diff 0.0 | 0 of 20 | 0.00 | 0.916 | 3.645 / 3.786 | 1 of 20, 0.914 |
| `dpo-r1-nf4` | 224 of 224, max abs diff 0.0 | 0 of 20 | 0.00 | 0.913 | 3.636 / 3.779 | 0 of 20, 0.910 |
| `naive-r1-nf4` | 224 of 224, max abs diff 0.0 | 1 of 20 | 0.05 | 0.916 | 3.680 / 3.786 | 0 of 20, 0.916 |

C5 requires near-identical greedy outputs; no QLoRA adapter has more than 1 of 20 identical outputs, so C5 is not met for any QLoRA adapter that was checked, as for the main adapters (report, C5). The tensor check shows that the conversion itself is exact.

## Compute

GPU time, from `gpu_budget.csv` (minutes rounded up per job, start-up included):

- job 820680: 4 min, completed: 3:11 incl. start-up
- job 820739: 3 min, completed: 212 tasks; 194584 tokens; 2:55 incl. start-up
- job 820740: 4 min, completed: rho check passed; 48 steps; 3:31 incl. start-up
- job 820741: 3 min, completed: 26 steps; 2:48 incl. start-up
- job 820742: 4 min, completed: 48 steps; 3:25 incl. start-up
- total for QLoRA: 18 min in 5 jobs, no failed job. The feasibility job 820680 (a short NF4 load, prepass and step-time test before this comparison) is counted but is not a result.
- laptop held-out evaluation of `b2-r1-nf4`: 35:08 over the three shards, peak memory 1.6 GB.
- laptop held-out evaluation of `dpo-r1-nf4`: 37:55 over the three shards, peak memory 1.6 GB.
- laptop held-out evaluation of `naive-r1-nf4`: 25:11 over the three shards, peak memory 1.6 GB.

## Limitations

- One run per model (seed 0) and 40 held-out tasks; the standard errors are of the paired task-level differences only.
- With one run per model, the measurable differences for corrected B2 and naive B2 cannot be attributed to a cause (for example, a different gradient path on the NF4 base, or run-to-run variation); this was not tested.
- Corrected and naive B2 are in opposite order on the two bases: pass@1 0.145 and 0.180 on NF4, against 0.180 and 0.122 on bf16. This comparison within each base was not pre-registered and is not tested here. With one run per model, neither order should be read as a general property of the two objectives, including the bf16 difference between them in the main report.
- The evaluation, like the main one, applies each adapter to the Q4_K_M base on the CPU. It measures the adapter as served by the sampler, not the NF4 model on the GPU.
- C5 is not met where it was run (see above). Its reference is the bf16 base with the adapter merged, as for the main adapters, not the NF4 base used in training.
- QLoRA is compared in round 1 only. Rounds 2 and 3 were not repeated from the QLoRA adapters, so this folder says nothing about later rounds.

## Files

- `preregistration.md`, `dpo-reference-check.txt`: the plan and the reference check made before training.
- `code/`: the code as run (see Setup). `smoke/smoke.log`: the CPU smoke.
- `cluster/`: `sacct` records, job logs and the SHA-256 of the files fetched from the cluster.
- `data/prepass-base-nf4.jsonl`: the NF4 prepass.
- `adapters/<model>/`: `adapter_config.json`, `meta.json` and `train_log.csv` of each adapter. The weights (`adapter_model.safetensors`) and the GGUF files are not in the repository, as for the main adapters; their SHA-256 are in `meta.json` (`weights_sha256`), `checks/conversion-<model>.txt` and `sha256-outside.txt`.
- `checks/`: adapter checks, conversion records, GGUF tensor comparison and the laptop log of each model.
- `c5/`: C5 results and logs. `eval/`: scored held-out rollouts, per-task counts, shard timings and validation. `qlora.csv`: the comparison table. `status.txt`: the time of each laptop stage.
- `sha256.txt`: SHA-256 of every file here (`sha256sum -c sha256.txt` in this folder). `sha256-outside.txt`: SHA-256 of the weights and GGUF files kept outside the repository, under the paths they have in the repository layout.

Absolute laptop folder names in the copied logs are shortened to paths relative to the repository; nothing else in the logs is changed.
