# Final Project plan: interfaces, ownership and schedule

LDLS Final Project, "Off-Policy RL with CPU Sampling and GPU Fine-Tuning". Due **Thu 10 Dec 2026, 23:59 IST**, 35 marks, with a viva. The specification is `kb/final-project.pdf` in the team kit, with its digest and analysis in `kb/final-project.md`. The background (lectures, lab kit, Bhaskera, risks) is in `kb/final-project-background.md`, and reuse of earlier work in `kb/final-project-reuse.md`.

This plan exists so that the three of us can build our parts separately and join them without surprises. **The interfaces in section 3 are frozen once all three agree.** Any change after that is announced to the other two and logged in section 8.

**Interfaces version: v1.2** (4 Dec 2026; changes in section 8). The order of work from today to submission: `team/WORKFLOW.md`. How we work day to day: `team/README.md`. How the parts are joined: `team/MERGE.md`. Final review and zip: `team/REVIEW.md`. Viva preparation: `team/VIVA.md`. Each member's tasks: `team/pinaksh.md`, `team/reehan.md`, `team/ishan.md`.

## 1. Locked decisions (3 Dec 2026)

| Item | Decision |
|---|---|
| Model family | Dense transformer: `meta-llama/Llama-3.2-1B-Instruct` (one pinned HF revision, recorded on day 1) |
| Environment | Campus text-to-SQL from the Lec27 lab kit: 212 train tasks, 40 held-out tasks, verifier `solutions/sql_env.py` |
| Inference lead | **Pinaksh Kumar** (MT25075) |
| RL lead | **Reehan Sarmah** (MT25036) |
| Experiments and analysis lead | **Ishan Kumar** (MT25069) |
| llama.cpp | Tag `b12286` (commit `77e2db8c`), CPU-only, the same build as Project 1 |
| Sampling settings (define µ) | T = 1.0, top_k = 0, top_p = 1.0, min_p = 0.0, no repetition penalty, G = 8 per training task, at most 384 new tokens |
| Training precision (4 Dec) | **bf16 LoRA**, not QLoRA, on `q,k,v,o,gate,up,down`. π_old and π_ref are then the bf16 model that B2 assumes, no bitsandbytes is needed, and the CPU dry run uses the same path. The spec allows "LoRA/QLoRA"; the report says why we chose LoRA. QLoRA is kept for the 3B bonus |
| Use of Bhaskera (4 Dec, open item 4) | Bhaskera's `build_model` loads the model and applies LoRA (with `fused_linear_ce: false`, `use_liger_kernel: false`, `attn_impl: sdpa`), and our own short loop applies the DPO and B2 losses. One shared loader in `rl/` is used by both `prepass.py` and `train.py`, so ρ = 1 at the first step. Jobs run in the course environment on PARAM Rudra. The report says plainly which parts of Bhaskera we use and why the loss loop is our own (it has no custom-loss hook) |
| Main GPU (4 Dec, open item 1) | PARAM Rudra (reservation `bhaskera`). Colab is the backup if the queue wait is over about 3 hours by Sat 5 noon |
| Windows laptops (4 Dec) | WSL with Python 3.12 for both the sampler and the training code, with the cluster's versions for training (torch 2.6, transformers 5.11, PEFT 0.22) |
| LoRA dropout (4 Dec) | **0** for every run (DPO, B2 and naive B2, both rounds), recorded in each adapter's `meta.json`. With dropout the training forward pass differs from the prepass, so ρ ≠ 1 at the first step (I3); one setting for all runs keeps the losses comparable |

## 2. Who owns what

Each member commits only in their own directories, from their own GitHub account, because Project 1's rule judged individual contributions by commit history. Shared files are edited by their owner, or by agreement.

| Directory | Owner | Contents | Spec parts and weight |
|---|---|---|---|
| `sampler/` | Pinaksh | C++ rollout driver (from the Project 0 driver, `examples/batched` style), naive baseline mode, A2 option, timing harness | Part A (20%) |
| `models/`, `scripts/convert_*.sh` | Pinaksh | HF download at a pinned revision, `convert_hf_to_gguf.py`, `llama-quantize Q4_K_M`, SHA-256 lock file; adapter to GGUF | Day-1 setup, C5 |
| `checks/` | Pinaksh | I1 template check, C1 (teacher-forced rescoring within 1e-3) and C5 (GGUF adapter vs merged HF model) | Part B checks |
| `tools/`, `fixtures/` | Pinaksh | `tools/validate.py` (checks files against I2–I8); shared test files | All interfaces |
| `rl/` | Reehan | `losses.py` (DPO and B2, about 150 lines), `prepass.py` (teacher-forced π_old and π_ref logprobs), `train.py` (bf16 LoRA runs), job scripts | Part B losses (25%, with the checks), Part C training (20%) |
| `rl/tests/` | Reehan | C2 toy bandit, C3 DPO reference (log 2; TRL within 1e-4), C4 on-policy limit, run as tests | Part B checks |
| `gpu_budget.csv` | Reehan | One row per GPU job: date, purpose, minutes, outcome, GPU type, job ID | Report and talk (15%) |
| `env/` | Ishan | The lab kit's environment files (copied unchanged) plus the verifier we use | Shared input |
| `exp/` | Ishan | Scoring (adds `rewards`), calibration (wraps `calibrate.py`), pair mining (extends `mine_pairs.py`), held-out evaluation with pass@1 and pass@8, ESS and log(π_old/µ) analysis | Part C evaluation, analysis (20%) |
| `plots/`, `report/`, `talk/` | Ishan (Pinaksh writes `report/sections/sampler.tex`, Reehan `report/sections/rl.tex`) | All required plots, the 4-page report and the 10-minute talk | Report and talk (15%) |
| `data/`, `results/` | The last stage that writes a file commits it: scored rollouts, pairs, calibration and evaluation (Ishan); prepass files (Reehan); timing, C1 and C5 results (Pinaksh) | Large files as SHA-256 only | Shared |
| `README.md` | Ishan (assembled from `sampler/README.md`, `rl/README.md`, `exp/README.md`; reviewed by Pinaksh) | Rerun instructions | Report and talk |
| `PLAN.md`, `team/` shared docs, `.gitignore`, `.gitattributes` | Pinaksh (integrator); changes agreed in the team chat | This plan and the team rules | Shared |

The full path table is in `team/README.md` section 2, and `team/owners.txt` holds it in machine-readable form for the git hooks, which refuse a commit that touches another member's path.

**Change of 6 Dec 2026 (night):** Pinaksh also does Ishan's work and commits in Ishan's paths: `env/`, `exp/`, `data/` (except Reehan's prepass files), `results/eval/`, `plots/`, `report/` (except `report/sections/rl.tex`), `talk/` and `README.md`. `team/owners.txt` lists these paths for the branch `pinaksh` as well. Reehan's part is unchanged. Ishan keeps his own commits and credit up to this date, and takes his paths back when he returns.

The marks are spread evenly: Part A plus C1 and C5 (Pinaksh); losses, C2–C4 and both training rounds (Reehan); evaluation, analysis, plots and the report (Ishan). Pinaksh reviews all three parts (`sampler/`, `rl/`, `env/` and `exp/`) before they are merged. Reading the other parts' pull requests also prepares everyone for viva questions outside their own part.

## 3. Frozen interfaces

All files are UTF-8 JSONL (one JSON object per line) unless stated. Logprobs are natural logarithms. Token IDs are the model's vocabulary IDs. Nobody re-tokenizes text: every stage uses the stored token IDs.

### I1. Prompt tokens

- The prompt is `render_prompt(task)` from the lab kit (system: `SYSTEM_PROMPT`; user: "Database schema: … Question: …"), passed through the model's chat template with the assistant header added.
- **Pin the template date.** The Llama 3.2 chat template writes "Today Date" into the system turn, filled from the current date when no `date_string` is given. If one stage runs on a different day, its prompt tokens differ. We fix `date_string = "26 Jul 2024"` (the template's own fallback) in HF, and pass the same rendered text to llama.cpp.
- Day-1 check (spec): the HF tokenizer and the GGUF give the **same token IDs** for the same rendered prompt. The sampler stores these IDs in `prompt_ids`, and the trainer uses them as stored.

### I2. Rollout file (sampler → everyone)

Path: `data/r{round}/rollouts.jsonl` (round 0, 1, 2), and `data/eval/{model}/rollouts.jsonl` for held-out evaluation. One row per task:

```json
{
  "task_id": "T06-02",
  "model": "llama-3.2-1b-instruct-Q4_K_M.gguf",
  "temperature": 1.0,
  "max_tokens": 384,
  "prompt_ids": [128000, 128006, "..."],
  "completions": ["Count the BTech students ... ```sql\nSELECT ...\n```", "... 8 strings"],
  "token_ids": [[791, 1797, "..."], "... 8 lists"],
  "behavior_logprobs": [[-0.41, -1.93, "..."], "... 8 lists, same lengths as token_ids"],
  "finish": ["stop", "length", "..."],
  "rewards": [1.0, 0.0, "... added by exp/score.py"],
  "sampler": {
    "model_file": "llama-3.2-1b-instruct-Q4_K_M.gguf", "model_sha256": "...",
    "hf_repo": "meta-llama/Llama-3.2-1B-Instruct", "hf_revision": "...",
    "quant": "Q4_K_M", "llama_cpp": "b12286",
    "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
    "G": 8, "max_tokens": 384, "round": 0, "seed": 12345,
    "adapter": null, "adapter_sha256": null, "prompt_variant": "base",
    "mode": "a1", "a2": null, "threads": 4, "host": "pinaksh-laptop", "git_commit": "..."
  }
}
```

Rules:
- `token_ids` holds completion tokens only. If the model samples an end-of-generation token (`<|eot_id|>` = 128009, or another EOG token), that token **is included**, with its logprob, because µ gave it a probability and the trainer must score it too. A completion cut at 384 tokens has `finish = "length"` and no stop token.
- `completions[i]` is the detokenized text of `token_ids[i]`, with the stop token removed. It is what the verifier sees.
- `behavior_logprobs[i][t] = log softmax(ℓ_t / T)[y_t]`, computed from the raw logits in double precision. The sampler draws y_t itself from that same distribution, with a seeded RNG (seed derived from round, task_id and i), so the logged µ is exactly the distribution that was sampled.
- `rewards` is filled by `exp/score.py` with the verifier. Until then the key is absent.
- `calibrate.py` and `mine_pairs.py` read only `task_id`, `model` and `completions`, so the extra keys do not break them.
- `adapter` names the adapter loaded with `--lora` (for example `b2-r1`), and `adapter_sha256` is the SHA-256 of that adapter GGUF; both are null for the base model. If the merge-and-requantize fallback (I5) is used, `model_file` and `model_sha256` describe the merged GGUF, `adapter` still names the adapter, and `adapter_sha256` is null. Every `model_sha256` and `adapter_sha256` must be listed in `models/models.lock` (I9).
- `prompt_variant` names the prompt. `base` is exactly I1. Any other prompt (a few-shot block added after calibration, or the A2 pruning option) gets a new name, logged in section 8. Within one variant, a task's `prompt_ids` are identical in every file. All training and evaluation files use one variant; A2 measurement files may use another.
- `git_commit` is the commit of our repository that the sampler was built from.
- **The path names the policy** for pilot and evaluation files: every row of `data/r1/pilot/{policy}.jsonl` and of `data/eval/{model}/…` must have `sampler.adapter` equal to that name (null for `base`). `tools/validate.py` checks this, so a `b2-r1` file copied under a `dpo-r1` name fails.
- **Shards.** `--shard k/N` takes the tasks at positions i = 0, 1, 2, … of the split, in the order of `env/lab/data/tasks.jsonl`, with i mod N = k − 1. Overnight runs use N = 3 (Pinaksh 1/3, Reehan 2/3, Ishan 3/3). Raw parts go to the drive as `data/r{n}/parts/shard-{k}.jsonl` and `data/eval/{model}/parts/shard-{k}.jsonl`. The joined file holds every task of its split exactly once (212 train or 40 held-out); `python tools/validate.py --split train` (or `heldout`) checks this, and `--split train --shard k/3` checks one part. The scorer `exp/score.py` takes the same `--split` and `--shard` options and expects exactly that task set, so full rounds, parts, the pilot (`--shard 1/7`) and the 3-task fixture all go through the same code. A file has G = 8 completions per task on the train split and G = 16 on the held-out split.
- **The 3-task fixture** `fixtures/rollouts_small.jsonl` is `--split train --shard k/71` with G = 8: for k = 1 that is T01-01, T09-02 and T18-03 (tiers 1, 2 and 3). k = 1 unless, once scored and mined, its tasks give no DPO pair (a pair needs a task with mixed rewards and must also pass the length filter); then use k = 2, 3, … until they give at least one pair, so that the M1 chain trains on at least one DPO pair and one mixed group. The k used is recorded in `fixtures/README.md`.
- `sampler.host` records the machine, and C1 is always checked on the machine that sampled.

### I3. Prepass files (RL lead → RL training and analysis)

Path: `data/r{s}/prepass-{policy}.jsonl`. Here `s` is the round of the rollout file that was scored (the scored `data/r{s}/rollouts.jsonl`), and `policy` is the policy that gave `old_logprobs`: `base`, or an adapter name such as `b2-r1`. One row per task of that rollout file, aligned with it:

```json
{
  "task_id": "T06-02",
  "old_logprobs": [["... per token, aligned with token_ids[i]"], "... 8 lists"],
  "ref_logprobs": [["..."], "... 8 lists"],
  "meta": {"policy": "b2-r1", "weights_sha256": "...", "rollouts": "data/r0/rollouts.jsonl", "rollouts_sha256": "...",
           "dtype": "bfloat16", "hf_revision": "...", "job_id": "..."}
}
```

- `old_logprobs` come from `policy`, teacher-forced from `prompt_ids + token_ids`, with the model loaded exactly as training loads it (so that ρ = 1 at the first step). `ref_logprobs` always come from the base model with the adapter disabled.
- `meta.weights_sha256` is the `weights_sha256` from that adapter's `meta.json` (null for `base`). `meta.rollouts_sha256` is the SHA-256 of the scored rollout file the prepass was computed from; `python tools/validate.py <prepass> --rollouts <rollouts>` fails if it does not match, so a prepass cannot be paired with the wrong rollouts.
- Every row has the same `meta`, and the `policy` in the file name equals `meta.policy`.
- If the GPU has no bf16 (a Colab T4), `dtype` records what was used, and the report says so.

The prepass files the plan needs:

| File | Rollouts scored | π_old (`old_logprobs`) | Used by |
|---|---|---|---|
| `data/r0/prepass-base.jsonl` (prepass 1) | round 0 | base (= π_ref, so one pass fills both) | `dpo-r1` (reference), `b2-r1`, `naive-r1` (KL term only, since it uses µ as π_old), Q1 |
| `data/r1/prepass-b2-r1.jsonl` | round 1 | `b2-r1` | `b2-r2` and `b2-r2-fresh` (fresh data); `dpo-r2` takes its base reference from the `ref_logprobs` column |
| `data/r0/prepass-b2-r1.jsonl` | round 0 | `b2-r1` | `b2-r2` (stale data, `w = min(π_old/µ_r0, C)`); Q2 (ESS) |
| `data/r1/prepass-dpo-r1.jsonl` | round 1 | `dpo-r1` | Only if `dpo-r2` uses the round-1 policy as its reference, or Q5 compares the two references |

DPO never uses π_old, so `dpo-r1` is scored only when it serves as a reference.

### I4. Pairs file (experiments lead → RL lead)

Path: `data/r{round}/pairs.jsonl`. Produced by the extended `mine_pairs.py` (length-matched, 2 pairs per task, maximum length ratio 1.5, seed 0). Each row keeps the lab's TRL fields (`prompt`, `chosen`, `rejected`) and adds:

```json
{"task_id": "T06-02", "chosen_idx": 3, "rejected_idx": 6}
```

The indices point into the rollout row, so training uses the stored `token_ids`. The lab version deduplicates completions by text; the extended version keeps the first index of each distinct text.

### I5. Adapter hand-off (RL lead → inference lead)

Path: `adapters/{name}/`, where name is one of `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2`, `b2-r2-fresh` (the staleness control, section 5) and later bonus or ablation names. It contains:
- the PEFT files `adapter_config.json` and `adapter_model.safetensors`;
- `train_log.csv` (I6);
- `meta.json` with these keys: `hf_revision` (base model revision), `round`, `loss` (`dpo`, `b2` or `naive_b2`), `hyperparameters` (every setting, including LoRA rank, alpha, targets, learning rate, β, ε, C, passes, and the DPO reference), `data` (a list of `{"path", "sha256"}` for every data file used), `gpu` (GPU type), `git_commit`, `weights_sha256` (of `adapter_model.safetensors`, which is shared through the drive, not committed).

The inference lead converts it with `convert_lora_to_gguf.py` to `adapters/{name}.gguf`, and loads it with `--lora` on the Q4_K_M base. If an adapter does not convert, the fallback is: merge, `convert_hf_to_gguf.py`, quantize again, and record which path was used. Either way, the resulting GGUF's SHA-256 goes into `models/models.lock` (I9) before anyone samples with it.

### I6. Training logs (RL lead → plots)

`adapters/{name}/train_log.csv`, one row per optimizer step:
- DPO: `step, loss, margin, accuracy, lr`
- B2 and naive B2: `step, loss, pg_loss, kl, clip_frac, mean_w, trunc_frac, lr`

`rl/train.py`, including `--dry-run`, stops with an error when a run has nothing to learn from (no pair for DPO; no task with mixed rewards for B2 and naive B2), and logs how many pairs or groups it used, so a run can never "pass" without an update.

### I7. Timing records (inference lead → plots)

`results/timing.csv`, one row per run: `mode` (naive, a1, a1+a2), `tasks`, `rollouts`, `wall_s`, `rollouts_per_hour`, `prefill_tokens_per_task`, `decode_tok_s`, `peak_rss_mb`, `threads`, `host`, `date`. Runs follow the Project 1 hygiene rules (charger in, performance mode, no swap, peak RSS under about 4.5 GB).

### I8. Evaluation records (experiments lead)

`results/eval/{model}.jsonl` (per task: `task_id`, `n` = 16, `c` = number correct), and `results/eval/summary.csv` with `model, pass@1, pass@8`, using the unbiased pass@k estimator. Seven rows, named exactly `base`, `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2` (the six models the spec requires) and `b2-r2-fresh` (the staleness control, labelled as a control in the report). Values are written with at least 3 decimals. Each `results/eval/{model}.jsonl` holds all 40 held-out tasks. `tools/validate.py results/eval/summary.csv` recomputes `c`, pass@1 and pass@8 from the scored `data/eval/{model}/rollouts.jsonl` and fails if the table or the per-task files disagree.

### I9. Model lock (inference lead → everyone)

`models/models.lock` lists every GGUF that any rollout file may use: the base Q4_K_M, each adapter GGUF, and any merged fallback GGUF. Its format is plain `sha256sum` output, one file per line (`<sha256>  <path>`, paths from the repository root). Names are fixed: the base is `models/llama-3.2-1b-instruct-Q4_K_M.gguf`, an adapter is `adapters/{name}.gguf`, and a merged fallback is `models/{name}-merged-Q4_K_M.gguf`. A rollout's `sampler.model_file` is the file name of its lock entry. `tools/validate.py --lock` checks each hash against the entry for its own name, so a file labelled `b2-r1` that carries the hash of `dpo-r1` fails. Pinaksh adds each adapter GGUF to the lock right after converting it. Before every sampling run, check the files you have with `sha256sum -c --ignore-missing models/models.lock`.

## 4. Working separately before the real data exists

Each lead can start on day 1 without waiting for the others:
- **Pinaksh:** needs only the model. First goal: the 3-task round-0 file in the I2 format (`--split train --shard k/71`, defined in I2), shared as `fixtures/rollouts_small.jsonl` by Fri 4 Dec. Until then, the others use `fixtures/synthetic_rollouts.jsonl` (already in the repository): 3 real train tasks, 8 completions each with real SQL text and `_expected_rewards`, but fake token IDs and logprobs.
- **Reehan:** C2 (toy bandit) and C4 (on-policy limit) need no data. C3 needs a tiny model on CPU and 8 fixture pairs. Losses and the prepass can be tested on the synthetic fixture. On PARAM Rudra nothing needs installing: Bhaskera and its environment are ready in the course folder (section 6), so the smoke test is the TA's 5-minute sample run.
- **Ishan:** scoring, calibration, pair mining, pass@k and all plotting scripts can be written and tested on the synthetic fixture and on hand-written completions for real tasks.

## 5. Critical path and schedule (3–10 Dec)

The spec plans 10 days; we have 8. The GPU queue fills near the deadline, so the first GPU job must run by Sat 5 Dec.

**Revised Sun 6 Dec.** The sampler missed M1 on Fri 4, so round 0 has not run. M1 moves to Sun 6, and the work after it moves by about one day. M4 and the submission do not move (section 8).

Merge checkpoints (`team/MERGE.md`): **M1 Sun 6 Dec 16:00**, **M2 Mon 7 Dec 18:00**, **M3 Tue 8 Dec 20:00**, **M4 Thu 10 Dec 14:00** (final, unchanged). The first dates were M1 Fri 4 20:00, M2 Sun 6 18:00 and M3 Mon 7 20:00. Sampling runs are split by shard: Pinaksh `--shard 1/3`, Reehan `2/3`, Ishan `3/3`. If a laptop cannot run its shard, Pinaksh runs it.

| Day | Pinaksh (inference) | Reehan (RL) | Ishan (experiments) |
|---|---|---|---|
| Thu 3 – Sat 5 (done) | Repository, team kit, plan v1.2; review and merge of `exp/` | DPO and B2 losses; checks C2–C4 on CPU; prepass and training dry runs; first GPU jobs on PARAM Rudra; M1 pull request | `env/`, verifier tests; scoring, calibration and pair-mining wrappers; pass@k; plots (merged on Fri 4) |
| Sun 6 | Build llama.cpp b12286; convert and quantize; chat-template token check (I1); A1 sampler with logprobs; check C1; `sampler/README.md`; share the fixture; `tools/chain_check.sh`; **M1 16:00** | Build and run the sampler from `sampler/README.md`; Colab backup check; Q5 proposal | Build and run the sampler from `sampler/README.md`; rerun the `exp` tests on the real fixture |
| Sun 6 evening | Round-0 rollouts, 212 train tasks × 8, split across the three laptops | | |
| Mon 7 | Adapter to GGUF (script tested first on a random CPU adapter); check C5; C1 with an adapter; pilots for `dpo-r1` and `b2-r1` on one laptop; naive mode; timing harness | Prepass 1; round 1: DPO, B2, naive B2 (CPU smoke test before each job) | Calibrate (retune if more than 60% of tasks have k = 0 or 8); mine pairs by 09:00; round-0 plots; Log(π_old/µ) histogram; truncation fraction (analysis Q1); score both pilots |
| Mon 7 evening | Round-1 rollouts from the chosen policy (after M2 18:00), split across the three laptops | | |
| Tue 8 | A2 build and measurements; timing rows for naive, A1 and A1 + A2; convert round-2 adapters; M3 load check; zip rehearsal | Training-curve checks; prepass 2 (`b2-r1` on round-1 and round-0 rollouts); round 2: iterative DPO, B2 with fresh plus reweighted stale data, and the fresh-only B2 control | Score round 1 and mine pairs by 09:00; ESS of stale data (Q2); DPO vs PG data efficiency (Q3) |
| Tue 8 night | Held-out evaluation, 7 models (6 required + `b2-r2-fresh`) × 40 tasks × 16 samples, split across the three laptops (after M3 20:00) | | |
| Wed 9 | Architecture question (Q4) from Part A data; report sections: sampler and checks | Own ablation (Q5), within the GPU reserve; report sections: losses, checks and training | Score the evaluation; pass@1 and pass@8 table; all required plots; report assembly; slides; README rerun test from a clean copy |
| Thu 10 | Final checks; M4 at 14:00; internal freeze at 20:00; submit before 23:00. Viva preparation for all three. | | |

Bonus items (third round, KTO, 3B QLoRA, asynchronous loop) are attempted only after the main path is done, and never at its expense.

### Rules for the critical path (v1.2)

**Choosing the round-1 sampling policy (Mon 7, before M2).** The spec asks for round-1 rollouts "from the better of DPO and B2". Pilot: `dpo-r1` and `b2-r1` each sample the train tasks of `--shard 1/7` (31 tasks × 8, the same settings and prompt) on Pinaksh's laptop, so that for every task the two models share the seeds and the arithmetic; the files are `data/r1/pilot/dpo-r1.jsonl` and `data/r1/pilot/b2-r1.jsonl`. Each must pass `tools/validate.py --lock models/models.lock --split train --shard 1/7 --policy {name}` before Ishan scores both (`exp/score.py --split train --shard 1/7`). The higher mean reward wins. A difference below 0.02 counts as a tie and goes to `b2-r1`, so that B2-r2, our main method, trains on fresh data from its own policy. The held-out split is never used for this choice. The two means and the choice go into section 8.

**Staleness control for Q2.** `b2-r2-fresh` is B2 from the same `b2-r1` start, with the same settings, on fresh round-1 data only, and it runs **exactly as many optimizer steps as `b2-r2`** (same batch size; it goes through the fresh data more than once to reach that count). Otherwise `b2-r2`, with about twice the data, would get about twice the updates, and a difference could come from more training rather than from the stale data. Set against `b2-r2` (fresh plus reweighted stale data), it answers the spec's question "does adding stale data in round 2 help or hurt?". Both runs report their step counts, which must be equal. It costs about 20 GPU minutes on Tue 8 and one more evaluation model on Tue 8 night. It does not replace Q5, our own ablation (open item 8).

**Gates at the merge checkpoints** (`team/MERGE.md`). M1: the whole CPU chain runs on the real 3-task fixture, from sampler output to the training dry run, with `tools/validate.py` between every step and at least one update for each loss. M2: the round-1 policy is chosen by the rule above. M3: every laptop loads and generates with all seven evaluation models before the overnight run, and the submission zip is built once as a rehearsal. M4: the final checks run on the unzipped archive of the reviewed commit (`team/REVIEW.md`).

## 6. GPU rules we follow on any GPU

- One GPU per job, at most 40 minutes per job, and no job before its CPU smoke test (same script, 2 batches, tiny model or `--dry-run`) has passed.
- Every job, including failed ones, gets a row in `gpu_budget.csv`.
- The GPU never samples. Logprobs come only from teacher-forced passes.
- PARAM Rudra: work only inside `/scratch/ldls-iiitd/ldls2026/<team folder>`, and keep only the minimum data there (the professor's rule of 30 Nov).

**PARAM Rudra set-up (TA guide "Fine-tuning LLMs with Bhaskera", posted on Classroom 4 Dec).**
- Login: `ssh -p 4422 ldls-iiitd@paramrudra.iuac.res.in`. Nothing to install: run `source /scratch/ldls-iiitd/ldls2026/master/env.sh` in every new terminal. Templates are in `master/templates/` (`config.yaml`, `infer.py`); all options in `master/Bhaskera/configs/reference.yaml`.
- Versions: PyTorch 2.6 (CUDA 12.4), transformers 5.11, PEFT 0.22; no flash-attn or vLLM, so `attn_impl: sdpa`. Our training and prepass code must run with these versions.
- Compute nodes may have no internet. Download the model once on the login node, into our team folder: `export HF_TOKEN=<token>` in the shell (never in a file), then `hf download meta-llama/Llama-3.2-1B-Instruct`.
- Submit: `sbatch --gres=gpu:1 --time=00:40:00 /scratch/ldls-iiitd/ldls2026/master/Bhaskera/scripts/submit.sh --config config.yaml`. The defaults are 2 A100 80 GB GPUs and 4 hours, so always pass the two flags. Partition `gpu`, reservation `bhaskera` (valid until 27 Dec). Monitor with `squeue -u $USER` and `tail -f bhaskera_<jobid>.out`; quick GPU tests with `srun -p gpu --reservation=bhaskera --gres=gpu:1 -t 00:10:00 …`. Never run GPU work on the login node.
- Bhaskera's configured trainer does supervised fine-tuning only (data in `alpaca`, `chatml` or `sharegpt` format, cross-entropy loss), and its `runs/<name>/hf_final/` holds the model with the LoRA **merged in**. Our losses and our adapter interface (I5, unmerged PEFT files) therefore need our own training step (section 1, "Use of Bhaskera").
- The login `ldls-iiitd` is shared by all teams, so its home folder and default caches are visible to everyone. In every job and shell, point `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR` and `TMPDIR` inside our team folder, and type `HF_TOKEN` with `read -s`. Check what `master/env.sh` sets before downloading. Confirm the team folder's name with the TAs before creating it.

## 7. Open items (none assumed; each has an owner and a date)

| # | Item | Owner | Decide by |
|---|---|---|---|
| 1 | Main GPU and backup | Decided 4 Dec: PARAM Rudra, Colab as backup (section 1) | Done |
| 2 | ~~Approved Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct`~~ **Closed 6 Dec:** all three are approved | Each member requests; Pinaksh confirms all three are approved | Done |
| 3 | The Lec27 `train/` folder (`common.py`, `dpo_sql.py`, `sample_rollouts.py`), cited by the spec but missing from `lab.zip`. Until it arrives we use our own pass@k and TRL's default sigmoid DPO (briefs) | Pinaksh asks the professor | Ask Fri 4 |
| 4 | How the losses use Bhaskera | Decided 4 Dec: Bhaskera's model loading and LoRA set-up with our own loss loop (section 1) | Done |
| 5 | Viva date and format, submission format (team repository and/or individual zips, contribution video), report and slide templates | Pinaksh asks the professor or watches Classroom | Tue 8, M3 (the zip rehearsal needs it) |
| 6 | ~~Code style for this project~~ **Closed 6 Dec:** simple names, plain functions, one short header comment per file, no docstrings, a smoke test for every script (the style `rl/` and `exp/` already use) | All three; Pinaksh records it here | Closed Sun 6 |
| 7 | The A2 option (grammar, pruning or prompt-lookup speculative decoding) | Pinaksh proposes, team agrees | Mon 7, M2 |
| 8 | Q5, our own ablation: one of β, ε, C, std normalisation of A (Dr. GRPO), LoRA targets or rank, or the round-2 DPO reference | Reehan proposes, team agrees | Mon 7, M2 (the run is on Wed 9) |

A short email to the professor, who invited direct questions, could settle items 3 and 5 at once.

## 8. Change log

| Date | Change | By |
|---|---|---|
| 3 Dec 2026 | Plan written; family, environment and roles locked | Team |
| 3 Dec 2026 | Interfaces v1.0. Team rules, briefs, merge and review procedures added under `team/`; path ownership refined (the last writer commits a data file; `README.md` to Ishan; report section files); `fixtures/synthetic_rollouts.jsonl` and `tools/validate.py` added; merge checkpoints M1–M4 and round shards fixed | Pinaksh |
| 4 Dec 2026 | Interfaces v1.1, after a review of the plan. I2: sampler block adds `adapter_sha256`, `prompt_variant`, `git_commit`; exact shard rule and part paths. I3: one prepass file per scored rollout file and policy (`data/r{s}/prepass-{policy}.jsonl`), meta adds `weights_sha256`, `rollouts`, `rollouts_sha256` (replacing `adapter` and `round`); table of the four prepass files. I5/I8: staleness control `b2-r2-fresh`, seven evaluation rows. New I9: `models/models.lock` lists every GGUF. Section 5: round-1 policy pilot rule, staleness control, gates at M1–M4. Section 7: owner and date for every open item; Q5 added as item 8. `tools/validate.py` checks the new keys, shard coverage, the lock, prepass-to-rollout hashes and adapter data hashes | Pinaksh |
| 4 Dec 2026 | Interfaces v1.2, after a second review. The scorer takes `--split`/`--shard` like the validator (the M1 fixture and the pilot are no longer rejected); the 3-task fixture is defined as `--split train --shard k/71`; `train.py` fails when it has nothing to learn from; G = 8 on train and 16 on held-out; lock entries have fixed names and each hash is checked against its own name; a prepass's `weights_sha256` must match its adapter's `meta.json`; pilot and evaluation paths must name the policy in `sampler.adapter`; the M1 fixture must give at least one DPO pair; the summary has exactly the seven model names and is recomputed from the scored evaluation rollouts; `b2-r2-fresh` runs the same number of optimizer steps as `b2-r2`. `team/WORKFLOW.md` added (the order of work on one page); code-style decision moved to the kickoff call | Pinaksh |
| 4 Dec 2026 | PARAM Rudra set-up from the TA's Bhaskera guide (section 6): course environment, versions, model download, job flags, merged output. Open items 1 and 4 and Reehan's Thu 3 tasks updated to match. Interfaces unchanged (v1.2) | Pinaksh |
| 4 Dec 2026 | Review roles: Pinaksh reviews all three parts' pull requests before merging (previously each part had one other member as reviewer). Interfaces unchanged (v1.2) | Pinaksh |
| 4 Dec 2026 | Decisions recorded in section 1: bf16 LoRA instead of QLoRA; Bhaskera's model loading with our own loss loop and one shared loader (open item 4 closed); PARAM Rudra as main GPU with Colab as backup (open item 1 closed); WSL with Python 3.12 on Windows laptops. Section 6 adds cache paths on the shared login. Interfaces unchanged (v1.2) | Pinaksh |
| 4 Dec 2026 | Decision recorded in section 1: LoRA dropout 0 for every run, so that ρ = 1 at the first step (I3). Interfaces unchanged (v1.2) | Pinaksh |
| 6 Dec 2026 | Schedule revised, because the sampler missed M1 on Fri 4: M1 Sun 6 16:00, M2 Mon 7 18:00, M3 Tue 8 20:00; M4 (Thu 10 14:00) and the submission unchanged. Section 5 (table and rules), the dates of open items 2, 5, 7 and 8, the checkpoint table in `team/MERGE.md`, the day table in `team/WORKFLOW.md` and the due times in `team/README.md` section 4 moved to match. Interfaces unchanged (v1.2) | Pinaksh |
| 6 Dec 2026 | Code style decided (open item 6 closed): simple names, plain functions, one short header comment per file, no docstrings, a smoke test for every script. Existing code in `rl/` and `exp/` already follows it. Interfaces unchanged (v1.2) | Pinaksh |
| 6 Dec 2026 | Prompt variant `fewshot` tried and **not adopted**: round 0, training and evaluation stay on `base` (I2). It adds three hand-written examples after the schema (`sampler/render_prompts.py --variant fewshot`). On train shard 1/7 (31 tasks × 8, same seeds as round 0), 29 tasks had k = 0 and 3 of 248 answers were correct. On the same 31 tasks in the base round-0 rollouts, tasks with k = 0 rose from 17 to 29, correct answers fell from 28/248 to 3/248, answers cut at 384 tokens rose from 6 to 32, and answers that a text pattern flags as holding more than one SQL statement rose from 4/248 to 93/248 (the verifier grades only the last complete SQL block) (`sampler/fewshot-pilot.json`; rollouts in `data/r0/pilot/` on the drive). Disclosure: the held-out questions were read while the examples were written, to keep their years out; no held-out question or SQL was copied, and no result uses this variant. Later prompt choices use the train split and the schema only. Interfaces unchanged (v1.2) | Pinaksh |
| 6 Dec 2026 | Checks added for I2, after a review: the sampler takes the adapter name from the weights it loads (the `--lora` file, or a merged `{name}-merged-Q4_K_M.gguf`) and stops if `--adapter` names anything else, so the base model can no longer be labelled as an adapter. `tools/validate.py` checks the same rule from `sampler.model_file`, requires `sampler.a2` to be set exactly in `a1+a2` mode, adds `mode` and `a2` to the fields that must match within a file, and fails when the rollout files given in one call use more than one `prompt_variant` or `mode` (the M4 gate in `team/REVIEW.md` runs it that way; A2 and naive measurement files are checked in their own call). After a second review: the sampler checks the prompts against the task list (`--tasks`, default `env/lab/data/tasks.jsonl`: the same task IDs in the same order in each split, and each prompt holds its task's question), so a changed task list is never sampled with stale prompts; `tools/validate.py --policy NAME` checks the policy of every row; both round-1 pilots run on one laptop (section 5). Interfaces unchanged (v1.2) | Pinaksh |
| 6 Dec 2026 | Pinaksh takes over Ishan's work from 6 Dec (night) (section 2, `team/owners.txt`, `team/README.md` section 2). Round-0 retune decided: the base prompt and the original round-0 baseline are kept (130/212 tasks with k = 0, 82 mixed tasks, 84 pairs); one batch only replaces 16 all-wrong train tasks with easier ones under new task IDs, chosen before sampling (`exp/retune_tasks.py`): dropped T18-09/10, T21-08/09/10, T22-08/09/10, T24-08/09, T26-08/09/10, T27-08/09/10 (all after train position 142, so the fixture stays `--shard 1/71`); added T04-11 to T04-14 and T11-11 to T11-14 (single-table), T12-11 to T12-14 and T13-11 to T13-14 (one join), from the lab's templates and filters with seed 20261206, appended at the end of the train order; every train template family kept; the 40 held-out rows byte-identical; I1 passes on all 252 prompts; only the 16 new tasks are sampled (G = 8, base settings); no second retune. Interfaces unchanged (v1.2) | Pinaksh |
| 7 Dec 2026 | Round 0 after the retune (`42d40aa`): the 16 new tasks were sampled on CPU with the round-0 settings (seed 12345, 128 answers, `data/r0/parts/retune-new.jsonl`, `5e62b8562624`) and joined with the 196 kept rows (prompt IDs checked). The kept rows score exactly as before. Official `data/r0/rollouts.jsonl` (`a5046c4817b8`, 212 tasks, validated): 117/212 tasks all wrong (55%, under the 60% rule; target was 127 or fewer), 95 mixed, 0 all right, mean reward 0.136; 13 of the 16 new tasks are mixed. `data/r0/pairs.jsonl` (`849a0f41ca52`): 99 pairs from 73 tasks (was 84). Shared prompt prefix still 570 tokens. `exp/calibrate.sh` now passes the task list | Pinaksh |
| 10 Dec 2026 | Bonus, a third DPO round: `dpo-r2` samples round 2 and `dpo-r3` is trained from `dpo-r2` with the base reference and the round-2 DPO settings. Its single comparison (paired held-out pass@1 and pass@8, `dpo-r3` minus `dpo-r2`) and decision rule were fixed in `results/bonus/preregistration.md` before any round-3 result. Main results unchanged | Pinaksh |
| 11 Dec 2026 | Separate QLoRA comparison, after the main results: the three round-1 runs trained again on an NF4 base with the same data, settings and seed and a new NF4 prepass, under a plan fixed in advance (`results/qlora/`). It is reported separately; section 1 (bf16 LoRA) and every main result stay as they are | Pinaksh |
