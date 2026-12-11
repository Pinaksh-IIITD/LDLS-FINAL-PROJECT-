# Off-Policy RL with CPU Sampling and GPU Fine-Tuning

LDLS Final Project, IIIT-Delhi, Monsoon 2026. Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishan Kumar (MT25069).

- Recorded talk (video): https://drive.google.com/file/d/1Eqe1YNbL0cqnBOx7gB6J1gSP8ZqgiU5R/view?usp=sharing
- GitHub repository: https://github.com/Pinaksh-IIITD/LDLS-FINAL-PROJECT-
- For the TAs: [Quick start](#quick-start-for-the-tas) and [Team and contributions](#team-and-contributions)

We train `meta-llama/Llama-3.2-1B-Instruct` on the campus text-to-SQL environment of the Lecture 27 lab in two off-policy rounds. Rollouts are sampled on laptop CPUs by our own C++ sampler on llama.cpp (our Q4_K_M conversion of the model, the behaviour policy µ), scored by the lab's execution-match verifier, and used for LoRA training on one GPU with two losses we implemented ourselves: DPO and an importance-weighted clipped policy gradient (B2). Each adapter goes back to GGUF and samples the next round. The report is `report/main.tex` and the talk is `talk/talk.tex`; every number in them is generated from the files in this repository.

## Quick start for the TAs

Run every command from the repository root on a Linux laptop (Ubuntu, or WSL on Windows). Only the prepass and training steps need a GPU. The scored rollouts, prepass files, pairs, held-out rollouts, adapter records and result files are committed, so steps 1 to 3 check the results without sampling or training again.

1. Install the build tools (`sampler/README.md` section 1) and create the Python environment (`rl/README.md`, "Set-up on a laptop"). Then build the sampler and the model, and check the model hashes:
   ```bash
   scripts/build_llamacpp.sh        # llama.cpp at tag b12286 and build/bin/sampler
   scripts/make_model.sh            # Q4_K_M GGUF; needs access to meta-llama/Llama-3.2-1B-Instruct on Hugging Face
   sha256sum -c --ignore-missing models/models.lock
   ```
2. Run the tests: the sampler, checks I1, C1 and C5, the scoring replay and the validator; then scoring, pairs, plots and checks C2, C3 and C4:
   ```bash
   python -m pytest sampler/tests checks/tests scripts/tests tools/tests
   python -m pytest exp rl/tests
   ```
3. Recompute the held-out results and the report numbers from the committed files, and compare them with the committed results (`git diff --stat`):
   ```bash
   python exp/eval.py               # results/eval/<model>.jsonl and summary.csv
   python exp/plots.py              # plots/*.png and plots/numbers.json
   python exp/report_numbers.py; python sampler/report_numbers.py; python rl/report_numbers.py
   ```
4. To run the whole pipeline again (sampling on the CPU, prepass and training on one A100 on PARAM Rudra, conversion, C5, evaluation, the bonus round and the QLoRA comparison), follow [Rerun everything](#rerun-everything), steps 1 to 10. The trained adapter weights are not in git; each `adapters/*/meta.json` holds their SHA-256, and steps 3 and 5 train them again.

## Team and contributions

Parts follow the team plan (`team/README.md` section 2 on GitHub). Who ran each step is recorded in `team/progress/` on GitHub, in the data and result files, and in the git history.

- **Pinaksh Kumar (MT25075), inference lead and integrator:** the CPU sampler (A1 shared-prefix reuse, the naive baseline, the A2 grammar option) and its timing and roofline measurements; model download, conversion and quantization, and the adapter conversion (`models/`, `scripts/`); checks I1, C1 and C5; the validator and test fixtures (`tools/`, `fixtures/`); integration of the repository; the records of the bonus third round and of the separate QLoRA comparison (`results/bonus/`, `results/qlora/`). From 6 Dec (night) he also held Ishan's paths.
- **Reehan Sarmah (MT25036), RL lead:** the DPO and B2 losses, the prepasses, GPU training and the job scripts (`rl/`); checks C2, C3 and C4 (`rl/tests/`); the adapter records and `gpu_budget.csv`; the RL diagnostics.
- **Ishan Kumar (MT25069), experiments and analysis lead:** scoring, calibration, pair mining and evaluation (`exp/`, `env/`); the scored data and the evaluation results (`data/`, `results/eval/`); the analysis, plots, report assembly and slides.

## Repository layout

| Folder | What it holds | Details |
|---|---|---|
| `sampler/` | The CPU sampler (A1 shared-prefix reuse, the naive baseline, A2 grammar), its tests, the timing and A2 summaries | `sampler/README.md` |
| `models/` | `models.lock` (SHA-256 of every model and adapter GGUF), `conversions.csv`, how the GGUF files were made | `models/README.md` |
| `scripts/` | Build of llama.cpp, model and adapter conversion, the timing harness; the bonus scripts in `scripts/bonus/` | `sampler/README.md`, `results/bonus/README.md` |
| `checks/` | I1 (chat template), C1 (rescoring), C5 (adapter round trip), scoring replay | `sampler/README.md` sections 4 and 5; `checks/replay/README.md` |
| `rl/` | The DPO and B2 losses, checks C2–C4, the prepass, training and the GPU job script | `rl/README.md` |
| `env/lab/` | The Lecture 27 lab kit (environment, verifier, tasks) | `env/lab/README.md` |
| `exp/` | Scoring, calibration, pair mining, evaluation, plots and the report numbers | `exp/README.md` |
| `tools/` | `validate.py`, the format checks for every data and result file | [File formats](#file-formats) below (the formats it checks) |
| `data/` | Rollouts, prepass files and pairs of each round, held-out rollouts of every model | [File formats](#file-formats) below |
| `adapters/` | The trained LoRA adapters (PEFT files, `meta.json`, `train_log.csv`) | `rl/README.md` |
| `results/` | C1, C5, timing, A2 and evaluation results; the records of the bonus round in `results/bonus/`; the separate QLoRA comparison in `results/qlora/` | the folder READMEs above, `results/bonus/README.md`, `results/qlora/README.md` |
| `plots/`, `report/`, `talk/` | The plots, the report and the slides, kept on the shared drive (not in git) | section 8 below |
| `gpu_budget.csv` | One row per GPU job: date, purpose, minutes, outcome | `rl/README.md` |

Files over 20 MB are not in git: the Hugging Face checkpoint, the GGUF models and the adapters (PEFT weights and GGUF files). Their SHA-256 hashes are in this repository:

| Files | SHA-256 |
|---|---|
| `models/llama-3.2-1b-instruct-Q4_K_M.gguf` and the adapter GGUFs `adapters/{name}.gguf` | `models/models.lock` |
| The PEFT weights `adapters/{name}/adapter_model.safetensors` | `weights_sha256` in `adapters/{name}/meta.json` |
| The Hugging Face checkpoint `models/hf/model.safetensors` | `models/README.md` |
| `models/llama-3.2-1b-instruct-f16.gguf`, made by `scripts/make_model.sh` on the way to Q4_K_M | `6d5fabaa4d1cc2fa1c09847a85070c04f405ad9db9d5ef87758b01416a0051df` |

The raw rollout parts (`data/**/parts/`) are not in git either: they are the unscored shards that `exp/score.py` joins and scores into each `rollouts.jsonl`, which is in git. The GGUF models, the adapters and the raw parts are in the team's shared drive folder `LDLS-Final-Data/`, which mirrors the repository paths; `scripts/make_model.sh` downloads the Hugging Face checkpoint. The report, the slides and the plots are not in git either: `report/`, `talk/`, `plots/` and the number files they read (`sampler/numbers.*`, `exp/numbers.*`, `rl/numbers.*`) are in the same folder, with the built `report/main.pdf` and `talk/talk.pdf`.

## Rerun everything

Run every command from the repository root. The CPU steps were run on Linux laptops (Ubuntu, or WSL on Windows) with 4 threads; each step's README gives the details, the time it takes and the checks to run before the next step.

Before step 1, install the build tools as in `sampler/README.md` section 1 and create the Python environment as in `rl/README.md` ("Set-up on a laptop"); every `python` command below runs in that environment. The sampler does not create folders, so make each `parts/` folder before sampling into it, as the commands below do. Files that are not in git (listed above) come from `LDLS-Final-Data/` or from the step that makes them; step 8 names the ones the report numbers need.

### 1. Build and models (CPU)

```bash
scripts/build_llamacpp.sh                     # llama.cpp at tag b12286 and build/bin/sampler (sampler/README.md section 1)
scripts/make_model.sh                         # HF checkpoint -> f16 GGUF -> Q4_K_M GGUF (models/README.md); needs model access on Hugging Face
sha256sum -c --ignore-missing models/models.lock
python -m pytest sampler/tests checks/tests scripts/tests tools/tests   # sampler, I1, C1, C5, scoring replay, validator, provenance
python -m pytest exp rl/tests                                          # scoring, pairs, plots; C2, C3 and C4
```

### 2. Round 0 (CPU): sample, score, calibrate, mine pairs

```bash
mkdir -p data/r0/parts
build/bin/sampler --split train --shard 1/3 --n 8 --round 0 --threads 4 --out data/r0/parts/shard-1.jsonl   # and shards 2/3, 3/3
python exp/score.py data/r0/parts/shard-*.jsonl --split train --out data/r0/rollouts.jsonl
python tools/validate.py data/r0/rollouts.jsonl --lock models/models.lock --split train
sh exp/calibrate.sh data/r0/rollouts.jsonl data/r0/calibration
python exp/mine_pairs.py data/r0/rollouts.jsonl --out data/r0/pairs.jsonl
checks/c1_rescore/run_c1.sh data/r0/parts/shard-1.jsonl r0-shard-1      # C1, on the laptop that sampled the file
```

Round 0 left more than 60% of the train tasks without a correct completion, so a batch of all-wrong tasks was replaced once by easier tasks from the lab's own templates (`exp/retune_tasks.py`, `exp/README.md`); only the new tasks were sampled again.

### 3. Round 1 (GPU): prepass and three runs

On PARAM Rudra, each job on one GPU for at most 40 minutes, after a CPU smoke test, with a row in `gpu_budget.csv` (`rl/README.md`, "Real runs"):

```bash
sbatch rl/job.sh rl/prepass.py --rollouts data/r0/rollouts.jsonl
sbatch rl/job.sh rl/train.py --loss dpo --round 1 --out adapters/dpo-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl --pairs data/r0/pairs.jsonl
sbatch rl/job.sh rl/train.py --loss b2 --round 1 --out adapters/b2-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl
sbatch rl/job.sh rl/train.py --loss naive_b2 --round 1 --out adapters/naive-r1 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base.jsonl
```

### 4. Back to the CPU: adapters to GGUF and check C5

```bash
PY=python scripts/convert_adapter.sh b2-r1             # adapters/b2-r1.gguf (LoRA route); the same for every adapter
python checks/c5_roundtrip/c5.py b2-r1 --with-base     # results/c5/b2-r1.merged-bf16.json
python checks/c5_roundtrip/gguf_tensors.py dpo-r1 b2-r1 naive-r1
```

### 5. Round 1 sampling (CPU) and round 2 (GPU)

```bash
mkdir -p data/r1/parts
build/bin/sampler --split train --shard 1/3 --n 8 --round 1 --lora adapters/b2-r1.gguf --out data/r1/parts/shard-1.jsonl   # and 2/3, 3/3
python exp/score.py data/r1/parts/shard-*.jsonl --split train --out data/r1/rollouts.jsonl
python exp/mine_pairs.py data/r1/rollouts.jsonl --out data/r1/pairs.jsonl
```

Then prepass 2 and the round-2 runs `dpo-r2`, `b2-r2`, the control `b2-r2-fresh` and the ablation `b2-r2-c5` with the arguments in the table of `rl/README.md`, and the C5 check of each new adapter as in step 4.

### 6. Held-out evaluation (CPU)

```bash
mkdir -p data/eval/dpo-r1/parts                     # one folder per model
build/bin/sampler --split heldout --shard 1/3 --n 16 --lora adapters/dpo-r1.gguf --out data/eval/dpo-r1/parts/shard-1.jsonl   # every model and shard; no --lora for the base
python exp/score.py data/eval/dpo-r1/parts/shard-*.jsonl --split heldout --out data/eval/dpo-r1/rollouts.jsonl
python exp/eval.py                                     # results/eval/<model>.jsonl and summary.csv
python tools/provenance.py                             # results/eval/provenance.md: code, data, jobs and hashes of every policy
```

### 7. Sampler measurements and A2 (CPU)

```bash
scripts/timing.sh naive 2/15; scripts/timing.sh a1 2/15; scripts/timing.sh a1+a2 2/15     # rows of results/timing.csv; run on the charger, in performance mode, with swap off (the recorded runs had swap on; `scripts/timing_rerun.sh SUFFIX --strict` repeats all three modes into new files, with the system swap counters recorded, and starts only while the charger is in, swap is off and every CPU uses the performance governor; the 10 Dec rerun, suffix `10dec`, ran before `--strict` existed, with swap on: see the report)
```

`sampler/README.md` section 8 describes the A2 grammar and the A2 summary (`sampler/a2_summary.py`, `results/sampler/a2-summary.json`); `sampler/timing_summary.py` writes the per-run details in `results/sampler/timing-runs.json`.

### 8. Plots, report and talk

The sources of the report and the talk are in `LDLS-Final-Data/report/` and `talk/` on the shared drive. Copy both folders into the checkout; the commands below write `plots/` and the number files, then build the two PDFs. The number scripts also read three files that are not in git; copy them from `LDLS-Final-Data/` to the same paths first: `data/r0/parts/retune-new.jsonl` (the retune tasks), `adapters/b2-r1/adapter_model.safetensors` and `models/hf/model.safetensors` (the LoRA and base parameter counts).

```bash
python exp/plots.py                  # plots/*.png and plots/numbers.json
python exp/report_numbers.py         # exp/numbers.tex
python sampler/report_numbers.py     # sampler/numbers.tex
python rl/report_numbers.py          # rl/numbers.tex
cd report && pdflatex main.tex && pdflatex main.tex && cd ..
cd talk && pdflatex talk.tex && cd ..
```

Each numbers script names any key whose input file is missing, and LaTeX stops at such a key, so a report built from incomplete files cannot show a stale number.

### 9. Bonus: a third DPO round

`dpo-r2` samples the train split, and `dpo-r3` trains from `dpo-r2` on the pairs mined from those samples. `results/bonus/README.md` gives the design, the checks before each stage, the comparison fixed in advance (`results/bonus/preregistration.md`) and the records of every stage; `scripts/bonus/` holds the scripts that ran it.

```bash
C1_DIR=results/bonus/gate/c1 scripts/bonus/bonus-sample.sh   # CPU: dpo-r2 samples the train split; data/r2/rollouts.jsonl, pairs.jsonl,
    # the audit, and C1 on shard 1 (without C1_DIR, C1 writes to results/c1/, whose files feed the main report)
# GPU, after the CPU smoke test (scripts/bonus/bonus-smoke-r3.sh), with data/r2/ on the cluster:
sbatch rl/job.sh rl/prepass.py --policy dpo-r2 --adapter adapters/dpo-r2 --rollouts data/r2/rollouts.jsonl
sbatch --dependency=afterok:PREPASS_JOB rl/job.sh rl/train.py --loss dpo --round 3 --init-adapter adapters/dpo-r2 --out adapters/dpo-r3 \
    --rollouts data/r2/rollouts.jsonl --prepass data/r2/prepass-dpo-r2.jsonl --pairs data/r2/pairs.jsonl
# CPU, with adapters/dpo-r3/ copied back:
PY=python scripts/convert_adapter.sh dpo-r3
scripts/bonus/bonus-eval-r3.sh       # held-out evaluation; results/eval/dpo-r3.jsonl and results/eval/bonus.csv
python exp/plots.py                  # plots/bonus_rounds.png: held-out pass@1 and pass@8 against round
python scripts/bonus/bonus_rounds.py # results/bonus/rounds.csv: the DPO rounds side by side
```

### 10. Separate comparison: QLoRA in round 1

On 11 Dec, after the main results, the three round-1 runs were trained again on a 4-bit NF4 base (QLoRA) with the same data, settings and seed and a new NF4 prepass. `results/qlora/README.md` gives the setup, the plan fixed in advance (`results/qlora/preregistration.md`), the checks, the code and commands as run (`results/qlora/code/`), the conversion, C5 and the held-out results (`results/qlora/qlora.csv`). No main result depends on it, and no NF4 adapter sampled a later round.

## File formats

This section is section 3 ("Frozen interfaces", interfaces version 1.2) of the team's plan, `PLAN.md`, copied here because `PLAN.md` is not part of this archive. Where a file in the archive cites `PLAN.md` section 3 or an interface by its number (I1–I9), it means this section. Other references to `PLAN.md`, and the section numbers inside this copy, point to parts of the team's plan that are not included.

All files are UTF-8 JSONL (one JSON object per line) unless stated. Logprobs are natural logarithms. Token IDs are the model's vocabulary IDs. Nobody re-tokenizes text: every stage uses the stored token IDs.

### I1. Prompt tokens

- The prompt is `render_prompt(task)` from the lab kit (system: `SYSTEM_PROMPT`; user: "Database schema: … Question: …"), passed through the model's chat template with the assistant header added.
- **Pin the template date.** The Llama 3.2 chat template writes "Today Date" into the system turn, filled from the current date when no `date_string` is given. If one stage runs on a different day, its prompt tokens differ. We fix `date_string = "26 Jul 2024"` (the template's own fallback) in HF, and pass the same rendered text to llama.cpp.
- Day-1 check (spec): the HF tokenizer and the GGUF give the **same token IDs** for the same rendered prompt. The sampler stores these IDs in `prompt_ids`, and the trainer uses them as stored. The recorded check is `checks/i1_template/result.json` (every prompt identical, Q4_K_M GGUF; the counts are in the file), committed on 6 Dec 2026 with the llama.cpp build and the model files; no earlier dated record of this check is kept.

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
