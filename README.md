# Off-Policy RL with CPU Sampling and GPU Fine-Tuning

LDLS Final Project, IIIT-Delhi, Monsoon 2026. Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishan Kumar (MT25069).

We train `meta-llama/Llama-3.2-1B-Instruct` on the campus text-to-SQL environment of the Lecture 27 lab in two off-policy rounds. Rollouts are sampled on laptop CPUs by our own C++ sampler on llama.cpp (our Q4_K_M conversion of the model, the behaviour policy µ), scored by the lab's execution-match verifier, and used for LoRA training on one GPU with two losses we implemented ourselves: DPO and an importance-weighted clipped policy gradient (B2). Each adapter goes back to GGUF and samples the next round. The report is `report/main.tex` and the talk is `talk/talk.tex`; every number in them is generated from the files in this repository.

## Repository layout

| Folder | What it holds | Details |
|---|---|---|
| `sampler/` | The CPU sampler (A1 shared-prefix reuse, the naive baseline, A2 grammar), its tests, the timing and A2 summaries | `sampler/README.md` |
| `models/` | `models.lock` (SHA-256 of every model and adapter GGUF), `conversions.csv`, how the GGUF files were made | `models/README.md` |
| `scripts/` | Build of llama.cpp, model and adapter conversion, the timing harness | `sampler/README.md` |
| `checks/` | I1 (chat template), C1 (rescoring), C5 (adapter round trip) | `sampler/README.md` sections 4 and 5 |
| `rl/` | The DPO and B2 losses, checks C2–C4, the prepass, training and the GPU job script | `rl/README.md` |
| `env/lab/` | The Lecture 27 lab kit (environment, verifier, tasks) | `env/lab/README.md` |
| `exp/` | Scoring, calibration, pair mining, evaluation, plots and the report numbers | `exp/README.md` |
| `tools/` | `validate.py`, the format checks for every data and result file | `PLAN.md` section 3 (the formats it checks) |
| `data/` | Rollouts, prepass files and pairs of each round, held-out rollouts of every model | `PLAN.md` section 3 |
| `adapters/` | The trained LoRA adapters (PEFT files, `meta.json`, `train_log.csv`) | `rl/README.md` |
| `results/` | C1, C5, timing, A2 and evaluation results | the folder READMEs above |
| `plots/`, `report/`, `talk/` | The plots, the report and the slides, kept on the shared drive (not in git) | section 8 below |
| `gpu_budget.csv` | One row per GPU job: date, purpose, minutes, outcome | `rl/README.md` |

Files over 20 MB are not in git: the GGUF models and adapters, and the raw rollout parts. Their SHA-256 hashes are in `models/models.lock` and in `team/progress/*.md`; the files themselves are in the team's shared drive folder `LDLS-Final-Data/`, which mirrors the repository paths. The report, the slides and the plots are not in git either: `report/`, `talk/`, `plots/` and the number files they read (`sampler/numbers.*`, `exp/numbers.*`, `rl/numbers.*`) are in the same folder, with the built `report/main.pdf` and `talk/talk.pdf`.

## Rerun everything

Run every command from the repository root. The CPU steps were run on Linux laptops (Ubuntu, or WSL on Windows) with 4 threads; each step's README gives the details, the time it takes and the checks to run before the next step.

### 1. Build and models (CPU)

```bash
scripts/build_llamacpp.sh                     # llama.cpp at tag b12286 and build/bin/sampler (sampler/README.md section 1)
scripts/make_model.sh                         # HF checkpoint -> f16 GGUF -> Q4_K_M GGUF (models/README.md); needs model access on Hugging Face
sha256sum -c --ignore-missing models/models.lock
python -m pytest sampler/tests checks/tests scripts/tests tools/tests   # sampler, I1, C1 and C5 tests
python -m pytest exp rl/tests                                          # scoring, pairs, plots; C2, C3 and C4
```

### 2. Round 0 (CPU): sample, score, calibrate, mine pairs

```bash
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
build/bin/sampler --split train --shard 1/3 --n 8 --round 1 --lora adapters/b2-r1.gguf --out data/r1/parts/shard-1.jsonl   # and 2/3, 3/3
python exp/score.py data/r1/parts/shard-*.jsonl --split train --out data/r1/rollouts.jsonl
python exp/mine_pairs.py data/r1/rollouts.jsonl --out data/r1/pairs.jsonl
```

Then prepass 2 and the round-2 runs `dpo-r2`, `b2-r2`, the control `b2-r2-fresh` and the ablation `b2-r2-c5` with the arguments in the table of `rl/README.md`, and the C5 check of each new adapter as in step 4.

### 6. Held-out evaluation (CPU)

```bash
build/bin/sampler --split heldout --shard 1/3 --n 16 --lora adapters/dpo-r1.gguf --out data/eval/dpo-r1/parts/shard-1.jsonl   # every model and shard; no --lora for the base
python exp/score.py data/eval/dpo-r1/parts/shard-*.jsonl --split heldout --out data/eval/dpo-r1/rollouts.jsonl
python exp/eval.py                                     # results/eval/<model>.jsonl and summary.csv
```

### 7. Sampler measurements and A2 (CPU)

```bash
scripts/timing.sh naive 2/15; scripts/timing.sh a1 2/15; scripts/timing.sh a1+a2 2/15     # rows of results/timing.csv (charger in, performance mode, swap off)
```

`sampler/README.md` section 8 describes the A2 grammar and the A2 summary (`sampler/a2_summary.py`, `results/sampler/a2-summary.json`); `sampler/timing_summary.py` writes the per-run details in `results/sampler/timing-runs.json`.

### 8. Plots, report and talk

The sources of the report and the talk are in `LDLS-Final-Data/report/` and `talk/` on the shared drive. Copy both folders into the checkout; the commands below write `plots/` and the number files, then build the two PDFs.

```bash
python exp/plots.py                  # plots/*.png and plots/numbers.json
python exp/report_numbers.py         # exp/numbers.tex
python sampler/report_numbers.py     # sampler/numbers.tex
python rl/report_numbers.py          # rl/numbers.tex
cd report && pdflatex main.tex && pdflatex main.tex && cd ..
cd talk && pdflatex talk.tex && cd ..
```

Each numbers script names any key whose input file is missing, and LaTeX stops at such a key, so a report built from incomplete files cannot show a stale number.
