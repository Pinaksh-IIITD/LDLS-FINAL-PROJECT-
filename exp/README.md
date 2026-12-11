# Experiments: scoring, calibration, pairs, evaluation and plots

Owner: Ishan Kumar. These scripts turn the sampler's raw rollouts into scored rollouts, calibration, DPO pairs, the held-out evaluation and the plots. The file formats are those of `PLAN.md` section 3 (interfaces v1.2).

## Requirements

Python 3.9 or newer, run from the repository root. Scoring, calibration and pairs use only the standard library and the lab kit in `env/lab/` (copied unchanged from the Lec27 `lab.zip`). The plots need `matplotlib`; the tests need `pytest`.

```bash
python env/lab/tools/test_verifier.py --env env/lab/solutions/sql_env.py   # 21/21 must pass
python -m pytest exp -q
```

## Scripts

| Script | Input | Output |
|---|---|---|
| `exp/score.py` | raw parts `data/r{n}/parts/shard-{k}.jsonl` (I2 without `rewards`) | `data/r{n}/rollouts.jsonl` (I2 with `rewards`) |
| `exp/calibrate.sh` | scored rollouts | `data/r{n}/calibration/`: `report.txt` (k histogram, zero-gradient fraction, pass rate by tier), `passrate_train.csv`, `passrate_hist_train.csv`, `keep_train.jsonl` |
| `exp/mine_pairs.py` | scored rollouts | `data/r{n}/pairs.jsonl` (I4) |
| `exp/eval.py` | scored `data/eval/{model}/rollouts.jsonl` for the seven models (with `--bonus`: `dpo-r3`) | `results/eval/{model}.jsonl` and `results/eval/summary.csv` (I8); with `--bonus`, `results/eval/dpo-r3.jsonl` and `results/eval/bonus.csv` |
| `exp/plots.py` | `data/`, `results/`, `adapters/*/train_log.csv` | `plots/*.png`, `plots/pass_table.tex`, `plots/numbers.json` |
| `exp/passk.py` | (library) | the unbiased pass@k estimator used by `exp/eval.py` |
| `exp/report_numbers.py` | the task list, `data/r0/`, `results/eval/`, `plots/numbers.json`, the `b2-r1` adapter and the HF model | `exp/numbers.json` and `exp/numbers.tex`, the numbers of the report's setup, results and analysis sections |

### `exp/score.py`

Checks the parts before joining them and stops without writing anything if a check fails:
- every task appears once (no duplicate `task_id` across the parts);
- with `--split`, the parts hold exactly the tasks of that split, or of shard `k/N` with `--shard` (the rule of `tools/validate.py` and `PLAN.md` I2). **Always pass `--split` on real data** (and `--shard` for the pilot and the 3-task fixture): without it this completeness check is skipped, and the script prints a warning. Only the synthetic test fixture, whose tasks form no shard, is scored without it;
- G = 8 completions on the train split and 16 on the held-out split, equal to `sampler.G`;
- the same model and adapter hashes, `prompt_variant`, round and sampling settings in every row.

It then sorts the rows into the order of `env/lab/data/tasks.jsonl`, scores every completion with the reference verifier `env/lab/solutions/sql_env.py` through the lab's `safe_reward` (a thread with a 5 s timeout; a timeout or crash scores 0 and is counted), and prints the mean reward and the zero-variance fraction.

```bash
python exp/score.py data/r0/parts/shard-1.jsonl data/r0/parts/shard-2.jsonl data/r0/parts/shard-3.jsonl --split train --out data/r0/rollouts.jsonl
python exp/score.py data/r1/pilot/b2-r1.jsonl --split train --shard 1/7 --out data/r1/pilot/b2-r1.jsonl   # scored in place: the raw file stays on the drive
python exp/score.py data/eval/base/parts/shard-*.jsonl --split heldout --out data/eval/base/rollouts.jsonl
python tools/validate.py data/r0/rollouts.jsonl --lock models/models.lock --split train
```

### `exp/calibrate.sh`

Runs the lab's `calibrate.py` with the reference verifier and copies its outputs (which the lab writes to `env/lab/out/`) into the given folder. The task list is passed explicitly: `env/lab/data/tasks.jsonl` by default, or the fourth argument (the same file `score.py` reads with `--tasks-file`).

```bash
sh exp/calibrate.sh data/r0/rollouts.jsonl data/r0/calibration
```

If more than about 60% of tasks have k = 0 or k = 8, tell the team before mining pairs (`team/ishan.md`, Sat 5).

### `exp/mine_pairs.py`

The lab's `mine_pairs.py` with the lab's settings (2 pairs per task, maximum length ratio 1.5, seed 0), with three changes: it reads the stored `rewards` instead of scoring again, it adds `chosen_idx` and `rejected_idx` (for a text that appears more than once, the first index with that reward), and it breaks length ties in rollout order, so the output is the same on every run.

```bash
python exp/mine_pairs.py data/r0/rollouts.jsonl --out data/r0/pairs.jsonl
python tools/validate.py data/r0/pairs.jsonl --rollouts data/r0/rollouts.jsonl
```

### `exp/eval.py`

Counts the correct completions `c` of each held-out task (n = 16) for `base`, `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2` and the control `b2-r2-fresh`, and writes pass@1 and pass@8 with the unbiased estimator 1 − C(n−c, k)/C(n, k), averaged over the 40 tasks. It stops if a model has a missing task, a wrong number of rewards, or a `sampler.adapter` that does not match its folder.

```bash
python exp/eval.py
python tools/validate.py results/eval/*.jsonl results/eval/summary.csv
```

The bonus model `dpo-r3` (third DPO round) has its own file, because the summary validator expects exactly the seven models above. `python exp/eval.py --bonus` reads `data/eval/dpo-r3/rollouts.jsonl` and writes `results/eval/dpo-r3.jsonl` and `results/eval/bonus.csv` (same columns as `summary.csv`, one row) and leaves `summary.csv` untouched:

```bash
python exp/eval.py --bonus
python tools/validate.py results/eval/dpo-r3.jsonl results/eval/bonus.csv
```

### `exp/plots.py`

Makes each plot whose inputs exist and reports the others as skipped, so it can be rerun as the data arrives:

| File | Plot | Inputs |
|---|---|---|
| `timing.png` | rollouts per hour: naive vs A1 vs A1 + A2 | `results/timing.csv` |
| `q1_log_ratio.png` | histogram of per-token log(π_old/µ) at round 0, fraction truncated at C = 2 | `data/r0/rollouts.jsonl`, `data/r0/prepass-base.jsonl` |
| `curves_dpo.png`, `curves_b2.png` | DPO loss, margin, accuracy; B2 clip fraction, mean w_t, KL | `adapters/*/train_log.csv` |
| `rounds.png` | mean train reward and zero-variance fraction per round | `data/r*/rollouts.jsonl` |
| `q2_ess.png` | sequence weights W_i of round-0 data under `b2-r1`, and ESS/N for sequence and per-token truncated weights | `data/r0/rollouts.jsonl`, `data/r0/prepass-b2-r1.jsonl` |
| `q3_data.png` | Q3: the round-0 completions DPO (`dpo-r1`, its pairs) and B2 (`b2-r1`, groups with mixed rewards) learn from, and their held-out pass@1 gain over the base with its paired standard error | `data/r0/rollouts.jsonl`, `data/r0/pairs.jsonl`, `results/eval/{base,dpo-r1,b2-r1}.jsonl` |
| `curves_q5.png` | Q5: truncated share and KL per step of `b2-r2` (C = 2) and `b2-r2-c5` (C = 5) | `adapters/b2-r2/train_log.csv`, `adapters/b2-r2-c5/train_log.csv` |
| `pass_table.tex` | the held-out pass@1 / pass@8 table, `b2-r2-fresh` as a separate control row | `results/eval/summary.csv` |
| `bonus_rounds.png` | bonus: held-out pass@1 and pass@8 against round (0 `base`, 1 `dpo-r1`, 2 `dpo-r2`, 3 `dpo-r3`); `numbers.json` holds the four points and the round 2 to 3 change, which is reported even if flat or negative | `results/eval/summary.csv`, `results/eval/bonus.csv` |

The numbers behind the plots go to `plots/numbers.json`, which the report reads, so no number is typed by hand. The truncation constant C is read from `hyperparameters.C` in the adapter's `meta.json`: `adapters/b2-r1/meta.json` for Q1 and `adapters/b2-r2/meta.json` for Q2. If that file does not exist yet, the spec's starting value C = 2 is used and the script says so; `numbers.json` records the C used and where it came from.

```bash
python exp/plots.py
```

### `exp/report_numbers.py`

Writes the numbers of `report/sections/setup.tex`, `results.tex` and `analysis.tex` as the macro `\ex{key}` (`exp/numbers.tex`, with `exp/numbers.json` beside it), so no number in the report is typed by hand. It reads `plots/numbers.json`, so run `exp/plots.py` first. Held-out differences between two models are paired over the tasks, with the standard error of the mean difference; Q3 counts the completions in the DPO pairs and in the B2 groups with mixed rewards, as in `rl/report_numbers.py`. A key the report uses but the files do not give is listed, and the script then exits with an error.

```bash
python exp/report_numbers.py
```

### `exp/retune_tasks.py`

The round-0 retune (`PLAN.md` section 8, 6 Dec). Round 0 left 130 of 212 train tasks with no correct completion (61.3%, over the 60% rule), so one batch of 16 all-wrong train tasks was replaced by 16 easier tasks. The script is run once on the list from `env/lab/data/make_tasks.py` (seed 2026) and edits `env/lab/data/tasks.jsonl`; the generator itself is unchanged, because it draws all templates from one random stream and running it again with other counts would also change the held-out tasks.

- Dropped: the highest-numbered tasks of zero-solve templates that lie after train position 142: T18 (2), T21 (3), T22 (3), T24 (2), T26 (3), T27 (3). Every template keeps at least seven tasks, and the 3-task fixture stays train `--shard 1/71`.
- Added: 4 tasks each from T04 (single-table filter), T11 (single-table count), T12 and T13 (one join), made by the lab's own templates and quality filters with a separate random stream (seed 20261206). They get new IDs (T04-11 to T13-14) and are appended at the end of the train order.
- The 40 held-out rows stay byte-identical. With `--scored`, the script stops unless every dropped task has no correct completion in that file.

`exp/tests/test_retune_tasks.py` rebuilds the committed list from the generator plus the retune, byte for byte. Only the 16 new tasks are sampled (`sampler/README.md` section 7); the other 196 rows are the round-0 rows as sampled.

## Tests

`python -m pytest exp -q` runs every script on `fixtures/synthetic_rollouts.jsonl` or on files made from it, and checks the outputs with `tools/validate.py`. Note: with the lab's length ratio of 1.5, the synthetic fixture gives no DPO pair (its wrong answers are much shorter than its right ones; the lab's own `mine_pairs.py` gives the same result), so the pair test uses a copy with length-matched wrong answers.
