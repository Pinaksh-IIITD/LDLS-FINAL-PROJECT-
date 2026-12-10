# Brief: Ishan Kumar, experiments and analysis lead

**You own:** the environment and verifier, scoring, calibration, pair mining, the held-out evaluation (Part C evaluation, part of 20%), analysis questions Q1–Q3 (the main part of Analysis, 20%), all plots, and the assembly of the report, slides and top README (Report and talk, 15%).
**Your paths:** `env/`, `exp/`, `data/` (all files except `prepass-*.jsonl`), `results/eval/`, `plots/`, `report/` (except `report/sections/sampler.tex` and `rl.tex`), `talk/`, `README.md`.
**You receive:** raw rollouts (I2) from the three laptops; prepass files (I3) and training logs (I6) from Reehan; timing (I7), C1 and C5 results from Pinaksh.
**You deliver:** scored rollouts and calibration for every round, pairs (I4), evaluation records (I8), every required plot, the analysis numbers, the report, the slides and the README.

Tick each box when its "done when" holds.

## Thu 3 Dec: environment end to end

- [x] Request access to `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face.
- [x] `env/lab/`: copy the lab kit's `lab/` folder unchanged (from `lab.zip`; leave out `out/`, `__pycache__/` and hidden folders). Keeping the folder layout means the lab tools still find `env/sqlkit.py` and the databases.
- [x] Run the verifier tests with the reference verifier `env/lab/solutions/sql_env.py` (`tools/test_verifier.py`). *Done when* all 21 labelled completions give the expected reward. Then hand-write a correct and a wrong completion for 3 real train tasks and check the rewards (1 and 0).
- [x] `exp/passk.py`: the unbiased estimator `pass@k = 1 − C(n−c, k)/C(n, k)` (Chen et al. 2021), averaged over tasks. (Open item 3: the cited `train/common.py` is missing, so we write our own.) *Done when* a test matches a brute-force count over all k-subsets for small n.
- [x] `exp/score.py` on `fixtures/synthetic_rollouts.jsonl`: adds `rewards` with the reference verifier through the lab's `safe_reward` (thread with a timeout). *Done when* the rewards equal the fixture's `_expected_rewards` for every completion.

## Fri 4 Dec: the experiment scripts (merge M1 at 20:00)

- [x] `exp/score.py` (full): takes `--split train|heldout` and an optional `--shard k/N` (the same rule as `tools/validate.py`, `PLAN.md` I2) and the raw part files of a round (`data/r{n}/parts/shard-{1,2,3}.jsonl`), checks them before joining (no duplicate or missing `task_id`: every task of that split or shard exactly once; G = 8 on train, 16 on held-out; the same `model_sha256`, `adapter_sha256`, `prompt_variant` and sampling settings in every row; `prompt_ids` identical for the same task across files), concatenates, adds `rewards`, writes `data/r{n}/rollouts.jsonl` (format I2 v1.2). The output must pass `python tools/validate.py <file> --lock models/models.lock` with the same `--split` and `--shard`. The same script scores full rounds (`--split train`), evaluation files (`--split heldout`), the pilot (`--split train --shard 1/7`) and the 3-task fixture (`--split train --shard k/71`), so there is no special case. It is step 2 of the M1 chain check (`MERGE.md`), and `exp/mine_pairs.py` is step 3.
- [x] `exp/calibrate.sh` (or `.py`): runs the lab's `calibrate.py --env env/lab/solutions/sql_env.py --rollouts … --split train` and keeps its outputs in `data/r{n}/calibration/` (k histogram, zero-gradient fraction, pass rate by tier).
- [x] `exp/mine_pairs.py`: the lab's `mine_pairs.py` extended to add `task_id`, `chosen_idx`, `rejected_idx` (indices into the rollout row; for repeated texts keep the first index), with the lab's settings: 2 pairs per task, maximum length ratio 1.5, seed 0. Output `data/r{n}/pairs.jsonl` (I4).
- [x] `exp/eval.py`: from scored evaluation rollouts (n = 16 per task, all 40 held-out tasks) to `results/eval/{model}.jsonl` and `results/eval/summary.csv` with pass@1 and pass@8, at least 3 decimals, model names exactly as in `PLAN.md` I8. *Done when* `python tools/validate.py results/eval/summary.csv` (which recomputes the table from the scored rollouts) passes on fixture data.
- [x] Plot scripts written and run on the fixture data, so they only need the real files later.
- [x] Build the sampler from `sampler/README.md` (after M1) and check the GGUF hash against `models/models.lock`.

## Fri 4 night: round 0

- [x] Sample your shard (`--shard 3/3`) on your laptop (charger in, performance mode). Upload it as `data/r0/parts/shard-3.jsonl` after `python tools/validate.py <part> --lock models/models.lock --split train --shard 3/3` passes.

## Sat 5 Dec: score, calibrate, pairs

- [x] Score round 0 and calibrate. If more than about 60% of tasks have k = 0 or k = 8, tell the team at once: the fix is a few-shot block in the shared prefix or retuned tiers, which changes the prompt (I1) and needs resampling. (Run by Pinaksh because of the time constraints.)
- [x] Mine pairs and hand the scored rollouts and pairs to Reehan. (Run by Pinaksh because of the time constraints.)
- [x] Round-0 numbers: mean train reward and zero-variance fraction. (From the scoring that Pinaksh ran because of the time constraints.)

## Sun 6 Dec: Q1 and training curves (merge M2 at 18:00)

- [x] **Q1, quantization as off-policyness:** histogram of per-token `log(π_old/µ)` at round 0 (`old_logprobs` of `data/r0/prepass-base.jsonl` minus `behavior_logprobs`), and the fraction of tokens truncated at C = 2. Add, from Reehan's logs, whether the naive run differs in reward, stability or KL.
- [x] Training-curve plots from `train_log.csv` (DPO: loss, margin, accuracy; B2: clip fraction, mean w_t, KL). (Made by me with `exp/plots.py` on 8 Dec; rerun by Pinaksh on 9 Dec because of the time constraints.)
- [ ] Pilot for the round-1 policy (`PLAN.md` section 5): sample `b2-r1` on `--split train --shard 1/7 --n 8` → `data/r1/pilot/b2-r1.jsonl` while Pinaksh samples `dpo-r1`. Score both with `exp/score.py --split train --shard 1/7` and post the two mean rewards. The higher mean wins; a difference below 0.02 goes to `b2-r1`. The held-out split is used only for the final evaluation. *Done when* the choice is in `PLAN.md` section 8, before M2.

## Mon 7 Dec: round 1 data, Q2, Q3 (merge M3 at 20:00)

- [x] Score round-1 rollouts, mine fresh pairs, hand them to Reehan. (Run by Pinaksh because of the time constraints.)
- [x] **Q2, staleness:** with `data/r0/prepass-b2-r1.jsonl`, sequence weights `W_i = ∏_t π_old/µ` (in log space) for the stale round-0 data under the round-1 policy; `ESS = (Σ W_i)² / Σ W_i²` as a fraction of N. Compare with per-token truncated weights, and explain why those stay usable when sequence weights collapse. Then answer "does adding stale data help or hurt?" by comparing `b2-r2` (fresh + stale) with the control `b2-r2-fresh` (fresh only): held-out pass@1 and pass@8 (Tue 8), and training reward and KL from Reehan's logs. (The stale ESS by me on 8 Dec; the rest by Pinaksh from 9 Dec because of the time constraints.)
- [x] **Q3, DPO vs policy gradient:** count the completions each loss actually learns from (DPO: completions in pairs; B2: completions in groups with non-zero variance) and relate them to the reward gain. (The round-0 counts by me on 8 Dec; round 1 and the relation to the reward gain by Pinaksh from 9 Dec because of the time constraints.)
- [x] Evaluation night: after the M3 load check on your laptop (`MERGE.md`), sample your share (`--shard 3/3`) of the 7 models × 40 tasks × 16 samples. (Run by Pinaksh because of the time constraints.)

## Tue 8 Dec: evaluation and plots

- [x] Score the evaluation rollouts; `results/eval/summary.csv` with exactly the seven rows `base`, `dpo-r1`, `b2-r1`, `naive-r1`, `dpo-r2`, `b2-r2` and the control `b2-r2-fresh`. *Done when* `python tools/validate.py results/eval/*.jsonl results/eval/summary.csv` passes. (Run by Pinaksh because of the time constraints.)
- [x] All required plots, generated by scripts from the files in `data/` and `results/` (my `exp/plots.py`, run and extended by Pinaksh from 9 Dec because of the time constraints):
  1. rollouts per hour: naive vs A1 vs A1 + A2 (from `results/timing.csv`);
  2. the `log(π_old/µ)` histogram;
  3. training curves (DPO loss, margin, accuracy; B2 clip fraction, mean w_t, KL);
  4. mean train reward and zero-variance fraction per round;
  5. ESS of stale data;
  6. the held-out pass@1 / pass@8 table for all six models, with `b2-r2-fresh` as a separate control row.

## Wed 9 – Thu 10 Dec: report, slides, README

- [x] Report (4 pages): setup, sampler measurements, losses and checks, results of both rounds, the five analysis questions with numbers and a plot each, what we learned. Pinaksh and Reehan write `report/sections/sampler.tex` and `rl.tex`; you write the rest and assemble. Every number comes from a script that reads `results/` (no typed numbers). The format follows the course template if one is posted (open item 5). (Written by Pinaksh from 9 Dec because of the time constraints.)
- [x] Slides for the 10-minute talk (common template, when posted), with each member presenting their own part. (Written by Pinaksh from 9 Dec because of the time constraints; each member presents their own part.)
- [x] `README.md`: how another team reruns everything, assembled from `sampler/README.md`, `rl/README.md` and `exp/README.md`, with a "File formats" section copied from `PLAN.md` section 3 (`PLAN.md` is not in the zip). Test it on Wed 9 from an unzipped archive of `main` (`REVIEW.md` section 3), not from a clone. (Written by Pinaksh from 9 Dec because of the time constraints.)
- [ ] Final merge M4 at 14:00 Thu 10.

## Viva focus for you

How the verifier decides a reward (test-suite execution match on three databases) and why that makes it hard to hack; the useful fraction `u(p) = 1 − p^G − (1−p)^G` and why calibration matters; the unbiased pass@k estimator and why RL raises pass@1 more than pass@8; ESS and why sequence-level weights collapse; why pairs are length-matched. Also learn the others' parts from `VIVA.md`.
