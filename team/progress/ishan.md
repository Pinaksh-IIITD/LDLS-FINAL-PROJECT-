# Progress: Ishan Kumar (experiments and analysis lead)

Update this at the end of every work session. The others read it with `git show origin/ishan:team/progress/ishan.md`.

## Status

- Working on: round 1. Q1 done (below). Pilot scoring prepared.
- Next: score the `dpo-r1` and `b2-r1` pilots (train shard 1/7) as soon as Pinaksh sends them, and send him both unrounded means and the winner; then sample round-1 `--shard 3/3` with the locked winner, join the three shards, score, mine fresh pairs and hand them to Reehan.
- Waiting for (from whom): both pilot files and a `models/models.lock` with both adapter GGUFs (Pinaksh); the winner and its GGUF hash (Pinaksh).
- Questions for the team: none.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-08 19:30 | Q1: log(π_old/µ) histogram and truncated fraction from `data/r0/prepass-base.jsonl` (4e17ea76f322) and `data/r0/rollouts.jsonl` (a5046c4817b8) | – | 194,584 tokens | Pinaksh |
| 2026-12-06 15:08 | `data/r0/parts/shard-3.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`) | e7ab47aeca77 | 70 | Ishan (scoring), all |

## Log (newest first)

### 2026-12-08
- Back on my part (Pinaksh covered it from 6 Dec night: the round-0 retune of 16 train tasks, the official round-0 scoring and pairs). Inputs from the drive, hashes checked against the hand-offs: task list `2962a50610bb` (retuned, on `pinaksh`), `data/r0/rollouts.jsonl` `a5046c4817b8` (212 rows), `data/r0/pairs.jsonl` `849a0f41ca52` (99), `data/r0/prepass-base.jsonl` `4e17ea76f322` (212; its `rollouts_sha256` equals the full hash of the scored file), and `train_log.csv` and `meta.json` of `dpo-r1`, `b2-r1` and `naive-r1`. All pass `tools/validate.py`.
- **Q1** with `exp/plots.py` (checkout of `origin/pinaksh`, `6780622`): 194,584 completion tokens; per-token log(π_old/µ) mean −0.045, std 0.325; **2,309 tokens (1.187%) above C = 2** (C from `adapters/b2-r1/meta.json`). Same as Reehan's prepass summary. Training logs: `clip_frac` at step 1 is 20.2% for naive B2 and 0% for B2 (final 17.8% and 2.2%); final KL 0.0097 for naive B2 and 0.0018 for B2, and the naive KL becomes noisy after step 15. The logs have no reward column, so naive against B2 on reward comes from the held-out evaluation. Round-0 zero-variance fraction 55.2%, mean reward 0.136. Plots `q1_log_ratio.png`, `curves_b2.png`, `curves_dpo.png`, `rounds.png` sent to Pinaksh.
- **Q3, round 1 inputs:** of 1,696 round-0 completions, B2 learns from the 95 mixed-reward groups (760 completions, 44.8%); DPO from 99 pairs on 73 tasks (198 distinct completions, 11.7%). 22 mixed tasks give no pair after the length filter.
- **Q2, stale ESS** (`exp/plots.py`, `plots/q2_ess.png`, from `data/r0/prepass-b2-r1.jsonl` `2c79ad487693`, validated against the round-0 rollouts): sequence weights W_i = ∏ π_old/µ of the 1,696 round-0 completions under `b2-r1` give ESS 43.0, **2.5% of N**; per-token truncated weights (C = 2) give **94.0%**. The held-out comparison of `b2-r2` and `b2-r2-fresh` comes later.
- Pilot scoring prepared and tested on round-0 rows of shard 1/7: validate each file with `--policy` and the lock, score in place with `exp/score.py --split train --shard 1/7`, print both unrounded means and the winner (a gap below 0.02 goes to `b2-r1`).

### 2026-12-06
- Pinaksh's M1 list: merged `origin/main` (`8db2608`); GGUF from the drive, `sha256sum -c models/models.lock` OK; `scripts/build_llamacpp.sh` with `LLAMA_SRC` set to my clean llama.cpp checkout (`77e2db8c`); `python -m pytest exp -q` 17 passed; `tools/chain_check.sh` passed (1 pair; DPO, B2 and naive B2 dry runs 2 steps each), run with a Python 3.12 environment as in `rl/README.md` (torch 2.6.0+cpu, transformers 5.11.0, PEFT 0.22.0, TRL 1.19.0, Bhaskera `3e2af08`). Scoring, calibration and pair mining tried on the fixture for Mon 7.
- Round 0, `--shard 3/3`: `build/bin/sampler --split train --shard 3/3 --n 8 --round 0` (A1, 4 threads, host `rog-strix-g15`), 70 tasks, 560 completions, 18 min 05 s wall (1860 rollouts per hour, 61.6 decode tokens/s). Charger in, performance mode, swap off (`swapoff -a`; `pswpin`/`pswpout` 511/511 before and after, no change). Peak RSS 1,509,488 kB (1.44 GiB). `tools/validate.py --lock models/models.lock --split train --shard 3/3`: OK, 70 rows. SHA-256 `e7ab47aeca770d8c88a7efb0eb1e1ddc41868f79cea865eaf826a486764c05c5`.
- Early look at shard 3/3 alone (scored outside `data/`): mean reward 0.104; k = 0 for 45 of 70 tasks (64%), k = 8 for none.
- Uploaded `shard-3.jsonl` to `LDLS-Final-Data/data/r0/parts/`. Reran `exp/score.py` and `exp/mine_pairs.py` on `fixtures/rollouts_small.jsonl` (1 pair, both outputs pass `tools/validate.py`) and `python -m pytest exp -q` (17 passed). Prepared the Mon 7 round-0 steps (shard hashes, validation, merge in shard order with `exp/score.py --split train`, calibration, the 60% rule on k = 0 or 8 from `kb/final-project.md`); tested on shard 3/3 alone: 64.3%, above the rule.
- Real fixture `fixtures/rollouts_small.jsonl` from `origin/pinaksh` (SHA-256 `869cea053e68`, matches `fixtures/README.md`): `exp/score.py --split train --shard 1/71` gives rewards T01-01 2/8, T09-02 0/8, T18-03 0/8 (mean 0.083, 2 of 3 tasks zero-variance); `exp/mine_pairs.py` gives 1 pair (T01-01, chosen 0, rejected 1; 1 dropped for length). Both outputs pass `tools/validate.py`.
- Sampler from `origin/pinaksh` (`bfaa85b`) built with `LLAMA_SRC` set to my existing llama.cpp checkout (`77e2db8c`, clean): `sampler`, `llama-quantize`, `llama-tokenize`, 2 min 10 s. The `.sh` files in PR #4 are committed without the executable bit, so the build was run as `bash scripts/build_llamacpp.sh` (reported to Pinaksh).

### 2026-12-04 (evening)
- PR #1 "M1: ishan" merged into `main` by Pinaksh (0f2bcce); branch fast-forwarded to it.
- Review follow-ups: `exp/plots.py` reads C from `hyperparameters.C` in `adapters/b2-r1/meta.json` (Q1) and `adapters/b2-r2/meta.json` (Q2), falling back to the spec's C = 2 with a printed note and recording the C used in `plots/numbers.json`; `exp/score.py` prints a warning when run without `--split`; README updated. Pilot scored in place: confirmed by Pinaksh.
- `python -m pytest exp -q`: 17 passed.
- Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct` approved (a test download of `config.json` works).

### 2026-12-04 (afternoon)
- Merged `origin/main` (8e7db89: bf16 LoRA, Bhaskera route, PARAM Rudra main GPU; interfaces still v1.2).
- Code style until the kickoff decides: simple names, plain functions, one short header comment per file, a pytest smoke test for every script.
- `exp/passk.py` (unbiased pass@k, checked against a brute-force count), `exp/score.py` (part checks, join, rewards; `--split`/`--shard` as in `tools/validate.py`), `exp/calibrate.sh` (wraps the lab's `calibrate.py`), `exp/mine_pairs.py` (lab pairing plus `chosen_idx`/`rejected_idx`, deterministic tie order), `exp/eval.py` (I8 files and the seven-row summary), `exp/plots.py` (all six required plots, `plots/numbers.json`, `plots/pass_table.tex`), `exp/README.md`.
- `python -m pytest exp -q`: 17 passed. Outputs pass `tools/validate.py` (scored rollouts, pairs, eval files and summary).

### 2026-12-04
- Merged `origin/main` (d8c36b9, PARAM Rudra set-up; interfaces still v1.2).
- `env/lab/`: the lab kit's `lab/` from `lab.zip`, unchanged, without `__pycache__/` (21 files).
- Verifier tests with `solutions/sql_env.py`: 21/21 passed (Python 3.14).
- Hand-written completions, checked with `reward()` of `solutions/sql_env.py`: T01-01, T09-02 and T18-03, one correct (written differently from the gold query) and one wrong each; 6/6 gave the expected reward (1 for correct, 0 for wrong). Wrong ones: missing batch filter (T01-01), `COUNT` without `DISTINCT` (T09-02), missing year filter (T18-03).
- Logged in to Hugging Face; access to `meta-llama/Llama-3.2-1B-Instruct` not approved yet.

### 2026-12-03
- Brief received.
