# Joining our parts

We build separately, each on our own branch, and join the parts on `main` at four checkpoints. No two people own the same path (`team/README.md` section 2, machine-readable in `team/owners.txt`), so the merges have no conflicts. Reehan and Ishan push to their own branches; Pinaksh reviews all three parts (the sampler included) and runs the merges.

| Part | Reviewer |
|---|---|
| `sampler/`, `checks/`, `models/`, `scripts/`, `tools/` (Pinaksh) | Pinaksh |
| `rl/`, `adapters/`, `gpu_budget.csv` (Reehan) | Pinaksh |
| `env/`, `exp/`, `plots/`, `data/`, `results/eval/` (Ishan) | Pinaksh |

## The four checkpoints

| Checkpoint | When | Must be on `main` afterwards | Why then |
|---|---|---|---|
| **M1** | Sun 6 Dec 16:00 | Sampler A1 with C1 passed, `sampler/README.md`, `models/models.lock`, `tools/validate.py`, `tools/chain_check.sh`; `env/lab/`, `exp/score.py`, calibration and pair-mining scripts; `rl/losses.py`, C2–C4 tests, `prepass.py`, `train.py --dry-run`. **Gate:** the chain check below passes on `main` | All three laptops run the sampler for round 0 that evening, and scoring starts the next morning |
| **M2** | Mon 7 Dec 18:00 | Adapter conversion and C5; round-1 adapter metadata, logs and `gpu_budget.csv` rows; scored round-0 data, calibration, pairs, `data/r0/prepass-base.jsonl`; Q1 and training-curve plots; scored pilot files. **Gate:** the round-1 policy is chosen by the pilot rule (`PLAN.md` section 5) and logged in `PLAN.md` section 8 | Round-1 rollouts run that evening with an adapter |
| **M3** | Tue 8 Dec 20:00 | Sampler evaluation mode (`--split heldout --n 16`); `exp/eval.py`; metadata of `dpo-r2`, `b2-r2`, `b2-r2-fresh`; round-1 data and prepass 2. **Gates:** the load check below passes on all three laptops; the zip rehearsal (`REVIEW.md` section 3) passes on `main` | All three laptops run the held-out evaluation that night |
| **M4 (final)** | Thu 10 Dec 14:00 | Everything | Review, zip and submission |

These are the dates revised on Sun 6 Dec (`PLAN.md` section 8); the first ones were M1 Fri 4 20:00, M2 Sun 6 18:00 and M3 Mon 7 20:00.

A part that is late for a checkpoint is merged as soon as it is ready, with the same steps. A checkpoint never waits for unfinished extras.

## Before a checkpoint (every member)

1. Your tests pass, and every file you hand off passes `python tools/validate.py`.
2. Your progress log is up to date and your boxes are ticked.
3. Push your branch and open a pull request from it into `main` on GitHub, titled "M1: reehan" (and so on), with the reviewer from the table above. In the description: what is new, how to run it, what is not done yet.

## Reviewing a pull request (reviewer)

Check, and comment on the pull request:
- It runs on your laptop from its README steps alone.
- It reads and writes exactly the formats in `PLAN.md` section 3 (keys, paths, units; no re-tokenizing).
- Its tests pass, and the tests check something real.
- It touches only its owner's paths, adds no file over 20 MB, no secrets (tokens, passwords), no absolute paths from one laptop, and no AI-tool names.
- You can explain what it does. This is also our viva preparation.

Approve when these hold. Everyone is welcome to read and comment on the other pull requests too; it is the best viva preparation. Small problems can be fixed after the merge; anything that breaks a format or a check blocks the merge.

## Merging (Pinaksh)

Use the GitHub button **"Create a merge commit"**, never "Squash" or "Rebase", so that every member's own commits stay in the history.

From the command line, the same thing:

```bash
git fetch origin
git checkout main
git pull --ff-only
git diff --name-only main...origin/reehan
git merge --no-ff origin/reehan -m "M1: merge reehan"
```

The `git diff --name-only` list must contain only that member's paths. After all three merges, check `main` before pushing it:

```bash
python tools/validate.py fixtures/*.jsonl
python -m pytest rl/tests -q
python -m pytest exp -q
sh tools/chain_check.sh
```

and build the sampler from `sampler/README.md`. Push `main`, post "M1 merged" in the team chat, and everyone runs `git fetch origin && git merge origin/main` on their own branch.

## M1 gate: the chain check

Each part passing its own tests does not prove that the parts fit together. At M1, after the three merges, run the whole CPU chain once on the real 3-task file, with `tools/validate.py` after every step. Pinaksh writes `tools/chain_check.sh` on Sun 6 from the exact commands in `sampler/README.md`, `exp/README.md` and `rl/README.md`; it writes only into `$TMPDIR/chain/` and stops at the first failure.

| Step | Produces | Check after the step |
|---|---|---|
| 1. Real sampler, 3 tasks (`fixtures/rollouts_small.jsonl`, `--split train --shard k/71`, k from `fixtures/README.md`) | rollouts | `python tools/validate.py fixtures/rollouts_small.jsonl --lock models/models.lock --split train --shard k/71` |
| 2. `exp/score.py --split train --shard k/71` | `$TMPDIR/chain/data/r0/rollouts.jsonl` | `validate` on it, same `--split` and `--shard` |
| 3. `exp/mine_pairs.py` | `$TMPDIR/chain/data/r0/pairs.jsonl` | `validate` with `--rollouts` the scored file; at least one pair (otherwise move the fixture to the next shard, `PLAN.md` I2) |
| 4. `rl/prepass.py --dry-run` (tiny random Llama with the real vocabulary size, 128256, so the real token IDs fit) | `$TMPDIR/chain/data/r0/prepass-base.jsonl` | `validate` with `--rollouts` the scored file |
| 5. `rl/train.py --dry-run` for `dpo`, `b2`, `naive_b2`, reading the files from steps 2–4 | `$TMPDIR/chain/adapters/*/` | `validate` on each adapter folder; each `train_log.csv` has at least one step (`train.py` stops with an error when it has nothing to learn from) |

Rerun `tools/chain_check.sh` at M2 and M3; it must keep passing.

## M3 gate: the load check

Before the overnight evaluation, each laptop checks every GGUF it will use (`sha256sum -c --ignore-missing models/models.lock`), then runs the sampler once for each of the seven evaluation models (`base` and the six adapters) on one held-out task: `--split heldout --shard 1/40 --n 16`, with `--lora adapters/<name>.gguf` for the adapters. Each output must pass `python tools/validate.py <file> --lock models/models.lock --split heldout --shard 1/40`. Post "load check OK" with the laptop name in the team chat before starting the run.

## If something conflicts

It should not happen. If it does, the owner of the file resolves it on their own branch (`git merge origin/main`, fix, commit, push) and the pull request is updated. Never resolve a conflict in someone else's file by picking a side without them.

## Thu 10 Dec: final integration

| Time | What | Who |
|---|---|---|
| until 12:00 | Last pushes and pull requests | All |
| 14:00 | M4 merged | Pinaksh |
| 14:00–17:00 | Full review (`REVIEW.md`). Pinaksh builds the zip from the M4 commit; Reehan and Ishan unzip it on their laptops and rerun from its `README.md` alone (G4) | Pinaksh reviews; Reehan and Ishan rerun |
| 17:00–19:00 | Owners fix findings on their own branches; small pull requests merged | All |
| 20:00 | Freeze: no more pushes. Final commit hash posted in the chat; the zip is rebuilt from that commit, and if anything changed since the review, G1, G3 and the G4 smoke steps are rerun on the new zip (`REVIEW.md` section 3) | Pinaksh |
| 20:00–23:00 | Each member submits on Classroom, in the format the course asks for (open item 5) | All |
