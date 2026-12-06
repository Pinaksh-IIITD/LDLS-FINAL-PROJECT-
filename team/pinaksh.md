# Brief: Pinaksh Kumar, inference lead and integrator

**You own:** the CPU sampler (Part A, 20%), checks C1 and C5 (part of Part B's 25%), analysis question Q4, the model files, the shared tools, and the joining of our three parts (merges and the final review).
**Your paths:** `sampler/`, `models/`, `scripts/`, `checks/`, `tools/`, `fixtures/`, `results/timing.csv`, `results/c1/`, `results/c5/`, `report/sections/sampler.tex`, and the shared files listed in `team/README.md`.
**You receive:** adapters from Reehan (I5); scored rollouts from Ishan (to pick the round-1 policy).
**You deliver:** the GGUF and its lock file, rollout files in format I2, timing records (I7), adapter GGUFs, C1 and C5 results, and the merged, reviewed repository.

Tick each box when its "done when" holds.

## Thu 3 Dec: model, build, template check, team setup

- [ ] Create the private GitHub repository, push the skeleton to `main`, create the branches `pinaksh`, `reehan`, `ishan`, and add both as collaborators. Create the shared drive folder `LDLS-Final-Data/` and share it.
- [ ] Request access to `meta-llama/Llama-3.2-1B-Instruct` on Hugging Face (all three of us do this).
- [x] `scripts/build_llamacpp.sh`: clone llama.cpp at tag `b12286` (commit `77e2db8c`), CPU-only Release build. *Done when* the script builds from scratch on a clean folder and prints the commit.
- [x] `models/`: download the HF checkpoint at one pinned revision (record the commit hash), `convert_hf_to_gguf.py` to f16, `llama-quantize … Q4_K_M`. Write `models/models.lock` in plain `sha256sum` format (`PLAN.md` I9), and record the HF revision in `models/README.md`. Upload the GGUF to the drive. *Done when* the GGUF runs in llama.cpp and its hash is in the lock file.
- [x] `checks/i1_template/`: render 5 real prompts (`render_prompt(task)` from the lab kit) with the HF chat template, `add_generation_prompt=True`, `date_string="26 Jul 2024"`; tokenize the same text with the GGUF's tokenizer (special tokens parsed). *Done when* the token IDs are identical for all 5 prompts, and the result is saved.
- [x] `tools/validate.py` runs on `fixtures/synthetic_rollouts.jsonl` (already in the skeleton).

## Fri 4 Dec: A1 sampler, C1, naive baseline (merge M1 at 20:00)

- [x] `sampler/` A1 mode, from the Project 0 driver (`examples/batched` style): (`sampler/README.md` gives build steps for Linux and for WSL with Python 3.12, because Reehan's laptop runs Windows)
  1. Tokenize the **full** prompt of every task. The shared prefix is the longest common **token** prefix of all prompts, not a text prefix. (Tokenizing "…Question: " and the question separately gives different tokens at the boundary.) Check that prefix + suffix equals the full prompt's IDs for every task.
  2. Prefill the shared prefix once and keep it resident; per task, copy it, prefill the task's suffix, then `llama_memory_seq_cp` to G = 8 sequences and decode all 8 in one batch.
  3. Do the sampling yourself: from the raw logits, compute log-softmax at T = 1 in double precision, draw the token from that distribution with a seeded RNG (seed derived from round, task_id and completion index), and log the token and its logprob. No llama.cpp sampler chain is used, so nothing can change µ.
  4. Stop at an end-of-generation token (`<|eot_id|>` = 128009 or another EOG token; it is kept in `token_ids` with its logprob) or at 384 new tokens (`finish = "length"`).
  5. Write format I2 v1.2 exactly: `prompt_ids`, `token_ids`, `behavior_logprobs`, `completions` (detokenized, stop token removed), `finish`, and the full `sampler` block, including `adapter_sha256` (hash of the `--lora` file), `prompt_variant` (`base`) and `git_commit`. Support `--split train|heldout`, `--shard k/N` with the exact rule in `PLAN.md` I2 (position i in `tasks.jsonl` order, i mod N = k − 1), `--round`, `--n` (8 for training, 16 for evaluation), `--lora <file.gguf>`.
- [x] Naive mode: G independent runs per task, no prefix sharing, no `seq_cp`; same output format.
- [x] `checks/c1_rescore/`: teacher-force 20 stored completions through llama.cpp with the same model, settings and batch layout as sampling, and compare per-token logprobs with `behavior_logprobs`. *Done when* every token is within **1e-3**; save the per-token differences to `results/c1/`. If it fails, look first at the batch size and the `seq_cp` layout (a different batch size can select a different matmul kernel).
- [ ] Timing harness → `results/timing.csv` (I7): rollouts per hour, prefill tokens per task, decode tokens/s, peak RSS, threads, host. Naive vs A1 on the same tasks. Follow the Project 1 run hygiene.
- [ ] Share `fixtures/rollouts_small.jsonl`: the real sampler on `--split train --shard 1/71 --n 8` (T01-01, T09-02, T18-03). Once Ishan's scorer and pair miner are ready, check that the three tasks give at least one DPO pair; if not, use `--shard 2/71`, then 3/71, and so on. Record the k used in `fixtures/README.md`. Also share `sampler/README.md` (how to build and run on any laptop). *Done when* the file validates with `--lock models/models.lock --split train --shard k/71` and both teammates can build and run the sampler.
- [ ] `tools/chain_check.sh` (the M1 gate in `MERGE.md`): sampler output → score → pairs → prepass dry run → training dry run, `tools/validate.py` after each step, all output in `$TMPDIR/chain/`. Take each command from the owner's README. *Done when* it passes on `main` after the three M1 merges.
- [ ] Merge M1 (see `MERGE.md`).

## Fri 4 night: round 0

- [ ] All three laptops sample the 212 train tasks × 8, one shard each (`--shard 1/3`, `2/3`, `3/3`), same GGUF (`sha256sum -c --ignore-missing models/models.lock`), same build. Upload your part as `LDLS-Final-Data/data/r0/parts/shard-1.jsonl` after `python tools/validate.py <part> --lock models/models.lock --split train --shard 1/3` passes.

## Sat 5 Dec: adapter conversion ready before the adapters arrive

- [ ] Help Reehan with the first GPU smoke test if needed.
- [x] `scripts/convert_adapter.sh`: `convert_lora_to_gguf.py` on a PEFT adapter → `adapters/<name>.gguf`. Test it today on a small random adapter made on CPU, so C5 does not wait on surprises. Prepare the fallback (merge, `convert_hf_to_gguf.py`, quantize again) and record which path is used. The script names the output `adapters/{name}.gguf` (or `models/{name}-merged-Q4_K_M.gguf` for the fallback, `PLAN.md` I9) and appends its `sha256sum` line to `models/models.lock`.
- [ ] Decide the A2 option with the team (table below) and post the decision; Pinaksh adds it to `PLAN.md`.

## Sun 6 Dec: C5, round-1 rollouts, A2 (merge M2 at 18:00)

- [ ] Convert `dpo-r1`, `b2-r1`, `naive-r1` to GGUF, add them to `models/models.lock`, and upload.
- [ ] `checks/c5_roundtrip/`: on 20 fixed prompts, greedy outputs of (Q4_K_M base + adapter GGUF via `--lora`) vs (HF model with the adapter merged, on CPU). Compare **token IDs**, not text. Report the agreement rate, and the perplexity of each on a fixed text sample. Save to `results/c5/`.
- [ ] Rerun C1 with the adapter loaded (it must still hold, since round-1 rollouts use it).
- [ ] Pilot (`PLAN.md` section 5): sample `dpo-r1` on `--split train --shard 1/7 --n 8` → `data/r1/pilot/dpo-r1.jsonl` while Ishan samples `b2-r1`. Ishan scores both; the higher mean reward wins, a difference below 0.02 goes to `b2-r1`. Log both means and the choice in `PLAN.md` section 8 before M2.
- [ ] Round-1 rollouts overnight from the chosen policy, `--shard k/3` on each laptop, parts named `data/r1/parts/shard-{k}.jsonl`.
- [ ] Build the A2 option.

## Mon 7 Dec: A2 measurements, evaluation night (merge M3 at 20:00)

- [ ] A2 measurements, plus the answer the spec asks for (see the A2 table).
- [ ] Timing rows for naive, A1 and A1 + A2 (required plot: rollouts per hour).
- [ ] Convert `dpo-r2`, `b2-r2`, `b2-r2-fresh`; add them to `models/models.lock`.
- [ ] M3 gates (`MERGE.md`): the load check on all three laptops, and the zip rehearsal (`REVIEW.md` section 3) on `main`. Rerun `tools/chain_check.sh`.
- [ ] Evaluation night: 7 models (base, DPO-r1, B2-r1, naive-r1, DPO-r2, B2-r2, and the control B2-r2-fresh) × 40 held-out tasks × 16 samples, split across the three laptops (`--shard k/3`); raw parts to `data/eval/{model}/parts/shard-{k}.jsonl` on the drive.

## Tue 8 – Thu 10 Dec

- [ ] Q4 (dense family): batched decode is memory-bound; how much does sampling G = 8 sequences together gain over 8 separate runs? Measure it (naive vs A1 decode tokens/s and rollouts per hour) and explain it with the Project 1 roofline (measured bandwidth ÷ bytes read per token). Add, with Reehan, how the LoRA targets affected training.
- [ ] `report/sections/sampler.tex`: sampler design, measurements, C1, C5, Q4. Slide content for the same.
- [ ] Final merge M4 at 14:00 Thu 10, then the full review in `REVIEW.md` on the zip built from the M4 commit, and submission before 23:00.

## The A2 options (pick one by Sat 5)

| Option | Cost for us | What must be reported |
|---|---|---|
| (a) GBNF grammar for the answer format (a ```sql block) | Apply the grammar mask to the logits inside our own sampler; store the masked logprob | µ is then a masked, renormalised distribution: what this does to the importance ratio, and whether the trainer must apply the same mask |
| (b) Structure-aware pruning of schema tables (Project 0 subtree eviction) | Reuses the Project 0 idea; the schema is only about 1.9 k characters, so the gain may be small | Reward with and without pruning, KV memory saved, and which prompt the trainer must condition on |
| (c) Prompt-lookup speculative decoding (draft identifiers from the schema) | Needs an exact acceptance rule to keep T = 1 sampling unchanged | Show the output distribution is unchanged, or use it only for greedy evaluation and say so |

## Integrator duties

- Own the shared files (`PLAN.md`, `.gitignore`, `.gitattributes`, `team/README.md`, `MERGE.md`, `REVIEW.md`, `VIVA.md`, `WORKFLOW.md`). Apply agreed interface changes and log them in `PLAN.md` section 8.
- Run the four merges and their gates (`MERGE.md`). You review Reehan's `rl/` and Ishan's `env/`, `exp/` and `plots/` before each merge, and check your own `sampler/` against the same list.
- Chase the open items in `PLAN.md` section 7 by their dates, and record each decision there the same day.
- Final review and zip (`REVIEW.md`).

## Viva focus for you

Why µ ≠ π (quantization, kernels); why C1 needs the same batch layout; why the sampler draws from its own log-softmax; what `seq_cp` copies and what it saves; the roofline argument for batched decode; the A2 effect on µ; C5 agreement and what a disagreement would mean. Also learn the others' parts from `VIVA.md`.
