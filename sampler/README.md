# CPU sampler

`build/bin/sampler` samples rollouts on the CPU with llama.cpp (tag `b12286`) and writes them in format I2 v1.2 (`PLAN.md` section 3). It has three modes:

| Mode | What it does |
|---|---|
| `a1` (default) | Shared-prefix batched sampling. The longest common **token** prefix of all 252 prompts is prefilled once and kept in the KV cache (sequence 0). For each task, the prefix is copied to sequence 1 with `llama_memory_seq_cp`, the task's own suffix is prefilled, sequence 1 is copied to sequences 2..G, and the G completions are decoded together, one token each per step. |
| `naive` | The baseline: G separate runs per task, each prefilling the full prompt and decoding alone. No prefix sharing, no `seq_cp`. Same output format. |
| `--rescore` | Check C1: teacher-forces stored completions with the same layout as sampling and compares every token's logprob with `behavior_logprobs`. |

Sampling does not use the llama.cpp sampler chain. For every token, the sampler takes the raw logits, computes the log-softmax at T = 1 in double precision, draws the token from that distribution with its own random number generator, and logs the token and its logprob. Each completion has its own generator (64-bit Mersenne Twister), seeded from `seed:round:task_id:i`, so a completion does not depend on the other completions of the task or on the order of the tasks. A completion stops at an end-of-generation token (`<|eot_id|>` = 128009, `<|eom_id|>` = 128008 or `<|end_of_text|>` = 128001), which is kept in `token_ids` with its logprob and removed from the text in `completions`, or after 384 tokens (`finish = "length"`). The text in `completions` is the exact text of the tokens, the same as the Hugging Face tokenizer's `decode(token_ids)`: the sampler joins the token pieces itself, because llama.cpp's own detokenizer applies a clean-up rule from the GGUF that removes the space before punctuation (" ," becomes ",") and so changes the text.

The prompts come from `sampler/prompts.jsonl`: the text of every task's prompt rendered with the Hugging Face chat template (`PLAN.md` I1, `date_string = "26 Jul 2024"`), with the Hugging Face token IDs. The sampler tokenizes each text with the GGUF's tokenizer and stops if any prompt differs from the Hugging Face IDs, so the I1 check runs again at every start. You do not need Hugging Face access to sample.

## 1. Build

### Linux

```bash
sudo apt install build-essential cmake git python3
scripts/build_llamacpp.sh
```

The script clones llama.cpp at tag `b12286` into `third_party/llama.cpp`, checks that it is at commit `77e2db8c`, and builds `build/bin/sampler`, `build/bin/llama-quantize` and `build/bin/llama-tokenize` (CPU only, Release, `GGML_NATIVE=ON`, OpenMP). It prints the llama.cpp commit at the end; the full log is `build/build.log`. A first build takes about 4 to 8 minutes. If the build fails, the script prints the first errors.

`JOBS=2 scripts/build_llamacpp.sh` uses fewer cores (if the laptop runs short of memory while compiling).

### Windows (WSL)

The sampler runs inside WSL 2 with Ubuntu 24.04 (Python 3.12).

1. In PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, then restart and create the Ubuntu user.
2. In Ubuntu, clone the repository **inside the Linux file system** (for example `~/LDLS-FINAL-PROJECT-`), not under `/mnt/c`, which is much slower.
3. Install the tools and build:

```bash
sudo apt update
sudo apt install build-essential cmake git python3 python3-venv
cd ~/LDLS-FINAL-PROJECT-
scripts/build_llamacpp.sh
```

4. WSL gives Linux half of the computer's memory by default, and uses a swap file. For sampling runs, create `C:\Users\<you>\.wslconfig` with these lines, then run `wsl --shutdown` in PowerShell and open Ubuntu again:

```
[wsl2]
memory=6GB
swap=0
```

## 2. Get the model

Download `models/llama-3.2-1b-instruct-Q4_K_M.gguf` from the shared drive `LDLS-Final-Data/models/` into `models/`, then check it against the lock file:

```bash
sha256sum -c --ignore-missing models/models.lock
```

It must print `OK` for every file you have. Do this before every sampling run. Adapter GGUFs (`adapters/<name>.gguf`) come from the same drive folder and are in the same lock file.

## 3. Run

Run from the repository root. Before a real run: charger in, performance power mode, other programs closed, no swap (`sudo swapoff -a` on Linux; `swap=0` on WSL). `/usr/bin/time -v` records the peak memory (it must stay under about 4.5 GB).

```bash
# Round 0, your shard (Pinaksh 1/3, Reehan 2/3, Ishan 3/3)
mkdir -p data/r0/parts
/usr/bin/time -v build/bin/sampler --split train --shard 1/3 --n 8 --round 0 --threads 4 \
    --out data/r0/parts/shard-1.jsonl 2> data/r0/parts/shard-1.log
python tools/validate.py data/r0/parts/shard-1.jsonl --lock models/models.lock --split train --shard 1/3
grep "Maximum resident" data/r0/parts/shard-1.log

# With an adapter (pilot, round 1, evaluation): add --lora
mkdir -p data/r1/pilot
build/bin/sampler --split train --shard 1/7 --n 8 --round 1 --lora adapters/b2-r1.gguf --out data/r1/pilot/b2-r1.jsonl
python tools/validate.py data/r1/pilot/b2-r1.jsonl --policy b2-r1 --lock models/models.lock --split train --shard 1/7

# Held-out evaluation of one model, your shard (round 0 for every model, so all seven use the same seeds)
mkdir -p data/eval/dpo-r1/parts
build/bin/sampler --split heldout --shard 1/3 --n 16 --lora adapters/dpo-r1.gguf \
    --out data/eval/dpo-r1/parts/shard-1.jsonl
```

The sampler writes one row per task as soon as the task is done and prints one progress line per task. If a run stops (power, crash), start the same command again with `--resume`: it keeps the finished tasks and samples only the rest. Without `--resume` it refuses to overwrite an existing file.

Set `--threads` to the number of **physical** cores (`lscpu`: "Core(s) per socket"). Keep the same value for the whole run.

| Option | Meaning |
|---|---|
| `--split train\|heldout` | Which tasks (required) |
| `--shard k/N` | The tasks at positions i (in `env/lab/data/tasks.jsonl` order, within the split) with i mod N = k − 1 (`PLAN.md` I2). Default `1/1` |
| `--n G` | Completions per task: 8 for training rounds (default on `train`), 16 for evaluation (default on `heldout`) |
| `--round R` | Round number, written to the file and part of every seed. Default 0 |
| `--lora FILE` | Adapter GGUF, applied at scale 1. The adapter name is the file name without `.gguf` |
| `--adapter NAME` | Optional check of the adapter name. The name always comes from the weights: the `--lora` file name without `.gguf`, or `{name}` of a merged fallback model `{name}-merged-Q4_K_M.gguf` passed with `--model` (`PLAN.md` I5, I9). The sampler stops if `NAME` differs, so the base model can never be labelled as an adapter |
| `--model FILE` | Default `models/llama-3.2-1b-instruct-Q4_K_M.gguf` |
| `--tasks FILE` | The task list the prompts must match (default `env/lab/data/tasks.jsonl`): the same task IDs in the same order in each split, and each prompt holds its task's question. The sampler stops otherwise, so a changed task list is never sampled with stale prompts |
| `--mode a1\|naive` | Default `a1` |
| `--seed S` | Default 12345. Keep the default |
| `--threads T` | Default 4 |
| `--out FILE` | Output file (required) |
| `--resume` | Continue an unfinished output file |
| `--stats FILE` | Also write the run's timing summary (`results/timing.csv` columns) to FILE |

The sampling settings (T = 1, top_k 0, top_p 1, min_p 0, no repetition penalty, 384 tokens) are fixed in the code and cannot be changed by an option.

## 4. Check C1

C1 must run on the machine that sampled, with the same build and model. The number of threads does not matter (the fixture gives the same logprobs with 2, 4 and 8 threads).

```bash
checks/c1_rescore/run_c1.sh fixtures/rollouts_small.jsonl fixture
checks/c1_rescore/run_c1.sh data/r1/parts/shard-1.jsonl r1-shard-1 --lora adapters/b2-r1.gguf
```

It teacher-forces the first tasks of the file (at least 20 completions) in the same batch layout as sampling and writes the per-token differences to `results/c1/<name>.csv` and a summary to `results/c1/<name>.json`; it fails unless every token is within 1e-3. It also rescores the same completions one at a time in a single batch each (`<name>-full-layout.*`). That layout gives different logprobs, because llama.cpp quantizes activations to 8 bits before the Q4 matrix products and a different batch layout changes the rounding, so C1 must always use the sampling layout.

## 5. Check C5

C5 compares the adapter converted to GGUF with the Hugging Face model with the same adapter. It runs after a GPU round, on the laptop, once `adapters/NAME/` (the PEFT files) and `adapters/NAME.gguf` exist, the GGUF is listed in `models/models.lock`, and the latest `models/conversions.csv` row for NAME and the route matches the GGUF and the current `adapter_model.safetensors` and `adapter_config.json` (that is, the GGUF was made by `scripts/convert_adapter.sh` from these exact files).

```bash
PY=python scripts/convert_adapter.sh dpo-r1                  # adapters/dpo-r1.gguf (LoRA route)
python checks/c5_roundtrip/c5.py dpo-r1 --with-base          # results/c5/dpo-r1.merged-bf16.json and .jsonl
python checks/c5_roundtrip/c5.py dpo-r1 --reference float32  # diagnostic: results/c5/dpo-r1.float32.json and .jsonl
python checks/c5_roundtrip/c5.py dpo-r1 --route merge        # only if the LoRA route does not convert
python checks/c5_roundtrip/gguf_tensors.py dpo-r1 b2-r1 naive-r1   # results/c5/gguf_tensors.json
python checks/c5_roundtrip/merge_loss.py dpo-r1 b2-r1 naive-r1     # results/c5/merge_loss.json
python third_party/llama.cpp/convert_hf_to_gguf.py models/hf --outtype f16 --outfile models/llama-3.2-1b-instruct-f16.gguf
python checks/c5_roundtrip/shift.py dpo-r1 b2-r1 naive-r1 --model models/llama-3.2-1b-instruct-Q4_K_M.gguf \
    --model models/llama-3.2-1b-instruct-f16.gguf              # results/c5/shift.json
```

It takes 20 rows spread evenly over the round-0 rollout file (`--rollouts`, default `data/r0/rollouts.jsonl`) and gives both models the same prompt token IDs. `build/bin/c5_greedy` decodes greedily with llama.cpp on the Q4_K_M base with `--lora` (or on the merged fallback model); the Hugging Face side decodes greedily from the model with the same adapter, in one of two ways (`--reference`, below). Both stop at an end-of-generation token or after 384 tokens. The JSON reports:

| Key | Meaning |
|---|---|
| `reference`, `hf_dtype` | How the Hugging Face side applies the adapter and computes |
| `identical`, `agreement_rate` | Prompts whose greedy token IDs are identical, and their share |
| `mean_prefix_share` | Mean share of the tokens before the first difference |
| `top1_agreement` | Under teacher forcing on the fixed sample, the share of positions where both models have the same top token |
| `ppl_gguf`, `ppl_hf` | Perplexity of each model on the fixed sample: completion 0 of the same 20 rows |
| `ppl_behavior` | The same perplexity from the stored `behavior_logprobs` (the base model in the sampling layout) |
| `base` | With `--with-base`: the same comparison without the adapter, as a reference for the Q4_K_M quantization alone |

Greedy outputs of the Q4_K_M model and the reference part at near-ties (for example a line break against a space between SQL clauses), so exact agreement over long outputs is lower than the top-1 agreement; the `base` reference shows how much of the gap comes from the quantization and not from the conversion.

By default (`--reference merged_bf16`) the Hugging Face side is the check as the specification states it: the adapter merged into the bfloat16 model, which runs in bfloat16 and computes the logits in float32. A bfloat16 merge rounds every merged weight to a bfloat16 number, so the part of a small update below half a bfloat16 step is lost, and after a short round this is most of it (`merge_loss.py`). An unmerged adapter in plain bfloat16 loses it in the same way, because every layer output is rounded after the adapter term is added (the `bf16` row of `shift.py`). The diagnostic `--reference float32` keeps the bfloat16 checkpoint weights (float32 weights need more memory than the 4.5 GB limit) but computes in float32 (`hf_ref.py`), with the adapter unmerged in float32 and the logits in float32. That is the exact merged function W x + (alpha / r) B A x, which llama.cpp also computes, because its activations are float32; `checks/tests/test_hf_ref.py` checks it against a float32 merge on a small model. The trained policy itself is the bfloat16 model, as the specification defines π_θ and π_old, so the gap between the two references is part of the gap between π and µ. The run logs (`results/c5/*.run.log`) record the time and peak memory of each run.

Because greedy agreement is dominated by the quantization, two further checks test the adapter itself. `gguf_tensors.py` compares every LoRA tensor in `adapters/NAME.gguf` with the trained tensor (the q and k rows in llama.cpp's rotary order) and reads the adapter's alpha; llama.cpp applies the adapter with scale alpha / rank, as PEFT does. `shift.py` measures, on the same fixed sample, how much the adapter changes the logprob of each token: in the GGUF, on each base given with `--model` (with and without `--lora`), and in the Hugging Face model (the float32 reference, plain bfloat16 and a bfloat16 merge). It reports the correlation and the slope between the changes, and the mean and largest absolute difference between the GGUF and Hugging Face logprobs. The error of each base cancels in its own change, so what remains compares how each side applies the same update. On an f16 base, whose rounding is tiny next to any adapter's effect, the GGUF must follow the float32 reference with a correlation and a slope of 1: this tests the conversion and llama.cpp's adapter code end to end. On the Q4_K_M base the quantization makes the change noisier and smaller, so the slope and correlation there show how closely the sampler's policy follows the trained one.

## 6. Tests

```bash
python -m pytest sampler/tests checks/tests scripts/tests tools/tests
```

The smoke tests run the sampler on one or two train tasks with G = 8 (format I2, the Hugging Face prompt IDs and text, the fixture repeated exactly on the laptop that sampled it, C1, `--resume`, naive mode), check I1 on every prompt, repeat C1 on the fixture, rebuild llama.cpp, convert a random adapter made on CPU, sample with it, run C5 on two prompts with both references and the tensor, merge-loss and shift checks (with an f16 base), check the float32 reference against a float32 merge on a small random model, write one timing row, and check that `tools/validate.py` rejects broken rows. They need the build and the GGUF. The tests that need the Hugging Face files in `models/hf` are skipped without them, the C1 fixture test runs only on the laptop that sampled the fixture, and the chain check runs once `rl/` is on `main`. They take several minutes, because they run the model on the CPU.

## 7. For Pinaksh: model files and prompts

These steps need Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct` (log in once with `hf auth login`).

```bash
PY=python scripts/make_model.sh        # download at the pinned revision, convert, quantize, update models/models.lock
python sampler/render_prompts.py       # sampler/prompts.jsonl from the chat template
python checks/i1_template/check_i1.py  # I1: llama-tokenize vs Hugging Face IDs for every prompt
```

### After a retune of the train tasks

When some train tasks are replaced by new ones (new task IDs, the held-out rows unchanged), only the new tasks are sampled. Render the prompts again and check I1 as above, then:

```bash
new=$(echo T04-1{1,2,3,4} T11-1{1,2,3,4} T12-1{1,2,3,4} T13-1{1,2,3,4} | tr ' ' ,)  # the 16 new IDs of exp/retune_tasks.py
python sampler/keep_rows.py --expect "$new" --out data/r0/parts/retune-all.jsonl data/r0/parts/shard-{1,2,3}.jsonl
build/bin/sampler --split train --n 8 --round 0 --threads 4 --resume --out data/r0/parts/retune-all.jsonl
python sampler/keep_rows.py --expect "$new" --new --out data/r0/parts/retune-new.jsonl data/r0/parts/retune-all.jsonl data/r0/parts/shard-{1,2,3}.jsonl
```

`--expect` lists the new task IDs; both commands stop, writing nothing, unless the train tasks with no old row are exactly these (a shard file left out, or a row under the wrong ID, would otherwise turn a kept task into a new one). The first command copies the old rows of the tasks that stay, in task-list order, and stops if any of them has `prompt_ids` that differ from the new `sampler/prompts.jsonl`; it prints the counts and the new and dropped task IDs. `--resume` then samples only the tasks that are missing, with the usual seeds (`seed:round:task_id:i`), so the kept rows are exactly the old rows. The last command copies the rows of the new tasks to their own file.
