# Model files

The behaviour policy µ is the Q4_K_M GGUF of `meta-llama/Llama-3.2-1B-Instruct`, converted from the same Hugging Face checkpoint that is fine-tuned on the GPU (the specification requires this).

| What | Value |
|---|---|
| Hugging Face repository | `meta-llama/Llama-3.2-1B-Instruct` |
| Revision (pinned) | `9213176726f574b556790deb65791e0c5aa438b6` (the revision used on PARAM Rudra for training) |
| `model.safetensors` SHA-256 | `1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f` |
| llama.cpp | tag `b12286`, commit `77e2db8cabdb83f8da59d8584a381b2299d8a171` |
| Conversion | `convert_hf_to_gguf.py --outtype f16`, then `llama-quantize … Q4_K_M` |
| Base GGUF | `models/llama-3.2-1b-instruct-Q4_K_M.gguf` (770.3 MiB), SHA-256 in `models.lock` |

GGUF files are not committed (`*.gguf` is in `.gitignore`). They are on the shared drive at `LDLS-Final-Data/models/` and `LDLS-Final-Data/adapters/`, under the same names as in the repository.

## `models.lock`

Every GGUF that a rollout file may use, in plain `sha256sum` format (`PLAN.md` I9): the base model, each adapter GGUF (`adapters/{name}.gguf`) and any merged fallback (`models/{name}-merged-Q4_K_M.gguf`). Check the files you have before every sampling run:

```bash
sha256sum -c --ignore-missing models/models.lock
```

## How the files were made

```bash
scripts/build_llamacpp.sh                 # llama.cpp b12286 and the sampler
PY=.venv/bin/python scripts/make_model.sh # download at the pinned revision, f16 GGUF, Q4_K_M, models.lock line
```

Adapters are converted with `scripts/convert_adapter.sh NAME` (`convert_lora_to_gguf.py`, f32, applied with `--lora` on the Q4_K_M base). If an adapter does not convert, `scripts/convert_adapter.sh NAME merge` takes the fallback of `PLAN.md` I5: merge the adapter into the base in float32, convert, and quantize to Q4_K_M. Both routes add the output's line to `models.lock`, and `models/conversions.csv` records which route was used for each adapter, with the hash of the GGUF, of the adapter weights and of the adapter config. C5 refuses a GGUF that is not the latest conversion of the current adapter files.
