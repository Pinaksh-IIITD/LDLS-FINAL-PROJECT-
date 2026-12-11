#!/usr/bin/env bash
# Converts the PEFT adapter adapters/NAME/ to adapters/NAME.gguf (PLAN.md I5, I9) and puts its sha256sum line in models/models.lock.
# With "merge" as second argument it takes the fallback instead: merge into the HF base, convert, quantize to models/NAME-merged-Q4_K_M.gguf.
# Every conversion is also recorded in models/conversions.csv.
set -euo pipefail
cd "$(dirname "$0")/.."

name=$1
route=${2:-lora}
py=${PY:-python}
src=adapters/$name
base=models/hf
for f in adapter_config.json adapter_model.safetensors; do
    [ -f "$src/$f" ] || { echo "missing $src/$f" >&2; exit 1; }
done

if [ "$route" = lora ]; then
    out=adapters/$name.gguf
    "$py" third_party/llama.cpp/convert_lora_to_gguf.py "$src" --base "$base" --outtype f32 --outfile "$out" 2>&1 | tail -1
elif [ "$route" = merge ]; then
    merged=models/hf-merged-$name
    out=models/$name-merged-Q4_K_M.gguf
    "$py" - "$base" "$src" "$merged" <<'PY'
import shutil
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

base, adapter, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]:
    shutil.copy(f"{base}/{f}", f"{out}/{f}")
PY
    "$py" third_party/llama.cpp/convert_hf_to_gguf.py "$merged" --outtype f16 --outfile "models/$name-merged-f16.gguf" 2>&1 | tail -1
    build/bin/llama-quantize "models/$name-merged-f16.gguf" "$out" Q4_K_M > /dev/null 2>&1
    rm -rf "$merged" "models/$name-merged-f16.gguf"
else
    echo "route must be lora or merge" >&2
    exit 1
fi

touch models/models.lock
grep -v "  $out\$" models/models.lock > models/models.lock.tmp || [ $? -eq 1 ]
sha256sum "$out" >> models/models.lock.tmp
mv models/models.lock.tmp models/models.lock

[ -f models/conversions.csv ] || echo "name,route,gguf,gguf_sha256,weights_sha256,config_sha256,date" > models/conversions.csv
weights=$(sha256sum "$src/adapter_model.safetensors" | cut -c1-64)
config=$(sha256sum "$src/adapter_config.json" | cut -c1-64)
echo "$name,$route,$out,$(sha256sum "$out" | cut -c1-64),$weights,$config,$(date +%F)" >> models/conversions.csv
grep "  $out\$" models/models.lock
