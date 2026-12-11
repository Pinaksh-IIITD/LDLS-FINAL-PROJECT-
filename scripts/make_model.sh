#!/usr/bin/env bash
# Downloads the pinned HF checkpoint into models/hf/ (skipped if it is already there), converts it to f16 GGUF, quantizes it to Q4_K_M and writes its line in models/models.lock.
set -euo pipefail
cd "$(dirname "$0")/.."

repo=meta-llama/Llama-3.2-1B-Instruct
rev=9213176726f574b556790deb65791e0c5aa438b6
py=${PY:-python}
hf=models/hf
f16=models/llama-3.2-1b-instruct-f16.gguf
out=models/llama-3.2-1b-instruct-Q4_K_M.gguf

if [ ! -f "$hf/model.safetensors" ]; then
    "$py" -c "
import sys
from huggingface_hub import snapshot_download
files = ['config.json', 'generation_config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=files)
" "$repo" "$rev" "$hf"
fi
"$py" third_party/llama.cpp/convert_hf_to_gguf.py "$hf" --outtype f16 --outfile "$f16" 2>&1 | tail -2
build/bin/llama-quantize "$f16" "$out" Q4_K_M 2>&1 | grep -E "model size|quant size"

touch models/models.lock
grep -v "  $out\$" models/models.lock > models/models.lock.tmp || [ $? -eq 1 ]
sha256sum "$out" >> models/models.lock.tmp
mv models/models.lock.tmp models/models.lock
sha256sum "$hf/model.safetensors" "$f16"
cat models/models.lock
