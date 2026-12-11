#!/bin/bash
# Laptop chain of the QLoRA round-1 comparison, in the isolated shadow copy only, one model at a time in the predeclared
# order b2-r1-nf4, dpo-r1-nf4, naive-r1-nf4: validation and sanity checks, conversion, GGUF tensor check, C5, held-out
# evaluation and pass@k. A stage starts only if its conservative duration ends before the content freeze (09:05 IST);
# a running stage is stopped at the freeze. Nothing here writes to The Final Project.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
P="$here/../../The Final Project"
cd "$here/shadow"
PY=.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
freeze=$(date -d "2026-12-11 09:05:00" +%s)
st=results/qlora/status.txt
mkdir -p results/qlora/c5 results/qlora/eval
note() { echo "$(date +%H:%M:%S) $*" | tee -a "$st"; }
fits() { (( $(date +%s) + $1 * 60 <= freeze )); }
left() { echo $(( freeze - $(date +%s) )); }
note "chain start"
for spec in b2-r1-nf4:b2-r1:35 dpo-r1-nf4:dpo-r1:45 naive-r1-nf4:naive-r1:48; do
    IFS=: read -r m twin emin <<< "$spec"
    log=results/qlora/$m.log
    if [ ! -f adapters/$m/adapter_model.safetensors ]; then note "$m: no trained adapter, skipped"; continue; fi
    if ! $PY tools/validate.py adapters/$m >> "$log" 2>&1; then note "$m: tools/validate.py FAILED"; continue; fi
    if ! $PY "$here/check_adapter.py" adapters/$m "$P/adapters/$twin" > results/qlora/check-$m.json 2>> "$log"; then
        note "$m: adapter sanity check FAILED"; continue
    fi
    if ! PY=$PY scripts/convert_adapter.sh $m >> "$log" 2>&1; then note "$m: conversion FAILED"; continue; fi
    if ! $PY checks/c5_roundtrip/gguf_tensors.py $m >> "$log" 2>&1; then note "$m: GGUF tensor check FAILED"; continue; fi
    cp results/c5/gguf_tensors.json results/qlora/gguf_tensors-$m.json
    note "$m: checks passed, converted, GGUF tensors compared"
    if fits 32; then
        timeout "$(left)" $PY checks/c5_roundtrip/c5.py $m > results/qlora/c5/$m.run.log 2>&1
        note "$m: C5 exit $?"
    else
        note "$m: C5 not started, it would end after the freeze"
    fi
    if fits "$emin"; then
        timeout "$(left)" bash "$here/eval_one.sh" $m >> "$log" 2>&1
        rc=$?
        note "$m: evaluation exit $rc"
        if [ $rc -eq 0 ]; then
            $PY exp/qlora_eval.py "$P" b2-r1-nf4=b2-r1 dpo-r1-nf4=dpo-r1 naive-r1-nf4=naive-r1 >> "$log" 2>&1
            note "$m: pass@k exit $?"
        fi
    else
        note "$m: evaluation not started, it would end after the freeze"
    fi
done
note "chain done"
