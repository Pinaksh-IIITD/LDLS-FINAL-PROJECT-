#!/usr/bin/env bash
# Clones llama.cpp b12286 into third_party/llama.cpp and builds the sampler, llama-quantize and llama-tokenize (CPU only) into build/bin.
set -euo pipefail
cd "$(dirname "$0")/.."

tag=b12286
commit=77e2db8cabdb83f8da59d8584a381b2299d8a171
src=third_party/llama.cpp
url=${LLAMA_SRC:-https://github.com/ggml-org/llama.cpp}

if [ ! -d "$src" ]; then
    git clone --depth 1 --branch "$tag" "$url" "$src"
fi
head=$(git -C "$src" rev-parse HEAD)
if [ "$head" != "$commit" ]; then
    echo "llama.cpp is at $head, expected $tag ($commit)" >&2
    exit 1
fi

mkdir -p build
cmake -S sampler -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=ON \
    -DGGML_CUDA=OFF \
    -DGGML_VULKAN=OFF \
    -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_OPENMP=ON \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF > build/build.log 2>&1 || { tail -20 build/build.log >&2; exit 1; }

targets=${TARGETS:-sampler c5_greedy llama-quantize llama-tokenize}
cmake --build build -j "${JOBS:-$(nproc)}" --target $targets >> build/build.log 2>&1 || { grep -m5 -i error build/build.log >&2; exit 1; }

echo "llama.cpp $tag $head"
echo "built: $targets (in build/bin)"
