#!/bin/sh
# Builds llama.cpp for the comparison, after get_model.sh has fetched it: once with
# only its own CPU kernels, and once with Apple's Accelerate library as well.
set -eu
cd "$(dirname "$0")/../third_party/llama.cpp"
cmake=../../.venv/bin/cmake
common="-DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
$cmake -B build $common -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF
$cmake --build build -j 6 --target llama-bench llama-completion llama-perplexity llama-quantize
$cmake -B build-accelerate $common -DGGML_ACCELERATE=ON -DGGML_BLAS=ON
$cmake --build build-accelerate -j 6 --target llama-bench
