#!/bin/sh
# Downloads SmolLM2-360M-Instruct (Apache 2.0, 720 MB) and makes the three GGUF files.
# Needs git and uv. Everything lands in models/, .venv/ and third_party/.
set -eu
cd "$(dirname "$0")/.."

[ -d .venv ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python torch transformers gguf sentencepiece huggingface_hub cmake matplotlib pillow
[ -d third_party/llama.cpp ] || git clone -q --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp third_party/llama.cpp

for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json \
         vocab.json merges.txt model.safetensors; do
    [ -f "models/hf/$f" ] || .venv/bin/hf download HuggingFaceTB/SmolLM2-360M-Instruct "$f" --local-dir models/hf
done
if [ ! -f models/wikitext/wikitext-2-raw/wiki.test.raw ]; then
    .venv/bin/hf download ggml-org/ci wikitext-2-raw-v1.zip --repo-type dataset --local-dir models/wikitext
    unzip -oq models/wikitext/wikitext-2-raw-v1.zip -d models/wikitext
fi

# llama.cpp's own converter writes the f32 file; barelm quantizes it.
out=models/smollm2-360m
[ -f $out-f32.gguf ] || .venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py models/hf --outtype f32 --outfile $out-f32.gguf
build/barelm quantize $out-f32.gguf $out-q8_0.gguf q8_0
build/barelm quantize $out-f32.gguf $out-q4_0.gguf q4_0
