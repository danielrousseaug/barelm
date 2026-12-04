"""Generates the reference outputs the C++ tests compare against, from PyTorch.

    python tests/make_golden.py models/hf                  # rewrites tests/golden/
    python tests/make_golden.py models/hf --stride 1 --logits /tmp/full.bin

The committed file keeps every 64th vocabulary entry to stay small. --stride 1
writes all 49,152 scores for each position.
"""
import argparse
import random
import struct

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Il était une fois 42 dragons — 日本語 — who couldn't agree on π ≈ 3.14159.",
    # Long enough to cross the engine's 128-token batch boundary.
    " ".join(f"Item {i}: the quick brown fox jumps over the lazy dog." for i in range(10)),
]

TEXTS = PROMPTS + [
    "", " ", "  ", "\n", "\n\n  \n", "a", " a", "a ", "  a  b   c    ", "\t\tif (x) {\r\n",
    "I'm you're they've he'll she'd it's can't 'tis 'S 'RE", "x's' '' ''s", " 's", "don’t",
    "1234567890", " 1 22  333 1a2b", "½ ² Ⅷ ٣ १२", "3.14e-10, $1,000.00!", "a1 b 2  c",
    "café naïve Ångström", "e\u0301 combining", "Привет, мир!", "שלום עולם", "مرحبا بالعالم",
    "你好,世界。", "こんにちは", "안녕하세요", "🙂👨‍👩‍👧‍👦🇫🇷", "\u00a0nbsp\u2003em\u3000wide", "zero\u200bwidth",
    "!!!???...---===", "<|im_start|>user\nhi<|im_end|>", "\x00\x01\x04\x7f", "a" * 300, " " * 100 + "x",
    "https://example.com/a?b=c&d=%20#frag", "snake_case camelCase SCREAMING_CASE",
]


def fuzz(n, rng):
    alphabet = list(" \n\t'.,!-_01239abcdefgstmTHEre") + list("éß漢字あй🙂½\u00a0\u2009’") + ["'s", "'ll", "  ", " the", "ing"]
    return ["".join(rng.choices(alphabet, k=rng.randint(1, 40))) for _ in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--logits", default="tests/golden/logits.bin")
    args = p.parse_args()

    # tokenizer.json directly: transformers 5 drops its digit-splitting rule on load.
    tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    tok.encode_special_tokens = True  # treat "<|im_start|>" in the text as plain text
    # float64, because float32 PyTorch is itself off by up to 7e-4 on the first token.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float64, attn_implementation="eager")

    # Layout: prompt count, stride, vocab, then per prompt: length, ids, scores.
    with open(args.logits, "wb") as f, torch.no_grad():
        f.write(struct.pack("<3i", len(PROMPTS), args.stride, model.config.vocab_size))
        for text in PROMPTS:
            ids = tok.encode(text).ids
            scores = model(torch.tensor([ids])).logits[0]
            f.write(struct.pack(f"<{len(ids) + 1}i", len(ids), *ids))
            f.write(scores[:, :: args.stride].float().numpy().tobytes())

    # One case per line: UTF-8 text in hex, a tab, then token ids.
    if args.stride == 64:
        with open("tests/golden/tokens.txt", "w") as f:
            for text in TEXTS + fuzz(500, random.Random(0)):
                ids = tok.encode(text).ids
                f.write(text.encode().hex() + "\t" + " ".join(map(str, ids)) + "\n")


if __name__ == "__main__":
    main()
