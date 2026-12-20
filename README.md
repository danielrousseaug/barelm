# barelm

A language model running on the CPU in C++, with no ML libraries. It loads the same model files as llama.cpp and runs at about the same speed.

![The same prompt answered by three versions of the engine](assets/race.gif)

*Real time, on an M4 MacBook Pro. Same model and prompt in each pane.*

## Compared with llama.cpp

SmolLM2-360M on an Apple M4, 4 threads, same files. Tokens per second, higher is better.

| Weights | Prompt: barelm | Prompt: llama.cpp | Generate: barelm | Generate: llama.cpp |
|---|--:|--:|--:|--:|
| 32-bit | **584** | 234 | 49 | 49 |
| 8-bit | **1478** | 1322 | **181** | 173 |
| 4-bit | **1439** | 1395 | **286** | 277 |

| Weights | First token: barelm | First token: llama.cpp | Memory: barelm | Memory: llama.cpp | Perplexity |
|---|--:|--:|--:|--:|--:|
| 32-bit | **1.10 s** | 2.30 s | 1513 MB | **94 MB** * | 13.96 |
| 8-bit | **0.44 s** | 0.59 s | **450 MB** | 477 MB | 13.99 |
| 4-bit | **0.42 s** | 0.52 s | **293 MB** | 312 MB | 15.77 |

\* llama.cpp reads 32-bit weights straight from the mapped file, which this measure does not count.

This is llama.cpp v1.2.0 using only its own CPU code. Built with Apple's Accelerate library, it reads 32-bit prompts at 1535 tokens per second, 2.6 times faster than barelm. It also supports many model architectures; barelm supports one architecture.

Speeds are medians of 8 alternating runs with 512-token prompts. First token includes starting the program and loading the model. Perplexity (lower is better) is over 51,200 tokens of WikiText-2, and llama.cpp's own tool agrees within 0.1%.

## Where the speed comes from

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.svg">
  <img alt="Tokens per second after each optimization, from 3.6 to 314 when generating" src="assets/ladder-light.svg">
</picture>

- **Generating is limited by memory.** Each new token reads every weight once. The four fast cores read at most 75 GB/s, and the 32-bit model already uses 73. More threads barely help; smaller weights do.
- **Reading a prompt is limited by arithmetic.** Many tokens share each weight, so packing the matrices and adding threads pay off.
- **4-bit is not free.** It is the fastest at generating, but perplexity rises 13%. 8-bit costs 0.2%.

## Run it

Needs an ARM Mac, clang and [uv](https://docs.astral.sh/uv/). The model download is 720 MB.

```bash
make
make model
build/barelm run -m models/smollm2-360m-q8_0.gguf --chat -p "Why is the sky blue?"
```

## How it is tested

`make -j test` checks that:

- scores match PyTorch to 4 decimal places, for every kernel and thread count (3 on the first token, where 32-bit PyTorch drifts just as much)
- the tokenizer matches Hugging Face on 541 strings
- scalar and vector 8-bit and 4-bit kernels agree bit for bit

Quantized files are byte-identical to llama.cpp's (`scripts/compare_gguf.py`).

## Code

- [kernels_neon.cpp](src/kernels_neon.cpp): the inner loops
- [matmul.cpp](src/matmul.cpp): cache blocking and threading
- [model.cpp](src/model.cpp): the transformer
- [bench/run.py](bench/run.py): the speed and memory benchmarks

## Next

- Use the M4's matrix unit (SME), which is how Accelerate wins on 32-bit prompts
- Speculative decoding with SmolLM2-135M, to get around the memory limit
