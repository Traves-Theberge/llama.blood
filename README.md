# llama.blood

![llama.blood: a drop of blood beside the name in dripping red letters](docs/images/banner.png)

<div align="center">

**LLM inference in [Blood](https://github.com/anomalyco/blood)**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Quick start](#quick-start) / [Models](docs/MODELS.md) / [Benchmarks](#benchmarks) / [Improvements](#improvements) / [For AI agents](#for-ai-agents) / [Changelog](CHANGELOG.md)

</div>

## Description

`llama.blood` runs GGUF language models on your own computer. It does the job of [llama.cpp](https://github.com/ggml-org/llama.cpp), but is written from scratch in Blood, a memory-safe language.

It has one rule: **the same numbers as llama.cpp, down to the last bit.**

- **Exact:** 403 test models give the same logits as llama.cpp's CPU backend at every compared step
- **Safe with untrusted files:** every length and offset in a model file is checked before use
- **Many models:** [all 178 architectures of llama.cpp and 29 weight formats](docs/MODELS.md), with images, audio, embeddings and reranking
- **Drop-in server:** works with OpenAI, Anthropic and llama.cpp clients
- **Runs on** x86-64 CPUs, NVIDIA GPUs and in the browser
- **All Blood:** no C or C++ in the engine

> [!WARNING]
> Early project, pre-alpha language: expect breaking changes, and don't use it in production.

## Quick start

You need Linux or WSL on x86-64, Clang, lld, rsync, and [Blood](https://github.com/anomalyco/blood) 0.0.21 in `~/.blood/bin`. There are no ready-made downloads yet.

```sh
# Get the code and a small chat model (105 MB)
git clone https://github.com/Traves-Theberge/llama.blood
cd llama.blood
mkdir -p models
curl -fL -o models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
    https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf

# Build
./blood.sh build llama_blood_cli.main --release -o "$HOME/llama-blood-cli"
./blood.sh build llama_blood_server.main --release -o "$HOME/llama-blood-server"
```

Ask a question:

```sh
~/llama-blood-cli -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --chat -p "What is the capital of France?" --temp 0
# The capital of France is Paris.
```

Or start a server, then point any OpenAI client at `http://127.0.0.1:8080/v1`:

```sh
~/llama-blood-server -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080
```

To use an NVIDIA GPU, add `--gpu-layers 99` to either program. You only need NVIDIA's driver, and the results have the same bits.

## Tools

| Tool | What it does | Build target |
| :--- | :--- | :--- |
| [`llama-blood-cli`](tools/cli/README.md) | Chat, continue text, write JSON, read images and audio | `llama_blood_cli.main` |
| [`llama-blood-server`](tools/server/README.md) | HTTP server for OpenAI, Anthropic and llama.cpp clients | `llama_blood_server.main` |
| [`llama-blood-diffusion-cli`](tools/cli/README.md#text-diffusion) | Runs text diffusion models such as Dream and LLaDA | `llama_blood_diffusion.main` |
| [Browser page](tools/cli/README.md#in-the-browser) | Runs a model in a browser tab; nothing is uploaded | `bash tools/web/build.sh` |
| `llama-blood-bench` | Measures speed | `llama_blood_bench.main` |

## Benchmarks

Tokens per second on an 8-core laptop CPU (AMD Ryzen AI 7 350, under WSL), with an empty context: reading a 512-token prompt, and generating 128 tokens. **Bold** is the faster one. llama.cpp ran **without flash attention** here, which isn't its default: see [below](#against-llamacpps-default).

| Model | Threads | Prompt: llama.blood | Prompt: llama.cpp | Generation: llama.blood | Generation: llama.cpp |
| :--- | ---: | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 3,850 | **4,559** | **570** | 559 |
| stories15M F32 | 8 | 12,101 | **16,080** | 605 | **607** |
| stories15M Q8_0 | 1 | **4,880** | 4,787 | **1,500** | 1,379 |
| stories15M Q8_0 | 8 | 15,123 | **16,192** | 2,343 | **2,658** |
| stories110M Q8_0 | 1 | 503 | **575** | **252** | 209 |
| stories110M Q8_0 | 8 | 1,637 | **1,733** | 235 | **254** |
| stories110M Q4_K_M | 1 | 572 | **636** | 196 | **202** |
| stories110M Q4_K_M | 8 | 1,767 | **2,217** | 312 | **346** |

- **Generation** is about level: 97% to 120% of llama.cpp's speed on 1 thread, and 88% to 100% on 8.
- **Prompts** are usually slower: 84% to 102% on 1 thread, and 75% to 94% on 8. llama.cpp has special kernels for reading many tokens at once, whose results differ slightly from its own one-token results. `llama.blood` keeps the exact bits.

### Against llama.cpp's default

llama.cpp normally uses flash attention, which is faster and gives slightly different results. `llama.blood` reproduces the results without it, so `bench-suite` compares with that. **With its default settings, llama.cpp reads prompts 1.2 to 1.8 times as fast as `llama.blood`:**

| Model | Threads | llama.blood | llama.cpp, default | llama.cpp is faster by |
| :--- | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 4,410 | **7,394** | 1.68× |
| stories15M F32 | 8 | 12,888 | **22,974** | 1.78× |
| stories15M Q8_0 | 1 | 4,943 | **7,509** | 1.52× |
| stories15M Q8_0 | 8 | 14,628 | **21,254** | 1.45× |
| stories110M Q8_0 | 1 | 488 | **684** | 1.40× |
| stories110M Q8_0 | 8 | 1,677 | **2,050** | 1.22× |
| stories110M Q4_K_M | 1 | 545 | **796** | 1.46× |
| stories110M Q4_K_M | 8 | 1,809 | **2,658** | 1.47× |

Prompts of 512 tokens, medians of 10 rounds in turns, at commit `dca47ce`. Generation also gains from flash attention: llama.cpp was 0.96 to 1.23 times as fast with it as without, for stories15M F32 and stories110M Q4_K_M.

**How the first table was measured:** by `bench-suite` at commit `8763b36`, with llama.cpp's own `llama-bench`. The two programs took turns, and each number is the median of 18 runs. `llama-bench` ran with `-fa off` and its default `F16` KV cache. Laptop timings are noisy, so treat differences of a few percent as a tie. Larger models haven't been measured. Every measurement, also with 512 tokens already in the context, is in [`parity/bench_history.jsonl`](parity/bench_history.jsonl).

[Measure your own computer](docs/DEVELOPMENT.md#measuring-speed).

## Improvements

### Since the first benchmark

Share of llama.cpp's speed without flash attention on 1 thread, from the first record (`b169430`) to the latest (`8763b36`):

| Model | Prompts: first | Prompts: latest | Generation: first | Generation: latest |
| :--- | ---: | ---: | ---: | ---: |
| stories15M F32 | 11% | 84% | 102% | 102% |
| stories15M Q8_0 | 11% | 102% | 43% | 109% |
| stories110M Q8_0 | 14% | 88% | 42% | 120% |
| stories110M Q4_K_M | 14% | 90% | 49% | 97% |

These steps brought the latest gains in reading prompts. Each was kept only because it changed no bit of the results:

| Step | Speedup on 1 thread | On 8 threads |
| :--- | :--- | :--- |
| Attention for 8 queries at once | F32 1.28× | F32 1.10× |
| A few rows at a time, unpacked once | F32 1.20×, Q8_0 1.08×, Q4_K_M 1.21×, Q6_K 1.23× | Q4_K_M 1.15×, Q6_K 1.14× |
| Three rows multiplied at once | F32 1.16×, F16 1.19× | F32 1.13×, F16 1.22× |
| A better layout for Q8_0 | 1.10× to 1.13× | 1.04× to 1.12× |
| Prompts of 5 to about 200 tokens on all threads | – | Llama 3.2 1B Q4_K_M 1.21× to 2.32×, stories110M Q8_0 1.08× to 1.91× |

[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) has the rules, every result, and the ideas that didn't work.

### What's next

- **Faster `Q4_K_M` and `Q6_K` prompts:** an 8-bit multiply-add made them 1.30 to 1.36 times as fast in a test, with the same bits. It needs a new instruction in Blood, [proposed here](https://github.com/anomalyco/blood/issues/3545).
- **Better use of 8 threads** for long prompts.
- **Catching up with flash attention,** llama.cpp's default.
- **More kinds of image and audio models.**

[`docs/CHECKLIST.md`](docs/CHECKLIST.md) lists what is done, with the recorded test results.

## Documentation

#### Using it

- [Command line](tools/cli/README.md)
- [Server](tools/server/README.md)
- [Supported models and limits](docs/MODELS.md)
- [Changelog](CHANGELOG.md)

#### Development

- [Building, testing and checking parity](docs/DEVELOPMENT.md)
- [Design and parity plan](docs/HANDOFF_AND_PARITY.md)
- [Checklist, with recorded results](docs/CHECKLIST.md)
- [Speed work](docs/PERFORMANCE.md)
- [References](docs/UPSTREAM_REFERENCES.md)

## For AI agents

**Running it.** Facts you can rely on:

| Fact | Value |
| :--- | :--- |
| Platform | Linux or WSL, x86-64. On Windows, run every command inside WSL |
| Build | `./blood.sh build <target> --release -o <output path>`, from the repository root |
| Model | Any local GGUF file; nothing is downloaded for you |
| CLI output | The reply on stdout, errors on stderr |
| CLI exit codes | `0` success, `1` failure such as an unreadable model, `2` wrong arguments |
| Same answer every time | `--temp 0`, or a fixed `--seed` |
| Machine-readable reply | `--json-schema '<schema>'`; allow enough tokens with `-n`, or the JSON is cut off |
| Reply length | 32 tokens unless you pass `-n` |
| Server address | `127.0.0.1` only, port 8080 unless you pass `--port` |
| Server is ready when | `GET /health` returns `200` and `{"status":"ok"}` |
| Server errors | JSON: `{"error": {"code", "message", "type"}}` |
| Endpoint returns `501` | It needs a flag, which the message names: `--embeddings`, `--reranking` or `--metrics` |

**Changing it.** Read [`AGENTS.md`](AGENTS.md) first; its rules are binding. In short:

1. Check Blood's syntax with `blood guide` before writing any: the language changes often.
2. Never change a bit of the logits. Never use `unsafe`, or C in the engine.
3. Run `./blood.sh check` and `./blood.sh test`, and `parity-suite --tier exact` after touching the maths.
4. Update this README, `CHANGELOG.md` and the docs in the same change.

| To change | Look in |
| :--- | :--- |
| Reading model files | `src/gguf.blood`, `src/weights.blood`, `src/config.blood` |
| Running models | `src/model.blood`, `src/kv.blood` |
| CPU maths | `src/backend.blood`, `src/quant.blood`, `src/mathf.blood` |
| GPU | `src/gpu.blood`, `src/ptx*.blood`, `tools/cuda/` |
| Tokenizers and sampling | `src/tokenizer.blood`, `src/bpe.blood`, `src/sampler.blood` |
| Chat templates | `src/jinja*.blood`, `src/template.blood`, `src/chat.blood` |
| Server | `src/server.blood`, `src/request.blood`, `tools/server/` |
| Comparing with llama.cpp | `parity/llama_blood_parity.py` |

## Contributing

- Issues and pull requests are welcome
- Keep the logits bit-identical, and include the results of the checks
- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) explains how to build and test

## Acknowledgements

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) - The reference, and the source of the kernel algorithms - MIT License
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines) - The `sinf` and `cosf` algorithm also used by glibc - MIT License
- [llama2.c](https://github.com/karpathy/llama2.c) - The TinyStories models - MIT License

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the full notices. `llama.blood` itself is under the [MIT License](LICENSE).
