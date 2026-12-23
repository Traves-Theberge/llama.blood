# bllama

![bllama.blood: a drop of blood beside the name in dripping red letters](docs/images/banner.png)

<div align="center">

**LLM inference in [Blood](https://github.com/anomalyco/blood)**

[Quick start](#quick-start) / [Parity](#parity-with-llamacpp) / [Status](#status) / [Checklist](docs/CHECKLIST.md) / [Design](docs/HANDOFF_AND_PARITY.md)

</div>

## Description

`bllama` runs [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) language models on the CPU, like [llama.cpp](https://github.com/ggml-org/llama.cpp), but is written in Blood, a memory-safe language.

- **Same answers:** the goal is identical logits, not similar ones. A test harness compares every step with llama.cpp.
- **Untrusted files stay harmless:** the GGUF loader checks every length and offset before use, and is tested against millions of generated files and 20 handmade ones, including cases modelled on CVE-2024-25664 to CVE-2024-25668.
- **No C or C++ in the engine:** parsing, tokenization, maths and threading are all Blood.
- **Swappable backend:** the model only sees a `ComputeBackend` service, so other backends can be added without touching it.

> [!WARNING]
> This is an early project in a pre-alpha language. Expect breaking changes, and don't use it in production.

## Quick start

You need Linux or WSL, Clang and lld, and [Blood](https://github.com/anomalyco/blood) 0.0.19 in `~/.blood/bin`.

```sh
git clone https://github.com/Traves-Theberge/bllama
cd bllama

# Get a small model (98 MB)
mkdir -p models
curl -fL -o models/stories15M.gguf https://huggingface.co/ggml-org-dev/stories15M/resolve/main/stories15M.gguf

# Build and run
./blood.sh build bllama.main -o "$HOME/bllama-cli"
~/bllama-cli -m models/stories15M.gguf -p "Once upon a time" -n 40 --temp 0
```

```text
, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun!
```

`blood.sh` runs `blood` on a copy of the project in `~/.cache`, because Blood can't build from WSL's Windows drives.

| Option | Meaning |
| :--- | :--- |
| `-m, --model` | Path to a GGUF model |
| `-p, --prompt` | Text to continue |
| `--chat`, `--system` | Send the prompt as a chat message, optionally with a system message |
| `-n, --max-tokens` | Most tokens to generate (default 32) |
| `--context-shift`, `--keep` | When the context is full, drop older tokens instead of stopping |
| `-c, --ctx` | Context size in tokens (default: the model's own) |
| `-t, --threads` | Threads that do the maths (default: half of the CPUs, at most seven eighths) |
| `-s, --seed` | Random seed (default: a new one each time) |
| `--temp`, `--top-k`, `--top-p`, `--min-p` | Sampling, with llama.cpp's defaults: 0.8, 40, 0.95 and 0.05 |
| `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty` | Repetition penalties (default: off) |
| `--logits-out` | Write every step's logits as little-endian F32 |
| `--tokens-out` | Write prompt and generated token IDs as JSON |

`--help` also lists typical, top-n-sigma, XTC, DRY, dynamic temperature and Mirostat sampling. The same seed picks the same tokens as llama.cpp.

### As a server

`bllama-server` answers the same chat requests as llama.cpp's `llama-server`, so OpenAI clients work with it.

```sh
./blood.sh build bllama_server.main --release -o "$HOME/bllama-server"
~/bllama-server -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080

curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

- **Endpoints:** `/v1/chat/completions` (streamed or not), `/v1/models` and `/health`.
- **Local only:** it listens on 127.0.0.1 without encryption or keys. To share it, put a proxy such as Caddy or nginx in front.
- **Not supported:** tools, grammars, JSON schemas and log probabilities. Requests that need them get an error.

### In the browser

The same engine builds to WebAssembly, with a small page that runs a model from your disk in a browser tab. Nothing is uploaded.

```sh
bash tools/web/build.sh
python3 -m http.server 8080 --bind 127.0.0.1 -d out/web    # then open http://127.0.0.1:8080
```

Its logits are bit for bit the same as llama.cpp's too, but it runs on one thread and is much slower than the native build.

## Supported models

- **Architecture:** `llama`, including grouped-query attention and tied output weights. RoPE scaling is refused, not ignored.
- **Tensor types:** `F32`, `F16`, `Q8_0`, `Q5_0`, `Q4_0`, `Q4_K` and `Q6_K`, mixed freely within a file.
- **Tokenizer:** SentencePiece, and byte-level BPE with the GPT-2, SmolLM, Llama 3 or Qwen2 pre-tokenizer. Others are refused.
- **Chat templates:** the 55 formats llama.cpp has built in. There is no Jinja interpreter, so a customized template gets the plain version of its format, as with llama.cpp's `--no-jinja`. SmolLM2 and Qwen2 templates match their Jinja exactly.

## Parity with llama.cpp

Each model gets 8 prompts (7 for SmolLM2, which can't take an empty one) and 48 greedy steps per prompt. Both engines are fed the same tokens, and every logit is compared at every step.

| Model | Type | Largest difference | Identical logits |
| :--- | :--- | ---: | ---: |
| stories15M | F32 | 0.0 | 100% |
| stories15M | Q8_0 | 0.0 | 100% |
| stories15M | Q4_0 | 0.0 | 100% |
| stories110M | Q8_0 | 0.0 | 100% |
| stories110M | Q6_K | 0.0 | 100% |
| stories110M | Q4_K_M | 0.0 | 100% |
| stories110M | F16 | 0.0 | 100% |
| SmolLM2-135M-Instruct | F16 | 0.0 | 100% |
| SmolLM2-135M-Instruct | Q4_K_M | 0.0 | 100% |

What "the same as llama.cpp" means here:

- The reference is llama.cpp's CPU backend on x86-64 with AVX2, as built by `llama-cpp-python` 0.3.38, with an `F32` KV cache.
- The reference evaluates one token at a time. `bllama` gives the same bits however it splits a prompt, but llama.cpp uses different kernels for batches, so its own results change with batching: by up to 0.49 for one `Q4_K_M` logit.

- Seeded sampling picks the same tokens too, with two exceptions: llama.cpp leaves the order of exactly equal logits to the C++ library, and its typical sampler produces NaN scores when top-n-sigma has masked tokens.

To run the comparison yourself, in a Python environment with `llama-cpp-python` and `numpy`:

```sh
./blood.sh build parity_tool.main -o "$HOME/bllama-parity"
python3 parity/bllama_parity.py parity-suite -m models/stories15M.gguf --tool "$HOME/bllama-parity" --tier exact

./blood.sh build bllama.main -o "$HOME/bllama-cli"
python3 parity/bllama_parity.py sampler-suite -m models/stories15M.gguf --cli "$HOME/bllama-cli"
```

## Performance

Tokens per second on an 8-core laptop CPU (Ryzen AI 7 350, under WSL), for a 512-token prompt and for generating 128 tokens. llama.cpp was timed by its own `llama-bench`, in turns with `bllama`; each number is the median of six runs.

| Model | Threads | Prompt: bllama | Prompt: llama.cpp | Generation: bllama | Generation: llama.cpp |
| :--- | ---: | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 2,234 | 5,033 | 762 | 714 |
| stories15M F32 | 8 | 9,627 | 23,183 | 817 | 821 |
| stories15M Q8_0 | 1 | 2,778 | 5,004 | 1,610 | 1,503 |
| stories15M Q8_0 | 8 | 11,188 | 19,752 | 2,480 | 2,564 |
| stories110M Q8_0 | 1 | 315 | 584 | 244 | 228 |
| stories110M Q8_0 | 8 | 1,314 | 2,244 | 281 | 304 |
| stories110M Q4_K_M | 1 | 270 | 648 | 204 | 208 |
| stories110M Q4_K_M | 8 | 1,294 | 2,945 | 369 | 438 |

Generation runs at about llama.cpp's speed on one thread, and at 84% to 100% of it on eight. Prompts run at 42% to 59%: llama.cpp has special kernels for batches, whose results differ slightly from its own one-token-at-a-time results, while a batch in `bllama` gives exactly the same bits. After 512 tokens of context, eight-thread generation drops to 52% to 82%, because attention for a single token uses one thread.

`llama-bench` can't use the `F32` KV cache of the parity tests, so it ran with its default, `F16`. [`parity/bench_history.jsonl`](parity/bench_history.jsonl) has every measurement, by commit. To add one, build `llama-bench` from llama.cpp and run:

```sh
./blood.sh build bllama_bench.main -o "$HOME/bllama-bench"
python3 parity/bllama_parity.py bench-suite -m models/stories15M.gguf --tool "$HOME/bllama-bench" \
    --llama-bench /path/to/llama-bench --commit $(git rev-parse --short HEAD) --record
```

It fails if `bllama` became more than 15% slower, relative to llama.cpp, than in the last record on the same CPU.

## Status

| Part | State |
| :--- | :--- |
| GGUF v3 loader | Done |
| Tokenizers | Done; five vocabularies match llama.cpp on 356 texts each |
| Llama transformer, KV cache, multithreaded CPU backend | Done |
| Streaming CLI | Done |
| Quantized models (`Q8_0`, `Q5_0`, `Q4_0`, `Q4_K`, `Q6_K`) | Done |
| Chat templates | Done; all 55 of llama.cpp's built-in formats |
| Sampling | Done; llama.cpp's whole default chain, and Mirostat |
| OpenAI-compatible HTTP server | Done; chat completions, without tools or grammars |
| KV cache shift, truncate and clear | Done; bookkeeping proved correct for caches of up to 6 tokens |
| Parser fuzzing | Done; 20 million generated files, no crashes |
| WebAssembly build | Done; the optional GPU backend is not |

## Development

```sh
./blood.sh check               # types and ownership
./blood.sh test                # unit and golden tests; needs the models listed below
./blood.sh lint
./blood.sh bench tests/kernel_bench.blood
bash parity/run_parity.sh      # checks the harness and its fixtures; Python 3.10+ only
```

The tests read these files from `models/`:

- `stories15M.gguf`, from the quick start
- `SmolLM2-135M-Instruct-Q4_K_M.gguf`, from [unsloth/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF)
- `vocab/gpt-2.gguf`, `vocab/llama-bpe.gguf` and `vocab/qwen2.gguf`: llama.cpp's [`models/ggml-vocab-*.gguf`](https://github.com/ggml-org/llama.cpp/tree/master/models) without the `ggml-vocab-` prefix

| Path | Contents |
| :--- | :--- |
| `src/` | The engine: loader, tokenizer, kernels, model, CLI |
| `tests/` | Blood tests |
| `tools/parity/`, `tools/bench/` | Run saved token sequences and speed measurements for the harness |
| `parity/` | Python harness, reference data and malformed files |
| `docs/` | [Design and parity plan](docs/HANDOFF_AND_PARITY.md), [checklist](docs/CHECKLIST.md), [references](docs/UPSTREAM_REFERENCES.md) |
| `AGENTS.md` | Rules for coding agents working here |

## Acknowledgements

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp): the reference, and the source of the kernel algorithms. MIT License.
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines): the `sinf` and `cosf` algorithm also used by glibc. MIT License.
- [llama2.c](https://github.com/karpathy/llama2.c): the TinyStories models. MIT License.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
