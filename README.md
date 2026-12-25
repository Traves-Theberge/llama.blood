# llama.blood

![llama.blood: a drop of blood beside the name in dripping red letters](docs/images/banner.png)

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

You need Linux or WSL, Clang and lld, and [Blood](https://github.com/anomalyco/blood) 0.0.21 in `~/.blood/bin`.

```sh
git clone https://github.com/Traves-Theberge/llama.blood
cd llama.blood

# Get a small model (98 MB)
mkdir -p models
curl -fL -o models/stories15M.gguf https://huggingface.co/ggml-org-dev/stories15M/resolve/main/stories15M.gguf

# Build and run
./blood.sh build bllama_cli.main -o "$HOME/bllama-cli"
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
| `--no-jinja`, `--chat-template-file` | Use a built-in chat format, or another chat template |
| `--grammar`, `--grammar-file`, `--json-schema` | Only write text that follows a grammar or a JSON schema |
| `--mmproj`, `--image`, `--audio` | A vision or audio model, and the PNG, JPEG, WAV, FLAC or MP3 files to give it, separated by commas |
| `-n, --max-tokens` | Most tokens to generate (default 32) |
| `--context-shift`, `--keep` | When the context is full, drop older tokens instead of stopping |
| `-c, --ctx` | Context size in tokens (default: the model's own) |
| `-t, --threads` | Threads that do the maths (default: half of the CPUs, at most seven eighths) |
| `--gpu-layers` | Most layers to run on an NVIDIA GPU (default 0) |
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

- **Chats and texts:** `/v1/chat/completions`, `/v1/completions`, llama.cpp's own `/completion`, and `/infill` for models that can fill in the middle. All of them can stream.
- **Other chat APIs:** Anthropic's `/v1/messages` and OpenAI's `/v1/responses`, with streams, tools and token counts.
- **Other endpoints:** `/tokenize`, `/detokenize`, `/apply-template`, `/v1/models`, `/props`, `/slots` and `/health`, and `/metrics` for Prometheus with `--metrics`.
- **Embeddings and reranking:** `--embeddings` turns on `/embeddings` and `/v1/embeddings`, and `--reranking` turns on `/rerank`, each for models trained for it, including the BERT family: BERT, Nomic Embed, Jina 2 and 3, ModernBERT, NeoBERT, EuroBERT and EmbeddingGemma. `--pooling` picks the vector that stands for a text: `mean`, `cls`, `last`, or `none` for one per token.
- **Local only:** it listens on 127.0.0.1 without encryption or keys. To share it, put a proxy such as Caddy or nginx in front.
- **Structured replies:** `grammar` takes a [GBNF grammar](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md), and `response_format` a JSON schema.
- **Log probabilities:** `logprobs` with `top_logprobs`.
- **Tool calls:** `tools`, `tool_choice` and `parallel_tool_calls`, in the format that the model was trained on.
- **Reasoning:** thoughts arrive in `reasoning_content`. `reasoning_budget_tokens` limits them, and `chat_template_kwargs` can turn them off.
- **Sampling:** all of llama.cpp's samplers, in the order that `samplers` gives.
- **Several replies:** `n`, up to the number of slots that `--parallel` sets. `return_progress` tells how much of a long prompt has run.
- **Many conversations:** a prompt gets the slot that already has most of it. Conversations that lose their slot stay in memory, up to `--cache-ram` MiB, and come back without running again. With `--slot-save-path DIR`, clients can also save a slot's conversation to a file, restore it and erase it (`POST /slots/ID?action=save`).
- **Images:** with `--mmproj FILE`, chats and prompts can have PNG and JPEG images, sent as `data:` URLs. The server never downloads images.
- **Audio:** with an audio model as `--mmproj`, chats and prompts can have WAV, FLAC and MP3 files as `input_audio`, and `/v1/audio/transcriptions` takes uploads.
- **Not supported:** video and speech. Requests that need them get an error.

### On a GPU

With `--gpu-layers 99`, the command line and the server run a model's layers on an NVIDIA GPU, as many as fit in its memory. The results have the same bits as on the CPU.

- **What you need:** NVIDIA's driver on 64-bit Linux or WSL. There is nothing else to install: `bllama` writes the GPU programs itself and finds the driver when it starts.
- **On the GPU:** every matrix format and nearly every model architecture that runs on the CPU, including mixtures of experts, whose experts the CPU chooses, and the layers of image and audio models. The less common formats are unpacked to a byte for each weight, so they take more of the GPU's memory than of the file.
- **On the CPU:** text diffusion models, and choosing the experts of a mixture.
- **When it helps:** long prompts, and larger models. On a laptop's RTX 5070, limited to 30 W, Llama 3.2 1B (`Q4_K_M`) read prompts about 7 times as fast as on 8 CPU threads and generated about twice as fast. SmolLM2 135M generated faster on the CPU.

### Text diffusion

Models such as Dream and LLaDA read the whole text at every step and fill in some of its masked tokens. `bllama-diffusion-cli` runs them. It takes the settings of llama.cpp's `llama-diffusion-cli`, and the same seed picks the same tokens.

```sh
./blood.sh build bllama_diffusion.main --release -o "$HOME/bllama-diffusion-cli"
~/bllama-diffusion-cli -m dream.gguf -p "Why is the sky blue?" --length 256 --diffusion-eps 0.001
~/bllama-diffusion-cli -m llada.gguf -p "Why is the sky blue?" --length 256 --diffusion-block-length 32
```

### In the browser

The same engine builds to WebAssembly, with a small page that runs a model from your disk in a browser tab. Nothing is uploaded.

```sh
bash tools/web/build.sh
python3 -m http.server 8080 --bind 127.0.0.1 -d out/web    # then open http://127.0.0.1:8080
```

Its logits are bit for bit the same as llama.cpp's too, but it runs on one thread and is much slower than the native build.

## Supported models

- **Architectures:** `llama` (Llama 1 to 3.3, Mistral, SmolLM), `mistral3`, `qwen`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`, `phi3`, `smollm3`, `olmo2` (OLMo 2 and 3), `granite`, `exaone`, `exaone4`, `internlm2`, `ernie4_5`, `hunyuan-dense`, `seed_oss`, `minicpm`, `minicpm3`, `arcee`, `baichuan`, `xverse`, `maincoder`, `pangu-embedded`, `gpt2`, `starcoder`, `starcoder2`, `codeshell`, `falcon`, `gptneox`, `phi2`, `stablelm`, `orion`, `olmo`, `nemotron`, `command-r`, `cohere2`, `chatglm`, `glm4`, `plamo`, `plamo3`, `plm`, `openelm`, `deci`, `apertus`, `nanbeige`, `spark2_5`, `talkie`, `bitnet`, `bloom`, `mpt`, `refact`, `jais`, `jais2`, `gemma3n`, `gemma4` (with or without experts), `muse-glimmer`, `ricursive`, `domynedge`, `hrm_text` and `limite`.
- **Mixtures of experts:** `llama` (Mixtral), `qwen2moe`, `qwen3moe`, `olmoe`, `granitemoe`, `hunyuan-moe`, `hy_v3`, `dbrx`, `gpt-oss`, `deepseek` (the first one), `glm4moe`, `minimax-m2`, `ernie4_5-moe`, `exaone-moe`, `dots1`, `bailingmoe`, `bailingmoe2`, `phimoe`, `arctic`, `deepseek2` (DeepSeek 2, 3 and R1), `cohere2moe`, `grok`, `afmoe`, `smallthinker`, `mistral4`, `granite_swa`, `mellum`, `laguna`, `flint`, `maion-coder`, `step35`, `muse-spark`, `beam` and `clover_moe`.
- **Text diffusion:** `dream`, `llada`, `llada-moe` and `rnd1`, which fill in masked tokens instead of adding one after another. They have [their own program](#text-diffusion) and run on the CPU only.
- **RoPE scaling:** linear, YaRN, LongRoPE and Llama 3's frequency factors. Other kinds are refused, not ignored.
- **Vision models:** SmolVLM and others with the Idefics 3 projector, from an `mmproj` file. Other kinds are refused.
- **Tensor types:** `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `Q2_K` to `Q6_K`, every IQ type from `IQ1_S` to `IQ4_XS`, `TQ1_0`, `TQ2_0` and `MXFP4`, mixed freely within a file.
- **Tokenizer:** SentencePiece (pairs and unigrams), BERT's WordPiece, the tokenizers of PLaMo and RWKV, HybridDNA's six bases for each token, and BPE with all 100 of llama.cpp's pre-tokenizers.
- **Chat templates:** the Jinja template in the model file runs as in llama.cpp. With `--no-jinja`, one of the 55 formats that llama.cpp has built in is used instead.

## Parity with llama.cpp

Each model gets 8 prompts (7 for SmolLM2 and Qwen, which can't take an empty one) and 48 greedy steps per prompt. Both engines are fed the same tokens, and every logit is compared at every step.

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
| Llama-3.2-1B-Instruct | Q4_K_M | 0.0 | 100% |
| Qwen2.5-0.5B-Instruct | Q4_K_M | 0.0 | 100% |
| Qwen3-0.6B | Q8_0 | 0.0 | 100% |
| Gemma-3-270m-it | Q8_0 | 0.0 | 100% |
| SmolLM2-135M-Instruct | Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q5_K_S, Q5_K_M, IQ3_XS, IQ3_M, IQ4_XS | 0.0 | 100% |
| 244 tiny random models, covering all 144 architectures and every RoPE scaling | F32 | 0.0 | 100% |
| 24 tiny random models, one for each tensor type | all but F32 | 0.0 | 100% |

What "the same as llama.cpp" means here:

- The reference is llama.cpp's CPU backend on x86-64 with AVX2, as built by `llama-cpp-python` 0.3.38, with an `F32` KV cache.
- Layers with a sliding window (Gemma 2 and 3) follow llama.cpp's full-size cache (`--swa-full`).
- The reference evaluates one token at a time. `bllama` gives the same bits however it splits a prompt, but llama.cpp uses different kernels for batches, so its own results change with batching: by up to 0.49 for one `Q4_K_M` logit.

- Images give the same pixels, tokens and vectors as llama.cpp, bit for bit. `parity/vision_suite.py` compares them. Sounds do too, compared by `parity/sound_suite.py`.
- Seeded sampling picks the same tokens too, with two exceptions: llama.cpp leaves the order of exactly equal logits to the C++ library, and its typical sampler produces NaN scores when top-n-sigma has masked tokens.

To run the comparison yourself, in a Python environment with `llama-cpp-python` and `numpy`:

```sh
./blood.sh build parity_tool.main -o "$HOME/bllama-parity"
python3 parity/bllama_parity.py parity-suite -m models/stories15M.gguf --tool "$HOME/bllama-parity" --tier exact

./blood.sh build bllama_cli.main -o "$HOME/bllama-cli"
python3 parity/bllama_parity.py sampler-suite -m models/stories15M.gguf --cli "$HOME/bllama-cli"
```

## Performance

Tokens per second on an 8-core laptop CPU (Ryzen AI 7 350, under WSL), for a 512-token prompt and for generating 128 tokens. llama.cpp was timed by its own `llama-bench`, in turns with `bllama`; each number is the median of 18 runs.

| Model | Threads | Prompt: bllama | Prompt: llama.cpp | Generation: bllama | Generation: llama.cpp |
| :--- | ---: | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 2,488 | 2,645 | 474 | 419 |
| stories15M F32 | 8 | 8,891 | 10,735 | 494 | 495 |
| stories15M Q8_0 | 1 | 3,280 | 2,927 | 954 | 852 |
| stories15M Q8_0 | 8 | 12,178 | 12,422 | 1,600 | 1,725 |
| stories110M Q8_0 | 1 | 309 | 363 | 157 | 140 |
| stories110M Q8_0 | 8 | 1,514 | 1,639 | 232 | 205 |
| stories110M Q4_K_M | 1 | 344 | 384 | 114 | 138 |
| stories110M Q4_K_M | 8 | 1,777 | 2,023 | 302 | 342 |

Generation runs at 83% to 113% of llama.cpp's speed on one thread and at 88% to 113% on eight. After 512 tokens of context, that is 80% to 115% and 87% to 102%. Prompts run at 83% to 112%, and at 88% to 115% after 512 tokens: llama.cpp has special kernels for batches, whose results differ slightly from its own one-token-at-a-time results, while a batch in `bllama` gives exactly the same bits.

`llama-bench` can't use the `F32` KV cache of the parity tests, so it ran with its default, `F16`. [`parity/bench_history.jsonl`](parity/bench_history.jsonl) has every measurement, by commit. To add one, build `llama-bench` from llama.cpp and run:

```sh
./blood.sh build bllama_bench.main -o "$HOME/bllama-bench"
python3 parity/bllama_parity.py bench-suite -m models/stories15M.gguf --tool "$HOME/bllama-bench" \
    --llama-bench /path/to/llama-bench --commit $(git rev-parse --short HEAD) --rounds 9 --record
```

It fails if `bllama` became more than 15% slower, relative to llama.cpp, than in the last record on the same CPU.

## Status

| Part | State |
| :--- | :--- |
| GGUF v3 loader | Done |
| Tokenizers | Done; 30 vocabularies match llama.cpp on every token and thousands of random texts |
| Transformer for 144 architectures, KV cache, multithreaded CPU backend | Done |
| Streaming CLI | Done |
| Quantized models | Done; 22 formats |
| Chat templates | Done; Jinja, and all 55 of llama.cpp's built-in formats |
| Sampling | Done; llama.cpp's whole default chain, and Mirostat |
| OpenAI-compatible HTTP server | Done; chat completions with grammars, JSON schemas and log probabilities, tool calls and reasoning |
| KV cache shift, truncate and clear | Done; bookkeeping proved correct for caches of up to 6 tokens |
| Parser fuzzing | Done; 20 million generated files, no crashes |
| Images | SmolVLM's kind of vision model |
| Audio | Ultravox's kind of audio model |
| WebAssembly build | Done |
| NVIDIA GPUs | Every format and nearly every model, including images and audio |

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
- `arch/*.gguf`, tiny random models for every architecture: `python3 parity/make_models.py models/stories15M.gguf models/arch`, with llama.cpp's `gguf-py` on `PYTHONPATH`
- `vocab/gpt-2.gguf`, `vocab/llama-bpe.gguf`, `vocab/qwen2.gguf`, `vocab/bert-bge.gguf`, `vocab/nomic-bert-moe.gguf` and `vocab/gemma-4.gguf`: llama.cpp's [`models/ggml-vocab-*.gguf`](https://github.com/ggml-org/llama.cpp/tree/master/models) without the `ggml-vocab-` prefix

| Path | Contents |
| :--- | :--- |
| `src/` | The engine: loader, tokenizer, kernels, model, CLI |
| `tests/` | Blood tests |
| `tools/parity/`, `tools/bench/`, `tools/vision/` | Run saved token sequences, speed measurements, pictures and sounds for the harness |
| `parity/` | Python harness, reference data and malformed files |
| `docs/` | [Design and parity plan](docs/HANDOFF_AND_PARITY.md), [checklist](docs/CHECKLIST.md), [speed plan](docs/PERFORMANCE.md), [references](docs/UPSTREAM_REFERENCES.md) |
| `AGENTS.md` | Rules for coding agents working here |

## Acknowledgements

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp): the reference, and the source of the kernel algorithms. MIT License.
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines): the `sinf` and `cosf` algorithm also used by glibc. MIT License.
- [llama2.c](https://github.com/karpathy/llama2.c): the TinyStories models. MIT License.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
