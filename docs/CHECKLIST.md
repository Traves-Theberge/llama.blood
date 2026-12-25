# Blood-Llama (`llama.blood`) End-to-End Build Checklist

Canonical 18-item milestone checklist exported from the design session (`parity/checklist.json`).
Check off items only after passing their corresponding parity gate in `docs/HANDOFF_AND_PARITY.md`.

## 1. Setup & GGUF Parser

- [x] **#1 — Initialize Blood project & download reference GGUF**
  - Grab a small F32 Llama-architecture model (e.g. TinyStories-15M) and record reference outputs from llama.cpp at temp=0
- [x] **#2 — Implement safe binary reader for GGUF v3 header**
  - Validate magic bytes ('GGUF'), version, tensor count, and metadata KV count with strict bounds checks
- [x] **#3 — Parse GGUF metadata & tensor info table**
  - Extract model hyperparams (vocab size, layers, heads, RoPE freq) and byte offsets for every weight tensor
- [x] **#4 — Wire up weight loading (mmap or buffered slice)**
  - Map tensor offsets into read-only views; verify alignment padding (default 32 bytes)

**G1 passed 2026-12-23** (Blood 0.0.19, Clang 21.1.8, WSL Ubuntu). `./blood.sh test`: `picked=6 executed=6 passed=6 failed=0`, covering `synthetic_valid.gguf`, `stories15M.gguf` (57 F32 tensors) and all 20 malformed files. `bash parity/run_parity.sh`: `Baseline parity checks PASSED.`

## 2. Tokenizer & F32 Math

- [x] **#5 — Implement BPE / SentencePiece tokenizer**
  - Read vocab and merge scores directly from GGUF metadata; verify encode/decode round-trips against llama.cpp
- [x] **#6 — Define a ComputeBackend effect interface**
  - Use Blood's needs/provide so the forward pass is decoupled from CPU, Wasm, or FFI GPU implementations
- [x] **#7 — Implement core F32 tensor primitives**
  - Matrix-vector multiply (GEMV), RMSNorm, Softmax, SiLU, and Rotary Positional Embeddings (RoPE)

**G2 passed 2026-12-23.** All 336 tokenizer cases in `ref_tokenizer.json` encode exactly as llama.cpp does and decode back; `compare-tokens --field prompt` exits 0. Byte-level BPE followed the same day: GPT-2, SmolLM, Llama 3 and Qwen2 vocabularies match on 356 texts each, with and without special tokens.

## 3. Transformer & KV Cache

- [x] **#8 — Build the Llama Transformer block**
  - Attention (Q/K/V projections + Grouped-Query Attention) and SwiGLU feed-forward network
- [x] **#9 — Implement the KV Cache & Prefill/Decode loop**
  - Store past K/V projections per layer so decode generates one token at a time without recomputing history
- [x] **#10 — Pass the Golden Parity Test**
  - Confirm logits and greedy-decoded text match llama.cpp token-for-token on your reference F32 model

**G3 passed 2026-12-23.** `compare-logits --tier exact`: `passed: true`, 32 steps, `max_abs_diff 0.0`. `compare-tokens`: 32 of 32 tokens and the prompt match.

## 4. Quantization & Speed

- [x] **#11 — Add Q8_0 and Q4_K_M dequantization kernels**
  - Start with Q8_0 (simplest block format), then Q4_K_M; fuse dequantize + dot-product in the inner loop
- [x] **#12 — Parallelize matrix-vector multiplies**
  - Split output rows across CPU threads and lean on Blood's compiler-proven bounds checks for SIMD vectorization

**#11 passed 2026-12-23.** `quant_vectors.json` tests pass, and `parity-suite --tier exact` passes over 384 steps each (`max_abs_diff 0.0`) for stories15M (`F32`, `Q8_0`, `Q4_0`) and stories110M (`F16`, `Q8_0`, `Q6_K`, `Q4_K_M`). Logits are the same with 1, 3 and 16 threads.

**#12 and G4 passed 2026-12-23.** `./blood.sh bench tests/kernel_bench.blood`, median time for one 768-value row: F32 21 ns, F16 22 ns, Q8_0 21 ns, Q4_0 46 ns, Q4_K 24 ns, Q6_K 36 ns. ggml's `vec_dot` over one long row (so partly limited by memory), per 768 values: 60, 42, 26, 30, 63 and 63 ns.

**P5 passed 2026-12-23.** `bench-suite` times prompts of 512 tokens (`pp`) and 128 generated tokens (`tg`), after 0 and 512 tokens of context, on 1 and 8 threads, in turns with `llama-bench` from the same llama.cpp commit as the parity reference. `parity/bench_history.jsonl` holds five commits, from before the first speed work (`b169430`, one thread) to `79558a3`; the first three were measured with the bench tool adapted to their older code. The last run: `{"passed": true, "measured": 32, "recorded": true}`. Two later commits, `9c2725e` (attention shared among threads) and `88ce1c3` (four prompt tokens per row), passed the same way. All 3 KV invariants in `tests/verify_kv.blood` are proved.

## 5. Sampling, CLI & Server

- [x] **#13 — Implement token samplers**
  - Temperature, Top-K, Top-P (nucleus), Min-P, and repetition penalty
  - Passed 2026-12-23: `./blood.sh test` compares 38 settings x 32 steps with llama.cpp's own sampler chain (candidates, logit bits and picks), and `sampler-suite` reports `identical: true` for all 4 seeded runs of up to 200 tokens on both stories15M Q4_0 and SmolLM2 Q4_K_M
  - Extended 2026-12-23 to every step in any order, with `min_keep`, adaptive-p, infill and custom DRY breakers: `api_suite.py --set samplers` gives the same replies as `llama-server` for all 172 requests, 150 of them with random settings
- [x] **#18 — Implement chat templates**
  - Format messages exactly as llama.cpp does for the template named in the model's metadata; refuse templates that aren't recognized
  - Passed 2026-12-23: `./blood.sh test` compares 55 formats x 15 conversations and 1,648 template sources with llama.cpp. `llama-blood-cli --chat` gives the same prompt and reply tokens as llama.cpp for 3 SmolLM2 conversations rendered with its real Jinja template
- [x] **#14 — Build the streaming CLI (llama-blood-cli)**
  - Use @derive for CLI flags and stream decoded tokens to stdout as they are generated
  - Passed 2026-12-23: reading stdout unbuffered over three runs (emoji, Chinese, English) gave 61, 30 and 201 separate chunks, every one valid UTF-8
- [x] **#15 — Build OpenAI-compatible HTTP server (llama-blood-server)**
  - Expose /v1/chat/completions with Server-Sent Events (SSE) using Blood's built-in HTTP and structured concurrency
  - Passed 2026-12-23: against a live server on 127.0.0.1, `verify-sse` exits 0 and `server-suite` reports `identical: true` for 11 conversations, streamed and not. Hostile requests (bad JSON, 200,000 nested arrays, 3 MB bodies) get errors, and decoding stops when the client leaves

## 6. Verification & Backends

- [x] **#16 — Write property tests & model checks**
  - Fuzz the GGUF parser with malformed byte streams and use verify on KV-cache eviction / context shifting invariants
  - Parser half passed 2026-12-23: 20 million generated files (`tests/fuzz_gguf.blood`, native release build) either loaded or gave a typed error. Whatever loaded was then used: tokenizer, chat template, model, cache shifts, sampler and server loader. No traps or hangs
  - KV half passed 2026-12-23: shift, truncate and clear match llama.cpp's logits bit for bit on 5 models, and `tests/verify_kv.blood` proves 5 invariants over every reachable state for capacities 1–6 with up to 2 protected tokens. Larger caches are not covered by the proof
- [x] **#17 — Compile to WebAssembly or attach GPU FFI**
  - Provide a Wasm build for in-browser small models, or bind Metal/CUDA/Vulkan kernels behind your ComputeBackend effect
  - Passed 2026-12-23 (WebAssembly; no GPU backend): `node tools/web/check.mjs` finds every logit bit-identical to llama.cpp over 32 greedy tokens for stories15M F32 (1,024,000 logits), stories15M Q4_0 (1,024,000) and SmolLM2 Q4_K_M (1,572,864). SmolLM2 also answered a chat message in Chrome
  - GPU passed 2026-12-24 (NVIDIA RTX 5070 Laptop, `tools/cuda`): with `--gpu-layers 999`, `parity-suite --tier exact` reports `max_abs_diff 0.0` on 65 of 65 models. 33 of them ran every layer on the GPU; the others have formats or parts that it leaves to the CPU. The command line and the server gave the same text and log probabilities with and without the GPU
  - Every format and architecture on the GPU, passed 2026-12-24: `parity-suite --tier exact` with `--gpu-layers 999` reports `max_abs_diff 0.0` on 65 of 65 models, and all 65 ran every layer on the GPU, including Gemma 2 and three mixtures of experts. The limit on Gemma 2's scores gives the CPU's bits for every F32 value from 2^-31 to 22
  - Image and audio models on the GPU, passed 2026-12-24: with SmolVLM 256M (vision model in Q8_0 and in F16) and Llama 3.2 1B with Ultravox's audio model, `llama-blood-cli --logits-out` writes the same bytes with `--gpu-layers` 0 and 99. A sound of up to 30 seconds takes 2.9 s instead of 11.6 s

## 7. Wider Coverage

Work after the 18 planned items, towards everything llama.cpp's CPU backend and server can do.

- [x] **More architectures:** `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3` and `phi3`, with linear, YaRN, LongRoPE and Llama 3 RoPE scaling
  - Passed 2026-12-23: `parity-suite --tier exact` reports `max_abs_diff 0.0` for Llama-3.2-1B Q4_K_M, Qwen2.5-0.5B Q4_K_M, Qwen3-0.6B Q8_0, Gemma-3-270m Q8_0 and the 15 tiny models from `parity/make_models.py`. Context shifts on those 15 match too, and 160,000 generated files loaded or were refused without a crash
- [x] **20 more architectures:** `internlm2`, `xverse`, `baichuan` (7B), `maincoder`, `smollm3`, `mistral3`, `granite`, `granitemoe`, `minicpm`, `arcee`, `ernie4_5`, `qwen`, `exaone`, `exaone4`, `seed_oss`, `olmo2`, `olmoe`, `hunyuan-dense`, `hunyuan-moe` and `pangu-embedded`
  - Passed 2026-12-24: `parity-suite --tier exact` on 25 more tiny random models (0.0), on the CPU and with every layer on the GPU; moving the context matches `llama_memory_seq_add` for 19 of them
  - Refused: extra layers that predict further tokens
- [x] **22 more architectures:** `orion`, `starcoder2`, `stablelm`, `olmo`, `nemotron`, `phi2`, `falcon`, `gptneox`, `command-r`, `cohere2`, `plamo`, `gpt2`, `starcoder`, `codeshell`, `chatglm`, `glm4`, `bitnet`, `dbrx`, `bloom`, `mpt`, `refact` and `jais`, and `baichuan` 13B. They bring centered norms, GELU networks without gates, parallel layers, learned positions, ALiBi and heads that rotate only in part
  - Passed 2026-12-24: `parity-suite --tier exact` on all 118 models here, 30 of them new tiny random ones (0.0), on the CPU and with the GPU, which runs every layer of all but `mpt`: the tiny one's size isn't a multiple of 8. Moving the context matches `llama_memory_seq_add` for 22 of the new ones
  - Refused: `mpt` with norms for queries, on which llama.cpp itself aborts, and `glm4` with positions of several parts
- [x] **14 more architectures:** `gpt-oss`, `deepseek`, `glm4moe`, `minimax-m2`, `hy_v3`, `ernie4_5-moe`, `exaone-moe`, `dots1`, `bailingmoe`, `bailingmoe2`, `phimoe`, `arctic`, `jais2` and `plamo3`. They bring experts in some layers only, sigmoid routers, biases for choosing experts, networks beside the experts, and heads that may look at nothing
  - Passed 2026-12-24: `parity-suite --tier exact` on all 134 models, on the CPU and with their layers on the GPU, where only the tiny `mpt` has none because its vectors have 60 values. All 200 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Refused: `ernie4_5-moe` with experts in every few layers, which llama.cpp can't load either, and positions of several parts
- [x] **7 more architectures:** `deepseek2` (DeepSeek 2, 3 and R1), `minicpm3`, `plm`, `afmoe`, `grok`, `cohere2moe` and `smallthinker`. They bring keys and values that are kept in one shorter vector, in both of the layouts that files have, a gate for attention, routers that read a layer's input, and experts with gates and values in one matrix
  - Passed 2026-12-24: `parity-suite --tier exact` on all 148 models, on the CPU and with `--gpu-layers 999`, where 142 of them had layers on the GPU. All 202 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Refused: `afmoe` without a sliding window, on which llama.cpp itself crashes
- [x] **3 more architectures:** `openelm`, `deci` and `apertus`. They bring layers of different sizes, some without attention or a network, and xIELU
  - Passed 2026-12-24: `parity-suite --tier exact` on all 152 models, on the CPU and with `--gpu-layers 999`, where only the tiny `mpt` had no layers on the GPU. `deepseek2`, `minicpm3` and `plm` run on the GPU now too. All 203 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - `expm1f` was compared with glibc's for every number that isn't positive
- [x] **10 more architectures:** `mistral4`, `granite_swa`, `nanbeige`, `mellum`, `laguna`, `flint`, `maion-coder`, `spark2_5`, `step35` and `talkie`. They bring gates for attention, experts that read shorter vectors or have limits, layers that run more than once, and windows listed layer by layer
  - Passed 2026-12-24: `parity-suite --tier exact` on all 169 models, on the CPU and with `--gpu-layers 999`, where only the tiny `mpt` had no layers on the GPU. All 206 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - `log1pf` was compared with glibc's for the numbers from 0 to 2^33. Like llama.cpp, llama.blood doesn't shift the context of `step35`
- [x] **Tokenizers for them:** 91 of llama.cpp's 100 names of BPE pre-tokenizers, with the regular expressions that `parity/gen_splitters.py` takes from its source
  - Passed 2026-12-24: `text-suite --only split` finds all 156,000 random texts split into the same words, and `--only tokens` finds the same tokens for 2,752,432 texts in 16 real vocabularies: random ones, and every token on its own and between other words
  - Refused: `gemma4`, `granite-embed-multi-311m`, `mmbert`, `sarvam-moe`, `whitespace`, `domyn-small`, `kimi-k2`, `nemotron-3.5-embed` and `soprano`
- [x] **4 architectures that fill in masked tokens:** `dream`, `llada`, `llada-moe` and `rnd1`, and `llama-blood-diffusion-cli`. They see the whole text at once, so they bring llama.cpp's products for several vectors at a time, which round differently from those for one
  - Passed 2026-12-24: `parity-suite --tier exact` on all 178 models, on the CPU and with `--gpu-layers 999`, where the tiny `mpt` and these 4 had no layers on the GPU. All 211 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Passed 2026-12-24: with F32, F16 and Q8_0 weights, 240 of 240 texts have the same tokens as those of llama.cpp's `diffusion_generate`, over random settings: all 5 ways to choose tokens, both schedules, noise, and top-k, top-p and temperature. `tests/diffusion_tests.blood` keeps 60 more from `parity/ref_diffusion.cpp`
  - Not the same: `Q4_K` and the other types that llama.cpp packs for several vectors may differ in the last digits here. No full-size model was tried
- [x] **9 architectures that make embeddings (the BERT family):** `bert`, `nomic-bert`, `nomic-bert-moe`, `jina-bert-v2`, `jina-bert-v3`, `neo-bert`, `modern-bert`, `eurobert` and `gemma-embedding`. They read the whole text at once and have no next token; their vectors go through `/embeddings`, and rerankers through `/rerank`
  - Passed 2026-12-24: `parity-suite --tier exact` on all 192 models, on the CPU and with `--gpu-layers 999`, where these architectures had no layers on the GPU: they run on the CPU only. All 212 tests and 13 GPU tests pass
  - Passed 2026-12-24: `embedding_suite.py` finds bit-identical vectors and scores for the 14 tiny models with each kind of pooling, and for 7 real ones: MiniLM and Jina Reranker in F16, and BGE small, Nomic Embed, Nomic Embed MoE, EmbeddingGemma and BGE Reranker in Q8_0
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`). It found one: a sliding window too small to see a neighbour
  - Differences: ModernBERT rerankers that take a decision head in llama.cpp are refused. As with diffusion models, `Q4_K_M` and similar files may differ in the last digits, because llama.cpp packs those matrices for batches
- [x] **13 more architectures:** `llama4`, `qwen2vl`, `qwen3vl`, `qwen3vlmoe`, `paddleocr`, `hunyuan_vl`, `cogvlm`, `deepseek2-ocr`, `llama-embed`, `chameleon`, `grovemoe`, `mimo2` and `kolibri1`. They bring positions with several parts, chunks for windows, experts with helpers, and routers that weigh what experts read. Of those that read pictures this is only the language model: their vision models aren't supported yet
  - Passed 2026-12-24: `parity-suite --tier exact` on all 212 models, on the CPU and with `--gpu-layers 999`, where `llama-embed` and `chameleon` had no layers on the GPU. All 214 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Passed 2026-12-24: Llama 4 past the end of its first chunk, with 13,116 tokens of prompt and 200 generated: identical logits
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`)
  - Refused: `llama-embed` files whose tokens see only earlier ones, `llama4` with a window of 0, and `grovemoe` with fewer helpers than experts for each token. llama.cpp crashes on the last two. No full-size model was tried
- [x] **10 architectures with layers that keep a state:** `mamba`, `mamba2`, `jamba`, `falcon-h1`, `granitehybrid`, `nemotron_h`, `nemotron_h_moe`, `plamo2`, `lfm2` and `lfm2moe`. They bring Mamba's and Mamba 2's scans and LFM2's convolutions (`src/scan.blood`), alone or between layers with attention
  - Passed 2026-12-24: `parity-suite --tier exact` on all 231 models, on the CPU and with `--gpu-layers 999`, where these 10 had no layers on the GPU: they run on the CPU only. All 217 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`)
  - A state can't go back by single tokens, so the server remembers places to go back to, like the checkpoints of `llama-server` (`src/places.blood`). Passed 2026-12-25 for `mamba`, `rwkv7`, `jamba`, `qwen35`, `lfm2`, `deepseek4` and `kimi-linear`, with the usual settings and with few places: 672 requests with changing prompts get the same text as from `llama-server`, and as many tokens are kept. All 257 tests and 13 GPU tests pass, and `parity-suite --tier exact` on all 382 models (0.0), also with `--guesses`
  - The scans use one thread
  - Refused: files without a bias for the convolution, on which llama.cpp crashes, and LFM2 for embeddings. No full-size model was tried
- [x] **12 more architectures:** `rwkv6`, `rwkv6qwen2`, `rwkv7` and `arwkv7`; `qwen3next`, `qwen35`, `qwen35moe`, `kimi-linear` and `bailingmoe3`; `maple`, `sensenova_u1` and `lfm3`. The first four mix each token with the one before it instead of paying attention (`src/rwkv.blood`), and the next five have layers that correct a matrix for each head with every token (`src/deltas.blood`)
  - Passed 2026-12-24: `parity-suite --tier exact` on all 257 models, on the CPU and with `--gpu-layers 999`, where the first nine and `lfm3` had no layers on the GPU: they run on the CPU only. The GPU run found that `sensenova_u1` used the norm weights of each half head's first part for both; the other 256 models had passed, and this one passes since the fix, checked again with 5 others. All 223 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`). It found one that made llama.blood reserve 1 MB before it checked that the file was large enough
  - Of Qwen 3.5 and SenseNova this is only the language model. These layers use one thread. No full-size model was tried
- [x] **11 more architectures:** `gemma3n`, `gemma4`, `gemma-embedding2`, `muse-glimmer`, `muse-spark`, `ricursive`, `beam`, `domynedge`, `clover_moe`, `hrm_text` and `limite`. They bring short vectors for each layer and heads of two sizes (`src/extras.blood`), several streams of vectors that are mixed again (`src/strands.blood`), and stacks that run in turns or read the results of earlier layers (`src/links.blood`)
  - Passed 2026-12-24: `parity-suite --tier exact` on all 290 models, on the CPU and with `--gpu-layers 999`, where only `muse-glimmer` and one form of `ricursive` had layers on the GPU: the others run on the CPU only. The GPU run found that a limit on what a network's gate reads was ignored there, in one model; the other 289 had passed. Such layers stay on the CPU now, and this model and 11 others passed again. All 228 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`)
  - Of Gemma 3n and Gemma 4 this is only the language model. No full-size model was tried
- [x] **11 more architectures:** `t5` and `t5encoder`; `vllm-decision2` and `clef`; `zaya1`; `deepseek32`, `glm-dsa`, `dots3note` and `mistral-large4`; `minimax-m3` and `k2-horizon`. They bring an encoder whose vectors a decoder reads (`src/t5.blood`), heads that make decisions instead of tokens (`src/decide.blood`), layers that keep earlier vectors (`src/delays.blood`), sparse attention with an index (`src/index.blood`) and experts for values (`src/horizon.blood`)
  - Passed 2026-12-24: `parity-suite --tier exact` on all 313 models, on the CPU and with `--gpu-layers 999`, where of these only `minimax-m3` had layers on the GPU: the others run on the CPU only. All 234 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`)
  - `t5encoder` matches `llama_encode`. With `llama_decode`, which llama.cpp's own tools use for it, each token sees only those before it
  - `minimax-m3` runs dense attention, as llama.cpp does without flash attention. Its block-sparse attention isn't implemented. No full-size model was tried
- [x] **14 more architectures:** `metis16`; `qwen3tts`, `moshi`, `pockettts`, `kokoro`, `tiny-voca` and `wavtokenizer-dec`; `zonos3`; `graniteswitch`; `minimax-01`; `kimi-k3` and `kimi-k31`; `inkling2` and `inkling2_loop`. They bring layers that run several times (`src/metis.blood`), models that speak and one that turns codes into sound (`src/speech.blood`, `src/voice.blood`), adapters that tokens choose (`src/adapters.blood`), a matrix for each head (`src/lightning.blood`), layers that read what earlier ones did (`src/routes.blood`, `src/bank.blood`) and scores that depend on distances (`src/inkling.blood`)
  - Passed 2026-12-24: `parity-suite --tier exact` on all 349 models, on the CPU and with `--gpu-layers 999`. All 240 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`)
  - The models that speak give the same logits or vectors as llama.cpp. Nothing here makes sound files from them. No full-size model was tried
- [x] **6 more architectures:** `deepseek4` and `deepseek41`; `hy_v4`, `xing4_0` and `glm5-next`; `qwen4exp`. They bring several streams of vectors for each token (`src/hyper.blood`), attention that looks further back at vectors that each stand for several tokens (`src/press.blood`), and a gate for every number of a stream (`src/qwen4.blood`)
  - Passed 2026-12-24: `parity-suite --tier exact` on all 372 models, on the CPU and with `--gpu-layers 999`, where these architectures had no layers on the GPU: they run on the CPU only. All 241 tests and 13 GPU tests pass, and WebAssembly gives the same tokens for 3 models
  - Fuzzing: 160,000 random and damaged model files are read or refused without a crash (`tests/fuzz_gguf.blood`). It found one that made the loader reserve more memory than the file's size allows
  - Qwen 4 with pictures is untested. No full-size model was tried
- [x] **Guessing ahead (speculative decoding)** in the command line and the server: `--spec-type ngram-simple` and `--model-draft`
  - Passed 2026-12-25: `parity-suite --tier exact` on all 373 models, with `--guesses` and without: `max_abs_diff 0.0`
  - Passed 2026-12-25: 42 runs of `llama-blood-cli` have the same text, tokens and logits with guesses as without: greedy, with a seed and with a full context, for repeats, a smaller model and 4 draft models
  - Passed 2026-12-25: 240 requests to `llama-blood-server` have the same replies with guesses as without
  - Passed 2026-12-25 against `llama-server`, for `ngram-simple` and `draft-simple`: the same text, and the same fields for guesses in `timings`, `/slots`, `/props`, `/metrics` and `generation_settings`
  - Passed 2026-12-25: EAGLE-3, Gemma 4 Assistant and DFlash models in the server: 240 requests have the same replies as without, except that `cached_tokens` can be one lower, because they need the last token read again. They guess the same after a conversation goes back, shifts its context or moves to another slot (`tests/ahead_tests.blood`)
  - Passed 2026-12-25 for `--spec-type draft-mtp`, with which 18 architectures guess, all that llama.cpp can do it for, with their own last layers (`src/scouts.blood`): `draft-suite` finds the guesses of 21 tiny models identical to llama.cpp's, bit for bit. 30 runs of the command line and 400 requests to the server give the same as without guesses, except that `cached_tokens` can be one lower
  - Passed 2026-12-25 with models that have a state, among them DeepSeek 4, which can now go back and so guess too: `parity-suite --tier exact` on all 382 models, with `--guesses` and without. All 254 tests and 13 GPU tests pass
  - Fuzzing: 180,000 random and damaged models that guess for themselves are read or refused without a crash (`tests/fuzz_drafts.blood`). For `mimo2` and `nemotron_h_moe` none was whole, so those two were only refused there
  - No full-size model with such layers was tried
  - Passed 2026-12-25 for `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache` and several types at once (`src/ngrams.blood`): the guesses for 108 made-up cases are llama.cpp's (`parity/ngram_guesses.cpp`), 180 requests get the same text, `draft_n` and `draft_n_accepted` from `llama-server`, and each reads the other's files of counts. 72 runs of the command line and 160 requests to the server give the same as without guesses
  - Difference: `ngram-simple` guesses fewer tokens after wrong guesses, so its `draft_n` differs from llama.cpp's. Each slot has its own table for `ngram-mod`; llama.cpp's slots share one
- [x] **Tokenizers:** the last 9 of llama.cpp's 100 BPE pre-tokenizers, among them those of Gemma 4 and Kimi K2, HybridDNA's tokens for six bases (`src/dna.blood`), and words split at spaces
  - Passed 2026-12-24: `text-suite --only split` finds 51,000 random texts split into the same words, and `--only tokens` finds the same tokens as llama.cpp for 2,004,340 texts in 22 vocabularies, 14 of them small made-up ones: random texts, and every token on its own and between other words
  - llama.cpp itself aborts on two spaces in a row if words are split at spaces and capitals are kept. Only a vocabulary without capitals was compared
- [x] **Tokenizers:** `bert` (WordPiece) and `t5` (unigrams, with SentencePiece's rules for normalizing text)
  - Passed 2026-12-24: 356 texts have the same tokens as in llama.cpp, with and without special ones, for the vocabularies of BGE and of XLM-RoBERTa (Nomic Embed 2). `text-suite --only tokens` finds the same tokens for 601,140 more: random ones, and every token on its own and between other words
- [x] **Tokenizers:** `plamo2`, `plamo3` and `rwkv`
  - Passed 2026-12-24: 356 texts have the same tokens as in llama.cpp for a small made-up vocabulary of each kind. No real vocabulary was tried
- [x] **Mixture-of-experts models:** `qwen2moe`, `qwen3moe` and Mixtral's form of `llama`
  - Passed 2026-12-23: `parity-suite --tier exact` reports `max_abs_diff 0.0` over 384 steps for a tiny model of each kind, and context shifts match. No full-size model was tried
- [x] **More tensor types:** `BF16`, `Q4_1`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, the IQ types, `TQ1_0`, `TQ2_0` and `MXFP4`
  - Passed 2026-12-23: `parity-suite --tier exact` reports `max_abs_diff 0.0` for SmolLM2-135M in Q2_K, Q3_K_S, Q3_K_M, Q3_K_L, Q5_K_S, Q5_K_M, IQ3_XS, IQ3_M and IQ4_XS, and for 24 tiny models with one tensor type each. Decoded rows and row products also match ggml's in `./blood.sh test`
- [x] **The last weight formats:** `NVFP4`, `Q1_0`, `Q2_0` and `F8_E4M3`, matrices with a scale (`.scale`), and matrices that were turned before they were rounded (`prism.hadamard`). Also `grok` with a part of YaRN, and `nemotron_h_moe` with different experts for each layer
  - Passed 2026-12-25: `parity-suite --tier exact` on all 403 models (0.0), also with `--guesses`, 21 of them new. Those 21 also pass with `--gpu-layers 999`, but the new formats, scales and turned matrices run on the CPU. All 258 tests and 13 GPU tests pass
  - Fuzzing: 1,200,000 random and damaged model files are read or refused without a crash. This found that a file could ask for memory for heads and layers that it doesn't have, which is fixed
  - Refused, like in llama.cpp: scales for a last matrix that is the embeddings, and turned matrices in other architectures than `llama`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe` and `qwen3next`
- [x] **Server:** log probabilities, grammars and JSON schemas
  - Passed 2026-12-23: `parity/api_suite.py` finds all 180 replies of `llama-blood-server` identical to those of `llama-server` (SmolLM2-135M F16, `--no-jinja`), streamed and not, with their odds and errors. IDs, dates and measured times are not compared
  - Passed 2026-12-23: `text-suite` finds no difference from llama.cpp in 60,020 schemas, 122,751 JSON values and 7,506 grammars. Each grammar was followed for up to 12 tokens, comparing which of the 49,152 tokens it allows. llama.cpp did not finish 2 more grammars, which llama.blood refuses
- [x] **Jinja templates:** the engine, and finding out what a template supports
  - Passed 2026-12-23: `text-suite` finds 216,893 of 216,900 renders identical to llama.cpp's, errors included: random templates and the ones in its `models/templates/`. llama.cpp didn't finish the other 7 (endless or out of memory), which llama.blood stops with an error. All 6,082 capability checks are the same
- [x] **Server and CLI:** use the Jinja templates; tool calls and reasoning
  - Passed 2026-12-23: `parity/api_suite.py --set chat` finds all 172 replies of `llama-blood-server` identical to those of `llama-server` for SmolLM2-135M F16, Qwen2.5-0.5B Q4_K_M, Llama-3.2-1B Q4_K_M, Qwen3-0.6B Q8_0 and Gemma-3-270m Q8_0, streamed and not: tool calls, thoughts and their limits, continued replies, and errors. llama.blood keeps the whole context of a model with a sliding window (Gemma), so `llama-server` ran with `--swa-full`. Without it, `llama-server` forgets old tokens and reports fewer `cached_tokens`
  - Passed 2026-12-23: with `--no-jinja`, all 180 replies of `parity/api_suite.py` are still identical
- [x] **Server:** several replies at once and prompt progress
  - Passed 2026-12-23: all 36 replies of `api_suite.py --set replies` and all 24 of `--set progress` are identical to those of `llama-server` (SmolLM2-135M F16). With several replies, llama.cpp computes the next token of each as one batch, which changes the last digits of the odds, so those are compared to 2 decimals. llama.blood's odds are exactly the ones that `llama-server` gives for the same seeds one at a time
  - Passed 2026-12-23: the same 36 and 24 for Gemma-3-270m Q8_0, with `llama-server --swa-full`
- [x] **Server:** `verbose` and `response_fields`
  - Passed 2026-12-23: all 98 replies of `api_suite.py --set verbose` are identical to those of `llama-server`, streamed and not, for SmolLM2-135M F16 (also with `--no-jinja`), Qwen3-0.6B Q8_0, Llama-3.2-1B Q4_K_M and Gemma-3-270m Q8_0. The fields of `__verbose` are compared in order. The N in the grammar rules named `until-N` is not compared: it depends on the C++ compiler that built llama.cpp
- [x] **Server:** text completion, tokens and what the server says about itself
  - Passed 2026-12-23 against `llama-server`: `api_suite.py --set raw` (`/completion`, `/v1/completions`) 322 of 322 replies identical, `--set see` (`/tokenize`, `/detokenize`, `/apply-template`, `/props`, `/slots`, errors) 129 of 129, both with SmolLM2-135M F16, and `--set infill` 30 of 30 with Qwen2.5-0.5B Q4_K_M
  - Without their options, embeddings, reranking and audio give the errors that `llama-server` gives
- [x] **Server:** Anthropic's `/v1/messages` and OpenAI's `/v1/responses`
  - Passed 2026-12-23 against `llama-server`: `api_suite.py --set messages` (350 replies) and `--set responses` (392) are identical for SmolLM2-135M F16, Qwen3-0.6B Q8_0 and Qwen2.5-0.5B Q4_K_M, streamed and not: tools, thoughts, stop strings, token counts and errors
- [x] **Server:** which slot a prompt gets, `--cache-ram`, and ending the thinking of a running reply
  - Passed 2026-12-23: the two sets above ran with 2 slots, so their `cached_tokens` show that both servers pick the same ones. With `--cache-ram 8192` on both and SmolLM2, 741 of 742 are identical. The other one follows a prompt that is too long, which `llama-server` gives a slot before it refuses it; `llama-blood-server` refuses it first
  - Conversations that come back from memory give the same replies (`tests/slot_tests.blood`, also for Gemma's sliding window)
- [x] **Server:** `/metrics`, and slots saved to files (`--metrics`, `--slot-save-path`)
  - Passed 2026-12-24 against `llama-server`: all 91 replies of `api_suite.py --set kept` are identical for SmolLM2-135M F16. Measured times and file sizes are not compared. The files have llama.blood's own format, so the two servers can't read each other's
  - Files that are cut short, too long, changed in their header or made by another model are refused, and file names can't lead out of the directory (`tests/slot_tests.blood`)
- [x] **Server:** `/embeddings` and `/rerank` (`--embeddings`, `--reranking`, `--pooling`, `--embd-normalize`)
  - Passed 2026-12-24: `parity/embedding_suite.py` finds every number bit-identical to llama.cpp's, reading one token at a time. That is 619,968 numbers for each token's vector with stories15M F32, SmolLM2-135M F16, Qwen3-0.6B Q8_0, Gemma-3-270m Q8_0 and stories110M Q4_K_M, 4,032 with `--pooling last`, and 21 scores of the small `qwen3-rank` model from `make_models.py`
  - Passed 2026-12-24 against `llama-server`: `api_suite.py --set vectors` with `--pooling last` 144 of 144 replies for SmolLM2-135M F16, Qwen3-0.6B Q8_0 and Gemma-3-270m Q8_0, and `--set ranks` 68 of 68. `llama-server` computes at least 2 tokens at once here, which changes its last digits, so numbers are compared to 4 decimals (2 for the Q8_0 models)
  - With the other kinds of pooling, `llama-server` refuses prompts longer than its physical batch. llama.blood has no such limit and takes prompts up to the context size, so those replies differ: 6 of 144 with `mean` and `cls`, and 4 with `none`
  - For `/embeddings` on a reranking server, `llama-server` reads past the end of the score. `llama-blood-server` returns the score
- [x] **Images:** PNG and JPEG files, and vision models with the Idefics 3 projector such as SmolVLM (`--mmproj`, `--image`)
  - Passed 2026-12-24: `vision_suite.py pixels` finds all 22,770 pictures the same as stb_image reads them: PNG and JPEG of every kind, and damaged copies
  - Passed 2026-12-24: `vision_suite.py encode` finds the same tokens and bit-identical vectors as llama.cpp for 28 pictures with SmolVLM-256M (Q8_0 and F16), and the same vectors for 12 with the tiny model of `make_models.py`
  - Passed 2026-12-24 against `llama-server`: all 107 replies of `api_suite.py --set images` are identical for SmolVLM-256M with a Q8_0 and an F16 vision model, streamed or not. `llama-server` ran with flash attention in the vision model only, because its `-fa off`, which the text model needs here, would turn it off in both
  - Damaged pictures and vision models are read or refused without a crash (`tests/vision_tests.blood`)
  - Differences: images come only as `data:` URLs, because the server neither downloads them nor reads them from its disk (`--media-path`). There is no video, and `/embeddings` and `/rerank` refuse images. Attention is always computed the way of llama.cpp's flash attention, its default. Models that cut a tile into fewer than 64 patches are refused, because llama.cpp computes those in another way
- [x] **Audio:** WAV, FLAC and MP3 files, and audio models with the Ultravox projector (`--mmproj`, `--audio`)
  - Passed 2026-12-24: `sound_suite.py samples` finds the same samples as llama.cpp's miniaudio for 52,399 of 52,400 files: every format, up to 254 channels, and damaged copies. The other one is a small damaged file that claims 268 million samples. llama.blood refuses files with more than 345,600,000 samples over all channels, an hour of stereo at 48 kHz
  - Passed 2026-12-24: `sound_suite.py encode` finds the same tokens and bit-identical vectors as llama.cpp for 9 sounds with Ultravox (F16, for Llama 3.2 1B), and for 44 with tiny models
  - Passed 2026-12-24 against `llama-server`: all 94 replies of `api_suite.py --set audio` are identical, for a tiny audio model beside SmolLM2-135M and for Ultravox beside Llama-3.2-1B
  - Damaged sounds and audio models are read or refused without a crash (`tests/sound_tests.blood`)
  - Difference: `llama-server` ends with a failed assertion if a prompt ends with a sound. `llama-blood-server` answers
- [x] **Server:** `/v1/audio/transcriptions`, and forms (`multipart/form-data`) on every page
  - Passed 2026-12-24 against `llama-server`: all 158 replies of `api_suite.py --set forms` are identical: recordings, streams, settings given as texts, and forms with something wrong
  - Difference: a `temperature` in a form can't be hexadecimal, `inf` or `nan`. The prompts that llama.cpp has for LFM2, LFM3 and VibeVoice are missing, because llama.blood doesn't run those audio models
