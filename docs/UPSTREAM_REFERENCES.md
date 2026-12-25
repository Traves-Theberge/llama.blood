# Upstream Reference Map for `llama.blood` Parity

Compiled December 2026 against the `ggml-org` and `anomalyco/blood` repository layouts.

## 1. GGUF Format, Tensor Types & Quantization (`ggml-org/ggml`)
- **GGUF Specification:** `https://github.com/ggml-org/ggml/blob/master/docs/gguf.md` — layout, `general.alignment`, endianness, key/tensor naming limits.
- **Tensor Type Enum:** `https://github.com/ggml-org/ggml/blob/master/include/ggml.h` — canonical `enum ggml_type` IDs.
- **Block Structs:** `https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h` — packed quantization structs and block constants. (Note clang 22+ `-std=gnu23` `static_assert` issue #1662.)
- **Reference Dequant/Quant Math:** `https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c` — authoritative CPU math for `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `get_scale_min_k4`.
- **GGUF CVE Write-up (CVE-2024-25664..25668):** `https://www.databricks.com/blog/ggml-gguf-file-format-vulnerabilities`

## 2. Model Graphs, RoPE, KV Cache & Loader (`ggml-org/llama.cpp`)
- **Model Loader:** `src/llama-model-loader.cpp` — real-world metadata override and tensor validation behavior.
- **Llama Graph & Tensor Names:** `https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp`
- **Architecture & KV Registries:** `src/llama-arch.h`, `src/llama-arch.cpp` (`LLM_ARCH_NAMES`, `LLM_KV_NAMES`, `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS`).
- **RoPE Layout Rules:** `https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md` (adjacent vs. NeoX split-half, `ggml_rope_ext`, `ggml_rope_set_offset`).
- **KV Cache:** `https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp`, `src/llama-kv-cells.h` (plus `src/llama-kv-cache-iswa.cpp` for hybrid/sliding variants).

## 3. Tokenizer, Sampling, Chat Templates, Grammars & Server
- **Tokenizer & Unicode:** `src/llama-vocab.cpp`, `src/llama-vocab-regex.cpp`, `src/unicode-data.cpp`.
- **Sampler Chain:** `https://github.com/ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp` (renamed from older `llama-sampling.cpp`).
- **CLI Defaults:** `https://github.com/ggml-org/llama.cpp/blob/master/tools/completion/README.md` and `tools/cli/README.md`.
- **Chat Templates:** `src/llama-chat.cpp` + Hugging Face `https://huggingface.co/docs/transformers/chat_templating` and `https://huggingface.co/docs/transformers/chat_templating_writing`.
- **GBNF / JSON Schema (optional):** `https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md`, `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp`.
- **HTTP Server:** `https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md`.
- **OpenAI Streaming Reference:** `https://developers.openai.com/api/reference/chat-completions/overview/` and `https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/`.

## 4. Parity & Benchmark Harnesses (`ggml-org/llama.cpp`)
- **Logits / KL Divergence:** `https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md` (`--kl-divergence-base`, `--kl-divergence`, `Same top p`).
- **Throughput Benchmarks:** `https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md` (`pp`, `tg`, `-d`).
- **Targeted Tests:** `tests/test-tokenizer-1-bpe`, `tests/test-backend-ops`, `tests/test-tiled-mulmat.cpp`, `tests/test-llama-archs`.

## 5. Blood Language Offline Cards & Repo (`anomalyco/blood`)
- Repo: `https://github.com/anomalyco/blood` (`https://blood-lang.org/`)
- Offline cards (run on installed `blood` binary): `blood guide`, `blood guide std`, `blood guide ownership`, `blood guide bytes`, `blood guide effects`, `blood guide perf`, `blood guide concurrency`, `blood guide testing`, `blood guide ffi`, `blood guide traps`.
- CI-verified examples: `examples.blood` in `anomalyco/blood`.
- Known drift note: check open issue #952 regarding workspace `caps` vs. `docs/guide/packages.md`.
