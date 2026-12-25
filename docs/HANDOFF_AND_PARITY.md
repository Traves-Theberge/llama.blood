# `llama.blood` — Full Engineering Handoff & Parity Verification Specification

**Target Language:** Blood (`anomalyco/blood`, `blood-lang.org`) — early pre-alpha systems language (LLVM native + Wasm)
**Reference Implementation:** `llama.cpp` (`ggml-org/llama.cpp`) & `ggml` (`ggml-org/ggml`)
**Document Date:** December 23, 2026
**Companion Harness:** `parity/llama_blood_parity.py` (Python 3.10+ stdlib only; optional `llama-cpp-python` for `dump-ref`)

---

## 1. Executive Summary & Architectural Boundaries

`llama.blood` is a memory-safe, zero-GC implementation of the `llama.cpp` inference stack designed to eliminate C/C++ parser and HTTP-server memory vulnerabilities while preserving drop-in model, tokenizer, quantization, and OpenAI-compatible API compatibility.

**Pure-Blood Core (stays 100% memory-safe):**
- GGUF v3 binary header, metadata KV, and tensor-table parser (`src/gguf.blood`)
- Borrowed, zero-copy weight slices (`src/weights.blood`)
- SentencePiece / GPT-2 BPE tokenizer & streaming UTF-8 decoder (`src/tokenizer.blood`)
- Llama Transformer graph, RoPE, GQA, SwiGLU, and KV-cache scheduler (`src/model.blood`)
- Sampler pipeline (`src/sampler.blood`)
- Streaming CLI (`tools/cli/main.blood`) and HTTP/SSE server (`src/server.blood`)
- CPU F32 & quantized (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) kernels (`src/backend.blood`)
- Property-based fuzz tests (`tests/fuzz_gguf.blood`) and finite-state KV proofs (`tests/verify_kv.blood`)

**Optional FFI Boundary (Phase 6 only):**
- GPU kernels (CUDA, Metal, ROCm, Vulkan, or WGSL) behind a single `layer GpuBackend: ComputeBackend` adapter.

**First Milestone Principle** (met on December 23, 2026): Do **not** touch quantization, threads, HTTP, Wasm, or GPU code until a single unquantized `F32` Llama-architecture model (e.g., `stories15M-f32.gguf` or `SmolLM-135M-F32.gguf`) runs on CPU with `temp = 0` and passes exact token-for-token and logit parity against `llama.cpp`.

---

## 2. Repository Layout

```text
llama.blood/
├── README.md, AGENTS.md, CLAUDE.md, THIRD_PARTY_NOTICES.md
├── blood.sh                # Runs `blood` on a mirror of the project (needed under WSL)
├── docs/                   # This document, the checklist and upstream references
├── parity/                 # llama_blood_parity.py, run_parity.sh, checklist.json and reference fixtures
├── src/
│   ├── main.blood          # llama-blood-cli: flags, streaming output, `provide` wiring
│   ├── server.blood        # Chat requests, generation and JSON shapes of llama-blood-server
│   ├── gguf.blood          # Strict GGUF v3 loading via the `gguf` package
│   ├── weights.blood       # Borrowed tensor slices from the model file
│   ├── tokenizer.blood     # SentencePiece and BPE; bpe.blood and unicode.blood split text
│   ├── chat.blood          # llama.cpp's 55 built-in chat formats
│   ├── backend.blood       # ComputeBackend service and its F32 kernels
│   ├── backend_single.blood # The kernels on one thread, for WebAssembly and tests
│   ├── crew.blood          # The kernels on several threads
│   ├── quant.blood         # Kernels for every tensor type; the rarer ones are unpacked by blocks.blood and grids.blood
│   ├── fma.blood, mathf.blood # Exact fused multiply-add, exp, log, pow, sin and cos
│   ├── kv.blood            # Which token each KV cache cell holds; shift, truncate, clear
│   ├── model.blood         # Llama transformer, prompts in batches
│   ├── sampler.blood       # llama.cpp's sampler chain and Mirostat
│   ├── grammar.blood       # GBNF grammars: which tokens may come next
│   ├── schema.blood        # JSON schemas to grammars
│   ├── json.blood          # JSON values that keep their order, printed like llama.cpp does
│   └── mt19937.blood       # `std::mt19937`, so that seeds give the same tokens
├── tests/                  # Unit, golden, fuzz and proof tests
└── tools/
    ├── parity/             # Runs saved token sequences for the harness
    ├── server/             # llama-blood-server's HTTP routes, queue and `main`
    ├── text/               # Runs JSON, schema and grammar cases for the harness
    └── web/                # WebAssembly build, page and its checks
```

---

## 3. Detailed Implementation Specification (Phases 1–6 / Items 1–18)

### Phase 1 — Setup & Safe GGUF v3 Parser (Items 1–4)

1. **Header & Endianness:**
   - Four sequential sections: `header -> metadata KV pairs -> tensor info table -> aligned tensor data`.
   - `magic = [0x47, 0x47, 0x55, 0x46]` (`"GGUF"`), `version: u32` (`3`), `tensor_count: u64`, `metadata_kv_count: u64`.
   - Little-endian default; v3 permits big-endian (no explicit header flag — infer only if byte-swapped `version == 3`, or explicitly reject big-endian in v0.1).
2. **Strings & Keys:**
   - GGUF strings are `len: u64` + `len` raw UTF-8 bytes **with no null terminator**.
   - Metadata keys: ASCII `lower_snake_case` dot-segments, `<= 65,535` bytes; reject duplicates.
   - Tensor names: `<= 64` bytes; reject duplicates.
3. **Metadata Value Types (`gguf_metadata_value_type`):**
   - `0=UINT8`, `1=INT8`, `2=UINT16`, `3=INT16`, `4=UINT32`, `5=INT32`, `6=FLOAT32`, `7=BOOL` (byte must be `0` or `1`), `8=STRING`, `9=ARRAY`, `10=UINT64`, `11=INT64`, `12=FLOAT64`.
   - For `ARRAY`: read `elem_type: u32` and `count: u64`. Forbid nested `ARRAY` (`elem_type == 9`). Enforce hard caps and verify remaining file bytes before allocating.
4. **Defensive Mapping Against Historical GGUF CVEs:**

| Vulnerability | Bug Class in C | Required Guard in `src/gguf.blood` |
| :--- | :--- | :--- |
| `CVE-2024-25664` | Unchecked `n_kv` multiplication wrap | Hard cap `MAX_KV_COUNT` + checked arithmetic + remaining-bytes check |
| `CVE-2024-25665` | Unchecked string length (`len + 1`) wrap | Hard cap `MAX_STRING_BYTES` + bounds check `pos + len <= file_len` + UTF-8 check |
| `CVE-2024-25666` | Unchecked `n_tensors * sizeof(info)` wrap | Hard cap `MAX_TENSOR_COUNT` + checked arithmetic |
| `CVE-2024-25667` | Unchecked `arr.n * GGUF_TYPE_SIZE[t]` wrap | Hard cap `MAX_ARRAY_LEN` + checked multiply vs. remaining bytes |
| `CVE-2024-25668` | Unchecked `arr.n * sizeof(gguf_str)` wrap | Verify `count * 8 <= remaining_bytes` before allocating string array |

5. **Tensor Info Table & Alignment:**
   - Fields: `name`, `n_dimensions: u32` (`1..=4`), `dims[n_dimensions]: u64` (all `> 0`, inner-to-outer `ne0, ne1, ...`), `ggml_type: u32`, `offset: u64` (relative to `data_base`).
   - `general.alignment`: `u32`, positive multiple of `8`, defaulting to `32` if absent.
   - Compute `data_base = align_up(cursor_pos, alignment)` using checked math.
   - For every tensor: verify `ne0 % block_elems == 0`, `offset % alignment == 0`, and `data_base + offset + expected_bytes <= file_len`. Reject overlapping tensors and a file that ends before the final tensor's alignment padding.
6. **Required Llama Metadata Keys:**
   - `general.architecture` (one of those in `src/config.blood`), `general.alignment` (default `32`)
   - `llama.block_count` (`n_layers`), `llama.embedding_length` (`dim`), `llama.feed_forward_length` (`hidden_dim`)
   - `llama.attention.head_count` (`n_heads`), `llama.attention.head_count_kv` (`n_kv_heads`, defaults to `n_heads`)
   - `llama.attention.layer_norm_rms_epsilon` (`rms_eps`), `llama.rope.freq_base` (`rope_theta`)
7. **Weight access (`src/weights.blood`):**
   - Functions take the whole file as a borrowed `[u8]` and return borrowed slices, with no copying. The caller decides where the bytes come from: an in-memory buffer now, OS `mmap` or a browser-fetched buffer later.
   - This is not a service because Blood rejects a layer op that returns a borrow of its own state (`view_escapes`).
8. **Parser implementation:** `src/gguf.blood` uses `inspect_strict` from Blood's first-party `gguf` package, then requires version 3 and a known architecture. The guards above still apply and are tested against `parity/fixtures/malformed/`.

---

### Phase 2 — Tokenizer & `ComputeBackend` Effect (Items 5–7)

1. **Tokenizer (`src/tokenizer.blood`):**
   - Read `tokenizer.ggml.tokens` (string array), plus `tokenizer.ggml.scores` (SentencePiece) or `tokenizer.ggml.merges` (GPT-2 BPE), and special token IDs (`bos`, `eos`, `add_bos_token`).
   - Encode: normalize leading space marker (`▁` for SentencePiece), iteratively merge highest-score (SentencePiece) or lowest-rank (BPE) adjacent pair, map unknown bytes to `<0xXX>` byte-fallback tokens.
   - Decode: reverse `▁` -> space and `<0xXX>` -> raw byte; maintain a streaming UTF-8 buffer across token boundaries so multi-byte code points never emit replacement garbage mid-character.
   - Reference truth: `ggml-org/llama.cpp/src/llama-vocab.cpp`, `src/llama-vocab-regex.cpp`, `src/unicode-data.cpp`.
2. **`ComputeBackend` Service (`src/backend.blood`):**
   - Core operations: `matvec`, `rmsnorm`, `rope`, `softmax`, `silu_mul`.
   - `forward_token(...)` declares `needs { ComputeBackend }` and takes the weights as borrowed slices; `main` and tests supply `provide { CpuF32 }` (or `CpuQuant`, `GpuBackend`).
3. **Reference F32 Primitives:**
   - **GEMV:** `y[r] = sum_{c=0..cols-1} W[r, c] * x[c]` where GGUF `dims[0] = cols`, `dims[1] = rows`.
   - **RMSNorm:** `out[i] = w[i] * x[i] / sqrt(mean(x^2) + eps)`.
   - **RoPE:** `omega_i = theta^(-2i / head_dim)`, `alpha = pos * omega_i`, rotate pair `(v0, v1) -> (v0*cos - v1*sin, v0*sin + v1*cos)`. Confirm classic adjacent vs. split-half NeoX layout per model.
   - **Softmax:** subtract `m = max(x)` first, exponentiate `exp(x[i] - m)`, divide by sum.
   - **SwiGLU:** `silu(g) = g / (1 + exp(-g))`, `out[i] = silu(gate[i]) * up[i]`.

---

### Phase 3 — Transformer Block, KV Cache & Golden Parity (Items 8–10)

1. **Per-Layer Forward Order (`src/model.blood`):**
   1. `xb = rmsnorm(x, blk.{l}.attn_norm.weight, rms_eps)`
   2. `q = W_q * xb`, `k = W_k * xb`, `v = W_v * xb` (`attn_q`, `attn_k`, `attn_v`)
   3. Apply `rope` in-place to `q` and `k` at sequence position `pos`
   4. Write `k`, `v` into KV cache slot `[l][pos]`
   5. Grouped-Query Attention (GQA): `h_kv = h / (n_heads / n_kv_heads)`; score `s[t] = dot(q_h, K[l, t, h_kv]) / sqrt(head_dim)` for `t in 0..=pos`; `softmax(s)`; weighted sum of `V[l, t, h_kv]`; project with `blk.{l}.attn_output.weight`
   6. Residual: `x += attn_out`
   7. `xb = rmsnorm(x, blk.{l}.ffn_norm.weight, rms_eps)`
   8. `gate = W_gate * xb`, `up = W_up * xb`, `mid = silu_mul(gate, up)`, `ffn_out = W_down * mid` (`ffn_gate`, `ffn_up`, `ffn_down`)
   9. Residual: `x += ffn_out`
2. **Output Head:** `xb = rmsnorm(x, output_norm.weight, rms_eps)`, project via `output.weight` (fallback to `token_embd.weight` when tied).
3. **Flat Pre-Allocated KV Cache:**
   - Contiguous `[f32]` buffers sized `n_layers * max_seq_len * n_kv_heads * head_dim` (zero per-token heap allocation).
   - Prefill the prompt in batches that give each token the same bits as alone; then decode one token at a time using `0..=pos`.
4. **Hard Gate — Golden Parity Test (`tests/golden_parity.blood`):**
   - Must match `ref_step0_logits.f32` and `ref_golden.json` from `llama.cpp` within **G3** thresholds before starting Phase 4.

---

### Phase 4 — Quantization & CPU Performance (Items 11–12)

Canonical block definitions live in `ggml-org/ggml/include/ggml.h`, `src/ggml-common.h`, and `src/ggml-quants.c`. Precomputed deterministic test vectors are in `parity/fixtures/quant_vectors.json` (`seed=20261223`).

| `ggml_type` | ID | Block Elems | Block Bytes | Exact Layout & Reconstruction Formula |
| :--- | :--- | :--- | :--- | :--- |
| `F32` | `0` | `1` | `4` | IEEE 754 binary32 LE |
| `F16` | `1` | `1` | `2` | IEEE 754 binary16 LE (verify subnormals/Inf/±0 against `fp16_to_f32` vectors) |
| `Q4_0` | `2` | `32` | `18` | `d: f16 (2B)`, `qs[16]`. `y[j] = ((qs[j] & 0xF) - 8) * d`, `y[j+16] = ((qs[j] >> 4) - 8) * d` |
| `Q8_0` | `8` | `32` | `34` | `d: f16 (2B)`, `qs[32]: i8`. `y[i] = qs[i] * d` |
| `Q4_K` | `12` | `256` | `144` | `d: f16 (2B)`, `dmin: f16 (2B)`, `scales[12]`, `qs[128]`. Unpack 8 `(sc, m)` pairs via `get_scale_min_k4`. Reconstruction **SUBTRACTS**: `d * sc * q - dmin * m` |
| `Q6_K` | `14` | `256` | `210` | `ql[128]`, `qh[64]`, `scales[16]: i8`, `d: f16 (2B)`. Unpack 6-bit unsigned `0..63`, **SUBTRACT `32`**, scale by `d * sc[...]` |

**Critical details:**
- Real `Q4_K_M` GGUF files commonly mix `Q4_K`, `Q6_K`, `Q8_0`, and `F32`/`F16` tensors — always dispatch per-tensor on `info.ggml_type`.
- Fuse dequantization + dot product in the inner loop; never materialize full F32 weight matrices in RAM.
- Row-partition `matvec` across CPU workers and benchmark via `blood bench` / `blood profile` and `llama-bench`.
- Next optimization step after parity: quantize activations `x` to `Q8_0` / `Q8_K` once per layer before GEMV.

---

### Phase 5 — Sampling, Streaming CLI & HTTP/SSE Server (Items 13–15, 18)

1. **Sampler Chain (`src/sampler.blood`):** `llama.cpp`'s default order, ported from `src/llama-sampler.cpp`: penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, dynamic temperature, then a draw with `std::mt19937`. Mirostat 1 and 2 replace everything but the temperature. A grammar (`src/grammar.blood`) is asked as in llama.cpp: first about the picked token alone, and only if it is refused about all of them.
2. **CLI (`tools/cli/main.blood` — `llama-blood-cli`):** `@derive` CLI flag parsing (`-m/--model`, `-p/--prompt`, `-n/--max-tokens`, `-t/--temp`) + streaming UTF-8 piece output to stdout.
3. **HTTP/SSE Server (`src/server.blood` — `llama-blood-server`):**
   - Expose `POST /v1/chat/completions` with OpenAI-compatible `chat.completion.chunk` SSE frames (`id`, `object`, `created`, `model`, `choices[0].delta`), terminating with `data: [DONE]\n\n`.
   - Wrap each request in a structured concurrency timeout/cancellation scope so client disconnects stop token generation immediately.
   - Test routing and JSON serialization using Blood's loopback HTTP test pattern (`http.Call.Loopback`), and verify live SSE framing with `python3 parity/llama_blood_parity.py verify-sse`.
   - **Deployment rule:** Do not expose Blood's unaudited TLS directly to the public internet; terminate TLS behind Caddy or nginx.

---

### Phase 6 — Verification, Model Checking & Backends (Items 16–17)

1. **Parser Property Fuzzing (`tests/fuzz_gguf.blood`):**
   - Use Blood shrinking property tests `(seed: u64, mut random: std.Tape)` to feed arbitrary bytes and mutated headers (extreme `tensor_count`, `kv_count`, `array.n`, bad alignments, truncated strings, nested arrays) into `parse_gguf`.
   - Invariant: always returns `Ok` or `Err`; never panics, overflows, or reads out of bounds.
2. **KV-Cache Formal Model Check (`tests/verify_kv.blood`):**
   - Model a small cache (e.g., `cap = 4`, `sink = 1`) with `verify.spec(cache)` and `try_explore`.
   - Check 3 invariants across all reachable append / shift / clear states:
     1. `len <= cap`
     2. Sink token slots (`0..sink`) are never overwritten or evicted
     3. Relative logical positions stay strictly monotonic
3. **Alternative Targets:**
   - **WebAssembly:** requires `wasm-ld`. Pass an in-memory fetched buffer as the model file and run `CpuQuant` for small in-browser models (`stories15M`, `SmolLM-135M`).
   - **GPU FFI:** implement `layer GpuBackend: ComputeBackend` delegating batched `matvec`/attention to CUDA/Metal/Vulkan kernels while keeping parsing, tokenizing, sampling, scheduling, and HTTP in Blood.

---

## 4. P1–P6 Parity Verification Matrix

| ID | Parity Layer | Tool / Test | Pass Criteria |
| :--- | :--- | :--- | :--- |
| **P1** | GGUF v3 Parser & CVE Safety | `parity/llama_blood_parity.py inspect-gguf` + `self-test` + `tests/fuzz_gguf.blood` | Parses `synthetic_valid.gguf` and target models; rejects bad magic, wrong version, huge counts, truncated EOF, nested arrays, bad alignment, and every other file in `parity/fixtures/malformed/`; zero panics under fuzzing |
| **P2** | Tokenizer & Chat Templates | `compare-tokens --field prompt` vs. `ref_golden.json` + `llama.cpp` `test-tokenizer-1-bpe` | Exact token-ID sequence equality on ASCII, punctuation, whitespace, leading spaces, Unicode/multi-byte, and special tokens |
| **P3** | Quantization & FP16 Kernels | `parity/fixtures/quant_vectors.json` | FP16 matches bit-exact values (incl. subnormals/±0/±Inf); `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` match `expected_y_f32` within `1e-5` and `expected_dot_f32` within `1e-5 * max(1, abs(expected))` (f32 accumulation error alone exceeds an absolute `1e-5`) |
| **P4** | F32 / Quant Logits & Tokens | `parity/llama_blood_parity.py compare-logits` + `compare-tokens` (+ `llama-perplexity --kl-divergence`) | **F32:** `max_abs_diff <= 1e-4`, `kl <= 1e-7`, `top1 == 1.0`, `cos >= 0.999999`, 32/32 exact tokens.<br>**Q8_0:** `max_abs_diff <= 2e-2`, `kl <= 1e-3`, `top1 >= 0.98`, `cos >= 0.9995`.<br>**Q4_K_M:** `max_abs_diff <= 5e-2`, `kl <= 1e-2`, `top1 >= 0.95`, `cos >= 0.995`.<br>**Quant reference:** the same quantized GGUF run in `llama.cpp` via `dump-ref`; compare all steps in `ref_logits.f32`, feeding llama.blood the reference tokens. Quant thresholds are provisional until measured. |
| **P5** | Throughput & KV Invariants | `parity/llama_blood_parity.py bench-suite` vs. `llama-bench` (`pp`, `tg`, `-d`) + `blood bench` + `tests/verify_kv.blood` | `verify.Proof.Proved` on all 3 KV invariants; baseline `pp`/`tg` tokens/sec recorded per commit in `parity/bench_history.jsonl` with no regressions |
| **P6** | HTTP / SSE Server Schema | `parity/llama_blood_parity.py verify-sse` | HTTP 200, `Content-Type: text/event-stream`, valid `chat.completion.chunk` JSON on every event, terminated by `data: [DONE]` |

---

## 5. Risk Register & Pre-Alpha Caveats

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Blood pre-alpha compiler/stdlib churn (e.g., workspace `caps` mismatch in issue #952) | Working code can stop compiling | Always run `blood guide <topic>` and check `examples.blood` on the installed binary before editing |
| Ownership checker gaps in pre-alpha Blood | Potential soundness edge cases until 1.0 | Keep data structures flat/indexed, avoid tricky aliasing, fuzz parser aggressively with `std.Tape` |
| Unaudited Blood crypto / TLS | Security exposure if internet-facing | Bind `llama-blood-server` to localhost; terminate TLS behind Caddy or nginx |
| `ggml-common.h` C23 `static_assert` warnings on clang 22+ (`ggml` #1662) | Build noise if compiling C reference headers for FFI | Pin standard flag or track upstream `ggml` fix |
| `llama-perplexity` `.kld` dump size | 11 GiB (Llama 2) / 37 GiB (Llama 3) on full Wikitext-2 | Use `dump-ref` for single-prompt fixtures first; run `--kl-divergence` on a small text slice |
| OpenAI Chat Completions marked legacy in favor of Responses | Upstream API doc drift | Keep Chat Completions SSE as the drop-in baseline matching `llama-server` |
