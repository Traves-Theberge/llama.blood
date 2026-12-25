# AGENTS.md — Coding Agent Instructions for `llama.blood`

## 1. Mission & Scope
Build **`llama.blood`**, a memory-safe `llama.cpp`-compatible LLM inference engine written in **Blood** (`anomalyco/blood`). The first milestone was:
1. A bounds-checked GGUF v3 loader (`src/gguf.blood`, built on Blood's first-party `gguf` package in strict mode) + borrowed weight slices (`src/weights.blood`).
2. A single tiny unquantized `F32` Llama-architecture model (e.g., `stories15M-f32.gguf` or `SmolLM-135M-F32.gguf`).
3. CPU-only execution and greedy decoding (`temp = 0.0`) matching `llama.cpp` **token-for-token** and logits within `1e-4`.

That passed on 2026-12-23, and the later gates build on it. Every change must keep the logits **bit-identical** to `llama.cpp`: run `./blood.sh test`, and `parity-suite --tier exact` after touching `src/backend.blood`, `src/crew.blood`, `src/quant.blood`, `src/mathf.blood`, `src/kv.blood` or `src/model.blood`.

After a commit that touches those files, also run `bench-suite --record` for it and commit the lines it adds to `parity/bench_history.jsonl`. It fails if a speed, relative to llama.cpp's `llama-bench`, fell by more than 15% since the last record on the same CPU.

Keep the documentation true, in the same commit as the code:

- **`README.md`:** what the project does, its commands, counts, benchmarks and limits.
- **`CHANGELOG.md`:** a line under the current date for everything a user or developer would notice.
- **`docs/` and `tools/*/README.md`:** `docs/MODELS.md` for architectures, formats and limits, `docs/DEVELOPMENT.md` for commands, `docs/PERFORMANCE.md` for speed, and each tool's page for its options.
- **Run what you document:** try a new or changed command before writing it down, and copy numbers from recorded results.
- **`AGENTS.md` and `CLAUDE.md`** stay identical.

## 2. Mandatory Preflight (Run Before Writing Any `.blood` Code)
Blood is early pre-alpha and changes often. Verify syntax and stdlib signatures against the installed `blood` binary first:

```sh
blood --version
blood guide
blood guide std
blood guide ownership
blood guide bytes
blood guide effects
blood guide testing
blood guide perf
blood guide concurrency
blood guide ffi
blood guide traps
```

On this Windows setup, Blood runs inside WSL Ubuntu. From the project folder there, use `./blood.sh check`, `./blood.sh test` and `./blood.sh lint` instead of calling `blood` directly. The `dump-*` commands need `llama-cpp-python`, installed in `~/.local/share/llama-blood-ref/venv`.

Also inspect `examples.blood` in the Blood repo (CI-compiled) rather than relying on blog snippets or outdated markdown. Check workspace/package behavior directly if hitting issues like `anomalyco/blood` #952.

Run the parity harness baseline immediately:
```sh
bash parity/run_parity.sh
```

## 3. Non-Negotiable Architecture & Safety Invariants
1. **No unsafe parsing / CVE-2024-25664..25668 prevention:**
   - Use checked integer arithmetic (`checked_add`, `checked_mul`) before every length calculation or allocation.
   - Enforce hard caps on `tensor_count`, `metadata_kv_count`, string byte lengths (`general` key <= 65,535 ASCII `lower_snake_case` bytes, tensor name <= 64 bytes), and `ARRAY` element counts; forbid nested `ARRAY`.
   - Validate `general.alignment` is a positive multiple of 8 (default `32` if omitted) and every tensor satisfies `offset % alignment == 0` and `data_base + offset + byte_size <= file_len`, including the final tensor's alignment padding.
   - Verify remaining bytes in the buffer before allocating metadata arrays or slices.
2. **Effect isolation:**
   - Declare backend dependencies with `needs { ComputeBackend, ... }`.
   - Pass the model file as a borrowed `[u8]` parameter, not a service: Blood rejects a layer op that returns a borrow of its own state (`view_escapes`).
   - Bind concrete implementations via `provide { ... }` **only** in `main` and `test` blocks (Blood restricts `provide` outside entrypoints/tests).
3. **Quantization traps (Phase 4):**
   - Check `parity/fixtures/quant_vectors.json` (`seed=20261223`) first in unit tests.
   - `Q4_K` (144 bytes / 256 elems): unpack interleaved 6-bit scales/mins using `get_scale_min_k4`, and **SUBTRACT** `dmin * m` (`d * sc * q - dmin * m`, never add).
   - `Q6_K` (210 bytes / 256 elems): subtract `32` from each unpacked 6-bit integer before multiplying by `d * sc[...]`.
   - Real `Q4_K_M` files mix tensor types (`Q4_K`, `Q6_K`, `Q8_0`, `F32`, `F16`) — always dispatch per-tensor on `info.ggml_type`.
4. **Tensor layout & RoPE traps (Phase 2–3):**
   - GGUF stores dimensions inner-to-outer: `dims[0]` is `ne0` (`cols`), `dims[1]` is `ne1` (`rows`).
   - Classic Llama RoPE uses adjacent pairs `(2i, 2i+1)`; newer converted architectures may use split-half NeoX layout — confirm against `llama.cpp` `src/llama-model.cpp` / `docs/development/HOWTO-add-model.md`.
   - Handle tied `output.weight` -> fallback to `token_embd.weight`.
5. **Security boundary:**
   - Keep parsing, tokenization, KV scheduling, sampling, and HTTP/SSE strictly in pure Blood.
   - Isolate any future CUDA/Metal/Vulkan FFI behind `layer GpuBackend: ComputeBackend`.
   - Do **NOT** terminate public-facing TLS directly with Blood's unaudited TLS stack; bind localhost behind Caddy/nginx.

## 4. Phase Gates & Stop Conditions
Work sequentially through `parity/checklist.json` (Items 1–18; #18 belongs to G5). Do not cross a gate until its command exits `0`:

| Gate | Checklist Items | Mandatory Exit Check |
| :--- | :--- | :--- |
| **G0 — Preflight** | Prep | `bash parity/run_parity.sh` exits `0` (7/7 self-test suites + fixture inspect) |
| **G1 — GGUF & Store** | 1–4 | Parses `parity/fixtures/synthetic_valid.gguf` + target F32 GGUF; rejects every file in `parity/fixtures/malformed/` without panic/overflow |
| **G2 — Tokenizer & Ops** | 5–7 | `compare-tokens --field prompt` matches `ref_golden.json`, decode round-trips; F32 ops unit-tested |
| **G3 — Golden F32 Parity** | 8–10 | `compare-logits --tier f32` (`max_abs_diff <= 1e-4`, `kl <= 1e-7`, `top1 == 1.0`, `cos >= 0.999999`) AND `compare-tokens` exact match across 32 tokens |
| **G4 — Quants & Perf** | 11–12 | Passes `quant_vectors.json` (FP16, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) + `parity-suite --tier exact` on every quantized model + `blood bench` logged + `bench-suite` exits `0` against `llama-bench` |
| **G5 — CLI & Server** | 13–15, 18 | Sampler and chat template output matches the llama.cpp references; `llama-blood-cli` streams clean UTF-8; `verify-sse` exits `0` against `llama-blood-server` loopback |
| **G6 — Verify & Targets** | 16–17 | `std.Tape` parser fuzz tests + `verify.spec` KV invariants proved + optional Wasm/GPU backend |

## 5. Parity Commands Reference
On Windows, use `python` if `python3` is the Microsoft Store stub.
```sh
python3 parity/llama_blood_parity.py self-test
python3 parity/llama_blood_parity.py inspect-gguf /path/to/model.gguf
python3 parity/llama_blood_parity.py dump-ref -m models/stories15M.gguf -p "Once upon a time" -n 32 --n-ctx 128 -o parity/fixtures/golden
python3 parity/llama_blood_parity.py dump-tokenizer -m models/stories15M.gguf
python3 parity/llama_blood_parity.py compare-logits --ref parity/fixtures/golden/ref_step0_logits.f32 --cand out/llama_blood_step0.f32 --tier f32
python3 parity/llama_blood_parity.py compare-tokens --ref parity/fixtures/golden/ref_golden.json --cand out/llama_blood_tokens.json
python3 parity/llama_blood_parity.py compare-tokens --field prompt --ref parity/fixtures/golden/ref_golden.json --cand out/llama_blood_tokens.json
python3 parity/llama_blood_parity.py bench-suite -m models/stories15M.gguf --tool ~/llama-blood-bench --llama-bench /path/to/llama-bench --commit $(git rev-parse --short HEAD) --record
python3 parity/llama_blood_parity.py verify-sse --url http://127.0.0.1:8080/v1/chat/completions --model llama.blood
```
Update `parity/checklist.json` (`"checked": true`) and `docs/CHECKLIST.md` only as each gate passes with recorded command output.
