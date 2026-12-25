# Changelog

What changed in `llama.blood`, newest first. There are no numbered releases yet, so entries are grouped by date. [`docs/CHECKLIST.md`](docs/CHECKLIST.md) has the test results behind them.

## 2026-12-25

### Added

- A website, written by a Blood program from this repository's documentation: a landing page, a demo in the browser that can also show a malicious file being blocked, documentation, a search of the supported models, and comparisons with llama.cpp, Ollama and LM Studio. Its blood is simulated in Blood too: it runs from the top of every page around the text, down to a pool in the footer. Build it with `bash tools/site/build.sh`. It is at <https://traves-theberge.github.io/llama.blood/>.
- A [getting started guide](docs/GETTING_STARTED.md) for Linux and Windows.
- The last 3 architectures, so all 178 of llama.cpp's run: `eagle3`, `gemma4-assistant` and `dflash`, with DFlash 2, DSpark and LiliCorr. They are draft models, which guess the next tokens for another model. The command line and the server don't use them yet.
- `draft-suite` in the parity harness, which compares the guesses of draft models with llama.cpp's.

### Changed

- Shortened the README, which now has the same sections as llama.cpp's. The benchmarks moved to `docs/PERFORMANCE.md`, the speed plan to `docs/SPEED_PLAN.md`, and the code map and plans to `docs/DEVELOPMENT.md`.
- Rewrote the `--help` texts and the pages of the command line and the server, in llama.cpp's terms.

## 2026-12-24

### Changed

- **Renamed everything to `llama.blood`.** The programs are now `llama-blood-cli`, `llama-blood-server`, `llama-blood-diffusion-cli` and `llama-blood-bench`. Build targets start with `llama_blood_`, variables with `LLAMA_BLOOD_`, and the harness is `parity/llama_blood_parity.py`. The old names no longer work.
- Rewrote the README, and gave the command line, the server, the models and development their own pages.
- Prompts are faster on the CPU, with the same bits: three rows are multiplied at once, and `Q8_0` has a better layout.

### Added

- MIT License, and this changelog.
- 166 architectures, for 175 in total. Among them are gpt-oss, DeepSeek 2 to 4.1, Llama 4, Qwen 3.5, Gemma 3n and 4, Mamba, RWKV, Jamba, the BERT family, T5, Kimi K3 and GLM 5 Next.
- NVIDIA GPU support, with the same bits as the CPU (`--gpu-layers`).
- Images and audio, on the command line and in the server.
- Text diffusion models, with their own program.
- Embeddings, reranking, transcriptions, `/metrics` and saved slots in the server.
- All 100 of llama.cpp's BPE pre-tokenizers.

### Fixed

- A damaged file could make the loader reserve more memory than the file's size allows. Such files are refused now.

## 2026-12-23

### Added

- The engine: GGUF loader, tokenizers, transformer, KV cache and CPU kernels, bit-exact with llama.cpp.
- Llama, Qwen 2 and 3, Gemma 1 to 3, Phi 3 and mixtures of experts, with every tensor type.
- The command line, with llama.cpp's samplers, chat formats and context shift.
- The server, with streaming, tool calls, reasoning, grammars, JSON schemas, log probabilities, and Anthropic's and OpenAI's newer chat APIs.
- Jinja chat templates.
- A WebAssembly build with a browser page.
- Fuzz tests: 20 million generated files, without a crash.
- `bench-suite`, which compares speed with `llama-bench` and records it for each commit.

### Changed

- Faster kernels, prompts read in batches, and threads that share attention, all with the same bits.
- Moved to Blood 0.0.21.
