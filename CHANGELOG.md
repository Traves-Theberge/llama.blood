# Changelog

What changed in `llama.blood`, newest first. There are no numbered releases yet, so entries are grouped by date. [`docs/CHECKLIST.md`](docs/CHECKLIST.md) has the test results behind them.

## 2027-01-01

### Added

- Pure-Blood Qwen-VL / Qwen4 vision encoder (`qwen3vl_merger` and `qwen2vl_merger`) with `llama.blood.image.smart_resize`, 2-D Vision RoPE, `F32`/`F16`/`BF16` weights, deepstack rejection, and variable-grid `Sense.QwenSight`, working across Linux, macOS, and WSL without platform-specific image or GPU FFI.
- 2-D/4-D M-RoPE rotation (`llama.blood.backend.mrope_axis`, `rotate_mrope`) and image-grid APIs (`Model.feed_image_vectors`, `Model.forward_image_vector`, `Session.mrope_position`) with `mrope_pos` synchronization across `take_back`, `truncate`, `shift`, `save`/`restore`, and `bookmark`/`go_to`.
- DFlash / DFlash 2 layer-tap speculative decoding support on `qwen4exp` targets (`Config.shows_layers` now allows low-rank hyper-connections, tapping post-`mix_low` single-stream `g.x` while keeping `[c.layers]` full-stream tapping for `draft-mtp` scouts).
- `llama.blood.hf.HfTokenizer` for pure-Blood Hugging Face `tokenizer.json` BPE encoding and token lookup, streaming directly over `std.json.Doc`.
- `Model.extract_hidden_states(file, mut s, tokens, mask, layers)` and `KREA2_QWEN3VL_LAYERS` for multi-batch, key-padding-masked hidden-state extraction in `[token, layer_idx, dim]` order (supporting text encoders such as Krea 2's Qwen3-VL-4B without overwriting earlier batches or attending to padding tokens).

### Changed

- Updated `workspace.blood` (`Grant` `source: .Blood`), `package.lock` (`v0.0.30`), `package.blood` (`text_tool` in `test_deps`), and exposed `Tokenizer.adds_bos()` so the workspace checks cleanly on Blood `0.0.30`.

## 2026-12-25

### Added

- `llama-blood-convert` turns models from Hugging Face into GGUF files, without Python, like llama.cpp's converter. So far it takes Llama, Mistral, Qwen2 and Qwen3 models with a SentencePiece or byte-level BPE vocabulary. SmolLM2-135M-Instruct has the same bytes as llama.cpp's in `f32`, `f16`, `bf16`, `q8_0` and `auto`, and the tensors of Qwen3-0.6B, Qwen2.5-0.5B-Instruct, Llama-160M-Chat-v1 and TinyMistral-248M have the same bytes as in published files. `convert-suite` in the parity harness repeats the check.
- The converter's page on the website, with links from the menu, the questions, the getting started guide and the comparison with llama.cpp.
- A website, written by a Blood program from this repository's documentation: a landing page, a demo in the browser that can also show a malicious file being blocked, documentation, a search of the supported models, and comparisons with llama.cpp, Ollama and LM Studio. Its blood is simulated in Blood too: it runs from the top of every page around the text, down to a pool in the footer. Build it with `bash tools/site/build.sh`. It is at <https://traves-theberge.github.io/llama.blood/>.
- A [getting started guide](docs/GETTING_STARTED.md) for Linux and Windows.
- The last 3 architectures, so all 178 of llama.cpp's run: `eagle3`, `gemma4-assistant` and `dflash`, with DFlash 2, DSpark and LiliCorr. They are draft models, which guess the next tokens for another model.
- Speculative decoding: `--spec-type ngram-simple` and `--model-draft` guess several tokens at once, in the command line and the server. The text stays the same. The second model can also be an EAGLE-3, Gemma 4 Assistant or DFlash model made for the main one. The server reports guesses in `timings`, `/slots` and `/metrics`, like `llama-server`. `--spec-draft-n-max`, llama.cpp's name, replaces `--draft-max`, which was there for a few hours.
- `--spec-type draft-mtp`: models of 18 architectures, all that llama.cpp can do it for, guess the next tokens with their own last layers (multi-token prediction), in the command line and the server. The guesses are llama.cpp's, bit for bit, and the text stays the same.
- `--spec-type` also has `ngram-map-k`, `ngram-map-k4v`, `ngram-mod` and `ngram-cache`, which make the same guesses as in llama.cpp, and takes several types at once, separated by commas. The server reads and writes llama.cpp's files of counts with `--lookup-cache-static` and `--lookup-cache-dynamic`.
- Models with recurrent layers, such as Mamba, RWKV and Qwen3.5, and DeepSeek 4 can guess ahead too.
- The server remembers places in a conversation for models with recurrent layers, such as Mamba, RWKV and Qwen3.5, and goes back to one of them when a prompt differs. Before, it read the whole prompt again. As many tokens are kept as in `llama-server`; `--ctx-checkpoints` and `--checkpoint-min-step` set how many places there are.
- Four more weight formats, so all that llama.cpp can run: `NVFP4`, `Q1_0`, `Q2_0` and `F8_E4M3`. They run on the CPU.
- Matrices with a scale, also in `bitnet` files, and matrices that were turned with a Hadamard transform before they were rounded (`prism.hadamard`).
- `grok` files that use YaRN only in part, and `nemotron_h_moe` files whose layers have different numbers of experts, such as Nemotron 3 Puzzle.
- `draft-suite` in the parity harness, which compares the guesses of draft models with llama.cpp's, also for models that guess for themselves.

### Changed

- The benchmarks say that llama.cpp ran without flash attention, which isn't its default, and also compare with the default. That reads prompts 1.2 to 1.8 times as fast as `llama.blood`.
- A request to the server gets at most the context that the model was trained with, like in `llama-server`, even if `--ctx` is higher.
- Damaged model files can no longer ask for memory for attention heads and layers that they don't have.
- The parity harness uses the YaRN settings of the file. `llama-cpp-python` replaced some of them with its own before.
- Prompts of 5 to about 200 tokens are read faster on several threads, with the same bits: up to 2.3 times as fast on 8. Batches of up to 32 tokens used only one thread before.
- Small models generate text faster on several threads, with the same bits: stories15M Q8_0 1.16 times as fast on 8, larger models about 1.03 to 1.05.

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
