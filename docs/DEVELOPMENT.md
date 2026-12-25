# Development

## Everyday commands

```sh
./blood.sh check               # types and ownership
./blood.sh test                # unit and golden tests; needs the models listed below
./blood.sh lint
bash parity/run_parity.sh      # checks the harness and its fixtures; needs only Python 3.10+
```

<details>
<summary>Models that the tests read from <code>models/</code></summary>

- `SmolLM2-135M-Instruct-Q4_K_M.gguf`, from the quick start
- `stories15M.gguf`, from [ggml-org-dev/stories15M](https://huggingface.co/ggml-org-dev/stories15M)
- `arch/*.gguf`, tiny random models for every architecture: `python3 parity/make_models.py models/stories15M.gguf models/arch`, with llama.cpp's `gguf-py` on `PYTHONPATH`
- `vocab/gpt-2.gguf`, `vocab/llama-bpe.gguf`, `vocab/qwen2.gguf`, `vocab/bert-bge.gguf`, `vocab/nomic-bert-moe.gguf` and `vocab/gemma-4.gguf`: llama.cpp's [`models/ggml-vocab-*.gguf`](https://github.com/ggml-org/llama.cpp/tree/master/models) without the `ggml-vocab-` prefix

</details>

| Path | Contents |
| :--- | :--- |
| `src/` | The engine: loader, tokenizers, kernels, models, sampling |
| `tools/` | The programs: command line, server, diffusion, GPU, browser, and tools for the harness |
| `tests/` | Blood tests |
| `parity/` | Python harness, reference data and malformed files |
| `docs/` | [Design and parity plan](HANDOFF_AND_PARITY.md), [checklist](CHECKLIST.md), [benchmarks](PERFORMANCE.md), [speed plan](SPEED_PLAN.md), [references](UPSTREAM_REFERENCES.md) |
| `AGENTS.md` | Rules for coding agents working here |

The model only sees a `ComputeBackend` service, so a new backend doesn't touch the model code. A change must keep the logits bit-identical, and `bench-suite --record` fails if speed relative to llama.cpp falls by more than 15%.

## Where things are

| To change | Look in |
| :--- | :--- |
| Reading model files | `src/gguf.blood`, `src/weights.blood`, `src/config.blood` |
| Running models | `src/model.blood`, `src/kv.blood` |
| CPU maths | `src/backend.blood`, `src/quant.blood`, `src/mathf.blood` |
| GPU | `src/gpu.blood`, `src/ptx*.blood`, `tools/cuda/` |
| Tokenizers and sampling | `src/tokenizer.blood`, `src/bpe.blood`, `src/sampler.blood` |
| Chat templates | `src/jinja*.blood`, `src/template.blood`, `src/chat.blood` |
| Server | `src/server.blood`, `src/request.blood`, `tools/server/` |
| Website | `tools/site/`, `tools/drip/` |
| Comparing with llama.cpp | `parity/llama_blood_parity.py` |

## What's next

- **Faster `Q4_K_M` and `Q6_K` prompts:** an 8-bit multiply-add made them 1.30 to 1.36 times as fast in a test, with the same bits. It needs a new instruction in Blood, [proposed here](https://github.com/anomalyco/blood/issues/3545).
- **Better use of 8 threads** for prompts.
- **Speculative decoding** in the command line and the server. The draft models themselves already run.
- **More kinds of image and audio models.**

[The checklist](CHECKLIST.md) has what is done, with the recorded test results.

## Checking parity

In a Python environment with `llama-cpp-python` and `numpy`:

```sh
./blood.sh build parity_tool.main -o "$HOME/llama-blood-parity"
python3 parity/llama_blood_parity.py parity-suite -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --tool "$HOME/llama-blood-parity" --tier exact
```

`max_abs_diff 0.0` means that every logit has the same bits. With `--guesses`, `llama.blood` reads several tokens at a time and takes wrong ones back, as it does when it guesses ahead.

`convert-suite` converts models from Hugging Face and compares the files with the checksums of llama.cpp's in `parity/fixtures/convert.json`, which also names the models to download:

```sh
./blood.sh build llama_blood_convert.main --release -o "$HOME/llama-blood-convert"
python3 parity/llama_blood_parity.py convert-suite --models path/to/downloads --tool "$HOME/llama-blood-convert"
```

`gen_convert.py` makes the converter's tables from llama.cpp's source: `python3 parity/gen_convert.py path/to/llama.cpp tools/convert`.

A draft model guesses for another model, its target. `make_drafts.py` makes tiny ones and names each file after its target, and `draft-suite` compares their guesses:

```sh
python3 parity/make_drafts.py models/stories15M.gguf models/drafts   # with llama.cpp's gguf-py on PYTHONPATH
python3 parity/llama_blood_parity.py draft-suite -m models/drafts/llama-headdim+dflash-f16.gguf \
    --target models/arch/llama-headdim.gguf --tool "$HOME/llama-blood-parity"
```

For a model that guesses with its own last layers, give the same file as `-m` and `--target`.

## Measuring speed

Build `llama-bench` from llama.cpp, then run:

```sh
./blood.sh build llama_blood_bench.main -o "$HOME/llama-blood-bench"
python3 parity/llama_blood_parity.py bench-suite -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --tool "$HOME/llama-blood-bench" \
    --llama-bench /path/to/llama-bench --commit $(git rev-parse --short HEAD) --rounds 9
```

Add `--record` to append the result to [`parity/bench_history.jsonl`](../parity/bench_history.jsonl).

## The website

```sh
bash tools/site/build.sh
python3 -m http.server 8080 --bind 127.0.0.1 -d out/site    # then open http://127.0.0.1:8080
```

- **`tools/site/`** is a Blood program that writes the pages. The words of the landing and download pages are in `pages.blood`, and those of the comparisons, privacy and disclaimer pages in `content/`. The other pages and the counts come from `docs/`, `tools/*/README.md`, `CHANGELOG.md` and `LICENSE`, so rebuild after changing those.
- **`tools/drip/`** simulates the blood, as WebAssembly: one body of it per page, from the top down to the pool in the footer. `route.blood` finds the way around the text, `flow.blood` draws the part in view, `water.blood` moves the pools, and `paint.blood` colors it without WebGL 2.
- **`tools/site/assets/blood.js`** measures where the text is, and lights the blood on the GPU. A new kind of text or card has to match its `TEXT` or `LEDGES`, or blood runs over it. Without JavaScript, the page shows the drawing from `tools/site/drips.blood`.
- **The demo** is the engine from `tools/web/`. It refuses a malicious file from `parity/fixtures/malformed/`, and downloads stories15M (19 MB) from Hugging Face when someone starts it.
- `out/site` holds only static files with relative links, so it works under any path, such as on GitHub Pages.
