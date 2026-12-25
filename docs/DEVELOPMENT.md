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
| `docs/` | [Design and parity plan](HANDOFF_AND_PARITY.md), [checklist](CHECKLIST.md), [speed plan](PERFORMANCE.md), [references](UPSTREAM_REFERENCES.md) |
| `AGENTS.md` | Rules for coding agents working here |

The model only sees a `ComputeBackend` service, so a new backend doesn't touch the model code. A change must keep the logits bit-identical, and `bench-suite --record` fails if speed relative to llama.cpp falls by more than 15%.

## Checking parity

In a Python environment with `llama-cpp-python` and `numpy`:

```sh
./blood.sh build parity_tool.main -o "$HOME/llama-blood-parity"
python3 parity/llama_blood_parity.py parity-suite -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --tool "$HOME/llama-blood-parity" --tier exact
```

`max_abs_diff 0.0` means that every logit has the same bits. With `--guesses`, `llama.blood` reads several tokens at a time and takes wrong ones back, as it does when it guesses ahead.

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
