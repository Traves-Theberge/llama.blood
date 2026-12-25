# llama.blood

![llama.blood: a drop of blood beside the name in dripping red letters](docs/images/banner.png)

<div align="center">

<b>LLM inference in Blood</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[website](https://traves-theberge.github.io/llama.blood/) / [models](docs/MODELS.md) / [changelog](CHANGELOG.md)

</div>

## Description

The main goal of `llama.blood` is to run language models on your own computer, safely, whoever made the file. It checks every length and offset in a model file before using it, and refuses files that don't add up.

The project is written from scratch in [Blood](https://github.com/anomalyco/blood), a memory-safe language, with no C or C++ in the engine. It runs [175 model architectures](docs/MODELS.md) in the GGUF format, on x86-64 CPUs, NVIDIA GPUs and in the browser.

> [!WARNING]
> Both `llama.blood` and Blood are at an early stage. Expect breaking changes, and don't use it in production.

## Quick start

You need Linux or WSL on x86-64, Clang, lld, rsync, and [Blood](https://github.com/anomalyco/blood) 0.0.21 in `~/.blood/bin`. There are no ready-made downloads yet.

```sh
# Get the code and a small chat model (105 MB)
git clone https://github.com/Traves-Theberge/llama.blood
cd llama.blood
mkdir -p models
curl -fL -o models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
    https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf

# Build
./blood.sh build llama_blood_cli.main --release -o "$HOME/llama-blood-cli"
./blood.sh build llama_blood_server.main --release -o "$HOME/llama-blood-server"
```

Ask a question:

```sh
~/llama-blood-cli -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --chat -p "What is the capital of France?" --temp 0
# The capital of France is Paris.
```

Or start a server, then point any OpenAI client at `http://127.0.0.1:8080/v1`:

```sh
~/llama-blood-server -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080
```

To use an NVIDIA GPU, add `--gpu-layers 99` to either program. You only need NVIDIA's driver.

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [server](tools/server/README.md)
- [Text diffusion](tools/cli/README.md#text-diffusion)
- [In the browser](tools/cli/README.md#in-the-browser)

#### Development

- [How to build and test](docs/DEVELOPMENT.md)
- [Models and limits](docs/MODELS.md)
- [Performance and benchmarks](docs/PERFORMANCE.md)
- [Checklist](docs/CHECKLIST.md)
- [Rules for coding agents](AGENTS.md)

## Contributing

- Issues and pull requests are welcome
- Include the results of the checks in [How to build and test](docs/DEVELOPMENT.md)

## Acknowledgements

- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) - The reference, and the source of the kernel algorithms - MIT License
- [Arm Optimized Routines](https://github.com/ARM-software/optimized-routines) - The `sinf` and `cosf` algorithm also used by glibc - MIT License
- [llama2.c](https://github.com/karpathy/llama2.c) - The TinyStories models - MIT License

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) has the full notices.
