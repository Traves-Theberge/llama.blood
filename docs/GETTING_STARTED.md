# Getting started

How to install `llama.blood` on Linux or Windows, run a first model, and start a server.

You need to know your way around a terminal. You don't need to know Blood, or anything about machine learning.

## Contents

- [Requirements](#requirements)
- [Install on Linux](#install-on-linux)
- [Install on Windows](#install-on-windows)
- [macOS and ARM](#macos-and-arm)
- [Run your first model](#run-your-first-model)
- [Start a server](#start-a-server)
- [Use an NVIDIA GPU](#use-an-nvidia-gpu)
- [Choose a model](#choose-a-model)
- [Troubleshooting](#troubleshooting)

## Requirements

- An x86-64 CPU with AVX2: Intel Haswell, AMD Zen, or newer
- Linux, or Windows with WSL
- Git, curl, rsync, lld, and Clang 16 or newer
- Blood 0.0.21
- Enough free memory for the whole model file, plus its context

There are no pre-built binaries yet, so you build the programs yourself.

## Install on Linux

### Step 1: Install the build tools

Ubuntu 24.04 or newer, and Debian 13 or newer:

```sh
sudo apt update
sudo apt install -y git curl rsync clang lld
```

Fedora:

```sh
sudo dnf install git curl rsync clang lld
```

Arch Linux:

```sh
sudo pacman -S git curl rsync clang lld
```

Check that Clang is version 16 or newer:

```sh
clang --version
```

### Step 2: Install Blood

```sh
curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh
sh install.sh --version 0.0.21
export PATH="$HOME/.blood/bin:$PATH"
blood --version
```

### Step 3: Get the code

```sh
git clone https://github.com/Traves-Theberge/llama.blood
cd llama.blood
```

### Step 4: Build

```sh
./blood.sh build llama_blood_cli.main --release -o "$HOME/llama-blood-cli"
./blood.sh build llama_blood_server.main --release -o "$HOME/llama-blood-server"
```

Each program is a single file. Check that it runs:

```sh
~/llama-blood-cli --help
```

Now [run your first model](#run-your-first-model).

## Install on Windows

`llama.blood` runs in WSL, Microsoft's Linux for Windows 10 and 11. There is no native Windows version yet.

### Step 1: Install WSL

In PowerShell, as administrator:

```powershell
wsl --install -d Ubuntu
```

Restart if Windows asks for it, then open Ubuntu from the Start menu.

### Step 2: Follow the Linux steps

In the Ubuntu window, follow [Install on Linux](#install-on-linux) from step 1.

### Tips for Windows

- Your Windows files are under `/mnt/c`, for example `/mnt/c/Users/you/Downloads/model.gguf`.
- Models load faster from the Linux disk, such as from `~/models`.
- WSL only gets part of your memory. To give it more, set `memory=` in [`.wslconfig`](https://learn.microsoft.com/windows/wsl/wsl-config).

## macOS and ARM

Not supported yet. You can still run small models [in the browser](../tools/cli/README.md#in-the-browser).

## Run your first model

Download a small model (105 MB) into the project folder:

```sh
mkdir -p models
curl -fL -o models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
    https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

Ask it something:

```sh
~/llama-blood-cli -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --chat -p "What is the capital of France?" --temp 0
# The capital of France is Paris.
```

This model is tiny, so expect mistakes with harder questions. More in the [command line guide](../tools/cli/README.md).

## Start a server

```sh
~/llama-blood-server -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080
```

In a second terminal:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
    -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

Apps made for OpenAI work with the address `http://127.0.0.1:8080/v1`. More in the [server guide](../tools/server/README.md).

## Use an NVIDIA GPU

You need a GTX 16, an RTX, or another card from the Volta generation or later, and NVIDIA's driver. Under WSL, install the driver in Windows only. You don't need the CUDA toolkit.

Check that the card is visible, then add `--gpu-layers 99` to either program:

```sh
nvidia-smi
~/llama-blood-cli -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --chat -p "Hello!" --gpu-layers 99
```

A GPU helps most with long prompts and larger models. Some models run on the CPU only: see [models and limits](MODELS.md#on-a-gpu).

## Choose a model

1. Search [Hugging Face](https://huggingface.co/models?library=gguf) for a model in the GGUF format.
2. Check that its architecture is [supported](MODELS.md).
3. Pick a file that fits in your memory. `Q4_K_M` is a good first choice: a model with 7 billion parameters takes about 4 GB.

If there is no GGUF file, you can [convert](../tools/convert/README.md) Llama, Mistral, Qwen2 and Qwen3 models yourself.

## Troubleshooting

- **`Cannot load the model`:** the download may be incomplete, or the architecture isn't supported. The message says which.
- **Out of memory:** large models can have a very long context, which takes memory too. Limit it with `-c 4096`.
- **`blood: command not found`:** run `export PATH="$HOME/.blood/bin:$PATH"`, and add that line to `~/.bashrc`.
- **Anything else:** [open an issue](https://github.com/Traves-Theberge/llama.blood/issues).
