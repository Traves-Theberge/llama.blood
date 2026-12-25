# llama.blood vs llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) is the engine that made it practical to run language models at home. It is mature, fast, and runs on almost anything.

`llama.blood` is a new engine for the same model files. It is written in a memory-safe language, and does less so far.

| | llama.blood | llama.cpp |
| :--- | :--- | :--- |
| **Written in** | Blood, a memory-safe language | C and C++ |
| **Maturity** | Early stage, not for production | Widely used, with regular releases |
| **Installation** | Build from source | Installers, package managers, pre-built binaries, Docker |
| **CPUs** | x86-64 with AVX2 | x86-64, ARM, RISC-V and others |
| **GPUs** | NVIDIA | NVIDIA, AMD, Intel, Apple and others |
| **Systems** | Linux, Windows through WSL, browsers | Linux, macOS, Windows, Android and others |
| **Model files** | GGUF, with [a tool to convert](../../convert/README.md) Llama, Mistral, Qwen2 and Qwen3 models | GGUF, with tools to convert many more models, and to quantize |
| **Getting models** | Download the file yourself | Downloads from Hugging Face with `-hf` |
| **Architectures** | {{count}} | 178, in the version we compare with |
| **Images and audio** | A few models | Many models |
| **Server** | OpenAI, Anthropic and llama.cpp APIs | OpenAI, Anthropic and its own APIs, and a chat app |
| **Generation speed** | Close, on the CPU | Often a little faster |
| **Prompt speed** | Slower | 1.2 to 1.8 times as fast |
| **License** | MIT | MIT |

The speeds are from [our benchmarks](../../../docs/PERFORMANCE.md) with small models on one laptop. Yours may differ.

## Conclusion

- **Choose llama.cpp** if you need something proven, a wide choice of hardware, or the fastest prompts. For most people, that is the right choice today.
- **Choose llama.blood** if you want an engine in a memory-safe language, or want to help build one.

Both read the same files, so you can try both without downloading a model twice.

See also: [llama.blood vs Ollama](vs-ollama.md), [llama.blood vs LM Studio](vs-lm-studio.md).
